package consumer

import (
	"errors"
	"slices"
	"testing"
	"time"

	"splitmeshai/internal/wire"
)

// Where the engine mixes, one prompt pass shares an engine pass with the steps, single tokens and windows, whichever
// came first, and comes first in it; two never share one, nor a prompt pass that asks for candidates below another
// MaxToken. MaxBatch still bounds the steps. Guesses share a call of the engine with other sessions' guesses only, and
// those found behind a pass go before it. Without Mix a prompt pass runs alone, as ever, and so does a window.
func TestMixTake(t *testing.T) {
	const wait = 200 * time.Millisecond
	step := func(session uint64) *job {
		return &job{pass: pass{session: session, pos: 2, T: 1, tokens: []int32{0}, head: true}}
	}
	prompt := func(session uint64, head bool, maxToken int32) *job {
		return &job{pass: pass{session: session, pos: 4, T: 8, tokens: make([]int32, 8), head: head, maxToken: maxToken}}
	}
	window := func(session uint64) *job {
		return &job{pass: pass{session: session, pos: 4, T: 3, tokens: make([]int32, 3), window: true, head: true}}
	}
	guess := func(session uint64) *job { return &job{pass: pass{session: session}, draft: &Draft{}, first: true} }
	for _, mix := range []bool{true, false} {
		c, err := New(Config{Engine: &fakeEngine{}, Info: fakeInfo(0, 24), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 2,
			BatchWait: wait, Mix: mix})
		if err != nil {
			t.Fatal(err)
		}
		w := &worker{c: c}
		take := func(what string, back []uint64, j *job, queued []*job, want []uint64, wantNext *job) {
			t.Helper()
			w.back = back
			for _, k := range queued {
				c.jobs <- k
			}
			start := time.Now()
			batch := w.take(j)
			var got []uint64
			var next *job
			if len(w.held) > 0 {
				next, w.held = w.held[0], nil
			}
			for _, b := range batch {
				got = append(got, b.pass.session)
			}
			if !slices.Equal(got, want) || next != wantNext || time.Since(start) >= wait {
				t.Errorf("mix %v, %s: a pass of sessions %v and next %+v; want %v and %+v", mix, what, got, next, want, wantNext)
			}
			for len(c.jobs) > 0 {
				<-c.jobs
			}
		}
		if !mix {
			p, s, w7 := prompt(5, false, 0), step(1), window(7)
			take("a prompt pass, steps queued", nil, p, []*job{s}, []uint64{5}, nil)
			take("a step, a prompt pass queued", nil, s, []*job{p}, []uint64{1}, p)
			take("a window, a step queued", nil, w7, []*job{s}, []uint64{7}, nil)
			take("a step, a window queued", nil, s, []*job{w7}, []uint64{1}, w7)
			take("guesses of two sessions", nil, guess(1), []*job{guess(2)}, []uint64{1, 2}, nil)
			continue
		}
		take("a prompt pass, steps queued", nil, prompt(5, false, 0), []*job{step(3), step(1)}, []uint64{5, 1, 3}, nil)
		take("a step, a prompt pass queued", nil, step(2), []*job{prompt(5, false, 0), step(1)}, []uint64{5, 1, 2}, nil)
		take("a full pass, and a session that steps again at once", []uint64{1, 2, 3}, step(1), []*job{step(2)}, []uint64{1, 2}, nil)
		take("more steps than MaxBatch", nil, prompt(5, false, 0), []*job{step(1), step(2), step(3)}, []uint64{5, 1, 2}, nil)
		p6 := prompt(6, false, 0)
		take("two prompt passes", nil, step(1), []*job{prompt(5, false, 0), p6}, []uint64{5, 1}, p6)
		take("a prompt pass behind a prompt pass", nil, prompt(5, false, 0), []*job{p6}, []uint64{5}, p6)
		take("steps behind a second prompt pass", nil, prompt(5, false, 0), []*job{p6, step(1), step(2)}, []uint64{5, 1, 2}, p6)
		take("a prompt pass with candidates", nil, step(1), []*job{prompt(5, true, 0)}, []uint64{5, 1}, nil)
		p50 := prompt(5, true, 50)
		take("a prompt pass with candidates below another MaxToken", nil, step(1), []*job{p50}, []uint64{1}, p50)
		take("a window behind a step", nil, step(1), []*job{window(7)}, []uint64{1, 7}, nil)
		s1, w8 := step(1), window(8)
		take("a window, a step queued", nil, window(7), []*job{s1}, []uint64{1, 7}, nil)
		take("more windows than MaxBatch", nil, window(7), []*job{s1, w8}, []uint64{1, 7}, w8)
		ids := step(4) // on a head that drafts and is not the first stage: its rows' tokens, which a pass has for all or for none
		ids.pass.ids = []int32{0}
		take("a step that brings its row's token behind one that does not", nil, s1, []*job{ids}, []uint64{1}, ids)
		w0 := window(6)
		w0.pass.pos = 0 // it starts its session: no step shares its pass, whose room it might take
		take("a window that starts a session behind a step", nil, s1, []*job{w0}, []uint64{1}, w0)
		take("a window that starts a session, a step queued", nil, w0, []*job{s1}, []uint64{6}, nil)
		take("a prompt pass, windows queued", nil, prompt(5, false, 0), []*job{window(7), window(3)}, []uint64{5, 3, 7}, nil)
		take("guesses of two sessions, a step between", nil, guess(1), []*job{s1, guess(2)}, []uint64{1, 2}, s1)
		g3 := guess(3)
		take("more guesses than MaxBatch", nil, guess(1), []*job{guess(2), g3}, []uint64{1, 2}, g3)
		take("guesses behind a step", nil, s1, []*job{guess(2), guess(3)}, []uint64{2, 3}, s1)
		go func() { time.Sleep(wait / 10); c.jobs <- g3 }()
		take("a window, guesses of a session of back sent meanwhile", []uint64{3}, w8, nil, []uint64{3}, w8)
		go func() { time.Sleep(wait / 10); c.jobs <- s1 }()
		take("a prompt pass, a step of back sent meanwhile", []uint64{1}, prompt(5, false, 0), nil, []uint64{5, 1}, nil)
		w.back = []uint64{1}
		go func() { time.Sleep(2 * wait); c.jobs <- s1 }()
		if len(w.take(prompt(5, false, 0))) != 2 {
			t.Errorf("a prompt pass left after a wait of %v for a step, want eight times as long", wait)
		}
		// what a pass leaves runs in the order it came, before what is queued
		p7, free := prompt(7, false, 0), &job{pass: pass{session: 4}, free: true}
		for _, k := range []*job{p6, p7, free, step(1)} {
			c.jobs <- k
		}
		w.back = nil
		if batch := w.take(prompt(5, false, 0)); len(batch) != 2 || !slices.Equal(w.held, []*job{p6, p7, free}) {
			t.Errorf("a pass of %d jobs leaves %+v, want the step in it and the others left", len(batch), w.held)
		}
		w.held = w.held[1:]
		if batch := w.take(p6); len(batch) != 1 || !slices.Equal(w.held, []*job{p7, free}) {
			t.Errorf("the next pass holds %d jobs and leaves %+v", len(batch), w.held)
		}
		w.held = nil
		for len(c.jobs) > 0 {
			<-c.jobs
		}
		w.tab = newTable(8, 8, time.Hour, time.Now, nil)
		for _, end := range []*job{{free: true}, {call: func(*table) {}}} { // a session of back that ended, freed or kept, steps no more
			end.pass.session, end.done, w.back = 1, make(chan result, 1), []uint64{1}
			w.run(w.take(end))
			take("a prompt pass after the end of a session of back", w.back, prompt(5, false, 0), nil, []uint64{5}, nil)
		}
	}
}

// A mixed pass's results reach their sessions and the engine gets the prompt pass first.
func TestMixRun(t *testing.T) {
	eng := &fakeEngine{gate: make(chan struct{})}
	c, err := New(Config{Engine: eng, Info: fakeInfo(0, 8), MaxSessions: 3, MaxPos: 1 << 16, MaxBatch: 8, Mix: true})
	if err != nil {
		t.Fatal(err)
	}
	quit := make(chan struct{})
	go c.work(quit, nil, nil)
	defer close(quit)
	start := func(p pass) *job {
		j := &job{pass: p, done: make(chan result, 1)}
		c.jobs <- j
		return j
	}
	for _, s := range []uint64{1, 9} {
		start(pass{session: s, pos: 0, T: 2, tokens: []int32{1, 1}})
		eng.gate <- struct{}{}
	}
	start(pass{session: 9, pos: 2, T: 1, tokens: []int32{1}}) // at the gate while the others queue
	waitFor(t, "the step at the gate", func() bool { return eng.entered.Load() == 3 })
	p := start(pass{session: 3, pos: 0, T: 4, tokens: []int32{20, 21, 22, 23}})
	s := start(pass{session: 1, pos: 2, T: 1, tokens: []int32{10}})
	eng.gate <- struct{}{}
	eng.gate <- struct{}{}
	for _, tc := range []struct {
		j    *job
		want []float32
	}{{p, []float32{21, 21, 22, 22, 23, 23, 24, 24}}, {s, []float32{11, 11}}} {
		if r := <-tc.j.done; r.err != nil || r.req.Err != nil || !slices.Equal(r.req.Hidden, tc.want) || r.batch != 2 {
			t.Errorf("session %d: %+v, %+v; want rows %v in a pass of 2", tc.j.pass.session, r, r.req, tc.want)
		}
	}
	eng.mu.Lock()
	defer eng.mu.Unlock()
	if want := []int{1, 1, 1, 2}; !slices.Equal(eng.batches, want) {
		t.Errorf("the engine's passes held %v sessions, want %v", eng.batches, want)
	}
	if want := []int{2, 2, 1, 4, 1}; !slices.Equal(eng.rows, want) {
		t.Errorf("the engine's requests had %v rows, want %v", eng.rows, want)
	}
}

func TestBatchCacheGrowth(t *testing.T) {
	eng := &fakeEngine{cacheStep: 256}
	c, err := New(Config{Engine: eng, MaxSessions: 2, MaxBatch: 2, MaxKVBytes: 255})
	if err != nil {
		t.Fatal(err)
	}
	w := &worker{c: c, tab: newTable(2, 0, 0, time.Now, nil)}
	defer w.tab.clear()
	step := func(id uint64, pos int) *job {
		return &job{pass: pass{session: id, pos: pos, T: 1, head: true}, done: make(chan result, 1)}
	}
	first := step(1, 0)
	w.run([]*job{first})
	if r := <-first.done; !errors.Is(r.err, errTooLarge) || w.tab.get(1) != nil || eng.released.Load() != 0 {
		t.Fatalf("first 256-row allocation under a 255-byte budget: %+v", r)
	}
	for _, id := range []uint64{1, 2} {
		w.tab.add(id, &fakeSession{e: eng, pos: 256})
	}
	c.cfg.MaxKVBytes = 3*256 + 1 // one expansion plus a token, not two expansions
	a, b := step(1, 256), step(2, 256)
	w.run([]*job{a, b})
	if x, y := <-a.done, <-b.done; x.err != nil || x.batch != 1 || !errors.Is(y.err, errTooLarge) || w.tab.bytes() != 3*256 {
		t.Fatalf("only the first expansion fits: %+v, %+v; %d bytes", x, y, w.tab.bytes())
	}
	c.cfg.MaxKVBytes = 4 * 256 // another step of the first session costs nothing
	a, b = step(1, 257), step(2, 256)
	w.run([]*job{a, b})
	if x, y := <-a.done, <-b.done; x.batch != 2 || y.batch != 2 || w.tab.bytes() != c.cfg.MaxKVBytes {
		t.Fatalf("both steps fit: %+v, %+v; %d bytes", x, y, w.tab.bytes())
	}
}

func TestIdleSweep(t *testing.T) {
	now := time.Unix(1, 0)
	eng := &fakeEngine{}
	c, err := New(Config{Engine: eng, MaxSessions: 2, MaxBatch: 2, SessionIdle: time.Hour})
	if err != nil {
		t.Fatal(err)
	}
	c.now = func() time.Time { return now }
	w := &worker{c: c, tab: newTable(2, 1, time.Hour, c.now, nil)}
	defer w.tab.clear()
	step := func(id uint64, pos int) *job {
		return &job{pass: pass{session: id, pos: pos, T: 1, head: true}, done: make(chan result, 1)}
	}
	live := step(1, 0)
	w.run([]*job{live})
	if r := <-live.done; r.err != nil {
		t.Fatal(r.err)
	}
	now = now.Add(2 * time.Hour)
	next := step(2, 0)
	w.run([]*job{next})
	if r := <-next.done; r.err != nil || w.tab.get(1) != nil || w.tab.get(2) == nil {
		t.Fatalf("idle live session still held: %+v, table %v %v", r, w.tab.get(1), w.tab.get(2))
	}
}

// A pass of a prompt no longer than a window is one, whose rows stay pending: the head then asks for what it gives,
// though nothing reads it, since a quiet request leaves nothing pending.
func TestPromptInWindows(t *testing.T) {
	prompt := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3} // in passes of four
	got, _ := newRing(t, Config{Engine: &fakeEngine{memory: true}, Window: 4}).generate(1, 0, 0, nil, prompt, 3)
	if want := fresh(t, prompt, 3); !slices.Equal(got, want) {
		t.Errorf("a prompt run as windows gives %v, want %v", got, want)
	}
}

// A first stage cuts a prompt to the hold rows only while another session of its consumer is mid-answer. The hold
// starts at 128, loses a quarter after a pass of that many rows that took longer than PromptHold, down to PromptRows,
// and gains one after a pass that took less than three quarters of it; the assigned pass bounds it.
func TestPromptHold(t *testing.T) {
	for _, c := range []struct {
		name       string
		hold       time.Duration
		rows       int
		pass       int
		want, then []int // the passes while the other session answers, and once it has ended
	}{
		{"slow passes", time.Nanosecond, 20, 1000, []int{128, 96, 72, 48, 32, 24, 20, 20}, []int{1000}},
		{"slow passes of many rows", time.Nanosecond, 200, 1000, []int{200, 200}, []int{1000}},
		{"fast passes", time.Hour, 20, 300, []int{128, 160, 200, 256, 300, 300}, []int{300}},
	} {
		eng := &fakeEngine{}
		wc, msgs := bridgedWith(t, Config{Engine: eng, Info: fakeInfo(0, 8), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8, PromptHold: c.hold, PromptRows: c.rows})
		assign := func(id uint64, pass int) {
			wc.Send(&wire.Msg{Assign: &wire.Assign{Session: id, First: true, Succ: "s", Pass: pass}})
			if m, _ := next(t, msgs, 5*time.Second); m == nil || m.Assigned == nil || m.Assigned.Err != "" {
				t.Fatalf("%s: the answer to the assignment of session %d: %+v", c.name, id, m)
			}
		}
		send := func(f wire.Frame) int { // the rows of the pass the frame starts
			t.Helper()
			wc.Send(&wire.Msg{Relay: &wire.Relay{Session: f.Session, Frame: f.Append(nil)}})
			m, _ := next(t, msgs, 5*time.Second)
			if m == nil || m.Relay == nil {
				t.Fatalf("%s: after a frame of session %d at %d: %+v", c.name, f.Session, f.Pos, m)
			}
			out, _ := wire.ParseFrame(m.Relay.Frame)
			return out.T
		}
		tokens := func(id uint64, pos, n int) wire.Frame {
			return wire.Frame{Kind: wire.KindTokens, Session: id, Pos: pos, T: n, Payload: wire.Tokens(make([]int32, n))}
		}
		pos := 0
		passes := func(n int) (got []int) {
			for range n {
				T := send(wire.Frame{Kind: wire.KindNext, Session: 2, Pos: pos})
				got, pos = append(got, T), pos+T
			}
			return got
		}
		assign(2, c.pass)
		if pos = send(tokens(2, 0, 4000)); pos != c.pass {
			t.Errorf("%s: a pass of %d rows while no other session answers, want %d", c.name, pos, c.pass)
		}
		assign(1, 4)
		send(tokens(1, 0, 2))
		send(tokens(1, 2, 1)) // a step: session 1 is mid-answer
		if got := passes(len(c.want)); !slices.Equal(got, c.want) {
			t.Errorf("%s: passes of %v rows while another session answers, want %v", c.name, got, c.want)
		}
		wc.Send(&wire.Msg{End: &wire.End{Session: 1}})
		waitFor(t, "the end of session 1", func() bool { return eng.released.Load() == 1 })
		if got := passes(len(c.then)); !slices.Equal(got, c.then) {
			t.Errorf("%s: passes of %v rows once it ended, want %v", c.name, got, c.then)
		}
	}
}
