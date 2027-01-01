package consumer

import (
	"slices"
	"testing"
	"time"

	"splitmeshai/internal/wire"
)

// run is generate with the passes that ran after the prompt's: of every token's hop records but the first's, the
// positions and sizes.
func (r *ring) run(session uint64, prompt []int32, maxNew int) (ids []int32, after [][2]int) {
	r.t.Helper()
	if a := r.assign(session, 0, 0, nil, maxNew); a.Err != "" || a.Busy {
		r.t.Fatalf("session %d: %+v", session, a)
	}
	r.feed(session, 0, 0, prompt)
	for len(ids) < maxNew {
		m := await(r.t, r.msgs)
		if m.Token == nil || m.Token.Session != session || m.Token.Step != len(ids) {
			r.t.Fatalf("session %d, token %d: %+v", session, len(ids), m)
		}
		if len(ids) > 0 {
			after = append(after, passes(m.Token.Hops)...)
		}
		ids = append(ids, m.Token.ID)
	}
	return ids, after
}

// A head that drafts sends each token it samples with its engine's guesses of the next ones, and what comes round is
// one pass of them: it gives the tokens of a head that sends one token a pass, whether the guesses are right, wrong
// or some of each, since a row that ran a wrong guess leaves nothing behind. Right guesses take a pass for every four
// tokens, wrong ones a pass each. Kept where the bridge says its tokens end, the session continues as a fresh one fed
// all of them does. And a head guesses as well while its consumer is a stage of another session, unless its engine
// takes no windows beside other steps.
func TestDrafts(t *testing.T) {
	prompt := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
	const n = 25
	fresh := func(tokens []int32, n int) []int32 {
		ids, _ := newRing(t, Config{Engine: &fakeEngine{memory: true}}).generate(1, 0, 0, nil, tokens, n)
		return ids
	}
	want := fresh(prompt, n)
	truth := append(slices.Clone(prompt), want...)
	end := len(prompt) + n - 1 // every token but the last sampled one has run
	rest := []int32{want[n-1], 7, 7, 2}
	then := fresh(append(slices.Clone(truth), rest[1:]...), 3)
	for _, c := range []struct {
		name   string
		wrong  func(pos int) bool
		passes int // after the prompt's
	}{
		{"every guess right", nil, 6},
		{"every guess wrong", func(int) bool { return true }, 24},
		{"some wrong", func(pos int) bool { return pos%3 == 0 }, 0},
		{"others wrong", func(pos int) bool { return pos%5 == 2 || pos%7 == 1 }, 0},
	} {
		d := &drafter{fakeEngine: &fakeEngine{memory: true}, truth: truth, wrong: c.wrong}
		r := newRing(t, Config{Engine: d, Window: 4, Draft: 3, KeepSessions: 2})
		got, after := r.run(1, prompt, n)
		if !slices.Equal(got, want) {
			t.Errorf("%s: tokens %v, without guesses %v", c.name, got, want)
		}
		if c.passes > 0 && len(after) != c.passes || len(after) >= n || after[0] != [2]int{len(prompt), 4} {
			t.Errorf("%s: %d passes after the prompt's: %v", c.name, len(after), after)
		}
		r.wc.Send(&wire.Msg{Keep: &wire.Keep{Session: 1, Pos: end}})
		if m := await(t, r.msgs); m.Kept == nil || m.Kept.Err != "" || m.Kept.Pos != end {
			t.Fatalf("%s: kept at %d: %+v", c.name, end, m.Kept)
		}
		if cont, _ := r.generate(1, 1, end, nil, rest, 3); !slices.Equal(cont, then) {
			t.Errorf("%s: continued from its end: %v, a fresh session: %v", c.name, cont, then)
		}
	}

	for _, mix := range []bool{true, false} {
		d := &drafter{fakeEngine: &fakeEngine{memory: true}, truth: truth}
		r := newRing(t, Config{Engine: d, Window: 4, Draft: 3, Mix: mix})
		if a := r.assign(2, 0, 0, nil, 3); a.Err != "" { // another session, which never runs
			t.Fatal(a.Err)
		}
		passes := n - 1 // a token a pass
		if mix {
			passes = 6
		}
		if got, after := r.run(1, prompt, n); !slices.Equal(got, want) || len(after) != passes || mix == (d.asked.Load() == 0) {
			t.Errorf("beside another session, mix %v: %d passes after the prompt's and %d calls for guesses; tokens %v, want %v",
				mix, len(after), d.asked.Load(), got, want)
		}
	}
	// the hold that cuts a prompt beside other sessions never cuts a head's token and its guesses apart
	if c, err := New(Config{Engine: &fakeEngine{}, Info: fakeInfo(0, 24), Window: 4, PromptRows: 1}); err != nil || c.cfg.PromptRows != 4 {
		t.Errorf("a consumer with a window of 4 rows and -prompt-rows 1 holds a prompt to %d rows at least (%v), want 4", c.cfg.PromptRows, err)
	}
	// and none where the path keeps no rows pending, whatever the consumer itself does
	d := &drafter{fakeEngine: &fakeEngine{memory: true}, truth: truth}
	r := newRing(t, Config{Engine: d, Window: 4, Draft: 3})
	r.window = 0
	if got, _ := r.run(1, prompt, n); !slices.Equal(got, want) || d.asked.Load() != 0 {
		t.Errorf("on a path without a window: %d calls for guesses; tokens %v, want %v", d.asked.Load(), got, want)
	}
}

// Sessions whose heads draft at the same time give each the tokens of a session that runs alone without guesses,
// whether a guess is right or wrong: their windows share engine passes, a part of a prompt and single tokens beside
// them, and one draft of the engine guesses for several of them. Beside each other the heads ask for no more guesses
// than DraftBeside says, and with none of those every token goes alone, in passes the sessions share.
func TestDraftsTogether(t *testing.T) {
	const n = 40
	prompts := [][]int32{{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}, {2, 7, 1, 8, 2, 8}, {1, 6, 1, 8, 0, 3, 3, 9, 8, 8, 7, 4, 9}, {5, 7, 7, 2, 1, 5, 6, 6, 4, 9, 0, 1, 5, 3, 2, 8, 6, 0, 6}}
	for _, beside := range []int{3, 1, 0} {
		d := &drafter{fakeEngine: &fakeEngine{memory: true, gate: make(chan struct{})}, wrong: func(pos int) bool { return pos%5 == 2 || pos%7 == 1 }}
		r := newRing(t, Config{Engine: d, Window: 4, Draft: 3, DraftBeside: beside, Mix: true, BatchWait: 100 * time.Millisecond})
		for i, p := range prompts {
			if a := r.assign(uint64(i+1), 0, 0, nil, n-i); a.Err != "" || a.Busy { // budgets that end apart: the last tokens go alone
				t.Fatalf("session %d: %+v", i+1, a)
			}
			r.feed(uint64(i+1), 0, 0, p)
		}
		waitFor(t, "the first pass", func() bool { return d.entered.Load() == 1 })
		waitFor(t, "the other sessions' first passes", func() bool { return len(r.c.jobs) == 3 })
		close(d.gate)
		got := make([][]int32, len(prompts))
		for left := len(prompts); left > 0; {
			m := await(t, r.msgs)
			if m.Token == nil || m.Token.Session < 1 || int(m.Token.Session) > len(prompts) {
				t.Fatalf("after %v: %+v", got, m)
			}
			i := m.Token.Session - 1
			if got[i] = append(got[i], m.Token.ID); len(got[i]) == n-int(i) {
				left--
			}
		}
		for i, p := range prompts {
			if want := fresh(t, p, n-i); !slices.Equal(got[i], want) {
				t.Errorf("%d guesses beside others, session %d: tokens %v, alone and without guesses %v", beside, i+1, got[i], want)
			}
		}
		d.mu.Lock()
		shared, at := 0, 0 // the most windows in one pass
		for _, b := range d.batches {
			windows := 0
			for _, T := range d.rows[at : at+b] {
				if T > 1 {
					windows++
				}
			}
			shared, at = max(shared, windows), at+b
		}
		// every prompt here runs as windows, so each session is mid-answer from its first pass on, and stays so
		if drafts := slices.Max(append(d.drafts, 0)); shared < 2 || d.most != beside || beside > 0 && drafts < 2 {
			t.Errorf("%d guesses beside others: at most %d windows shared a pass, one draft guessed for %d sessions at most, and a head asked for up to %d guesses",
				beside, shared, drafts, d.most)
		}
		d.mu.Unlock()
	}
}

// The rows of the caches that guesses take count against the memory budget as a pass's do: a head whose guesses do
// not fit gets none, and the others of the draft get theirs.
func TestDraftBudget(t *testing.T) {
	d := &drafter{fakeEngine: &fakeEngine{memory: true}}
	c, err := New(Config{Engine: d, Info: fakeInfo(0, 24), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8, MaxKVBytes: 12, Window: 4, Draft: 3})
	if err != nil {
		t.Fatal(err)
	}
	w := &worker{c: c, tab: newTable(8, 0, 0, time.Now, nil)}
	run := func(jobs ...*job) {
		for _, j := range jobs {
			j.done = make(chan result, 1)
		}
		w.run(jobs)
	}
	var drafts []*Draft
	var jobs []*job
	for id := uint64(1); id <= 2; id++ { // two sessions of four positions: 8 of the 12 bytes
		run(&job{pass: pass{session: id, T: 4, tokens: make([]int32, 4)}})
		drafts = append(drafts, &Draft{Pos: 4, Token: 1, N: 3})
		jobs = append(jobs, &job{pass: pass{session: id}, draft: drafts[id-1]})
	}
	if run(jobs...); len(drafts[0].IDs) != 3 || drafts[1].IDs != nil || drafts[1].Err != nil || d.asked.Load() != 1 {
		t.Errorf("with room for one session's guesses: %v and %v (%v) from %d sessions drafted, want three for the first alone",
			drafts[0].IDs, drafts[1].IDs, drafts[1].Err, d.asked.Load())
	}
}

// A stage whose last pass was a window goes on from wherever in it the next frame starts: what it then hands on is
// what a stage that only ever ran the rows before that does. A copy of the window's own frame is dropped as any copy.
func TestStageWindow(t *testing.T) {
	stage := func(session uint64) (*wire.Conn, func(pos, T int) []float32) {
		wc, msgs := bridgedWith(t, Config{Engine: &fakeEngine{memory: true}, Info: fakeInfo(8, 16), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8, Window: 4})
		wc.Send(&wire.Msg{Assign: &wire.Assign{Session: session, Index: 1, Pred: "p", Succ: "s", Pass: 4, Window: 4}})
		if m := await(t, msgs); m.Assigned == nil || m.Assigned.Err != "" {
			t.Fatalf("the answer to the assignment: %+v", m)
		}
		return wc, func(pos, T int) []float32 {
			t.Helper()
			m, _ := next(t, msgs, 5*time.Second)
			if m == nil || m.Relay == nil {
				t.Fatalf("at position %d: %+v", pos, m)
			}
			f, err := wire.ParseFrame(m.Relay.Frame)
			if err != nil || f.Kind != wire.KindHidden || f.Pos != pos || f.T != T {
				t.Fatalf("a frame of %d rows at %d, want %d at %d (%v)", f.T, f.Pos, T, pos, err)
			}
			return wire.FloatsOf(f.Payload)
		}
	}
	wc, out := stage(7)
	wc.Send(hidden(7, 0, 1, 2, 3))
	out(0, 3)
	wc.Send(hidden(7, 0, 1, 2, 3)) // the same frame again: nothing comes of it
	wc.Send(hidden(7, 1, 9, 9))    // only the first row counted
	out(1, 2)
	wc.Send(hidden(7, 2, 5)) // and of those the first
	got := out(2, 1)
	wc.Send(hidden(7, 1, 4)) // behind a pass of one row there is no way back: a late copy
	wc.Send(hidden(7, 3, 6))
	got = append(got, out(3, 1)...)

	one, outOne := stage(8)
	var want []float32
	for pos, row := range []float32{1, 9, 5, 6} {
		one.Send(hidden(8, pos, row))
		if v := outOne(pos, 1); pos >= 2 {
			want = append(want, v...)
		}
	}
	if !slices.Equal(got, want) {
		t.Errorf("after two windows cut short: %v, a stage that ran the kept rows only: %v", got, want)
	}
}

// A head that is not the first stage gets the session's tokens from its bridge, and its engine those of each pass's
// rows, the ones it sampled and guessed itself among them: the frame it sends the first stage is the token with the
// guesses, and the window that comes round gets a pick for every row.
func TestHeadTokens(t *testing.T) {
	truth := make([]int32, 40)
	for i := range truth {
		truth[i] = int32(60 + i%20)
	}
	d := &drafter{fakeEngine: &fakeEngine{memory: true}, truth: truth}
	wc, msgs := bridgedWith(t, Config{Engine: d, Info: fakeInfo(16, 24), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8, Window: 4, Draft: 3})
	wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 7, Index: 2, Pred: "p", Succ: "s", Head: true, Pass: 4, Window: 4, Sampling: &wire.Sampling{MaxNew: 9}}})
	if m := await(t, msgs); m.Assigned == nil || m.Assigned.Err != "" {
		t.Fatalf("the answer to the assignment: %+v", m)
	}
	last := func(pos int, rows ...float32) *wire.Msg { // the frame that ends a prompt, or carries a token
		m := hidden(7, pos, rows...)
		f, _ := wire.ParseFrame(m.Relay.Frame)
		f.Last = true
		m.Relay.Frame = f.Append(nil)
		return m
	}
	prompt := wire.Frame{Kind: wire.KindTokens, Session: 7, T: 3, Payload: wire.Tokens([]int32{3, 1, 4})}
	wc.Send(&wire.Msg{Relay: &wire.Relay{Session: 7, Frame: prompt.Append(nil)}}) // from the bridge
	wc.Send(last(0, 1, 2, 3))
	sent := func(pos int) []int32 { // the tokens reported, then the frame to the first stage
		t.Helper()
		var reported []int32
		for {
			m := await(t, msgs)
			if m.Token != nil {
				reported = append(reported, m.Token.ID)
				continue
			}
			if m.Relay == nil || m.To != "s" {
				t.Fatalf("after %d tokens: %+v", len(reported), m)
			}
			f, err := wire.ParseFrame(m.Relay.Frame)
			ids := wire.TokensOf(f.Payload)
			if err != nil || f.Kind != wire.KindTokens || f.Pos != pos || f.T != len(ids) || ids[0] != reported[len(reported)-1] {
				t.Fatalf("the frame to the first stage: %+v with %v after tokens %v, want it at %d (%v)", f, ids, reported, pos, err)
			}
			return ids
		}
	}
	frame := sent(3)
	if want := append(frame[:1:1], truth[4:7]...); !slices.Equal(frame, want) {
		t.Fatalf("the head sent %v, want its token and the engine's guesses %v", frame, want)
	}
	wc.Send(last(3, 5, 6, 7, 8)) // the window, as the stages before made it
	next := sent(4)              // its first row's pick is not what the row after ran
	d.mu.Lock()
	ids := slices.Clone(d.ids)
	d.mu.Unlock()
	if len(ids) != 2 || !slices.Equal(ids[0], []int32{3, 1, 4}) || !slices.Equal(ids[1], frame) {
		t.Errorf("the engine was told its rows' tokens are %v, want the prompt's and then %v", ids, frame)
	}
	if want := append(next[:1:1], truth[5:8]...); !slices.Equal(next, want) {
		t.Errorf("after a window whose first guess was wrong the head sent %v, want %v", next, want)
	}
}

// A head with Config.Lookup guesses from the session's own tokens, without its engine: what followed where its last
// ones stood before. The prompt here holds every token once, each before another than follows it in the answer, so
// the first guesses are wrong, and the answer repeats itself every eleven tokens, so the later ones are right. Wrong
// guesses cost their rows and nothing else, right ones take a pass for every eight tokens, and the tokens are those
// of a head that sends one a pass. Kept where its tokens end, the session continues as a fresh one fed all of them.
// An engine that drafts is asked where the tokens hold no run of LookupSure, which is longer by default: its own
// guesses are the better ones after a short run. A path that keeps no rows pending gets no guesses.
func TestLookup(t *testing.T) {
	prompt := make([]int32, 89)
	for i := range prompt {
		prompt[i] = int32(i)
	}
	const n = 60
	want := fresh(t, prompt, n)
	r := newRing(t, Config{Engine: &fakeEngine{memory: true}, Window: 8, Pass: 8, Lookup: 7, LookupMin: 1, KeepSessions: 2})
	got, after := r.run(1, prompt, n)
	if !slices.Equal(got, want) {
		t.Fatalf("tokens %v, without guesses %v", got, want)
	}
	wrong, right := 0, 0 // windows that gave one token, and eight
	for i, p := range after[:len(after)-1] {
		switch next := after[i+1][0]; {
		case p[1] > 1 && next == p[0]+1:
			wrong++
		case p[1] == 8 && next == p[0]+8:
			right++
		}
	}
	if wrong < 3 || right < 3 || len(after) > n/2 {
		t.Errorf("%d passes after the prompt's, %d windows of wrong guesses and %d of eight right tokens: %v", len(after), wrong, right, after)
	}
	end := len(prompt) + n - 1
	rest := []int32{want[n-1], 7, 7, 2}
	r.wc.Send(&wire.Msg{Keep: &wire.Keep{Session: 1, Pos: end}})
	if m := await(t, r.msgs); m.Kept == nil || m.Kept.Err != "" || m.Kept.Pos != end {
		t.Fatalf("kept at %d: %+v", end, m.Kept)
	}
	then := fresh(t, slices.Concat(prompt, want, rest[1:]), 3)
	if cont, _ := r.generate(1, 1, end, nil, rest, 3); !slices.Equal(cont, then) {
		t.Errorf("continued from its end: %v, a fresh session: %v", cont, then)
	}

	// With an engine that drafts: its guesses until the answer has repeated three tokens, which is four windows of four,
	// and for longer until it has repeated the sixteen of the default.
	d := &drafter{fakeEngine: &fakeEngine{memory: true}}
	r = newRing(t, Config{Engine: d, Window: 8, Pass: 8, Draft: 3, Lookup: 7, LookupSure: 3})
	if got, after := r.run(1, prompt, n); !slices.Equal(got, want) || d.asked.Load() < 1 || d.asked.Load() > 5 || len(after) > n/4 {
		t.Errorf("beside an engine that drafts: it was asked %d times, %d passes after the prompt's; tokens %v, want %v", d.asked.Load(), len(after), got, want)
	}
	few := d.asked.Load()
	d = &drafter{fakeEngine: &fakeEngine{memory: true}}
	r = newRing(t, Config{Engine: d, Window: 8, Pass: 8, Draft: 3, Lookup: 7, LookupMin: 1})
	if got, after := r.run(1, prompt, n); !slices.Equal(got, want) || d.asked.Load() <= few || len(after) > n/3 || int(d.asked.Load()) >= len(after) {
		t.Errorf("with the default run before an engine's guesses: it was asked %d times, %d with a run of three, in %d passes after the prompt's; tokens %v, want %v",
			d.asked.Load(), few, len(after), got, want)
	}
	r = newRing(t, Config{Engine: &fakeEngine{memory: true}, Window: 8, Pass: 8, Lookup: 7, LookupMin: 1})
	r.window = 0
	if got, after := r.run(1, prompt, n); !slices.Equal(got, want) || len(after) != n-1 {
		t.Errorf("on a path without a window: %d passes after the prompt's; tokens %v, want %v", len(after), got, want)
	}
}

// Beside other sessions that are mid-answer the engine guesses no more tokens than DraftBeside says, and lookup no
// more than the engine then, none where no engine guesses: their steps run as many rows as the longest window of the
// pass they share. Alone each makes its own count.
func TestLookupBeside(t *testing.T) {
	for _, c := range []struct {
		eng        Engine
		others     int32
		beside     int
		head, look int
	}{
		{&fakeEngine{}, 0, 1, 0, 7},
		{&fakeEngine{}, 1, 1, 0, 0},
		{&drafter{fakeEngine: &fakeEngine{}}, 0, 1, 3, 7},
		{&drafter{fakeEngine: &fakeEngine{}}, 1, 1, 1, 1},
		{&drafter{fakeEngine: &fakeEngine{}}, 1, 5, 3, 3},
		{&drafter{fakeEngine: &fakeEngine{}}, 1, 0, 0, 0},
	} {
		cons, err := New(Config{Engine: c.eng, Info: fakeInfo(0, 24), MaxPos: 1 << 16, Window: 8, Pass: 8, Draft: 3, DraftBeside: c.beside, Lookup: 7, Mix: true})
		if err != nil {
			t.Fatal(err)
		}
		st := newStage(cons, nil, wire.Assign{First: true, Head: true, Pass: 8, Window: 8, Sampling: &wire.Sampling{MaxNew: 100}})
		cons.answering.Store(c.others)
		if head, look, more := st.drafts(10); head != c.head || look != c.look || more != 0 {
			t.Errorf("beside %d sessions mid-answer with DraftBeside %d, engine %T: %d guesses of the engine's and %d looked up, want %d and %d",
				c.others, c.beside, c.eng, head, look, c.head, c.look)
		}
	}
	// A window of further guesses behind the first: on a path that takes one, alone, as many rows as the first has, and
	// no more than the tokens left to generate hold.
	for _, c := range []struct {
		spec, ahead int
		others      int32
		maxNew      int
		more        int
	}{{1, 1, 0, 100, 8}, {0, 1, 0, 100, 0}, {1, 0, 0, 100, 0}, {1, 1, 1, 100, 0}, {1, 1, 0, 13, 5}, {1, 1, 0, 10, 2}, {1, 1, 0, 9, 0}, {1, 1, 0, 5, 0}} {
		cons, err := New(Config{Engine: &fakeEngine{}, Info: fakeInfo(16, 24), MaxPos: 1 << 16, Window: 8, Lookup: 7, DraftAhead: c.ahead, Mix: true})
		if err != nil {
			t.Fatal(err)
		}
		st := newStage(cons, nil, wire.Assign{Head: true, Pass: 8, Window: 8, Spec: c.spec, Sampling: &wire.Sampling{MaxNew: c.maxNew}})
		cons.answering.Store(c.others)
		if _, look, more := st.drafts(10); more != c.more || look != min(7, c.maxNew-1)*(1-int(c.others)) {
			t.Errorf("spec %d, ahead %d, beside %d sessions, %d tokens left: %d guesses looked up and %d behind them, want %d behind", c.spec, c.ahead,
				c.others, c.maxNew, look, more, c.more)
		}
	}
}

// The session's log line counts lookup's guesses apart from all of them, and the time of drafting over the engine's
// windows alone: logs/flash-next/phase4/gates.py reads it.
func TestDraftedLine(t *testing.T) {
	st := &stage{windows: 4, lwins: 1, draftNs: 6 * time.Millisecond}
	st.tried, st.right = [maxDrafts]int{4, 4, 4, 1}, [maxDrafts]int{3, 2, 1, 1}
	st.ltried, st.lright = [maxDrafts]int{1, 1, 1, 1}, [maxDrafts]int{1, 1, 1, 1}
	want := ": 7 of 13 drafts in 4 windows were right (by place: 75% 50% 25% 100%), 2.75 tokens a window, 2.0 ms of drafting a window" +
		"; of them lookup's: 4 of 4 in 1 windows (by place: 100% 100% 100% 100%)"
	if got := st.drafted(); got != want {
		t.Errorf("the line:\n%s\nwant:\n%s", got, want)
	}
	st.aheads, st.alost = 3, 1
	if got := st.drafted(); got != want+"; 3 windows sent ahead, 1 of them taken back" {
		t.Errorf("the line with windows ahead:\n%s", got)
	}
	st.aheads, st.alost = 0, 0
	st.lwins, st.ltried, st.lright = 0, [maxDrafts]int{}, [maxDrafts]int{}
	if got, want := st.drafted(), ": 7 of 13 drafts in 4 windows were right (by place: 75% 50% 25% 100%), 2.75 tokens a window, 1.5 ms of drafting a window"; got != want {
		t.Errorf("without lookup's guesses:\n%s\nwant:\n%s", got, want)
	}
}

// A head behind other stages looks its guesses up in the tokens its bridge sent it and the ones it sampled since, less
// the guesses of a window that were wrong; and its engine is told those tokens for the rows it runs, as ever.
func TestLookupHead(t *testing.T) {
	d := &drafter{fakeEngine: &fakeEngine{memory: true}}
	wc, msgs := bridgedWith(t, Config{Engine: d, Info: fakeInfo(16, 24), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8, Window: 4, Lookup: 3, LookupMin: 1})
	wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 7, Index: 2, Pred: "p", Succ: "s", Head: true, Pass: 4, Window: 4, Sampling: &wire.Sampling{MaxNew: 9}}})
	if m := await(t, msgs); m.Assigned == nil || m.Assigned.Err != "" {
		t.Fatalf("the answer to the assignment: %+v", m)
	}
	frame := func(pos int) []int32 { // the frame to the first stage, behind the tokens reported
		t.Helper()
		for {
			m := await(t, msgs)
			if m.Token != nil {
				continue
			}
			f, err := wire.ParseFrame(m.Relay.Frame)
			if err != nil || f.Kind != wire.KindTokens || f.Pos != pos {
				t.Fatalf("the frame to the first stage: %+v, want tokens at %d (%v)", f, pos, err)
			}
			return wire.TokensOf(f.Payload)
		}
	}
	last := func(pos int, rows ...float32) *wire.Msg {
		m := hidden(7, pos, rows...)
		f, _ := wire.ParseFrame(m.Relay.Frame)
		f.Last = true
		m.Relay.Frame = f.Append(nil)
		return m
	}
	// The rows 1, 2, 3 make the engine's candidate 34, which the prompt holds before 70 and 66; the row 5 after them
	// makes it 66, which is not the 70 that was guessed, and which the prompt holds before the 34 just sampled: two
	// tokens back, so the guesses go on in turn.
	prompt := wire.Frame{Kind: wire.KindTokens, Session: 7, T: 3, Payload: wire.Tokens([]int32{34, 70, 66})}
	wc.Send(&wire.Msg{Relay: &wire.Relay{Session: 7, Frame: prompt.Append(nil)}})
	wc.Send(last(0, 1, 2, 3))
	first := frame(3)
	if want := []int32{34, 70, 66, 34}; !slices.Equal(first, want) {
		t.Fatalf("the head sent %v, want its token and what followed it in the prompt, %v", first, want)
	}
	wc.Send(last(3, 5, 6, 7, 8))
	second := frame(4)
	if want := []int32{66, 34, 66, 34}; !slices.Equal(second, want) {
		t.Fatalf("after a window whose first guess was wrong the head sent %v, want %v", second, want)
	}
	wc.Send(last(4, 9, 9, 9, 9))
	frame(5)
	d.mu.Lock()
	defer d.mu.Unlock()
	if want := [][]int32{{34, 70, 66}, first, second}; !slices.EqualFunc(d.ids, want, func(a, b []int32) bool { return slices.Equal(a, b) }) || d.asked.Load() != 0 {
		t.Errorf("the engine was told its rows' tokens are %v, want %v; it was asked for guesses %d times, want never", d.ids, want, d.asked.Load())
	}
}
