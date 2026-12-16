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
// all of them does. And a head that runs another session makes no guesses.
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

	d := &drafter{fakeEngine: &fakeEngine{memory: true}, truth: truth}
	r := newRing(t, Config{Engine: d, Window: 4, Draft: 3})
	if a := r.assign(2, 0, 0, nil, 3); a.Err != "" { // another session, which never runs
		t.Fatal(a.Err)
	}
	if got, after := r.run(1, prompt, n); !slices.Equal(got, want) || len(after) != n-1 || d.asked.Load() != 0 {
		t.Errorf("beside another session: %d passes after the prompt's and %d calls for guesses; tokens %v, want %v", len(after), d.asked.Load(), got, want)
	}
	// and none where the path keeps no rows pending, whatever the consumer itself does
	d = &drafter{fakeEngine: &fakeEngine{memory: true}, truth: truth}
	r = newRing(t, Config{Engine: d, Window: 4, Draft: 3})
	r.window = 0
	if got, _ := r.run(1, prompt, n); !slices.Equal(got, want) || d.asked.Load() != 0 {
		t.Errorf("on a path without a window: %d calls for guesses; tokens %v, want %v", d.asked.Load(), got, want)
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
