package consumer

import (
	"slices"
	"strings"
	"testing"
	"time"

	"splitmeshai/internal/wire"
)

// A first stage of several consumers runs the passes of a prompt one behind the other while fewer than Assign.Ahead
// wait for the head's next. A next makes room for as many passes as it answers, a copy of one for none, and the head's
// token says that every pass has been round. What the stage has under way counts for its consumer, and no longer once
// the session is over.
func TestAhead(t *testing.T) {
	c, wc, msgs := bridgedC(t, Config{Engine: &fakeEngine{}, Info: fakeInfo(0, 8), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8})
	wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 7, Pred: "h", Succ: "s", First: true, Pass: 2, Ahead: 3}})
	if m := await(t, msgs); m.Assigned == nil || m.Assigned.Err != "" {
		t.Fatalf("the answer to the assignment: %+v", m)
	}
	tokens := func(from string, pos int, ids ...int32) *wire.Msg {
		f := wire.Frame{Kind: wire.KindTokens, Session: 7, Pos: pos, T: len(ids), Payload: wire.Tokens(ids)}
		return &wire.Msg{From: from, Relay: &wire.Relay{Session: 7, Frame: f.Append(nil)}}
	}
	went := func(pos int) *wire.Msg { // the head's next: the passes up to pos have been round
		f := wire.Frame{Kind: wire.KindNext, Session: 7, Pos: pos}
		return &wire.Msg{From: "h", Relay: &wire.Relay{Session: 7, Frame: f.Append(nil)}}
	}
	size := map[int]int{} // the bytes of the frame of each pass, by where it ends
	out := func(pos, T int, last bool) {
		t.Helper()
		m, _ := next(t, msgs, 5*time.Second)
		if m == nil || m.Relay == nil || m.To != "s" {
			t.Fatalf("at position %d: %+v", pos, m)
		}
		f, err := wire.ParseFrame(m.Relay.Frame)
		if err != nil || f.Kind != wire.KindHidden || f.Pos != pos || f.T != T || f.Last != last || len(f.Hops) != 1 || int(f.Hops[0].Pos) != pos {
			t.Fatalf("a frame of %d rows at %d (last %v, %v), want %d at %d (last %v)", f.T, f.Pos, f.Last, err, T, pos, last)
		}
		size[pos+T] = len(m.Relay.Frame)
	}
	quiet := func(what string, under ...int) { // nothing more comes, and the passes that end at under count as under way
		t.Helper()
		if m, _ := next(t, msgs, 100*time.Millisecond); m != nil {
			t.Fatalf("%s: %+v", what, m)
		}
		want := 0
		for _, end := range under {
			want += size[end]
		}
		if n := c.flying.Load(); n != int64(want) || want == 0 {
			t.Fatalf("%s: %d bytes under way, want %d, of the passes that end at %v", what, n, want, under)
		}
	}
	wc.Send(tokens("", 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)) // the prompt, from the bridge: six passes
	out(0, 2, false)
	out(2, 2, false)
	out(4, 2, false)
	quiet("with three passes under way", 2, 4, 6)
	wc.Send(went(2))
	out(6, 2, false)
	wc.Send(went(2)) // its copy, as when it came both ways
	quiet("after a copy of the head's next", 4, 6, 8)
	wc.Send(went(6)) // two passes at once, as when the next before it is still on its way
	out(8, 2, false)
	out(10, 1, true)
	wc.Send(went(4)) // which comes late
	quiet("with no tokens left", 8, 10, 11)
	wc.Send(tokens("h", 11, 42)) // the head's token
	out(11, 1, true)
	quiet("after the head's token", 12)
	wc.Send(went(20)) // of a pass this stage never ran
	if m := await(t, msgs); m.Fail == nil || m.Fail.Session != 7 {
		t.Fatalf("after a next past the stage's position: %+v", m)
	}
	for start := time.Now(); c.flying.Load() != 0; time.Sleep(time.Millisecond) {
		if time.Since(start) > 5*time.Second {
			t.Fatalf("%d bytes still count as under way after the session failed", c.flying.Load())
		}
	}
}

// With Assign.Ahead at 0 or 1 a first stage runs one pass at a time, each on the head's next, as before; and what one
// session has under way never keeps another from its first pass.
// While another session of the consumer is mid-answer, a first stage with passes to run ahead waits for the head's
// next after each, as with one pass under way, and goes ahead again when that session is done; with -prompt-hold 0 it
// never waits for it.
func TestAheadBeside(t *testing.T) {
	for _, hold := range []time.Duration{70 * time.Millisecond, 0} {
		c, wc, msgs := bridgedC(t, Config{Engine: &fakeEngine{}, Info: fakeInfo(0, 8), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8, PromptHold: hold})
		wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 7, Pred: "h", Succ: "s", First: true, Pass: 2, Ahead: 3}})
		if m := await(t, msgs); m.Assigned == nil || m.Assigned.Err != "" {
			t.Fatalf("the answer to the assignment: %+v", m)
		}
		frame := func(kind wire.Kind, pos int, ids ...int32) *wire.Msg {
			f := wire.Frame{Kind: kind, Session: 7, Pos: pos, T: len(ids), Payload: wire.Tokens(ids)}
			return &wire.Msg{From: "h", Relay: &wire.Relay{Session: 7, Frame: f.Append(nil)}}
		}
		out := func(pos int) {
			t.Helper()
			m, _ := next(t, msgs, 5*time.Second)
			if m == nil || m.Relay == nil {
				t.Fatalf("hold %v: no frame at position %d: %+v", hold, pos, m)
			}
			if f, err := wire.ParseFrame(m.Relay.Frame); err != nil || f.Kind != wire.KindHidden || f.Pos != pos {
				t.Fatalf("hold %v: a frame at %d (%v), want one at %d", hold, f.Pos, err, pos)
			}
		}
		quiet := func(what string) {
			t.Helper()
			if m, _ := next(t, msgs, 100*time.Millisecond); m != nil {
				t.Fatalf("hold %v, %s: %+v", hold, what, m)
			}
		}
		c.answering.Store(1) // another session's stage here is mid-answer
		wc.Send(frame(wire.KindTokens, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14))
		out(0)
		if hold == 0 {
			out(2)
			out(4)
			quiet("three passes under way")
			c.answering.Store(0)
			continue
		}
		quiet("beside an answer, before the head's next")
		wc.Send(frame(wire.KindNext, 2))
		out(2)
		quiet("beside an answer, after one next")
		c.answering.Store(0) // the answer is done: the next pass the head asks for is followed by two more
		wc.Send(frame(wire.KindNext, 4))
		out(4)
		out(6)
		out(8)
		quiet("three passes under way")
		c.answering.Store(1) // an answer begins with three under way: they come round, and only then the next pass starts
		wc.Send(frame(wire.KindNext, 6))
		wc.Send(frame(wire.KindNext, 8))
		quiet("beside an answer, with one of three still under way")
		wc.Send(frame(wire.KindNext, 10))
		out(10)
		quiet("beside an answer, one at a time again")
		c.answering.Store(0)
	}
}

func TestAheadOne(t *testing.T) {
	one := int64((&wire.Frame{Kind: wire.KindHidden, T: 1, Payload: make([]byte, 4*fakeHidden), Hops: make([]wire.HopRec, 1)}).Size())
	c, wc, msgs := bridgedC(t, Config{Engine: &fakeEngine{}, Info: fakeInfo(0, 8), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8, MaxFlying: 5 * one})
	frames := func(session uint64, n int) (pos []int) {
		t.Helper()
		for len(pos) < n {
			m, _ := next(t, msgs, 5*time.Second)
			if m == nil || m.Relay == nil {
				t.Fatalf("session %d: %d frames, then %+v", session, len(pos), m)
			}
			f, err := wire.ParseFrame(m.Relay.Frame)
			if err != nil || f.Session != session || f.Kind != wire.KindHidden {
				t.Fatalf("session %d: frame %+v, %v", session, f, err)
			}
			pos = append(pos, f.Pos)
		}
		if m, _ := next(t, msgs, 100*time.Millisecond); m != nil {
			t.Fatalf("session %d: more than %d frames: %+v", session, n, m)
		}
		return pos
	}
	feed := func(session uint64, n int) {
		f := wire.Frame{Kind: wire.KindTokens, Session: session, T: n, Payload: wire.Tokens(make([]int32, n))}
		wc.Send(&wire.Msg{Relay: &wire.Relay{Session: session, Frame: f.Append(nil)}})
	}
	for session, ahead := range map[uint64]int{1: 0, 2: 1} {
		wc.Send(&wire.Msg{Assign: &wire.Assign{Session: session, Pred: "h", Succ: "s", First: true, Pass: 2, Ahead: ahead}})
		if m := await(t, msgs); m.Assigned == nil || m.Assigned.Err != "" {
			t.Fatalf("the answer to the assignment: %+v", m)
		}
		feed(session, 6)
		if pos := frames(session, 1); pos[0] != 0 {
			t.Fatalf("session %d: its first pass at %v", session, pos)
		}
		for _, at := range []int{2, 4} {
			f := wire.Frame{Kind: wire.KindNext, Session: session, Pos: at}
			wc.Send(&wire.Msg{From: "h", Relay: &wire.Relay{Session: session, Frame: f.Append(nil)}})
			if pos := frames(session, 1); pos[0] != at {
				t.Fatalf("session %d: after the next at %d a pass at %v", session, at, pos)
			}
		}
	}
	idle := func(what string) {
		t.Helper()
		for start := time.Now(); c.flying.Load() != 0; time.Sleep(time.Millisecond) {
			if time.Since(start) > 5*time.Second {
				t.Fatalf("%s: %d bytes still count as under way", what, c.flying.Load())
			}
		}
	}
	for _, session := range []uint64{1, 2} {
		wc.Send(&wire.Msg{End: &wire.End{Session: session}})
	}
	idle("after the sessions ended")
	// Session 3 takes what the consumer's first stages may have under way together, which is counted in bytes: five
	// frames here. Session 4 still runs its first pass, and then one at a time.
	wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 3, Pred: "h", Succ: "s", First: true, Pass: 1, Ahead: wire.MaxAhead}})
	await(t, msgs)
	feed(3, 12)
	if pos := frames(3, 5); !slices.Equal(pos, []int{0, 1, 2, 3, 4}) || c.flying.Load() != 5*one {
		t.Fatalf("session 3: passes at %v, %d bytes under way, want %d", pos, c.flying.Load(), 5*one)
	}
	wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 4, Pred: "h", Succ: "s", First: true, Pass: 1, Ahead: wire.MaxAhead}})
	await(t, msgs)
	feed(4, 4)
	if pos := frames(4, 1); pos[0] != 0 {
		t.Fatalf("session 4: its first pass at %v", pos)
	}
	f := wire.Frame{Kind: wire.KindNext, Session: 4, Pos: 1}
	wc.Send(&wire.Msg{From: "h", Relay: &wire.Relay{Session: 4, Frame: f.Append(nil)}})
	if pos := frames(4, 1); pos[0] != 1 {
		t.Fatalf("session 4: after the head's next a pass at %v", pos)
	}
}

// Frames that reach a stage out of order, as a small pass over a link overtakes a large one on the relay, run in the
// order of their positions: the stage hands on what it does when they come in order.
func TestEarly(t *testing.T) {
	wc, msgs := bridgedWith(t, Config{Engine: &fakeEngine{memory: true}, Info: fakeInfo(8, 16), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8})
	passes := []*struct {
		pos  int
		rows []float32
	}{{0, []float32{3, 1}}, {2, []float32{4, 1}}, {4, []float32{5}}, {5, []float32{9, 2, 6}}}
	run := func(session uint64, order ...int) (got [][]float32) {
		t.Helper()
		wc.Send(&wire.Msg{Assign: &wire.Assign{Session: session, Index: 1, Pred: "p", Succ: "s", Pass: 4}})
		if m := await(t, msgs); m.Assigned == nil || m.Assigned.Err != "" {
			t.Fatalf("the answer to the assignment: %+v", m)
		}
		for _, i := range order {
			wc.Send(hidden(session, passes[i].pos, passes[i].rows...))
		}
		for _, p := range passes {
			m, _ := next(t, msgs, 5*time.Second)
			if m == nil || m.Relay == nil {
				t.Fatalf("session %d at position %d: %+v", session, p.pos, m)
			}
			f, err := wire.ParseFrame(m.Relay.Frame)
			if err != nil || f.Pos != p.pos || f.T != len(p.rows) {
				t.Fatalf("session %d: a frame of %d rows at %d, want %d at %d (%v)", session, f.T, f.Pos, len(p.rows), p.pos, err)
			}
			got = append(got, wire.FloatsOf(f.Payload))
		}
		return got
	}
	want := run(1, 0, 1, 2, 3)
	for session, order := range [][]int{{3, 2, 1, 0}, {1, 0, 3, 2}, {2, 3, 0, 0, 1, 3}} {
		if got := run(uint64(2+session), order...); !slices.EqualFunc(got, want, slices.Equal[[]float32]) {
			t.Errorf("frames in the order %v: %v, in the order of their positions: %v", order, got, want)
		}
	}
}

// A window of which the head kept only some rows is under way no longer than one it kept whole: its token says that
// every pass has been round, also where the stage goes back behind the end of its last one. So what a session's steps
// leave under way is one frame, whatever its head guessed.
func TestAheadWindows(t *testing.T) {
	c, wc, msgs := bridgedC(t, Config{Engine: &fakeEngine{memory: true}, Info: fakeInfo(0, 8), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8, Window: 4})
	wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 7, Pred: "h", Succ: "s", First: true, Pass: 8, Window: 4, Ahead: 3}})
	if m := await(t, msgs); m.Assigned == nil || m.Assigned.Err != "" {
		t.Fatalf("the answer to the assignment: %+v", m)
	}
	step := func(from string, pos int, ids ...int32) { // a frame of tokens, the pass it makes, and what is under way after it
		t.Helper()
		f := wire.Frame{Kind: wire.KindTokens, Session: 7, Pos: pos, T: len(ids), Payload: wire.Tokens(ids)}
		wc.Send(&wire.Msg{From: from, Relay: &wire.Relay{Session: 7, Frame: f.Append(nil)}})
		m, _ := next(t, msgs, 5*time.Second)
		if m == nil || m.Relay == nil {
			t.Fatalf("at position %d: %+v", pos, m)
		}
		if out, err := wire.ParseFrame(m.Relay.Frame); err != nil || out.Pos != pos || out.T != len(ids) {
			t.Fatalf("a frame of %d rows at %d, want %d at %d (%v)", out.T, out.Pos, len(ids), pos, err)
		}
		if n := c.flying.Load(); n != int64(len(m.Relay.Frame)) {
			t.Fatalf("after the pass at %d: %d bytes under way, and its frame has %d", pos, n, len(m.Relay.Frame))
		}
	}
	step("", 0, 3, 1, 4, 1, 5) // the prompt
	step("h", 5, 9, 2, 6, 5)   // a token and three guesses
	step("h", 6, 3, 5, 8, 9)   // of which none was right
	step("h", 9, 7, 9, 3, 2)   // then two
	step("h", 13, 3)           // then all, and a token without guesses
	step("h", 14, 8, 4, 6)
	step("h", 15, 2, 6)
}

// A stage before the head runs a window that comes ahead of the one before it being settled, from a state it saved,
// and follows the head's turns. The first frame of the next turn says that the rows from its position on never
// counted: rows of the window ahead, which are dropped as ever, or of the window before it, for which the saved state
// comes back. Frames of a turn gone by are dropped, a window ahead of a turn whose first frame is still to come waits
// for it, and a frame that names a row the head cannot mean is dropped. Whatever came, the stage hands on what one does
// that only ever ran the rows the head kept.
func TestStageAhead(t *testing.T) {
	eng := &fakeEngine{memory: true}
	wc, msgs := bridgedWith(t, Config{Engine: eng, Info: fakeInfo(8, 16), MaxSessions: 64, MaxPos: 1 << 16, MaxBatch: 8, Window: 4, DraftAhead: 1})
	type fr struct {
		pos   int
		turn  uint8
		ahead bool
		rows  []float32
	}
	session := uint64(0)
	// run has a new session's stage take the frames, and returns what it handed on last for each position, and the
	// frames it handed on.
	run := func(frames ...fr) (map[int]float32, []wire.Frame) {
		t.Helper()
		session++
		wc.Send(&wire.Msg{Assign: &wire.Assign{Session: session, Index: 1, Pred: "p", Succ: "s", Pass: 8, Window: 4}})
		if m := await(t, msgs); m.Assigned == nil || m.Assigned.Err != "" {
			t.Fatalf("the answer to the assignment: %+v", m)
		}
		at, outs := map[int]float32{}, []wire.Frame(nil)
		take := func(wait time.Duration) bool { // the next frame the stage hands on, if one comes
			m, _ := next(t, msgs, wait)
			if m == nil {
				return false
			}
			if m.Relay == nil {
				t.Fatalf("session %d: %+v (%v)", session, m, m.Fail)
			}
			f, err := wire.ParseFrame(m.Relay.Frame)
			if err != nil {
				t.Fatal(err)
			}
			for pos := range at { // what it hands on at a position takes back what it handed on from there on
				if pos >= f.Pos {
					delete(at, pos)
				}
			}
			for i, v := range wire.FloatsOf(f.Payload) {
				if i%fakeHidden == 0 {
					at[f.Pos+i/fakeHidden] = v
				}
			}
			outs = append(outs, f)
			return true
		}
		for i, f := range frames {
			m := hidden(session, f.pos, f.rows...)
			w, _ := wire.ParseFrame(m.Relay.Frame)
			w.Turn, w.Ahead = f.turn, f.ahead
			m.Relay.Frame = w.Append(nil)
			wc.Send(m)
			if i >= 16 { // a stage holds no more frames than are ever under way: a long script waits for each one's result
				take(5 * time.Second)
			}
		}
		for take(150 * time.Millisecond) {
		}
		return at, outs
	}
	base := fr{0, 0, false, []float32{1, 2, 3, 4, 5}} // more rows than a window: nothing of them stays pending
	k := fr{5, 0, false, []float32{6, 7, 8, 9}}
	k1 := fr{9, 0, true, []float32{10, 11, 12, 13}}
	for _, c := range []struct {
		what            string
		frames          []fr
		line            []float32 // the rows the head kept, from position 0
		saves, restores int32
	}{
		{"every row right", []fr{base, k, k1, {13, 0, false, []float32{14}}},
			[]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}, 1, 0},
		{"a wrong row in the window before", []fr{base, k, k1, {7, 1, false, []float32{20, 21}}, {9, 1, false, []float32{22}}},
			[]float32{1, 2, 3, 4, 5, 6, 7, 20, 21, 22}, 1, 1},
		{"the window ahead wrong from its first row", []fr{base, k, k1, {9, 1, false, []float32{30, 31}}, {11, 1, false, []float32{32}}},
			[]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 30, 31, 32}, 1, 0},
		{"a wrong row in the window ahead", []fr{base, k, k1, {11, 1, false, []float32{40}}, {12, 1, false, []float32{41}}},
			[]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 40, 41}, 1, 0},
		{"late copies of both windows", []fr{base, k, k1, {7, 1, false, []float32{20, 21}}, k1, k, {7, 1, false, []float32{20, 21}}, {9, 1, false, []float32{22}}},
			[]float32{1, 2, 3, 4, 5, 6, 7, 20, 21, 22}, 1, 1},
		{"the window ahead overtaken by the head's word", []fr{base, k, {7, 1, false, []float32{20, 21}}, k1, {9, 1, false, []float32{22}}},
			[]float32{1, 2, 3, 4, 5, 6, 7, 20, 21, 22}, 0, 0},
		{"the window ahead before the window", []fr{base, k1, k, {13, 0, false, []float32{14}}},
			[]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}, 1, 0},
		{"a turn's window ahead before its first frame", []fr{base, k, k1, {9, 1, true, []float32{22, 23}}, {7, 1, false, []float32{20, 21}}, {11, 1, false, []float32{24}}},
			[]float32{1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 23, 24}, 2, 1},
		{"a turn that names no row of a window", []fr{base, k, {2, 1, false, []float32{99}}, {20, 1, false, []float32{98}}, {9, 0, false, []float32{10}}},
			[]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, 0, 0},
		{"two turns", []fr{base, k, k1, {7, 1, false, []float32{20, 21, 22, 23}}, {8, 2, false, []float32{50, 51}}, {10, 2, false, []float32{52}}},
			[]float32{1, 2, 3, 4, 5, 6, 7, 20, 50, 51, 52}, 1, 1},
		{"a window ahead behind a turn's first frame", []fr{base, k, k1, {7, 1, false, []float32{20, 21}}, {9, 1, true, []float32{22, 23}}, {8, 2, false, []float32{60, 61}}, {10, 2, false, []float32{62}}},
			[]float32{1, 2, 3, 4, 5, 6, 7, 20, 60, 61, 62}, 2, 2},
	} {
		saves, restores := eng.saves.Load(), eng.restores.Load()
		got, outs := run(c.frames...)
		if s, r := eng.saves.Load()-saves, eng.restores.Load()-restores; s != c.saves || r != c.restores {
			t.Errorf("%s: %d states saved and %d put back, want %d and %d", c.what, s, r, c.saves, c.restores)
		}
		one := make([]fr, len(c.line))
		for i, row := range c.line {
			one[i] = fr{i, 0, false, []float32{row}}
		}
		want, _ := run(one...)
		for i := range c.line {
			if got[i] != want[i] || len(got) != len(c.line) {
				t.Errorf("%s: handed on %v, a stage that ran only the rows kept %v", c.what, got, want)
				break
			}
		}
		for _, f := range outs { // the flags of what it ran go on with what it hands on
			if in := slices.IndexFunc(c.frames, func(x fr) bool { return x.pos == f.Pos && len(x.rows) == f.T && x.turn == f.Turn }); in < 0 || c.frames[in].ahead != f.Ahead {
				t.Errorf("%s: it handed on a frame of %d rows at %d of turn %d (ahead %v), which it was not sent so", c.what, f.T, f.Pos, f.Turn, f.Ahead)
			}
		}
	}
	// More turns than a frame's bits tell apart: the head takes rows back seventy times, each time all but the first
	// row of the window before, and the count goes round from 63 to 0 on the way.
	frames, line := []fr{base, {5, 0, false, []float32{6, 7, 8}}}, []float32{1, 2, 3, 4, 5, 6, 7}
	for turn := 1; turn <= 70; turn++ {
		rows := []float32{float32(turn % 80), float32((turn + 30) % 80), float32((turn + 60) % 80)}
		frames = append(frames, fr{6 + turn, uint8(turn % wire.MaxTurn), false, rows})
		if line = append(line, rows[0]); turn == 70 {
			line = append(line, rows[1:]...)
		}
	}
	got, _ := run(frames...)
	one := make([]fr, len(line))
	for i, row := range line {
		one[i] = fr{i, 0, false, []float32{row}}
	}
	want, _ := run(one...)
	for i := range line {
		if got[i] != want[i] || len(got) != len(line) {
			t.Errorf("seventy turns: handed on %v, a stage that ran only the rows kept %v", got, want)
			break
		}
	}
}

// A stage before the head, on a path with windows ahead, takes the room for the state it keeps before one with the
// session's first pass, within its consumer's memory budget. A session without that room fails there, as one that is
// too large does, and one whose engine cannot keep the state fails at the window ahead: never later, in the middle of
// an answer, for want of a way back.
func TestAheadRoom(t *testing.T) {
	for _, c := range []struct {
		what     string
		budget   int64
		noSave   bool
		fails    int // the frame that ends the session, -1: none
		why      string
		reserved int64
	}{
		{"room for it", 1000, false, -1, "", 100},
		{"no room for it", 50, false, 0, errTooLarge.Error(), 0},
		{"an engine that cannot keep a state", 1000, true, 2, "its state before a window ahead", 100},
	} {
		eng := &fakeEngine{memory: true, spare: 100, noSave: c.noSave}
		wc, msgs := bridgedWith(t, Config{Engine: eng, Info: fakeInfo(8, 16), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8, Window: 4, DraftAhead: 1,
			MaxKVBytes: c.budget})
		wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 7, Index: 1, Pred: "p", Succ: "s", Pass: 8, Window: 4, Spec: 1}})
		if m := await(t, msgs); m.Assigned == nil || m.Assigned.Err != "" {
			t.Fatalf("the answer to the assignment: %+v", m)
		}
		ahead := hidden(7, 9, 10, 11, 12, 13)
		f, _ := wire.ParseFrame(ahead.Relay.Frame)
		f.Ahead = true
		ahead.Relay.Frame = f.Append(nil)
		for i, m := range []*wire.Msg{hidden(7, 0, 1, 2, 3, 4, 5), hidden(7, 5, 6, 7, 8, 9), ahead} {
			wc.Send(m)
			got := await(t, msgs)
			if i == c.fails {
				if got.Fail == nil || !strings.Contains(got.Fail.Err, c.why) {
					t.Fatalf("%s: frame %d: %+v, want the session to fail with %q", c.what, i, got, c.why)
				}
				break
			}
			if got.Relay == nil {
				t.Fatalf("%s: frame %d: %+v", c.what, i, got)
			}
		}
		if c.fails < 0 && eng.saves.Load() != 1 {
			t.Errorf("%s: %d states kept for the window ahead, want one", c.what, eng.saves.Load())
		}
	}
}

// A head on a path with Assign.Spec whose lookup has guesses for more than a window sends a second window of them
// right behind the first, marked ahead. When the first comes round right to its end, and the pick after it is the
// second's first token, it sends nothing and has the second's rows when that comes. When not, it takes rows back as
// ever, in a frame of its next turn, and the second window is dropped unrun when it comes.
func TestHeadAhead(t *testing.T) {
	fold := func(v *int, targets ...int32) []float32 { // the rows that make the engine's candidates the targets, one a row
		rows := make([]float32, len(targets))
		for i, want := range targets {
			in := ((int(want)-*v*7-1)%89 + 89) % 89
			rows[i], *v = float32(in), int(want)
		}
		return rows
	}
	head := func(session uint64) (*fakeEngine, *wire.Conn, func() ([]int32, []wire.Frame)) {
		eng := &fakeEngine{memory: true}
		wc, msgs := bridgedWith(t, Config{Engine: eng, Info: fakeInfo(16, 24), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8, Window: 4, Lookup: 3,
			LookupMin: 1, LookupSure: 1, DraftAhead: 1})
		wc.Send(&wire.Msg{Assign: &wire.Assign{Session: session, Index: 2, Pred: "p", Succ: "s", Head: true, Pass: 4, Window: 4, Spec: 1,
			Sampling: &wire.Sampling{MaxNew: 40}}})
		if m := await(t, msgs); m.Assigned == nil || m.Assigned.Err != "" {
			t.Fatalf("the answer to the assignment: %+v", m)
		}
		return eng, wc, func() (toks []int32, frames []wire.Frame) { // the tokens reported and the frames sent on, until nothing more comes
			for {
				m, _ := next(t, msgs, 150*time.Millisecond)
				switch {
				case m == nil:
					return toks, frames
				case m.Token != nil:
					toks = append(toks, m.Token.ID)
				case m.Relay != nil:
					f, err := wire.ParseFrame(m.Relay.Frame)
					if err != nil || f.Kind != wire.KindTokens || m.To != "s" {
						t.Fatalf("a frame to the first stage: %+v, %v", f, err)
					}
					frames = append(frames, f)
				}
			}
		}
	}
	in := func(session uint64, pos int, turn uint8, ahead bool, rows ...float32) *wire.Msg {
		m := hidden(session, pos, rows...)
		f, _ := wire.ParseFrame(m.Relay.Frame)
		f.Last, f.Turn, f.Ahead = true, turn, ahead
		m.Relay.Frame = f.Append(nil)
		return m
	}
	sent := func(what string, frames []wire.Frame, want ...wire.Frame) {
		t.Helper()
		if len(frames) != len(want) {
			t.Fatalf("%s: %d frames to the first stage, want %d: %+v", what, len(frames), len(want), frames)
		}
		for i, w := range want {
			f := frames[i]
			if f.Pos != w.Pos || f.Turn != w.Turn || f.Ahead != w.Ahead || !slices.Equal(wire.TokensOf(f.Payload), wire.TokensOf(w.Payload)) {
				t.Fatalf("%s: frame %d is %v at %d of turn %d (ahead %v), want %v at %d of turn %d (ahead %v)", what, i, wire.TokensOf(f.Payload), f.Pos, f.Turn,
					f.Ahead, wire.TokensOf(w.Payload), w.Pos, w.Turn, w.Ahead)
			}
		}
	}
	toks := func(pos int, turn uint8, ahead bool, ids ...int32) wire.Frame {
		return wire.Frame{Pos: pos, Turn: turn, Ahead: ahead, Payload: wire.Tokens(ids)}
	}
	start := func(session uint64) (*fakeEngine, *wire.Conn, func() ([]int32, []wire.Frame), *int) {
		eng, wc, more := head(session)
		prompt := wire.Frame{Kind: wire.KindTokens, Session: session, T: 3, Payload: wire.Tokens([]int32{34, 70, 66})}
		wc.Send(&wire.Msg{Relay: &wire.Relay{Session: session, Frame: prompt.Append(nil)}})
		v := 0
		wc.Send(in(session, 0, 0, false, fold(&v, 2, 17, 34)...)) // the prompt's rows: the engine's candidate is 34
		got, frames := more()
		// 34 stood at the prompt's start, before 70 and 66: lookup's guesses go round those three tokens, three for
		// the window with the token and four for a window of their own behind it.
		if !slices.Equal(got, []int32{34}) {
			t.Fatalf("after the prompt the head reported %v", got)
		}
		sent("after the prompt", frames, toks(3, 0, false, 34, 70, 66, 34), toks(7, 0, true, 70, 66, 34, 70))
		return eng, wc, more, &v
	}

	// Every row of both windows is right.
	eng, wc, more, v := start(1)
	wc.Send(in(1, 3, 0, false, fold(v, 70, 66, 34, 70)...)) // the picks after its four rows: its guesses, and the second window's first token
	if got, frames := more(); !slices.Equal(got, []int32{70, 66, 34, 70}) || len(frames) != 0 {
		t.Fatalf("after a window right to its end: tokens %v and %d frames, want its four and no frame", got, len(frames))
	}
	wc.Send(in(1, 7, 0, true, fold(v, 66, 34, 70, 66)...))
	got, frames := more()
	if !slices.Equal(got, []int32{66, 34, 70, 66}) {
		t.Fatalf("after the window ahead: tokens %v", got)
	}
	sent("after two windows that were right", frames, toks(11, 0, false, 66, 34, 70, 66), toks(15, 0, true, 34, 70, 66, 34)) // no row taken back: the same turn

	// The first window is right to its second row: the head takes rows back in a frame of its next turn, and the
	// window ahead never runs here.
	eng, wc, more, v = start(2)
	wc.Send(in(2, 3, 0, false, fold(v, 70, 55, 1, 2)...))
	got, frames = more()
	if !slices.Equal(got, []int32{70, 55}) {
		t.Fatalf("after a window right to its second row: tokens %v", got)
	}
	if len(frames) == 0 || frames[0].Pos != 5 || frames[0].Turn != 1 || frames[0].Ahead || wire.TokensOf(frames[0].Payload)[0] != 55 {
		t.Fatalf("after a window right to its second row: frames %+v, want the token 55 at 5 in a frame of turn 1", frames)
	}
	ran := eng.entered.Load()
	wc.Send(in(2, 7, 0, true, 9, 9, 9, 9)) // the window ahead, of the turn before
	if got, frames := more(); len(got)+len(frames) != 0 || eng.entered.Load() != ran {
		t.Fatalf("a window ahead that the head had taken back: tokens %v, %d frames, %d passes", got, len(frames), eng.entered.Load()-ran)
	}

	// The first window is right to its end, and the pick after it is not what the second begins with.
	_, wc, more, v = start(3)
	wc.Send(in(3, 3, 0, false, fold(v, 70, 66, 34, 12)...))
	got, frames = more()
	if !slices.Equal(got, []int32{70, 66, 34, 12}) || len(frames) == 0 || frames[0].Pos != 7 || frames[0].Turn != 1 || frames[0].Ahead ||
		wire.TokensOf(frames[0].Payload)[0] != 12 {
		t.Fatalf("after a window whose next token the second did not begin with: tokens %v, frames %+v", got, frames)
	}
}
