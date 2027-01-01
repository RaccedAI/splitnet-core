package consumer

import (
	"slices"
	"testing"

	"splitmeshai/internal/wire"
)

// runAs runs a session as generate does, from an Assign that the test fills in beyond what ring.assign does: it
// returns the tokens, or why the stage refused the assignment.
func (r *ring) runAs(a wire.Assign, tokens []int32, maxNew int) ([]int32, *wire.Assigned) {
	r.t.Helper()
	a.First, a.Head, a.Pass, a.Window, a.Sampling = true, true, 4, r.window, &wire.Sampling{MaxNew: maxNew}
	r.wc.Send(&wire.Msg{Assign: &a})
	m := await(r.t, r.msgs)
	if m.Assigned == nil || m.Assigned.Session != a.Session {
		r.t.Fatalf("the answer to the assignment of session %d: %+v", a.Session, m)
	}
	if m.Assigned.Err != "" || m.Assigned.Busy {
		return nil, m.Assigned
	}
	r.feed(a.Session, a.Run, a.At, tokens)
	var ids []int32
	for len(ids) < maxNew {
		m := await(r.t, r.msgs)
		if m.Token == nil || m.Token.Session != a.Session {
			r.t.Fatalf("session %d, token %d: %+v", a.Session, len(ids), m)
		}
		ids = append(ids, m.Token.ID)
	}
	return ids, nil
}

func fresh(t *testing.T, tokens []int32, n int) []int32 {
	ids, _ := newRing(t, Config{Engine: &fakeEngine{memory: true}}).generate(1, 0, 0, nil, tokens, n)
	return ids
}

// A prefix mark counts among the marks where the first stage cuts a pass, and stays apart from them: the marks of two
// continues push out the others but not it, and the kept session reports it. A copy at it, from the kept session or
// from a running one, answers as a fresh session fed the prefix and the rest, and leaves the source as it was. A copy
// of a session that is not here, or at a position where its prefix mark is not, is refused, and the source stays.
// The head asks nothing back of a pass of a prompt that is not the last.
func TestPrefixAndCopies(t *testing.T) {
	eng := &fakeEngine{memory: true}
	r := newRing(t, Config{Engine: eng, KeepSessions: 4})
	prompt, rest := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}, []int32{7, 7, 2}
	_, hops := r.generate(1, 0, 0, []int{7}, prompt, 3) // to learn how the prompt's passes go: no prefix
	r.wc.Send(&wire.Msg{End: &wire.End{Session: 1}})
	eng.mu.Lock()
	quiet, ran := eng.quiet, len(eng.rows)
	eng.mu.Unlock()
	if want := [][2]int{{0, 4}, {4, 4}, {8, 2}}; !slices.Equal(passes(hops), want) || quiet != 2 {
		t.Fatalf("a prompt without a prefix ran in passes %v with %d quiet, want %v with 2", passes(hops), quiet, want)
	}

	got, _ := r.runAs(wire.Assign{Session: 2, Marks: []int{7}, Prefix: 6}, prompt, 3)
	if want := fresh(t, prompt, 3); !slices.Equal(got, want) {
		t.Errorf("with a prefix: %v, without: %v", got, want)
	}
	eng.mu.Lock()
	if rows := eng.rows[ran : ran+3]; !slices.Equal(rows, []int{4, 2, 4}) {
		t.Errorf("a prompt with a prefix at 6 and a mark at 7 ran in passes of %v rows, want 4, 2, 4", rows)
	}
	eng.mu.Unlock()
	held := append(slices.Clone(prompt), got[:2]...)
	if k := r.keep(2); k.Err != "" || k.Pos != 12 || !slices.Equal(k.Marks, []int{7}) || k.Prefix != 6 {
		t.Fatalf("kept: %+v", k)
	}
	for i, marks := range [][]int{{13, 14}, {17, 18}} { // two continues, with marks enough to push out any other
		at := len(held)
		got, a := r.runAs(wire.Assign{Session: 2, Run: uint16(i + 1), At: at, Marks: marks, Prefix: 6}, rest, 2)
		if a != nil {
			t.Fatalf("continue %d: %+v", i+1, a)
		}
		held = append(append(held, rest...), got[0])
		if k := r.keep(2); k.Err != "" || !slices.Equal(k.Marks, marks) || k.Prefix != 6 {
			t.Fatalf("kept after continue %d: %+v", i+1, k)
		}
	}

	want := fresh(t, append(slices.Clone(prompt[:6]), rest...), 3)
	if got, a := r.runAs(wire.Assign{Session: 3, From: 2, At: 6}, rest, 3); a != nil || !slices.Equal(got, want) {
		t.Errorf("a copy of the kept session: %v, %+v; a fresh session: %v", got, a, want)
	}
	// session 3 runs on, its answer ended: a copy of it has no prefix to start from
	for _, a := range []wire.Assign{{Session: 4, From: 9, At: 6}, {Session: 4, From: 2, At: 7}, {Session: 4, From: 3, At: 6}} {
		if _, rep := r.runAs(a, rest, 1); rep == nil || rep.Err == "" {
			t.Errorf("a copy of session %d at %d was taken", a.From, a.At)
		}
	}
	src, _ := r.runAs(wire.Assign{Session: 5, Prefix: 6}, prompt, 3) // running: it waits for its End
	if got, a := r.runAs(wire.Assign{Session: 6, From: 5, At: 6}, rest, 3); a != nil || !slices.Equal(got, want) {
		t.Errorf("a copy of the running session: %v, %+v; a fresh session: %v", got, a, want)
	}
	if !slices.Equal(src, fresh(t, prompt, 3)) {
		t.Errorf("the running source: %v", src)
	}
	more := []int32{8, 8}
	if got, a := r.runAs(wire.Assign{Session: 2, Run: 3, At: len(held), Prefix: 6}, more, 2); a != nil ||
		!slices.Equal(got, fresh(t, append(slices.Clone(held), more...), 2)) {
		t.Errorf("the kept source, continued after the copies and the refusals: %v, %+v", got, a)
	}
}

// A copy counts as a session more: at MaxSessions the stage is Busy. Kept sessions make room for it in the memory
// budget, but never its source: a copy that only the source's room would fit is refused, and the source stays.
func TestCopyLimits(t *testing.T) {
	c, wc, msgs := bridgedC(t, Config{Engine: &fakeEngine{memory: true}, Info: fakeInfo(0, 24), MaxSessions: 2, MaxPos: 1 << 16,
		MaxBatch: 8, KeepSessions: 4, MaxKVBytes: 25})
	r := &ring{t, c, wc, msgs, 0}
	prompt := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
	r.runAs(wire.Assign{Session: 1, Prefix: 6}, prompt, 3)
	r.runAs(wire.Assign{Session: 2}, prompt[:9], 3)
	if _, a := r.runAs(wire.Assign{Session: 3, From: 1, At: 6}, nil, 1); a == nil || !a.Busy {
		t.Errorf("a third session at MaxSessions 2: %+v", a)
	}
	r.keep(1) // 12 bytes
	r.keep(2) // 11 bytes: 23 of 25, and the copy's 6 fit once session 2 goes
	r.wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 3, First: true, Head: true, Pass: 4, From: 1, At: 6, Sampling: &wire.Sampling{MaxNew: 1}}})
	if m := await(t, r.msgs); m.Fail == nil || m.Fail.Session != 2 || m.Fail.Err != errEvicted {
		t.Fatalf("the kept session that made room for a copy: %+v", m)
	}
	if m := await(t, r.msgs); m.Assigned == nil || m.Assigned.Err != "" {
		t.Fatalf("a copy that fits once a kept session goes: %+v", m)
	}
	r.feed(3, 0, 6, []int32{7})
	if m := await(t, r.msgs); m.Token == nil || m.Token.Session != 3 {
		t.Fatalf("the copy's token: %+v", m)
	}
	r.wc.Send(&wire.Msg{End: &wire.End{Session: 3}})
	r.runAs(wire.Assign{Session: 4}, []int32{1}, 1)
	r.keep(4) // 1 byte: 13 of 25 kept, and a copy of 6 from session 1 would need its room
	r.runAs(wire.Assign{Session: 5}, make([]int32, 8), 1)
	if _, a := r.runAs(wire.Assign{Session: 6, From: 1, At: 6}, []int32{7}, 1); a == nil || a.Err == "" {
		t.Errorf("a copy that only its source's room would fit: %+v", a)
	}
	if got, a := r.runAs(wire.Assign{Session: 1, Run: 1, At: 12}, []int32{8}, 1); a != nil || len(got) != 1 {
		t.Errorf("the source after the refused copy: %v, %+v", got, a)
	}
}
