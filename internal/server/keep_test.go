package server

import (
	"errors"
	"net/http"
	"slices"
	"testing"

	"splitmeshai/internal/chat"
	"splitmeshai/internal/wire"
)

// A prompt continues a kept session from the furthest of its marks and its end that lie in the prefix the two share,
// short of the prompt's last token; the keeper hands out the session that goes furthest, once, drops those of an
// earlier bridge connection, and evicts the least recently kept beyond its size.
func TestKeeper(t *testing.T) {
	toks := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	e := &kept{session: 1, tokens: toks, marks: []int{4, 7}, end: 9, conn: 1}
	for _, c := range []struct {
		name   string
		prompt []int32
		at     int
		end    bool
	}{
		{"past its end", append(slices.Clone(toks[:9]), 42, 43), 9, true},
		{"its end is the prompt's last token", toks[:9], 7, false},
		{"parting before its end", append(slices.Clone(toks[:8]), 42), 7, false},
		{"its mark is the prompt's last token", toks[:7], 4, false},
		{"parting before its first mark", []int32{1, 2, 3, 42, 5}, 0, false},
	} {
		if at, end := e.at(c.prompt); at != c.at || end != c.end {
			t.Errorf("%s: at %d (end %v), want %d (end %v)", c.name, at, end, c.at, c.end)
		}
	}
	k := &keeper{max: 2}
	if ev := k.put(e); len(ev) != 0 {
		t.Fatalf("evicted %v", ev)
	}
	k.put(&kept{session: 2, tokens: toks, marks: []int{4}, conn: 1})
	if ev := k.put(&kept{session: 3, tokens: []int32{9}, end: 1, conn: 1}); !slices.Equal(ev, []uint64{1}) {
		t.Fatalf("past the size: evicted %v, want the first", ev)
	}
	if got, at, _ := k.take(toks, 1); got == nil || got.session != 2 || at != 4 {
		t.Fatalf("took %+v at %d", got, at)
	}
	if got, _, _ := k.take(toks, 1); got != nil {
		t.Fatalf("a session was taken twice: %+v", got)
	}
	if got, _, _ := k.take([]int32{9, 9}, 2); got != nil || len(k.list) != 0 {
		t.Fatalf("a session of an earlier connection: %+v, %d left", got, len(k.list))
	}
}

// keepTest is a server that keeps sessions, on a fake bridge whose script answers two turns.
func keepTest(t *testing.T, keep int) (*fakeBridge, *Server, string) {
	fb := newFake(t)
	fb.script = encode(t, "Hello there.<|im_end|>Fine.<|im_end|>")
	s, ts := newTest(t, fb, func(c *Config) { c.Keep = keep })
	return fb, s, ts.URL
}

// promptOf renders and encodes messages as the server does, and returns the ids with the mark: where the generation
// prompt starts.
func promptOf(t *testing.T, s *Server, msgs []chat.Message) ([]int32, int) {
	t.Helper()
	p, err := s.tmpl.Render(msgs, chat.Options{})
	if err != nil {
		t.Fatal(err)
	}
	ids, err := p.Tokens(s.tk)
	gen, gerr := s.tmpl.Generation(false).Tokens(s.tk)
	if err != nil || gerr != nil {
		t.Fatal(err, gerr)
	}
	return ids, len(ids) - len(gen)
}

var (
	turn1 = []chat.Message{{Role: "user", Content: "Hi"}}
	turn2 = []chat.Message{{Role: "user", Content: "Hi"}, {Role: "assistant", Content: "Hello there."}, {Role: "user", Content: "How are you?"}}
)

// firstTrace is a stream's first trace chunk's step.
func firstTrace(chunks []streamChunk) *traceStep {
	for _, c := range chunks {
		if c.Trace != nil {
			return c.Trace
		}
	}
	return nil
}

func body(msgs []chat.Message, extra map[string]any) map[string]any {
	b := map[string]any{"messages": msgs}
	for k, v := range extra {
		b[k] = v
	}
	return b
}

// The second turn of a chat continues the session the first one left with the bridge: from the first turn's mark,
// since the template renders the answer without its think block, running only the rest, and marking its own
// generation prompt. Usage and the trace say how much of the prompt it reused. Both sessions stay kept: nothing is
// freed.
func TestChatContinue(t *testing.T) {
	fb, s, url := keepTest(t, 8)
	ids1, mark1 := promptOf(t, s, turn1)
	if code, r, _, _ := postChat(t, url, body(turn1, nil)); code != http.StatusOK || r.Usage["cached_tokens"] != 0 {
		t.Fatalf("the first turn: HTTP %d, usage %v", code, r.Usage)
	}
	ids2, mark2 := promptOf(t, s, turn2)
	code, _, chunks, _ := postChat(t, url, body(turn2, map[string]any{"stream": true, "trace": true}))
	runs, frees, _ := fb.recorded()
	if code != http.StatusOK || len(runs) != 2 {
		t.Fatalf("the second turn: HTTP %d after %d runs", code, len(runs))
	}
	first, second := runs[0], runs[1]
	if first.At != 0 || !slices.Equal(first.Tokens, ids1) || !slices.Equal(first.Marks, []int{mark1}) {
		t.Errorf("the first run: at %d, marks %v (want %v)", first.At, first.Marks, []int{mark1})
	}
	if second.Session != first.Session || second.At != mark1 || !slices.Equal(second.Tokens, ids2[mark1:]) || !slices.Equal(second.Marks, []int{mark2}) {
		t.Errorf("the second run: session %x at %d with %d tokens and marks %v; want session %x at %d with %d and %v",
			second.Session, second.At, len(second.Tokens), second.Marks, first.Session, mark1, len(ids2)-mark1, []int{mark2})
	}
	last := chunks[len(chunks)-1]
	if last.Usage["cached_tokens"] != mark1 || last.Usage["prompt_tokens"] != len(ids2) {
		t.Errorf("usage %v, want %d cached of %d", last.Usage, mark1, len(ids2))
	}
	if tr := firstTrace(chunks); tr == nil || tr.Pos != 0 || tr.Cached != mark1 || tr.TokensIn != len(ids2)-mark1 {
		t.Errorf("the first trace: %+v", tr)
	}
	fb.mu.Lock()
	keeps := slices.Clone(fb.keeps)
	fb.mu.Unlock()
	if len(frees) != 0 || !slices.Equal(keeps, []uint64{first.Session, first.Session}) {
		t.Errorf("frees %x, keeps %x", frees, keeps)
	}
}

// What cannot be kept or continued is freed, and the request then runs as it would have without kept sessions: a Keep
// the bridge refuses (an older bridge has none), a continue it refuses, and a continue that fails before its first
// token, which costs no replay. A server that keeps one session frees the one before when it keeps another.
func TestChatContinueFails(t *testing.T) {
	t.Run("keep refused", func(t *testing.T) {
		fb, _, url := keepTest(t, 8)
		fb.onKeep = func(uint64, *wire.KeepReply) error { return errors.New("rpc: can't find method Bridge.Keep") }
		postChat(t, url, body(turn1, nil))
		if runs, frees, _ := fb.recorded(); !slices.Equal(frees, []uint64{runs[0].Session}) {
			t.Errorf("frees %x after a refused keep of %x", frees, runs[0].Session)
		}
	})
	t.Run("continue refused", func(t *testing.T) {
		fb, s, url := keepTest(t, 8)
		fb.onRun = func(_ int, a wire.RunArgs) error {
			if a.At > 0 {
				return errors.New("unknown session")
			}
			return nil
		}
		postChat(t, url, body(turn1, nil))
		code, r, _, _ := postChat(t, url, body(turn2, nil))
		runs, frees, _ := fb.recorded()
		ids2, _ := promptOf(t, s, turn2)
		if code != http.StatusOK || len(runs) != 3 || runs[2].At != 0 || !slices.Equal(runs[2].Tokens, ids2) || r.Usage["cached_tokens"] != 0 {
			t.Fatalf("HTTP %d after runs %+v, usage %v", code, runs, r.Usage)
		}
		if !slices.Equal(frees, []uint64{runs[0].Session}) {
			t.Errorf("frees %x, want the session whose continue was refused", frees)
		}
	})
	t.Run("a refused continue tries the next kept session", func(t *testing.T) {
		fb, s, url := keepTest(t, 8)
		postChat(t, url, body(turn1, nil))
		runs, _, _ := fb.recorded()
		ids1, mark1 := promptOf(t, s, turn1)
		const stale = 999 // kept as far as the server knows, gone from the bridge, and further along than the real one
		s.keep.put(&kept{session: stale, tokens: ids1, marks: []int{mark1 + 1}, conn: s.bridge.dialed()})
		fb.onRun = func(_ int, a wire.RunArgs) error {
			if a.Session == stale {
				return errors.New("unknown session")
			}
			return nil
		}
		code, r, _, _ := postChat(t, url, body(turn2, nil))
		all, frees, _ := fb.recorded()
		if code != http.StatusOK || len(all) != 3 || all[1].Session != stale || all[2].Session != runs[0].Session || all[2].At != mark1 ||
			r.Usage["cached_tokens"] != mark1 {
			t.Fatalf("HTTP %d after runs %+v, usage %v", code, all, r.Usage)
		}
		if !slices.Equal(frees, []uint64{stale}) {
			t.Errorf("frees %x, want the stale session", frees)
		}
	})
	t.Run("continue lost before its first token", func(t *testing.T) {
		fb, _, url := keepTest(t, 8)
		postChat(t, url, body(turn1, nil))
		fb.hook = func(n int) error {
			fb.mu.Lock()
			defer fb.mu.Unlock()
			if fb.runs[len(fb.runs)-1].At > 0 {
				return errors.New(wire.ErrSessionLost + ": a consumer left")
			}
			return nil
		}
		code, _, chunks, _ := postChat(t, url, body(turn2, map[string]any{"stream": true, "trace": true}))
		runs, frees, _ := fb.recorded()
		if code != http.StatusOK || len(runs) != 3 || runs[1].At == 0 || runs[2].At != 0 || text(chunks, false) != "Fine." {
			t.Fatalf("HTTP %d after runs %+v, content %q", code, runs, text(chunks, false))
		}
		if tr := firstTrace(chunks); tr == nil || tr.Attempt != 1 || tr.Cached != 0 {
			t.Errorf("the first trace after the failed continue: %+v", tr)
		}
		if !slices.Equal(frees, []uint64{runs[1].Session}) {
			t.Errorf("frees %x, want the continued session", frees)
		}
	})
	t.Run("one kept at most", func(t *testing.T) {
		fb, _, url := keepTest(t, 1)
		postChat(t, url, body(turn1, nil))
		postChat(t, url, body([]chat.Message{{Role: "user", Content: "Something else"}}, nil))
		if runs, frees, _ := fb.recorded(); len(runs) != 2 || runs[1].At != 0 || !slices.Equal(frees, []uint64{runs[0].Session}) {
			t.Errorf("runs %+v, frees %x: want the first session freed when the second is kept", runs, frees)
		}
	})
}
