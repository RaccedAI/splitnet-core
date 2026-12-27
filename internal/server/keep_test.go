package server

import (
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"
	"time"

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
	if got, at, _ := k.take(toks, 1, 0); got == nil || got.session != 2 || at != 4 {
		t.Fatalf("took %+v at %d", got, at)
	}
	if got, _, _ := k.take(toks, 1, 0); got != nil {
		t.Fatalf("a session was taken twice: %+v", got)
	}
	if got, _, _ := k.take([]int32{9, 9}, 2, 0); got != nil || len(k.list) != 0 {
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

// A session to copy from is one of the connection with the same prefix position and the same tokens up to it, kept or
// running; asking for it takes nothing out, and a kept one is then the last to be evicted.
func TestKeeperSource(t *testing.T) {
	toks := []int32{1, 2, 3, 4, 5, 6}
	k := &keeper{max: 2}
	k.put(&kept{session: 1, tokens: toks, prefix: 3, conn: 1})
	k.put(&kept{session: 2, tokens: []int32{1, 2, 3, 9}, prefix: 3, conn: 1})
	k.running(&kept{session: 3, tokens: toks[:3], prefix: 3, conn: 1})
	prompt := []int32{1, 2, 3, 7, 7}
	for _, c := range []struct {
		name   string
		prompt []int32
		prefix int
		conn   uint64
		want   uint64
	}{
		{"a kept one", prompt, 3, 1, 1},
		{"another position", prompt, 2, 1, 0},
		{"another connection", prompt, 3, 2, 0},
		{"other tokens", []int32{1, 2, 8, 7}, 3, 1, 0},
		{"no prefix", prompt, 0, 1, 0},
		{"a prompt shorter than the prefix", []int32{1, 2}, 3, 1, 0},
	} {
		got := uint64(0)
		if e := k.source(c.prompt, c.prefix, c.conn); e != nil {
			got = e.session
		}
		if got != c.want {
			t.Errorf("%s: session %d, want %d", c.name, got, c.want)
		}
	}
	k.ended(1)
	k.ended(9)
	k.mu.Lock()
	k.list = nil
	k.mu.Unlock()
	if e := k.source(prompt, 3, 1); e == nil || e.session != 3 {
		t.Errorf("a running one: %+v", e)
	}
	k.ended(3)
	if e := k.source(prompt, 3, 1); e != nil {
		t.Errorf("a session that ended: %+v", e)
	}
	// the one used is evicted last
	k.put(&kept{session: 4, tokens: toks, prefix: 3, conn: 1})
	k.put(&kept{session: 5, tokens: []int32{9}, conn: 1})
	k.source(prompt, 3, 1)
	if ev := k.put(&kept{session: 6, tokens: []int32{8}, conn: 1}); !slices.Equal(ev, []uint64{5}) {
		t.Errorf("evicted %v, want the one not used", ev)
	}
}

// systemOf is a chat's messages with a system prompt of about 1,300 tokens in front, and the prompt's token count.
func systemOf(t *testing.T, s *Server, msgs ...chat.Message) (all []chat.Message, ids []int32, prefix int) {
	t.Helper()
	sys := chat.Message{Role: "system", Content: strings.Repeat("Answer in one line, and never in two. ", 150)}
	all = append([]chat.Message{sys}, msgs...)
	p, err := s.tmpl.Render(all, chat.Options{})
	if err != nil {
		t.Fatal(err)
	}
	ids, err = p.Tokens(s.tk)
	n, serr := p.System().Tokens(s.tk)
	if err != nil || serr != nil || n == nil || len(n) < minPrefix || len(ids) > 2048 {
		t.Fatalf("a system prompt of %d tokens in %d (%v, %v)", len(n), len(ids), err, serr)
	}
	return all, ids, len(n)
}

// A second chat with the same long system prompt starts as a copy of the first's state at the end of it, whether the
// first is kept or still running, and runs only what follows: the copy is a new session with From and no prefix of its
// own, and cached tokens and the trace say what it did not run. The first leaves as it was and continues its own
// session in its next turn.
func TestChatFork(t *testing.T) {
	other := []chat.Message{{Role: "user", Content: "What else?"}}
	check := func(t *testing.T, fb *fakeBridge, s *Server, url string, src uint64, prefix int) {
		t.Helper()
		msgs, ids, _ := systemOf(t, s, other...)
		code, _, chunks, _ := postChat(t, url, body(msgs, map[string]any{"stream": true, "trace": true}))
		runs, frees, _ := fb.recorded()
		cp := runs[len(runs)-1]
		if code != http.StatusOK || cp.From != src || cp.Session == src || cp.At != prefix || cp.Prefix != 0 || !slices.Equal(cp.Tokens, ids[prefix:]) {
			t.Fatalf("HTTP %d, the copy: session %x from %x at %d prefix %d with %d tokens; want from %x at %d with %d", code, cp.Session, cp.From, cp.At,
				cp.Prefix, len(cp.Tokens), src, prefix, len(ids)-prefix)
		}
		if u := chunks[len(chunks)-1].Usage; u["cached_tokens"] != prefix || u["prompt_tokens"] != len(ids) {
			t.Errorf("usage %v, want %d cached of %d", u, prefix, len(ids))
		}
		if tr := firstTrace(chunks); tr == nil || tr.Cached != prefix || tr.TokensIn != len(ids)-prefix {
			t.Errorf("the first trace: %+v", tr)
		}
		if len(frees) != 0 {
			t.Errorf("frees %x: the source stays", frees)
		}
	}
	t.Run("from a kept session", func(t *testing.T) {
		fb, s, url := keepTest(t, 8)
		fb.script = append(fb.script, encode(t, "Still fine.<|im_end|>")...) // the copy and the continue each answer
		first, ids1, prefix := systemOf(t, s, turn1...)
		postChat(t, url, body(first, nil))
		runs, _, _ := fb.recorded()
		if runs[0].Prefix != prefix || !slices.Equal(runs[0].Tokens, ids1) {
			t.Fatalf("the first run asks for a prefix at %d, want %d", runs[0].Prefix, prefix)
		}
		check(t, fb, s, url, runs[0].Session, prefix)
		// its own next turn continues it, from its generation prompt, as it would have without the copy
		second, ids2, _ := systemOf(t, s, turn2...)
		_, mark1 := promptOf(t, s, first)
		if code, r, _, _ := postChat(t, url, body(second, nil)); code != http.StatusOK {
			t.Fatalf("continued answer: HTTP %d, %+v", code, r.Error)
		}
		runs, frees, _ := fb.recorded()
		if last := runs[len(runs)-1]; last.Session != runs[0].Session || last.At != mark1 || last.From != 0 || !slices.Equal(last.Tokens, ids2[mark1:]) || len(frees) != 0 {
			t.Errorf("the first chat's next turn: session %x at %d from %x (want %x at %d), frees %x", last.Session, last.At, last.From, runs[0].Session, mark1, frees)
		}
	})
	t.Run("from a running session", func(t *testing.T) {
		fb, s, url := keepTest(t, 8)
		first, _, prefix := systemOf(t, s, turn1...)
		fb.hook = func(n int) error { // the first chat's second token waits for the copy's run
			for n == 1 {
				if runs, _, _ := fb.recorded(); len(runs) >= 2 {
					break
				}
				time.Sleep(time.Millisecond)
			}
			return nil
		}
		done := make(chan struct{})
		go func() {
			defer close(done)
			postChat(t, url, body(first, nil))
		}()
		for {
			s.keep.mu.Lock()
			n := len(s.keep.live)
			s.keep.mu.Unlock()
			if n > 0 {
				break
			}
			time.Sleep(time.Millisecond)
		}
		runs, _, _ := fb.recorded()
		check(t, fb, s, url, runs[0].Session, prefix)
		<-done
		s.keep.mu.Lock()
		live := len(s.keep.live)
		s.keep.mu.Unlock()
		if live != 0 {
			t.Errorf("%d sessions still listed as running", live)
		}
	})
}

// What stops a copy: a bridge that refuses it (the source went), consumers that take no prefix mark, and a system
// prompt too short to be worth one. The request then runs as it would have, asking for a prefix mark of its own where
// a bridge may give one, and a refusal does not free the source.
func TestChatForkFalls(t *testing.T) {
	other := []chat.Message{{Role: "user", Content: "What else?"}}
	t.Run("refused", func(t *testing.T) {
		fb, s, url := keepTest(t, 8)
		fb.script = encode(t, strings.Repeat("Hello there.<|im_end|>", 8))
		first, _, prefix := systemOf(t, s, turn1...)
		postChat(t, url, body(first, nil))
		refusal := "consumer c (layers [0,8)): cannot copy session 1: session too large for this consumer's memory budget"
		fb.onRun = func(_ int, a wire.RunArgs) error {
			if a.From > 0 {
				return errors.New(refusal)
			}
			return nil
		}
		msgs, ids, _ := systemOf(t, s, other...)
		code, r, _, _ := postChat(t, url, body(msgs, nil))
		runs, frees, _ := fb.recorded()
		if code != http.StatusOK || len(runs) != 3 || runs[1].From == 0 || runs[2].From != 0 || runs[2].At != 0 || runs[2].Prefix != prefix ||
			!slices.Equal(runs[2].Tokens, ids) || r.Usage["cached_tokens"] != 0 || len(frees) != 0 {
			t.Fatalf("HTTP %d after runs %+v, usage %v, frees %x", code, runs, r.Usage, frees)
		}
		// A source that there was no room to copy stays one, and one that is gone does not: of the two kept ones, the first
		// is asked for again, then the second, then none is left to ask for.
		refusal = wire.ErrNoSource + ": session 1 has no state here"
		for i, want := range []uint64{runs[0].Session, runs[2].Session} {
			again, _, _ := systemOf(t, s, chat.Message{Role: "user", Content: fmt.Sprint("And ", i)})
			fb.noFork = true // the session that runs after the refusal is no source itself
			code, _, _, _ := postChat(t, url, body(again, nil))
			got, _, _ := fb.recorded()
			if n := len(got); code != http.StatusOK || got[n-2].From != want || got[n-1].From != 0 {
				t.Fatalf("chat %d: HTTP %d after it asked for a copy of %x, then %x: want %x and a run of the whole prompt", i, code, got[n-2].From, got[n-1].From, want)
			}
		}
		last, _, _ := systemOf(t, s, chat.Message{Role: "user", Content: "Last"})
		before, _, _ := fb.recorded()
		code, _, _, _ = postChat(t, url, body(last, nil))
		if got, _, _ := fb.recorded(); code != http.StatusOK || len(got) != len(before)+1 || got[len(got)-1].From != 0 {
			t.Errorf("with both sources gone a chat gets HTTP %d and started %d sessions, the last from %x", code, len(got)-len(before), got[len(got)-1].From)
		}
	})
	t.Run("a copy lost before its first token", func(t *testing.T) {
		fb, s, url := keepTest(t, 8)
		first, _, _ := systemOf(t, s, turn1...)
		postChat(t, url, body(first, nil))
		fb.hook = func(int) error {
			if runs, _, _ := fb.recorded(); runs[len(runs)-1].From > 0 {
				return errors.New(wire.ErrSessionLost + ": a consumer left")
			}
			return nil
		}
		msgs, ids, _ := systemOf(t, s, other...)
		code, _, chunks, _ := postChat(t, url, body(msgs, map[string]any{"stream": true, "trace": true}))
		runs, frees, _ := fb.recorded()
		if code != http.StatusOK || len(runs) != 3 || runs[2].From != 0 || !slices.Equal(runs[2].Tokens, ids) || !slices.Equal(frees, []uint64{runs[1].Session}) {
			t.Fatalf("HTTP %d after runs %+v, frees %x", code, runs, frees)
		}
		if tr := firstTrace(chunks); tr == nil || tr.Attempt != 1 || tr.Cached != 0 {
			t.Errorf("the first trace: %+v", tr)
		}
	})
	t.Run("consumers that take no prefix", func(t *testing.T) {
		fb, s, url := keepTest(t, 8)
		fb.noFork = true
		first, _, _ := systemOf(t, s, turn1...)
		postChat(t, url, body(first, nil))
		msgs, ids, _ := systemOf(t, s, other...)
		postChat(t, url, body(msgs, nil))
		runs, _, _ := fb.recorded()
		if len(runs) != 2 || runs[1].From != 0 || runs[1].At != 0 || !slices.Equal(runs[1].Tokens, ids) {
			t.Errorf("runs %+v: want the second chat to run whole", runs)
		}
	})
	t.Run("a short system prompt", func(t *testing.T) {
		fb, _, url := keepTest(t, 8)
		short := []chat.Message{{Role: "system", Content: "Be terse."}, {Role: "user", Content: "Hi"}}
		postChat(t, url, body(short, nil))
		postChat(t, url, body([]chat.Message{short[0], {Role: "user", Content: "Else"}}, nil))
		for i, r := range func() []wire.RunArgs { r, _, _ := fb.recorded(); return r }() {
			if r.Prefix != 0 || r.From != 0 || r.At != 0 {
				t.Errorf("run %d asks for a prefix at %d, a copy of %x or starts at %d", i, r.Prefix, r.From, r.At)
			}
		}
	})
	t.Run("no keeping", func(t *testing.T) {
		fb, s, url := keepTest(t, 0)
		first, _, _ := systemOf(t, s, turn1...)
		postChat(t, url, body(first, nil))
		if runs, _, _ := fb.recorded(); runs[0].Prefix != 0 {
			t.Errorf("a server that keeps nothing asks for a prefix at %d", runs[0].Prefix)
		}
	})
}
