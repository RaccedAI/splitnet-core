package bridge

import (
	"context"
	"fmt"
	"net/rpc"
	"slices"
	"strings"
	"testing"
	"time"

	"splitmeshai/internal/wire"
)

// forkless has the bridge take the consumer of the layers from l0 for one that says it takes no prefix mark and copies
// nothing: the consumers of this package's network all do.
func forkless(n *network, l0 int) {
	for _, nd := range n.b.registry.own() {
		if nd.info.Layers.Layer0 == l0 {
			nd.info.Fork = false
		}
	}
}

// runWith starts the session a describes, greedily for up to maxNew tokens; its tokens are for read.
func runWith(c *rpc.Client, a wire.RunArgs, maxNew int) (*session, wire.RunReply, error) {
	a.Model, a.Sampling = e2eModel, wire.Sampling{Seed: 1, MaxNew: maxNew}
	s := &session{c: c, id: a.Session}
	var r wire.RunReply
	err := c.Call(wire.BridgeRun, a, &r)
	s.path = r.Path
	return s, r, err
}

// copyOut runs the session id as a copy of from at at, with the tokens that follow, to its end.
func copyOut(t *testing.T, c *rpc.Client, id, from uint64, at int, tokens []int32, maxNew int) *session {
	t.Helper()
	s, rep, err := runWith(c, wire.RunArgs{Session: id, From: from, At: at, Tokens: tokens}, maxNew)
	if err == nil {
		err = s.read(maxNew + 1)
	}
	if err != nil || rep.Prefix != 0 {
		t.Fatalf("a copy of %d at %d: %v (prefix %d)", from, at, err, rep.Prefix)
	}
	return s
}

// started returns the messages of the events of session id (hex) that tell it started.
func started(b *Bridge, id uint64) []string {
	var out []string
	for _, e := range b.events.wait(context.Background(), wire.EventsArgs{Wait: time.Millisecond}).Events {
		if e.Kind == wire.EvSessionStarted && e.Session == fmt.Sprintf("%x", id) {
			out = append(out, e.Msg)
		}
	}
	return out
}

// A session that asks for a prefix mark is a source of copies, kept or still running: a copy gives the tokens of a
// fresh session fed the same prompt, runs only what follows the prefix, and leaves its source able to go on.
func TestFork(t *testing.T) {
	n := newNetwork(t)
	n.startConsumer("a", 0, 8, keeps(4))
	n.startConsumer("b", 8, 16, keeps(4))
	n.startConsumer("c", 16, 24, keeps(4))
	n.awaitComplete(true)
	srv := n.server("s")
	system, tail, other := []int32{3, 1, 4, 1, 5, 9}, []int32{2, 6, 5, 3}, []int32{7, 7, 2}
	prompt := slices.Concat(system, tail)
	fresh := func(id uint64, prompt []int32, maxNew int) []int32 {
		s := runOut(t, srv, id, 0, prompt, nil, maxNew)
		s.free()
		return s.ids()
	}
	want := fresh(1, slices.Concat(system, other), 3)

	// From a kept session.
	src, rep, err := runWith(srv, wire.RunArgs{Session: 100, Tokens: prompt, Prefix: 6}, 3)
	if err == nil {
		err = src.read(4)
	}
	if err != nil || rep.Prefix != 6 {
		t.Fatalf("a session that asks for a prefix: %v, reply %+v", err, rep)
	}
	kept, err := src.keep()
	if err != nil || kept.Prefix != 6 || kept.End != 12 {
		t.Fatalf("kept: %+v, %v", kept, err)
	}
	cp := copyOut(t, srv, 101, 100, 6, other, 3)
	if !slices.Equal(cp.ids(), want) {
		t.Errorf("a copy of the kept session: %v, a fresh session: %v", cp.ids(), want)
	}
	if hops := cp.got[0].Hops; hops[0].Pos != 6 || hops[0].T != 2 || len(hops) != 6 {
		t.Errorf("the copy's prompt ran %+v, want only what follows the prefix, from 6 in passes of 2", hops)
	}
	if ev := started(n.b, 101); len(ev) != 1 || !strings.Contains(ev[0], "(copied from 64 at 6)") {
		t.Errorf("the copy's start event: %q", ev)
	}
	again := copyOut(t, srv, 102, 100, 6, other, 3) // a source is no less one for having been copied
	if !slices.Equal(again.ids(), want) {
		t.Errorf("a second copy: %v, want %v", again.ids(), want)
	}
	// The source goes on from where it was kept, and the copies are sessions of their own.
	rest := []int32{8, 8}
	cont := runOut(t, srv, 100, 12, rest, nil, 3)
	if w := fresh(2, slices.Concat(prompt, src.ids()[:2], rest), 3); !slices.Equal(cont.ids(), w) {
		t.Errorf("the source continued after a copy: %v, a fresh session: %v", cont.ids(), w)
	}
	cont.free()
	cp.free()
	again.free()
	if _, err := runAt(srv, 101, 6, other, nil, 1); err == nil {
		t.Error("a freed copy was continued")
	}

	// From a running session, which keeps decoding.
	live, rep, err := runWith(srv, wire.RunArgs{Session: 110, Tokens: prompt, Prefix: 6}, 1000)
	if err == nil {
		err = live.read(1)
	}
	if err != nil || rep.Prefix != 6 {
		t.Fatalf("a running session: %v, reply %+v", err, rep)
	}
	cp = copyOut(t, srv, 111, 110, 6, other, 3)
	if !slices.Equal(cp.ids(), want) {
		t.Errorf("a copy of the running session: %v, a fresh session: %v", cp.ids(), want)
	}
	cp.free()
	if err := live.read(30); err != nil || !slices.Equal(live.ids()[:30], fresh(3, prompt, 30)) {
		t.Errorf("the running source after a copy: %v (%v)", live.ids(), err)
	}
	live.free()
	await(t, "the sessions to be freed", func() bool {
		l, k := n.counts()
		return slices.Equal(l, []int{0, 0, 0}) && slices.Equal(k, []int{0, 0, 0})
	})
}

// A stage that does not copy keeps no prefix mark for the session, so that nothing can start as a copy of it; a copy
// of another owner's session, or one that a busy stage cannot take, fails alone, and the source goes on.
func TestForkRefusals(t *testing.T) {
	n := newNetwork(t)
	n.startConsumer("a", 0, 8, keeps(4))
	n.startConsumer("b", 8, 16, keeps(4), maxSessions(1))
	n.startConsumer("c", 16, 24, keeps(4))
	n.awaitComplete(true)
	srv, other := n.server("s"), n.server("s2")
	system, tail, more := []int32{3, 1, 4, 1, 5, 9}, []int32{2, 6, 5, 3}, []int32{7, 7, 2}
	prompt := slices.Concat(system, tail)
	src, _, err := runWith(srv, wire.RunArgs{Session: 100, Tokens: prompt, Prefix: 6}, 3)
	if err == nil {
		err = src.read(4)
	}
	if _, err2 := src.keep(); err != nil || err2 != nil {
		t.Fatal(err, err2)
	}

	if _, _, err := runWith(other, wire.RunArgs{Session: 101, From: 100, At: 6, Tokens: more}, 3); err == nil {
		t.Error("another owner's session was copied")
	}
	busy, err := start(srv, []int32{1}, 1000) // takes the one place of the second stage
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := runWith(srv, wire.RunArgs{Session: 102, From: 100, At: 6, Tokens: more}, 3); err == nil || !strings.Contains(err.Error(), wire.ErrBusy) {
		t.Errorf("a copy through a stage at its session limit: %v", err)
	}
	if n.b.sessions.get(101) != nil || n.b.sessions.get(102) != nil || n.b.sessions.get(100) == nil {
		t.Error("a refused copy changed the sessions")
	}
	busy.free()
	await(t, "the stages to be free of the refused copy", func() bool {
		l, k := n.counts()
		return slices.Equal(l, []int{0, 0, 0}) && slices.Equal(k, []int{1, 1, 1})
	})
	cp := copyOut(t, srv, 103, 100, 6, more, 3) // the source is as it was: the same copy now goes through
	if len(cp.ids()) != 3 {
		t.Errorf("a copy after the refusals: %v", cp.ids())
	}
	cp.free()
	if _, _, err := runWith(srv, wire.RunArgs{Session: 104, From: 100, At: 7, Tokens: more}, 3); err == nil {
		t.Error("a copy at a position that is no prefix mark")
	}

	// A path with a stage that does not copy.
	m := newNetwork(t)
	m.startConsumer("a", 0, 8, keeps(2))
	m.startConsumer("b", 8, 16, keeps(2))
	m.startConsumer("c", 16, 24, keeps(2))
	m.awaitComplete(true)
	forkless(m, 8)
	ms := m.server("s")
	s, rep, err := runWith(ms, wire.RunArgs{Session: 100, Tokens: prompt, Prefix: 6}, 3)
	if err == nil {
		err = s.read(4)
	}
	if err != nil || rep.Prefix != 0 {
		t.Fatalf("a session through a stage that does not copy: %v, reply %+v", err, rep)
	}
	if kept, err := s.keep(); err != nil || kept.Prefix != 0 {
		t.Fatalf("kept: %+v, %v", kept, err)
	}
	if _, _, err := runWith(ms, wire.RunArgs{Session: 101, From: 100, At: 6, Tokens: more}, 3); err == nil {
		t.Error("a session was copied through a stage that does not copy")
	}
	if cont := runOut(t, ms, 100, 12, []int32{8}, nil, 2); len(cont.ids()) != 2 {
		t.Errorf("the source after the refusal: %v", cont.ids())
	}
}

// Through a peered bridge a copy works as at home, for a stage that runs it and one that keeps its state. A peer can
// ask its consumers of a bridge to copy only the sessions it runs there: another's, here a session of the first bridge,
// is not passed on, and the peer hears so.
func TestFederationFork(t *testing.T) {
	a := newNetwork(t)
	b := a.bridge("bridge2")
	b.dials(a)
	a.startConsumer("c1", 0, 8, keeps(4))
	b.startConsumer("c2", 8, 16, keeps(4))
	a.startConsumer("c3", 16, 24, keeps(4))
	srv := a.server("server")
	a.awaitComplete(true)
	system, tail, more := []int32{3, 1, 4, 1, 5, 9}, []int32{2, 6, 5, 3}, []int32{7, 7, 2}
	prompt := slices.Concat(system, tail)
	fresh := runOut(t, srv, 1, 0, slices.Concat(system, more), nil, 3)
	fresh.free()

	src, rep, err := runWith(srv, wire.RunArgs{Session: 100, Tokens: prompt, Prefix: 6}, 1000)
	if err == nil {
		err = src.read(1)
	}
	if err != nil || rep.Prefix != 6 || !strings.HasPrefix(src.path[1], b.b.fp+":") {
		t.Fatalf("a session through the peer: %v, reply %+v, path %v", err, rep, src.path)
	}
	cp := copyOut(t, srv, 101, 100, 6, more, 3) // the peer's stage runs the source
	if !slices.Equal(cp.ids(), fresh.ids()) {
		t.Errorf("a copy of a running session through the peer: %v, a fresh session: %v", cp.ids(), fresh.ids())
	}
	cp.free()
	src.free()

	src, _, err = runWith(srv, wire.RunArgs{Session: 200, Tokens: prompt, Prefix: 6}, 3)
	if err == nil {
		err = src.read(4)
	}
	if kept, err2 := src.keep(); err != nil || err2 != nil || kept.Prefix != 6 {
		t.Fatalf("kept through the peer: %+v, %v, %v", kept, err, err2)
	}
	await(t, "the peer to count the kept session", func() bool { _, kept := a.counts(); return slices.Equal(kept, []int{1, 1, 1}) })
	cp = copyOut(t, srv, 201, 200, 6, more, 3) // the peer's stage keeps the source
	if !slices.Equal(cp.ids(), fresh.ids()) {
		t.Errorf("a copy of a kept session through the peer: %v, a fresh session: %v", cp.ids(), fresh.ids())
	}
	cp.free()

	// The peer asks for a copy of session 200, which the first bridge runs: its consumer there is a stage of it, but not
	// for that peer.
	pa := b.b.peerOf(a.b.fp)
	own := b.b.registry.of(pa)
	if pa == nil || len(own) == 0 {
		t.Fatal("the second bridge does not know the first one's consumers")
	}
	target := own[0]
	r := &run{id: 900, path: []*node{target}, answers: make(chan answer, 1), wake: make(chan struct{})}
	b.b.sessions.mu.Lock()
	b.b.sessions.m[900] = r
	b.b.sessions.mu.Unlock()
	pa.conn.Send(&wire.Msg{To: target.id, Assign: &wire.Assign{Session: 900, From: 200, At: 6, Pred: target.id, Succ: target.id, First: true, Head: true}})
	select {
	case ans := <-r.answers:
		if ans.a.Err == "" || ans.a.Busy {
			t.Errorf("the answer to a copy of another bridge's session: %+v", ans.a)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the peer heard nothing of its copy of a session that is not its own")
	}
	if home, known := a.b.edges.home(900); known || home != nil {
		t.Error("the first bridge took up a session it refused")
	}
	await(t, "the stages to be free of the refused copy", func() bool { live, _ := a.counts(); return slices.Equal(live, []int{0, 0, 0}) })
	if cont := runOut(t, srv, 200, 12, []int32{8}, nil, 2); len(cont.ids()) != 2 {
		t.Errorf("the source after the peer's refused copy: %v", cont.ids())
	}
}
