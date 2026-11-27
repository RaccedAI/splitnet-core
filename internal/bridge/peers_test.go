package bridge

import (
	"slices"
	"strings"
	"testing"
	"time"

	"splitmeshai/internal/wire"
)

// quiet reports whether no consumer of the bridge is a stage of a session any more.
func (n *network) quiet() bool {
	for _, c := range n.b.registry.own() {
		if c.sessions.Load() != 0 {
			return false
		}
	}
	return true
}

// Two bridges that peer share their consumers: a session of either runs through both, its frames over direct links
// between consumers of different bridges once those are up, and a bridge that leaves takes the sessions through its
// consumers with it.
func TestFederation(t *testing.T) {
	a := newNetwork(t)
	b := a.bridge("bridge2")
	b.dials(a)
	a.startConsumer("c1", 0, 8, direct, wide(300))
	b.startConsumer("c2", 8, 16, direct, wide(300), slow(time.Millisecond))
	a.startConsumer("c3", 16, 24, direct, wide(300))
	srvA, srvB := a.server("server"), b.server("server2")
	a.awaitComplete(true)
	b.awaitComplete(true)
	await(t, "the announcements", func() bool {
		for _, n := range []*network{a, b} {
			for _, g := range n.b.Composition().Models[0].Chunks {
				if g.Consumers[0].NAT != wire.NATDirect {
					return false
				}
			}
		}
		return true
	})

	// Each bridge lists the other as a peer, and the consumer it only knows through it as that bridge's.
	comp := a.b.Composition()
	if len(comp.Peers) != 1 || comp.Peers[0].ID != b.b.fp || comp.Peers[0].Role != "bridge" || comp.Peers[0].Host == "" {
		t.Fatalf("the home bridge's peers: %+v", comp.Peers)
	}
	for i, g := range comp.Models[0].Chunks {
		want := map[bool]string{true: b.b.fp, false: ""}[i == 1]
		if c := g.Consumers[0]; c.Bridge != want || strings.HasPrefix(c.ID, b.b.fp+":") != (i == 1) || c.Addr != "" && i == 1 {
			t.Errorf("chunk %d: consumer %+v, want it attached to bridge %q", i, c, want)
		}
	}
	if peers := b.b.Composition().Peers; len(peers) != 1 || peers[0].ID != a.b.fp {
		t.Fatalf("the other bridge's peers: %+v", peers)
	}

	// A session of each bridge, through the consumers of both.
	sa := generate(t, srvA, []int32{1, 2, 3}, 12)
	if !slices.Equal(sa.ids(), echo(3, 12)) || len(sa.path) != 3 || !strings.HasPrefix(sa.path[1], b.b.fp+":") || !strings.HasPrefix(sa.path[0], a.b.fp+":") {
		t.Fatalf("a session of the first bridge: tokens %v (want %v), path %v", sa.ids(), echo(3, 12), sa.path)
	}
	sb := generate(t, srvB, []int32{4}, 40)
	if !slices.Equal(sb.ids(), echo(4, 40)) || sb.end.Why != wire.WhyLength {
		t.Fatalf("a session of the second bridge: tokens %v, ended %+v", sb.ids(), sb.end)
	}
	// By now the links are up: the hidden states of the last steps went from consumer to consumer, across bridges.
	for _, tk := range sb.got[30:] {
		if len(tk.Hops) != 3 || !tk.Hops[1].Direct || !tk.Hops[2].Direct {
			t.Fatalf("a late step's hops: %+v", tk.Hops)
		}
	}
	await(t, "the consumers to be free again", func() bool { return a.quiet() && b.quiet() })

	// The second bridge leaves in the middle of a session of the first: the session is lost (its server would replay
	// it), the bridge's consumer is gone from the first one's view, and the model is incomplete.
	long, err := start(srvA, []int32{1}, 2000)
	if err != nil {
		t.Fatal(err)
	}
	if err := long.read(5); err != nil {
		t.Fatal(err)
	}
	b.stop()
	if err := long.read(2001); err != nil || long.end.Why != wire.WhyLost || !strings.HasPrefix(long.end.Err, wire.ErrSessionLost) {
		t.Fatalf("after the peer left: %v, ended %+v after %d tokens", err, long.end, len(long.got))
	}
	long.free()
	a.awaitComplete(false)
	if comp := a.b.Composition(); len(comp.Peers) != 0 || len(comp.Models[0].Chunks) != 2 {
		t.Errorf("after the peer left: peers %+v, %d chunks", comp.Peers, len(comp.Models[0].Chunks))
	}
	await(t, "the first bridge's consumers to be free again", a.quiet)
}

// Two bridges that only peer with a third reach each other's consumers through it, for its sessions: every frame
// between them goes by way of the session's home.
func TestFederationViaHome(t *testing.T) {
	home := newNetwork(t)
	x, y := home.bridge("x"), home.bridge("y")
	x.dials(home)
	y.dials(home)
	x.startConsumer("c1", 0, 12)
	y.startConsumer("c2", 12, 24, slow(time.Millisecond))
	srv := home.server("server")
	home.awaitComplete(true)
	if len(x.b.Composition().Peers) != 1 || len(y.b.Composition().Models) != 1 || y.b.Composition().Models[0].Complete {
		t.Fatalf("the outer bridges see more than their own consumers and the home: %+v", y.b.Composition())
	}
	s := generate(t, srv, []int32{1, 2, 3}, 30)
	if !slices.Equal(s.ids(), echo(3, 30)) || !strings.HasPrefix(s.path[0], x.b.fp+":") || !strings.HasPrefix(s.path[1], y.b.fp+":") {
		t.Fatalf("tokens %v (want %v), path %v", s.ids(), echo(3, 30), s.path)
	}
	// The home knows the round trips of its peers and, from them, of their consumers: a frame between the two takes
	// all four connections.
	home.awaitRTTs()
	// Two sessions at once, and both bridges' consumers are free again when they are over.
	s1, err1 := start(srv, []int32{5}, 20)
	s2, err2 := start(srv, []int32{6}, 20)
	if err1 != nil || err2 != nil {
		t.Fatal(err1, err2)
	}
	if err := s1.read(21); err != nil || !slices.Equal(s1.ids(), echo(5, 20)) {
		t.Fatalf("the first of two: %v, %v", s1.ids(), err)
	}
	if h := s1.got[10].Hops[1]; h.Direct || h.Ping <= 0 {
		t.Errorf("a hop between two peers' consumers: %+v has no round trip", h)
	}
	if err := s2.read(21); err != nil || !slices.Equal(s2.ids(), echo(6, 20)) {
		t.Fatalf("the second of two: %v, %v", s2.ids(), err)
	}
	s1.free()
	s2.free()
	await(t, "the consumers to be free again", func() bool { return x.quiet() && y.quiet() })
	await(t, "the bridges to forget the sessions' edges", func() bool {
		left := 0
		for _, n := range []*network{home, x, y} {
			n.b.edges.mu.Lock()
			left += len(n.b.edges.m)
			n.b.edges.mu.Unlock()
		}
		return left == 0
	})
}

// Two bridges that dial each other end up with one connection, the one the bridge with the lower fingerprint dialed,
// and it works.
func TestPeersDialEachOther(t *testing.T) {
	a := newNetwork(t)
	b := a.bridge("bridge2")
	a.dials(b)
	b.dials(a)
	a.startConsumer("c1", 0, 12)
	b.startConsumer("c2", 12, 24)
	srv := a.server("server")
	a.awaitComplete(true)
	settled := func() bool {
		pa, pb := a.b.peerOf(b.b.fp), b.b.peerOf(a.b.fp)
		return pa != nil && pb != nil && pa.dialed == (a.b.fp < b.b.fp) && pb.dialed == (b.b.fp < a.b.fp)
	}
	await(t, "the two to agree on a connection", settled)
	time.Sleep(3 * redialPeer / 2) // the loser of the two dials would try again by now, if it did
	if !settled() || len(a.b.peerList()) != 1 || len(b.b.peerList()) != 1 {
		t.Fatalf("the peers did not keep the lower fingerprint's connection")
	}
	a.awaitComplete(true)
	if s := generate(t, srv, []int32{1, 2, 3}, 8); !slices.Equal(s.ids(), echo(3, 8)) {
		t.Fatalf("tokens %v, want %v", s.ids(), echo(3, 8))
	}
}

// A peer speaks for its own consumers only: of what it tells, a node under another bridge's name, one that repeats,
// and one that no consumer could be are left out; a consumer it stops listing leaves.
func TestPeerSnapshot(t *testing.T) {
	ev := newEvents(time.Now)
	r := newRegistry("aaaa", ev, time.Now)
	p := &peer{fp: "bbbb"}
	told := func(id string, l0, l1 int) wire.Node {
		info := echoInfo("far", l0, l1)
		info.ID, info.Addr = id, "203.0.113.5:999"
		return wire.Node{Info: info, Sessions: 3, Joined: time.Now(),
			Announce: &wire.Announce{Addr: "203.0.113.5:4000", Local: "10.0.0.2:4000", Kind: wire.NATStun, Pub: make([]byte, 32)}}
	}
	bad := told("bbbb:k-9", 8, 16)
	bad.Info.Hidden = 0
	odd := told("bbbb:k-3", 16, 24)
	odd.Announce.Kind = "teleport"
	r.sync(p, []wire.Node{told("bbbb:k-1", 0, 8), told("aaaa:k-2", 8, 16), told("cccc:k-1", 8, 16), told("bbbb:k-1", 8, 16), bad, odd}, time.Now())
	if len(r.byID) != 2 || len(r.of(p)) != 2 {
		t.Fatalf("registered %d nodes, want the peer's two", len(r.byID))
	}
	n := r.get("bbbb:k-1")
	if n == nil || n.local() || n.sessions.Load() != 3 || n.info.Addr != "" || n.info.Layers.Layer1 != 8 || n.status().Bridge != "bbbb" || n.status().NAT != wire.NATStun {
		t.Fatalf("the peer's consumer: %+v", n)
	}
	if o := r.get("bbbb:k-3"); o == nil || o.announced() != nil {
		t.Errorf("a consumer with a bad announcement: %+v", o)
	}
	// Another connection may not take over a node that this one told of.
	q := &peer{fp: "bbbb"}
	r.sync(q, []wire.Node{told("bbbb:k-1", 0, 8)}, time.Now())
	if r.get("bbbb:k-1").peer != p || len(r.of(q)) != 0 {
		t.Error("a second connection took over the first one's consumer")
	}
	var dropped []string
	r.onDrop = func(n *node) { dropped = append(dropped, n.id) }
	one := told("bbbb:k-1", 0, 8)
	one.Sessions = 0
	r.sync(p, []wire.Node{one}, time.Now())
	if !slices.Equal(dropped, []string{"bbbb:k-3"}) || r.get("bbbb:k-1").sessions.Load() != 0 {
		t.Errorf("after the next snapshot: dropped %v, sessions %d", dropped, r.get("bbbb:k-1").sessions.Load())
	}
}

// TestPings checks the round trips a path's edges get by where their two stages are attached.
func TestPings(t *testing.T) {
	p, q := &peer{fp: "p"}, &peer{fp: "q"}
	p.rtt.Store(100)
	q.rtt.Store(1000)
	mk := func(id string, at *peer, rtt int64, links map[string]time.Duration) *node {
		n := &node{id: id, peer: at, links: links}
		n.rtt.Store(rtt)
		return n
	}
	a, b := mk("a", nil, 1, map[string]time.Duration{"b": 7, "c": -5}), mk("b", nil, 2, nil)
	c, d, e := mk("c", p, 4, nil), mk("d", p, 8, nil), mk("e", q, 16, nil)
	u := mk("u", nil, 0, nil) // not measured yet
	for _, tc := range []struct {
		name string
		path []*node
		want [][2]int64 // per stage: through the bridges, over the link
	}{
		{"a ring of one has no edge", []*node{a}, [][2]int64{{0, 0}}},
		{"two of this bridge, one link reported", []*node{a, b}, [][2]int64{{3, 0}, {3, 7}}},
		{"this bridge's and a peer's: by way of the peer", []*node{a, c}, [][2]int64{{105, 0}, {105, 0}}},
		{"two of one peer: past this bridge", []*node{c, d}, [][2]int64{{12, 0}, {12, 0}}},
		{"two peers': by way of both", []*node{c, e}, [][2]int64{{1120, 0}, {1120, 0}}},
		{"a stage not measured yet takes its two edges with it", []*node{a, u, b}, [][2]int64{{3, 0}, {0, 0}, {0, 0}}},
	} {
		if got := pings(tc.path); !slices.Equal(got, tc.want) {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
	}
}

// A session through a peer's consumer is kept and continued like one of the home's own: the peer passes Keep on and
// counts the state its consumer keeps. A consumer that keeps no sessions, behind the peer, makes its sessions
// unkeepable.
func TestFederationKeep(t *testing.T) {
	a := newNetwork(t)
	b := a.bridge("bridge2")
	b.dials(a)
	a.startConsumer("c1", 0, 8, keeps(2))
	b.startConsumer("c2", 8, 16, keeps(2))
	a.startConsumer("c3", 16, 24, keeps(2))
	srv := a.server("server")
	a.awaitComplete(true)
	prompt := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
	s := runOut(t, srv, 100, 0, prompt, []int{6}, 3)
	if !strings.HasPrefix(s.path[1], b.b.fp+":") {
		t.Fatalf("the path %v does not go through the peer", s.path)
	}
	if rep, err := s.keep(); err != nil || rep.End != 12 || !slices.Equal(rep.Marks, []int{6}) {
		t.Fatalf("kept: %+v, %v", rep, err)
	}
	await(t, "the peer to count the kept session", func() bool {
		_, kept := a.counts()
		return slices.Equal(kept, []int{1, 1, 1})
	})
	if live, kept := b.counts(); live[1] != 0 || kept[1] != 1 {
		t.Errorf("the peer's own view of its consumer: sessions %v, kept %v", live, kept)
	}
	other := []int32{8, 8, 8, 8, 8}
	cont := runOut(t, srv, 100, 6, other, nil, 3)
	f := runOut(t, srv, 101, 0, append(slices.Clone(prompt[:6]), other...), nil, 3)
	f.free()
	if !slices.Equal(cont.ids(), f.ids()) {
		t.Errorf("continued through the peer: %v, a fresh session: %v", cont.ids(), f.ids())
	}
	cont.free()
	await(t, "the peer's consumer to be free", func() bool {
		live, kept := b.counts()
		return live[1] == 0 && kept[1] == 0
	})

	c := a.bridge("bridge3") // a peer whose consumer keeps no sessions
	c.dials(a)
	c.startConsumer("c4", 8, 16)
	a.startConsumer("c5", 16, 24) // a second path: which one a session takes is the bridge's pick
	await(t, "the third bridge's consumer", func() bool { return len(a.b.Composition().Models[0].Chunks[1].Consumers) == 2 })
	for id := uint64(200); id < 220; id++ {
		s := runOut(t, srv, id, 0, prompt, nil, 1)
		_, err := s.keep()
		if strings.HasPrefix(s.path[1], c.b.fp+":") {
			if err == nil || !strings.Contains(err.Error(), "keeps no sessions") {
				t.Fatalf("a session through a consumer that keeps none: %v", err)
			}
			return
		}
		s.free()
	}
	t.Fatal("no session went through the third bridge's consumer")
}
