package bridge

import (
	"cmp"
	"fmt"
	"log"
	"maps"
	"math/rand/v2"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"splitmeshai/internal/wire"
)

// node is one consumer the bridge can route sessions through: one of its own, connected to it, or one a peer bridge
// told it about, reached through that peer.
type node struct {
	id       string
	info     wire.Info
	conn     *wire.Conn // its connection, or its bridge's
	peer     *peer      // the bridge it is attached to; nil for the bridge's own
	joined   time.Time
	lastSeen atomic.Int64 // unix nanoseconds of the last message from it
	sessions atomic.Int32 // sessions it is a stage of, as far as this bridge knows
	kept     atomic.Int32 // sessions whose state it keeps for a continue, which sessions does not count
	dead     atomic.Bool
	rtt      atomic.Int64 // the round trip of its connection to its own bridge, in nanoseconds; 0: not known

	mu       sync.Mutex
	announce *wire.Announce           // how its UDP socket can be reached, once it said so
	links    map[string]time.Duration // the round trips of its direct links by peer, as it last said: replaced, never changed
}

func (n *node) local() bool { return n.peer == nil }

// pin counts a session of this bridge on (1) or off (-1) one of its own nodes.
func (n *node) pin(d int32) {
	if n.local() {
		n.sessions.Add(d)
	}
}

func (n *node) touch(now time.Time) { n.lastSeen.Store(now.UnixNano()) }

func (n *node) announced() *wire.Announce {
	n.mu.Lock()
	defer n.mu.Unlock()
	return n.announce
}

// linked is what the node last said of its direct links.
func (n *node) linked() map[string]time.Duration {
	n.mu.Lock()
	defer n.mu.Unlock()
	return n.links
}

func (n *node) status() wire.ConsumerStatus {
	st := wire.ConsumerStatus{ID: n.id, Key: n.info.Key, Host: n.info.Host, Addr: n.info.Addr, Sessions: int(n.sessions.Load()),
		MaxSessions: n.info.MaxSessions, Kept: int(n.kept.Load()), Joined: n.joined, LastSeen: time.Unix(0, n.lastSeen.Load()), Seed: n.info.Seed,
		RTT: time.Duration(n.rtt.Load())}
	if a := n.announced(); a != nil {
		st.NAT = a.Kind
	}
	if n.peer != nil {
		st.Bridge = n.peer.fp
	}
	return st
}

// send passes a message on to the node: to its own connection, or to its bridge with the node's name on it.
func (n *node) send(m *wire.Msg) bool {
	if n.peer != nil {
		m.To = n.id
	}
	return n.conn.Send(m)
}

// group is one hosted model: its nodes by layer range, and what its consumers say of the model itself (about, from
// the first of them that says: Info's Arch, Context, Experts and ExpertsUsed).
type group struct {
	id                     string
	nlayers, hidden, vocab int
	configHash             string
	about                  wire.Info
	ranges                 map[wire.Range][]*node
	complete               bool
}

// registry holds the nodes grouped by model and range, tells which chains tile a model, and picks the nodes a
// session runs on.
type registry struct {
	self   string // the bridge's fingerprint, which starts its consumers' node ids
	mu     sync.Mutex
	models map[string]*group
	byID   map[string]*node
	seq    uint64
	ev     *events
	now    func() time.Time
	onDrop func(n *node) // called after a drop, outside the lock
}

func newRegistry(self string, ev *events, now func() time.Time) *registry {
	return &registry{self: self, models: map[string]*group{}, byID: map[string]*node{}, ev: ev, now: now}
}

// checkInfo refuses what no consumer can host.
func checkInfo(info *wire.Info) error {
	switch {
	case info.Model == "":
		return fmt.Errorf("consumer reports no model id")
	case !info.Layers.Valid(info.NLayers):
		return fmt.Errorf("consumer reports layers %s of %d", info.Layers, info.NLayers)
	case info.HasEmbed != (info.Layers.Layer0 == 0), info.HasHead != (info.Layers.Layer1 == info.NLayers):
		return fmt.Errorf("consumer reports layers %s of %d with embed=%v head=%v", info.Layers, info.NLayers, info.HasEmbed, info.HasHead)
	case info.Hidden <= 0, info.Vocab <= 0:
		return fmt.Errorf("consumer reports hidden %d, vocab %d", info.Hidden, info.Vocab)
	case info.Context < 0, info.Experts < 0, info.ExpertsUsed < 0, info.ExpertsUsed > info.Experts:
		return fmt.Errorf("consumer reports a context of %d and %d experts, %d per token", info.Context, info.Experts, info.ExpertsUsed)
	}
	return nil
}

// join registers one of the bridge's own consumers, which said what it hosts: info.ID holds its key's fingerprint,
// and the node id made of it comes back in the node. It refuses malformed infos and a consumer whose model differs in
// shape or config from the group already hosting that id.
func (r *registry) join(conn *wire.Conn, info wire.Info) (*node, error) {
	if err := checkInfo(&info); err != nil {
		return nil, err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.seq++
	n := &node{id: fmt.Sprintf("%s:%s-%d", r.self, info.ID, r.seq), info: info, conn: conn, joined: r.now()}
	return n, r.add(n)
}

// add puts a node into its model's group. Caller holds mu.
func (r *registry) add(n *node) error {
	info := &n.info
	g := r.models[info.Model]
	if g == nil {
		g = &group{id: info.Model, nlayers: info.NLayers, hidden: info.Hidden, vocab: info.Vocab, configHash: info.ConfigHash, ranges: map[wire.Range][]*node{}}
		r.models[info.Model] = g
	} else if g.nlayers != info.NLayers || g.hidden != info.Hidden || g.vocab != info.Vocab || g.configHash != info.ConfigHash {
		return fmt.Errorf("model %q is already hosted with a different config (layers %d, hidden %d, vocab %d, config %.8s; this consumer: %d, %d, %d, %.8s)",
			info.Model, g.nlayers, g.hidden, g.vocab, g.configHash, info.NLayers, info.Hidden, info.Vocab, info.ConfigHash)
	}
	if g.about.Arch == "" && info.Arch != "" { // a consumer older than these fields says nothing
		g.about = wire.Info{Arch: info.Arch, Context: info.Context, Experts: info.Experts, ExpertsUsed: info.ExpertsUsed}
	}
	info.ID = n.id
	n.touch(n.joined)
	g.ranges[info.Layers] = append(g.ranges[info.Layers], n)
	r.byID[n.id] = n
	r.ev.add(wire.Event{Kind: wire.EvConsumerJoined, Model: g.id, Layers: info.Layers, Consumer: n.id, Key: info.Key, Host: info.Host})
	r.recompute(g)
	return nil
}

// drop removes a node that left or misbehaved: what says why and goes into the event, err is the detail, which is
// only logged (transport errors name addresses). One of the bridge's own loses its connection; the sessions through
// the node are lost either way (onDrop).
func (r *registry) drop(n *node, what string, err error) {
	if !n.dead.CompareAndSwap(false, true) {
		return
	}
	r.mu.Lock()
	delete(r.byID, n.id)
	if g := r.models[n.info.Model]; g != nil {
		g.ranges[n.info.Layers] = slices.DeleteFunc(g.ranges[n.info.Layers], func(x *node) bool { return x == n })
		if len(g.ranges[n.info.Layers]) == 0 {
			delete(g.ranges, n.info.Layers)
		}
		r.ev.add(wire.Event{Kind: wire.EvConsumerLeft, Model: g.id, Layers: n.info.Layers, Consumer: n.id, Key: n.info.Key, Host: n.info.Host, Msg: what})
		if len(g.ranges) == 0 {
			if g.complete {
				log.Printf("model %q: split incomplete (no consumers left)", g.id)
				r.ev.add(wire.Event{Kind: wire.EvSplitIncomplete, Model: g.id, Msg: "no consumers connected"})
			}
			delete(r.models, g.id)
		} else {
			r.recompute(g)
		}
	}
	r.mu.Unlock()
	log.Printf("consumer %s (%s, layers %s) dropped: %s: %v", n.id, n.info.Host, n.info.Layers, what, err)
	if n.local() {
		n.conn.Close(fmt.Errorf("dropped: %s", what))
	}
	if r.onDrop != nil {
		r.onDrop(n)
	}
}

// sync makes the registry's view of a peer's consumers what the peer's snapshot says: new ones join, those it no
// longer lists leave, and the others get their session count and announcement. A node the peer may not speak for (an
// id that is not its own, or one that another connection holds), and one no consumer could be, is left out.
func (r *registry) sync(p *peer, nodes []wire.Node, now time.Time) {
	seen := map[string]bool{}
	r.mu.Lock()
	for i := range nodes {
		nd := &nodes[i]
		id := nd.Info.ID
		n := r.byID[id]
		if !p.owns(id) || seen[id] || len(seen) >= maxPeerNodes || n != nil && n.peer != p {
			continue
		}
		if n == nil {
			if err := checkInfo(&nd.Info); err != nil {
				continue
			}
			n = &node{id: id, info: nd.Info, conn: p.conn, peer: p, joined: nd.Joined}
			n.info.Addr = ""
			if err := r.add(n); err != nil {
				log.Printf("peer bridge %s: consumer %s: %v", p.fp, id, err)
				continue
			}
		}
		seen[id] = true
		if nd.Announce != nil && checkAnnounce(nd.Announce, "") != nil {
			nd.Announce = nil
		}
		n.sessions.Store(int32(nd.Sessions))
		n.kept.Store(int32(nd.Kept))
		n.rtt.Store(int64(max(nd.RTT, 0)))
		n.touch(now)
		if len(nd.Links) > maxLinks {
			nd.Links = nil
		}
		n.mu.Lock()
		n.announce, n.links = nd.Announce, nd.Links
		n.mu.Unlock()
	}
	var gone []*node
	for id, n := range r.byID {
		if n.peer == p && !seen[id] {
			gone = append(gone, n)
		}
	}
	r.mu.Unlock()
	for _, n := range gone {
		r.drop(n, "left its bridge", nil)
	}
}

// of lists the consumers a peer told of.
func (r *registry) of(p *peer) []*node {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []*node
	for _, n := range r.byID {
		if n.peer == p {
			out = append(out, n)
		}
	}
	return out
}

// get finds a live node by id.
func (r *registry) get(id string) *node {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.byID[id]
}

// recompute updates the group's completeness and announces a change. Caller holds mu.
func (r *registry) recompute(g *group) {
	path, _ := plan(g.nlayers, g.liveRanges())
	complete := path != nil
	if complete == g.complete {
		return
	}
	g.complete = complete
	log.Printf("model %q: split complete=%v", g.id, complete)
	if complete {
		r.ev.add(wire.Event{Kind: wire.EvSplitComplete, Model: g.id})
	} else {
		r.ev.add(wire.Event{Kind: wire.EvSplitIncomplete, Model: g.id, Msg: r.problem(g)})
	}
}

// free reports whether a node may take one more session.
func (n *node) free(skip map[*node]bool) bool {
	return !n.info.Seed && !skip[n] && (n.info.MaxSessions <= 0 || int(n.sessions.Load()) < n.info.MaxSessions)
}

// freeRanges are the hosted ranges with a node that may take one more session.
func (g *group) freeRanges(skip map[*node]bool) []wire.Range {
	rs := make([]wire.Range, 0, len(g.ranges))
	for rg, ns := range g.ranges {
		if slices.ContainsFunc(ns, func(n *node) bool { return n.free(skip) }) {
			rs = append(rs, rg)
		}
	}
	return rs
}

// liveRanges are the ranges some node hosts. Seeders only serve files, so a range only they offer is missing.
func (g *group) liveRanges() []wire.Range {
	rs := make([]wire.Range, 0, len(g.ranges))
	for rg, ns := range g.ranges {
		if slices.ContainsFunc(ns, func(n *node) bool { return !n.info.Seed }) {
			rs = append(rs, rg)
		}
	}
	return rs
}

// chunks are the ranges nodes host or seed, by first layer, then last: the chunks pull numbers from 1.
func (g *group) chunks() []wire.Range {
	rs := slices.Collect(maps.Keys(g.ranges))
	slices.SortFunc(rs, func(a, b wire.Range) int {
		return cmp.Or(cmp.Compare(a.Layer0, b.Layer0), cmp.Compare(a.Layer1, b.Layer1))
	})
	return rs
}

// problem is the error text for a group that does not tile its model. Caller holds mu.
func (r *registry) problem(g *group) string {
	rs := g.liveRanges()
	if len(rs) == 0 { // only seeders are left
		return fmt.Sprintf("%s: model %q: no consumer hosts its layers", wire.ErrIncomplete, g.id)
	}
	path, missing := plan(g.nlayers, rs)
	if path != nil {
		return ""
	}
	counts := map[wire.Range]int{}
	for rg, ns := range g.ranges {
		for _, n := range ns {
			if !n.info.Seed {
				counts[rg]++
			}
		}
	}
	if len(missing) == 0 {
		return fmt.Sprintf("%s: model %q: the hosted ranges do not line up (have %s)", wire.ErrIncomplete, g.id, rangeList(counts))
	}
	parts := make([]string, len(missing))
	for i, m := range missing {
		parts[i] = m.String()
	}
	return fmt.Sprintf("%s: model %q: no consumer hosts layers %s (have %s)", wire.ErrIncomplete, g.id, strings.Join(parts, ", "), rangeList(counts))
}

// resolve finds the group for a model id; "" means the only hosted model. Caller holds mu.
func (r *registry) resolve(model string) (*group, error) {
	if g := r.models[model]; g != nil {
		return g, nil
	}
	ids := slices.Sorted(maps.Keys(r.models))
	switch {
	case len(ids) == 0:
		return nil, fmt.Errorf("%s: no consumers connected", wire.ErrIncomplete)
	case model == "" && len(ids) == 1:
		return r.models[ids[0]], nil
	case model == "":
		return nil, fmt.Errorf("%s \"\": several models are hosted (%s); name one", wire.ErrNoModel, strings.Join(ids, ", "))
	}
	return nil, fmt.Errorf("%s %q (hosted: %s)", wire.ErrNoModel, model, strings.Join(ids, ", "))
}

// route picks the nodes a new session runs on: the fewest-hop chain of ranges, and on each range the node with the
// fewest sessions, one of the bridge's own before a peer's and at random among equals, skipping seeders, nodes at
// their session limit and those in skip (which just refused a session). It returns the model id and the path, with
// the session counted on each of the bridge's own nodes (pin): a peer's node is counted by its own bridge, which says
// so in its next snapshot.
func (r *registry) route(model string, skip map[*node]bool) (string, []*node, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	g, err := r.resolve(model)
	if err != nil {
		return "", nil, err
	}
	path, _ := plan(g.nlayers, g.freeRanges(skip))
	if path == nil {
		if full, _ := plan(g.nlayers, g.liveRanges()); full != nil {
			return "", nil, fmt.Errorf("%s: every chain of consumers of model %q has one at its session limit", wire.ErrBusy, g.id)
		}
		return "", nil, fmt.Errorf("%s", r.problem(g))
	}
	return g.reserve(path, skip)
}

// reserve pins a planned path under the registry lock. Continues, forks and peer assignments can still take slots.
func (g *group) reserve(path []wire.Range, skip map[*node]bool) (string, []*node, error) {
	chosen := make([]*node, 0, len(path))
	for _, rg := range path {
		var best []*node
		rank := func(n *node) (int, bool) { return int(n.sessions.Load()), !n.local() }
		for _, n := range g.ranges[rg] {
			if !n.free(skip) {
				continue
			}
			if len(best) > 0 {
				ns, nr := rank(n)
				bs, br := rank(best[0])
				switch c := cmp.Or(cmp.Compare(ns, bs), cmp.Compare(b2i(nr), b2i(br))); {
				case c > 0:
					continue
				case c < 0:
					best = best[:0]
				}
			}
			best = append(best, n)
		}
		if len(best) == 0 {
			unpin(chosen)
			return "", nil, fmt.Errorf("%s: no free consumer for layers %s of model %q", wire.ErrBusy, rg, g.id)
		}
		n := best[rand.IntN(len(best))]
		n.pin(1)
		chosen = append(chosen, n)
	}
	return g.id, chosen, nil
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

// chunkRange maps a 1-based chunk number of a model to its layer range (seeded ones included, see chunks) and the
// nodes hosting or seeding that range.
func (r *registry) chunkRange(model string, chunk int) (string, wire.Range, []*node, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	g, err := r.resolve(model)
	if err != nil {
		return "", wire.Range{}, nil, err
	}
	rs := g.chunks()
	if chunk < 1 || chunk > len(rs) {
		parts := make([]string, len(rs))
		for i, rg := range rs {
			parts[i] = fmt.Sprintf("%d=%s", i+1, rg)
		}
		return "", wire.Range{}, nil, fmt.Errorf("model %q has chunks %s, not %d", g.id, strings.Join(parts, " "), chunk)
	}
	return g.id, rs[chunk-1], slices.Clone(g.ranges[rs[chunk-1]]), nil
}

// own lists the bridge's own live consumers.
func (r *registry) own() []*node {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []*node
	for _, n := range r.byID {
		if n.local() {
			out = append(out, n)
		}
	}
	return out
}

// composition snapshots every hosted model.
func (r *registry) composition() []wire.ModelComposition {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]wire.ModelComposition, 0, len(r.models))
	for _, id := range slices.Sorted(maps.Keys(r.models)) {
		g := r.models[id]
		m := wire.ModelComposition{ID: g.id, NLayers: g.nlayers, Hidden: g.hidden, Vocab: g.vocab, Complete: g.complete, Chunks: []wire.ChunkGroup{},
			Arch: g.about.Arch, Context: g.about.Context, Experts: g.about.Experts, ExpertsUsed: g.about.ExpertsUsed}
		if !g.complete {
			m.Problem = r.problem(g)
			_, m.Missing = plan(g.nlayers, g.liveRanges())
		}
		for _, rg := range g.chunks() {
			cg := wire.ChunkGroup{Layers: rg, Embed: rg.Layer0 == 0, Head: rg.Layer1 == g.nlayers, Consumers: []wire.ConsumerStatus{}}
			for _, n := range g.ranges[rg] {
				cg.Consumers = append(cg.Consumers, n.status())
			}
			sort.Slice(cg.Consumers, func(i, j int) bool { return cg.Consumers[i].ID < cg.Consumers[j].ID })
			m.Chunks = append(m.Chunks, cg)
		}
		out = append(out, m)
	}
	return out
}
