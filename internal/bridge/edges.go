package bridge

import (
	"fmt"
	"slices"
	"sync"

	"splitmeshai/internal/wire"
)

// edges is what the bridge knows of the sessions that run through it: for each one, which bridge is its home (nil:
// this one) and which node each of its stages hands its frames to. A frame is relayed only along such an edge, so a
// consumer cannot have the bridges carry anything to anyone else.
type edges struct {
	mu sync.Mutex
	m  map[uint64]*sessEdges
}

type sessEdges struct {
	home  *peer             // the bridge that runs the session; nil for this one
	succ  map[string]string // a stage's node id: the node id of the stage after it
	local []*node           // of another bridge's session: this bridge's consumers that are stages of it
	kept  []*node           // and those that keep its state for a continue, which no longer count among their sessions
}

// ring records a session this bridge is home to: every stage's frames go to the next, and the last one's to the first.
func (e *edges) ring(session uint64, path []string) {
	s := &sessEdges{succ: map[string]string{}}
	for i, id := range path {
		s.succ[id] = path[(i+1)%len(path)]
	}
	e.mu.Lock()
	e.m[session] = s
	e.mu.Unlock()
}

// learn records that the peer home made n, one of this bridge's consumers, a stage of its session, between pred and
// succ: the two edges this bridge may be asked to carry frames along. It refuses a session that is another bridge's.
// A stage that keeps the session's state is taking up a continue of it.
func (e *edges) learn(session uint64, home *peer, n *node, pred, succ string) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	s := e.m[session]
	if s == nil {
		s = &sessEdges{home: home, succ: map[string]string{}}
		e.m[session] = s
	}
	if s.home != home || slices.Contains(s.local, n) {
		return false
	}
	if i := slices.Index(s.kept, n); i >= 0 {
		s.kept = slices.Delete(s.kept, i, i+1)
		n.kept.Add(-1)
	}
	s.succ[n.id], s.succ[pred] = succ, n.id
	s.local = append(s.local, n)
	n.sessions.Add(1)
	return true
}

// keep moves n, a stage of the session that the peer home runs, to the stages that keep its state, and reports whether
// it was a stage of it: the session's edges stay, so that what n says of it still reaches home.
func (e *edges) keep(session uint64, home *peer, n *node) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	s := e.m[session]
	if s == nil || s.home != home || home == nil {
		return false
	}
	i := slices.Index(s.local, n)
	if i < 0 {
		return false
	}
	s.local, s.kept = slices.Delete(s.local, i, i+1), append(s.kept, n)
	n.sessions.Add(-1)
	n.kept.Add(1)
	return true
}

// end takes n out of the session that the peer home runs, and reports whether it was a stage of it, live or keeping
// its state. The session's edges go with its last stage here.
func (e *edges) end(session uint64, home *peer, n *node) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	s := e.m[session]
	if s == nil || s.home != home || home == nil {
		return false
	}
	if i := slices.Index(s.local, n); i >= 0 {
		s.local = slices.Delete(s.local, i, i+1)
		n.sessions.Add(-1)
	} else if i := slices.Index(s.kept, n); i >= 0 {
		s.kept = slices.Delete(s.kept, i, i+1)
		n.kept.Add(-1)
	} else {
		return false
	}
	if len(s.local)+len(s.kept) == 0 {
		delete(e.m, session)
	}
	return true
}

// gone takes a consumer of this bridge that left out of the other bridges' sessions it was a stage of or kept: their
// homes hear that it left, and send no End for it.
func (e *edges) gone(n *node) {
	e.mu.Lock()
	defer e.mu.Unlock()
	for session, s := range e.m {
		s.local = slices.DeleteFunc(s.local, func(x *node) bool { return x == n })
		if s.kept = slices.DeleteFunc(s.kept, func(x *node) bool { return x == n }); s.home != nil && len(s.local)+len(s.kept) == 0 {
			delete(e.m, session)
		}
	}
}

// homed removes the sessions the peer home runs, and returns this bridge's consumers that were stages of each or kept
// its state.
func (e *edges) homed(home *peer) map[uint64][]*node {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := map[uint64][]*node{}
	for session, s := range e.m {
		if s.home == home && home != nil {
			for _, n := range s.local {
				n.sessions.Add(-1)
			}
			for _, n := range s.kept {
				n.kept.Add(-1)
			}
			out[session] = append(s.local, s.kept...)
			delete(e.m, session)
		}
	}
	return out
}

// stage reports whether n, one of this bridge's consumers, is a stage of the session that another bridge runs.
func (e *edges) stage(session uint64, n *node) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	s := e.m[session]
	return s != nil && slices.Contains(s.local, n)
}

// source reports whether n, one of this bridge's consumers, is a stage of the session that the peer home runs, or
// keeps its state: one that home may have it copy.
func (e *edges) source(session uint64, home *peer, n *node) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	s := e.m[session]
	return s != nil && s.home == home && home != nil && (slices.Contains(s.local, n) || slices.Contains(s.kept, n))
}

// has reports whether from hands its frames of the session to to.
func (e *edges) has(session uint64, from, to string) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	s := e.m[session]
	return s != nil && to != "" && s.succ[from] == to
}

// home is the peer bridge a session belongs to, nil for this bridge's own; known says whether the session is one this
// bridge knows of at all.
func (e *edges) home(session uint64) (home *peer, known bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	s := e.m[session]
	if s == nil {
		return nil, false
	}
	return s.home, true
}

func (e *edges) remove(session uint64) {
	e.mu.Lock()
	delete(e.m, session)
	e.mu.Unlock()
}

// relay passes a consumer's frame on to the stage after it, along an edge of its session and nowhere else: to that
// consumer when this bridge knows it (its own, or a peer's), else to the session's home bridge, which does.
func (b *Bridge) relay(from *node, m *wire.Msg) {
	r := m.Relay
	if !b.edges.has(r.Session, from.id, m.To) {
		return
	}
	if to := b.registry.get(m.To); to != nil {
		b.pass(to, from.id, r)
	} else if home, _ := b.edges.home(r.Session); home != nil && !send(home.conn, &wire.Msg{From: from.id, To: m.To, Relay: r}) {
		b.stuck(r.Session, m.To, from.id)
	}
}

// pass hands a frame that the node from sent to the consumer to, or to its bridge with its name on it.
func (b *Bridge) pass(to *node, from string, r *wire.Relay) {
	out := &wire.Msg{From: from, Relay: r}
	stage := to.id // a stage of the session that is this bridge's own consumer: the one it is for, else the one it is from
	if !to.local() {
		out.To, stage = to.id, from
	}
	if !send(to.conn, out) {
		b.stuck(r.Session, to.id, stage)
	}
}

// send queues a relayed frame, and reports whether the frame is on its way or is none to miss. A warm frame goes only
// to a connection with nothing to write, which is the one that cools: behind a queue of frames it would only take a
// place in it. Any other frame is dropped when the queue has no room for it: its session is lost then, where queueing
// it regardless would close the connection, and lose every session that runs through that consumer and every state it
// keeps.
func send(c *wire.Conn, m *wire.Msg) bool {
	if wire.IsWarm(m.Relay.Frame) {
		if c.Queued() == 0 {
			c.Offer(m)
		}
		return true
	}
	return c.Offer(m)
}

// stuck ends a session one of whose frames found no room on the way to the node to. A session of this bridge's own is
// lost, which its server replays. Another bridge's is that bridge's to end: it hears of it as from stage, a consumer of
// this bridge that is a stage of the session, and without that when its own stall time is up.
func (b *Bridge) stuck(session uint64, to, stage string) {
	why := fmt.Sprintf("%s: no room for a frame on the way to consumer %s", wire.ErrSessionLost, to)
	if r := b.sessions.get(session); r != nil {
		b.finish(r, wire.WhyLost, why)
	} else if home, _ := b.edges.home(session); home != nil {
		home.conn.Offer(&wire.Msg{From: stage, Fail: &wire.Fail{Session: session, Node: stage, Err: why, Lost: true}})
	}
}
