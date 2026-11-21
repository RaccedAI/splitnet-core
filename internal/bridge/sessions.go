package bridge

import (
	"context"
	"fmt"
	"math"
	"strings"
	"sync"
	"time"

	"splitmeshai/internal/wire"
)

const (
	assignTimeout = 10 * time.Second // for every stage to take a session
)

// run is one session this bridge is home to: the server connection it belongs to, the nodes it is pinned to, and the
// tokens its head has reported so far. The stages run it among themselves; the bridge set it up, collects its tokens
// for the server's long poll, and ends it.
type run struct {
	id      uint64
	owner   uint64 // the server connection that started it
	model   string
	path    []*node
	step0   int
	vocab   int32       // ids at or above it cannot be sampled
	answers chan answer // the stages' answers to their Assign

	mu       sync.Mutex
	tokens   []wire.TokenEvent // those its server has not acknowledged yet: the first is token number base
	base     int
	done     bool
	why, err string
	wake     chan struct{} // closed, and replaced, whenever tokens or done change
	progress time.Time     // when the head last reported a token or a pass
	polled   time.Time     // when its server last asked for it
	down     bool          // its stages were told to end it
}

type answer struct {
	from *node
	a    wire.Assigned
}

// sessions is the table of the sessions this bridge is home to.
type sessions struct {
	mu sync.Mutex
	m  map[uint64]*run
}

func (ss *sessions) get(id uint64) *run {
	ss.mu.Lock()
	defer ss.mu.Unlock()
	return ss.m[id]
}

func (ss *sessions) all() []*run {
	ss.mu.Lock()
	defer ss.mu.Unlock()
	out := make([]*run, 0, len(ss.m))
	for _, r := range ss.m {
		out = append(out, r)
	}
	return out
}

func validateRun(a *wire.RunArgs) error {
	switch {
	case a.Session == 0:
		return fmt.Errorf("a session needs a number")
	case len(a.Tokens) == 0 || len(a.Tokens) > wire.MaxTokens:
		return fmt.Errorf("a session starts from 1..%d tokens, got %d", wire.MaxTokens, len(a.Tokens))
	case a.MaxNew < 1 || a.MaxNew > wire.MaxTokens || a.Step0 < 0 || a.MaxToken < 0:
		return fmt.Errorf("bad budget (max new %d, step %d, max token %d)", a.MaxNew, a.Step0, a.MaxToken)
	case math.IsNaN(float64(a.Temp)) || math.IsNaN(float64(a.TopP)) || a.TopP > 1 || a.TopK < 0 || a.TopK > 1<<20:
		return fmt.Errorf("bad sampling parameters (temp %v, top_p %v, top_k %d)", a.Temp, a.TopP, a.TopK)
	}
	return nil
}

// start is Bridge.Run: it pins a new session to a path, has every stage take it and feeds the tokens to the first. A
// stage at its session limit only costs a try: the session is routed again around it.
func (b *Bridge) start(ctx context.Context, owner uint64, a wire.RunArgs) (wire.RunReply, error) {
	if err := validateRun(&a); err != nil {
		return wire.RunReply{}, err
	}
	skip := map[*node]bool{}
	for {
		model, path, err := b.registry.route(a.Model, skip)
		if err != nil {
			return wire.RunReply{}, err
		}
		now := b.now()
		r := &run{id: a.Session, owner: owner, model: model, path: path, step0: a.Step0, vocab: int32(path[0].info.Vocab),
			answers: make(chan answer, len(path)), wake: make(chan struct{}), progress: now, polled: now}
		if a.MaxToken > 0 && a.MaxToken < r.vocab {
			r.vocab = a.MaxToken
		}
		b.sessions.mu.Lock()
		if b.sessions.m[r.id] != nil {
			b.sessions.mu.Unlock()
			b.unpin(path)
			return wire.RunReply{}, fmt.Errorf("session %x exists", r.id)
		}
		b.sessions.m[r.id] = r
		b.sessions.mu.Unlock()
		busy, err := b.assign(ctx, r, &a)
		if err == nil {
			b.events.add(wire.Event{Kind: wire.EvSessionStarted, Session: fmt.Sprintf("%x", r.id), Model: model, Msg: pathIDs(path)})
			return wire.RunReply{Model: model, Path: strings.Fields(pathIDs(path))}, nil
		}
		b.free(r.id)
		if busy == nil {
			return wire.RunReply{}, err
		}
		skip[busy] = true // routed again, around the stage that had no room
	}
}

// passFor is how many tokens a pass of a model with that many floats per token may carry: the bridge's setting, or as
// many as fit a frame.
func (b *Bridge) passFor(hidden int) int {
	return max(1, min(b.cfg.Pass, (wire.MaxFrame-4096)/(4*hidden)))
}

// encFor is how a stage encodes the hidden states it sends to next: the bridge's setting, or raw when next does not
// say it reads that, as a consumer older than the encodings does not. An older stage sends raw whatever it is told.
func (b *Bridge) encFor(next *node) uint8 {
	if next.info.Encs>>b.cfg.Enc&1 == 0 {
		return wire.EncRaw
	}
	return b.cfg.Enc
}

// assign has every stage take the session, then feeds the tokens to the first: only then, so that no frame can reach
// a stage before its Assign. It returns the node that had no room, if that is why it failed.
func (b *Bridge) assign(ctx context.Context, r *run, a *wire.RunArgs) (busy *node, err error) {
	ids := make([]string, len(r.path))
	for i, n := range r.path {
		ids[i] = n.id
	}
	b.edges.ring(r.id, ids)
	n := len(r.path)
	for i, st := range r.path {
		as := &wire.Assign{Session: r.id, Index: i, Pred: ids[(i+n-1)%n], Succ: ids[(i+1)%n], First: i == 0, Head: i == n-1, Pass: b.passFor(st.info.Hidden),
			Enc: b.encFor(r.path[(i+1)%n])}
		if as.Head {
			s := a.Sampling
			as.Sampling = &s
		}
		if !st.send(&wire.Msg{Assign: as}) {
			return nil, lostErr(st, "it could not be reached")
		}
	}
	b.link(r.path) // made while the prompt goes through the relay
	timeout := time.NewTimer(assignTimeout)
	defer timeout.Stop()
	for range r.path {
		select {
		case ans := <-r.answers:
			switch {
			case ans.a.Busy:
				return ans.from, fmt.Errorf("%s: consumer %s (layers %s) is at its session limit", wire.ErrBusy, ans.from.id, ans.from.info.Layers)
			case ans.a.Err != "":
				return nil, fmt.Errorf("consumer %s (layers %s): %s", ans.from.id, ans.from.info.Layers, ans.a.Err)
			}
		case <-timeout.C:
			return nil, fmt.Errorf("%s: a consumer did not take the session within %v", wire.ErrSessionLost, assignTimeout)
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	f := wire.Frame{Kind: wire.KindTokens, Session: r.id, T: len(a.Tokens), Payload: wire.Tokens(a.Tokens)}
	if !r.path[0].send(&wire.Msg{Relay: &wire.Relay{Session: r.id, Frame: f.Append(nil)}}) {
		return nil, lostErr(r.path[0], "it could not be reached")
	}
	return nil, nil
}

func lostErr(n *node, what string) error {
	return fmt.Errorf("%s: consumer %s (layers %s): %s", wire.ErrSessionLost, n.id, n.info.Layers, what)
}

// unpin gives the nodes of a path their session back.
func (b *Bridge) unpin(path []*node) {
	for _, n := range path {
		n.pin(-1)
	}
}

// assigned takes a stage's answer to its Assign.
func (b *Bridge) assigned(from *node, a *wire.Assigned) {
	if r := b.sessions.get(a.Session); r != nil && contains(r.path, from) {
		select {
		case r.answers <- answer{from, *a}:
		default: // more answers than stages: one of them repeats itself
		}
	}
}

// pings is, for each stage of a path, the round trip of the edge that leads to it from the stage before, by the two
// ways a frame can take it: [0] through the bridges (the two consumers' connections to their own, and when those
// differ the connections between them and this bridge, which a relayed frame of its sessions crosses), [1] over the
// consumers' direct link, as the sender measures it. 0 where a part of it is not known; a ring of one has no edge.
func pings(path []*node) [][2]int64 {
	out := make([][2]int64, len(path))
	for i, st := range path {
		pred := path[(i+len(path)-1)%len(path)]
		if pred == st {
			continue
		}
		out[i][1] = int64(max(pred.linked()[st.id], 0))
		relay, legs := int64(0), []int64{pred.rtt.Load(), st.rtt.Load()}
		if pred.peer != st.peer {
			for _, p := range []*peer{pred.peer, st.peer} {
				if p != nil {
					legs = append(legs, p.rtt.Load())
				}
			}
		}
		for _, l := range legs {
			if relay += l; l <= 0 {
				relay = 0
				break
			}
		}
		out[i][0] = relay
	}
	return out
}

// token takes the head's report of a sampled token. A report that cannot be the session's next one comes from a head
// that cannot be trusted with it, which ends the session.
func (b *Bridge) token(from *node, t *wire.Token) {
	r := b.sessions.get(t.Session)
	if r == nil {
		return
	}
	ping := pings(r.path) // once per token, not per hop: a prompt's first token carries thousands
	r.mu.Lock()
	switch {
	case r.done:
	case from != r.path[len(r.path)-1] || t.Step != r.step0+r.base+len(r.tokens) || t.ID < 0 || t.ID >= r.vocab ||
		t.Why != "" && t.Why != wire.WhyStop && t.Why != wire.WhyLength:
		want := r.step0 + r.base + len(r.tokens)
		r.mu.Unlock()
		b.finish(r, wire.WhyFailed, fmt.Sprintf("consumer %s reported a token that cannot be step %d of the session", from.id, want))
		return
	default:
		ev := wire.TokenEvent{Step: t.Step, ID: t.ID}
		for _, h := range t.Hops {
			if int(h.Stage) < len(r.path) {
				st := r.path[h.Stage]
				ev.Hops = append(ev.Hops, wire.Hop{Index: int(h.Stage), Consumer: st.id, Layers: st.info.Layers, Pos: int(h.Pos), T: int(h.T),
					InBytes: int(h.In), OutBytes: int(h.Out), Recv: h.Recv, Start: h.Start, Send: h.Send, Direct: h.Direct,
					Ping: ping[h.Stage][b2i(h.Direct)]})
			}
		}
		r.tokens, r.progress = append(r.tokens, ev), b.now()
		if t.Why != "" {
			r.done, r.why = true, t.Why
		}
		close(r.wake)
		r.wake = make(chan struct{})
	}
	r.mu.Unlock()
}

// passed takes the head's report that a pass of the prompt went through.
func (b *Bridge) passed(from *node, p *wire.Progress) {
	if r := b.sessions.get(p.Session); r != nil && from == r.path[len(r.path)-1] {
		r.mu.Lock()
		r.progress = b.now()
		r.mu.Unlock()
	}
}

// finish ends a session that cannot go on (lost, failed): its server hears why from its next poll, and its stages
// are told to drop it. A session that ended already keeps its first ending.
func (b *Bridge) finish(r *run, why, err string) {
	r.mu.Lock()
	if !r.done {
		r.done, r.why, r.err = true, why, err
		close(r.wake)
		r.wake = make(chan struct{})
	}
	r.mu.Unlock()
	b.teardown(r, err)
}

// teardown has the stages of a session drop it, once, and gives its nodes their session back.
func (b *Bridge) teardown(r *run, msg string) {
	r.mu.Lock()
	down := r.down
	r.down = true
	r.mu.Unlock()
	if down {
		return
	}
	for _, n := range r.path {
		n.pin(-1)
		if !n.dead.Load() {
			n.send(&wire.Msg{End: &wire.End{Session: r.id}})
		}
	}
	b.edges.remove(r.id)
	b.events.add(wire.Event{Kind: wire.EvSessionEnded, Session: fmt.Sprintf("%x", r.id), Model: r.model, Msg: msg})
}

// free is Bridge.Free: the session is over for its server.
func (b *Bridge) free(id uint64) {
	b.sessions.mu.Lock()
	r := b.sessions.m[id]
	delete(b.sessions.m, id)
	b.sessions.mu.Unlock()
	if r != nil {
		b.finish(r, wire.WhyFreed, "")
	}
}

// next is Bridge.Next: the tokens after the first After, at once when there are any or the session has ended, else
// when one arrives or the wait is over. Asking for those after After says the ones before arrived, so they go.
func (b *Bridge) next(ctx context.Context, owner uint64, a wire.NextArgs) (wire.NextReply, error) {
	r := b.sessions.get(a.Session)
	if r == nil || r.owner != owner {
		return wire.NextReply{}, fmt.Errorf("unknown session %x", a.Session)
	}
	wait := a.Wait
	if wait <= 0 || wait > maxWait {
		wait = maxWait
	}
	timer := time.NewTimer(wait)
	defer timer.Stop()
	for {
		r.mu.Lock()
		r.polled = b.now()
		if a.After < r.base || a.After > r.base+len(r.tokens) {
			n := r.base + len(r.tokens)
			r.mu.Unlock()
			return wire.NextReply{}, fmt.Errorf("session %x has %d tokens and gave up the first %d: none can come after %d", a.Session, n, r.base, a.After)
		}
		r.tokens, r.base = r.tokens[a.After-r.base:], a.After
		if len(r.tokens) > 0 || r.done {
			rep := wire.NextReply{Tokens: append([]wire.TokenEvent(nil), r.tokens...), Done: r.done, Why: r.why, Err: r.err}
			r.mu.Unlock()
			return rep, nil
		}
		wake := r.wake
		r.mu.Unlock()
		select {
		case <-wake:
		case <-timer.C:
			return wire.NextReply{}, nil
		case <-ctx.Done():
			return wire.NextReply{}, ctx.Err()
		}
	}
}

// lose ends every session that runs through a node that left.
func (b *Bridge) lose(n *node) {
	for _, r := range b.sessions.all() {
		if contains(r.path, n) {
			b.finish(r, wire.WhyLost, fmt.Sprintf("%s: consumer %s (layers %s) left", wire.ErrSessionLost, n.id, n.info.Layers))
		}
	}
}

// sweep ends the sessions that stalled (no token and no pass of the prompt for the stall time), and frees those whose
// server stopped asking for them.
func (b *Bridge) sweep() {
	now := b.now()
	for _, r := range b.sessions.all() {
		r.mu.Lock()
		stalled := !r.done && now.Sub(r.progress) > b.cfg.Stall
		idle := now.Sub(r.polled) > b.cfg.SessionIdle
		r.mu.Unlock()
		switch {
		case idle:
			b.free(r.id)
		case stalled:
			b.finish(r, wire.WhyLost, fmt.Sprintf("%s: no progress for %v", wire.ErrSessionLost, b.cfg.Stall))
		}
	}
}

// freeOwned frees the sessions of a server connection that closed.
func (b *Bridge) freeOwned(owner uint64) {
	for _, r := range b.sessions.all() {
		if r.owner == owner {
			b.free(r.id)
		}
	}
}

func contains(path []*node, n *node) bool {
	for _, x := range path {
		if x == n {
			return true
		}
	}
	return false
}

func pathIDs(path []*node) string {
	ids := make([]string, len(path))
	for i, n := range path {
		ids[i] = n.id
	}
	return strings.Join(ids, " ")
}
