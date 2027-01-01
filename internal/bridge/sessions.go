package bridge

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"splitmeshai/internal/wire"
)

const (
	assignTimeout = 10 * time.Second // for every stage to take a session
	keepTimeout   = assignTimeout    // for every stage to say what it keeps: each may first finish a pass of the prompt
)

// run is one session this bridge is home to: the server connection it belongs to, the nodes it is pinned to, and the
// tokens its head has reported so far. The stages run it among themselves; the bridge set it up, collects its tokens
// for the server's long poll, and ends it. A kept session's run is over while its stages keep its state, so that its
// server can continue it (keep, resume): it holds its path without counting among its nodes' sessions.
type run struct {
	id    uint64
	owner uint64 // the server connection that started it
	model string
	path  []*node

	mu       sync.Mutex
	step0    int
	fed      int               // the positions its run was fed up to: where the first token it samples goes
	vocab    int32             // ids at or above it cannot be sampled
	answers  chan answer       // the stages' answers to the Assign of the run under way
	tokens   []wire.TokenEvent // those its server has not acknowledged yet: the first is token number base
	base     int
	done     bool
	why, err string
	wake     chan struct{} // closed, and replaced, whenever tokens or done change
	progress time.Time     // when the head last reported a token or a pass
	polled   time.Time     // when its server last asked for it, or kept it
	down     bool          // its stages were told to end it
	pinned   bool          // its nodes count it among their sessions
	gen      uint16        // runs of the session so far, less one: the Assign.Run of the last
	keeps    chan kept     // the stages' answers to Keep, while keep waits for them
	kept     bool          // its stages keep its state, and it can be continued from marks or end
	marks    []int
	end      int
	prefix   int // where every stage of its path holds a prefix mark, for other sessions to copy from (0: nowhere)
}

type answer struct {
	from *node
	a    wire.Assigned
}

type kept struct {
	from *node
	k    wire.Kept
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
	case a.Temp-a.Temp != 0 || a.TopP-a.TopP != 0 || a.TopP > 1 || a.TopK < 0 || a.TopK > 1<<20: // no NaN and no infinity: JSON carries neither to a head in a browser
		return fmt.Errorf("bad sampling parameters (temp %v, top_p %v, top_k %d)", a.Temp, a.TopP, a.TopK)
	case a.At < 0 || !marksFit(a.At, a.Marks, a.At+len(a.Tokens)):
		return fmt.Errorf("a session at %d with marks %v and %d tokens", a.At, a.Marks, len(a.Tokens))
	case a.From > 0 && (a.At == 0 || a.From == a.Session || a.Prefix != 0):
		return fmt.Errorf("a copy of session %x needs a position, another session's number and no prefix of its own (at %d, prefix %d)", a.From, a.At, a.Prefix)
	case a.Prefix < 0 || a.Prefix > 0 && (a.Prefix <= a.At || a.Prefix >= a.At+len(a.Tokens) || slices.Contains(a.Marks, a.Prefix)):
		return fmt.Errorf("a prefix at %d in a session at %d with marks %v and %d tokens", a.Prefix, a.At, a.Marks, len(a.Tokens))
	}
	return nil
}

// marksFit reports whether marks are positions where a run from at to end can take marks: at most wire.MaxMarks of
// them, ascending, past at and not past end.
func marksFit(at int, marks []int, end int) bool {
	prev := at
	for _, m := range marks {
		if m <= prev || m > end {
			return false
		}
		prev = m
	}
	return len(marks) <= wire.MaxMarks
}

// vocabFor is the ids a session on path may sample: below maxToken when that is below the model's vocabulary.
func vocabFor(path []*node, maxToken int32) int32 {
	v := int32(path[0].info.Vocab)
	if maxToken > 0 && maxToken < v {
		return maxToken
	}
	return v
}

// start is Bridge.Run: it pins a new session to a path, has every stage take it and feeds the tokens to the first. A
// stage at its session limit only costs a try: the session is routed again around it. A copy (From > 0) is fork's, a
// continue (At > 0) resume's.
func (b *Bridge) start(ctx context.Context, owner uint64, a wire.RunArgs) (wire.RunReply, error) {
	if err := validateRun(&a); err != nil {
		return wire.RunReply{}, err
	}
	if a.From > 0 {
		return b.fork(ctx, owner, a)
	}
	if a.At > 0 {
		return b.resume(ctx, owner, a)
	}
	skip := map[*node]bool{}
	for {
		model, path, err := b.registry.route(a.Model, skip)
		if err != nil {
			return wire.RunReply{}, err
		}
		now := b.now()
		r := &run{id: a.Session, owner: owner, model: model, path: path, step0: a.Step0, fed: len(a.Tokens), vocab: vocabFor(path, a.MaxToken),
			answers: make(chan answer, len(path)), wake: make(chan struct{}), progress: now, polled: now, pinned: true}
		if forkFor(path) {
			r.prefix = a.Prefix
		}
		b.sessions.mu.Lock()
		if b.sessions.m[r.id] != nil {
			b.sessions.mu.Unlock()
			unpin(path)
			return wire.RunReply{}, fmt.Errorf("session %x exists", r.id)
		}
		b.sessions.m[r.id] = r
		b.sessions.mu.Unlock()
		busy, err := b.assign(ctx, r, &a)
		if err == nil {
			b.events.add(wire.Event{Kind: wire.EvSessionStarted, Session: fmt.Sprintf("%x", r.id), Model: model, Msg: pathIDs(path)})
			return wire.RunReply{Model: model, Path: strings.Fields(pathIDs(path)), Prefix: r.prefix}, nil
		}
		b.free(r.id)
		if busy == nil {
			return wire.RunReply{}, err
		}
		skip[busy] = true // routed again, around the stage that had no room
	}
}

// resume is Bridge.Run for a continue: the kept session runs again on its path, from At, one of its marks or its end,
// with the tokens from there. It is never routed anew, since its tokens are only the rest: whatever fails frees the
// session, and its server starts a new one.
func (b *Bridge) resume(ctx context.Context, owner uint64, a wire.RunArgs) (wire.RunReply, error) {
	r, err := b.claim(owner, &a)
	if err != nil {
		return wire.RunReply{}, err
	}
	if _, err := b.assign(ctx, r, &a); err != nil {
		b.free(r.id)
		return wire.RunReply{}, err
	}
	b.events.add(wire.Event{Kind: wire.EvSessionStarted, Session: fmt.Sprintf("%x", r.id), Model: r.model,
		Msg: fmt.Sprintf("%s (continued at %d)", pathIDs(r.path), a.At)})
	return wire.RunReply{Model: r.model, Path: strings.Fields(pathIDs(r.path)), Prefix: r.prefix}, nil
}

// fork is Bridge.Run for a copy: a new session a.Session runs on the path of the owner's session a.From, which is kept
// or running, and every stage starts it as a copy of that session's state at its prefix mark, which is at a.At. It
// is never routed anew, since only the stages that hold the source have its state: whatever fails frees the copy, and
// the source stays as it was.
func (b *Bridge) fork(ctx context.Context, owner uint64, a wire.RunArgs) (wire.RunReply, error) {
	b.sessions.mu.Lock()
	src := b.sessions.m[a.From]
	if src == nil || src.owner != owner {
		b.sessions.mu.Unlock()
		return wire.RunReply{}, fmt.Errorf("%s: unknown session %x", wire.ErrNoSource, a.From)
	}
	if b.sessions.m[a.Session] != nil {
		b.sessions.mu.Unlock()
		return wire.RunReply{}, fmt.Errorf("session %x exists", a.Session)
	}
	src.mu.Lock()
	err := forkable(src, a.At)
	now := b.now()
	if err == nil {
		src.polled = now // a source in use does not idle out
	}
	src.mu.Unlock()
	if err != nil {
		b.sessions.mu.Unlock()
		return wire.RunReply{}, err
	}
	r := &run{id: a.Session, owner: owner, model: src.model, path: src.path, step0: a.Step0, fed: a.At + len(a.Tokens), vocab: vocabFor(src.path, a.MaxToken),
		answers: make(chan answer, len(src.path)), wake: make(chan struct{}), progress: now, polled: now, pinned: true}
	for _, n := range r.path {
		n.pin(1)
	}
	b.sessions.m[r.id] = r
	b.sessions.mu.Unlock()
	if _, err := b.assign(ctx, r, &a); err != nil {
		b.free(r.id)
		return wire.RunReply{}, err
	}
	b.events.add(wire.Event{Kind: wire.EvSessionStarted, Session: fmt.Sprintf("%x", r.id), Model: r.model,
		Msg: fmt.Sprintf("%s (copied from %x at %d)", pathIDs(r.path), a.From, a.At)})
	return wire.RunReply{Model: r.model, Path: strings.Fields(pathIDs(r.path))}, nil
}

// forkable says why r, with its mutex held, cannot be copied at at: it is torn down, its prefix mark is elsewhere, or a
// node of its path left, does not copy or has no room, which is asked before a stage evicts kept sessions for a copy
// that another one refuses. A session that its stages are about to keep can be copied: they hold its state all along.
func forkable(r *run, at int) error {
	switch {
	case r.down || !r.kept && !r.pinned:
		return fmt.Errorf("%s: session %x is neither running nor kept", wire.ErrNoSource, r.id)
	case r.prefix != at:
		return fmt.Errorf("%s: session %x has its prefix mark at %d, not %d", wire.ErrNoSource, r.id, r.prefix, at)
	}
	for _, n := range r.path {
		if n.dead.Load() {
			return lostErr(n, "it left")
		} else if !n.info.Fork {
			return fmt.Errorf("%s: consumer %s (layers %s) copies no sessions, or its bridge forwards none", wire.ErrNoSource, n.id, n.info.Layers)
		} else if !n.free(nil) {
			return fmt.Errorf("%s: consumer %s (layers %s) is at its session limit", wire.ErrBusy, n.id, n.info.Layers)
		}
	}
	return nil
}

// claim takes a kept session of the owner back for a continue at a.At, a mark or its end, when every node of its path
// is still there: it counts among their sessions again, and its next run starts as a new one would. Under the
// sessions' lock, so that a sweep cannot free it in between.
func (b *Bridge) claim(owner uint64, a *wire.RunArgs) (*run, error) {
	b.sessions.mu.Lock()
	defer b.sessions.mu.Unlock()
	r := b.sessions.m[a.Session]
	if r == nil || r.owner != owner {
		return nil, fmt.Errorf("unknown session %x", a.Session)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	switch {
	case !r.kept || r.down:
		return nil, fmt.Errorf("session %x is not kept", a.Session)
	case a.At != r.end && !slices.Contains(r.marks, a.At):
		return nil, fmt.Errorf("session %x cannot be continued at %d: it can at its marks %v and its end %d", a.Session, a.At, r.marks, r.end)
	}
	for _, n := range r.path {
		if n.dead.Load() {
			return nil, lostErr(n, "it left")
		}
	}
	for _, n := range r.path {
		n.pin(1)
		if n.local() {
			n.kept.Add(-1)
		}
	}
	now := b.now()
	r.kept, r.pinned, r.gen = false, true, r.gen+1
	if a.At < r.prefix { // the state goes back past its prefix mark
		r.prefix = 0
	}
	if a.Prefix > 0 && forkFor(r.path) {
		r.prefix = a.Prefix
	}
	r.step0, r.fed, r.vocab, r.answers = a.Step0, a.At+len(a.Tokens), vocabFor(r.path, a.MaxToken), make(chan answer, len(r.path))
	r.tokens, r.base, r.done, r.why, r.err, r.wake = nil, 0, false, "", "", make(chan struct{})
	r.progress, r.polled = now, now
	return r, nil
}

// passFor is how many tokens a pass of a session on path may carry: the bridge's setting, or as many rows as fit the
// frame of every stage that hands hidden states on, in the way it sends them (raw from a stage that does not know the
// bridge's encoding itself) and as the stage that reads them counts them: as raw ones, whatever the encoding, unless
// it says wire.EncRows. The head hands on token ids, so a path of one consumer is held by the setting alone.
func (b *Bridge) passFor(path []*node) int {
	pass := b.cfg.Pass
	for i, next := range path[1:] {
		enc := min(b.encFor(path[i]), b.encFor(next))
		if next.info.Encs>>wire.EncRows&1 == 0 {
			enc = wire.EncRaw
		}
		hop := next.info.Hidden
		if head := path[len(path)-1].info; len(head.Taps) > 0 && next.info.Embd > 0 {
			hop += len(head.Taps) * next.info.Embd
		}
		pass = min(pass, wire.MaxRows(enc, hop))
	}
	return max(1, pass)
}

// innerFor says whether every stage of path marks its state at a row inside a pass (wire.EncInner).
func innerFor(path []*node) bool {
	return !slices.ContainsFunc(path, func(n *node) bool { return n.info.Encs>>wire.EncInner&1 == 0 })
}

// forkFor says whether every stage of path marks a prefix and starts a session as a copy (wire.Info.Fork).
func forkFor(path []*node) bool {
	return !slices.ContainsFunc(path, func(n *node) bool { return !n.info.Fork })
}

// windowFor is how many rows of a pass every stage of path keeps pending (wire.Info.Window): the least of them, 0 when
// one keeps none. A head drafts no further than that.
func windowFor(path []*node) int {
	w := path[0].info.Window
	for _, n := range path[1:] {
		w = min(w, n.info.Window)
	}
	return max(w, 0)
}

// aheadFor is how many passes of a prompt the first stage of path may have under way at once (wire.Assign.Ahead): the
// bridge's setting, or as many as the path has stages when it has none, so that each stage can have one; and one at a
// time, as before, on a path of one consumer and on one with a stage that ends a session on a frame that comes before
// its turn (wire.EncAhead), as a consumer older than this does.
func (b *Bridge) aheadFor(path []*node) int {
	if len(path) < 2 || slices.ContainsFunc(path, func(n *node) bool { return n.info.Encs>>wire.EncAhead&1 == 0 }) {
		return 0
	}
	ahead := b.cfg.Ahead
	if ahead <= 0 {
		ahead = len(path)
	}
	return min(ahead, wire.MaxAhead)
}

// specFor says whether a head on path may send a window ahead of the one before it being settled (wire.Assign.Spec):
// 1 on a path of several stages that all keep rows pending and all say wire.EncSpec, else 0.
func specFor(path []*node) int {
	if len(path) < 2 || windowFor(path) == 0 || slices.ContainsFunc(path, func(n *node) bool { return n.info.Encs>>wire.EncSpec&1 == 0 }) {
		return 0
	}
	return 1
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
// a stage before its Assign. On a path of several stages that all keep rows pending, the head gets the tokens too, and
// first: it may draft, and its guesses read the tokens of the rows it runs. It returns the node that had no room, if
// that is why it failed.
func (b *Bridge) assign(ctx context.Context, r *run, a *wire.RunArgs) (busy *node, err error) {
	ids := make([]string, len(r.path))
	for i, n := range r.path {
		ids[i] = n.id
	}
	b.edges.ring(r.id, ids)
	r.mu.Lock()
	answers, gen, prefix := r.answers, r.gen, r.prefix
	r.mu.Unlock()
	n, pass, window, ahead := len(r.path), b.passFor(r.path), windowFor(r.path), b.aheadFor(r.path)
	for i, st := range r.path {
		as := &wire.Assign{Session: r.id, Index: i, Pred: ids[(i+n-1)%n], Succ: ids[(i+1)%n], First: i == 0, Head: i == n-1, Pass: pass,
			Enc: b.encFor(r.path[(i+1)%n]), At: a.At, Marks: a.Marks, Inner: innerFor(r.path), Run: gen, Window: window, From: a.From, Prefix: prefix,
			Ahead: ahead, Spec: specFor(r.path), Taps: r.path[n-1].info.Taps}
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
		case ans := <-answers:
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
	f := wire.Frame{Kind: wire.KindTokens, Session: r.id, Run: gen, Pos: a.At, T: len(a.Tokens), Payload: wire.Tokens(a.Tokens)}
	fed := r.path[:1]
	if window > 0 && n > 1 {
		fed = []*node{r.path[n-1], r.path[0]}
	}
	for _, st := range fed {
		if !st.send(&wire.Msg{Relay: &wire.Relay{Session: r.id, Frame: f.Append(nil)}}) {
			return nil, lostErr(st, "it could not be reached")
		}
	}
	return nil, nil
}

func lostErr(n *node, what string) error {
	return fmt.Errorf("%s: consumer %s (layers %s): %s", wire.ErrSessionLost, n.id, n.info.Layers, what)
}

// unpin gives the nodes of a path their session back.
func unpin(path []*node) {
	for _, n := range path {
		n.pin(-1)
	}
}

// assigned takes a stage's answer to its Assign.
func (b *Bridge) assigned(from *node, a *wire.Assigned) {
	if r := b.sessions.get(a.Session); r != nil && contains(r.path, from) {
		r.mu.Lock()
		answers := r.answers
		r.mu.Unlock()
		select {
		case answers <- answer{from, *a}:
		default: // more answers than stages: one of them repeats itself
		}
	}
}

// keep is Bridge.Keep: the session's run ends, and its stages keep its state, so that the owner can continue it from
// what the reply names (start with At). One that cannot be kept is freed, and the error says why: a node of its path
// keeps no sessions, or is reached through a bridge that does not forward Keep (wire.Info.Keep); it was lost or
// failed; a stage keeps nothing; or nothing it keeps is something every stage can continue from.
func (b *Bridge) keep(ctx context.Context, owner, id uint64) (wire.KeepReply, error) {
	r := b.sessions.get(id)
	if r == nil || r.owner != owner {
		return wire.KeepReply{}, fmt.Errorf("unknown session %x", id)
	}
	fail := func(err error) (wire.KeepReply, error) {
		b.free(id)
		return wire.KeepReply{}, fmt.Errorf("session %x is not kept: %w", id, err)
	}
	for _, n := range r.path {
		if n.info.Keep <= 0 {
			return fail(fmt.Errorf("consumer %s (layers %s) keeps no sessions, or its bridge forwards none", n.id, n.info.Layers))
		}
	}
	r.mu.Lock()
	switch {
	case r.kept || r.keeps != nil:
		r.mu.Unlock()
		return wire.KeepReply{}, fmt.Errorf("session %x is being kept already", id)
	case r.down || r.why == wire.WhyLost || r.why == wire.WhyFailed:
		why := r.why
		r.mu.Unlock()
		return fail(fmt.Errorf("it ended (%s)", why))
	}
	if !r.done { // its server stopped it: the tokens still on their way go nowhere
		r.done, r.why = true, wire.WhyFreed
	}
	// Where the session's tokens end: every one its head reported has run but the last. A stage whose last pass was a
	// window keeps its state there, whatever rows of the window the head kept or it has heard of since.
	at := 0
	if n := r.base + len(r.tokens); n > 0 {
		at = r.fed + n - 1
	}
	close(r.wake)
	r.wake, r.keeps = make(chan struct{}), make(chan kept, len(r.path))
	keeps := r.keeps
	r.mu.Unlock()
	for _, n := range r.path {
		if !n.send(&wire.Msg{Keep: &wire.Keep{Session: id, Pos: at}}) {
			return fail(lostErr(n, "it could not be reached"))
		}
	}
	timeout := time.NewTimer(keepTimeout)
	defer timeout.Stop()
	from := map[*node]wire.Kept{}
	for len(from) < len(r.path) {
		select {
		case k := <-keeps:
			if k.k.Err != "" {
				return fail(fmt.Errorf("consumer %s (layers %s): %s", k.from.id, k.from.info.Layers, k.k.Err))
			}
			from[k.from] = k.k
		case <-timeout.C:
			return fail(fmt.Errorf("a consumer did not say what it keeps within %v", keepTimeout))
		case <-ctx.Done():
			return fail(ctx.Err())
		}
	}
	rep := keepReply(from)
	if rep.End == 0 && len(rep.Marks) == 0 {
		return fail(fmt.Errorf("its stages keep nothing that all of them can continue from"))
	}
	b.sessions.mu.Lock()
	defer b.sessions.mu.Unlock()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.down || b.sessions.m[id] != r { // ended meanwhile, and its stages were told to drop it
		return wire.KeepReply{}, fmt.Errorf("session %x is not kept: it ended", id)
	}
	for _, n := range r.path {
		n.pin(-1)
		if n.local() {
			n.kept.Add(1)
		}
	}
	r.kept, r.pinned, r.keeps, r.marks, r.end, r.prefix, r.polled = true, false, nil, rep.Marks, rep.End, rep.Prefix, b.now()
	return rep, nil
}

// keepReply is what the stages' answers to Keep say a session can be continued from: the marks they all hold, and the
// position they are all at, if they are at one, and where they all hold their prefix mark, if they do.
func keepReply(from map[*node]wire.Kept) wire.KeepReply {
	var rep wire.KeepReply
	first, same := true, true
	for _, k := range from {
		if first {
			rep.Marks, rep.End, rep.Prefix, first = k.Marks, k.Pos, k.Prefix, false
			continue
		}
		same = same && k.Prefix == rep.Prefix
		rep.Marks = slices.DeleteFunc(slices.Clone(rep.Marks), func(m int) bool { return !slices.Contains(k.Marks, m) })
		if k.Pos != rep.End {
			rep.End = -1
		}
	}
	rep.End = max(rep.End, 0)
	if !same || rep.Prefix < 0 {
		rep.Prefix = 0
	}
	return rep
}

// keptBy takes a stage's answer to Keep.
func (b *Bridge) keptBy(from *node, k *wire.Kept) {
	if r := b.sessions.get(k.Session); r != nil && contains(r.path, from) {
		r.mu.Lock()
		keeps := r.keeps
		r.mu.Unlock()
		if keeps != nil {
			select {
			case keeps <- kept{from, *k}:
			default:
			}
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

// teardown has the stages of a session drop it, once, and gives its nodes their session back: a live one, or a kept
// one.
func (b *Bridge) teardown(r *run, msg string) {
	r.mu.Lock()
	down, pinned, kept := r.down, r.pinned, r.kept
	r.down, r.pinned = true, false
	r.mu.Unlock()
	if down {
		return
	}
	for _, n := range r.path {
		if pinned {
			n.pin(-1)
		}
		if kept && n.local() {
			n.kept.Add(-1)
		}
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
// when one arrives or the wait is over. Asking for those after After says the ones before arrived, so they go. A poll
// that outlives its run, which a continue replaced, ends: its After is of the run before.
func (b *Bridge) next(ctx context.Context, owner uint64, a wire.NextArgs) (wire.NextReply, error) {
	r := b.sessions.get(a.Session)
	if r == nil || r.owner != owner {
		return wire.NextReply{}, fmt.Errorf("unknown session %x", a.Session)
	}
	r.mu.Lock()
	gen := r.gen
	r.mu.Unlock()
	wait := a.Wait
	if wait <= 0 || wait > maxWait {
		wait = maxWait
	}
	timer := time.NewTimer(wait)
	defer timer.Stop()
	for {
		r.mu.Lock()
		if r.gen != gen {
			r.mu.Unlock()
			return wire.NextReply{}, fmt.Errorf("session %x was continued since", a.Session)
		}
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

// lose ends every session that runs through a node that left, and frees those that a node that left keeps.
func (b *Bridge) lose(n *node) {
	for _, r := range b.sessions.all() {
		switch {
		case !contains(r.path, n):
		case r.isKept():
			b.free(r.id)
		default:
			b.finish(r, wire.WhyLost, fmt.Sprintf("%s: consumer %s (layers %s) left", wire.ErrSessionLost, n.id, n.info.Layers))
		}
	}
}

func (r *run) isKept() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.kept
}

// sweep ends the sessions that stalled (no token and no pass of the prompt for the stall time), and frees those whose
// server stopped asking for them, kept ones included.
func (b *Bridge) sweep() {
	now := b.now()
	for _, r := range b.sessions.all() {
		r.mu.Lock()
		stalled := !r.done && now.Sub(r.progress) > b.cfg.Stall
		idle := now.Sub(r.polled) > b.cfg.SessionIdle
		r.mu.Unlock()
		switch {
		case idle:
			b.freeIdle(r, now)
		case stalled:
			b.finish(r, wire.WhyLost, fmt.Sprintf("%s: no progress for %v", wire.ErrSessionLost, b.cfg.Stall))
		}
	}
}

// freeIdle frees a session nobody asked for in the idle time, unless a continue took it back since sweep looked: that
// is decided under the locks a continue's claim holds.
func (b *Bridge) freeIdle(r *run, now time.Time) {
	b.sessions.mu.Lock()
	r.mu.Lock()
	idle := b.sessions.m[r.id] == r && now.Sub(r.polled) > b.cfg.SessionIdle
	r.mu.Unlock()
	if idle {
		delete(b.sessions.m, r.id)
	}
	b.sessions.mu.Unlock()
	if idle {
		b.finish(r, wire.WhyFreed, "")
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
