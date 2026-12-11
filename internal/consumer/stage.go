package consumer

import (
	"context"
	"errors"
	"fmt"
	"log"
	"slices"
	"sync/atomic"
	"time"

	"splitmeshai/internal/sample"
	"splitmeshai/internal/wire"
)

// stage is this consumer's part in one session: it takes the frames its predecessor sends, runs each through the
// chunk and hands the result to its successor. The first stage takes token ids instead, from the home bridge (the
// prompt) and from the head (each sampled token), and cuts what it is fed into passes; the head samples, and closes
// the ring by sending the first stage the token, or "next" after a pass that is not the prompt's last. One frame is
// under way per session at any time, so a stage is a loop in a goroutine of its own, around the worker all sessions
// share. Every stage marks the session's state at the rows of its passes that are its assignment's marks; the first
// stage ends a pass at a mark inside it only when a stage of the path cannot mark there (Assign.Inner).
// A stage that continues a kept session (Assign.At) first brings its state back to At.
type stage struct {
	c      *Consumer
	conn   *wire.Conn // the bridge connection the session came over
	a      wire.Assign
	ctx    context.Context
	cancel context.CancelFunc
	inbox  chan inFrame
	done   chan struct{}
	keep   atomic.Bool // the bridge asked to keep the session's state (Keep): the stage stops, and exit keeps it

	pos     int           // positions the chunk has run
	pending []int32       // first stage: tokens fed and not run yet
	step    int           // head: the next token's step
	hops    []wire.HopRec // head: the records of the passes since the last token
	ended   bool          // head: the generation is over, and what still comes is late
}

// inFrame is a frame with when and how it came in.
type inFrame struct {
	f      wire.Frame
	recv   int64
	direct bool
}

// inboxLen is how many frames may wait for a stage: one is under way per session, its copy when it came both ways,
// and the same of the frame before while the stage was busy.
const inboxLen = 8

func newStage(c *Consumer, conn *wire.Conn, a wire.Assign) *stage {
	st := &stage{c: c, conn: conn, a: a, inbox: make(chan inFrame, inboxLen), done: make(chan struct{}), pos: a.At}
	st.ctx, st.cancel = context.WithCancel(context.Background())
	if a.Sampling != nil {
		st.step = a.Sampling.Step0
	}
	return st
}

// run is the stage's loop, until the session ends, fails or is kept. It leaves the session's state released, or kept.
func (st *stage) run() {
	defer close(st.done)
	defer st.exit()
	if s := st.a.Sampling; st.a.Head && s != nil {
		defer func() { log.Printf("session %x ended after %d tokens sampled here", st.a.Session, st.step-s.Step0) }()
	}
	if st.a.At > 0 && !st.resume() {
		return
	}
	for {
		select {
		case in := <-st.inbox:
			if err := st.take(in); err != nil {
				if st.ctx.Err() == nil {
					st.c.fail(st, err)
				}
				return
			}
		case <-st.ctx.Done():
			return
		}
	}
}

// resume brings the kept state of the session back to At for a continue, and answers the assignment, which the bridge
// waits for before it feeds the session anything. A stage that cannot continue it says why and leaves; its state goes
// with it.
func (st *stage) resume() bool {
	id, at := st.a.Session, st.a.At
	var rerr error
	res := st.c.do(st.ctx, &job{call: func(t *table) { rerr = t.resume(id, at, st.c.cfg.Engine) }})
	err := res.err // the session ended meanwhile: the job may still run, and exit's release comes after it
	if err == nil {
		err = rerr
	}
	reply := &wire.Assigned{Session: id}
	if err != nil {
		reply.Err = fmt.Sprintf("cannot continue the session at %d: %v", at, err)
		st.c.forget(st)
	}
	st.conn.Send(&wire.Msg{Assigned: reply})
	return err == nil
}

// exit leaves the session's state behind the stage's last pass: released, or, when the bridge asked to keep it, kept
// for a continue and reported. Queued after any pass the stage left with the worker, the keeping reads the position
// the engine is at, which the stage's own may lag. Coming from the stage's goroutine, the report follows every token
// and progress report the stage sent. A stage that its session's end or failure took out of the sessions meanwhile
// keeps nothing.
func (st *stage) exit() {
	id := st.a.Session
	free := &job{pass: pass{session: id}, free: true}
	if !st.keep.Load() {
		st.c.do(context.Background(), free)
		return
	}
	k := &wire.Kept{Session: id}
	if !st.c.forget(st) {
		st.c.do(context.Background(), free)
		k.Err = "the session ended"
	} else {
		var err error
		st.c.do(context.Background(), &job{call: func(t *table) { k.Pos, k.Marks, err = t.keep(id) }})
		if err != nil {
			k.Err = err.Error()
		}
	}
	st.conn.Send(&wire.Msg{Kept: k})
}

// marksIn are the marks a pass of T rows from pos holds, ascending: positions past pos and no further than its end.
func marksIn(marks []int, pos, T int) []int {
	return slices.DeleteFunc(slices.Clone(marks), func(m int) bool { return m <= pos || m > pos+T })
}

// take runs one frame through the chunk and hands the result on. A frame behind the stage's position is a copy of one
// it has had (frames may come both ways) and is dropped; any other frame it did not expect ends the session.
func (st *stage) take(in inFrame) error {
	f, a := &in.f, &st.a
	if st.ended || f.Pos < st.pos+len(st.pending) && f.Kind != wire.KindNext || f.Pos < st.pos {
		return nil
	}
	if f.Pos != st.pos+len(st.pending) && f.Kind != wire.KindNext || f.Kind == wire.KindNext && f.Pos != st.pos {
		return fmt.Errorf("a frame at position %d, expected %d", f.Pos, st.pos+len(st.pending))
	}
	var p pass
	last := f.Last
	switch {
	case a.First && f.Kind == wire.KindTokens && f.T > 0 && len(f.Payload) == 4*f.T:
		ids := wire.TokensOf(f.Payload)
		for _, id := range ids {
			if id < 0 || int(id) >= st.c.cfg.Info.Vocab {
				return fmt.Errorf("token id %d out of range [0,%d)", id, st.c.cfg.Info.Vocab)
			}
		}
		st.pending = append(st.pending, ids...)
	case a.First && f.Kind == wire.KindNext && len(st.pending) > 0:
	case !a.First && f.Kind == wire.KindHidden && f.T > 0:
		if p.x, p.T = wire.HiddenOf(f.Enc, f.Payload, f.T, st.c.cfg.Info.Hidden), f.T; p.x == nil {
			return fmt.Errorf("a frame of %d bytes in encoding %d, which is not %d rows of hidden states", len(f.Payload), f.Enc, f.T)
		}
	default:
		return fmt.Errorf("a frame of kind %d with %d rows and %d bytes, which this stage does not take", f.Kind, f.T, len(f.Payload))
	}
	if a.First {
		pass := a.Pass
		if a.Head && st.c.cfg.Pass > 0 {
			pass = st.c.cfg.Pass
		}
		p.T = min(len(st.pending), pass)
		// A pass holds at most one mark, and it ends at the first unless every stage marks inside a pass.
		if ms := marksIn(a.Marks, st.pos, p.T); len(ms) > 1 || len(ms) == 1 && ms[0] < st.pos+p.T && !(a.Inner || a.Head) {
			p.T = ms[0] - st.pos
		}
		p.tokens, last = st.pending[:p.T], p.T == len(st.pending)
	}
	if st.pos+p.T > st.c.cfg.MaxPos {
		return fmt.Errorf("position %d is past the %d this consumer takes", st.pos+p.T, st.c.cfg.MaxPos)
	}
	p.session, p.pos = a.Session, st.pos
	if ms := marksIn(a.Marks, st.pos, p.T); len(ms) > 0 {
		p.mark = ms[0] - st.pos
	}
	if s := a.Sampling; a.Head && last {
		p.head, p.topK, p.maxToken = true, sample.Want(s.Temp, s.TopK), s.MaxToken
	}
	res := st.c.do(st.ctx, &job{pass: p})
	switch {
	case res.err != nil:
		return res.err
	case res.req.Err != nil:
		return res.req.Err
	}
	st.pos += p.T
	in4 := len(f.Payload)
	if a.First {
		st.pending, in4 = st.pending[p.T:], 4*p.T
	}
	rec := wire.HopRec{Stage: uint8(a.Index), Direct: in.direct, Pos: uint32(p.pos), T: uint32(p.T), In: uint32(in4),
		Recv: in.recv, Start: res.start.UnixNano()}
	var hops []wire.HopRec
	if !a.First {
		hops = f.Hops // of the stages before this one
	}
	if a.Head {
		return st.close(res.req, append(hops, rec), last)
	}
	out := wire.Frame{Kind: wire.KindHidden, Last: last, Session: a.Session, Pos: p.pos, T: p.T}
	out.Enc, out.Payload = wire.Hidden(a.Enc, res.req.Hidden, st.c.cfg.Info.Hidden)
	rec.Out, rec.Send = uint32(len(out.Payload)), time.Now().UnixNano()
	out.Hops = append(hops, rec)
	return st.send(&out)
}

// close is the head's end of a pass: it tells the first stage to go on with the prompt, or samples a token, reports
// it to the home bridge and, unless that token ends the generation, sends it to the first stage.
func (st *stage) close(r *Request, hops []wire.HopRec, last bool) error {
	a, s := &st.a, st.a.Sampling
	rec := &hops[len(hops)-1]
	if rec.Send = time.Now().UnixNano(); last {
		rec.Out = 4 // the token
	}
	if len(st.hops)+len(hops) <= maxHopsKept { // a prompt of hundreds of passes keeps the first of them
		st.hops = append(st.hops, hops...)
	}
	if !last {
		st.conn.Send(&wire.Msg{Progress: &wire.Progress{Session: a.Session, Pos: st.pos}})
		return st.send(&wire.Frame{Kind: wire.KindNext, Session: a.Session, Pos: st.pos})
	}
	var cands []sample.Cand
	if r.Logits != nil {
		cands = sample.TopK(r.Logits, s.TopK, s.MaxToken)
	} else {
		for i, id := range r.TopIDs[:min(len(r.TopIDs), len(r.TopLogits))] {
			cands = append(cands, sample.Cand{ID: id, Logit: r.TopLogits[i]})
		}
	}
	if len(cands) == 0 {
		return errors.New("the engine returned no candidates")
	}
	tok := &wire.Token{Session: a.Session, Step: st.step, ID: sample.Pick(cands, s.Temp, s.TopP, s.Seed, st.step)}
	st.step++
	switch {
	case slices.Contains(s.Stop, tok.ID):
		tok.Why = wire.WhyStop
	case st.step-s.Step0 >= s.MaxNew:
		tok.Why = wire.WhyLength
	}
	tok.Hops, st.hops = st.hops, nil
	if err := st.conn.SendWait(st.ctx, &wire.Msg{Token: tok}); err != nil {
		return err
	}
	if tok.Why != "" {
		st.ended = true // the session stays until its bridge ends it
		return nil
	}
	return st.send(&wire.Frame{Kind: wire.KindTokens, Session: a.Session, Pos: st.pos, T: 1, Payload: wire.Tokens([]int32{tok.ID})})
}

// maxHopsKept bounds the hop records a head keeps between two tokens.
const maxHopsKept = 4096

// send hands a frame of the stage's run to its successor: to itself when the stage is the whole path.
func (st *stage) send(f *wire.Frame) error {
	f.Run = st.a.Run
	if st.a.First && st.a.Head {
		select {
		case st.inbox <- inFrame{f: *f, recv: time.Now().UnixNano(), direct: true}: // read by this goroutine, once it is back in run
			return nil
		default:
			return errors.New("more frames than a stage holds")
		}
	}
	return st.c.send(st, f)
}
