package consumer

import (
	"context"
	"errors"
	"fmt"
	"log"
	"math"
	"slices"
	"sync/atomic"
	"time"

	"splitmeshai/internal/sample"
	"splitmeshai/internal/wire"
)

// stage is this consumer's part in one session: it takes the frames its predecessor sends, runs each through the
// chunk and hands the result to its successor. The first stage takes token ids instead, from the home bridge (the
// prompt) and from the head (each sampled token), and cuts what it is fed into passes; the head samples, and closes
// the ring by sending the first stage the token, or "next" after a pass that is not the prompt's last. A stage runs
// its session's frames one at a time, in the order of their positions, so it is a loop in a goroutine of its own,
// around the worker all sessions share. Every stage marks the session's state at the rows of its passes that are its
// assignment's marks; the first stage ends a pass at a mark inside it only when a stage of the path cannot mark there
// (Assign.Inner). The prefix mark (Assign.Prefix) counts among the marks, and every stage knows it by its position. A
// stage that continues a kept session (Assign.At) first brings its state back to At; one that starts as a copy
// (Assign.From) first has it copied.
//
// While another stage of its consumer is mid-answer, a first stage cuts a prompt into passes of the consumer's hold
// rows at most (Config.PromptHold), so that the other session's steps wait no longer than the hold for a pass. A stage
// is mid-answer from a single-row step or a window to its next pass of a prompt.
//
// Of a prompt, several passes may be under way at once (Assign.Ahead): the first stage runs the next one as soon as it
// has handed one on, while fewer than that many wait for the head's "next", so that the stages work at the same time
// and the passes cross the relay one behind the other, where each used to wait for the one before to come round. Frames
// then reach a stage out of order, a small last pass over a link before a large one through the relay: a stage holds
// one that comes ahead of its position until the ones before it have run.
//
// On a path whose every stage keeps rows pending (Assign.Window), a pass of 2 to that many rows without a mark is a
// window: the frame after it may start anywhere past the window's first row, and the stage then goes on from there,
// as if the rows from there on had never run. A head whose engine drafts uses that: it sends the first stage the token
// it sampled with its guesses of the tokens after it, picks a token for every row of that window when it comes round,
// reports each, and keeps the rows whose guess was the pick before, so one trip round the ring gives up to a
// window's worth of tokens (two windows' with a window ahead, below). A pick draws from the seed and its step alone, so they are the tokens that one row a trip
// gives, as far as a pass of several rows computes what passes of one do.
//
// On a path whose every stage also keeps a state to go back to (Assign.Spec), a head whose guesses are more than a
// window holds, those it looks up after a long run, sends a second window of them right behind the first, marked
// Frame.Ahead, on the guess that every row of the first is right. The stages before the head run it at once, having
// saved their state (Saver): a pass takes the rows before it for good, so only that state can still drop a row of the
// first window. The head, which runs the windows in their order, has the second one's rows when the first was right
// to its last row and the pick after it; else it takes rows back as ever, and the second window is dropped where it is
// met. Position no longer tells a frame that takes rows back from a copy of an older one, nor a late window from the
// one that replaced it, so such a head counts its turns (Frame.Turn): every frame is of a turn, a stage follows the
// frames of its own, takes the first frame of the next as the head's word that the rows from there on never counted,
// and drops those of turns gone by.
type stage struct {
	c      *Consumer
	conn   *wire.Conn // the bridge connection the session came over
	a      wire.Assign
	ctx    context.Context
	cancel context.CancelFunc
	inbox  chan inFrame
	done   chan struct{}
	keep   atomic.Bool  // the bridge asked to keep the session's state (Keep): the stage stops, and exit keeps it
	keepAt atomic.Int64 // with keep: where the session's tokens end by the bridge's count (Keep.Pos), 0 when it said none

	marks   []int         // Assign.Marks with Assign.Prefix among them
	mid     bool          // mid-answer: counted in Consumer.answering
	pos     int           // positions the chunk has run
	pending []int32       // first stage: tokens fed and not run yet
	flying  []flight      // first stage of several: the passes it handed on that the head has not answered, in their order; counted in Consumer.flying
	early   []inFrame     // frames that came ahead of its position, for when the ones before them have run
	win     int           // rows of its last pass, when that was a window: they are pending
	turn    uint8         // the head's turn its frames are of (Frame.Turn): the head counts it, the stages before it follow
	saved   int           // before a head: where its state was saved, ahead of its last pass, a window that ran ahead (0: none), and
	savedOf int           // the rows of the window before that one, which only that state still has pending
	step    int           // head: the next token's step
	hops    []wire.HopRec // head: the records of the passes since the last token
	ended   bool          // head: the generation is over, and what still comes is late

	// a head on a path with windows
	sent    []int32 // the frame it last sent the first stage, a token it sampled and its guesses of the next ones, which starts at sentPos
	sentPos int
	ahead   []int32 // the window of further guesses it sent behind that frame (Frame.Ahead), which starts where that one ends; nil: none
	toks    []int32 // the session's tokens from position toks0 on: when it is not the first stage, for its engine's drafts, and with Config.Lookup, for its own
	toks0   int
	blind   bool           // a pass ran without its rows' tokens, so the engine's drafts are of a hole: it asks for none any more
	tried   [maxDrafts]int // guesses it sent, by their place after the token
	right   [maxDrafts]int // those that the pick before them turned out to be
	windows int            // frames it sent with guesses
	draftNs time.Duration  // what it waited for the engine's guesses
	looked  bool           // sent's guesses are from the session's own tokens (lookup), not the engine's
	ltried  [maxDrafts]int // of tried, right and windows, those of lookup's guesses
	lright  [maxDrafts]int
	lwins   int
	aheads  int // windows it sent ahead, and
	alost   int // those of them it took back: the window before them was not right to its end, or their first token was wrong
}

// hop is the floats of one hidden-state row on this path: Info.Hidden, plus one embedding row for each DSpark tap.
func (st *stage) hop() int {
	h := st.c.cfg.Info.Hidden
	if n := len(st.a.Taps); n > 0 && st.c.cfg.Info.Embd > 0 {
		return h + n*st.c.cfg.Info.Embd
	}
	return h
}

// maxDrafts is the most guesses a head sends after a token: a window holds no more rows.
const maxDrafts = 7

// flight is a pass under way: where it ends, and the bytes of its frame.
type flight struct{ end, bytes int }

// inFrame is a frame with when and how it came in.
type inFrame struct {
	f      wire.Frame
	recv   int64
	direct bool
}

// inboxLen is how many frames may wait for a stage while it runs a pass: the passes of a prompt that are under way
// (wire.MaxAhead), or the head's answers to them, and the copies of those that came both ways.
const inboxLen = 4 * wire.MaxAhead

// maxFlying is Config.MaxFlying where that is not set: what a relay's connection queues (64 MiB), less a frame of the
// largest size for everything else that waits there.
const maxFlying = (wire.MaxAhead - 1) * wire.MaxFrame

func newStage(c *Consumer, conn *wire.Conn, a wire.Assign) *stage {
	st := &stage{c: c, conn: conn, a: a, inbox: make(chan inFrame, inboxLen), done: make(chan struct{}), pos: a.At}
	st.ctx, st.cancel = context.WithCancel(context.Background())
	st.marks = a.Marks
	if a.Prefix > 0 {
		i, _ := slices.BinarySearch(a.Marks, a.Prefix)
		st.marks = slices.Insert(slices.Clone(a.Marks), i, a.Prefix)
	}
	if a.Sampling != nil {
		st.step = a.Sampling.Step0
	}
	return st
}

// run is the stage's loop, until the session ends, fails or is kept. It leaves the session's state released, or kept.
func (st *stage) run() {
	defer close(st.done)
	if st.a.At > 0 && !st.resume() {
		return
	}
	defer st.exit()
	if s := st.a.Sampling; st.a.Head && s != nil {
		defer func() {
			log.Printf("session %x ended after %d tokens sampled here%s", st.a.Session, st.step-s.Step0, st.drafted())
		}()
	}
	defer st.answer(false)
	defer st.land(math.MaxInt) // what it had under way counts for its consumer no longer
	for {
		var err error
		if in, ok := st.held(); ok {
			err = st.take(in)
		} else if st.goesOn() {
			err = st.pass(inFrame{recv: time.Now().UnixNano()}, pass{}, false) // no frame brought it: its record says it came now, over no link
		} else {
			select {
			case in := <-st.inbox:
				err = st.take(in)
			case <-st.ctx.Done():
				return
			}
		}
		if err != nil {
			if st.ctx.Err() == nil {
				st.c.fail(st, err)
			}
			return
		}
	}
}

// held takes a frame that take has something to do with now out of those it held: one of the stage's turn whose
// position has come, the first frame of the turn after it, and one of a turn gone by, which take drops.
func (st *stage) held() (inFrame, bool) {
	for i, in := range st.early {
		d := (in.f.Turn + wire.MaxTurn - st.turn) % wire.MaxTurn
		if d == 0 && in.f.Pos <= st.pos+len(st.pending) || d == 1 && !in.f.Ahead || d >= wire.MaxTurn/2 {
			st.early = slices.Delete(st.early, i, i+1)
			return in, true
		}
	}
	return inFrame{}, false
}

// hold keeps a frame that came before its time, ahead of the stage's position or of the head's turn the stage is in,
// until the ones before it have run. A copy of one it holds is dropped, and more than wire.MaxAhead of them end the
// session: no first stage has so many under way.
func (st *stage) hold(in inFrame) error {
	if slices.ContainsFunc(st.early, func(e inFrame) bool { return e.f.Pos == in.f.Pos && e.f.Turn == in.f.Turn && e.f.Ahead == in.f.Ahead }) {
		return nil
	}
	if len(st.early) >= wire.MaxAhead {
		return fmt.Errorf("a frame at position %d, expected %d, with %d more that came ahead of it", in.f.Pos, st.pos+len(st.pending), len(st.early))
	}
	st.early = append(st.early, in)
	return nil
}

// underWay is how many passes of its prompt the first stage has under way at most: Assign.Ahead, and one while another
// session of its consumer is mid-answer, as before there were several (unless -prompt-hold is 0, which lets a prompt
// hold answers up anyway). That session's frames wait behind the prompt's wherever a link of the path is relayed:
// behind one frame so, and behind every one under way otherwise. Passes that were under way when the other session
// began to answer come round first: the next one starts when none is left.
func (st *stage) underWay() int {
	if st.c.cfg.PromptHold > 0 && st.c.othersAnswering(st.mid) {
		return 1
	}
	return max(st.a.Ahead, 1)
}

// goesOn reports whether the first stage runs the next pass of its prompt now, without the head's word on the ones
// before: while it holds tokens, fewer passes are under way than it may have (underWay), and one more frame as large as
// its last keeps what its consumer's first stages have under way together within maxFlying. With none under way it
// waits for nothing: a pass starts on the tokens' frame, or on the head's next.
func (st *stage) goesOn() bool {
	n := len(st.flying)
	return n > 0 && n < st.underWay() && len(st.pending) > 0 && st.c.flying.Load()+int64(st.flying[n-1].bytes) <= st.c.cfg.MaxFlying
}

// land takes the passes that end at pos or before out of those under way: the head has had them.
func (st *stage) land(pos int) {
	n, bytes := 0, 0
	for n < len(st.flying) && st.flying[n].end <= pos {
		bytes += st.flying[n].bytes
		n++
	}
	st.flying = st.flying[n:]
	st.c.flying.Add(int64(-bytes))
}

// resume brings the kept state of the session back to At for a continue, or copies another session's state there
// (From), and answers the assignment, which the bridge waits for before it feeds the session anything. A stage that
// cannot continue it says why and leaves; its state goes with it, and the source of a copy stays as it is.
func (st *stage) resume() bool {
	id, at, from := st.a.Session, st.a.At, st.a.From
	var rerr error
	call, what := func(t *table) { rerr = t.resume(id, at, st.c.cfg.Engine) }, "continue the session"
	if from > 0 {
		call, what = func(t *table) { rerr = st.c.fork(t, id, from, at) }, fmt.Sprintf("copy session %x", from)
	}
	res := st.c.do(st.ctx, &job{call: call})
	err := res.err // the session ended meanwhile: the job may still run, and exit's release comes after it
	if err == nil {
		err = rerr
	}
	reply := &wire.Assigned{Session: id}
	if err != nil {
		reply.Err = fmt.Sprintf("cannot %s at %d: %v", what, at, err)
		st.cancel()
		st.exit() // return the slot before the bridge tries another assignment
	}
	st.conn.Send(&wire.Msg{Assigned: reply})
	return err == nil
}

// exit leaves the session's state behind the stage's last pass: released, or, when the bridge asked to keep it, kept
// for a continue and reported. Queued after any pass the stage left with the worker, the keeping reads the position
// the engine is at, which the stage's own may lag. Coming from the stage's goroutine, the report follows every token
// and progress report the stage sent. Until the worker reaches this job a replacement would need another live slot.
func (st *stage) exit() {
	id := st.a.Session
	last := &job{pass: pass{session: id}, free: true} // it names the session, so that no pass waits for a step of it (worker.take)
	if !st.keep.Load() {
		st.c.do(context.Background(), last)
		st.c.forget(st)
		return
	}
	k := &wire.Kept{Session: id}
	last.free, last.call = false, func(t *table) {
		if !st.c.forget(st) || !st.keep.Load() { // End overtook Keep
			t.drop(id)
			k.Err = "the session ended"
			return
		}
		var err error
		k.Pos, k.Marks, k.Prefix, err = t.keep(id, int(st.keepAt.Load()), st.c.cfg.Engine)
		if err != nil {
			k.Err = err.Error()
		}
	}
	st.c.do(context.Background(), last)
	st.conn.Send(&wire.Msg{Kept: k})
}

// marksIn are the marks a pass of T rows from pos holds, ascending: positions past pos and no further than its end.
func marksIn(marks []int, pos, T int) []int {
	return slices.DeleteFunc(slices.Clone(marks), func(m int) bool { return m <= pos || m > pos+T })
}

// take takes one frame, and runs the pass it brings or calls for. A frame behind the stage's position is a copy of one
// it has had (frames may come both ways) and is dropped, one ahead of it is held for its turn (hold), and any other
// frame it did not expect ends the session.
func (st *stage) take(in inFrame) error {
	f, a := &in.f, &st.a
	if st.ended {
		return nil
	}
	if a.Head && !a.First && a.Window > 0 && f.Kind == wire.KindTokens { // the session's tokens, from the bridge
		if st.toks == nil && f.T > 0 && len(f.Payload) == 4*f.T {
			st.toks, st.toks0 = wire.TokensOf(f.Payload), f.Pos
		}
		return nil
	}
	if a.First && f.Kind == wire.KindNext {
		// The head has had the passes up to f.Pos. With one pass under way at a time that starts the next one; with
		// several (Assign.Ahead) it makes room for one more, unless the stage went on by itself meanwhile (goesOn).
		// A copy of it changes nothing.
		if f.Pos > st.pos {
			return fmt.Errorf("the head has had a pass up to position %d, and this stage has run %d", f.Pos, st.pos)
		}
		if st.land(f.Pos); len(st.pending) == 0 || len(st.flying) >= st.underWay() {
			return nil
		}
		return st.pass(in, pass{}, false)
	}
	var p pass
	// The head's turn, where it counts them (Assign.Spec); every frame of any other head is of turn 0, as the stage is.
	switch d := (f.Turn + wire.MaxTurn - st.turn) % wire.MaxTurn; {
	case d == 0:
	case d >= wire.MaxTurn/2: // of a turn gone by: a late copy, or a window that the head has taken back since
		return nil
	case d > 1 || f.Ahead: // of a turn whose first frame is still to come
		return st.hold(in)
	case len(st.pending) > 0 || f.Pos > st.pos || f.Pos <= st.pos-st.reach(): // no row the head can mean
		return nil
	default:
		// The first frame of the next turn: the head took rows back, and those from f.Pos on never counted. They are
		// rows of the stage's last pass, a window; or, behind a window that ran ahead, of the one before it, which
		// only the state saved before that window still has pending: that state comes back first (worker.prepare).
		if st.saved > 0 && f.Pos < st.saved {
			p.back = st.saved
		}
		st.pos, st.turn, st.win = f.Pos, f.Turn, 0
	}
	// A frame that starts among the rows of the stage's last pass, a window, says that the head kept only the rows
	// before it: the stage goes on from there, and its engine's state follows when the pass comes (worker.prepare).
	// One that starts where the window did is a copy of the window's own frame, which is dropped as ever. So it is
	// with a head that counts no turns; one that does sends no such frame within a turn.
	if len(st.pending) == 0 && f.Pos > st.pos-st.win && f.Pos < st.pos {
		st.pos = f.Pos
	}
	switch at := st.pos + len(st.pending); {
	case f.Pos < at:
		return nil
	case f.Pos > at:
		return st.hold(in)
	}
	// A window that runs ahead of the one before it being settled: a stage before the head keeps its state from before
	// it. Any other frame that runs says that nothing is to go back to behind the stage's last pass any more.
	if st.saved, st.savedOf = 0, 0; f.Ahead && !a.Head {
		p.save, st.saved, st.savedOf = true, st.pos, st.win
	}
	switch {
	case a.First && f.Kind == wire.KindTokens && f.T > 0 && len(f.Payload) == 4*f.T:
		ids := wire.TokensOf(f.Payload)
		for _, id := range ids {
			if id < 0 || int(id) >= st.c.cfg.Info.Vocab {
				return fmt.Errorf("token id %d out of range [0,%d)", id, st.c.cfg.Info.Vocab)
			}
		}
		st.land(math.MaxInt) // the head's token says that every pass has been round: of a window, also the rows it did not keep
		st.pending = append(st.pending, ids...)
		if a.Head && a.Window > 0 && st.c.cfg.Lookup > 0 { // the prompt, for the head's own guesses: no bridge sends a first stage its tokens twice
			if st.toks == nil {
				st.toks0 = f.Pos
			}
			if lo := f.Pos - st.toks0; lo >= 0 && lo <= len(st.toks) {
				st.toks = append(st.toks[:lo], ids...)
			}
		}
	case !a.First && f.Kind == wire.KindHidden && f.T > 0:
		if p.x, p.T = wire.HiddenOf(f.Enc, f.Payload, f.T, st.hop()), f.T; p.x == nil {
			return fmt.Errorf("a frame of %d bytes in encoding %d, which is not %d rows of hidden states", len(f.Payload), f.Enc, f.T)
		}
	default:
		return fmt.Errorf("a frame of kind %d with %d rows and %d bytes, which this stage does not take", f.Kind, f.T, len(f.Payload))
	}
	return st.pass(in, p, f.Last)
}

// pass runs one pass through the chunk and hands the result on: the rows p brings, of the frame in, or at the first
// stage the next ones of the tokens it holds, for which in is the frame that called for the pass (none when the stage
// goes on by itself). last says the head samples after it; at the first stage that is the pass that takes the last
// token it holds.
func (st *stage) pass(in inFrame, p pass, last bool) error {
	f, a := &in.f, &st.a
	if a.First {
		rows := st.passRows()
		if st.c.cfg.PromptHold > 0 && st.c.othersAnswering(st.mid) {
			rows = min(rows, int(st.c.holdRows.Load()))
		}
		p.T = min(len(st.pending), rows)
		// A pass holds at most one mark, and it ends at the first unless every stage marks inside a pass.
		if ms := marksIn(st.marks, st.pos, p.T); len(ms) > 1 || len(ms) == 1 && ms[0] < st.pos+p.T && !(a.Inner || a.Head) {
			p.T = ms[0] - st.pos
		}
		p.tokens, last = st.pending[:p.T], p.T == len(st.pending)
	}
	if st.pos+p.T > st.c.cfg.MaxPos {
		return fmt.Errorf("position %d is past the %d this consumer takes", st.pos+p.T, st.c.cfg.MaxPos)
	}
	p.session, p.pos, p.reserve = a.Session, st.pos, a.Spec > 0 && !a.Head
	if ms := marksIn(st.marks, st.pos, p.T); len(ms) > 0 {
		p.mark, p.prefix = ms[0]-st.pos, ms[0] == a.Prefix
	}
	p.window = p.T >= 2 && p.T <= a.Window && p.mark == 0
	p.quiet = a.Head && !last && !p.window // nothing reads what the head's pass of a part of a prompt gives
	if s := a.Sampling; a.Head && last {
		p.head, p.topK, p.maxToken = true, sample.Want(s.Temp, s.TopK), s.MaxToken
		// the window it sent itself comes round: a pick for every row
		if p.rows = p.window && p.pos == st.sentPos && p.T == len(st.sent); len(st.sent) > 1 && !p.rows {
			return fmt.Errorf("a pass of %d rows at %d, where this head sent %d tokens at %d", p.T, p.pos, len(st.sent), st.sentPos)
		}
	}
	if _, drafts := st.c.cfg.Engine.(Drafter); drafts && a.Head && !a.First && !st.blind { // its engine reads the rows' tokens
		if lo := p.pos - st.toks0; st.toks != nil && lo >= 0 && lo+p.T <= len(st.toks) {
			p.ids = st.toks[lo : lo+p.T]
		} else {
			st.blind = true
		}
	}
	st.answer(p.T == 1 && p.pos > 0 || p.window)
	res := st.c.do(st.ctx, &job{pass: p})
	switch {
	case res.err != nil:
		return res.err
	case res.req.Err != nil:
		return res.req.Err
	}
	st.pos += p.T
	if st.win = 0; p.window {
		st.win = p.T
	}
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
		return st.close(res.req, append(hops, rec), last, p.rows)
	}
	out := wire.Frame{Kind: wire.KindHidden, Last: last, Ahead: f.Ahead, Turn: st.turn, Session: a.Session, Pos: p.pos, T: p.T}
	out.Enc, out.Payload = wire.Hidden(a.Enc, res.req.Hidden, st.hop())
	rec.Out, rec.Send = uint32(len(out.Payload)), time.Now().UnixNano()
	out.Hops = append(hops, rec)
	if a.First { // under way until the head says it has been round, with next or with its token
		st.flying = append(st.flying, flight{st.pos, out.Size()})
		st.c.flying.Add(int64(out.Size()))
	}
	return st.send(&out)
}

// reach is how many rows before its position the stage can still take back: those of its last pass, when that was a
// window, and behind a window that ran ahead also those of the window before it.
func (st *stage) reach() int {
	if st.saved > 0 {
		return st.pos - st.saved + st.savedOf
	}
	return st.win
}

// answer says whether the stage is mid-answer, and counts it in its consumer's stages that are.
func (st *stage) answer(mid bool) {
	switch {
	case mid && !st.mid:
		st.c.answering.Add(1)
	case !mid && st.mid:
		st.c.answering.Add(-1)
	}
	st.mid = mid
}

// passRows is the most rows the first stage puts in a pass.
func (st *stage) passRows() int {
	if st.a.Head && st.c.cfg.Pass > 0 {
		return st.c.cfg.Pass
	}
	return st.a.Pass
}

// close is the head's end of a pass: it tells the first stage to go on with the prompt, or samples a token, reports
// it to the home bridge and, unless that token ends the generation, sends it to the first stage, with its engine's
// guesses of the tokens after it when it drafts. After a window of its own (rows) it samples for every row in turn,
// as long as the row after ran the token it just picked: those rows were right, and the frame it sends starts behind
// them.
func (st *stage) close(r *Request, hops []wire.HopRec, last, rows bool) error {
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
		return st.send(&wire.Frame{Kind: wire.KindNext, Turn: st.turn, Session: a.Session, Pos: st.pos})
	}
	n := 1 // rows it samples for: the last one, or all of its own window
	if rows {
		n = len(st.sent)
	}
	var tok int32
	kept := 0
	for row := 0; row < n; row++ {
		var cands []sample.Cand
		if r.Logits != nil {
			per := len(r.Logits) / n
			cands = sample.TopK(r.Logits[row*per:(row+1)*per], s.TopK, s.MaxToken)
		} else {
			per := min(len(r.TopIDs), len(r.TopLogits)) / n
			for i := row * per; i < (row+1)*per; i++ {
				cands = append(cands, sample.Cand{ID: r.TopIDs[i], Logit: r.TopLogits[i]})
			}
		}
		if len(cands) == 0 {
			return errors.New("the engine returned no candidates")
		}
		t := &wire.Token{Session: a.Session, Step: st.step, ID: sample.Pick(cands, s.Temp, s.TopP, s.Seed, st.step)}
		st.step++
		switch {
		case slices.Contains(s.Stop, t.ID):
			t.Why = wire.WhyStop
		case st.step-s.Step0 >= s.MaxNew:
			t.Why = wire.WhyLength
		}
		t.Hops, st.hops = st.hops, nil
		if err := st.conn.SendWait(st.ctx, &wire.Msg{Token: t}); err != nil {
			return err
		}
		if t.Why != "" {
			st.ended = true // the session stays until its bridge ends it
			return nil
		}
		if tok, kept = t.ID, row+1; row+1 < n {
			if st.sent[row+1] != tok { // the row after this one ran another token: nothing from it on counts
				break
			}
			if st.right[row]++; st.looked {
				st.lright[row]++
			}
		}
	}
	next := st.pos - n + kept // where tok goes: behind the rows that were right
	if st.ahead != nil {
		if kept == n && st.ahead[0] == tok {
			// Every row was right, and the window it sent behind them begins with the token they give: that window is
			// under way with tok in it, and is what comes round next. Nothing is to send.
			st.sent, st.sentPos, st.ahead = st.ahead, next, nil
			for i := range st.sent[1:] {
				if st.tried[i]++; st.looked {
					st.ltried[i]++
				}
			}
			if st.windows++; st.looked {
				st.lwins++
			}
			return nil
		}
		st.alost++
	}
	if a.Spec > 0 && (kept < n || st.ahead != nil) { // it takes rows back, of the window it had or of the one behind it
		st.turn = (st.turn + 1) % wire.MaxTurn
	}
	st.ahead = nil
	frame := []int32{tok}
	lo := next - st.toks0
	held := st.toks != nil && lo >= 0 && lo <= len(st.toks) // it holds the session's tokens up to tok's place: tok joins them, and then its guesses
	if held {
		st.toks = append(st.toks[:lo], tok)
	}
	st.looked = false
	var behind []int32 // the guesses that go as a window of their own, behind the frame
	if d, l, more := st.drafts(next); d+l > 0 {
		var g []int32
		if l > 0 && held {
			if more > 0 { // after a run that is sure, the guesses of a second window too
				g = lookup(st.toks, st.c.cfg.LookupSure, l+more)
			}
			if g == nil {
				least := st.c.cfg.LookupMin
				if d > 0 { // the engine would guess here: only a run that is surer than it goes first
					least = st.c.cfg.LookupSure
				}
				g = lookup(st.toks, least, l)
			}
		}
		if st.looked = len(g) > 0; !st.looked && d > 0 {
			g = st.draft(next, tok, d)
		}
		if st.looked && len(g) > l {
			g, behind = g[:l], g[l:]
		}
		frame = append(frame, g...)
	}
	for i := range frame[1:] {
		if st.tried[i]++; st.looked {
			st.ltried[i]++
		}
	}
	if len(frame) > 1 {
		if st.windows++; st.looked {
			st.lwins++
		}
	}
	st.sent, st.sentPos, st.ahead = frame, next, behind
	if held {
		st.toks = append(append(st.toks, frame[1:]...), behind...)
	}
	err := st.send(&wire.Frame{Kind: wire.KindTokens, Turn: st.turn, Session: a.Session, Pos: next, T: len(frame), Payload: wire.Tokens(frame)})
	if err != nil || behind == nil {
		return err
	}
	st.aheads++
	return st.send(&wire.Frame{Kind: wire.KindTokens, Ahead: true, Turn: st.turn, Session: a.Session, Pos: next + len(frame), T: len(behind),
		Payload: wire.Tokens(behind)})
}

// drafts is how many guesses the head sends with the token that goes to position pos: head of them by its engine, look
// from the session's own tokens where its last ones stood before (lookup). Each is as many as the consumer is set to
// make and as the path's window, a pass, the tokens left to generate and the positions left hold; head is none when the
// engine does not draft, or would without the tokens of some rows. While another session of its consumer is
// mid-answer head is Config.DraftBeside at most, and look no more than head: that session's steps share this one's
// passes, and run as many rows as the longest window there, whether its own guesses are right or not. So lookup then
// fills the rows the engine's guesses would have had, and guesses nothing beside others where no engine does.
// ponytail: none of either while this consumer runs another session where its engine takes no windows beside other
// steps (Config.Mix, as with paged experts): a window is then a pass of its own, where single tokens share one.
//
// more is how many further guesses lookup may add for a window of their own behind the first (Assign.Spec,
// Config.DraftAhead): as many rows as the first window has, as far as the tokens and positions left hold them, 2 at
// least, and none while another session is mid-answer.
// ponytail: one window ahead, of lookup's guesses alone. Each further one would need a saved state of its own at
// every stage, and the MTP head's guesses fit one window.
func (st *stage) drafts(pos int) (head, look, more int) {
	a, s, cfg := &st.a, st.a.Sampling, &st.c.cfg
	if _, ok := cfg.Engine.(Drafter); ok && !st.blind {
		head = cfg.Draft
	}
	if head <= 0 && cfg.Lookup <= 0 || !cfg.Mix && !st.c.alone() {
		return 0, 0, 0
	}
	left := s.MaxNew - (st.step - s.Step0) // the token itself gives the first of these
	room := min(left-1, cfg.MaxPos-pos-1)  // guesses that the tokens left to generate and the positions left hold
	most, look := min(maxDrafts, a.Window-1, st.passRows()-1, room), cfg.Lookup
	beside := st.c.othersAnswering(st.mid)
	if beside {
		head = min(head, cfg.DraftBeside)
		look = min(look, head)
	}
	head, look = max(0, min(head, most)), max(0, min(look, most))
	if a.Spec > 0 && cfg.DraftAhead > 0 && !beside && look > 0 {
		if more = min(look+1, a.Window, room-look); more < 2 {
			more = 0
		}
	}
	return head, look, more
}

// draft asks the engine for its guesses of the n tokens after tok, which goes to position pos; the engine's state
// goes back there first. The worker runs it behind the passes queued before it, with the guesses other sessions' heads
// ask for meanwhile (worker.take). No guesses are no harm: the token then goes alone.
func (st *stage) draft(pos int, tok int32, n int) []int32 {
	d := &Draft{Pos: pos, Token: tok, N: n}
	defer func(t time.Time) { st.draftNs += time.Since(t) }(time.Now())
	res := st.c.do(st.ctx, &job{pass: pass{session: st.a.Session}, draft: d, first: st.a.First})
	if res.err != nil { // the session ended meanwhile: the job may still run, and nothing of it may be read
		return nil
	}
	if d.Err != nil {
		st.c.draftOnce.Do(func() { log.Printf("no drafts: %v", d.Err) })
		return nil
	}
	return d.IDs[:min(len(d.IDs), n)]
}

// drafted says what became of the head's guesses, for the log: nothing when it made none, and of all of them, which of
// those were lookup's when some were.
func (st *stage) drafted() string {
	if st.windows == 0 {
		return ""
	}
	count := func(tried, right *[maxDrafts]int) (sent, kept int, by string) {
		for i, n := range tried {
			if n > 0 {
				sent, kept = sent+n, kept+right[i]
				by += fmt.Sprintf(" %d%%", 100*right[i]/n)
			}
		}
		return
	}
	sent, kept, by := count(&st.tried, &st.right)
	s := fmt.Sprintf(": %d of %d drafts in %d windows were right (by place:%s), %.2f tokens a window, %.1f ms of drafting a window",
		kept, sent, st.windows, by, 1+float64(kept)/float64(st.windows), st.draftNs.Seconds()*1e3/float64(max(st.windows-st.lwins, 1))) // the engine's windows
	if st.lwins > 0 {
		sent, kept, by = count(&st.ltried, &st.lright)
		s += fmt.Sprintf("; of them lookup's: %d of %d in %d windows (by place:%s)", kept, sent, st.lwins, by)
	}
	if st.aheads > 0 {
		s += fmt.Sprintf("; %d windows sent ahead, %d of them taken back", st.aheads, st.alost)
	}
	return s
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
