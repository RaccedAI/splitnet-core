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
// stage ends a pass at a mark inside it only when a stage of the path cannot mark there (Assign.Inner). The prefix
// mark (Assign.Prefix) counts among the marks, and every stage knows it by its position. A stage that continues a kept
// session (Assign.At) first brings its state back to At; one that starts as a copy (Assign.From) first has it copied.
//
// While another stage of its consumer is mid-answer, a first stage cuts a prompt into passes of the consumer's hold
// rows at most (Config.PromptHold), so that the other session's steps wait no longer than the hold for a pass. A stage
// is mid-answer from a single-row step or a window to its next pass of a prompt.
//
// On a path whose every stage keeps rows pending (Assign.Window), a pass of 2 to that many rows without a mark is a
// window: the frame after it may start anywhere past the window's first row, and the stage then goes on from there,
// as if the rows from there on had never run. A head whose engine drafts uses that: it sends the first stage the token
// it sampled with its guesses of the tokens after it, picks a token for every row of that window when it comes round,
// reports each, and keeps the rows whose guess was the pick before, so one trip round the ring gives up to a
// window's worth of tokens. A pick draws from the seed and its step alone, so they are the tokens that one row a trip
// gives, as far as a pass of several rows computes what passes of one do.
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
	win     int           // rows of its last pass, when that was a window: they are pending
	step    int           // head: the next token's step
	hops    []wire.HopRec // head: the records of the passes since the last token
	ended   bool          // head: the generation is over, and what still comes is late

	// a head on a path with windows
	sent    []int32 // the frame it last sent the first stage, a token it sampled and its guesses of the next ones, which starts at sentPos
	sentPos int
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
}

// maxDrafts is the most guesses a head sends after a token: a window holds no more rows.
const maxDrafts = 7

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
	defer st.exit()
	if s := st.a.Sampling; st.a.Head && s != nil {
		defer func() {
			log.Printf("session %x ended after %d tokens sampled here%s", st.a.Session, st.step-s.Step0, st.drafted())
		}()
	}
	defer st.answer(false)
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
	last := &job{pass: pass{session: id}, free: true} // it names the session, so that no pass waits for a step of it (worker.take)
	if !st.keep.Load() {
		st.c.do(context.Background(), last)
		return
	}
	k := &wire.Kept{Session: id}
	if !st.c.forget(st) {
		st.c.do(context.Background(), last)
		k.Err = "the session ended"
	} else {
		var err error
		at := int(st.keepAt.Load())
		last.free, last.call = false, func(t *table) { k.Pos, k.Marks, k.Prefix, err = t.keep(id, at, st.c.cfg.Engine) }
		st.c.do(context.Background(), last)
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
	if st.ended {
		return nil
	}
	if a.Head && !a.First && a.Window > 0 && f.Kind == wire.KindTokens { // the session's tokens, from the bridge
		if st.toks == nil && f.T > 0 && len(f.Payload) == 4*f.T {
			st.toks, st.toks0 = wire.TokensOf(f.Payload), f.Pos
		}
		return nil
	}
	// A frame that starts among the rows of the stage's last pass, a window, says that the head kept only the rows
	// before it: the stage goes on from there, and its engine's state follows when the pass comes (worker.prepare).
	// One that starts where the window did is a copy of the window's own frame, which is dropped as ever.
	if f.Kind != wire.KindNext && len(st.pending) == 0 && f.Pos > st.pos-st.win && f.Pos < st.pos {
		st.pos = f.Pos
	}
	if f.Pos < st.pos+len(st.pending) && f.Kind != wire.KindNext || f.Pos < st.pos {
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
		if a.Head && a.Window > 0 && st.c.cfg.Lookup > 0 { // the prompt, for the head's own guesses: no bridge sends a first stage its tokens twice
			if st.toks == nil {
				st.toks0 = f.Pos
			}
			if lo := f.Pos - st.toks0; lo >= 0 && lo <= len(st.toks) {
				st.toks = append(st.toks[:lo], ids...)
			}
		}
	case a.First && f.Kind == wire.KindNext && len(st.pending) > 0:
	case !a.First && f.Kind == wire.KindHidden && f.T > 0:
		if p.x, p.T = wire.HiddenOf(f.Enc, f.Payload, f.T, st.c.cfg.Info.Hidden), f.T; p.x == nil {
			return fmt.Errorf("a frame of %d bytes in encoding %d, which is not %d rows of hidden states", len(f.Payload), f.Enc, f.T)
		}
	default:
		return fmt.Errorf("a frame of kind %d with %d rows and %d bytes, which this stage does not take", f.Kind, f.T, len(f.Payload))
	}
	if a.First {
		pass := st.passRows()
		if st.c.cfg.PromptHold > 0 && st.c.othersAnswering(st.mid) {
			pass = min(pass, int(st.c.holdRows.Load()))
		}
		p.T = min(len(st.pending), pass)
		// A pass holds at most one mark, and it ends at the first unless every stage marks inside a pass.
		if ms := marksIn(st.marks, st.pos, p.T); len(ms) > 1 || len(ms) == 1 && ms[0] < st.pos+p.T && !(a.Inner || a.Head) {
			p.T = ms[0] - st.pos
		}
		p.tokens, last = st.pending[:p.T], p.T == len(st.pending)
	}
	if st.pos+p.T > st.c.cfg.MaxPos {
		return fmt.Errorf("position %d is past the %d this consumer takes", st.pos+p.T, st.c.cfg.MaxPos)
	}
	p.session, p.pos = a.Session, st.pos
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
	out := wire.Frame{Kind: wire.KindHidden, Last: last, Session: a.Session, Pos: p.pos, T: p.T}
	out.Enc, out.Payload = wire.Hidden(a.Enc, res.req.Hidden, st.c.cfg.Info.Hidden)
	rec.Out, rec.Send = uint32(len(out.Payload)), time.Now().UnixNano()
	out.Hops = append(hops, rec)
	return st.send(&out)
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
		return st.send(&wire.Frame{Kind: wire.KindNext, Session: a.Session, Pos: st.pos})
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
	frame := []int32{tok}
	lo := next - st.toks0
	held := st.toks != nil && lo >= 0 && lo <= len(st.toks) // it holds the session's tokens up to tok's place: tok joins them, and then its guesses
	if held {
		st.toks = append(st.toks[:lo], tok)
	}
	st.looked = false
	if d, l := st.drafts(next); d+l > 0 {
		var g []int32
		if l > 0 && held {
			least := st.c.cfg.LookupMin
			if d > 0 { // the engine would guess here: only a run that is surer than it goes first
				least = st.c.cfg.LookupSure
			}
			g = lookup(st.toks, least, l)
		}
		if st.looked = len(g) > 0; !st.looked && d > 0 {
			g = st.draft(next, tok, d)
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
	st.sent, st.sentPos = frame, next
	if held {
		st.toks = append(st.toks, frame[1:]...)
	}
	return st.send(&wire.Frame{Kind: wire.KindTokens, Session: a.Session, Pos: next, T: len(frame), Payload: wire.Tokens(frame)})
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
func (st *stage) drafts(pos int) (head, look int) {
	a, s, cfg := &st.a, st.a.Sampling, &st.c.cfg
	if _, ok := cfg.Engine.(Drafter); ok && !st.blind {
		head = cfg.Draft
	}
	if head <= 0 && cfg.Lookup <= 0 || !cfg.Mix && !st.c.alone() {
		return 0, 0
	}
	left := s.MaxNew - (st.step - s.Step0) // the token itself gives the first of these
	most, look := min(maxDrafts, a.Window-1, st.passRows()-1, left-1, cfg.MaxPos-pos-1), cfg.Lookup
	if st.c.othersAnswering(st.mid) {
		head = min(head, cfg.DraftBeside)
		look = min(look, head)
	}
	return max(0, min(head, most)), max(0, min(look, most))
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
