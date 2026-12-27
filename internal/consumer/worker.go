package consumer

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log"
	"runtime"
	"slices"
	"time"

	"splitmeshai/internal/wire"
)

// errTooLarge is the stable text of a pass the memory budget refuses.
var errTooLarge = errors.New("session too large for this consumer's memory budget")

// pass is one forward a stage asks the worker for: T tokens of a session at pos, as ids on the chunk with the
// embedding and as T*Hidden floats elsewhere. head asks the chunk with the output layer for the last row's candidates
// (topK > 0) or logits; pos 0 starts the session afresh. mark is the row after which the pass takes a mark of the
// session (0: none), prefix says that mark is the session's prefix mark (Assign.Prefix), and quiet that nothing reads
// what the pass gives (Request.Quiet). window leaves the rows pending (Request.Window), rows asks the head for every
// row's candidates, and ids are the rows' tokens where the engine drafts and x is all the pass brings. A pass at a
// position before the session's own rolls the session back to it first, which the engine takes among the rows its
// last pass left pending. save has the engine keep the session's state as it is before the pass (Saver), for a window
// that runs ahead of the one before it being settled; back > 0 is the position of such a state to put back first, for
// a pass that goes on from a row of the window before that one. reserve says the session is one that may get such a
// window: the room for that state is taken with its first pass, within the memory budget, so that no window ahead
// ever runs without a way back.
type pass struct {
	session  uint64
	pos, T   int
	tokens   []int32
	x        []float32
	head     bool
	topK     int
	maxToken int32
	mark     int
	prefix   bool
	quiet    bool
	window   bool
	rows     bool
	ids      []int32
	save     bool
	back     int
	reserve  bool
}

// job is one call queued for the worker: a pass, (free) the release of pass.session, (draft) a head's guesses for
// pass.session, or (call) something else to do on the worker's goroutine between two passes, the only place the engine
// and the session table may be used.
type job struct {
	pass  pass
	free  bool
	draft *Draft // filled when the job is done; first says its stage is the session's first too, which steps with the guesses at once
	first bool
	call  func(*table)
	done  chan result // buffered: the worker never waits for the caller
}

// result is what became of a job: the request as the engine filled it, when its engine pass began and how many
// sessions shared it, or why the job failed.
type result struct {
	req   *Request
	start time.Time
	batch int
	err   error
}

// decode reports whether j is a single-token step of a running session, the kind of job that shares a pass.
func (j *job) decode() bool { return !j.free && j.pass.T == 1 && j.pass.pos > 0 }

// step reports whether j is a step that shares a pass with other sessions': a single token of a running session, or a
// window of one where the engine takes them together (mix, Config.Mix).
func (j *job) step(mix bool) bool { return j.decode() || mix && j.pass.window && j.pass.pos > 0 }

// prompt reports whether j is a pass that may share one with steps where the engine mixes them (Config.Mix): any pass
// but a decode step, a window, and one that asks for every row's candidates.
func (j *job) prompt() bool {
	return j.call == nil && j.draft == nil && !j.free && !j.decode() && !j.pass.window && !j.pass.rows
}

// do queues j for the worker and waits for its result, unless ctx ends first: the worker still runs the job then, and
// nobody reads what comes of it.
func (c *Consumer) do(ctx context.Context, j *job) result {
	j.done = make(chan result, 1)
	select {
	case c.jobs <- j:
	case <-ctx.Done():
		return result{err: ctx.Err()}
	}
	select {
	case r := <-j.done:
		return r
	case <-ctx.Done():
		return result{err: ctx.Err()}
	}
}

// worker owns the engine and the session table for the life of one connection.
type worker struct {
	c    *Consumer
	tab  *table
	err  error    // the engine failed: every job gets this
	back []uint64 // the sessions of the last pass that step again at once: see take
	held []*job   // jobs taken off the queue that a pass left for the next ones, in the order they came
}

// work runs the queued jobs in order until quit closes, then releases every session. Once the engine fails it calls
// failed, so that the connection ends, fails every job still coming, and returns the engine's error. evicted hears of
// every kept session whose state it dropped to make room or for idling.
func (c *Consumer) work(quit <-chan struct{}, failed func(error), evicted func(uint64)) error {
	// The engine is driven from one thread. A goroutine that waited for a job goes on wherever the scheduler puts it,
	// and a pass launched from a thread that just woke took 1.76 times as long as one from the thread before it
	// (8 sessions of the 0.8B on an RTX 5070 Ti: 11.3 ms against 6.4 ms): a GPU driver keeps state by thread.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	w := &worker{c: c, tab: newTable(c.cfg.MaxSessions, c.cfg.KeepSessions, c.cfg.SessionIdle, c.now, evicted)}
	defer w.tab.clear()
	for {
		var j *job
		if len(w.held) > 0 {
			j, w.held = w.held[0], w.held[1:]
		} else {
			select {
			case j = <-c.jobs:
			case <-quit:
				return w.err
			}
		}
		if w.run(w.take(j)); w.err != nil && failed != nil {
			failed(w.err)
			failed = nil
		}
	}
}

// take returns j and, when j is a step, the steps of other sessions that ask the engine for the same thing (the engine
// gives a pass one Head and one MaxToken, and reads its rows' token ids for every request or for none), up to MaxBatch:
// those queued right behind it, and those of the sessions in back, for which it waits up to BatchWait. Those are the
// sessions of the last pass that this consumer is the whole path of: each steps again as soon as its token is sampled,
// microseconds later, and a pass that starts on the first of them to come back runs without the others, which then run
// without it, pass after pass. One that stays away that long has stopped, and none is waited for again until a pass
// names it. The jobs it cannot add are held, and run next in the order they came: only steps pass them, which are never
// of a session that a job before them is for, as a session asks for one thing at a time. The steps come sorted by
// session, whatever order they came in: the engine keeps a pass's graph for the next pass of the same sessions in that
// order.
// Where the engine mixes (Config.Mix), windows are steps like single tokens, and one prompt pass joins them, or they
// join one, the same way: a part of a prompt then runs with the steps it would otherwise hold up, with their MaxToken
// when it asks for candidates, and first. It waits up to eight times BatchWait for them: such a pass is long, and a
// step that misses it waits for all of it.
// The guesses that heads ask for are gathered the same way, into one call of the engine. A head asks between two of its
// session's steps, so guesses found behind a pass go first, and the pass is taken again after them: their sessions
// are then in it.
func (w *worker) take(j *job) (batch []*job) {
	mix, steps, prompts := w.c.cfg.Mix, 0, 0
	if j.draft == nil && !j.step(mix) && !(mix && j.prompt()) {
		return []*job{j}
	}
	var left []*job
	has := func(id uint64) bool {
		of := func(b *job) bool { return b.pass.session == id }
		return slices.ContainsFunc(batch, of) || slices.ContainsFunc(left, of)
	}
	fits := func(k *job) bool {
		switch {
		case j.draft != nil || k.draft != nil:
			if j.draft == nil || k.draft == nil || steps >= w.c.cfg.MaxBatch {
				return false
			}
		case k.step(mix) && steps >= w.c.cfg.MaxBatch, !k.step(mix) && !(mix && prompts == 0 && len(left) == 0 && k.prompt()):
			return false
		}
		return !slices.ContainsFunc(batch, func(b *job) bool {
			return b.pass.session == k.pass.session || b.step(mix) && k.step(mix) && b.pass.head != k.pass.head ||
				b.pass.head && k.pass.head && b.pass.maxToken != k.pass.maxToken || (b.pass.ids == nil) != (k.pass.ids == nil)
		})
	}
	add := func(k *job) {
		if batch = append(batch, k); k.step(mix) || k.draft != nil {
			steps++
		} else {
			prompts++
		}
	}
	var began time.Time
	more := func() *job { // the next job: one that is held or queued, else one that a session of back sends within the wait
		if len(w.held) > 0 {
			k := w.held[0]
			w.held = w.held[1:]
			return k
		}
		select {
		case k := <-w.c.jobs:
			return k
		default:
		}
		wait := w.c.cfg.BatchWait
		if wait <= 0 || steps >= w.c.cfg.MaxBatch || !slices.ContainsFunc(w.back, func(id uint64) bool { return !has(id) }) {
			return nil
		}
		if prompts > 0 {
			wait *= 8
		}
		if began.IsZero() {
			began = time.Now()
		}
		select {
		case k := <-w.c.jobs:
			return k
		case <-time.After(wait - time.Since(began)):
			w.back = nil
			return nil
		}
	}
	for add(j); steps < w.c.cfg.MaxBatch || mix && prompts == 0 && len(left) == 0; {
		k := more()
		if k == nil {
			break
		}
		if fits(k) {
			add(k)
		} else {
			left = append(left, k)
		}
	}
	if i := slices.IndexFunc(left, func(k *job) bool { return k.draft != nil }); j.draft == nil && i >= 0 {
		w.held = slices.Concat(batch, left[:i], left[i+1:], w.held)
		return w.take(left[i])
	}
	w.held = append(left, w.held...)
	slices.SortFunc(batch, func(a, b *job) int {
		if a.step(mix) != b.step(mix) {
			if a.step(mix) {
				return 1
			}
			return -1
		}
		return cmp.Compare(a.pass.session, b.pass.session)
	})
	return batch
}

// run runs a free on its own, the guesses of batch in one call of the engine, or its passes in one engine pass, and
// answers each job.
func (w *worker) run(batch []*job) {
	if w.err != nil {
		for _, j := range batch {
			j.done <- result{err: w.err}
		}
		return
	}
	for _, id := range w.tab.sweep() {
		w.c.failIdle(id)
	}
	eng, mix := w.c.cfg.Engine, w.c.cfg.Mix
	switch j := batch[0]; {
	case j.call != nil, j.free: // the session that it names, if it names one, is done: no pass waits for a step of it (take)
		w.back = slices.DeleteFunc(w.back, func(id uint64) bool { return id == j.pass.session })
		if j.free {
			w.tab.drop(j.pass.session)
		} else {
			j.call(w.tab)
		}
		j.done <- result{}
		return
	case j.draft != nil: // the sessions whose stage runs the guesses itself step again at once: the next pass waits for them
		var ds []*Draft
		w.back = w.back[:0]
		var adding int64
		for _, j := range batch {
			// The guesses' rows of the caches count against the memory budget as a pass's do (prepare): a head
			// whose guesses do not fit gets none.
			if e, d := w.tab.get(j.pass.session), j.draft; e != nil && !e.kept {
				if more := e.s.BytesAt(d.Pos+d.N) - e.s.Bytes(); w.tab.fit(w.tab.bytes()+adding, more, w.c.cfg.MaxKVBytes, 0) {
					adding, d.Session = adding+more, e.s
					ds = append(ds, d)
				}
			}
			if j.first {
				w.back = append(w.back, j.pass.session)
			}
		}
		if len(ds) > 0 {
			eng.(Drafter).Draft(ds)
		}
		for _, j := range batch {
			j.done <- result{}
		}
		return
	}
	var reqs []*Request
	var jobs []*job
	var adding int64 // allocations the engine will make for requests already in this pass
	order := batch
	if len(batch) > 1 && !batch[0].step(mix) { // give running steps first claim on the budget
		order = append(slices.Clone(batch[1:]), batch[0])
	}
	for _, j := range order {
		r, err := w.prepare(&j.pass, &adding)
		if err != nil {
			j.done <- result{err: err}
			continue
		}
		reqs, jobs = append(reqs, r), append(jobs, j)
	}
	if n := len(jobs); n == 0 {
		return
	} else if n > 1 && !jobs[n-1].step(mix) { // the engine takes the prompt pass first
		reqs, jobs = slices.Concat(reqs[n-1:], reqs[:n-1]), slices.Concat(jobs[n-1:], jobs[:n-1])
	}
	// A pass that never returns has hung the device, and nothing here can get it back: the hook is all that is left.
	var hung *time.Timer
	if d, f := w.c.cfg.PassTimeout, w.c.cfg.OnHang; d > 0 && f != nil {
		hung = time.AfterFunc(d, func() { f(d) })
	}
	start := time.Now()
	err := eng.Forward(reqs)
	took := time.Since(start)
	if hung != nil {
		hung.Stop()
	}
	if err != nil {
		w.err = fmt.Errorf("consumer: engine failed: %w", err)
		for _, r := range reqs {
			if r.Mark != nil {
				r.Mark.Release()
			}
		}
		for _, j := range jobs {
			j.done <- result{err: w.err}
		}
		return
	}
	w.hold(jobs[0], took)
	w.back = w.back[:0]
	for i, j := range jobs {
		if m := reqs[i].Mark; m != nil {
			if e := w.tab.get(j.pass.session); e != nil && reqs[i].Err == nil {
				e.mark(m, j.pass.prefix)
				w.c.markOnce.Do(func() { log.Printf("a mark of this chunk's state holds %d bytes", m.Bytes()) })
			} else {
				m.Release()
			}
		}
		if j.pass.head && j.pass.tokens != nil && reqs[i].Err == nil { // its stage takes ids and samples: it feeds itself the token
			w.back = append(w.back, j.pass.session)
		}
		j.done <- result{req: reqs[i], start: start, batch: len(reqs)}
	}
}

// hold adjusts the consumer's hold rows (Config.PromptHold) to a pass that took took: it takes a quarter off them when
// a part of a prompt of that many rows, cut here, took longer than the hold, and adds a quarter when one took less than three
// quarters of it. A pass of a quarter more rows takes at most a quarter longer, so they settle where a pass takes
// between the two, or at Config.PromptRows, and stay there: a pass of as many rows as the one before can rerun its graph.
func (w *worker) hold(j *job, took time.Duration) {
	d, h := w.c.cfg.PromptHold, w.c.holdRows.Load()
	switch {
	case d <= 0 || !j.prompt() || j.pass.tokens == nil || int64(j.pass.T) != h:
	case took > d:
		w.c.holdRows.Store(max(int64(w.c.cfg.PromptRows), h*3/4&^7)) // whole blocks of the sparse attention's, and of the kernels' tiles
	case took < d*3/4:
		w.c.holdRows.Store(min(wire.MaxT, (h*5/4+7)&^7))
	}
}

// prepare finds the session of a pass, or starts it afresh at pos 0, and checks its position and the memory budget;
// adding counts the allocations still to come in Forward. run has swept the idle sessions already. The
// kept sessions' memory goes first, least recently used first, and only when that makes the pass fit: the budget
// refuses a pass, evicting nothing, when not even all of it would.
func (w *worker) prepare(p *pass, adding *int64) (*Request, error) {
	tab, eng := w.tab, w.c.cfg.Engine
	e := tab.get(p.session)
	switch {
	case p.pos == 0:
		tab.drop(p.session) // a fresh start: the old state goes either way
		if tab.count(false) >= tab.max {
			return nil, errFull
		}
		more := eng.NewBytes(p.T)
		if p.mark > 0 {
			more += eng.NewBytes(0)
		}
		if sv, ok := eng.(Saver); ok && (p.reserve || p.save) {
			more += sv.SaveBytes(nil)
		}
		if !tab.fit(tab.bytes()+*adding, more, w.c.cfg.MaxKVBytes, 0) {
			return nil, fmt.Errorf("%w: session %x at pos %d needs %d more bytes with %d of %d in use",
				errTooLarge, p.session, p.pos, more, tab.bytes()+*adding, w.c.cfg.MaxKVBytes)
		}
		s, err := eng.NewSession()
		if err != nil {
			return nil, fmt.Errorf("session %x: %w", p.session, err)
		}
		e = tab.add(p.session, s)
	case e == nil:
		return nil, fmt.Errorf("unknown session %x at pos %d", p.session, p.pos)
	case e.kept:
		return nil, fmt.Errorf("session %x is kept, not running", p.session)
	case p.back > 0 && restore(eng, e.s, p.back) != nil: // nor is the state from before its window ahead there
		return nil, fmt.Errorf("session %x: no way back to pos %d: nothing is kept of it at %d", p.session, p.pos, p.back)
	case e.s.Pos() != p.pos && eng.Rollback(e.s, p.pos) != nil: // not behind rows it left pending either
		return nil, fmt.Errorf("session %x: expected pos %d, got %d", p.session, e.s.Pos(), p.pos)
	}
	sv, saves := eng.(Saver)
	var extra int64
	if saves && (p.reserve || p.save) {
		extra = sv.SaveBytes(e.s)
	}
	// The table already counts the fixed state, including a new session's. Its cache grows in steps, not by T rows.
	// A new session was checked against NewBytes before it was allocated.
	used, more := tab.bytes()+*adding, int64(0)
	if p.pos > 0 {
		more = e.s.BytesAt(p.pos+p.T) - e.s.Bytes()
		if p.mark > 0 {
			more += e.s.CopyBytes(0)
		}
		if !tab.fit(used, more+extra, w.c.cfg.MaxKVBytes, 0) {
			return nil, fmt.Errorf("%w: session %x at pos %d needs %d more bytes with %d of %d in use",
				errTooLarge, p.session, p.pos, more+extra, used, w.c.cfg.MaxKVBytes)
		}
	} else {
		more = e.s.BytesAt(p.T) - e.s.Bytes()
		if p.mark > 0 {
			more += e.s.CopyBytes(0)
		}
	}
	// A session that may get a window ahead holds room for the state it keeps before one, from its first pass on: a
	// copy of its state, which the budget counts as it counts the session. So a session without room for it fails
	// here, as one that is too large, and not in the middle of an answer for want of a way back.
	if extra > 0 {
		if err := sv.Reserve(e.s); err != nil {
			return nil, fmt.Errorf("session %x: no room for the state it keeps before a window ahead: %w", p.session, err)
		}
	}
	if saves && p.save {
		if err := sv.Save(e.s); err != nil {
			return nil, fmt.Errorf("session %x: its state before a window ahead: %w", p.session, err)
		}
	}
	tab.touch(e)
	*adding += more // Reserve is already reflected in tab.bytes()
	r := &Request{Session: e.s, Tokens: p.tokens, X: p.x, T: p.T, Head: p.head, MaxToken: p.maxToken, MarkAt: p.mark,
		Window: p.window, IDs: p.ids, Quiet: p.quiet}
	if p.head {
		r.TopK, r.Rows = p.topK, p.rows // candidates only come from the head
	}
	return r, nil
}

// restore puts back the state the engine kept of s at pos (Saver), or says why it cannot.
func restore(eng Engine, s Session, pos int) error {
	sv, ok := eng.(Saver)
	if !ok {
		return errors.New("the engine keeps no state to go back to")
	}
	return sv.Restore(s, pos)
}

// fork starts the session id as a copy of the session from, running or kept, at its prefix mark, which must be at at
// (Assign.From); from stays as it is, and is touched, so that a source in use is evicted late. The copy counts as a new
// session: the kept sessions but from make room for it in the memory budget, least recently used first, as they do for
// a live one in prepare.
func (c *Consumer) fork(tab *table, id, from uint64, at int) error {
	src := tab.get(from)
	switch {
	case src == nil:
		return fmt.Errorf("%s: session %x has no state here", wire.ErrNoSource, from)
	case src.prefix == nil || src.prefix.Pos() != at:
		return fmt.Errorf("%s: session %x holds no prefix mark at %d", wire.ErrNoSource, from, at)
	}
	tab.touch(src)
	tab.drop(id)
	if tab.count(false) >= tab.max {
		return errFull
	}
	eng := c.cfg.Engine
	used, more := tab.bytes(), src.s.CopyBytes(at)
	if !tab.fit(used, more, c.cfg.MaxKVBytes, from) {
		return fmt.Errorf("%w: a copy of %d positions with %d of %d bytes in use", errTooLarge, at, used, c.cfg.MaxKVBytes)
	}
	s, err := eng.Fork(src.s, src.prefix)
	if err != nil {
		return err
	}
	tab.add(id, s)
	return nil
}
