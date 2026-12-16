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
)

// errTooLarge is the stable text of a pass the memory budget refuses.
var errTooLarge = errors.New("session too large for this consumer's memory budget")

// pass is one forward a stage asks the worker for: T tokens of a session at pos, as ids on the chunk with the
// embedding and as T*Hidden floats elsewhere. head asks the chunk with the output layer for the last row's candidates
// (topK > 0) or logits; pos 0 starts the session afresh. mark is the row after which the pass takes a mark of the
// session (0: none). window leaves the rows pending (Request.Window), rows asks the head for every row's candidates,
// and ids are the rows' tokens where the engine drafts and x is all the pass brings. A pass at a position before the
// session's own rolls the session back to it first, which the engine takes among the rows its last pass left pending.
type pass struct {
	session  uint64
	pos, T   int
	tokens   []int32
	x        []float32
	head     bool
	topK     int
	maxToken int32
	mark     int
	window   bool
	rows     bool
	ids      []int32
}

// job is one call queued for the worker: a pass, (free) the release of pass.session, or (call) something else to do
// on the worker's goroutine between two passes, the only place the engine and the session table may be used.
type job struct {
	pass pass
	free bool
	call func(*table)
	done chan result // buffered: the worker never waits for the caller
}

// result is what became of a job: the request as the engine filled it, when its engine pass began and how many
// sessions shared it, or why the job failed.
type result struct {
	req   *Request
	start time.Time
	batch int
	err   error
}

// decode reports whether j is a single-token step of a running session, the only kind of job that shares a pass.
func (j *job) decode() bool { return !j.free && j.pass.T == 1 && j.pass.pos > 0 }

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
	var next *job
	for {
		j := next
		if j == nil {
			select {
			case j = <-c.jobs:
			case <-quit:
				return w.err
			}
		}
		var batch []*job
		batch, next = w.take(j)
		if w.run(batch); w.err != nil && failed != nil {
			failed(w.err)
			failed = nil
		}
	}
}

// take returns j and, when j is a decode step, the decode steps of other sessions that ask the engine for the same
// thing (the engine gives a pass one Head and one MaxToken), up to MaxBatch: those queued right behind it, and those
// of the sessions in back, for which it waits up to BatchWait. Those are the sessions of the last pass that this
// consumer is the whole path of: each steps again as soon as its token is sampled, microseconds later, and a pass that
// starts on the first of them to come back runs without the others, which then run without it, pass after pass. One
// that stays away that long has stopped, and none is waited for again until a pass names it. The first job it cannot
// add comes back as next, to run right after, so jobs run in the order they came. The steps come sorted by session,
// whatever order they came in: the engine keeps a pass's graph for the next pass of the same sessions in that order.
func (w *worker) take(j *job) (batch []*job, next *job) {
	batch = []*job{j}
	has := func(id uint64) bool {
		return slices.ContainsFunc(batch, func(b *job) bool { return b.pass.session == id })
	}
	var late <-chan time.Time
	more := func() *job { // the next job: one that is queued, else one that a session of back sends within the wait
		select {
		case k := <-w.c.jobs:
			return k
		default:
		}
		if w.c.cfg.BatchWait <= 0 || !slices.ContainsFunc(w.back, func(id uint64) bool { return !has(id) }) {
			return nil
		}
		if late == nil {
			late = time.After(w.c.cfg.BatchWait)
		}
		select {
		case k := <-w.c.jobs:
			return k
		case <-late:
			w.back = nil
			return nil
		}
	}
	for j.decode() && len(batch) < w.c.cfg.MaxBatch {
		k := more()
		if k == nil {
			break
		}
		if !k.decode() || k.pass.maxToken != j.pass.maxToken || k.pass.head != j.pass.head || has(k.pass.session) {
			next = k
			break
		}
		batch = append(batch, k)
	}
	slices.SortFunc(batch, func(a, b *job) int { return cmp.Compare(a.pass.session, b.pass.session) })
	return batch, next
}

// run runs a free on its own, or the passes of batch in one engine pass, and answers each job.
func (w *worker) run(batch []*job) {
	if w.err != nil {
		for _, j := range batch {
			j.done <- result{err: w.err}
		}
		return
	}
	w.tab.sweep()
	switch j := batch[0]; {
	case j.call != nil:
		j.call(w.tab)
		j.done <- result{}
		return
	case j.free:
		w.tab.drop(j.pass.session)
		j.done <- result{}
		return
	}
	eng := w.c.cfg.Engine
	var reqs []*Request
	var jobs []*job
	var adding int64 // KV the requests already in this pass will add
	for _, j := range batch {
		r, err := w.prepare(&j.pass, adding)
		if err != nil {
			j.done <- result{err: err}
			continue
		}
		adding += int64(r.T) * eng.KVBytesPerPos()
		reqs, jobs = append(reqs, r), append(jobs, j)
	}
	if len(reqs) == 0 {
		return
	}
	// A pass that never returns has hung the device, and nothing here can get it back: the hook is all that is left.
	var hung *time.Timer
	if d, f := w.c.cfg.PassTimeout, w.c.cfg.OnHang; d > 0 && f != nil {
		hung = time.AfterFunc(d, func() { f(d) })
	}
	start := time.Now()
	err := eng.Forward(reqs)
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
	w.back = w.back[:0]
	for i, j := range jobs {
		if m := reqs[i].Mark; m != nil {
			if e := w.tab.get(j.pass.session); e != nil && reqs[i].Err == nil {
				e.mark(m)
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

// prepare finds the session of a pass, or starts it afresh at pos 0, and checks its position and the memory budget;
// adding is the KV the requests already taken for this pass will add. run has swept the idle sessions already. The
// kept sessions' memory goes first, least recently used first, and only when that makes the pass fit: the budget
// refuses a pass, evicting nothing, when not even all of it would.
func (w *worker) prepare(p *pass, adding int64) (*Request, error) {
	tab, eng := w.tab, w.c.cfg.Engine
	e := tab.get(p.session)
	switch {
	case p.pos == 0:
		tab.drop(p.session) // a fresh start: the old state goes either way
		e = nil
	case e == nil:
		return nil, fmt.Errorf("unknown session %x at pos %d", p.session, p.pos)
	case e.kept:
		return nil, fmt.Errorf("session %x is kept, not running", p.session)
	case e.s.Pos() != p.pos && eng.Rollback(e.s, p.pos) != nil: // not behind rows it left pending either
		return nil, fmt.Errorf("session %x: expected pos %d, got %d", p.session, e.s.Pos(), p.pos)
	}
	// A live session says exactly what pos+T costs it (its cache grows in steps); a new one is counted by its
	// positions, so its first cache step and fixed state are first counted on its next pass.
	used, more := tab.bytes()+adding, int64(p.T)*eng.KVBytesPerPos()
	if e == nil {
		used -= tab.reclaim() // what makeRoom releases for the new session
	} else {
		more = e.s.BytesAt(p.pos+p.T) - e.s.Bytes()
	}
	if budget := w.c.cfg.MaxKVBytes; budget > 0 && used+more > budget {
		if used-tab.keptBytes()+more > budget {
			return nil, fmt.Errorf("%w: session %x at pos %d needs %d more bytes with %d of %d in use",
				errTooLarge, p.session, p.pos, more, used, budget)
		}
		for used+more > budget {
			id := tab.lru(true)
			used -= tab.get(id).s.Bytes()
			tab.evict(id)
		}
	}
	if e == nil {
		tab.makeRoom()
		s, err := eng.NewSession()
		if err != nil {
			return nil, fmt.Errorf("session %x: %w", p.session, err)
		}
		e = tab.add(p.session, s)
	} else {
		tab.touch(e)
	}
	r := &Request{Session: e.s, Tokens: p.tokens, X: p.x, T: p.T, Head: p.head, MaxToken: p.maxToken, MarkAt: p.mark,
		Window: p.window, IDs: p.ids}
	if p.head {
		r.TopK, r.Rows = p.topK, p.rows // candidates only come from the head
	}
	return r, nil
}
