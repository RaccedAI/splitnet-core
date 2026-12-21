package consumer

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"time"

	"splitmeshai/internal/wire"
)

// table is the worker's sessions by id: at most max live ones and maxKept kept ones (the least recently used goes
// first), and after each sweep none unused for longer than idle (0: no limit). A kept session's run has ended and its
// state waits for a continue (keep, resume). Only drop and evict release a session, and they remove it as they do, so
// every session is released exactly once; evict also tells evicted about a kept one, since its bridge did not ask for
// it to go. Only the worker goroutine touches it.
type table struct {
	m       map[uint64]*entry
	max     int
	maxKept int
	idle    time.Duration
	now     func() time.Time
	tick    uint64          // use counter: LRU order that never depends on the clock's resolution
	evicted func(id uint64) // nil: nobody is told
}

type entry struct {
	s      Session
	last   time.Time
	use    uint64
	kept   bool
	marks  []Mark // the last wire.MaxMarks taken, ascending, none past the session's position
	prefix Mark   // the prefix mark (Assign.Prefix), apart from marks: it stays until the session goes or is continued from before it
}

func newTable(max, maxKept int, idle time.Duration, now func() time.Time, evicted func(uint64)) *table {
	return &table{m: map[uint64]*entry{}, max: max, maxKept: maxKept, idle: idle, now: now, evicted: evicted}
}

func (t *table) get(id uint64) *entry { return t.m[id] }

func (t *table) add(id uint64, s Session) *entry {
	e := &entry{s: s}
	t.m[id] = e
	t.touch(e)
	return e
}

// touch marks e as just used.
func (t *table) touch(e *entry) {
	t.tick++
	e.use, e.last = t.tick, t.now()
}

// drop releases and forgets a session; an unknown id does nothing.
func (t *table) drop(id uint64) {
	if e := t.m[id]; e != nil {
		delete(t.m, id)
		for _, m := range e.marks {
			m.Release()
		}
		if e.prefix != nil {
			e.prefix.Release()
		}
		e.s.Release()
	}
}

// evict drops a session to make room, and tells evicted when it was a kept one.
func (t *table) evict(id uint64) {
	e := t.m[id]
	t.drop(id)
	if e != nil && e.kept && t.evicted != nil {
		t.evicted(id)
	}
}

// sweep evicts the sessions unused for longer than idle. ponytail: the worker sweeps before each call, not on a timer;
// without calls nothing needs the memory, and a hang-up releases everything anyway.
func (t *table) sweep() {
	if t.idle <= 0 {
		return
	}
	now := t.now()
	for id, e := range t.m {
		if now.Sub(e.last) > t.idle {
			t.evict(id)
		}
	}
}

// lru is the least recently used live session, or kept one, but spare (0 when there is none). ponytail: a linear
// scan, fine for the handful of sessions a GPU holds; a container/list LRU if they ever reach the thousands.
func (t *table) lru(kept bool, spare uint64) uint64 {
	lru, oldest := uint64(0), uint64(math.MaxUint64)
	for id, e := range t.m {
		if e.kept == kept && id != spare && e.use < oldest {
			lru, oldest = id, e.use
		}
	}
	return lru
}

// count is how many sessions are live, or kept.
func (t *table) count(kept bool) int {
	n := 0
	for _, e := range t.m {
		if e.kept == kept {
			n++
		}
	}
	return n
}

// makeRoom drops least recently used live sessions until one more fits: those whose stage ended and whose release has
// not come yet. Kept sessions have a limit of their own (keep).
func (t *table) makeRoom() {
	for t.count(false) >= t.max {
		t.drop(t.lru(false, 0))
	}
}

// reclaim is the memory makeRoom would release: the least recently used live session's when the live ones are at the
// limit (only add grows them, after makeRoom, so there are never more than max).
func (t *table) reclaim() int64 {
	if t.count(false) < t.max {
		return 0
	}
	return t.m[t.lru(false, 0)].s.Bytes()
}

// bytes is the device memory all sessions hold.
func (t *table) bytes() int64 {
	var n int64
	for _, e := range t.m {
		n += e.s.Bytes()
	}
	return n
}

// fit evicts kept sessions but spare, least recently used first, until more bytes fit beside used within budget (0:
// no limit). It evicts none, and reports false, when not even all of them would make room.
func (t *table) fit(used, more, budget int64, spare uint64) bool {
	if budget <= 0 || used+more <= budget {
		return true
	}
	kept := int64(0)
	for id, e := range t.m {
		if e.kept && id != spare {
			kept += e.s.Bytes()
		}
	}
	if used-kept+more > budget {
		return false
	}
	for used+more > budget {
		id := t.lru(true, spare)
		used -= t.get(id).s.Bytes()
		t.evict(id)
	}
	return true
}

// clear drops every session, kept ones without telling anyone: they go with the connection, which their bridge sees.
func (t *table) clear() {
	for id := range t.m {
		t.drop(id)
	}
}

// keep keeps a session's state for a continue after its run, and reports where it is, the positions of its marks and
// that of its prefix mark (0: none). The least recently used kept session beyond the limit is evicted. at, when it is
// not 0, is where the session's tokens end by its bridge's count: a state whose last pass left rows pending goes back
// there, as far as they reach, and one that cannot stays where it is, and says so. Behind a window that ran ahead, the
// tokens may end among the rows of the window before it, which only the state the engine kept from before that window
// still has pending (Saver): that state comes back for it, and stays if the tokens end before its rows too, which the
// position reported says. The engine says whether it has one, not the stage, whose last pass may have run without the
// stage hearing of it once it was told to stop.
func (t *table) keep(id uint64, at int, eng Engine) (pos int, marks []int, prefix int, err error) {
	e := t.m[id]
	if e == nil {
		return 0, nil, 0, errors.New("the session has no state here")
	}
	if at > 0 && at != e.s.Pos() && eng.Rollback(e.s, at) != nil {
		if sv, ok := eng.(Saver); ok && sv.Saved(e.s) > at && sv.Restore(e.s, sv.Saved(e.s)) == nil {
			eng.Rollback(e.s, at)
		}
	}
	e.kept = true
	t.touch(e)
	for t.count(true) > t.maxKept {
		t.evict(t.lru(true, 0))
	}
	if t.m[id] == nil {
		return 0, nil, 0, errors.New("this consumer keeps no sessions")
	}
	for _, m := range e.marks {
		marks = append(marks, m.Pos())
	}
	if e.prefix != nil {
		prefix = e.prefix.Pos()
	}
	return e.s.Pos(), marks, prefix, nil
}

// resume takes a kept session back for a continue at at: its state goes back to its mark there, or stays as it is when
// it is at at already, and the marks past at go, the prefix mark too, since they are of tokens the continue replaces.
func (t *table) resume(id uint64, at int, eng Engine) error {
	e := t.m[id]
	switch {
	case e == nil || !e.kept:
		return errors.New("its state is not kept here (evicted, or never was)")
	case e.s.Pos() == at:
	default:
		i := slices.IndexFunc(e.marks, func(m Mark) bool { return m.Pos() == at })
		if i < 0 {
			return fmt.Errorf("it is at %d and holds no mark at %d", e.s.Pos(), at)
		}
		if err := eng.Rewind(e.s, e.marks[i]); err != nil {
			return err
		}
	}
	e.dropMarks(func(m Mark) bool { return m.Pos() > at })
	if e.prefix != nil && e.prefix.Pos() > at {
		e.prefix.Release()
		e.prefix = nil
	}
	e.kept = false
	t.touch(e)
	return nil
}

// mark adds a mark taken at the session's position: it replaces those at or past it, and the oldest goes beyond
// wire.MaxMarks. A prefix mark replaces the prefix mark, and is no other's concern.
func (e *entry) mark(m Mark, prefix bool) {
	if prefix {
		if e.prefix != nil {
			e.prefix.Release()
		}
		e.prefix = m
		return
	}
	e.dropMarks(func(x Mark) bool { return x.Pos() >= m.Pos() })
	e.marks = append(e.marks, m)
	if n := len(e.marks); n > wire.MaxMarks {
		for _, x := range e.marks[:n-wire.MaxMarks] {
			x.Release()
		}
		e.marks = slices.Delete(e.marks, 0, n-wire.MaxMarks)
	}
}

// dropMarks releases and forgets the marks for which del says so.
func (e *entry) dropMarks(del func(Mark) bool) {
	e.marks = slices.DeleteFunc(e.marks, func(m Mark) bool {
		if del(m) {
			m.Release()
			return true
		}
		return false
	})
}
