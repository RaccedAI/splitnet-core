package consumer

import (
	"math"
	"time"
)

// table is the worker's sessions by id: at most max of them (the least recently used goes first), and after each
// sweep none unused for longer than idle (0: no limit). Only drop releases a session, and it removes the session as it
// does, so every session is released exactly once. Only the worker goroutine touches it.
type table struct {
	m    map[uint64]*entry
	max  int
	idle time.Duration
	now  func() time.Time
	tick uint64 // use counter: LRU order that never depends on the clock's resolution
}

type entry struct {
	s    Session
	last time.Time
	use  uint64
}

func newTable(max int, idle time.Duration, now func() time.Time) *table {
	return &table{m: map[uint64]*entry{}, max: max, idle: idle, now: now}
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
		e.s.Release()
	}
}

// sweep drops the sessions unused for longer than idle. ponytail: the worker sweeps before each call, not on a timer;
// without calls nothing needs the memory, and a hang-up releases everything anyway.
func (t *table) sweep() {
	if t.idle <= 0 {
		return
	}
	now := t.now()
	for id, e := range t.m {
		if now.Sub(e.last) > t.idle {
			t.drop(id)
		}
	}
}

// lru is the least recently used session (0 in an empty table). ponytail: a linear scan, fine for the handful of
// sessions a GPU holds; a container/list LRU if max ever reaches the thousands.
func (t *table) lru() uint64 {
	lru, oldest := uint64(0), uint64(math.MaxUint64)
	for id, e := range t.m {
		if e.use < oldest {
			lru, oldest = id, e.use
		}
	}
	return lru
}

// makeRoom drops least recently used sessions until one more fits.
func (t *table) makeRoom() {
	for len(t.m) >= t.max {
		t.drop(t.lru())
	}
}

// reclaim is the memory makeRoom would release: the least recently used session's when the table is full (only add
// grows it, after makeRoom, so it never holds more than max).
func (t *table) reclaim() int64 {
	if len(t.m) < t.max {
		return 0
	}
	return t.m[t.lru()].s.Bytes()
}

// bytes is the device memory all sessions hold.
func (t *table) bytes() int64 {
	var n int64
	for _, e := range t.m {
		n += e.s.Bytes()
	}
	return n
}

// clear drops every session.
func (t *table) clear() {
	for id := range t.m {
		t.drop(id)
	}
}
