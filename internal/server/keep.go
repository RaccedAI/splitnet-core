package server

import (
	"slices"
	"sync"
)

// keeper holds the sessions the bridge keeps for this server after their requests (Bridge.Keep). A request whose
// prompt shares a prefix with one continues it from there instead of running the whole prompt (gen.resume); while it
// does, the session is that request's alone. At most max are kept: the least recently kept goes, and its caller frees
// it on the bridge.
type keeper struct {
	mu   sync.Mutex
	max  int
	list []*kept // least recently kept first
}

// kept is one session the bridge keeps: its stages hold tokens[:end] (end 0: they are not all at one position) and the
// state at each of marks. conn is the bridge connection it was kept on (bridgeClient.dialed): the bridge frees a
// connection's sessions when it closes.
type kept struct {
	session uint64
	tokens  []int32
	marks   []int
	end     int
	conn    uint64
}

// at is the furthest position prompt can continue e from, and whether that is its end: its end or a mark within the
// prefix the two share, short of the prompt's end, since a run needs a token to run. 0: none.
func (e *kept) at(prompt []int32) (at int, end bool) {
	shared := 0
	for shared < min(len(prompt), len(e.tokens)) && prompt[shared] == e.tokens[shared] {
		shared++
	}
	limit := min(shared, len(prompt)-1)
	if e.end <= limit {
		at, end = e.end, e.end > 0
	}
	for _, m := range e.marks {
		if m <= limit && m > at {
			at, end = m, false
		}
	}
	return at, end
}

// take removes and returns the session that prompt continues furthest, with where it continues it and whether that is
// the session's end; nil when no session kept on the bridge connection conn can be continued. Sessions kept on an
// earlier connection went with it, and are dropped.
func (k *keeper) take(prompt []int32, conn uint64) (*kept, int, bool) {
	k.mu.Lock()
	defer k.mu.Unlock()
	k.list = slices.DeleteFunc(k.list, func(e *kept) bool { return e.conn != conn })
	best, at, end := -1, 0, false
	for i, e := range k.list {
		if a, isEnd := e.at(prompt); a > at {
			best, at, end = i, a, isEnd
		}
	}
	if best < 0 {
		return nil, 0, false
	}
	e := k.list[best]
	k.list = slices.Delete(k.list, best, best+1)
	return e, at, end
}

// put adds a session the bridge keeps, and returns those it no longer holds a place for, which the caller frees.
func (k *keeper) put(e *kept) (evicted []uint64) {
	k.mu.Lock()
	defer k.mu.Unlock()
	k.list = append(k.list, e)
	for len(k.list) > k.max {
		evicted = append(evicted, k.list[0].session)
		k.list = slices.Delete(k.list, 0, 1)
	}
	return evicted
}
