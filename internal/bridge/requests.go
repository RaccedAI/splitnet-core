package bridge

import (
	"fmt"
	"log"
	"sort"
	"strings"
	"sync"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

// maxRequestsPerAddr caps the pending requests from one address, so one host cannot fill the table.
const maxRequestsPerAddr = 4

// pending is one connection request: a peer whose key the bridge does not admit yet.
type pending struct {
	req     wire.ConnRequest
	expires time.Time
}

// requests holds the pending connection requests (by key fingerprint) and the keys denied for a while. Peers retry
// every 2 s, so a request stays alive while its peer keeps trying and expires ttl after the last try.
type requests struct {
	mu       sync.Mutex
	m        map[string]*pending
	denied   map[string]time.Time
	max      int
	ttl      time.Duration
	denyFor  time.Duration
	now      func() time.Time
	ev       *events
	lastFull time.Time
}

func newRequests(max int, ttl, denyFor time.Duration, now func() time.Time, ev *events) *requests {
	return &requests{m: map[string]*pending{}, denied: map[string]time.Time{}, max: max, ttl: ttl, denyFor: denyFor, now: now, ev: ev}
}

// touch records a retry of peer p: a pending request stays Pending with its expiry pushed back; a new one is
// recorded (and announced) when there is room, else refused. A denied key is refused until its denial expires.
func (r *requests) touch(p auth.Peer) auth.Verdict {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := r.now()
	r.pruneLocked(now)
	if until, ok := r.denied[p.Key]; ok && now.Before(until) {
		return auth.Refused
	}
	id := p.Fingerprint()
	if q, ok := r.m[id]; ok {
		if q.req.Role != string(p.Role) || q.req.Host != p.Host {
			return auth.Refused // the request keeps the role and host it was shown with; Approve writes that role
		}
		q.req.Last, q.expires, q.req.Addr = now, now.Add(r.ttl), p.Addr
		return auth.Pending
	}
	fromAddr := 0
	for _, q := range r.m {
		if hostOf(q.req.Addr) == hostOf(p.Addr) {
			fromAddr++
		}
	}
	if len(r.m) >= r.max || fromAddr >= maxRequestsPerAddr {
		if now.Sub(r.lastFull) > 10*time.Second {
			log.Printf("connection requests: table full (%d, %d from %s), refusing %s@%s from %s", len(r.m), fromAddr, hostOf(p.Addr), p.Role, p.Host, p.Addr)
			r.lastFull = now
		}
		return auth.Refused
	}
	r.m[id] = &pending{req: wire.ConnRequest{ID: id, Key: p.Key, Host: p.Host, Addr: p.Addr, Role: string(p.Role), First: now, Last: now}, expires: now.Add(r.ttl)}
	r.ev.add(wire.Event{Kind: wire.EvRequestPending, Key: p.Key, Host: p.Host, Role: string(p.Role), Msg: id})
	return auth.Pending
}

// prune expires requests and denials that ran out.
func (r *requests) prune() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.pruneLocked(r.now())
}

func (r *requests) pruneLocked(now time.Time) {
	for id, q := range r.m {
		if !now.Before(q.expires) {
			delete(r.m, id)
			r.ev.add(wire.Event{Kind: wire.EvRequestExpired, Key: q.req.Key, Host: q.req.Host, Role: q.req.Role, Msg: id})
		}
	}
	for k, until := range r.denied {
		if !now.Before(until) {
			delete(r.denied, k)
		}
	}
}

// list is the pending requests, oldest first, with how long each still lives.
func (r *requests) list() []wire.ConnRequest {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := r.now()
	r.pruneLocked(now)
	out := make([]wire.ConnRequest, 0, len(r.m))
	for _, q := range r.m {
		req := q.req
		req.ExpiresIn = q.expires.Sub(now)
		out = append(out, req)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].First.Before(out[j].First) })
	return out
}

// approve admits the pending request id for the role it asked for, writing the key to keys with the sanitized
// comment (the request's host when empty), and forgets the request and any denial of the key.
func (r *requests) approve(id, comment string, keys *auth.Authorized) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	q, ok := r.m[id]
	if !ok {
		return fmt.Errorf("no pending request %q", id)
	}
	if strings.TrimSpace(comment) == "" {
		comment = q.req.Host
	}
	if err := keys.Add(q.req.Key, auth.Role(q.req.Role), comment); err != nil { // Add sanitizes the comment
		return err
	}
	delete(r.m, id)
	delete(r.denied, q.req.Key)
	r.ev.add(wire.Event{Kind: wire.EvRequestApproved, Key: q.req.Key, Host: q.req.Host, Role: q.req.Role, Msg: id})
	return nil
}

// deny forgets the pending request id and refuses its key for a while, so its retries stop showing up.
func (r *requests) deny(id string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	q, ok := r.m[id]
	if !ok {
		return fmt.Errorf("no pending request %q", id)
	}
	delete(r.m, id)
	r.denied[q.req.Key] = r.now().Add(r.denyFor)
	r.ev.add(wire.Event{Kind: wire.EvRequestDenied, Key: q.req.Key, Host: q.req.Host, Role: q.req.Role, Msg: id})
	return nil
}
