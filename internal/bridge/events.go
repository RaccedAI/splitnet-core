package bridge

import (
	"context"
	"sync"
	"time"

	"splitmeshai/internal/wire"
)

const (
	ringSize    = 1024
	maxEvents   = 256 // per Events reply
	maxWait     = 30 * time.Second
	minEventSeq = 1
)

// events is the bridge's ring of recent events: everything the UI shows as activity. Seq starts at 1 and never
// repeats within one bridge process; a server that reconnects polls from 0 again.
type events struct {
	mu   sync.Mutex
	ring [ringSize]wire.Event
	next uint64 // Seq of the next event
	wake chan struct{}
	now  func() time.Time
}

func newEvents(now func() time.Time) *events {
	return &events{next: minEventSeq, wake: make(chan struct{}), now: now}
}

// add stamps and stores ev and wakes every waiting poll.
func (e *events) add(ev wire.Event) {
	e.mu.Lock()
	ev.Seq, ev.Time = e.next, e.now()
	e.ring[ev.Seq%ringSize] = ev
	e.next++
	close(e.wake)
	e.wake = make(chan struct{})
	e.mu.Unlock()
}

// wait answers a long poll: events after args.After, at once when there are any, else after one arrives or
// args.Wait (clamped to maxWait) passes. Lost is set when the ring no longer holds everything after After; the reply
// then starts from the oldest event still held.
func (e *events) wait(ctx context.Context, args wire.EventsArgs) wire.EventsReply {
	wait := args.Wait
	if wait <= 0 || wait > maxWait {
		wait = maxWait
	}
	timer := time.NewTimer(wait)
	defer timer.Stop()
	for {
		e.mu.Lock()
		oldest := uint64(minEventSeq)
		if e.next > ringSize+minEventSeq {
			oldest = e.next - ringSize
		}
		after, lost := args.After, false
		if after+1 < oldest || after >= e.next { // older than the ring, or from another bridge process
			after, lost = oldest-1, true
		}
		if after+1 < e.next {
			r := wire.EventsReply{Lost: lost, Next: after}
			for seq := after + 1; seq < e.next && len(r.Events) < maxEvents; seq++ {
				r.Events = append(r.Events, e.ring[seq%ringSize])
				r.Next = seq
			}
			e.mu.Unlock()
			return r
		}
		wake := e.wake
		e.mu.Unlock()
		select {
		case <-wake:
		case <-timer.C:
			return wire.EventsReply{Next: after, Lost: lost}
		case <-ctx.Done():
			return wire.EventsReply{Next: after, Lost: lost}
		}
	}
}
