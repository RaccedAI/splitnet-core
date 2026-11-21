package bridge

import (
	"context"
	"testing"
	"time"

	"splitmeshai/internal/wire"
)

func TestEvents(t *testing.T) {
	now := time.Date(2026, 10, 31, 12, 0, 0, 0, time.UTC)
	e := newEvents(func() time.Time { return now })
	ctx := context.Background()
	// nothing yet: an empty reply at the deadline, not Lost
	r := e.wait(ctx, wire.EventsArgs{After: 0, Wait: 20 * time.Millisecond})
	if len(r.Events) != 0 || r.Lost || r.Next != 0 {
		t.Fatalf("empty wait: %+v", r)
	}
	e.add(wire.Event{Kind: "a"})
	e.add(wire.Event{Kind: "b"})
	r = e.wait(ctx, wire.EventsArgs{After: 0, Wait: time.Second})
	if len(r.Events) != 2 || r.Events[0].Seq != 1 || r.Events[1].Kind != "b" || r.Next != 2 || r.Lost || !r.Events[0].Time.Equal(now) {
		t.Fatalf("after 0: %+v", r)
	}
	// a poll that waits is woken by the next add
	done := make(chan wire.EventsReply, 1)
	go func() { done <- e.wait(ctx, wire.EventsArgs{After: 2, Wait: 5 * time.Second}) }()
	time.Sleep(20 * time.Millisecond)
	e.add(wire.Event{Kind: "c"})
	select {
	case r = <-done:
		if len(r.Events) != 1 || r.Events[0].Kind != "c" || r.Next != 3 {
			t.Fatalf("woken poll: %+v", r)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("the poll was not woken")
	}
	// fewer than a ring of events: never Lost; a full ring and more: Lost, from the oldest
	if r = e.wait(ctx, wire.EventsArgs{After: 0, Wait: time.Millisecond}); r.Lost {
		t.Fatal("Lost with fewer events than the ring holds")
	}
	for i := 0; i < 1100; i++ {
		e.add(wire.Event{Kind: "x"})
	}
	r = e.wait(ctx, wire.EventsArgs{After: 2, Wait: time.Millisecond})
	if !r.Lost || len(r.Events) != maxEvents || r.Events[0].Seq != e.next-ringSize || r.Next != r.Events[len(r.Events)-1].Seq {
		t.Fatalf("lost poll: lost=%v n=%d first=%d next=%d", r.Lost, len(r.Events), r.Events[0].Seq, r.Next)
	}
	// a cancelled context returns at once
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	if r = e.wait(cctx, wire.EventsArgs{After: e.next - 1, Wait: time.Hour}); len(r.Events) != 0 {
		t.Fatalf("cancelled wait: %+v", r)
	}
}
