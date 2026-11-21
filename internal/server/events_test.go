package server

import (
	"bufio"
	"context"
	"encoding/json"
	"net/http"
	"slices"
	"strings"
	"testing"
	"time"

	"splitmeshai/internal/wire"
)

// subscribe opens /v1/events with the token (if any), checks that it opens with hello and returns the events that
// follow.
func subscribe(t *testing.T, url, token string) <-chan wire.Event {
	t.Helper()
	req, _ := http.NewRequest(http.MethodGet, url+"/v1/events", nil)
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { resp.Body.Close() })
	if resp.StatusCode != http.StatusOK || resp.Header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("HTTP %d %s", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	evs := make(chan wire.Event, 100)
	go func() {
		defer close(evs)
		sc := bufio.NewScanner(resp.Body)
		for sc.Scan() {
			if d, ok := strings.CutPrefix(sc.Text(), "data: "); ok {
				var ev wire.Event
				json.Unmarshal([]byte(d), &ev)
				evs <- ev
			}
		}
	}()
	expect(t, evs, kindHello)
	return evs
}

// expect checks the kinds of the next events and returns the last one.
func expect(t *testing.T, evs <-chan wire.Event, want ...string) wire.Event {
	t.Helper()
	var ev wire.Event
	for _, w := range want {
		select {
		case ev = <-evs:
			if ev.Kind != w {
				t.Fatalf("event %q, want %q", ev.Kind, w)
			}
		case <-time.After(10 * time.Second):
			t.Fatalf("no %q event", w)
		}
	}
	return ev
}

// poll runs the server's events loop for the rest of the test.
func poll(t *testing.T, s *Server) {
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		s.pollEvents(ctx)
		close(done)
	}()
	t.Cleanup(func() {
		cancel()
		<-done
	})
}

// afters waits until the fake has seen n polls and returns their After values.
func afters(t *testing.T, fb *fakeBridge, n int) []uint64 {
	t.Helper()
	for deadline := time.Now().Add(10 * time.Second); time.Now().Before(deadline); time.Sleep(time.Millisecond) {
		fb.mu.Lock()
		got := slices.Clone(fb.afters)
		fb.mu.Unlock()
		if len(got) >= n {
			return got
		}
	}
	t.Fatalf("fewer than %d polls", n)
	return nil
}

// started sets the bridge process start time the fake's composition reports.
func (f *fakeBridge) started(at time.Time) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.comp.Bridge.Joined = at
}

func TestEventsFanOut(t *testing.T) {
	fb := newFake(t)
	fb.started(time.Unix(1, 0))
	s, ts := newTest(t, fb, nil)
	admin, anon := subscribe(t, ts.URL, testToken), subscribe(t, ts.URL, "")
	poll(t, s)
	fb.events <- wire.EventsReply{Events: []wire.Event{{Seq: 1, Kind: wire.EvConsumerJoined}, {Seq: 2, Kind: wire.EvRequestPending}}, Next: 2}
	fb.events <- wire.EventsReply{Events: []wire.Event{{Seq: 9, Kind: wire.EvSplitComplete}}, Next: 9, Lost: true}
	// resync first: the bridge was reached
	expect(t, admin, kindResync, wire.EvConsumerJoined, wire.EvRequestPending, kindResync, wire.EvSplitComplete)
	expect(t, anon, kindResync, wire.EvConsumerJoined, kindResync, wire.EvSplitComplete) // request_* is admin-only
	if got := afters(t, fb, 3); !slices.Equal(got[:3], []uint64{0, 2, 9}) {
		t.Errorf("polled after %v, want 0 2 9", got)
	}
	if code, _ := do(t, http.MethodGet, ts.URL+"/v1/events", nil, "wrong"); code != http.StatusUnauthorized {
		t.Errorf("wrong token: HTTP %d", code)
	}
}

// After the connection to the bridge breaks, the start time of the bridge reached next tells a new process, which
// numbers its events from 1 and is polled from 0, from the same one, which goes on where it was without replaying its
// events. Subscribers are told to resync either way.
func TestEventsReconnect(t *testing.T) {
	for _, c := range []struct {
		name    string
		restart bool
		after   uint64 // of the first poll after the reconnect
	}{{"new process", true, 0}, {"same process", false, 7}} {
		t.Run(c.name, func(t *testing.T) {
			fb := newFake(t)
			fb.started(time.Unix(1, 0))
			s, ts := newTest(t, fb, nil)
			sub := subscribe(t, ts.URL, "")
			poll(t, s)
			fb.events <- wire.EventsReply{Events: []wire.Event{{Seq: 7, Kind: wire.EvConsumerJoined}}, Next: 7}
			expect(t, sub, kindResync, wire.EvConsumerJoined)
			afters(t, fb, 2) // the next poll is waiting on the bridge
			if c.restart {
				fb.started(time.Unix(2, 0))
			}
			fb.hangup()
			fb.events <- wire.EventsReply{Events: []wire.Event{{Seq: c.after + 1, Kind: wire.EvSplitComplete}}, Next: c.after + 1}
			if ev := expect(t, sub, kindResync, wire.EvSplitComplete); ev.Seq != c.after+1 {
				t.Errorf("event %d after the reconnect", ev.Seq)
			}
			got := afters(t, fb, 3)
			fb.mu.Lock()
			dials := fb.dials
			fb.mu.Unlock()
			if !slices.Equal(got[:3], []uint64{0, 7, c.after}) || dials != 2 {
				t.Errorf("polled after %v over %d connections, want 0 7 %d over 2", got, dials, c.after)
			}
		})
	}
}

// A poll reply of 256 events reaches a subscriber that reads (one message per reply, not per event); peers'
// addresses in event messages reach admins only.
func TestEventsBurstRedacted(t *testing.T) {
	fb := newFake(t)
	fb.started(time.Unix(1, 0))
	s, ts := newTest(t, fb, nil)
	admin, anon := subscribe(t, ts.URL, testToken), subscribe(t, ts.URL, "")
	poll(t, s)
	expect(t, admin, kindResync)
	expect(t, anon, kindResync)
	const msg = "forward failed: read tcp 10.0.0.1:7100->10.0.0.3:51544: connection reset by [fe80::1%en0]:7100"
	evs := make([]wire.Event, 256)
	for i := range evs {
		evs[i] = wire.Event{Seq: uint64(i + 1), Kind: wire.EvConsumerLeft, Layers: wire.Range{Layer1: 8}, Msg: msg}
	}
	fb.events <- wire.EventsReply{Events: evs, Next: 256}
	for i := range evs {
		if ev := expect(t, anon, wire.EvConsumerLeft); ev.Seq != uint64(i+1) || ev.Msg != "forward failed: read tcp <addr>-><addr>: connection reset by <addr>" {
			t.Fatalf("event %d: seq %d, msg %q", i, ev.Seq, ev.Msg)
		}
		if ev := expect(t, admin, wire.EvConsumerLeft); ev.Msg != msg {
			t.Fatalf("admin event %d: msg %q", i, ev.Msg)
		}
	}
}

func TestHub(t *testing.T) {
	h := newHub()
	stuck, live := h.subscribe(true), h.subscribe(false)
	for range subBuffer + 1 {
		h.publish("a", "p")
		if msg := <-live.ch; msg != "p" {
			t.Fatalf("a public subscriber got %q", msg)
		}
	}
	if n := len(stuck.ch); n != subBuffer {
		t.Fatalf("stuck subscriber holds %d messages", n)
	}
	for range stuck.ch { // drains, then ends: the channel was closed when the buffer overflowed
	}
	h.publish("a", "")
	h.publish("", "p")
	if msg, ok := <-live.ch; !ok || msg != "p" {
		t.Errorf("the live subscriber got %q, %v", msg, ok)
	}
	h.unsubscribe(stuck) // after a drop: a no-op
	h.unsubscribe(live)
	if _, ok := <-live.ch; ok {
		t.Error("unsubscribe did not close the channel")
	}
	// a poll reply is one message: a subscriber that has not read yet takes a full one without being dropped
	evs := make([]wire.Event, 256)
	for i := range evs {
		evs[i] = wire.Event{Seq: uint64(i + 1), Kind: wire.EvSessionStarted}
	}
	sub := h.subscribe(false)
	h.publishEvents(evs)
	if msg, ok := <-sub.ch; !ok || strings.Count(msg, "data: ") != len(evs) {
		t.Errorf("first message holds %d events (open %v), want %d", strings.Count(msg, "data: "), ok, len(evs))
	}
	h.unsubscribe(sub)
	for i := range maxSubscribers {
		if h.subscribe(false) == nil {
			t.Fatalf("subscriber %d refused", i)
		}
	}
	if h.subscribe(false) != nil || h.subscribe(true) == nil {
		t.Error("past the limit: want anonymous streams refused, admin ones taken")
	}
}
