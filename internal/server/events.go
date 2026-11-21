package server

import (
	"context"
	"fmt"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"

	"splitmeshai/internal/wire"
)

const (
	eventsWait     = 25 * time.Second // long-poll wait asked of the bridge
	eventsTimeout  = 35 * time.Second // bound of one poll, wait included
	eventsRetry    = 2 * time.Second
	pingEvery      = 15 * time.Second
	subBuffer      = 64  // poll replies a subscriber may lag behind before it is dropped
	maxSubscribers = 256 // event streams at once; admins are never refused
)

// Synthetic event kinds the server adds to the bridge's: hello opens every stream, resync says the bridge restarted
// or events were lost, so subscribers must refetch the composition.
const (
	kindHello  = "hello"
	kindResync = "resync"
)

// hub fans events out to the /v1/events subscribers.
type hub struct {
	mu   sync.Mutex
	subs map[*subscriber]struct{}
}

// subscriber is one /v1/events stream; ch carries ready-to-send "data:" events, one message per poll reply, and is
// closed when the subscriber is dropped.
type subscriber struct {
	ch    chan string
	admin bool
}

func newHub() *hub { return &hub{subs: map[*subscriber]struct{}{}} }

// subscribe adds a subscriber, or returns nil when maxSubscribers streams are open and admin is not set.
func (h *hub) subscribe(admin bool) *subscriber {
	h.mu.Lock()
	defer h.mu.Unlock()
	if !admin && len(h.subs) >= maxSubscribers {
		return nil
	}
	sub := &subscriber{ch: make(chan string, subBuffer), admin: admin}
	h.subs[sub] = struct{}{}
	return sub
}

func (h *hub) unsubscribe(sub *subscriber) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if _, ok := h.subs[sub]; ok {
		delete(h.subs, sub)
		close(sub.ch)
	}
}

// publish sends admin to the admin subscribers and public to the others; an empty message is not sent. A subscriber
// whose buffer is full is dropped: its stream ends and the client reconnects, then refetches on hello.
func (h *hub) publish(admin, public string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	for sub := range h.subs {
		msg := public
		if sub.admin {
			msg = admin
		}
		if msg == "" {
			continue
		}
		select {
		case sub.ch <- msg:
		default:
			delete(h.subs, sub)
			close(sub.ch)
		}
	}
}

// publishEvents publishes a poll reply's events as one message per audience: admins get them as they are, everyone
// else gets them without the request_* ones and with addresses redacted from the messages.
func (h *hub) publishEvents(evs []wire.Event) {
	var admin, public strings.Builder
	for _, ev := range evs {
		admin.WriteString(sseEvent(ev))
		if !strings.HasPrefix(ev.Kind, "request_") {
			ev.Msg = redact(ev.Msg)
			public.WriteString(sseEvent(ev))
		}
	}
	h.publish(admin.String(), public.String())
}

// resync tells every subscriber to refetch the composition.
func (h *hub) resync() {
	msg := sseEvent(map[string]string{"kind": kindResync})
	h.publish(msg, msg)
}

// pollEvents long-polls Bridge.Events until ctx ends and publishes what arrives. Event numbers count within one bridge
// process, so a reply is only used when it came over a connection whose bridge was checked: on every new connection
// the bridge's start time (Composition.Bridge.Joined) says whether it is still the process polled so far, which goes
// on from where it was, or a new one, polled from 0; subscribers are told to resync either way, since events may have
// passed meanwhile. A Lost reply publishes resync too, then goes on from its Next.
func (s *Server) pollEvents(ctx context.Context) {
	var (
		after   uint64
		started time.Time // when the polled bridge process started
		checked uint64    // the connection (s.bridge.dialed()) known to reach that process; 0: none
		lastErr string
	)
	for ctx.Err() == nil {
		err := func() error {
			if conn := s.bridge.dialed(); conn == 0 || conn != checked {
				c, err := s.composition(ctx)
				if err != nil || s.bridge.dialed() != conn {
					return err // nil: a newer connection answered, which is checked next time round
				}
				if j := c.Bridge.Joined; j.IsZero() || !j.Equal(started) {
					started, after = j, 0
				}
				checked = conn
				s.hub.resync()
			}
			var r wire.EventsReply
			pctx, cancel := context.WithTimeout(ctx, eventsTimeout)
			defer cancel()
			if err := s.bridge.call(pctx, wire.BridgeEvents, wire.EventsArgs{After: after, Wait: eventsWait}, &r); err != nil {
				checked = 0 // the connection may be gone: whatever answers next is checked first
				return err
			}
			if s.bridge.dialed() != checked {
				return nil // maybe answered over a new connection: dropped, and polled again once it is checked
			}
			if r.Lost {
				s.hub.resync()
			}
			s.hub.publishEvents(r.Events)
			after = r.Next
			return nil
		}()
		if err == nil {
			lastErr = ""
			continue
		}
		if ctx.Err() != nil {
			return
		}
		if msg := fmt.Sprintf("%q", err.Error()); msg != lastErr { // quoted: bridge errors carry consumers' text
			log.Printf("bridge events: %s", msg)
			lastErr = msg
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(eventsRetry):
		}
	}
}

// events serves GET /v1/events: an event stream that opens with hello, then carries the bridge's events (request_*
// ones and peers' addresses only with the admin token) and a ": ping" comment every 15 s. A wrong token is a 401.
func (s *Server) events(w http.ResponseWriter, r *http.Request) {
	admin, bad := s.admin(r)
	if bad {
		writeError(w, unauthorized())
		return
	}
	sub := s.hub.subscribe(admin)
	if sub == nil {
		writeError(w, &apiError{http.StatusServiceUnavailable, "too_many_streams", "too many event streams; retry later"})
		return
	}
	defer s.hub.unsubscribe(sub)
	sw := newSSE(w, nil, "")
	defer sw.close()
	sw.data(map[string]string{"kind": kindHello})
	ping := time.NewTicker(pingEvery)
	defer ping.Stop()
	for sw.err == nil {
		select {
		case <-r.Context().Done():
			return
		case msg, ok := <-sub.ch:
			if !ok {
				return // dropped for lagging
			}
			sw.write(msg)
		case <-ping.C:
			sw.write(": ping\n\n")
		}
	}
}
