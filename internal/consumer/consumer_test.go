package consumer

import (
	"context"
	"net"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"splitmeshai/internal/wire"
)

const fakeHidden = 2

// fakeEngine is an Engine without a device: a row's value is its input's plus one, and the head's one candidate is
// the session's position. It records the sizes of its passes, and waits for gate before each when there is one.
type fakeEngine struct {
	gate    chan struct{}
	entered atomic.Int32 // passes that began
	mu      sync.Mutex
	batches []int
}

type fakeSession struct{ pos int }

func (s *fakeSession) Pos() int            { return s.pos }
func (s *fakeSession) Bytes() int64        { return int64(s.pos) }
func (s *fakeSession) BytesAt(n int) int64 { return int64(n) }
func (s *fakeSession) Release()            {}

func (e *fakeEngine) NewSession() (Session, error) { return &fakeSession{}, nil }
func (e *fakeEngine) KVBytesPerPos() int64         { return 1 }

func (e *fakeEngine) Forward(batch []*Request) error {
	e.entered.Add(1)
	if e.gate != nil {
		<-e.gate
	}
	e.mu.Lock()
	e.batches = append(e.batches, len(batch))
	e.mu.Unlock()
	for _, r := range batch {
		s := r.Session.(*fakeSession)
		s.pos += r.T
		if r.Head {
			r.TopIDs, r.TopLogits = []int32{int32(s.pos)}, []float32{1}
			continue
		}
		r.Hidden = make([]float32, r.T*fakeHidden)
		for i := range r.Hidden {
			if r.Tokens != nil {
				r.Hidden[i] = float32(r.Tokens[i/fakeHidden]) + 1
			} else {
				r.Hidden[i] = r.X[i] + 1
			}
		}
	}
	return nil
}

func fakeInfo(l0, l1 int) wire.Info {
	return wire.Info{Model: "fake", Layers: wire.Range{Layer0: l0, Layer1: l1}, NLayers: 24, Hidden: fakeHidden, Vocab: 100,
		HasEmbed: l0 == 0, HasHead: l1 == 24}
}

// bridged starts a consumer for layers [l0,l1) and plays its bridge: it returns the bridge's end of the connection
// and what the consumer sends over it, after its hello.
func bridged(t *testing.T, eng *fakeEngine, l0, l1 int) (*wire.Conn, <-chan *wire.Msg) {
	t.Helper()
	c, err := New(Config{Engine: eng, Info: fakeInfo(l0, l1), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8})
	if err != nil {
		t.Fatal(err)
	}
	near, far := net.Pipe()
	ctx, cancel := context.WithCancel(context.Background())
	served := make(chan struct{})
	go func() { c.ServeConn(ctx, near); close(served) }()
	wc := wire.NewConn(far)
	msgs := make(chan *wire.Msg, 1024)
	go wc.Serve(func(m *wire.Msg) {
		if m.Hello != nil {
			wc.Reply(m, &wire.Msg{Welcome: &wire.Welcome{Node: "me"}}, nil)
			return
		}
		msgs <- m
	})
	t.Cleanup(func() { cancel(); wc.Close(nil); <-served })
	return wc, msgs
}

// next returns the consumer's next message that is no warm frame, and how many warm frames came before it.
func next(t *testing.T, msgs <-chan *wire.Msg, wait time.Duration) (m *wire.Msg, warm int) {
	t.Helper()
	timeout := time.After(wait)
	for {
		select {
		case m := <-msgs:
			if m.Relay == nil || !wire.IsWarm(m.Relay.Frame) {
				return m, warm
			}
			if m.To != "s" {
				t.Fatalf("a warm frame for %q", m.To)
			}
			warm++
		case <-timeout:
			return nil, warm
		}
	}
}

func hidden(session uint64, pos int, rows ...float32) *wire.Msg {
	x := make([]float32, 0, len(rows)*fakeHidden)
	for _, r := range rows {
		x = append(x, r, r)
	}
	f := wire.Frame{Kind: wire.KindHidden, Session: session, Pos: pos, T: len(rows), Payload: wire.Floats(x)}
	return &wire.Msg{From: "p", Relay: &wire.Relay{Session: session, Frame: f.Append(nil)}}
}

// A stage runs its predecessor's frames in order and hands each result on; a copy of a frame it has had is dropped,
// a frame from anyone else ignored, and a gap ends the session. While the session lives and its successor is reached
// through the bridge, warm frames go along that edge; they stop with the session.
func TestStage(t *testing.T) {
	wc, msgs := bridged(t, &fakeEngine{}, 8, 16)
	wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 7, Index: 1, Pred: "p", Succ: "s", Pass: 4}})
	if m, _ := next(t, msgs, 5*time.Second); m == nil || m.Assigned == nil || m.Assigned.Err != "" || m.Assigned.Busy {
		t.Fatalf("the answer to the assignment: %+v", m)
	}
	out := func(pos int, rows ...float32) {
		t.Helper()
		m, _ := next(t, msgs, 5*time.Second)
		if m == nil || m.Relay == nil || m.To != "s" {
			t.Fatalf("at position %d: %+v", pos, m)
		}
		f, err := wire.ParseFrame(m.Relay.Frame)
		if err != nil || f.Kind != wire.KindHidden || f.Pos != pos || f.T != len(rows) || len(f.Hops) != 1 || f.Hops[0].Stage != 1 ||
			int(f.Hops[0].T) != len(rows) || int(f.Hops[0].Out) != 4*fakeHidden*len(rows) || f.Hops[0].Direct {
			t.Fatalf("at position %d: frame %+v, %v", pos, f, err)
		}
		got := wire.FloatsOf(f.Payload)
		for i, r := range rows {
			if got[i*fakeHidden] != r {
				t.Fatalf("at position %d: rows %v, want %v", pos, got, rows)
			}
		}
	}
	wc.Send(hidden(7, 0, 1, 2))
	out(0, 2, 3)
	wc.Send(hidden(7, 0, 1, 2)) // the same frame again, as when it came both ways
	stranger := hidden(7, 2, 9)
	stranger.From = "x"
	wc.Send(stranger)
	wc.Send(hidden(8, 0, 5)) // a session it is no stage of
	wc.Send(hidden(7, 2, 5))
	out(2, 6) // and nothing in between
	time.Sleep(3 * warmEvery)
	wc.Send(hidden(7, 9, 5)) // positions 3..8 never came
	m, warm := next(t, msgs, 5*time.Second)
	if m == nil || m.Fail == nil || m.Fail.Session != 7 {
		t.Fatalf("after a gap: %+v", m)
	}
	if warm < 2 {
		t.Errorf("%d warm frames in %v of a session with a relayed edge", warm, 3*warmEvery)
	}
	if m, warm := next(t, msgs, 3*warmEvery); m != nil || warm > 1 {
		t.Errorf("after the session failed: %+v, %d warm frames", m, warm)
	}
}

// Single-token steps of different sessions that wait for the engine share its next pass; a prompt's pass does not.
func TestCoalescing(t *testing.T) {
	eng := &fakeEngine{gate: make(chan struct{})}
	c, err := New(Config{Engine: eng, Info: fakeInfo(0, 8), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 3})
	if err != nil {
		t.Fatal(err)
	}
	quit := make(chan struct{})
	go c.work(quit, nil)
	defer close(quit)
	var wg sync.WaitGroup
	run := func(session uint64, pos, T int) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if r := c.do(context.Background(), &job{pass: pass{session: session, pos: pos, T: T, tokens: make([]int32, T)}}); r.err != nil || r.req.Err != nil {
				t.Errorf("session %d at %d: %v, %v", session, pos, r.err, r.req)
			}
		}()
	}
	for s := uint64(1); s <= 5; s++ { // five prompts: a pass each
		run(s, 0, 2)
	}
	for range 5 {
		eng.gate <- struct{}{}
	}
	wg.Wait()
	run(1, 2, 1) // the engine is busy with this one while the others queue up
	waitFor(t, "the first step", func() bool { return eng.entered.Load() == 6 })
	for s := uint64(2); s <= 5; s++ {
		run(s, 2, 1)
	}
	waitFor(t, "the queue", func() bool { return len(c.jobs) == 4 })
	for range 3 {
		eng.gate <- struct{}{}
	}
	wg.Wait()
	eng.mu.Lock()
	defer eng.mu.Unlock()
	if want := []int{1, 1, 1, 1, 1, 1, 3, 1}; !slices.Equal(eng.batches, want) {
		t.Errorf("the engine's passes held %v sessions, want %v", eng.batches, want)
	}
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for start := time.Now(); !cond(); time.Sleep(time.Millisecond) {
		if time.Since(start) > 5*time.Second {
			t.Fatalf("timed out waiting for %s", what)
		}
	}
}
