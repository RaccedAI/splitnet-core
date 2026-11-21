package consumer

import (
	"context"
	"errors"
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
func bridged(t *testing.T, eng Engine, l0, l1 int) (*wire.Conn, <-chan *wire.Msg) {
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
	return hiddenAs(wire.EncRaw, session, pos, rows...)
}

// hiddenAs is the frame of rows of hidden states, each one value twice, as the stage before sends it in an encoding.
func hiddenAs(enc uint8, session uint64, pos int, rows ...float32) *wire.Msg {
	x := make([]float32, 0, len(rows)*fakeHidden)
	for _, r := range rows {
		x = append(x, r, r)
	}
	f := wire.Frame{Kind: wire.KindHidden, Session: session, Pos: pos, T: len(rows)}
	f.Enc, f.Payload = wire.Hidden(enc, x, fakeHidden)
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

// A stage sends hidden states the way its assignment says and reads them the way each frame says: deflated rows are
// the same values, FP4 moves a value by under 1% each time here, where a row is one value twice. A frame that is not
// the rows it says ends the session.
func TestStageEncodings(t *testing.T) {
	rows := make([]float32, 64) // enough of them for deflating to pay
	for i := range rows {
		rows[i] = float32(i + 1)
	}
	for _, enc := range []uint8{wire.EncDeflate, wire.EncFP4} {
		wc, msgs := bridged(t, &fakeEngine{}, 8, 16)
		wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 7, Index: 1, Pred: "p", Succ: "s", Pass: 4, Enc: enc}})
		if m, _ := next(t, msgs, 5*time.Second); m == nil || m.Assigned == nil || m.Assigned.Err != "" {
			t.Fatalf("encoding %d: the answer to the assignment: %+v", enc, m)
		}
		pos := 0
		for _, in := range []uint8{wire.EncRaw, enc} {
			wc.Send(hiddenAs(in, 7, pos, rows...))
			m, _ := next(t, msgs, 5*time.Second)
			if m == nil || m.Relay == nil {
				t.Fatalf("encoding %d, after rows in encoding %d: %+v", enc, in, m)
			}
			f, err := wire.ParseFrame(m.Relay.Frame)
			got := wire.HiddenOf(f.Enc, f.Payload, f.T, fakeHidden)
			if err != nil || f.Enc != enc || f.Pos != pos || got == nil || int(f.Hops[0].Out) != len(f.Payload) || len(f.Payload) >= 4*len(got) {
				t.Fatalf("encoding %d, after rows in encoding %d: frame %+v, %v", enc, in, f, err)
			}
			for i, r := range rows {
				tol := float32(0)
				if enc == wire.EncFP4 {
					tol = 0.02 * r
				}
				if d := got[i*fakeHidden] - (r + 1); d < -tol || d > tol {
					t.Fatalf("encoding %d, after rows in encoding %d: row %d is %g, want %g", enc, in, i, got[i*fakeHidden], r+1)
				}
			}
			pos += len(rows)
		}
		m := hiddenAs(enc, 7, pos, rows...)
		f, _ := wire.ParseFrame(m.Relay.Frame)
		f.T++ // a row more than its bytes hold
		m.Relay.Frame = f.Append(nil)
		wc.Send(m)
		if m, _ := next(t, msgs, 5*time.Second); m == nil || m.Fail == nil || m.Fail.Session != 7 {
			t.Fatalf("encoding %d, after a frame that is not its rows: %+v", enc, m)
		}
	}
	wc, msgs := bridged(t, &fakeEngine{}, 8, 16)
	wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 7, Index: 1, Pred: "p", Succ: "s", Pass: 4, Enc: wire.EncFP4 + 1}})
	if m, _ := next(t, msgs, 5*time.Second); m == nil || m.Assigned == nil || m.Assigned.Err == "" {
		t.Fatalf("the answer to an assignment with an unknown encoding: %+v", m)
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

// routedEngine is a fakeEngine with routed experts, as far as its report goes: it keeps the steering it is given, and
// refuses a bias above 50.
type routedEngine struct {
	*fakeEngine
	steer wire.Steer // the worker's goroutine reads and writes it, and nothing else
}

func (e *routedEngine) MoE() wire.MoE {
	return wire.MoE{Experts: 4, Used: 2, Bias: e.steer.Bias, Offsets: e.steer.Offsets, Passes: int64(e.entered.Load())}
}

func (e *routedEngine) Steer(s wire.Steer) error {
	if s.Bias > 50 {
		return errors.New("too much")
	}
	e.steer = s
	return nil
}

// The bridge's calls about the routed experts run on the engine's goroutine, between two passes: a steering waits for
// the pass under way, then applies and is answered with the report after it. One the engine refuses is answered with
// why and changes nothing, and an engine without routed experts refuses both calls.
func TestRouters(t *testing.T) {
	eng := &routedEngine{fakeEngine: &fakeEngine{gate: make(chan struct{})}}
	wc, msgs := bridged(t, eng, 8, 16)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	report := func() *wire.MoE {
		t.Helper()
		r, err := wc.Call(ctx, &wire.Msg{MoE: &wire.MoECall{}})
		if err != nil || r.Stats == nil {
			t.Fatalf("the report: %+v, %v", r, err)
		}
		return r.Stats
	}
	if m := report(); m.Experts != 4 || m.Used != 2 || m.Bias != 0 || m.Passes != 0 {
		t.Fatalf("the first report: %+v", m)
	}
	wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 7, Index: 1, Pred: "p", Succ: "s", Pass: 4}})
	if m, _ := next(t, msgs, 5*time.Second); m == nil || m.Assigned == nil || m.Assigned.Err != "" {
		t.Fatalf("the answer to the assignment: %+v", m)
	}
	wc.Send(hidden(7, 0, 1))
	for eng.entered.Load() == 0 { // until the pass is at the gate
		time.Sleep(time.Millisecond)
	}
	answered := make(chan *wire.Msg, 1)
	go func() {
		r, _ := wc.Call(ctx, &wire.Msg{Steer: &wire.Steer{Bias: 2, Offsets: []wire.Offset{{Layer: 9, Expert: 1, Delta: -100}}}})
		answered <- r
	}()
	select {
	case r := <-answered:
		t.Fatalf("the steering was answered while a pass ran: %+v", r)
	case <-time.After(50 * time.Millisecond):
	}
	close(eng.gate)
	if r := <-answered; r == nil || r.Stats == nil || r.Stats.Bias != 2 || len(r.Stats.Offsets) != 1 || r.Stats.Offsets[0].Delta != -100 || r.Stats.Passes != 1 {
		t.Fatalf("the answer to the steering: %+v", r)
	}
	var re wire.RemoteError
	if _, err := wc.Call(ctx, &wire.Msg{Steer: &wire.Steer{Bias: 99}}); !errors.As(err, &re) || re != "too much" {
		t.Fatalf("a steering the engine refuses: %v", err)
	}
	if m := report(); m.Bias != 2 || len(m.Offsets) != 1 {
		t.Fatalf("the report after a refused steering: %+v", m)
	}
	plain, _ := bridged(t, &fakeEngine{}, 8, 16)
	for _, m := range []*wire.Msg{{MoE: &wire.MoECall{}}, {Steer: &wire.Steer{}}} {
		if _, err := plain.Call(ctx, m); !errors.As(err, &re) {
			t.Fatalf("an engine without routed experts: %v", err)
		}
	}
}
