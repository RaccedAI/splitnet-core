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
// the session's position. With memory, a session instead folds every row it runs, one by one, into a running value,
// which is each row it hands on and the head's candidate: a session continued from the wrong state then answers
// otherwise than one fed the whole prompt, however the passes are cut, and so does a copy of the wrong state (Fork). It
// records the sizes of its passes, the requests that asked for nothing back (Quiet) and the sessions released, and
// waits for gate before each pass when there is one.
type fakeEngine struct {
	memory    bool
	gate      chan struct{}
	entered   atomic.Int32 // passes that began
	released  atomic.Int32
	marksOut  atomic.Int32 // marks released
	saves     atomic.Int32 // states kept for a window ahead (Save), and
	restores  atomic.Int32 // those put back
	spare     int64        // what a session's Reserve takes (SaveBytes)
	cacheStep int          // rows allocated at once, one by default
	noSave    bool         // Save fails
	mu        sync.Mutex
	batches   []int
	ids       [][]int32 // of each request it ran, the token ids it was told its rows have
	rows      []int     // of each request it ran, its T
	quiet     int
}

// drafter is a fakeEngine that drafts: its guesses of the tokens after a position are the tokens truth holds there,
// which a test knows from a run without guesses, or without a truth the tokens that an engine with memory will give,
// which its session's running value says; and others where wrong says so. It records how many sessions each of its
// drafts was for, and the most guesses one asked for.
type drafter struct {
	*fakeEngine
	truth  []int32
	wrong  func(pos int) bool
	asked  atomic.Int32
	drafts []int
	most   int // the most guesses a session asked for
}

func (d *drafter) Draft(batch []*Draft) {
	d.mu.Lock()
	d.drafts = append(d.drafts, len(batch))
	for _, r := range batch {
		d.most = max(d.most, r.N)
	}
	d.mu.Unlock()
	for _, r := range batch {
		if r.Err = d.Rollback(r.Session, r.Pos); r.Err != nil {
			continue
		}
		d.asked.Add(1)
		run, tok := r.Session.(*fakeSession).run, r.Token
		for p := r.Pos + 1; p <= r.Pos+r.N && (d.truth == nil || p < len(d.truth)); p++ {
			run = (run*7 + int(tok) + 1) % 89 // as Forward folds the row of the token before
			if tok = int32(run); d.truth != nil {
				tok = d.truth[p]
			}
			g := tok
			if d.wrong != nil && d.wrong(p) {
				g = (g + 1) % 89
			}
			r.IDs = append(r.IDs, g)
		}
	}
}

type fakeSession struct {
	e        *fakeEngine
	pos, run int
	runs     []int // after a pass that left its rows pending: its running value before the pass and after each row
	spare    struct {
		made           bool
		live, pos, run int // live: the passes it is still good for, as an engine's is for the two after Save
		runs           []int
	}
}

func (s *fakeSession) Pos() int     { return s.pos }
func (s *fakeSession) Bytes() int64 { return s.BytesAt(s.pos) }
func (s *fakeSession) CopyBytes(n int) int64 {
	step := max(s.e.cacheStep, 1)
	return int64((n + step - 1) / step * step)
}
func (s *fakeSession) BytesAt(n int) int64 {
	if s.spare.made {
		return s.CopyBytes(n) + s.e.spare
	}
	return s.CopyBytes(n)
}
func (s *fakeSession) Release() { s.e.released.Add(1) }

// Reserve, Save, Restore, Saved and SaveBytes make the engine a Saver: the session as it is, good for its next two
// passes, in room of spare bytes that the session holds from its Reserve on.
func (e *fakeEngine) Reserve(s Session) error {
	s.(*fakeSession).spare.made = true
	return nil
}

func (e *fakeEngine) Save(s Session) error {
	fs := s.(*fakeSession)
	if e.noSave {
		return errors.New("fake: no state can be kept")
	}
	fs.spare.made, fs.spare.live, fs.spare.pos, fs.spare.run, fs.spare.runs = true, 2, fs.pos, fs.run, slices.Clone(fs.runs)
	e.saves.Add(1)
	return nil
}

func (e *fakeEngine) Restore(s Session, pos int) error {
	fs := s.(*fakeSession)
	if fs.spare.live == 0 || fs.spare.pos != pos {
		return errors.New("fake: nothing is kept from that position")
	}
	fs.pos, fs.run, fs.runs, fs.spare.live = fs.spare.pos, fs.spare.run, fs.spare.runs, 0
	e.restores.Add(1)
	return nil
}

func (e *fakeEngine) SaveBytes(s Session) int64 {
	if s != nil && s.(*fakeSession).spare.made {
		return 0
	}
	return e.spare
}

func (e *fakeEngine) Saved(s Session) int {
	if fs := s.(*fakeSession); fs.spare.live > 0 {
		return fs.spare.pos
	}
	return 0
}

type fakeMark struct {
	s        *fakeSession
	pos, run int
	gone     bool
}

func (m *fakeMark) Pos() int     { return m.pos }
func (m *fakeMark) Bytes() int64 { return 16 }
func (m *fakeMark) Release() {
	if !m.gone {
		m.gone = true
		m.s.e.marksOut.Add(1)
	}
}

func (e *fakeEngine) NewSession() (Session, error) { return &fakeSession{e: e}, nil }
func (e *fakeEngine) NewBytes(n int) int64         { return (&fakeSession{e: e}).CopyBytes(n) }

func (e *fakeEngine) Fork(s Session, m Mark) (Session, error) {
	fs, fm := s.(*fakeSession), m.(*fakeMark)
	if fm.s != fs || fm.gone {
		return nil, errors.New("fake: a mark of another session, or released")
	}
	return &fakeSession{e: e, pos: fm.pos, run: fm.run}, nil
}

func (e *fakeEngine) Rewind(s Session, m Mark) error {
	fs, fm := s.(*fakeSession), m.(*fakeMark)
	if fm.s != fs || fm.pos > fs.pos {
		return errors.New("fake: a mark of another session, or past this one's position")
	}
	fs.pos, fs.run, fs.spare.live = fm.pos, fm.run, 0
	return nil
}

// Rollback takes a position among the rows the session's last pass left pending, or the one before them.
func (e *fakeEngine) Rollback(s Session, pos int) error {
	fs := s.(*fakeSession)
	switch back := fs.pos - pos; {
	case back == 0:
	case back < 0 || back >= len(fs.runs):
		return errors.New("fake: no such position among the rows pending")
	default:
		fs.runs = fs.runs[:len(fs.runs)-back]
		fs.pos, fs.run = pos, fs.runs[len(fs.runs)-1]
	}
	return nil
}

func (e *fakeEngine) Forward(batch []*Request) error {
	e.entered.Add(1)
	if e.gate != nil {
		<-e.gate
	}
	e.mu.Lock()
	e.batches = append(e.batches, len(batch))
	for _, r := range batch {
		e.ids = append(e.ids, slices.Clone(r.IDs)) // as they are now: the stage's own are written over later
		e.rows = append(e.rows, r.T)
		if r.Quiet {
			e.quiet++
		}
	}
	e.mu.Unlock()
	for _, r := range batch {
		if r.Quiet && (r.Head || r.Rows || r.Window) { // as the engine refuses it
			r.Err = errors.New("fake: a quiet request asks for something")
			continue
		}
		s := r.Session.(*fakeSession)
		start := s.pos
		s.pos += r.T
		s.spare.live = max(s.spare.live-1, 0)
		runs := []int{s.run}
		if r.MarkAt > 0 && !e.memory {
			r.Mark = &fakeMark{s: s, pos: start + r.MarkAt}
		}
		if e.memory {
			r.Hidden = make([]float32, r.T*fakeHidden)
			for i := range r.T {
				in := r.Tokens
				if in == nil {
					in = []int32{int32(r.X[i*fakeHidden])}
				} else {
					in = in[i:]
				}
				s.run = (s.run*7 + int(in[0]) + 1) % 89
				runs = append(runs, s.run)
				if i+1 == r.MarkAt {
					r.Mark = &fakeMark{s: s, pos: start + i + 1, run: s.run}
				}
				r.Hidden[i*fakeHidden], r.Hidden[i*fakeHidden+1] = float32(s.run), float32(s.run)
			}
			if s.runs = nil; r.Window {
				s.runs = runs
			}
			if r.Head {
				if r.Hidden, r.TopIDs, r.TopLogits = nil, nil, nil; !r.Rows {
					runs = runs[len(runs)-2:]
				}
				for _, v := range runs[1:] { // a candidate for each row asked for
					r.TopIDs, r.TopLogits = append(r.TopIDs, int32(v)), append(r.TopLogits, 1)
				}
			}
			continue
		}
		if s.runs = nil; r.Window {
			s.runs = make([]int, r.T+1)
		}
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
	return bridgedWith(t, Config{Engine: eng, Info: fakeInfo(l0, l1), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8})
}

// bridgedWith is bridged for a consumer of any configuration.
func bridgedWith(t *testing.T, cfg Config) (*wire.Conn, <-chan *wire.Msg) {
	t.Helper()
	_, wc, msgs := bridgedC(t, cfg)
	return wc, msgs
}

// bridgedC is bridgedWith, with the consumer itself.
func bridgedC(t *testing.T, cfg Config) (*Consumer, *wire.Conn, <-chan *wire.Msg) {
	t.Helper()
	c, err := New(cfg)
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
	return c, wc, msgs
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
// a frame from anyone else ignored, and one that comes ahead of its position held until the frames before it have
// run: more of those than a stage holds end the session. While the session lives and its successor is reached
// through the bridge, warm frames go along that edge; they stop with the session.
func TestStage(t *testing.T) {
	wc, msgs := bridged(t, &fakeEngine{}, 8, 16)
	wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 7, Index: 1, Pred: "p", Succ: "s", Pass: 4}})
	if m, _ := next(t, msgs, 5*time.Second); m == nil || m.Assigned == nil || m.Assigned.Err != "" || m.Assigned.Busy {
		t.Fatalf("the answer to the assignment: %+v", m)
	}
	var warm int
	out := func(pos int, rows ...float32) {
		t.Helper()
		var m *wire.Msg
		m, warm = next(t, msgs, 5*time.Second)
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
	out(2, 6)                // and nothing in between
	wc.Send(hidden(7, 5, 8)) // ahead of its position, as when it came over a link and the frame before it through the relay
	wc.Send(hidden(7, 5, 8)) // and its copy
	time.Sleep(3 * warmEvery)
	wc.Send(hidden(7, 3, 6, 7))
	out(3, 7, 8) // nothing came of the frame ahead until now
	if warm < 2 {
		t.Errorf("%d warm frames in %v of a session with a relayed edge", warm, 3*warmEvery)
	}
	out(5, 9) // in its turn, once
	for i := range wire.MaxAhead + 1 {
		wc.Send(hidden(7, 9+i, 5)) // positions 6..8 never come
	}
	if m, _ := next(t, msgs, 5*time.Second); m == nil || m.Fail == nil || m.Fail.Session != 7 {
		t.Fatalf("after more frames ahead than a stage holds: %+v", m)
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
	go c.work(quit, nil, nil)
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

// A decode pass waits for the steps of the sessions of the last pass that the consumer is the whole path of, since
// each steps again as soon as its token is sampled: a session that comes back first does not run a pass of its own.
// The steps run in the order of their sessions. Nothing waits for a session that is in the pass, and one that does not
// come back within the wait is not waited for again.
func TestBatchWait(t *testing.T) {
	const wait = 200 * time.Millisecond
	eng := &fakeEngine{}
	c, err := New(Config{Engine: eng, Info: fakeInfo(0, 24), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8, BatchWait: wait})
	if err != nil {
		t.Fatal(err)
	}
	step := func(session uint64) *job {
		return &job{pass: pass{session: session, pos: 2, T: 1, tokens: []int32{0}, head: true}}
	}
	w := &worker{c: c}
	take := func(what string, back []uint64, j *job, want []uint64, slow bool) *job {
		t.Helper()
		w.back = back
		start := time.Now()
		batch := w.take(j)
		var got []uint64
		var next *job
		if len(w.held) > 0 {
			next, w.held = w.held[0], nil
		}
		for _, b := range batch {
			got = append(got, b.pass.session)
		}
		if took := time.Since(start); !slices.Equal(got, want) || slow != (took >= wait) || slow && w.back != nil {
			t.Errorf("%s: a pass of sessions %v after %v, with %v still awaited; want %v", what, got, took, w.back, want)
		}
		return next
	}
	c.jobs <- step(3)
	c.jobs <- step(1)
	take("steps that are queued", nil, step(2), []uint64{1, 2, 3}, false)
	take("a session alone", []uint64{1}, step(1), []uint64{1}, false)
	take("a session that stays away", []uint64{1, 2}, step(1), []uint64{1}, true)
	go func() { c.jobs <- step(1) }()
	take("a session that comes back", []uint64{1, 2}, step(2), []uint64{1, 2}, false)
	free := &job{pass: pass{session: 2}, free: true}
	c.jobs <- free
	if next := take("a job that shares no pass", []uint64{1, 2}, step(1), []uint64{1}, false); next != free {
		t.Errorf("after it runs %+v, want the job that ended the wait", next)
	}

	// the worker fills back itself: the prompts of two sessions, then the step of one, which waits for the other's
	quit := make(chan struct{})
	go c.work(quit, nil, nil)
	defer close(quit)
	var wg sync.WaitGroup
	run := func(session uint64, pos, T int) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			p := pass{session: session, pos: pos, T: T, tokens: make([]int32, T), head: true}
			if r := c.do(context.Background(), &job{pass: p}); r.err != nil || r.req.Err != nil {
				t.Errorf("session %d at %d: %v, %v", session, pos, r.err, r.req)
			}
		}()
	}
	run(2, 0, 2)
	wg.Wait()
	run(1, 0, 2)
	wg.Wait()
	first := step(2)
	first.done = make(chan result, 1)
	c.jobs <- first
	waitFor(t, "the worker to take the step", func() bool { return len(c.jobs) == 0 })
	run(1, 2, 1)
	wg.Wait()
	if r := <-first.done; r.err != nil || r.req.Err != nil {
		t.Errorf("the step that waited: %v, %v", r.err, r.req)
	}
	eng.mu.Lock()
	defer eng.mu.Unlock()
	if want := []int{1, 1, 2}; !slices.Equal(eng.batches, want) {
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

// await returns the consumer's next message that is not a progress report or a warm frame.
func await(t *testing.T, msgs <-chan *wire.Msg) *wire.Msg {
	t.Helper()
	for {
		m, _ := next(t, msgs, 5*time.Second)
		switch {
		case m == nil:
			t.Fatal("no message from the consumer")
		case m.Progress == nil:
			return m
		}
	}
}

// ring plays the bridge of a consumer that is the whole model, so that every session is a ring of one stage.
type ring struct {
	t      *testing.T
	c      *Consumer
	wc     *wire.Conn
	msgs   <-chan *wire.Msg
	window int // what its assignments say the path keeps pending
}

func newRing(t *testing.T, cfg Config) *ring {
	cfg.Info, cfg.MaxSessions, cfg.MaxPos, cfg.MaxBatch = fakeInfo(0, 24), 8, 1<<16, 8
	c, wc, msgs := bridgedC(t, cfg)
	return &ring{t, c, wc, msgs, cfg.Window}
}

// assign makes the stage take a run of the session, and returns its answer.
func (r *ring) assign(session uint64, run uint16, at int, marks []int, maxNew int) *wire.Assigned {
	r.t.Helper()
	r.wc.Send(&wire.Msg{Assign: &wire.Assign{Session: session, First: true, Head: true, Pass: 4, At: at, Marks: marks, Run: run,
		Sampling: &wire.Sampling{MaxNew: maxNew}, Window: r.window}})
	m := await(r.t, r.msgs)
	if m.Assigned == nil || m.Assigned.Session != session {
		r.t.Fatalf("the answer to the assignment of session %d: %+v", session, m)
	}
	return m.Assigned
}

// feed sends tokens of a run of the session from position at, as its bridge feeds a prompt.
func (r *ring) feed(session uint64, run uint16, at int, tokens []int32) {
	f := wire.Frame{Kind: wire.KindTokens, Session: session, Run: run, Pos: at, T: len(tokens), Payload: wire.Tokens(tokens)}
	r.wc.Send(&wire.Msg{Relay: &wire.Relay{Session: session, Frame: f.Append(nil)}})
}

// generate runs a session from at to its maxNew tokens, and returns them with the records of the prompt's passes.
func (r *ring) generate(session uint64, run uint16, at int, marks []int, tokens []int32, maxNew int) ([]int32, []wire.HopRec) {
	r.t.Helper()
	if a := r.assign(session, run, at, marks, maxNew); a.Err != "" || a.Busy {
		r.t.Fatalf("session %d at %d: %+v", session, at, a)
	}
	r.feed(session, run, at, tokens)
	var ids []int32
	var hops []wire.HopRec
	for len(ids) < maxNew {
		m := await(r.t, r.msgs)
		if m.Token == nil || m.Token.Session != session {
			r.t.Fatalf("session %d, token %d: %+v", session, len(ids), m)
		}
		if ids = append(ids, m.Token.ID); len(ids) == 1 {
			hops = m.Token.Hops
		}
	}
	return ids, hops
}

// keep has the stage keep the session, and returns what it reports.
func (r *ring) keep(session uint64) *wire.Kept {
	r.t.Helper()
	r.wc.Send(&wire.Msg{Keep: &wire.Keep{Session: session}})
	m := await(r.t, r.msgs)
	if m.Kept == nil || m.Kept.Session != session {
		r.t.Fatalf("the answer to keeping session %d: %+v", session, m)
	}
	return m.Kept
}

// passes is what the hop records say of the passes that ran: their positions and sizes.
func passes(hops []wire.HopRec) [][2]int {
	var out [][2]int
	for _, h := range hops {
		out = append(out, [2]int{int(h.Pos), int(h.T)})
	}
	return out
}

// A kept session continues from its end, where every token but the last sampled one has run, or from a mark: it then
// answers as a session fed all it holds and the rest does, while only the rest runs. The first stage ends a pass at
// each mark, and a frame of an earlier run of the session goes nowhere.
func TestKeepAndContinue(t *testing.T) {
	r := newRing(t, Config{Engine: &fakeEngine{memory: true}, KeepSessions: 2})
	prompt := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
	got, hops := r.generate(1, 0, 0, []int{6}, prompt, 3)
	if want := [][2]int{{0, 4}, {4, 4}, {8, 2}}; !slices.Equal(passes(hops), want) {
		t.Fatalf("the prompt ran in passes %v, want %v (the mark at 6 is inside the second)", passes(hops), want)
	}
	if k := r.keep(1); k.Err != "" || k.Pos != 12 || !slices.Equal(k.Marks, []int{6}) {
		t.Fatalf("kept after the first run: %+v", k)
	}

	held, rest := append(slices.Clone(prompt), got[:2]...), []int32{7, 7, 2}
	cont, hops := r.generate(1, 1, 12, nil, rest, 3)
	fresh, _ := r.generate(2, 0, 0, nil, append(slices.Clone(held), rest...), 3)
	if !slices.Equal(cont, fresh) {
		t.Errorf("continued from the end: %v, a fresh session: %v", cont, fresh)
	}
	if want := [][2]int{{12, 3}}; !slices.Equal(passes(hops), want) {
		t.Errorf("the continue ran %v, want only the rest %v", passes(hops), want)
	}
	if k := r.keep(1); k.Err != "" || k.Pos != 17 || !slices.Equal(k.Marks, []int{6}) {
		t.Fatalf("kept after the continue: %+v", k)
	}

	other := []int32{8, 8, 8, 8, 8}
	if a := r.assign(1, 2, 6, nil, 3); a.Err != "" {
		t.Fatalf("a continue from the mark: %+v", a)
	}
	r.feed(1, 1, 6, []int32{50, 51}) // late, of the run before: had it run, the answer would differ
	r.feed(1, 2, 6, other)
	var cont2 []int32
	for len(cont2) < 3 {
		if m := await(t, r.msgs); m.Token != nil {
			cont2 = append(cont2, m.Token.ID)
		} else {
			t.Fatalf("continued from the mark: %+v", m)
		}
	}
	fresh2, _ := r.generate(3, 0, 0, nil, append(slices.Clone(prompt[:6]), other...), 3)
	if !slices.Equal(cont2, fresh2) {
		t.Errorf("continued from the mark: %v, a fresh session: %v", cont2, fresh2)
	}
}

// Keep while the pass that holds a mark inside it runs reports the pass's end position and that mark.
func TestKeepInnerMark(t *testing.T) {
	eng := &fakeEngine{memory: true, gate: make(chan struct{})}
	r := newRing(t, Config{Engine: eng, KeepSessions: 2})
	if a := r.assign(1, 0, 0, []int{2}, 3); a.Err != "" {
		t.Fatalf("the assignment: %+v", a)
	}
	r.feed(1, 0, 0, []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3})
	waitFor(t, "the first pass", func() bool { return eng.entered.Load() == 1 })
	r.wc.Send(&wire.Msg{Keep: &wire.Keep{Session: 1}})
	time.Sleep(20 * time.Millisecond)
	close(eng.gate)
	if m := await(t, r.msgs); m.Kept == nil || m.Kept.Err != "" || m.Kept.Pos != 4 || !slices.Equal(m.Kept.Marks, []int{2}) {
		t.Fatalf("kept during the first pass: %+v", m)
	}
}

// A pass holds at most one mark and ends at the first of two; marks past wire.MaxMarks release the oldest, and no
// mark is released while it is held.
func TestTwoMarksInPass(t *testing.T) {
	eng := &fakeEngine{memory: true}
	r := newRing(t, Config{Engine: eng, KeepSessions: 2})
	_, hops := r.generate(1, 0, 0, []int{2, 3}, []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}, 3)
	if want := [][2]int{{0, 2}, {2, 4}, {6, 4}}; !slices.Equal(passes(hops), want) {
		t.Fatalf("the prompt ran in passes %v, want %v", passes(hops), want)
	}
	if k := r.keep(1); k.Err != "" || k.Pos != 12 || !slices.Equal(k.Marks, []int{2, 3}) || eng.marksOut.Load() != 0 {
		t.Fatalf("kept: %+v, %d marks released", k, eng.marksOut.Load())
	}
	r.generate(1, 1, 12, []int{13}, []int32{5, 5}, 1)
	if k := r.keep(1); k.Err != "" || !slices.Equal(k.Marks, []int{3, 13}) || eng.marksOut.Load() != 1 {
		t.Fatalf("kept after a third mark: %+v, %d marks released, want 1", k, eng.marksOut.Load())
	}
	r.wc.Send(&wire.Msg{End: &wire.End{Session: 1}})
	waitFor(t, "the marks' release", func() bool { return eng.marksOut.Load() == 3 })
}

// Config.Pass sets the passes of a stage that is the whole path, and of no other; a first stage that is not the whole
// path ends a pass at a mark inside it unless its Assign says Inner.
func TestFirstStageCut(t *testing.T) {
	r := newRing(t, Config{Engine: &fakeEngine{}, Pass: 3})
	_, hops := r.generate(1, 0, 0, nil, []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}, 1)
	if want := [][2]int{{0, 3}, {3, 3}, {6, 3}, {9, 1}}; !slices.Equal(passes(hops), want) {
		t.Errorf("a whole path with Config.Pass 3 ran %v, want %v", passes(hops), want)
	}
	wc, msgs := bridgedWith(t, Config{Engine: &fakeEngine{}, Info: fakeInfo(0, 8), MaxSessions: 8, MaxPos: 1 << 16, MaxBatch: 8, Pass: 3})
	for i, c := range []struct {
		marks []int
		inner bool
		want  int
	}{{nil, false, 4}, {[]int{2}, false, 2}, {[]int{2}, true, 4}, {[]int{4}, false, 4}} {
		id := uint64(i + 1)
		wc.Send(&wire.Msg{Assign: &wire.Assign{Session: id, First: true, Succ: "s", Pass: 4, Marks: c.marks, Inner: c.inner}})
		if m, _ := next(t, msgs, 5*time.Second); m == nil || m.Assigned == nil || m.Assigned.Err != "" {
			t.Fatalf("case %d: the answer to the assignment: %+v", i, m)
		}
		f := wire.Frame{Kind: wire.KindTokens, Session: id, T: 6, Payload: wire.Tokens([]int32{1, 2, 3, 4, 5, 6})}
		wc.Send(&wire.Msg{Relay: &wire.Relay{Session: id, Frame: f.Append(nil)}})
		m, _ := next(t, msgs, 5*time.Second)
		if m == nil || m.Relay == nil {
			t.Fatalf("case %d: %+v", i, m)
		}
		if out, err := wire.ParseFrame(m.Relay.Frame); err != nil || out.T != c.want {
			t.Errorf("case %d (marks %v, inner %v): a first pass of %d rows, want %d (%v)", i, c.marks, c.inner, out.T, c.want, err)
		}
	}
}

// Ending the most recently used session must not let its replacement evict the older, still running session.
func TestEndHoldsSlotUntilRelease(t *testing.T) {
	eng := &fakeEngine{gate: make(chan struct{}, 1)}
	c, wc, msgs := bridgedC(t, Config{Engine: eng, Info: fakeInfo(0, 24), MaxSessions: 2, KeepSessions: 1, MaxPos: 1024})
	t.Cleanup(func() { close(eng.gate) })
	r := &ring{t, c, wc, msgs, 0}
	eng.gate <- struct{}{}
	r.generate(1, 0, 0, nil, []int32{1, 2}, 1)
	if a := r.assign(2, 0, 0, nil, 1); a.Err != "" || a.Busy {
		t.Fatal(a)
	}
	r.feed(2, 0, 0, []int32{3})
	waitFor(t, "the second session's pass", func() bool { return eng.entered.Load() == 2 })
	wc.Send(&wire.Msg{End: &wire.End{Session: 2}})
	wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 3, First: true, Head: true, Pass: 4, Sampling: &wire.Sampling{MaxNew: 1}}})
	if m, _ := next(t, msgs, 50*time.Millisecond); m != nil {
		t.Fatalf("replacement while the worker still holds the ended session: %+v", m)
	}
	eng.gate <- struct{}{}
	waitFor(t, "the slot to be released", func() bool { return eng.released.Load() == 1 })
	if a := assigned(t, msgs, 3); a.Err != "" || a.Busy {
		t.Fatalf("replacement after the slot was released: %+v", a)
	}
	eng.gate <- struct{}{}
	r.feed(3, 0, 0, []int32{4})
	if m := await(t, msgs); m.Token == nil || m.Token.Session != 3 {
		t.Fatalf("the replacement's token: %+v", m)
	}
	if k := r.keep(1); k.Err != "" || k.Pos != 2 {
		t.Fatalf("older session lost: %+v", k)
	}
}

// assigned waits for the answer to an assignment of session, skipping tokens of a session that ended meanwhile.
func assigned(t *testing.T, msgs <-chan *wire.Msg, session uint64) *wire.Assigned {
	t.Helper()
	for {
		m := await(t, msgs)
		if m.Assigned != nil && m.Assigned.Session == session {
			return m.Assigned
		}
	}
}

// With one slot, a replacement waits until the ended session's worker releases it, rather than being refused as busy.
func TestAssignWaitsForEndedSlot(t *testing.T) {
	eng := &fakeEngine{gate: make(chan struct{}, 1)}
	_, wc, msgs := bridgedC(t, Config{Engine: eng, Info: fakeInfo(0, 24), MaxSessions: 1, MaxPos: 1024})
	t.Cleanup(func() { close(eng.gate) })
	wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 1, First: true, Head: true, Pass: 4, Sampling: &wire.Sampling{MaxNew: 1}}})
	if m := await(t, msgs); m.Assigned == nil || m.Assigned.Err != "" || m.Assigned.Busy {
		t.Fatalf("the first assignment: %+v", m)
	}
	f := wire.Frame{Kind: wire.KindTokens, Session: 1, T: 1, Payload: wire.Tokens([]int32{1})}
	wc.Send(&wire.Msg{Relay: &wire.Relay{Session: 1, Frame: f.Append(nil)}})
	waitFor(t, "the first session's pass", func() bool { return eng.entered.Load() == 1 })
	wc.Send(&wire.Msg{End: &wire.End{Session: 1}})
	wc.Send(&wire.Msg{Assign: &wire.Assign{Session: 2, First: true, Head: true, Pass: 4, Sampling: &wire.Sampling{MaxNew: 1}}})
	if m, _ := next(t, msgs, 50*time.Millisecond); m != nil {
		t.Fatalf("replacement while the ended session still held the slot: %+v", m)
	}
	eng.gate <- struct{}{}
	if a := assigned(t, msgs, 2); a.Err != "" || a.Busy {
		t.Fatalf("replacement after the slot was released: %+v", a)
	}
}

// Keeping a session whose pass is with the engine reports the position the engine reaches, not the one the stage had
// when it stopped. Its end frees the kept state, which a continue then does not find; nor does one at a position it
// holds no mark at.
func TestKeepMidPass(t *testing.T) {
	eng := &fakeEngine{memory: true, gate: make(chan struct{})}
	r := newRing(t, Config{Engine: eng, KeepSessions: 2})
	if a := r.assign(1, 0, 0, []int{6}, 3); a.Err != "" {
		t.Fatalf("the assignment: %+v", a)
	}
	r.feed(1, 0, 0, []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3})
	waitFor(t, "the first pass", func() bool { return eng.entered.Load() == 1 })
	r.wc.Send(&wire.Msg{Keep: &wire.Keep{Session: 1}})
	time.Sleep(20 * time.Millisecond) // the stage stops while its pass waits
	close(eng.gate)
	m := await(t, r.msgs)
	if m.Kept == nil || m.Kept.Err != "" || m.Kept.Pos != 4 || len(m.Kept.Marks) != 0 {
		t.Fatalf("kept during the first pass: %+v", m)
	}
	if a := r.assign(1, 1, 3, nil, 3); a.Err == "" {
		t.Errorf("a continue at a position without a mark was taken")
	}
	waitFor(t, "the failed continue's release", func() bool { return eng.released.Load() == 1 })
	if a := r.assign(2, 0, 0, nil, 1); a.Err != "" {
		t.Fatalf("another session: %+v", a)
	}
	r.feed(2, 0, 0, []int32{1, 2})
	if m := await(t, r.msgs); m.Token == nil {
		t.Fatalf("another session's token: %+v", m)
	}
	if k := r.keep(2); k.Err != "" || k.Pos != 2 {
		t.Fatalf("kept after its run: %+v", k)
	}
	r.wc.Send(&wire.Msg{End: &wire.End{Session: 2}})
	waitFor(t, "the kept state's release", func() bool { return eng.released.Load() == 2 })
	if a := r.assign(2, 1, 2, nil, 1); a.Err == "" {
		t.Errorf("a continue of a session whose end freed its state was taken")
	}
}

// A consumer keeps at most KeepSessions sessions, and a live session that needs memory takes it from the kept ones,
// least recently used first: either way the bridge hears which state went. A consumer that keeps none refuses to.
func TestKeepEviction(t *testing.T) {
	r := newRing(t, Config{Engine: &fakeEngine{memory: true}, KeepSessions: 1, MaxKVBytes: 30})
	r.generate(1, 0, 0, nil, []int32{1, 2, 3}, 2)
	if k := r.keep(1); k.Err != "" || k.Pos != 4 {
		t.Fatalf("kept: %+v", k)
	}
	r.generate(2, 0, 0, nil, make([]int32, 10), 2)
	r.wc.Send(&wire.Msg{Keep: &wire.Keep{Session: 2}})
	if m := await(t, r.msgs); m.Fail == nil || m.Fail.Session != 1 || m.Fail.Err != errEvicted {
		t.Fatalf("the first kept session past the limit: %+v", m)
	}
	if m := await(t, r.msgs); m.Kept == nil || m.Kept.Err != "" || m.Kept.Pos != 11 {
		t.Fatalf("kept: %+v", m)
	}
	if a := r.assign(3, 0, 0, nil, 1); a.Err != "" {
		t.Fatalf("a session that needs the kept one's memory: %+v", a)
	}
	r.feed(3, 0, 0, make([]int32, 25)) // 25 of 30 bytes, with the kept 11
	if m := await(t, r.msgs); m.Fail == nil || m.Fail.Session != 2 || m.Fail.Err != errEvicted {
		t.Fatalf("the kept session in the way of a live one: %+v", m)
	}
	if m := await(t, r.msgs); m.Token == nil || m.Token.Session != 3 {
		t.Fatalf("the live session's token: %+v", m)
	}

	none := newRing(t, Config{Engine: &fakeEngine{memory: true}})
	none.generate(1, 0, 0, nil, []int32{1, 2}, 1)
	if k := none.keep(1); k.Err == "" {
		t.Errorf("a consumer that keeps no sessions kept one: %+v", k)
	}
	if a := none.assign(2, 1, 2, nil, 1); a.Err == "" {
		t.Errorf("a consumer that keeps no sessions took a continue: %+v", a)
	}
}
