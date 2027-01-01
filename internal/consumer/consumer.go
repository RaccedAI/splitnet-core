// Package consumer hosts one chunk of a model for a bridge. A consumer dials its bridge and says what it hosts; the
// bridge then makes it a stage of sessions (stage.go): it takes each session's frames from the stage before it, runs
// them through the chunk and hands the result to the stage after it, over a direct link to that consumer or through
// the bridges (edge.go). One worker goroutine, on a thread of its own, owns the engine and the sessions' state: it runs
// the queued passes in order and lets the steps of different sessions share an engine pass. A consumer without an engine
// is a seeder: it serves its chunk's files to pull clients and takes no session.
package consumer

import (
	"context"
	"crypto/ed25519"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/mesh"
	"splitmeshai/internal/wire"
)

// Config is what a Consumer serves, and its limits.
type Config struct {
	Engine Engine    // runs the chunk; nil only seeds Files and refuses every session
	Info   wire.Info // what it tells the bridge; New fills in MaxSessions, ServesFiles, Seed and Encs
	Files  *Files    // what pull clients may fetch through the bridge; nil serves nothing

	MaxSessions  int           // live sessions it is a stage of at once; one more is refused, or waits if a slot is still held by an ended session (at least 1)
	KeepSessions int           // sessions whose state it keeps after their run for a continue (Keep); 0: none
	SessionIdle  time.Duration // a session unused for longer is released when the next pass comes in (0: never)
	MaxPos       int           // most positions a session may reach
	MaxKVBytes   int64         // device memory all sessions together may hold (0: no limit)
	Pass         int           // for measurements: a stage that is the whole path cuts passes of this many tokens whatever Assign.Pass says (0: as assigned)
	MaxBatch     int           // most steps of different sessions in one engine pass, single tokens and with Mix windows, and most sessions' guesses in one draft (at least 1)
	BatchWait    time.Duration // how long such a pass waits for the steps of sessions that are about to step again, with a part of a prompt in it eight times as long (0: it takes what is queued)
	Window       int           // rows a pass may leave pending, as the engine takes them (Request.Window); 0: none, and no session here is drafted for
	Draft        int           // tokens a head guesses after each one it samples, when its engine drafts (Drafter) and the path keeps as many rows pending; 0: none
	DraftBeside  int           // of those, the most while another session of this consumer is mid-answer, whose steps run as many rows in the passes they share
	Lookup       int           // tokens a head guesses from the session's own tokens, where its last ones stood before (lookup), before it asks its engine; 0: none. While another session is mid-answer, no more than the engine's guesses then
	LookupMin    int           // how many tokens must have stood before for that where the engine makes no guesses (0: lookupMin)
	LookupSure   int           // and how many where it does, whose guesses lookup's then replace (0: lookupSure)
	DraftAhead   int           // windows a head sends behind one whose rows it has not had back, of the guesses it looks up after a run of LookupSure tokens; 0: none, 1 at most. A stage before a head saves its state for such a window (Saver), and the consumer says wire.EncSpec
	Mix          bool          // the engine takes windows of several sessions, and one other request of several rows, in a pass with single-row steps of other sessions (Engine.Forward)

	// MaxFlying is how many bytes of frames the first stages of this consumer may have under way together when one of
	// them runs a pass of its prompt ahead of the head's answer to the ones before (Assign.Ahead); a session's first
	// pass under way is not asked. 0 is maxFlying, by what a relay's connection queues.
	// ponytail: counted for the stages of one consumer. Several consumers that are first stages before one consumer
	// can fill its bridge's queue all the same, which then costs sessions (bridge.stuck); a count by the stage that
	// receives, told to the one that sends, if that is ever seen.
	MaxFlying int64

	// PromptHold is how long an engine pass that carries a part of a prompt may take while another session of this
	// consumer is mid-answer (0: as long as it takes). A first stage then cuts a prompt into passes of the consumer's
	// hold rows at most: 128 at first, of which the worker takes off a quarter after such a pass of that many rows that
	// took longer, down to PromptRows, and to which it adds a quarter after one that took less than three quarters as
	// long. A pass of few rows takes nearly as long as one of many, and on a ring each is a trip round it where passes
	// go one at a time, so a device that cannot meet the hold does better to miss it than to read a prompt a few rows
	// at a time.
	PromptHold time.Duration
	PromptRows int // the fewest hold rows, and no fewer than Window: a head's token and its guesses stay one pass

	// Direct is the UDP address the consumer's direct links to other consumers use (":0" for any port); "" keeps every
	// frame on the relay. Gateway is the NAT to ask for a port mapping: its address, "auto" to find it, "" not to ask.
	// STUN is where to ask which address the socket sends from: "" for the bridge's own address, whose UDP port of the
	// same number answers, unless something between the two maps its ports apart.
	Direct  string
	Gateway string
	STUN    string

	// PassTimeout is how long one engine pass may take before the device counts as hung (0: forever); OnHang is then
	// called, and should end the process: a pass that does not return cannot be stopped.
	PassTimeout time.Duration
	OnHang      func(time.Duration)

	// Wire makes the stream of messages of a bridge connection (ServeConn): nil is wire.NewConn, gob, which the TLS
	// port speaks. wire.NewJSONConn is what a bridge's WebSocket port speaks, where a browser's consumer connects.
	Wire func(net.Conn) *wire.Conn
}

const (
	// queueLen is how many passes may wait for the worker before stages block.
	queueLen = 64
	// maxPause caps the pause before redialing a bridge that keeps refusing this consumer.
	maxPause     = time.Minute
	helloTimeout = 10 * time.Second

	// routerWait is how long a call about the routed experts may wait for the worker, behind the passes queued before it.
	routerWait = time.Minute

	// startHold is how many hold rows there are at first (Config.PromptHold).
	startHold = 128
)

// errEvicted is why a kept session's state went without its bridge asking.
const errEvicted = "the kept state was evicted to make room, or for idling"

var (
	errNoFiles  = errors.New("this consumer does not serve files")
	errSeedOnly = errors.New("this consumer only seeds its chunk's files: it hosts no sessions")
	errNoRouter = errors.New("this consumer's engine reports no routed experts and takes no steering")
)

// Consumer serves one chunk to one bridge connection at a time.
type Consumer struct {
	cfg    Config
	mesh   *mesh.Node       // its direct links; nil without any
	bridge string           // the address Run dials
	jobs   chan *job        // to the worker of the connection being served
	now    func() time.Time // the session clock; tests swap it
	redial time.Duration    // pause before redialing a bridge that hung up; tests shorten it

	mu      sync.Mutex
	busy    bool              // a connection is being served
	stages  map[uint64]*stage // includes stopping stages until the worker processes their last job
	waiting []waiting         // Assigns parked until a stopping stage releases its slot
	dead    error             // the engine failed: nothing is served any more

	holdRows  atomic.Int64 // the most rows a first stage puts in a pass of a prompt while another session is mid-answer (Config.PromptHold); the worker sets it
	answering atomic.Int32 // stages that are mid-answer (stage.mid)
	flying    atomic.Int64 // bytes of the frames its first stages have handed on that the head has not answered (stage.flying)

	markOnce  sync.Once // logs the size of a mark
	draftOnce sync.Once // logs why the engine gave no drafts
}

// New returns a consumer serving cfg. One that hosts sessions and has cfg.Direct opens the socket of its direct links.
func New(cfg Config) (*Consumer, error) {
	cfg.MaxSessions = max(cfg.MaxSessions, 1)
	cfg.MaxBatch = max(cfg.MaxBatch, 1)
	cfg.PromptRows = max(cfg.PromptRows, cfg.Window, 1)
	if cfg.MaxFlying <= 0 {
		cfg.MaxFlying = maxFlying
	}
	cfg.Info.MaxSessions = cfg.MaxSessions
	cfg.Info.ServesFiles = cfg.Files != nil
	cfg.Info.Seed = cfg.Engine == nil
	cfg.Info.Encs = wire.Encs
	cfg.KeepSessions = max(cfg.KeepSessions, 0)
	if cfg.LookupMin <= 0 {
		cfg.LookupMin = lookupMin
	}
	if cfg.LookupSure <= 0 {
		cfg.LookupSure = lookupSure
	}
	cfg.LookupMin, cfg.LookupSure = min(cfg.LookupMin, lookupCap), min(cfg.LookupSure, lookupCap) // no run counts as longer
	if cfg.Lookup > 0 && cfg.Engine != nil && cfg.Info.HasHead {
		log.Printf("lookup: up to %d guesses after a run of %d tokens or more that stood before in a session, of %d where the engine guesses too",
			cfg.Lookup, cfg.LookupMin, cfg.LookupSure)
	}
	if cfg.Engine != nil {
		cfg.Info.Keep, cfg.Info.Window, cfg.Info.Fork = cfg.KeepSessions, cfg.Window, true
	}
	if _, saves := cfg.Engine.(Saver); !saves || cfg.Window == 0 {
		cfg.DraftAhead = 0
	}
	if cfg.DraftAhead = min(max(cfg.DraftAhead, 0), 1); cfg.DraftAhead > 0 {
		cfg.Info.Encs |= 1 << wire.EncSpec
	}
	if cfg.Wire == nil {
		cfg.Wire = wire.NewConn
	}
	c := &Consumer{cfg: cfg, jobs: make(chan *job, queueLen), now: time.Now, redial: 2 * time.Second, stages: map[uint64]*stage{}}
	c.holdRows.Store(int64(max(startHold, cfg.PromptRows)))
	if cfg.Direct != "" && cfg.Engine != nil {
		var err error
		if c.mesh, err = mesh.Listen(cfg.Direct, func(peer string, b []byte) { c.deliver(peer, b, true) }); err != nil {
			return nil, fmt.Errorf("direct links: %w", err)
		}
	}
	return c, nil
}

// CloseLinks closes the consumer's direct links for good: from then on its frames take the relay.
func (c *Consumer) CloseLinks() {
	if c.mesh != nil {
		c.mesh.Close()
	}
}

// Run dials the bridge at its address as key (role consumer, pinning the bridge's key in the known file), serves it
// until it hangs up, and dials again, every 2 s while the bridge is unreachable or the key awaits approval (auth.Redial
// logs each new reason once). A bridge that admits the key but refuses the chunk says why; it is redialed after a
// pause that doubles up to a minute. Run returns nil when ctx ends, and the engine's error once the engine failed: the
// device state is unknown then, so the caller should exit.
func (c *Consumer) Run(ctx context.Context, bridge string, key ed25519.PrivateKey, known string) error {
	c.bridge = bridge
	pause := c.redial
	for {
		conn, err := auth.Redial(ctx, bridge, key, known, auth.RoleConsumer, c.redial)
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			return err
		}
		stop := context.AfterFunc(ctx, func() { conn.Close() })
		welcomed, err := c.ServeConn(ctx, conn)
		stop()
		if err := c.failed(); err != nil {
			return err
		}
		if ctx.Err() != nil {
			return nil
		}
		if welcomed {
			pause = c.redial
			log.Printf("bridge %s hung up (%v); its sessions are released", bridge, err)
		} else {
			pause = min(2*pause, maxPause)
			log.Printf("bridge %s does not take this chunk: %v; next try in %s", bridge, err, pause)
		}
		select {
		case <-ctx.Done():
			return nil
		case <-time.After(pause):
		}
	}
}

// ServeConn serves one bridge connection until it ends, then ends every session, which the bridge has lost with it.
// It reports whether the bridge welcomed the consumer, and why the connection ended. It serves one connection at a
// time: a second one, and every one after the engine failed, is closed at once.
func (c *Consumer) ServeConn(ctx context.Context, conn net.Conn) (welcomed bool, err error) {
	c.mu.Lock()
	if c.busy || c.dead != nil {
		c.mu.Unlock()
		conn.Close()
		return false, errors.New("consumer: busy with another connection")
	}
	c.busy = true
	c.mu.Unlock()

	wc := c.cfg.Wire(conn)
	quit, worked := make(chan struct{}), make(chan error, 1)
	evicted := func(id uint64) { wc.Send(&wire.Msg{Fail: &wire.Fail{Session: id, Err: errEvicted}}) }
	go func() { worked <- c.work(quit, func(err error) { wc.Close(err) }, evicted) }()
	go wc.Serve(func(m *wire.Msg) { c.handle(wc, m) })
	hctx, cancel := context.WithTimeout(ctx, helloTimeout)
	r, err := wc.Call(hctx, &wire.Msg{Hello: &wire.Hello{Proto: wire.Proto, Info: &c.cfg.Info}})
	cancel()
	if err == nil && r.Welcome == nil {
		err = errors.New("the bridge answered the hello with something else than a welcome")
	}
	if err == nil {
		welcomed = true
		log.Printf("joined the bridge as %s", r.Welcome.Node)
		go c.upkeep(wc, conn)
		<-wc.Done()
		err = wc.Err()
	}
	wc.Close(err)

	c.mu.Lock()
	stages := c.stages
	c.stages = map[uint64]*stage{}
	c.waiting = nil
	c.mu.Unlock()
	for _, st := range stages {
		st.cancel()
	}
	for _, st := range stages {
		<-st.done
	}
	close(quit)
	werr := <-worked
	c.mu.Lock()
	c.busy, c.dead = false, werr
	c.mu.Unlock()
	return welcomed, err
}

// failed is the engine's error once it failed.
func (c *Consumer) failed() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.dead
}

// handle takes one message of the bridge. It runs between two reads of the connection, so it never waits: sessions
// run in their stages' goroutines, and file calls in their own.
func (c *Consumer) handle(wc *wire.Conn, m *wire.Msg) {
	switch {
	case m.Relay != nil:
		c.deliver(m.From, m.Relay.Frame, false)
	case m.Assign != nil:
		c.assign(wc, m.Assign)
	case m.Link != nil:
		if c.mesh != nil {
			if err := c.mesh.Link(m.Link); err != nil {
				log.Printf("no direct link to %s: %v", m.Link.Peer, err)
			}
		}
	case m.End != nil:
		c.mu.Lock()
		st := c.stages[m.End.Session]
		if st != nil {
			st.keep.Store(false)
			st.cancel()
		} else if w, ok := c.takeWaiting(m.End.Session); ok {
			c.mu.Unlock()
			w.wc.Send(&wire.Msg{Assigned: &wire.Assigned{Session: m.End.Session, Err: "the session ended"}})
			return
		}
		c.mu.Unlock()
		if st == nil && c.cfg.KeepSessions > 0 { // a kept session's state, if it has one here
			go c.do(context.Background(), &job{pass: pass{session: m.End.Session}, free: true})
		}
	case m.Keep != nil:
		c.keep(wc, m.Keep)
	case m.MoE != nil, m.Steer != nil:
		go c.routers(wc, m)
	case m.Manifest != nil:
		go func() {
			if c.cfg.Files == nil {
				wc.Reply(m, nil, errNoFiles)
				return
			}
			files, err := c.cfg.Files.Manifest() // waits for the hashing
			wc.Reply(m, &wire.Msg{Files: &wire.Manifest{Files: files}}, err)
		}()
	case m.Read != nil:
		go func() {
			data, err := c.read(m.Read)
			wc.Reply(m, &wire.Msg{Data: &wire.ReadReply{Data: data}}, err)
		}()
	}
}

// routers answers the bridge's two calls about the chunk's routed experts: for their report (MoE), and to steer them
// (Steer), which is answered with the report after it. Both run on the worker's goroutine, so they wait their turn
// behind the passes queued before them; the bridge may have given up by then, and the steering applies all the same.
// One whose connection has ended meanwhile is dropped: the worker of the next connection finds it in the queue, and a
// steering that nobody was told of would be a surprise to that bridge.
func (c *Consumer) routers(wc *wire.Conn, m *wire.Msg) {
	r, ok := c.cfg.Engine.(Router)
	if !ok {
		wc.Reply(m, nil, errNoRouter)
		return
	}
	var rep wire.MoE
	var err error
	ctx, cancel := context.WithTimeout(context.Background(), routerWait)
	defer cancel()
	res := c.do(ctx, &job{call: func(*table) {
		if err = wc.Err(); err == nil && m.Steer != nil {
			err = r.Steer(*m.Steer)
		}
		if err == nil {
			rep = r.MoE()
		}
	}})
	if res.err != nil { // the job did not run, or has not yet: nothing of it may be read
		wc.Reply(m, nil, res.err)
		return
	}
	wc.Reply(m, &wire.Msg{Stats: &rep}, err)
}

// read returns up to Len bytes of a served file from Off; a short read means the end of the file.
func (c *Consumer) read(a *wire.ReadArgs) ([]byte, error) {
	switch {
	case c.cfg.Files == nil:
		return nil, errNoFiles
	case a.Len < 1 || a.Len > wire.ConsumerReadLen || a.Off < 0:
		return nil, fmt.Errorf("bad read of %d bytes at %d (want 1..%d bytes at an offset >= 0)", a.Len, a.Off, wire.ConsumerReadLen)
	}
	buf := make([]byte, a.Len)
	n, err := c.cfg.Files.ReadAt(a.Name, buf, a.Off)
	if err != nil && !errors.Is(err, io.EOF) {
		return nil, err
	}
	return buf[:n], nil
}

// waiting is an Assign parked until a stopping stage releases its slot.
type waiting struct {
	wc *wire.Conn
	a  wire.Assign
}

// assign makes the consumer a stage of a session and says so, or says why not: a seeder takes none, an assignment
// that does not fit the chunk is refused, and so is one more live session than MaxSessions (Busy: another consumer of
// the range may have room); a copy counts as one more. A slot still held by an ended session parks the Assign until
// the worker releases it. A stage that continues a kept session, or starts as a copy of another (From), answers
// itself, once its state is at At.
func (c *Consumer) assign(wc *wire.Conn, a *wire.Assign) {
	in := &c.cfg.Info
	reply := &wire.Assigned{Session: a.Session}
	answer := true
	defer func() {
		if answer {
			wc.Send(&wire.Msg{Assigned: reply})
		}
	}()
	switch s := a.Sampling; {
	case c.cfg.Engine == nil:
		reply.Err = errSeedOnly.Error()
		return
	case a.First != in.HasEmbed || a.Head != in.HasHead:
		reply.Err = fmt.Sprintf("layers %s cannot be a stage with first=%v head=%v", in.Layers, a.First, a.Head)
		return
	case a.Pass < 1 || a.Pass > wire.MaxT || a.Index < 0 || a.Index > 255:
		reply.Err = fmt.Sprintf("a stage %d with passes of %d tokens", a.Index, a.Pass)
		return
	case a.Enc > wire.EncFP4:
		reply.Err = fmt.Sprintf("a stage that sends hidden states in encoding %d, which this consumer does not know", a.Enc)
		return
	case a.Head && (s == nil || s.MaxNew < 1 || s.Step0 < 0 || s.TopK < 0 || s.MaxToken < 0 || int(s.MaxToken) > in.Vocab):
		reply.Err = "a head without usable sampling parameters"
		return
	case a.At < 0 || a.At > c.cfg.MaxPos || !marksFit(a.At, a.Marks, c.cfg.MaxPos) ||
		a.Prefix < 0 || a.Prefix > c.cfg.MaxPos || a.Prefix > 0 && slices.Contains(a.Marks, a.Prefix):
		reply.Err = fmt.Sprintf("a session at %d with marks %v and a prefix at %d", a.At, a.Marks, a.Prefix)
		return
	case a.From > 0 && (a.At == 0 || a.Prefix != 0 || a.From == a.Session):
		reply.Err = fmt.Sprintf("a copy of session %x at %d with a prefix at %d", a.From, a.At, a.Prefix)
		return
	case a.At > 0 && a.From == 0 && c.cfg.KeepSessions == 0:
		reply.Err = "this consumer keeps no sessions to continue"
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	switch {
	case c.stages[a.Session] != nil || c.waitingFor(a.Session):
		reply.Err = "the session is assigned here already"
	case c.live() >= c.cfg.MaxSessions:
		reply.Busy = true
	case len(c.stages) >= c.cfg.MaxSessions:
		c.waiting = append(c.waiting, waiting{wc, *a})
		answer = false
	default:
		if t, ok := c.cfg.Engine.(Tapper); ok {
			t.SetTaps(a.Taps)
		}
		st := newStage(c, wc, *a)
		c.stages[a.Session] = st
		answer = a.At == 0 // a continue or a copy answers once its state is at At
		go st.run()
	}
}

// live is how many stages are still running: a cancelled one keeps its slot until forget, but does not count here.
func (c *Consumer) live() int {
	n := 0
	for _, st := range c.stages {
		if st.ctx.Err() == nil {
			n++
		}
	}
	return n
}

func (c *Consumer) waitingFor(id uint64) bool {
	return slices.ContainsFunc(c.waiting, func(w waiting) bool { return w.a.Session == id })
}

// takeWaiting removes a parked Assign of a session the bridge ended before it was admitted. Caller holds mu.
func (c *Consumer) takeWaiting(id uint64) (waiting, bool) {
	for i, w := range c.waiting {
		if w.a.Session == id {
			c.waiting = slices.Delete(c.waiting, i, i+1)
			return w, true
		}
	}
	return waiting{}, false
}

// admitWaiting starts parked Assigns while a slot is free. Caller holds mu; the answers are sent after it is released.
func (c *Consumer) admitWaiting() []waiting {
	var answered []waiting
	for len(c.waiting) > 0 && len(c.stages) < c.cfg.MaxSessions {
		w := c.waiting[0]
		c.waiting = c.waiting[1:]
		if c.stages[w.a.Session] != nil {
			continue
		}
		st := newStage(c, w.wc, w.a)
		c.stages[w.a.Session] = st
		go st.run()
		if w.a.At == 0 {
			answered = append(answered, w)
		}
	}
	return answered
}

// marksFit reports whether marks are positions where a session that starts at at can take marks: at most
// wire.MaxMarks of them, ascending, past at and within maxPos.
func marksFit(at int, marks []int, maxPos int) bool {
	prev := at
	for _, m := range marks {
		if m <= prev || m > maxPos {
			return false
		}
		prev = m
	}
	return len(marks) <= wire.MaxMarks
}

// keep has a stage stop its session's run and keep its state for a continue: the stage reports what it keeps once it
// has stopped (stage.exit). A consumer that keeps no sessions, or is no stage of this one, answers at once.
func (c *Consumer) keep(wc *wire.Conn, k *wire.Keep) {
	c.mu.Lock()
	defer c.mu.Unlock()
	st := c.stages[k.Session]
	switch {
	case c.cfg.KeepSessions == 0:
		wc.Send(&wire.Msg{Kept: &wire.Kept{Session: k.Session, Err: "this consumer keeps no sessions"}})
	case st == nil || st.ctx.Err() != nil:
		wc.Send(&wire.Msg{Kept: &wire.Kept{Session: k.Session, Err: "not a stage of the session"}})
	default:
		st.keepAt.Store(int64(k.Pos))
		st.keep.Store(true)
		st.cancel()
	}
}

// othersAnswering reports whether a stage of this consumer but the asking one is mid-answer; self says whether that
// one is.
func (c *Consumer) othersAnswering(self bool) bool {
	n := c.answering.Load()
	if self {
		n--
	}
	return n > 0
}

// alone reports whether the consumer is a stage of one session only.
func (c *Consumer) alone() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.stages) == 1
}

// forget returns the slot once the worker reaches the stage's last job. Only a disconnect removes it earlier.
func (c *Consumer) forget(st *stage) bool {
	c.mu.Lock()
	if c.stages[st.a.Session] != st {
		c.mu.Unlock()
		return false
	}
	delete(c.stages, st.a.Session)
	answered := c.admitWaiting()
	c.mu.Unlock()
	for _, w := range answered {
		w.wc.Send(&wire.Msg{Assigned: &wire.Assigned{Session: w.a.Session}})
	}
	return true
}

// deliver hands a frame that came from the node from to the stage of its session. Frames of sessions the consumer is
// no stage of (ended ones, mostly), of another run of the session, for a stage that is being kept, from anyone but the
// stage's predecessor (or, with a session's tokens, its bridge), and warm frames go nowhere. A stage that is sent more than it can hold is being flooded, which
// ends its session.
func (c *Consumer) deliver(from string, b []byte, direct bool) {
	f, err := wire.ParseFrame(b)
	if err != nil {
		log.Printf("dropped what %q sent for a frame: %v", from, err) // its session stalls: better said than not
		return
	}
	if f.Kind == wire.KindWarm {
		return
	}
	c.mu.Lock()
	st := c.stages[f.Session]
	c.mu.Unlock()
	// a session's tokens come from its bridge: to the first stage, and to a head that may draft from them
	fed := from == "" && f.Kind == wire.KindTokens && st != nil && (st.a.First || st.a.Head && st.a.Window > 0)
	if st == nil || f.Run != st.a.Run || st.ctx.Err() != nil || from != st.a.Pred && !fed {
		return
	}
	select {
	case st.inbox <- inFrame{f: f, recv: time.Now().UnixNano(), direct: direct}:
	default:
		c.fail(st, errors.New("more frames than a stage holds"))
	}
}

// failIdle ends a live session the table dropped for sitting unused, so its stage releases the slot.
func (c *Consumer) failIdle(id uint64) {
	c.mu.Lock()
	st := c.stages[id]
	c.mu.Unlock()
	if st != nil {
		c.fail(st, errors.New("session idle"))
	}
}

// fail ends a session this stage cannot go on with, and tells the bridge why.
func (c *Consumer) fail(st *stage, err error) {
	c.mu.Lock()
	if c.stages[st.a.Session] != st || st.ctx.Err() != nil {
		c.mu.Unlock()
		return
	}
	st.cancel()
	c.mu.Unlock()
	st.conn.Send(&wire.Msg{Fail: &wire.Fail{Session: st.a.Session, Err: err.Error()}})
}
