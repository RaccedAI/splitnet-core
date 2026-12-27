package bridge

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"errors"
	"math"
	"net"
	"net/rpc"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"splitmeshai/internal/auth"
	cons "splitmeshai/internal/consumer" // the package name clashes with what the bridge calls its consumers
	"splitmeshai/internal/gguf"
	"splitmeshai/internal/hub"
	"splitmeshai/internal/mesh"
	"splitmeshai/internal/wire"
)

// The whole network without a GPU: a real bridge, real consumers (with an echo engine) that dial in, and a server
// connection that runs sessions through them.

const (
	e2eModel   = "echo-24"
	e2eLayers  = 24
	e2eHidden  = 4
	e2eVocab   = 64
	e2eExperts = 4 // routed experts per layer, as far as the consumers' reports go: the echo engine has none
)

// echoEngine is a consumer.Engine without a GPU: a row's value is its token (or its incoming first float) plus the
// number of layers of the chunk, and the head's logits peak at the last row's value, so greedy decoding through the
// whole pipeline yields token + 24 (the vocabulary's last id once that is past it), however the model is cut. Each
// pass takes at least delay. A row has inf.Hidden floats, all the same. With memory, each stage instead folds every row
// it runs, one by one, into a running value that is the row it hands on: the tokens then depend on all a session was
// fed, at every stage, however its passes are cut, and a session continued from the wrong state anywhere gives others.
type echoEngine struct {
	inf    wire.Info
	delay  time.Duration
	memory bool

	saves, restores atomic.Int32 // states kept for a window ahead (Save), and those put back

	mu    sync.Mutex
	steer wire.Steer // the steering it was last given: its routed experts are its report's only
}

// MoE and Steer make the echo engine a consumer.Router: it reports as many experts as its consumer says the model
// has, with the steering it was given, and refuses a bias of 13.
func (e *echoEngine) MoE() wire.MoE {
	e.mu.Lock()
	defer e.mu.Unlock()
	layers := e.inf.Layers.Layer1 - e.inf.Layers.Layer0
	return wire.MoE{Experts: e2eExperts, Used: 2, Paged: true, Counted: true, Bias: e.steer.Bias, Offsets: e.steer.Offsets,
		Usage: make([]uint64, layers*e2eExperts)}
}

func (e *echoEngine) Steer(s wire.Steer) error {
	if s.Bias == 13 {
		return errors.New("an unlucky bias")
	}
	e.mu.Lock()
	e.steer = s
	e.mu.Unlock()
	return nil
}

type echoSession struct {
	mu       sync.Mutex
	pos, run int
	runs     []int // after a pass that left its rows pending: its running value before the pass and after each row
	spare    struct {
		live, pos, run int // live: the passes it is still good for, as an engine's is for the two after Save
		runs           []int
	}
}

// Reserve, Save, Restore, Saved and SaveBytes make the engine a consumer's Saver: the session as it is, good for its
// next two passes.
func (e *echoEngine) Reserve(cons.Session) error { return nil }

func (e *echoEngine) Save(s cons.Session) error {
	es := s.(*echoSession)
	es.mu.Lock()
	defer es.mu.Unlock()
	es.spare.live, es.spare.pos, es.spare.run, es.spare.runs = 2, es.pos, es.run, slices.Clone(es.runs)
	e.saves.Add(1)
	return nil
}

func (e *echoEngine) Restore(s cons.Session, pos int) error {
	es := s.(*echoSession)
	es.mu.Lock()
	defer es.mu.Unlock()
	if es.spare.live == 0 || es.spare.pos != pos {
		return errors.New("echo: nothing is kept from that position")
	}
	es.pos, es.run, es.runs, es.spare.live = es.spare.pos, es.spare.run, es.spare.runs, 0
	e.restores.Add(1)
	return nil
}

func (e *echoEngine) SaveBytes(cons.Session) int64 { return 0 }

func (e *echoEngine) Saved(s cons.Session) int {
	es := s.(*echoSession)
	es.mu.Lock()
	defer es.mu.Unlock()
	if es.spare.live > 0 {
		return es.spare.pos
	}
	return 0
}

// Rollback takes a position among the rows the session's last pass left pending, or the one before them.
func (e *echoEngine) Rollback(s cons.Session, pos int) error {
	es := s.(*echoSession)
	es.mu.Lock()
	defer es.mu.Unlock()
	switch back := es.pos - pos; {
	case back == 0:
	case back < 0 || back >= len(es.runs):
		return errors.New("echo: no such position among the rows pending")
	default:
		es.runs = es.runs[:len(es.runs)-back]
		es.pos, es.run = pos, es.runs[len(es.runs)-1]
	}
	return nil
}

// echoDrafter is an echo engine that drafts: its guesses of the tokens after a position are the tokens truth holds
// there, which a test knows from a run without guesses, or others where wrong says so.
type echoDrafter struct {
	*echoEngine
	truth []int32
	wrong func(pos int) bool
	asked atomic.Int32
}

func (d *echoDrafter) Draft(batch []*cons.Draft) {
	for _, r := range batch {
		if r.Err = d.Rollback(r.Session, r.Pos); r.Err != nil {
			continue
		}
		d.asked.Add(1)
		for p := r.Pos + 1; p <= r.Pos+r.N && p < len(d.truth); p++ {
			g := d.truth[p]
			if d.wrong != nil && d.wrong(p) {
				g = (g + 1) % e2eVocab
			}
			r.IDs = append(r.IDs, g)
		}
	}
}

type echoMark struct {
	s        *echoSession
	pos, run int
}

func (m *echoMark) Pos() int     { return m.pos }
func (m *echoMark) Bytes() int64 { return 16 }
func (m *echoMark) Release()     {}

func (e *echoEngine) Rewind(s cons.Session, m cons.Mark) error {
	es, em := s.(*echoSession), m.(*echoMark)
	es.mu.Lock()
	defer es.mu.Unlock()
	if em.s != es || em.pos > es.pos {
		return errors.New("echo: a mark of another session, or past this one's position")
	}
	es.pos, es.run, es.spare.live = em.pos, em.run, 0
	return nil
}

// Fork copies a session at its mark: with memory, the running value it had there.
func (e *echoEngine) Fork(s cons.Session, m cons.Mark) (cons.Session, error) {
	if em := m.(*echoMark); em.s == s.(*echoSession) {
		return &echoSession{pos: em.pos, run: em.run}, nil
	}
	return nil, errors.New("echo: a mark of another session")
}

func (s *echoSession) Pos() int              { s.mu.Lock(); defer s.mu.Unlock(); return s.pos }
func (s *echoSession) Bytes() int64          { return int64(s.Pos()) * 8 }
func (s *echoSession) BytesAt(n int) int64   { return int64(n) * 8 }
func (s *echoSession) CopyBytes(n int) int64 { return int64(n) * 8 }
func (s *echoSession) Release()              {}

func (e *echoEngine) NewSession() (cons.Session, error) { return &echoSession{}, nil }
func (e *echoEngine) NewBytes(n int) int64              { return int64(n) * 8 }

func (e *echoEngine) Forward(batch []*cons.Request) error {
	time.Sleep(e.delay)
	layers := float32(e.inf.Layers.Layer1 - e.inf.Layers.Layer0)
	for _, r := range batch {
		row := func(i int) float32 {
			if e.inf.HasEmbed {
				return float32(r.Tokens[i]) + layers
			}
			return r.X[i*e.inf.Hidden] + layers
		}
		s := r.Session.(*echoSession)
		s.mu.Lock()
		start := s.pos
		s.pos += r.T
		s.spare.live = max(s.spare.live-1, 0)
		runs := make([]int, 1, r.T+1)
		runs[0] = s.run
		if r.MarkAt > 0 && !e.memory {
			r.Mark = &echoMark{s: s, pos: start + r.MarkAt}
		}
		if e.memory {
			folded := make([]float32, r.T)
			for i := range r.T {
				s.run = (s.run*7 + int(row(i)) + 1) % 61
				if i+1 == r.MarkAt {
					r.Mark = &echoMark{s: s, pos: start + i + 1, run: s.run}
				}
				folded[i] = float32(s.run)
			}
			row = func(i int) float32 { return folded[i] }
		}
		for i := range r.T {
			runs = append(runs, int(row(i)))
		}
		if s.runs = nil; r.Window {
			s.runs = runs
		}
		s.mu.Unlock()
		if !e.inf.HasHead {
			r.Hidden = make([]float32, r.T*e.inf.Hidden)
			for i := range r.T {
				for j := range e.inf.Hidden {
					r.Hidden[i*e.inf.Hidden+j] = row(i)
				}
			}
			continue
		}
		if !r.Head {
			continue
		}
		first := r.T - 1 // the rows it answers for: the last, or every one
		if r.Rows {
			first = 0
		}
		for at := first; at < r.T; at++ {
			v := row(at)
			logits := make([]float32, e2eVocab)
			for i := range logits {
				logits[i] = -float32(math.Abs(float64(float32(i) - v)))
			}
			if r.TopK == 0 {
				r.Logits = append(r.Logits, logits...)
				continue
			}
			var ids []int32
			for i := range logits {
				if r.MaxToken == 0 || int32(i) < r.MaxToken {
					ids = append(ids, int32(i))
				}
			}
			sort.SliceStable(ids, func(a, b int) bool { return logits[ids[a]] > logits[ids[b]] })
			for _, id := range ids[:min(r.TopK, len(ids))] {
				r.TopIDs, r.TopLogits = append(r.TopIDs, id), append(r.TopLogits, logits[id])
			}
		}
	}
	return nil
}

// echo is what greedy decoding of n tokens after a prompt ending in last gives.
func echo(last int32, n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		last = min(last+e2eLayers, e2eVocab-1)
		out[i] = last
	}
	return out
}

// network is a test's bridge plus the keys every peer uses (all in one directory, sharing one known_bridges).
type network struct {
	t     *testing.T
	b     *Bridge
	addr  string
	dir   string
	known string
	ctx   context.Context
	up    context.Context    // ends when the bridge stops
	stop  context.CancelFunc // stops the bridge
}

// serveBridge starts a bridge on a loopback port, with its key and authorized_keys in dir. stop stops it, which ends up.
func serveBridge(t *testing.T, dir, name string, cfg Config) (b *Bridge, addr string, up context.Context, stop context.CancelFunc) {
	t.Helper()
	key, err := auth.LoadKey(filepath.Join(dir, name+".key"))
	if err != nil {
		t.Fatal(err)
	}
	cfg.Key, cfg.Authorized = key, auth.NewAuthorized(filepath.Join(dir, name+".authorized_keys"))
	cfg.Known = filepath.Join(dir, name+".known_bridges")
	if b, err = New(cfg); err != nil {
		t.Fatal(err)
	}
	// STUN on the UDP port of the TCP port's number, as cmd/bridge has it; another try when that one is taken.
	for {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		udp, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1), Port: ln.Addr().(*net.TCPAddr).Port})
		if err != nil {
			ln.Close()
			continue
		}
		ctx, cancel := context.WithCancel(context.Background())
		stop := func() { cancel(); udp.Close() }
		t.Cleanup(stop)
		go mesh.ServeSTUN(udp)
		go b.Serve(ctx, ln)
		return b, ln.Addr().String(), ctx, stop
	}
}

func newNetwork(t *testing.T, opts ...func(*Config)) *network {
	dir := t.TempDir()
	cfg := Config{Pass: 2, RequestTTL: 10 * time.Second}
	for _, o := range opts {
		o(&cfg)
	}
	b, addr, up, stop := serveBridge(t, dir, "bridge", cfg)
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	t.Cleanup(cancel)
	return &network{t: t, b: b, addr: addr, dir: dir, known: auth.KnownBridges(filepath.Join(dir, "x.key")), ctx: ctx, up: up, stop: stop}
}

// bridge starts one more bridge next to n's, with its keys in the same directory, and returns the network as that
// bridge sees it: the consumers and servers started on it dial it and are listed with it.
func (n *network) bridge(name string) *network {
	n.t.Helper()
	b, addr, up, stop := serveBridge(n.t, n.dir, name, Config{Pass: 2, RequestTTL: 10 * time.Second})
	return &network{t: n.t, b: b, addr: addr, dir: n.dir, known: n.known, ctx: n.ctx, up: up, stop: stop}
}

// dials has n's bridge peer with other's: other admits its key as a bridge, and n's dials.
func (n *network) dials(other *network) {
	n.t.Helper()
	if err := other.b.cfg.Authorized.Add(auth.Public(n.b.cfg.Key), auth.RoleBridge, "peer"); err != nil {
		n.t.Fatal(err)
	}
	go n.b.Peer(n.up, other.addr)
}

// key loads (or makes) the key named name, listing it in authorized_keys as role unless role is "" (unlisted).
func (n *network) key(name string, role auth.Role) ed25519.PrivateKey {
	n.t.Helper()
	k, err := auth.LoadKey(filepath.Join(n.dir, name+".key"))
	if err != nil {
		n.t.Fatal(err)
	}
	if role != "" {
		if err := n.b.cfg.Authorized.Add(auth.Public(k), role, name); err != nil {
			n.t.Fatal(err)
		}
	}
	return k
}

// proc is one consumer process of the network.
type proc struct {
	c     *cons.Consumer
	eng   *echoEngine
	key   ed25519.PrivateKey
	stop  context.CancelFunc
	done  chan error
	files string // the directory it serves, or ""
}

// setup is what a consumerOpt may change of a consumer before it starts.
type setup struct {
	cfg      cons.Config
	eng      *echoEngine
	unlisted bool // its key is not in authorized_keys
}

type consumerOpt func(*setup)

func withFiles(dir string, img *gguf.Image) consumerOpt {
	return func(s *setup) { s.cfg.Files = cons.NewFiles(dir, "model.gguf", img) }
}
func unlisted(s *setup) { s.unlisted = true }
func direct(s *setup)   { s.cfg.Direct = "127.0.0.1:0" }
func wide(hidden int) consumerOpt {
	return func(s *setup) { s.cfg.Info.Hidden, s.eng.inf.Hidden = hidden, hidden }
}

// plain hides the engine's routed experts from the consumer: it then has none to report or steer.
func plain(s *setup) { s.cfg.Engine = struct{ cons.Engine }{s.eng} }

// dense has the consumer say the model has no routed experts.
func dense(s *setup)                { s.cfg.Info.Experts, s.cfg.Info.ExpertsUsed = 0, 0 }
func maxSessions(n int) consumerOpt { return func(s *setup) { s.cfg.MaxSessions = n } }
func keeps(n int) consumerOpt       { return func(s *setup) { s.cfg.KeepSessions, s.eng.memory = n, true } }

// windows has the consumer keep passes of up to rows rows pending.
func windows(rows int) consumerOpt { return func(s *setup) { s.cfg.Window = rows } }

// drafts has the consumer, a head, guess n tokens after each it samples, as d does (the consumer's own engine drafts
// for it).
func drafts(n int, d *echoDrafter) consumerOpt {
	return func(s *setup) {
		d.echoEngine = s.eng
		s.cfg.Engine, s.cfg.Window, s.cfg.Draft = d, n+1, n
	}
}
func slow(d time.Duration) consumerOpt { return func(s *setup) { s.eng.delay = d } }

func echoInfo(name string, l0, l1 int) wire.Info {
	return wire.Info{Model: e2eModel, Layers: wire.Range{Layer0: l0, Layer1: l1}, NLayers: e2eLayers, Hidden: e2eHidden, Vocab: e2eVocab,
		HasEmbed: l0 == 0, HasHead: l1 == e2eLayers, Host: name, Arch: "echo", Context: 4096, Experts: e2eExperts, ExpertsUsed: 2}
}

// startConsumer runs a consumer for layers [l0,l1) under the key named name, listed as a consumer unless the unlisted
// option is given.
func (n *network) startConsumer(name string, l0, l1 int, opts ...consumerOpt) *proc {
	n.t.Helper()
	inf := echoInfo(name, l0, l1)
	eng := &echoEngine{inf: inf}
	s := &setup{cfg: cons.Config{Engine: eng, Info: inf, MaxSessions: 8, MaxPos: 1 << 20, MaxBatch: 8}, eng: eng}
	for _, o := range opts {
		o(s)
	}
	role := auth.RoleConsumer
	if s.unlisted {
		role = ""
	}
	c, err := cons.New(s.cfg)
	if err != nil {
		n.t.Fatal(err)
	}
	p := &proc{c: c, eng: eng, key: n.key(name, role), done: make(chan error, 1)}
	ctx, cancel := context.WithCancel(n.ctx)
	p.stop = cancel
	n.t.Cleanup(func() { cancel(); c.CloseLinks() })
	go func() { p.done <- c.Run(ctx, n.addr, p.key, n.known) }()
	return p
}

// image writes a config.json to dir and returns a stand-in chunk image.
func (n *network) image(dir string) *gguf.Image {
	n.t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"hidden_size":4}`), 0o644); err != nil {
		n.t.Fatal(err)
	}
	return gguf.ImageOf([]byte("GGUF"), bytes.Repeat([]byte{1, 2, 3, 4, 5}, 1000))
}

// server dials the bridge as a server and speaks its Bridge service.
func (n *network) server(name string) *rpc.Client {
	n.t.Helper()
	conn, err := auth.Dial(n.ctx, n.addr, n.key(name, auth.RoleServer), n.known, auth.RoleServer)
	if err != nil {
		n.t.Fatal(err)
	}
	c := rpc.NewClient(conn)
	n.t.Cleanup(func() { c.Close() })
	return c
}

// await polls until cond holds, for up to 10 s (consumers retry every 2 s).
func await(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for start := time.Now(); !cond(); time.Sleep(10 * time.Millisecond) {
		if time.Since(start) > 10*time.Second {
			t.Fatalf("timed out waiting for %s", what)
		}
	}
}

// awaitRTTs waits until the bridge knows the round trip of every consumer of the model, its peers' included, and of
// every peer bridge.
func (n *network) awaitRTTs() {
	n.t.Helper()
	await(n.t, "the round trips", func() bool {
		comp := n.b.Composition()
		for _, p := range comp.Peers {
			if p.RTT <= 0 {
				return false
			}
		}
		for _, g := range comp.Models[0].Chunks {
			for _, c := range g.Consumers {
				if c.RTT <= 0 {
					return false
				}
			}
		}
		return true
	})
}

func (n *network) awaitComplete(complete bool) {
	n.t.Helper()
	await(n.t, "the split to be complete="+map[bool]string{true: "true", false: "false"}[complete], func() bool {
		m := n.b.Composition().Models
		return len(m) == 1 && m[0].Complete == complete
	})
}

var sessionSeq uint64 = 1 << 20 // above the small ids tests pick by hand, so start never collides with them

// session is one run through a server connection.
type session struct {
	c    *rpc.Client
	id   uint64
	path []string
	got  []wire.TokenEvent
	end  wire.NextReply
}

// start runs tokens through the pipeline, greedily, for up to maxNew tokens or until one of stop.
func start(c *rpc.Client, tokens []int32, maxNew int, stop ...int32) (*session, error) {
	sessionSeq++
	s := &session{c: c, id: sessionSeq}
	var r wire.RunReply
	err := c.Call(wire.BridgeRun, wire.RunArgs{Session: s.id, Model: e2eModel, Tokens: tokens,
		Sampling: wire.Sampling{Seed: 1, Stop: stop, MaxNew: maxNew}}, &r)
	s.path = r.Path
	return s, err
}

// read polls until the session has n tokens or has ended.
func (s *session) read(n int) error {
	for len(s.got) < n && !s.end.Done {
		var r wire.NextReply
		if err := s.c.Call(wire.BridgeNext, wire.NextArgs{Session: s.id, After: len(s.got), Wait: 5 * time.Second}, &r); err != nil {
			return err
		}
		s.got = append(s.got, r.Tokens...)
		if r.Done {
			s.end = r
		}
	}
	return nil
}

func (s *session) ids() []int32 {
	out := make([]int32, len(s.got))
	for i, t := range s.got {
		out[i] = t.ID
	}
	return out
}

func (s *session) free() { s.c.Call(wire.BridgeFree, s.id, &wire.Empty{}) }

// keep ends the session's run and keeps its state on its consumers.
func (s *session) keep() (wire.KeepReply, error) {
	var r wire.KeepReply
	err := s.c.Call(wire.BridgeKeep, s.id, &r)
	return r, err
}

// runAt runs the session id, greedily, for up to maxNew tokens: a new one when at is 0, else a continue from at of
// the one kept under that id; with marks taken at marks.
func runAt(c *rpc.Client, id uint64, at int, tokens []int32, marks []int, maxNew int) (*session, error) {
	s := &session{c: c, id: id}
	var r wire.RunReply
	err := c.Call(wire.BridgeRun, wire.RunArgs{Session: id, Model: e2eModel, Tokens: tokens, At: at, Marks: marks,
		Sampling: wire.Sampling{Seed: 1, MaxNew: maxNew}}, &r)
	s.path = r.Path
	return s, err
}

// runOut is runAt to the end of the run.
func runOut(t *testing.T, c *rpc.Client, id uint64, at int, tokens []int32, marks []int, maxNew int) *session {
	t.Helper()
	s, err := runAt(c, id, at, tokens, marks, maxNew)
	if err == nil {
		err = s.read(maxNew + 1)
	}
	if err != nil {
		t.Fatalf("session %d from %d: %v", id, at, err)
	}
	return s
}

// counts is what the bridge says of its consumers' sessions: live and kept, in layer order.
func (n *network) counts() (live, kept []int) {
	for _, g := range n.b.Composition().Models[0].Chunks {
		for _, c := range g.Consumers {
			live, kept = append(live, c.Sessions), append(kept, c.Kept)
		}
	}
	return live, kept
}

// generate runs a session to its end and returns it.
func generate(t *testing.T, c *rpc.Client, tokens []int32, maxNew int, stop ...int32) *session {
	t.Helper()
	s, err := start(c, tokens, maxNew, stop...)
	if err == nil {
		err = s.read(maxNew + 1)
	}
	if err != nil {
		t.Fatal(err)
	}
	s.free()
	return s
}

// inOrder checks that want appears in got as a subsequence.
func inOrder(got []string, want ...string) bool {
	i := 0
	for _, g := range got {
		if i < len(want) && g == want[i] {
			i++
		}
	}
	return i == len(want)
}

func kinds(evs []wire.Event) []string {
	out := make([]string, len(evs))
	for i, e := range evs {
		out[i] = e.Kind
	}
	return out
}

func TestRing(t *testing.T) {
	if testing.Short() {
		t.Skip("takes about 10 s: consumers retry every 2 s")
	}
	n := newNetwork(t)
	srv := n.server("server")

	// Two of three chunks: a session says what is missing.
	dir := t.TempDir()
	img := n.image(dir)
	n.startConsumer("c1", 0, 8, withFiles(dir, img))
	n.startConsumer("c2", 8, 16)
	await(t, "two consumers", func() bool { return len(n.b.registry.own()) == 2 })
	if _, err := start(srv, []int32{1, 2, 3}, 4); err == nil || !strings.HasPrefix(err.Error(), wire.ErrIncomplete) || !strings.Contains(err.Error(), "[16,24)") {
		t.Fatalf("a session with the split incomplete: %v", err)
	}

	// The third chunk completes it. Three tokens go through in two passes of the bridge's Pass=2, and then the ring
	// decodes greedily: each token is the one before plus 24.
	c3 := n.startConsumer("c3", 16, 24, slow(time.Millisecond))
	n.awaitComplete(true)
	if m := n.b.Composition().Models[0]; m.Arch != "echo" || m.Context != 4096 || m.Experts != e2eExperts || m.ExpertsUsed != 2 {
		t.Errorf("the composition says the model is %q with a context of %d and %d experts, %d per token", m.Arch, m.Context, m.Experts, m.ExpertsUsed)
	}
	n.awaitRTTs() // the bridge probes a consumer when it joins
	s1 := generate(t, srv, []int32{1, 2, 3}, 4)
	if !slices.Equal(s1.ids(), echo(3, 4)) || s1.end.Why != wire.WhyLength || len(s1.path) != 3 {
		t.Fatalf("first session: tokens %v (want %v), ended %+v, path %v", s1.ids(), echo(3, 4), s1.end, s1.path)
	}
	if hops := s1.got[0].Hops; len(hops) != 6 {
		t.Fatalf("the first token's hops: %+v", hops)
	}
	for i, h := range s1.got[0].Hops { // two passes through three stages
		if want := (wire.Range{Layer0: i % 3 * 8, Layer1: i%3*8 + 8}); h.Layers != want || h.Consumer != s1.path[i%3] || h.T != 2-i/3 || h.Pos != 2*(i/3) ||
			h.Index != i%3 || h.Recv == 0 || h.Start < h.Recv || h.Send < h.Start {
			t.Fatalf("hop %d: %+v", i, h)
		}
	}
	for i, tk := range s1.got[1:] {
		if len(tk.Hops) != 3 || tk.Hops[0].T != 1 || tk.Hops[0].Pos != 3+i || tk.Hops[2].OutBytes != 4 || tk.Step != i+1 {
			t.Fatalf("token %d: %+v", i+1, tk)
		}
		if h := tk.Hops[1]; h.Direct || h.Ping <= 0 { // these consumers have no links: the frame took their two connections
			t.Fatalf("token %d: the relayed hop %+v has no round trip", i+1, h)
		}
	}
	// A stop id ends the generation, and is the last token reported.
	if s := generate(t, srv, []int32{1, 2, 3}, 100, 51); !slices.Equal(s.ids(), []int32{27, 51}) || s.end.Why != wire.WhyStop {
		t.Fatalf("with a stop id: tokens %v, ended %+v", s.ids(), s.end)
	}
	// Step0 continues another session's sequence: the steps are numbered from it.
	var r wire.RunReply
	if err := srv.Call(wire.BridgeRun, wire.RunArgs{Session: 1 << 40, Tokens: []int32{9}, Sampling: wire.Sampling{Seed: 1, Step0: 5, MaxNew: 2}}, &r); err != nil {
		t.Fatal(err)
	}
	resumed := &session{c: srv, id: 1 << 40}
	if err := resumed.read(2); err != nil || resumed.got[0].Step != 5 || resumed.got[1].Step != 6 || !slices.Equal(resumed.ids(), echo(9, 2)) {
		t.Fatalf("a session from step 5: %+v, %v", resumed.got, err)
	}
	resumed.free()

	// An unlisted consumer for chunk 1 becomes a connection request; approving it through the server admits it as a
	// consumer only, and it joins on its next retry.
	c1b := n.startConsumer("c1b", 0, 8, unlisted)
	var reqs []wire.ConnRequest
	await(t, "the request", func() bool { srv.Call(wire.BridgeRequests, wire.Empty{}, &reqs); return len(reqs) == 1 })
	if reqs[0].Role != "consumer" || reqs[0].Host == "" || reqs[0].Key != auth.Public(c1b.key) || reqs[0].ExpiresIn <= 0 {
		t.Fatalf("request: %+v", reqs[0])
	}
	if err := srv.Call(wire.BridgeApprove, wire.ApproveArgs{ID: reqs[0].ID, Comment: "second box\nevil"}, &wire.Empty{}); err != nil {
		t.Fatal(err)
	}
	if e, ok, err := n.b.cfg.Authorized.Lookup(auth.Public(c1b.key)); err != nil || !ok || !e.Allows(auth.RoleConsumer) || e.Allows(auth.RoleServer) || e.Comment != "secondboxevil" {
		t.Fatalf("approved line: %+v %v %v", e, ok, err)
	}
	await(t, "four consumers", func() bool { return len(n.b.registry.own()) == 4 })
	// The approved key dialing as a server is not admitted: it becomes a request for that role.
	if _, err := auth.Dial(n.ctx, n.addr, c1b.key, n.known, auth.RoleServer); !errors.Is(err, auth.ErrPending) {
		t.Fatalf("the approved consumer key dialing as a server: %v", err)
	}
	await(t, "the server-role request", func() bool {
		srv.Call(wire.BridgeRequests, wire.Empty{}, &reqs)
		return len(reqs) == 1 && reqs[0].Role == "server" && reqs[0].Key == auth.Public(c1b.key)
	})
	if err := srv.Call(wire.BridgeDeny, wire.DenyArgs{ID: reqs[0].ID}, &wire.Empty{}); err != nil {
		t.Fatal(err)
	}

	// Two sessions at once take different consumers of chunk 1 (fewest sessions), and both run to their end. Tokens
	// that were asked for are given up; asking for them again is an error.
	a, err := start(srv, []int32{5}, 40)
	if err != nil {
		t.Fatal(err)
	}
	bb, err := start(srv, []int32{6}, 40)
	if err != nil {
		t.Fatal(err)
	}
	if a.path[0] == bb.path[0] || a.path[1] != bb.path[1] {
		t.Fatalf("two sessions at once on %v and %v: want different consumers of chunk 1", a.path, bb.path)
	}
	if err := a.read(41); err != nil || !slices.Equal(a.ids(), echo(5, 40)) {
		t.Fatalf("session a: %v, %v", a.ids(), err)
	}
	if err := bb.read(41); err != nil || !slices.Equal(bb.ids(), echo(6, 40)) {
		t.Fatalf("session b: %v, %v", bb.ids(), err)
	}
	if err := srv.Call(wire.BridgeNext, wire.NextArgs{Session: a.id, After: 3}, &wire.NextReply{}); err == nil {
		t.Fatal("asking again for tokens that were given up: want an error")
	}
	a.free()
	bb.free()
	await(t, "the consumers to be free again", func() bool {
		for _, c := range n.b.registry.own() {
			if c.sessions.Load() != 0 {
				return false
			}
		}
		return len(n.b.edges.m) == 0
	})

	// The only consumer of chunk 3 dies under a session: the session is lost, new ones find the split incomplete, and
	// a restart recovers without anything else restarting.
	long, err := start(srv, []int32{1}, 60000)
	if err != nil {
		t.Fatal(err)
	}
	if err := long.read(1); err != nil {
		t.Fatal(err)
	}
	c3.stop()
	n.awaitComplete(false)
	if err := long.read(60001); err != nil || long.end.Why != wire.WhyLost || !strings.HasPrefix(long.end.Err, wire.ErrSessionLost) {
		t.Fatalf("a session whose consumer died: %+v, %v", long.end, err)
	}
	if got := long.ids(); !slices.Equal(got, echo(1, len(got))) || len(got) >= 60000 {
		t.Fatalf("the lost session had %d tokens, right ones: %v", len(got), slices.Equal(got, echo(1, len(got))))
	}
	long.free()
	if _, err := start(srv, []int32{1}, 1); err == nil || !strings.HasPrefix(err.Error(), wire.ErrIncomplete) || !strings.Contains(err.Error(), "[16,24)") {
		t.Fatalf("new session with chunk 3 gone: %v", err)
	}
	n.startConsumer("c3", 16, 24)
	n.awaitComplete(true)
	if s := generate(t, srv, []int32{1}, 1); !slices.Equal(s.ids(), []int32{25}) {
		t.Fatalf("after the restart: %v", s.ids())
	}

	// pull fetches chunk 1 through the bridge from the consumer that serves files (c1, not c1b) and checks the hashes.
	out := filepath.Join(t.TempDir(), "chunk1")
	if err := hub.PullChunk(n.ctx, n.addr, n.key("laptop", auth.RolePull), n.known, 10*time.Second, e2eModel, 1, out, nil); err != nil {
		t.Fatal(err)
	}
	var want bytes.Buffer
	if _, err := img.WriteTo(&want); err != nil {
		t.Fatal(err)
	}
	for name, data := range map[string][]byte{"model.gguf": want.Bytes(), "config.json": []byte(`{"hidden_size":4}`)} {
		if got, err := os.ReadFile(filepath.Join(out, name)); err != nil || !bytes.Equal(got, data) {
			t.Fatalf("pulled %s: %d bytes, %v (want %d bytes)", name, len(got), err, len(data))
		}
	}
	if c := n.b.Composition(); len(c.Downloads) != 0 || len(c.Servers) != 1 || c.Models[0].Chunks[0].Layers != (wire.Range{Layer0: 0, Layer1: 8}) || len(c.Models[0].Chunks[0].Consumers) != 2 {
		t.Fatalf("composition after the pull: %+v", c)
	}

	// Everything above left its events, in order and without loss.
	var ev wire.EventsReply
	if err := srv.Call(wire.BridgeEvents, wire.EventsArgs{}, &ev); err != nil || ev.Lost {
		t.Fatalf("events: %v, lost %v", err, ev.Lost)
	}
	wantKinds := []string{wire.EvServerJoined, wire.EvConsumerJoined, wire.EvConsumerJoined, wire.EvConsumerJoined, wire.EvSplitComplete,
		wire.EvSessionStarted, wire.EvSessionEnded, wire.EvRequestPending, wire.EvRequestApproved, wire.EvConsumerJoined, wire.EvSessionStarted,
		wire.EvConsumerLeft, wire.EvSplitIncomplete, wire.EvConsumerJoined, wire.EvSplitComplete, wire.EvSessionStarted,
		wire.EvDownloadStarted, wire.EvDownloadDone}
	if got := kinds(ev.Events); !inOrder(got, wantKinds...) {
		t.Fatalf("events:\n got %v\nwant (in order) %v", got, wantKinds)
	}
	for i := 1; i < len(ev.Events); i++ {
		if ev.Events[i].Seq != ev.Events[i-1].Seq+1 {
			t.Fatalf("event seq %d after %d", ev.Events[i].Seq, ev.Events[i-1].Seq)
		}
	}
}

// One consumer with the whole model is a ring of one: the same tokens as three, and nothing crosses the bridge but
// the prompt and the tokens.
func TestRingOfOne(t *testing.T) {
	n := newNetwork(t)
	srv := n.server("server")
	n.startConsumer("all", 0, e2eLayers)
	n.awaitComplete(true)
	s := generate(t, srv, []int32{1, 2, 3}, 4)
	if !slices.Equal(s.ids(), echo(3, 4)) || len(s.path) != 1 || len(s.got[0].Hops) != 2 || len(s.got[1].Hops) != 1 {
		t.Fatalf("tokens %v, path %v, hops %+v", s.ids(), s.path, s.got[0].Hops)
	}
}

// A consumer at its session limit is routed around, and with none left the session is refused as busy. A server
// connection that closes takes its sessions with it.
func TestBusyAndOwnership(t *testing.T) {
	n := newNetwork(t)
	srv := n.server("server")
	n.startConsumer("all", 0, e2eLayers, maxSessions(1), slow(time.Millisecond))
	n.awaitComplete(true)
	hold, err := start(srv, []int32{1}, 60000)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := start(srv, []int32{1}, 1); err == nil || !strings.HasPrefix(err.Error(), wire.ErrBusy) {
		t.Fatalf("a second session on a consumer with room for one: %v", err)
	}
	other := n.server("server2")
	if err := other.Call(wire.BridgeNext, wire.NextArgs{Session: hold.id}, &wire.NextReply{}); err == nil {
		t.Fatal("another server asked for the session: want an error")
	}
	other.Call(wire.BridgeFree, hold.id, &wire.Empty{}) // not its session: nothing happens
	if err := hold.read(1); err != nil || len(hold.got) == 0 {
		t.Fatalf("the session after another server tried to free it: %v", err)
	}
	srv.Close()
	await(t, "the session to end with its server", func() bool {
		own := n.b.registry.own()
		return len(own) == 1 && own[0].sessions.Load() == 0 && len(n.b.sessions.all()) == 0
	})
	// The bridge unpins before the consumer finishes the slow pass and releases its slot.
	var s *session
	await(t, "the consumer to release the slot", func() bool {
		s, err = start(other, []int32{2}, 2)
		return err == nil || !strings.HasPrefix(err.Error(), wire.ErrBusy)
	})
	if err != nil {
		t.Fatal(err)
	}
	defer s.free()
	if err := s.read(3); err != nil || !slices.Equal(s.ids(), echo(2, 2)) {
		t.Fatalf("a session after the first one's server left: %v, %v", s.ids(), err)
	}
}

// A continue and a fresh session compete for the last slot on the second consumer.
func TestConcurrentLastSlot(t *testing.T) {
	n := newNetwork(t)
	n.startConsumer("a", 0, 12, keeps(2))
	n.startConsumer("b", 12, 24, keeps(2), maxSessions(1))
	n.awaitComplete(true)
	srv := n.server("server")
	kept, err := runOut(t, srv, 1, 0, []int32{1, 2}, nil, 2).keep()
	if err != nil || kept.End == 0 {
		t.Fatalf("keep: %+v, %v", kept, err)
	}
	var wg sync.WaitGroup
	var runs [2]*session
	var errs [2]error
	start := make(chan struct{})
	for i, at := range []int{kept.End, 0} {
		wg.Go(func() {
			<-start
			runs[i], errs[i] = runAt(srv, uint64(i+1), at, []int32{3}, nil, 1)
		})
	}
	close(start)
	wg.Wait()
	winner := 0
	if errs[0] != nil {
		winner = 1
	}
	if busy := errs[1-winner]; errs[winner] != nil || busy == nil || !strings.HasPrefix(busy.Error(), wire.ErrBusy) {
		t.Fatalf("continue: %v, fresh: %v; want one success and one busy", errs[0], errs[1])
	}
	runs[winner].free()
	if live, kept := n.counts(); !slices.Equal(live, []int{0, 0}) || !slices.Equal(kept, []int{0, 0}) {
		t.Errorf("after freeing the winner: sessions %v, kept %v", live, kept)
	}
}

// A seeder, a real consumer without an engine, dials in like any consumer and hosts nothing: a session finds the
// model incomplete, and pull fetches the chunk from it, byte for byte.
func TestSeedOnly(t *testing.T) {
	n := newNetwork(t)
	srv := n.server("server")
	dir := t.TempDir()
	img := n.image(dir)
	var want bytes.Buffer
	if _, err := img.WriteTo(&want); err != nil {
		t.Fatal(err)
	}
	seeder, err := cons.New(cons.Config{Info: echoInfo("seeder", 0, e2eLayers), Files: cons.NewFiles(dir, "model.gguf", img)})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(n.ctx)
	t.Cleanup(cancel)
	go seeder.Run(ctx, n.addr, n.key("seeder", auth.RoleConsumer), n.known)
	await(t, "the seeder", func() bool {
		m := n.b.Composition().Models
		return len(m) == 1 && len(m[0].Chunks) == 1 && len(m[0].Chunks[0].Consumers) == 1 && m[0].Chunks[0].Consumers[0].Seed
	})
	if _, err := start(srv, []int32{1, 2, 3}, 1); err == nil || !strings.HasPrefix(err.Error(), wire.ErrIncomplete) {
		t.Fatalf("a session with only a seeder: %v", err)
	}
	out := filepath.Join(t.TempDir(), "chunk1")
	if err := hub.PullChunk(n.ctx, n.addr, n.key("laptop", auth.RolePull), n.known, 10*time.Second, e2eModel, 1, out, nil); err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(filepath.Join(out, "model.gguf")); err != nil || !bytes.Equal(got, want.Bytes()) {
		t.Fatalf("pulled %d bytes, %v (want %d)", len(got), err, want.Len())
	}
}

// A consumer whose model differs from the one hosted under that id is told why it is refused.
func TestRefusal(t *testing.T) {
	n := newNetwork(t)
	n.startConsumer("c1", 0, 8)
	await(t, "the consumer", func() bool { return len(n.b.registry.own()) == 1 })
	inf := echoInfo("odd", 8, 16)
	inf.Hidden = 8
	conn, err := auth.Dial(n.ctx, n.addr, n.key("odd", auth.RoleConsumer), n.known, auth.RoleConsumer)
	if err != nil {
		t.Fatal(err)
	}
	odd, err := cons.New(cons.Config{Engine: &echoEngine{inf: inf}, Info: inf, MaxPos: 64})
	if err != nil {
		t.Fatal(err)
	}
	welcomed, err := odd.ServeConn(n.ctx, conn)
	if welcomed || err == nil || !strings.Contains(err.Error(), "different config") {
		t.Fatalf("a consumer of another model under the same id: welcomed %v, %v", welcomed, err)
	}
}

// A prompt of more tokens than one pass may carry reaches the first stage in one frame and goes through in passes.
func TestLongPrompt(t *testing.T) {
	n := newNetwork(t)
	srv := n.server("server")
	n.startConsumer("c1", 0, 12)
	n.startConsumer("c2", 12, 24)
	n.awaitComplete(true)
	prompt := make([]int32, wire.MaxT+500)
	prompt[len(prompt)-1] = 5
	s := generate(t, srv, prompt, 3)
	if !slices.Equal(s.ids(), echo(5, 3)) || s.end.Why != wire.WhyLength {
		t.Fatalf("tokens %v (want %v), ended %+v", s.ids(), echo(5, 3), s.end)
	}
	// 2298 passes of the test bridge's two tokens through two stages: the head reports the first 4096 of their hops.
	if hops := s.got[0].Hops; len(hops) != 4096 || hops[0].Pos != 0 || hops[4095].Pos != 4094 || hops[4095].Index != 1 {
		t.Errorf("the prompt's %d hops end with %+v", len(hops), hops[len(hops)-1])
	}
}

// Marks inside a pass are allowed when every stage of the path says it takes them.
func TestInnerFor(t *testing.T) {
	cur, old := &node{info: wire.Info{Encs: wire.Encs}}, &node{info: wire.Info{Encs: wire.Encs &^ (1 << wire.EncInner)}}
	for _, c := range []struct {
		path []*node
		want bool
	}{{[]*node{cur}, true}, {[]*node{cur, cur, cur}, true}, {[]*node{old}, false}, {[]*node{cur, old, cur}, false}, {[]*node{&node{}, cur}, false}} {
		if got := innerFor(c.path); got != c.want {
			t.Errorf("path %v: %v, want %v", c.path, got, c.want)
		}
	}
}

// A pass carries the bridge's setting, or as many rows as fit the frame of every stage that hands hidden states on, in
// the way that stage sends them: a path of one consumer hands on none. A stage built before the rows of a frame went
// by its encoding reads FP4, but no more rows of it than fit raw.
func TestPassFor(t *testing.T) {
	const hidden = 10240 // Flash-Next's floats a token: a frame holds 204 rows of them raw and 1379 in FP4
	old, cur := &node{info: wire.Info{Hidden: hidden}}, &node{info: wire.Info{Hidden: hidden, Encs: wire.Encs}}
	prev := &node{info: wire.Info{Hidden: hidden, Encs: wire.Encs &^ (1 << wire.EncRows)}}
	for _, c := range []struct {
		what string
		enc  uint8
		pass int
		path []*node
		want int
	}{
		{"one consumer", wire.EncFP4, 4096, []*node{cur}, 4096},
		{"one consumer older than the encodings", wire.EncFP4, 4096, []*node{old}, 4096},
		{"FP4 between consumers of this build", wire.EncFP4, 4096, []*node{cur, cur, cur}, 1379},
		{"a stage that reads no FP4", wire.EncFP4, 4096, []*node{cur, old, cur}, 204},
		{"a first stage that sends no FP4", wire.EncFP4, 4096, []*node{old, cur}, 204},
		{"a stage of the build before, which reads 204 rows", wire.EncFP4, 4096, []*node{cur, prev, cur}, 204},
		{"a first stage of the build before, which reads none", wire.EncFP4, 4096, []*node{prev, cur}, 1379},
		{"one consumer of the build before", wire.EncFP4, 1024, []*node{prev}, 1024},
		{"deflate, which may go raw", wire.EncDeflate, 4096, []*node{cur, cur}, 204},
		{"raw", wire.EncRaw, 4096, []*node{cur, cur}, 204},
		{"the setting, when it is less", wire.EncFP4, 128, []*node{cur, cur}, 128},
	} {
		if got := (&Bridge{cfg: Config{Enc: c.enc, Pass: c.pass}}).passFor(c.path); got != c.want {
			t.Errorf("%s: passes of %d tokens, want %d", c.what, got, c.want)
		}
	}
}

// A pass of more rows than a frame holds raw goes through stages that send each other FP4: 300 rows of Flash-Next's
// width are 12 MB raw and under 2 MB in FP4.
func TestWidePass(t *testing.T) {
	const hidden, rows = 10240, 300
	_, row := wire.Hidden(wire.EncFP4, make([]float32, hidden), hidden)
	n := newNetwork(t, func(c *Config) { c.Enc, c.Pass = wire.EncFP4, rows })
	srv := n.server("server")
	n.startConsumer("c1", 0, 12, wide(hidden))
	n.startConsumer("c2", 12, 24, wide(hidden))
	n.awaitComplete(true)
	prompt := make([]int32, rows)
	prompt[rows-1] = 5
	s := generate(t, srv, prompt, 2)
	if !slices.Equal(s.ids(), echo(5, 2)) {
		t.Fatalf("tokens %v, want %v", s.ids(), echo(5, 2))
	}
	if h := s.got[0].Hops; len(h) < 2 || h[1].T != rows || h[1].InBytes != rows*len(row) {
		t.Errorf("the prompt's hops %+v: want %d rows in %d bytes at the second stage", h, rows, rows*len(row))
	}
}

// The bridge's setting is how the stages of its sessions send each other hidden states: every hop carries that many
// bytes, and the tokens are those of raw ones. Deflating changes no value, and FP4 sends a row's largest value as it
// is, which here is the first, the one the echo engine reads. A stage that does not say it reads an encoding, as a
// consumer older than the encodings does not, is sent raw ones.
func TestEncodings(t *testing.T) {
	old, cur := &node{}, &node{info: wire.Info{Encs: wire.Encs}}
	for _, enc := range []uint8{wire.EncRaw, wire.EncDeflate, wire.EncFP4} {
		if b := (&Bridge{cfg: Config{Enc: enc}}); b.encFor(old) != wire.EncRaw || b.encFor(cur) != enc {
			t.Errorf("a bridge set to encoding %d sends an older consumer %d and one of this build %d", enc, b.encFor(old), b.encFor(cur))
		}
	}
	const hidden = 300
	_, row := wire.Hidden(wire.EncFP4, make([]float32, hidden), hidden)
	check := func(what string, s *session, enc uint8) {
		t.Helper()
		if !slices.Equal(s.ids(), echo(3, 6)) {
			t.Fatalf("%s: tokens %v, want %v", what, s.ids(), echo(3, 6))
		}
		hops := 0
		for _, tk := range s.got {
			for i, h := range tk.Hops {
				if h.Index == 0 {
					continue
				}
				hops++
				ok := h.InBytes == 4*hidden*h.T
				switch enc {
				case wire.EncDeflate:
					ok = h.InBytes > 0 && h.InBytes < 4*hidden*h.T
				case wire.EncFP4:
					ok = h.InBytes == len(row)*h.T
				}
				if !ok || h.InBytes != tk.Hops[i-1].OutBytes {
					t.Fatalf("%s: %d rows of %d floats came to stage %d in %d bytes, sent in %d (encoding %d; an FP4 row is %d)",
						what, h.T, hidden, h.Index, h.InBytes, tk.Hops[i-1].OutBytes, enc, len(row))
				}
			}
		}
		if hops != 2*(len(s.got)+1) { // two stages take hidden states: of the prompt's two passes, then of each step
			t.Errorf("%s: %d hops of hidden states for %d tokens", what, hops, len(s.got))
		}
	}
	for name, enc := range map[string]uint8{"deflate": wire.EncDeflate, "FP4": wire.EncFP4} {
		n := newNetwork(t, func(c *Config) { c.Enc = enc })
		srv := n.server("server")
		for i, c := range []string{"c1", "c2", "c3"} {
			n.startConsumer(c, 8*i, 8*i+8, wide(hidden))
		}
		n.awaitComplete(true)
		check("a session of a bridge set to "+name, generate(t, srv, []int32{1, 2, 3}, 6), enc)
	}
	// Across two bridges a session's home decides. Its setting reaches the other bridge's consumer in the Assign that
	// bridge passes on, and what that consumer reads reached the home with the other's registry.
	home := newNetwork(t, func(c *Config) { c.Enc = wire.EncFP4 })
	x := home.bridge("x")
	x.dials(home)
	home.startConsumer("c1", 0, 8, wide(hidden))
	x.startConsumer("c2", 8, 16, wide(hidden))
	home.startConsumer("c3", 16, 24, wide(hidden))
	srv, srvX := home.server("server"), x.server("server2")
	home.awaitComplete(true)
	x.awaitComplete(true)
	check("a session of the bridge set to FP4, through a consumer of its peer", generate(t, srv, []int32{1, 2, 3}, 6), wire.EncFP4)
	check("a session of the peer, which is set to nothing", generate(t, srvX, []int32{1, 2, 3}, 6), wire.EncRaw)
}

// Consumers with UDP link up directly when a session runs through them: its hidden states then skip the bridge, the
// tokens are those of the relay, and a link that dies mid-session costs neither a token nor a repeat.
func TestDirectLinks(t *testing.T) {
	n := newNetwork(t)
	srv := n.server("server")
	// 300 floats a row: a hidden state is more than one datagram, so it waits for its link's confirmation.
	c := []*proc{n.startConsumer("c1", 0, 8, direct, wide(300)), n.startConsumer("c2", 8, 16, direct, wide(300), slow(2*time.Millisecond)),
		n.startConsumer("c3", 16, 24, direct, wide(300))}
	n.awaitComplete(true)
	await(t, "the announcements", func() bool {
		for _, node := range n.b.registry.own() {
			if node.status().NAT != wire.NATDirect {
				return false
			}
		}
		return true
	})
	// directHops counts, over the tokens from the given one on, the hops that came over a link, by stage.
	directHops := func(s *session, from int) (direct [3]int, all int) {
		for _, tk := range s.got[from:] {
			all++
			for _, h := range tk.Hops {
				if h.Direct {
					direct[h.Index]++
				}
			}
		}
		return direct, all
	}
	// The first session asks for the links while its prompt goes through the relay; once they are up every hidden
	// state takes them. The head's token goes both ways at once, so some of those arrive through the bridge first.
	generate(t, srv, []int32{1, 2, 3}, 20)
	s := generate(t, srv, []int32{1, 2, 3}, 40)
	if !slices.Equal(s.ids(), echo(3, 40)) {
		t.Fatalf("tokens %v, want %v", s.ids(), echo(3, 40))
	}
	if d, all := directHops(s, 1); d[1] != all || d[2] != all || d[0] < all/2 {
		t.Errorf("of %d steps, the stages' frames came over a link %v times", all, d)
	}
	// The consumers tell the bridge their links' round trips every two seconds, and a direct hop then carries its link's.
	await(t, "a direct hop's round trip", func() bool {
		s := generate(t, srv, []int32{1, 2, 3}, 4)
		h := s.got[len(s.got)-1].Hops[1]
		return h.Direct && h.Ping > 0
	})
	// The middle consumer loses its socket mid-session: what was on its way over the links is sent again through the
	// bridge, and the rest goes there from the start.
	long, err := start(srv, []int32{1, 2, 3}, 120)
	if err != nil {
		t.Fatal(err)
	}
	if err := long.read(20); err != nil {
		t.Fatal(err)
	}
	c[1].c.CloseLinks()
	if err := long.read(121); err != nil || !slices.Equal(long.ids(), echo(3, 120)) || long.end.Why != wire.WhyLength {
		t.Fatalf("after the links of one consumer died: %v, ended %+v, tokens %v", err, long.end, long.ids())
	}
	long.free()
	if d, all := directHops(long, 100); d[1] != 0 || d[2] != 0 || d[0] < all/2 {
		t.Errorf("of the last %d steps, the stages' frames came over a link %v times: only the head's to the first stage should", all, d)
	}
}

// The routed experts' reports and their steering go from a server through the bridge to the engines of its own
// consumers: every consumer that says the model has such experts is listed, with its report or with why it has none,
// a steering reaches the one consumer it names and is answered with that one's report after it, and what cannot be
// steered is an ErrSteer that changes nothing. A pull client is not served either method.
func TestMoE(t *testing.T) {
	n := newNetwork(t)
	srv := n.server("server")
	n.startConsumer("c1", 0, 12)
	n.startConsumer("c2", 12, 24, plain)
	n.startConsumer("c2b", 12, 24, dense)
	n.awaitComplete(true)
	await(t, "three consumers", func() bool { return len(n.b.registry.own()) == 3 })
	reports := func() []wire.ConsumerMoE {
		t.Helper()
		var rep wire.MoEReply // a fresh one each time: gob leaves what a reply does not set as it was
		if err := srv.Call(wire.BridgeMoE, "", &rep); err != nil || rep.Model != e2eModel || len(rep.Consumers) != 2 {
			t.Fatalf("the reports: %+v, %v", rep, err)
		}
		return rep.Consumers
	}
	cs := reports()
	if c := cs[0]; c.Host == "" || c.Layers != (wire.Range{Layer1: 12}) || c.Err != "" || c.MoE == nil || c.MoE.Experts != e2eExperts ||
		len(c.MoE.Usage) != 12*e2eExperts || c.MoE.Bias != 0 {
		t.Fatalf("the first consumer's report: %+v", c)
	}
	if c := cs[1]; c.Layers != (wire.Range{Layer0: 12, Layer1: 24}) || c.MoE != nil || !strings.Contains(c.Err, "no routed experts") {
		t.Fatalf("the report of a consumer whose engine has no routed experts: %+v", c)
	}
	c1, c2 := cs[0].ID, cs[1].ID

	var got wire.ConsumerMoE
	st := wire.Steer{Bias: 0.5, Offsets: []wire.Offset{{Layer: 3, Expert: 1, Delta: -100}}}
	if err := srv.Call(wire.BridgeSteer, wire.SteerArgs{Consumer: c1, Steer: st}, &got); err != nil || got.ID != c1 || got.Layers != cs[0].Layers || got.MoE == nil ||
		got.MoE.Bias != 0.5 || !slices.Equal(got.MoE.Offsets, st.Offsets) {
		t.Fatalf("steering the first consumer: %+v, %v", got, err)
	}
	for name, a := range map[string]wire.SteerArgs{
		"a consumer that is not there":            {Consumer: "nobody", Steer: st},
		"a layer the consumer does not host":      {Consumer: c1, Steer: wire.Steer{Offsets: []wire.Offset{{Layer: 12, Expert: 1, Delta: 1}}}},
		"an expert the model does not have":       {Consumer: c1, Steer: wire.Steer{Offsets: []wire.Offset{{Layer: 3, Expert: e2eExperts, Delta: 1}}}},
		"an offset out of range":                  {Consumer: c1, Steer: wire.Steer{Offsets: []wire.Offset{{Layer: 3, Expert: 1, Delta: 101}}}},
		"a bias out of range":                     {Consumer: c1, Steer: wire.Steer{Bias: -1}},
		"a steering the engine refuses":           {Consumer: c1, Steer: wire.Steer{Bias: 13}},
		"an engine without routed experts":        {Consumer: c2, Steer: st},
		"a consumer that says the model is dense": {Consumer: denseID(n), Steer: st},
	} {
		if err := srv.Call(wire.BridgeSteer, a, &wire.ConsumerMoE{}); err == nil || !strings.HasPrefix(err.Error(), wire.ErrSteer) {
			t.Errorf("%s: %v, want an error starting with %q", name, err, wire.ErrSteer)
		}
	}
	if m := reports()[0].MoE; m == nil || m.Bias != 0.5 || !slices.Equal(m.Offsets, st.Offsets) {
		t.Errorf("after the refused steerings the first consumer reports %+v", m)
	}

	conn, err := auth.Dial(n.ctx, n.addr, n.key("puller", auth.RolePull), n.known, auth.RolePull)
	if err != nil {
		t.Fatal(err)
	}
	pull := rpc.NewClient(conn)
	defer pull.Close()
	for _, call := range []func() error{
		func() error { return pull.Call(wire.BridgeSteer, wire.SteerArgs{Consumer: c1}, &wire.ConsumerMoE{}) },
		func() error { return pull.Call(wire.BridgeMoE, "", &wire.MoEReply{}) },
	} {
		if err := call(); err == nil || !strings.Contains(err.Error(), "can't find") {
			t.Errorf("a pull client's call about the experts: %v, want the method not to be there", err)
		}
	}
}

// denseID is the id of the network's consumer that says the model has no routed experts.
func denseID(n *network) string {
	for _, c := range n.b.registry.own() {
		if c.info.Experts == 0 {
			return c.id
		}
	}
	n.t.Fatal("no consumer says the model is dense")
	return ""
}

// A kept session continues on its path from a mark or from its end, and gives the tokens of a session fed the whole of
// it: only the rest runs. While kept it holds its consumers' state without counting among their sessions. It goes when
// its server frees it, when a consumer of its path evicts its state or leaves, and a continue that a stage of its path
// has no room for frees it too. A sweep that looked before a continue does not free the session it took back.
func TestKeep(t *testing.T) {
	n := newNetwork(t)
	first := n.startConsumer("a", 0, 8, keeps(1))
	n.startConsumer("b", 8, 16, keeps(2), maxSessions(1))
	n.startConsumer("c", 16, 24, keeps(2))
	n.awaitComplete(true)
	srv := n.server("s")
	prompt := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
	fresh := func(id uint64, tokens []int32) []int32 {
		s := runOut(t, srv, id, 0, tokens, nil, 3)
		s.free()
		return s.ids()
	}

	s := runOut(t, srv, 100, 0, prompt, []int{6}, 3)
	rep, err := s.keep()
	if err != nil || rep.End != 12 || !slices.Equal(rep.Marks, []int{6}) {
		t.Fatalf("kept after the first run: %+v, %v", rep, err)
	}
	if live, kept := n.counts(); !slices.Equal(live, []int{0, 0, 0}) || !slices.Equal(kept, []int{1, 1, 1}) {
		t.Fatalf("while kept: sessions %v, kept %v", live, kept)
	}
	if _, err := runAt(srv, 100, 11, []int32{1}, nil, 1); err == nil {
		t.Fatal("a continue from neither a mark nor the end was taken")
	}

	rest := []int32{7, 7, 2}
	held := append(slices.Clone(prompt), s.ids()[:2]...)
	cont := runOut(t, srv, 100, 12, rest, nil, 3)
	if rep, err := cont.keep(); err != nil || rep.End != 17 || !slices.Equal(rep.Marks, []int{6}) {
		t.Fatalf("kept after the continue: %+v, %v", rep, err)
	}
	if want := fresh(101, append(held, rest...)); !slices.Equal(cont.ids(), want) {
		t.Errorf("continued from the end: %v, a fresh session: %v", cont.ids(), want)
	}
	if hops := cont.got[0].Hops; hops[0].Pos != 12 || hops[0].T != 2 || len(hops) != 6 {
		t.Errorf("the continue's prompt ran %+v, want only the rest, from 12 in passes of 2", hops)
	}

	r := n.b.sessions.get(100)
	r.mu.Lock()
	r.polled = time.Now().Add(-time.Hour) // as if its server forgot it
	r.mu.Unlock()
	looked := time.Now() // a sweep looks, finds it idle, and a continue takes it back before the sweep frees it
	other := []int32{8, 8, 8, 8, 8}
	cont2 := runOut(t, srv, 100, 6, other, nil, 3)
	if n.b.freeIdle(r, looked); n.b.sessions.get(100) != r {
		t.Fatal("a sweep freed a session a continue had taken back")
	}
	if _, err := cont2.keep(); err != nil {
		t.Fatal(err)
	}
	if want := fresh(102, append(slices.Clone(prompt[:6]), other...)); !slices.Equal(cont2.ids(), want) {
		t.Errorf("continued from the mark: %v, a fresh session: %v", cont2.ids(), want)
	}
	cont2.free()
	await(t, "the freed session's consumers", func() bool {
		live, kept := n.counts()
		return slices.Equal(live, []int{0, 0, 0}) && slices.Equal(kept, []int{0, 0, 0})
	})
	if _, err := runAt(srv, 100, 6, other, nil, 1); err == nil {
		t.Fatal("a continue of a freed session was taken")
	}

	// The first consumer keeps one session: keeping a second evicts the first's state, which frees that session.
	s1 := runOut(t, srv, 200, 0, prompt, nil, 2)
	if _, err := s1.keep(); err != nil {
		t.Fatal(err)
	}
	s2 := runOut(t, srv, 201, 0, prompt, nil, 2)
	if _, err := s2.keep(); err != nil {
		t.Fatal(err)
	}
	await(t, "the evicted session to go", func() bool { return n.b.sessions.get(200) == nil })

	// The second consumer has room for one session: a continue while it runs another is refused, and frees the kept one.
	busy, err := start(srv, []int32{1}, 1000)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := runAt(srv, 201, 11, []int32{9}, nil, 1); err == nil || !strings.Contains(err.Error(), wire.ErrBusy) {
		t.Fatalf("a continue through a stage at its session limit: %v", err)
	}
	if n.b.sessions.get(201) != nil {
		t.Fatal("the session whose continue failed is still kept")
	}
	busy.free()

	// A kept session goes with a consumer of its path.
	s3 := runOut(t, srv, 300, 0, prompt, nil, 2)
	if _, err := s3.keep(); err != nil {
		t.Fatal(err)
	}
	first.stop()
	await(t, "the session kept by a consumer that left to go", func() bool { return n.b.sessions.get(300) == nil })
}

// A mark inside a pass: the passes are not cut at it, every stage reports it, and a continue from it gives a fresh run's
// tokens.
func TestKeepInnerMark(t *testing.T) {
	n := newNetwork(t)
	n.startConsumer("a", 0, 8, keeps(1))
	n.startConsumer("b", 8, 16, keeps(1))
	n.startConsumer("c", 16, 24, keeps(1))
	n.awaitComplete(true)
	srv := n.server("s")
	prompt := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
	s := runOut(t, srv, 100, 0, prompt, []int{5}, 3)
	if hops := s.got[0].Hops; len(hops) != 15 || hops[6].Pos != 4 || hops[6].T != 2 {
		t.Errorf("the prompt ran %d hops, want five passes of 2 through three stages", len(hops))
	}
	if rep, err := s.keep(); err != nil || rep.End != 12 || !slices.Equal(rep.Marks, []int{5}) {
		t.Fatalf("kept: %+v, %v", rep, err)
	}
	other := []int32{8, 8, 8}
	cont := runOut(t, srv, 100, 5, other, nil, 3)
	fresh := runOut(t, srv, 101, 0, append(slices.Clone(prompt[:5]), other...), nil, 3)
	if !slices.Equal(cont.ids(), fresh.ids()) {
		t.Errorf("continued from the mark: %v, a fresh session: %v", cont.ids(), fresh.ids())
	}
	cont.free()
	fresh.free()
}

// TestWindows runs a ring of three whose stages all keep rows pending and whose head drafts: each token it samples
// goes round with its guesses of the next ones as one pass, and the session gives the tokens of a ring that sends one
// token a trip, whether the guesses are right or wrong, in fewer trips when some are right. Every stage folds every
// row it runs into what it hands on, so a row that ran a wrong guess would show in every token after it. Kept, the
// session's stages are all where its tokens end, and it continues from there as a fresh one fed all of them does. A
// stage that keeps no rows pending turns the guessing off for the path.
func TestWindows(t *testing.T) {
	prompt := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
	const maxNew = 26
	ring := func(d *echoDrafter, middle ...consumerOpt) (*network, *rpc.Client) {
		n := newNetwork(t, func(c *Config) { c.Pass = 4 })
		n.startConsumer("a", 0, 8, keeps(2), windows(4))
		n.startConsumer("b", 8, 16, append([]consumerOpt{keeps(2)}, middle...)...)
		if d == nil {
			n.startConsumer("c", 16, 24, keeps(2), windows(4))
		} else {
			n.startConsumer("c", 16, 24, keeps(2), drafts(3, d))
		}
		n.awaitComplete(true)
		return n, n.server("s")
	}
	_, srv := ring(nil, windows(4)) // every stage takes windows, and no head sends one
	plain := runOut(t, srv, 1, 0, prompt, nil, maxNew)
	want := plain.ids()
	truth := append(slices.Clone(prompt), want...)
	end := len(prompt) + maxNew - 1
	if rep, err := plain.keep(); err != nil || rep.End != end {
		t.Fatalf("kept without guesses: %+v, %v", rep, err)
	}
	rest := []int32{want[maxNew-1], 7, 7, 2}
	then := runOut(t, srv, 1, end, rest, nil, 3).ids()
	trips := func(s *session) (n int) { // passes of the first stage after the prompt's
		for _, tk := range s.got[1:] {
			for _, h := range tk.Hops {
				if h.Index == 0 {
					n++
				}
			}
		}
		return n
	}
	if n := trips(plain); n != maxNew-1 {
		t.Fatalf("%d trips for %d tokens without guesses", n, maxNew-1)
	}
	for _, c := range []struct {
		name  string
		wrong func(pos int) bool
		trips int
	}{
		{"every guess right", nil, 7},
		{"every guess wrong", func(int) bool { return true }, maxNew - 1},
		{"some wrong", func(pos int) bool { return pos%3 == 0 }, 0},
		{"others wrong", func(pos int) bool { return pos%5 == 2 || pos%7 == 1 }, 0},
	} {
		d := &echoDrafter{truth: truth, wrong: c.wrong}
		_, srv := ring(d, windows(4))
		s := runOut(t, srv, 1, 0, prompt, nil, maxNew)
		if !slices.Equal(s.ids(), want) {
			t.Errorf("%s: tokens %v, without guesses %v", c.name, s.ids(), want)
		}
		if n := trips(s); c.trips > 0 && n != c.trips || n >= maxNew || d.asked.Load() == 0 {
			t.Errorf("%s: %d trips after the prompt's, %d calls for guesses", c.name, n, d.asked.Load())
		}
		if rep, err := s.keep(); err != nil || rep.End != end {
			t.Fatalf("%s: kept: %+v, %v; its tokens end at %d", c.name, rep, err, end)
		}
		if cont := runOut(t, srv, 1, end, rest, nil, 3).ids(); !slices.Equal(cont, then) {
			t.Errorf("%s: continued from its end: %v, without guesses: %v", c.name, cont, then)
		}
	}
	d := &echoDrafter{truth: truth}
	_, srv = ring(d) // the middle stage keeps no rows pending
	if s := runOut(t, srv, 1, 0, prompt, nil, maxNew); !slices.Equal(s.ids(), want) || trips(s) != maxNew-1 || d.asked.Load() != 0 {
		t.Errorf("with a stage that keeps no rows pending: %d trips and %d calls for guesses; tokens %v, want %v", trips(s), d.asked.Load(), s.ids(), want)
	}
}
