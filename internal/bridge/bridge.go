// Package bridge is the meeting point of a network: it admits consumers, servers, pull clients and peer bridges on
// one TLS port, and pages in a browser on a WebSocket port (ws.go), groups consumers by model and layer range, pins
// each session to one consumer per range and has them run it among themselves, relays the frames of stages that have
// no direct link, collects each session's tokens for its server, relays chunk downloads, keeps pending connection
// requests for the operator to approve, and records events.
package bridge

import (
	"cmp"
	"context"
	"crypto/ed25519"
	"errors"
	"fmt"
	"log"
	"net"
	"net/rpc"
	"net/rpc/jsonrpc"
	"os"
	"sync"
	"sync/atomic"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

// Config configures a Bridge; zero fields take the defaults noted.
type Config struct {
	Key                ed25519.PrivateKey
	Authorized         *auth.Authorized
	Known              string        // the file that pins the keys of the bridges this one dials as a peer
	Pass               int           // prompt tokens per pass through the pipeline (1024); fewer where a stage's frame holds fewer rows (passFor)
	Enc                uint8         // how the stages of its sessions send each other hidden states (wire.EncRaw; cmd/bridge asks for EncFP4)
	Ahead              int           // passes of a prompt under way at once on a path of several stages (0: as many as it has stages; 1: one, each started by the head's next), wire.MaxAhead at most (aheadFor)
	MaxHandshakes      int           // concurrent admissions (32)
	MaxHandshakesPerIP int           // concurrent admissions from one address (4)
	MaxRequests        int           // pending connection requests kept (64)
	RequestTTL         time.Duration // a request lives this long past its peer's last retry (30 s)
	DenyFor            time.Duration // a denied key is refused for this long (10 min)
	Stall              time.Duration // a session without a token or a pass of its prompt for this long is lost (2 min)
	SessionIdle        time.Duration // a session its server stopped asking for is ended after this (10 min)
	ReadTimeout        time.Duration // one piece of a file from a consumer (2 min)
	MaxDownloads       int           // downloads in flight (8)
	HandshakeTimeout   time.Duration // TLS handshake plus verdict (auth.HandshakeTimeout)
	Now                func() time.Time
}

func (c *Config) defaults() {
	def := func(v *int, d int) {
		if *v <= 0 {
			*v = d
		}
	}
	dur := func(v *time.Duration, d time.Duration) {
		if *v <= 0 {
			*v = d
		}
	}
	def(&c.Pass, 1024)
	def(&c.MaxHandshakes, 32)
	def(&c.MaxHandshakesPerIP, 4)
	def(&c.MaxRequests, 64)
	def(&c.MaxDownloads, 8)
	dur(&c.RequestTTL, 30*time.Second)
	dur(&c.DenyFor, 10*time.Minute)
	dur(&c.Stall, 2*time.Minute)
	dur(&c.SessionIdle, 10*time.Minute)
	dur(&c.ReadTimeout, 2*time.Minute)
	if c.Now == nil {
		c.Now = time.Now
	}
}

// Bridge is one bridge process's state.
type Bridge struct {
	cfg       Config
	now       func() time.Time
	fp        string // its key's fingerprint
	events    *events
	registry  *registry
	sessions  *sessions
	edges     *edges
	requests  *requests
	downloads *downloads
	admitter  *auth.Admitter
	started   time.Time
	slots     chan struct{}
	ipMu      sync.Mutex
	perIP     map[string]int
	clientsMu sync.Mutex
	clients   map[uint64]wire.PeerInfo // servers and pull clients, by connection
	peersMu   sync.Mutex
	peers     map[string]*peer // the bridges it peers with, by fingerprint
	connSeq   atomic.Uint64
}

// New builds a Bridge from cfg (Key and Authorized are required).
func New(cfg Config) (*Bridge, error) {
	if cfg.Key == nil || cfg.Authorized == nil {
		return nil, errors.New("bridge: Key and Authorized are required")
	}
	if cfg.Enc > wire.EncFP4 {
		return nil, fmt.Errorf("bridge: no encoding %d of hidden states", cfg.Enc)
	}
	cfg.defaults()
	cfg.Pass = min(cfg.Pass, wire.MaxT)
	b := &Bridge{cfg: cfg, now: cfg.Now, started: cfg.Now(), fp: auth.Fingerprint(cfg.Key.Public().(ed25519.PublicKey)),
		slots: make(chan struct{}, cfg.MaxHandshakes), perIP: map[string]int{}, clients: map[uint64]wire.PeerInfo{}, peers: map[string]*peer{},
		sessions: &sessions{m: map[uint64]*run{}}, edges: &edges{m: map[uint64]*sessEdges{}}}
	b.events = newEvents(b.now)
	b.registry = newRegistry(b.fp, b.events, b.now)
	b.registry.onDrop = func(n *node) {
		b.lose(n)
		b.edges.gone(n)
		b.downloads.expire(0, n)
	}
	b.requests = newRequests(cfg.MaxRequests, cfg.RequestTTL, cfg.DenyFor, b.now, b.events)
	b.downloads = newDownloads(cfg.MaxDownloads, b.registry, b.events, b.now, &b.cfg)
	b.admitter = &auth.Admitter{Key: cfg.Key, Decide: b.decide, Timeout: cfg.HandshakeTimeout}
	return b, nil
}

// decide is the admission policy for a peer that is not the bridge host itself: a denied key is refused, a listed
// key gets in for the roles its line grants, anything else becomes a pending connection request.
func (b *Bridge) decide(p auth.Peer) auth.Verdict {
	e, ok, err := b.cfg.Authorized.Lookup(p.Key)
	if err != nil {
		log.Printf("%s: %v", p.Addr, err)
		return auth.Refused
	}
	if ok {
		if e.Allows(p.Role) {
			return auth.Admitted
		}
		log.Printf("%s: key %s is listed without the %s role; recording a request for it", p.Addr, p.Fingerprint(), p.Role)
	}
	return b.requests.touch(p) // Approve adds the role
}

// Serve admits peers on ln until ctx ends. The accept loop never blocks on a peer: each connection is admitted in
// its own goroutine behind the handshake limits, and a connection that finds them full is closed at once (the peer
// retries in 2 s).
func (b *Bridge) Serve(ctx context.Context, ln net.Listener) error {
	stop := context.AfterFunc(ctx, func() { ln.Close() })
	defer stop()
	go b.tick(ctx)
	go b.gossip(ctx)
	for {
		conn, err := ln.Accept()
		if err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			log.Printf("accept: %v", err)
			time.Sleep(50 * time.Millisecond)
			continue
		}
		ip := hostOf(conn.RemoteAddr().String())
		if !b.acquire(ip) {
			conn.Close()
			continue
		}
		go b.admit(ctx, conn, ip)
	}
}

func hostOf(addr string) string {
	h, _, err := net.SplitHostPort(addr)
	if err != nil {
		return addr
	}
	return h
}

// acquire takes a handshake slot for ip, or reports that the limits are full.
func (b *Bridge) acquire(ip string) bool {
	b.ipMu.Lock()
	defer b.ipMu.Unlock()
	if b.perIP[ip] >= b.cfg.MaxHandshakesPerIP {
		return false
	}
	select {
	case b.slots <- struct{}{}:
	default:
		return false
	}
	b.perIP[ip]++
	return true
}

func (b *Bridge) release(ip string) {
	b.ipMu.Lock()
	if b.perIP[ip] <= 1 {
		delete(b.perIP, ip)
	} else {
		b.perIP[ip]--
	}
	<-b.slots
	b.ipMu.Unlock()
}

// admit runs one peer's admission and then serves it according to its role. A long-lived connection holds no
// handshake slot.
func (b *Bridge) admit(ctx context.Context, conn net.Conn, ip string) {
	c, peer, err := b.admitter.Admit(conn)
	b.release(ip)
	if err != nil {
		if !errors.Is(err, auth.ErrPending) {
			log.Printf("%v", err)
		}
		return
	}
	b.serve(ctx, c, peer, false)
}

// serve serves an admitted peer by its role until its connection ends. A browser's connection (admitWS) carries JSON,
// every other one gob.
func (b *Bridge) serve(ctx context.Context, c net.Conn, peer auth.Peer, browser bool) {
	log.Printf("%s: admitted %s@%s (%s)", peer.Addr, peer.Role, peer.Host, peer.Fingerprint())
	stop := context.AfterFunc(ctx, func() { c.Close() })
	defer stop()
	switch {
	case peer.Role == auth.RoleBridge:
		b.servePeer(c, peer)
	case peer.Role != auth.RoleConsumer:
		b.serveClient(ctx, c, peer, browser)
	case browser:
		b.serveConsumer(wire.NewJSONConn(c), peer, true)
	default:
		b.serveConsumer(wire.NewConn(c), peer, false)
	}
}

// serveConsumer serves one of the bridge's own consumers until its connection ends. Its first message says what it
// hosts; the answer is its node id, or why the bridge will not have it. A browser has no socket for direct links:
// what one says of a socket is dropped, since its peers would send their probes there.
func (b *Bridge) serveConsumer(wc *wire.Conn, peer auth.Peer, browser bool) {
	var n *node
	var why error // the bridge turned it away
	err := wc.Serve(func(m *wire.Msg) {
		if n != nil {
			if browser {
				m.Announce, m.Links = nil, nil
			}
			b.fromConsumer(n, m)
			return
		}
		h := m.Hello
		switch {
		case h == nil || h.Info == nil:
			why = errors.New("the first message was not a consumer's hello")
			wc.Close(why)
			return
		case h.Proto != wire.Proto:
			why = fmt.Errorf("this bridge speaks protocol %d, the consumer %d", wire.Proto, h.Proto)
			wc.Goodbye(m, why)
			return
		}
		info := *h.Info
		info.ID, info.Key, info.Addr, info.Host = peer.Fingerprint(), peer.Key, peer.Addr, peer.Host // the certificate's host, sanitized
		joined, err := b.registry.join(wc, info)
		if err != nil {
			why = err
			wc.Goodbye(m, err)
			return
		}
		n = joined
		wc.Reply(m, &wire.Msg{Welcome: &wire.Welcome{Node: n.id}}, nil)
		go ping(wc, &n.rtt) // so that it has a round trip before the next tick
		log.Printf("consumer %s (%s@%s): model %q layers %s of %d embed=%v head=%v seed=%v", n.id, peer.Role, info.Host, info.Model, info.Layers, info.NLayers, info.HasEmbed, info.HasHead, info.Seed)
	})
	if n == nil { // also a hello that could not be read, which the author of a page looks for here
		log.Printf("%s: %s@%s did not join: %v", peer.Addr, peer.Role, peer.Host, cmp.Or(why, err))
		return
	}
	b.registry.drop(n, "connection closed", err)
}

// fromConsumer takes one message of one of the bridge's own consumers. It runs between two reads of the connection
// and never waits. What belongs to a session that a peer bridge runs goes on to that bridge, under the consumer's
// name; the rest is this bridge's own business.
func (b *Bridge) fromConsumer(n *node, m *wire.Msg) {
	n.touch(b.now())
	var session uint64
	switch {
	case m.Relay != nil:
		b.relay(n, m)
		return
	case m.Announce != nil:
		if err := checkAnnounce(m.Announce, n.info.Addr); err != nil {
			log.Printf("consumer %s: no direct links: it announced %v", n.id, err)
			m.Announce = nil
		}
		n.mu.Lock()
		n.announce = m.Announce
		n.mu.Unlock()
		return
	case m.Links != nil:
		if len(m.Links.RTT) <= maxLinks {
			n.mu.Lock()
			n.links = m.Links.RTT
			n.mu.Unlock()
		}
		return
	case m.Token != nil:
		session = m.Token.Session
	case m.Assigned != nil:
		session = m.Assigned.Session
	case m.Kept != nil:
		session = m.Kept.Session
	case m.Progress != nil:
		session = m.Progress.Session
	case m.Fail != nil:
		session = m.Fail.Session
	default:
		return
	}
	if home, known := b.edges.home(session); !known {
		return
	} else if home != nil {
		m.From = n.id
		home.conn.Send(m)
		return
	}
	b.fromStage(n, m)
}

// fromStage takes what a stage of one of this bridge's own sessions reports.
func (b *Bridge) fromStage(n *node, m *wire.Msg) {
	switch {
	case m.Token != nil:
		b.token(n, m.Token)
	case m.Assigned != nil:
		b.assigned(n, m.Assigned)
	case m.Kept != nil:
		b.keptBy(n, m.Kept)
	case m.Progress != nil:
		b.passed(n, m.Progress)
	case m.Fail != nil:
		switch r := b.sessions.get(m.Fail.Session); {
		case r == nil || !contains(r.path, n):
		case r.isKept(): // its state went from that stage
			b.free(r.id)
		case m.Fail.Lost: // a bridge on the way had no room for one of its frames: a new session may fare better
			b.finish(r, wire.WhyLost, m.Fail.Err)
		default:
			b.finish(r, wire.WhyFailed, fmt.Sprintf("consumer %s (layers %s): %s", n.id, n.info.Layers, m.Fail.Err))
		}
	}
}

// serveClient serves the Bridge service to a server, pull or app connection until it closes, and then ends what the
// connection had going. Each role has its part of the service; a browser speaks it as JSON-RPC.
func (b *Bridge) serveClient(ctx context.Context, c net.Conn, peer auth.Peer, browser bool) {
	id := b.connSeq.Add(1)
	info := wire.PeerInfo{ID: peer.Fingerprint(), Key: peer.Key, Host: peer.Host, Addr: peer.Addr, Role: string(peer.Role), Joined: b.now()}
	b.clientsMu.Lock()
	b.clients[id] = info
	b.clientsMu.Unlock()
	b.events.add(wire.Event{Kind: wire.EvServerJoined, Key: peer.Key, Host: peer.Host, Role: string(peer.Role)})
	cctx, cancel := context.WithCancel(ctx)
	srv := rpc.NewServer()
	cl := &client{b, peer, id, cctx}
	var api any = &serverAPI{cl, sessionAPI{cl}, pullAPI{cl}}
	switch peer.Role {
	case auth.RolePull:
		api = &pullAPI{cl}
	case auth.RoleApp:
		api = &sessionAPI{cl}
	}
	if err := srv.RegisterName("Bridge", api); err != nil {
		panic(err) // the service's method set is fixed, so this is a bug
	}
	if browser {
		srv.ServeCodec(jsonrpc.NewServerCodec(c))
	} else {
		srv.ServeConn(c)
	}
	cancel()
	b.clientsMu.Lock()
	delete(b.clients, id)
	b.clientsMu.Unlock()
	b.freeOwned(id)
	b.downloads.expire(id, nil)
	b.events.add(wire.Event{Kind: wire.EvServerLeft, Key: peer.Key, Host: peer.Host, Role: string(peer.Role)})
}

const (
	pingTimeout = 4 * time.Second // for a connection to answer a probe: under tick's period, so probes never pile up
	maxLinks    = 64              // direct links a consumer may report
)

// ping measures the round trip of a connection into rtt: 0 when the other end did not answer in time (an older
// binary, or a connection too busy to say).
func ping(c *wire.Conn, rtt *atomic.Int64) {
	ctx, cancel := context.WithTimeout(context.Background(), pingTimeout)
	defer cancel()
	d, _ := c.Ping(ctx)
	rtt.Store(int64(d))
}

// tick runs the periodic chores: request expiry, stalled and abandoned sessions, idle downloads, and a probe of every
// connection to one of the bridge's own consumers and to a peer bridge, each in a goroutine of its own, since a
// connection may take the whole timeout to not answer.
func (b *Bridge) tick(ctx context.Context) {
	t := time.NewTicker(5 * time.Second)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		b.requests.prune()
		b.sweep()
		b.downloads.expire(0, nil)
		for _, n := range b.registry.own() {
			go ping(n.conn, &n.rtt)
		}
		for _, p := range b.peerList() {
			go ping(p.conn, &p.rtt)
		}
	}
}

// Composition snapshots everything the bridge knows of the network.
func (b *Bridge) Composition() wire.Composition {
	host, _ := os.Hostname()
	comp := wire.Composition{
		Bridge:    wire.PeerInfo{ID: b.fp, Key: auth.Public(b.cfg.Key), Host: auth.SanitizeName(host), Role: "bridge", Joined: b.started},
		Peers:     []wire.PeerInfo{},
		Models:    b.registry.composition(),
		Servers:   []wire.PeerInfo{},
		Pulls:     []wire.PeerInfo{},
		Downloads: b.downloads.list(),
	}
	b.clientsMu.Lock()
	for _, p := range b.clients {
		if p.Role == string(auth.RolePull) {
			comp.Pulls = append(comp.Pulls, p)
		} else {
			comp.Servers = append(comp.Servers, p)
		}
	}
	b.clientsMu.Unlock()
	for _, p := range b.peerList() {
		comp.Peers = append(comp.Peers, wire.PeerInfo{ID: p.fp, Key: p.key, Host: p.host, Addr: p.addr, Role: string(auth.RoleBridge), Joined: p.joined,
			RTT: time.Duration(p.rtt.Load())})
	}
	return comp
}
