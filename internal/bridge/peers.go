package bridge

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log"
	"net"
	"slices"
	"strings"
	"sync/atomic"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

const (
	gossipEvery  = 200 * time.Millisecond // how often a bridge looks whether its consumers changed, to tell its peers
	resendEvery  = 5 * time.Second        // and how often it tells them anyway, which mends whatever a peer missed
	redialPeer   = 2 * time.Second
	maxPeerNodes = 4096 // consumers one peer may tell of
)

// peer is another bridge this one peers with, over one connection, whichever of the two dialed it. Each tells the
// other of its own consumers, and a session of either may then run through both: the bridge whose server started it
// is its home, which plans and collects its tokens, and the other passes messages on to its consumers.
//
// Peering is trust: a bridge's users' prompts go to the consumers its peer admitted, and a peer's sessions run on the
// consumers this bridge admitted.
type peer struct {
	fp     string // its key's fingerprint, which starts its consumers' node ids
	key    string
	host   string
	addr   string
	conn   *wire.Conn
	dialed bool // by this bridge
	joined time.Time
	rtt    atomic.Int64 // the round trip of the connection, in nanoseconds; 0: not known

	sent   string // the snapshot it was last told, and when: gossip's alone
	sentAt time.Time
}

// owns reports whether a node id names one of the peer's own consumers, the only ones it may speak for.
func (p *peer) owns(id string) bool { return strings.HasPrefix(id, p.fp+":") }

// Peer keeps a connection to the bridge at addr for as long as ctx lasts: it dials, in the bridge role, and dials
// again whenever the connection ends. That bridge must admit this one's key as a bridge; its own key is pinned in the
// known file on first contact, like any bridge's.
func (b *Bridge) Peer(ctx context.Context, addr string) {
	for ctx.Err() == nil {
		c, err := auth.Redial(ctx, addr, b.cfg.Key, b.cfg.Known, auth.RoleBridge, redialPeer)
		if err != nil {
			return // ctx ended
		}
		id, ok := auth.Dialed(c)
		pub, err := auth.ParsePublic(id.Key)
		if !ok || err != nil || id.Key == auth.Public(b.cfg.Key) {
			log.Printf("not peering with %s: it has this bridge's own key (or none)", addr)
			c.Close()
			return
		}
		p := &peer{fp: auth.Fingerprint(pub), key: id.Key, host: id.Host, addr: addr, conn: wire.NewConn(c), dialed: true, joined: b.now()}
		stop := context.AfterFunc(ctx, func() { p.conn.Close(nil) })
		served := make(chan error, 1)
		go func() { served <- p.conn.Serve(func(m *wire.Msg) { b.fromPeer(p, m) }) }()
		hctx, cancel := context.WithTimeout(ctx, 10*time.Second)
		_, err = p.conn.Call(hctx, &wire.Msg{Hello: &wire.Hello{Proto: wire.Proto}})
		cancel()
		if err == nil && !b.adopt(p) {
			err = errors.New(wire.ErrTwin)
		}
		if err != nil {
			p.conn.Close(err)
		}
		err = cmp.Or(err, <-served)
		stop()
		b.leave(p)
		if ctx.Err() != nil {
			return
		}
		log.Printf("peer bridge %s (%s): %v", addr, p.fp, err)
		// The other bridge dialed too, and its connection is the one both keep: dial again once that one has ended.
		if twin := b.peerOf(p.fp); twin != nil && strings.Contains(err.Error(), wire.ErrTwin) {
			select {
			case <-twin.conn.Done():
			case <-ctx.Done():
				return
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(redialPeer):
		}
	}
}

// servePeer serves a bridge that dialed this one, until its connection ends.
func (b *Bridge) servePeer(c net.Conn, id auth.Peer) {
	wc := wire.NewConn(c)
	p := &peer{fp: id.Fingerprint(), key: id.Key, host: id.Host, addr: id.Addr, conn: wc, joined: b.now()}
	greeted := false
	err := wc.Serve(func(m *wire.Msg) {
		if greeted {
			b.fromPeer(p, m)
			return
		}
		switch h := m.Hello; {
		case h == nil || h.Info != nil:
			wc.Close(errors.New("the first message was not a bridge's hello"))
		case h.Proto != wire.Proto:
			wc.Goodbye(m, fmt.Errorf("this bridge speaks protocol %d, the peer %d", wire.Proto, h.Proto))
		case !b.adopt(p):
			wc.Goodbye(m, errors.New(wire.ErrTwin+": this bridge dialed that one too, and both keep that connection"))
		default:
			greeted = true
			wc.Reply(m, &wire.Msg{Welcome: &wire.Welcome{Node: b.fp}}, nil)
		}
	})
	b.leave(p)
	if greeted {
		log.Printf("peer bridge %s@%s (%s) left: %v", id.Role, id.Host, p.fp, err)
	}
}

// adopt makes p the connection to its bridge, or refuses it. Of two connections between two bridges that dialed each
// other, both keep the one that the bridge with the lower fingerprint dialed; a new connection of the same direction
// as the old one replaces it (the peer came back before its old connection was given up).
func (b *Bridge) adopt(p *peer) bool {
	b.peersMu.Lock()
	old := b.peers[p.fp]
	if old != nil && old.dialed != p.dialed && p.dialed != (b.fp < p.fp) {
		b.peersMu.Unlock()
		return false
	}
	b.peers[p.fp] = p
	b.peersMu.Unlock()
	go ping(p.conn, &p.rtt) // so that it has a round trip before the next tick
	if old != nil {
		old.conn.Close(errors.New("replaced by another connection to the same bridge"))
		b.forget(old) // now, so that the consumers p tells of do not meet their old selves
	}
	log.Printf("peering with bridge %s (%s at %s)", p.fp, p.host, p.addr)
	return true
}

// leave ends a peer's connection for this bridge: the peer's consumers are gone, and so are its sessions here.
func (b *Bridge) leave(p *peer) {
	b.peersMu.Lock()
	if b.peers[p.fp] == p {
		delete(b.peers, p.fp)
	}
	b.peersMu.Unlock()
	b.forget(p)
}

// forget drops what came over a peer's connection: its consumers, with which the sessions through them are lost, and
// the sessions it ran on this bridge's consumers, which end.
func (b *Bridge) forget(p *peer) {
	for _, n := range b.registry.of(p) {
		b.registry.drop(n, "its bridge left", nil)
	}
	for session, nodes := range b.edges.homed(p) {
		for _, n := range nodes {
			n.conn.Send(&wire.Msg{End: &wire.End{Session: session, Why: "its bridge left"}})
		}
	}
}

func (b *Bridge) peerOf(fp string) *peer {
	b.peersMu.Lock()
	defer b.peersMu.Unlock()
	return b.peers[fp]
}

func (b *Bridge) peerList() []*peer {
	b.peersMu.Lock()
	defer b.peersMu.Unlock()
	out := make([]*peer, 0, len(b.peers))
	for _, p := range b.peers {
		out = append(out, p)
	}
	slices.SortFunc(out, func(x, y *peer) int { return strings.Compare(x.fp, y.fp) })
	return out
}

// gossip tells every peer of this bridge's own consumers: when they changed, and every few seconds anyway. Nothing
// heard from one peer is told to another, so a bridge only ever speaks for the consumers it admitted itself.
func (b *Bridge) gossip(ctx context.Context) {
	t := time.NewTicker(gossipEvery)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		peers := b.peerList()
		if len(peers) == 0 {
			continue
		}
		reg := &wire.Registry{}
		var sig strings.Builder
		for _, n := range b.registry.own() {
			info := n.info
			info.Addr = "" // where a consumer connects from is its bridge's business
			// The round trips are no part of the signature: they change all the time, and go out with the next snapshot.
			nd := wire.Node{Info: info, Sessions: int(n.sessions.Load()), Kept: int(n.kept.Load()), Joined: n.joined, Announce: n.announced(),
				RTT: time.Duration(n.rtt.Load()), Links: n.linked()}
			reg.Nodes = append(reg.Nodes, nd)
			fmt.Fprintf(&sig, "%s %d %d %+v\n", n.id, nd.Sessions, nd.Kept, nd.Announce)
		}
		for _, p := range peers {
			if s := sig.String(); s != p.sent || time.Since(p.sentAt) >= resendEvery {
				p.sent, p.sentAt = s, time.Now()
				p.conn.Send(&wire.Msg{Registry: reg})
			}
		}
	}
}

// fromPeer takes one message of a peer bridge. It runs between two reads of the connection and never waits.
func (b *Bridge) fromPeer(p *peer, m *wire.Msg) {
	if b.peerOf(p.fp) != p {
		return // not adopted (yet): what it missed, it is told again
	}
	switch {
	case m.Registry != nil:
		b.registry.sync(p, m.Registry.Nodes, b.now())
	case m.To != "":
		b.toNode(p, m)
	case m.From != "": // from one of its consumers, about a session of this bridge
		if n := b.registry.get(m.From); n != nil && n.peer == p {
			n.touch(b.now())
			b.fromStage(n, m)
		}
	}
}

// toNode takes what a peer sent for a consumer. For one of this bridge's own, the peer may assign it to its sessions,
// also to one that starts as a copy of another of the peer's sessions there, continue those it keeps, have it keep them
// or end them, ask it for direct links, and send it the frames of the stage before it. A frame for a consumer of another
// peer is passed on when its session is this bridge's own: two bridges that do not peer with each other reach one
// another through the session's home.
func (b *Bridge) toNode(p *peer, m *wire.Msg) {
	n := b.registry.get(m.To)
	if n == nil {
		return
	}
	if r := m.Relay; r != nil {
		home, known := b.edges.home(r.Session)
		edge := b.edges.has(r.Session, m.From, m.To)
		switch {
		case !known:
		case n.local() && home == p && (edge || m.From == "" && b.edges.stage(r.Session, n)): // from the session's home, the prompt too
			b.pass(n, m.From, r)
		case n.local() && edge && p.owns(m.From): // from the stage before, a consumer of the peer's
			b.pass(n, m.From, r)
		case !n.local() && n.peer != p && home == nil && edge && p.owns(m.From): // between two peers, for a session of this bridge
			b.pass(n, m.From, r)
		}
		return
	}
	if !n.local() {
		return
	}
	switch {
	case m.Assign != nil:
		a := *m.Assign
		a.Home = p.fp
		if a.From > 0 && (a.From == a.Session || !b.edges.source(a.From, p, n)) { // checked before learn, which counts the new session
			p.conn.Send(&wire.Msg{From: n.id, Assigned: &wire.Assigned{Session: a.Session, Err: "not a stage of the session to copy"}})
		} else if b.edges.learn(a.Session, p, n, a.Pred, a.Succ) {
			n.conn.Send(&wire.Msg{Assign: &a})
		}
	case m.End != nil:
		if b.edges.end(m.End.Session, p, n) {
			n.conn.Send(&wire.Msg{End: m.End})
		}
	case m.Keep != nil:
		if b.edges.keep(m.Keep.Session, p, n) {
			n.conn.Send(&wire.Msg{Keep: m.Keep})
		} else { // its home hears at once that there is nothing to keep here
			p.conn.Send(&wire.Msg{From: n.id, Kept: &wire.Kept{Session: m.Keep.Session, Err: "not a stage of the session"}})
		}
	case m.Link != nil:
		n.conn.Send(&wire.Msg{Link: m.Link})
	}
}
