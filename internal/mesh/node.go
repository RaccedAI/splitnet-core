// Package mesh gives a consumer direct links to other consumers. A Node is one UDP socket: it learns the address
// others can reach it at (STUN from its bridge, or a port mapping from its NAT), makes the links its bridge asks for
// (a dial, or a hole punched from both sides), seals every datagram for the peer's key, and carries messages of up to
// MaxMsg bytes over a link, repairing what the network lost. What a link cannot carry, or its peer does not confirm
// in time, the node's user sends through the bridges instead.
package mesh

import (
	"context"
	"crypto/ecdh"
	"crypto/rand"
	"errors"
	"log"
	"net"
	"net/netip"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"splitmeshai/internal/wire"
)

const (
	BlockLen  = 1 << 10              // payload of one data datagram: with its 43 bytes of headers, well under any path's MTU
	MaxBlocks = 64                   // blocks of one message, all sent at once
	MaxMsg    = BlockLen * MaxBlocks // the largest message a link carries

	// KeepAlive is how often to call Announce again.
	KeepAlive = 20 * time.Second

	maxIncoming = 64        // messages a link receives at once
	mapLifetime = time.Hour // the port mapping asked of a NAT, renewed at half of what it grants

	// primeTTL is the TTL of a hole punch's first probes, its primers: past this host's NAT, then gone at the next
	// router. They open this end's NAT toward the peer without reaching the peer's. On NATs like those of vast.ai's
	// Docker hosts, a probe that reaches a NAT before its own end sent anything to the prober leaves a record there
	// that sends that end's probes out of another port, which the prober's NAT drops, for as long as the prober keeps
	// probing. Primers go out for primeFor, longer than the two ends hear of the link apart: about half the difference
	// of their round trips to the bridge.
	// ponytail: one TTL for every path; a second NAT on the way (Docker behind a home router) is not primed, and a peer
	// whose host shares this one's network segment still gets the primers. Finding the TTL per path (meshpocai's ICMP
	// watcher, which needs root) is the way up.
	primeTTL = 2
)

// Timing, as variables so the tests can shorten it.
var (
	tick        = 5 * time.Millisecond   // how often the links are looked after
	probeFast   = 50 * time.Millisecond  // between probes while a link is being made
	primeFor    = 500 * time.Millisecond // a hole punch's probes are primers this long, or until the peer is heard
	punchWindow = 5 * time.Second        // a link not made by then has failed, until it is asked for again
	retryAfter  = 30 * time.Second       // and then only when the last try is this old
	aliveEvery  = 2 * time.Second        // a link that sent nothing for this long says it is still there
	deadAfter   = 7 * time.Second        // nothing heard for this long: the link is lost
	linkIdle    = time.Minute            // a link no session needed for this long is closed
	askAfter    = 15 * time.Millisecond  // a message with blocks missing asks for them this long after the latest came
	msgTTL      = 2 * time.Second        // an incoming message not complete by then is dropped
	firstWait   = 250 * time.Millisecond // how long a link's first message may take to be confirmed
	minWait     = 60 * time.Millisecond  // and the least any later one may: four smoothed round trips otherwise
	mapRetry    = 10 * time.Minute       // a NAT that granted no port mapping is asked again after this
)

var (
	// ErrNoLink says there is no link to the peer that could carry the message: none is up, or the message is too large.
	ErrNoLink = errors.New("mesh: no link to that peer that could carry it")
	// ErrTimeout says the peer did not confirm the message in time. It may have arrived all the same.
	ErrTimeout = errors.New("mesh: the peer did not confirm the message in time")
)

// Stats counts what a node's links did with the messages handed to them.
type Stats struct {
	Sent     int64 // messages sent over a link
	Repaired int64 // of them, those the peer asked blocks of again
	Missed   int64 // of them, those not confirmed in time
}

// Node is one UDP socket and the links made over it.
type Node struct {
	sock    *net.UDPConn
	priv    *ecdh.PrivateKey
	recv    func(peer string, msg []byte)
	write   func(b []byte, to netip.AddrPort) // the socket's write
	prime   func(b []byte, to netip.AddrPort) // and one with primeTTL
	kind    string                            // tests: the kind to announce whatever the addresses say
	done    chan struct{}
	once    sync.Once
	running sync.WaitGroup

	sent, repaired, missed atomic.Int64

	mu    sync.Mutex
	links map[string]*link
	byTag map[[tagLen]byte]*link
	stun  map[[12]byte]chan netip.AddrPort // binding requests awaiting their answer
	seq   uint32                           // of the last message sent, over any link: a link made anew never reuses one
	pm    struct {                         // the NAT's port mapping
		ext  netip.AddrPort // the mapped address, when one was granted
		next time.Time      // when to ask (again)
		said bool           // the refusal was logged
	}
}

// Listen opens the node's socket at addr (":0" for any port) and starts it. recv gets every message a link delivers,
// with the peer it came from; it runs on the node's reader and must not block.
func Listen(addr string, recv func(peer string, msg []byte)) (*Node, error) {
	return listen(addr, recv, nil)
}

// listen is Listen for the tests too, which put a network of their own (wrap) between the node and its socket.
func listen(addr string, recv func(peer string, msg []byte), wrap func(send func([]byte, netip.AddrPort)) func([]byte, netip.AddrPort)) (*Node, error) {
	ua, err := net.ResolveUDPAddr("udp4", addr)
	if err != nil {
		return nil, err
	}
	sock, err := net.ListenUDP("udp4", ua)
	if err != nil {
		return nil, err
	}
	sock.SetReadBuffer(4 << 20) // every session may send 64 blocks at once: the default of a few hundred KiB would drop them
	sock.SetWriteBuffer(4 << 20)
	priv, err := ecdh.X25519().GenerateKey(rand.Reader)
	if err != nil {
		sock.Close()
		return nil, err
	}
	n := &Node{sock: sock, priv: priv, recv: recv, done: make(chan struct{}), links: map[string]*link{},
		byTag: map[[tagLen]byte]*link{}, stun: map[[12]byte]chan netip.AddrPort{}}
	n.write, n.prime = writes(sock)
	if wrap != nil {
		n.write, n.prime = wrap(n.write), wrap(n.prime)
	}
	n.running.Add(2)
	go n.read()
	go n.drive()
	return n, nil
}

// writes are the socket's write and one with primeTTL, which takes the socket down to that TTL for its one datagram:
// the two take turns, so that no other datagram goes out meanwhile. Where the TTL cannot be set no primer is sent,
// and the link is probed for at full TTL once primeFor is over.
func writes(sock *net.UDPConn) (write, prime func([]byte, netip.AddrPort)) {
	var mu sync.Mutex
	write = func(b []byte, to netip.AddrPort) {
		mu.Lock()
		sock.WriteToUDPAddrPort(b, to)
		mu.Unlock()
	}
	prime = func([]byte, netip.AddrPort) {}
	rc, err := sock.SyscallConn()
	if err != nil {
		return write, prime
	}
	var ttl0 int
	ttl := func(v int) (err error) { // v 0: read the socket's TTL into ttl0
		cerr := rc.Control(func(fd uintptr) {
			if v == 0 {
				ttl0, err = syscall.GetsockoptInt(int(fd), syscall.IPPROTO_IP, syscall.IP_TTL)
			} else {
				err = syscall.SetsockoptInt(int(fd), syscall.IPPROTO_IP, syscall.IP_TTL, v)
			}
		})
		return errors.Join(cerr, err)
	}
	if ttl(0) != nil {
		return write, prime
	}
	return write, func(b []byte, to netip.AddrPort) {
		mu.Lock()
		defer mu.Unlock()
		if ttl(primeTTL) == nil {
			sock.WriteToUDPAddrPort(b, to)
			if err := ttl(ttl0); err != nil {
				log.Printf("mesh: the socket's TTL stays at %d: %v", primeTTL, err) // its links fail, and frames take the relay
			}
		}
	}
}

// Close closes the socket and waits for the node to stop. Its links end with it: the peers find out by their silence.
// It must not be called from recv.
func (n *Node) Close() {
	n.once.Do(func() {
		close(n.done)
		n.sock.Close()
	})
	n.running.Wait()
}

// Port is the socket's UDP port.
func (n *Node) Port() uint16 { return uint16(n.sock.LocalAddr().(*net.UDPAddr).Port) }

// Stats returns the node's counters.
func (n *Node) Stats() Stats {
	return Stats{Sent: n.sent.Load(), Repaired: n.repaired.Load(), Missed: n.missed.Load()}
}

// Announce works out how other consumers can reach the socket, and returns what to tell the bridge: the address the
// bridge's STUN port (stun) sees it send from, local (this host's own address toward the bridge) with the socket's
// port, the node's key, and the kind: direct when the two addresses are the same, mapped when the NAT between them
// grants a port mapping over NAT-PMP (gateway is its address, "auto" to find it, "" not to ask), else stun. Calling
// it again every KeepAlive keeps the NAT's mapping toward the bridge alive, renews a port mapping in time and notices
// an address that changed.
func (n *Node) Announce(ctx context.Context, stun netip.AddrPort, local netip.Addr, gateway string) (*wire.Announce, error) {
	seen, err := n.stunAsk(ctx, stun)
	if err != nil {
		return nil, err
	}
	a := &wire.Announce{Addr: seen.String(), Local: netip.AddrPortFrom(local, n.Port()).String(), Kind: wire.NATStun, Pub: n.priv.PublicKey().Bytes()}
	switch {
	case n.kind != "":
		a.Kind = n.kind
	case a.Addr == a.Local:
		a.Kind = wire.NATDirect
	case gateway != "":
		if ext, ok := n.portMap(gateway, local); ok {
			a.Addr, a.Kind = ext.String(), wire.NATMapped
		}
	}
	return a, nil
}

// stunAsk asks the STUN server which address the socket sends from.
func (n *Node) stunAsk(ctx context.Context, server netip.AddrPort) (netip.AddrPort, error) {
	var id [12]byte
	rand.Read(id[:])
	ch := make(chan netip.AddrPort, 1)
	n.mu.Lock()
	n.stun[id] = ch
	n.mu.Unlock()
	defer func() {
		n.mu.Lock()
		delete(n.stun, id)
		n.mu.Unlock()
	}()
	for range 3 {
		n.write(stunRequest(id), server)
		select {
		case a := <-ch:
			return a, nil
		case <-ctx.Done():
			return netip.AddrPort{}, ctx.Err()
		case <-n.done:
			return netip.AddrPort{}, net.ErrClosed
		case <-time.After(300 * time.Millisecond):
		}
	}
	return netip.AddrPort{}, errors.New("no STUN answer from the bridge's UDP port")
}

// portMap returns the address the NAT maps to the socket, asking the gateway when there is none or it is due for
// renewal.
func (n *Node) portMap(gateway string, local netip.Addr) (netip.AddrPort, bool) {
	n.mu.Lock()
	pm := n.pm
	n.mu.Unlock()
	now := time.Now()
	if now.Before(pm.next) {
		return pm.ext, pm.ext.IsValid()
	}
	if gateway == "auto" {
		gateway = defaultGateway(local)
	}
	pm.ext, pm.next = netip.AddrPort{}, now.Add(mapRetry)
	if gateway != "" {
		ext, life, err := natpmpMap(net.JoinHostPort(gateway, natpmpPort), int(n.Port()), mapLifetime)
		switch {
		case err == nil && life >= 2*KeepAlive:
			pm.ext, pm.next, pm.said = ext, now.Add(life/2), false
		case !pm.said:
			pm.said = true
			log.Printf("no port mapping from the NAT at %s (%v, lifetime %v): links are made by hole punching", gateway, err, life)
		}
	}
	n.mu.Lock()
	n.pm = pm
	n.mu.Unlock()
	return pm.ext, pm.ext.IsValid()
}

// read takes datagrams off the socket until it is closed.
func (n *Node) read() {
	defer n.running.Done()
	buf := make([]byte, 2048)
	for {
		m, from, err := n.sock.ReadFromUDPAddrPort(buf)
		if err != nil {
			select {
			case <-n.done:
				return
			case <-time.After(time.Millisecond): // an error of one datagram, not of the socket
				continue
			}
		}
		n.take(buf[:m], netip.AddrPortFrom(from.Addr().Unmap(), from.Port()))
	}
}

// take handles one datagram: one that starts with a link's tag and opens under its key belongs to that link, a STUN
// answer to whoever asked, and anything else is dropped.
func (n *Node) take(b []byte, from netip.AddrPort) {
	var l *link
	if len(b) > tagLen {
		n.mu.Lock()
		l = n.byTag[[tagLen]byte(b)]
		n.mu.Unlock()
	}
	switch {
	case l != nil:
		if p, err := l.in.Open(nil, nil, b[tagLen:], b[:tagLen]); err == nil && len(p) > 0 {
			n.datagram(l, p, from)
		}
	case isSTUN(b):
		id := [12]byte(b[8:20])
		n.mu.Lock()
		ch := n.stun[id]
		n.mu.Unlock()
		if a, ok := stunParse(b, id); ok && ch != nil {
			select {
			case ch <- a:
			default:
			}
		}
	}
}

// drive looks after the links every tick: probes, keepalives, silence, and requests for what messages still miss.
func (n *Node) drive() {
	defer n.running.Done()
	t := time.NewTicker(tick)
	defer t.Stop()
	for {
		select {
		case <-n.done:
			return
		case now := <-t.C:
			var out []packet
			n.mu.Lock()
			for _, l := range n.links {
				if now.Sub(l.held) > linkIdle {
					n.unlink(l)
					continue
				}
				out = l.step(now, out)
			}
			n.mu.Unlock()
			n.flush(out)
		}
	}
}

// packet is a datagram to seal and send once the node's lock is released.
type packet struct {
	l     *link
	to    netip.AddrPort
	plain []byte
	low   bool // a primer: sent with primeTTL
}

func (n *Node) flush(out []packet) {
	for _, p := range out {
		d := make([]byte, tagLen, tagLen+len(p.plain)+p.l.out.Overhead())
		copy(d, p.l.tagOut[:])
		write := n.write
		if p.low {
			write = n.prime
		}
		write(p.l.out.Seal(d, nil, p.plain, p.l.tagOut[:]), p.to)
	}
}

// unlink forgets a link. Caller holds mu.
func (n *Node) unlink(l *link) {
	delete(n.links, l.peer)
	delete(n.byTag, l.tagIn)
}
