package mesh

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math/bits"
	"net/netip"
	"slices"
	"time"

	"splitmeshai/internal/wire"
)

// What a sealed datagram holds: its first byte says which.
const (
	tProbe = 'P' // P flags: "can you hear me"; fSeen adds "I hear you"
	tData  = 'D' // D seq(u32) block(u8) blocks(u8) payload: one block of a message
	tAsk   = 'R' // R seq(u32) missing(u64): send these blocks of the message again
	tAck   = 'A' // A seq(u32): the whole message arrived

	fSeen = 1
)

// link is this node's end of one pair. A link is up once each side has heard the other and knows it was heard; only
// then does it carry messages. Every field is guarded by the node's mu.
type link struct {
	*keys
	peer    string
	pub     []byte
	addrs   []netip.AddrPort // where the peer said it can be reached
	passive bool             // silent until the peer is heard
	punch   bool             // both ends are behind NATs: the first probes are primers (see primeFor)

	addr   netip.AddrPort // where the peer was last heard from
	addrAt time.Time      // and when
	t0     time.Time      // when this try at the link began
	held   time.Time      // when a session last needed it
	last   time.Time      // when the peer was last heard
	wrote  time.Time      // when it was last sent to
	probed time.Time
	heard  bool // by us: a datagram of the peer's opened
	acked  bool // by the peer: it said it hears us
	up     bool
	failed bool // not made within punchWindow: no more probes until it is asked for again

	sending map[uint32]*outMsg
	taking  map[uint32]*inMsg
	top     uint32        // the newest message delivered
	win     uint64        // bit i: message top-i was delivered
	srtt    time.Duration // smoothed time from a message's first block to its ack
	misses  int           // messages of more than one datagram in a row that were not confirmed in time
	spent   int           // data datagrams sealed
}

// outMsg is a message until its peer confirms it or its time is up.
type outMsg struct {
	b      []byte
	t0     time.Time
	asked  bool // the peer asked for blocks again
	acked  chan struct{}
	closed bool
}

// inMsg is a message of which some blocks have arrived.
type inMsg struct {
	blocks     [][]byte
	got        int
	tail       int       // the last block on its way: the message's last, then the last one asked for again
	t0, latest time.Time // when its first block came, and its latest (or the latest request for the rest)
}

// ask is the request for the blocks the message still misses. The last of them becomes its tail.
func (m *inMsg) ask(seq uint32) []byte {
	var bm uint64
	for i, b := range m.blocks {
		if b == nil {
			bm |= 1 << i
			m.tail = i
		}
	}
	return binary.BigEndian.AppendUint64(seqMsg(tAsk, seq, 8), bm)
}

// Link makes, or keeps, a link to the consumer l.Peer. Asking again for a link that exists changes nothing but its
// addresses, and tries one that failed again when its last try is old enough; another key replaces the link. So does
// another name for a key: a consumer that joined its bridge again has a new id and the key it had, and the link to
// the id it had is of no more use.
func (n *Node) Link(l *wire.Link) error {
	if len(l.Addrs) == 0 || len(l.Addrs) > 4 {
		return fmt.Errorf("mesh: a link with %d addresses", len(l.Addrs))
	}
	addrs := make([]netip.AddrPort, len(l.Addrs))
	for i, s := range l.Addrs {
		a, err := netip.ParseAddrPort(s)
		if err != nil || !a.Addr().Is4() || a.Port() == 0 {
			return fmt.Errorf("mesh: %q is not an IPv4 address and port", s)
		}
		addrs[i] = a
	}
	now, punch := time.Now(), l.Method == wire.NATStun
	n.mu.Lock()
	defer n.mu.Unlock()
	if old := n.links[l.Peer]; old != nil {
		if bytes.Equal(old.pub, l.Pub) {
			old.addrs, old.passive, old.punch, old.held = addrs, l.Passive, punch, now
			if old.failed && now.Sub(old.t0) >= retryAfter {
				old.failed, old.t0 = false, now
			}
			return nil
		}
		n.unlink(old)
	}
	k, err := deriveKeys(n.priv, l.Pub)
	if err != nil {
		return err
	}
	if old := n.byTag[k.tagIn]; old != nil {
		n.unlink(old)
	}
	nl := &link{keys: k, peer: l.Peer, pub: bytes.Clone(l.Pub), addrs: addrs, passive: l.Passive, punch: punch, t0: now, held: now,
		sending: map[uint32]*outMsg{}, taking: map[uint32]*inMsg{}}
	n.links[l.Peer], n.byTag[k.tagIn] = nl, nl
	return nil
}

// Up reports whether the link to peer can carry a message now.
func (n *Node) Up(peer string) bool {
	n.mu.Lock()
	defer n.mu.Unlock()
	l := n.links[peer]
	return l != nil && l.up && l.spent < maxData
}

// RTTs are the round trips of the links that are up, by peer: each the smoothed time from handing the link a message
// to the peer's confirmation of it, so only of links that have carried one.
func (n *Node) RTTs() map[string]time.Duration {
	n.mu.Lock()
	defer n.mu.Unlock()
	out := map[string]time.Duration{}
	for peer, l := range n.links {
		if l.up && l.srtt > 0 {
			out[peer] = l.srtt
		}
	}
	return out
}

// Keep tells the node which peers its sessions still need: the link to one that no call has named for a minute is
// closed.
func (n *Node) Keep(inUse func(peer string) bool) {
	now := time.Now()
	n.mu.Lock()
	defer n.mu.Unlock()
	for peer, l := range n.links {
		if inUse(peer) {
			l.held = now
		}
	}
}

// Send carries msg to peer over their link and returns once the peer has confirmed all of it. ErrNoLink says no link
// could carry it, ErrTimeout that the peer did not confirm in time; either way the caller sends it another way, and
// after ErrTimeout the peer may get it twice. Two messages in a row that are not confirmed take the link down, until
// the two ends find each other again. A message of one datagram does not count among them: the peer cannot ask again
// for what it never saw, so one that is lost says little of the link, and on a path that loses a datagram now and
// then two in a row would take a working link down. A caller for whom that matters sends such a message another way
// as well, as a stage does.
func (n *Node) Send(ctx context.Context, peer string, msg []byte) error {
	if len(msg) == 0 || len(msg) > MaxMsg {
		return ErrNoLink
	}
	blocks := (len(msg) + BlockLen - 1) / BlockLen
	now := time.Now()
	n.mu.Lock()
	l := n.links[peer]
	if l == nil || !l.up || l.spent >= maxData {
		n.mu.Unlock()
		return ErrNoLink
	}
	n.seq++
	seq := n.seq
	m := &outMsg{b: msg, t0: now, acked: make(chan struct{})}
	l.sending[seq] = m
	l.spent += blocks
	l.wrote = now
	wait := firstWait
	if l.srtt > 0 {
		wait = max(4*l.srtt, minWait)
	}
	out := make([]packet, blocks)
	for i := range out {
		out[i] = packet{l: l, to: l.addr, plain: block(seq, i, msg)}
	}
	n.mu.Unlock()
	n.sent.Add(1)
	n.flush(out)

	timer := time.NewTimer(wait)
	defer timer.Stop()
	var err error
	select {
	case <-m.acked:
		return nil
	case <-timer.C:
		err = ErrTimeout
	case <-ctx.Done():
		err = ctx.Err()
	}
	n.mu.Lock()
	defer n.mu.Unlock()
	if m.closed { // confirmed after all, as the time ran out
		return nil
	}
	delete(l.sending, seq)
	if err == ErrTimeout {
		n.missed.Add(1)
		// ponytail: a link that died and carries nothing but messages of one datagram is found out by its silence
		// (deadAfter), not by them; count them for less than a whole miss if those seconds of relayed frames matter.
		if blocks > 1 {
			l.misses++
		}
		if l.misses >= 2 && l.up {
			l.down(time.Now())
		}
	}
	return err
}

// block is the data datagram of block i of msg.
func block(seq uint32, i int, msg []byte) []byte {
	part := msg[i*BlockLen : min((i+1)*BlockLen, len(msg))]
	d := make([]byte, 7, 7+len(part))
	d[0] = tData
	binary.BigEndian.PutUint32(d[1:], seq)
	d[5], d[6] = byte(i), byte((len(msg)+BlockLen-1)/BlockLen)
	return append(d, part...)
}

func seqMsg(typ byte, seq uint32, extra int) []byte {
	d := make([]byte, 5, 5+extra)
	d[0] = typ
	binary.BigEndian.PutUint32(d[1:], seq)
	return d
}

// down takes the link back to probing: the peer went silent, or stopped confirming messages.
func (l *link) down(now time.Time) {
	l.up, l.heard, l.acked, l.failed, l.misses, l.t0 = false, false, false, false, 0, now
}

// targets are the addresses to send to: where the peer is heard once the link is up, and until then everywhere it
// might be.
func (l *link) targets() []netip.AddrPort {
	switch {
	case l.up:
		return []netip.AddrPort{l.addr}
	case l.addr.IsValid() && !slices.Contains(l.addrs, l.addr):
		return append([]netip.AddrPort{l.addr}, l.addrs...)
	}
	return l.addrs
}

// delivered notes that message seq was delivered, in the window of the 64 newest.
func (l *link) delivered(seq uint32) {
	switch d := int32(seq - l.top); {
	case l.win == 0 || d >= 64:
		l.top, l.win = seq, 1
	case d > 0:
		l.top, l.win = seq, l.win<<d|1
	case d > -64:
		l.win |= 1 << -d
	}
}

// step is the link's part of a tick: it appends the datagrams that are due.
func (l *link) step(now time.Time, out []packet) []packet {
	if l.up && now.Sub(l.last) > deadAfter {
		l.down(now)
	}
	switch {
	case l.up:
		if now.Sub(l.wrote) >= aliveEvery {
			l.wrote = now
			out = append(out, packet{l: l, to: l.addr, plain: []byte{tProbe, fSeen}})
		}
	case l.failed:
	case now.Sub(l.t0) > punchWindow:
		l.failed = true
	case (!l.passive || l.heard) && now.Sub(l.probed) >= probeFast:
		l.probed = now
		p := []byte{tProbe, 0}
		if l.heard {
			p[1] = fSeen
		}
		low := l.punch && !l.heard && now.Sub(l.t0) < primeFor
		for _, to := range l.targets() {
			out = append(out, packet{l: l, to: to, plain: p, low: low})
		}
	}
	for seq, m := range l.taking {
		switch {
		case now.Sub(m.t0) > msgTTL:
			delete(l.taking, seq)
		case now.Sub(m.latest) >= askAfter && l.addr.IsValid(): // the tail was lost too
			m.latest = now
			out = append(out, packet{l: l, to: l.addr, plain: m.ask(seq)})
		}
	}
	return out
}

// datagram takes one datagram that opened under the link's key, which is what proves it came from the peer.
func (n *Node) datagram(l *link, p []byte, from netip.AddrPort) {
	now := time.Now()
	var out []packet
	var msg []byte
	n.mu.Lock()
	if n.links[l.peer] != l { // replaced or closed meanwhile
		n.mu.Unlock()
		return
	}
	// The peer is where it was last heard, unless that address has been silent for a while: two behind one NAT may
	// hear each other on two paths, and need not flip between them.
	if from == l.addr || !l.up || now.Sub(l.addrAt) > aliveEvery+time.Second {
		l.addr, l.addrAt = from, now
	}
	l.last, l.heard = now, true
	if l.failed { // the peer is trying again, so this end does too
		l.failed, l.t0 = false, now
	}
	reply := func(plain []byte) { out = append(out, packet{l: l, to: from, plain: plain}) }
	var seq uint32
	if p[0] != tProbe && len(p) >= 5 {
		seq = binary.BigEndian.Uint32(p[1:])
		l.acked, l.up = true, true // only an end that hears this one sends anything but probes
	}
	switch {
	case p[0] == tProbe && len(p) >= 2:
		seen, was := p[1]&fSeen != 0, l.up
		l.acked = l.acked || seen
		l.up = l.acked
		// Answer a peer that still waits to be told it is heard, and confirm a link that just came up; never answer
		// the confirmation of one that is up, or the two would go on for ever.
		if !seen || !was && l.up {
			reply([]byte{tProbe, fSeen})
		}
	case p[0] == tData && len(p) > 7:
		i, blocks, body := int(p[5]), int(p[6]), p[7:]
		m := l.taking[seq]
		behind := int32(l.top - seq) // how far behind the newest message delivered, which means something once one was
		switch {
		case blocks < 1 || blocks > MaxBlocks || i >= blocks || len(body) > BlockLen || i < blocks-1 && len(body) != BlockLen:
		case m == nil && l.win != 0 && behind >= 0 && behind < 64 && l.win&(1<<behind) != 0:
			reply(seqMsg(tAck, seq, 0)) // delivered: its ack was lost, or this is a late copy of a block
		case m == nil && (l.win != 0 && behind >= 64 || len(l.taking) >= maxIncoming):
			// too old to tell whether it was delivered, or too many at once: nothing is confirmed, and the sender's
			// time runs out
		default:
			if m == nil {
				m = &inMsg{blocks: make([][]byte, blocks), tail: blocks - 1, t0: now}
				l.taking[seq] = m
			}
			if len(m.blocks) != blocks || m.blocks[i] != nil {
				break
			}
			m.blocks[i], m.latest = body, now
			if m.got++; m.got == blocks {
				delete(l.taking, seq)
				l.delivered(seq)
				msg = bytes.Join(m.blocks, nil)
				reply(seqMsg(tAck, seq, 0))
			} else if i == m.tail { // the last block on its way came and others did not: ask for them now
				reply(m.ask(seq))
			}
		}
	case p[0] == tAck:
		if m := l.sending[seq]; m != nil {
			delete(l.sending, seq)
			m.closed = true
			close(m.acked)
			l.misses = 0
			if rtt := now.Sub(m.t0); m.asked {
				n.repaired.Add(1) // and its time says nothing of the path's
			} else if l.srtt == 0 {
				l.srtt = rtt
			} else {
				l.srtt += (rtt - l.srtt) / 8
			}
		}
	case p[0] == tAsk && len(p) >= 13:
		if m := l.sending[seq]; m != nil {
			m.asked = true
			blocks := (len(m.b) + BlockLen - 1) / BlockLen
			for bm := binary.BigEndian.Uint64(p[5:]); bm != 0; bm &= bm - 1 {
				if i := bits.TrailingZeros64(bm); i < blocks {
					l.spent++
					reply(block(seq, i, m.b))
				}
			}
		}
	}
	if len(out) > 0 {
		l.wrote = now
	}
	n.mu.Unlock()
	n.flush(out)
	if msg != nil {
		n.recv(l.peer, msg)
	}
}
