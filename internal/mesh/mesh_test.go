package mesh

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math/rand/v2"
	"net"
	"net/netip"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"splitmeshai/internal/wire"
)

var loopback = netip.MustParseAddr("127.0.0.1")

// stunServer answers binding requests on a loopback port, as a bridge does.
func stunServer(t *testing.T) netip.AddrPort {
	t.Helper()
	c, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	go ServeSTUN(c)
	return c.LocalAddr().(*net.UDPAddr).AddrPort()
}

// end is one node of a test, with what it announced and what its links delivered.
type end struct {
	*Node
	name string
	ann  *wire.Announce
	mu   sync.Mutex
	got  [][]byte
	from []string // the peer each message came from
}

func (e *end) received() [][]byte {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([][]byte(nil), e.got...)
}

// network stands between a node and its socket in a test.
type network = func(send func([]byte, netip.AddrPort)) func([]byte, netip.AddrPort)

// timing shortens one of the package's times for a test. Call it before the test's nodes start: it puts the time back
// after they stopped.
func timing(t *testing.T, v *time.Duration, d time.Duration) {
	old := *v
	*v = d
	t.Cleanup(func() { *v = old })
}

// newEnd starts a node on loopback that announces itself as kind ("" for what its addresses say: direct), behind the
// network net (nil: none).
func newEnd(t *testing.T, name, kind string, stun netip.AddrPort, net network) *end {
	t.Helper()
	e := &end{name: name}
	n, err := listen("127.0.0.1:0", func(peer string, msg []byte) {
		e.mu.Lock()
		e.got, e.from = append(e.got, msg), append(e.from, peer)
		e.mu.Unlock()
	}, net)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(n.Close)
	n.kind, e.Node = kind, n
	if e.ann, err = n.Announce(context.Background(), stun, loopback, ""); err != nil {
		t.Fatal(err)
	}
	return e
}

// connect links two ends the way their bridge would, and waits for the link.
func connect(t *testing.T, a, b *end) {
	t.Helper()
	la, lb, ok := Negotiate(a.ann, b.ann)
	if !ok {
		t.Fatal("no link negotiated")
	}
	la.Peer, lb.Peer = b.name, a.name
	if err := a.Link(la); err != nil {
		t.Fatal(err)
	}
	if err := b.Link(lb); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the link", func() bool { return a.Up(b.name) && b.Up(a.name) })
}

func waitFor(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); !ok(); time.Sleep(2 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("%s did not happen within 5 s", what)
		}
	}
}

// message is n bytes that say which message they are and prove they arrived whole.
func message(id uint32, n int) []byte {
	b := make([]byte, max(n, 36))
	binary.BigEndian.PutUint32(b, id)
	r := rand.New(rand.NewPCG(uint64(id), 1))
	for i := 36; i < len(b); i++ {
		b[i] = byte(r.Uint32())
	}
	sum := sha256.Sum256(b[36:])
	copy(b[4:36], sum[:])
	return b
}

func whole(b []byte) (id uint32, ok bool) {
	if len(b) < 36 {
		return 0, false
	}
	sum := sha256.Sum256(b[36:])
	return binary.BigEndian.Uint32(b), bytes.Equal(b[4:36], sum[:])
}

func TestNegotiate(t *testing.T) {
	ann := func(addr, local, kind string) *wire.Announce {
		return &wire.Announce{Addr: addr, Local: local, Kind: kind, Pub: []byte(addr)}
	}
	pub1, pub2 := "198.51.100.7:4000", "203.0.113.9:5000"
	for _, c := range []struct {
		name               string
		a, b               *wire.Announce
		ok                 bool
		method             string
		aPassive, bPassive bool
		aAddrs, bAddrs     string
	}{
		{name: "no UDP on one side", a: ann(pub1, pub1, wire.NATDirect)},
		{name: "a bad address", a: ann("nowhere", "", wire.NATStun), b: ann(pub2, pub2, wire.NATDirect)},
		{name: "one public, one private", a: ann(pub1, pub1, wire.NATDirect), b: ann("192.168.1.5:4000", "192.168.1.5:4000", wire.NATDirect)},
		{name: "one loopback, one private", a: ann("127.0.0.1:4000", "127.0.0.1:4000", wire.NATDirect), b: ann("10.0.0.5:4000", "10.0.0.5:4000", wire.NATDirect)},
		{name: "both reachable: the greater address is dialled", a: ann(pub1, pub1, wire.NATDirect), b: ann(pub2, pub2, wire.NATMapped),
			ok: true, method: wire.NATMapped, bPassive: true, aAddrs: pub2, bAddrs: pub1},
		{name: "both reachable, the other way round", a: ann(pub2, pub2, wire.NATDirect), b: ann(pub1, pub1, wire.NATDirect),
			ok: true, method: wire.NATDirect, aPassive: true, aAddrs: pub1, bAddrs: pub2},
		{name: "only a reachable", a: ann(pub2, "10.0.0.2:5000", wire.NATMapped), b: ann(pub1, "10.0.0.3:4000", wire.NATStun),
			ok: true, method: wire.NATMapped, aPassive: true, aAddrs: pub1, bAddrs: pub2},
		{name: "only b reachable", a: ann(pub1, "10.0.0.3:4000", wire.NATStun), b: ann(pub2, pub2, wire.NATDirect),
			ok: true, method: wire.NATDirect, bPassive: true, aAddrs: pub2, bAddrs: pub1},
		{name: "both behind NATs: a hole punch", a: ann(pub1, "10.0.0.3:4000", wire.NATStun), b: ann(pub2, "192.168.0.9:5000", wire.NATStun),
			ok: true, method: wire.NATStun, aAddrs: pub2, bAddrs: pub1},
		{name: "behind one NAT: their own addresses too", a: ann("198.51.100.7:4000", "10.0.0.3:4000", wire.NATStun), b: ann("198.51.100.7:4001", "10.0.0.4:5000", wire.NATStun),
			ok: true, method: wire.NATStun, aAddrs: "198.51.100.7:4001 10.0.0.4:5000", bAddrs: "198.51.100.7:4000 10.0.0.3:4000"},
		{name: "one host", a: ann("127.0.0.1:4000", "127.0.0.1:4000", wire.NATDirect), b: ann("127.0.0.1:4001", "127.0.0.1:4001", wire.NATDirect),
			ok: true, method: wire.NATDirect, bPassive: true, aAddrs: "127.0.0.1:4001", bAddrs: "127.0.0.1:4000"},
		{name: "an overlay network", a: ann("100.64.0.1:4000", "100.64.0.1:4000", wire.NATDirect), b: ann("10.1.2.3:4001", "10.1.2.3:4001", wire.NATDirect),
			ok: true, method: wire.NATDirect, aPassive: true, aAddrs: "10.1.2.3:4001", bAddrs: "100.64.0.1:4000"},
	} {
		t.Run(c.name, func(t *testing.T) {
			la, lb, ok := Negotiate(c.a, c.b)
			if ok != c.ok {
				t.Fatalf("ok %v, want %v", ok, c.ok)
			}
			if !ok {
				return
			}
			const f = "%s/%s passive %v/%v addrs %s/%s keys %s/%s"
			got := fmt.Sprintf(f, la.Method, lb.Method, la.Passive, lb.Passive, strings.Join(la.Addrs, " "), strings.Join(lb.Addrs, " "), la.Pub, lb.Pub)
			want := fmt.Sprintf(f, c.method, c.method, c.aPassive, c.bPassive, c.aAddrs, c.bAddrs, c.b.Addr, c.a.Addr)
			if got != want {
				t.Errorf("got  %s\nwant %s", got, want)
			}
		})
	}
}

func TestSTUN(t *testing.T) {
	stun := stunServer(t)
	e := newEnd(t, "a", "", stun, nil)
	want := netip.AddrPortFrom(loopback, e.Port()).String()
	if e.ann.Addr != want || e.ann.Local != want || e.ann.Kind != wire.NATDirect || len(e.ann.Pub) != 32 {
		t.Errorf("announced %+v, want direct at %s", e.ann, want)
	}
	var id [12]byte
	if stunResponse([]byte("not a request at all, just bytes"), stun) != nil || stunResponse(stunRequest(id), netip.MustParseAddrPort("[::1]:9")) != nil {
		t.Error("an answer to something that is no IPv4 binding request")
	}
	resp := stunResponse(stunRequest(id), netip.MustParseAddrPort("203.0.113.9:40000"))
	if a, ok := stunParse(resp, id); !ok || a.String() != "203.0.113.9:40000" {
		t.Errorf("parsed %v %v", a, ok)
	}
	if _, ok := stunParse(resp, [12]byte{1}); ok {
		t.Error("an answer to another request was taken")
	}
	// No answer at all: the node says so instead of waiting for ever.
	dead, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)})
	if err != nil {
		t.Fatal(err)
	}
	defer dead.Close()
	if _, err := e.Announce(context.Background(), dead.LocalAddr().(*net.UDPAddr).AddrPort(), loopback, ""); err == nil {
		t.Error("an announcement without a STUN answer")
	}
}

// Every way two consumers link up carries messages of every size both ways, whole and once.
func TestLink(t *testing.T) {
	for _, kinds := range [][2]string{{"", ""}, {wire.NATStun, wire.NATStun}, {wire.NATMapped, wire.NATStun}, {wire.NATStun, wire.NATDirect}} {
		t.Run(kinds[0]+"-"+kinds[1], func(t *testing.T) {
			stun := stunServer(t)
			a, b := newEnd(t, "a", kinds[0], stun, nil), newEnd(t, "b", kinds[1], stun, nil)
			connect(t, a, b)
			ctx := context.Background()
			sizes := []int{36, BlockLen, BlockLen + 1, 5000, MaxMsg}
			for i, size := range sizes {
				if err := a.Send(ctx, "b", message(uint32(i), size)); err != nil {
					t.Fatalf("a to b, %d bytes: %v", size, err)
				}
				if err := b.Send(ctx, "a", message(uint32(100+i), size)); err != nil {
					t.Fatalf("b to a, %d bytes: %v", size, err)
				}
			}
			for _, e := range []*end{a, b} {
				got := e.received()
				if len(got) != len(sizes) {
					t.Fatalf("%s received %d messages, want %d", e.name, len(got), len(sizes))
				}
				for i, m := range got {
					if _, ok := whole(m); !ok || len(m) != sizes[i] {
						t.Errorf("%s: message %d: %d bytes, whole %v", e.name, i, len(m), ok)
					}
				}
			}
			if err := a.Send(ctx, "b", make([]byte, MaxMsg+1)); !errors.Is(err, ErrNoLink) {
				t.Errorf("a message too large: %v", err)
			}
			if err := a.Send(ctx, "nobody", []byte("x")); !errors.Is(err, ErrNoLink) {
				t.Errorf("a message for a peer without a link: %v", err)
			}
			if st := a.Stats(); st.Sent != int64(len(sizes)) || st.Missed != 0 {
				t.Errorf("stats %+v", st)
			}
			if rtt := a.RTTs(); len(rtt) != 1 || rtt["b"] <= 0 {
				t.Errorf("the round trips of a's links: %v, want one, to b", rtt)
			}
			// The same Link again changes nothing: the link stays up and keeps its place in the sequence.
			la, _, _ := Negotiate(a.ann, b.ann)
			la.Peer = "b"
			if err := a.Link(la); err != nil || !a.Up("b") {
				t.Errorf("the same link again: %v, up %v", err, a.Up("b"))
			}
			if err := a.Send(ctx, "b", message(9, 3000)); err != nil || len(b.received()) != len(sizes)+1 {
				t.Errorf("after it: %v, %d messages", err, len(b.received()))
			}
		})
	}
}

// conntrack stands for NATs like those of vast.ai's Docker hosts, as far as a hole punch meets them: a datagram from a
// peer that reaches a host's NAT before the host sent anything to that peer leaves a record there, after which the
// host's own datagrams to the peer leave from another port, which the peer's NAT drops. On a host the record lasts
// while the peer keeps sending; here, for good.
type conntrack struct {
	mu          sync.Mutex
	hosts       map[netip.AddrPort]bool
	sent, stale map[[2]netip.AddrPort]bool // [host, peer]
}

// pass says whether a datagram from host to peer gets through both NATs, and notes what it does to them. A primer
// only opens host's NAT: its TTL runs out on the way.
func (c *conntrack) pass(host, peer netip.AddrPort, primer bool) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	hp, ph := [2]netip.AddrPort{host, peer}, [2]netip.AddrPort{peer, host}
	switch {
	case !c.hosts[peer]: // the STUN server
		return !primer
	case c.stale[hp]:
		return false
	}
	c.sent[hp] = true
	if !primer && !c.sent[ph] {
		c.stale[ph] = true
		return false
	}
	return !primer
}

// Two ends behind such NATs link up although one hears of the link later than the other (it is farther from their
// bridge): their primers open both NATs before either's first probe arrives. Without primers the early end's probes
// spoil the late end's NAT, and the link is never made.
func TestPunchFirstArrival(t *testing.T) {
	for _, primers := range []bool{true, false} {
		t.Run(fmt.Sprintf("primers %v", primers), func(t *testing.T) {
			if !primers {
				timing(t, &primeFor, 0)
				timing(t, &punchWindow, 300*time.Millisecond)
			}
			stun := stunServer(t)
			nat := &conntrack{hosts: map[netip.AddrPort]bool{}, sent: map[[2]netip.AddrPort]bool{}, stale: map[[2]netip.AddrPort]bool{}}
			var addrs [2]netip.AddrPort
			var ends [2]*end
			for i, name := range []string{"a", "b"} {
				behind := func(send func([]byte, netip.AddrPort)) func([]byte, netip.AddrPort) {
					return func(d []byte, to netip.AddrPort) {
						if nat.pass(addrs[i], to, false) {
							send(d, to)
						}
					}
				}
				ends[i] = newEnd(t, name, wire.NATStun, stun, behind)
				addrs[i] = netip.AddrPortFrom(loopback, ends[i].Port())
				ends[i].prime = func(_ []byte, to netip.AddrPort) { nat.pass(addrs[i], to, true) }
			}
			nat.hosts[addrs[0]], nat.hosts[addrs[1]] = true, true
			a, b := ends[0], ends[1]
			la, lb, _ := Negotiate(a.ann, b.ann)
			la.Peer, lb.Peer = "b", "a"
			if err := a.Link(la); err != nil {
				t.Fatal(err)
			}
			time.Sleep(30 * time.Millisecond)
			if err := b.Link(lb); err != nil {
				t.Fatal(err)
			}
			if primers {
				waitFor(t, "the link", func() bool { return a.Up("b") && b.Up("a") })
				if err := a.Send(context.Background(), "b", message(1, 3000)); err != nil {
					t.Fatal(err)
				}
				return
			}
			time.Sleep(punchWindow + 100*time.Millisecond)
			if a.Up("b") || b.Up("a") {
				t.Error("the link was made without primers: the NAT model no longer stands for the NATs that need them")
			}
		})
	}
}

// lossy is a bad network: of the datagrams pick chooses, some are dropped, some sent twice and some held back so that
// later ones overtake them.
func lossy(seed uint64, drop, dup, late float64, pick func(b []byte) bool) network {
	return func(send func([]byte, netip.AddrPort)) func([]byte, netip.AddrPort) {
		var mu sync.Mutex
		r := rand.New(rand.NewPCG(seed, 7))
		return func(b []byte, to netip.AddrPort) {
			if !pick(b) {
				send(b, to)
				return
			}
			mu.Lock()
			x, y, z := r.Float64(), r.Float64(), r.Float64()
			mu.Unlock()
			switch {
			case x < drop:
			case z < late:
				b = bytes.Clone(b)
				time.AfterFunc(3*time.Millisecond, func() { send(b, to) })
			default:
				send(b, to)
				if y < dup {
					send(b, to)
				}
			}
		}
	}
}

// A network that loses, repeats and reorders a link's data still delivers the messages whole and once, and what the
// sender is told holds: a confirmed message arrived. A few take too many rounds of repair for their time; those the
// sender would send another way.
func TestLoss(t *testing.T) {
	stun := stunServer(t)
	data := func(d []byte) bool { return len(d) > 200 } // the blocks, not the probes, requests and acks
	a, b := newEnd(t, "a", "", stun, lossy(1, 0.15, 0.1, 0.1, data)), newEnd(t, "b", wire.NATStun, stun, nil)
	connect(t, a, b)
	const msgs, workers = 240, 8
	var wg sync.WaitGroup
	var mu sync.Mutex
	confirmed := map[uint32]bool{}
	for w := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := w; i < msgs; i += workers {
				size := 300 + (i*7919)%(MaxMsg-300)
				if err := a.Send(context.Background(), "b", message(uint32(i), size)); err == nil {
					mu.Lock()
					confirmed[uint32(i)] = true
					mu.Unlock()
				} else if !errors.Is(err, ErrTimeout) && !errors.Is(err, ErrNoLink) {
					t.Errorf("message %d (%d bytes): %v", i, size, err)
				}
			}
		}()
	}
	wg.Wait()
	seen := map[uint32]bool{}
	for _, m := range b.received() {
		id, ok := whole(m)
		if !ok || seen[id] {
			t.Fatalf("message %d: whole %v, seen before %v", id, ok, seen[id])
		}
		seen[id] = true
	}
	for id := range confirmed {
		if !seen[id] {
			t.Errorf("message %d was confirmed and never delivered", id)
		}
	}
	st := a.Stats()
	if st.Repaired == 0 || len(confirmed) < msgs*9/10 {
		t.Errorf("%d of %d messages confirmed, stats %+v", len(confirmed), msgs, st)
	}
	t.Logf("15%% of the blocks lost, 10%% repeated, 10%% late: %d of %d messages confirmed (%d repaired), %d delivered", len(confirmed), msgs, st.Repaired, len(seen))
}

// When everything a link sends can be lost, a message is still never delivered twice or damaged, one that was
// confirmed did arrive, and the link carries messages again once the network does.
func TestLossOfEverything(t *testing.T) {
	stun := stunServer(t)
	var bad atomic.Bool
	all := func([]byte) bool { return bad.Load() }
	a, b := newEnd(t, "a", "", stun, lossy(2, 0.3, 0.2, 0.2, all)), newEnd(t, "b", "", stun, lossy(3, 0.3, 0.2, 0.2, all))
	connect(t, a, b)
	bad.Store(true)
	confirmed := map[uint32]bool{}
	for i := range uint32(60) {
		for wait := 0; wait < 100 && !a.Up("b"); wait++ { // a link that went down is given time to come back
			time.Sleep(5 * time.Millisecond)
		}
		if a.Send(context.Background(), "b", message(i, 300+int(i)*97)) == nil {
			confirmed[i] = true
		}
	}
	bad.Store(false)
	waitFor(t, "the link's return", func() bool {
		return a.Up("b") && b.Up("a") && a.Send(context.Background(), "b", message(1000, 4000)) == nil
	})
	seen := map[uint32]bool{}
	for _, m := range b.received() {
		id, ok := whole(m)
		if !ok || seen[id] {
			t.Fatalf("message %d: whole %v, seen before %v", id, ok, seen[id])
		}
		seen[id] = true
	}
	for id := range confirmed {
		if !seen[id] {
			t.Errorf("message %d was confirmed and never delivered", id)
		}
	}
	t.Logf("30%% of all datagrams lost: %d of 60 confirmed, %d delivered; stats %+v", len(confirmed), len(seen)-1, a.Stats())
}

// Messages of one datagram that are lost do not take their link down, however many in a row: the peer cannot ask
// for what it never saw, and a stage sends such a frame through its bridge as well. Two lost messages of more
// datagrams still do.
func TestOneDatagramLost(t *testing.T) {
	stun := stunServer(t)
	var bad atomic.Bool
	data := func(d []byte) bool { return bad.Load() && len(d) > 200 }
	a, b := newEnd(t, "a", "", stun, lossy(4, 1, 0, 0, data)), newEnd(t, "b", "", stun, nil)
	connect(t, a, b)
	ctx := context.Background()
	if err := a.Send(ctx, "b", message(0, 500)); err != nil {
		t.Fatal(err)
	}
	bad.Store(true)
	for i := range uint32(5) {
		if err := a.Send(ctx, "b", message(1+i, 500)); !errors.Is(err, ErrTimeout) {
			t.Fatalf("lost message %d of one datagram: %v", i, err)
		}
	}
	if st := a.Stats(); !a.Up("b") || st.Missed != 5 {
		t.Fatalf("after five lost messages of one datagram the link is up: %v, stats %+v", a.Up("b"), st)
	}
	bad.Store(false)
	if err := a.Send(ctx, "b", message(6, 500)); err != nil {
		t.Fatalf("once the path is back: %v", err)
	}
	bad.Store(true)
	for i := range uint32(2) {
		if err := a.Send(ctx, "b", message(7+i, 2000)); !errors.Is(err, ErrTimeout) {
			t.Fatalf("lost message %d of two datagrams: %v", i, err)
		}
	}
	if a.Up("b") {
		t.Error("two lost messages of two datagrams in a row left the link up")
	}
	if got := len(b.received()); got != 2 {
		t.Errorf("%d messages arrived, want the two sent while nothing was lost", got)
	}
}

// Datagrams that were changed on the way, made up, or recorded and sent again deliver nothing.
func TestTamperAndReplay(t *testing.T) {
	stun := stunServer(t)
	var mu sync.Mutex
	var tape [][]byte
	var to netip.AddrPort
	var flip atomic.Bool
	var send func([]byte, netip.AddrPort)
	a := newEnd(t, "a", "", stun, func(s func([]byte, netip.AddrPort)) func([]byte, netip.AddrPort) {
		send = s
		return func(d []byte, dst netip.AddrPort) {
			mu.Lock()
			tape, to = append(tape, bytes.Clone(d)), dst
			mu.Unlock()
			if flip.Load() {
				d = bytes.Clone(d)
				d[len(d)/2] ^= 1
			}
			s(d, dst)
		}
	})
	b := newEnd(t, "b", "", stun, nil)
	connect(t, a, b)
	ctx := context.Background()
	if err := a.Send(ctx, "b", message(1, 3000)); err != nil {
		t.Fatal(err)
	}
	// Recorded datagrams, sent again from the same socket and from a stranger's: the message is not delivered twice.
	stranger, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)})
	if err != nil {
		t.Fatal(err)
	}
	defer stranger.Close()
	mu.Lock()
	for _, d := range tape {
		send(d, to)
		stranger.WriteToUDPAddrPort(d, to)
		junk := bytes.Clone(d)
		junk[tagLen+3] ^= 0x80
		stranger.WriteToUDPAddrPort(junk, to)
	}
	stranger.WriteToUDPAddrPort([]byte("something else entirely"), to)
	stranger.WriteToUDPAddrPort(nil, to)
	mu.Unlock()
	// Every datagram changed in one bit: nothing arrives, and the sender is told so.
	flip.Store(true)
	for range 2 {
		if err := a.Send(ctx, "b", message(2, 3000)); !errors.Is(err, ErrTimeout) && !errors.Is(err, ErrNoLink) {
			t.Fatalf("a message whose datagrams were changed: %v", err)
		}
	}
	if a.Up("b") {
		t.Error("the link is up after two messages in a row were not confirmed")
	}
	flip.Store(false)
	waitFor(t, "the link's return", func() bool { return a.Up("b") && a.Send(ctx, "b", message(3, 3000)) == nil })
	got := b.received()
	if len(got) != 2 {
		t.Fatalf("%d messages delivered, want the 2 that were sent whole", len(got))
	}
	for i, want := range []uint32{1, 3} {
		if id, ok := whole(got[i]); !ok || id != want {
			t.Errorf("delivered message %d: id %d, whole %v", i, id, ok)
		}
	}
	// The replayed datagrams came from a stranger's address too: the link still talks to its peer.
	if err := a.Send(ctx, "b", message(4, 100)); err != nil {
		t.Errorf("after the replay: %v", err)
	}
}

// A peer that is gone costs two messages their time, then the link is down and says so at once; a link nobody can be
// reached on fails, and is tried again only when asked after a while.
func TestDeadPeer(t *testing.T) {
	timing(t, &firstWait, 80*time.Millisecond)
	timing(t, &punchWindow, 300*time.Millisecond)
	timing(t, &retryAfter, 600*time.Millisecond)
	stun := stunServer(t)
	var probes atomic.Int32
	count := func(send func([]byte, netip.AddrPort)) func([]byte, netip.AddrPort) {
		return func(d []byte, to netip.AddrPort) { probes.Add(1); send(d, to) }
	}
	a, b := newEnd(t, "a", wire.NATStun, stun, count), newEnd(t, "b", wire.NATStun, stun, nil)
	connect(t, a, b)
	ctx := context.Background()
	if err := a.Send(ctx, "b", message(1, 2000)); err != nil {
		t.Fatal(err)
	}
	b.Close()
	for range 2 {
		if err := a.Send(ctx, "b", message(2, 2000)); !errors.Is(err, ErrTimeout) {
			t.Fatalf("to a peer that is gone: %v", err)
		}
	}
	t0 := time.Now()
	if err := a.Send(ctx, "b", message(3, 2000)); !errors.Is(err, ErrNoLink) || time.Since(t0) > 50*time.Millisecond {
		t.Errorf("to a link that is down: %v after %v", err, time.Since(t0))
	}
	if st := a.Stats(); st.Sent != 3 || st.Missed != 2 {
		t.Errorf("stats %+v", st)
	}
	before := probes.Load()
	time.Sleep(punchWindow + 100*time.Millisecond) // the try to find the peer again fails
	n := probes.Load()
	if n == before {
		t.Error("the link was not probed for after it went down")
	}
	la, _, _ := Negotiate(a.ann, b.ann)
	la.Peer = "b"
	a.Link(la) // asked for again too soon: nothing is sent
	time.Sleep(100 * time.Millisecond)
	if probes.Load() != n {
		t.Errorf("a failed link was probed %d more times before its retry time", probes.Load()-n)
	}
	time.Sleep(retryAfter)
	a.Link(la)
	waitFor(t, "the retry", func() bool { return probes.Load() > n })
}

// A link no session needs is closed, and one that is named stays.
func TestKeep(t *testing.T) {
	timing(t, &linkIdle, 150*time.Millisecond)
	stun := stunServer(t)
	a, b, c := newEnd(t, "a", "", stun, nil), newEnd(t, "b", "", stun, nil), newEnd(t, "c", "", stun, nil)
	connect(t, a, b)
	connect(t, a, c)
	stop := make(chan struct{})
	defer close(stop)
	go func() {
		for {
			select {
			case <-stop:
				return
			case <-time.After(20 * time.Millisecond):
				a.Keep(func(peer string) bool { return peer == "b" })
			}
		}
	}()
	waitFor(t, "the idle link's end", func() bool { return !a.Up("c") })
	time.Sleep(linkIdle)
	if !a.Up("b") {
		t.Error("the link in use was closed")
	}
	if err := a.Send(context.Background(), "c", []byte("x")); !errors.Is(err, ErrNoLink) {
		t.Errorf("over the closed link: %v", err)
	}
}

func TestLinkRefused(t *testing.T) {
	stun := stunServer(t)
	a, b := newEnd(t, "a", "", stun, nil), newEnd(t, "b", "", stun, nil)
	for name, l := range map[string]*wire.Link{
		"no address":       {Peer: "b", Pub: b.ann.Pub},
		"a name":           {Peer: "b", Pub: b.ann.Pub, Addrs: []string{"example.com:1"}},
		"IPv6":             {Peer: "b", Pub: b.ann.Pub, Addrs: []string{"[::1]:9"}},
		"port 0":           {Peer: "b", Pub: b.ann.Pub, Addrs: []string{"127.0.0.1:0"}},
		"a short key":      {Peer: "b", Pub: []byte("short"), Addrs: []string{b.ann.Addr}},
		"its own key":      {Peer: "b", Pub: a.ann.Pub, Addrs: []string{b.ann.Addr}},
		"a low-order key":  {Peer: "b", Pub: make([]byte, 32), Addrs: []string{b.ann.Addr}},
		"too many address": {Peer: "b", Pub: b.ann.Pub, Addrs: []string{b.ann.Addr, b.ann.Addr, b.ann.Addr, b.ann.Addr, b.ann.Addr}},
	} {
		if err := a.Link(l); err == nil {
			t.Errorf("%s: the link was taken", name)
		}
	}
	if err := a.Link(&wire.Link{Peer: "b", Pub: b.ann.Pub, Addrs: []string{b.ann.Addr}}); err != nil {
		t.Fatal(err)
	}
}

// A consumer that joined its bridge again comes back under a new name with the key it had. The link to it is made
// anew under that name, whether its own end kept the link (only it joined again) or made it anew as well (both did),
// and whichever end is the passive one.
func TestRejoin(t *testing.T) {
	timing(t, &aliveEvery, 50*time.Millisecond) // what a passive end that made the link anew hears of one that kept it
	for _, kinds := range [][2]string{{wire.NATStun, wire.NATStun}, {wire.NATMapped, wire.NATStun}, {wire.NATStun, wire.NATDirect}} {
		t.Run(kinds[0]+"-"+kinds[1], func(t *testing.T) {
			stun := stunServer(t)
			a, b := newEnd(t, "a", kinds[0], stun, nil), newEnd(t, "b", kinds[1], stun, nil)
			connect(t, a, b)
			ctx := context.Background()
			la, lb, _ := Negotiate(a.ann, b.ann)
			both := func(an, bn string, id uint32) { // a message each way, between a's name for b and b's for a
				t.Helper()
				waitFor(t, "the link under "+an+" and "+bn, func() bool { return a.Up(bn) && b.Up(an) })
				if err := a.Send(ctx, bn, message(id, 3000)); err != nil {
					t.Fatalf("a to %s: %v", bn, err)
				}
				if err := b.Send(ctx, an, message(id+1, 3000)); err != nil {
					t.Fatalf("b to %s: %v", an, err)
				}
			}
			both("a", "b", 0)
			la.Peer = "b2" // only b joined again
			if err := a.Link(la); err != nil {
				t.Fatalf("the name b2 for b's key: %v", err)
			}
			if a.Up("b") {
				t.Error("the link to the name b had is still there")
			}
			both("a", "b2", 2)
			la.Peer, lb.Peer = "b3", "a3" // their bridge started again: both did
			if err := a.Link(la); err != nil {
				t.Fatal(err)
			}
			if err := b.Link(lb); err != nil {
				t.Fatal(err)
			}
			both("a3", "b3", 4)
			for e, want := range map[*end][]string{a: {"b", "b2", "b3"}, b: {"a", "a", "a3"}} {
				e.mu.Lock()
				if !slices.Equal(e.from, want) {
					t.Errorf("%s got its messages from %v, want %v", e.name, e.from, want)
				}
				e.mu.Unlock()
			}
		})
	}
}

// gateway is the NAT's side of NAT-PMP, enough of it for a test: it grants every mapping for half of what was asked,
// at the external address ext, and counts the requests.
func gateway(t *testing.T, ext netip.Addr) (port string, maps *atomic.Int32) {
	t.Helper()
	c, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	maps = new(atomic.Int32)
	go func() {
		buf := make([]byte, 64)
		for {
			n, from, err := c.ReadFromUDPAddrPort(buf)
			if err != nil {
				return
			}
			resp := make([]byte, 8, 16)
			if n < 2 || buf[0] != 0 {
				continue
			}
			resp[1] = 128 + buf[1]
			switch {
			case buf[1] == 0:
				resp = append(resp, ext.AsSlice()...)
			case buf[1] == 1 && n >= 12:
				maps.Add(1)
				internal, life := binary.BigEndian.Uint16(buf[4:]), binary.BigEndian.Uint32(buf[8:])
				resp = binary.BigEndian.AppendUint32(binary.BigEndian.AppendUint16(binary.BigEndian.AppendUint16(resp, internal), internal+1), life/2)
			}
			c.WriteToUDPAddrPort(resp, from)
		}
	}()
	return strconv.Itoa(c.LocalAddr().(*net.UDPAddr).Port), maps
}

// A consumer whose bridge sees another address than its own asks its NAT for a port mapping, announces the mapped
// address, and asks again only when the mapping is half over.
func TestPortMapping(t *testing.T) {
	defer func(p string) { natpmpPort = p }(natpmpPort)
	ext := netip.MustParseAddr("203.0.113.77")
	var maps *atomic.Int32
	natpmpPort, maps = gateway(t, ext)
	stun := stunServer(t)
	e := newEnd(t, "a", "", stun, nil)
	behind := netip.MustParseAddr("192.168.7.20") // what the host believes its address is: not what the bridge sees
	ctx := context.Background()
	for range 3 {
		a, err := e.Announce(ctx, stun, behind, "127.0.0.1")
		want := netip.AddrPortFrom(ext, e.Port()+1).String()
		if err != nil || a.Kind != wire.NATMapped || a.Addr != want || a.Local != netip.AddrPortFrom(behind, e.Port()).String() {
			t.Fatalf("announced %+v, %v; want mapped at %s", a, err, want)
		}
	}
	if n := maps.Load(); n != 1 {
		t.Errorf("the NAT was asked for a mapping %d times in one lifetime", n)
	}
	e.Node.mu.Lock()
	e.Node.pm.next = time.Now() // half the lifetime is over
	e.Node.mu.Unlock()
	if a, err := e.Announce(ctx, stun, behind, "127.0.0.1"); err != nil || a.Kind != wire.NATMapped || maps.Load() != 2 {
		t.Errorf("at renewal: %+v, %v, asked %d times", a, err, maps.Load())
	}
	// No NAT-PMP at the gateway, or none asked for: the consumer is reached by hole punching.
	other := newEnd(t, "b", "", stun, nil)
	natpmpPort = "9" // nothing answers there
	for _, gw := range []string{"127.0.0.1", ""} {
		if a, err := other.Announce(ctx, stun, behind, gw); err != nil || a.Kind != wire.NATStun || a.Addr != netip.AddrPortFrom(loopback, other.Port()).String() {
			t.Errorf("gateway %q: announced %+v, %v", gw, a, err)
		}
	}
	if g := defaultGateway(netip.MustParseAddr("203.0.113.5")); g != "" && g != defaultGateway(behind) {
		t.Errorf("a gateway %q guessed for a public address", g)
	}
}

// How long a decode step's frame (17 blocks: 4096 floats) takes over a link that loses blocks, from Send to delivery.
// A measurement, not a check: on loopback a round trip is a tenth of a millisecond, so what shows is the price of
// repair, one round trip when the last block arrives and askAfter when it is among the lost.
func TestLossLatency(t *testing.T) {
	if testing.Short() {
		t.Skip("a measurement")
	}
	for _, loss := range []float64{0, 0.001, 0.01, 0.05} {
		stun := stunServer(t)
		data := func(d []byte) bool { return len(d) > 200 }
		var mu sync.Mutex
		var sent time.Time
		var took []time.Duration
		a := newEnd(t, "a", "", stun, lossy(9, loss, 0, 0, data))
		b := &end{name: "b"}
		n, err := listen("127.0.0.1:0", func(string, []byte) {
			mu.Lock()
			took = append(took, time.Since(sent))
			mu.Unlock()
		}, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(n.Close)
		b.Node = n
		if b.ann, err = n.Announce(context.Background(), stun, loopback, ""); err != nil {
			t.Fatal(err)
		}
		connect(t, a, b)
		const msgs = 2000
		confirmed := 0
		for i := range msgs {
			mu.Lock()
			sent = time.Now()
			mu.Unlock()
			if a.Send(context.Background(), "b", message(uint32(i), 4*4096+28)) == nil {
				confirmed++
			}
		}
		mu.Lock()
		slices.Sort(took)
		st := a.Stats()
		t.Logf("%4.1f%% of blocks lost: median %v, p99 %v, max %v; %d of %d frames repaired, %d not confirmed in time",
			100*loss, took[len(took)/2], took[len(took)*99/100], took[len(took)-1], st.Repaired, msgs, msgs-confirmed)
		mu.Unlock()
	}
}
