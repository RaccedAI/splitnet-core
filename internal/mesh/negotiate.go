package mesh

import (
	"net/netip"

	"splitmeshai/internal/wire"
)

var cgnat = netip.MustParsePrefix("100.64.0.0/10") // carrier-grade NAT, and the overlay networks that borrow it

// reach ranks how far away an address can be dialled from: this host only, its private network, anywhere.
func reach(a netip.Addr) int {
	switch {
	case a.IsLoopback():
		return 0
	case a.IsPrivate() || a.IsLinkLocalUnicast() || cgnat.Contains(a):
		return 1
	}
	return 2
}

// Negotiate decides how two consumers link up, from what each announced to its bridge. ok is false when they stay on
// the relay: one of them has no UDP, or their addresses are of different reach (a consumer on its bridge's own network
// shows a private address, which one that came in from outside cannot dial). Otherwise la is the Link for a and lb the
// one for b, without the peer's name:
//   - A consumer that can be dialled (no NAT in front of it, or one that granted it a port mapping) stays passive,
//     silent until the other dials it, so it never sends into a NAT uninvited. Of two such, the one with the greater
//     address is dialled.
//   - Otherwise both are behind NATs and send at once to the address each one's bridge saw: a hole punch.
//   - Two behind the same public address also try each other's own address, since few NATs turn a packet for their
//     own public address back inside.
func Negotiate(a, b *wire.Announce) (la, lb *wire.Link, ok bool) {
	if a == nil || b == nil {
		return nil, nil, false
	}
	pa, ea := netip.ParseAddrPort(a.Addr)
	pb, eb := netip.ParseAddrPort(b.Addr)
	if ea != nil || eb != nil || reach(pa.Addr()) != reach(pb.Addr()) {
		return nil, nil, false
	}
	la = &wire.Link{Addrs: []string{b.Addr}, Pub: b.Pub, Method: wire.NATStun}
	lb = &wire.Link{Addrs: []string{a.Addr}, Pub: a.Pub, Method: wire.NATStun}
	if pa.Addr() == pb.Addr() {
		if b.Local != b.Addr {
			la.Addrs = append(la.Addrs, b.Local)
		}
		if a.Local != a.Addr {
			lb.Addrs = append(lb.Addrs, a.Local)
		}
	}
	open := func(x *wire.Announce) bool { return x.Kind == wire.NATDirect || x.Kind == wire.NATMapped }
	switch {
	case open(a) && (!open(b) || a.Addr > b.Addr):
		la.Passive, la.Method, lb.Method = true, a.Kind, a.Kind
	case open(b):
		lb.Passive, la.Method, lb.Method = true, b.Kind, b.Kind
	}
	return la, lb, true
}
