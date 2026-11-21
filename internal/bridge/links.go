package bridge

import (
	"fmt"
	"net/netip"

	"splitmeshai/internal/mesh"
	"splitmeshai/internal/wire"
)

// checkAnnounce refuses an announcement that is malformed, or that names another host than the one the consumer
// connects from (seen, its TCP address): its peers would send their probes there. A consumer that connects from the
// bridge's own host or network shows the bridge no public address to compare with, so its word is taken.
func checkAnnounce(a *wire.Announce, seen string) error {
	addr, err1 := netip.ParseAddrPort(a.Addr)
	local, err2 := netip.ParseAddrPort(a.Local)
	switch {
	case err1 != nil || err2 != nil || !addr.Addr().Is4() || !local.Addr().Is4() || addr.Port() == 0 || local.Port() == 0:
		return fmt.Errorf("the addresses %q and %q", a.Addr, a.Local)
	case a.Kind != wire.NATDirect && a.Kind != wire.NATMapped && a.Kind != wire.NATStun:
		return fmt.Errorf("the kind %q", a.Kind)
	case len(a.Pub) != 32:
		return fmt.Errorf("a key of %d bytes", len(a.Pub))
	}
	if tcp, err := netip.ParseAddrPort(seen); err == nil {
		if ip := tcp.Addr().Unmap(); ip.Is4() && !ip.IsLoopback() && !ip.IsPrivate() && !ip.IsLinkLocalUnicast() && ip != addr.Addr() {
			return fmt.Errorf("the address %s, while it connects from %s", addr.Addr(), ip)
		}
	}
	return nil
}

// link asks the two ends of every edge of a path for a direct link, when what they announced allows one. Asking for
// a link that exists changes nothing, so every session asks; one that cannot be made leaves the edge on the relay.
func (b *Bridge) link(path []*node) {
	n := len(path)
	for i, x := range path {
		if n == 1 || n == 2 && i == 1 { // a ring of one has no edge, and a ring of two one pair
			break
		}
		y := path[(i+1)%n]
		lx, ly, ok := mesh.Negotiate(x.announced(), y.announced())
		if !ok {
			continue
		}
		lx.Peer, ly.Peer = y.id, x.id
		x.send(&wire.Msg{Link: lx})
		y.send(&wire.Msg{Link: ly})
	}
}
