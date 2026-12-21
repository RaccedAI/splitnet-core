package consumer

import (
	"cmp"
	"context"
	"fmt"
	"log"
	"maps"
	"net"
	"net/netip"
	"time"

	"splitmeshai/internal/mesh"
	"splitmeshai/internal/wire"
)

const (
	// warmEvery is how often a warm frame goes along each relayed edge, while nothing waits in the connection's queue.
	// A TCP sender that was idle for a round trip or so starts over with a small window, which costs a large frame
	// several round trips; a session's steps are further apart than that.
	warmEvery = 100 * time.Millisecond
	// keepEvery is how often the links are told which of them the sessions still need.
	keepEvery = 10 * time.Second
	// rttEvery is how often the bridge is told the links' round trips, when they changed. A link's first one, and a
	// link that is gone, are told at once.
	rttEvery = 2 * time.Second
)

// send hands a stage's frame to its successor: over their direct link when one is up and the frame fits it, through
// the bridges when not, or when the link does not confirm the frame in time. A frame of one datagram goes both ways
// at once, since losing it would cost the session that whole time; the link does not hold one that it lost against
// itself. The stage after takes whichever copy comes first and drops the other by its position.
func (c *Consumer) send(st *stage, f *wire.Frame) error {
	b := f.Append(make([]byte, 0, f.Size()))
	succ := st.a.Succ
	relay := func() error {
		m := &wire.Msg{To: succ, Relay: &wire.Relay{Session: f.Session, Frame: b}}
		if len(b) > mesh.MaxMsg { // a pass of a prompt: the next one waits here, not in the connection's queue
			return st.conn.SendAlone(st.ctx, m)
		}
		return st.conn.SendWait(st.ctx, m)
	}
	switch {
	case c.mesh == nil || len(b) > mesh.MaxMsg || !c.mesh.Up(succ):
		return relay()
	case len(b) <= mesh.BlockLen:
		go c.mesh.Send(st.ctx, succ, b)
		return relay()
	}
	go func() { // the stage does not wait for the link: its next frame comes once this one has arrived, or is one that the stage after holds for its turn
		if c.mesh.Send(st.ctx, succ, b) != nil && st.ctx.Err() == nil {
			relay()
		}
	}()
	return nil
}

// upkeep looks after the consumer's edges for as long as a bridge connection lasts: it tells the bridge how the socket
// of the direct links can be reached and what their round trips are, keeps the links the sessions need, and sends a
// warm frame along every edge that is relayed, when the connection has nothing else to write.
func (c *Consumer) upkeep(wc *wire.Conn, conn net.Conn) {
	if c.mesh != nil {
		go c.announce(wc, conn)
	}
	t := time.NewTicker(warmEvery)
	defer t.Stop()
	var told map[string]time.Duration // the links' round trips as the bridge was last told them
	for i := 0; ; i++ {
		select {
		case <-wc.Done():
			return
		case <-t.C:
		}
		succ, used := map[string]uint64{}, map[string]bool{} // a session for each successor; every neighbour
		c.mu.Lock()
		for id, st := range c.stages {
			if !st.a.First || !st.a.Head { // a ring of one has no edge
				succ[st.a.Succ], used[st.a.Succ], used[st.a.Pred] = id, true, true
			}
		}
		c.mu.Unlock()
		for to, session := range succ {
			if (c.mesh == nil || !c.mesh.Up(to)) && wc.Queued() == 0 { // a connection with frames to write is warm
				f := wire.Frame{Kind: wire.KindWarm, Session: session}
				wc.Offer(&wire.Msg{To: to, Relay: &wire.Relay{Session: session, Frame: f.Append(nil)}})
			}
		}
		if c.mesh != nil && i%int(keepEvery/warmEvery) == 0 {
			c.mesh.Keep(func(peer string) bool { return used[peer] })
		}
		if c.mesh != nil { // a consumer without links says nothing
			if rtt := c.mesh.RTTs(); len(rtt) != len(told) || i%int(rttEvery/warmEvery) == 0 && !maps.Equal(rtt, told) {
				told = rtt
				wc.Offer(&wire.Msg{Links: &wire.Links{RTT: rtt}})
			}
		}
	}
}

// announce tells the bridge how other consumers can reach the socket of the direct links, and again when that
// changes. The bridge answers STUN on the UDP port of the number of its TCP port; the links are IPv4, so that is where
// it is asked, whichever way the connection to it went. Asking every mesh.KeepAlive is also what keeps a NAT's
// mapping for the socket alive.
func (c *Consumer) announce(wc *wire.Conn, conn net.Conn) {
	bridge := cmp.Or(c.cfg.STUN, c.bridge, conn.RemoteAddr().String())
	var stun netip.AddrPort
	var local netip.Addr
	ua, err := net.ResolveUDPAddr("udp4", bridge)
	if err == nil {
		var probe net.Conn // connecting a UDP socket sends nothing: it only says which of this host's addresses leads there
		if probe, err = net.Dial("udp4", ua.String()); err == nil {
			stun, local = ua.AddrPort(), probe.LocalAddr().(*net.UDPAddr).AddrPort().Addr()
			probe.Close()
		}
	}
	if err != nil {
		log.Printf("no direct links: they need the bridge's IPv4 address: %v", err)
		return
	}
	last := ""
	for {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		a, err := c.mesh.Announce(ctx, netip.AddrPortFrom(stun.Addr().Unmap(), stun.Port()), local.Unmap(), c.cfg.Gateway)
		cancel()
		switch said := fmt.Sprint(err); {
		case err != nil && said != last:
			last = said
			log.Printf("no direct links: %v", err)
		case err == nil && a.Addr+" "+a.Kind != last:
			last = a.Addr + " " + a.Kind
			log.Printf("direct links: other consumers reach this one at %s (%s)", a.Addr, a.Kind)
			wc.Send(&wire.Msg{Announce: a})
		}
		select {
		case <-wc.Done():
			return
		case <-time.After(mesh.KeepAlive):
		}
	}
}
