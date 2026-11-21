package mesh

import (
	"encoding/binary"
	"errors"
	"net"
	"net/netip"
)

// STUN (RFC 5389), as much of it as a consumer needs to learn the address its socket sends from: a Binding Request
// and its Success answer with XOR-MAPPED-ADDRESS, IPv4 only. The consumer's bridge answers, on the UDP port of the
// same number as its TCP port.

const stunCookie = 0x2112A442

// isSTUN tells a STUN message from a sealed datagram that no link claimed: its first two bits are zero and bytes 4..8
// hold the cookie.
func isSTUN(b []byte) bool {
	return len(b) >= 20 && b[0]&0xC0 == 0 && binary.BigEndian.Uint32(b[4:]) == stunCookie
}

func stunRequest(txid [12]byte) []byte {
	b := make([]byte, 20)
	binary.BigEndian.PutUint16(b, 0x0001)
	binary.BigEndian.PutUint32(b[4:], stunCookie)
	copy(b[8:], txid[:])
	return b
}

// stunResponse answers the binding request req with the address it came from, or returns nil for anything else.
func stunResponse(req []byte, from netip.AddrPort) []byte {
	if !from.Addr().Is4() || !isSTUN(req) || binary.BigEndian.Uint16(req) != 0x0001 {
		return nil
	}
	ip := from.Addr().As4()
	b := make([]byte, 32)
	binary.BigEndian.PutUint16(b, 0x0101)
	binary.BigEndian.PutUint16(b[2:], 12)
	copy(b[4:20], req[4:20])                   // cookie + transaction id
	binary.BigEndian.PutUint16(b[20:], 0x0020) // XOR-MAPPED-ADDRESS
	binary.BigEndian.PutUint16(b[22:], 8)
	b[25] = 1 // IPv4
	binary.BigEndian.PutUint16(b[26:], from.Port()^uint16(stunCookie>>16))
	binary.BigEndian.PutUint32(b[28:], binary.BigEndian.Uint32(ip[:])^stunCookie)
	return b
}

// stunParse reads the address out of the answer to the request txid.
func stunParse(b []byte, txid [12]byte) (netip.AddrPort, bool) {
	if !isSTUN(b) || binary.BigEndian.Uint16(b) != 0x0101 || [12]byte(b[8:20]) != txid {
		return netip.AddrPort{}, false
	}
	attrs := b[20:]
	if n := int(binary.BigEndian.Uint16(b[2:])); n < len(attrs) {
		attrs = attrs[:n]
	}
	for len(attrs) >= 4 {
		typ, n := binary.BigEndian.Uint16(attrs), int(binary.BigEndian.Uint16(attrs[2:]))
		if len(attrs) < 4+n {
			break
		}
		if v := attrs[4 : 4+n]; typ == 0x0020 && n >= 8 && v[1] == 1 {
			var ip [4]byte
			binary.BigEndian.PutUint32(ip[:], binary.BigEndian.Uint32(v[4:])^stunCookie)
			return netip.AddrPortFrom(netip.AddrFrom4(ip), binary.BigEndian.Uint16(v[2:])^uint16(stunCookie>>16)), true
		}
		adv := 4 + (n+3)&^3 // attributes are padded to 4 bytes
		if adv > len(attrs) {
			break
		}
		attrs = attrs[adv:]
	}
	return netip.AddrPort{}, false
}

// ServeSTUN answers the binding requests that arrive on c with the address each came from, until c is closed.
func ServeSTUN(c *net.UDPConn) error {
	buf := make([]byte, 512)
	for {
		n, from, err := c.ReadFromUDPAddrPort(buf)
		if err != nil {
			if errors.Is(err, net.ErrClosed) {
				return nil
			}
			return err
		}
		from = netip.AddrPortFrom(from.Addr().Unmap(), from.Port())
		if r := stunResponse(buf[:n], from); r != nil {
			c.WriteToUDPAddrPort(r, from)
		}
	}
}
