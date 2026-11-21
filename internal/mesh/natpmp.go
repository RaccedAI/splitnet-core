package mesh

import (
	"encoding/binary"
	"errors"
	"fmt"
	"net"
	"net/netip"
	"os"
	"strconv"
	"strings"
	"time"
)

// NAT-PMP (RFC 6886): a host asks its NAT gateway for an explicit port mapping. Once granted, anyone can reach the
// host at the gateway's external address and the mapped port, with no hole punching.

var natpmpPort = "5351" // a variable for the tests, whose gateway cannot have it

// natpmpMap asks the gateway (host:port) to map an external UDP port to our internal one. It returns the public
// endpoint and the lifetime the gateway granted.
func natpmpMap(gateway string, internal int, lifetime time.Duration) (netip.AddrPort, time.Duration, error) {
	c, err := net.Dial("udp4", gateway)
	if err != nil {
		return netip.AddrPort{}, 0, err
	}
	defer c.Close()
	ext, err := natpmpCall(c, []byte{0, 0}, 128, 12) // opcode 0: what is your external address?
	if err != nil {
		return netip.AddrPort{}, 0, err
	}
	req := make([]byte, 12)
	req[1] = 1 // opcode 1: map UDP
	binary.BigEndian.PutUint16(req[4:], uint16(internal))
	binary.BigEndian.PutUint16(req[6:], uint16(internal)) // suggest the same external port
	binary.BigEndian.PutUint32(req[8:], uint32(lifetime/time.Second))
	m, err := natpmpCall(c, req, 129, 16)
	if err != nil {
		return netip.AddrPort{}, 0, err
	}
	ip, _ := netip.AddrFromSlice(ext[8:12])
	return netip.AddrPortFrom(ip, binary.BigEndian.Uint16(m[10:])), time.Duration(binary.BigEndian.Uint32(m[12:])) * time.Second, nil
}

// natpmpCall sends one request and returns the matching response of at least n bytes.
// ponytail: RFC 6886 retries nine times with doubling timeouts (over a minute); two quick tries are enough to tell
// whether a NAT on the same LAN speaks the protocol.
func natpmpCall(c net.Conn, req []byte, op byte, n int) ([]byte, error) {
	buf := make([]byte, 64)
	for range 2 {
		if _, err := c.Write(req); err != nil {
			return nil, err
		}
		c.SetReadDeadline(time.Now().Add(250 * time.Millisecond))
		m, err := c.Read(buf)
		if errors.Is(err, os.ErrDeadlineExceeded) {
			continue
		}
		if err != nil {
			return nil, err // typically "connection refused": nothing listens on the gateway's port 5351
		}
		if m >= 4 && buf[0] == 0 && buf[1] == op {
			if code := binary.BigEndian.Uint16(buf[2:]); code != 0 {
				return nil, fmt.Errorf("gateway refused, NAT-PMP result code %d", code)
			}
			if m >= n {
				return buf[:m], nil
			}
		}
	}
	return nil, errors.New("gateway does not answer NAT-PMP")
}

// defaultGateway is the IPv4 default gateway: from /proc/net/route where there is one (Linux), else a guess, the
// first address of local's /24.
// ponytail: the guess is right for most home routers and costs one unanswered request where it is wrong. Read the
// routing table (route -n get default) when that is not good enough; -natpmp <address> names the gateway meanwhile.
func defaultGateway(local netip.Addr) string {
	if b, err := os.ReadFile("/proc/net/route"); err == nil {
		for _, line := range strings.Split(string(b), "\n") {
			f := strings.Fields(line)
			if len(f) < 3 || f[1] != "00000000" {
				continue
			}
			if g, err := strconv.ParseUint(f[2], 16, 32); err == nil && g != 0 { // little-endian hex
				return net.IPv4(byte(g), byte(g>>8), byte(g>>16), byte(g>>24)).String()
			}
		}
		return ""
	}
	if !local.Is4() || !local.IsPrivate() {
		return ""
	}
	ip := local.As4()
	ip[3] = 1
	return netip.AddrFrom4(ip).String()
}
