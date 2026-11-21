package auth

import (
	"crypto/ed25519"
	"crypto/tls"
	"encoding/base64"
	"fmt"
	"net"
	"os"
	"strings"
	"time"
)

// Admitter is the bridge's side of Dial. Decide says whether a peer other than the bridge host itself gets in; nil
// admits only the bridge's own key.
type Admitter struct {
	Key     ed25519.PrivateKey
	Decide  func(Peer) Verdict
	Timeout time.Duration // handshake plus verdict; 0 means HandshakeTimeout
}

// Admit runs the TLS handshake on conn, reads the peer's role and host from its certificate, asks Decide and writes
// the verdict. It returns the TLS connection only when the peer is admitted; otherwise it closes the connection and
// returns ErrPending or ErrRefused (wrapped). Peer is filled in whenever the handshake completed.
func (a *Admitter) Admit(conn net.Conn) (net.Conn, Peer, error) {
	host, _ := os.Hostname()
	c := tls.Server(conn, &tls.Config{
		Certificates: []tls.Certificate{cert(a.Key, "bridge@"+SanitizeName(host))},
		ClientAuth:   tls.RequireAnyClientCert,
		MinVersion:   tls.VersionTLS13,
	})
	timeout := a.Timeout
	if timeout == 0 {
		timeout = HandshakeTimeout
	}
	c.SetDeadline(time.Now().Add(timeout)) // drop whatever connects but never finishes the handshake
	if err := c.Handshake(); err != nil {
		c.Close()
		return nil, Peer{}, fmt.Errorf("%s: %w", conn.RemoteAddr(), err)
	}
	leaf := c.ConnectionState().PeerCertificates[0]
	p := Peer{Addr: conn.RemoteAddr().String()}
	pub, ok := leaf.PublicKey.(ed25519.PublicKey)
	if !ok {
		return a.refuse(c, p, Refused, fmt.Errorf("%s: %w: %T key (want ed25519)", p.Addr, ErrRefused, leaf.PublicKey))
	}
	p.Key = base64.StdEncoding.EncodeToString(pub)
	role, h, _ := strings.Cut(leaf.Subject.CommonName, "@")
	p.Role, p.Host = Role(role), SanitizeName(strings.ReplaceAll(h, "@", ""))
	if !p.Role.Valid() {
		return a.refuse(c, p, Refused, fmt.Errorf("%s: %w: no valid role in its certificate (%.64q)", p.Addr, ErrRefused, leaf.Subject.CommonName))
	}
	v := Refused
	if pub.Equal(a.Key.Public()) {
		if p.Role == RoleBridge { // two bridges on one key would give their consumers the same node ids
			return a.refuse(c, p, Refused, fmt.Errorf("%s: %w: a peer bridge with this bridge's own key", p.Addr, ErrRefused))
		}
		v = Admitted
	} else if a.Decide != nil {
		v = a.Decide(p)
	}
	if v != Admitted {
		err := ErrRefused
		if v == Pending {
			err = ErrPending
		}
		return a.refuse(c, p, v, fmt.Errorf("%s (%s@%s): %w", p.Addr, p.Role, p.Host, err))
	}
	if _, err := c.Write([]byte{byte(Admitted)}); err != nil {
		c.Close()
		return nil, p, err
	}
	c.SetDeadline(time.Time{})
	return c, p, nil
}

// refuse sends the verdict, closes the connection and returns err.
func (a *Admitter) refuse(c *tls.Conn, p Peer, v Verdict, err error) (net.Conn, Peer, error) {
	c.Write([]byte{byte(v)})
	c.Close()
	return nil, p, err
}
