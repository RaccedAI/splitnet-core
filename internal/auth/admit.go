package auth

import (
	"cmp"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/tls"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net"
	"net/url"
	"os"
	"strings"
	"time"

	"splitmeshai/internal/ws"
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
	if v, err := a.verdict(p, pub); err != nil {
		return a.refuse(c, p, v, err)
	}
	if _, err := c.Write([]byte{byte(Admitted)}); err != nil {
		c.Close()
		return nil, p, err
	}
	c.SetDeadline(time.Time{})
	return c, p, nil
}

// verdict is the bridge's answer to a peer that has proved it holds pub, with the reason when that is not Admitted.
func (a *Admitter) verdict(p Peer, pub ed25519.PublicKey) (Verdict, error) {
	v := Refused
	if pub.Equal(a.Key.Public()) {
		if p.Role == RoleBridge { // two bridges on one key would give their consumers the same node ids
			return Refused, fmt.Errorf("%s: %w: a peer bridge with this bridge's own key", p.Addr, ErrRefused)
		}
		v = Admitted
	} else if a.Decide != nil {
		v = a.Decide(p)
	}
	switch v {
	case Admitted:
		return v, nil
	case Pending:
		return v, fmt.Errorf("%s (%s@%s): %w", p.Addr, p.Role, p.Host, ErrPending)
	}
	return v, fmt.Errorf("%s (%s@%s): %w", p.Addr, p.Role, p.Host, ErrRefused)
}

// refuse sends the verdict, closes the connection and returns err.
func (a *Admitter) refuse(c *tls.Conn, p Peer, v Verdict, err error) (net.Conn, Peer, error) {
	c.Write([]byte{byte(v)})
	c.Close()
	return nil, p, err
}

// WSPath is where a bridge's WebSocket port takes a browser: at WSPath and the role it connects as.
const WSPath = "/ws/"

// wsProof is what a browser signs to be admitted: the role it asks for, the key the bridge showed and the bridge's
// challenge, behind words that nothing else a key signs begins with. The role keeps the signature from serving
// another one, and the challenge from serving twice.
func wsProof(role Role, bridge, challenge string) []byte {
	return []byte("splitmesh ws 1 " + string(role) + " " + bridge + " " + challenge)
}

// AdmitWS is Admit for a browser, which can show no certificate. On its WebSocket c the bridge sends a challenge and
// its own key, the browser answers with its key, a name and its signature (wsProof), and the bridge sends the
// verdict: three JSON documents. role is what the browser asked to be, and addr where it connects from. origin is the
// Origin of its page ("" from what is no browser): its host goes before the name, with an @ between, since a page
// chooses its name and cannot choose its origin. The peer's key is spelled as Public spells one, whatever the browser
// sent. The connection is closed unless the peer is admitted.
//
// Nothing ties the signature to this connection, as a certificate is tied to its TLS session: a bridge that a browser
// trusts wrongly can pass another bridge's challenge on and be admitted there as that browser. So the port belongs
// behind TLS, and a page should know its bridge by the key it shows.
func (a *Admitter) AdmitWS(c net.Conn, role Role, addr, origin string) (Peer, error) {
	c.SetDeadline(time.Now().Add(cmp.Or(a.Timeout, HandshakeTimeout)))
	p := Peer{Role: role, Addr: addr}
	nonce := make([]byte, 32)
	rand.Read(nonce)
	challenge := base64.StdEncoding.EncodeToString(nonce)
	enc := json.NewEncoder(c)
	var hello struct{ Key, Host, Sig string }
	err := enc.Encode(struct{ Challenge, Key string }{challenge, Public(a.Key)})
	if err == nil {
		err = json.NewDecoder(c).Decode(&hello)
	}
	if err != nil {
		c.Close()
		return p, fmt.Errorf("%s: %w", p.Addr, err)
	}
	v := Refused
	pub, err := ParsePublic(hello.Key) // first: Verify takes no key of another length
	if sig, _ := base64.StdEncoding.DecodeString(hello.Sig); err != nil || !ed25519.Verify(pub, wsProof(role, Public(a.Key), challenge), sig) {
		err = fmt.Errorf("%s: %w: it sent no key, or not that key's signature of the challenge", p.Addr, ErrRefused)
	} else {
		p.Key, p.Host = base64.StdEncoding.EncodeToString(pub), strings.ReplaceAll(hello.Host, "@", "")
		if u, err := url.Parse(origin); err == nil && u.Host != "" {
			p.Host = strings.ReplaceAll(u.Host, ":", "-") + "@" + p.Host
		}
		p.Host = SanitizeName(p.Host)
		v, err = a.verdict(p, pub)
	}
	if werr := enc.Encode(struct{ Verdict Verdict }{v}); err == nil {
		err = werr
	}
	if err != nil {
		c.Close()
		return p, err
	}
	c.SetDeadline(time.Time{})
	return p, nil
}

// DialWS is Dial through a bridge's WebSocket port, the way a browser comes: it opens ws://addr/ws/<role>, signs the
// bridge's challenge with k and reads the verdict. The messages on the connection it returns are JSON. Go's own peers
// dial the TLS port: this is for the tests, which have no browser.
func DialWS(ctx context.Context, addr string, k ed25519.PrivateKey, role Role) (net.Conn, error) {
	c, err := ws.Dial(ctx, "ws://"+addr+WSPath+string(role), 16<<20)
	if err != nil {
		return nil, err
	}
	c.SetDeadline(time.Now().Add(HandshakeTimeout))
	host, _ := os.Hostname()
	var ask struct{ Challenge, Key string }
	var answer struct{ Verdict Verdict }
	dec := json.NewDecoder(c)
	if err = dec.Decode(&ask); err == nil {
		sig := ed25519.Sign(k, wsProof(role, ask.Key, ask.Challenge))
		if err = json.NewEncoder(c).Encode(map[string]string{"Key": Public(k), "Host": host, "Sig": base64.StdEncoding.EncodeToString(sig)}); err == nil {
			err = dec.Decode(&answer)
		}
	}
	switch {
	case err != nil:
	case answer.Verdict == Pending:
		err = fmt.Errorf("%s: %w", addr, ErrPending)
	case answer.Verdict != Admitted:
		err = fmt.Errorf("%s: %w", addr, ErrRefused)
	}
	if err != nil {
		c.Close()
		return nil, err
	}
	c.SetDeadline(time.Time{})
	return c, nil
}
