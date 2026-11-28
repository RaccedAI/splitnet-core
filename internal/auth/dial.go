package auth

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// Role is what a client connects to the bridge as; it is declared in the client's certificate, or by the path a
// browser asks for (AdmitWS).
type Role string

// The roles: four kinds of client, and a bridge peering with another bridge. An app runs sessions on tokens of its own
// making and has nothing else of a server's: it is what a page in a browser connects as, where a key is less safe than
// in a file.
const (
	RoleConsumer Role = "consumer"
	RoleServer   Role = "server"
	RolePull     Role = "pull"
	RoleApp      Role = "app"
	RoleBridge   Role = "bridge"
)

// Valid reports whether r is one of the roles.
func (r Role) Valid() bool {
	switch r {
	case RoleConsumer, RoleServer, RolePull, RoleApp, RoleBridge:
		return true
	}
	return false
}

// Verdict is the bridge's answer after the handshake, sent as one byte.
type Verdict byte

// The verdicts: refused, admitted, or recorded as a pending connection request.
const (
	Refused  Verdict = 0
	Admitted Verdict = 1
	Pending  Verdict = 2
)

// ErrRefused and ErrPending are what Dial wraps when the bridge did not admit the key.
var (
	ErrRefused = errors.New("key refused")
	ErrPending = errors.New("awaiting approval")
)

// Peer is a connecting client as the bridge sees it: its public key (as Public spells it), the role and host it declares
// in its certificate, and the address it came from.
type Peer struct {
	Key  string
	Role Role
	Host string
	Addr string
}

// Fingerprint is the peer key's short id ("" for a malformed key).
func (p Peer) Fingerprint() string {
	k, err := ParsePublic(p.Key)
	if err != nil {
		return ""
	}
	return Fingerprint(k)
}

// HandshakeTimeout bounds the TLS handshake plus the verdict on both sides.
const HandshakeTimeout = 5 * time.Second

// cert wraps k in the self-signed certificate TLS asks for; only the key and the common name in it are ever looked at.
func cert(k ed25519.PrivateKey, cn string) tls.Certificate {
	t := &x509.Certificate{SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: cn}}
	der, err := x509.CreateCertificate(rand.Reader, t, t, k.Public(), k)
	if err != nil {
		panic(err) // fixed template, ed25519 key: nothing here can fail
	}
	return tls.Certificate{Certificate: [][]byte{der}, PrivateKey: k}
}

// Dial connects to the bridge at addr as k in the given role, once the bridge has shown it holds a key trust accepts.
// After the handshake the bridge sends one verdict byte; a Pending or Refused verdict is returned wrapped in ErrPending
// or ErrRefused, with the line the bridge's operator would add to admit the key.
func Dial(ctx context.Context, addr string, k ed25519.PrivateKey, known string, role Role) (net.Conn, error) {
	if !role.Valid() {
		return nil, fmt.Errorf("auth: bad role %q", role)
	}
	host, _ := os.Hostname()
	deadline := time.Now().Add(HandshakeTimeout)
	d := &tls.Dialer{NetDialer: &net.Dialer{Deadline: deadline}, Config: &tls.Config{
		Certificates: []tls.Certificate{cert(k, string(role)+"@"+SanitizeName(host))},
		MinVersion:   tls.VersionTLS13,
		// No CA vouches for a bridge, so trust checks its key below; the handshake has already made it prove it holds it.
		InsecureSkipVerify: true,
	}}
	conn, err := d.DialContext(ctx, "tcp", addr)
	if err != nil {
		return nil, err
	}
	c := conn.(*tls.Conn)
	c.SetDeadline(deadline)
	stop := context.AfterFunc(ctx, func() { c.SetDeadline(time.Now()) })
	defer stop()
	v := []byte{0}
	if err = trust(addr, c.ConnectionState().PeerCertificates[0].PublicKey, k, known); err == nil {
		if _, err = io.ReadFull(c, v); err == nil {
			switch Verdict(v[0]) {
			case Admitted:
			case Pending:
				err = fmt.Errorf("%s: %w: it recorded a connection request for this key, which its operator can approve from the server's UI, or admit by adding this line to the bridge's authorized keys file (-authorized-keys, ~/.splitmesh/authorized_keys by default): %s",
					addr, ErrPending, "roles="+string(role)+" "+Line(k))
			default:
				err = fmt.Errorf("%s: %w: it does not admit this key as %s; ask its operator to add this line to the bridge's authorized keys file (-authorized-keys, ~/.splitmesh/authorized_keys by default): %s",
					addr, ErrRefused, role, "roles="+string(role)+" "+Line(k))
			}
		}
	}
	if err != nil {
		c.Close()
		return nil, err
	}
	c.SetDeadline(time.Time{})
	return c, nil
}

// Dialed describes the bridge at the other end of a connection that Dial returned: its key and the host its
// certificate names.
func Dialed(c net.Conn) (Peer, bool) {
	tc, ok := c.(*tls.Conn)
	if !ok || len(tc.ConnectionState().PeerCertificates) == 0 {
		return Peer{}, false
	}
	leaf := tc.ConnectionState().PeerCertificates[0]
	pub, ok := leaf.PublicKey.(ed25519.PublicKey)
	if !ok {
		return Peer{}, false
	}
	_, host, _ := strings.Cut(leaf.Subject.CommonName, "@")
	return Peer{Key: base64.StdEncoding.EncodeToString(pub), Role: RoleBridge, Host: SanitizeName(host), Addr: c.RemoteAddr().String()}, true
}

// Redial dials until it succeeds or ctx ends, waiting every between attempts. It logs an error when its text
// changes and again once a minute, so a long wait for approval stays visible without flooding the log.
func Redial(ctx context.Context, addr string, k ed25519.PrivateKey, known string, role Role, every time.Duration) (net.Conn, error) {
	last, logged := "", time.Time{}
	for {
		c, err := Dial(ctx, addr, k, known, role)
		if err == nil {
			return c, nil
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if s := err.Error(); s != last || time.Since(logged) >= time.Minute {
			log.Printf("waiting for bridge %s: %v", addr, err)
			last, logged = s, time.Now()
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(every):
		}
	}
}

// trust checks the key pub that the bridge at addr presented: it must be the client's own key own, or the one the
// known file pins for addr. An address with no line there yet gets one pinning pub. Processes dialing a new address
// together may each append that line; the first line for an address is the one that counts.
func trust(addr string, pub any, own ed25519.PrivateKey, known string) error {
	k, ok := pub.(ed25519.PublicKey)
	if !ok {
		return fmt.Errorf("%s presented a %T key (want ed25519)", addr, pub)
	}
	if k.Equal(own.Public()) {
		return nil
	}
	got := base64.StdEncoding.EncodeToString(k)
	b, err := os.ReadFile(known)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	for _, line := range strings.Split(string(b), "\n") {
		if f := strings.Fields(line); len(f) >= 2 && f[0] == addr {
			if f[1] != got {
				return fmt.Errorf("%s presented key %s, but %s pins %s for it, so it may not be your bridge; if its key did change, delete that line", addr, got, known, f[1])
			}
			return nil
		}
	}
	if err := os.MkdirAll(filepath.Dir(known), 0o700); err != nil {
		return err
	}
	f, err := os.OpenFile(known, os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o644)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(f, "%s %s\n", addr, got)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		log.Printf("pinned the key of bridge %s in %s on first contact: %s", addr, known, got)
	}
	return err
}
