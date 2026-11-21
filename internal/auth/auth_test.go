package auth

import (
	"context"
	"crypto/ed25519"
	"errors"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// loadKey creates the key file dir/name, or reloads it.
func loadKey(t *testing.T, dir, name string) ed25519.PrivateKey {
	t.Helper()
	k, err := LoadKey(filepath.Join(dir, name))
	if err != nil {
		t.Fatal(err)
	}
	return k
}

// echoBridge runs a bridge on addr (port 0: any) that admits through adm and echoes what admitted peers send. It
// returns the address it listens on, the peers it saw, and a func that stops listening.
func echoBridge(t *testing.T, addr string, adm *Admitter) (string, func() []Peer, func()) {
	t.Helper()
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	var peers []Peer
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			go func() {
				c, p, err := adm.Admit(conn)
				mu.Lock()
				peers = append(peers, p)
				mu.Unlock()
				if err == nil {
					io.Copy(c, c)
				}
			}()
		}
	}()
	seen := func() []Peer { mu.Lock(); defer mu.Unlock(); return append([]Peer(nil), peers...) }
	return ln.Addr().String(), seen, func() { ln.Close() }
}

// decideFrom admits the keys listed in a for the role they ask, refusing everything else.
func decideFrom(a *Authorized) func(Peer) Verdict {
	return func(p Peer) Verdict {
		if e, ok, _ := a.Lookup(p.Key); ok && e.Allows(p.Role) {
			return Admitted
		}
		return Refused
	}
}

func echo(t *testing.T, c net.Conn) {
	t.Helper()
	got := make([]byte, 2)
	if _, err := c.Write([]byte("hi")); err != nil {
		t.Fatal(err)
	}
	if _, err := io.ReadFull(c, got); err != nil || string(got) != "hi" {
		t.Fatalf("echo through the bridge: %q, %v", got, err)
	}
}

// A key the bridge lists and the bridge host's own key get in and can talk; any other key is refused with the line
// that would admit it; the bridge learns the peer's key, role and host from the certificate.
func TestDialAdmit(t *testing.T) {
	dir := t.TempDir()
	listed, own, stranger := loadKey(t, dir, "listed"), loadKey(t, dir, "own"), loadKey(t, dir, "stranger")
	if !loadKey(t, dir, "listed").Equal(listed) {
		t.Fatal("reloading a key gave a different one")
	}
	authorized := NewAuthorized(filepath.Join(dir, "authorized_keys"))
	if err := os.WriteFile(authorized.Path(), []byte("# comment\n\n"+Line(listed)+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	addr, seen, stop := echoBridge(t, "127.0.0.1:0", &Admitter{Key: own, Decide: decideFrom(authorized)})
	defer stop()
	known := KnownBridges(filepath.Join(dir, "listed"))
	ctx := context.Background()
	for _, k := range []ed25519.PrivateKey{listed, own} {
		c, err := Dial(ctx, addr, k, known, RoleConsumer)
		if err != nil {
			t.Fatal(err)
		}
		echo(t, c)
		c.Close()
	}
	_, err := Dial(ctx, addr, stranger, known, RoleServer)
	if !errors.Is(err, ErrRefused) || !strings.Contains(err.Error(), Line(stranger)) {
		t.Fatalf("an unlisted key: %v, want ErrRefused naming its line", err)
	}
	host, _ := os.Hostname()
	var strangerPeer Peer
	for _, p := range seen() {
		if p.Key == Public(stranger) {
			strangerPeer = p
		}
	}
	if strangerPeer.Role != RoleServer || strangerPeer.Host != SanitizeName(host) || strangerPeer.Fingerprint() != Fingerprint(stranger.Public().(ed25519.PublicKey)) {
		t.Fatalf("peer seen by the bridge: %+v", strangerPeer)
	}
}

// A Pending verdict reaches the client as ErrPending; a role the line does not grant is refused.
func TestVerdictsAndRoles(t *testing.T) {
	dir := t.TempDir()
	consumer, own := loadKey(t, dir, "consumer"), loadKey(t, dir, "own")
	authorized := NewAuthorized(filepath.Join(dir, "authorized_keys"))
	if err := authorized.Add(Public(consumer), RoleConsumer, "gpu box"); err != nil {
		t.Fatal(err)
	}
	decide := func(p Peer) Verdict {
		if e, ok, _ := authorized.Lookup(p.Key); ok && e.Allows(p.Role) {
			return Admitted
		}
		return Pending
	}
	addr, _, stop := echoBridge(t, "127.0.0.1:0", &Admitter{Key: own, Decide: decide})
	defer stop()
	known := KnownBridges(filepath.Join(dir, "consumer"))
	c, err := Dial(context.Background(), addr, consumer, known, RoleConsumer)
	if err != nil {
		t.Fatal(err)
	}
	echo(t, c)
	c.Close()
	if _, err := Dial(context.Background(), addr, consumer, known, RoleServer); !errors.Is(err, ErrPending) {
		t.Fatalf("the consumer key as a server: %v, want ErrPending", err)
	}
	if _, err := Dial(context.Background(), addr, consumer, known, Role("admin")); err == nil {
		t.Fatal("an invalid role dialed")
	}
}

// A peer that never finishes the handshake is dropped at the admitter's timeout, not held forever.
func TestStalledHandshake(t *testing.T) {
	own := loadKey(t, t.TempDir(), "own")
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	raw, err := net.Dial("tcp", ln.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	conn, err := ln.Accept()
	if err != nil {
		t.Fatal(err)
	}
	adm := &Admitter{Key: own, Timeout: 200 * time.Millisecond}
	t0 := time.Now()
	if _, _, err := adm.Admit(conn); err == nil {
		t.Fatal("a silent peer was admitted")
	}
	if d := time.Since(t0); d > 2*time.Second {
		t.Fatalf("Admit took %s on a silent peer", d)
	}
}

// A client pins the key a bridge presents on first contact and refuses another key on that address until the line is
// deleted; a bridge presenting the client's own key (a bridge on the client's host) needs no pin.
func TestPinBridge(t *testing.T) {
	dir := t.TempDir()
	client, first, second := loadKey(t, dir, "client"), loadKey(t, dir, "first"), loadKey(t, dir, "second")
	authorized := NewAuthorized(filepath.Join(dir, "authorized_keys"))
	if err := authorized.Add(Public(client), RoleServer, "me"); err != nil {
		t.Fatal(err)
	}
	known := KnownBridges(filepath.Join(dir, "client"))
	dial := func(addr string) error {
		c, err := Dial(context.Background(), addr, client, known, RoleServer)
		if err == nil {
			c.Close()
		}
		return err
	}
	pins := func() string { b, _ := os.ReadFile(known); return string(b) }

	addr, _, stop := echoBridge(t, "127.0.0.1:0", &Admitter{Key: first, Decide: decideFrom(authorized)})
	for range 2 { // first contact pins, the second dial checks the pin
		if err := dial(addr); err != nil {
			t.Fatal(err)
		}
	}
	if want := addr + " " + Public(first) + "\n"; pins() != want {
		t.Fatalf("known_bridges after two dials: %q, want %q", pins(), want)
	}
	stop()
	_, _, stop = echoBridge(t, addr, &Admitter{Key: second, Decide: decideFrom(authorized)})
	if err := dial(addr); err == nil || !strings.Contains(err.Error(), "pins "+Public(first)) {
		t.Fatalf("another key on a pinned address: %v, want a refusal naming the pin", err)
	}
	if err := os.WriteFile(known, nil, 0o644); err != nil { // the operator deletes the line
		t.Fatal(err)
	}
	if err := dial(addr); err != nil {
		t.Fatal(err)
	}
	stop()
	_, _, stop = echoBridge(t, addr, &Admitter{Key: client})
	defer stop()
	if err := dial(addr); err != nil || pins() != addr+" "+Public(second)+"\n" {
		t.Fatalf("a bridge presenting the client's own key: %v, known_bridges %q (want it unchanged)", err, pins())
	}
}

// Redial keeps trying until the bridge admits the key, and gives up when the context ends.
func TestRedial(t *testing.T) {
	dir := t.TempDir()
	client, own := loadKey(t, dir, "client"), loadKey(t, dir, "own")
	authorized := NewAuthorized(filepath.Join(dir, "authorized_keys"))
	addr, _, stop := echoBridge(t, "127.0.0.1:0", &Admitter{Key: own, Decide: decideFrom(authorized)})
	defer stop()
	known := KnownBridges(filepath.Join(dir, "client"))
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	if _, err := Redial(ctx, addr, client, known, RolePull, 50*time.Millisecond); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Redial of a refused key: %v, want the context's deadline", err)
	}
	go func() {
		time.Sleep(100 * time.Millisecond)
		authorized.Add(Public(client), RolePull, "later")
	}()
	c, err := Redial(context.Background(), addr, client, known, RolePull, 50*time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	echo(t, c)
	c.Close()
}
