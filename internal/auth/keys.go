// Package auth lets the bridge and its clients (servers, consumers and pull) know each other by public key. Each of
// them holds an ed25519 key (created on first use) and presents it as its TLS certificate, whose common name also
// declares the client's role and hostname. The bridge lets a client in only if the client's key is listed in its
// authorized keys file for that role or is the bridge host's own key; otherwise it records a connection request its
// operator can approve. A client trusts the bridge only if the bridge presents the client's own key (a bridge on the
// same host) or the key pinned for that address in the client's known_bridges file, which pins the first key an
// address presents (trust on first use, like ssh's known_hosts). A page in a browser can present no certificate: on
// the bridge's WebSocket port it signs a challenge with its key instead (AdmitWS), and is let in by the same rules.
package auth

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"encoding/hex"
	"encoding/pem"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"os"
	"path/filepath"
)

var (
	dir = func() string { home, _ := os.UserHomeDir(); return filepath.Join(home, ".splitmesh") }()
	// KeyFile is this host's key: servers, consumers and pull present it to the bridge, and a bridge presents it to
	// them and admits it unlisted.
	KeyFile = filepath.Join(dir, "key")
	// AuthorizedFile lists the other keys a bridge admits, one per line: "[roles=consumer,server ]<key> [comment]".
	AuthorizedFile = filepath.Join(dir, "authorized_keys")
	// AdminTokenFile holds the server's admin token.
	AdminTokenFile = filepath.Join(dir, "admin_token")
)

// KnownBridges is where a client whose key is in keyFile pins the keys of the bridges it dials, one "address key" line
// each: next to the key file, so -key moves both.
func KnownBridges(keyFile string) string {
	return filepath.Join(filepath.Dir(keyFile), "known_bridges")
}

// LoadKey reads the private key at path, generating it on first use.
func LoadKey(path string) (ed25519.PrivateKey, error) {
	k, err := readKey(path)
	if !errors.Is(err, fs.ErrNotExist) {
		return k, err
	}
	if _, k, err = ed25519.GenerateKey(rand.Reader); err != nil {
		return nil, err
	}
	der, err := x509.MarshalPKCS8PrivateKey(k)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".key-*")
	if err != nil {
		return nil, err
	}
	defer os.Remove(tmp.Name())
	_, err = tmp.Write(pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der}))
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return nil, err
	}
	// Link, not rename: a process starting alongside this one may have created the key first, and theirs must stay.
	if err := os.Link(tmp.Name(), path); err == nil {
		log.Printf("generated key %s (public key %s)", path, Public(k))
	} else if !errors.Is(err, fs.ErrExist) {
		return nil, err
	}
	return readKey(path)
}

func readKey(path string) (ed25519.PrivateKey, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	blk, _ := pem.Decode(b)
	if blk == nil {
		return nil, fmt.Errorf("%s: no PEM key", path)
	}
	k, err := x509.ParsePKCS8PrivateKey(blk.Bytes)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	ek, ok := k.(ed25519.PrivateKey)
	if !ok {
		return nil, fmt.Errorf("%s: not an ed25519 key", path)
	}
	return ek, nil
}

// Public is k's public key as authorized_keys and known_bridges lines spell it.
func Public(k ed25519.PrivateKey) string {
	return base64.StdEncoding.EncodeToString(k.Public().(ed25519.PublicKey))
}

// Line is k's entry for a bridge's authorized keys: the public key, then this host's name as a comment.
func Line(k ed25519.PrivateKey) string {
	host, _ := os.Hostname()
	return Public(k) + " " + SanitizeName(host)
}

// ParsePublic decodes a public key as Public spells it.
func ParsePublic(s string) (ed25519.PublicKey, error) {
	b, err := base64.StdEncoding.DecodeString(s)
	if err != nil || len(b) != ed25519.PublicKeySize {
		return nil, fmt.Errorf("auth: %q is not a base64 ed25519 public key", s)
	}
	return ed25519.PublicKey(b), nil
}

// Fingerprint is the short, URL-safe id of a public key: the first 12 hex digits of its SHA-256.
func Fingerprint(pub ed25519.PublicKey) string {
	sum := sha256.Sum256(pub)
	return hex.EncodeToString(sum[:6])
}

// SanitizeName reduces a hostname or comment to [A-Za-z0-9._@-], at most 64 characters, so it can never break a line
// of authorized_keys; an empty result becomes "unknown".
func SanitizeName(s string) string {
	out := make([]byte, 0, len(s))
	for i := 0; i < len(s) && len(out) < 64; i++ {
		c := s[i]
		if c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '.' || c == '_' || c == '@' || c == '-' {
			out = append(out, c)
		}
	}
	if len(out) == 0 {
		return "unknown"
	}
	return string(out)
}
