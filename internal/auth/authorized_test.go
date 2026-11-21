package auth

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func newKey(t *testing.T) string {
	t.Helper()
	pub, _, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	return base64.StdEncoding.EncodeToString(pub)
}

func TestParseLine(t *testing.T) {
	k := newKey(t)
	for _, c := range []struct {
		line  string
		ok    bool
		roles []Role
		comm  string
	}{
		{k, true, nil, ""},
		{k + " gpu box", true, nil, "gpu box"},
		{"roles=consumer " + k + " box", true, []Role{RoleConsumer}, "box"},
		{"roles=consumer,pull " + k, true, []Role{RoleConsumer, RolePull}, ""},
		{"roles=admin " + k, false, nil, ""},
		{"roles= " + k, false, nil, ""},
		{"# " + k, false, nil, ""},
		{"", false, nil, ""},
		{"notakey comment", false, nil, ""},
		{"roles=consumer", false, nil, ""},
	} {
		e, ok := ParseLine(c.line)
		if ok != c.ok {
			t.Errorf("ParseLine(%q) ok=%v, want %v", c.line, ok, c.ok)
			continue
		}
		if !ok {
			continue
		}
		if e.Key != k || e.Comment != c.comm || len(e.Roles) != len(c.roles) {
			t.Errorf("ParseLine(%q) = %+v", c.line, e)
		}
		for i := range c.roles {
			if e.Roles[i] != c.roles[i] {
				t.Errorf("ParseLine(%q) roles %v, want %v", c.line, e.Roles, c.roles)
			}
		}
		if e.String() != strings.Join(strings.Fields(c.line), " ") {
			t.Errorf("String() = %q, want %q", e.String(), c.line)
		}
	}
	if (Entry{}).Allows(RoleServer) != true || (Entry{Roles: []Role{RoleConsumer}}).Allows(RoleServer) {
		t.Error("Allows: nil roles must admit every role, a listed role only itself")
	}
}

// Add appends one well-formed line per key, never a duplicate, never a line an attacker's comment could inject,
// and survives a file without a trailing newline and concurrent adds.
func TestAuthorizedAdd(t *testing.T) {
	dir := t.TempDir()
	a := NewAuthorized(filepath.Join(dir, "sub", "authorized_keys"))
	if _, ok, err := a.Lookup(newKey(t)); ok || err != nil {
		t.Fatalf("lookup in a missing file: %v %v", ok, err)
	}
	k1 := newKey(t)
	if err := a.Add(k1, RoleConsumer, "gpu box\n"+newKey(t)+" evil"); err != nil {
		t.Fatal(err)
	}
	if err := a.Add(k1, RoleServer, "again"); err != nil { // listed for another role: one more line
		t.Fatal(err)
	}
	if err := a.Add(k1, RoleServer, "twice"); err != nil { // already allowed: no change
		t.Fatal(err)
	}
	if err := a.Add("nope", RoleConsumer, "x"); err == nil {
		t.Fatal("a malformed key was added")
	}
	if err := a.Add(newKey(t), Role("root"), "x"); err == nil {
		t.Fatal("a bad role was accepted")
	}
	b, _ := os.ReadFile(a.Path())
	if lines := strings.Split(strings.TrimSuffix(string(b), "\n"), "\n"); len(lines) != 2 || !strings.HasPrefix(lines[0], "roles=consumer "+k1+" gpubox") ||
		lines[1] != "roles=server "+k1+" again" || strings.Contains(string(b), " evil") {
		t.Fatalf("file after Add: %q, want a sanitized consumer line and a server line for %s", string(b), k1)
	}
	if st, _ := os.Stat(a.Path()); st.Mode().Perm() != 0o600 {
		t.Fatalf("mode %v, want 0600", st.Mode().Perm())
	}
	e, ok, err := a.Lookup(k1)
	if err != nil || !ok || !e.Allows(RoleConsumer) || !e.Allows(RoleServer) || e.Allows(RolePull) {
		t.Fatalf("Lookup after Add: %+v %v %v", e, ok, err)
	}
	if e, ok := ParseLine(k1 + " roles=pull"); ok { // a roles= field in the comment position must not grant every role
		t.Fatalf("parsed %+v", e)
	}
	// a hand-edited file without a trailing newline, then concurrent adds
	os.WriteFile(a.Path(), []byte(k1+" hand edited"), 0o600)
	var wg sync.WaitGroup
	keys := make([]string, 20)
	for i := range keys {
		keys[i] = newKey(t)
		wg.Add(1)
		go func(k string) { defer wg.Done(); a.Add(k, RoleConsumer, "c") }(keys[i])
	}
	wg.Wait()
	b, _ = os.ReadFile(a.Path())
	lines := strings.Split(strings.TrimSuffix(string(b), "\n"), "\n")
	if len(lines) != 21 {
		t.Fatalf("%d lines after 20 concurrent adds: %q", len(lines), string(b))
	}
	for _, line := range lines {
		if _, ok := ParseLine(line); !ok {
			t.Fatalf("malformed line after concurrent adds: %q", line)
		}
	}
	for _, k := range keys {
		if _, ok, _ := a.Lookup(k); !ok {
			t.Fatalf("key %s missing after concurrent adds", k)
		}
	}
}

func TestSanitizeName(t *testing.T) {
	for in, want := range map[string]string{"gpu-box.local": "gpu-box.local", "a b\nc": "abc", "": "unknown", "ünï": "n", strings.Repeat("x", 100): strings.Repeat("x", 64)} {
		if got := SanitizeName(in); got != want {
			t.Errorf("SanitizeName(%q) = %q, want %q", in, got, want)
		}
	}
}
