package bridge

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

func testPeer(t *testing.T, role auth.Role, host string) auth.Peer {
	t.Helper()
	pub, _, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	return auth.Peer{Key: base64.StdEncoding.EncodeToString(pub), Role: role, Host: host, Addr: "10.0.0.1:1234"}
}

func TestRequests(t *testing.T) {
	now := time.Date(2026, 10, 31, 12, 0, 0, 0, time.UTC)
	clock := func() time.Time { return now }
	ev := newEvents(clock)
	r := newRequests(2, 30*time.Second, 10*time.Minute, clock, ev)
	keys := auth.NewAuthorized(filepath.Join(t.TempDir(), "authorized_keys"))
	a, b, c := testPeer(t, auth.RoleConsumer, "gpu-box"), testPeer(t, auth.RoleServer, "srv"), testPeer(t, auth.RolePull, "laptop")
	if v := r.touch(a); v != auth.Pending {
		t.Fatalf("new key: %v", v)
	}
	if l := r.list(); len(l) != 1 || l[0].ID != a.Fingerprint() || l[0].ExpiresIn != 30*time.Second || l[0].Role != "consumer" {
		t.Fatalf("list: %+v", l)
	}
	now = now.Add(20 * time.Second)
	switched := a
	switched.Role = auth.RoleServer
	if v := r.touch(switched); v != auth.Refused || r.list()[0].Role != "consumer" {
		t.Fatalf("a pending key redialing as another role: %v, %+v", v, r.list())
	}
	if v := r.touch(a); v != auth.Pending {
		t.Fatalf("retry: %v", v)
	}
	if l := r.list(); l[0].ExpiresIn != 30*time.Second || !l[0].First.Equal(now.Add(-20*time.Second)) {
		t.Fatalf("after a retry: %+v", l)
	}
	r.touch(b)
	if v := r.touch(c); v != auth.Refused || len(r.list()) != 2 {
		t.Fatalf("over the cap: %v", v)
	}
	// the table expires requests 30 s after the last retry
	now = now.Add(31 * time.Second)
	if l := r.list(); len(l) != 0 {
		t.Fatalf("after the ttl: %+v", l)
	}
	// approve writes the role and a sanitized comment; deny refuses for a while
	r.touch(a)
	r.touch(b)
	if err := r.approve(a.Fingerprint(), "", keys); err != nil {
		t.Fatal(err)
	}
	e, ok, _ := keys.Lookup(a.Key)
	if !ok || !e.Allows(auth.RoleConsumer) || e.Allows(auth.RoleServer) || e.Comment != "gpu-box" {
		t.Fatalf("approved entry: %+v %v", e, ok)
	}
	if err := r.approve(a.Fingerprint(), "", keys); err == nil {
		t.Fatal("approving twice")
	}
	if err := r.deny(b.Fingerprint()); err != nil {
		t.Fatal(err)
	}
	if v := r.touch(b); v != auth.Refused {
		t.Fatalf("denied key: %v", v)
	}
	now = now.Add(11 * time.Minute)
	if v := r.touch(b); v != auth.Pending {
		t.Fatalf("after the denial expired: %v", v)
	}
	if err := r.deny("nope"); err == nil {
		t.Fatal("denying an unknown id")
	}
	bytes, _ := os.ReadFile(keys.Path())
	if !strings.HasPrefix(string(bytes), "roles=consumer "+a.Key+" gpu-box\n") {
		t.Fatalf("authorized_keys: %q", bytes)
	}
	kinds := []string{}
	for _, e := range ev.wait(t.Context(), wire.EventsArgs{Wait: time.Millisecond}).Events {
		kinds = append(kinds, e.Kind)
	}
	want := "request_pending request_pending request_expired request_expired request_pending request_pending request_approved request_denied request_pending"
	got := strings.Join(kinds, " ")
	if len(kinds) != 9 || strings.Count(got, "request_expired") != 2 || !strings.Contains(got, "request_approved request_denied") {
		t.Fatalf("events: %s\nwant something like: %s", got, want)
	}
}
