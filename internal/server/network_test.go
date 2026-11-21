package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

// composition is a bridge hosting model m (24 layers) on two chunk groups, with every address set.
func composition(complete bool) wire.Composition {
	m := wire.ModelComposition{ID: "m", NLayers: 24, Hidden: 1024, Vocab: 248320, Complete: complete, Chunks: []wire.ChunkGroup{
		{Layers: wire.Range{Layer1: 8}, Embed: true, Consumers: []wire.ConsumerStatus{{ID: "c0", Host: "a", Addr: "10.0.0.1:5000"}}},
		{Layers: wire.Range{Layer0: 16, Layer1: 24}, Head: true, Consumers: []wire.ConsumerStatus{{ID: "c2", Host: "b", Addr: "10.0.0.2:5000"}}},
	}}
	if complete {
		m.Chunks = append(m.Chunks, wire.ChunkGroup{Layers: wire.Range{Layer0: 8, Layer1: 16}, Consumers: []wire.ConsumerStatus{{ID: "c1", Addr: "10.0.0.3:5000"}}})
	} else {
		m.Problem = wire.ErrIncomplete + `: model "m": no consumer hosts layers [8,16) (have [0,8)x1 [16,24)x1)`
		m.Missing = []wire.Range{{Layer0: 8, Layer1: 16}}
	}
	return wire.Composition{Bridge: wire.PeerInfo{ID: "b", Host: "bridgehost", Role: "bridge"}, Models: []wire.ModelComposition{m},
		Servers: []wire.PeerInfo{{ID: "s", Host: "srv", Addr: "10.0.0.9:6000", Role: "server"}},
		Pulls:   []wire.PeerInfo{{ID: "p", Host: "laptop", Addr: "10.0.0.8:6001", Role: "pull"}}}
}

func TestHealth(t *testing.T) {
	other := composition(true)
	other.Models[0].ID = "other"
	for _, c := range []struct {
		name    string
		comp    wire.Composition
		dialErr error
		code    int
		status  string
		missing string
		inError string
	}{
		{"ok", composition(true), nil, 200, "ok", "null", ""},
		{"incomplete", composition(false), nil, 503, "pipeline_incomplete", `[{"layer0":8,"layer1":16}]`, "no consumer hosts layers [8,16)"},
		{"model not hosted", other, nil, 503, "pipeline_incomplete", `[{"layer0":0,"layer1":24}]`, `no consumer hosts model "m"`},
		{"bridge down", wire.Composition{}, &net.OpError{Op: "dial", Net: "tcp", Err: errors.New("connection refused")}, 503,
			"bridge_unavailable", "null", "connection refused"},
		{"key refused", wire.Composition{}, fmt.Errorf("x: %w: add this line: KEY host", auth.ErrRefused), 503, "bridge_unauthorized", "null", "KEY host"},
	} {
		t.Run(c.name, func(t *testing.T) {
			fb := newFake(t)
			fb.comp, fb.dialErr = c.comp, c.dialErr
			_, ts := newTest(t, fb, nil)
			code, b := do(t, http.MethodGet, ts.URL+"/health", nil, "")
			var h struct {
				Status, Model, Bridge string
				Split                 struct {
					Complete bool
					Missing  json.RawMessage
				}
				Limits map[string]int
				Error  *apiError
			}
			if err := json.Unmarshal(b, &h); err != nil {
				t.Fatal(err)
			}
			if code != c.code || h.Status != c.status || string(h.Split.Missing) != c.missing || h.Split.Complete != (c.status == "ok") ||
				h.Model != "m" || h.Bridge != "bridge.test:7100" || h.Limits["max_tokens"] != 64 || h.Limits["default_max_tokens"] != 32 {
				t.Errorf("HTTP %d %s", code, b)
			}
			if c.inError == "" && h.Error != nil || c.inError != "" && (h.Error == nil || !strings.Contains(h.Error.Message, c.inError)) {
				t.Errorf("error %+v, want one containing %q", h.Error, c.inError)
			}
		})
	}
}

func TestNetwork(t *testing.T) {
	fb := newFake(t)
	fb.comp = composition(true)
	_, ts := newTest(t, fb, nil)
	for _, c := range []struct {
		token string
		code  int
		addrs int // addresses of consumers and peers shown
	}{{"", 200, 0}, {testToken, 200, 5}, {"wrong", 401, 0}} {
		code, b := do(t, http.MethodGet, ts.URL+"/v1/network", nil, c.token)
		var n struct {
			wire.Composition
			Self map[string]string
		}
		json.Unmarshal(b, &n)
		addrs := strings.Count(string(b), `"addr":"10.0.0.`)
		if code != c.code || addrs != c.addrs {
			t.Errorf("token %q: HTTP %d with %d addresses, want %d with %d: %s", c.token, code, addrs, c.code, c.addrs, b)
		}
		if code == 200 && (n.Self["model"] != "m" || n.Self["host"] == "" || n.Bridge.Addr != "bridge.test:7100" || len(n.Models[0].Chunks) != 3) {
			t.Errorf("token %q: %s", c.token, b)
		}
	}
	req, _ := http.NewRequest(http.MethodGet, ts.URL+"/v1/network", nil)
	req.Header.Set("Authorization", "bearer "+testToken) // the scheme is case-insensitive
	if resp, err := http.DefaultClient.Do(req); err != nil || resp.StatusCode != 200 {
		t.Errorf("lower-case bearer: %v %v", resp, err)
	} else {
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if n := strings.Count(string(b), `"addr":"10.0.0.`); n != 5 {
			t.Errorf("lower-case bearer: %d addresses shown", n)
		}
	}
	if code, b := do(t, http.MethodGet, ts.URL+"/v1/models", nil, ""); code != 200 || !strings.Contains(string(b), `"id":"m"`) {
		t.Errorf("models: HTTP %d %s", code, b)
	}
}

func TestRequests(t *testing.T) {
	fb := newFake(t)
	fb.reqs = []wire.ConnRequest{{ID: "abc123", Key: "KEY", Host: "box", Addr: "10.0.0.7:5555", Role: "consumer", ExpiresIn: 12500 * time.Millisecond}}
	_, ts := newTest(t, fb, nil)
	for _, token := range []string{"", "wrong"} {
		for _, path := range []string{"GET /v1/network/requests", "POST /v1/network/requests/abc123/approve", "POST /v1/network/requests/abc123/deny"} {
			method, p, _ := strings.Cut(path, " ")
			if code, _ := do(t, method, ts.URL+p, nil, token); code != http.StatusUnauthorized {
				t.Errorf("%s with token %q: HTTP %d, want 401", path, token, code)
			}
		}
	}
	code, b := do(t, http.MethodGet, ts.URL+"/v1/network/requests", nil, testToken)
	var list struct{ Requests []map[string]any }
	json.Unmarshal(b, &list)
	if code != 200 || len(list.Requests) != 1 || list.Requests[0]["expires_in_ms"] != 12500.0 || list.Requests[0]["role"] != "consumer" {
		t.Errorf("list: HTTP %d %s", code, b)
	}
	for _, c := range []struct {
		path string
		body any
		code int
	}{
		{"/v1/network/requests/abc123/approve", map[string]string{"comment": "Ana's laptop <b>!</b> é@home.lan-1_x"}, 200},
		{"/v1/network/requests/abc123/approve", nil, 200},
		{"/v1/network/requests/zzz/approve", map[string]string{}, 404},
		{"/v1/network/requests/abc123/deny", nil, 200},
		{"/v1/network/requests/zzz/deny", nil, 404},
	} {
		if code, b := do(t, http.MethodPost, ts.URL+c.path, c.body, testToken); code != c.code {
			t.Errorf("%s: HTTP %d %s, want %d", c.path, code, b, c.code)
		}
	}
	fb.mu.Lock()
	defer fb.mu.Unlock()
	want := []wire.ApproveArgs{{ID: "abc123", Comment: "Anaslaptopbb@home.lan-1_x"}, {ID: "abc123"}, {ID: "zzz"}}
	if fmt.Sprint(fb.approved) != fmt.Sprint(want) || fmt.Sprint(fb.denied) != fmt.Sprint([]wire.DenyArgs{{ID: "abc123"}, {ID: "zzz"}}) {
		t.Errorf("approved %+v, denied %+v", fb.approved, fb.denied)
	}
	if long := sanitizeComment(strings.Repeat("ab", 50)); len(long) != 64 {
		t.Errorf("a comment of 100 characters kept %d", len(long))
	}
}

func TestLoadAdminToken(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sub", "admin_token")
	tok, err := LoadAdminToken(path)
	if err != nil {
		t.Fatal(err)
	}
	fi, err := os.Stat(path)
	if err != nil || fi.Mode().Perm() != 0o600 || !regexp.MustCompile(`^[0-9a-f]{64}$`).MatchString(tok) {
		t.Fatalf("token %q, file %v, %v", tok, fi.Mode(), err)
	}
	if again, err := LoadAdminToken(path); err != nil || again != tok {
		t.Errorf("second load: %q, %v", again, err)
	}
	empty := filepath.Join(t.TempDir(), "empty")
	os.WriteFile(empty, []byte("\n"), 0o600)
	if _, err := LoadAdminToken(empty); err == nil {
		t.Error("an empty token file was accepted")
	}
}
