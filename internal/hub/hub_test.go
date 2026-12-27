package hub

import (
	"bytes"
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

const oddName = "sub/a b%20c#d.json"

const fakeCommit = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

// fakeHub serves a three-file repo "o/r" the way the Hub does: the commit of a revision, a recursive listing at that
// commit, and files under resolve/<commit> that honour Range. Nothing is served at the revision name itself, so a
// pull that does not pin fails. The test changes its behaviour between pulls, so the knobs are guarded.
type fakeHub struct {
	*httptest.Server
	weights, config, odd []byte

	mu          sync.Mutex
	tree        []map[string]any
	ranges      []string      // the Range header of each weights request
	ignoreRange bool          // answer a Range request with the whole file and a 200
	stallAfter  int           // send this many bytes of the weights, then hold the response until the client leaves
	cutAt       int           // send this many bytes of the weights and end the response cleanly, as if that were all
	sent        chan struct{} // closed when the stall began
}

func newFakeHub(t *testing.T) *fakeHub {
	h := &fakeHub{
		weights: bytes.Repeat([]byte("splitnet"), 1<<16),    // an LFS file, listed with its sha256
		config:  []byte(`{"num_hidden_layers": 24}`),        // a plain file, listed with its git blob sha1
		odd:     []byte("a name with a space, a % and a #"), // fetched at an escaped URL
	}
	sum := sha256.Sum256(h.weights)
	blob := sha1.Sum(append([]byte(fmt.Sprintf("blob %d\x00", len(h.config))), h.config...))
	oddBlob := sha1.Sum(append([]byte(fmt.Sprintf("blob %d\x00", len(h.odd))), h.odd...))
	h.tree = []map[string]any{
		{"type": "directory", "path": "sub"},
		{"type": "file", "path": "model.safetensors", "size": len(h.weights), "lfs": map[string]any{"oid": hex.EncodeToString(sum[:])}},
		{"type": "file", "path": "sub/config.json", "size": len(h.config), "oid": hex.EncodeToString(blob[:])},
		{"type": "file", "path": oddName, "size": len(h.odd), "oid": hex.EncodeToString(oddBlob[:])},
	}
	h.Server = httptest.NewServer(http.HandlerFunc(h.serve))
	t.Cleanup(h.Close)
	return h
}

func (h *fakeHub) serve(w http.ResponseWriter, r *http.Request) {
	h.mu.Lock()
	defer h.mu.Unlock()
	switch r.URL.Path {
	case "/api/models/o/r/revision/main", "/api/models/o/r/revision/v1":
		json.NewEncoder(w).Encode(map[string]any{"id": "o/r", "sha": fakeCommit})
	case "/api/models/o/r/tree/" + fakeCommit:
		json.NewEncoder(w).Encode(h.tree)
	case "/o/r/resolve/" + fakeCommit + "/model.safetensors":
		h.ranges = append(h.ranges, r.Header.Get("Range"))
		switch {
		case h.stallAfter > 0:
			w.Header().Set("Content-Length", strconv.Itoa(len(h.weights)))
			w.Write(h.weights[:h.stallAfter])
			w.(http.Flusher).Flush()
			close(h.sent)
			h.mu.Unlock()
			<-r.Context().Done()
			h.mu.Lock()
		case h.cutAt > 0:
			w.Write(h.weights[:h.cutAt])
			w.(http.Flusher).Flush() // headers first, so the body is chunked and its end is no error
		case h.ignoreRange:
			w.Write(h.weights)
		default:
			http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(h.weights))
		}
	case "/o/r/resolve/" + fakeCommit + "/sub/config.json":
		w.Write(h.config)
	case "/o/r/resolve/" + fakeCommit + "/" + oddName: // r.URL.Path is the unescaped path
		w.Write(h.odd)
	default:
		http.NotFound(w, r)
	}
}

// set changes the hub's behaviour between pulls.
func (h *fakeHub) set(f func(h *fakeHub)) {
	h.mu.Lock()
	defer h.mu.Unlock()
	f(h)
}

// takeRanges returns the Range headers of the weights requests since the last call.
func (h *fakeHub) takeRanges() []string {
	h.mu.Lock()
	defer h.mu.Unlock()
	r := h.ranges
	h.ranges = nil
	return r
}

// TestPull pulls a repo from a fake Hub: resuming a cut-off file, skipping the finished ones on a rerun, and refusing
// a file that doesn't match its listed hash or would land outside the output dir.
func TestPull(t *testing.T) {
	h := newFakeHub(t)
	ctx := context.Background()
	out := t.TempDir()
	dst := filepath.Join(out, "model.safetensors")

	half := len(h.weights) / 2 // an earlier run was cut off half way through the weights
	if err := os.WriteFile(dst+".part", h.weights[:half], 0o644); err != nil {
		t.Fatal(err)
	}
	var progress bytes.Buffer
	if err := Pull(ctx, h.URL, "o/r", "main", out, &progress); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(dst); !bytes.Equal(got, h.weights) {
		t.Fatal("resumed weights differ")
	}
	if want := fmt.Sprintf("bytes=%d-", half); !slices.Equal(h.takeRanges(), []string{want}) {
		t.Fatalf("weights requests were not exactly one with Range %q", want)
	}
	if got, _ := os.ReadFile(filepath.Join(out, "sub", "config.json")); !bytes.Equal(got, h.config) {
		t.Fatal("config differs")
	}
	if got, _ := os.ReadFile(filepath.Join(out, filepath.FromSlash(oddName))); !bytes.Equal(got, h.odd) {
		t.Fatal("the file with the awkward name differs")
	}
	if !strings.Contains(progress.String(), "o/r: 3 files") {
		t.Fatalf("no summary in the progress output: %q", progress.String())
	}

	progress.Reset()
	if err := Pull(ctx, h.URL, "o/r", "main", out, &progress); err != nil || len(h.takeRanges()) != 0 {
		t.Fatalf("rerun: %v, want no weights requests", err)
	}
	if strings.Count(progress.String(), "already here") != 3 {
		t.Fatalf("rerun progress: %q, want all files already here", progress.String())
	}

	os.Remove(dst)
	h.set(func(h *fakeHub) { h.tree[1]["lfs"] = map[string]any{"oid": strings.Repeat("0", 64)} })
	if err := Pull(ctx, h.URL, "o/r", "main", out, nil); err == nil {
		t.Fatal("weights with the wrong hash were accepted")
	}
	for _, p := range []string{dst, dst + ".part"} {
		if _, err := os.Stat(p); err == nil {
			t.Fatalf("%s kept after a hash mismatch", p)
		}
	}

	h.set(func(h *fakeHub) {
		h.tree = []map[string]any{{"type": "file", "path": "../evil", "size": 1, "oid": "x"}}
	})
	if err := Pull(ctx, h.URL, "o/r", "main", out, nil); err == nil || !strings.Contains(err.Error(), "refusing") {
		t.Fatalf("../evil: %v, want a refusal", err)
	}
	if err := Pull(ctx, h.URL, "o/missing", "main", out, nil); err == nil || !strings.Contains(err.Error(), "no such public model repo") {
		t.Fatalf("a missing repo: %v", err)
	}
}

// With file patterns Pull fetches only what they match; one that matches nothing is refused with the repo's files.
func TestPullSome(t *testing.T) {
	h := newFakeHub(t)
	ctx := context.Background()
	out := t.TempDir()
	var progress bytes.Buffer
	if err := Pull(ctx, h.URL, "o/r", "main", out, &progress, "sub/*.json", "sub/config.json"); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(progress.String(), "o/r: 2 files") || len(h.takeRanges()) != 0 {
		t.Fatalf("progress %q, want the two files of sub/ and no request for the weights", progress.String())
	}
	if err := Pull(ctx, h.URL, "o/r", "main", out, nil, "*.gguf"); err == nil || !strings.Contains(err.Error(), "model.safetensors") {
		t.Fatalf("a pattern that matches nothing: %v, want an error naming the repo's files", err)
	}
	if err := Pull(ctx, h.URL, "o/r", "main", out, nil, "["); !errors.Is(err, path.ErrBadPattern) {
		t.Fatalf("a malformed pattern: %v, want path.ErrBadPattern", err)
	}
}

// A .part the Hub cannot continue is started over: a Hub that ignores Range sends the whole file, and a .part longer
// than the file is not a piece of it.
func TestPullStartsOver(t *testing.T) {
	for _, c := range []struct {
		name        string
		part        func(w []byte) []byte
		ignoreRange bool
		want        string // the Range header the weights request must carry ("" = none)
	}{
		{"hub ignores Range", func(w []byte) []byte { return w[:100] }, true, "bytes=100-"},
		{"part longer than the file", func(w []byte) []byte { return append(w[:len(w):len(w)], "junk"...) }, false, ""},
	} {
		t.Run(c.name, func(t *testing.T) {
			h := newFakeHub(t)
			h.set(func(h *fakeHub) { h.ignoreRange = c.ignoreRange })
			out := t.TempDir()
			dst := filepath.Join(out, "model.safetensors")
			if err := os.WriteFile(dst+".part", c.part(h.weights), 0o644); err != nil {
				t.Fatal(err)
			}
			if err := Pull(context.Background(), h.URL, "o/r", "main", out, nil); err != nil {
				t.Fatal(err)
			}
			if got, _ := os.ReadFile(dst); !bytes.Equal(got, h.weights) {
				t.Fatal("weights differ")
			}
			if r := h.takeRanges(); len(r) != 1 || r[0] != c.want {
				t.Fatalf("weights requests with Range %q, want one with %q", r, c.want)
			}
		})
	}
}

// A pull cancelled mid-file stops with the context's error and keeps what arrived; the rerun asks for the rest.
func TestPullCancelResume(t *testing.T) {
	h := newFakeHub(t)
	h.set(func(h *fakeHub) { h.stallAfter, h.sent = len(h.weights)/3, make(chan struct{}) })
	out := t.TempDir()
	part := filepath.Join(out, "model.safetensors.part")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	errc := make(chan error, 1)
	go func() { errc <- Pull(ctx, h.URL, "o/r", "main", out, nil) }()
	h.mu.Lock()
	sent := h.sent
	h.mu.Unlock()
	<-sent
	deadline := time.Now().Add(5 * time.Second)
	for {
		if st, err := os.Stat(part); err == nil && st.Size() > 0 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("nothing arrived in the .part")
		}
		time.Sleep(5 * time.Millisecond)
	}
	cancel()
	if err := <-errc; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled pull: %v, want context.Canceled", err)
	}
	have, err := os.ReadFile(part)
	if err != nil || len(have) == 0 || !bytes.HasPrefix(h.weights, have) {
		t.Fatalf("after the cancel the .part is %d bytes (%v), want a prefix of the weights", len(have), err)
	}

	h.set(func(h *fakeHub) { h.stallAfter = 0 })
	h.takeRanges()
	if err := Pull(context.Background(), h.URL, "o/r", "main", out, nil); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(filepath.Join(out, "model.safetensors")); !bytes.Equal(got, h.weights) {
		t.Fatal("weights differ after the resume")
	}
	if want := fmt.Sprintf("bytes=%d-", len(have)); !slices.Equal(h.takeRanges(), []string{want}) {
		t.Fatalf("the rerun did not continue at %d", len(have))
	}
}

// A Hub whose response ends before the file does, without a transport error, is no reason to throw away what arrived:
// the pull fails, and the rerun continues where it stopped.
func TestPullShortBody(t *testing.T) {
	h := newFakeHub(t)
	cut := len(h.weights) / 2
	h.set(func(h *fakeHub) { h.cutAt = cut })
	out := t.TempDir()
	if err := Pull(context.Background(), h.URL, "o/r", "main", out, nil); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("a response cut short: %v, want io.ErrUnexpectedEOF", err)
	}
	if part, _ := os.ReadFile(filepath.Join(out, "model.safetensors.part")); !bytes.Equal(part, h.weights[:cut]) {
		t.Fatalf(".part holds %d bytes, want the %d that arrived", len(part), cut)
	}
	h.set(func(h *fakeHub) { h.cutAt = 0 })
	h.takeRanges()
	if err := Pull(context.Background(), h.URL, "o/r", "main", out, nil); err != nil {
		t.Fatal(err)
	}
	if want := fmt.Sprintf("bytes=%d-", cut); !slices.Equal(h.takeRanges(), []string{want}) {
		t.Fatalf("the rerun did not continue at %d", cut)
	}
	if got, _ := os.ReadFile(filepath.Join(out, "model.safetensors")); !bytes.Equal(got, h.weights) {
		t.Fatal("weights differ after the resume")
	}
}

// Two pulls of the same revision resolve to the same commit, even when that revision is not main.
func TestPullRev(t *testing.T) {
	h := newFakeHub(t)
	var progress bytes.Buffer
	for i := 0; i < 2; i++ {
		out := t.TempDir()
		progress.Reset()
		if err := Pull(context.Background(), h.URL, "o/r", "v1", out, &progress); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(progress.String(), "o/r: "+fakeCommit) {
			t.Fatalf("progress %q, want the pinned commit", progress.String())
		}
	}
}
