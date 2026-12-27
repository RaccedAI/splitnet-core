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
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"splitmeshai/internal/gguf"
	"splitmeshai/internal/gguf/gguftest"
)

const testCommit = "0123456789abcdef0123456789abcdef01234567"

// ggufHub serves the repo "o/m", a GGUF model of gguftest and a config.json, the way the Hub does: main's commit, the
// listing at that commit, and files under resolve/<commit> that honour Range. Nothing is served at main itself, so a
// pull that does not pin the commit fails.
type ggufHub struct {
	*httptest.Server
	files  map[string][]byte
	config []byte

	mu          sync.Mutex
	resum       string   // a hash listed for the model's files in place of their own
	reqs        []string // "<file> <Range header>" of each file request
	ignoreRange bool     // answer a Range request with the whole file and a 200
	cut         string   // the request (as in reqs) to answer with only its first 1000 bytes, as if that were all
}

func newGGUFHub(t *testing.T, files map[string][]byte) *ggufHub {
	h := &ggufHub{files: files, config: []byte(`{"num_hidden_layers": 8}`)}
	h.Server = httptest.NewServer(http.HandlerFunc(h.serve))
	t.Cleanup(h.Close)
	return h
}

func (h *ggufHub) serve(w http.ResponseWriter, r *http.Request) {
	h.mu.Lock()
	defer h.mu.Unlock()
	name, isFile := strings.CutPrefix(r.URL.Path, "/o/m/resolve/"+testCommit+"/")
	switch {
	case r.URL.Path == "/api/models/o/m/revision/main", r.URL.Path == "/api/models/o/m/revision/v1":
		json.NewEncoder(w).Encode(map[string]any{"id": "o/m", "sha": testCommit})
	case r.URL.Path == "/api/models/o/m/tree/"+testCommit:
		blob := sha1.Sum(append([]byte(fmt.Sprintf("blob %d\x00", len(h.config))), h.config...))
		tree := []map[string]any{{"type": "file", "path": "config.json", "size": len(h.config), "oid": hex.EncodeToString(blob[:])}}
		for name, b := range h.files {
			sum := sha256.Sum256(b)
			oid := hex.EncodeToString(sum[:])
			if h.resum != "" {
				oid = h.resum
			}
			tree = append(tree, map[string]any{"type": "file", "path": name, "size": len(b), "lfs": map[string]any{"oid": oid}})
		}
		json.NewEncoder(w).Encode(tree)
	case isFile && name == "config.json":
		w.Write(h.config)
	case isFile && h.files[name] != nil:
		req := name + " " + r.Header.Get("Range")
		h.reqs = append(h.reqs, req)
		switch {
		case h.ignoreRange:
			w.Write(h.files[name])
		case req == h.cut:
			var a, b int
			fmt.Sscanf(r.Header.Get("Range"), "bytes=%d-%d", &a, &b)
			w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", a, b, len(h.files[name])))
			w.WriteHeader(http.StatusPartialContent)
			w.(http.Flusher).Flush() // headers first, so the body is chunked and its end is no error
			w.Write(h.files[name][a : a+1000])
		default:
			http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(h.files[name]))
		}
	default:
		http.NotFound(w, r)
	}
}

// set changes the hub's behaviour between pulls.
func (h *ggufHub) set(f func(h *ggufHub)) {
	h.mu.Lock()
	defer h.mu.Unlock()
	f(h)
}

// takeReqs returns the file requests since the last call.
func (h *ggufHub) takeReqs() []string {
	h.mu.Lock()
	defer h.mu.Unlock()
	r := h.reqs
	h.reqs = nil
	return r
}

// served is how many bytes the requests reqs asked for.
func served(t *testing.T, reqs []string) (n int) {
	t.Helper()
	for _, r := range reqs {
		var a, b int
		if _, err := fmt.Sscanf(r[strings.LastIndex(r, " ")+1:], "bytes=%d-%d", &a, &b); err != nil {
			t.Fatalf("a model file was asked for without a closed range: %q", r)
		}
		n += b - a + 1
	}
	return n
}

// image is the whole of a chunk image.
func image(t *testing.T, im *gguf.Image) []byte {
	t.Helper()
	b := make([]byte, im.Size())
	if _, err := im.ReadAt(b, 0); err != nil {
		t.Fatal(err)
	}
	return b
}

// TestPullLayers pulls one layer range of a model on a fake Hub, as one file and as a split model's files. The
// model.gguf it writes is the chunk split cuts from the whole model, but for the entry that names its source: a
// consumer of it serves split's very file. Of the model's files it asks only for headers and the runs of the range's
// tensors, each once. A rerun finds the chunk in place, a cut-off one is continued where it stopped, and a model.gguf
// or .part of other layers or of another source file is not taken for it.
func TestPullLayers(t *testing.T) {
	const layers = 8
	ctx := context.Background()
	for _, shards := range []int{1, 3} {
		t.Run(fmt.Sprint(shards, " files"), func(t *testing.T) {
			files := gguftest.Model("tiny", layers, shards)
			h := newGGUFHub(t, files)
			src := t.TempDir() // the whole model, for split's chunk
			var whole int
			for name, b := range files {
				whole += len(b)
				if err := os.WriteFile(filepath.Join(src, name), b, 0o644); err != nil {
					t.Fatal(err)
				}
			}
			local, err := gguf.Open(src)
			if err != nil {
				t.Fatal(err)
			}
			defer local.Close()
			im, err := local.Chunk(2, 4, "tiny")
			if err != nil {
				t.Fatal(err)
			}
			want := image(t, im)
			spans, err := local.Spans(2, 4, "tiny", "") // the runs of the model's files the chunk is made of
			if err != nil {
				t.Fatal(err)
			}
			var runs []string
			var tensors int
			for _, s := range spans {
				if s.File != "" {
					runs = append(runs, fmt.Sprintf("%s bytes=%d-%d", filepath.Base(s.File), s.Off, s.Off+s.Len-1))
					tensors += int(s.Len)
				}
			}
			// check reads the pulled chunk: a file of its own, which a consumer serves as split's
			check := func(dst string) []byte {
				t.Helper()
				c, err := gguf.Open(dst)
				if err != nil {
					t.Fatal(err)
				}
				defer c.Close()
				if c.Layer0 != 2 || c.Layer1 != 4 || c.Model != "tiny" || c.ConfigHash() != local.ConfigHash() {
					t.Fatalf("pulled layers [%d,%d) of model %q, same config %v", c.Layer0, c.Layer1, c.Model, c.ConfigHash() == local.ConfigHash())
				}
				cim, err := c.Chunk(2, 4, "tiny")
				if err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(image(t, cim), want) {
					t.Fatal("a consumer of the pulled chunk does not serve the chunk split cuts")
				}
				got, err := os.ReadFile(dst)
				if err != nil {
					t.Fatal(err)
				}
				return got
			}

			out := t.TempDir()
			dst := filepath.Join(out, "model.gguf")
			var progress bytes.Buffer
			if err := PullLayers(ctx, h.URL, "o/m", "main", out, Layers{Chunk: 2, Of: 4}, "", &progress, "*.gguf", "config.json"); err != nil {
				t.Fatal(err)
			}
			full := check(dst)
			if !bytes.Contains(full, []byte("o/m: tiny")) || len(full) <= len(want) {
				t.Error("the chunk does not name its source")
			}
			if got, _ := os.ReadFile(filepath.Join(out, "config.json")); !bytes.Equal(got, h.config) {
				t.Error("the other file picked was not pulled whole")
			}
			if !strings.Contains(progress.String(), "tiny, layers [2,4) of 8: 1 files") {
				t.Errorf("no summary in the progress output: %q", progress.String())
			}
			reqs := h.takeReqs()
			for _, run := range runs {
				if n := len(slices.DeleteFunc(slices.Clone(reqs), func(r string) bool { return r != run })); n != 1 {
					t.Errorf("%q was asked for %d times, want once; requests: %q", run, n, reqs)
				}
			}
			// besides the tensors, the header of each file: the megabyte it is first asked for, or two for the vocabulary
			if n := served(t, reqs); n >= whole || n-tensors > (shards+1)<<20 {
				t.Errorf("asked for %d bytes of the model's %d, for %d of tensors", n, whole, tensors)
			}
			entries, _ := os.ReadDir(out)
			if len(entries) != 2 {
				t.Errorf("%d entries in the output dir, want model.gguf and config.json", len(entries))
			}

			// a rerun, by the chunk's layers this time, reads the headers again and nothing else
			progress.Reset()
			if err := PullLayers(ctx, h.URL, "o/m", "main", out, Layers{L0: 2, L1: 4}, "", &progress, "*.gguf", "config.json"); err != nil {
				t.Fatal(err)
			}
			if strings.Count(progress.String(), "already here") != 2 {
				t.Errorf("rerun progress: %q, want both files already here", progress.String())
			}
			for _, r := range h.takeReqs() {
				if slices.Contains(runs, r) {
					t.Errorf("the rerun asked for %q again", r)
				}
			}

			// a pull that was cut off inside the first run of tensors continues at that byte
			hdr := len(full) - (len(want) - len(spans[0].Data)) // the pulled chunk's header: split's and the source entry
			first := spans[1]
			keep := hdr + int(first.Len)/3
			os.Remove(dst)
			if err := os.WriteFile(dst+".part", full[:keep], 0o644); err != nil {
				t.Fatal(err)
			}
			if err := PullLayers(ctx, h.URL, "o/m", "main", out, Layers{L0: 2, L1: 4}, "", nil, "*.gguf"); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(check(dst), full) {
				t.Error("the resumed chunk differs")
			}
			rest := fmt.Sprintf("%s bytes=%d-%d", filepath.Base(first.File), first.Off+int64(keep-hdr), first.Off+first.Len-1)
			if reqs := h.takeReqs(); !slices.Contains(reqs, rest) || slices.Contains(reqs, runs[0]) {
				t.Errorf("the resume did not ask for %q alone of that run: %q", rest, reqs)
			}

			// a response that ends early leaves what arrived, and the rerun asks for the rest
			os.Remove(dst)
			h.set(func(h *ggufHub) { h.cut = runs[0] })
			if err := PullLayers(ctx, h.URL, "o/m", "main", out, Layers{L0: 2, L1: 4}, "", nil, "*.gguf"); !errors.Is(err, io.ErrUnexpectedEOF) {
				t.Fatalf("a response cut short: %v, want io.ErrUnexpectedEOF", err)
			}
			if part, _ := os.ReadFile(dst + ".part"); !bytes.Equal(part, full[:hdr+1000]) {
				t.Fatalf(".part holds %d bytes, want the header and the 1000 that arrived", len(part))
			}
			h.set(func(h *ggufHub) { h.cut = "" })
			if err := PullLayers(ctx, h.URL, "o/m", "main", out, Layers{L0: 2, L1: 4}, "", nil, "*.gguf"); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(check(dst), full) {
				t.Error("the chunk differs after the cut-off response")
			}

			// the .part of another chunk, as long as this one's header, is not continued
			other, err := local.Chunk(4, 6, "tiny")
			if err != nil {
				t.Fatal(err)
			}
			os.Remove(dst)
			if err := os.WriteFile(dst+".part", image(t, other)[:keep], 0o644); err != nil {
				t.Fatal(err)
			}
			h.takeReqs()
			if err := PullLayers(ctx, h.URL, "o/m", "main", out, Layers{L0: 2, L1: 4}, "", nil, "*.gguf"); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(check(dst), full) {
				t.Error("the chunk differs after another chunk's .part")
			}
			if reqs := h.takeReqs(); !slices.Contains(reqs, runs[0]) {
				t.Errorf("another chunk's .part was continued: %q", reqs)
			}

			// a model file the Hub now lists another hash for is another source: the chunk in place is not it
			h.set(func(h *ggufHub) { h.resum = strings.Repeat("ab", 32) })
			if err := PullLayers(ctx, h.URL, "o/m", "main", out, Layers{L0: 2, L1: 4}, "", nil, "*.gguf"); err != nil {
				t.Fatal(err)
			}
			if again := check(dst); bytes.Equal(again, full) || !bytes.Contains(again, []byte(strings.Repeat("ab", 32))) {
				t.Error("the chunk of the earlier source file was kept for the new one")
			}
			if reqs := h.takeReqs(); !slices.Contains(reqs, runs[0]) {
				t.Errorf("the new source's tensors were not fetched: %q", reqs)
			}
		})
	}
}

// What cannot be cut is refused before model.gguf is touched: a Hub that answers a range with the whole file, a range
// the model does not have, files that are no one model, and a repo that is not there.
func TestPullLayersRefuses(t *testing.T) {
	ctx := context.Background()
	files := gguftest.Model("tiny", 4, 1)
	files["tiny-f16.gguf"] = files["tiny.gguf"]
	h := newGGUFHub(t, files)
	for _, c := range []struct {
		name   string
		layers Layers
		only   []string
		err    string
	}{
		{"beyond the model", Layers{L0: 2, L1: 5}, []string{"tiny.gguf"}, "bad layer range [2,5) for 4 layers"},
		{"more chunks than layers", Layers{Chunk: 1, Of: 5}, []string{"tiny.gguf"}, "only 4 layers"},
		{"two models", Layers{L0: 0, L1: 2}, nil, "2 model .gguf files picked, name one"},
		{"no model", Layers{L0: 0, L1: 2}, []string{"config.json"}, "no .gguf file"},
		{"no such file", Layers{L0: 0, L1: 2}, []string{"missing.gguf"}, "no file matches"},
	} {
		t.Run(c.name, func(t *testing.T) {
			out := filepath.Join(t.TempDir(), "out")
			if err := PullLayers(ctx, h.URL, "o/m", "main", out, c.layers, "", nil, c.only...); err == nil || !strings.Contains(err.Error(), c.err) {
				t.Fatalf("PullLayers: %v, want an error containing %q", err, c.err)
			}
			if _, err := os.Stat(out); err == nil {
				t.Error("the output dir was created")
			}
		})
	}
	out := t.TempDir()
	h.takeReqs()
	h.set(func(h *ggufHub) { h.ignoreRange = true })
	if err := PullLayers(ctx, h.URL, "o/m", "main", out, Layers{L0: 0, L1: 2}, "", nil, "tiny.gguf"); err == nil || !strings.Contains(err.Error(), "want a 206") {
		t.Errorf("a Hub that ignores Range: %v, want a refusal", err)
	}
	if reqs := h.takeReqs(); len(reqs) != 1 {
		t.Errorf("%d requests to a Hub that ignores Range, want to stop at the first", len(reqs))
	}
	if err := PullLayers(ctx, h.URL, "o/missing", "main", out, Layers{L0: 0, L1: 2}, "", nil); err == nil || !strings.Contains(err.Error(), "no such public model repo") {
		t.Errorf("a missing repo: %v", err)
	}
	if entries, _ := os.ReadDir(out); len(entries) != 0 {
		t.Errorf("%d entries were left in the output dir", len(entries))
	}
}

// Two layer pulls of the same revision resolve to the same commit.
func TestPullLayersRev(t *testing.T) {
	h := newGGUFHub(t, gguftest.Model("tiny", 8, 1))
	var progress bytes.Buffer
	for i := 0; i < 2; i++ {
		out := t.TempDir()
		progress.Reset()
		if err := PullLayers(context.Background(), h.URL, "o/m", "v1", out, Layers{L0: 0, L1: 2}, "", &progress, "*.gguf"); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(progress.String(), "o/m: "+testCommit) {
			t.Fatalf("progress %q, want the pinned commit", progress.String())
		}
	}
}

// The model of a pull is the one .gguf file picked, or the files of one split model: anything else needs a pattern.
func TestModelFile(t *testing.T) {
	for _, c := range []struct {
		names []string
		want  string // "" for an error
	}{
		{[]string{"README.md", "m.gguf"}, "m.gguf"},
		{[]string{"m.gguf", "mmproj-m.gguf", "sub/mmproj-f16.gguf"}, "m.gguf"},
		{[]string{"q4/m-00002-of-00003.gguf", "q4/m-00001-of-00003.gguf", "q4/m-00003-of-00003.gguf"}, "q4/m-00001-of-00003.gguf"},
		{[]string{"m-00001-of-00002.gguf"}, "m-00001-of-00002.gguf"}, // the pattern named one file of it
		{[]string{"m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "other.gguf"}, ""},
		{[]string{"a-00001-of-00002.gguf", "b-00001-of-00002.gguf"}, ""},
		{[]string{"m-Q4.gguf", "m-Q8.gguf"}, ""},
		{[]string{"README.md", "mmproj-m.gguf"}, ""},
		{nil, ""},
	} {
		var files []file
		for _, n := range c.names {
			files = append(files, file{name: n})
		}
		if got, err := modelFile(files); got != c.want || (err == nil) != (c.want != "") {
			t.Errorf("modelFile(%q) = %q, %v; want %q", c.names, got, err, c.want)
		}
	}
	for name, want := range map[string]string{"m.gguf": "m", "q4/Qwen-Q4_K_M-00001-of-00004.gguf": "Qwen-Q4_K_M", "a/b/x.y.gguf": "x.y"} {
		if got := modelName(name); got != want {
			t.Errorf("modelName(%q) = %q, want %q", name, got, want)
		}
	}
}

func TestParseLayers(t *testing.T) {
	for _, c := range []struct {
		s    string
		want Layers
	}{
		{"0:8", Layers{L0: 0, L1: 8}},
		{"12:24", Layers{L0: 12, L1: 24}},
		{"1/4", Layers{Chunk: 1, Of: 4}},
		{"4/4", Layers{Chunk: 4, Of: 4}},
		{"1/1", Layers{Chunk: 1, Of: 1}},
	} {
		if got, err := ParseLayers(c.s); err != nil || got != c.want || got.String() != c.s {
			t.Errorf("ParseLayers(%q) = %+v (%s), %v; want %+v", c.s, got, got, err, c.want)
		}
	}
	for _, s := range []string{"", "8", "8:8", "9:8", "-1:8", "a:b", "0:", ":8", "0:8:9", "0/4", "5/4", "1/0", "-1/4", "1/", "/4", "1/4/5", "1:4/5"} {
		if got, err := ParseLayers(s); err == nil {
			t.Errorf("ParseLayers(%q) = %+v, want an error", s, got)
		}
	}
	// chunk i of n is the range split -n cuts
	for i, want := range [][2]int{{0, 2}, {2, 5}, {5, 8}} {
		if l0, l1, err := (Layers{Chunk: i + 1, Of: 3}).of(8); err != nil || [2]int{l0, l1} != want {
			t.Errorf("chunk %d of 3 of 8 layers: [%d,%d), %v; want %v", i+1, l0, l1, err, want)
		}
	}
}
