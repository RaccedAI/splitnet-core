package hub

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

const (
	patience = time.Minute                 // a wait that no test is meant to use up
	prompt   = retryEvery - time.Second/10 // an answer that needs no retry comes well before the first one
)

// PullChunk writes the files in pieces of wire.MaxReadLen, verified, smallest file first, and tells the bridge it is
// done; a rerun finds them in place and reads nothing.
func TestPullChunk(t *testing.T) {
	files := chunkFiles()
	b := startBridge(t, files)
	out := filepath.Join(t.TempDir(), "models", "m-chunk2") // created by the pull
	var progress bytes.Buffer
	if err := PullChunk(context.Background(), b.addr, b.key, b.known, patience, "m", 2, out, &progress); err != nil {
		t.Fatal(err)
	}
	assertFiles(t, out, files)
	reads, dones := b.take()
	want := []wire.DownloadRead{reading(0, wire.MaxReadLen), reading(wire.MaxReadLen, wire.MaxReadLen), reading(2*wire.MaxReadLen, 123)}
	if got := ofWeights(reads); !reflect.DeepEqual(got, want) {
		t.Fatalf("reads of the weights: %+v, want %+v", got, want)
	}
	// By size, not by name (the tokenizer sorts after the weights): the bridge drops a download nobody reads from for a
	// minute, and hashing the weights must not come between two reads.
	if got, want := fileOrder(reads), []string{"config.json", "tokenizer.json", weights}; !slices.Equal(got, want) {
		t.Fatalf("files were read in the order %v, want %v", got, want)
	}
	if !reflect.DeepEqual(dones, []wire.DoneArgs{{Download: "dl1"}}) {
		t.Fatalf("Done calls: %+v, want one without an error", dones)
	}
	if !strings.Contains(progress.String(), "m chunk 2, layers [8,16), from consumer c1") {
		t.Fatalf("progress: %q", progress.String())
	}

	// Nested tokenizer-compat files are written under the output dir, as a Qwen4 chunk serves them.
	nested := map[string][]byte{
		weights:                                []byte("weights"),
		"config.json":                          []byte(`{"num_hidden_layers": 24}`),
		"tokenizer-compat/tokenizer.json":      []byte(`{"model": {"type": "BPE"}}`),
		"tokenizer-compat/chat_template.jinja": []byte("qwen4"),
	}
	nb := startBridge(t, nested)
	nout := t.TempDir()
	if err := PullChunk(context.Background(), nb.addr, nb.key, nb.known, patience, "m", 2, nout, io.Discard); err != nil {
		t.Fatal(err)
	}
	assertFiles(t, nout, nested)

	progress.Reset()
	if err := PullChunk(context.Background(), b.addr, b.key, b.known, patience, "m", 2, out, &progress); err != nil {
		t.Fatal(err)
	}
	reads, dones = b.take()
	if len(reads) != 0 || len(dones) != 1 || strings.Count(progress.String(), "already here") != 3 {
		t.Fatalf("rerun: %d reads, %d Done calls, progress %q; want no reads, one Done, all three files already here", len(reads), len(dones), progress.String())
	}
}

// A .part an earlier run left is continued at its length; one that cannot be a piece of the file is started over.
func TestPullChunkResume(t *testing.T) {
	const M = wire.MaxReadLen
	for _, c := range []struct {
		name string
		part int // bytes of the weights left in the .part
		want []wire.DownloadRead
	}{
		{"part of a piece", M + 7, []wire.DownloadRead{reading(M+7, M), reading(2*M+7, 116)}},
		{"all of it", weightsLen, nil},
		{"longer than the file", weightsLen + 10, []wire.DownloadRead{reading(0, M), reading(M, M), reading(2*M, 123)}},
	} {
		t.Run(c.name, func(t *testing.T) {
			files := chunkFiles()
			b := startBridge(t, files)
			out := t.TempDir()
			junk := append(slices.Clone(files[weights]), bytes.Repeat([]byte{'x'}, 10)...)
			if err := os.WriteFile(filepath.Join(out, weights+".part"), junk[:c.part], 0o644); err != nil {
				t.Fatal(err)
			}
			if err := PullChunk(context.Background(), b.addr, b.key, b.known, patience, "m", 2, out, nil); err != nil {
				t.Fatal(err)
			}
			assertFiles(t, out, files)
			if reads, _ := b.take(); !reflect.DeepEqual(ofWeights(reads), c.want) {
				t.Fatalf("reads of the weights: %+v, want %+v", ofWeights(reads), c.want)
			}
		})
	}
}

// A pull cancelled while reading the weights still tells the bridge, keeps the pieces it has, and the rerun asks for the
// rest.
func TestPullChunkCancel(t *testing.T) {
	files := chunkFiles()
	b := startBridge(t, files)
	out := t.TempDir()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	b.set(func(b *fakeBridge) {
		b.onRead = func(a wire.DownloadRead) {
			if a.File == weights && a.Off > 0 {
				cancel() // during the second piece, which the client may or may not still take
			}
		}
	})
	err := PullChunk(ctx, b.addr, b.key, b.known, patience, "m", 2, out, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled pull: %v, want context.Canceled", err)
	}
	if _, dones := b.take(); len(dones) != 1 || !strings.Contains(dones[0].Err, "canceled") {
		t.Fatalf("Done calls after the cancel: %+v, want one carrying the error", dones)
	}
	part, _ := os.ReadFile(filepath.Join(out, weights+".part"))
	if n := len(part); n != wire.MaxReadLen && n != 2*wire.MaxReadLen {
		t.Fatalf(".part holds %d bytes, want one or two pieces", n)
	}

	b.set(func(b *fakeBridge) { b.onRead = nil })
	if err := PullChunk(context.Background(), b.addr, b.key, b.known, patience, "m", 2, out, nil); err != nil {
		t.Fatal(err)
	}
	assertFiles(t, out, files)
	reads, _ := b.take()
	if got := ofWeights(reads); len(got) == 0 || got[0].Off != int64(len(part)) {
		t.Fatalf("the rerun read %+v, want it to start at %d", got, len(part))
	}
}

// What the bridge or the files get wrong ends the pull with an error, which the bridge hears about when a download was
// open; a file whose hash is wrong is not kept, and a list with a name that cannot be trusted is refused before any
// file is touched.
func TestPullChunkFails(t *testing.T) {
	for _, c := range []struct {
		name      string
		chunk     int
		prepare   func(b *fakeBridge)
		want      string // in the error
		opened    bool   // the manifest opened a download
		anyRead   bool   // some file was read before it failed
		keptNone  bool   // neither the weights nor their .part may remain
		untouched bool   // nothing may have been written to the output dir
	}{
		{name: "wrong hash", chunk: 2, prepare: func(b *fakeBridge) { b.sums[weights] = strings.Repeat("0", 64) },
			want: "hash", opened: true, anyRead: true, keptNone: true},
		{name: "not a hash", chunk: 2, prepare: func(b *fakeBridge) { b.sums[weights] = "xyz" }, want: "sha256", opened: true},
		{name: "path outside out", chunk: 2, prepare: func(b *fakeBridge) { b.files["../evil"] = []byte("x") },
			want: "refusing", opened: true, untouched: true},
		{name: "control characters in a name", chunk: 2, prepare: func(b *fakeBridge) { b.files["x\x1b]0;owned\x07\r\x1b[2Kconfig.json"] = []byte("x") },
			want: "not plain text", opened: true, untouched: true},
		{name: "a file and its .part", chunk: 2, prepare: func(b *fakeBridge) { b.files["tokenizer.json.part"] = []byte("x") },
			want: "tokenizer.json.part", opened: true, untouched: true},
		{name: "no bytes before the end", chunk: 2, prepare: func(b *fakeBridge) { b.short = true },
			want: "sent 0 bytes", opened: true, anyRead: true},
		{name: "more bytes than asked", chunk: 2, prepare: func(b *fakeBridge) { b.oversize = true },
			want: "for a request of", opened: true, anyRead: true},
		{name: "no such chunk", chunk: 9, prepare: func(b *fakeBridge) {}, want: wire.ErrNoModel},
	} {
		t.Run(c.name, func(t *testing.T) {
			b := startBridge(t, chunkFiles())
			b.set(c.prepare)
			out := t.TempDir()
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second) // a pull that never ends fails, not hangs
			defer cancel()
			err := PullChunk(ctx, b.addr, b.key, b.known, patience, "m", c.chunk, out, nil)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("error %v, want one containing %q", err, c.want)
			}
			reads, dones := b.take()
			if (len(reads) > 0) != c.anyRead {
				t.Fatalf("%d reads, want some: %v", len(reads), c.anyRead)
			}
			if c.opened != (len(dones) == 1 && dones[0].Err != "") || len(dones) > 1 {
				t.Fatalf("Done calls %+v, want one carrying the error: %v", dones, c.opened)
			}
			for _, p := range []string{weights, weights + ".part"} {
				if _, err := os.Stat(filepath.Join(out, p)); err == nil && c.keptNone {
					t.Fatalf("%s kept after a hash mismatch", p)
				}
			}
			if left, _ := os.ReadDir(out); c.untouched && len(left) != 0 {
				t.Fatalf("%d entries written to the output dir, want none", len(left))
			}
			if _, err := os.Stat(filepath.Join(filepath.Dir(out), "evil")); err == nil {
				t.Fatal("a file outside the output dir was written")
			}
		})
	}
}

// A model id the bridge relays from a consumer cannot put control sequences on the terminal.
func TestPullChunkShowsPlainText(t *testing.T) {
	b := startBridge(t, chunkFiles())
	b.set(func(b *fakeBridge) { b.model = "m\x1b[2J\x07" })
	var progress bytes.Buffer
	if err := PullChunk(context.Background(), b.addr, b.key, b.known, patience, "m", 2, t.TempDir(), &progress); err != nil {
		t.Fatal(err)
	}
	if out := progress.String(); strings.ContainsAny(out, "\x1b\x07") || strings.Count(out, `"m\x1b[2J\a" chunk 2`) != 2 {
		t.Fatalf("progress %q, want the model id quoted, in the header and in the summary", out)
	}
}

// both runs a PullChunk and a ListComposition at once against the bridge, each dialing with key and waiting up to
// wait for its admission, and returns their errors and how long it took until both were done.
func both(t *testing.T, b *bridgeEnv, key ed25519.PrivateKey, out string, wait time.Duration) (errs [2]error, took time.Duration) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second) // a call that never ends fails, not hangs
	defer cancel()
	t0 := time.Now()
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		errs[0] = PullChunk(ctx, b.addr, key, b.known, wait, "m", 2, out, nil)
	}()
	go func() {
		defer wg.Done()
		comp, err := ListComposition(ctx, b.addr, key, b.known, wait)
		if err == nil && (len(comp.Models) != 1 || comp.Models[0].ID != "m") {
			err = fmt.Errorf("composition %+v, want the model m", comp)
		}
		errs[1] = err
	}()
	wg.Wait()
	return errs, time.Since(t0)
}

// A pull client is retried only while the bridge has not decided or cannot be reached: a key waiting for approval is
// admitted on the retry after the approval, connections the bridge drops are redialed, and the wait ends the pull; an
// answer that retrying cannot change, a refused key or a bridge key that is not the pinned one, ends it at once.
func TestAdmission(t *testing.T) {
	pinOther := func(b *bridgeEnv) { // known_bridges pins another key for the bridge's address
		if err := os.WriteFile(b.known, []byte(b.addr+" "+auth.Public(b.denied)+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	for _, c := range []struct {
		name   string
		key    func(b *bridgeEnv) ed25519.PrivateKey
		setup  func(b *bridgeEnv)
		wait   time.Duration
		is     []error       // both calls fail with these (none and no text: both succeed)
		text   string        // ... and with this in their messages
		before time.Duration // both calls are done before this
		after  time.Duration // ... and not before this
		check  func(t *testing.T, admitted, pendings int)
	}{
		{name: "admitted", key: func(b *bridgeEnv) ed25519.PrivateKey { return b.key }, wait: patience, before: prompt,
			check: func(t *testing.T, admitted, pendings int) {
				if admitted != 2 || pendings != 0 {
					t.Errorf("%d connections, %d pending verdicts; want one connection per call", admitted, pendings)
				}
			}},
		{name: "refused", key: func(b *bridgeEnv) ed25519.PrivateKey { return b.denied }, wait: patience, before: prompt,
			is: []error{auth.ErrRefused}},
		{name: "bridge key differs from the pinned one", key: func(b *bridgeEnv) ed25519.PrivateKey { return b.key }, setup: pinOther,
			wait: patience, before: prompt, text: "pins"},
		{name: "never approved", key: func(b *bridgeEnv) ed25519.PrivateKey { return b.pending }, wait: 300 * time.Millisecond, before: prompt,
			is: []error{context.DeadlineExceeded, auth.ErrPending}, text: "not admitted within 300ms"},
		{name: "approved while waiting", key: func(b *bridgeEnv) ed25519.PrivateKey { return b.pending },
			setup: func(b *bridgeEnv) { b.approveAfter(2) }, wait: patience, before: 5 * time.Second, after: retryEvery,
			check: func(t *testing.T, admitted, pendings int) {
				if admitted != 2 || pendings != 2 {
					t.Errorf("%d connections, %d pending verdicts; want each call told to wait once, then admitted", admitted, pendings)
				}
			}},
		{name: "connections dropped", key: func(b *bridgeEnv) ed25519.PrivateKey { return b.key },
			setup: func(b *bridgeEnv) { b.set(func(b *fakeBridge) { b.drops = []bool{true, false} }) }, wait: patience, before: 5 * time.Second, after: retryEvery},
	} {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel() // those that wait for a retry take two seconds each
			files := chunkFiles()
			b := startBridge(t, files)
			if c.setup != nil {
				c.setup(b)
			}
			out := t.TempDir()
			errs, took := both(t, b, c.key(b), out, c.wait)
			for i, err := range errs {
				call := []string{"PullChunk", "ListComposition"}[i]
				switch {
				case c.is == nil && c.text == "":
					if err != nil {
						t.Errorf("%s: %v", call, err)
					}
				case err == nil:
					t.Errorf("%s succeeded, want an error", call)
				default:
					for _, want := range c.is {
						if !errors.Is(err, want) {
							t.Errorf("%s: %v, want it to wrap %q", call, err, want)
						}
					}
					if !strings.Contains(err.Error(), c.text) {
						t.Errorf("%s: %v, want it to say %q", call, err, c.text)
					}
				}
			}
			if took >= c.before || took < c.after {
				t.Errorf("both calls took %s, want between %s and %s", took, c.after, c.before)
			}
			if c.is == nil && c.text == "" {
				assertFiles(t, out, files)
			} else if left, _ := os.ReadDir(out); len(left) != 0 {
				t.Errorf("%d entries written to the output dir by a pull that was never admitted", len(left))
			}
			if reads, dones := b.take(); (c.is != nil || c.text != "") && len(reads)+len(dones) != 0 {
				t.Errorf("the bridge saw %d reads and %d Done calls from a client it did not admit", len(reads), len(dones))
			}
			if c.check != nil {
				admitted, pendings := b.counts()
				c.check(t, admitted, pendings)
			}
		})
	}
}

// A pull makes one connection to the bridge, whether it lists or downloads, and its wait bounds only the admission: a
// download that takes longer than that goes on.
func TestPullChunkOneConnection(t *testing.T) {
	b := startBridge(t, chunkFiles())
	b.set(func(b *fakeBridge) { b.onRead = func(wire.DownloadRead) { time.Sleep(30 * time.Millisecond) } }) // five reads
	const wait = 40 * time.Millisecond
	ctx := context.Background()

	t0 := time.Now()
	if err := PullChunk(ctx, b.addr, b.key, b.known, wait, "m", 2, t.TempDir(), nil); err != nil {
		t.Fatal(err)
	}
	if took := time.Since(t0); took < 3*wait {
		t.Fatalf("the pull took %s, want a download that outlasts the wait of %s", took, wait)
	}
	if admitted, _ := b.counts(); admitted != 1 {
		t.Fatalf("a chunk pull made %d connections, want 1", admitted)
	}
	if _, err := ListComposition(ctx, b.addr, b.key, b.known, wait); err != nil {
		t.Fatal(err)
	}
	if admitted, _ := b.counts(); admitted != 2 {
		t.Fatalf("a chunk pull and a listing made %d connections, want 2", admitted)
	}
}

func TestListComposition(t *testing.T) {
	b := startBridge(t, chunkFiles())
	comp, err := ListComposition(context.Background(), b.addr, b.key, b.known, patience)
	if err != nil {
		t.Fatal(err)
	}
	if len(comp.Models) != 1 || comp.Models[0].ID != "m" || len(comp.Models[0].Chunks) != 2 || len(comp.Models[0].Chunks[1].Consumers) != 2 {
		t.Fatalf("composition: %+v", comp)
	}
}
