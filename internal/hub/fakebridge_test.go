package hub

import (
	"bytes"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"math/rand"
	"net"
	"net/rpc"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

const (
	weights    = "model.safetensors"
	weightsLen = 2*wire.MaxReadLen + 123 // three pieces: two full ones and a short one
)

// fakeBridge is the pull side of a bridge, serving one chunk of model "m" (chunk 2, layers [8,16), download "dl1") from
// memory and recording what the client asked for. The test changes its behaviour between pulls, so the knobs and the
// records are guarded.
type fakeBridge struct {
	mu        sync.Mutex
	files     map[string][]byte
	sums      map[string]string // the sha256 the manifest advertises instead of the real one
	model     string            // the model id the manifest names instead of "m"
	short     bool              // answer Read with no bytes
	oversize  bool              // answer Read with the rest of the file, whatever Len was
	approved  bool              // the pending key is admitted
	drops     []bool            // how to close the next connections on arrival, as a bridge with its handshake slots taken does: true resets, false ends with EOF
	onRead    func(wire.DownloadRead)
	manifests []wire.ManifestArgs
	reads     []wire.DownloadRead
	dones     []wire.DoneArgs
	admitted  int // connections admitted (the real bridge announces each as server_joined)
	pendings  int // pending verdicts given
}

func (b *fakeBridge) Composition(_ wire.Empty, r *wire.Composition) error {
	*r = wire.Composition{Models: []wire.ModelComposition{{ID: "m", NLayers: 24, Complete: true, Chunks: []wire.ChunkGroup{
		{Layers: wire.Range{Layer1: 8}, Embed: true, Consumers: []wire.ConsumerStatus{{ID: "c0"}}},
		{Layers: wire.Range{Layer0: 8, Layer1: 16}, Consumers: []wire.ConsumerStatus{{ID: "c1"}, {ID: "c2"}}},
	}}}}
	return nil
}

func (b *fakeBridge) Manifest(a wire.ManifestArgs, r *wire.ManifestReply) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.manifests = append(b.manifests, a)
	if a.Model != "m" || a.Chunk != 2 {
		return fmt.Errorf("%s: model %q chunk %d; m has chunks 1 [0,8) and 2 [8,16)", wire.ErrNoModel, a.Model, a.Chunk)
	}
	*r = wire.ManifestReply{Download: "dl1", Model: "m", Consumer: "c1", Layers: wire.Range{Layer0: 8, Layer1: 16}}
	if b.model != "" {
		r.Model = b.model
	}
	for _, name := range slices.Sorted(maps.Keys(b.files)) {
		sum := sha256.Sum256(b.files[name])
		hexsum := hex.EncodeToString(sum[:])
		if s, ok := b.sums[name]; ok {
			hexsum = s
		}
		r.Files = append(r.Files, wire.FileInfo{Name: name, Size: int64(len(b.files[name])), SHA256: hexsum})
	}
	return nil
}

func (b *fakeBridge) Read(a wire.DownloadRead, r *wire.ReadReply) error {
	b.mu.Lock()
	b.reads = append(b.reads, a)
	data, ok := b.files[a.File]
	short, oversize, hook := b.short, b.oversize, b.onRead
	b.mu.Unlock()
	switch {
	case a.Download != "dl1":
		return errors.New("unknown download")
	case !ok:
		return errors.New("file not in the manifest")
	case a.Len <= 0 || a.Len > wire.MaxReadLen || a.Off < 0 || a.Off > int64(len(data)):
		return fmt.Errorf("bad read %+v of %d bytes", a, len(data))
	}
	end := min(a.Off+int64(a.Len), int64(len(data)))
	switch {
	case oversize:
		r.Data = data[a.Off:]
	case !short:
		r.Data = data[a.Off:end]
	}
	if hook != nil {
		hook(a)
	}
	return nil
}

func (b *fakeBridge) Done(a wire.DoneArgs, _ *wire.Empty) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.dones = append(b.dones, a)
	return nil
}

// set changes the bridge's behaviour between pulls.
func (b *fakeBridge) set(f func(b *fakeBridge)) {
	b.mu.Lock()
	defer b.mu.Unlock()
	f(b)
}

// take returns what the bridge recorded since the last call and clears it.
func (b *fakeBridge) take() (reads []wire.DownloadRead, dones []wire.DoneArgs) {
	b.mu.Lock()
	defer b.mu.Unlock()
	reads, dones = b.reads, b.dones
	b.reads, b.dones, b.manifests = nil, nil, nil
	return reads, dones
}

// verdict is the answer for the pending key: pending until the bridge is told to approve it.
func (b *fakeBridge) verdict() auth.Verdict {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.approved {
		return auth.Admitted
	}
	b.pendings++
	return auth.Pending
}

// approveAfter admits the pending key once n pending verdicts have been given, as the operator would.
func (b *fakeBridge) approveAfter(n int) {
	go func() {
		for end := time.Now().Add(10 * time.Second); time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
			b.mu.Lock()
			if b.pendings >= n {
				b.approved = true
				b.mu.Unlock()
				return
			}
			b.mu.Unlock()
		}
	}()
}

// dropping says whether the next connection is to be closed on arrival, and whether with a reset.
func (b *fakeBridge) dropping() (drop, reset bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(b.drops) == 0 {
		return false, false
	}
	reset, b.drops = b.drops[0], b.drops[1:]
	return true, reset
}

// join counts an admitted connection.
func (b *fakeBridge) join() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.admitted++
}

// counts returns how many connections were admitted and how many pending verdicts were given.
func (b *fakeBridge) counts() (admitted, pendings int) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.admitted, b.pendings
}

// bridgeEnv is a fake bridge listening on 127.0.0.1 behind a real auth.Admitter that admits one pull key, keeps
// another one pending until the test approves it, and refuses the rest.
type bridgeEnv struct {
	*fakeBridge
	addr, known string
	key         ed25519.PrivateKey // admitted as a pull client
	pending     ed25519.PrivateKey // pending (a connection request) until approved
	denied      ed25519.PrivateKey // refused
}

func startBridge(t *testing.T, files map[string][]byte) *bridgeEnv {
	t.Helper()
	dir := t.TempDir()
	load := func(name string) ed25519.PrivateKey {
		k, err := auth.LoadKey(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		return k
	}
	bridgeKey, key, pending, denied := load("bridge"), load("key"), load("pending"), load("denied")
	authorized := auth.NewAuthorized(filepath.Join(dir, "authorized_keys"))
	if err := authorized.Add(auth.Public(key), auth.RolePull, "test"); err != nil {
		t.Fatal(err)
	}
	fb := &fakeBridge{files: files, sums: map[string]string{}}
	adm := &auth.Admitter{Key: bridgeKey, Decide: func(p auth.Peer) auth.Verdict {
		if e, ok, _ := authorized.Lookup(p.Key); ok && e.Allows(p.Role) {
			return auth.Admitted
		}
		if p.Key == auth.Public(pending) {
			return fb.verdict()
		}
		return auth.Refused
	}}
	srv := rpc.NewServer()
	if err := srv.RegisterName("Bridge", fb); err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			if drop, reset := fb.dropping(); drop {
				go func() {
					if reset {
						conn.(*net.TCPConn).SetLinger(0) // closing then sends a reset
					} else {
						conn.SetReadDeadline(time.Now().Add(time.Second))
						conn.Read(make([]byte, 4096)) // take the client's hello, so that closing is seen as EOF
					}
					conn.Close()
				}()
				continue
			}
			go func() {
				if c, _, err := adm.Admit(conn); err == nil {
					fb.join()
					srv.ServeConn(c)
				}
			}()
		}
	}()
	return &bridgeEnv{fb, ln.Addr().String(), auth.KnownBridges(filepath.Join(dir, "key")), key, pending, denied}
}

// chunkFiles is what the fake consumer serves: two small files and weights that take three reads. The tokenizer sorts
// by name after the weights, but is smaller.
func chunkFiles() map[string][]byte {
	w := make([]byte, weightsLen)
	rand.New(rand.NewSource(1)).Read(w)
	return map[string][]byte{"config.json": []byte(`{"num_hidden_layers": 24}`), "tokenizer.json": []byte(`{"model": {"type": "BPE"}}`), weights: w}
}

// reading is a Bridge.Read of the weights.
func reading(off int64, n int) wire.DownloadRead {
	return wire.DownloadRead{Download: "dl1", File: weights, Off: off, Len: n}
}

// ofWeights keeps the reads of the weights.
func ofWeights(reads []wire.DownloadRead) (out []wire.DownloadRead) {
	for _, r := range reads {
		if r.File == weights {
			out = append(out, r)
		}
	}
	return out
}

// fileOrder lists the files that reads touch, in the order they were first read.
func fileOrder(reads []wire.DownloadRead) (order []string) {
	for _, r := range reads {
		if !slices.Contains(order, r.File) {
			order = append(order, r.File)
		}
	}
	return order
}

func assertFiles(t *testing.T, out string, files map[string][]byte) {
	t.Helper()
	for name, want := range files {
		if got, err := os.ReadFile(filepath.Join(out, name)); err != nil || !bytes.Equal(got, want) {
			t.Fatalf("%s: %d bytes (%v), want the %d served", name, len(got), err, len(want))
		}
	}
}
