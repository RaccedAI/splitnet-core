package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"io"
	"net"
	"net/rpc"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/hub"
	"splitmeshai/internal/wire"
)

func TestParse(t *testing.T) {
	withDefaults := func(c config) config {
		c.Key, c.Wait = auth.KeyFile, 5*time.Minute
		if c.Bridge == "" && c.Repo != "" && c.Rev == "" {
			c.Rev = "main"
		}
		return c
	}
	for _, c := range []struct {
		name string
		args []string
		want config
		err  string
	}{
		{"hugging face", []string{"mlx-community/Qwen3.5-0.8B-MLX-4bit"},
			withDefaults(config{Repo: "mlx-community/Qwen3.5-0.8B-MLX-4bit", Out: "models/Qwen3.5-0.8B-MLX-4bit"}), ""},
		{"hugging face, own dir", []string{"-out", "x", "o/r"}, withDefaults(config{Repo: "o/r", Out: "x"}), ""},
		{"hugging face, pinned revision", []string{"-rev", "v1", "-out", "x", "o/r"}, withDefaults(config{Repo: "o/r", Rev: "v1", Out: "x"}), ""},
		{"hugging face, some files", []string{"-out", "x", "o/r", "*Q4_K_M*.gguf", "config.json"},
			withDefaults(config{Repo: "o/r", Files: []string{"*Q4_K_M*.gguf", "config.json"}, Out: "x"}), ""},
		{"layers", []string{"-layers", "12:24", "o/r", "*Q4_K_M*.gguf"},
			withDefaults(config{Repo: "o/r", Files: []string{"*Q4_K_M*.gguf"}, Layers: hub.Layers{L0: 12, L1: 24}, Out: "models/r-layers12-24"}), ""},
		{"a chunk of equal ones, own id and dir", []string{"-layers", "2/4", "-model-id", "m", "-out", "x", "o/r"},
			withDefaults(config{Repo: "o/r", Layers: hub.Layers{Chunk: 2, Of: 4}, ID: "m", Out: "x"}), ""},
		{"a chunk of equal ones", []string{"-layers", "2/4", "o/r"},
			withDefaults(config{Repo: "o/r", Layers: hub.Layers{Chunk: 2, Of: 4}, Out: "models/r-chunk2of4"}), ""},
		{"chunk", []string{"-bridge", "host:7100", "-model", "Qwen3.5-0.8B-MLX-4bit", "-chunk", "2"},
			withDefaults(config{Bridge: "host:7100", Model: "Qwen3.5-0.8B-MLX-4bit", Chunk: 2, Out: "models/Qwen3.5-0.8B-MLX-4bit-chunk2"}), ""},
		{"chunk, own dir, key and wait", []string{"-bridge", "[::1]:7100", "-model", "m", "-chunk", "1", "-out", "d", "-key", "k", "-wait", "30s"},
			config{Bridge: "[::1]:7100", Model: "m", Chunk: 1, Out: "d", Key: "k", Wait: 30 * time.Second}, ""},
		{"a model id cannot leave models/", []string{"-bridge", "h:1", "-model", "../../etc", "-chunk", "1"},
			withDefaults(config{Bridge: "h:1", Model: "../../etc", Chunk: 1, Out: "models/....etc-chunk1"}), ""},
		{"list", []string{"-bridge", "host:7100", "-list"}, withDefaults(config{Bridge: "host:7100", List: true}), ""},
		{"list on this host", []string{"-bridge", ":7100", "-list"}, withDefaults(config{Bridge: ":7100", List: true}), ""},

		{"nothing", nil, config{}, "want owner/repo"},
		{"no owner", []string{"repo"}, config{}, "not owner/repo"},
		{"too deep", []string{"a/b/c"}, config{}, "not owner/repo"},
		{"empty name", []string{"a/"}, config{}, "not owner/repo"},
		{"chunk without bridge", []string{"-chunk", "2", "o/r"}, config{}, "need -bridge"},
		{"layers that are no range", []string{"-layers", "8", "o/r"}, config{}, "bad layers"},
		{"layers reversed", []string{"-layers", "8:4", "o/r"}, config{}, "bad layers"},
		{"chunk 5 of 4", []string{"-layers", "5/4", "o/r"}, config{}, "bad layers"},
		{"model id without layers", []string{"-model-id", "m", "o/r"}, config{}, "-model-id needs -layers"},
		{"layers with a bridge", []string{"-bridge", "h:1", "-model", "m", "-chunk", "1", "-layers", "0:8"}, config{}, "not with -bridge"},
		{"rev with a bridge", []string{"-bridge", "h:1", "-list", "-rev", "v1"}, config{}, "not with -bridge"},
		{"model id with a bridge", []string{"-bridge", "h:1", "-list", "-model-id", "m"}, config{}, "not with -bridge"},
		{"list without bridge", []string{"-list"}, config{}, "need -bridge"},
		{"owner is .", []string{"./b"}, config{}, "not owner/repo"},
		{"owner is ..", []string{"../b"}, config{}, "not owner/repo"},
		{"name is .", []string{"a/."}, config{}, "not owner/repo"},
		{"name is ..", []string{"a/.."}, config{}, "not owner/repo"},
		{"bridge without a port", []string{"-bridge", "host", "-list"}, config{}, "missing port"},
		{"bridge with an empty port", []string{"-bridge", "host:", "-list"}, config{}, "is not a number from 1 to 65535"},
		{"bridge with a port that is no number", []string{"-bridge", "host:abc", "-list"}, config{}, "is not a number from 1 to 65535"},
		{"bridge with port 0", []string{"-bridge", "host:0", "-list"}, config{}, "is not a number from 1 to 65535"},
		{"bridge with a port too big", []string{"-bridge", "host:65536", "-list"}, config{}, "is not a number from 1 to 65535"},
		{"bridge and a repo", []string{"-bridge", "h:1", "-list", "o/r"}, config{}, "unexpected argument"},
		{"bridge without anything to do", []string{"-bridge", "h:1"}, config{}, "-list, or -model and -chunk"},
		{"model without chunk", []string{"-bridge", "h:1", "-model", "m"}, config{}, "-list, or -model and -chunk"},
		{"chunk 0", []string{"-bridge", "h:1", "-model", "m", "-chunk", "0"}, config{}, "counted from 1"},
		{"chunk negative", []string{"-bridge", "h:1", "-model", "m", "-chunk", "-1"}, config{}, "counted from 1"},
		{"list with a model", []string{"-bridge", "h:1", "-list", "-model", "m"}, config{}, "-list takes no"},
		{"wait zero", []string{"-bridge", "h:1", "-list", "-wait", "0s"}, config{}, "-wait must be positive"},
		{"unknown flag", []string{"-nope"}, config{}, "not defined"},
	} {
		t.Run(c.name, func(t *testing.T) {
			var errOut bytes.Buffer
			got, err := parse(c.args, &errOut)
			if c.err != "" {
				if err == nil || !strings.Contains(errOut.String(), c.err) {
					t.Fatalf("parse: %v, output %q; want an error mentioning %q", err, errOut.String(), c.err)
				}
				return
			}
			if err != nil || !reflect.DeepEqual(got, c.want) {
				t.Fatalf("parse: %+v, %v; want %+v", got, err, c.want)
			}
		})
	}
	if _, err := parse([]string{"-h"}, io.Discard); !errors.Is(err, flag.ErrHelp) {
		t.Fatalf("-h: %v, want flag.ErrHelp", err)
	}
}

func TestPrintComposition(t *testing.T) {
	consumers := func(n int) []wire.ConsumerStatus { return make([]wire.ConsumerStatus, n) }
	group := func(a, b, n int) wire.ChunkGroup {
		return wire.ChunkGroup{Layers: wire.Range{Layer0: a, Layer1: b}, Consumers: consumers(n)}
	}
	seeded := group(0, 8, 1)
	seeded.Consumers = append(seeded.Consumers, wire.ConsumerStatus{Seed: true}, wire.ConsumerStatus{Seed: true})
	seededOnly := wire.ChunkGroup{Layers: wire.Range{Layer0: 8, Layer1: 16}, Consumers: []wire.ConsumerStatus{{Seed: true}}}
	var out bytes.Buffer
	printComposition(&out, wire.Composition{})
	printComposition(&out, wire.Composition{Models: []wire.ModelComposition{
		{ID: "full", NLayers: 24, Complete: true, Chunks: []wire.ChunkGroup{group(0, 8, 2), group(8, 16, 1), group(16, 24, 1)}},
		{ID: "partial", NLayers: 24, Problem: `pipeline incomplete: model "partial": no consumer hosts layers [8,16)`,
			Chunks: []wire.ChunkGroup{group(0, 8, 1), group(16, 24, 1)}},
		{ID: "seeded", NLayers: 16, Problem: `pipeline incomplete: model "seeded": no consumer hosts layers [8,16)`,
			Chunks: []wire.ChunkGroup{seeded, seededOnly}},
		{ID: "unknown", NLayers: 4},
		// text from a consumer cannot put control sequences on the terminal
		{ID: "evil\x1b]0;owned\x07", NLayers: 4, Problem: "boom\x1b[2J"},
	}})
	want := `the bridge hosts no models
full: 24 layers, complete
  chunk 1  layers [0,8)      consumers 2
  chunk 2  layers [8,16)     consumers 1
  chunk 3  layers [16,24)    consumers 1
partial: 24 layers, incomplete: pipeline incomplete: model "partial": no consumer hosts layers [8,16)
  chunk 1  layers [0,8)      consumers 1
  chunk 2  layers [16,24)    consumers 1
seeded: 16 layers, incomplete: pipeline incomplete: model "seeded": no consumer hosts layers [8,16)
  chunk 1  layers [0,8)      consumers 1  seeders 2
  chunk 2  layers [8,16)     consumers 0  seeders 1
unknown: 4 layers, incomplete
"evil\x1b]0;owned\a": 4 layers, incomplete: "boom\x1b[2J"
`
	if out.String() != want {
		t.Fatalf("listing:\n%s\nwant:\n%s", out.String(), want)
	}
}

// slowBridge serves one chunk of model "m", a 100 byte file, taking delay to answer each Read. It admits the key at
// startBridge's keyFile, refuses the public key in denied and keeps every other key pending, as a real bridge does.
type slowBridge struct {
	data   []byte
	delay  time.Duration
	denied string
	conns  atomic.Int32 // connections admitted so far
}

func (b *slowBridge) Composition(_ wire.Empty, r *wire.Composition) error {
	*r = wire.Composition{Models: []wire.ModelComposition{{ID: "m", NLayers: 8, Complete: true,
		Chunks: []wire.ChunkGroup{{Layers: wire.Range{Layer1: 8}, Consumers: make([]wire.ConsumerStatus, 2)}}}}}
	return nil
}

func (b *slowBridge) Manifest(a wire.ManifestArgs, r *wire.ManifestReply) error {
	sum := sha256.Sum256(b.data)
	*r = wire.ManifestReply{Download: "d", Model: a.Model, Consumer: "c", Layers: wire.Range{Layer1: 8},
		Files: []wire.FileInfo{{Name: "model.safetensors", Size: int64(len(b.data)), SHA256: hex.EncodeToString(sum[:])}}}
	return nil
}

func (b *slowBridge) Read(a wire.DownloadRead, r *wire.ReadReply) error {
	time.Sleep(b.delay)
	r.Data = b.data[a.Off:min(a.Off+int64(a.Len), int64(len(b.data)))]
	return nil
}

func (b *slowBridge) Done(wire.DoneArgs, *wire.Empty) error { return nil }

// startBridge serves b on 127.0.0.1 and admits the key at keyFile as a pull client; it returns the bridge's address.
func startBridge(t *testing.T, b *slowBridge, keyFile string) string {
	t.Helper()
	bridgeKey, err := auth.LoadKey(filepath.Join(t.TempDir(), "bridge"))
	if err != nil {
		t.Fatal(err)
	}
	key, err := auth.LoadKey(keyFile)
	if err != nil {
		t.Fatal(err)
	}
	adm := &auth.Admitter{Key: bridgeKey, Decide: func(p auth.Peer) auth.Verdict {
		switch p.Key {
		case auth.Public(key):
			return auth.Admitted
		case b.denied:
			return auth.Refused
		}
		return auth.Pending
	}}
	srv := rpc.NewServer()
	if err := srv.RegisterName("Bridge", b); err != nil {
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
			go func() {
				if c, _, err := adm.Admit(conn); err == nil {
					b.conns.Add(1)
					srv.ServeConn(c)
				}
			}()
		}
	}()
	return ln.Addr().String()
}

// -list prints the bridge's models; a chunk pull works even when the download takes longer than -wait, which only
// bounds the wait for admission; each makes one connection. A key the bridge never admits ends at -wait, and a key it
// refuses ends the run at once.
func TestRun(t *testing.T) {
	keys := t.TempDir()
	keyFile, deniedFile, pendingFile := filepath.Join(keys, "key"), filepath.Join(keys, "denied", "key"), filepath.Join(keys, "pending", "key")
	denied, err := auth.LoadKey(deniedFile)
	if err != nil {
		t.Fatal(err)
	}
	b := &slowBridge{data: bytes.Repeat([]byte("splitnet"), 12), delay: 700 * time.Millisecond, denied: auth.Public(denied)}
	addr := startBridge(t, b, keyFile)
	cfg := config{Bridge: addr, Key: keyFile, Wait: 300 * time.Millisecond}
	ctx := context.Background()

	var stdout, stderr bytes.Buffer
	cfg.List = true
	if err := run(ctx, cfg, &stdout, &stderr); err != nil {
		t.Fatal(err)
	}
	if want := "m: 8 layers, complete\n  chunk 1  layers [0,8)      consumers 2\n"; stdout.String() != want {
		t.Fatalf("-list printed %q, want %q", stdout.String(), want)
	}
	if n := b.conns.Load(); n != 1 {
		t.Fatalf("-list made %d connections, want 1", n)
	}

	out := t.TempDir()
	cfg.List, cfg.Model, cfg.Chunk, cfg.Out = false, "m", 1, out
	t0 := time.Now()
	if err := run(ctx, cfg, &stdout, &stderr); err != nil {
		t.Fatalf("a download that outlasts -wait: %v", err)
	}
	if got, _ := os.ReadFile(filepath.Join(out, "model.safetensors")); !bytes.Equal(got, b.data) || time.Since(t0) < cfg.Wait {
		t.Fatalf("pulled %d bytes in %s, want the file, and a download longer than -wait (%s)", len(got), time.Since(t0), cfg.Wait)
	}
	if n := b.conns.Load(); n != 2 {
		t.Fatalf("a chunk pull made %d connections after -list's one, want 1", n-1)
	}

	cfg.Key = pendingFile // generated, and never approved
	t0 = time.Now()
	err = run(ctx, cfg, &stdout, &stderr)
	if !errors.Is(err, context.DeadlineExceeded) || !errors.Is(err, auth.ErrPending) || !strings.Contains(err.Error(), "not admitted within 300ms") || time.Since(t0) > 2*time.Second {
		t.Fatalf("a key that stays pending: %v after %s, want -wait's deadline (300ms) with the reason", err, time.Since(t0))
	}

	cfg.Key, cfg.Wait = deniedFile, time.Minute
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second) // a run that retries a refusal fails, not hangs
	defer cancel()
	t0 = time.Now()
	if err := run(ctx, cfg, &stdout, &stderr); !errors.Is(err, auth.ErrRefused) || time.Since(t0) > 2*time.Second {
		t.Fatalf("a refused key: %v after %s, want auth.ErrRefused at once", err, time.Since(t0))
	}
}
