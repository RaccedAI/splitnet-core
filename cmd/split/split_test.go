package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"splitmeshai/internal/gguf"
)

// tinyLayers is the layer count TestPlan cuts; tiny is the random tiny qwen4exp of internal/ggml's tests (8 layers,
// its PLE layer in the first two), which the tests that write chunks need.
const tinyLayers = 6

var tiny = filepath.Join("..", "..", "models", "tiny-qwen4exp")

func needTiny(t *testing.T) {
	t.Helper()
	if _, err := os.Stat(filepath.Join(tiny, "tiny-qwen4exp.gguf")); err != nil {
		t.Skipf("model not present: %v", err)
	}
}

// Ranges that do not tile the model, and a -n that cannot cut it, are refused with a reason before anything is written.
func TestPlan(t *testing.T) {
	for _, c := range []struct {
		name string
		cfg  config
		want []layerRange
		err  string
	}{
		{"even", config{N: 3}, []layerRange{{0, 2}, {2, 4}, {4, 6}}, ""},
		{"sizes differ by one", config{N: 4}, []layerRange{{0, 1}, {1, 3}, {3, 4}, {4, 6}}, ""},
		{"one layer each", config{N: 6}, []layerRange{{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}}, ""},
		{"ranges win over -n", config{N: 0, Ranges: "0:6"}, []layerRange{{0, 6}}, ""},
		{"n zero", config{N: 0}, nil, "-n must be at least 1"},
		{"n negative", config{N: -2}, nil, "-n must be at least 1"},
		{"n above the layers", config{N: 7}, nil, "only 6 layers"},
		{"gap", config{Ranges: "0:2,3:6"}, nil, "gap: layers [2,3)"},
		{"gap at the start", config{Ranges: "1:6"}, nil, "gap: layers [0,1)"},
		{"gap at the end", config{Ranges: "0:4"}, nil, "gap: layers [4,6)"},
		{"overlap", config{Ranges: "0:3,2:6"}, nil, "overlap"},
		{"out of order", config{Ranges: "3:6,0:3"}, nil, "gap: layers [0,3)"},
		{"beyond the model", config{Ranges: "0:7"}, nil, "outside"},
		{"empty", config{Ranges: "0:0,0:6"}, nil, "empty"},
		{"reversed", config{Ranges: "4:2"}, nil, "empty"},
		{"negative", config{Ranges: "-1:6"}, nil, "outside"},
		{"not numbers", config{Ranges: "a:b"}, nil, "bad range"},
		{"no colon", config{Ranges: "0-6"}, nil, "bad range"},
		{"trailing comma", config{Ranges: "0:3,3:6,"}, nil, "bad range"},
	} {
		t.Run(c.name, func(t *testing.T) {
			got, err := plan(c.cfg, tinyLayers)
			if c.err != "" {
				if err == nil || !strings.Contains(err.Error(), c.err) {
					t.Fatalf("plan: %v, want an error containing %q", err, c.err)
				}
				return
			}
			if err != nil || !reflect.DeepEqual(got, c.want) {
				t.Fatalf("plan: %v, %v; want %v", got, err, c.want)
			}
		})
	}
}

func TestRunRefuses(t *testing.T) {
	needTiny(t)
	empty := t.TempDir()
	for _, c := range []struct {
		name string
		cfg  config
		err  string
	}{
		{"gap in -ranges", config{Model: tiny, Ranges: "0:2,3:8"}, "gap"},
		{"-n 0", config{Model: tiny, N: 0}, "-n"},
		{"no -model", config{N: 3}, "-model is required"},
		{"no such model", config{Model: filepath.Join(tiny, "missing"), N: 3}, "no such file"},
		{"a dir without a model", config{Model: empty, N: 3}, "no .gguf file"},
	} {
		t.Run(c.name, func(t *testing.T) {
			c.cfg.Out = filepath.Join(t.TempDir(), "chunks")
			if err := run(context.Background(), io.Discard, c.cfg); err == nil || !strings.Contains(err.Error(), c.err) {
				t.Fatalf("run: %v, want an error containing %q", err, c.err)
			}
			if _, err := os.Stat(c.cfg.Out); err == nil {
				t.Fatal("the output dir was created")
			}
		})
	}
}

// A Ctrl-C while a chunk is written stops the write and leaves neither its weights nor their temporary file.
func TestRunCancelled(t *testing.T) {
	needTiny(t)
	ctx, cancel := context.WithCancel(context.Background())
	out := filepath.Join(t.TempDir(), "chunks")
	// cancels at chunk1's first status line, printed once the first bytes are written
	if err := run(ctx, cancelWriter(cancel), config{Model: tiny, Out: out, N: 3}); !errors.Is(err, context.Canceled) {
		t.Fatalf("run: %v, want context.Canceled", err)
	}
	files, err := os.ReadDir(filepath.Join(out, "chunk1"))
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		if strings.Contains(f.Name(), "gguf") {
			t.Errorf("chunk1/%s was left behind", f.Name())
		}
	}
}

// cancelWriter cancels its context at every write.
type cancelWriter context.CancelFunc

func (c cancelWriter) Write(b []byte) (int, error) { c(); return len(b), nil }

// A GGUF model (the random tiny qwen4exp of internal/ggml's tests) becomes chunk dirs of model.gguf plus the side files,
// with the model named after its dir: each model.gguf is the image a consumer of that layer range serves. Ranges that
// put the PLE layer outside the first chunk are refused before anything is written.
func TestSplitGGUF(t *testing.T) {
	src := tiny
	f, err := gguf.Open(src)
	if err != nil {
		t.Skipf("model not present: %v", err)
	}
	defer f.Close()
	out := t.TempDir()
	if err := run(context.Background(), io.Discard, config{Model: src, Out: out, N: 3}); err != nil {
		t.Fatal(err)
	}
	for i, r := range []layerRange{{0, 2}, {2, 5}, {5, 8}} {
		dir := filepath.Join(out, fmt.Sprintf("chunk%d", i+1))
		got, err := os.ReadFile(filepath.Join(dir, "model.gguf"))
		if err != nil {
			t.Fatal(err)
		}
		im, err := f.Chunk(r.a, r.b, "tiny-qwen4exp")
		if err != nil {
			t.Fatal(err)
		}
		want := make([]byte, im.Size())
		if _, err := im.ReadAt(want, 0); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, want) {
			t.Errorf("%s/model.gguf is not the image a consumer of layers [%d,%d) serves", dir, r.a, r.b)
		}
		for _, side := range gguf.SideFiles {
			_, err := os.Stat(filepath.Join(dir, side))
			if _, in := os.Stat(filepath.Join(src, side)); (in == nil) != (err == nil) {
				t.Errorf("%s/%s: %v, while the source has it: %v", dir, side, err, in == nil)
			}
		}
	}
	bad := filepath.Join(t.TempDir(), "chunks")
	if err := run(context.Background(), io.Discard, config{Model: src, Out: bad, Ranges: "0:1,1:8"}); err == nil || !strings.Contains(err.Error(), "PLE") {
		t.Errorf("run with the PLE layer in chunk 2: %v", err)
	}
	if _, err := os.Stat(bad); err == nil {
		t.Error("the output dir was created")
	}
}
