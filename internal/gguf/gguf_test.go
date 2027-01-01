package gguf

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// The random tiny qwen4exp of internal/ggml/testdata/tiny_qwen4exp.py and its split copy (see internal/ggml's tests).
const (
	dense       = "../../models/Qwen3.5-0.8B-Q4_K_M/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf"
	tiny        = "../../models/tiny-qwen4exp/tiny-qwen4exp.gguf"
	tinySplit   = "../../models/tiny-qwen4exp-split/tiny-qwen4exp-00003-of-00004.gguf"
	tinyInk     = "../../models/tiny-inkling2/tiny-inkling2.gguf"
	tinyInkLoop = "../../models/tiny-inkling2-loop/tiny-inkling2-loop.gguf"
)

// TestChunk writes three chunk files of the tiny model and reads them back: each holds the tensors Keep picks for its
// layers, byte for byte, carries its range, model id and vocabulary size, and has the whole model's config hash, as
// the model's split files do. A chunk file gives chunks of its own layers only, and no range may put the PLE layer
// outside the first chunk. ggml's tests load such files and check their logits.
func TestChunk(t *testing.T) {
	if _, err := os.Stat(tiny); err != nil {
		t.Skip("needs " + tiny)
	}
	f, err := Open(tiny)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if f.Arch != "qwen4exp" || f.NLayers != 8 || f.Hidden != 4*128 || f.PLE != 1 || f.Tied || f.Layer0 != 0 || f.Layer1 != 8 || f.Model != "" {
		t.Fatalf("read %+v", *f)
	}
	if f.Experts != 8 || f.ExpertsUsed != 2 || f.Context <= 0 {
		t.Errorf("read %d experts, %d per token, a context of %d: want 8, 2 and a positive one", f.Experts, f.ExpertsUsed, f.Context)
	}
	if d, err := Open(dense); err == nil { // a dense model has no routed experts: 0, not the -1 of a missing key
		if d.Arch != "qwen35" || d.Experts != 0 || d.ExpertsUsed != 0 || d.Context <= 0 {
			t.Errorf("%s read as %s with %d experts, %d per token, a context of %d", dense, d.Arch, d.Experts, d.ExpertsUsed, d.Context)
		}
		d.Close()
	}
	if err := f.CheckRange(1, 4); err == nil {
		t.Error("a chunk without layer 0 holding the PLE layer 1 was accepted")
	}
	dir := t.TempDir()
	for _, r := range [][2]int{{0, 2}, {2, 5}, {5, 8}} {
		im, err := f.Chunk(r[0], r[1], "tiny")
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(dir, fmt.Sprintf("chunk%d.gguf", r[0]))
		if err := im.WriteFile(path, nil); err != nil {
			t.Fatal(err)
		}
		c, err := Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		if c.Arch != f.Arch || c.Experts != f.Experts || c.ExpertsUsed != f.ExpertsUsed || c.Context != f.Context {
			t.Errorf("chunk %v read as %s with %d experts, %d per token, a context of %d: not its source's", r, c.Arch, c.Experts, c.ExpertsUsed, c.Context)
		}
		if c.Layer0 != r[0] || c.Layer1 != r[1] || c.Model != "tiny" || c.Vocab != f.Vocab || c.NLayers != 8 || c.Hidden != f.Hidden || c.ConfigHash() != f.ConfigHash() {
			t.Errorf("chunk %v read as layers [%d,%d) of %d, model %q, vocab %d (want %d), hidden %d (want %d), same hash %v", r, c.Layer0, c.Layer1,
				c.NLayers, c.Model, c.Vocab, f.Vocab, c.Hidden, f.Hidden, c.ConfigHash() == f.ConfigHash())
		}
		want := map[string][]byte{}
		for _, ti := range f.tensors {
			if Keep(ti.name, r[0], r[1], f.NLayers, f.Tied, f.PLE) {
				want[ti.name] = ti.data
			}
		}
		if len(c.tensors) != len(want) {
			t.Errorf("chunk %v holds %d tensors, want %d", r, len(c.tensors), len(want))
		}
		for _, ti := range c.tensors {
			if w, ok := want[ti.name]; !ok || len(ti.data) < len(w) || !bytes.Equal(ti.data[:len(w)], w) {
				t.Errorf("chunk %v: tensor %s is not the source's", r, ti.name)
			}
		}
		if _, err := c.Chunk(r[0], r[1], "tiny"); err != nil {
			t.Errorf("chunk %v of itself: %v", r, err)
		}
		if _, err := c.Chunk(0, 8, "tiny"); err == nil {
			t.Errorf("chunk %v gave all 8 layers", r)
		}
	}
	if s, err := Open(tinySplit); err == nil {
		if s.Path != filepath.Join(filepath.Dir(tinySplit), "tiny-qwen4exp-00001-of-00004.gguf") || s.ConfigHash() != f.ConfigHash() || len(s.tensors) != len(f.tensors) {
			t.Errorf("the split copy opens as %s with %d tensors, same hash %v", s.Path, len(s.tensors), s.ConfigHash() == f.ConfigHash())
		}
		s.Close()
	}
}

func TestInkling2Open(t *testing.T) {
	if _, err := os.Stat(tinyInk); err != nil {
		t.Skip("needs " + tinyInk)
	}
	f, err := Open(tinyInk)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if f.Arch != "inkling2" || f.NLayers != 6 || f.Hidden != 64*3 || f.Vocab != 280 || f.Experts != 8 || f.ExpertsUsed != 2 {
		t.Fatalf("read arch %s layers %d hidden %d vocab %d experts %d/%d", f.Arch, f.NLayers, f.Hidden, f.Vocab, f.Experts, f.ExpertsUsed)
	}
}

func TestInkling2LoopOpen(t *testing.T) {
	if _, err := os.Stat(tinyInkLoop); err != nil {
		t.Skip("needs " + tinyInkLoop)
	}
	f, err := Open(tinyInkLoop)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if f.Arch != "inkling2_loop" || f.NLayers != 6 || f.Hidden != 64*4 || f.Vocab != 280 || f.Experts != 8 || f.ExpertsUsed != 2 {
		t.Fatalf("read arch %s layers %d hidden %d vocab %d experts %d/%d", f.Arch, f.NLayers, f.Hidden, f.Vocab, f.Experts, f.ExpertsUsed)
	}
	if err := f.CheckRange(0, 3); err != nil {
		t.Fatal(err)
	}
	if err := f.CheckRange(3, 6); err != nil {
		t.Fatal(err)
	}
	if err := f.CheckRange(0, 4); err == nil {
		t.Error("a range that splits the inkling2_loop core was accepted")
	}
	if err := f.CheckRange(3, 5); err == nil {
		t.Error("a partial inkling2_loop core was accepted")
	}
	if err := f.CheckRange(0, 6); err != nil {
		t.Fatal(err)
	}
}

// TestTruncated checks that a cut-off file is an error, not a panic.
func TestTruncated(t *testing.T) {
	b, err := os.ReadFile(tiny)
	if err != nil {
		t.Skip("needs " + tiny)
	}
	dir := t.TempDir()
	for _, n := range []int{3, 4, 23, 24, 1000, 1 << 20, len(b) / 2} {
		path := filepath.Join(dir, fmt.Sprintf("cut%d.gguf", n))
		if err := os.WriteFile(path, b[:n], 0o644); err != nil {
			t.Fatal(err)
		}
		if f, err := Open(path); err == nil {
			f.Close()
			t.Errorf("the first %d bytes opened", n)
		}
	}
}

// A model's MTP head lies beside it as mtp-*.gguf: Find takes the model's file all the same, FindMTP the head's, of
// which there may be one, and the head reads as the model's layers with one block more that no chunk takes.
func TestFindMTP(t *testing.T) {
	head := filepath.Join(filepath.Dir(tiny), "mtp-tiny-qwen4exp.gguf")
	if _, err := os.Stat(head); err != nil {
		t.Skip("needs " + head)
	}
	if p, err := Find(filepath.Dir(tiny)); err != nil || p != tiny {
		t.Errorf("the model beside its head: %q, %v", p, err)
	}
	for _, from := range []string{tiny, filepath.Dir(tiny)} {
		if p, err := FindMTP(from); err != nil || p != head {
			t.Errorf("the head beside %s: %q, %v", from, p, err)
		}
	}
	f, err := Open(head)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if f.NLayers != 8 || f.MTP != 1 || f.PLE != -1 || Keep("blk.8.attn_q.weight", 0, 8, f.NLayers, f.Tied, f.PLE) {
		t.Errorf("the head reads as %d layers and %d MTP blocks with the PLE at %d, or a chunk takes its block", f.NLayers, f.MTP, f.PLE)
	}
	dir := t.TempDir()
	if p, err := FindMTP(dir); p != "" || err != nil {
		t.Errorf("a directory without a head: %q, %v", p, err)
	}
	for _, name := range []string{"mtp-a-Q4_0.gguf", "mtp-a-Q8_0.gguf"} {
		os.WriteFile(filepath.Join(dir, name), nil, 0o644)
	}
	if p, err := FindMTP(dir); err == nil {
		t.Errorf("two heads, and it took %q", p)
	}
}

func TestFindDSpark(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "model.gguf")
	head := filepath.Join(dir, "dspark-tiny.gguf")
	os.WriteFile(model, nil, 0o644)
	os.WriteFile(head, nil, 0o644)
	if p, err := Find(dir); err != nil || p != model {
		t.Errorf("the model beside its DSpark file: %q, %v", p, err)
	}
	if p, err := FindDSpark(model); err != nil || p != head {
		t.Errorf("the DSpark file beside the model: %q, %v", p, err)
	}
}

// TestKeepScales checks that a weight's scale tensors go into the chunk that takes the weight, and no other.
func TestKeepScales(t *testing.T) {
	for _, c := range []struct {
		name   string
		l0, l1 int
		want   bool
	}{
		{"blk.3.ffn_gate_exps.scale", 2, 5, true}, {"blk.3.ffn_gate_exps.input_scale", 2, 5, true}, {"blk.3.ffn_gate_exps.scale", 5, 8, false},
		{"output.scale", 5, 8, true}, {"output.input_scale", 0, 5, false}, {"token_embd.scale", 0, 2, true}, {"token_embd.scale", 2, 8, false},
		{"output_hc_down.scale", 5, 8, true}, {"per_layer_token_embd.scale", 0, 2, true}, {"per_layer_token_embd.scale", 2, 8, false},
		{"token_embd_norm.weight", 0, 2, true}, {"token_embd_norm.weight", 2, 8, false},
		{"output_res_query.weight", 5, 8, true}, {"output_res_query.weight", 0, 5, false},
	} {
		if got := Keep(c.name, c.l0, c.l1, 8, false, 1); got != c.want {
			t.Errorf("layers [%d,%d) keep %s: %v, want %v", c.l0, c.l1, c.name, got, c.want)
		}
	}
}
