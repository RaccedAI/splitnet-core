//go:build ggml

package ggml

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"splitmeshai/internal/gguf"
)

// The NVFP4 copies of the tiny qwen4exp that testdata/nvfp4.sh writes with requant.c: the model's matrices in NVFP4
// wherever a row holds whole blocks of 64 values (89 of them: the attention's, the delta net's and the PLE's
// projections, the hyper-connections' low-rank ones and the experts' gate and up; rows of 8 or 32 stay as they
// were), the token tables in IQ4_NL. That is how WhiskyAKM's NVFP4 GGUF of Qwen3.8-Flash-Next holds the
// model: no scale tensors, so every product takes a scale of 1 (no scales). The others carry scales as scale.go reads
// them: one an expert beside the routed experts with an input scale each, the form of the conversions that keep
// scales (expert); one a matrix (tensor); one a row (rows); and the experts' gate and up merged into one stack
// (gateup). merged is the model in llama.cpp's merged layouts, without scales. Two of them have their MTP head in NVFP4
// too, and three a twin: the same blocks written back in F32, times their scales, which are the weights a product on
// the NVFP4 file should see.
var nvfp4Models = []struct {
	name, of, path, twin string // of: the model it is a copy of; twin: "" where nvfp4.sh writes none
	mtpOf, mtp           string // the two models' MTP heads, "" for none
	weights, own, inputs int    // weights with a scale, of those with the file's own, of those with an input scale too
}{
	{"no scales", "tiny-qwen4exp/tiny-qwen4exp.gguf", "tiny-qwen4exp-nvfp4/tiny-qwen4exp-nvfp4.gguf", "tiny-qwen4exp-nvfp4-f32/tiny-qwen4exp-nvfp4-none-f32.gguf",
		"tiny-qwen4exp/mtp-tiny-qwen4exp.gguf", "tiny-qwen4exp-nvfp4/mtp-tiny-qwen4exp-nvfp4.gguf", 89, 0, 0},
	{"merged", "tiny-qwen4exp-merged/tiny-qwen4exp-merged.gguf", "tiny-qwen4exp-merged-nvfp4/tiny-qwen4exp-merged-nvfp4.gguf", "",
		"tiny-qwen4exp-merged/mtp-tiny-qwen4exp-merged.gguf", "tiny-qwen4exp-merged-nvfp4/mtp-tiny-qwen4exp-merged-nvfp4.gguf", 61, 0, 0},
	{"expert", "tiny-qwen4exp/tiny-qwen4exp.gguf", "tiny-qwen4exp-nvfp4-scales/tiny-qwen4exp-nvfp4-expert.gguf", "tiny-qwen4exp-nvfp4-f32/tiny-qwen4exp-nvfp4-expert-f32.gguf",
		"", "", 89, 16, 16},
	{"tensor", "tiny-qwen4exp/tiny-qwen4exp.gguf", "tiny-qwen4exp-nvfp4-scales/tiny-qwen4exp-nvfp4-tensor.gguf", "", "", "", 89, 89, 0},
	{"rows", "tiny-qwen4exp/tiny-qwen4exp.gguf", "tiny-qwen4exp-nvfp4-scales/tiny-qwen4exp-nvfp4-rows.gguf", "tiny-qwen4exp-nvfp4-f32/tiny-qwen4exp-nvfp4-rows-f32.gguf",
		"", "", 89, 89, 0},
	{"gateup", "tiny-qwen4exp/tiny-qwen4exp.gguf", "tiny-qwen4exp-nvfp4-scales/tiny-qwen4exp-nvfp4-gateup.gguf", "", "", "", 81, 8, 8},
}

// What NVFP4 may cost the tiny model, against the model it was made of: the next token's distribution moves by at
// most nvfp4Nats and no logit by more than nvfp4Logits. On Metal the six files' three prompts measured 0.068 to 0.107
// nats and 1.67 to 2.23 logits, which is 76 to 95% of the logits' own spread: NVFP4 gives each weight one of 15
// values of its block's scale (what comes back is 9 to 10% from what went in, on trained weights too), the model
// stacks 89 such matrices, and nothing in a random model takes that up. So the next token, a near-tie among 248,320,
// is the unquantized model's in 2% of the positions (31 of 1860), which says how flat a random model is and nothing of
// what NVFP4 does to a trained one: TestNVFP4Trained measures that.
//
// That distance is the rounding of the weights and nothing of the engine's. A twin has no NVFP4 tensor, runs the
// kernels every F32 file runs, and is as far from the unquantized model (1.67 to 2.14 logits). The NVFP4 file gives
// its twin's logits to nvfp4Twin for the prompts of up to 19 tokens, in one pass and in single steps (0.00002 to
// 0.00014 measured): the same weights through other kernels. Over the 279 tokens of the long prompt those last digits
// turn near-tie picks of experts and of blocks, as they do between any two ways of running this model, and the two
// are held to drift (0.0005 to 0.022 nats measured, 0.13 to 0.95 logits).
//
// On CUDA a product on NVFP4 weights rounds its input as well, which the twin's F32 products do not: to 8 bits, and
// on a Blackwell card ggml-cuda's batched kernels to 4 unless GGML_CUDA_MMQ_PREC=q8 says 8. So there a copy is held to
// its twin by nvfp4Nats, the bound of the weights' own rounding. An RTX PRO 6000 Blackwell on 2026-12-21 (ggml 1.2.0)
// gave 0.005 to 0.020 nats in single steps either way, 0.044 to 0.113 for the prompts with 4-bit inputs and 0.0001 to
// 0.057 with 8-bit ones, and 0.060 to 0.132 nats from the unquantized model; this bound has not run on a card since
// (with drift in its place the layout with a scale a row failed there, by 0.110 and 0.113 nats after 279 tokens).
const (
	nvfp4Nats   = 0.2
	nvfp4Logits = 4.0
	nvfp4Twin   = 0.001
	// A trained model (TestNVFP4Trained): Qwen3.5-0.8B's next token is its Q4_K_M file's in 76.1% of 310 positions
	// without scales and in 81.0% with a scale a matrix, and after each of the three prompts in both; its distribution
	// there moves by 0.018 to 0.100 nats without scales, 0.012 to 0.046 with. On the card of 2026-12-21: 71.6 and 76.1%
	// with 4-bit inputs to the batched products (67.1 and 75.2% with ggml-cuda's fusion on), 74.5 and 82.3% with 8-bit
	// ones. Qwen3.8-Flash-Next's own files there, against its Q4_K_M over 2,710 positions: the conversion without scales
	// 72.4% (75.3% with 8-bit inputs), and 1.54 nats after its 2,400-token prompt, over this bound; the one with a scale
	// an expert and Q8_0 elsewhere 82.8% (83.7%), within it.
	nvfp4TrainedNats = 0.3
	nvfp4TrainedTop1 = 0.65
)

func nvfp4Cases(t *testing.T) []refCase {
	b, err := os.ReadFile("testdata/llamacpp-tiny-qwen4exp.json")
	if err != nil {
		t.Fatal(err)
	}
	var rcs []refCase
	if err := json.Unmarshal(b, &rcs); err != nil {
		t.Fatal(err)
	}
	return rcs
}

// tops runs tokens through a new session of c in passes of up to pass and returns each position's likeliest next token.
func tops(t *testing.T, c *Chunk, tokens []int32, pass int) (out []int32) {
	s, err := c.NewSession()
	if err != nil {
		t.Fatal(err)
	}
	defer s.Release() // with the function, so that a model closed after it has given its memory back
	for i := 0; i < len(tokens); i += pass {
		part := tokens[i:min(i+pass, len(tokens))]
		res, err := c.Forward([]Step{{S: s, Tokens: part, T: len(part), Head: true, Rows: true, TopK: 1}})
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, res[0].TopIDs...)
	}
	return out
}

// agree counts the positions where two models pick the same next token.
func agree(a, b []int32) (n int) {
	for i := range a {
		if a[i] == b[i] {
			n++
		}
	}
	return n
}

// spread is the root mean square of got's distance from want, as a share of the spread of want's own logits.
func spread(want, got []float32) float64 {
	var mean, dev, diff float64
	for _, x := range want {
		mean += float64(x) / float64(len(want))
	}
	for i, x := range want {
		dev += (float64(x) - mean) * (float64(x) - mean)
		diff += float64(got[i]-x) * float64(got[i]-x)
	}
	return math.Sqrt(diff / dev)
}

// scaleCounts are the weights of c that have a scale, those among them whose scale is the file's own, and those with
// an input scale.
func scaleCounts(c *Chunk) (weights, own, inputs int) {
	for _, s := range c.scale {
		if s.a != nil && !slices.ContainsFunc(c.neutrals, func(o neutral) bool { return o.t == s.a }) {
			own++
		}
		if s.b != nil {
			inputs++
		}
	}
	return len(c.scale), own, inputs
}

// TestNVFP4 loads each NVFP4 copy of the tiny model and runs the reference prompts through it as llama.cpp's
// references run them: 12 tokens in one pass, 19 one at a time (decode steps), 279 in passes of 128. Each product
// takes the scale it should (the file's own, or 1): the logits are those of the file's F32 twin, and within the
// stated bound of the unquantized model's. Split in two chunks, from the model's file and from the chunk files gguf
// writes of it (which carry a weight's scales with it), and with a quarter of each layer's experts on the device (their
// scales paged in with them), the copy gives the same logits as whole. No op of a pass falls back to the CPU that the
// unquantized model runs on the device. A scale tensor of a shape ggml's product would abort on, or beside a tensor no
// product reads, fails the load.
func TestNVFP4(t *testing.T) {
	if err := initBackend(); err != nil {
		t.Fatal(err)
	}
	const dir = "../../models/"
	rcs := nvfp4Cases(t)
	positions, kept := 0, 0
	for _, m := range nvfp4Models {
		t.Run(m.name, func(t *testing.T) {
			for _, p := range []string{m.of, m.path} {
				if !exists(dir + p) {
					t.Skip("needs " + dir + p + ": testdata/nvfp4.sh")
				}
			}
			orig, q := load(t, dir+m.of, -1, -1), load(t, dir+m.path, -1, -1)
			if w, own, in := scaleCounts(q); w != m.weights || own != m.own || in != m.inputs {
				t.Errorf("%d weights take a scale, %d the file's own, %d with an input scale: want %d, %d and %d", w, own, in, m.weights, m.own, m.inputs)
			}
			if len(orig.scale) != 0 || len(orig.neutrals) != 0 {
				t.Errorf("the unquantized model has %d weights with a scale", len(orig.scale))
			}
			var twin *Chunk
			if m.twin != "" && exists(dir+m.twin) {
				twin = load(t, dir+m.twin, -1, -1)
			}
			whole := make([][]float32, len(rcs))
			same1, n1 := 0, 0
			for i, rc := range rcs {
				want, got := run(t, []*Chunk{orig}, rc.Tokens, rc.Pass), run(t, []*Chunk{q}, rc.Tokens, rc.Pass)
				whole[i] = got
				a, b := tops(t, orig, rc.Tokens, rc.Pass), tops(t, q, rc.Tokens, rc.Pass)
				same1, n1 = same1+agree(a, b), n1+len(a)
				nats, logits := moved(want, got), maxDiff(want, got)
				t.Logf("%s (%d tokens in passes of %d): from the unquantized model %.4f nats, %.3f logits (%.0f%% of their spread), the same next token in %d of %d positions",
					rc.Name, len(rc.Tokens), rc.Pass, nats, logits, 100*spread(want, got), agree(a, b), len(a))
				if nats > nvfp4Nats || logits > nvfp4Logits || math.IsNaN(nats) {
					t.Errorf("%s: %.4f nats and %.3f logits from the unquantized model, want <= %g and %g", rc.Name, nats, logits, nvfp4Nats, nvfp4Logits)
				}
				if twin == nil {
					continue
				}
				tw := run(t, []*Chunk{twin}, rc.Tokens, rc.Pass)
				d, l := moved(tw, got), maxDiff(tw, got)
				t.Logf("%s: from its F32 twin %.6f nats, %.5f logits (the twin from the unquantized model: %.3f logits), the same next token in %d of %d positions",
					rc.Name, d, l, maxDiff(want, tw), agree(tops(t, twin, rc.Tokens, rc.Pass), b), len(b))
				bound := drift
				if !exact() { // the device rounds the input of a product on NVFP4 weights
					bound = nvfp4Nats
				}
				if short := len(rc.Tokens) <= 19; d > bound || math.IsNaN(d) || short && exact() && l > nvfp4Twin {
					t.Errorf("%s: %.6f nats and %.5f logits from its F32 twin, want <= %g nats, and %g logits for a short prompt on Metal", rc.Name, d, l, bound, nvfp4Twin)
				}
			}
			t.Logf("top-1 agreement with the unquantized model over the three prompts: %d of %d positions (%.0f%%)", same1, n1, 100*float64(same1)/float64(n1))
			positions, kept = positions+n1, kept+same1
			if q.fellBack && !orig.fellBack { // the tiny models' attention is the CPU's on CUDA, whatever the weights' type
				t.Errorf("%s ran an op of a pass on the CPU, and none of the unquantized model's", Device())
			}

			n, E, K := q.NLayers(), q.hp.nExpert, q.hp.nExpertUsed
			slots := max(K, E/4)
			mem := q.fixed + int64(slots)*q.perSlot
			single := make([][]float32, len(rcs)) // in the passes a paged chunk runs
			for i, rc := range rcs {
				single[i] = run(t, []*Chunk{q}, rc.Tokens, min(rc.Pass, slots/K))
			}
			q.Close()
			f, err := gguf.Open(dir + m.path)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			for _, from := range []string{"the model's file", "chunk files"} {
				var parts []*Chunk
				w, own, in := 0, 0, 0
				for _, r := range [][2]int{{0, n / 2}, {n / 2, n}} {
					src, l0, l1 := dir+m.path, r[0], r[1]
					if from == "chunk files" {
						im, err := f.Chunk(l0, l1, "m")
						if err != nil {
							t.Fatal(err)
						}
						src, l0, l1 = filepath.Join(t.TempDir(), "model.gguf"), -1, -1
						if err := im.WriteFile(src, nil); err != nil {
							t.Fatal(err)
						}
					}
					c := load(t, src, l0, l1)
					cw, cown, cin := scaleCounts(c)
					parts, w, own, in = append(parts, c), w+cw, own+cown, in+cin
				}
				if w != m.weights || own != m.own || in != m.inputs {
					t.Errorf("two chunks from %s: %d weights take a scale, %d the file's own, %d with an input scale: want %d, %d and %d", from, w, own, in, m.weights, m.own, m.inputs)
				}
				for i, rc := range rcs {
					if got := run(t, parts, rc.Tokens, rc.Pass); !same(got, whole[i]) {
						t.Errorf("%s: in two chunks from %s %.3g logits from the whole model's", rc.Name, from, maxDiff(got, whole[i]))
					}
				}
				for _, c := range parts {
					c.Close()
				}
			}
			paged, err := Load(dir+m.path, Options{Layer0: -1, Layer1: -1, MaxPos: 4096, WeightsMem: mem})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(paged.Close)
			if paged.Slots() != slots {
				t.Fatalf("%d slots, want %d", paged.Slots(), slots)
			}
			for w, s := range paged.scale { // a stack's own scales hold a value, or a column, for each slot
				for _, st := range []tensor{s.a, s.b} {
					if stack := int(w.ne[2]) == slots; st != nil && stack && slices.Max(st.ne[:]) > 1 && int(st.ne[0]) != slots && int(st.ne[1]) != slots {
						t.Errorf("a scale of [%d, %d] beside a stack of %d slots", int64(st.ne[0]), int64(st.ne[1]), slots)
					}
				}
			}
			for i, rc := range rcs {
				if got := run(t, []*Chunk{paged}, rc.Tokens, rc.Pass); !same(got, single[i]) {
					t.Errorf("%s: with %d of %d experts a layer on the device %.3g logits from all of them there", rc.Name, slots, E, maxDiff(got, single[i]))
				}
			}
			if st := paged.Stats; st.Loads == 0 {
				t.Error("no expert was loaded")
			} else {
				t.Logf("%d of %d experts a layer on the device: %d experts loaded, %.1f kB", slots, E, st.Loads, float64(st.LoadBytes)/1e3)
			}
		})
	}
	if positions > 0 {
		t.Logf("top-1 agreement of the NVFP4 copies with the models they were made of: %d of %d positions (%.0f%%)", kept, positions, 100*float64(kept)/float64(positions))
	}
	for _, bad := range []struct{ file, names string }{
		{"tiny-qwen4exp-nvfp4-scales/tiny-qwen4exp-nvfp4-bad-shape.gguf", "scale tensor blk.0.ffn_gate_exps."}, // 9 values beside a stack of 8 experts
		{"tiny-qwen4exp-nvfp4-scales/tiny-qwen4exp-nvfp4-bad-table.gguf", "scale tensor token_embd.scale"},     // beside the table whose rows are gathered
	} {
		if !exists(dir + bad.file) {
			continue
		}
		c, err := Load(dir+bad.file, Options{Layer0: -1, Layer1: -1, MaxPos: 4096})
		if err == nil {
			c.Close()
			t.Errorf("%s loaded", bad.file)
		} else if !strings.Contains(err.Error(), bad.names) {
			t.Errorf("%s: %v, which does not name %s", bad.file, err, bad.names)
		}
	}
}

// TestNVFP4MTP drafts with an MTP head in NVFP4, beside its model in NVFP4 and beside the unquantized one (a head of
// that type next to a model without it has scales of 1 of its own): after the short prompt, the head's logits for the
// token after next are within TestNVFP4's bound of those of the unquantized model and head.
func TestNVFP4MTP(t *testing.T) {
	if err := initBackend(); err != nil {
		t.Fatal(err)
	}
	const dir = "../../models/"
	for _, m := range nvfp4Models {
		if m.mtp == "" {
			continue
		}
		t.Run(m.name, func(t *testing.T) {
			for _, p := range []string{m.of, m.path, m.mtpOf, m.mtp} {
				if !exists(dir + p) {
					t.Skip("needs " + dir + p + ": testdata/nvfp4.sh")
				}
			}
			rc := nvfp4Cases(t)[0]
			draft := func(model, mtp string) ([]float32, *Chunk) { // the first draft's logits, by token id
				c := loadW(t, dir+model, -1, -1, 4, dir+mtp)
				s, n := session(t, c), len(rc.Tokens)-1
				if _, err := c.Forward([]Step{{S: s, Tokens: rc.Tokens[:n], T: n, Head: true}}); err != nil {
					t.Fatal(err)
				}
				ids, logits, err := draftOne(c, s, rc.Tokens[n], 1, c.Vocab())
				if err != nil || len(ids) != 1 || len(ids[0]) != c.Vocab() {
					t.Fatalf("a draft with %s: %v", mtp, err)
				}
				out := make([]float32, c.Vocab())
				for i, id := range ids[0] {
					out[id] = logits[0][i]
				}
				return out, c
			}
			want, orig := draft(m.of, m.mtpOf)
			for _, v := range []struct {
				what, model string
				weights     int // the model's own weights with a scale
			}{{"beside its model in NVFP4", m.path, m.weights}, {"beside the unquantized model", m.of, 0}} {
				got, c := draft(v.model, m.mtp)
				nats, logits, head := moved(want, got), maxDiff(want, got), len(c.scale)-v.weights
				t.Logf("the head in NVFP4 %s: %d of its weights take a scale; its first draft is %.4f nats, %.3f logits from the unquantized head's, token %d for %d",
					v.what, head, nats, logits, argmax(got), argmax(want))
				if cpu := c.fellBack && !orig.fellBack; nats > nvfp4Nats || logits > nvfp4Logits || math.IsNaN(nats) || head <= 0 || cpu {
					t.Errorf("%s: %.4f nats and %.3f logits from the unquantized head's, want <= %g and %g; %d of its weights take a scale; an op ran on the CPU that the unquantized pair runs on the device: %v",
						v.what, nats, logits, nvfp4Nats, nvfp4Logits, head, cpu)
				}
				c.Close()
			}
			if len(orig.scale) != 0 {
				t.Errorf("the unquantized model and head have %d weights with a scale", len(orig.scale))
			}
		})
	}
}

// TestNVFP4Trained is the quality figure on a trained model, where a next token means something: Qwen3.5-0.8B with its
// matrices requantized to NVFP4 from the values its Q4_K_M file holds, and its token table as it was (nvfp4.sh), against
// that model, over every position of the three reference prompts. Without scale tensors, as a plain conversion
// writes the type, and with a scale a matrix.
//
// SPLITMESH_NVFP4_OF and SPLITMESH_NVFP4_COPY name another pair instead, a model and an NVFP4 file of it, such as
// Qwen3.8-Flash-Next's Q4_K_M and NVFP4 GGUFs on a card that holds one at a time; SPLITMESH_NVFP4_REFS then names the
// prompts (testdata/llamacpp-qwen4-35b-a3b.json has 2,710 positions, one prompt of them past where the attention
// turns sparse).
func TestNVFP4Trained(t *testing.T) {
	if err := initBackend(); err != nil {
		t.Fatal(err)
	}
	const dir = "../../models/Qwen3.5-0.8B-nvfp4/"
	of, refs := "../../models/Qwen3.5-0.8B-Q4_K_M/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf", "testdata/llamacpp.json"
	copies := []struct{ name, file string }{{"no scales", dir + "Qwen3.5-0.8B-nvfp4.gguf"}, {"a scale a matrix", dir + "Qwen3.5-0.8B-nvfp4-tensor.gguf"}}
	if m, c := os.Getenv("SPLITMESH_NVFP4_OF"), os.Getenv("SPLITMESH_NVFP4_COPY"); m != "" && c != "" {
		of, copies = m, []struct{ name, file string }{{"the named copy", c}}
		if r := os.Getenv("SPLITMESH_NVFP4_REFS"); r != "" {
			refs = r
		}
	}
	b, err := os.ReadFile(refs)
	if !exists(of) || !exists(copies[0].file) || err != nil {
		t.Skip("needs " + of + ", its NVFP4 copies in " + dir + " (testdata/nvfp4.sh) and " + refs)
	}
	var rcs []refCase
	if err := json.Unmarshal(b, &rcs); err != nil {
		t.Fatal(err)
	}
	orig := load(t, of, -1, -1)
	want, picks := make([][]float32, len(rcs)), make([][]int32, len(rcs))
	for i, rc := range rcs {
		want[i], picks[i] = run(t, []*Chunk{orig}, rc.Tokens, rc.Pass), tops(t, orig, rc.Tokens, rc.Pass)
	}
	cpu := orig.fellBack
	orig.Close()
	for _, v := range copies {
		t.Run(v.name, func(t *testing.T) {
			if !exists(v.file) {
				t.Skip("needs " + v.file)
			}
			q := load(t, v.file, -1, -1)
			same1, n1, ends := 0, 0, 0
			for i, rc := range rcs {
				got, a := run(t, []*Chunk{q}, rc.Tokens, rc.Pass), tops(t, q, rc.Tokens, rc.Pass)
				same1, n1 = same1+agree(picks[i], a), n1+len(a)
				if argmax(got) == argmax(want[i]) {
					ends++
				}
				nats := moved(want[i], got)
				t.Logf("%s (%d tokens in passes of %d): %.4f nats and %.3f logits (%.0f%% of their spread) from the model's, the same next token in %d of %d positions",
					rc.Name, len(rc.Tokens), rc.Pass, nats, maxDiff(want[i], got), 100*spread(want[i], got), agree(picks[i], a), len(a))
				if nats > nvfp4TrainedNats || math.IsNaN(nats) {
					t.Errorf("%s: %.4f nats from the model's next-token distribution, want <= %g", rc.Name, nats, nvfp4TrainedNats)
				}
			}
			share := float64(same1) / float64(n1)
			t.Logf("top-1 agreement with %s on %s: %d of %d positions (%.1f%%); the token after each prompt in %d of %d", of, Device(), same1, n1, 100*share, ends, len(rcs))
			if share < nvfp4TrainedTop1 || q.fellBack && !cpu {
				t.Errorf("top-1 agreement %.1f%%, want >= %.0f%%; an op ran on the CPU that the model itself runs on the device: %v", 100*share, 100*nvfp4TrainedTop1, q.fellBack && !cpu)
			}
		})
	}
}
