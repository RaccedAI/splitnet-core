//go:build ggml

package ggml

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"splitmeshai/internal/gguf"
	"splitmeshai/internal/tok"
)

// Each model's testdata file holds llama.cpp's 32 largest last-position logits for three prompts, as testdata/refs.py
// saves them: GGML_METAL_FUSION_DISABLE=1 llama-debug -m <model> -f <prompt> --no-escape --save-logits -fa on -ctk f16
// -ctv f16 -ngl 99 -b 512 -ub <pass> (Homebrew llama.cpp 1.1.1 on ggml 1.2.0), which is flash attention on a float16
// cache, as the engine attends: 12 tokens in one pass (short), 19 one at a time (decode), 279 in passes of 128 (long),
// and for Qwen4-35B-A3B 2400 in passes of 128 (sparse: its attention turns sparse at 2052 positions). Each case runs
// here in passes of the same size: ggml-metal's batched matmuls round the weights to half and its single-token ones do
// not, so logits depend on the pass size by up to 0.2. The references before these were llama.cpp's with -fa off -ctk
// f32 -ctv f32 (refs.py --old), for the attention the engine had then, separate matmuls on a float32 cache: the next
// token is the same in all twelve cases, and the logits moved by up to 0.003 on the 0.8B, 0.013 on the tiny models
// and 0.17 on the 35B-A3B (its long prompt, where a routing choice is a near-tie). With a float16 cache llama.cpp
// keeps the sparse attention's indexer keys in float16 too, as the engine does: no case here has a pick that turns on
// it, TestIndexerKeys's cases do.
//
// The tests run, and the references were made, with Metal's op fusion off (TestMain): which ops ggml-metal fuses
// depends on the graph's shape, which differs between llama.cpp's graph and this one, and between a whole model and
// its chunks. That moves logits by up to 0.007 on the 0.8B, and on the 35B-A3B it flips a routing choice in the long
// prompt, moving them by 0.16. Without fusion the chunks equal the whole model bit for bit, and llama.cpp matches to
// 1e-5. On CUDA, a file ending in -cuda.json holds the same cases made on that kind of GPU, with ggml v1.2.0 and
// llama.cpp v1.1.1 (which carries that ggml) built on it (refs.py --cuda), also with the fusion of ops off
// (GGML_CUDA_DISABLE_FUSION): CUDA's matmuls quantize the activations to 8 bits and its lightning indexer multiplies in
// float where Metal's rounds the queries to half, which moves logits from Metal's by up to 0.15 on the 0.8B, 0.19 on
// the tiny model (its long prompt gets another next token; 0.011 on the merged one), 0.42 on the 35B-A3B and 1.2 on
// Qwen4-35B-A3B, while llama.cpp on the same GPU matches as closely as on Metal (5e-6 in every case). The files here
// are an RTX PRO 6000 Blackwell's, made on 2026-12-14. The ones before them were that card's with ggml v0.29.0 and
// llama.cpp v0.9.0, whose PLE conv was another graph: the new ones are up to 0.17 from those on the 0.8B, 0.56 on the
// 35B-A3B and 0.19 on the tiny model (its long prompt, with another next token), so references are a ggml and llama.cpp
// version's as much as a GPU's. With the fusion on, the engine and llama.cpp parted on v0.29.0 in one case of twelve,
// the merged tiny model's long prompt, by 0.21 and to another next token; that was not run again on v1.2.0. Other GPUs,
// with other kernels, need references of their own; on a backend without its own, TestLlamaCpp only bounds the drift
// (0.2). CPU references are llama.cpp 1.1.1 on linux/amd64, linked to the same ggml 1.2.0 the engine uses, built with
// GGML_NATIVE=OFF, 4 threads, and without the weight repack llama.cpp does by default and the engine does not
// (refs.py --cpu). A linux/amd64 container on 2026-12-26 matched them to 5e-6 on the 0.8B and the tiny models.
// The tiny models' files are also their host's: ggml-cuda has no flash attention for heads of 32 values and
// leaves theirs to the CPU, and on v0.29.0 two hosts of that card gave logits 0.0003 to 0.0005 apart for them (the
// engine's with each), the 0.8B's the same to the last digit.
//
// The files are bartowski's Qwen_Qwen3.5-0.8B-GGUF (Q4_K_M) and Qwen_Qwen3.5-35B-A3B-GGUF (Q2_K, small enough to run
// next to llama.cpp on a 32 GB Mac), and the random tiny qwen4exp that testdata/tiny_qwen4exp.py writes (Qwen3.8-Flash-
// Next's architecture at hidden size 128, its attention sparse from position 11 on, so in all three prompts), also as
// the split files llama-gguf-split --split --split-max-tensors 60 makes of it, and with the same weights in llama.cpp's
// merged layouts. The merged file has references of its own: its F32 hyper-connection weights (BF16 in the other)
// round differently enough to flip a near-tie in the long prompt, in llama.cpp as here. Qwen4 is ggml-org's
// Qwen4-35B-A3B-GGUF (Q2_K: three files, the first without tensors, the n-gram table in IQ4_NL), in the merged layout.
// A missing file skips its model, the 35B runs only with SPLITMESH_TEST_35B=1, and Qwen4 only with
// SPLITMESH_TEST_QWEN4=1.
var models = []struct{ name, path, refs, env string }{
	{"0.8B", "../../models/Qwen3.5-0.8B-Q4_K_M/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf", "testdata/llamacpp.json", ""},
	{"35B-A3B", "../../models/Qwen3.5-35B-A3B-Q2_K/Qwen_Qwen3.5-35B-A3B-Q2_K.gguf", "testdata/llamacpp-35b-a3b.json", "SPLITMESH_TEST_35B"},
	{"tiny-qwen4exp", "../../models/tiny-qwen4exp/tiny-qwen4exp.gguf", "testdata/llamacpp-tiny-qwen4exp.json", ""},
	{"tiny-qwen4exp-split", "../../models/tiny-qwen4exp-split/tiny-qwen4exp-00002-of-00004.gguf", "testdata/llamacpp-tiny-qwen4exp.json", ""},
	{"tiny-qwen4exp-merged", "../../models/tiny-qwen4exp-merged/tiny-qwen4exp-merged.gguf", "testdata/llamacpp-tiny-qwen4exp-merged.json", ""},
	{"tiny-inkling2", "../../models/tiny-inkling2/tiny-inkling2.gguf", "testdata/llamacpp-tiny-inkling2.json", ""},
	{"tiny-inkling2-split", "../../models/tiny-inkling2-split/tiny-inkling2-00002-of-00002.gguf", "testdata/llamacpp-tiny-inkling2.json", ""},
	{"tiny-inkling2-loop", "../../models/tiny-inkling2-loop/tiny-inkling2-loop.gguf", "testdata/llamacpp-tiny-inkling2-loop.json", ""},
	{"Qwen4", "../../models/Qwen4-35B-A3B-Q2_K/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf", "testdata/llamacpp-qwen4-35b-a3b.json", "SPLITMESH_TEST_QWEN4"},
}

// The references were made without ggml-metal's and ggml-cuda's fusion of ops, so the tests turn it off;
// SPLITMESH_TEST_FUSION leaves it on, for timing what a consumer runs.
func TestMain(m *testing.M) {
	for _, k := range []string{"GGML_METAL_FUSION_DISABLE", "GGML_CUDA_DISABLE_FUSION"} {
		if os.Getenv(k) == "" && os.Getenv("SPLITMESH_TEST_FUSION") == "" {
			os.Setenv(k, "1") // read when the backend starts, in the first Load
		}
	}
	os.Exit(m.Run())
}

type refCase struct {
	Name   string       `json:"name"`
	Tokens []int32      `json:"tokens"`
	Pass   int          `json:"pass"`
	Top    [][2]float64 `json:"top"`
}

// backendRefs picks this device's llama.cpp references. Metal uses the committed files. CUDA and the CPU use
// *-cuda.json and *-cpu.json when those files exist. The tolerance is 0.01 when the references are this backend's,
// else 0.2: CPU logits of the 0.8B sit 0.21 to 0.33 from the Metal references, with the same next token.
func backendRefs(refs string) (string, float64) {
	base := strings.TrimSuffix(refs, ".json")
	switch {
	case strings.HasPrefix(Device(), "CUDA"):
		if cuda := base + "-cuda.json"; exists(cuda) {
			return cuda, 0.01
		}
	case strings.HasPrefix(Device(), "MTL"):
		return refs, 0.01
	case strings.HasPrefix(Device(), "CPU"):
		if cpu := base + "-cpu.json"; exists(cpu) {
			return cpu, 0.01
		}
	}
	return refs, 0.2
}

// needDeviceRefs fails CI when the CPU has no references of its own. Without them TestLlamaCpp only bounds the
// drift from the Metal files, and TestIndexerKeys and TestMTP skip.
func needDeviceRefs(t *testing.T, tol float64) {
	t.Helper()
	if tol != 0.01 && strings.HasPrefix(Device(), "CPU") && os.Getenv("SPLITMESH_REQUIRE_MODELS") != "" {
		t.Fatal("needs this CPU's llama.cpp references: refs.py --cpu")
	}
}

// needModel skips a missing fixture, or fails when CI requires the fixtures it prepared.
func needModel(t *testing.T, path string) {
	t.Helper()
	if _, err := os.Stat(path); err != nil {
		if os.Getenv("SPLITMESH_REQUIRE_MODELS") != "" {
			t.Fatal("needs " + path)
		}
		t.Skip("needs " + path)
	}
}

// forModels runs f as a subtest per model that is present (and enabled), with its llama.cpp references and how
// closely they should match.
func forModels(t *testing.T, f func(t *testing.T, path string, refs []refCase, tol float64)) {
	if err := initBackend(); err != nil {
		t.Fatal(err)
	}
	for _, m := range models {
		t.Run(m.name, func(t *testing.T) {
			if m.env != "" && os.Getenv(m.env) == "" {
				t.Skip("set " + m.env + "=1 to run it")
			}
			needModel(t, m.path)
			refs, tol := backendRefs(m.refs)
			needDeviceRefs(t, tol)
			b, err := os.ReadFile(refs)
			if err != nil {
				t.Fatal(err)
			}
			var rcs []refCase
			if err := json.Unmarshal(b, &rcs); err != nil {
				t.Fatal(err)
			}
			f(t, m.path, rcs, tol)
		})
	}
}

func load(t *testing.T, path string, l0, l1 int) *Chunk {
	c, err := Load(path, Options{Layer0: l0, Layer1: l1, MaxPos: 4096})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(c.Close)
	return c
}

// splitCuts is parts contiguous ranges of n layers. Equal cuts, unless loop is set: then [loopStart, loopEnd) stays
// on one chunk, and a model with no coda splits the prelude so three ranges still tile it.
func splitCuts(n, loopStart, loopEnd int, loop bool, parts int) [][2]int {
	if !loop {
		cuts := make([][2]int, parts)
		for i := 0; i < parts; i++ {
			cuts[i] = [2]int{i * n / parts, (i + 1) * n / parts}
		}
		return cuts
	}
	switch parts {
	case 2:
		return [][2]int{{0, loopStart}, {loopStart, n}}
	case 3:
		if loopEnd < n {
			return [][2]int{{0, loopStart}, {loopStart, loopEnd}, {loopEnd, n}}
		}
		return [][2]int{{0, max(1, loopStart/2)}, {max(1, loopStart/2), loopStart}, {loopStart, n}}
	}
	return [][2]int{{0, n}}
}

// between, when a test sets it, stands for the wire between two chunks in run: it gets the hidden states one chunk
// hands the next, as rows of width floats, and returns what the next chunk is fed.
var between func(x []float32, width int) []float32

// run feeds tokens through the chunks in order, as the bridge does, in passes of up to pass tokens, and returns the
// last position's logits.
func run(t *testing.T, chunks []*Chunk, tokens []int32, pass int) []float32 {
	ss := make([]*Session, len(chunks))
	for i, c := range chunks {
		s, err := c.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer s.Release()
		ss[i] = s
	}
	var out []float32
	feed := func(tb []int32) {
		var x []float32
		for i, c := range chunks {
			ids := tb
			if i > 0 {
				ids = nil
			}
			head := i == len(chunks)-1
			res, err := c.Forward([]Step{{S: ss[i], Tokens: ids, X: x, T: len(tb), Head: head}})
			if err != nil {
				t.Fatal(err)
			}
			if x = res[0].Hidden; head {
				x = res[0].Logits
			} else if between != nil {
				x = between(x, c.Hidden())
			}
		}
		out = x
	}
	for i := 0; i < len(tokens); i += pass {
		feed(tokens[i:min(i+pass, len(tokens))])
	}
	return out
}

// session is a new session of c, released when the test ends.
func session(t *testing.T, c *Chunk) *Session {
	s, err := c.NewSession()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.Release)
	return s
}

// mark takes a mark of s at its position.
func mark(t *testing.T, s *Session) *Mark {
	m, err := s.Mark()
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

// TestLlamaCpp checks the whole model in one chunk against llama.cpp's logits for the same file.
func TestLlamaCpp(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, tol float64) {
		against(t, load(t, path, -1, -1), refs, tol)
	})
}

// against runs llama.cpp's cases through c, a whole model, and holds the logits to its.
func against(t *testing.T, c *Chunk, refs []refCase, tol float64) {
	for _, rc := range refs {
		logits := run(t, []*Chunk{c}, rc.Tokens, rc.Pass)
		worst := 0.0
		for _, p := range rc.Top {
			worst = max(worst, math.Abs(float64(logits[int(p[0])])-p[1]))
		}
		t.Logf("%s: %d tokens, argmax %d (llama.cpp %d), largest logit difference over its top 32: %.2g", rc.Name, len(rc.Tokens), argmax(logits), int(rc.Top[0][0]), worst)
		if argmax(logits) != int(rc.Top[0][0]) || worst > tol {
			t.Errorf("%s: argmax %d, want %d; logit difference %.3g, want <= %g on %s", rc.Name, argmax(logits), int(rc.Top[0][0]), worst, tol, Device())
		}
	}
}

// TestIndexerKeys checks the sparse attention where a token's pick turns on how the indexer's keys are stored, which
// it does in none of TestLlamaCpp's cases: the tiny model with a budget of 256 positions instead of 8 (refs.py loads
// it so in llama.cpp, with --override-kv), so that a token picks 64 blocks of up to 1000, many of them with close
// scores, as Qwen3.8-Flash-Next's tokens pick 512. llama.cpp's float16 cache rounds every raw and every pooled key as it
// stores it, and so does the engine (idxType): 4000 tokens in passes of 250 and 1500 one at a time match llama.cpp to
// 1e-5, where keys kept in float32 gave logits 0.010 and 0.035 from its. It runs where there are references of the
// backend's own kind. On CUDA none is kept here, and refs.py --cuda makes them on the box: the tiny model's attention
// runs on the CPU there, whose sums depend on the CPU and, in a pass of one row, on the thread count, and in these
// cases a last digit moves a pick. Made on the box by llama-debug with the engine's four threads, as refs.py runs it,
// they gave 5e-6 in both cases on an RTX PRO 6000 Blackwell (0.011 in the first with float32 keys); with
// llama-debug's own thread count the second case was 0.0016 off.
func TestIndexerKeys(t *testing.T) {
	if err := initBackend(); err != nil {
		t.Fatal(err)
	}
	path, refs := "../../models/tiny-qwen4exp/tiny-qwen4exp.gguf", "testdata/llamacpp-tiny-qwen4exp-wide.json"
	refs, tol := backendRefs(refs)
	needDeviceRefs(t, tol)
	if tol != 0.01 {
		t.Skip("no llama.cpp references made on " + Device())
	}
	needModel(t, path)
	b, err := os.ReadFile(refs)
	if err != nil {
		t.Fatal(err)
	}
	var rcs []refCase
	if err := json.Unmarshal(b, &rcs); err != nil {
		t.Fatal(err)
	}
	c := load(t, path, -1, -1)
	c.hp.idxTop = 256 / c.hp.kpool // before its first session: nothing of the chunk depends on the budget until then
	against(t, c, rcs, 1e-3)
}

// TestSplit checks that three chunks give the logits of the whole model, bit for bit (with fusion off: see above), when
// they load from the model's files and when they load from the chunk files gguf writes (as split does, and a consumer
// serves to pull clients), each on the range it holds. The whole model is freed before the chunks load, and each set of
// chunks before the next, so a model needs room on the device once. The chunk files of models over 2 GB are not
// written, to keep the test quick.
func TestSplit(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		whole := load(t, path, -1, -1)
		n := whole.NLayers()
		cuts := splitCuts(n, whole.hp.loopStart, whole.hp.loopEnd, whole.hp.loopCount > 0, 3)
		want := make([][]float32, len(refs))
		for i, rc := range refs {
			want[i] = run(t, []*Chunk{whole}, rc.Tokens, rc.Pass)
		}
		whole.Close()
		check := func(from string, parts []*Chunk) {
			for i, rc := range refs {
				got := run(t, parts, rc.Tokens, rc.Pass)
				worst := 0.0
				for j := range got {
					worst = max(worst, math.Abs(float64(got[j]-want[i][j])))
				}
				if worst != 0 {
					t.Errorf("%s: whole and split in three (%s) differ by up to %.3g (argmax %d and %d)", rc.Name, from, worst, argmax(want[i]), argmax(got))
				}
			}
			for _, c := range parts {
				c.Close()
			}
		}
		var parts []*Chunk
		for _, r := range cuts {
			parts = append(parts, load(t, path, r[0], r[1]))
		}
		check("the model's files", parts)

		f, err := gguf.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if st, err := os.Stat(f.Path); err != nil || st.Size() > 2e9 {
			return
		}
		parts = nil
		for _, r := range cuts {
			im, err := f.Chunk(r[0], r[1], "m")
			if err != nil {
				t.Fatal(err)
			}
			p := filepath.Join(t.TempDir(), "model.gguf")
			if err := im.WriteFile(p, nil); err != nil {
				t.Fatal(err)
			}
			c := load(t, p, -1, -1)
			if c.Layer0 != r[0] || c.Layer1 != r[1] {
				t.Fatalf("the chunk file of layers %v loads layers [%d,%d)", r, c.Layer0, c.Layer1)
			}
			parts = append(parts, c)
		}
		check("chunk files", parts)
	})
}

// TestPaged checks that chunks with a quarter of each layer's routed experts on the device (at least what one token
// picks) give the logits of the whole model with all of them there, bit for bit, as one chunk and as two, and that
// they did load experts on the way. A paged chunk runs a pass in parts of the tokens its slots allow, so the whole
// model runs in passes of that length.
func TestPaged(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		whole := load(t, path, -1, -1)
		E, K, n := whole.hp.nExpert, whole.hp.nExpertUsed, whole.NLayers()
		if E == 0 {
			t.Skip("no routed experts")
		}
		slots := max(K, E/4)
		want := make([][]float32, len(refs))
		for i, rc := range refs {
			want[i] = run(t, []*Chunk{whole}, rc.Tokens, min(rc.Pass, slots/K))
		}
		two := splitCuts(n, whole.hp.loopStart, whole.hp.loopEnd, whole.hp.loopCount > 0, 2)
		whole.Close()
		cuts := [][][2]int{{{0, n}}, two}
		for _, cuts := range cuts {
			var parts []*Chunk
			for _, r := range cuts {
				all := load(t, path, r[0], r[1]) // for the size of its experts
				mem := all.fixed + int64(slots)*all.perSlot
				all.Close()
				c, err := Load(path, Options{Layer0: r[0], Layer1: r[1], MaxPos: 4096, WeightsMem: mem})
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(c.Close)
				if c.Slots() != slots || c.MaxRows() != slots/K {
					t.Fatalf("layers %v: %d slots and passes of %d tokens, want %d and %d", r, c.Slots(), c.MaxRows(), slots, slots/K)
				}
				parts = append(parts, c)
			}
			for i, rc := range refs {
				got := run(t, parts, rc.Tokens, rc.Pass)
				worst := 0.0
				for j := range got {
					worst = max(worst, math.Abs(float64(got[j]-want[i][j])))
				}
				if worst != 0 {
					t.Errorf("%s: paged in %d chunks and whole differ by up to %.3g (argmax %d and %d)", rc.Name, len(parts), worst, argmax(got), argmax(want[i]))
				}
			}
			for _, c := range parts {
				st := c.Stats
				t.Logf("layers [%d,%d): %d of %d experts per layer on the device, %d passes, %d picks, %d experts loaded (%.1f MB) in %v, stops %v",
					c.Layer0, c.Layer1, c.Slots(), E, st.Passes, st.Picks, st.Loads, float64(st.LoadBytes)/1e6, st.Load, st.Stop)
				if st.Loads == 0 {
					t.Errorf("layers [%d,%d): no expert was loaded", c.Layer0, c.Layer1)
				}
				c.Close()
			}
		}
	})
}

// TestExpertBias checks the lean to the experts on the device (SetExpertBias) on a chunk paged as in TestPaged, which
// runs the prompts three times: with a bias of 1 it loads fewer experts than with none, and with 100 it loads none.
func TestExpertBias(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		all := load(t, path, -1, -1)
		E, K := all.hp.nExpert, all.hp.nExpertUsed
		if E == 0 {
			t.Skip("no routed experts")
		}
		mem := all.fixed + int64(max(K, E/4))*all.perSlot
		all.Close()
		c, err := Load(path, Options{Layer0: -1, Layer1: -1, MaxPos: 4096, WeightsMem: mem})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(c.Close)
		loads := func(bias float32) int64 {
			c.SetExpertBias(bias)
			if c.hostRouted() != (bias != 0) {
				t.Fatalf("bias %g: routed on the host: %v", bias, c.hostRouted())
			}
			before := c.Stats.Loads
			for _, rc := range refs {
				for _, x := range run(t, []*Chunk{c}, rc.Tokens, rc.Pass) {
					if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
						t.Fatalf("bias %g, %s: a logit is %g", bias, rc.Name, x)
					}
				}
			}
			return c.Stats.Loads - before
		}
		loads(0) // fills the slots with experts the prompts pick
		plain, leaning, never := loads(0), loads(1), loads(100)
		t.Logf("%d of %d experts per layer on the device: %d experts loaded without a bias, %d with 1, %d with 100", c.Slots(), E, plain, leaning, never)
		if leaning >= plain || never != 0 {
			t.Errorf("%d experts loaded without a bias, %d with 1 (want fewer), %d with 100 (want none)", plain, leaning, never)
		}
	})
}

// TestExpertBiasCost measures SetExpertBias on real text through this engine, as splitnet-moe-research's nudge.cpp
// does through llama.cpp. It runs only with SPLITMESH_BIAS_MODEL, a GGUF file with its tokenizer.json next to it, and
// SPLITMESH_BIAS_TEXTS, a file of "label<TAB>prefix<TAB>text" lines (\n, \t and \\ escaped). For a quarter, a half and
// three quarters of each layer's experts on the device, and a bias of 0, 0.5 and 1, a fresh chunk prefills each prefix
// (the text's first token when it is empty) and steps through the text's first 256 tokens one by one, as a session
// decodes. A model too large for the device whole takes SPLITMESH_BIAS_MEM instead of those three shares: the device
// memory its weights may take, in bytes, one number per run, with commas between them (a consumer started with
// -gpu-weights 1 says what the layers and an expert take). SPLITMESH_BIAS names other biases than 0, 0.5 and 1, with
// commas between them. A line per text goes to stdout:
// "bias", the experts on the device, the bias, the label, the tokens scored, their summed negative log likelihood, the
// experts loaded while they were stepped through, and per stepped token the milliseconds it took, of those the ones
// spent loading experts, and the ones spent in the stops after the routers, loading included.
func TestExpertBiasCost(t *testing.T) {
	path, texts := os.Getenv("SPLITMESH_BIAS_MODEL"), os.Getenv("SPLITMESH_BIAS_TEXTS")
	if path == "" || texts == "" {
		t.Skip("set SPLITMESH_BIAS_MODEL and SPLITMESH_BIAS_TEXTS to run it")
	}
	tk, err := tok.Load(filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(texts)
	if err != nil {
		t.Fatal(err)
	}
	type text struct {
		label        string
		prefix, body []int32
	}
	var ts []text
	unescape := strings.NewReplacer(`\n`, "\n", `\t`, "\t", `\\`, `\`)
	for _, ln := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		f := strings.SplitN(ln, "\t", 3)
		if len(f) != 3 {
			t.Fatalf("bad text line: %.60s", ln)
		}
		prefix, err1 := tk.Encode(unescape.Replace(f[1]))
		body, err2 := tk.EncodeText(unescape.Replace(f[2]))
		body = body[:min(len(body), 256)]
		if len(prefix) == 0 && len(body) > 0 {
			prefix, body = body[:1], body[1:]
		}
		if err1 != nil || err2 != nil || len(prefix) == 0 || len(body) == 0 {
			t.Fatalf("%s: %v, %v, %d and %d tokens", f[0], err1, err2, len(prefix), len(body))
		}
		ts = append(ts, text{f[0], prefix, body})
	}
	var mems []int64 // the weights' device memory, per run
	if s := os.Getenv("SPLITMESH_BIAS_MEM"); s != "" {
		for _, f := range strings.Split(s, ",") {
			m, err := strconv.ParseInt(f, 10, 64)
			if err != nil {
				t.Fatal(err)
			}
			mems = append(mems, m)
		}
	} else {
		all := load(t, path, -1, -1)
		for _, slots := range []int{all.hp.nExpert / 4, all.hp.nExpert / 2, 3 * all.hp.nExpert / 4} {
			mems = append(mems, all.fixed+int64(slots)*all.perSlot)
		}
		all.Close()
	}
	biases := []float32{0, 0.5, 1}
	if s := os.Getenv("SPLITMESH_BIAS"); s != "" {
		biases = nil
		for _, f := range strings.Split(s, ",") {
			b, err := strconv.ParseFloat(f, 32)
			if err != nil {
				t.Fatal(err)
			}
			biases = append(biases, float32(b))
		}
	}
	for _, mem := range mems {
		for _, bias := range biases {
			c, err := Load(path, Options{Layer0: -1, Layer1: -1, MaxPos: 4096, WeightsMem: mem, ExpertBias: bias})
			if err != nil {
				t.Fatal(err)
			}
			for _, x := range ts {
				s, err := c.NewSession()
				if err != nil {
					t.Fatal(err)
				}
				step := func(ids []int32) []float32 {
					res, err := c.Forward([]Step{{S: s, Tokens: ids, T: len(ids), Head: true}})
					if err != nil {
						t.Fatal(err)
					}
					return res[0].Logits
				}
				logits, nll, before, start := step(x.prefix), 0.0, c.Stats, time.Now()
				for i, id := range x.body {
					m, sum := float64(logits[argmax(logits)]), 0.0
					for _, v := range logits {
						sum += math.Exp(float64(v) - m)
					}
					nll -= float64(logits[id]) - m - math.Log(sum)
					if i+1 < len(x.body) {
						logits = step([]int32{id})
					}
				}
				n := float64(len(x.body) - 1) // steps taken after the prefix
				ms := func(d time.Duration) float64 { return d.Seconds() * 1e3 / max(n, 1) }
				fmt.Printf("bias\t%d\t%g\t%s\t%d\t%.6g\t%d\t%.3f\t%.3f\t%.3f\n", c.Slots(), bias, x.label, len(x.body), nll, c.Stats.Loads-before.Loads,
					ms(time.Since(start)), ms(c.Stats.Load-before.Load), ms(c.Stats.Stop-before.Stop))
				s.Release()
			}
			c.Close()
		}
	}
}

// TestBatch checks passes of several sessions against the same sessions stepped one by one, through two chunks (ids
// in, then hidden states in): two prompts are fed whole, then a few tokens are fed to both at once. The head's logits
// must agree within 1e-3, and so must the device's candidates with the best logits below MaxID, in order. Two sessions,
// because ggml-metal multiplies two rows as it does one, while three rows of a quantized matrix take a kernel that
// rounds the activations (a single session's 3-token pass moves the 0.8B's logits by 0.13 too). CUDA multiplies two
// rows with another kernel than one, which moves logits by 0.23 on the 0.8B and 0.53 on the 35B-A3B on a V100 (a
// near-tie in the routing): there the bound is 1, with the same argmax, which a session's rows mixed up with another's
// would not keep.
func TestBatch(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		whole := load(t, path, -1, -1)
		n := whole.NLayers()
		cuts := splitCuts(n, whole.hp.loopStart, whole.hp.loopEnd, whole.hp.loopCount > 0, 2)
		whole.Close() // so the model takes the device once
		parts := []*Chunk{load(t, path, cuts[0][0], cuts[0][1]), load(t, path, cuts[1][0], cuts[1][1])}
		sessions := func() [][]*Session {
			ss := make([][]*Session, 2)
			for j := range ss {
				for _, c := range parts {
					s, err := c.NewSession()
					if err != nil {
						t.Fatal(err)
					}
					t.Cleanup(s.Release)
					ss[j] = append(ss[j], s)
				}
			}
			return ss
		}
		alone, batched := sessions(), sessions()
		long := refs[len(refs)-1].Tokens
		// step feeds tokens[j] to session j, all in one pass when batch is set, and returns the head's results
		step := func(ss [][]*Session, tokens [][]int32, batch bool, topK int, maxID int32) []Result {
			var out []Result
			for _, group := range func() [][]int {
				if batch {
					return [][]int{{0, 1}}
				}
				return [][]int{{0}, {1}}
			}() {
				var res []Result
				for ci, c := range parts {
					var st []Step
					for g, j := range group {
						s := Step{S: ss[j][ci], T: len(tokens[j]), Head: ci == 1, TopK: topK, MaxID: maxID}
						if ci == 0 {
							s.Tokens = tokens[j]
						} else {
							s.X = res[g].Hidden
						}
						st = append(st, s)
					}
					var err error
					if res, err = c.Forward(st); err != nil {
						t.Fatal(err)
					}
				}
				out = append(out, res...)
			}
			return out
		}
		prompts := [][]int32{refs[0].Tokens, long[:20]}
		step(alone, prompts, false, 0, 0)
		step(batched, prompts, false, 0, 0)
		maxID, bound := int32(parts[1].Vocab()-100), 1e-3
		if !strings.HasPrefix(Device(), "MTL") {
			bound = 1
		}
		for k := 0; k < 6; k++ {
			toks := [][]int32{{long[50+k]}, {long[60+k]}}
			want := step(alone, toks, false, 0, maxID)
			got := step(batched, toks, true, 0, maxID)
			for j := range want {
				worst := 0.0
				for i := range want[j].Logits {
					worst = max(worst, math.Abs(float64(got[j].Logits[i]-want[j].Logits[i])))
				}
				if len(got[j].Logits) != int(maxID) || worst > bound || argmax(got[j].Logits) != argmax(want[j].Logits) {
					t.Fatalf("step %d, session %d: %d logits, batched and alone differ by %.3g (argmax %d and %d)", k, j, len(got[j].Logits), worst, argmax(got[j].Logits), argmax(want[j].Logits))
				}
			}
		}
		// the device's candidates: best first, each with its logit, the best the argmax; on Metal, where one pass of
		// two rows multiplies as two of one, exactly the CPU's top 8 of the one-by-one logits
		toks := [][]int32{{long[90]}, {long[91]}}
		ref := step(alone, toks, false, 0, maxID)
		cands := step(batched, toks, true, 8, maxID)
		for j := range ref {
			ids, vals := cands[j].TopIDs, cands[j].TopLogits
			if len(ids) != 8 || int(ids[0]) != argmax(ref[j].Logits) {
				t.Fatalf("session %d: device candidates %v, argmax %d", j, ids, argmax(ref[j].Logits))
			}
			for i := range ids {
				if math.Abs(float64(vals[i]-ref[j].Logits[ids[i]])) > bound || (i > 0 && vals[i] > vals[i-1]) {
					t.Errorf("session %d: candidate %d (id %d) has logit %g, the logits %g, the one before %g", j, i, ids[i], vals[i], ref[j].Logits[ids[i]], vals[max(i-1, 0)])
				}
			}
			if want, _ := cpuTopK(ref[j].Logits, 8); bound < 0.01 && !slices.Equal(ids, want) {
				t.Errorf("session %d: device candidates %v, want %v", j, ids, want)
			}
		}
	})
}

// cpuTopK is the k best of logits, best first, ties to the lower id.
func cpuTopK(logits []float32, k int) ([]int32, []float32) {
	ids := make([]int32, len(logits))
	for i := range ids {
		ids[i] = int32(i)
	}
	sort.SliceStable(ids, func(a, b int) bool { return logits[ids[a]] > logits[ids[b]] })
	vals := make([]float32, k)
	for i := range vals {
		vals[i] = logits[ids[i]]
	}
	return ids[:k], vals
}

// TestReuse checks that consecutive single-token passes of a session rerun one graph, while a pass of another session
// builds its own (the decode case of TestLlamaCpp checks the logits of rerun graphs).
func TestReuse(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c := load(t, path, -1, -1)
		step := func(s *Session, tok int32) {
			if _, err := c.Forward([]Step{{S: s, Tokens: []int32{tok}, T: 1, Head: true, TopK: 4}}); err != nil {
				t.Fatal(err)
			}
		}
		a, err := c.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer a.Release()
		step(a, refs[0].Tokens[0])
		g := c.cur
		step(a, refs[0].Tokens[1])
		step(a, refs[0].Tokens[2])
		if c.cur != g {
			t.Error("a decode pass built a new graph")
		}
		b, err := c.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer b.Release()
		step(b, refs[0].Tokens[0])
		if c.cur == g {
			t.Error("another session's pass reran the graph")
		}
	})
}

// TestMarkRewind takes a mark, runs on and rewinds to it. Running the same tokens again gives the logits of the first
// run bit for bit, and other tokens give what a fresh session fed the same prompt in the same passes gives: the KV
// rows past the mark, which the first run left, change nothing.
func TestMarkRewind(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c := load(t, path, -1, -1)
		toks := refs[len(refs)-1].Tokens // the long prompt
		const m, n, pass = 100, 160, 7   // all under 256 positions, so the sessions attend over as many rows
		if len(toks) < 260 {
			t.Fatalf("the long prompt has %d tokens", len(toks))
		}
		session := func() *Session {
			s, err := c.NewSession()
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(s.Release)
			return s
		}
		feed := func(s *Session, tb []int32) []float32 { // in passes of pass from the session's position
			var out []float32
			for i := 0; i < len(tb); i += pass {
				part := tb[i:min(i+pass, len(tb))]
				res, err := c.Forward([]Step{{S: s, Tokens: part, T: len(part), Head: true}})
				if err != nil {
					t.Fatal(err)
				}
				out = res[0].Logits
			}
			return out
		}
		rewind := func(s *Session, mk *Mark) {
			if err := s.Rewind(mk); err != nil {
				t.Fatal(err)
			}
			if s.Pos() != mk.Pos() {
				t.Fatalf("rewound to %d, at %d", mk.Pos(), s.Pos())
			}
		}
		s := session()
		feed(s, toks[:m])
		mk := mark(t, s)
		if (c.nAttn < len(c.layers) || c.hp.inkling) != (mk.Bytes() > 0) {
			t.Fatalf("a mark of %d bytes, with %d of %d layers attention", mk.Bytes(), c.nAttn, len(c.layers))
		}
		a := feed(s, toks[m:n])
		rewind(s, mk)
		if b := feed(s, toks[m:n]); !slices.Equal(a, b) {
			t.Error("the same tokens after a rewind gave other logits")
		}
		other := toks[200:260]
		rewind(s, mk)
		got := feed(s, other)
		fresh := session()
		feed(fresh, toks[:m])
		if want := feed(fresh, other); !slices.Equal(got, want) {
			t.Error("other tokens after a rewind gave other logits than a fresh session")
		}
		later := mark(t, s)
		rewind(s, mk)
		if s.Rewind(later) == nil {
			t.Error("a rewind to a mark past the session's position was taken")
		}
		if fresh.Rewind(mk) == nil {
			t.Error("a rewind to another session's mark was taken")
		}
		t.Logf("a mark holds %d bytes", mk.Bytes())
		// a mark is device memory of its session's until it is released
		held, with := mk.Bytes(), s.Bytes()
		mk.Release()
		mk.Release()
		if s.Bytes() != with-held || mk.Bytes() != 0 || s.Rewind(mk) == nil {
			t.Errorf("a released mark of %d bytes: its session holds %d, held %d with it; or a rewind to it was taken", held, s.Bytes(), with)
		}
	})
}

// TestKeyPlan follows a session's indexer keys through passes of any length, marks and rewinds, moved as sparseMask
// moves them by qsaPlan, each key a number of its own, with marks after a pass and inside one, taken as markKeys says.
// Whenever the session is sparse, every complete block's pooled key must be of that block's positions as they were
// last run, in order, and the open block must hold the keys of the positions after them; while it is dense, its
// positions' rows must hold theirs. It needs no model.
func TestKeyPlan(t *testing.T) {
	const kp, limit = 4, 300
	c := &Chunk{nQSA: 1}
	c.hp.kpool, c.hp.idxTop = kp, 2
	type state struct {
		pos  int
		open [kp]int
	}
	var (
		s      state
		marks  []state
		idx    = make([]int, c.sparseFrom())
		pooled = map[int][kp]int{}
		key    = map[int]int{} // each position's key, as it was last run
		keys   int
	)
	r := rand.New(rand.NewSource(1))
	for step, sparse, rewinds, inner := 0, 0, 0, 0; step < 50000; step++ {
		switch r.Intn(8) {
		case 0:
			marks = append(marks, s)
		case 1:
			if len(marks) > 0 { // back to a mark, which drops the later ones
				i := r.Intn(len(marks))
				s, marks, rewinds = marks[i], marks[:i+1], rewinds+1
			}
			continue
		}
		T := 1
		if r.Intn(2) == 0 {
			T = 1 + r.Intn(11)
		}
		if r.Intn(40) == 0 || s.pos+T > limit { // another session
			s, marks = state{}, nil
		}
		p := c.qsaPlan(s.pos, T)
		own := make([]int, T)
		for i := range own {
			keys++
			own[i], key[s.pos+i] = keys, keys
		}
		in := own
		switch {
		case p.n == 0:
			copy(idx[s.pos:], in)
		case p.ring:
			s.open[p.slot] = in[0]
			pooled[p.first] = s.open
		default:
			held := idx
			if !p.dense {
				held = s.open[:]
			}
			held = held[:p.held]
			in = append(slices.Clone(held), in...)
			for j := range p.blocks {
				pooled[p.first+j] = [kp]int(in[j*kp:])
			}
			copy(s.open[:p.left], in[p.blocks*kp:])
		}
		if T > 1 && r.Intn(3) == 0 { // a mark inside the pass
			at := 1 + r.Intn(T-1)
			mk := state{pos: s.pos + at}
			if raw, col, n := c.markKeys(s.pos, T, at); raw > 0 {
				copy(idx[s.pos:], own[:raw])
			} else {
				copy(mk.open[:n], in[col:col+n])
			}
			marks, inner = append(marks, mk), inner+1
		}
		s.pos += T
		if !c.sparse(s.pos) {
			for q := range s.pos {
				if idx[q] != key[q] {
					t.Fatalf("step %d: dense at %d after a pass of %d, and position %d's row holds key %d, not %d", step, s.pos, T, q, idx[q], key[q])
				}
			}
			continue
		}
		sparse++
		for q := range s.pos {
			got := s.open[q%kp]
			if q/kp < s.pos/kp {
				got = pooled[q/kp][q%kp]
			}
			if got != key[q] {
				t.Fatalf("step %d: at %d after a pass of %d (%+v), block %d holds key %d for position %d, not %d", step, s.pos, T, p, q/kp, got, q, key[q])
			}
		}
		if step == 49999 && (sparse < 10000 || rewinds < 1000 || inner < 1000) {
			t.Errorf("%d sparse passes, %d rewinds and %d marks inside a pass: the walk checked little", sparse, rewinds, inner)
		}
	}
}

// digest stands for a pass's logits where every one of them is to be compared: their bits, hashed.
func digest(v []float32) uint64 {
	h := uint64(14695981039346656037)
	for _, x := range v {
		h = (h ^ uint64(math.Float32bits(x))) * 1099511628211
	}
	return h
}

// TestDecodeGraph steps a session one token at a time from 12 positions to 263, across the rows it attends over
// growing past 256 and, on qwen4exp, through 63 blocks completing. From its second step until a padded length steps,
// at position 255, every pass must rerun one graph. Its logits must be, bit for bit, those of a session whose every
// pass builds its graph anew, so nothing of a position is left in a graph that is rerun, and those of a session whose
// cache was grown beforehand, so growing it on the way copies what it held.
func TestDecodeGraph(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c := load(t, path, -1, -1)
		toks := refs[len(refs)-1].Tokens
		const from, to = 12, 263
		if len(toks) < to {
			t.Fatalf("the long prompt has %d tokens", len(toks))
		}
		run := func(what string, before func(*Session), each func(pos int)) []uint64 {
			s, err := c.NewSession()
			if err != nil {
				t.Fatal(err)
			}
			defer s.Release()
			before(s)
			var out []uint64
			for pos := 0; pos < to; pos++ {
				ids := toks[pos : pos+1]
				if pos == 0 {
					ids, pos = toks[:from], from-1
				}
				each(pos)
				res, err := c.Forward([]Step{{S: s, Tokens: ids, T: len(ids), Head: true}})
				if err != nil {
					t.Fatalf("%s, at %d: %v", what, pos, err)
				}
				out = append(out, digest(res[0].Logits))
			}
			return out
		}
		var g *builder
		rerun := run("one graph", func(*Session) {}, func(pos int) {
			switch {
			case pos == from+1:
				g = c.cur
			case pos > from+1 && pos < 255 && c.cur != g:
				t.Fatalf("the pass at position %d built a new graph", pos-1)
			}
		})
		for what, other := range map[string][]uint64{
			"a graph built for every pass": run("built", func(*Session) {}, func(int) { c.dropGraphs() }),
			"a cache grown before the first pass": run("grown", func(s *Session) {
				if err := s.growKV(512); err != nil {
					t.Fatal(err)
				}
			}, func(int) {}),
		} {
			for i := range rerun {
				if rerun[i] != other[i] {
					t.Errorf("pass %d (position %d on): other logits than with %s", i, max(from-1, from-1+i), what)
					break
				}
			}
		}
	})
}

// TestRewindInBlock rewinds to marks that lie inside a block of the sparse attention's, after passes of seven tokens
// and of one: the session then gives the logits of a fresh one fed the same passes, and holds the same indexer keys,
// the pooled ones of the complete blocks and the raw ones of the open block. (TestMarkRewind's mark is at a block's end.)
func TestRewindInBlock(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c := load(t, path, -1, -1)
		toks := refs[len(refs)-1].Tokens
		session := func() *Session {
			s, err := c.NewSession()
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(s.Release)
			return s
		}
		for _, pass := range []int{7, 1} {
			feed := func(s *Session, tb []int32) (out []float32) {
				for i := 0; i < len(tb); i += pass {
					part := tb[i:min(i+pass, len(tb))]
					res, err := c.Forward([]Step{{S: s, Tokens: part, T: len(part), Head: true}})
					if err != nil {
						t.Fatal(err)
					}
					out = res[0].Logits
				}
				return out
			}
			for m := 101; m <= 103; m++ {
				s, fresh, other := session(), session(), toks[200:230]
				feed(s, toks[:m])
				mk := mark(t, s)
				feed(s, toks[m:m+30])
				if err := s.Rewind(mk); err != nil {
					t.Fatal(err)
				}
				got := feed(s, other)
				feed(fresh, toks[:m])
				if want := feed(fresh, other); !slices.Equal(got, want) || !slices.Equal(indexerKeys(c, s), indexerKeys(c, fresh)) {
					t.Errorf("passes of %d, a rewind to %d: other logits or indexer keys than a fresh session's", pass, m)
				}
			}
		}
	})
}

// maxDiff is the largest difference between two results of one length.
func maxDiff(a, b []float32) float64 {
	worst := 0.0
	for i := range a {
		worst = max(worst, math.Abs(float64(a[i]-b[i])))
	}
	return worst
}

// drift is how far, in nats, the next token's distribution may move between two ways of running the same tokens on a
// device that takes other kernels for them: other pass sizes, a delta rule in two parts, a quantized cache. A logit
// is no measure there: on an RTX PRO 6000 Blackwell one moves by up to 2 between a pass of 3000 rows and passes of
// 500, on tokens without a probability to speak of, while the distribution moves by 0.0001 nats (35B-A3B) to 0.035
// (a random tiny model, whose next token is a near-tie and changes). TestEncodings holds FP4 to the same measure.
const drift = 0.1

// moved is how far the next token's distribution of got is from want's: their KL divergence, in nats.
func moved(want, got []float32) float64 {
	logp := func(logits []float32) []float64 { // the log of each token's probability
		top, sum := float64(logits[argmax(logits)]), 0.0
		for _, v := range logits {
			sum += math.Exp(float64(v) - top)
		}
		p := make([]float64, len(logits))
		for i, v := range logits {
			p[i] = float64(v) - top - math.Log(sum)
		}
		return p
	}
	p, q, d := logp(want), logp(got), 0.0
	for j := range p {
		d += math.Exp(p[j]) * (p[j] - q[j])
	}
	return d
}

// indexerKeys are a session's indexer keys in every sparse layer, as far as its positions fill them: the pooled ones
// of the complete blocks and the raw ones of the open block, or while the session still attends densely (a real
// model's does for its first 2052 positions) the raw key of every position.
func indexerKeys(c *Chunk, s *Session) (out []float32) {
	for i, L := range c.layers {
		d, kp := c.hp.idxDim, c.hp.kpool
		switch {
		case !L.qsa:
		case !c.sparse(s.pos):
			out = append(out, halves(s.idx[i])[:d*s.pos]...)
		default:
			out = append(out, halves(s.pooled[i])[:d*(s.pos/kp)]...)
			out = append(out, halves(s.open[i])[:d*(s.pos%kp)]...)
		}
	}
	return out
}

// halves are the values of a tensor of indexer keys, which are float16 (idxType).
func halves(t tensor) []float32 {
	h := getOutput[uint16](t)
	out := make([]float32, len(h))
	for i, x := range h {
		e, m := int(x>>10&31), float64(x&1023)
		if e > 0 {
			m += 1024
		} else {
			e = 1 // zero and the subnormals
		}
		out[i] = float32(math.Ldexp(m, e-25))
		if x>>15 != 0 {
			out[i] = -out[i]
		}
	}
	return out
}

// TestInnerMark takes a mark inside a pass (Step.MarkAt): while the session attends densely, where the pass turns it
// sparse past the mark and before it, with keys held from the pass before and without, inside a block and at a block's
// end. The pass gives the logits of the same pass without a mark, and the mark is the state of a session whose pass
// ended there: the same tensors and n-gram tokens, and after a rewind the same logits and indexer keys for the tokens
// that follow, all bit for bit.
//
// That holds where a pass of the rows up to the mark computes them as the longer pass does, which the test checks by
// the rows' hidden states: ggml-metal does for these sizes, not for every one (five rows of nine differ in the fifth
// digit, by the kernels that so many rows take), and on another device a size that does not is only logged. With
// ggml-metal's fusion of ops on, and on another device, a graph that writes a mark may also round otherwise than one
// that does not: other ops fuse, and the delta rule runs in two parts, for which ggml-cuda has two kernels (from 64
// rows on, one that multiplies in BF16 with a correction term). The logits are then held to drift and a state to a
// hundredth. On an RTX PRO 6000 Blackwell everything is still the same bit for bit but the logits of the two passes of
// 150 rows, whose last 7 rows take the other kernel: they move by up to 0.016 nats (35B-A3B).
func TestInnerMark(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c := load(t, path, -1, -1)
		toks, h := refs[len(refs)-1].Tokens, c.Hidden()
		metal, bound := strings.HasPrefix(Device(), "MTL") && os.Getenv("SPLITMESH_TEST_FUSION") == "", 0.01
		if metal {
			bound = 0
		}
		same := func(got, want []float32) bool { // bit for bit on Metal, within drift elsewhere
			if metal {
				return maxDiff(got, want) == 0
			}
			return moved(want, got) <= drift
		}
		// start returns a session that has run the first tokens, in one pass
		start := func(first int) *Session {
			s, err := c.NewSession()
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(s.Release)
			if first > 0 {
				if _, err := c.Forward([]Step{{S: s, Tokens: toks[:first], T: first}}); err != nil {
					t.Fatal(err)
				}
			}
			return s
		}
		pass := func(s *Session, tb []int32, head bool, markAt int) Result {
			res, err := c.Forward([]Step{{S: s, Tokens: tb, T: len(tb), Head: head, MarkAt: markAt}})
			if err != nil {
				t.Fatal(err)
			}
			return res[0]
		}
		other, exact := toks[200:230], 0
		cases := []struct{ first, T, at int }{ // the tiny models attend sparsely from 12 positions, in blocks of 4
			{0, 11, 10},   // dense throughout
			{1, 10, 9},    // and after a pass before
			{0, 16, 9},    // the pass turns the session sparse, past the mark
			{4, 16, 9},    // and before the mark, with keys held from while it was dense
			{0, 150, 143}, // as a prompt with its generation prompt, the mark inside a block
			{1, 150, 143}, // the mark at a block's end
			{18, 40, 39},  // sparse already, with the keys of an open block held
			{16, 40, 36},  // and with none, the mark at a block's end
			{100, 50, 43}, // as a later turn
		}
		for _, tc := range cases {
			span, m := toks[tc.first:tc.first+tc.T], tc.first+tc.at
			s := start(tc.first)
			res := pass(s, span, true, tc.at)
			mk := res.Mark
			if mk == nil || mk.Pos() != m || s.Pos() != tc.first+tc.T {
				t.Fatalf("%+v: a mark %v, the session at %d", tc, mk, s.Pos())
			}
			want := pass(start(tc.first), span, true, 0).Logits
			if !same(res.Logits, want) {
				t.Errorf("%+v: the pass with the mark and without differ by %.3g, %.3g nats (argmax %d and %d)", tc, maxDiff(res.Logits, want),
					moved(want, res.Logits), argmax(res.Logits), argmax(want))
			}
			// the rows up to the mark, as the pass computed them and as a pass that ends at the mark does
			rows := maxDiff(pass(start(tc.first), span, false, 0).Hidden[:tc.at*h], pass(start(tc.first), span[:tc.at], false, 0).Hidden)
			if rows != 0 {
				t.Logf("%+v: a pass of %d rows computes them otherwise than one of %d, by %.3g: nothing to hold the mark against", tc, tc.at, tc.T, rows)
				continue
			}
			exact++
			fresh := start(tc.first)
			pass(fresh, span[:tc.at], true, 0)
			// what a rewind would bring back: the state's tensors, of an open block the keys it holds at the mark, and
			// while the session is dense there the raw keys of its positions, which are the session's to keep
			state := func(st *state, s *Session) (out []float32) {
				for i := range st.conv {
					if st.conv[i] != nil {
						out = append(out, getOutput[float32](st.conv[i])...)
						if st.ssm[i] != nil { // inkling2 keeps short-conv history and no gated-delta-net state
							out = append(out, getOutput[float32](st.ssm[i])...)
						}
					}
					switch d := c.hp.idxDim; {
					case st.open[i] == nil:
					case c.sparse(m):
						out = append(out, halves(st.open[i])[:d*(m%c.hp.kpool)]...)
					default:
						out = append(out, halves(s.idx[i])[:d*m]...)
					}
				}
				if st.pleConv != nil {
					out = append(out, getOutput[float32](st.pleConv)...)
				}
				return out
			}
			if d := maxDiff(state(&mk.state, s), state(&fresh.state, fresh)); !(d <= bound) || !slices.Equal(mk.pleTail, fresh.pleTail) {
				t.Errorf("%+v: the mark is %.3g from the state of a session whose pass ended there; n-gram tokens %v and %v", tc, d, mk.pleTail, fresh.pleTail)
			}
			if err := s.Rewind(mk); err != nil {
				t.Fatal(err)
			}
			got, want := pass(s, other, true, 0).Logits, pass(fresh, other, true, 0).Logits
			if dk := maxDiff(indexerKeys(c, s), indexerKeys(c, fresh)); !same(got, want) || !(dk <= bound) {
				t.Errorf("%+v: after a rewind to the mark: logits %.3g and indexer keys %.3g from a session whose pass ended there", tc, maxDiff(got, want), dk)
			}
			mk.Release()
		}
		if metal && exact < len(cases) {
			t.Errorf("%d of %d marks were held against a session whose pass ended there: pick sizes that ggml-metal computes alike", exact, len(cases))
		}
	})
}

// TestMarkInParts takes the mark of a step that runs in parts (Options.MaxRows, as a chunk with paged experts runs
// every long step): the part that reaches the mark takes it, inside the part or at its end. A rewind to it gives the
// logits of a session whose step ended there, bit for bit where that step's parts are the same passes (the mark at a
// part's end), and within drift where its last part is shorter and the device is not Metal.
func TestMarkInParts(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c, err := Load(path, Options{Layer0: -1, Layer1: -1, MaxPos: 4096, MaxRows: 16})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(c.Close)
		toks := refs[len(refs)-1].Tokens
		step := func(s *Session, tb []int32, markAt int) Result {
			res, err := c.Forward([]Step{{S: s, Tokens: tb, T: len(tb), Head: true, MarkAt: markAt}})
			if err != nil {
				t.Fatal(err)
			}
			return res[0]
		}
		metal := strings.HasPrefix(Device(), "MTL") && os.Getenv("SPLITMESH_TEST_FUSION") == ""
		for _, at := range []int{32, 30, 40} { // at the second part's end, inside it, and at the step's end
			s, fresh := session(t, c), session(t, c)
			mk := step(s, toks[:40], at).Mark
			if mk == nil || mk.Pos() != at || s.Pos() != 40 {
				t.Fatalf("a mark after %d of 40 rows: %v, the session at %d", at, mk, s.Pos())
			}
			if err := s.Rewind(mk); err != nil {
				t.Fatal(err)
			}
			step(fresh, toks[:at], 0)
			got, want := step(s, toks[200:230], 0).Logits, step(fresh, toks[200:230], 0).Logits
			if d := maxDiff(got, want); (metal || at%16 == 0) && d != 0 || !(moved(want, got) <= drift) {
				t.Errorf("after a rewind to the mark at %d: logits %.3g, %.3g nats from a session whose step ended there", at, d, moved(want, got))
			}
		}
	})
}

// TestLargePass runs a prompt of 3000 tokens in one pass and in passes of 500. On Metal, whose kernels are the same for
// both, the logits agree to a thousandth and the next token is the same; elsewhere the next token's distribution
// stays within drift. A session that picks its rows in every attention layer has no causal mask then, which is rows
// times cache rows that the host would fill.
func TestLargePass(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c := load(t, path, -1, -1)
		var toks []int32
		for len(toks) < 3000 {
			toks = append(toks, refs[len(refs)-1].Tokens...)
		}
		toks = toks[:3000]
		start := time.Now()
		one := run(t, []*Chunk{c}, toks, len(toks))
		took := time.Since(start)
		if ln := c.cur.lanes[0]; (ln.mask == nil) != (c.nQSA > 0 && c.nQSA == c.nAttn) {
			t.Errorf("a lane with a causal mask: %v, in a chunk with %d sparse of %d attention layers", ln.mask != nil, c.nQSA, c.nAttn)
		}
		parts := run(t, []*Chunk{c}, toks, 500)
		d, nats := maxDiff(one, parts), moved(parts, one)
		t.Logf("%d tokens in one pass (%v) and in passes of 500: logits differ by %.3g, %.3g nats", len(toks), took.Round(time.Millisecond), d, nats)
		if metal := strings.HasPrefix(Device(), "MTL"); !(nats <= drift) || metal && (d > 1e-3 || argmax(one) != argmax(parts)) {
			t.Errorf("one pass and passes of 500 differ by %.3g, %.3g nats (argmax %d and %d)", d, nats, argmax(one), argmax(parts))
		}
	})
}

// TestKVType runs the long prompt on an 8-bit cache (Options.KV): a position takes less memory, the next token's
// distribution is within drift of the float16 cache's (a logit moves by 0.03 to 0.07 on the small models and 0.6 on
// the 35B-A3B, whose long prompt has a routing choice that is a near-tie; on an RTX PRO 6000 Blackwell by up to 1.2,
// and the distribution by 0.005 nats at most) with, on Metal, the same next token unless that float16 winner leads
// the 8-bit pick by no more than the logits moved (on CUDA the random tiny model's near-ties fall either way), and a
// cache that grows on the way gives the logits of one grown beforehand, bit for bit: the rows it held are copied
// whole. The tiny inkling2_loop long prompt moves 0.18 nats in llama.cpp as well, so that model is held to 0.25.
func TestKVType(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		toks := refs[len(refs)-1].Tokens
		f16 := load(t, path, -1, -1)
		want, per := run(t, []*Chunk{f16}, toks, 128), f16.KVBytesPerPos()
		f16.Close() // so the model takes the device once
		c, err := Load(path, Options{Layer0: -1, Layer1: -1, MaxPos: 4096, KV: "q8_0"})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(c.Close)
		got := run(t, []*Chunk{c}, toks, 128)
		d := maxDiff(got, want)
		nats := moved(want, got)
		t.Logf("a position's caches take %d bytes, %d in float16; the logits differ by %.3g, %.3g nats", c.KVBytesPerPos(), per, d, nats)
		bound := drift
		if strings.Contains(path, "inkling2-loop") {
			bound = 0.25
		}
		same := argmax(got) == argmax(want)
		near := want[argmax(want)]-want[argmax(got)] <= float32(d)
		if c.KVBytesPerPos() >= per || !(nats <= bound) || strings.HasPrefix(Device(), "MTL") && !same && !near {
			t.Errorf("%d bytes a position (float16: %d), logits %.3g and %.3g nats from float16's (argmax %d and %d)", c.KVBytesPerPos(), per, d, nats,
				argmax(got), argmax(want))
		}
		s, err := c.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer s.Release()
		if err := s.growKV(512); err != nil {
			t.Fatal(err)
		}
		var grown []float32
		for i := 0; i < len(toks); i += 128 {
			part := toks[i:min(i+128, len(toks))]
			res, err := c.Forward([]Step{{S: s, Tokens: part, T: len(part), Head: true}})
			if err != nil {
				t.Fatal(err)
			}
			grown = res[0].Logits
		}
		if !slices.Equal(got, grown) {
			t.Errorf("a cache that grew on the way and one grown before differ by %.3g", maxDiff(got, grown))
		}
	})
}
