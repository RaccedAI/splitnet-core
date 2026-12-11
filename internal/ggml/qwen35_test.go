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

// Each model's testdata file holds llama.cpp's 32 largest last-position logits for three prompts, saved by
// GGML_METAL_FUSION_DISABLE=1 llama-debug -m <model> -f <prompt> --save-logits -fa off -ctk f32 -ctv f32 -ngl 99 -b 512
// -ub <pass> (Homebrew llama.cpp 0.9.0): 12 tokens in one pass (short), 19 one at a time (decode), 279 in passes of 128
// (long). Each case runs here in passes of the same size: ggml-metal's batched matmuls round the weights to half and
// its single-token ones do not, so logits depend on the pass size by up to 0.2.
//
// The tests run, and the references were made, with Metal's op fusion off (TestMain): which ops ggml-metal fuses
// depends on the graph's shape, which differs between llama.cpp's graph and this one, and between a whole model and
// its chunks. That moves logits by up to 0.007 on the 0.8B, and on the 35B-A3B it flips a routing choice in the long
// prompt, moving them by 0.16. Without fusion the chunks equal the whole model bit for bit, and llama.cpp matches to
// 1e-5. On CUDA, the files ending in -cuda.json hold the same cases made on a Tesla V100 (sm_70, CUDA 12.4, ggml v0.29.0
// and llama.cpp v0.9.0 built on it): CUDA's matmuls quantize the activations to 8 bits and its lightning indexer rounds
// the keys to half, which moves logits by up to 0.34 from Metal's and changes the sparse-attention picks of the tiny
// model's long prompt, while llama.cpp on the same GPU matches as closely as on Metal. Other GPUs, with other kernels,
// may need references of their own; on a backend without its own, TestLlamaCpp only bounds the drift (0.2).
//
// The files are bartowski's Qwen_Qwen3.5-0.8B-GGUF (Q4_K_M) and Qwen_Qwen3.5-35B-A3B-GGUF (Q2_K, small enough to run
// next to llama.cpp on a 32 GB Mac), and the random tiny qwen4exp that testdata/tiny_qwen4exp.py writes (Qwen3.8-Flash-
// Next's architecture at hidden size 128, its attention sparse from position 11 on, so in all three prompts), also as
// the split files llama-gguf-split --split --split-max-tensors 60 makes of it, and with the same weights in llama.cpp's
// merged layouts. The merged file has references of its own: its F32 hyper-connection weights (BF16 in the other)
// round differently enough to flip a near-tie in the long prompt, in llama.cpp as here. A missing file skips its model,
// and the 35B runs only with SPLITMESH_TEST_35B=1.
var models = []struct{ name, path, refs, env string }{
	{"0.8B", "../../models/Qwen3.5-0.8B-Q4_K_M/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf", "testdata/llamacpp.json", ""},
	{"35B-A3B", "../../models/Qwen3.5-35B-A3B-Q2_K/Qwen_Qwen3.5-35B-A3B-Q2_K.gguf", "testdata/llamacpp-35b-a3b.json", "SPLITMESH_TEST_35B"},
	{"tiny-qwen4exp", "../../models/tiny-qwen4exp/tiny-qwen4exp.gguf", "testdata/llamacpp-tiny-qwen4exp.json", ""},
	{"tiny-qwen4exp-split", "../../models/tiny-qwen4exp-split/tiny-qwen4exp-00002-of-00004.gguf", "testdata/llamacpp-tiny-qwen4exp.json", ""},
	{"tiny-qwen4exp-merged", "../../models/tiny-qwen4exp-merged/tiny-qwen4exp-merged.gguf", "testdata/llamacpp-tiny-qwen4exp-merged.json", ""},
}

// The references were made without ggml-metal's fusion of ops, so the tests turn it off; SPLITMESH_TEST_FUSION leaves
// it on, for timing what a consumer runs.
func TestMain(m *testing.M) {
	if os.Getenv("GGML_METAL_FUSION_DISABLE") == "" && os.Getenv("SPLITMESH_TEST_FUSION") == "" {
		os.Setenv("GGML_METAL_FUSION_DISABLE", "1") // read when the backend starts, in the first Load
	}
	os.Exit(m.Run())
}

type refCase struct {
	Name   string       `json:"name"`
	Tokens []int32      `json:"tokens"`
	Pass   int          `json:"pass"`
	Top    [][2]float64 `json:"top"`
}

// forModels runs f as a subtest per model that is present (and enabled), with its llama.cpp references (CUDA's on
// CUDA, where they exist) and how closely they should match: 0.01 when they come from this backend, else 0.2.
func forModels(t *testing.T, f func(t *testing.T, path string, refs []refCase, tol float64)) {
	if err := initBackend(); err != nil {
		t.Fatal(err)
	}
	for _, m := range models {
		t.Run(m.name, func(t *testing.T) {
			if m.env != "" && os.Getenv(m.env) == "" {
				t.Skip("set " + m.env + "=1 to run it")
			}
			if _, err := os.Stat(m.path); err != nil {
				t.Skip("needs " + m.path)
			}
			refs, tol := m.refs, 0.2
			if cuda := strings.TrimSuffix(refs, ".json") + "-cuda.json"; strings.HasPrefix(Device(), "CUDA") {
				if _, err := os.Stat(cuda); err == nil {
					refs, tol = cuda, 0.01
				}
			} else if strings.HasPrefix(Device(), "MTL") {
				tol = 0.01
			}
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
		c := load(t, path, -1, -1)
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
	})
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
		want := make([][]float32, len(refs))
		for i, rc := range refs {
			want[i] = run(t, []*Chunk{whole}, rc.Tokens, rc.Pass)
		}
		whole.Close()
		cuts := [][2]int{{0, n / 3}, {n / 3, 2 * n / 3}, {2 * n / 3, n}}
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
		whole.Close()
		for _, cuts := range [][][2]int{{{0, n}}, {{0, n / 2}, {n / 2, n}}} {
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
		whole.Close() // so the model takes the device once
		parts := []*Chunk{load(t, path, 0, n/2), load(t, path, n/2, n)}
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
		g := c.prev
		step(a, refs[0].Tokens[1])
		step(a, refs[0].Tokens[2])
		if c.prev != g {
			t.Error("a decode pass built a new graph")
		}
		b, err := c.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer b.Release()
		step(b, refs[0].Tokens[0])
		if c.prev == g {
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
		mk := s.Mark()
		if (c.nAttn < len(c.layers)) != (mk.Bytes() > 0) {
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
		later := s.Mark()
		rewind(s, mk)
		if s.Rewind(later) == nil {
			t.Error("a rewind to a mark past the session's position was taken")
		}
		if fresh.Rewind(mk) == nil {
			t.Error("a rewind to another session's mark was taken")
		}
		t.Logf("a mark holds %d bytes", mk.Bytes())
	})
}

// TestKeyPlan follows a session's indexer keys through passes of any length, marks and rewinds, moved as sparseMask
// moves them by qsaPlan, each key a number of its own. Whenever the session is sparse, every complete block's pooled
// key must be of that block's positions as they were last run, in order, and the open block must hold the keys of the
// positions after them; while it is dense, its positions' rows must hold theirs. It needs no model.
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
	for step, sparse, rewinds := 0, 0, 0; step < 50000; step++ {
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
		in := make([]int, T)
		for i := range in {
			keys++
			in[i], key[s.pos+i] = keys, keys
		}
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
		if step == 49999 && (sparse < 10000 || rewinds < 1000) {
			t.Errorf("%d sparse passes and %d rewinds: the walk checked little", sparse, rewinds)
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
				g = c.prev
			case pos > from+1 && pos < 255 && c.prev != g:
				t.Fatalf("the pass at position %d built a new graph", pos-1)
			}
		})
		for what, other := range map[string][]uint64{
			"a graph built for every pass": run("built", func(*Session) {}, func(int) { c.reroute() }),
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
		keys := func(s *Session) (out []float32) { // of every sparse layer, as far as the session's positions fill them
			for i, L := range c.layers {
				if L.qsa {
					d, kp := c.hp.idxDim, c.hp.kpool
					out = append(out, getOutput[float32](s.pooled[i])[:d*(s.pos/kp)]...)
					out = append(out, getOutput[float32](s.open[i])[:d*(s.pos%kp)]...)
				}
			}
			return out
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
				mk := s.Mark()
				feed(s, toks[m:m+30])
				if err := s.Rewind(mk); err != nil {
					t.Fatal(err)
				}
				got := feed(s, other)
				feed(fresh, toks[:m])
				if want := feed(fresh, other); !slices.Equal(got, want) || !slices.Equal(keys(s), keys(fresh)) {
					t.Errorf("passes of %d, a rewind to %d: other logits or indexer keys than a fresh session's", pass, m)
				}
			}
		}
	})
}
