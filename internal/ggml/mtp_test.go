//go:build ggml

package ggml

import (
	"encoding/json"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
)

// The models with an MTP head: the tiny qwen4exp with the mixers' projections apart, as Qwen3.8-Flash-Next's head has
// them, and merged, as Qwen4-35B-A3B's (testdata/tiny_qwen4exp.py --mtp writes both), and the two models themselves
// with the heads their repos publish (ggml-org/Qwen4-35B-A3B-GGUF's mtp-Qwen4-35B-A3B-Q4_0.gguf, with
// SPLITMESH_TEST_QWEN4=1; bartowski/Qwen3.8-Flash-Next-GGUF's mtp-Qwen3.8-Flash-Next-Q4_0.gguf, with
// SPLITMESH_TEST_FLASH=1, on a machine that holds its 120 GB). Each file of references is what testdata/refs.py reads
// from the log of llama.cpp's llama-speculative-simple, run with the head as its draft (--spec-type draft-mtp, three
// drafts a round, greedy; llama.cpp 1.1.1 on ggml 1.2.0). A CUDA device has references of its own, *-cuda.json, as for
// the models' logits, and without them a model is skipped there: its picks turn on that device's rounding.
var mtpModels = []struct{ name, path, mtp, refs, env string }{
	{"tiny-qwen4exp", "../../models/tiny-qwen4exp/tiny-qwen4exp.gguf", "../../models/tiny-qwen4exp/mtp-tiny-qwen4exp.gguf",
		"testdata/llamacpp-tiny-qwen4exp-mtp.json", ""},
	{"tiny-qwen4exp-merged", "../../models/tiny-qwen4exp-merged/tiny-qwen4exp-merged.gguf", "../../models/tiny-qwen4exp-merged/mtp-tiny-qwen4exp-merged.gguf",
		"testdata/llamacpp-tiny-qwen4exp-merged-mtp.json", ""},
	{"Qwen4", "../../models/Qwen4-35B-A3B-Q2_K/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf", "../../models/Qwen4-35B-A3B-Q2_K/mtp-Qwen4-35B-A3B-Q4_0.gguf",
		"testdata/llamacpp-qwen4-35b-a3b-mtp.json", "SPLITMESH_TEST_QWEN4"},
	{"Flash-Next", "../../models/Qwen3.8-Flash-Next-Q4_K_M/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00004.gguf",
		"../../models/Qwen3.8-Flash-Next-Q4_K_M/mtp-Qwen3.8-Flash-Next-Q4_0.gguf", "testdata/llamacpp-flash-next-mtp.json", "SPLITMESH_TEST_FLASH"},
}

// mtpCase is a prompt and what llama.cpp did after all but its last token, which is the first a round drafts after:
// each round's drafts, of each the three likeliest tokens with their probabilities among the ten likeliest, how many
// of the drafts the model's own picks kept, and the token it picked after them, which the next round drafts after.
type mtpCase struct {
	Name   string  `json:"name"`
	Tokens []int32 `json:"tokens"`
	Pass   int     `json:"pass"`
	Rounds []struct {
		Drafts   [][][2]float64 `json:"drafts"`
		Accepted int            `json:"accepted"`
		Token    int32          `json:"token"`
	} `json:"rounds"`
}

// nearTie is how far apart the logits of a row's two likeliest tokens may be for the engine and llama.cpp to pick one
// each: what their logits differ by (TestLlamaCpp's bound on this backend).
const nearTie = 0.01

func forMTP(t *testing.T, f func(t *testing.T, path, mtp string, cases []mtpCase)) {
	if err := initBackend(); err != nil {
		t.Fatal(err)
	}
	for _, m := range mtpModels {
		t.Run(m.name, func(t *testing.T) {
			if m.env != "" && os.Getenv(m.env) == "" {
				t.Skip("set " + m.env + "=1 to run it")
			}
			for _, p := range []string{m.path, m.mtp} {
				if _, err := os.Stat(p); err != nil {
					t.Skip("needs " + p)
				}
			}
			refs := m.refs
			if strings.HasPrefix(Device(), "CUDA") {
				if refs = strings.TrimSuffix(refs, ".json") + "-cuda.json"; !exists(refs) {
					t.Skip("needs this device's references, " + refs + ": refs.py --cuda")
				}
			}
			b, err := os.ReadFile(refs)
			if err != nil {
				t.Fatal(err)
			}
			var cases []mtpCase
			if err := json.Unmarshal(b, &cases); err != nil {
				t.Fatal(err)
			}
			if !slices.ContainsFunc(cases, func(c mtpCase) bool { return len(c.Rounds) > 0 }) {
				t.Skip(refs + " holds the prompts and no rounds yet: refs.py makes them where the model runs")
			}
			f(t, m.path, m.mtp, cases)
		})
	}
}

func exists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// draftOne is Chunk.draft for one session.
func draftOne(c *Chunk, s *Session, token int32, n, k int) ([][]int32, [][]float32, error) {
	ids, logits, err := c.draft([]*Session{s}, []int32{token}, []int{n}, k)
	return ids[0], logits[0], err
}

// TestMTP drafts as llama.cpp does, round for round: after a prompt run in the reference's passes, each round guesses
// three tokens after the last one with the MTP head, runs that token and the guesses as a window, takes the model's
// own pick for each row, and goes on behind the rows whose guess was the pick before. Every draft's likeliest tokens
// and their probabilities, the rows kept and the token picked must be llama.cpp's: so the head's block, what it reads
// of the model and of its own output, and the rows a window's rollback leaves in its caches all are. A model in two
// chunks, of which the second has the head and is told its rows' tokens, does the same.
func TestMTP(t *testing.T) {
	forMTP(t, func(t *testing.T, path, mtp string, cases []mtpCase) {
		const tol = 0.002 // the references are this device's, to three decimals
		whole := loadW(t, path, -1, -1, 4, mtp)
		n := whole.NLayers()
		mtpRounds(t, "one chunk", []*Chunk{whole}, cases, tol)
		if whole.Bytes() > 40e9 { // a model that fits the device once
			return
		}
		whole.Close()
		mtpRounds(t, "two chunks", []*Chunk{loadW(t, path, 0, n/2, 4, ""), loadW(t, path, n/2, n, 4, mtp)}, cases, tol)
	})
}

// mtpRounds runs the cases' prompts and rounds through chunks, of which the last has the MTP head, and holds every
// round to its reference.
func mtpRounds(t *testing.T, what string, chunks []*Chunk, cases []mtpCase, tol float64) {
	head := chunks[len(chunks)-1]
	for _, mc := range cases {
		ss := make([]*Session, len(chunks))
		for i, c := range chunks {
			ss[i] = session(t, c)
		}
		pass := func(rows []int32, window bool) Result { // through every chunk; the head's result
			var x []float32
			for i, c := range chunks {
				st := Step{S: ss[i], X: x, T: len(rows), Window: window}
				if i == 0 {
					st.Tokens = rows
				} else {
					st.IDs = rows
				}
				if c == head {
					st.Head, st.Rows, st.TopK = true, true, 2
				}
				res, err := c.Forward([]Step{st})
				if err != nil {
					t.Fatalf("%s, %s: %v", what, mc.Name, err)
				}
				if x = res[0].Hidden; c == head {
					return res[0]
				}
			}
			panic("no chunks")
		}
		n := len(mc.Tokens) - 1
		for i := 0; i < n; i += mc.Pass {
			pass(mc.Tokens[i:min(i+mc.Pass, n)], false)
		}
		s := ss[len(ss)-1]
		last, drafted, kept := mc.Tokens[n], 0, 0
		for r, round := range mc.Rounds {
			ids, logits, err := draftOne(head, s, last, len(round.Drafts), 10)
			if err != nil || len(ids) != len(round.Drafts) {
				t.Fatalf("%s, %s, round %d: %d drafts of %d: %v", what, mc.Name, r, len(ids), len(round.Drafts), err)
			}
			rows := []int32{last}
			for d, want := range round.Drafts {
				var sum float64
				for _, l := range logits[d] {
					sum += math.Exp(float64(l - logits[d][0]))
				}
				for k, w := range want { // llama.cpp's k-th likeliest: here among the likeliest too, and as likely
					at := -1
					for j, id := range ids[d] {
						if float64(id) == w[0] {
							at = j
						}
					}
					if at < 0 || math.Abs(math.Exp(float64(logits[d][at]-logits[d][0]))/sum-w[1]) > tol {
						t.Errorf("%s, %s, round %d, draft %d: llama.cpp's choice %d is token %.0f at %.3f; here %v with logits %v",
							what, mc.Name, r, d, k, w[0], w[1], ids[d][:4], logits[d][:4])
					}
				}
				rows = append(rows, ids[d][0])
			}
			res := pass(rows, len(rows) > 1)
			pick := func(row int) int32 { return res.TopIDs[2*row] }
			a := 0
			for a < len(rows)-1 && pick(a) == rows[a+1] {
				a++
			}
			if a != round.Accepted || pick(a) != round.Token {
				// The first row the two picked otherwise for, and what llama.cpp picked there: a pick between two
				// tokens as likely as each other turns on the last digits, and the texts part there for good.
				row, theirs := min(a, round.Accepted), round.Token
				if round.Accepted > a {
					theirs = rows[a+1]
				}
				second, margin := res.TopIDs[2*row+1], res.TopLogits[2*row]-res.TopLogits[2*row+1]
				if second != theirs || float64(margin) > nearTie {
					t.Fatalf("%s, %s, round %d: kept %d drafts and picked %d; llama.cpp kept %d and picked %d (row %d: %d by %.4g over %d)",
						what, mc.Name, r, a, pick(a), round.Accepted, round.Token, row, pick(row), margin, second)
				}
				t.Logf("%s, %s, round %d of %d: row %d picks %d over llama.cpp's %d by a logit of %.2g, and the texts part", what, mc.Name, r, len(mc.Rounds), row, pick(row), theirs, margin)
				break
			}
			for i, s := range ss {
				if err := s.Rollback(s.Pos() - len(rows) + a + 1); err != nil {
					t.Fatalf("%s, chunk %d: %v", what, i, err)
				}
			}
			last, drafted, kept = pick(a), drafted+len(rows)-1, kept+a
		}
		t.Logf("%s, %s: as llama.cpp's, %d of %d drafts kept", what, mc.Name, kept, drafted)
	}
}
