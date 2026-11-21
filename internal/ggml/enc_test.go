//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"

	"splitmeshai/internal/gguf"
	"splitmeshai/internal/wire"
)

// TestEncodings sends the hidden states between three chunks the ways a bridge can have its stages send them
// (wire.Hidden), on the reference prompts and thirteen beginnings of the long one. Deflated, the logits are those of
// raw hidden states bit for bit. FP4 moves them, and the test logs how far: the KL divergence of the next token's
// distribution from the one raw hidden states give, in nats, and how often its most likely token stays. On Metal that
// is 0.008 on average and 0.036 at most on the 0.8B, with the same token in 15 of 16 (the other is a near tie), and
// 0.003 and 0.009 on the 35B-A3B, with the same token in all 16. The random tiny models move most, by 0.02 and 0.05,
// and their most likely token, one of many near ties, changes in most prompts; the test fails at about twice that.
// The format's two numbers come from this measurement (wire.fp4Block, fp4Exact): blocks of 16 or 64 values and two
// or four times the exact ones do no better for their bytes on either real model, and without the exact ones the
// 35B-A3B's distribution moves twice as far, since a few of its values are over a hundred times the others.
func TestEncodings(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		f, err := gguf.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		n := f.NLayers
		f.Close()
		var parts []*Chunk
		for _, r := range [][2]int{{0, n / 3}, {n / 3, 2 * n / 3}, {2 * n / 3, n}} {
			parts = append(parts, load(t, path, r[0], r[1]))
		}
		cases := refs
		for _, rc := range refs {
			for i := 1; rc.Name == "long" && i < 14; i++ {
				k := len(rc.Tokens) * i / 14
				cases = append(cases, refCase{Name: fmt.Sprintf("long[:%d]", k), Tokens: rc.Tokens[:k], Pass: rc.Pass})
			}
		}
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
		want := make([][]float32, len(cases))
		for i, c := range cases {
			want[i] = run(t, parts, c.Tokens, c.Pass)
		}
		defer func() { between = nil }()
		for _, enc := range []uint8{wire.EncDeflate, wire.EncFP4} {
			var sent, values int
			between = func(x []float32, w int) []float32 {
				used, b := wire.Hidden(enc, x, w)
				y := wire.HiddenOf(used, b, len(x)/w, w)
				if used != enc || y == nil {
					t.Fatalf("%d hidden states of width %d went as encoding %d, not %d, and came back as %d", len(x), w, used, enc, len(y))
				}
				sent, values = sent+len(b), values+len(x)
				return y
			}
			var kl, klMax, worst float64
			same := 0
			for i, c := range cases {
				got := run(t, parts, c.Tokens, c.Pass)
				p, q, d := logp(want[i]), logp(got), 0.0
				for j := range p {
					d += math.Exp(p[j]) * (p[j] - q[j])
					worst = max(worst, math.Abs(float64(got[j]-want[i][j])))
				}
				if kl, klMax = kl+d/float64(len(cases)), max(klMax, d); argmax(got) == argmax(want[i]) {
					same++
				}
			}
			bits := 8 * float64(sent) / float64(values)
			switch {
			case enc == wire.EncDeflate:
				t.Logf("deflate: %.1f bits a value; %d prompts", bits, len(cases))
				if worst != 0 {
					t.Errorf("deflated hidden states give other logits than raw ones, by up to %.3g", worst)
				}
			default:
				t.Logf("FP4: %.2f bits a value; over %d prompts the next token's distribution moves by %.4f nats on average and %.4f at most, "+
					"its most likely token stays in %d, and a logit moves by up to %.2f", bits, len(cases), kl, klMax, same, worst)
				if !(kl <= 0.05 && klMax <= 0.1) { // a NaN is neither
					t.Errorf("FP4 moves the next token's distribution by %.4f nats on average and %.4f at most: want at most 0.05 and 0.1", kl, klMax)
				}
			}
		}
	})
}
