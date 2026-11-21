package ggml

import (
	"math"
	"reflect"
	"testing"
)

func TestPickRow(t *testing.T) {
	nan := float32(math.NaN())
	on := func(set ...int) func(int) bool {
		return func(e int) bool {
			for _, x := range set {
				if x == e {
					return true
				}
			}
			return false
		}
	}
	logits := []float32{1, 3, 2, 3, 0, 2.5, nan, -1}
	cases := []struct {
		name     string
		resident func(int) bool
		bias     float32
		want     []int32
	}{
		{"no bias: the best three, ties to the lower id", on(), 0, []int32{1, 3, 5}},
		{"a bias too small to matter", on(4, 7), 0.4, []int32{1, 3, 5}},
		{"a resident passes a better one, and keeps its own place", on(2), 0.6, []int32{1, 3, 2}},
		{"equal scores: the larger logit wins", on(2), 0.5, []int32{1, 3, 5}},
		{"a huge bias picks only what is there, by logit", on(0, 4, 7), 100, []int32{0, 4, 7}},
		{"fewer residents than picks: the rest by logit", on(7), 100, []int32{1, 3, 7}},
		{"NaN never wins, biased or not", on(6), 100, []int32{1, 3, 5}},
	}
	for _, c := range cases {
		ids, w := make([]int32, 3), make([]float32, 3)
		pickRow(logits, c.resident, c.bias, 0, ids, w)
		if !reflect.DeepEqual(ids, c.want) {
			t.Errorf("%s: picked %v, want %v", c.name, ids, c.want)
			continue
		}
		// the weights are the router's probabilities of the picked over their sum
		var sum, wsum float64
		for _, e := range ids {
			sum += math.Exp(float64(logits[e]))
		}
		for i, e := range ids {
			if want := math.Exp(float64(logits[e])) / sum; math.Abs(float64(w[i])-want) > 1e-6 {
				t.Errorf("%s: expert %d weighs %g, want %g", c.name, e, w[i], want)
			}
			wsum += float64(w[i])
		}
		if math.Abs(wsum-1) > 1e-6 {
			t.Errorf("%s: the weights sum to %g", c.name, wsum)
		}
	}
	ids, w := make([]int32, 2), make([]float32, 2)
	pickRow(logits, on(), 0, 2.5, ids, w)
	if s := float64(w[0] + w[1]); math.Abs(s-2.5) > 1e-6 {
		t.Errorf("with a scale of 2.5 the weights sum to %g", s)
	}
	// Picks with next to none of the router's probability: the graph divides by at least 2^-14, so they stay small.
	far := []float32{30, 0, 0, 0}
	pickRow(far, on(1, 2), 100, 0, ids, w)
	p := math.Exp(-30) / (1 + 3*math.Exp(-30)) // an expert at logit 0, as a share of the whole softmax
	if want := p / 6.103515625e-5; !reflect.DeepEqual(ids, []int32{1, 2}) || math.Abs(float64(w[0])-want) > want*1e-5 || w[0] != w[1] {
		t.Errorf("clamped: picked %v with weights %v, want [1 2] at %g each", ids, w, want)
	}
}
