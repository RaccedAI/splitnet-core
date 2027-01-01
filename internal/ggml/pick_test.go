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
		pickRow(logits, c.resident, c.bias, nil, 0, ids, w)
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
	pickRow(logits, on(), 0, nil, 2.5, ids, w)
	if s := float64(w[0] + w[1]); math.Abs(s-2.5) > 1e-6 {
		t.Errorf("with a scale of 2.5 the weights sum to %g", s)
	}
	// Picks with next to none of the router's probability: the graph divides by at least 2^-14, so they stay small.
	far := []float32{30, 0, 0, 0}
	pickRow(far, on(1, 2), 100, nil, 0, ids, w)
	p := math.Exp(-30) / (1 + 3*math.Exp(-30)) // an expert at logit 0, as a share of the whole softmax
	if want := p / 6.103515625e-5; !reflect.DeepEqual(ids, []int32{1, 2}) || math.Abs(float64(w[0])-want) > want*1e-5 || w[0] != w[1] {
		t.Errorf("clamped: picked %v with weights %v, want [1 2] at %g each", ids, w, want)
	}
}

// Offsets steer the router: they move an expert's score itself, so which experts are picked and what they weigh, as
// if the router had scored them so. The bias still only chooses, among the scores as steered.
func TestPickRowSteered(t *testing.T) {
	nan := float32(math.NaN())
	logits := []float32{1, 3, 2, 3, 0, 2.5, nan, -1}
	off := func(set map[int]float32) []float32 {
		o := make([]float32, len(logits))
		for e, d := range set {
			o[e] = d
		}
		return o
	}
	resident := func(e int) bool { return e == 7 }
	for _, c := range []struct {
		name string
		off  []float32
		bias float32
		want []int32
	}{
		{"all zero: the router's own picks", off(nil), 0, []int32{1, 3, 5}},
		{"the best one muted: the next takes its place", off(map[int]float32{1: -100}), 0, []int32{3, 5, 2}},
		{"a boost carries an expert in, and to the front", off(map[int]float32{4: 4}), 0, []int32{4, 1, 3}},
		{"a boost too small to matter", off(map[int]float32{4: 2}), 0, []int32{1, 3, 5}},
		{"a NaN never wins, boosted or not", off(map[int]float32{6: 100}), 0, []int32{1, 3, 5}},
		{"the bias chooses among the scores as steered", off(map[int]float32{7: 3}), 1, []int32{1, 3, 7}},
	} {
		ids, w := make([]int32, 3), make([]float32, 3)
		pickRow(logits, resident, c.bias, c.off, 0, ids, w)
		if !reflect.DeepEqual(ids, c.want) {
			t.Errorf("%s: picked %v, want %v", c.name, ids, c.want)
			continue
		}
		var sum float64
		for _, e := range ids {
			sum += math.Exp(float64(logits[e] + c.off[e]))
		}
		for i, e := range ids {
			if want := math.Exp(float64(logits[e]+c.off[e])) / sum; math.Abs(float64(w[i])-want) > 1e-6 {
				t.Errorf("%s: expert %d weighs %g, want %g", c.name, e, w[i], want)
			}
		}
	}
}

func TestPickRowSigmoid(t *testing.T) {
	logits := []float32{1, 3, 2, 0}
	ids, w := make([]int32, 2), make([]float32, 2)
	pickRowSigmoid(logits, func(int) bool { return false }, 0, nil, 0, ids, w, nil)
	if !reflect.DeepEqual(ids, []int32{1, 2}) {
		t.Fatalf("picked %v, want [1 2]", ids)
	}
	p1, p2 := float64(sigmoid32(3)), float64(sigmoid32(2))
	if math.Abs(float64(w[0])-p1/(p1+p2)) > 1e-6 || math.Abs(float64(w[1])-p2/(p1+p2)) > 1e-6 {
		t.Errorf("weights %v", w)
	}
	// A short expert bias must not panic, and a bias of 1 is a mild resident nudge: a resident at 0.1 does not
	// pass a non-resident at 0.9, while a huge bias still picks only what is there.
	short := []float32{0.01}
	pickRowSigmoid(logits, func(int) bool { return false }, 0, nil, 0, ids, w, short)
	residentLow := []float32{-2.2, 2.2} // sigmoid ~0.1 and ~0.9
	on0 := func(e int) bool { return e == 0 }
	pickRowSigmoid(residentLow, on0, 1, nil, 0, ids[:1], w[:1], nil)
	if ids[0] != 1 {
		t.Errorf("bias 1 picked resident %d over a much stronger non-resident", ids[0])
	}
	pickRowSigmoid(residentLow, on0, 100, nil, 0, ids[:1], w[:1], nil)
	if ids[0] != 0 {
		t.Errorf("bias 100 picked %d, want the resident", ids[0])
	}
}
