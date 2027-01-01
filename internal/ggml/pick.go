package ggml

import "math"

// pickRow routes one token on the host: of the router's logits it takes the len(ids) experts with the largest logit
// plus bias, the bias counting for the experts on the device only (resident), and writes them to ids in falling order
// of their own logit. On equal scores the larger logit wins, then the lower id; a NaN logit never wins. The weights w
// are the router's own probabilities of the picked, over their sum, as the graph computes them without a bias: the
// sum counts as no less than 2^-14, and scale multiplies the result unless it is 0 or 1.
//
// off, when not nil, steers the router: off[e] is added to expert e's logit before anything else, so it moves both
// which experts are picked and what they weigh, as if the router had scored them so. The bias only chooses.
func pickRow(logits []float32, resident func(e int) bool, bias float32, off []float32, scale float32, ids []int32, w []float32) {
	at := func(e int) float32 { // expert e's logit as steered
		l := logits[e]
		if l != l {
			return -math.MaxFloat32
		}
		if off != nil {
			l += off[e]
		}
		return l
	}
	k := len(ids)
	top := make([]cand, 0, k)
	best := float32(-math.MaxFloat32) // the largest logit of all, for the weights
	for e := range logits {
		l := at(e)
		best = max(best, l)
		c := cand{l, l, int32(e)}
		if bias != 0 && resident(e) {
			c.key += bias
		}
		top = insertTop(top, c, k)
	}
	// by their own logit now: the bias chooses the experts, not their order or weights
	for i := 1; i < len(top); i++ {
		for j := i; j > 0 && (top[j].tie > top[j-1].tie || top[j].tie == top[j-1].tie && top[j].id < top[j-1].id); j-- {
			top[j], top[j-1] = top[j-1], top[j]
		}
	}
	var sum float64
	for i, c := range top {
		ids[i] = c.id
		p := math.Exp(float64(c.tie - best))
		w[i] = float32(p) // for now: its share of the whole softmax, times that softmax's sum
		sum += p
	}
	// The graph divides each probability by max(their sum, 2^-14). As shares of the whole softmax, whose sum z is at
	// most len(logits) here, the picked can only fall below that when sum/len(logits) does: only then is z needed.
	const floor = 6.103515625e-5
	div := sum
	if sum < floor*float64(len(logits)) {
		var z float64
		for e, l := range logits {
			if l == l {
				z += math.Exp(float64(at(e) - best))
			}
		}
		div = max(sum, floor*z)
	}
	if scale == 0 {
		scale = 1
	}
	for i := range top {
		w[i] = float32(float64(w[i]) / div * float64(scale))
	}
}

func sigmoid32(x float32) float32 {
	return float32(1 / (1 + math.Exp(-float64(x))))
}

// pickRowSigmoid is pickRow for Inkling-2's sigmoid router: selection uses sigmoid plus the model's expert bias, and
// the host bias leans in log-probability space, as Qwen's does on logits. A short expBias is ignored past its end.
func pickRowSigmoid(logits []float32, resident func(e int) bool, bias float32, off []float32, scale float32, ids []int32, w []float32, expBias []float32) {
	k := len(ids)
	top := make([]cand, 0, k)
	for e, l := range logits {
		if off != nil {
			l += off[e]
		}
		p := float32(0)
		if l == l {
			p = sigmoid32(l)
		}
		sel := p
		if expBias != nil && e < len(expBias) {
			sel += expBias[e]
		}
		key := sel
		if bias != 0 && resident(e) && sel > 0 {
			// -expert-bias is a log-probability nudge: a resident is picked in place of another when its score is
			// at least exp(-bias) of the other's, as SetExpertBias documents. Adding bias to the sigmoid itself
			// would pin every pick to whatever is already on the GPU.
			key = sel * float32(math.Exp(float64(bias)))
		}
		top = insertTop(top, cand{key, p, int32(e)}, k)
	}
	var sum float64
	for i, c := range top {
		ids[i], w[i] = c.id, c.tie
		sum += float64(c.tie)
	}
	sum += 1e-20 // llama.cpp inkling2: weights / (sum + 1e-20)
	if scale == 0 {
		scale = 1
	}
	for i := range top {
		w[i] = float32(float64(w[i]) / sum * float64(scale))
	}
}

type cand struct {
	key, tie float32
	id       int32
}

func better(a, b cand) bool {
	switch {
	case a.key != b.key:
		return a.key > b.key
	case a.tie != b.tie:
		return a.tie > b.tie
	}
	return a.id < b.id
}

func insertTop(top []cand, c cand, k int) []cand {
	if len(top) == k && !better(c, top[k-1]) {
		return top
	}
	if len(top) < k {
		top = append(top, c)
	} else {
		top[k-1] = c
	}
	for i := len(top) - 1; i > 0 && better(top[i], top[i-1]); i-- {
		top[i], top[i-1] = top[i-1], top[i]
	}
	return top
}
