// Package sample picks the next token from the head's candidates. The draw of step k depends only on (seed, k), so a
// head that takes a session over at step k continues the sequence another one started.
package sample

import (
	"math"
	"math/rand/v2"
	"sort"
)

// MaxTopK is the most candidates a head takes from the device per row; a larger top_k means the full logits.
const MaxTopK = 256

// Cand is one candidate next token: a vocab id and its logit.
type Cand struct {
	ID    int32
	Logit float32
}

// Want is how many candidates the head should take from the device: one for greedy, top_k when it is small enough,
// else 0 (the full logits, cut by TopK).
func Want(temp float32, topK int) int {
	switch {
	case temp <= 0:
		return 1
	case topK > 0 && topK <= MaxTopK:
		return topK
	}
	return 0
}

// Pick draws the next token from the candidates (descending logit): greedy when temp <= 0, else a softmax over them
// with the temperature, cut to the top-p mass, drawn with the randomness of (seed, step).
func Pick(cands []Cand, temp, topP float32, seed int64, step int) int32 {
	if temp <= 0 || len(cands) == 1 {
		return cands[0].ID
	}
	probs := make([]float64, len(cands))
	var sum float64
	for i, c := range cands {
		probs[i] = math.Exp(float64((c.Logit - cands[0].Logit) / temp))
		sum += probs[i]
	}
	if topP > 0 && topP < 1 {
		var cum float64
		cut := len(cands)
		for i, p := range probs {
			cum += p / sum
			if cum >= float64(topP) {
				cut = i + 1
				break
			}
		}
		cands, probs = cands[:cut], probs[:cut]
		sum = 0
		for _, p := range probs {
			sum += p
		}
	}
	r := rand.New(rand.NewPCG(uint64(seed), uint64(step))).Float64() * sum
	for i, p := range probs {
		r -= p
		if r <= 0 {
			return cands[i].ID
		}
	}
	return cands[len(cands)-1].ID
}

// TopK returns the k largest logits among ids below maxToken (all when maxToken <= 0) as candidates, descending,
// ties to the lower id; k <= 0 means all of them. NaN never wins.
func TopK(logits []float32, k int, maxToken int32) []Cand {
	n := len(logits)
	if maxToken > 0 && int(maxToken) < n {
		n = int(maxToken)
	}
	idx := make([]int, 0, n)
	for i := 0; i < n; i++ {
		if v := logits[i]; v == v {
			idx = append(idx, i)
		}
	}
	sort.SliceStable(idx, func(a, b int) bool { return logits[idx[a]] > logits[idx[b]] }) // stable: ties keep the lower id
	if k > 0 && k < len(idx) {
		idx = idx[:k]
	}
	out := make([]Cand, len(idx))
	for i, id := range idx {
		out[i] = Cand{ID: int32(id), Logit: logits[id]}
	}
	return out
}
