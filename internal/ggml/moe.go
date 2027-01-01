//go:build ggml

package ggml

/*
#include "cgo.h"
*/
import "C"

import (
	"fmt"
	"math"
)

// experts is the routed experts' sum, as llama.cpp's build_moe_ffn computes it for qwen35moe: a softmax router, its
// nExpertUsed best experts with their probabilities renormalized to sum to 1, each a SwiGLU MLP.
func (b *builder) experts(L *layer, h tensor) tensor {
	ctx, hp := b.ctx, &b.c.hp
	K, D, T := i64(hp.nExpertUsed), h.ne[0], h.ne[1]
	logits := b.mm(L.router, h)
	if hp.inkling {
		C.ggml_prec_set_acc(logits, C.GGML_PREC_F32)
	}
	var ids, w tensor
	if L.page != nil && b.c.hostRouted() {
		// The host routes: with a bias, the picks lean to the experts on the device (SetExpertBias), and the host knows
		// which those are. At the stop it reads these logits, picks with the bias, loads what the device lacks, and
		// writes each pick's slot over the top-k's result and its weight into the layer's weights (Chunk.routed). The
		// top-k is only there to be the stop that every expert below waits for; its own picks are never used.
		C.ggml_set_output(logits) // or the allocator hands its memory on before the stop
		b.logits[L.i] = logits
		ids = C.ggml_top_k(ctx, logits, C.int(K)) // [K, T]
		C.ggml_set_name(ids, cstr(fmt.Sprintf("routed.%d", L.i)))
		b.expand(ids)
		pw := L.page.weights
		w = C.ggml_view_3d(ctx, pw, 1, K, T, pw.nb[1], pw.nb[2], 0)
	} else {
		ids, w = b.route(L, logits)
	}
	x := C.ggml_reshape_3d(ctx, h, D, 1, T)
	var gate, up tensor
	if L.gateUpExps != nil {
		gu := b.mmID(L.gateUpExps, x, ids) // [2F, K, T]: gate rows, then up rows
		f := gu.ne[0] / 2
		gate = C.ggml_view_3d(ctx, gu, f, gu.ne[1], gu.ne[2], gu.nb[1], gu.nb[2], 0)
		up = C.ggml_view_3d(ctx, gu, f, gu.ne[1], gu.ne[2], gu.nb[1], gu.nb[2], C.size_t(f)*gu.nb[0])
	} else {
		up, gate = b.mmID(L.upExps, x, ids), b.mmID(L.gateExps, x, ids)
	}
	var act tensor
	if hp.inkling {
		act = b.situ(gate, up)
	} else {
		act = C.ggml_swiglu_split(ctx, gate, up)
	}
	ex := C.ggml_mul(ctx, b.mmID(L.downExps, act, ids), w) // [D, K, T]
	b.expand(ex)
	// the views, then the adds, each expanded at once: the node order llama.cpp's build_moe_ffn gives, in which
	// ggml-metal fuses the weighted sum into one kernel
	views := make([]tensor, hp.nExpertUsed)
	for k := range views {
		views[k] = C.ggml_view_2d(ctx, ex, D, T, ex.nb[2], C.size_t(k)*ex.nb[1])
		b.expand(views[k])
	}
	sum := views[0]
	for _, v := range views[1:] {
		sum = C.ggml_add(ctx, sum, v)
		b.expand(sum)
	}
	if K == 1 {
		sum = C.ggml_cont(ctx, sum)
	}
	return sum
}

// route is the routing in the graph: the picked experts (their slots when paged) and their weights, [K, T] and
// [1, K, T].
func (b *builder) route(L *layer, logits tensor) (ids, w tensor) {
	ctx, hp := b.ctx, &b.c.hp
	E, K, T := i64(hp.nExpert), i64(hp.nExpertUsed), logits.ne[1]
	var probs, sel tensor
	if hp.inkling {
		probs = C.ggml_sigmoid(ctx, logits)
		sel = probs
		if L.expBias != nil {
			sel = C.ggml_add(ctx, probs, L.expBias)
		}
	} else {
		probs = C.ggml_soft_max(ctx, logits) // [E, T]
		sel = probs
	}
	ids = C.ggml_argsort_top_k(ctx, sel, C.int(K)) // [K, T]
	w = C.ggml_reshape_2d(ctx, C.ggml_get_rows(ctx, C.ggml_reshape_3d(ctx, probs, 1, E, T), ids), K, T)
	sum := C.ggml_sum_rows(ctx, w)
	if hp.inkling { // llama.cpp inkling2: weights / (sum + 1e-20)
		sum = C.ggml_scale_bias(ctx, sum, 1, C.float(1e-20))
	} else {
		sum = C.ggml_clamp(ctx, sum, 6.103515625e-5, C.float(math.Inf(1)))
	}
	w = C.ggml_div(ctx, w, sum)
	w = C.ggml_reshape_3d(ctx, w, 1, K, T)
	if s := hp.expScale; s != 0 && s != 1 {
		w = C.ggml_scale(ctx, w, C.float(s))
	}
	// expanded now, as llama.cpp's build_moe_ffn does: the routing ops then sit in the order ggml-metal fuses into one
	// kernel (softmax, top-k, the weights gathered and normalized)
	b.expand(w)
	if b.c.watch && !L.mtp { // the pass stops once the picks are known: see Chunk.routed
		picks := C.ggml_cont(ctx, ids)
		C.ggml_set_name(picks, cstr(fmt.Sprintf("routed.%d", L.i)))
		b.expand(picks)
		if L.page != nil { // the experts' slots on the device, which the stop has filled by the time this runs
			ids = C.ggml_reshape_2d(ctx, C.ggml_get_rows(ctx, L.page.remap, C.ggml_reshape_1d(ctx, picks, K*T)), K, T)
		}
	}
	return ids, w
}

// situ is llama.cpp's LLM_FFN_SITU: beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb).
func (b *builder) situ(gate, up tensor) tensor {
	ctx, hp := b.ctx, &b.c.hp
	act := C.ggml_scale(ctx, C.ggml_tanh(ctx, C.ggml_scale(ctx, gate, C.float(1/hp.situBeta))), C.float(hp.situBeta))
	act = C.ggml_mul(ctx, act, C.ggml_sigmoid(ctx, gate))
	up = C.ggml_scale(ctx, C.ggml_tanh(ctx, C.ggml_scale(ctx, up, C.float(1/hp.situLin))), C.float(hp.situLin))
	return C.ggml_mul(ctx, act, up)
}
