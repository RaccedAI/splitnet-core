//go:build ggml

package ggml

/*
#include "cgo.h"
*/
import "C"

import (
	"math"
)

// layer is one decoder block: x += mixer(norm(x)); x += ffn(norm(x)). In the last layer of a cropping pass (see crop)
// the mixer still runs every row, for the session's state, but the rest runs the last row only, as in llama.cpp.
func (b *builder) layer(i int, x tensor, last bool) tensor {
	ctx, L := b.ctx, &b.c.layers[i]
	cur := b.norm(x, L.attnNorm)
	if L.recurrent {
		cur = b.deltaNet(i, L, cur)
	} else {
		cur = b.attention(i, L, cur)
	}
	if last && b.crop {
		last := func(t tensor) tensor { return C.ggml_view_2d(ctx, t, t.ne[0], 1, t.nb[1], C.size_t(b.T-1)*t.nb[1]) }
		cur, x = last(cur), last(x)
	}
	x = C.ggml_add(ctx, cur, x)
	return C.ggml_add(ctx, b.ffn(L, b.norm(x, L.postNorm)), x)
}

// ffn is the dense SwiGLU MLP, or the routed experts plus the shared expert scaled by its sigmoid gate.
func (b *builder) ffn(L *layer, h tensor) tensor {
	ctx := b.ctx
	out := C.ggml_mul_mat(ctx, L.ffnDown, C.ggml_swiglu_split(ctx, C.ggml_mul_mat(ctx, L.ffnGate, h), C.ggml_mul_mat(ctx, L.ffnUp, h)))
	if L.router != nil { // that was the shared expert
		out = C.ggml_add(ctx, b.experts(L, h), C.ggml_mul(ctx, out, C.ggml_sigmoid(ctx, C.ggml_mul_mat(ctx, L.shGate, h))))
	}
	return out
}

// attention is gated full attention: the query projection carries a sigmoid gate per head, q and k are normalized
// and rotated (M-RoPE), and each lane's new keys and values are appended to its session's cache, which the lane then
// attends over with ggml's flash attention, as llama.cpp's build_attn_mha does with -fa on: no tensor of scores, and
// on a sparse layer the kernels may gather only the rows a token's mask keeps (ggml-metal does; ggml-cuda for a pass of
// up to four rows over a cache of twice the selection or more, 4096 rows at least).
func (b *builder) attention(i int, L *layer, cur tensor) tensor {
	ctx, hp, T := b.ctx, &b.c.hp, b.T
	hd, H, KV := hp.headDim, hp.nHead, hp.nHeadKV
	var idxK, idxQ tensor // sparse attention's indexer keys and queries
	if L.qsa {
		idxK, idxQ = b.indexer(L, cur)
	}
	qg := C.ggml_mul_mat(ctx, L.q, cur) // per head: query, then gate
	es := C.size_t(C.ggml_element_size(qg))
	q := b.norm(C.ggml_view_3d(ctx, qg, i64(hd), i64(H), i64(T), es*C.size_t(2*hd), es*C.size_t(2*hd*H), 0), L.qNorm)
	gate := C.ggml_cont_2d(ctx, C.ggml_view_3d(ctx, qg, i64(hd), i64(H), i64(T), es*C.size_t(2*hd), es*C.size_t(2*hd*H), es*C.size_t(hd)), i64(hd*H), i64(T))
	k := b.norm(C.ggml_reshape_3d(ctx, C.ggml_mul_mat(ctx, L.k, cur), i64(hd), i64(KV), i64(T)), L.kNorm)
	v := C.ggml_reshape_3d(ctx, C.ggml_mul_mat(ctx, L.v, cur), i64(hd), i64(KV), i64(T))
	q, k = b.rope(q), b.rope(k)

	var outs []tensor
	for _, ln := range b.lanes {
		mask := ln.mask
		if L.qsa {
			mask = b.sparseMask(i, L, ln, idxK, idxQ)
		}
		ql, kl, vl, Tl := b.cols(q, ln, 2), b.cols(k, ln, 2), b.cols(v, ln, 2), i64(ln.T)
		kc, vc := ln.S.k[i], ln.S.v[i]
		b.setRows(kc, kl, ln.rows)
		b.setRows(vc, vl, ln.rows)
		n := i64(ln.n)
		keys := C.ggml_permute(ctx, C.ggml_view_3d(ctx, kc, i64(hd), i64(KV), n, kc.nb[1], kc.nb[2], 0), 0, 2, 1, 3) // [hd, n, KV]
		vals := C.ggml_permute(ctx, C.ggml_view_3d(ctx, vc, i64(hd), i64(KV), n, vc.nb[1], vc.nb[2], 0), 0, 2, 1, 3) // [hd, n, KV]
		o := C.ggml_flash_attn_ext(ctx, C.ggml_permute(ctx, ql, 0, 2, 1, 3), keys, vals, mask, C.float(1/math.Sqrt(float64(hd))), 0, 0)
		if L.qsa { // llama.cpp says it for a session that still attends densely too: the causal mask keeps no more either
			C.ggml_flash_attn_ext_set_n_kv_max(o, C.int32_t(b.c.selRows(ln.pos+ln.T)))
		}
		C.ggml_prec_set_acc(o, C.GGML_PREC_F32)
		outs = append(outs, C.ggml_reshape_2d(ctx, o, i64(hd*H), Tl)) // from [hd, H, Tl]
	}
	return C.ggml_mul_mat(ctx, L.o, C.ggml_mul(ctx, b.cat(outs, 1), C.ggml_sigmoid(ctx, gate)))
}

func (b *builder) rope(t tensor) tensor { return b.ropeAt(t, b.pos) }

// ropeAt rotates t's rows (M-RoPE) by the positions in pos, four sections of t.ne[2] each.
func (b *builder) ropeAt(t, pos tensor) tensor {
	hp := &b.c.hp
	return C.ggml_rope_multi(b.ctx, t, pos, nil, C.int(hp.nRot), &hp.sections[0], C.GGML_ROPE_TYPE_IMROPE, C.int(hp.nCtxOrig),
		C.float(hp.ropeBase), 1, 0, 1, 32, 1)
}

// deltaNet is the gated delta net mixer: a causal conv over q, k and v (its last convK-1 inputs kept in the session),
// then the delta rule over the session's state, then a norm gated by z. The conv and the delta rule run lane by lane.
//
// A lane with a mark inside the pass (lane.mk) leaves the mark what a pass that ended there would leave the session:
// the conv's inputs before that row, and the rule's state after it. ggml's rule returns the state after its last row
// only (of the states before, which its K asks for, its kernels promise none once a pass has more rows than K), so
// the rule runs in two parts, the second from the mark's copy of the first's state.
func (b *builder) deltaNet(i int, L *layer, cur tensor) tensor {
	ctx, hp, T := b.ctx, &b.c.hp, b.T
	sK, hK, sV, hV, cd := hp.sK, hp.hK, hp.sV, hp.hV, hp.convDim()
	var qkv, z, beta, alpha tensor // [cd, T], [sV*hV, T], [1, hV, T, 1], [hV, T]
	if L.qkvz != nil {             // one matmul, then the qkv rows and the z rows, as llama.cpp's build_qkvz
		qkvz := C.ggml_mul_mat(ctx, L.qkvz, cur)
		qkv = C.ggml_view_2d(ctx, qkvz, i64(cd), i64(T), qkvz.nb[1], 0)
		z = C.ggml_view_2d(ctx, qkvz, i64(sV*hV), i64(T), qkvz.nb[1], C.ggml_row_size(qkvz._type, i64(cd)))
	} else {
		qkv, z = C.ggml_mul_mat(ctx, L.qkv, cur), C.ggml_mul_mat(ctx, L.z, cur)
	}
	if L.betaAlpha != nil { // one matmul, then the beta rows and the alpha rows
		ba := C.ggml_mul_mat(ctx, L.betaAlpha, cur)
		es := C.size_t(C.ggml_element_size(ba))
		beta = C.ggml_view_4d(ctx, ba, 1, i64(hV), i64(T), 1, es, ba.nb[1], ba.nb[1]*C.size_t(T), 0)
		alpha = C.ggml_view_2d(ctx, ba, i64(hV), i64(T), ba.nb[1], es*C.size_t(hV))
	} else {
		beta = C.ggml_reshape_4d(ctx, C.ggml_mul_mat(ctx, L.beta, cur), 1, i64(hV), i64(T), 1)
		alpha = C.ggml_mul_mat(ctx, L.alpha, cur)
	}
	beta = C.ggml_sigmoid(ctx, beta)
	g := C.ggml_mul(ctx, C.ggml_softplus(ctx, C.ggml_add(ctx, alpha, L.dt)), L.a) // -exp(A_log) * softplus
	g = C.ggml_reshape_4d(ctx, g, 1, i64(hV), i64(T), 1)

	var outs []tensor
	for _, ln := range b.lanes {
		s, Tl := ln.S, ln.T
		in := C.ggml_concat(ctx, C.ggml_reshape_3d(ctx, s.conv[i], i64(hp.convK-1), i64(cd), 1), C.ggml_transpose(ctx, b.cols(qkv, ln, 1)), 0) // [convK-1+Tl, cd, 1]
		// past is the conv's history once it has taken rows of the lane's
		past := func(rows int) tensor {
			return C.ggml_view_3d(ctx, in, i64(hp.convK-1), i64(cd), 1, in.nb[1], in.nb[2], C.ggml_row_size(in._type, i64(rows)))
		}
		b.expand(C.ggml_cpy(ctx, past(Tl), s.conv[i]))
		conv := C.ggml_silu(ctx, C.ggml_ssm_conv(ctx, in, L.conv)) // [cd, Tl, 1]
		es, row := C.size_t(C.ggml_element_size(conv)), conv.nb[1]
		q := b.l2(C.ggml_view_4d(ctx, conv, i64(sK), i64(hK), i64(Tl), 1, es*C.size_t(sK), row, row*C.size_t(Tl), 0))
		k := b.l2(C.ggml_view_4d(ctx, conv, i64(sK), i64(hK), i64(Tl), 1, es*C.size_t(sK), row, row*C.size_t(Tl), es*C.size_t(sK*hK)))
		v := C.ggml_view_4d(ctx, conv, i64(sV), i64(hV), i64(Tl), 1, es*C.size_t(sV), row, row*C.size_t(Tl), es*C.size_t(2*sK*hK))
		gl, bl := b.cols(g, ln, 2), b.cols(beta, ln, 2)
		// rule runs the delta rule from state over the lane's rows [t0, t0+n): their outputs, and the state after them
		rule := func(t0, n int, state tensor) (out, after tensor) {
			rows := func(t tensor) tensor { // whose third dimension counts the lane's rows
				if n == Tl {
					return t
				}
				return C.ggml_view_4d(ctx, t, t.ne[0], t.ne[1], i64(n), 1, t.nb[1], t.nb[2], t.nb[2]*C.size_t(n), C.size_t(t0)*t.nb[2])
			}
			res := C.ggml_gated_delta_net(ctx, rows(q), rows(k), rows(v), rows(gl), rows(bl), state, 1)
			rs := C.size_t(C.ggml_element_size(res))
			out = C.ggml_view_4d(ctx, res, i64(sV), i64(hV), i64(n), 1, rs*C.size_t(sV), rs*C.size_t(sV*hV), rs*C.size_t(sV*hV*n), 0)
			after = C.ggml_view_4d(ctx, res, i64(sV), i64(sV), i64(hV), 1, rs*C.size_t(sV), rs*C.size_t(sV*sV), rs*C.size_t(sV*sV*hV), rs*C.size_t(sV*hV*n))
			return out, after
		}
		// A state is kept flat: the shape in which ggml-metal lets the delta-net kernel write it there itself, skipping
		// the copy. The kernel then writes it nowhere else, so whoever goes on from a state reads the copy.
		keep := func(after, to tensor) tensor {
			kept := C.ggml_cpy(ctx, after, C.ggml_reshape_4d(ctx, to, i64(sV*sV*hV), 1, 1, 1))
			b.expand(kept)
			return C.ggml_reshape_4d(ctx, kept, i64(sV), i64(sV), i64(hV), 1)
		}
		state, t0 := C.ggml_reshape_4d(ctx, s.ssm[i], i64(sV), i64(sV), i64(hV), 1), 0
		if m := ln.mk; m != nil {
			b.expand(C.ggml_cpy(ctx, past(ln.MarkAt), m.conv[i]))
			out, after := rule(0, ln.MarkAt, state)
			outs = append(outs, out)
			state, t0 = keep(after, m.ssm[i]), ln.MarkAt
		}
		out, after := rule(t0, Tl-t0, state)
		outs = append(outs, out)
		keep(after, s.ssm[i])
	}
	out := b.cat(outs, 2) // [sV, hV, T, 1]

	zs := C.size_t(C.ggml_element_size(z))
	zv := C.ggml_view_4d(ctx, z, i64(sV), i64(hV), i64(T), 1, zs*C.size_t(sV), z.nb[1], z.nb[1]*C.size_t(T), 0)
	gate := C.ggml_silu(ctx, zv)
	if hp.gateSigmoid {
		gate = C.ggml_sigmoid(ctx, zv)
	}
	o := C.ggml_mul(ctx, b.norm(out, L.norm), gate)
	return C.ggml_mul_mat(ctx, L.out, C.ggml_reshape_2d(ctx, o, i64(sV*hV), i64(T)))
}
