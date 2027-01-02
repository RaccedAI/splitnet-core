//go:build ggml

package ggml

// inkling2 (Inkling-2-Small) and inkling2_loop (Inkling-2-Mini), following llama.cpp's src/models/inkling2.cpp and
// inkling2-loop.cpp: short convolutions, relative-position bias and attention sinks, no RoPE, AttnRes mixes over
// depth, SiTU experts with a sigmoid router, and on Mini a loop core whose later passes mix messages from the last.

/*
#include "cgo.h"
*/
import "C"

import (
	"math"
	"slices"
)

func (hp *hparams) nBlocks() int { return hp.visits() / hp.attnRes }

// visitsBefore is how many layer visits run before physical layer layer0. A Mini chunk that starts in the coda
// has already run the prelude and every core pass.
func (hp *hparams) visitsBefore(layer0 int) int {
	if layer0 <= 0 {
		return 0
	}
	if hp.loopCount == 0 || layer0 <= hp.loopStart {
		return layer0
	}
	return hp.loopStart + hp.loopCount*(hp.loopEnd-hp.loopStart) + (layer0 - hp.loopEnd)
}

func (hp *hparams) liveBlocks(layer0 int) int {
	v := hp.visitsBefore(layer0)
	if v <= 0 {
		return 0
	}
	return (v-1)/hp.attnRes + 1
}

func (bd *binder) inkling(hp *hparams, il int, L layer, p string) layer {
	get, opt := bd.get, bd.opt
	L.swa = hp.swa[il]
	L.q, L.k, L.v, L.o = get(p+"attn_q.weight"), get(p+"attn_k.weight"), get(p+"attn_v.weight"), get(p+"attn_output.weight")
	L.attnGate = get(p + "attn_gate.weight")
	L.qClip, L.sinkProj = get(p+"attn_q_clip.weight"), get(p+"attn_sink_proj.weight")
	L.rel, L.relBias, L.relClip = get(p+"attn_rel.weight"), get(p+"attn_rel_bias.weight"), get(p+"attn_rel_clip.weight")
	L.kConv, L.vConv = get(p+"attn_k_conv.weight"), get(p+"attn_v_conv.weight")
	L.postConv, L.ffnConv = get(p+"attn_post_conv.weight"), get(p+"ffn_post_conv.weight")
	if L.swa {
		L.attnNorm = get(p + "attn_norm.weight")
	} else {
		L.qInp, L.kInp, L.vInp = get(p+"attn_q_inp_norm.weight"), get(p+"attn_k_inp_norm.weight"), get(p+"attn_v_inp_norm.weight")
		L.kConvProj, L.vConvProj = get(p+"attn_k_conv_proj.weight"), get(p+"attn_v_conv_proj.weight")
	}
	if il > 0 {
		L.attnResQ = get(p + "attn_res_query.weight")
	}
	L.ffnResQ, L.ffnNorm = get(p+"ffn_res_query.weight"), get(p+"ffn_norm.weight")
	L.router, L.downExps = get(p+"ffn_gate_inp.weight"), get(p+"ffn_down_exps.weight")
	L.gateUpExps = get(p + "ffn_gate_up_exps.weight")
	L.expBias = opt(p + "exp_probs_b.bias")
	if hp.loopCount > 0 && il >= hp.loopStart && il < hp.loopEnd {
		L.msgQuery = get(p + "loop_msg_query.weight")
		for i, name := range []string{"q", "k", "v", "ffn"} {
			L.ctrlDown[i] = get(p + "loop_" + name + "_ctrl_down.weight")
			L.ctrlGain[i] = get(p + "loop_" + name + "_ctrl_gain.weight")
			L.ctrlForget[i] = get(p + "loop_" + name + "_ctrl_forget.weight")
		}
	}
	return L
}

func (b *builder) buildInkling2(x tensor) tensor {
	c, hp := b.c, &b.c.hp
	var cur tensor
	var blocks []tensor
	if c.HasEmbed() {
		cur = b.norm(x, c.tokNorm)
	} else {
		cur, blocks = b.unpackAttnRes(x)
	}
	b.noteTap(hp.visitsBefore(c.Layer0), cur)
	holdsCore := hp.loopCount > 0 && c.Layer0 <= hp.loopStart && c.Layer1 >= hp.loopEnd
	if !holdsCore {
		for i := range c.layers {
			cur, blocks = b.inklingLayer(i, cur, blocks, nil)
			b.noteTap(hp.visitsBefore(c.Layer0)+i+1, cur)
		}
	} else {
		visit := 0
		run := func(messages tensor) {
			cur, blocks = b.inklingLayer(visit, cur, blocks, messages)
			visit++
			b.noteTap(hp.visitsBefore(c.Layer0)+visit, cur)
		}
		for il := c.Layer0; il < hp.loopStart; il++ {
			run(nil)
		}
		prelude, preludeBlocks := cur, append([]tensor(nil), blocks...)
		nCore := hp.loopEnd - hp.loopStart
		for pass := 0; pass < hp.loopCount; pass++ {
			var bank []tensor
			var bankOut tensor
			if pass > 0 {
				bank = append([]tensor(nil), blocks[len(preludeBlocks)+1:]...)
				bankOut = cur
				cur, blocks = prelude, append([]tensor(nil), preludeBlocks...)
			}
			for i := 0; i < nCore; i++ {
				var messages tensor
				if pass > 0 {
					messages = b.attnResMix(bank, bankOut, c.layers[visit].msgQuery)
				}
				run(messages)
			}
		}
		for visit < len(c.layers) {
			run(nil)
		}
	}
	if b.want == 0 {
		return nil
	}
	if !b.head {
		return b.packHop(b.packAttnRes(cur, blocks))
	}
	cur = b.mixQuery(b.attnResMix(blocks, cur, c.resQ), 0)
	cur = b.norm(cur, c.norm)
	b.noteTap(hp.visits(), cur)
	if b.c.dspark != nil {
		b.injectDSpark()
	}
	cur = b.mm(c.output, b.wanted(cur, 1))
	C.ggml_prec_set_acc(cur, C.GGML_PREC_F32)
	if hp.logitCap != 0 {
		cur = C.ggml_scale(b.ctx, C.ggml_tanh(b.ctx, C.ggml_scale(b.ctx, cur, C.float(1/hp.logitCap))), C.float(hp.logitCap))
	}
	if int(cur.ne[0]) > hp.vocab {
		cur = C.ggml_cont(b.ctx, C.ggml_view_2d(b.ctx, cur, i64(hp.vocab), cur.ne[1], cur.nb[1], 0))
	}
	return cur
}

func (b *builder) unpackAttnRes(x tensor) (tensor, []tensor) {
	hp, T := &b.c.hp, i64(b.T)
	D := i64(hp.embd)
	live := hp.liveBlocks(b.c.Layer0)
	cur := C.ggml_cont(b.ctx, C.ggml_view_2d(b.ctx, x, D, T, x.nb[1], 0))
	blocks := make([]tensor, live)
	for i := range blocks {
		blocks[i] = C.ggml_cont(b.ctx, C.ggml_view_2d(b.ctx, x, D, T, x.nb[1], C.size_t(i+1)*C.size_t(D)*x.nb[0]))
	}
	return cur, blocks
}

// noteTap records cur as the residual of visit v, when this chunk captures that tap.
func (b *builder) noteTap(v int, cur tensor) {
	if i := slices.Index(b.c.taps, v); i >= 0 {
		if b.tap == nil {
			b.tap = make([]tensor, len(b.c.taps))
		}
		b.tap[i] = C.ggml_cont(b.ctx, cur)
	}
}

// packHop appends the tap rows this chunk holds to the packed residual.
func (b *builder) packHop(h tensor) tensor {
	if len(b.c.taps) == 0 {
		return h
	}
	parts := []tensor{h}
	D, T := i64(b.c.hp.embd), i64(b.T)
	for i := range b.c.taps {
		if b.tap != nil && b.tap[i] != nil {
			parts = append(parts, b.wanted(b.tap[i], 1))
			continue
		}
		if b.xin != nil { // a tap an earlier chunk already filled
			off := C.size_t(b.c.Hidden()+i*b.c.hp.embd) * b.xin.nb[0]
			parts = append(parts, C.ggml_cont(b.ctx, C.ggml_view_2d(b.ctx, b.xin, D, T, b.xin.nb[1], off)))
			continue
		}
		parts = append(parts, C.ggml_scale(b.ctx, C.ggml_view_2d(b.ctx, h, D, T, h.nb[1], 0), 0))
	}
	return C.ggml_reshape_2d(b.ctx, b.cat(parts, 0), i64(b.c.Hop()), T)
}

func (b *builder) packAttnRes(cur tensor, blocks []tensor) tensor {
	hp, T := &b.c.hp, i64(b.T)
	D, n := i64(hp.embd), hp.nBlocks()
	parts := make([]tensor, 0, 1+n)
	parts = append(parts, cur)
	parts = append(parts, blocks...)
	for len(parts) < 1+n {
		parts = append(parts, C.ggml_scale(b.ctx, cur, 0))
	}
	return C.ggml_reshape_2d(b.ctx, b.cat(parts, 0), D*i64(1+n), T)
}

func (b *builder) inklingLayer(i int, cur tensor, blocks []tensor, messages tensor) (tensor, []tensor) {
	L, hp := &b.c.layers[i], &b.c.hp
	inpSA := cur
	qIn, kIn, vIn := cur, cur, cur
	if L.attnResQ != nil {
		mixed := b.attnResMix(blocks, cur, L.attnResQ)
		qIn = b.mixQuery(mixed, 0)
		if L.swa {
			kIn, vIn = qIn, qIn
		} else {
			kIn, vIn = b.mixQuery(mixed, 1), b.mixQuery(mixed, 2)
		}
	}
	var msgN tensor
	if messages != nil {
		msgN = C.ggml_rms_norm(b.ctx, messages, 1e-6)
		qIn = b.loopControl(qIn, b.mixQuery(messages, 0), b.mixQuery(msgN, 0), L, 0)
		kIn = b.loopControl(kIn, b.mixQuery(messages, 1), b.mixQuery(msgN, 1), L, 1)
		vIn = b.loopControl(vIn, b.mixQuery(messages, 2), b.mixQuery(msgN, 2), L, 2)
	}
	if L.swa && messages != nil {
		qIn, kIn, vIn = b.norm(qIn, L.attnNorm), b.norm(kIn, L.attnNorm), b.norm(vIn, L.attnNorm)
	} else if L.swa {
		qIn = b.norm(qIn, L.attnNorm)
		kIn, vIn = qIn, qIn
	} else {
		qIn, kIn, vIn = b.norm(qIn, L.qInp), b.norm(kIn, L.kInp), b.norm(vIn, L.vInp)
	}
	attn := b.inklingAttn(i, L, qIn, kIn, vIn)
	if L.phys%hp.attnRes == 0 {
		blocks = append(blocks, inpSA)
		cur = attn
	} else {
		cur = C.ggml_add(b.ctx, inpSA, attn)
	}
	ffnIn := cur
	h := b.mixQuery(b.attnResMix(blocks, cur, L.ffnResQ), 0)
	if messages != nil {
		h = b.loopControl(h, b.mixQuery(messages, 3), b.mixQuery(msgN, 3), L, 3)
	}
	h = b.norm(h, L.ffnNorm)
	h = b.experts(L, h)
	h = b.shortConv(h, L.ffnConv, nil, i, 2*hp.headDim*hp.nHeadKV+hp.embd)
	return C.ggml_add(b.ctx, ffnIn, h), blocks
}

// loopControl mixes a cross-pass message into a looped layer input: (1-forget)*cur + gain*message.
func (b *builder) loopControl(cur, message, messageNorm tensor, L *layer, ctrl int) tensor {
	curNorm := C.ggml_rms_norm(b.ctx, cur, 1e-6)
	gate := C.ggml_concat(b.ctx, curNorm, messageNorm, 0)
	gate = b.mm(L.ctrlDown[ctrl], gate)
	gain := C.ggml_tanh(b.ctx, b.mm(L.ctrlGain[ctrl], gate))
	forget := C.ggml_tanh(b.ctx, b.mm(L.ctrlForget[ctrl], gate))
	return C.ggml_add(b.ctx, C.ggml_sub(b.ctx, cur, C.ggml_mul(b.ctx, forget, cur)), C.ggml_mul(b.ctx, gain, message))
}

func (b *builder) inklingAttn(i int, L *layer, qIn, kIn, vIn tensor) tensor {
	ctx, hp, T := b.ctx, &b.c.hp, b.T
	hd, H, KV := hp.headDim, hp.nHead, hp.nHeadKV
	k := b.shortConv(b.mm(L.k, kIn), L.kConv, dynConv(b, L.kConvProj, kIn), i, 0)
	v := b.shortConv(b.mm(L.v, vIn), L.vConv, dynConv(b, L.vConvProj, vIn), i, hd*KV)
	q := b.clip(C.ggml_reshape_3d(ctx, b.mm(L.q, qIn), i64(hd), i64(H), i64(T)), L.qClip, hp.qkClip)
	k = b.clip(C.ggml_reshape_3d(ctx, k, i64(hd), i64(KV), i64(T)), nil, hp.qkClip)
	v = C.ggml_rms_norm(ctx, C.ggml_reshape_3d(ctx, v, i64(hd), i64(KV), i64(T)), C.float(hp.eps))
	r := b.clip(C.ggml_reshape_3d(ctx, b.mm(L.rel, qIn), i64(hp.nRel), i64(H), i64(T)), L.relClip, hp.relClip)
	if !L.swa {
		q = C.ggml_mul(ctx, q, b.tau)
		r = C.ggml_mul(ctx, r, b.tau)
	}
	sinks := C.ggml_reshape_3d(ctx, b.mm(L.sinkProj, qIn), 1, i64(H), i64(T))
	biasTbl := C.ggml_pad(ctx, L.relBias, 0, 1, 0, 0)
	bias := b.mm(biasTbl, C.ggml_reshape_2d(ctx, C.ggml_cont(ctx, r), i64(hp.nRel), i64(H*T)))
	bias = C.ggml_reshape_3d(ctx, bias, bias.ne[0], i64(H), i64(T))
	// ggml 1.4.0 FA reads sinks[head] only, so per-query sinks go into the bias and FA gets zeros
	bias = C.ggml_sub(ctx, bias, sinks)
	sinks = C.ggml_scale(ctx, sinks, 0)

	var outs []tensor
	for _, g := range b.groups {
		for _, ln := range g.lanes {
			Tl := i64(ln.T)
			ql := C.ggml_view_3d(ctx, q, i64(hd), i64(H), Tl, q.nb[1], q.nb[2], C.size_t(ln.t0)*q.nb[2])
			kl := C.ggml_view_3d(ctx, k, i64(hd), i64(KV), Tl, k.nb[1], k.nb[2], C.size_t(ln.t0)*k.nb[2])
			vl := C.ggml_view_3d(ctx, v, i64(hd), i64(KV), Tl, v.nb[1], v.nb[2], C.size_t(ln.t0)*v.nb[2])
			bl := C.ggml_view_3d(ctx, bias, bias.ne[0], i64(H), Tl, bias.nb[1], bias.nb[2], C.size_t(ln.t0)*bias.nb[2])
			sl := C.ggml_view_3d(ctx, sinks, 1, i64(H), Tl, sinks.nb[1], sinks.nb[2], C.size_t(ln.t0)*sinks.nb[2])
			kc, vc := ln.S.k[i], ln.S.v[i]
			b.setRows(kc, kl, ln.rows)
			b.setRows(vc, vl, ln.rows)
			n := i64(ln.n)
			keys := C.ggml_permute(ctx, C.ggml_view_3d(ctx, kc, i64(hd), i64(KV), n, kc.nb[1], kc.nb[2], 0), 0, 2, 1, 3)
			vals := C.ggml_permute(ctx, C.ggml_view_3d(ctx, vc, i64(hd), i64(KV), n, vc.nb[1], vc.nb[2], 0), 0, 2, 1, 3)
			mask, idx := ln.mask, ln.rel
			if L.swa {
				mask, idx = ln.maskSWA, ln.relSWA
			}
			qf := C.ggml_cont(ctx, C.ggml_permute(ctx, ql, 0, 2, 1, 3))
			o := C.ggml_flash_attn_ext(ctx, qf, keys, vals, mask, C.float(1/math.Sqrt(float64(hd))), 0, 0)
			C.ggml_flash_attn_ext_set_sinks(o, C.ggml_reshape_3d(ctx, C.ggml_cont(ctx, sl), i64(H), Tl, 1))
			C.ggml_flash_attn_ext_set_bias(o, C.ggml_cont(ctx, bl), idx)
			C.ggml_prec_set_acc(o, C.GGML_PREC_F32)
			outs = append(outs, C.ggml_reshape_2d(ctx, o, i64(hd*H), Tl))
		}
	}
	cur := b.cat(outs, 1)
	cur = C.ggml_mul(ctx, cur, C.ggml_sigmoid(ctx, b.mm(L.attnGate, qIn)))
	cur = b.mm(L.o, cur)
	return b.shortConv(cur, L.postConv, nil, i, 2*hd*KV)
}

func dynConv(b *builder, proj, x tensor) tensor {
	if proj == nil {
		return nil
	}
	return b.mm(proj, x)
}

func (b *builder) clip(cur, scale tensor, threshold float32) tensor {
	if scale != nil {
		cur = C.ggml_mul(b.ctx, cur, scale)
	}
	return C.ggml_scale(b.ctx, C.ggml_l2_norm(b.ctx, cur, C.float(threshold)), C.float(threshold))
}

func (b *builder) attnResMix(blocks []tensor, cur, query tensor) tensor {
	ctx, T, D := b.ctx, i64(b.T), i64(b.c.hp.embd)
	states := C.ggml_rms_norm(ctx, C.ggml_reshape_3d(ctx, cur, D, 1, T), 1e-6)
	for i := len(blocks) - 1; i >= 0; i-- {
		n := C.ggml_rms_norm(ctx, C.ggml_reshape_3d(ctx, blocks[i], D, 1, T), 1e-6)
		states = C.ggml_concat(ctx, n, states, 1)
	}
	q, nq := query, query.ne[1]
	if C.ggml_n_dims(query) == 1 {
		q, nq = C.ggml_reshape_2d(ctx, query, D, 1), 1
	}
	queries := C.ggml_reshape_3d(ctx, q, D, nq, 1)
	if T != 1 {
		queries = C.ggml_repeat(ctx, queries, C.ggml_new_tensor_3d(ctx, C.GGML_TYPE_F32, D, nq, T))
	}
	scores := C.ggml_mul_mat(ctx, states, queries)
	scores = C.ggml_soft_max_ext(ctx, scores, nil, C.float(1/math.Sqrt(float64(D))), 0)
	statesT := C.ggml_cont(ctx, C.ggml_permute(ctx, states, 1, 0, 2, 3))
	return C.ggml_mul_mat(ctx, statesT, scores)
}

func (b *builder) mixQuery(mixed tensor, q int) tensor {
	return C.ggml_view_2d(b.ctx, mixed, mixed.ne[0], mixed.ne[2], mixed.nb[2], C.size_t(q)*mixed.nb[1])
}

func (b *builder) shortConv(cur, weight, dynamic tensor, li, offset int) tensor {
	ctx, hp := b.ctx, &b.c.hp
	nConv, CHs := i64(hp.nConv), cur.ne[0]
	nc, W := nConv-1, i64(b.c.window)
	var outs []tensor
	for _, g := range b.groups {
		for _, ln := range g.lanes {
			Tl := i64(ln.T)
			x := C.ggml_view_2d(ctx, cur, CHs, Tl, cur.nb[1], C.size_t(ln.t0)*cur.nb[1])
			var in, cols tensor
			keep := func(at int64, to tensor) {
				if W == 0 {
					b.expand(C.ggml_cpy(ctx, C.ggml_view_2d(ctx, in, nc, CHs, in.nb[1], C.size_t(at)*in.nb[0]),
						C.ggml_view_2d(ctx, to, nc, CHs, to.nb[1], C.size_t(offset)*to.nb[1])))
					return
				}
				src := C.ggml_view_2d(ctx, cols, CHs, nc, cols.nb[1], C.size_t(at)*cols.nb[1])
				dst := C.ggml_view_2d(ctx, to, CHs, nc, to.nb[1], C.size_t(offset)*C.ggml_element_size(to))
				b.expand(C.ggml_cpy(ctx, src, dst))
			}
			if W == 0 {
				hist := C.ggml_cont(ctx, C.ggml_view_2d(ctx, ln.S.conv[li], nc, CHs, ln.S.conv[li].nb[1], C.size_t(offset)*ln.S.conv[li].nb[1]))
				in = C.ggml_concat(ctx, hist, C.ggml_cont(ctx, C.ggml_transpose(ctx, x)), 0) // [nConv-1+T, C]
				if ln.mk != nil {                                                            // the history after MarkAt rows, for a mark inside the pass
					keep(int64(ln.MarkAt), ln.mk.conv[li])
				}
				keep(int64(Tl), ln.S.conv[li])
			} else {
				// columns: the history behind the pending rows this lane keeps, then this pass's rows
				slice := C.ggml_cont(ctx, C.ggml_view_2d(ctx, ln.S.conv[li], CHs, nc+W, ln.S.conv[li].nb[1], C.size_t(offset)*C.ggml_element_size(ln.S.conv[li])))
				hist := C.ggml_reshape_2d(ctx, C.ggml_get_rows(ctx, slice, g.repCols), CHs, nc)
				cols = C.ggml_concat(ctx, hist, x, 1) // [C, nConv-1+T]
				in = C.ggml_cont(ctx, C.ggml_transpose(ctx, cols))
				if ln.mk != nil {
					keep(int64(ln.MarkAt), ln.mk.conv[li])
				}
				if g.window {
					dst := C.ggml_view_2d(ctx, ln.S.conv[li], CHs, cols.ne[1], ln.S.conv[li].nb[1], C.size_t(offset)*C.ggml_element_size(ln.S.conv[li]))
					b.expand(C.ggml_cpy(ctx, cols, dst))
				} else {
					keep(int64(Tl), ln.S.conv[li])
				}
			}
			out := C.ggml_ssm_conv(ctx, C.ggml_reshape_3d(ctx, in, nc+Tl, CHs, 1), weight)
			out = C.ggml_reshape_2d(ctx, out, CHs, Tl)
			if dynamic != nil {
				dyn := C.ggml_view_2d(ctx, dynamic, dynamic.ne[0], Tl, dynamic.nb[1], C.size_t(ln.t0)*dynamic.nb[1])
				nHeads := dyn.ne[0] / nConv
				dyn = C.ggml_reshape_3d(ctx, dyn, nConv, nHeads, Tl)
				xt := C.ggml_cont(ctx, C.ggml_transpose(ctx, in))
				for lag := int64(0); lag < int64(nConv); lag++ {
					tap := C.ggml_view_3d(ctx, dyn, 1, nHeads, Tl, dyn.nb[1], dyn.nb[2], C.size_t(lag)*dyn.nb[0])
					window := C.ggml_view_3d(ctx, xt, CHs/nHeads, nHeads, Tl, C.size_t(CHs/nHeads)*xt.nb[0], xt.nb[1], C.size_t(int64(nConv)-1-lag)*xt.nb[1])
					term := C.ggml_reshape_2d(ctx, C.ggml_mul(ctx, window, tap), CHs, Tl)
					out = C.ggml_add(ctx, out, term)
				}
			}
			scale := float32(1 / math.Sqrt(float64(nConv)+1))
			if dynamic != nil {
				scale = float32(1 / math.Sqrt(2*float64(nConv)+1))
			}
			outs = append(outs, C.ggml_scale(ctx, C.ggml_add(ctx, x, out), C.float(scale)))
		}
	}
	return b.cat(outs, 1)
}
