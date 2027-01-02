//go:build ggml

package ggml

/*
#include "cgo.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"log"
	"math"
	"slices"
	"syscall"
	"unsafe"
)

const dsparkBlock = 8

// dsparkHead is an Inkling-2 DSpark drafter (dflash GGUF, f_rnn layout): a few sliding-window layers that read
// target taps, then a Markov chain that guesses the next tokens. It borrows the target embedding, token norm and
// output layer.
type dsparkHead struct {
	ctx                 *C.struct_ggml_context
	buf                 C.ggml_backend_buffer_t
	nLayer, nHead, nKV  int
	headDim, nSWA, nRot int
	ropeBase, eps, cap  float32
	taps                []int
	swa                 []bool
	layers              []dsparkLayer
	fuseNorm            tensor
	mask, markovW1      tensor
	markovW2, markovW2B tensor
	joint, jointB       tensor
	ctxMix, ctxNorm     tensor
	slot                graphSlot
}

type dsparkLayer struct {
	attnNorm, q, k, v, o    tensor
	qNorm, kNorm            tensor
	kCtx, vCtx, kCtxNorm    tensor
	ctxMix, ctxNorm         tensor
	ffnNorm, gate, up, down tensor
}

func (c *Chunk) loadDraft(path string) error {
	shards, err := openShards(path)
	if err != nil {
		return err
	}
	arch := (&reader{g: shards[0].g}).str("general.architecture")
	closeShards(shards)
	if arch == "dflash" {
		return c.loadDSpark(path)
	}
	return c.loadMTP(path)
}

func (c *Chunk) loadDSpark(path string) error {
	if !c.hp.inkling || !c.HasHead() || c.window == 0 {
		return errors.New("a DSpark drafter goes with the output layer of an Inkling-2 model, on a chunk with a window")
	}
	if c.embed == nil || c.tokNorm == nil || c.output == nil {
		return errors.New("a DSpark drafter needs the target embedding, token norm and output layer")
	}
	shards, err := openShards(path)
	if err != nil {
		return err
	}
	defer closeShards(shards)
	r := &reader{g: shards[0].g, arch: "dflash"}
	if (&reader{g: shards[0].g}).str("general.architecture") != "dflash" {
		return errors.New("not a dflash GGUF")
	}
	if C.ggml_get_tensor(shards[0].meta, cstr("dspark_hidden_out.weight")) != nil {
		return errors.New("fused dspark_hidden_out drafters are not supported; use the f_rnn layout")
	}
	h := dsparkHead{
		nLayer: r.u32("block_count"), nHead: r.u32("attention.head_count"), nKV: r.u32("attention.head_count_kv"),
		headDim: r.u32("attention.key_length"), nSWA: r.u32("attention.sliding_window"), nRot: r.u32("rope.dimension_count"),
		ropeBase: r.f32("rope.freq_base"), eps: r.f32("attention.layer_norm_rms_epsilon"),
		cap: r.f32("final_logit_softcapping"), swa: r.bools("attention.sliding_window_pattern"),
	}
	block := r.u32("block_size")
	for _, v := range r.ints("target_layers", false) {
		h.taps = append(h.taps, int(v))
	}
	rank := 0
	if t := C.ggml_get_tensor(shards[0].meta, cstr("markov_w1.weight")); t != nil {
		rank = int(t.ne[0])
	}
	if r.err != nil {
		return r.err
	}
	switch {
	case h.nLayer <= 0 || h.nHead <= 0 || h.nKV <= 0 || h.headDim <= 0 || h.nSWA <= 0:
		return fmt.Errorf("unsupported DSpark shapes %+v", h)
	case block != dsparkBlock:
		return fmt.Errorf("DSpark block size %d, want %d", block, dsparkBlock)
	case len(h.taps) == 0 || h.taps[len(h.taps)-1] != c.hp.visits():
		return fmt.Errorf("DSpark taps %v, want a last tap of %d", h.taps, c.hp.visits())
	case rank <= 0:
		return errors.New("DSpark markov_w1 is missing")
	case !r.boolopt("has_markov_context"):
		return errors.New("DSpark f_rnn layout needs has_markov_context")
	}
	var names []string
	for _, s := range shards {
		for i := C.int64_t(0); i < C.gguf_get_n_tensors(s.g); i++ {
			names = append(names, C.GoString(C.gguf_get_tensor_name(s.g, i)))
		}
	}
	h.ctx = C.new_ctx(C.size_t(len(names)), 0)
	for _, name := range names {
		_, t := metaTensor(shards, name)
		C.ggml_set_name(C.ggml_dup_tensor(h.ctx, t), cstr(name))
	}
	if h.buf = C.ggml_backend_alloc_ctx_tensors(h.ctx, backend); h.buf == nil {
		h.free()
		return errors.New("out of device memory for its weights")
	}
	maps := make([][]byte, len(shards))
	err = copyTensors(h.ctx, shards, names, maps, nil)
	for _, mm := range maps {
		if mm != nil {
			syscall.Munmap(mm)
		}
	}
	if err != nil {
		h.free()
		return err
	}
	get := func(name string) tensor { return C.ggml_get_tensor(h.ctx, cstr(name)) }
	h.mask, h.fuseNorm = get("mask_embd.weight"), get("output_norm.weight")
	h.markovW1, h.markovW2, h.markovW2B = get("markov_w1.weight"), get("markov_w2.weight"), get("markov_w2.bias")
	h.joint, h.jointB = get("joint_proj.weight"), get("joint_proj.bias")
	h.ctxMix, h.ctxNorm = get("markov_ctx_mix.weight"), get("markov_ctx_norm.weight")
	h.layers = make([]dsparkLayer, h.nLayer)
	for i := range h.layers {
		p := fmt.Sprintf("blk.%d.", i)
		L := &h.layers[i]
		L.attnNorm, L.q, L.k, L.v, L.o = get(p+"attn_norm.weight"), get(p+"attn_q.weight"), get(p+"attn_k.weight"), get(p+"attn_v.weight"), get(p+"attn_output.weight")
		L.qNorm, L.kNorm = get(p+"attn_q_norm.weight"), get(p+"attn_k_norm.weight")
		L.kCtx, L.vCtx, L.kCtxNorm = get(p+"attn_k_ctx.weight"), get(p+"attn_v_ctx.weight"), get(p+"attn_k_ctx_norm.weight")
		L.ctxMix, L.ctxNorm = get(p+"ctx_mix.weight"), get(p+"ctx_norm.weight")
		L.ffnNorm, L.gate, L.up, L.down = get(p+"ffn_norm.weight"), get(p+"ffn_gate.weight"), get(p+"ffn_up.weight"), get(p+"ffn_down.weight")
		if L.attnNorm == nil || L.q == nil || L.kCtx == nil || L.ctxMix == nil || L.ffnNorm == nil {
			h.free()
			return fmt.Errorf("missing DSpark tensor in %s", p)
		}
	}
	if h.mask == nil || h.markovW1 == nil || h.markovW2 == nil || h.joint == nil || h.ctxMix == nil {
		h.free()
		return errors.New("missing DSpark head tensor")
	}
	c.dspark = &h
	c.taps = slices.Clone(h.taps)
	log.Printf("ggml: %.2f GB of weights for the DSpark drafter, taps %v, windows of up to %d rows", float64(C.ggml_backend_buffer_get_size(h.buf))/1e9, h.taps, c.Window())
	return nil
}

func (h *dsparkHead) free() {
	if h == nil {
		return
	}
	h.slot.free()
	if h.buf != nil {
		C.ggml_backend_buffer_free(h.buf)
	}
	if h.ctx != nil {
		C.ggml_free(h.ctx)
	}
}

func (s *Session) growDraft(need int) error {
	h := s.c.dspark
	if h == nil || need <= s.dCap {
		return nil
	}
	n := kvCapFor(need, s.dCap, s.c.maxPos)
	ctx := C.new_ctx(C.size_t(2*h.nLayer), 0)
	k, v := make([]tensor, h.nLayer), make([]tensor, h.nLayer)
	for i := 0; i < h.nLayer; i++ {
		k[i] = C.ggml_new_tensor_3d(ctx, C.GGML_TYPE_F16, i64(h.headDim), i64(h.nKV), i64(n))
		v[i] = C.ggml_new_tensor_3d(ctx, C.GGML_TYPE_F16, i64(h.headDim), i64(h.nKV), i64(n))
	}
	buf := C.ggml_backend_alloc_ctx_tensors(ctx, backend)
	if buf == nil {
		C.ggml_free(ctx)
		return errors.New("ggml: out of device memory for a DSpark cache")
	}
	C.ggml_backend_buffer_clear(buf, 0)
	if s.dCap > 0 {
		views := C.new_ctx(C.size_t(4*h.nLayer), 0)
		for i := 0; i < h.nLayer; i++ {
			C.ggml_backend_tensor_copy(rowView(views, s.dk[i], 0, s.pos), rowView(views, k[i], 0, s.pos))
			C.ggml_backend_tensor_copy(rowView(views, s.dv[i], 0, s.pos), rowView(views, v[i], 0, s.pos))
		}
		C.ggml_free(views)
		s.freeDraft()
	}
	s.dCtx, s.dBuf, s.dk, s.dv, s.dCap = ctx, buf, k, v, n
	if s.frnn == nil {
		fctx := C.new_ctx(1, 0)
		s.frnn = C.ggml_new_tensor_2d(fctx, C.GGML_TYPE_F32, i64(s.c.hp.embd), 16)
		fbuf := C.ggml_backend_alloc_ctx_tensors(fctx, backend)
		if fbuf == nil {
			C.ggml_free(fctx)
			return errors.New("ggml: out of device memory for DSpark f_rnn rows")
		}
		C.ggml_backend_buffer_clear(fbuf, 0)
		s.fCtx, s.fBuf = fctx, fbuf
	}
	return nil
}

func (s *Session) freeDraft() {
	if s.dBuf != nil {
		C.ggml_backend_buffer_free(s.dBuf)
	}
	if s.dCtx != nil {
		C.ggml_free(s.dCtx)
	}
	s.dCtx, s.dBuf, s.dk, s.dv, s.dCap = nil, nil, nil, nil, 0
	if s.fBuf != nil {
		C.ggml_backend_buffer_free(s.fBuf)
	}
	if s.fCtx != nil {
		C.ggml_free(s.fCtx)
	}
	s.fCtx, s.fBuf, s.frnn = nil, nil, nil
}

func (b *builder) tapFeats() tensor {
	c, D, T := b.c, i64(b.c.hp.embd), i64(b.T)
	parts := make([]tensor, len(c.taps))
	for i := range c.taps {
		switch {
		case b.tap != nil && b.tap[i] != nil:
			parts[i] = b.tap[i]
		case b.xin != nil:
			off := C.size_t(c.Hidden()+i*c.hp.embd) * b.xin.nb[0]
			parts[i] = C.ggml_cont(b.ctx, C.ggml_view_2d(b.ctx, b.xin, D, T, b.xin.nb[1], off))
		default:
			parts[i] = C.ggml_scale(b.ctx, b.tap[0], 0)
		}
	}
	return C.ggml_reshape_2d(b.ctx, b.cat(parts, 0), D*i64(len(parts)), T)
}

func (b *builder) mixTaps(feats, mix, norm tensor) tensor {
	D, T := i64(b.c.hp.embd), i64(b.T)
	n := i64(len(b.c.taps))
	x := C.ggml_cont(b.ctx, C.ggml_permute(b.ctx, C.ggml_reshape_3d(b.ctx, feats, D, n, T), 1, 0, 2, 3))
	cur := C.ggml_mul_mat(b.ctx, C.ggml_reshape_2d(b.ctx, mix, n, 1), C.ggml_reshape_2d(b.ctx, x, n, D*T))
	return b.norm(C.ggml_reshape_2d(b.ctx, cur, D, T), norm)
}

func (b *builder) injectDSpark() {
	h := b.c.dspark
	if h == nil || len(b.c.taps) == 0 {
		return
	}
	feats := b.tapFeats()
	ctx := b.ctx
	for _, g := range b.groups {
		for _, ln := range g.lanes {
			Tl := i64(ln.T)
			rows := C.ggml_view_2d(ctx, feats, feats.ne[0], Tl, feats.nb[1], C.size_t(ln.t0)*feats.nb[1])
			_ = rows
			for il, L := range h.layers {
				mix := b.mixTaps(feats, L.ctxMix, L.ctxNorm)
				mixL := C.ggml_view_2d(ctx, mix, mix.ne[0], Tl, mix.nb[1], C.size_t(ln.t0)*mix.nb[1])
				k := C.ggml_reshape_3d(ctx, b.mm(L.kCtx, mixL), i64(h.headDim), i64(h.nKV), Tl)
				v := C.ggml_reshape_3d(ctx, b.mm(L.vCtx, mixL), i64(h.headDim), i64(h.nKV), Tl)
				k = b.norm(k, L.kCtxNorm)
				k = b.ropeDSpark(k)
				b.setRows(ln.S.dk[il], k, ln.rows)
				b.setRows(ln.S.dv[il], v, ln.rows)
			}
			fr := b.mixTaps(feats, h.ctxMix, h.ctxNorm)
			frL := C.ggml_view_2d(ctx, fr, fr.ne[0], Tl, fr.nb[1], C.size_t(ln.t0)*fr.nb[1])
			idx := b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I64, Tl))
			b.dsRing = append(b.dsRing, dsRing{t: idx, pos: ln.pos, n: ln.T})
			b.expand(ln.S.frnn)
			b.expand(C.ggml_set_rows(ctx, ln.S.frnn, frL, idx))
		}
	}
}

func (b *builder) ropeDSpark(t tensor) tensor {
	h := b.c.dspark
	pos := b.dsRopePos
	if pos == nil {
		pos = b.input(C.ggml_new_tensor_1d(b.ctx, C.GGML_TYPE_I32, t.ne[2]))
		b.dsPos = append(b.dsPos, dsPos{t: pos, n: int(t.ne[2])})
	}
	return C.ggml_rope_ext(b.ctx, t, pos, nil, C.int(h.nRot), C.GGML_ROPE_TYPE_NEOX, C.int(b.c.maxPos),
		C.float(h.ropeBase), 1, 0, 1, 32, 1)
}

type dsRing struct {
	t   tensor
	pos int
	n   int
}

type dsPos struct {
	t tensor
	n int
}

func (c *Chunk) draftDSpark(ss []*Session, tokens []int32, n []int) ([][]int32, error) {
	out := make([][]int32, len(ss))
	for i, s := range ss {
		if n[i] <= 0 {
			continue
		}
		if err := s.growKV(s.pos + n[i] + 1); err != nil {
			return out, err
		}
		ids, err := c.draftOne(s, tokens[i], n[i])
		if err != nil {
			return out, err
		}
		out[i] = ids
	}
	return out, nil
}

func (c *Chunk) draftOne(s *Session, token int32, n int) ([]int32, error) {
	h := c.dspark
	n = min(n, dsparkBlock-1)
	b := &builder{c: c, T: dsparkBlock, draft: true, head: true}
	b.ctx = C.new_ctx(8192, 8192)
	b.gf = C.ggml_new_graph_custom(b.ctx, 8192, false)
	ids := b.input(C.ggml_new_tensor_1d(b.ctx, C.GGML_TYPE_I32, 1))
	anchor := C.ggml_get_rows(b.ctx, c.embed, ids)
	anchor = b.norm(anchor, c.tokNorm)
	masks := C.ggml_reshape_2d(b.ctx, C.ggml_cast(b.ctx, h.mask, C.GGML_TYPE_F32), i64(c.hp.embd), dsparkBlock-1)
	cur := C.ggml_concat(b.ctx, C.ggml_reshape_2d(b.ctx, anchor, i64(c.hp.embd), 1), masks, 1)
	nKV := s.pos
	for il, L := range h.layers {
		inp := b.norm(cur, L.attnNorm)
		q := C.ggml_reshape_3d(b.ctx, b.mm(L.q, inp), i64(h.headDim), i64(h.nHead), dsparkBlock)
		k := C.ggml_reshape_3d(b.ctx, b.mm(L.k, inp), i64(h.headDim), i64(h.nKV), dsparkBlock)
		v := C.ggml_reshape_3d(b.ctx, b.mm(L.v, inp), i64(h.headDim), i64(h.nKV), dsparkBlock)
		if L.qNorm != nil {
			q = C.ggml_reshape_3d(b.ctx, b.norm(C.ggml_reshape_2d(b.ctx, q, i64(h.headDim*h.nHead), dsparkBlock), L.qNorm), i64(h.headDim), i64(h.nHead), dsparkBlock)
		}
		if L.kNorm != nil {
			k = C.ggml_reshape_3d(b.ctx, b.norm(C.ggml_reshape_2d(b.ctx, k, i64(h.headDim*h.nKV), dsparkBlock), L.kNorm), i64(h.headDim), i64(h.nKV), dsparkBlock)
		}
		q = b.ropeDSpark(q)
		k = b.ropeDSpark(k)
		// attend over injected cache plus this block, causal within the block, SWA on local layers
		kc, vc := C.ggml_cast(b.ctx, k, C.GGML_TYPE_F16), C.ggml_cast(b.ctx, v, C.GGML_TYPE_F16)
		if nKV > 0 {
			kc = C.ggml_concat(b.ctx, C.ggml_view_3d(b.ctx, s.dk[il], i64(h.headDim), i64(h.nKV), i64(nKV), s.dk[il].nb[1], s.dk[il].nb[2], 0), kc, 2)
			vc = C.ggml_concat(b.ctx, C.ggml_view_3d(b.ctx, s.dv[il], i64(h.headDim), i64(h.nKV), i64(nKV), s.dv[il].nb[1], s.dv[il].nb[2], 0), vc, 2)
		}
		mask := b.input(C.ggml_new_tensor_2d(b.ctx, C.GGML_TYPE_F16, i64(nKV+dsparkBlock), dsparkBlock))
		b.dsMask = append(b.dsMask, dsMask{t: mask, n: nKV, swa: il < len(h.swa) && h.swa[il], win: h.nSWA})
		qf := C.ggml_cont(b.ctx, C.ggml_permute(b.ctx, q, 0, 2, 1, 3))
		keys := C.ggml_permute(b.ctx, kc, 0, 2, 1, 3)
		vals := C.ggml_permute(b.ctx, vc, 0, 2, 1, 3)
		o := C.ggml_flash_attn_ext(b.ctx, qf, keys, vals, mask, C.float(1/math.Sqrt(float64(h.headDim))), 0, 0)
		cur = C.ggml_add(b.ctx, cur, b.mm(L.o, C.ggml_reshape_2d(b.ctx, o, i64(h.headDim*h.nHead), dsparkBlock)))
		ff := b.norm(cur, L.ffnNorm)
		gate := C.ggml_silu(b.ctx, b.mm(L.gate, ff))
		up := b.mm(L.up, ff)
		cur = C.ggml_add(b.ctx, cur, b.mm(L.down, C.ggml_mul(b.ctx, gate, up)))
	}
	if h.fuseNorm != nil {
		cur = b.norm(cur, h.fuseNorm)
	}
	// greedy Markov chain
	prev := ids
	rank := h.markovW1.ne[0]
	state := C.ggml_scale(b.ctx, C.ggml_reshape_2d(b.ctx, C.ggml_view_1d(b.ctx, cur, rank, 0), rank, 1), 0)
	fRow := C.ggml_view_2d(b.ctx, s.frnn, i64(c.hp.embd), 1, s.frnn.nb[1], C.size_t((max(s.pos, 1)-1)%16)*s.frnn.nb[1])
	var picks []tensor
	for i := 1; i <= n; i++ {
		hidden := C.ggml_view_2d(b.ctx, cur, i64(c.hp.embd), 1, cur.nb[1], C.size_t(i)*cur.nb[1])
		w1 := C.ggml_get_rows(b.ctx, h.markovW1, prev)
		joint := C.ggml_concat(b.ctx, C.ggml_concat(b.ctx, C.ggml_concat(b.ctx, state, w1, 0), hidden, 0), fRow, 0)
		joint = C.ggml_add(b.ctx, b.mm(h.joint, joint), h.jointB)
		gate := C.ggml_sigmoid(b.ctx, C.ggml_view_2d(b.ctx, joint, rank, 1, joint.nb[1], 0))
		cand := C.ggml_tanh(b.ctx, C.ggml_view_2d(b.ctx, joint, rank, 1, joint.nb[1], C.size_t(rank)*joint.nb[0]))
		state = C.ggml_add(b.ctx, cand, C.ggml_mul(b.ctx, gate, C.ggml_sub(b.ctx, state, cand)))
		markov := C.ggml_tanh(b.ctx, C.ggml_view_2d(b.ctx, joint, rank, 1, joint.nb[1], C.size_t(2*rank)*joint.nb[0]))
		base := b.mm(c.output, hidden)
		if int(base.ne[0]) > c.hp.vocab {
			base = C.ggml_cont(b.ctx, C.ggml_view_2d(b.ctx, base, i64(c.hp.vocab), 1, base.nb[1], 0))
		}
		bias := b.mm(h.markovW2, markov)
		if h.markovW2B != nil {
			bias = C.ggml_add(b.ctx, bias, h.markovW2B)
		}
		if int(bias.ne[0]) > c.hp.vocab {
			bias = C.ggml_cont(b.ctx, C.ggml_view_2d(b.ctx, bias, i64(c.hp.vocab), 1, bias.nb[1], 0))
		}
		logits := C.ggml_add(b.ctx, base, bias)
		if h.cap != 0 {
			logits = C.ggml_scale(b.ctx, C.ggml_tanh(b.ctx, C.ggml_scale(b.ctx, logits, C.float(1/h.cap))), C.float(h.cap))
		}
		prev = C.ggml_argmax(b.ctx, logits)
		picks = append(picks, prev)
	}
	out := b.cat(picks, 0)
	C.ggml_set_output(out)
	C.ggml_build_forward_expand(b.gf, out)
	if h.slot.sched == nil {
		h.slot.sched = C.new_sched(backend, cpu, 8192)
	}
	C.ggml_backend_sched_reset(h.slot.sched)
	if !C.ggml_backend_sched_alloc_graph(h.slot.sched, b.gf) {
		C.ggml_free(b.ctx)
		return nil, errors.New("ggml: DSpark draft graph alloc")
	}
	C.ggml_backend_tensor_set(ids, unsafe.Pointer(&token), 0, 4)
	for _, p := range b.dsPos {
		ids := make([]int32, p.n)
		for i := range ids {
			ids[i] = int32(s.pos + i)
		}
		setInput(p.t, ids)
	}
	for _, m := range b.dsMask {
		mask := make([]uint16, (m.n+dsparkBlock)*dsparkBlock)
		for t := 0; t < dsparkBlock; t++ {
			for j := 0; j < m.n+dsparkBlock; j++ {
				hide := j > m.n+t
				if m.swa && j < m.n && m.n-j >= m.win {
					hide = true
				}
				if hide {
					mask[t*(m.n+dsparkBlock)+j] = 0xfc00
				}
			}
		}
		setInput(m.t, mask)
	}
	if st := C.ggml_backend_sched_graph_compute(h.slot.sched, b.gf); st != C.GGML_STATUS_SUCCESS {
		C.ggml_free(b.ctx)
		return nil, fmt.Errorf("%w: DSpark draft compute %d", ErrDevice, int(st))
	}
	got := getOutput[int32](out)
	C.ggml_free(b.ctx)
	return slices.Clone(got[:n]), nil
}

type dsMask struct {
	t   tensor
	n   int
	swa bool
	win int
}
