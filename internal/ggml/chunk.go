//go:build ggml

package ggml

/*
#include "cgo.h"
*/
import "C"

import (
	"fmt"
	"slices"
	"syscall"
)

type layer struct {
	recurrent                  bool
	attnNorm, postNorm         tensor
	ffnGate, ffnUp, ffnDown    tensor // dense MLP, or with router the shared expert
	q, k, v, o, qNorm, kNorm   tensor // attention
	qkv, z, beta, alpha, a, dt tensor // gated delta net
	qkvz, betaAlpha            tensor // the same, merged: [qkv rows | z rows] and [beta rows | alpha rows]
	conv, norm, out            tensor
	router, shGate             tensor // mixture of experts: router, shared expert's sigmoid gate (one row)
	gateExps, upExps, downExps tensor // routed experts, stacked; gateUpExps instead of gate and up when fused
	gateUpExps                 tensor
	hcAttn, hcFFN              hcMixer // qwen4exp: the stream mixers before the token mixer and before the FFN
	ple                        *pleWeights
	qsa                        bool // qwen4exp: sparse attention, with the indexer's projections and norms below
	idxQ, idxK, idxQN, idxKN   tensor
	// inkling2
	swa                                              bool
	attnGate, qClip, sinkProj, rel, relBias, relClip tensor
	kConv, vConv, postConv, ffnConv                  tensor
	qInp, kInp, vInp, kConvProj, vConvProj           tensor
	attnResQ, ffnResQ, expBias, ffnNorm              tensor
	msgQuery                                         tensor      // inkling2_loop: cross-pass message queries, [embd, 4]
	ctrlDown, ctrlGain, ctrlForget                   [4]tensor   // inkling2_loop: Q, K, V, FFN controllers
	phys                                             int         // the physical layer this visit reads
	i                                                int         // the layer's place in its chunk; the MTP head's block comes after the last
	page                                             *pagedLayer // its routed experts, when only some of them are on the device
	mtp                                              bool        // the MTP head's block: no layer of the model, so nothing counts or pages its experts
}

// Chunk is layers [Layer0, Layer1) of a GGUF model with their weights on the device, plus the token embedding on the
// first chunk and the final norm and output projection on the last one. Forward is not safe for concurrent use.
type Chunk struct {
	Layer0, Layer1 int
	hp             hparams
	ctx            *C.struct_ggml_context
	buf            C.ggml_backend_buffer_t
	embed, norm    tensor
	output         tensor
	tokNorm, resQ  tensor     // inkling2: embedding RMSNorm and the output AttnRes query
	hcHead         hcMixer    // qwen4exp: the final stream mixer, in place of the output norm
	ple            *hostTable // qwen4exp: the n-gram embedding table, on the host of the chunk with the PLE layer
	layers         []layer
	nAttn, nQSA    int
	kvType         C.enum_ggml_type           // of a session's K and V caches
	graphs         [2*MaxWindow + 1]graphSlot // the graphs of the last passes, by their rows (slotFor)
	bank           *bank                      // the states of the sessions that step together, nil before any did
	rowed          bool                       // the device attends for several sessions in one op (rowedDevice)
	maxPos         int
	fellBack       bool // an op of a pass ran on the CPU, which was logged
	window         int  // rows a pass may leave pending (Options.Window), 0: none
	mtp            *mtpHead
	dspark         *dsparkHead
	taps           []int      // DSpark visit IDs this chunk captures
	pool           pool       // the caches of every session (pool.go)
	sessions       []*Session // the live ones, whose views a pool that moves points anew
	kvLimit        int64      // Options.KVBytes
	stateBytes     int64      // of one session's recurrent state, measured at load
	pager                     // routed experts kept on the host, and the stop after each layer's routing (paging.go)

	scale    map[tensor]scales // of the weights that have or need one, the MTP head's too (scale.go); nil: none does
	neutrals []neutral         // the scales of 1 among them
}

func (c *Chunk) NLayers() int { return c.hp.nLayer }

// Hidden is the width of a token's hidden state between chunks: the embedding size, times the stream count for a
// model with hyper-connections.
func (c *Chunk) Hidden() int {
	if c.hp.inkling && c.hp.attnRes > 0 {
		return c.hp.embd * (1 + c.hp.visits()/c.hp.attnRes)
	}
	return c.hp.embd * max(1, c.hp.hc)
}
func (c *Chunk) Vocab() int     { return c.hp.vocab }
func (c *Chunk) HasEmbed() bool { return c.Layer0 == 0 }
func (c *Chunk) HasHead() bool  { return c.Layer1 == c.hp.nLayer }

// MaxPos is the most positions a session may reach.
func (c *Chunk) MaxPos() int { return c.maxPos }

// Window is how many rows a pass of the chunk may leave pending (Step.Window), 0 when none: Options.Window, or the
// rows a pass carries at all when paged experts hold that lower.
func (c *Chunk) Window() int {
	w := c.window
	if m := c.MaxRows(); m > 0 && m < w {
		w = m
	}
	if w < 2 {
		return 0
	}
	return w
}

// HasMTP reports whether the chunk drafts with the model's MTP head (Options.MTP).
func (c *Chunk) HasMTP() bool { return c.mtp != nil || c.dspark != nil }

// Hop is the floats of one hidden-state row this chunk hands on: Hidden, plus one embedding row for each tap.
func (c *Chunk) Hop() int {
	if len(c.taps) == 0 {
		return c.Hidden()
	}
	return c.Hidden() + len(c.taps)*c.hp.embd
}

// Taps are the DSpark visit IDs this chunk captures.
func (c *Chunk) Taps() []int { return slices.Clone(c.taps) }

// SetTaps has the chunk capture and carry these DSpark visit IDs.
func (c *Chunk) SetTaps(taps []int) { c.taps = slices.Clone(taps) }

// stateful are the layers a session holds state for: the chunk's, and after them the MTP head's block.
func (c *Chunk) stateful() []layer {
	if c.mtp == nil {
		return c.layers
	}
	return append(c.layers[:len(c.layers):len(c.layers)], c.mtp.L)
}

// ringRows is how many positions' raw indexer keys a session of a chunk with a window keeps, by position: enough for
// the block that is not complete yet and a window after it, in whole blocks.
func (c *Chunk) ringRows() int {
	kp := c.hp.kpool
	return (kp + c.window + kp - 1) / kp * kp
}

// KVBytesPerPos is the most that one more position costs a session: K and V of every attention layer, and of every
// sparse one the raw indexer key, which stops at the positions a session passes while dense, and a pooled key for
// each kpool positions (Chunk.kvBytes).
func (c *Chunk) KVBytesPerPos() int64 {
	b := int64(2*c.nAttn*c.kvRow() + c.nQSA*c.idxRow())
	if c.nQSA > 0 {
		b += int64((c.nQSA*c.idxRow() + c.hp.kpool - 1) / c.hp.kpool)
	}
	return b
}

// kvRow is the bytes of a position's keys, or values, in a layer's cache.
func (c *Chunk) kvRow() int { return int(C.ggml_row_size(c.kvType, i64(c.hp.nHeadKV*c.hp.headDim))) }

// idxType is the type a session keeps the sparse attention's indexer keys in, the raw and the pooled ones: float16,
// as llama.cpp keeps them next to a float16 cache (its indexer's cache takes the K cache's type). A key is rounded
// when it is stored, and pooled and scored as it is stored (sparseMask): a token's pick turns on that rounding once
// it chooses among many blocks. The keys are float16 next to an 8-bit cache too.
const idxType = C.GGML_TYPE_F16

// idxRow is the bytes of an indexer key.
func (c *Chunk) idxRow() int { return int(C.ggml_row_size(idxType, i64(c.hp.idxDim))) }

// binder finds a file's tensors by name in the context they were loaded into, and keeps the first one it missed.
type binder struct {
	ctx     *C.struct_ggml_context
	missing string
}

func (bd *binder) get(name string) tensor {
	t := C.ggml_get_tensor(bd.ctx, cstr(name))
	if t == nil && bd.missing == "" {
		bd.missing = name
	}
	return t
}

func (bd *binder) opt(name string) tensor { return C.ggml_get_tensor(bd.ctx, cstr(name)) }

// mixer is a final stream mixer's weights, which write nothing back: p_norm, p_down and p_up.
func (bd *binder) mixer(p string) hcMixer {
	return hcMixer{norm: bd.get(p + "_norm.weight"), down: bd.get(p + "_down.weight"), up: bd.get(p + "_up.weight")}
}

// layerMixer is a block's stream mixer, with the write-back projection, merged into the low-rank one or not.
func (bd *binder) layerMixer(p string) hcMixer {
	m := hcMixer{norm: bd.get(p + "_norm.weight"), up: bd.get(p + "_up.weight")}
	if m.downInject = bd.opt(p + "_down_inject.weight"); m.downInject == nil {
		m.down, m.inject = bd.get(p+"_down.weight"), bd.get(p+"_inject.weight")
	}
	return m
}

// layer points block il at its tensors: a gated delta net (recurrent) or attention, sparse with qsa, and its PLE
// with ple.
func (bd *binder) layer(hp *hparams, il int, recurrent, qsa, ple bool) layer {
	get, opt := bd.get, bd.opt
	p := fmt.Sprintf("blk.%d.", il)
	L := layer{recurrent: recurrent}
	if hp.inkling {
		return bd.inkling(hp, il, L, p)
	}
	if hp.hc > 0 {
		L.hcAttn, L.hcFFN = bd.layerMixer(p+"hc_attn"), bd.layerMixer(p+"hc_ffn")
	} else {
		L.attnNorm, L.postNorm = get(p+"attn_norm.weight"), get(p+"post_attention_norm.weight")
	}
	if ple {
		L.ple = &pleWeights{key: get(p + "ple_key.weight"), value: get(p + "ple_value.weight"), normKey: get(p + "ple_norm_key.weight"),
			normQuery: get(p + "ple_norm_query.weight"), normConv: get(p + "ple_norm_conv.weight"), conv: get(p + "ple_conv1d.weight")}
	}
	if hp.nExpert == 0 {
		L.ffnGate, L.ffnUp, L.ffnDown = get(p+"ffn_gate.weight"), get(p+"ffn_up.weight"), get(p+"ffn_down.weight")
	} else {
		L.router, L.downExps = get(p+"ffn_gate_inp.weight"), get(p+"ffn_down_exps.weight")
		if L.gateUpExps = opt(p + "ffn_gate_up_exps.weight"); L.gateUpExps == nil {
			L.gateExps, L.upExps = get(p+"ffn_gate_exps.weight"), get(p+"ffn_up_exps.weight")
		}
		L.shGate, L.ffnGate = get(p+"ffn_gate_inp_shexp.weight"), get(p+"ffn_gate_shexp.weight")
		L.ffnUp, L.ffnDown = get(p+"ffn_up_shexp.weight"), get(p+"ffn_down_shexp.weight")
	}
	if L.recurrent {
		if L.qkvz = opt(p + "attn_qkv_gate.weight"); L.qkvz == nil {
			L.qkv, L.z = get(p+"attn_qkv.weight"), get(p+"attn_gate.weight")
		}
		if L.betaAlpha = opt(p + "ssm_beta_alpha.weight"); L.betaAlpha == nil {
			L.beta, L.alpha = get(p+"ssm_beta.weight"), get(p+"ssm_alpha.weight")
		}
		L.out, L.a, L.dt = get(p+"ssm_out.weight"), get(p+"ssm_a"), get(p+"ssm_dt.bias")
		L.conv, L.norm = get(p+"ssm_conv1d.weight"), get(p+"ssm_norm.weight")
		return L
	}
	L.q, L.k, L.v, L.o = get(p+"attn_q.weight"), get(p+"attn_k.weight"), get(p+"attn_v.weight"), get(p+"attn_output.weight")
	L.qNorm, L.kNorm = get(p+"attn_q_norm.weight"), get(p+"attn_k_norm.weight")
	if qsa {
		L.qsa, L.idxQ, L.idxK = true, get(p+"indexer.q_proj.weight"), get(p+"indexer.k_proj.weight")
		L.idxQN, L.idxKN = get(p+"indexer.q_norm.weight"), get(p+"indexer.k_norm.weight")
	}
	return L
}

// addCaches adds a layer's caches to what a position costs a session.
func (c *Chunk) addCaches(L *layer) {
	if !L.recurrent {
		c.nAttn++
	}
	if L.qsa {
		c.nQSA++
	}
}

// bind points the chunk's layers at their tensors.
func (c *Chunk) bind(tied bool) error {
	bd := &binder{ctx: c.ctx}
	if c.HasEmbed() || (tied && c.HasHead()) {
		c.embed = bd.get("token_embd.weight")
	} else if c.HasHead() && c.hp.inkling {
		c.embed = bd.opt("token_embd.weight")
	}
	if c.hp.inkling && c.HasEmbed() {
		c.tokNorm = bd.get("token_embd_norm.weight")
	} else if c.hp.inkling && c.HasHead() {
		c.tokNorm = bd.opt("token_embd_norm.weight")
	}
	if c.HasHead() {
		c.output = c.embed
		if !tied {
			c.output = bd.get("output.weight")
		} else if c.output == nil {
			c.output = bd.get("token_embd.weight")
		}
		if c.hp.hc > 0 {
			c.hcHead = bd.mixer("output_hc") // it is the output norm
		} else {
			c.norm = bd.get("output_norm.weight")
		}
		if c.hp.inkling {
			c.resQ = bd.get("output_res_query.weight")
		}
	}
	phys := make([]layer, 0, c.Layer1-c.Layer0)
	for il := c.Layer0; il < c.Layer1; il++ {
		L := bd.layer(&c.hp, il, c.hp.recurrent[il], c.hp.qsa != nil && c.hp.qsa[il], il == c.hp.ple)
		L.phys = il
		phys = append(phys, L)
	}
	add := func(L layer) {
		c.addCaches(&L)
		L.i = len(c.layers)
		c.layers = append(c.layers, L)
	}
	core0, core1 := max(c.hp.loopStart, c.Layer0), min(c.hp.loopEnd, c.Layer1)
	if c.hp.loopCount == 0 || core0 >= core1 {
		for _, L := range phys {
			add(L)
		}
	} else {
		start, end := core0-c.Layer0, core1-c.Layer0
		for _, L := range phys[:start] {
			add(L)
		}
		for pass := 0; pass < c.hp.loopCount; pass++ {
			for _, L := range phys[start:end] {
				add(L)
			}
		}
		for _, L := range phys[end:] {
			add(L)
		}
	}
	if bd.missing != "" {
		return fmt.Errorf("missing tensor %s", bd.missing)
	}
	if c.hp.inkling {
		for i := range c.layers {
			if b := c.layers[i].expBias; b != nil && int(C.ggml_nelements(b)) != c.hp.nExpert {
				return fmt.Errorf("blk.%d.exp_probs_b.bias has %d values, want %d", c.layers[i].phys, C.ggml_nelements(b), c.hp.nExpert)
			}
		}
	}
	return c.bindScales(c.ctx)
}

// Close frees the weights and the sessions' pool; sessions must be released first.
func (c *Chunk) Close() {
	for i := range c.graphs {
		c.graphs[i].free()
	}
	c.bank.free()
	c.pool.free()
	if c.ple != nil {
		syscall.Munmap(c.ple.mm)
	}
	c.stopPager()
	c.mtp.free()
	c.dspark.free()
	c.freeNeutrals()
	if c.buf != nil {
		C.ggml_backend_buffer_free(c.buf)
	}
	if c.ctx != nil {
		C.ggml_free(c.ctx)
	}
	*c = Chunk{}
}

// Bytes is the device memory the weights take.
func (c *Chunk) Bytes() int64 { return int64(C.ggml_backend_buffer_get_size(c.buf)) }
