//go:build ggml

package ggml

/*
#include "cgo.h"
*/
import "C"

import (
	"fmt"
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
	i                          int         // the layer's place in its chunk
	page                       *pagedLayer // its routed experts, when only some of them are on the device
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
	hcHead         hcMixer    // qwen4exp: the final stream mixer, in place of the output norm
	ple            *hostTable // qwen4exp: the n-gram embedding table, on the host of the chunk with the PLE layer
	layers         []layer
	nAttn, nQSA    int
	kvType         C.enum_ggml_type // of a session's K and V caches
	sched          C.ggml_backend_sched_t
	prev           *builder // the last pass's graph, still allocated: the next pass reruns it if its key matches
	maxPos         int
	fellBack       bool // an op of a pass ran on the CPU, which was logged
	pager               // routed experts kept on the host, and the stop after each layer's routing (paging.go)
}

func (c *Chunk) NLayers() int { return c.hp.nLayer }

// Hidden is the width of a token's hidden state between chunks: the embedding size, times the stream count for a
// model with hyper-connections.
func (c *Chunk) Hidden() int    { return c.hp.embd * max(1, c.hp.hc) }
func (c *Chunk) Vocab() int     { return c.hp.vocab }
func (c *Chunk) HasEmbed() bool { return c.Layer0 == 0 }
func (c *Chunk) HasHead() bool  { return c.Layer1 == c.hp.nLayer }

// MaxPos is the most positions a session may reach.
func (c *Chunk) MaxPos() int { return c.maxPos }

// KVBytesPerPos is the most that one more position costs a session: K and V of every attention layer, and the raw
// indexer key of every sparse one, which past the positions a session passes while dense is a pooled key for each
// kpool of them (Chunk.kvBytes).
func (c *Chunk) KVBytesPerPos() int64 { return int64(2*c.nAttn*c.kvRow() + c.nQSA*c.idxRow()) }

// kvRow is the bytes of a position's keys, or values, in a layer's cache.
func (c *Chunk) kvRow() int { return int(C.ggml_row_size(c.kvType, i64(c.hp.nHeadKV*c.hp.headDim))) }

// idxType is the type a session keeps the sparse attention's indexer keys in, the raw and the pooled ones: float16,
// as llama.cpp keeps them next to a float16 cache (its indexer's cache takes the K cache's type). A key is rounded
// when it is stored, and pooled and scored as it is stored (sparseMask): a token's pick turns on that rounding once
// it chooses among many blocks. The keys are float16 next to an 8-bit cache too.
const idxType = C.GGML_TYPE_F16

// idxRow is the bytes of an indexer key.
func (c *Chunk) idxRow() int { return int(C.ggml_row_size(idxType, i64(c.hp.idxDim))) }

// bind points the chunk's layers at their tensors.
func (c *Chunk) bind(tied bool) error {
	var missing string
	get := func(name string) tensor {
		t := C.ggml_get_tensor(c.ctx, cstr(name))
		if t == nil && missing == "" {
			missing = name
		}
		return t
	}
	opt := func(name string) tensor { return C.ggml_get_tensor(c.ctx, cstr(name)) }
	mixer := func(p string) hcMixer {
		return hcMixer{norm: get(p + "_norm.weight"), down: get(p + "_down.weight"), up: get(p + "_up.weight")}
	}
	layerMixer := func(p string) hcMixer { // with the write-back projection, merged into the low-rank one or not
		m := hcMixer{norm: get(p + "_norm.weight"), up: get(p + "_up.weight")}
		if m.downInject = opt(p + "_down_inject.weight"); m.downInject == nil {
			m.down, m.inject = get(p+"_down.weight"), get(p+"_inject.weight")
		}
		return m
	}
	hc := c.hp.hc > 0
	if c.HasEmbed() || (tied && c.HasHead()) {
		c.embed = get("token_embd.weight")
	}
	if c.HasHead() {
		c.output = c.embed
		if !tied {
			c.output = get("output.weight")
		}
		if hc {
			c.hcHead = mixer("output_hc") // it is the output norm
		} else {
			c.norm = get("output_norm.weight")
		}
	}
	for il := c.Layer0; il < c.Layer1; il++ {
		p := fmt.Sprintf("blk.%d.", il)
		L := layer{recurrent: c.hp.recurrent[il]}
		if hc {
			L.hcAttn, L.hcFFN = layerMixer(p+"hc_attn"), layerMixer(p+"hc_ffn")
		} else {
			L.attnNorm, L.postNorm = get(p+"attn_norm.weight"), get(p+"post_attention_norm.weight")
		}
		if il == c.hp.ple {
			L.ple = &pleWeights{key: get(p + "ple_key.weight"), value: get(p + "ple_value.weight"), normKey: get(p + "ple_norm_key.weight"),
				normQuery: get(p + "ple_norm_query.weight"), normConv: get(p + "ple_norm_conv.weight"), conv: get(p + "ple_conv1d.weight")}
		}
		if c.hp.nExpert == 0 {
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
		} else {
			L.q, L.k, L.v, L.o = get(p+"attn_q.weight"), get(p+"attn_k.weight"), get(p+"attn_v.weight"), get(p+"attn_output.weight")
			L.qNorm, L.kNorm = get(p+"attn_q_norm.weight"), get(p+"attn_k_norm.weight")
			c.nAttn++
			if c.hp.qsa != nil && c.hp.qsa[il] {
				L.qsa, L.idxQ, L.idxK = true, get(p+"indexer.q_proj.weight"), get(p+"indexer.k_proj.weight")
				L.idxQN, L.idxKN = get(p+"indexer.q_norm.weight"), get(p+"indexer.k_norm.weight")
				c.nQSA++
			}
		}
		L.i = len(c.layers)
		c.layers = append(c.layers, L)
	}
	if missing != "" {
		return fmt.Errorf("missing tensor %s", missing)
	}
	return nil
}

// Close frees the weights; sessions must be released first.
func (c *Chunk) Close() {
	if c.prev != nil {
		C.ggml_free(c.prev.ctx)
	}
	if c.ple != nil {
		syscall.Munmap(c.ple.mm)
	}
	c.stopPager()
	if c.sched != nil {
		C.ggml_backend_sched_free(c.sched)
	}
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
