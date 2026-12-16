//go:build ggml

package ggml

/*
#include "cgo.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

type hparams struct {
	nLayer, embd, vocab     int
	nHead, nHeadKV, headDim int
	nRot, nCtxOrig          int
	sections                [4]C.int
	ropeBase, eps           float32
	convK, sK, hK, sV, hV   int // gated delta net: conv width, key head size and count, value head size and count
	recurrent               []bool
	nExpert, nExpertUsed    int // qwen35moe, qwen4exp; 0 for dense qwen35
	expScale                float32
	gateSigmoid             bool // the gated delta net's output gate is a sigmoid (qwen4exp), else a silu
	// qwen4exp
	hc, hcLowRank                                int // hyper-connection streams (0: none) and their low rank
	ple                                          int // the layer with the PLE n-gram embedding, -1: none
	pleNgram, pleHeadsPerNgram, pleConvK, pleDim int
	pleEOS                                       int64
	pleMult, pleOffsets, pleVocab                []uint64
	// qwen4exp sparse attention (QSA): positions per pooled block (0: no sparse layers), blocks a token attends to, the
	// indexer's heads and head size, and which layers attend sparsely
	kpool, idxTop, idxHeads, idxDim int
	qsa                             []bool
	mtpQSA                          bool // the block after the model's layers, the MTP head's, attends sparsely: said by a file that holds it
}

func (hp *hparams) convDim() int { return 2*hp.sK*hp.hK + hp.sV*hp.hV }

func readHparams(g *C.struct_gguf_context) (hparams, error) {
	r := &reader{g: g}
	r.arch = r.str("general.architecture")
	if r.err == nil && r.arch != "qwen35" && r.arch != "qwen35moe" && r.arch != "qwen4exp" {
		return hparams{}, fmt.Errorf("architecture %q: this engine runs qwen35, qwen35moe and qwen4exp only so far", r.arch)
	}
	hp := hparams{
		nLayer: r.u32("block_count") - r.u32opt("nextn_predict_layers"), embd: r.u32("embedding_length"),
		nHead: r.u32("attention.head_count"), nHeadKV: r.u32("attention.head_count_kv"), headDim: r.u32("attention.key_length"),
		nRot: r.u32("rope.dimension_count"), nCtxOrig: r.u32("context_length"), ropeBase: r.f32("rope.freq_base"),
		eps: r.f32("attention.layer_norm_rms_epsilon"), convK: r.u32("ssm.conv_kernel"), sK: r.u32("ssm.state_size"),
		hK: r.u32("ssm.group_count"), hV: r.u32("ssm.time_step_rank"), ple: -1,
	}
	for i, v := range r.ints("rope.dimension_sections", false) {
		if i < len(hp.sections) {
			hp.sections[i] = C.int(v)
		}
	}
	interval, inner := r.u32("full_attention_interval"), r.u32("ssm.inner_size")
	if r.arch != "qwen35" {
		hp.nExpert, hp.nExpertUsed, hp.expScale = r.u32("expert_count"), r.u32("expert_used_count"), r.f32opt("expert_weights_scale")
		if r.err == nil && (hp.nExpert <= 0 || hp.nExpertUsed <= 0 || hp.nExpertUsed > hp.nExpert) {
			return hparams{}, fmt.Errorf("%d experts, %d per token", hp.nExpert, hp.nExpertUsed)
		}
	}
	if r.arch == "qwen4exp" {
		readQwen4exp(r, &hp)
	}
	if r.err != nil {
		return hparams{}, r.err
	}
	if hp.hV > 0 {
		hp.sV = inner / hp.hV
	}
	for il := 0; il < hp.nLayer; il++ {
		hp.recurrent = append(hp.recurrent, interval > 0 && (il+1)%interval != 0)
	}
	if hp.nLayer <= 0 || hp.embd <= 0 || hp.nHead <= 0 || hp.nHeadKV <= 0 || hp.nHead%hp.nHeadKV != 0 || hp.headDim <= 0 ||
		hp.sK <= 0 || hp.sK != hp.sV || hp.hK <= 0 || hp.hV%hp.hK != 0 || hp.convK < 2 {
		return hparams{}, fmt.Errorf("unsupported %s shapes %+v", r.arch, hp)
	}
	if hp.ple >= 0 && (hp.ple >= hp.nLayer || !hp.recurrent[hp.ple]) {
		return hparams{}, fmt.Errorf("PLE layer %d is not a linear attention layer of %d", hp.ple, hp.nLayer)
	}
	for il, sparse := range hp.qsa {
		if sparse && hp.recurrent[il] {
			return hparams{}, fmt.Errorf("layer %d has a sparse-attention compress ratio but is a linear attention layer", il)
		}
	}
	return hp, nil
}

// reader reads GGUF metadata of the model's architecture, keeping the first error. It checks each value's type first,
// since ggml aborts the process on a mismatch.
type reader struct {
	g    *C.struct_gguf_context
	arch string
	err  error
}

func (r *reader) find(key string, want C.enum_gguf_type, optional bool) C.int64_t {
	if r.err != nil {
		return -1
	}
	if r.arch != "" {
		key = r.arch + "." + key
	}
	id := C.gguf_find_key(r.g, cstr(key))
	switch {
	case id < 0 && !optional:
		r.err = fmt.Errorf("missing metadata %s", key)
	case id >= 0 && C.gguf_get_kv_type(r.g, id) != want:
		r.err = fmt.Errorf("metadata %s has type %d, want %d", key, int(C.gguf_get_kv_type(r.g, id)), int(want))
		id = -1
	}
	return id
}

func (r *reader) u32(key string) int {
	if id := r.find(key, C.GGUF_TYPE_UINT32, false); id >= 0 {
		return int(C.gguf_get_val_u32(r.g, id))
	}
	return 0
}

func (r *reader) u32opt(key string) int {
	if id := r.find(key, C.GGUF_TYPE_UINT32, true); id >= 0 {
		return int(C.gguf_get_val_u32(r.g, id))
	}
	return 0
}

func (r *reader) f32(key string) float32 {
	if id := r.find(key, C.GGUF_TYPE_FLOAT32, false); id >= 0 {
		return float32(C.gguf_get_val_f32(r.g, id))
	}
	return 0
}

func (r *reader) f32opt(key string) float32 {
	if id := r.find(key, C.GGUF_TYPE_FLOAT32, true); id >= 0 {
		return float32(C.gguf_get_val_f32(r.g, id))
	}
	return 0
}

func (r *reader) str(key string) string {
	if id := r.find(key, C.GGUF_TYPE_STRING, false); id >= 0 {
		return C.GoString(C.gguf_get_val_str(r.g, id))
	}
	return ""
}

// ints reads an array of 32- or 64-bit integers (negative int32 values wrap: none of the arrays read here holds one).
func (r *reader) ints(key string, optional bool) []uint64 {
	id := r.find(key, C.GGUF_TYPE_ARRAY, optional)
	if id < 0 {
		return nil
	}
	n, p := int(C.gguf_get_arr_n(r.g, id)), C.gguf_get_arr_data(r.g, id)
	out := make([]uint64, n)
	switch C.gguf_get_arr_type(r.g, id) {
	case C.GGUF_TYPE_INT32, C.GGUF_TYPE_UINT32:
		for i, v := range unsafe.Slice((*uint32)(p), n) {
			out[i] = uint64(v)
		}
	case C.GGUF_TYPE_INT64, C.GGUF_TYPE_UINT64:
		copy(out, unsafe.Slice((*uint64)(p), n))
	default:
		r.err = fmt.Errorf("metadata %s.%s is not an integer array", r.arch, key)
	}
	return out
}
