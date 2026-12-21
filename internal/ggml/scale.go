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
	"slices"
	"strings"
	"unsafe"
)

// Scales of weights. A matrix of a type ggml_needs_scale names (NVFP4, whose blocks of 16 values carry an FP8 scale
// of a narrow range, and FP8 itself) may hold its values divided by a scale, and ggml_mul_mat aborts on it: a product
// takes ggml_mul_mat_ext, which multiplies each output channel by the weight's scale (scale_a) and is told the
// quantization scale of the input (scale_b). ggml 1.2.0's kernels read the first only: where they round the input
// (ggml-cpu and ggml-cuda to 8 bits, ggml-cuda's batched kernels on a Blackwell card to 4), they work its scale out
// themselves, and ggml-metal does not round it.
//
// A file names a weight's scales after it, <name>.scale and <name>.input_scale beside <name>.weight, in F32: one
// value, or the weight's one for each of its rows; for a stack of routed experts one an expert, or the weight's one
// for each row of each. That is how the NVFP4 conversions that keep scales carry them, for the routed experts. A file
// with NVFP4 matrices and no scale tensors, as ggml's quantizer writes one, holds the values themselves, so its scale
// is 1, and a product on such a matrix is given that (ones).
//
// Every product on a weight is mm or mmID. For a weight whose type needs no scale and whose file has none they build
// the node ggml_mul_mat does, so a file without NVFP4 gets the graphs it always got.

// scales are a weight's own scale and its input's, nil where its products take none.
type scales struct{ a, b tensor }

// neutral is a tensor of ones (Chunk.ones) and the memory it lives in.
type neutral struct {
	t   tensor
	ctx *C.struct_ggml_context
	buf C.ggml_backend_buffer_t
}

// scaleOf splits a scale tensor's name into its weight's name and whether it is the input's scale.
func scaleOf(name string) (weight string, input, ok bool) {
	if base, ok := strings.CutSuffix(name, ".input_scale"); ok {
		return base + ".weight", true, true
	}
	base, ok := strings.CutSuffix(name, ".scale")
	return base + ".weight", false, ok
}

// multiplied reports whether the engine reads the named weight through mm or mmID, where a scale applies: not the
// token tables, whose rows it gathers, nor a conv's kernel or a norm's gains.
func multiplied(weight string) bool {
	return !strings.Contains(weight, "token_embd") && !strings.Contains(weight, "conv1d") && !strings.Contains(weight, "norm")
}

// bindScales hangs the scale tensors among ctx's on their weights, and a scale of 1 on every weight there whose type
// needs one and has none. A scale tensor that no product of the engine's would take, or whose shape ggml would abort
// on, fails the load.
func (c *Chunk) bindScales(ctx *C.struct_ggml_context) error {
	start, ones := len(c.scale), 0
	set := func(w tensor, f func(*scales)) {
		if c.scale == nil {
			c.scale = map[tensor]scales{}
		}
		s := c.scale[w]
		f(&s)
		c.scale[w] = s
	}
	for s := C.ggml_get_first_tensor(ctx); s != nil; s = C.ggml_get_next_tensor(ctx, s) {
		name := C.GoString(C.ggml_get_name(s))
		weight, input, ok := scaleOf(name)
		if !ok {
			continue
		}
		w := C.ggml_get_tensor(ctx, cstr(weight))
		one := s.ne[0] == 1 && s.ne[1] == 1 && s.ne[2] == 1 && s.ne[3] == 1
		vec := s.ne[1] == 1 && s.ne[2] == 1 && s.ne[3] == 1
		switch stack := routedExperts(weight); {
		case w == nil || !multiplied(weight):
			return fmt.Errorf("scale tensor %s: the engine applies a scale at a matrix product, and reads no %s through one in these layers", name, weight)
		case s._type != C.GGML_TYPE_F32:
			return fmt.Errorf("scale tensor %s is %s, not F32", name, C.GoString(C.ggml_type_name(s._type)))
		case one: // for the whole weight
		case stack && vec && s.ne[0] == w.ne[2]: // one an expert
		case stack && !input && s.ne[0] == w.ne[1] && s.ne[1] == w.ne[2] && s.ne[2] == 1 && s.ne[3] == 1: // one for each row of each
		case !stack && !input && vec && s.ne[0] == w.ne[1]: // one for each row
		default:
			return fmt.Errorf("scale tensor %s is [%d, %d, %d]: no scale that ggml's product takes for a weight of [%d, %d, %d]", name,
				int64(s.ne[0]), int64(s.ne[1]), int64(s.ne[2]), int64(w.ne[0]), int64(w.ne[1]), int64(w.ne[2]))
		}
		set(w, func(sc *scales) {
			if input {
				sc.b = s
			} else {
				sc.a = s
			}
		})
	}
	for w := C.ggml_get_first_tensor(ctx); w != nil; w = C.ggml_get_next_tensor(ctx, w) {
		if !bool(C.ggml_needs_scale(w._type)) || c.scale[w].a != nil {
			continue
		}
		n := C.int64_t(1)
		if routedExperts(C.GoString(C.ggml_get_name(w))) {
			n = w.ne[2]
		}
		o, err := c.ones(n)
		if err != nil {
			return err
		}
		set(w, func(sc *scales) { sc.a = o })
		ones++
	}
	if n := len(c.scale) - start; n > 0 {
		log.Printf("ggml: %d matrices take a scale at their products: %d from the file's scale tensors, %d a scale of 1 (their type needs one and the file has none)", n, n-ones, ones)
	}
	return nil
}

// ones is a scale of 1: n ones on the device. A matrix takes one value and a stack of experts one an expert: the two
// forms ggml-cuda folds into its matmul kernels' last step, and keeps its fusion of an FFN's gate, up and activation
// for.
func (c *Chunk) ones(n C.int64_t) (tensor, error) {
	for _, o := range c.neutrals {
		if o.t.ne[0] == n {
			return o.t, nil
		}
	}
	o := neutral{ctx: C.new_ctx(1, 0)}
	o.t = C.ggml_new_tensor_1d(o.ctx, C.GGML_TYPE_F32, n)
	if o.buf = C.ggml_backend_alloc_ctx_tensors(o.ctx, backend); o.buf == nil {
		C.ggml_free(o.ctx)
		return nil, errors.New("ggml: out of device memory for the weights")
	}
	v := slices.Repeat([]float32{1}, int(n))
	C.ggml_backend_tensor_set(o.t, unsafe.Pointer(&v[0]), 0, C.ggml_nbytes(o.t))
	c.neutrals = append(c.neutrals, o)
	return o.t, nil
}

func (c *Chunk) freeNeutrals() {
	for _, o := range c.neutrals {
		C.ggml_backend_buffer_free(o.buf)
		C.ggml_free(o.ctx)
	}
}

// scalesOf are the scales of the weight w, or of the weight w is a reshape of.
func (c *Chunk) scalesOf(w tensor) scales {
	if w.view_src != nil {
		w = w.view_src
	}
	return c.scale[w]
}

// mm is the matrix product of the weight w and x, with w's scales where it has them.
func (b *builder) mm(w, x tensor) tensor {
	s := b.c.scalesOf(w)
	return C.ggml_mul_mat_ext(b.ctx, w, x, s.a, s.b)
}

// mmID is the product of each row of x with the matrix that ids picks for it from the stack w, scaled likewise.
func (b *builder) mmID(w, x, ids tensor) tensor {
	s := b.c.scalesOf(w)
	return C.ggml_mul_mat_id_ext(b.ctx, w, x, ids, s.a, s.b)
}
