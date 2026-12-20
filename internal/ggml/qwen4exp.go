//go:build ggml

package ggml

// qwen4exp (Qwen3.8-Flash-Next, Qwen4-35B-A3B), following llama.cpp's src/models/qwen4exp.cpp (v0.9.0, the PLE's
// conv as in v1.1.1): the Qwen3.5 mixers and experts, with hyper-connections in place of the layer norms (hc residual
// streams per token, each block reading a gated mix of them and writing back with a weight per stream), a PLE n-gram
// embedding at one layer, and sparse attention (QSA) on the full-attention layers: a token attends to the best blocks
// of its context, as an indexer scores them, plus its own incomplete block.

/*
#include <string.h>
#include <ggml.h>
#include <gguf.h>

// gather_rows dequantizes rows of a table in ggml's type t into dst, k floats each.
static void gather_rows(enum ggml_type t, const char *table, size_t row_size, const int32_t *rows, int n, int64_t k, float *dst) {
	const struct ggml_type_traits *tr = ggml_get_type_traits(t);
	for (int i = 0; i < n; i++) {
		const char *src = table + (size_t) rows[i] * row_size;
		if (t == GGML_TYPE_F32) {
			memcpy(dst + i*k, src, k * sizeof(float));
		} else {
			tr->to_float(src, dst + i*k, k);
		}
	}
}

static int can_dequantize(enum ggml_type t) { return t == GGML_TYPE_F32 || ggml_get_type_traits(t)->to_float != NULL; }
*/
import "C"

import (
	"errors"
	"fmt"
	"log"
	"math"
	"os"
	"syscall"
	"unsafe"
)

// hcMixer is a hyper-connection mixer's weights: the per-stream norm gains (stored flat, [embd*hc]), the low-rank
// gate projections, and the per-stream write-back projection (nil for the final mixer), or in place of down and inject
// the two merged, [down rows | inject rows].
type hcMixer struct{ norm, down, up, inject, downInject tensor }

type pleWeights struct{ key, value, normKey, normQuery, normConv, conv tensor }

func readQwen4exp(r *reader, hp *hparams) {
	hp.gateSigmoid = true
	hp.hc, hp.hcLowRank = r.u32("hyper_connection.count"), r.u32("hyper_connection.low_rank")
	ratios := r.ints("attention.compress_ratios", true)
	for _, ratio := range ratios {
		if ratio > 0 && hp.kpool == 0 {
			hp.kpool = int(ratio)
		}
		if ratio > 0 && ratio != uint64(hp.kpool) && r.err == nil {
			r.err = fmt.Errorf("sparse attention layers with compress ratios %d and %d: llama.cpp takes one", hp.kpool, ratio)
		}
	}
	if hp.kpool > 0 {
		top := r.u32("attention.indexer.top_k")
		hp.idxHeads, hp.idxDim = r.u32("attention.indexer.head_count"), r.u32("attention.indexer.key_length")
		if r.err == nil && (hp.kpool < 2 || top%hp.kpool != 0 || hp.idxHeads <= 0 || hp.idxDim <= 0) {
			r.err = fmt.Errorf("unsupported sparse attention: compress ratio %d, budget %d, indexer of %d heads of %d", hp.kpool, top, hp.idxHeads, hp.idxDim)
		}
		hp.idxTop = top / hp.kpool
		hp.qsa = make([]bool, hp.nLayer)
		for il := range hp.qsa {
			hp.qsa[il] = il < len(ratios) && ratios[il] > 0
		}
		hp.mtpQSA = len(ratios) > hp.nLayer && ratios[hp.nLayer] > 0
	}
	layers := r.ints("ple.layers", true)
	if len(layers) == 0 || r.err != nil {
		return
	}
	hp.ple, hp.pleNgram, hp.pleHeadsPerNgram = int(layers[0]), r.u32("ple.ngram_size"), r.u32("ple.heads_per_ngram")
	hp.pleConvK, hp.pleDim, hp.pleEOS = r.u32("ple.conv_kernel"), r.u32("embedding_length_per_layer_input"), int64(r.u32("ple.eos_token_id"))
	hp.pleMult, hp.pleOffsets, hp.pleVocab = r.ints("ple.layer_multipliers", false), r.ints("ple.head_offsets", false), r.ints("ple.head_vocab_sizes", false)
	nh := (hp.pleNgram - 1) * hp.pleHeadsPerNgram
	switch {
	case r.err != nil:
	case len(layers) != 1 || hp.hc < 2 || hp.pleNgram < 2 || hp.pleConvK < 1 || nh*hp.pleDim != hp.embd ||
		len(hp.pleMult) < hp.pleNgram || len(hp.pleOffsets) < nh || len(hp.pleVocab) < nh:
		r.err = errQwen4exp
	}
	for h := 0; r.err == nil && h < nh; h++ {
		if hp.pleVocab[h] == 0 || hp.pleOffsets[h]+hp.pleVocab[h] > math.MaxInt32 {
			r.err = errQwen4exp
		}
	}
}

var errQwen4exp = errors.New("unsupported qwen4exp hyper-connection or PLE metadata")

// pleRows hashes each token's n-grams, the token and the pleNgram-1 before it (prev holds the previous passes' last
// ones), into rows of the PLE table, as llama.cpp's llm_graph_input_qwen4exp_ple does. A missing predecessor (before
// the sequence starts) reads as EOS, and so does everything at or before an EOS predecessor.
func (c *Chunk) pleRows(prev, tokens []int32) []int32 {
	hp := &c.hp
	nh := (hp.pleNgram - 1) * hp.pleHeadsPerNgram
	all := append(append(make([]int32, 0, len(prev)+len(tokens)), prev...), tokens...)
	rows := make([]int32, nh*len(tokens))
	ctx := make([]int64, hp.pleNgram)
	for i := range tokens {
		p := len(prev) + i
		ctx[0] = int64(all[p])
		cut := false
		for s := 1; s < hp.pleNgram; s++ {
			t := int64(-1)
			if !cut && p-s >= 0 {
				t = int64(all[p-s])
			}
			cut = cut || t < 0 || t == hp.pleEOS
			ctx[s] = t
			if cut {
				ctx[s] = hp.pleEOS
			}
		}
		for n := 2; n <= hp.pleNgram; n++ {
			mixed := uint64(ctx[0]) * hp.pleMult[0]
			for j := 1; j < n; j++ {
				mixed ^= uint64(ctx[j]) * hp.pleMult[j]
			}
			for g := 0; g < hp.pleHeadsPerNgram; g++ {
				h := (n-2)*hp.pleHeadsPerNgram + g
				rows[i*nh+h] = int32(mixed%hp.pleVocab[h] + hp.pleOffsets[h])
			}
		}
	}
	return rows
}

// hostTable is the PLE n-gram table, read from the mapped model file on the host: a pass needs only nh rows per token
// of a table too large for most devices (35 GB in Qwen3.8-Flash-Next's Q5_0), as llama.cpp keeps it too.
type hostTable struct {
	mm      []byte // the mapped file, unmapped by Close
	data    []byte // the table within it
	typ     C.enum_ggml_type
	rowSize int
	dim     int
}

// mapTable maps the PLE table and checks that every row the n-gram hash can produce lies inside it.
func mapTable(shards []shard, hp *hparams) (*hostTable, error) {
	const name = "per_layer_token_embd.weight"
	i, t := metaTensor(shards, name)
	if t == nil {
		return nil, fmt.Errorf("missing tensor %s", name)
	}
	need := uint64(0)
	for h := 0; h < (hp.pleNgram-1)*hp.pleHeadsPerNgram; h++ {
		need = max(need, hp.pleOffsets[h]+hp.pleVocab[h])
	}
	if int(t.ne[0]) != hp.pleDim || uint64(t.ne[1]) < need || C.can_dequantize(t._type) == 0 {
		return nil, fmt.Errorf("%s is %s [%d, %d], want rows of %d with at least %d of them", name,
			C.GoString(C.ggml_type_name(t._type)), int64(t.ne[0]), int64(t.ne[1]), hp.pleDim, need)
	}
	f, err := os.Open(shards[i].path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	mm, err := syscall.Mmap(int(f.Fd()), 0, int(st.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("mmap %s: %w", shards[i].path, err)
	}
	g := shards[i].g
	off := int(C.gguf_get_data_offset(g)) + int(C.gguf_get_tensor_offset(g, C.gguf_find_tensor(g, cstr(name))))
	n := int(C.ggml_nbytes(t))
	if off+n > len(mm) {
		syscall.Munmap(mm)
		return nil, fmt.Errorf("tensor %s lies outside %s", name, shards[i].path)
	}
	log.Printf("ggml: the %.2f GB n-gram table stays on the host, read from %s", float64(n)/1e9, shards[i].path)
	return &hostTable{mm: mm, data: mm[off : off+n], typ: t._type, rowSize: int(C.ggml_row_size(t._type, t.ne[0])), dim: hp.pleDim}, nil
}

// gather returns the given rows of the table as floats, one after another.
func (t *hostTable) gather(rows []int32) []float32 {
	out := make([]float32, len(rows)*t.dim)
	C.gather_rows(t.typ, (*C.char)(unsafe.Pointer(&t.data[0])), C.size_t(t.rowSize), (*C.int32_t)(unsafe.Pointer(&rows[0])),
		C.int(len(rows)), C.int64_t(t.dim), (*C.float)(unsafe.Pointer(&out[0])))
	return out
}

// buildHC runs the layers on the hc-stream residual: the embedding repeated into every stream on the first chunk,
// else the previous chunk's streams. It returns the wanted rows' streams, or with head their logits; nil when none is
// wanted.
func (b *builder) buildHC(x tensor) tensor {
	c, ctx, hp, T := b.c, b.ctx, &b.c.hp, b.T
	D, hc := i64(hp.embd), i64(hp.hc)
	var res tensor
	if c.HasEmbed() {
		res = C.ggml_repeat_4d(ctx, C.ggml_reshape_3d(ctx, x, D, 1, i64(T)), D, hc, i64(T), 1)
	} else {
		res = C.ggml_reshape_3d(ctx, x, D, hc, i64(T))
	}
	if c.ple != nil { // the heads' rows of a token side by side, as get_rows on the table would lay them out
		b.pleEmb = b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F32, i64(hp.pleDim*(hp.pleNgram-1)*hp.pleHeadsPerNgram), i64(T)))
	}
	for i := range c.layers {
		res = b.layerHC(i, res, i == len(c.layers)-1)
	}
	if b.catchUp { // the MTP head's block, over every row
		b.mtpRows(res)
	}
	if b.want == 0 {
		return nil
	}
	if res = b.wanted(res, 2); !b.head {
		return C.ggml_reshape_2d(ctx, res, D*hc, i64(b.want))
	}
	mixed, _ := b.hcMix(res, &c.hcHead, false) // the final mixer is the output norm
	return C.ggml_mul_mat(ctx, c.output, mixed)
}

// layerHC is one block: the PLE where it sits, then each of the token mixer and the FFN reads a mix of the streams and
// is added back into every stream with that stream's weight. In the last layer of a cropping pass the token mixer
// still runs every row, for the sessions' state, and the rest runs the wanted rows only, as in llama.cpp, or nothing
// (nil) when no row is wanted.
func (b *builder) layerHC(i int, res tensor, last bool) tensor {
	L := &b.c.layers[i]
	if L.ple != nil {
		res = b.ple(i, L.ple, res)
	}
	cur, inject := b.hcMix(res, &L.hcAttn, true)
	if L.recurrent {
		cur = b.deltaNet(i, L, cur)
	} else {
		cur = b.attention(i, L, cur)
	}
	if last && b.crop {
		if b.want == 0 {
			return nil
		}
		cur, inject, res = b.wanted(cur, 1), b.wanted(inject, 1), b.wanted(res, 2)
	}
	res = b.hcCombine(res, cur, inject)
	cur, inject = b.hcMix(res, &L.hcFFN, true)
	return b.hcCombine(res, b.ffn(L, cur), inject)
}

// hcMix is build_hc_mix: an RMS norm per stream, a low-rank gate per element, the gated streams' mean as the block
// input, and with an inject projection the block's write-back weights. Layers use the fused op, as llama.cpp does on
// backends that have it; the final mixer the plain one.
func (b *builder) hcMix(x tensor, m *hcMixer, fused bool) (mixed, inject tensor) {
	ctx, hp := b.ctx, &b.c.hp
	D, hc, T := x.ne[0], i64(hp.hc), x.ne[2]
	inv := C.float(1 / float32(hp.hc))
	xn := C.ggml_mul(ctx, C.ggml_rms_norm(ctx, x, C.float(hp.eps)), C.ggml_reshape_2d(ctx, m.norm, D, hc))
	xn = C.ggml_reshape_2d(ctx, xn, D*hc, T)
	var lo tensor
	if m.downInject != nil { // one matmul, scaled, then the low-rank rows and the inject rows
		li := C.ggml_scale(ctx, C.ggml_mul_mat(ctx, m.downInject, xn), inv)
		nlo := li.ne[0] - hc
		lo = C.ggml_view_2d(ctx, li, nlo, T, li.nb[1], 0)
		inject = C.ggml_view_2d(ctx, li, hc, T, li.nb[1], C.ggml_row_size(li._type, nlo))
	} else {
		lo = C.ggml_scale(ctx, C.ggml_mul_mat(ctx, m.down, xn), inv)
	}
	gate := C.ggml_mul_mat(ctx, m.up, C.ggml_silu(ctx, lo))
	if fused {
		mixed = C.ggml_dsv4_hc_pre_gated(ctx, C.ggml_reshape_3d(ctx, xn, D, hc, T), C.ggml_reshape_3d(ctx, gate, D, hc, T), inv)
	} else {
		gated := C.ggml_reshape_3d(ctx, C.ggml_mul(ctx, xn, C.ggml_sigmoid(ctx, gate)), D, hc, T)
		stride := C.ggml_row_size(gated._type, D) * C.size_t(hc)
		mixed = C.ggml_cont(ctx, C.ggml_view_2d(ctx, gated, D, T, stride, 0))
		for s := C.int64_t(1); s < hc; s++ {
			mixed = C.ggml_add(ctx, mixed, C.ggml_view_2d(ctx, gated, D, T, stride, C.ggml_row_size(gated._type, D)*C.size_t(s)))
		}
		mixed = C.ggml_scale(ctx, mixed, inv)
	}
	if m.inject != nil {
		inject = C.ggml_scale(ctx, C.ggml_mul_mat(ctx, m.inject, xn), inv)
	}
	return mixed, inject
}

// hcCombine is build_hc_combine: every stream adds the block output, weighted by 2*sigmoid of its inject value.
func (b *builder) hcCombine(res, out, inject tensor) tensor {
	ctx := b.ctx
	return C.ggml_dsv4_hc_post(ctx, out, res, C.ggml_scale(ctx, C.ggml_sigmoid(ctx, inject), 2), nil)
}

// ple is build_ple: the n-gram embedding, gated per stream against the residual, plus a depthwise causal conv over it
// (dilated by the n-gram size), whose input history each lane's session keeps. The conv is an im2col and a matmul, as
// llama.cpp v1.1.1 builds it. In v0.9.0 it was a sum of shifted copies, which is the same but for its rounding:
// enough to move a pick of experts or of blocks in a long prompt (Qwen4-35B-A3B's logits by 0.6 after 279 tokens).
// llama.cpp's versions after v1.1.1 use a direct depthwise conv where the backend has one.
func (b *builder) ple(i int, w *pleWeights, res tensor) tensor {
	ctx, hp, T := b.ctx, &b.c.hp, i64(b.T)
	D, hc := i64(hp.embd), i64(hp.hc)
	hcd := D * hc
	grouped := func(x, g tensor) tensor { // RMS norm per stream, [embd, hc] gains stored flat
		return C.ggml_mul(ctx, C.ggml_rms_norm(ctx, C.ggml_reshape_3d(ctx, x, D, hc, T), C.float(hp.eps)), C.ggml_reshape_2d(ctx, g, D, hc))
	}
	key := grouped(C.ggml_mul_mat(ctx, w.key, b.pleEmb), w.normKey)
	value := C.ggml_mul_mat(ctx, w.value, b.pleEmb)
	s := C.ggml_scale(ctx, C.ggml_sum_rows(ctx, C.ggml_mul(ctx, key, grouped(res, w.normQuery))), C.float(1/math.Sqrt(float64(hp.embd))))
	mag := C.ggml_sqrt(ctx, C.ggml_clamp(ctx, C.ggml_abs(ctx, s), 1e-6, C.float(math.Inf(1))))
	gate := C.ggml_sigmoid(ctx, C.ggml_mul(ctx, C.ggml_sgn(ctx, s), mag)) // sigmoid of a signed square root, per stream
	gated := C.ggml_mul(ctx, C.ggml_repeat_4d(ctx, C.ggml_reshape_3d(ctx, value, D, 1, T), D, hc, T, 1), gate)
	normalized := C.ggml_reshape_2d(ctx, grouped(C.ggml_reshape_2d(ctx, gated, hcd, T), w.normConv), hcd, T)

	kern, dil := hp.pleConvK, hp.pleNgram
	hist := i64((kern - 1) * dil)
	w3 := C.ggml_reshape_3d(ctx, w.conv, i64(kern), 1, hcd)            // a [kern, 1] kernel per channel
	kshape := C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F32, i64(kern), 1) // im2col reads its shape only
	var convs []tensor
	for _, g := range b.groups {
		Tl, n := i64(g.T), i64(len(g.lanes))
		rows := C.ggml_reshape_3d(ctx, b.rowsOf(normalized, g, 1), hcd, Tl, n)
		var padded tensor                  // the conv's input: its history, then the group's rows, [hist+Tl, hcd, n]
		var past func(rows int, to tensor) // writes a state the conv's history once it has taken rows of each lane's
		if b.c.window == 0 {
			padded = C.ggml_concat(ctx, C.ggml_reshape_3d(ctx, g.pleConv, hist, hcd, n), C.ggml_transpose(ctx, rows), 0)
			past = func(rows int, to tensor) {
				b.expand(C.ggml_cpy(ctx, C.ggml_view_3d(ctx, padded, hist, hcd, n, padded.nb[1], padded.nb[2], C.ggml_row_size(padded._type, i64(rows))), to))
			}
		} else { // columns, read behind the pending rows the sessions keep, as the delta net's conv history is
			cols := C.ggml_concat(ctx, C.ggml_get_rows(ctx, g.pleConv, g.repColsP), rows, 1) // [hcd, hist+Tl, n]
			padded = C.ggml_reshape_3d(ctx, C.ggml_cont(ctx, C.ggml_transpose(ctx, cols)), hist+Tl, hcd, n)
			past = func(rows int, to tensor) { b.storeCols(cols, rows, hist, to, g.window && to == g.pleConv) }
		}
		past(g.T, g.pleConv)
		if g.mk != nil { // a mark inside the pass: what a pass that ended there would leave the session
			past(g.lanes[0].MarkAt, g.mk.pleConv)
		}
		// each row's kern inputs, dil apart, side by side, times the channel's kernel
		im := C.ggml_im2col(ctx, kshape, C.ggml_reshape_3d(ctx, padded, hist+Tl, 1, hcd*n), 1, 0, 0, 0, C.int(dil), 0, false, C.GGML_TYPE_F32)
		y := C.ggml_mul_mat(ctx, w3, C.ggml_reshape_4d(ctx, im, i64(kern), Tl, hcd, n)) // [1, Tl, hcd, n]
		convs = append(convs, C.ggml_reshape_3d(ctx, C.ggml_cont(ctx, C.ggml_permute(ctx, y, 2, 1, 0, 3)), hcd, Tl*n, 1))
	}
	conv := C.ggml_reshape_3d(ctx, C.ggml_cont(ctx, C.ggml_silu(ctx, b.cat(convs, 1))), D, hc, T)
	return C.ggml_add(ctx, res, C.ggml_add(ctx, gated, conv))
}

// A session keeps a sparse layer's indexer keys in three places. While it attends densely, a pass only stores the raw
// key of each position (idx), as ever: a dense lane's graph has nothing else to do with them. The pass that turns the
// session sparse pools every complete block from those, and from then on each block is pooled once, by the pass that
// completes it (pooled), with the raw keys of the block that is not complete yet kept apart (open): a sparse pass
// reads no key of the context but the pooled ones its tokens score. keyPlan says which of this a pass does.
type keyPlan struct {
	n      int  // the pooled keys its tokens score, padded (poolRows); 0: the lane attends densely, and the rest is unset
	ring   bool // one token of a session that is sparse already: the pass's graph serves the next token too (sparseMask); in a chunk with a window, as many rows as a window holds or a few more (sparseMaskW)
	dense  bool // the session was dense so far: the raw keys it holds are its positions' rows of idx, else the open block's
	held   int  // raw keys it holds that are in no pooled block yet; the pass's own follow them
	blocks int  // blocks the pass pools from those, into rows first, first+1, ... of the pooled keys
	first  int
	left   int // keys left over, which are the open block's first ones after the pass
	slot   int // ring: the token's place in the open block
}

// sparseFrom is how many positions a session holds when its sparse layers start to attend sparsely: one block more
// than a token attends to.
func (c *Chunk) sparseFrom() int { return c.hp.kpool * (c.hp.idxTop + 1) }

// sparse reports whether a session that holds n positions attends sparsely, as a lane whose pass ends there does.
func (c *Chunk) sparse(n int) bool { return c.nQSA > 0 && n >= c.sparseFrom() }

// poolRows is how many pooled keys the tokens of a pass that ends at n positions score: the complete blocks, padded
// as llama.cpp pads them (kpool_pad in llama-memory-hybrid-idx.cpp), since the top-k sort's network depends on the row
// length, which decides between blocks of equal score (a block whose every head's dot product is negative scores 0).
// A cache of n positions holds as many rows of pooled keys, so that a pass reads them where they are.
func (c *Chunk) poolRows(n int) int { return max(64, (n/c.hp.kpool+64)/64*64) }

// selRows bounds the cache rows a token of a pass that ends at n positions attends to in a sparse layer: the cells of
// the blocks it picks and the rest of its own block, as llama.cpp's n_sel. The causal mask of a session that is dense
// still keeps fewer: it holds less than sparseFrom positions, and less than the padded blocks would.
func (c *Chunk) selRows(n int) int {
	return c.hp.kpool*min(c.poolRows(n), c.hp.idxTop) + c.hp.kpool - 1
}

// idxRows is how many raw keys a cache of n positions holds: those of the positions a session passes while dense.
func (c *Chunk) idxRows(n int) int { return min(n, c.sparseFrom()) }

// qsaPlan is the plan of a pass of T tokens of a session at pos.
func (c *Chunk) qsaPlan(pos, T int) (p keyPlan) {
	kp := c.hp.kpool
	if !c.sparse(pos + T) {
		return p
	}
	p.n, p.first, p.slot = c.poolRows(pos+T), pos/kp, pos%kp
	switch {
	case !c.sparse(pos):
		p.dense, p.held, p.first = true, pos, 0
	case c.window > 0 && T <= c.ringRows()-kp+1:
		// every block one of the rows may complete, whatever the session's position: a graph for T rows serves the next
		// T, as a single token's does without a window
		p.ring, p.blocks = true, (T+kp-1)/kp
		return p
	case T == 1:
		p.ring, p.blocks = true, 1
		return p
	default:
		p.held = p.slot
	}
	p.blocks, p.left = (p.held+T)/kp, (p.held+T)%kp
	return p
}

// markKeys says what the pass of T tokens of a session at pos does about its indexer keys for a mark after r of them
// (0 < r < T), so that a rewind to it finds what a pass that ended there would have left. A lane that attends densely
// stores each position's raw key anyway: nothing. A lane that turns sparse past the mark does not store them, so the
// first raw of its keys go to their positions' rows. And where the session is sparse at the mark, the n keys its open
// block holds there go to the mark's: they start at column col of the keys the pass pools from (sparseMask's in: those
// the session held, then the pass's own).
func (c *Chunk) markKeys(pos, T, r int) (raw, col, n int) {
	p, m, kp := c.qsaPlan(pos, T), pos+r, c.hp.kpool
	switch {
	case p.n == 0:
		return 0, 0, 0
	case !c.sparse(m):
		return r, 0, 0
	}
	return 0, (m/kp - p.first) * kp, m % kp
}

// qsaInputs are a sparse pass's inputs, shared by its sparse attention layers (llama.cpp's llm_graph_input_kpool for one
// sequence whose cells are its positions).
type qsaInputs struct {
	keyPlan          // as the graph was built for: of a graph that is rerun only n, ring, dense, held, blocks and left hold
	blockPos  tensor // where each pooled block's key is rotated to: its first position, in each M-RoPE section
	blockRows tensor // i64: the rows of the pooled keys the pass's blocks go to
	slotRow   tensor // i64 [1], ring: the row of the open block the token's key goes to; with a window, [T]: each row's place among the last positions' keys
	poolMask  tensor // f16 [n, T]: 0 where a token sees a block, -inf elsewhere and on the padding
	keep      tensor // f16 [kvLen]: zeros, the mask value of every cell a token keeps
	cells     tensor // [kpool, n]: each block's positions, past the last cell for the padding
	tail      tensor // [kpool-1, T]: each token's positions in its incomplete block, padded with one past the last
	weights   tensor // the indexer heads' weights, all 1/sqrt(idxDim)

	// with a window, where raw keys are kept by position (state.open): the places of the keys of the blocks a ring pass
	// may complete (i32), of the keys another pass holds from before (i32) and of its own last ones (i64), and of the
	// keys of a mark's open block (i64)
	blockSlots, heldSlots, tailSlots, markSlots tensor
}

func (b *builder) newQSAInputs(ln *lane) *qsaInputs {
	ctx, hp, T := b.ctx, &b.c.hp, i64(ln.T)
	q := &qsaInputs{keyPlan: b.c.qsaPlan(ln.pos, ln.T)}
	if q.blocks > 0 {
		q.blockPos = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I32, i64(4*q.blocks)))
		q.blockRows = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I64, i64(q.blocks)))
	}
	if q.ring {
		q.slotRow = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I64, 1))
	}
	if w := b.c.window > 0; w && q.ring {
		q.slotRow = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I64, T))
		q.blockSlots = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I32, i64(hp.kpool*q.blocks)))
	} else if w {
		if q.held > 0 && !q.dense {
			q.heldSlots = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I32, i64(q.held)))
		}
		q.tailSlots = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I64, i64(min(q.held+ln.T, b.c.ringRows()))))
		if _, _, n := b.c.markKeys(ln.pos, ln.T, ln.MarkAt); ln.mk != nil && n > 0 {
			q.markSlots = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I64, i64(n)))
		}
	}
	q.poolMask = b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F16, i64(q.n), T))
	q.cells = b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_I32, i64(hp.kpool), i64(q.n)))
	q.tail = b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_I32, i64(hp.kpool-1), T))
	// the reference sums the heads' rectified scores scaled by 1/sqrt(idxDim), which is the lightning indexer with that
	// weight on every head
	q.weights = C.ggml_fill(ctx, C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F32, i64(hp.idxHeads), T), C.float(1/math.Sqrt(float64(hp.idxDim))))
	q.keep = C.ggml_fill(ctx, C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_F16, i64(ln.n)), 0)
	return q
}

// set fills the inputs of the lane's T tokens from its position pos0, as llama.cpp's set_input_kpool does for one
// sequence: block j holds positions [kpool*j, kpool*j+kpool); a token at p sees the blocks that end at or before p, and
// its tail is p and the positions before it in its own block, (p+1)%kpool of them. Cells at or past n, the mask's
// length, are skipped by top_k_mask: they pad the padded blocks and tails. The blocks the pass pools go to their rows,
// each rotated to its first position; where they go is all that a rerun graph's plan says anew.
func (q *qsaInputs) set(c *Chunk, ln *lane, n int) {
	pos0, T := ln.pos, ln.T
	kp, nb, npool, sentinel := c.hp.kpool, (pos0+T)/c.hp.kpool, q.n, int32(n)
	p := c.qsaPlan(pos0, T)
	if q.blocks > 0 {
		bpos, rows := make([]int32, 4*q.blocks), make([]int64, q.blocks)
		for i := range bpos {
			bpos[i] = int32(kp * (p.first + i%q.blocks))
		}
		for i := range rows {
			rows[i] = int64(p.first + i)
		}
		setInput(q.blockPos, bpos)
		setInput(q.blockRows, rows)
	}
	R := c.ringRows()
	place := func(first, n int) []int64 { // where the raw keys of n positions from first are kept, with a window
		out := make([]int64, n)
		for i := range out {
			out[i] = int64((first + i) % R)
		}
		return out
	}
	place32 := func(first, n int) []int32 {
		out := make([]int32, n)
		for i, v := range place(first, n) {
			out[i] = int32(v)
		}
		return out
	}
	switch {
	case q.ring && q.blockSlots != nil:
		setInput(q.slotRow, place(pos0, T))
		setInput(q.blockSlots, place32(kp*p.first, kp*q.blocks))
	case q.ring:
		setInput(q.slotRow, []int64{int64(p.slot)})
	case q.tailSlots != nil:
		if q.heldSlots != nil {
			setInput(q.heldSlots, place32(pos0-q.held, q.held))
		}
		tail := int(q.tailSlots.ne[0])
		setInput(q.tailSlots, place(pos0+T-tail, tail))
		if q.markSlots != nil {
			m := pos0 + ln.MarkAt
			setInput(q.markSlots, place(m-m%kp, m%kp))
		}
	}
	cells := make([]int32, kp*npool)
	for i := range cells {
		cells[i] = int32(i)
		if i >= kp*nb {
			cells[i] = sentinel
		}
	}
	tail, mask := make([]int32, (kp-1)*T), make([]uint16, npool*T)
	for t := 0; t < T; t++ {
		p := pos0 + t
		for k := 0; k < kp-1; k++ {
			tail[t*(kp-1)+k] = sentinel
			if k < (p+1)%kp {
				tail[t*(kp-1)+k] = int32(p - k)
			}
		}
		for j := (p + 1) / kp; j < npool; j++ {
			mask[t*npool+j] = 0xfc00 // f16 -inf
		}
	}
	setInput(q.cells, cells)
	setInput(q.tail, tail)
	setInput(q.poolMask, mask)
}

// indexer is the sparse-attention indexer's projections of a layer's input: every row's raw key (no norm, no rope:
// a block's keys are pooled first) and its queries, normed and rotated.
func (b *builder) indexer(L *layer, cur tensor) (keys, queries tensor) {
	ctx, hp := b.ctx, &b.c.hp
	keys = C.ggml_mul_mat(ctx, L.idxK, cur) // [idxDim, T]
	queries = b.rope(b.norm(C.ggml_reshape_3d(ctx, C.ggml_mul_mat(ctx, L.idxQ, cur), i64(hp.idxDim), i64(hp.idxHeads), i64(b.T)), L.idxQN))
	return keys, queries
}

// pooledKeys is build_qsa_sel's pooling: of each block of rows (idxType [idxDim, kpool, n], a block's raw keys side by
// side, as they are stored) the mean, normed and rotated to the block's first position (pos).
func (b *builder) pooledKeys(L *layer, rows, pos tensor) tensor {
	ctx, hp := b.ctx, &b.c.hp
	rows = C.ggml_cast(ctx, rows, C.GGML_TYPE_F32)
	d, n := rows.ne[0], rows.ne[2]
	p := C.ggml_cont(ctx, C.ggml_view_2d(ctx, rows, d, n, rows.nb[2], 0))
	for k := 1; k < hp.kpool; k++ {
		p = C.ggml_add(ctx, p, C.ggml_view_2d(ctx, rows, d, n, rows.nb[2], C.size_t(k)*rows.nb[1]))
	}
	p = b.norm(C.ggml_scale(ctx, p, C.float(1/float32(hp.kpool))), L.idxKN)
	return b.ropeAt(C.ggml_reshape_3d(ctx, p, d, 1, n), pos)
}

// sparseMask is build_qsa_sel for one lane. A dense lane stores the raw indexer key of each of its positions: no token
// of it sees more than idxTop blocks, so it would keep them all, which is the causal mask. A sparse lane pools the
// blocks its pass completes (pooledKeys), from the raw keys the session holds that are in no block yet and the pass's
// own, and stores them with the pooled keys of the blocks before; then it scores the blocks each token sees with the
// lightning indexer and keeps the cells of the idxTop best blocks plus the token's tail: all of them cells the token
// sees (the pool mask hides the blocks that end past it), so the mask is made of them alone, as llama.cpp makes it,
// and a sparse lane needs no causal mask, whose rows times cache rows the host would fill for every pass.
//
// A pass of one token (ring) does the same in a graph that the next token reruns: the key goes to its place in the
// open block, and the open block as it then is, pooled, to the row of its own block. That is the block's key when the
// token is its last. Before that it is the key of nothing, in a row whose block no token sees yet, as none sees the
// rows past it, which hold zeros or what a rewound session left: the pool mask hides them all, and each is written
// again by the pass that completes its block.
func (b *builder) sparseMask(i int, L *layer, g *group, keys, queries tensor) tensor {
	ln := g.lanes[0]
	ctx, hp, s := b.ctx, &b.c.hp, ln.S
	d, kp := i64(hp.idxDim), i64(hp.kpool)
	kl := b.rowsOf(keys, g, 1)
	q := ln.qsa
	if q == nil {
		b.setRows(s.idx[i], kl, ln.rows)
		return ln.mask
	}
	if b.c.window > 0 {
		return b.pick(i, ln, b.sparseBlocksW(i, L, ln, kl), L, b.rowsOf(queries, g, 2))
	}
	open := s.open[i]
	var blocks tensor // [d, kpool, q.blocks]
	if q.ring {
		b.setRows(open, kl, q.slotRow)
		blocks = C.ggml_view_3d(ctx, open, d, kp, 1, open.nb[1], C.size_t(kp)*open.nb[1], 0)
	} else {
		in := C.ggml_cast(ctx, kl, idxType) // rounded as stored keys are: llama.cpp pools a pass's own keys from its cache too
		if q.held > 0 {
			from := open
			if q.dense {
				from = s.idx[i]
			}
			in = C.ggml_concat(ctx, C.ggml_view_2d(ctx, from, d, i64(q.held), from.nb[1], 0), in, 1)
		}
		if q.blocks > 0 {
			blocks = C.ggml_view_3d(ctx, in, d, kp, i64(q.blocks), in.nb[1], C.size_t(kp)*in.nb[1], 0)
		}
		if q.left > 0 {
			rest := C.ggml_view_2d(ctx, in, d, i64(q.left), in.nb[1], C.size_t(q.blocks*hp.kpool)*in.nb[1])
			b.expand(C.ggml_cpy(ctx, rest, C.ggml_view_2d(ctx, open, d, i64(q.left), open.nb[1], 0)))
		}
		if m := ln.mk; m != nil { // a mark inside the pass (markKeys)
			switch raw, col, n := b.c.markKeys(ln.pos, ln.T, ln.MarkAt); {
			case raw > 0:
				b.setRows(s.idx[i], C.ggml_view_2d(ctx, kl, d, i64(raw), kl.nb[1], 0), C.ggml_view_1d(ctx, ln.rows, i64(raw), 0))
			case n > 0:
				at := C.ggml_view_2d(ctx, in, d, i64(n), in.nb[1], C.size_t(col)*in.nb[1])
				b.expand(C.ggml_cpy(ctx, at, C.ggml_view_2d(ctx, m.open[i], d, i64(n), m.open[i].nb[1], 0)))
			}
		}
	}
	return b.pick(i, ln, blocks, L, b.rowsOf(queries, g, 2))
}

// pick stores the pooled keys of the blocks a lane's pass completes ([idxDim, kpool, blocks] raw keys, nil for none)
// and returns the lane's mask: for each of its tokens, whose queries are given, the cells of the blocks that score best,
// and its tail.
func (b *builder) pick(i int, ln *lane, blocks tensor, L *layer, queries tensor) tensor {
	ctx, hp, q, pooled := b.ctx, &b.c.hp, ln.qsa, ln.S.pooled[i]
	d := i64(hp.idxDim)
	if blocks != nil {
		b.setRows(pooled, b.pooledKeys(L, blocks, q.blockPos), q.blockRows)
	}
	// The pooled keys are scored where they are, in idxType: llama.cpp's graph gathers them into float32 first, and
	// ggml-metal's indexer kernel and ggml-cuda's for 4 heads read either into the same values (its kernel for 32 or 64
	// heads on tensor cores takes float16 keys only: a model with so many would need the keys cast here, to score alike).
	k := C.ggml_view_3d(ctx, pooled, d, 1, i64(q.n), pooled.nb[1], pooled.nb[1], 0)
	score := C.ggml_lightning_indexer(ctx, queries, k, q.weights, q.poolMask) // [n, T]
	top := C.ggml_top_k(ctx, score, C.int(min(q.n, hp.idxTop)))
	return C.ggml_top_k_mask(ctx, q.keep, top, score, q.cells, q.tail)
}

// sparseBlocksW is a sparse lane's bookkeeping of raw indexer keys in a chunk with a window, where a session keeps
// those of its last positions each at its position's place (state.open, ringRows of them) and not the open block's
// alone: a row that a rollback drops is then written over like its rows of the caches, and the keys of the block it
// was in are still there. It returns the raw keys of the blocks the lane's pass completes, for pick.
//
// A pass of up to a window's rows (ring) writes its keys to their places and pools, from their places, every block
// that one of its rows may complete: (T+kpool-1)/kpool of them from the block of its first row, whatever the
// position, so its graph serves the next such pass. A block among them that is not complete gets the key of nothing,
// in a row no token sees until the pass that completes it has written it again, as without a window.
//
// Any other pass pools as without a window, from the keys it holds from before (its positions' rows while the session
// was dense, else read from their places) and its own, and leaves the last of them at their places. A window that
// turns its session sparse also stores its raw keys by position, where a pass after a rollback into the dense
// positions looks for them.
func (b *builder) sparseBlocksW(i int, L *layer, ln *lane, kl tensor) (blocks tensor) {
	ctx, hp, s, q := b.ctx, &b.c.hp, ln.S, ln.qsa
	d, kp, ring := i64(hp.idxDim), i64(hp.kpool), s.open[i]
	f32 := func(t tensor) tensor { return C.ggml_cast(ctx, t, C.GGML_TYPE_F32) }
	if q.ring {
		held := C.ggml_set_rows(ctx, ring, C.ggml_reshape_2d(ctx, kl, d, i64(ln.T)), q.slotRow) // the keys, with the lane's among them
		b.expand(held)
		if ln.mk != nil { // a mark inside the pass: the keys of its open block are among these
			b.expand(C.ggml_cpy(ctx, held, ln.mk.open[i]))
		}
		return C.ggml_reshape_3d(ctx, C.ggml_get_rows(ctx, held, q.blockSlots), d, kp, i64(q.blocks))
	}
	in := C.ggml_cast(ctx, kl, idxType) // rounded as stored keys are: llama.cpp pools a pass's own keys from its cache too
	switch {
	case q.dense && q.held > 0:
		in = C.ggml_concat(ctx, C.ggml_view_2d(ctx, s.idx[i], d, i64(q.held), s.idx[i].nb[1], 0), in, 1)
	case q.held > 0:
		in = C.ggml_concat(ctx, C.ggml_cast(ctx, C.ggml_get_rows(ctx, ring, q.heldSlots), idxType), in, 1)
	}
	if q.blocks > 0 {
		blocks = C.ggml_view_3d(ctx, in, d, kp, i64(q.blocks), in.nb[1], C.size_t(kp)*in.nb[1], 0)
		b.expand(blocks) // the keys held from before are read before the pass's own take places
	}
	raw, col, n := b.c.markKeys(ln.pos, ln.T, ln.MarkAt)
	if ln.mk == nil {
		raw, n = 0, 0
	}
	if ln.Window && q.dense { // a rollback may leave the session dense again
		raw = min(ln.T, b.c.sparseFrom()-ln.pos)
	}
	if raw > 0 {
		b.setRows(s.idx[i], C.ggml_view_2d(ctx, kl, d, i64(raw), kl.nb[1], 0), C.ggml_view_1d(ctx, ln.rows, i64(raw), 0))
	}
	if n > 0 {
		at := C.ggml_view_2d(ctx, in, d, i64(n), in.nb[1], C.size_t(col)*in.nb[1])
		b.expand(C.ggml_set_rows(ctx, ln.mk.open[i], f32(at), q.markSlots))
	}
	tail := q.tailSlots.ne[0]
	b.expand(C.ggml_set_rows(ctx, ring, f32(C.ggml_view_2d(ctx, in, d, tail, in.nb[1], C.size_t(in.ne[1]-tail)*in.nb[1])), q.tailSlots))
	return blocks
}
