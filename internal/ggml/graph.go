//go:build ggml

package ggml

/*
#include "cgo.h"
*/
import "C"

import (
	"math"
	"sort"
	"unsafe"
)

// builder makes one pass's graph, following llama.cpp's graphs op for op. Each session of the pass is a lane, with
// its own rows: per-token ops run on every row at once, and a lane's own state (its caches, recurrent state and PLE
// history) is read and written through its rows only.
type builder struct {
	ctx           *C.struct_ggml_context
	gf            *C.struct_ggml_cgraph
	c             *Chunk
	lanes         []*lane
	T             int    // rows of the pass, every lane's
	head          bool   // the output layer runs
	crop          bool   // the head's last layer keeps only the last row: one lane of several rows
	catchUp       bool   // the MTP head's block runs over the pass's rows, after the layers (mtp.go)
	draft         bool   // the MTP head's block runs alone: a draft's row for each lane (Chunk.Draft)
	key           string // passKey
	ids, xin, pos tensor
	mtpIDs        tensor   // the token ids the MTP head's block reads: the rows' own, or a draft's token before
	pleEmb        tensor   // qwen4exp: the n-gram embedding of the pass's tokens, gathered on the host
	out           tensor   // the hidden states of every row, or the head's logits, [vocab, rows]
	topIDs, top   tensor   // the head's candidates and their logits, [k, rows]
	logits        []tensor // per layer of the chunk: the router's logits, where the host picks (Chunk.routed)
}

// lane is one step's part of a pass: rows [t0, t0+T).
type lane struct {
	Step
	t0, pos int
	n       int    // cache rows attended over (kvLen)
	mask    tensor // f16 [n, T]: causal, the padding hidden; nil when every attention layer of the lane picks its rows (qsa)
	rows    tensor // i64 [T]: the cache rows the lane's keys go to, its positions
	qsa     *qsaInputs
	mk      *Mark // the mark the graph writes, of the session after MarkAt of the lane's rows (nil: none inside the pass)

	// in a chunk with a window: how many of the rows the session's last pass left pending this one goes on from, and
	// the inputs that say so
	rep      int
	repN     tensor // i32 [1]: rep, which the delta rule replays
	repCols  tensor // i32 [convK-1]: the columns of a conv history that are its window behind those rows
	repColsP tensor // i32: the same of the PLE conv's history
	hsel     tensor // i32 [1]: the row of the session's hrow that is the last block's output before the lane's first row
}

func (b *builder) input(t tensor) tensor {
	C.ggml_set_input(t)
	return t
}

func (b *builder) build() {
	c, ctx, T := b.c, b.ctx, b.T
	b.logits = make([]tensor, len(c.layers))
	var x tensor
	switch {
	case b.draft:
	case c.HasEmbed():
		b.ids = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I32, i64(T)))
		x = C.ggml_get_rows(ctx, c.embed, b.ids)
	default:
		b.xin = b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F32, i64(c.Hidden()), i64(T)))
		x = b.xin
	}
	if c.nAttn > 0 {
		b.pos = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I32, i64(4*T)))
		for _, ln := range b.lanes {
			ln.n = c.kvLen(ln.S, ln.pos+ln.T)
			ln.rows = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I64, i64(ln.T)))
			if c.sparse(ln.pos + ln.T) {
				ln.qsa = b.newQSAInputs(ln)
			}
			if ln.qsa == nil || c.nQSA < c.nAttn {
				ln.mask = b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F16, i64(ln.n), i64(ln.T)))
			}
		}
	}
	for _, ln := range b.lanes {
		i32 := func(n int) tensor { return b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I32, i64(n))) }
		if c.window > 0 && !b.draft {
			ln.repN, ln.repCols = i32(1), i32(c.hp.convK-1)
			if c.ple != nil {
				ln.repColsP = i32((c.hp.pleConvK - 1) * c.hp.pleNgram)
			}
		}
		if b.catchUp {
			ln.hsel = i32(1)
		}
	}
	if b.catchUp || b.draft {
		b.mtpIDs = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I32, i64(T)))
	}
	switch {
	case b.draft:
		b.out = b.buildDraft()
	case c.hp.hc > 0:
		b.out = b.buildHC(x)
	default:
		for i := range c.layers {
			x = b.layer(i, x, i == len(c.layers)-1)
		}
		b.out = x
		if b.head { // x is the last row only when crop
			b.out = C.ggml_mul_mat(ctx, c.output, b.norm(b.headRows(x, 1), c.norm))
		}
	}
	k := 0
	for _, ln := range b.lanes {
		k = max(k, ln.TopK)
	}
	if !b.head || k == 0 {
		C.ggml_set_output(b.out)
		b.expand(b.out)
		return
	}
	// candidates on the device: the best k of every row below MaxID, and their logits
	cand, rows := b.out, b.out.ne[1]
	if m := int(b.lanes[0].MaxID); m > 0 && m < int(cand.ne[0]) {
		cand = C.ggml_cont(ctx, C.ggml_view_2d(ctx, cand, i64(m), rows, cand.nb[1], 0))
	}
	k = min(k, int(cand.ne[0]))
	b.topIDs = C.ggml_top_k(ctx, cand, C.int(k)) // [k, rows], in no order
	b.top = C.ggml_reshape_2d(ctx, C.ggml_get_rows(ctx, C.ggml_reshape_3d(ctx, cand, 1, cand.ne[0], rows), b.topIDs), i64(k), rows)
	for _, t := range []tensor{b.out, b.topIDs, b.top} {
		C.ggml_set_output(t)
		b.expand(t)
	}
}

// headRows are the rows of x, whose dimension d counts them, that the output layer runs: all of a pass whose lanes
// are single rows, or that asks for every row (Step.Rows), else the last row, which is all x holds after a crop.
func (b *builder) headRows(x tensor, d int) tensor {
	n := int(x.ne[d])
	if len(b.lanes) > 1 || b.lanes[0].Rows || n == 1 {
		return x
	}
	ne := [4]C.int64_t{x.ne[0], x.ne[1], x.ne[2], x.ne[3]}
	ne[d] = 1
	return C.ggml_view_4d(b.ctx, x, ne[0], ne[1], ne[2], ne[3], x.nb[1], x.nb[2], x.nb[3], C.size_t(n-1)*x.nb[d])
}

func (b *builder) setInputs() {
	var ids, mtp []int32
	var x []float32
	for _, ln := range b.lanes {
		ids, x = append(ids, ln.Tokens...), append(x, ln.X...)
		if ln.Tokens != nil {
			mtp = append(mtp, ln.Tokens...)
		} else {
			mtp = append(mtp, ln.IDs...)
		}
	}
	switch {
	case b.ids != nil:
		setInput(b.ids, ids)
	case b.xin != nil:
		setInput(b.xin, x)
	}
	if b.mtpIDs != nil {
		setInput(b.mtpIDs, mtp)
	}
	if b.pleEmb != nil {
		var rows []int32
		for _, ln := range b.lanes {
			rows = append(rows, b.c.pleRows(ln.S.pleTail, ln.Tokens)...)
		}
		setInput(b.pleEmb, b.c.ple.gather(rows))
	}
	for _, ln := range b.lanes {
		from := func(n int) []int32 { // the n columns of a history behind the pending rows the lane keeps
			cols := make([]int32, n)
			for i := range cols {
				cols[i] = int32(ln.rep + i)
			}
			return cols
		}
		if ln.repN != nil {
			setInput(ln.repN, []int32{int32(ln.rep)})
			setInput(ln.repCols, from(int(ln.repCols.ne[0])))
		}
		if ln.repColsP != nil {
			setInput(ln.repColsP, from(int(ln.repColsP.ne[0])))
		}
		if ln.hsel != nil {
			setInput(ln.hsel, []int32{int32(max(ln.rep, 1) - 1)})
		}
	}
	if b.pos == nil {
		return
	}
	T := b.T
	pos := make([]int32, 4*T) // M-RoPE sections t, h, w, e: a text token has its position in the first three, as in llama.cpp
	for _, ln := range b.lanes {
		for t := 0; t < ln.T; t++ {
			for sec := 0; sec < 3; sec++ {
				pos[sec*T+ln.t0+t] = int32(ln.pos + t)
			}
		}
		n := ln.n
		rows := make([]int64, ln.T)
		for t := range rows {
			rows[t] = int64(ln.pos + t)
		}
		setInput(ln.rows, rows)
		if ln.mask != nil {
			mask := make([]uint16, n*ln.T) // causal: token t sees positions up to pos+t
			for t := 0; t < ln.T; t++ {
				for j := ln.pos + t + 1; j < n; j++ {
					mask[t*n+j] = 0xfc00 // f16 -inf
				}
			}
			setInput(ln.mask, mask)
		}
		if ln.qsa != nil {
			ln.qsa.set(b.c, ln, n)
		}
	}
	setInput(b.pos, pos)
}

// results reads each step's output back from the device.
func (b *builder) results() []Result {
	res := make([]Result, len(b.lanes))
	if !b.head {
		h := b.c.Hidden()
		all := getOutput[float32](b.out)
		for i, ln := range b.lanes {
			res[i].Hidden = all[ln.t0*h : (ln.t0+ln.T)*h]
		}
		return res
	}
	vocab := int(b.out.ne[0])
	var logits, top []float32
	var ids []int32
	k := 0
	if b.topIDs != nil {
		k, ids, top = int(b.topIDs.ne[0]), getOutput[int32](b.topIDs), getOutput[float32](b.top)
	}
	for i, ln := range b.lanes {
		// a lane's rows of the output: its one row among the lanes', the last row's alone, or all of them (Step.Rows)
		row, rows := i, 1
		if ln.Rows {
			row, rows = 0, ln.T
		}
		if ln.TopK == 0 {
			if logits == nil {
				logits = getOutput[float32](b.out)
			}
			n := vocab
			if m := int(ln.MaxID); m > 0 && m < n {
				n = m
			}
			for r := row; r < row+rows; r++ {
				res[i].Logits = append(res[i].Logits, logits[r*vocab:r*vocab+n]...)
			}
			if rows == 1 { // as it was: the output's own memory
				res[i].Logits = logits[row*vocab : row*vocab+n]
			}
			continue
		}
		for r := row; r < row+rows; r++ {
			c := make([]int, k)
			for j := range c {
				c[j] = r*k + j
			}
			sort.Slice(c, func(a, b int) bool { // best first, ties to the lower id
				if top[c[a]] != top[c[b]] {
					return top[c[a]] > top[c[b]]
				}
				return ids[c[a]] < ids[c[b]]
			})
			for _, j := range c[:min(ln.TopK, k)] {
				res[i].TopIDs, res[i].TopLogits = append(res[i].TopIDs, ids[j]), append(res[i].TopLogits, top[j])
			}
		}
	}
	return res
}

// getOutput copies an output tensor of the pass from the device.
func getOutput[E any](t tensor) []E {
	v := make([]E, C.ggml_nelements(t))
	C.ggml_backend_tensor_get(t, unsafe.Pointer(&v[0]), 0, C.ggml_nbytes(t))
	return v
}

// setInput copies v into the input tensor t.
func setInput[E any](t tensor, v []E) {
	C.ggml_backend_tensor_set(t, unsafe.Pointer(&v[0]), 0, C.size_t(len(v))*C.size_t(unsafe.Sizeof(v[0])))
}

// cols is lane ln's rows of t, whose dimension d counts the pass's rows (t itself for a pass of one lane).
func (b *builder) cols(t tensor, ln *lane, d int) tensor {
	if len(b.lanes) == 1 {
		return t
	}
	ne := [4]C.int64_t{t.ne[0], t.ne[1], t.ne[2], t.ne[3]}
	ne[d] = i64(ln.T)
	return C.ggml_view_4d(b.ctx, t, ne[0], ne[1], ne[2], ne[3], t.nb[1], t.nb[2], t.nb[3], C.size_t(ln.t0)*t.nb[d])
}

// setRows writes t's rows (ne0*ne1 values each) into the rows of the cache c ([ne0, ne1, cap] or [ne0, cap]) that rows
// names: an i64 for each row of t, no two the same.
func (b *builder) setRows(c, t, rows tensor) {
	w := c.ne[0] * c.ne[1]
	if c.ne[2] == 1 {
		w = c.ne[0]
	}
	b.expand(C.ggml_set_rows(b.ctx, C.ggml_reshape_2d(b.ctx, c, w, C.ggml_nelements(c)/w), C.ggml_reshape_2d(b.ctx, t, w, rows.ne[0]), rows))
}

// cat joins the lanes' parts along dimension d, the rows (the one part of a pass of one lane).
func (b *builder) cat(parts []tensor, d int) tensor {
	out := parts[0]
	for _, p := range parts[1:] {
		out = C.ggml_concat(b.ctx, out, p, C.int(d))
	}
	return out
}

func (b *builder) norm(x, w tensor) tensor {
	return C.ggml_mul(b.ctx, C.ggml_rms_norm(b.ctx, x, C.float(b.c.hp.eps)), w)
}

// l2 normalizes each row as llama.cpp's build_gdn_l2_norm does.
func (b *builder) l2(x tensor) tensor {
	n := float64(x.ne[0])
	return C.ggml_scale(b.ctx, C.ggml_rms_norm(b.ctx, x, C.float(float64(b.c.hp.eps)/n)), C.float(1/math.Sqrt(n)))
}

func (b *builder) expand(t tensor) { C.ggml_build_forward_expand(b.gf, t) }
