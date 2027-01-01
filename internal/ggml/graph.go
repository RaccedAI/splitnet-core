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
// history) is read and written through its rows only, a lane at a time or several lanes together (group).
type builder struct {
	ctx           *C.struct_ggml_context
	gf            *C.struct_ggml_cgraph
	c             *Chunk
	lanes         []*lane  // in the order of their rows
	groups        []*group // the same lanes, as the stateful ops take them
	T             int      // rows of the pass, every lane's
	want          int      // of those, the last ones, from the first that the pass returns something for (wanted)
	head          bool     // the output layer runs
	crop          bool     // the last layer keeps only the wanted rows after its token mixer
	catchUp       bool     // the MTP head's block runs over the pass's rows, after the layers (mtp.go)
	draft         bool     // the MTP head's block runs alone: a draft's row for each lane (Chunk.Draft)
	k             int      // the head's candidates a row, 0: none, the logits
	maxID         int32    // Step.MaxID of the lanes with a head
	bankN         int      // of a group of several lanes: the cache rows each lane's list names
	bankSparse    bool     // and whether one of them attends sparsely
	key           string   // passKey
	ids, xin, pos tensor
	tau           tensor   // inkling2: log-scaled positions of the full-attention layers
	mtpIDs        tensor   // the token ids the MTP head's block reads: the rows' own, or a draft's token before
	pleEmb        tensor   // qwen4exp: the n-gram embedding of the pass's tokens, gathered on the host
	out           tensor   // the hidden states of the wanted rows, or the head's logits, [vocab, rows]; nil when no row is wanted
	topIDs, top   tensor   // the head's candidates and their logits, [k, rows]
	logits        []tensor // per layer of the chunk: the router's logits, where the host picks (Chunk.routed)
	tap           []tensor // inkling2 DSpark: the residual of each captured visit, [embd, T]
	dsRopePos     tensor   // DSpark inject: i32 [T] positions
	dsPos         []dsPos
	dsMask        []dsMask
	dsRing        []dsRing
}

// lane is one step's part of a pass: rows [t0, t0+T), and after them, in a group whose lanes have more rows, its last
// row again up to as many (group).
type lane struct {
	Step
	at      int // the step's place among the pass's
	g       *group
	t0, pos int
	rep     int   // in a chunk with a window: how many of the rows the session's last pass left pending this one goes on from
	mk      *Mark // the mark the graph writes, of the session after MarkAt of the lane's rows (nil: none inside the pass)

	// of a lane that runs by itself
	n                    int    // cache rows attended over (kvLen)
	mask                 tensor // f16 [n, T]: causal, the padding hidden; nil when every attention layer of the lane picks its rows (qsa)
	rows                 tensor // i64 [T]: the cache rows the lane's keys go to, its positions
	qsa                  *qsaInputs
	maskSWA, rel, relSWA tensor // inkling2: SWA mask and relative-bias indices, [n, T]
}

// wants is how many of the lane's rows the pass returns something for, which are its last ones.
func (ln *lane) wants() int {
	switch {
	case ln.Quiet:
		return 0
	case ln.Head && !ln.Rows:
		return 1
	}
	return ln.T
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
		b.xin = b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F32, i64(c.Hop()), i64(T)))
		x = b.xin
	}
	if c.hp.inkling {
		b.tau = b.input(C.ggml_new_tensor_3d(ctx, C.GGML_TYPE_F32, 1, 1, i64(T)))
	}
	if c.dspark != nil && b.head {
		b.dsRopePos = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I32, i64(T)))
	}
	if c.nAttn > 0 {
		b.pos = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I32, i64(4*T)))
		for _, g := range b.groups {
			if len(g.lanes) > 1 {
				continue // newBankInputs
			}
			ln := g.lanes[0]
			ln.n = c.kvLen(ln.S, ln.pos+ln.T)
			ln.rows = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I64, i64(ln.T)))
			if c.sparse(ln.pos + ln.T) {
				ln.qsa = b.newQSAInputs(ln)
			}
			if ln.qsa == nil || c.nQSA < c.nAttn {
				ln.mask = b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F16, i64(ln.n), i64(ln.T)))
			}
			if c.hp.inkling {
				ln.maskSWA = b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F16, i64(ln.n), i64(ln.T)))
				ln.rel = b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_I32, i64(ln.n), i64(ln.T)))
				ln.relSWA = b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_I32, i64(ln.n), i64(ln.T)))
			}
		}
	}
	for _, g := range b.groups {
		L := len(g.lanes)
		if L > 1 {
			g.state = c.bank.part(func(t tensor) tensor { return seatsOf(ctx, t, 0, L) })
			if c.nAttn > 0 {
				g.in = b.newBankInputs(g)
			}
		}
		i32 := func(n, m int) tensor { return b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_I32, i64(n), i64(m))) }
		if c.window > 0 && !b.draft {
			g.repN, g.repCols = i32(L, 1), i32(c.hp.convHist(), L)
			if c.ple != nil {
				g.repColsP = i32((c.hp.pleConvK-1)*c.hp.pleNgram, L)
			}
		}
		if b.catchUp {
			g.hsel = i32(1, L)
		}
	}
	if b.catchUp || b.draft {
		b.mtpIDs = b.input(C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I32, i64(T)))
	}
	switch {
	case b.draft:
		b.out = b.buildDraft()
	case c.hp.inkling:
		b.out = b.buildInkling2(x)
	case c.hp.hc > 0:
		b.out = b.buildHC(x)
	default:
		for i := range c.layers {
			x = b.layer(i, x, i == len(c.layers)-1)
		}
		if b.want > 0 {
			if b.out = b.wanted(x, 1); b.head {
				b.out = b.mm(c.output, b.norm(b.out, c.norm))
			}
		}
	}
	if b.out == nil { // the sessions' states and caches are all the pass leaves, and their writes are in the graph
		return
	}
	k := b.k
	if !b.head || k == 0 {
		C.ggml_set_output(b.out)
		b.expand(b.out)
		return
	}
	// candidates on the device: the best k of every row below MaxID, and their logits
	cand, rows := b.out, b.out.ne[1]
	if m := int(b.maxID); m > 0 && m < int(cand.ne[0]) {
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

// wanted are the rows of x, whose dimension d counts them, that the pass returns something for: the last ones, or all
// that x holds after a crop.
func (b *builder) wanted(x tensor, d int) tensor {
	n := int(x.ne[d])
	if n == b.want {
		return x
	}
	ne := [4]C.int64_t{x.ne[0], x.ne[1], x.ne[2], x.ne[3]}
	ne[d] = i64(b.want)
	return C.ggml_view_4d(b.ctx, x, ne[0], ne[1], ne[2], ne[3], x.nb[1], x.nb[2], x.nb[3], C.size_t(n-b.want)*x.nb[d])
}

// filled is v, a lane's w values a row, with its last row again for every row its group runs beyond the lane's own.
func (ln *lane) filled(v []int32) []int32 { return fill(v, 1, ln.g.T) }

func fill[E any](v []E, w, rows int) []E {
	for len(v) > 0 && len(v) < w*rows {
		v = append(v[:len(v):len(v)], v[len(v)-w:]...)
	}
	return v
}

func (b *builder) setInputs() {
	var ids, mtp []int32
	var x []float32
	for _, ln := range b.lanes {
		ids, x = append(ids, ln.filled(ln.Tokens)...), append(x, fill(ln.X, b.c.Hop(), ln.g.T)...)
		if ln.Tokens != nil {
			mtp = append(mtp, ln.filled(ln.Tokens)...)
		} else {
			mtp = append(mtp, ln.filled(ln.IDs)...)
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
			rows = append(rows, b.c.pleRows(ln.S.pleTail, ln.filled(ln.Tokens))...)
		}
		setInput(b.pleEmb, b.c.ple.gather(rows))
	}
	for _, g := range b.groups {
		each := func(t tensor, v func(ln *lane, i int) int) { // t's values for each lane, its first dimension
			if t == nil {
				return
			}
			n := int(C.ggml_nelements(t)) / len(g.lanes)
			all := make([]int32, 0, n*len(g.lanes))
			for _, ln := range g.lanes {
				for i := range n {
					all = append(all, int32(v(ln, i)))
				}
			}
			setInput(t, all)
		}
		behind := func(ln *lane, i int) int { return ln.rep + i } // the columns of a history behind the pending rows a lane keeps
		each(g.repN, behind)
		each(g.repCols, behind)
		each(g.repColsP, behind)
		each(g.hsel, func(ln *lane, _ int) int { return max(ln.rep, 1) - 1 })
	}
	if b.pos == nil {
		return
	}
	T := b.T
	pos := make([]int32, 4*T) // M-RoPE sections t, h, w, e: a text token has its position in the first three, as in llama.cpp
	for _, ln := range b.lanes {
		for t := 0; t < ln.g.T; t++ {
			for sec := 0; sec < 3; sec++ {
				pos[sec*T+ln.t0+t] = int32(ln.pos + t)
			}
		}
	}
	setInput(b.pos, pos)
	if b.dsRopePos != nil {
		p := make([]int32, T)
		for _, ln := range b.lanes {
			for t := 0; t < ln.g.T; t++ {
				p[ln.t0+t] = int32(ln.pos + t)
			}
		}
		setInput(b.dsRopePos, p)
	}
	for _, r := range b.dsRing {
		idx := make([]int64, r.n)
		for i := range idx {
			idx[i] = int64((r.pos + i) % 16)
		}
		setInput(r.t, idx)
	}
	if b.tau != nil {
		hp := &b.c.hp
		tau := make([]float32, T)
		for _, ln := range b.lanes {
			for t := 0; t < ln.g.T; t++ {
				x := float64(ln.pos+t+1) / float64(hp.nLogFloor)
				if x < 1 {
					x = 1
				}
				tau[ln.t0+t] = float32(1 + float64(hp.logAlpha)*math.Log(x))
			}
		}
		setInput(b.tau, tau)
	}
	for _, g := range b.groups {
		if g.in != nil {
			g.in.set(b.c, g)
			continue
		}
		ln := g.lanes[0]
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
		if ln.maskSWA != nil {
			hp := &b.c.hp
			swa, rel, relSWA := make([]uint16, n*ln.T), make([]int32, n*ln.T), make([]int32, n*ln.T)
			for t := 0; t < ln.T; t++ {
				qpos := ln.pos + t
				for j := 0; j < n; j++ {
					dist := qpos - j
					if j > qpos || dist >= hp.nSWA {
						swa[t*n+j] = 0xfc00
					}
					idx, idxSWA := hp.nRelExt, hp.nSWA
					if dist >= 0 && dist < hp.nRelExt {
						idx = dist
					}
					if dist >= 0 && dist < hp.nSWA {
						idxSWA = dist
					}
					rel[t*n+j], relSWA[t*n+j] = int32(idx), int32(idxSWA)
				}
			}
			setInput(ln.maskSWA, swa)
			setInput(ln.rel, rel)
			setInput(ln.relSWA, relSWA)
		}
		if ln.qsa != nil {
			ln.qsa.set(b.c, ln, n)
		}
	}
}

// results reads each step's output back from the device, in the order of the steps.
func (b *builder) results() []Result {
	res := make([]Result, len(b.lanes))
	if b.out == nil {
		return res
	}
	if !b.head {
		h := b.c.Hop()
		all := getOutput[float32](b.out)
		for _, ln := range b.lanes {
			row := ln.t0 + ln.T - ln.wants() - (b.T - b.want)
			res[ln.at].Hidden = all[row*h : (row+ln.wants())*h]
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
	for _, ln := range b.lanes {
		// a lane's rows of the output: its last row's alone, or all of them (Step.Rows)
		i, rows := ln.at, ln.wants()
		row := ln.t0 + ln.T - rows - (b.T - b.want)
		if rows == 0 {
			continue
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

// setInput copies v into the input tensor t, unless the graph has no use for t: a pass that returns nothing leaves out
// what the last layer's attention reads beyond the caches it writes.
func setInput[E any](t tensor, v []E) {
	if t.buffer == nil {
		return
	}
	C.ggml_backend_tensor_set(t, unsafe.Pointer(&v[0]), 0, C.size_t(len(v))*C.size_t(unsafe.Sizeof(v[0])))
}

// rowsOf is group g's rows of t, whose dimension d counts the pass's rows (t itself for a pass of one group).
func (b *builder) rowsOf(t tensor, g *group, d int) tensor {
	if len(b.groups) == 1 {
		return t
	}
	ne := [4]C.int64_t{t.ne[0], t.ne[1], t.ne[2], t.ne[3]}
	ne[d] = i64(g.T * len(g.lanes))
	return C.ggml_view_4d(b.ctx, t, ne[0], ne[1], ne[2], ne[3], t.nb[1], t.nb[2], t.nb[3], C.size_t(g.t0)*t.nb[d])
}

// setRows writes t's rows (ne0*ne1 values each) into the rows of the cache c ([ne0, ne1, cap] or [ne0, cap]) that rows
// names: an i64 for each row of t, no two the same. The cache's own view comes into the graph first and the rows are a
// view of t, so that the write follows what made them: ggml-cuda then rotates keys and stores them in one kernel.
func (b *builder) setRows(c, t, rows tensor) {
	w := c.ne[0] * c.ne[1]
	if c.ne[2] == 1 {
		w = c.ne[0]
	}
	to := C.ggml_reshape_2d(b.ctx, c, w, C.ggml_nelements(c)/w)
	b.expand(to)
	b.expand(C.ggml_set_rows(b.ctx, to, C.ggml_view_2d(b.ctx, t, w, rows.ne[0], C.ggml_row_size(t._type, w), 0), rows))
}

// cat joins the groups' parts along dimension d, the rows (the one part of a pass of one group).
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
