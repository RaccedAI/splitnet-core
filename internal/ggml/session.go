//go:build ggml

package ggml

/*
#include "cgo.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"slices"
	"sync/atomic"
)

// state is a sequence's state of fixed size on the device, a session's own or a mark's copy of it: the conv history
// and delta-net state of each recurrent layer, the open block of each sparse attention one, qwen4exp's PLE history.
//
// In a chunk with a window (Options.Window, W rows) a pass may leave its rows pending, and the pass after it goes on
// from as many of them as its session says (Session.Rollback), which it reads as data: so a state then holds what
// every one of those continuations needs. The delta-net state is the one before the pending rows, with the rule's
// inputs of each of them beside it, which the next pass replays; a conv history is its window followed by the pending
// rows' columns, of which the next pass takes those behind the rows it keeps; and the open block gives way to the raw
// indexer keys of the last positions, each at its position's place, where a row that is dropped is simply written
// over, as its rows of the caches are.
type state struct {
	ctx     *C.struct_ggml_context
	buf     C.ggml_backend_buffer_t
	conv    []tensor // per chunk layer, recurrent ones: [convK-1, convDim]; with a window [convDim, convK-1+W], columns
	ssm     []tensor // per chunk layer, recurrent ones: [sV, sV, hV]
	open    []tensor // per chunk layer, sparse attention ones: the raw indexer keys of the block that is not complete, idxType [idxDim, kpool]; with a window those of the last ringRows positions, [idxDim, ringRows]
	pleConv tensor   // qwen4exp: the PLE conv's input history, [(pleConvK-1)*pleNgram, hc*embd]; with a window [hc*embd, that+W], columns
	hrow    tensor   // with the MTP head: the last block's output for the rows the last pass left pending, else for its last row, [hc*embd, W]

	// with a window, and never copied: a mark is of no pending rows
	pk, pv, pgb []tensor // per chunk layer, recurrent ones: the delta rule's keys, values, and gates then betas of the pending rows
	chain       tensor   // with the MTP head: the head's own output for the last draft, which the next draft reads, [hc*embd, 1]
}

// Session is one sequence's recurrent state and KV cache on the device. Release frees it.
type Session struct {
	c *Chunk
	state
	pos      int
	kvCtx    *C.struct_ggml_context
	kvBuf    C.ggml_backend_buffer_t
	k, v     []tensor // per chunk layer, attention ones: [headDim, nHeadKV, kvCap]
	idx      []tensor // per chunk layer, sparse attention ones: the raw indexer keys of the positions passed while dense, idxType [idxDim, idxRows(kvCap)]
	pooled   []tensor // per chunk layer, sparse attention ones: each block's pooled key, idxType [idxDim, poolRows(kvCap)]; nil in a cache too short to turn sparse
	kvCap    int
	pleTail  []int32 // qwen4exp: the last pleNgram-1 tokens, for the n-gram hash of the next pass
	marks    []*Mark // its marks that are not released
	released bool
	id       uint64 // unique for the process, so a reused graph never mistakes a new session for an old one

	// The rows the last pass left pending (Step.Window), which end at pos: pend of them can still be dropped
	// (Rollback), and the next pass goes on from rep of those the state holds, all of them unless a rollback said
	// fewer. win are their tokens and tail0 the pleTail before them, for the pleTail after as many as are kept.
	pend, rep int
	win       []int32
	tail0     []int32
}

var sessionIDs, markIDs atomic.Uint64

// newState allocates a sequence's state, with whatever the memory held; a chunk whose layers all attend, picking no
// rows, has none.
func (c *Chunk) newState() (state, error) {
	layers := c.stateful()
	n := len(layers)
	st := state{conv: make([]tensor, n), ssm: make([]tensor, n), open: make([]tensor, n), pk: make([]tensor, n), pv: make([]tensor, n), pgb: make([]tensor, n)}
	if c.nAttn == n && c.nQSA == 0 {
		return st, nil
	}
	hp, W := c.hp, i64(c.window)
	st.ctx = C.new_ctx(C.size_t(6*n+3), 0)
	f32 := func(ne ...C.int64_t) tensor {
		return C.ggml_new_tensor(st.ctx, C.GGML_TYPE_F32, C.int(len(ne)), &ne[0])
	}
	for i, L := range layers {
		if L.recurrent {
			st.conv[i] = f32(i64(hp.convK-1), i64(hp.convDim()))
			st.ssm[i] = f32(i64(hp.sV), i64(hp.sV), i64(hp.hV))
			if W > 0 {
				st.conv[i] = f32(i64(hp.convDim()), i64(hp.convK-1)+W)
				st.pk[i], st.pv[i], st.pgb[i] = f32(i64(hp.sK), i64(hp.hK), W), f32(i64(hp.sV), i64(hp.hV), W), f32(1, i64(hp.hV), 2*W)
			}
		}
		if L.qsa {
			keys := hp.kpool
			if W > 0 {
				keys = c.ringRows()
			}
			st.open[i] = C.ggml_new_tensor_2d(st.ctx, idxType, i64(hp.idxDim), i64(keys))
		}
		if L.ple != nil {
			hist, hcd := i64((hp.pleConvK-1)*hp.pleNgram), i64(hp.hc*hp.embd)
			if st.pleConv = f32(hist, hcd); W > 0 {
				st.pleConv = f32(hcd, hist+W)
			}
		}
	}
	if c.mtp != nil {
		st.hrow, st.chain = f32(i64(c.Hidden()), W), f32(i64(c.Hidden()), 1)
	}
	if st.buf = C.ggml_backend_alloc_ctx_tensors(st.ctx, backend); st.buf == nil {
		C.ggml_free(st.ctx)
		return state{}, errors.New("ggml: out of device memory for a session's state")
	}
	return st, nil
}

// tensors are the state's tensors, in one order for every state of a chunk.
func (st *state) tensors() []tensor {
	var out []tensor
	for i := range st.conv {
		if st.conv[i] != nil {
			out = append(out, st.conv[i], st.ssm[i])
		}
	}
	if st.pleConv != nil {
		out = append(out, st.pleConv)
	}
	for _, t := range st.open {
		if t != nil {
			out = append(out, t)
		}
	}
	if st.hrow != nil {
		out = append(out, st.hrow)
	}
	return out
}

func (st *state) free() {
	if st.buf != nil {
		C.ggml_backend_buffer_free(st.buf)
	}
	if st.ctx != nil {
		C.ggml_free(st.ctx)
	}
	st.buf, st.ctx = nil, nil
}

// NewSession allocates zeroed recurrent state; the KV cache grows on demand.
func (c *Chunk) NewSession() (*Session, error) {
	st, err := c.newState()
	if err != nil {
		return nil, err
	}
	if st.buf != nil {
		C.ggml_backend_buffer_clear(st.buf, 0)
	}
	n := len(c.stateful())
	return &Session{c: c, state: st, k: make([]tensor, n), v: make([]tensor, n), idx: make([]tensor, n), pooled: make([]tensor, n),
		id: sessionIDs.Add(1)}, nil
}

func (s *Session) Pos() int { return s.pos }

// Bytes is the session's device memory, its marks' included.
func (s *Session) Bytes() int64 {
	var n int64
	for _, b := range []C.ggml_backend_buffer_t{s.buf, s.kvBuf} {
		if b != nil {
			n += int64(C.ggml_backend_buffer_get_size(b))
		}
	}
	for _, m := range s.marks {
		n += m.Bytes()
	}
	return n
}

// BytesAt is what the session will hold once it reaches n positions, counting the KV cache's doubling.
func (s *Session) BytesAt(n int) int64 {
	if s.c.nAttn == 0 || n <= s.kvCap {
		return s.Bytes()
	}
	return s.Bytes() + s.c.kvBytes(kvCapFor(n, s.kvCap, s.c.maxPos)) - s.c.kvBytes(s.kvCap)
}

// kvBytes is what a session's caches of n positions hold: K and V of every attention layer, and of every sparse one
// the raw indexer keys of the positions passed while dense and, in a cache long enough to turn sparse, a pooled key
// per block.
func (c *Chunk) kvBytes(n int) int64 {
	b := int64(n) * int64(2*c.nAttn*c.kvRow())
	if c.nQSA == 0 || n == 0 {
		return b
	}
	rows := c.idxRows(n)
	if n >= c.sparseFrom() {
		rows += c.poolRows(n)
	}
	return b + int64(rows)*int64(c.nQSA*c.idxRow())
}

// Release frees the session's device memory, and the marks of it that are not released yet; a second Release does
// nothing.
func (s *Session) Release() {
	for len(s.marks) > 0 {
		s.marks[0].Release()
	}
	s.freeKV()
	s.state.free()
	s.released = true
}

// Mark is a copy of a session's recurrent state at one position, on the device as the state is: the conv and
// delta-net state of each recurrent layer and, on qwen4exp, the PLE conv's input history, the tokens its n-gram hash
// still needs, and the raw indexer keys of the block that is not complete there. The KV cache needs no copy, and
// neither do the indexer keys in it: a session that runs on from an earlier position overwrites the rows past it, and a
// pass attends only up to its own positions and scores only the blocks before them. A mark is its session's until
// Release frees it, with the session at the latest.
type Mark struct {
	state
	s       *Session // nil once released
	pos     int
	pleTail []int32
	id      uint64 // unique for the process: a graph that writes a mark (Step.MarkAt) is never rerun for another
}

// Pos is the position the mark was taken at.
func (m *Mark) Pos() int { return m.pos }

// Bytes is the device memory the mark holds.
func (m *Mark) Bytes() int64 {
	if m.buf == nil {
		return 0
	}
	return int64(C.ggml_backend_buffer_get_size(m.buf))
}

// Release frees the mark's device memory; a second Release does nothing.
func (m *Mark) Release() {
	if m.s == nil {
		return
	}
	m.s.marks = slices.DeleteFunc(m.s.marks, func(x *Mark) bool { return x == m })
	m.state.free()
	m.s = nil
}

// newMark allocates a mark of the session at pos, for Mark or for the pass that reaches pos (Step.MarkAt) to fill.
// Its open blocks are zeroed: a mark taken inside a pass gets only the keys its block holds there, and each token
// after a rewind pools the whole block, into a key that no token sees until the block is complete (sparseMask) but
// that is scored all the same, so it must be a number.
func (s *Session) newMark(pos int) (*Mark, error) {
	st, err := s.c.newState()
	if err != nil {
		return nil, err
	}
	for _, t := range st.open {
		if t != nil {
			C.ggml_backend_tensor_memset(t, 0, 0, C.ggml_nbytes(t))
		}
	}
	m := &Mark{state: st, s: s, pos: pos, id: markIDs.Add(1)}
	s.marks = append(s.marks, m)
	return m, nil
}

// Mark copies the session's recurrent state at its position, device to device. With rows pending the state is not
// that of one position, and there is no mark to take.
func (s *Session) Mark() (*Mark, error) {
	if s.pend > 0 {
		return nil, fmt.Errorf("ggml: no mark at position %d: the %d rows before it are pending", s.pos, s.pend)
	}
	m, err := s.newMark(s.pos)
	if err != nil {
		return nil, err
	}
	from := s.state.tensors()
	for i, t := range m.state.tensors() {
		C.ggml_backend_tensor_copy(from[i], t)
	}
	m.pleTail = slices.Clone(s.pleTail)
	return m, nil
}

// Rewind puts a mark of this session back: the session is at the mark's position again, with the state it had there,
// and runs on from it. A mark past the session's position is refused, since its state is of tokens the session has
// replaced since; the caller drops such marks itself when it rewinds to an earlier one.
func (s *Session) Rewind(m *Mark) error {
	switch {
	case s.released:
		return errors.New("ggml: the session is released")
	case m.s != s:
		return errors.New("ggml: the mark is another session's, or released")
	case m.pos > s.pos:
		return fmt.Errorf("ggml: a mark at %d is past the session's position %d", m.pos, s.pos)
	}
	to := s.state.tensors()
	for i, t := range m.state.tensors() {
		C.ggml_backend_tensor_copy(t, to[i])
	}
	s.pos, s.pleTail = m.pos, slices.Clone(m.pleTail)
	s.pend, s.rep, s.win, s.tail0 = 0, 0, nil, nil // a mark is of no pending rows
	return nil
}

// Rollback has the session go on from pos, a position among the rows its last pass left pending (Step.Window), or
// the one before them: the pending rows before pos count, and those from pos on are dropped, as if they had never
// run. It costs nothing: the next pass reads from the state what those rows left. Where the session is, pos changes
// nothing; a second rollback can only drop more.
func (s *Session) Rollback(pos int) error {
	switch {
	case s.released:
		return errors.New("ggml: the session is released")
	case pos == s.pos:
		return nil
	case pos < s.pos-s.pend || pos > s.pos:
		return fmt.Errorf("ggml: no way back to position %d: the session is at %d, with %d rows pending", pos, s.pos, s.pend)
	}
	keep := pos - (s.pos - s.pend)
	s.pos, s.pend, s.rep = pos, keep, keep
	if all := append(slices.Clone(s.tail0), s.win[:min(keep, len(s.win))]...); s.c.ple != nil {
		s.pleTail = all[max(0, len(all)-(s.c.hp.pleNgram-1)):]
	}
	return nil
}

// Pending is how many rows before the session's position can still be dropped (Rollback).
func (s *Session) Pending() int { return s.pend }

func (s *Session) freeKV() {
	if s.kvBuf != nil {
		C.ggml_backend_buffer_free(s.kvBuf)
	}
	if s.kvCtx != nil {
		C.ggml_free(s.kvCtx)
	}
	s.kvBuf, s.kvCtx = nil, nil
}

// kvCapFor is the KV capacity for need positions: it starts at 256 and doubles, never past the limit, which counts
// as the next multiple of 256: the rows a pass attends over are padded to one (kvLen), and ggml-cuda's flash attention
// leaves its fast kernels for any other length.
func kvCapFor(need, have, limit int) int {
	n := max(256, have)
	for n < need {
		n *= 2
	}
	return (min(n, max(need, limit)) + 255) / 256 * 256
}

// growKV makes every cache hold need positions, with the rows it has filled copied on the device.
func (s *Session) growKV(need int) error {
	c := s.c
	if c.nAttn == 0 || need <= s.kvCap {
		return nil
	}
	n := kvCapFor(need, s.kvCap, c.maxPos)
	hp := c.hp
	ctx := C.new_ctx(C.size_t(2*c.nAttn+2*c.nQSA), 0)
	layers := c.stateful()
	k, v, idx, pooled := make([]tensor, len(layers)), make([]tensor, len(layers)), make([]tensor, len(layers)), make([]tensor, len(layers))
	for i, L := range layers {
		if !L.recurrent {
			k[i] = C.ggml_new_tensor_3d(ctx, c.kvType, C.int64_t(hp.headDim), C.int64_t(hp.nHeadKV), C.int64_t(n))
			v[i] = C.ggml_new_tensor_3d(ctx, c.kvType, C.int64_t(hp.headDim), C.int64_t(hp.nHeadKV), C.int64_t(n))
		}
		if L.qsa {
			idx[i] = C.ggml_new_tensor_2d(ctx, idxType, C.int64_t(hp.idxDim), C.int64_t(c.idxRows(n)))
			if n >= c.sparseFrom() {
				pooled[i] = C.ggml_new_tensor_2d(ctx, idxType, C.int64_t(hp.idxDim), C.int64_t(c.poolRows(n)))
			}
		}
	}
	buf := C.ggml_backend_alloc_ctx_tensors(ctx, backend)
	if buf == nil {
		C.ggml_free(ctx)
		return fmt.Errorf("ggml: out of device memory growing a KV cache to %d positions", n)
	}
	// Each cache takes the rows the old one has filled, copied on the device, and zeros after them: a pass attends over
	// padded rows (see kvLen) and scores padded blocks (poolRows), which their masks hide and which must be finite.
	// ponytail: every new row is zeroed at once, half the cache at each doubling; zero rows as kvLen reaches them if the
	// step that grows a long cache still stalls.
	views := C.new_ctx(C.size_t(4*c.nAttn+4*c.nQSA), 0)
	head := func(t tensor, w, rows int) tensor { // t's first rows, of w values each
		h := C.ggml_view_2d(views, t, C.int64_t(w), C.int64_t(rows), C.ggml_row_size(t._type, C.int64_t(w)), 0)
		C.ggml_backend_view_init(h)
		return h
	}
	move := func(from, to tensor, w, rows int) {
		if to == nil {
			return
		}
		if from == nil {
			rows = 0
		}
		if rows > 0 {
			C.ggml_backend_tensor_copy(head(from, w, rows), head(to, w, rows))
		}
		held := C.size_t(rows) * C.ggml_row_size(to._type, C.int64_t(w))
		C.ggml_backend_tensor_memset(to, 0, held, C.ggml_nbytes(to)-held)
	}
	for i := range k {
		move(s.k[i], k[i], hp.headDim*hp.nHeadKV, s.pos)
		move(s.v[i], v[i], hp.headDim*hp.nHeadKV, s.pos)
		if idx[i] != nil {
			move(s.idx[i], idx[i], hp.idxDim, min(s.pos, c.idxRows(s.kvCap)))
			move(s.pooled[i], pooled[i], hp.idxDim, s.pos/hp.kpool)
		}
	}
	C.ggml_free(views)
	s.freeKV()
	s.kvCtx, s.kvBuf, s.k, s.v, s.idx, s.pooled, s.kvCap = ctx, buf, k, v, idx, pooled, n
	return nil
}
