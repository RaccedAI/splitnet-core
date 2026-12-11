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
	"unsafe"
)

// Session is one sequence's recurrent state and KV cache on the device. Release frees it.
type Session struct {
	c        *Chunk
	pos      int
	ctx      *C.struct_ggml_context // conv and delta-net states and open blocks, fixed size
	buf      C.ggml_backend_buffer_t
	conv     []tensor // per chunk layer, recurrent ones: [convK-1, convDim]
	ssm      []tensor // per chunk layer, recurrent ones: [sV, sV, hV]
	open     []tensor // per chunk layer, sparse attention ones: the raw indexer keys of the block that is not complete, [idxDim, kpool]
	kvCtx    *C.struct_ggml_context
	kvBuf    C.ggml_backend_buffer_t
	k, v     []tensor // per chunk layer, attention ones: [headDim, nHeadKV, kvCap]
	idx      []tensor // per chunk layer, sparse attention ones: the raw indexer keys of the positions passed while dense, [idxDim, idxRows(kvCap)]
	pooled   []tensor // per chunk layer, sparse attention ones: each block's pooled key, [idxDim, poolRows(kvCap)]; nil in a cache too short to turn sparse
	kvCap    int
	pleConv  tensor  // qwen4exp: the PLE conv's input history, [(pleConvK-1)*pleNgram, hc*embd]
	pleTail  []int32 // qwen4exp: the last pleNgram-1 tokens, for the n-gram hash of the next pass
	released bool
	id       uint64 // unique for the process, so a reused graph never mistakes a new session for an old one
}

var sessionIDs atomic.Uint64

// NewSession allocates zeroed recurrent state; the KV cache grows on demand.
func (c *Chunk) NewSession() (*Session, error) {
	n := len(c.layers)
	s := &Session{c: c, conv: make([]tensor, n), ssm: make([]tensor, n), open: make([]tensor, n), k: make([]tensor, n), v: make([]tensor, n),
		idx: make([]tensor, n), pooled: make([]tensor, n), id: sessionIDs.Add(1)}
	if c.nAttn == n && c.nQSA == 0 {
		return s, nil
	}
	hp := c.hp
	s.ctx = C.new_ctx(C.size_t(3*n+1), 0)
	for i, L := range c.layers {
		if L.recurrent {
			s.conv[i] = C.ggml_new_tensor_2d(s.ctx, C.GGML_TYPE_F32, C.int64_t(hp.convK-1), C.int64_t(hp.convDim()))
			s.ssm[i] = C.ggml_new_tensor_3d(s.ctx, C.GGML_TYPE_F32, C.int64_t(hp.sV), C.int64_t(hp.sV), C.int64_t(hp.hV))
		}
		if L.qsa {
			s.open[i] = C.ggml_new_tensor_2d(s.ctx, C.GGML_TYPE_F32, C.int64_t(hp.idxDim), C.int64_t(hp.kpool))
		}
		if L.ple != nil {
			s.pleConv = C.ggml_new_tensor_2d(s.ctx, C.GGML_TYPE_F32, C.int64_t((hp.pleConvK-1)*hp.pleNgram), C.int64_t(hp.hc*hp.embd))
		}
	}
	if s.buf = C.ggml_backend_alloc_ctx_tensors(s.ctx, backend); s.buf == nil {
		s.Release()
		return nil, errors.New("ggml: out of device memory for a session")
	}
	C.ggml_backend_buffer_clear(s.buf, 0)
	return s, nil
}

func (s *Session) Pos() int { return s.pos }

// Bytes is the session's device memory.
func (s *Session) Bytes() int64 {
	var n int64
	for _, b := range []C.ggml_backend_buffer_t{s.buf, s.kvBuf} {
		if b != nil {
			n += int64(C.ggml_backend_buffer_get_size(b))
		}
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
	return b + int64(rows)*int64(4*c.nQSA*c.hp.idxDim)
}

// Release frees the session's device memory; a second Release does nothing.
func (s *Session) Release() {
	s.freeKV()
	if s.buf != nil {
		C.ggml_backend_buffer_free(s.buf)
	}
	if s.ctx != nil {
		C.ggml_free(s.ctx)
	}
	s.buf, s.ctx, s.released = nil, nil, true
}

// Mark is a host copy of a session's recurrent state at one position: the conv and delta-net state of each recurrent
// layer and, on qwen4exp, the PLE conv's input history, the tokens its n-gram hash still needs, and the raw indexer
// keys of the block that is not complete there. The KV cache needs no copy, and neither do the indexer keys in it: a
// session that runs on from an earlier position overwrites the rows past it, and a pass attends only up to its own
// positions and scores only the blocks before them.
type Mark struct {
	s       *Session
	pos     int
	state   [][]byte // a copy of each tensor of states(), in that order
	pleTail []int32
}

// Pos is the position the mark was taken at.
func (m *Mark) Pos() int { return m.pos }

// Bytes is the host memory the mark holds.
func (m *Mark) Bytes() int64 {
	n := int64(4 * len(m.pleTail))
	for _, b := range m.state {
		n += int64(len(b))
	}
	return n
}

// states are the tensors of the session's fixed-size state.
func (s *Session) states() []tensor {
	var out []tensor
	for i := range s.conv {
		if s.conv[i] != nil {
			out = append(out, s.conv[i], s.ssm[i])
		}
	}
	if s.pleConv != nil {
		out = append(out, s.pleConv)
	}
	for _, t := range s.open {
		if t != nil {
			out = append(out, t)
		}
	}
	return out
}

// Mark copies the session's recurrent state at its position to the host.
func (s *Session) Mark() *Mark {
	m := &Mark{s: s, pos: s.pos, pleTail: slices.Clone(s.pleTail)}
	for _, t := range s.states() {
		b := make([]byte, C.ggml_nbytes(t))
		C.ggml_backend_tensor_get(t, unsafe.Pointer(&b[0]), 0, C.size_t(len(b)))
		m.state = append(m.state, b)
	}
	return m
}

// Rewind puts a mark of this session back: the session is at the mark's position again, with the state it had there,
// and runs on from it. A mark past the session's position is refused, since its state is of tokens the session has
// replaced since; the caller drops such marks itself when it rewinds to an earlier one.
func (s *Session) Rewind(m *Mark) error {
	switch {
	case s.released:
		return errors.New("ggml: the session is released")
	case m.s != s:
		return errors.New("ggml: the mark is another session's")
	case m.pos > s.pos:
		return fmt.Errorf("ggml: a mark at %d is past the session's position %d", m.pos, s.pos)
	}
	for i, t := range s.states() {
		C.ggml_backend_tensor_set(t, unsafe.Pointer(&m.state[i][0]), 0, C.size_t(len(m.state[i])))
	}
	s.pos, s.pleTail = m.pos, slices.Clone(m.pleTail)
	return nil
}

func (s *Session) freeKV() {
	if s.kvBuf != nil {
		C.ggml_backend_buffer_free(s.kvBuf)
	}
	if s.kvCtx != nil {
		C.ggml_free(s.kvCtx)
	}
	s.kvBuf, s.kvCtx = nil, nil
}

// kvCapFor is the KV capacity for need positions: it starts at 256 and doubles, never past the limit.
func kvCapFor(need, have, limit int) int {
	n := max(256, have)
	for n < need {
		n *= 2
	}
	return min(n, max(need, limit))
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
	k, v, idx, pooled := make([]tensor, len(c.layers)), make([]tensor, len(c.layers)), make([]tensor, len(c.layers)), make([]tensor, len(c.layers))
	for i, L := range c.layers {
		if !L.recurrent {
			k[i] = C.ggml_new_tensor_3d(ctx, C.GGML_TYPE_F32, C.int64_t(hp.headDim), C.int64_t(hp.nHeadKV), C.int64_t(n))
			v[i] = C.ggml_new_tensor_3d(ctx, C.GGML_TYPE_F32, C.int64_t(hp.headDim), C.int64_t(hp.nHeadKV), C.int64_t(n))
		}
		if L.qsa {
			idx[i] = C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F32, C.int64_t(hp.idxDim), C.int64_t(c.idxRows(n)))
			if n >= c.sparseFrom() {
				pooled[i] = C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F32, C.int64_t(hp.idxDim), C.int64_t(c.poolRows(n)))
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
	head := func(t tensor, row, rows int) tensor { // t's first rows, of row bytes each
		h := C.ggml_view_2d(views, t, C.int64_t(row/4), C.int64_t(rows), C.size_t(row), 0)
		C.ggml_backend_view_init(h)
		return h
	}
	move := func(from, to tensor, row, rows int) {
		if to == nil {
			return
		}
		if from == nil {
			rows = 0
		}
		if rows > 0 {
			C.ggml_backend_tensor_copy(head(from, row, rows), head(to, row, rows))
		}
		C.ggml_backend_tensor_memset(to, 0, C.size_t(rows*row), C.ggml_nbytes(to)-C.size_t(rows*row))
	}
	for i := range k {
		move(s.k[i], k[i], c.kvRow(), s.pos)
		move(s.v[i], v[i], c.kvRow(), s.pos)
		if idx[i] != nil {
			move(s.idx[i], idx[i], 4*hp.idxDim, min(s.pos, c.idxRows(s.kvCap)))
			move(s.pooled[i], pooled[i], 4*hp.idxDim, s.pos/hp.kpool)
		}
	}
	C.ggml_free(views)
	s.freeKV()
	s.kvCtx, s.kvBuf, s.k, s.v, s.idx, s.pooled, s.kvCap = ctx, buf, k, v, idx, pooled, n
	return nil
}
