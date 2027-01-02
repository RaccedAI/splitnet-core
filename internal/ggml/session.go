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
	conv    []tensor // per chunk layer: Qwen [convK-1, convDim], Inkling-2 [nConv-1, sconvCh]; with a window columns [dim, hist+W]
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
	c        *Chunk
	state          // where it lives now: its own tensors, or its seat in the chunk's bank
	own      state // its own tensors, which it keeps while it sits in the bank
	seat     int   // its seat there, -1: none
	pos      int
	kvCtx    *C.struct_ggml_context // of the views below
	k, v     []tensor               // per chunk layer, attention ones: [headDim, nHeadKV, kvCap], rows of the chunk's pool from row
	idx      []tensor               // per chunk layer, sparse attention ones: the raw indexer keys of the positions passed while dense, idxType [idxDim, idxRows(kvCap)], from raw
	pooled   []tensor               // per chunk layer, sparse attention ones: each block's pooled key, idxType [idxDim, poolRows(kvCap)], from row/kpool; nil in a cache too short to turn sparse
	kvCap    int
	row, raw int     // the first rows of the session's two runs of the pool, of kvCap and idxRows(kvCap) rows, while kvCap > 0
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

	spare saved // its state as Save last found it

	dCtx   *C.struct_ggml_context
	dBuf   C.ggml_backend_buffer_t
	dk, dv []tensor // DSpark draft caches, [headDim, nKV, dCap]
	dCap   int
	frnn   tensor // DSpark f_rnn rows of the last 16 positions, [embd, 16]
	fCtx   *C.struct_ggml_context
	fBuf   C.ggml_backend_buffer_t
}

// saved is a session's state as Save found it: a copy of every tensor of the state, the inputs of the rows pending
// among them, and what the session knows beside them. The caches are not in it, as they are in no mark: a pass that
// goes on from an earlier position writes over the rows past it, and attends only up to its own positions. It is good
// for the pass after the one that follows it, and no longer: live counts those two down.
type saved struct {
	state
	made      bool // its tensors are allocated, at the first Save
	live      int
	pos       int
	pend, rep int
	win       []int32
	tail0     []int32
	pleTail   []int32
}

var sessionIDs, markIDs atomic.Uint64

// newState allocates a sequence's state, with whatever the memory held, or with seats a bank of as many, each tensor
// with one dimension more; a chunk whose layers all attend, picking no rows, has none.
func (c *Chunk) newState(seats int) (state, error) {
	layers := c.stateful()
	n := len(layers)
	st := state{conv: make([]tensor, n), ssm: make([]tensor, n), open: make([]tensor, n), pk: make([]tensor, n), pv: make([]tensor, n), pgb: make([]tensor, n)}
	if c.nAttn == n && c.nQSA == 0 && !c.hp.inkling {
		return st, nil
	}
	hp, W := c.hp, i64(c.window)
	st.ctx = C.new_ctx(C.size_t(6*n+3), 0)
	typed := func(t C.enum_ggml_type, ne ...C.int64_t) tensor {
		if seats > 0 {
			ne = append(ne, i64(seats))
		}
		return C.ggml_new_tensor(st.ctx, t, C.int(len(ne)), &ne[0])
	}
	f32 := func(ne ...C.int64_t) tensor { return typed(C.GGML_TYPE_F32, ne...) }
	for i, L := range layers {
		if hp.inkling {
			st.conv[i] = f32(i64(hp.nConv-1), i64(hp.sconvCh))
			if W > 0 {
				st.conv[i] = f32(i64(hp.sconvCh), i64(hp.nConv-1)+W)
			}
		}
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
			st.open[i] = typed(idxType, i64(hp.idxDim), i64(keys))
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
			out = append(out, st.conv[i])
			if st.ssm[i] != nil {
				out = append(out, st.ssm[i])
			}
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

// NewBytes is the device memory a new session holds once it reaches n positions, cache growth included.
func (c *Chunk) NewBytes(n int) int64 {
	b := c.stateBytes
	if n > 0 && c.nAttn > 0 {
		b += c.kvBytes(kvCapFor(n, 0, c.maxPos))
	}
	return b
}

// NewSession allocates zeroed recurrent state; the KV cache grows on demand.
func (c *Chunk) NewSession() (*Session, error) {
	st, err := c.newState(0)
	if err != nil {
		return nil, err
	}
	if st.buf != nil {
		C.ggml_backend_buffer_clear(st.buf, 0)
	}
	n := len(c.stateful())
	s := &Session{c: c, state: st, own: st, seat: -1, k: make([]tensor, n), v: make([]tensor, n), idx: make([]tensor, n), pooled: make([]tensor, n),
		id: sessionIDs.Add(1)}
	c.sessions = append(c.sessions, s)
	return s, nil
}

func (s *Session) Pos() int { return s.pos }

// Bytes is the session's device memory, its marks' included: its state, and its runs' rows of the pool.
func (s *Session) Bytes() int64 {
	n := s.c.kvBytes(s.kvCap) + s.CopyBytes(0)
	if s.spare.buf != nil {
		n += int64(C.ggml_backend_buffer_get_size(s.spare.buf))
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

// CopyBytes counts a new state (as for a mark) and, for a fork, its own cache starting from zero capacity.
func (s *Session) CopyBytes(n int) int64 {
	var b int64
	if s.own.buf != nil {
		b = int64(C.ggml_backend_buffer_get_size(s.own.buf))
	}
	if n > 0 && s.c.nAttn > 0 {
		b += s.c.kvBytes(kvCapFor(n, 0, s.c.maxPos))
	}
	return b
}

// kvBytes is what a session's caches of n positions hold: K and V of every attention layer, and of every sparse one
// the raw indexer keys of the positions passed while dense and a pooled key per block, whether the cache is long
// enough to turn sparse or not: these are its runs' rows of the pool.
func (c *Chunk) kvBytes(n int) int64 {
	b := int64(n) * int64(2*c.nAttn*c.kvRow())
	if c.nQSA == 0 {
		return b
	}
	return b + int64(c.idxRows(n)+n/c.hp.kpool)*int64(c.nQSA*c.idxRow())
}

// Release frees the session's device memory, and the marks of it that are not released yet; the last live session's
// also frees what the chunk's sessions share, the pool of their caches and the bank. A second Release does
// nothing.
func (s *Session) Release() {
	for len(s.marks) > 0 {
		s.marks[0].Release()
	}
	s.freeKV()
	if s.seat >= 0 {
		s.c.bank.seats[s.seat], s.seat = nil, -1
	}
	s.own.free()
	s.spare.free()
	s.spare.made, s.spare.live = false, 0
	if c := s.c; !s.released {
		if c.sessions = slices.DeleteFunc(c.sessions, func(x *Session) bool { return x == s }); len(c.sessions) == 0 {
			c.dropGraphs()
			c.bank.free()
			c.pool.free()
			c.bank, c.pool = nil, pool{}
		}
	}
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
	st, err := s.c.newState(0)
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
	s.spare.live = 0                               // nor is what was saved of the tokens the session runs from here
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

// Save keeps a copy of the session's state as it is, the rows its last pass left pending included, in place of the
// one it kept before: Restore puts it back. That is for a window that runs before the one before it is settled (a
// head's guess that all of that one's rows were right): the pass of such a window takes the rows before it for good,
// and only a state from before it can still drop one of them. The copy is good while that window is the session's last
// pass, and for the pass after it, which either goes on from it or is the one to go back for. Its tensors are made by
// Reserve, or here when that was not called, and count in Bytes from then on (SaveBytes).
func (s *Session) Save() error {
	if err := s.Reserve(); err != nil {
		return err
	}
	sp := &s.spare
	s.copyState(s.state, sp.state, s.rep > 0)
	sp.pos, sp.pend, sp.rep = s.pos, s.pend, s.rep
	sp.win, sp.tail0, sp.pleTail = slices.Clone(s.win), slices.Clone(s.tail0), slices.Clone(s.pleTail)
	sp.live = 2
	return nil
}

// Reserve makes the tensors that Save copies the session's state into, once: a state's worth of device memory.
func (s *Session) Reserve() error {
	if s.released {
		return errors.New("ggml: the session is released")
	}
	if s.spare.made {
		return nil
	}
	st, err := s.c.newState(0)
	if err != nil {
		return err
	}
	s.spare.state, s.spare.made = st, true
	return nil
}

// Saved is the position of the state that Save kept, while it is good, else 0.
func (s *Session) Saved() int {
	if s.spare.live > 0 {
		return s.spare.pos
	}
	return 0
}

// SaveBytes is the device memory that Reserve takes: a state's, and none once it has been taken.
func (s *Session) SaveBytes() int64 {
	if s.spare.made {
		return 0
	}
	return s.CopyBytes(0)
}

// Restore puts the state that Save kept at position pos back: the session is there again, with the rows that were
// pending then, as if no pass had run since. It copies into the tensors the state lives in now, its own or its seat's,
// so the graphs that name them hold. It refuses when nothing is kept from pos, or what was kept is no longer good.
func (s *Session) Restore(pos int) error {
	sp := &s.spare
	switch {
	case s.released:
		return errors.New("ggml: the session is released")
	case sp.live == 0 || sp.pos != pos:
		return fmt.Errorf("ggml: no saved state to go back to at position %d", pos)
	}
	s.copyState(sp.state, s.state, sp.rep > 0)
	s.pos, s.pend, s.rep = sp.pos, sp.pend, sp.rep
	s.win, s.tail0, s.pleTail = sp.win, sp.tail0, sp.pleTail
	sp.live = 0
	return nil
}

// copyState copies a state's tensors from one place to another, on the device: those a mark holds, the chain of a
// draft where there is one, and with pending the inputs of the rows pending.
func (s *Session) copyState(from, to state, pending bool) {
	src, dst := from.tensors(), to.tensors()
	if from.chain != nil {
		src, dst = append(src, from.chain), append(dst, to.chain)
	}
	if pending {
		for i := range from.pk {
			if from.pk[i] != nil {
				src, dst = append(src, from.pk[i], from.pv[i], from.pgb[i]), append(dst, to.pk[i], to.pv[i], to.pgb[i])
			}
		}
	}
	for i, t := range src {
		C.ggml_backend_tensor_copy(t, dst[i])
	}
}

// freeKV gives the session's runs back to the pool.
func (s *Session) freeKV() {
	if s.kvCap > 0 {
		s.c.pool.rows.release(s.row, s.kvCap)
		s.c.pool.raw.release(s.raw, s.c.rawRows(s.kvCap))
	}
	if s.kvCtx != nil {
		C.ggml_free(s.kvCtx)
	}
	s.kvCtx, s.kvCap = nil, 0
	s.freeDraft()
}

// rawRows is how many raw indexer keys a cache of n positions holds, in a chunk with sparse attention layers or not.
func (c *Chunk) rawRows(n int) int {
	if c.nQSA == 0 {
		return 0
	}
	return c.idxRows(n)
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

// growKV makes every cache hold need positions: the session's runs of the pool are extended in place where the rows
// after them are free, else moved to runs that hold it, with the rows they have filled copied on the device; when there
// are none, every session moves to a larger pool. On an error the session and the pool are as they were.
func (s *Session) growKV(need int) error {
	c := s.c
	if err := s.growDraft(need); err != nil {
		return err
	}
	if c.nAttn == 0 || need <= s.kvCap {
		return nil
	}
	n := kvCapFor(need, s.kvCap, c.maxPos)
	p, have, raws := &c.pool, c.rawRows(s.kvCap), c.rawRows(n)
	row, raw := p.rows.find(s.row, s.kvCap, n), p.raw.find(s.raw, have, raws)
	if row < 0 || raw < 0 {
		if !c.growPool(s, n) {
			return fmt.Errorf("ggml: out of device memory growing a KV cache to %d positions", n)
		}
		return nil
	}
	if s.kvCap > 0 {
		c.copyRuns(p, p, s.row, row, s.pos, s.raw, raw, min(s.pos, have))
	}
	take := func(sp *space, at, have, to, n int) {
		if have > 0 && to == at {
			sp.carve(at+have, n-have)
			return
		}
		sp.carve(to, n)
		sp.release(at, have)
	}
	take(&p.rows, s.row, s.kvCap, row, n)
	take(&p.raw, s.raw, have, raw, raws)
	s.row, s.raw, s.kvCap = row, raw, n
	s.view()
	return nil
}
