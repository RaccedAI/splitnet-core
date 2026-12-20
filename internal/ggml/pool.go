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
)

// pool holds the caches of every session of a chunk: one tensor per layer and kind, of which each session has a
// contiguous run of rows (Session.row, Session.raw), so that one op can read several sessions' caches. A session's
// own tensors (Session.k, v, idx, pooled) are views of its runs. Every row is a finite number: the pool's memory is
// zeroed when it is allocated, and a row a session gives back keeps what that session left.
//
// ponytail: the pool gives memory back when a run that does not fit moves it and when the last session ends, not when
// others end, and while it moves the device holds the old and the new one; move it when any session ends if memory must
// go back to the device sooner, and the runs within it if a device that is nearly full fragments.
type pool struct {
	ctx       *C.struct_ggml_context
	buf       C.ggml_backend_buffer_t
	k, v, idx []tensor // indexed as Chunk.stateful(): K and V [headDim, nHeadKV, rows.n]; raw indexer keys idxType [idxDim, raw.n + 1], whose last row belongs to nobody
	pooled    []tensor // pooled indexer keys idxType [idxDim, rows.n/kpool + 64]: a session's start at row/kpool, and the last run's padding (poolRows) stays inside
	rows, raw space    // the rows of k, v (and by block of pooled), and those of idx
}

// space hands out runs of contiguous rows of n: first fit, coalescing on release, extended in place when the rows
// after a run are free.
type space struct {
	n    int
	free []span // in order, none touching another
}

type span struct{ at, n int }

// find is where a run of n rows can take the place of the run [at, at+have) (have 0: none): at itself when it holds
// n or the rows after it are free, else the first free span that holds n; -1 when none does.
func (sp *space) find(at, have, n int) int {
	if n == have || have > 0 && (slices.ContainsFunc(sp.free, func(f span) bool { return f.at == at+have && f.n >= n-have })) {
		return at
	}
	for _, f := range sp.free {
		if f.n >= n {
			return f.at
		}
	}
	return -1
}

// carve takes the rows [at, at+n), which lie in one free span.
func (sp *space) carve(at, n int) {
	if n == 0 {
		return
	}
	i := slices.IndexFunc(sp.free, func(f span) bool { return f.at <= at && at+n <= f.at+f.n })
	f := sp.free[i]
	var parts []span
	if at > f.at {
		parts = append(parts, span{f.at, at - f.at})
	}
	if end := f.at + f.n; at+n < end {
		parts = append(parts, span{at + n, end - at - n})
	}
	sp.free = slices.Replace(sp.free, i, i+1, parts...)
}

// release gives the rows [at, at+n) back.
func (sp *space) release(at, n int) {
	if n == 0 {
		return
	}
	i, _ := slices.BinarySearchFunc(sp.free, at, func(f span, at int) int { return f.at - at })
	sp.free = slices.Insert(sp.free, i, span{at, n})
	if i+1 < len(sp.free) && at+n == sp.free[i+1].at {
		sp.free[i].n += sp.free[i+1].n
		sp.free = slices.Delete(sp.free, i+1, i+2)
	}
	if i > 0 && sp.free[i-1].at+sp.free[i-1].n == at {
		sp.free[i-1].n += sp.free[i].n
		sp.free = slices.Delete(sp.free, i, i+1)
	}
}

// grow makes the space n rows, the new ones free.
func (sp *space) grow(n int) {
	if n > sp.n {
		old := sp.n
		sp.n = n
		sp.release(old, n-old)
	}
}

// rowView is a view of n rows of t from row on, its last dimension, pointed at t's memory.
func rowView(ctx *C.struct_ggml_context, t tensor, row, n int) tensor {
	var v tensor
	if C.ggml_n_dims(t) == 3 {
		v = C.ggml_view_3d(ctx, t, t.ne[0], t.ne[1], i64(n), t.nb[1], t.nb[2], C.size_t(row)*t.nb[2])
	} else {
		v = C.ggml_view_2d(ctx, t, t.ne[0], i64(n), t.nb[1], C.size_t(row)*t.nb[1])
	}
	C.ggml_backend_view_init(v)
	return v
}

// poolBytes is the device memory of a pool of rows rows and raw raw indexer keys.
func (c *Chunk) poolBytes(rows, raw int) int64 {
	b := int64(rows) * int64(2*c.nAttn*c.kvRow())
	if c.nQSA > 0 {
		b += int64(raw+1+rows/c.hp.kpool+64) * int64(c.nQSA*c.idxRow())
	}
	return b
}

// growPool moves the sessions to another pool, in which s has a run of n rows: their runs lie one after the other there,
// without the holes that sessions left between them. It is a quarter larger than the runs as far as Options.KVBytes
// allows, else, or when the device has no memory for that, as large as they are. It reports whether it could; the pool
// and the sessions are as they were when not.
func (c *Chunk) growPool(s *Session, n int) bool {
	r0, w0 := n-s.kvCap, c.rawRows(n)-c.rawRows(s.kvCap)
	for _, x := range c.sessions {
		r0, w0 = r0+x.kvCap, w0+c.rawRows(x.kvCap)
	}
	r, w := max(r0+r0/4, 2048), max(w0+w0/4, 2048)
	if c.kvLimit > 0 && c.poolBytes(r, w) > c.kvLimit { // the spare rows stop at the limit, what the runs take does not
		spare, unit := c.kvLimit-c.poolBytes(r0, w0), c.poolBytes(r0+256, w0)-c.poolBytes(r0, w0)
		r = r0 + min(r-r0, int(max(0, spare/unit*256)))
		if spare = c.kvLimit - c.poolBytes(r, w0); c.nQSA > 0 {
			w = w0 + min(w-w0, int(max(0, spare/int64(c.nQSA*c.idxRow()))))
		}
	}
	return c.movePool(r, w, s, n) || (r != r0 || w != w0) && c.movePool(r0, w0, s, n)
}

// movePool allocates the pool anew at rows rows and raw raw keys, copies every live session's runs to it on the device,
// s's (nil: none) with n rows from then on, and points the sessions at them. The graphs kept for reuse read the old
// tensors, so they go.
func (c *Chunk) movePool(rows, raw int, s *Session, n int) bool {
	hp, old := &c.hp, c.pool
	layers := c.stateful()
	m := len(layers)
	p := pool{ctx: C.new_ctx(C.size_t(2*c.nAttn+2*c.nQSA), 0), k: make([]tensor, m), v: make([]tensor, m), idx: make([]tensor, m), pooled: make([]tensor, m)}
	for i, L := range layers {
		if !L.recurrent {
			p.k[i] = C.ggml_new_tensor_3d(p.ctx, c.kvType, i64(hp.headDim), i64(hp.nHeadKV), i64(rows))
			p.v[i] = C.ggml_new_tensor_3d(p.ctx, c.kvType, i64(hp.headDim), i64(hp.nHeadKV), i64(rows))
		}
		if L.qsa {
			p.idx[i] = C.ggml_new_tensor_2d(p.ctx, idxType, i64(hp.idxDim), i64(raw+1))
			p.pooled[i] = C.ggml_new_tensor_2d(p.ctx, idxType, i64(hp.idxDim), i64(rows/hp.kpool+64))
		}
	}
	if p.buf = C.ggml_backend_alloc_ctx_tensors(p.ctx, backend); p.buf == nil {
		C.ggml_free(p.ctx)
		return false
	}
	C.ggml_backend_buffer_clear(p.buf, 0)
	p.rows.grow(rows)
	p.raw.grow(raw)
	at, rawAt := 0, 0
	for _, x := range c.sessions {
		if x.kvCap > 0 {
			c.copyRuns(&old, &p, x.row, at, x.pos, x.raw, rawAt, min(x.pos, c.rawRows(x.kvCap)))
		}
		if x == s {
			x.kvCap = n
		}
		x.row, x.raw = at, rawAt
		at, rawAt = at+x.kvCap, rawAt+c.rawRows(x.kvCap)
	}
	p.rows.carve(0, at)
	p.raw.carve(0, rawAt)
	old.free()
	c.pool = p
	for _, x := range c.sessions {
		if x.kvCap > 0 {
			x.view()
		}
	}
	c.dropGraphs()
	return true
}

func (p *pool) free() {
	if p.buf != nil {
		C.ggml_backend_buffer_free(p.buf)
	}
	if p.ctx != nil {
		C.ggml_free(p.ctx)
	}
	p.buf, p.ctx = nil, nil
}

// view points the session's caches at its runs of the pool, in tensors of the shapes a session's own caches would
// have: its pooled keys reach up to 64 rows into the run after its own, padding that the masks hide.
func (s *Session) view() {
	c, p := s.c, &s.c.pool
	if s.kvCtx != nil {
		C.ggml_free(s.kvCtx)
	}
	s.kvCtx = C.new_ctx(C.size_t(2*c.nAttn+2*c.nQSA), 0)
	for i := range c.stateful() {
		if p.k[i] != nil {
			s.k[i], s.v[i] = rowView(s.kvCtx, p.k[i], s.row, s.kvCap), rowView(s.kvCtx, p.v[i], s.row, s.kvCap)
		}
		if p.idx[i] != nil {
			s.idx[i], s.pooled[i] = rowView(s.kvCtx, p.idx[i], s.raw, c.idxRows(s.kvCap)), nil
			if s.kvCap >= c.sparseFrom() {
				s.pooled[i] = rowView(s.kvCtx, p.pooled[i], s.row/c.hp.kpool, c.poolRows(s.kvCap))
			}
		}
	}
}

// copyRuns copies on the device the rows of K, V and the pooled keys of the first n positions from the run at row of
// from to the one at row1 of to, and the first raws raw indexer keys from the run at raw to the one at raw1. Within one
// pool a run is not copied onto itself.
func (c *Chunk) copyRuns(from, to *pool, row, row1, n, raw, raw1, raws int) {
	views := C.new_ctx(C.size_t(8*len(to.k)), 0) // two views for each of four tensors a layer
	cp := func(t, t1 tensor, at, at1, n int) {
		if t1 != nil && n > 0 && (t != t1 || at != at1) {
			C.ggml_backend_tensor_copy(rowView(views, t, at, n), rowView(views, t1, at1, n))
		}
	}
	for i := range to.k {
		cp(from.k[i], to.k[i], row, row1, n)
		cp(from.v[i], to.v[i], row, row1, n)
		cp(from.idx[i], to.idx[i], raw, raw1, raws)
		if to.pooled[i] != nil {
			cp(from.pooled[i], to.pooled[i], row/c.hp.kpool, row1/c.hp.kpool, n/c.hp.kpool)
		}
	}
	C.ggml_free(views)
}

// Fork is a new session that starts as a copy of s at its mark m: the mark's state and position, and the caches'
// rows before it, copied on the device. s stays as it is, wherever it is past the mark.
func (c *Chunk) Fork(s *Session, m *Mark) (*Session, error) {
	switch {
	case s == nil || s.c != c || s.released:
		return nil, errors.New("ggml: the session is released or belongs to another chunk")
	case m == nil || m.s != s:
		return nil, errors.New("ggml: the mark is another session's, or released")
	case m.pos > s.pos: // its rows of the caches are of other tokens since
		return nil, fmt.Errorf("ggml: a mark at %d is past the session's position %d", m.pos, s.pos)
	}
	f, err := c.NewSession()
	if err != nil {
		return nil, err
	}
	if err := f.growKV(m.pos); err != nil {
		f.Release()
		return nil, err
	}
	to := f.state.tensors()
	for i, t := range m.state.tensors() {
		C.ggml_backend_tensor_copy(t, to[i])
	}
	f.pos, f.pleTail = m.pos, slices.Clone(m.pleTail)
	if f.kvCap > 0 {
		c.copyRuns(&c.pool, &c.pool, s.row, f.row, m.pos, s.raw, f.raw, c.rawRows(m.pos))
	}
	return f, nil
}
