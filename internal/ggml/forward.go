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
	"time"
)

// graphSize bounds the nodes of one pass, and the tensors its graph is made of. A layer takes some 130 nodes for one
// session, or for several that step together, and 35 more for each further one where they cannot: eight sessions that
// attend sparsely through all 48 layers of Qwen3.8-Flash-Next then come to about 17500 (the tiny qwen4exp's counts,
// times six, with ten experts a token).
const graphSize = 32768

// graphCap is the graphSize a pass of T rows needs. Inkling-2's short convs and AttnRes mixes take more nodes a
// layer than Qwen, and a dense attention fallback grows with the rows.
func (c *Chunk) graphCap(T int) int {
	if !c.hp.inkling {
		return graphSize
	}
	return max(graphSize, 4096+len(c.layers)*(512+48*max(T, 1)))
}

// Step is one session's share of a pass: T tokens at the session's position, ids on the first chunk, else T rows of
// hidden states, and what to return.
type Step struct {
	S      *Session
	Tokens []int32
	X      []float32
	T      int
	Head   bool  // the last row's logits (a chunk with the output layer), else every row's hidden state
	TopK   int   // with Head: the TopK best ids and their logits, best first, instead of the logits
	MaxID  int32 // with Head: ids at or above it are padding rows, never returned (0: none)
	MarkAt int   // a mark of the session as it is after this many of the T rows (0: none)
	Quiet  bool  // return nothing for the step: a part of a prompt, on the chunk with the output layer, before its last

	// Window leaves the step's rows pending: the session's next pass goes on from any of them (Session.Rollback). It
	// takes 2 to Chunk.Window rows and no mark. Beside the windows of other sessions a single token's row stays pending
	// too (grouped).
	Window bool
	// Rows, with Head, returns every row's logits or candidates, one row after the other, not the last row's alone.
	Rows bool
	// IDs, on a chunk with the MTP head but without the embedding, are the token ids of the step's rows: the head's
	// block reads them beside the last block's output, which keeps its cache up with the session. Without them, and
	// without Tokens, a pass leaves that cache as it is, and the session's drafts are worth nothing from then on.
	IDs []int32
}

// Result is what a step returned: Hidden (T rows), Logits (below MaxID), or TopIDs and TopLogits, of every row with
// Step.Rows; and the mark that Step.MarkAt asked for, nil when the device had no memory for it, which is logged.
type Result struct {
	Hidden, Logits []float32
	TopIDs         []int32
	TopLogits      []float32
	Mark           *Mark
}

// Forward runs one pass: one step of any T, or steps of distinct sessions that share Head and MaxID, each a single token
// or a window, with at most one step among them that brings a part of a prompt, of any T or Quiet. They share every
// weight read of the pass. Candidates come from the device sorted by logit; at the TopK-th place a tie may go to either
// id. An error other than ErrDevice leaves every session as it was.
//
// A mark at a row inside a step (Step.MarkAt) is written by the pass's graph, where each layer's state passes that
// row: the session's state itself is only what the whole pass leaves. So the mark's tensors come first, and the graph
// is that mark's alone.
func (c *Chunk) Forward(steps []Step) ([]Result, error) {
	if err := c.check(steps); err != nil {
		return nil, err
	}
	if m := c.MaxRows(); m > 0 && steps[0].T > m {
		return c.forwardInParts(steps[0], m)
	}
	start := time.Now()
	for _, st := range steps {
		if err := st.S.growKV(st.S.pos + st.T); err != nil {
			return nil, err
		}
	}
	b := &builder{c: c, catchUp: c.catchesUp(steps)}
	lanes := make([]*lane, len(steps))
	for i, st := range steps {
		ln := &lane{Step: st, at: i, pos: st.S.pos, rep: st.S.rep}
		if st.MarkAt > 0 && st.MarkAt < st.T {
			var err error
			if ln.mk, err = st.S.newMark(ln.pos + st.MarkAt); err != nil {
				log.Printf("ggml: no mark at position %d: %v", ln.pos+st.MarkAt, err)
				ln.mk = nil
			}
		}
		lanes[i] = ln
		if b.k = max(b.k, st.TopK); !st.Quiet {
			b.head, b.maxID = st.Head, st.MaxID
		}
	}
	b.lay(c.grouped(lanes))
	b.crop = b.want < b.T && !b.catchUp
	slot := c.slotFor(b)
	b, built, err := c.graph(slot, b)
	if err != nil {
		for _, ln := range lanes {
			if ln.mk != nil {
				ln.mk.Release()
			}
		}
		return nil, err
	}
	c.passStart(b)
	if st := C.ggml_backend_sched_graph_compute(slot.sched, b.gf); st != C.GGML_STATUS_SUCCESS || c.pageErr != nil {
		slot.drop()
		return nil, fmt.Errorf("%w: graph compute returned %d (%v)", ErrDevice, int(st), c.pageErr)
	}
	c.passEnd(b)
	res := b.results()
	var ids []uint64
	for _, ln := range b.lanes {
		s, g := ln.S, ln.g
		before, toks := s.pleTail, ln.filled(ln.Tokens)
		s.pos += g.T
		if s.spare.live > 0 { // what Save kept is good for the pass after this one, when this is the one it was for
			s.spare.live--
		}
		if b.pleEmb != nil {
			tail := func(tokens []int32) []int32 { // the n-gram hash's tokens once the session has run these too
				all := append(slices.Clone(before), tokens...)
				return all[max(0, len(all)-(c.hp.pleNgram-1)):]
			}
			if ln.mk != nil {
				ln.mk.pleTail = tail(ln.Tokens[:ln.MarkAt])
			}
			s.pleTail = tail(toks)
		}
		if s.pend, s.rep, s.win, s.tail0 = 0, 0, nil, nil; g.window { // the rows are pending: all of them count until a rollback says fewer
			s.pend, s.rep, s.win, s.tail0 = g.T, g.T, slices.Clone(toks), before
			s.Rollback(ln.pos + ln.T) // as it does at once for the rows that only filled the lane up to its group's
		}
		switch {
		case ln.mk != nil:
			res[ln.at].Mark = ln.mk
		case ln.MarkAt == ln.T: // at the pass's end: the session's state as it is now
			var err error
			if res[ln.at].Mark, err = s.Mark(); err != nil {
				log.Printf("ggml: no mark at position %d: %v", s.pos, err)
			}
		}
		if c.passLog != nil {
			ids = append(ids, s.id)
		}
	}
	if c.passLog != nil {
		passLine(c.passLog, start, b.lanes[0].pos, b.T, ids, built, c.t0.Sub(start), time.Since(c.t0))
	}
	return res, nil
}

// graphSlot is a scheduler with the graph allocated on it last, which the next pass with that graph's key reruns: only
// its inputs change. A scheduler holds one graph, so graphs that are to outlive one another have a slot each.
type graphSlot struct {
	sched C.ggml_backend_sched_t
	prev  *builder
	cap   int // the graph size the scheduler was made for
}

// drop forgets the slot's graph.
func (sl *graphSlot) drop() {
	if sl.prev != nil {
		C.ggml_free(sl.prev.ctx)
		sl.prev = nil
	}
}

func (sl *graphSlot) free() {
	sl.drop()
	if sl.sched != nil {
		C.ggml_backend_sched_free(sl.sched)
		sl.sched = nil
		sl.cap = 0
	}
}

// dropGraphs forgets every graph: something they hold by its place has moved, or is built otherwise from now on.
func (c *Chunk) dropGraphs() {
	for i := range c.graphs {
		c.graphs[i].drop()
	}
	if c.mtp != nil {
		c.mtp.slot.drop()
	}
}

// slotFor is where a pass's graph is kept: decode passes, steps of one token or a window, of one session in the slot of
// their rows and of up to MaxWindow sessions in that of their number, so that the passes of as many sessions find the
// graph of the last such pass whatever ran in between; and any other pass, one with a part of a prompt or one of which
// only some sessions step together, in slot 0. Each slot in use holds the memory of its graph's tensors.
func (c *Chunk) slotFor(b *builder) *graphSlot {
	first, last, n := b.lanes[0], b.groups[len(b.groups)-1], len(b.lanes) // a part of a prompt comes first (grouped)
	switch {
	case first.prompt() == 1, n > MaxWindow, len(b.groups) > 1 && len(last.lanes) > 1:
		return &c.graphs[0]
	case n > 1:
		return &c.graphs[MaxWindow+n]
	}
	return &c.graphs[b.T]
}

// graph returns the graph of the pass that b describes, ready to compute with its inputs set: the one the slot holds
// when its key is b's, only its inputs changed, else b, built and allocated there.
func (c *Chunk) graph(sl *graphSlot, b *builder) (_ *builder, built bool, err error) {
	prev := sl.prev
	if g := b.groups[len(b.groups)-1]; len(g.lanes) > 1 { // lengths that the graph there is has room for stay as they are
		need, have := 0, 0
		if need, b.bankSparse = c.bankNeed(g.lanes); prev != nil {
			have, b.k = prev.bankN, max(b.k, min(b.k, 1)*prev.k)
		}
		b.bankN = bankRows(need, have)
	}
	b.key = c.passKey(b)
	if built = prev == nil || prev.key != b.key; !built {
		for i, ln := range b.lanes {
			p := prev.lanes[i]
			p.Step, p.at, p.pos, p.rep = ln.Step, ln.at, ln.pos, ln.rep
		}
		b = prev
	} else {
		sl.drop()
		cap := c.graphCap(b.T)
		if sl.sched != nil && sl.cap < cap {
			sl.free()
		}
		if sl.sched == nil {
			if sl.sched = C.new_sched(backend, cpu, C.size_t(cap)); c.watch && !b.draft { // a draft has no layer of the model's
				C.watch_routed(sl.sched, C.uintptr_t(c.handle))
			}
			sl.cap = cap
		}
		b.ctx = C.new_ctx(C.size_t(cap), C.size_t(cap))
		b.gf = C.ggml_new_graph_custom(b.ctx, C.size_t(cap), false)
		b.build()
		if i := C.first_unsupported(backend, b.gf); i >= 0 && cpu != nil && !c.fellBack {
			c.fellBack = true
			t := C.ggml_graph_node(b.gf, i)
			log.Printf("ggml: %s cannot run %s (%s), so the CPU runs it, slowly", Device(), C.GoString(C.ggml_op_desc(t)), C.GoString(&t.name[0]))
		}
		C.ggml_backend_sched_reset(sl.sched)
		if !C.ggml_backend_sched_alloc_graph(sl.sched, b.gf) {
			C.ggml_free(b.ctx)
			return nil, false, errors.New("ggml: out of device memory for the pass")
		}
		sl.prev = b
	}
	b.setInputs()
	return b, built, nil
}

// catchesUp reports whether a pass of steps runs the MTP head's block over its rows: on a chunk that has it, when
// every step brings its rows' token ids.
func (c *Chunk) catchesUp(steps []Step) bool {
	for _, st := range steps {
		if st.Tokens == nil && st.IDs == nil {
			return false
		}
	}
	return c.mtp != nil
}

// check refuses a pass Forward cannot run, before anything changes.
func (c *Chunk) check(steps []Step) error {
	if len(steps) == 0 {
		return errors.New("ggml: no steps")
	}
	seen := map[*Session]bool{}
	prompts, first := 0, steps[0] // the first step that asks for something, which the others must ask for too
	for _, st := range steps {
		if first.Quiet {
			first = st
		}
	}
	for _, st := range steps {
		s := st.S
		if st.T > 1 && !st.Window || st.Quiet {
			prompts++
		}
		switch {
		case s == nil || s.c != c || s.released:
			return errors.New("ggml: the session is released or belongs to another chunk")
		case seen[s]:
			return errors.New("ggml: the steps of one pass need distinct sessions")
		case st.T <= 0:
			return errors.New("ggml: T must be positive")
		case len(steps) > 1 && prompts > 1:
			return errors.New("ggml: a pass of several sessions steps each by one token or a window, but for one")
		case c.paged() && len(steps) > c.MaxRows():
			return fmt.Errorf("ggml: %d sessions in a pass, and the device holds the experts of %d tokens", len(steps), c.MaxRows())
		case c.MaxRows() > 0 && len(steps) > 1 && st.T > 1:
			return fmt.Errorf("ggml: a step of %d tokens in a pass of %d sessions, where a pass holds %d rows", st.T, len(steps), c.MaxRows())
		case st.Quiet && (st.Head || st.Rows || st.Window):
			return errors.New("ggml: a quiet step returns nothing")
		case !st.Quiet && (st.Head != first.Head || st.MaxID != first.MaxID):
			return errors.New("ggml: the steps of one pass need the same Head and MaxID")
		case s.pos+st.T > c.maxPos:
			return fmt.Errorf("ggml: position %d exceeds the cap %d", s.pos+st.T, c.maxPos)
		case c.HasEmbed() != (st.Tokens != nil):
			return errors.New("ggml: the first chunk takes token ids, the others hidden states")
		case st.Tokens != nil && len(st.Tokens) != st.T, st.Tokens == nil && len(st.X) != st.T*c.Hidden():
			return fmt.Errorf("ggml: got %d ids and %d floats for T=%d", len(st.Tokens), len(st.X), st.T)
		case st.Head && !c.HasHead():
			return errors.New("ggml: chunk has no output layer")
		case st.TopK < 0 || st.MaxID < 0:
			return errors.New("ggml: negative TopK or MaxID")
		case st.MarkAt < 0 || st.MarkAt > st.T:
			return fmt.Errorf("ggml: a mark after %d of %d rows", st.MarkAt, st.T)
		case st.Window && (st.T < 2 || st.T > c.Window() || st.MarkAt > 0):
			return fmt.Errorf("ggml: a pass leaves 2 to %d rows of a session pending, with no mark: not %d, with one after %d", c.Window(), st.T, st.MarkAt)
		case st.Rows && !st.Head:
			return errors.New("ggml: every row's candidates come from the head")
		case st.IDs != nil && len(st.IDs) != st.T:
			return fmt.Errorf("ggml: got %d ids for the MTP head and T=%d", len(st.IDs), st.T)
		}
		for _, id := range st.IDs {
			if id < 0 || int(id) >= c.hp.vocab {
				return fmt.Errorf("ggml: token id %d out of range", id)
			}
		}
		for _, id := range st.Tokens {
			if id < 0 || int(id) >= c.hp.vocab {
				return fmt.Errorf("ggml: token id %d out of range", id)
			}
		}
		seen[s] = true
	}
	return nil
}

// passKey names the graph a pass needs: everything its shape and its tensors depend on. Inputs carry the rest (token
// ids, hidden states, positions, masks, cache rows), so a graph serves every pass with its key for as long as its slot
// holds it. A session's single-token passes keep a key while the rows they attend over (kvLen) and the blocks they
// score (poolRows) keep their padded lengths: for 256 positions less the one by which the two paddings step apart. Of
// several sessions that step together the key says how many they are, by how many rows, and how long the longest is,
// and not who.
func (c *Chunk) passKey(b *builder) string {
	k := fmt.Sprint(b.draft, b.head, b.maxID, b.catchUp, b.want, b.k)
	for _, g := range b.groups {
		if len(g.lanes) > 1 {
			k += fmt.Sprintf("|%d together by %d %d %t", len(g.lanes), g.T, b.bankN, b.bankSparse)
			continue
		}
		ln := g.lanes[0]
		s, p := ln.S, c.qsaPlan(ln.pos, ln.T)
		k += fmt.Sprintf("|%d %d %d %d %d %d %t %t %d %t", s.id, s.seat, s.kvCap, ln.T, c.kvLen(s, ln.pos+ln.T), p.n, p.ring, p.dense, p.held, ln.Window)
		if ln.mk != nil {
			k += fmt.Sprint(" mark ", ln.mk.id)
		}
	}
	return k
}

// kvLen is how many cache rows a pass that ends at n positions of s attends over: the positions it sees padded to
// 256, as llama.cpp pads them, so that decode passes keep one graph for 256 positions. The mask hides the padding.
func (c *Chunk) kvLen(s *Session, n int) int {
	if c.nAttn == 0 {
		return 0
	}
	return min((n+255)/256*256, s.kvCap)
}

// forwardInParts runs a step of more tokens than a pass carries as passes of at most m, one after another; the one
// that reaches the step's mark takes it.
func (c *Chunk) forwardInParts(st Step, m int) ([]Result, error) {
	h, out := c.Hidden(), Result{}
	for i := 0; i < st.T; i += m {
		j := min(i+m, st.T)
		part := Step{S: st.S, T: j - i, Head: st.Head && j == st.T, TopK: st.TopK, MaxID: st.MaxID, Quiet: st.Quiet || st.Head && j < st.T}
		if i < st.MarkAt && st.MarkAt <= j {
			part.MarkAt = st.MarkAt - i
		}
		if st.Tokens != nil {
			part.Tokens = st.Tokens[i:j]
		} else {
			part.X = st.X[i*h : j*h]
		}
		if st.IDs != nil {
			part.IDs = st.IDs[i:j]
		}
		res, err := c.Forward([]Step{part})
		if err != nil {
			if i > 0 && !errors.Is(err, ErrDevice) { // the session has moved on: there is no way back
				err = fmt.Errorf("%w: %v", ErrDevice, err)
			}
			return nil, err
		}
		if res[0].Mark != nil {
			out.Mark = res[0].Mark
		}
		if part.Head {
			res[0].Mark = out.Mark
			return res, nil
		}
		out.Hidden = append(out.Hidden, res[0].Hidden...)
	}
	return []Result{out}, nil
}
