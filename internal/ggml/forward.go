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
// session and 35 more for each further one: eight sessions that attend sparsely through all 48 layers of
// Qwen3.8-Flash-Next come to about 17500 (the tiny qwen4exp's counts, times six, with ten experts a token).
const graphSize = 32768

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
	MarkAt int   // a mark of the session as it is after this many of the T rows (0: none): T, or fewer in a pass of one step

	// Window leaves the step's rows pending: the session's next pass goes on from any of them (Session.Rollback). It
	// takes 2 to Chunk.Window rows, alone in its pass and with no mark.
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

// Forward runs one pass: one step of any T, or single-token steps of distinct sessions that share Head and MaxID,
// which share every weight read of the pass. Candidates come from the device sorted by logit; at the TopK-th place a
// tie may go to either id. An error other than ErrDevice leaves every session as it was.
//
// A mark at a row inside the pass (Step.MarkAt) is written by the pass's graph, where each layer's state passes that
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
	key := c.passKey(steps)
	var inner *Mark
	if st := steps[0]; st.MarkAt > 0 && st.MarkAt < st.T {
		var err error
		if inner, err = st.S.newMark(st.S.pos + st.MarkAt); err != nil {
			log.Printf("ggml: no mark at position %d: %v", st.S.pos+st.MarkAt, err)
		} else {
			key += fmt.Sprint("|mark ", inner.id)
		}
	}
	lanes := make([]*lane, len(steps))
	T := 0
	for i, st := range steps {
		lanes[i] = &lane{Step: st, t0: T, pos: st.S.pos, rep: st.S.rep}
		T += st.T
	}
	lanes[0].mk = inner
	b, built, err := c.graph(c.sched, &c.prev, key, lanes, func(b *builder) {
		b.head, b.catchUp = steps[0].Head, c.catchesUp(steps)
		b.crop = b.head && len(steps) == 1 && b.T > 1 && !steps[0].Rows && !b.catchUp
	})
	if err != nil {
		if inner != nil {
			inner.Release()
		}
		return nil, err
	}
	c.passStart(b)
	if st := C.ggml_backend_sched_graph_compute(c.sched, b.gf); st != C.GGML_STATUS_SUCCESS || c.pageErr != nil {
		C.ggml_free(b.ctx)
		c.prev = nil
		return nil, fmt.Errorf("%w: graph compute returned %d (%v)", ErrDevice, int(st), c.pageErr)
	}
	c.passEnd(b)
	res := b.results()
	var ids []uint64
	for i, ln := range b.lanes {
		s := ln.S
		before := s.pleTail
		s.pos += ln.T
		if b.pleEmb != nil {
			tail := func(tokens []int32) []int32 { // the n-gram hash's tokens once the session has run these too
				all := append(slices.Clone(before), tokens...)
				return all[max(0, len(all)-(c.hp.pleNgram-1)):]
			}
			if ln.mk != nil {
				ln.mk.pleTail = tail(ln.Tokens[:ln.MarkAt])
			}
			s.pleTail = tail(ln.Tokens)
		}
		if s.pend, s.rep, s.win, s.tail0 = 0, 0, nil, nil; ln.Window { // the rows are pending: all of them count until a rollback says fewer
			s.pend, s.rep, s.win, s.tail0 = ln.T, ln.T, slices.Clone(ln.Tokens), before
		}
		switch {
		case ln.mk != nil:
			res[i].Mark = ln.mk
		case ln.MarkAt == ln.T: // at the pass's end: the session's state as it is now
			var err error
			if res[i].Mark, err = s.Mark(); err != nil {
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

// graph returns the graph of a pass of lanes, ready to compute with its inputs set: the one *prev holds on sched when
// its key is key, only its inputs changed, else a new one, which set finishes describing before it is built. *prev
// is that graph from then on, allocated on sched until another one is.
func (c *Chunk) graph(sched C.ggml_backend_sched_t, prev **builder, key string, lanes []*lane, set func(*builder)) (b *builder, built bool, err error) {
	b = *prev
	if built = b == nil || b.key != key; !built { // the last pass's graph fits this one: only its inputs change
		for i, ln := range lanes {
			b.lanes[i].Step, b.lanes[i].pos, b.lanes[i].rep = ln.Step, ln.pos, ln.rep
		}
	} else {
		if b != nil {
			C.ggml_free(b.ctx)
			*prev = nil
		}
		ctx := C.new_ctx(graphSize, graphSize)
		b = &builder{ctx: ctx, gf: C.ggml_new_graph_custom(ctx, graphSize, false), c: c, key: key, lanes: lanes}
		for _, ln := range lanes {
			b.T += ln.T
		}
		set(b)
		b.build()
		if i := C.first_unsupported(backend, b.gf); i >= 0 && cpu != nil && !c.fellBack {
			c.fellBack = true
			t := C.ggml_graph_node(b.gf, i)
			log.Printf("ggml: %s cannot run %s (%s), so the CPU runs it, slowly", Device(), C.GoString(C.ggml_op_desc(t)), C.GoString(&t.name[0]))
		}
		C.ggml_backend_sched_reset(sched)
		if !C.ggml_backend_sched_alloc_graph(sched, b.gf) {
			C.ggml_free(ctx)
			return nil, false, errors.New("ggml: out of device memory for the pass")
		}
		*prev = b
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
	for _, st := range steps {
		s := st.S
		switch {
		case s == nil || s.c != c || s.released:
			return errors.New("ggml: the session is released or belongs to another chunk")
		case seen[s]:
			return errors.New("ggml: the steps of one pass need distinct sessions")
		case st.T <= 0:
			return errors.New("ggml: T must be positive")
		case len(steps) > 1 && st.T != 1:
			return errors.New("ggml: a pass of several sessions steps each by one token")
		case c.paged() && len(steps) > c.MaxRows():
			return fmt.Errorf("ggml: %d sessions in a pass, and the device holds the experts of %d tokens", len(steps), c.MaxRows())
		case st.Head != steps[0].Head || st.MaxID != steps[0].MaxID:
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
		case st.Window && (st.T < 2 || st.T > c.Window() || st.MarkAt > 0 || len(steps) > 1):
			return fmt.Errorf("ggml: a pass leaves 2 to %d rows of one session pending, with no mark: not %d of %d sessions, with one after %d",
				c.Window(), st.T, len(steps), st.MarkAt)
		case st.Rows && !st.Head, st.Rows && st.T > 1 && len(steps) > 1:
			return errors.New("ggml: every row's candidates come from the head, for one session")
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

// passKey names the graph steps need: everything its shape and its tensors depend on. Inputs carry the rest (token
// ids, hidden states, positions, masks, cache rows), so a graph serves every pass with its key, as long as no other
// graph was allocated in between (the scheduler keeps one allocation). A session's single-token passes keep a key
// while the rows they attend over (kvLen) and the blocks they score (poolRows) keep their padded lengths: for 256
// positions less the one by which the two paddings step apart.
func (c *Chunk) passKey(steps []Step) string {
	k := fmt.Sprint(steps[0].Head, steps[0].MaxID, c.catchesUp(steps))
	for _, st := range steps {
		s, p := st.S, c.qsaPlan(st.S.pos, st.T)
		k += fmt.Sprintf("|%d %d %d %d %d %t %t %d %d %t %t", s.id, s.kvCap, st.T, c.kvLen(s, st.S.pos+st.T), p.n, p.ring, p.dense, p.held, st.TopK,
			st.Window, st.Rows)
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
		part := Step{S: st.S, T: j - i, Head: st.Head && j == st.T, TopK: st.TopK, MaxID: st.MaxID}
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
