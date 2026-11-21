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
)

// graphSize bounds the nodes of one pass (about 80 per layer for one session, more per extra session).
const graphSize = 16384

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
}

// Result is what a step returned: Hidden (T rows), Logits (below MaxID), or TopIDs and TopLogits.
type Result struct {
	Hidden, Logits []float32
	TopIDs         []int32
	TopLogits      []float32
}

// Forward runs one pass: one step of any T, or single-token steps of distinct sessions that share Head and MaxID,
// which share every weight read of the pass. Candidates come from the device sorted by logit; at the TopK-th place a
// tie may go to either id. An error other than ErrDevice leaves every session as it was.
func (c *Chunk) Forward(steps []Step) ([]Result, error) {
	if err := c.check(steps); err != nil {
		return nil, err
	}
	if m := c.MaxRows(); m > 0 && steps[0].T > m {
		return c.forwardInParts(steps[0], m)
	}
	for _, st := range steps {
		if err := st.S.growKV(st.S.pos + st.T); err != nil {
			return nil, err
		}
	}
	key := c.passKey(steps)
	b := c.prev
	if b != nil && b.key == key { // the last pass's graph fits this one: only its inputs change
		for i, st := range steps {
			b.lanes[i].Step, b.lanes[i].pos = st, st.S.pos
		}
	} else {
		if b != nil {
			C.ggml_free(b.ctx)
			c.prev = nil
		}
		ctx := C.new_ctx(graphSize, graphSize)
		b = &builder{ctx: ctx, gf: C.ggml_new_graph_custom(ctx, graphSize, false), c: c, head: steps[0].Head, key: key}
		for _, st := range steps {
			b.lanes = append(b.lanes, &lane{Step: st, t0: b.T, pos: st.S.pos})
			b.T += st.T
		}
		b.crop = b.head && len(steps) == 1 && b.T > 1
		b.build()
		if i := C.first_unsupported(backend, b.gf); i >= 0 && cpu != nil && !c.fellBack {
			c.fellBack = true
			t := C.ggml_graph_node(b.gf, i)
			log.Printf("ggml: %s cannot run %s (%s), so the CPU runs it, slowly", Device(), C.GoString(C.ggml_op_desc(t)), C.GoString(&t.name[0]))
		}
		C.ggml_backend_sched_reset(c.sched)
		if !C.ggml_backend_sched_alloc_graph(c.sched, b.gf) {
			C.ggml_free(ctx)
			return nil, errors.New("ggml: out of device memory for the pass")
		}
		c.prev = b
	}
	b.setInputs()
	c.passStart(b)
	if st := C.ggml_backend_sched_graph_compute(c.sched, b.gf); st != C.GGML_STATUS_SUCCESS || c.pageErr != nil {
		C.ggml_free(b.ctx)
		c.prev = nil
		return nil, fmt.Errorf("%w: graph compute returned %d (%v)", ErrDevice, int(st), c.pageErr)
	}
	c.passEnd(b)
	res := b.results()
	for _, ln := range b.lanes {
		ln.S.pos += ln.T
		if b.pleEmb != nil {
			s := ln.S
			s.pleTail = append(s.pleTail, ln.Tokens...)
			s.pleTail = s.pleTail[max(0, len(s.pleTail)-(c.hp.pleNgram-1)):]
		}
	}
	return res, nil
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
// graph was allocated in between (the scheduler keeps one allocation).
func (c *Chunk) passKey(steps []Step) string {
	k := fmt.Sprint(steps[0].Head, steps[0].MaxID)
	for _, st := range steps {
		s, nb := st.S, 0
		if c.nQSA > 0 && (s.pos+st.T)/c.hp.kpool > c.hp.idxTop {
			nb = (s.pos + st.T) / c.hp.kpool
		}
		k += fmt.Sprintf("|%d %d %d %d %d %d", s.id, s.kvCap, st.T, c.kvLen(s, st.T), nb, st.TopK)
	}
	return k
}

// kvLen is how many cache rows a pass of T tokens at s's position attends over: the positions it sees padded to 256,
// as llama.cpp pads them, so that decode passes keep one graph for 256 positions. The mask hides the padding.
func (c *Chunk) kvLen(s *Session, T int) int {
	if c.nAttn == 0 {
		return 0
	}
	return min((s.pos+T+255)/256*256, s.kvCap)
}

// forwardInParts runs a step of more tokens than a pass carries as passes of at most m, one after another.
func (c *Chunk) forwardInParts(st Step, m int) ([]Result, error) {
	h, out := c.Hidden(), Result{}
	for i := 0; i < st.T; i += m {
		j := min(i+m, st.T)
		part := Step{S: st.S, T: j - i, Head: st.Head && j == st.T, TopK: st.TopK, MaxID: st.MaxID}
		if st.Tokens != nil {
			part.Tokens = st.Tokens[i:j]
		} else {
			part.X = st.X[i*h : j*h]
		}
		res, err := c.Forward([]Step{part})
		if err != nil {
			if i > 0 && !errors.Is(err, ErrDevice) { // the session has moved on: there is no way back
				err = fmt.Errorf("%w: %v", ErrDevice, err)
			}
			return nil, err
		}
		if part.Head {
			return res, nil
		}
		out.Hidden = append(out.Hidden, res[0].Hidden...)
	}
	return []Result{out}, nil
}
