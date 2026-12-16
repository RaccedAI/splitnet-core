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
	"syscall"

	"splitmeshai/internal/gguf"
)

// mtpHead is a qwen4exp model's MTP head, as llama.cpp's graph_mtp runs it (src/models/qwen4exp.cpp, v1.1.1): one more
// block after the model's layers, a full-attention one with caches of its own, which guesses the token after next. At
// a position it reads the output of the model's last block at the position before, every stream normed, and the
// embedding of the position's own token, normed and repeated into every stream, through one projection of the two
// side by side; then the block runs as any other, and a final mixer of its own and the output layer give the logits
// of the token that follows. A further guess reads the block's own output in place of the last block's.
//
// It comes from a file of its own (Options.MTP), the one a model's repo publishes as mtp-*.gguf, with that file's token
// embedding and output layer: llama.cpp reads them from there too when it is given the file as its draft model.
type mtpHead struct {
	ctx           *C.struct_ggml_context
	buf           C.ggml_backend_buffer_t
	L             layer
	ehProj        tensor  // [2*embd, embd]
	eNorm, hNorm  tensor  // [embd], and [embd*hc] for [embd, hc]
	head          hcMixer // the final mixer before the output layer
	embed, output tensor
	sched         C.ggml_backend_sched_t // of the draft passes, so that the layers' pass keeps its graph
	prev          *builder
}

// loadMTP loads the MTP head at path next to a chunk that has the output layer.
func (c *Chunk) loadMTP(path string) error {
	if c.hp.hc == 0 || !c.HasHead() || c.window == 0 {
		return errors.New("an MTP head goes with the output layer of a qwen4exp model, on a chunk with a window")
	}
	shards, err := openShards(path)
	if err != nil {
		return err
	}
	defer closeShards(shards)
	hp, err := readHparams(shards[0].g)
	if err != nil {
		return err
	}
	layout, err := gguf.Open(path)
	if err != nil {
		return err
	}
	vocab, head := layout.Vocab, layout.MTP
	layout.Close()
	shape := func(h *hparams) string { // what the block's graph is built from
		return fmt.Sprint(h.nLayer, h.embd, h.nHead, h.nHeadKV, h.headDim, h.nRot, h.sections, h.ropeBase, h.eps, h.nExpert, h.nExpertUsed,
			h.expScale, h.hc, h.hcLowRank, h.kpool, h.idxTop, h.idxHeads, h.idxDim)
	}
	switch {
	case head != 1:
		return fmt.Errorf("it holds %d MTP blocks: this engine runs a head of one", head)
	case shape(&hp) != shape(&c.hp) || vocab != c.hp.vocab:
		return fmt.Errorf("it is the head of another model: %s and %d tokens, where the model has %s and %d", shape(&hp), vocab, shape(&c.hp), c.hp.vocab)
	}
	var names []string
	for _, s := range shards {
		for i := C.int64_t(0); i < C.gguf_get_n_tensors(s.g); i++ {
			names = append(names, C.GoString(C.gguf_get_tensor_name(s.g, i)))
		}
	}
	m := &mtpHead{ctx: C.new_ctx(C.size_t(len(names)), 0)}
	for _, name := range names {
		_, t := metaTensor(shards, name)
		C.ggml_set_name(C.ggml_dup_tensor(m.ctx, t), cstr(name))
	}
	if m.buf = C.ggml_backend_alloc_ctx_tensors(m.ctx, backend); m.buf == nil {
		m.free()
		return errors.New("out of device memory for its weights")
	}
	maps := make([][]byte, len(shards))
	err = copyTensors(m.ctx, shards, names, maps, nil)
	for _, mm := range maps {
		if mm != nil {
			syscall.Munmap(mm)
		}
	}
	if err != nil {
		m.free()
		return err
	}
	bd := &binder{ctx: m.ctx}
	m.L = bd.layer(&c.hp, c.hp.nLayer, false, hp.mtpQSA, false)
	m.L.mtp, m.L.i = true, len(c.layers)
	p := fmt.Sprintf("blk.%d.nextn.", c.hp.nLayer)
	m.ehProj, m.eNorm, m.hNorm, m.head = bd.get(p+"eh_proj.weight"), bd.get(p+"enorm.weight"), bd.get(p+"hnorm.weight"), bd.mixer(p+"hc_head")
	m.embed, m.output = bd.get("token_embd.weight"), bd.get("output.weight")
	if bd.missing != "" {
		m.free()
		return fmt.Errorf("missing tensor %s", bd.missing)
	}
	m.sched = C.new_sched(backend, cpu, graphSize)
	c.mtp = m
	c.addCaches(&m.L)
	log.Printf("ggml: %.2f GB of weights for the MTP head, which drafts for windows of up to %d rows", float64(C.ggml_backend_buffer_get_size(m.buf))/1e9, c.Window())
	return nil
}

func (m *mtpHead) free() {
	if m == nil {
		return
	}
	if m.prev != nil {
		C.ggml_free(m.prev.ctx)
	}
	if m.sched != nil {
		C.ggml_backend_sched_free(m.sched)
	}
	if m.buf != nil {
		C.ggml_backend_buffer_free(m.buf)
	}
	if m.ctx != nil {
		C.ggml_free(m.ctx)
	}
}

// mtpBlock runs the head's block over the pass's rows: h is what each row reads as the last block's output,
// [embd*hc, T], and e its token's embedding, [embd, T]. It returns the block's output, [embd, hc, T], having written
// each row's keys and values to its position's rows of the block's caches.
func (b *builder) mtpBlock(h, e tensor) tensor {
	ctx, hp, m := b.ctx, &b.c.hp, b.c.mtp
	D, hc, T := i64(hp.embd), i64(hp.hc), i64(b.T)
	hn := C.ggml_mul(ctx, C.ggml_rms_norm(ctx, C.ggml_reshape_3d(ctx, h, D, hc, T), C.float(hp.eps)), C.ggml_reshape_2d(ctx, m.hNorm, D, hc))
	en := C.ggml_repeat_4d(ctx, C.ggml_reshape_3d(ctx, b.norm(e, m.eNorm), D, 1, T), D, hc, T, 1)
	res := C.ggml_mul_mat(ctx, m.ehProj, C.ggml_concat(ctx, en, hn, 0)) // per stream: the two side by side, projected
	L := &m.L
	cur, inject := b.hcMix(res, &L.hcAttn, true)
	res = b.hcCombine(res, b.attention(L.i, L, cur), inject)
	cur, inject = b.hcMix(res, &L.hcFFN, true)
	return b.hcCombine(res, b.ffn(L, cur), inject)
}

// mtpRows keeps the head's caches up with the pass: its block runs over the pass's rows, each reading its own token
// and the last block's output res of the row before, which for a lane's first row the session kept from its pass
// before (state.hrow: the row behind the pending rows it keeps). Nothing reads what the block gives here: its rows of
// the caches are what a draft attends over. Each session then keeps the rows its next pass, or a draft, may go on
// from: every row that stays pending, else the last.
func (b *builder) mtpRows(res tensor) {
	ctx, hp := b.ctx, &b.c.hp
	w := i64(hp.embd * hp.hc)
	flat := C.ggml_reshape_2d(ctx, res, w, i64(b.T))
	var hs []tensor
	for _, ln := range b.lanes {
		s, Tl := ln.S, i64(ln.T)
		rows := b.cols(flat, ln, 1)
		h := C.ggml_get_rows(ctx, s.hrow, ln.hsel)
		b.expand(h) // read before the lane's rows take its place
		if Tl > 1 {
			h = C.ggml_concat(ctx, h, C.ggml_view_2d(ctx, rows, w, Tl-1, rows.nb[1], 0), 1)
		}
		hs = append(hs, h)
		row := func(from, n C.int64_t, to tensor) {
			b.expand(C.ggml_cpy(ctx, C.ggml_view_2d(ctx, rows, w, n, rows.nb[1], C.size_t(from)*rows.nb[1]), C.ggml_view_2d(ctx, to, w, n, to.nb[1], 0)))
		}
		if ln.Window {
			row(0, Tl, s.hrow)
		} else {
			row(Tl-1, 1, s.hrow)
		}
		if ln.mk != nil {
			row(i64(ln.MarkAt-1), 1, ln.mk.hrow)
		}
	}
	b.expand(b.mtpBlock(b.cat(hs, 1), C.ggml_get_rows(ctx, b.c.mtp.embed, b.mtpIDs)))
}

// buildDraft is a draft pass: the head's block alone, one row a lane at the lane's position, reading the token before
// it and what the session's chain holds, and writing the block's output there for the draft after it. It returns the
// rows' logits.
func (b *builder) buildDraft() tensor {
	ctx, hp, m := b.ctx, &b.c.hp, b.c.mtp
	w := i64(hp.embd * hp.hc)
	var hs []tensor
	for _, ln := range b.lanes {
		hs = append(hs, ln.S.chain)
	}
	res := b.mtpBlock(b.cat(hs, 1), C.ggml_get_rows(ctx, m.embed, b.mtpIDs))
	flat := C.ggml_reshape_2d(ctx, res, w, i64(b.T))
	for _, ln := range b.lanes {
		b.expand(C.ggml_cpy(ctx, b.cols(flat, ln, 1), ln.S.chain))
	}
	mixed, _ := b.hcMix(res, &m.head, true)
	return C.ggml_mul_mat(ctx, m.output, mixed)
}

// Draft guesses the n tokens that follow token, the one the session's next pass runs first, at its position: the
// head's pick after token, then its pick after that one, and so on, each the likeliest by the head. The guesses are
// worth what the head's caches hold: every pass of the session so far must have brought its rows' ids (Step.Tokens or
// Step.IDs). It changes nothing a pass of the session reads but the head's rows from the session's position on,
// which the pass that runs those positions writes again.
func (c *Chunk) Draft(s *Session, token int32, n int) ([]int32, error) {
	ids, _, err := c.draft(s, token, n, 1)
	out := make([]int32, len(ids))
	for i, c := range ids {
		out[i] = c[0]
	}
	return out, err
}

// draft is Draft with each guess's k best candidates and their logits, best first.
// ponytail: one session a call, and one compute a guess; several sessions' guesses in a pass, or a session's chain in
// one graph, if the launches show in a step's time.
func (c *Chunk) draft(s *Session, token int32, n, k int) (ids [][]int32, logits [][]float32, err error) {
	switch {
	case c.mtp == nil:
		return nil, nil, errors.New("ggml: the chunk has no MTP head")
	case s == nil || s.c != c || s.released:
		return nil, nil, errors.New("ggml: the session is released or belongs to another chunk")
	case token < 0 || int(token) >= c.hp.vocab:
		return nil, nil, fmt.Errorf("ggml: token id %d out of range", token)
	}
	n = min(n, c.maxPos-s.pos)
	if n <= 0 {
		return nil, nil, nil
	}
	if err := s.growKV(s.pos + n); err != nil {
		return nil, nil, err
	}
	// the chain starts from the last block's output before the session's position, which is where its next pass reads it
	views := C.new_ctx(2, 0)
	from := C.ggml_view_2d(views, s.hrow, s.hrow.ne[0], 1, s.hrow.nb[1], C.size_t(max(s.rep, 1)-1)*s.hrow.nb[1])
	C.ggml_backend_view_init(from)
	C.ggml_backend_tensor_copy(from, s.chain)
	C.ggml_free(views)
	m := c.mtp
	for i := 0; i < n; i++ {
		ln := &lane{Step: Step{S: s, T: 1, Tokens: []int32{token}, Head: true, TopK: k}, pos: s.pos + i}
		p := c.qsaPlan(ln.pos, 1)
		key := fmt.Sprint("draft|", s.id, s.kvCap, c.kvLen(s, ln.pos+1), p.n, p.ring, p.dense, p.held, k)
		b, _, err := c.graph(m.sched, &m.prev, key, []*lane{ln}, func(b *builder) { b.head, b.draft = true, true })
		if err != nil {
			return ids, logits, err
		}
		if st := C.ggml_backend_sched_graph_compute(m.sched, b.gf); st != C.GGML_STATUS_SUCCESS {
			C.ggml_free(b.ctx)
			m.prev = nil
			return ids, logits, fmt.Errorf("%w: graph compute returned %d", ErrDevice, int(st))
		}
		r := b.results()[0]
		if len(r.TopIDs) == 0 {
			return ids, logits, errors.New("ggml: the MTP head returned no candidates")
		}
		ids, logits = append(ids, r.TopIDs), append(logits, r.TopLogits)
		token = r.TopIDs[0]
	}
	return ids, logits, nil
}
