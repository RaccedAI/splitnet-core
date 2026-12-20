//go:build ggml

package ggml

/*
#include "cgo.h"
*/
import "C"

import (
	"cmp"
	"log"
	"math"
	"slices"
)

// Sessions that step together, a token or a window each, run through a layer's stateful ops together too: ggml's delta
// rule, conv, attention and indexer each take several sequences in one op, where an op a session costs a launch a session. What
// those ops need is that the sessions' states lie side by side, in the bank, and that their caches are rows of one
// tensor, the pool (pool.go). The graph of such a pass names no session: which ones it is for, where each one's rows are
// and how far it has come are inputs. So it serves every pass of as many sessions, whoever joins or leaves.

// bank holds the states of the sessions that step together: a state whose every tensor has one dimension more, the
// seats. A session sits in one seat or in none, and its state is where it sits (Session.state).
type bank struct {
	state
	seats []*Session
	at    []state // each seat's part of the tensors
	views *C.struct_ggml_context
	full  bool     // the device had no memory for more seats: whoever finds none steps on its own state
	last  []uint64 // the sessions of the last pass of several lanes, seated or not
}

// each calls f with the place of every tensor of the state, in one order for every state of a chunk: those a mark
// holds too (tensors), the inputs of pending rows, and the MTP head's chain.
func (st *state) each(f func(t *tensor)) {
	for _, ts := range [][]tensor{st.conv, st.ssm, st.open, st.pk, st.pv, st.pgb} {
		for i := range ts {
			f(&ts[i])
		}
	}
	for _, t := range []*tensor{&st.pleConv, &st.hrow, &st.chain} {
		f(t)
	}
}

// part is the state's tensors cut, or of a bank's first seats seen, along their last dimension, as views in ctx: cut
// gives the view of each tensor there is.
func (st *state) part(cut func(t tensor) tensor) state {
	out := state{}
	for _, p := range [][2]*[]tensor{{&out.conv, &st.conv}, {&out.ssm, &st.ssm}, {&out.open, &st.open}, {&out.pk, &st.pk}, {&out.pv, &st.pv}, {&out.pgb, &st.pgb}} {
		*p[0] = slices.Clone(*p[1])
	}
	out.pleConv, out.hrow, out.chain = st.pleConv, st.hrow, st.chain
	out.each(func(t *tensor) {
		if *t != nil {
			*t = cut(*t)
		}
	})
	return out
}

// seatsOf is n of a bank tensor's seats, from the first-th on. One seat has the shape and the strides of a session's own
// tensor, of two or three dimensions, as ggml's copy between them asks; several keep the seats as a dimension after
// those.
func seatsOf(ctx *C.struct_ggml_context, t tensor, first, n int) tensor {
	three := t.ne[3] > 1 // a bank has at least two seats
	switch {
	case three && n > 1:
		return C.ggml_view_4d(ctx, t, t.ne[0], t.ne[1], t.ne[2], i64(n), t.nb[1], t.nb[2], t.nb[3], C.size_t(first)*t.nb[3])
	case three:
		return C.ggml_view_3d(ctx, t, t.ne[0], t.ne[1], t.ne[2], t.nb[1], t.nb[2], C.size_t(first)*t.nb[3])
	case n > 1:
		return C.ggml_view_3d(ctx, t, t.ne[0], t.ne[1], i64(n), t.nb[1], t.nb[2], C.size_t(first)*t.nb[2])
	}
	return C.ggml_view_2d(ctx, t, t.ne[0], t.ne[1], t.nb[1], C.size_t(first)*t.nb[2])
}

// seat has the lanes' sessions sit in the bank's first seats, one each, and sorts the lanes by seat. A session moves by
// a copy of its state on the device, and only when the pass's company changed: one that stays keeps its seat. It
// reports false, with every session where it was or at home, when the device has no memory for so many seats.
func (c *Chunk) seat(lanes []*lane) bool {
	n := len(lanes)
	if !c.growBank(n) {
		return false
	}
	in, out := c.bank.movers(lanes)
	for _, s := range out {
		s.leave()
	}
	for _, s := range in {
		s.sit(slices.Index(c.bank.seats[:n], nil))
	}
	slices.SortFunc(lanes, func(a, b *lane) int { return cmp.Compare(a.S.seat, b.S.seat) })
	return true
}

// movers are the sessions that must move for the lanes to sit in the first seats: those of the lanes that sit elsewhere,
// and the others that sit there.
func (bk *bank) movers(lanes []*lane) (in, out []*Session) {
	n := len(lanes)
	for _, ln := range lanes {
		if s := ln.S; s.seat < 0 || s.seat >= n {
			in = append(in, s)
		}
	}
	for _, s := range bk.seats[:min(n, len(bk.seats))] {
		if s != nil && !slices.ContainsFunc(lanes, func(ln *lane) bool { return ln.S == s }) {
			out = append(out, s)
		}
	}
	return in, out
}

// pays reports whether the lanes should step together. Each session that moves for it costs a copy of its state, which
// one pass together does not win back: so they do when hardly any must, as when a session joins others or leaves them,
// or when the same sessions stepped in the last such pass too. On a ring, where the sessions that meet in a pass are
// others each time, they mostly go one by one.
func (c *Chunk) pays(lanes []*lane) bool {
	if c.bank == nil {
		c.bank = &bank{}
	}
	ids := make([]uint64, len(lanes))
	for i, ln := range lanes {
		ids[i] = ln.S.id
	}
	slices.Sort(ids)
	again := slices.Equal(ids, c.bank.last)
	c.bank.last = ids
	in, out := c.bank.movers(lanes)
	return again || len(in)+len(out) <= max(2, len(lanes)/2)
}

// growBank makes the bank hold n seats, in powers of two: a larger bank takes the place of the one there is, with
// every seated session in the seat of the same number.
func (c *Chunk) growBank(n int) bool {
	old := c.bank
	if n <= len(old.seats) || old.full {
		return n <= len(old.seats)
	}
	seats := 2
	for seats < n {
		seats *= 2
	}
	st, err := c.newState(seats)
	if err != nil {
		log.Printf("ggml: %d sessions that step together run one by one through the layers' states: %v", n, err)
		old.full = true
		return false
	}
	bk := &bank{state: st, seats: make([]*Session, seats), at: make([]state, seats), last: old.last}
	if st.buf != nil {
		C.ggml_backend_buffer_clear(st.buf, 0)
	}
	bk.views = C.new_ctx(C.size_t(seats*(6*len(st.conv)+3)), 0)
	for i := range bk.at {
		bk.at[i] = st.part(func(t tensor) tensor {
			v := seatsOf(bk.views, t, i, 1)
			C.ggml_backend_view_init(v)
			return v
		})
	}
	c.bank = bk
	for i, s := range old.seats {
		if s != nil {
			s.seat = -1 // sit takes the state from where it is, which is the old bank still
			s.sit(i)
		}
	}
	old.free()
	c.dropGraphs()
	return true
}

func (bk *bank) free() {
	if bk == nil {
		return
	}
	if bk.views != nil {
		C.ggml_free(bk.views)
	}
	bk.state.free()
}

// sit moves the session's state to seat i of the bank, which is empty.
func (s *Session) sit(i int) {
	bk := s.c.bank
	s.move(bk.at[i])
	if s.seat >= 0 {
		bk.seats[s.seat] = nil
	}
	s.seat, bk.seats[i] = i, s
}

// leave takes the session out of its seat, if it has one: its state goes back to its own tensors.
func (s *Session) leave() {
	if s.seat < 0 {
		return
	}
	s.c.bank.seats[s.seat] = nil
	s.move(s.own)
	s.seat = -1
}

// move copies the session's state to the tensors of to, on the device, and has it live there from now on, with the
// chain of a draft, which may be under way; the inputs of rows that nothing can replay any more are left behind.
func (s *Session) move(to state) {
	from, dst := s.state.tensors(), to.tensors()
	if s.chain != nil {
		from, dst = append(from, s.chain), append(dst, to.chain)
	}
	if s.rep > 0 {
		for i := range s.pk {
			if s.pk[i] != nil {
				from, dst = append(from, s.pk[i], s.pv[i], s.pgb[i]), append(dst, to.pk[i], to.pv[i], to.pgb[i])
			}
		}
	}
	for i, t := range from {
		C.ggml_backend_tensor_copy(t, dst[i])
	}
	s.state = to
}

// rowedDevice reports whether the device attends for several sessions in one op, each over its own list of the pool's
// rows (ggml_flash_attn_ext_rows). ggml-cuda does from Turing on, so a V100 steps sessions one by one through the
// stateful ops. A device that runs no flash attention for the model's heads at all leaves both forms to the CPU, which
// has both.
func (c *Chunk) rowedDevice() bool {
	if c.nAttn == 0 {
		return true
	}
	hd, H, KV := i64(c.hp.headDim), i64(c.hp.nHead), i64(c.hp.nHeadKV)
	ctx := C.new_ctx(16, 0)
	defer C.ggml_free(ctx)
	runs := func(n C.int64_t) bool {
		q := C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_F32, hd, 1, H, n)
		kv := C.ggml_permute(ctx, C.ggml_new_tensor_3d(ctx, c.kvType, hd, KV, 256), 0, 2, 1, 3)
		mask := C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_F16, 256, 1, 1, n)
		scale := C.float(1 / math.Sqrt(float64(c.hp.headDim)))
		if n == 1 {
			return bool(C.ggml_backend_supports_op(backend, C.ggml_flash_attn_ext(ctx, q, kv, kv, mask, scale, 0, 0)))
		}
		rows := C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_I32, 256, n)
		return bool(C.ggml_backend_supports_op(backend, C.ggml_flash_attn_ext_rows(ctx, q, kv, kv, mask, rows, scale, 0, 0)))
	}
	return runs(2) || !runs(1)
}

// group is a part of a pass whose rows run through the stateful ops together, T rows of each of its lanes, one lane's
// after the other's: one lane, on its session's state and its own run of the caches, or several, on the bank's first
// seats. Those have as many rows as the longest of them: a lane with fewer runs its last row again for the rest, rows
// that are dropped when the pass is over, as a rollback drops them.
type group struct {
	state  // what its ops read and write: the session's, or the bank's first seats, with one dimension more
	lanes  []*lane
	t0, T  int
	window bool        // the rows stay pending
	mk     *Mark       // the mark the graph writes for its one lane (nil: none)
	in     *bankInputs // of several lanes

	// in a chunk with a window: how many of the rows its session's last pass left pending each lane goes on from, and the
	// inputs that say so
	repN     tensor // i32 [lanes]: that count, which the delta rule replays
	repCols  tensor // i32 [convK-1, lanes]: the columns of a conv history that are its window behind those rows
	repColsP tensor // i32: the same of the PLE conv's history
	hsel     tensor // i32 [1, lanes]: the row of the session's hrow that is the last block's output before the lane's first row
}

// grouped sorts the lanes of a pass into groups, and the lanes themselves, and their rows, into the order of those: the
// lane that brings a part of a prompt first, so that the rows the pass returns something for are its last ones. The
// lanes of a token or a window step together when there are several, the device can (rowed) and the bank holds them, by
// as many rows as the longest of them has (group): rows that stay pending when that is more than one, a single token's
// too, so a lane that takes a mark then is not among them, nor one whose cache ends before so many rows. A lane that
// turns sparse within those rows pools the keys of all its positions, so it runs by itself.
func (c *Chunk) grouped(lanes []*lane) (groups []*group) {
	var one, together []*lane
	T := 1
	for _, ln := range lanes {
		if ln.prompt() == 0 {
			T = max(T, ln.T)
		}
	}
	for _, ln := range lanes {
		p := c.qsaPlan(ln.pos, T)
		if c.rowed && ln.prompt() == 0 && (p.n == 0 || p.ring) && (T == 1 || ln.MarkAt == 0 && (c.nAttn == 0 || ln.pos+T <= ln.S.kvCap)) {
			together = append(together, ln)
		} else {
			one = append(one, ln)
		}
	}
	if len(together) == 1 || len(together) > 1 && !(c.pays(together) && c.seat(together)) {
		one, together = append(one, together...), nil
	}
	slices.SortStableFunc(one, func(a, b *lane) int { return cmp.Compare(b.prompt(), a.prompt()) })
	t0 := 0
	add := func(g *group) {
		g.t0 = t0
		for _, ln := range g.lanes {
			ln.t0, ln.g = t0, g
			t0 += g.T
		}
		groups = append(groups, g)
	}
	for _, ln := range one {
		add(&group{state: ln.S.state, lanes: []*lane{ln}, T: ln.T, window: ln.Window, mk: ln.mk})
	}
	if together != nil {
		T = 1 // the longest of those that do step together
		for _, ln := range together {
			T = max(T, ln.T)
		}
		add(&group{lanes: together, T: T, window: T > 1}) // build adds the seats' tensors, which are views of the graph
	}
	return groups
}

// prompt is 1 for a lane that brings a part of a prompt, else 0: a token, or a window.
func (ln *lane) prompt() int {
	if ln.T > 1 && !ln.Window || ln.Quiet {
		return 1
	}
	return 0
}

// lay puts the groups' lanes in the builder, in the order of their rows, and counts the pass's rows and those it
// returns something for: every row from the first that a lane wants. Lanes that step together count from their
// group's first row: which rows such a lane wants changes with how many it brought, and the graph must not.
func (b *builder) lay(groups []*group) {
	b.groups = groups
	first := -1
	for _, g := range groups {
		for _, ln := range g.lanes {
			if b.lanes = append(b.lanes, ln); first < 0 && ln.wants() > 0 {
				if first = ln.t0 + ln.T - ln.wants(); len(g.lanes) > 1 {
					first = g.t0
				}
			}
		}
		b.T += g.T * len(g.lanes)
	}
	if first >= 0 {
		b.want = b.T - first
	}
}

// bankInputs are the inputs of a group of several lanes, T rows each. Where a lane has no use for a write that the
// others need, it makes it all the same, to a place where it does nothing: one graph serves dense and sparse lanes
// side by side.
type bankInputs struct {
	n      int    // the cache rows each lane's list names: those of the longest lane, padded
	blocks int    // the pooled keys each lane scores; 0: every lane attends densely
	made   int    // the blocks each lane pools: those its rows may complete, from its first row's on (sparseBlocksW)
	rows   tensor // i64 [T*lanes]: the rows of the pool each row's keys and values go to
	kvRows tensor // i32 [n, lanes]: the rows of the pool that are each lane's positions, -1 past its run
	mask   tensor // f16 [n, T, 1, lanes]: causal; nil when every attention layer picks its rows
	raw    tensor // i64 [T*lanes]: the rows the raw indexer keys go to, the spare one for a lane that attends sparsely

	// when a lane attends sparsely. One that does not scores whatever keys its rows of the pool hold: it sees no more
	// blocks than a token picks, so it picks them all.
	slot       tensor // i64 [T*lanes]: the row of the bank's open blocks, or last positions' keys, that each row's raw key goes to
	blockSlots tensor // i32 [kpool*made*lanes], with a window: the rows there of the keys of the blocks a lane pools
	blockPos   tensor // i32 [4*made*lanes]: those blocks' first positions, in each M-RoPE section
	blockRows  tensor // i64 [made*lanes]: the rows their pooled keys go to
	scored     tensor // i32 [blocks*lanes]: the rows of the pooled keys each lane scores
	poolMask   tensor // f16 [blocks, T, 1, lanes]: 0 where a row's token sees a block, -inf elsewhere
	cells      tensor // i32 [kpool, blocks]: each block's positions
	tail       tensor // i32 [kpool-1, T, 1, lanes]: each token's positions in its incomplete block, padded with one past the last
	weights    tensor // the indexer heads' weights
	keep       tensor // f16 [n]: zeros, the mask value of every cell a token keeps
}

// bankRows is how many cache rows the graph of a pass of several lanes attends over, when they need at least need and
// the graph before this one, if it was of such a pass, attends over have: as many as it has, unless that is too few or
// far too many, so that a lane that leaves changes no length.
func bankRows(need, have int) int {
	need = (need + 255) / 256 * 256
	if have >= need && have <= max(4*need, 2048) {
		return have
	}
	return need
}

// bankNeed is the positions the longest of the lanes will hold, the rows that fill it up to its group's among them, and
// whether one attends sparsely.
func (c *Chunk) bankNeed(lanes []*lane) (n int, sparse bool) {
	for _, ln := range lanes {
		n = max(n, ln.pos+ln.g.T)
	}
	return n, c.sparse(n)
}

func (b *builder) newBankInputs(g *group) *bankInputs {
	ctx, hp, T, L := b.ctx, &b.c.hp, i64(g.T), i64(len(g.lanes))
	new1 := func(t C.enum_ggml_type, n C.int64_t) tensor { return b.input(C.ggml_new_tensor_1d(ctx, t, n)) }
	in := &bankInputs{n: b.bankN}
	if b.bankSparse {
		in.blocks = in.n / hp.kpool // every block that is complete at n positions: 256 is a multiple of kpool
	}
	in.rows = new1(C.GGML_TYPE_I64, T*L)
	in.kvRows = b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_I32, i64(in.n), L))
	if in.blocks == 0 || b.c.nQSA < b.c.nAttn {
		in.mask = b.input(C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_F16, i64(in.n), T, 1, L))
	}
	if b.c.nQSA > 0 {
		in.raw = new1(C.GGML_TYPE_I64, T*L)
	}
	if in.blocks == 0 {
		return in
	}
	in.made = (g.T + hp.kpool - 1) / hp.kpool
	kp, M := i64(hp.kpool), i64(in.made)
	in.slot, in.blockPos, in.blockRows = new1(C.GGML_TYPE_I64, T*L), new1(C.GGML_TYPE_I32, 4*M*L), new1(C.GGML_TYPE_I64, M*L)
	if b.c.window > 0 {
		in.blockSlots = new1(C.GGML_TYPE_I32, kp*M*L)
	}
	in.scored = new1(C.GGML_TYPE_I32, i64(in.blocks)*L)
	in.poolMask = b.input(C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_F16, i64(in.blocks), T, 1, L))
	in.cells = b.input(C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_I32, kp, i64(in.blocks)))
	in.tail = b.input(C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_I32, kp-1, T, 1, L))
	in.weights = C.ggml_fill(ctx, C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_F32, i64(hp.idxHeads), T, 1, L), C.float(1/math.Sqrt(float64(hp.idxDim))))
	in.keep = C.ggml_fill(ctx, C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_F16, i64(in.n)), 0)
	return in
}

// set fills the inputs for the group's lanes as they are now; what each row holds is what qsaInputs.set and setInputs
// give a lane that runs by itself.
func (in *bankInputs) set(c *Chunk, g *group) {
	const hidden = 0xfc00 // f16 -inf
	lanes, T := g.lanes, g.T
	n, kp, L := in.n, c.hp.kpool, len(lanes)
	rows, kvRows := make([]int64, T*L), make([]int32, n*L)
	for i, ln := range lanes {
		for t := range T {
			rows[i*T+t] = int64(ln.S.row + ln.pos + t)
		}
		for j, r := 0, kvRows[i*n:(i+1)*n]; j < n; j++ {
			if r[j] = -1; j < ln.S.kvCap {
				r[j] = int32(ln.S.row + j)
			}
		}
	}
	setInput(in.rows, rows)
	setInput(in.kvRows, kvRows)
	if in.mask != nil {
		mask := make([]uint16, n*T*L)
		for i, ln := range lanes {
			for t := range T {
				for j := ln.pos + t + 1; j < n; j++ {
					mask[(i*T+t)*n+j] = hidden
				}
			}
		}
		setInput(in.mask, mask)
	}
	if in.raw != nil {
		raw := make([]int64, T*L)
		for i, ln := range lanes {
			for t := range T {
				if raw[i*T+t] = int64(c.pool.raw.n); !c.sparse(ln.pos + t + 1) {
					raw[i*T+t] = int64(ln.S.raw + ln.pos + t)
				}
			}
		}
		setInput(in.raw, raw)
	}
	if in.blocks == 0 {
		return
	}
	ring := kp // the keys a seat holds: an open block, or with a window those of the last positions, by position
	if c.window > 0 {
		ring = c.ringRows()
	}
	nb, M := in.blocks, in.made
	slot, blockRows, blockPos := make([]int64, T*L), make([]int64, M*L), make([]int32, 4*M*L)
	blockSlots, scored, poolMask, tail := make([]int32, kp*M*L), make([]int32, nb*L), make([]uint16, nb*T*L), make([]int32, (kp-1)*T*L)
	for i, ln := range lanes {
		for m := range M { // the blocks its rows may complete
			block, at := ln.pos/kp+m, i*M+m
			blockRows[at] = int64(ln.S.row/kp + block)
			for sec := range 4 {
				blockPos[sec*M*L+at] = int32(block * kp)
			}
			for k := range kp {
				blockSlots[at*kp+k] = int32(i*ring + (block*kp+k)%ring)
			}
		}
		last := ln.S.kvCap/kp + 63 // the pool holds a row for each block of the session's run, and 64 more past the last run
		for j := range nb {
			scored[i*nb+j] = int32(ln.S.row/kp + min(j, last))
		}
		for t := range T {
			p, at := ln.pos+t, i*T+t
			slot[at] = int64(i*ring + p%ring)
			for j := (p + 1) / kp; j < nb; j++ {
				poolMask[at*nb+j] = hidden
			}
			for k := range kp - 1 {
				if tail[at*(kp-1)+k] = int32(n); k < (p+1)%kp {
					tail[at*(kp-1)+k] = int32(p - k)
				}
			}
		}
	}
	cells := make([]int32, kp*nb)
	for i := range cells {
		cells[i] = int32(i) // a block past a lane's last is hidden, so its cells are nobody's
	}
	setInput(in.slot, slot)
	setInput(in.blockPos, blockPos)
	setInput(in.blockRows, blockRows)
	if in.blockSlots != nil {
		setInput(in.blockSlots, blockSlots)
	}
	setInput(in.scored, scored)
	setInput(in.poolMask, poolMask)
	setInput(in.cells, cells)
	setInput(in.tail, tail)
}

// attentionTogether is attention for a group of several lanes: their rows' keys and values go to the pool in one write,
// and one flash attention attends for all, each lane's rows over its own list of the pool's rows.
// ponytail: it reads every row of a lane's context, where ggml-cuda's kernel for one session reads only the rows its
// token picked: some 2 ms a pass for 8 sessions of 16k positions on an RTX PRO 6000, by its bandwidth. The picks could
// be the list itself if sessions that long step together often.
func (b *builder) attentionTogether(i int, L *layer, g *group, q, k, v, idxK, idxQ tensor) tensor {
	ctx, hp, in, p := b.ctx, &b.c.hp, g.in, &b.c.pool
	hd, H, T, n := i64(hp.headDim), i64(hp.nHead), i64(g.T), i64(len(g.lanes))
	mask := in.mask
	if L.qsa {
		mask = b.maskTogether(i, L, g, idxK, idxQ)
	}
	b.setRows(p.k[i], b.rowsOf(k, g, 2), in.rows)
	b.setRows(p.v[i], b.rowsOf(v, g, 2), in.rows)
	ql := C.ggml_permute(ctx, C.ggml_reshape_4d(ctx, b.rowsOf(q, g, 2), hd, H, T, n), 0, 2, 1, 3) // [hd, T, H, lanes]
	keys, vals := C.ggml_permute(ctx, p.k[i], 0, 2, 1, 3), C.ggml_permute(ctx, p.v[i], 0, 2, 1, 3)
	o := C.ggml_flash_attn_ext_rows(ctx, ql, keys, vals, mask, in.kvRows, C.float(1/math.Sqrt(float64(hp.headDim))), 0, 0)
	C.ggml_prec_set_acc(o, C.GGML_PREC_F32)
	return C.ggml_reshape_2d(ctx, o, hd*H, T*n) // from [hd, H, T, lanes]
}

// maskTogether is sparseMask for a group of several lanes. Each lane's raw key goes to its position's row while the
// session attends densely. When one of them attends sparsely, every lane does what such a lane does on its own (a ring
// pass, see sparseMask): the key joins the open block, the block as it then is gets a pooled key, and the token picks
// among the blocks it sees. For a lane that attends densely that changes nothing it will read: its open block and its
// pooled keys are made anew by the pass that turns it sparse, and it sees so few blocks that it picks them all.
func (b *builder) maskTogether(i int, L *layer, g *group, keys, queries tensor) tensor {
	ctx, hp, in, p := b.ctx, &b.c.hp, g.in, &b.c.pool
	d, kp, T, n := i64(hp.idxDim), i64(hp.kpool), i64(g.T), i64(len(g.lanes))
	kl := b.rowsOf(keys, g, 1)
	b.setRows(p.idx[i], kl, in.raw)
	if in.blocks == 0 {
		return in.mask
	}
	open := b.c.bank.open[i] // [idxDim, keys of a seat, seats]
	held := C.ggml_set_rows(ctx, C.ggml_reshape_2d(ctx, open, d, open.ne[1]*open.ne[2]), C.ggml_reshape_2d(ctx, kl, d, T*n), in.slot)
	b.expand(held)
	var blocks tensor // [d, kpool, made*lanes]: each lane's blocks as they are with its keys
	if in.blockSlots == nil {
		blocks = C.ggml_view_3d(ctx, held, d, kp, n, held.nb[1], C.size_t(kp)*held.nb[1], 0)
	} else {
		blocks = C.ggml_reshape_3d(ctx, C.ggml_get_rows(ctx, held, in.blockSlots), d, kp, i64(in.made)*n)
	}
	b.setRows(p.pooled[i], b.pooledKeys(L, blocks, in.blockPos), in.blockRows)
	k := C.ggml_reshape_4d(ctx, C.ggml_get_rows(ctx, p.pooled[i], in.scored), d, 1, i64(in.blocks), n)
	score := C.ggml_lightning_indexer(ctx, C.ggml_reshape_4d(ctx, b.rowsOf(queries, g, 2), d, i64(hp.idxHeads), T, n), k, in.weights, in.poolMask)
	top := C.ggml_top_k(ctx, score, C.int(min(in.blocks, hp.idxTop)))
	return C.ggml_top_k_mask(ctx, in.keep, top, score, in.cells, in.tail)
}
