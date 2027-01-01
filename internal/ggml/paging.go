//go:build ggml

package ggml

// Paging of routed experts. A chunk whose weights may take less device memory than they need (Options.WeightsMem)
// keeps every layer whole except its routed experts: of those, each layer has slots on the device, and the others
// stay in the mapped model files, on the host. A pass stops after each layer's routing (the scheduler's eval callback,
// at the node named "routed.<layer>"), reads which experts its tokens picked, copies the ones the device lacks into the
// slots of the layer's least recently used experts, and goes on: the experts then read their slots through a table on
// the device. An expert's output depends on its weights and its input only, so logits equal those of a chunk with every
// expert on the device, bit for bit (TestPaged). A token then costs no call to another consumer for an expert, which is
// what lets one consumer host more layers than its device holds.
//
// Options.ExpertBias trades that equality for fewer loads: the router then leans to the experts that are on the device.
// Options.SlotProfile gives the layers that load more experts more of the slots (slots.go). The stops also feed the
// recorder (record.go) and the counts of the chunk's report (MoE), with or without paging. A chunk with paged experts
// can be steered while it runs (Steer): the bias, and offsets to single experts' scores.

/*
#include <stdint.h>
#include <ggml.h>
#include <ggml-backend.h>
*/
import "C"

import (
	"errors"
	"fmt"
	"os"
	"runtime/cgo"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unsafe"

	"splitmeshai/internal/wire"
)

// pager is a chunk's paging state.
type pager struct {
	slots     []int             // routed experts of each of the chunk's layers on the device; nil: all of them, no paging
	bias      float32           // what the routing adds to the score of the experts on the device (SetExpertBias)
	steer     [][]float32       // what it adds to each expert's score, per layer of the chunk (Steer); nil: nothing, whole or for a layer
	count     []uint64          // picks of each expert since Load, at [layer*experts+expert]; nil when the passes do not stop
	loaded    []int64           // experts loaded since Load, per layer of the chunk
	fixed     int64             // bytes of the chunk's weights that are not routed experts
	perSlot   int64             // bytes of one routed expert of every layer
	slotBytes []int64           // bytes of one routed expert, per layer of the chunk
	stacks    map[string][]byte // each stack of routed experts in the mapped files, by tensor name
	maps      [][]byte          // the model's files, mapped for as long as experts are read from them
	watch     bool              // passes stop after each layer's routing: to page experts in, or to record the picks
	maxRows   int               // Options.MaxRows, 0 without
	handle    cgo.Handle        // the chunk, for the stop's callback
	cur       *builder          // the pass being computed
	t0        time.Time         // when it started
	pageErr   error             // why a stop failed it
	picks     []int32           // scratch: a stop's picks
	scores    []float32         // scratch: a stop's router logits, and the weights of its picks (host pick)
	weights   []float32
	rec       *recorder // Options.Routes and Options.PageLog
	passLog   *os.File  // Options.PassLog
	pass      PageStats // of the pass being computed
	Stats     PageStats // since Load
}

// pagedLayer is one layer's routed experts on the device: slots of its stacks, each holding one expert.
type pagedLayer struct {
	remap   tensor   // i32 [1, experts] on the device: each expert's slot, stale for experts that are not there
	weights tensor   // f32 [1, experts per token, rows] on the device: the weights of a stop's picks, when the host routes
	slot    []int32  // the host's copy of remap
	expert  []int32  // each slot's expert; expert e is on the device when expert[slot[e]] == e
	used    []uint64 // each slot's last stop that picked it
	tick    uint64
	parts   []part
}

// part is one stack of a layer's experts (gate, up, down, or gate and up merged), or a stack's scales, one an expert.
type part struct {
	src  []byte // the whole stack in the mapped file
	size int    // bytes per expert
	dst  tensor // its slots on the device
}

func routedExperts(name string) bool { return strings.HasSuffix(name, "_exps.weight") }

// stackAxis is the dimension of the file's tensor t that counts a layer's routed experts, -1 when it holds no part for
// each of them: the third of their weights, and the last of a scale of theirs that is not one value for all (scale.go).
// Paging keeps such a tensor's slots on the device, and loads an expert's scales with its weights.
func (c *Chunk) stackAxis(name string, t tensor) int {
	if routedExperts(name) {
		return 2
	}
	if weight, _, ok := scaleOf(name); ok && routedExperts(weight) {
		if d := int(C.ggml_n_dims(t)) - 1; int(t.ne[d]) == c.hp.nExpert {
			return d
		}
	}
	return -1
}

func slotsName(il int) string { return fmt.Sprintf("blk.%d.expert_slots", il) }

func weightsName(il int) string { return fmt.Sprintf("blk.%d.expert_weights", il) }

// there reports whether expert e is on the device.
func (p *pagedLayer) there(e int) bool { return p.expert[p.slot[e]] == int32(e) }

// SetExpertBias makes the routing add bias to each router's score (the log probability) of the experts that are on
// the device, as the pass before left them, so that tokens pick fewer experts that must be loaded: an expert there is
// picked in place of one that is not when its probability is at least exp(-bias) of the other's. The picked experts
// keep the router's own probabilities as weights. A token's logits then depend on which experts were on the device,
// so on the passes before it, other sessions' too, and no longer equal those of a chunk with every expert there. 0,
// as after Load without Options.ExpertBias, leaves the picks to the router; a chunk with every expert on the device
// has nothing to lean to. With a bias the picks are made on the host (hostRouted).
func (c *Chunk) SetExpertBias(bias float32) {
	if !c.paged() {
		return
	}
	c.dropGraphs() // they route on the side the routing may leave
	c.bias = bias
}

// Steer sets how the chunk's routers are steered, all of it: the bias as SetExpertBias takes it, and offsets to the
// scores single experts get from their layer's router, which move both what a token picks and how it weighs the
// picked (pickRow). Like the bias, offsets make the picks on the host, so only a chunk with paged experts takes
// either; a steering of neither puts the routing back into the graph, and the chunk again gives the logits of one
// with every expert on the device. A steering it cannot take is an error and changes nothing.
func (c *Chunk) Steer(s wire.Steer) error {
	E := c.hp.nExpert
	if err := s.Check(wire.Range{Layer0: c.Layer0, Layer1: c.Layer1}, E); err != nil {
		return err
	}
	var steer [][]float32
	for _, o := range s.Offsets {
		if o.Delta == 0 {
			continue
		}
		if steer == nil {
			steer = make([][]float32, len(c.layers))
		}
		for i := range c.layers {
			if c.layers[i].phys != o.Layer {
				continue
			}
			if steer[i] == nil {
				steer[i] = make([]float32, E)
			}
			steer[i][o.Expert] = o.Delta // of two for one expert, the later
		}
	}
	switch {
	case c.paged():
	case s.Bias != 0 || steer != nil:
		return errors.New("every routed expert of these layers is on the device, so their routers pick there: only a consumer started " +
			"with -gpu-weights, which keeps some experts in host memory and can pick on the host, can be steered")
	default:
		return nil
	}
	c.dropGraphs()
	c.bias, c.steer = s.Bias, steer
	return nil
}

// MoE reports the chunk's routed experts: what the stops counted since Load, where the experts are, and the steering
// in force. Nothing in it aliases the chunk's state.
func (c *Chunk) MoE() wire.MoE {
	E := c.hp.nExpert
	m := wire.MoE{Experts: E, Used: c.hp.nExpertUsed, Paged: c.paged(), Counted: c.count != nil, Bias: c.bias,
		Passes: c.Stats.Passes, Picks: c.Stats.Picks, Loads: c.Stats.Loads, LoadBytes: c.Stats.LoadBytes, Load: c.Stats.Load, Stop: c.Stats.Stop,
		Slots: slices.Clone(c.slots), LayerLoads: slices.Clone(c.loaded), Usage: slices.Clone(c.count)}
	seen := map[int]bool{}
	for i, off := range c.steer {
		phys := c.layers[i].phys
		if seen[phys] {
			continue
		}
		seen[phys] = true
		for e, d := range off {
			if d != 0 {
				m.Offsets = append(m.Offsets, wire.Offset{Layer: phys, Expert: e, Delta: d})
			}
		}
	}
	if c.paged() {
		row := (E + 7) / 8
		n := c.Layer1 - c.Layer0
		m.Resident = make([]byte, row*n)
		filled := make([]bool, n)
		for i := range c.layers {
			pi := c.layers[i].phys - c.Layer0
			if filled[pi] || c.layers[i].page == nil {
				continue
			}
			filled[pi] = true
			for _, e := range c.layers[i].page.expert {
				m.Resident[pi*row+int(e)/8] |= 1 << (e % 8)
			}
		}
	}
	return m
}

// planSlots sets how many of each layer's routed experts go on the device when the named tensors may take mem bytes
// of it: none set (no paging) when all of them fit, or mem is 0. Every layer gets the same number, unless profile
// names a slot profile: then the layers that load more get more (allocSlots).
func (c *Chunk) planSlots(shards []shard, names []string, mem int64, profile string) error {
	hp := &c.hp
	c.slotBytes = make([]int64, c.Layer1-c.Layer0)
	for _, name := range names {
		_, t := metaTensor(shards, name)
		d := c.stackAxis(name, t)
		if d < 0 {
			c.fixed += int64(C.ggml_nbytes(t))
			continue
		}
		if mem > 0 && routedExperts(name) && (int(t.ne[2]) != hp.nExpert || t.ne[3] != 1) {
			return fmt.Errorf("tensor %s is not a stack of %d experts", name, hp.nExpert)
		}
		var il int
		if _, err := fmt.Sscanf(name, "blk.%d.", &il); err != nil || il < c.Layer0 || il >= c.Layer1 {
			return fmt.Errorf("tensor %s is of no layer in [%d,%d)", name, c.Layer0, c.Layer1)
		}
		c.slotBytes[il-c.Layer0] += int64(t.nb[d])
		c.perSlot += int64(t.nb[d])
	}
	if mem <= 0 || c.perSlot == 0 || c.fixed+c.perSlot*int64(hp.nExpert) <= mem {
		return nil
	}
	equal := int(max(mem-c.fixed, 0) / c.perSlot)
	if equal < hp.nExpertUsed {
		return fmt.Errorf("%.2f GB of device memory for the weights leaves room for %d of each layer's %d routed experts, and a token picks %d "+
			"(the rest of these layers takes %.2f GB, one expert of every layer %.1f MB)", float64(mem)/1e9, equal, hp.nExpert, hp.nExpertUsed,
			float64(c.fixed)/1e9, float64(c.perSlot)/1e6)
	}
	if profile == "" {
		c.slots = slices.Repeat([]int{equal}, len(c.slotBytes))
		return nil
	}
	p, err := readSlotProfile(profile, hp.nLayer, hp.nExpert)
	if err != nil {
		return err
	}
	// ponytail: no layer gets under 3/4 of the equal share, since a pass holds (the fewest slots of any layer) /
	// (experts per token) tokens. On Flash-Next's recorded picks that floor gives up 2 to 3 points of the 11 to 26%
	// of loads the split saves, and keeps passes at 3/4 of their length instead of 2/5. A flag if a model wants another trade.
	c.slots, err = allocSlots(p, p.loads[c.Layer0:c.Layer1], c.slotBytes, mem-c.fixed, max(hp.nExpertUsed, 3*equal/4), hp.nExpert)
	return err
}

// paged reports whether some routed experts stay on the host.
func (c *Chunk) paged() bool { return c.slots != nil }

// MaxRows is the most tokens one pass carries when experts are paged (0: no limit): every pick of a layer must be on
// the device at once, and each token may pick experts of its own. Forward runs a longer step in parts.
func (c *Chunk) MaxRows() int {
	if !c.paged() {
		return c.maxRows
	}
	if m := c.Slots() / c.hp.nExpertUsed; c.maxRows == 0 || m < c.maxRows {
		return m
	}
	return c.maxRows
}

// Slots is how many routed experts the layer with the fewest has on the device, 0 when all are.
func (c *Chunk) Slots() int {
	if !c.paged() {
		return 0
	}
	return slices.Min(c.slots)
}

// startPager sets up paging after the weights are bound (experts 0..slots-1 of each layer are on the device), and the
// recorder.
func (c *Chunk) startPager(o Options) (err error) {
	E := c.hp.nExpert
	pages := map[int]*pagedLayer{}
	for i := range c.layers {
		if !c.paged() {
			break
		}
		L := &c.layers[i]
		if p := pages[L.phys]; p != nil { // later visits of a looped layer share its slots
			L.page = p
			continue
		}
		get := func(name string) tensor { return C.ggml_get_tensor(c.ctx, cstr(name)) }
		pi := L.phys - c.Layer0
		p := &pagedLayer{remap: get(slotsName(L.phys)), weights: get(weightsName(L.phys)),
			slot: make([]int32, E), expert: make([]int32, c.slots[pi]), used: make([]uint64, c.slots[pi])}
		for _, w := range []tensor{L.gateExps, L.upExps, L.gateUpExps, L.downExps} {
			for _, t := range []tensor{w, c.scale[w].a, c.scale[w].b} { // the stack, and its scales that are one an expert
				if t == nil {
					continue
				}
				if src, ok := c.stacks[C.GoString(C.ggml_get_name(t))]; ok {
					p.parts = append(p.parts, part{src: src, size: len(src) / E, dst: t})
				}
			}
		}
		for s := range p.expert { // the others' slot stays 0, which holds expert 0
			p.expert[s], p.slot[s] = int32(s), int32(s)
		}
		C.ggml_backend_tensor_set(p.remap, unsafe.Pointer(&p.slot[0]), 0, C.size_t(4*E))
		pages[L.phys] = p
		L.page = p
	}
	c.maxRows = o.MaxRows
	if c.passLog, err = openPassLog(o.PassLog); err != nil {
		return err
	}
	if c.rec, err = newRecorder(o.Routes, o.PageLog, E, c.hp.nExpertUsed, c.hp.nLayer, c.Layer0, c.Layer1); err != nil {
		return err
	}
	if c.watch = c.paged() || c.rec != nil || o.Watch && E > 0; c.watch {
		c.handle = cgo.NewHandle(c)
		c.count, c.loaded = make([]uint64, (c.Layer1-c.Layer0)*E), make([]int64, c.Layer1-c.Layer0)
	}
	return nil
}

func (c *Chunk) stopPager() {
	for _, m := range c.maps {
		if m != nil {
			syscall.Munmap(m)
		}
	}
	if c.handle != 0 {
		c.handle.Delete()
	}
	if c.rec != nil {
		c.rec.close()
	}
	if c.passLog != nil {
		c.passLog.Close()
	}
}

func (c *Chunk) passStart(b *builder) {
	c.cur, c.pass, c.pageErr, c.t0 = b, PageStats{Passes: 1}, nil, time.Now()
}

// passEnd adds the pass to the chunk's counts and hands it to the recorder.
func (c *Chunk) passEnd(b *builder) {
	if !c.watch {
		return
	}
	c.Stats.add(c.pass)
	if c.rec != nil {
		mean := 0
		for _, s := range c.slots {
			mean += s
		}
		if c.paged() {
			mean /= len(c.slots)
		}
		ln := b.lanes[0]
		c.rec.pass(c.t0, ln.S.id, ln.pos, b.T, c.Layer0, c.Layer1, mean, c.pass)
	}
}

//export goRouted
func goRouted(t *C.struct_ggml_tensor, chunk C.uintptr_t) C.bool {
	return C.bool(cgo.Handle(chunk).Value().(*Chunk).routed(t))
}

// routed is a pass's stop after a layer's routing: t holds the picks, [experts per token, rows]. It returns false to
// end the pass, with pageErr set.
func (c *Chunk) routed(t tensor) bool {
	start := time.Now()
	i, err := strconv.Atoi(strings.TrimPrefix(C.GoString(&t.name[0]), "routed."))
	if err != nil || i < 0 || i >= len(c.layers) {
		c.pageErr = fmt.Errorf("a stop at node %q", C.GoString(&t.name[0]))
		return false
	}
	K, rows := int(t.ne[0]), int(t.ne[1])
	n := K * rows
	c.picks = slices.Grow(c.picks[:0], n)[:n]
	p := c.layers[i].page
	host := p != nil && c.hostRouted()
	if host {
		c.pickOnHost(i, p, K, rows)
	} else {
		C.ggml_backend_tensor_get(t, unsafe.Pointer(&c.picks[0]), 0, C.size_t(4*n))
	}
	if c.rec != nil {
		for r := 0; r < rows; r++ {
			ln, at := c.cur.rowOf(r, rows)
			c.rec.row(ln.S.id, ln.pos+at, c.layers[i].phys, ln.T == 1, c.picks[r*K:(r+1)*K])
		}
	}
	pi := c.layers[i].phys - c.Layer0
	if p != nil {
		before := c.pass.Loads
		if c.pageErr = p.admit(c.picks, &c.pass); c.pageErr != nil {
			return false
		}
		c.loaded[pi] += c.pass.Loads - before
	}
	if E := c.hp.nExpert; c.count != nil { // the picks, while they still name experts
		for _, e := range c.picks {
			if uint(e) < uint(E) { // admit checked the ids of a paged layer only, and a panic here would end the process
				c.count[pi*E+int(e)]++
			}
		}
	}
	if host { // the experts read the picks' slots and weights from here on
		for j, e := range c.picks {
			c.picks[j] = p.slot[e]
		}
		C.ggml_backend_tensor_set(t, unsafe.Pointer(&c.picks[0]), 0, C.size_t(4*n))
		C.ggml_backend_tensor_set(p.weights, unsafe.Pointer(&c.weights[0]), 0, C.size_t(4*n))
	}
	c.pass.Picks += int64(n)
	c.pass.Stop += time.Since(start)
	return true
}

// hostRouted reports whether the stops pick on the host, which they do with a bias or with offsets (Steer). The graph
// of a paged layer then has no softmax, top-k or weights of its own (experts): nothing of the routing depends on the
// order of the graph's nodes or on what a backend fuses, and the picks are steered from here. Without either the
// graph routes, as that of a chunk with every expert on the device does.
func (c *Chunk) hostRouted() bool { return c.paged() && (c.bias != 0 || c.steer != nil) }

// pickOnHost reads the router's logits of layer i's rows and fills picks with each row's experts and weights with
// theirs (pickRow). The experts on the device are those the stop before left there, the same for every row.
func (c *Chunk) pickOnHost(i int, p *pagedLayer, K, rows int) {
	E := len(p.slot)
	c.scores = slices.Grow(c.scores[:0], E*rows)[:E*rows]
	c.weights = slices.Grow(c.weights[:0], K*rows)[:K*rows]
	C.ggml_backend_tensor_get(c.cur.logits[i], unsafe.Pointer(&c.scores[0]), 0, C.size_t(4*E*rows))
	var off []float32
	if c.steer != nil {
		off = c.steer[i]
	}
	var expBias []float32
	if c.hp.inkling && c.layers[i].expBias != nil {
		expBias = getOutput[float32](c.layers[i].expBias)
	}
	for r := 0; r < rows; r++ {
		if c.hp.inkling {
			pickRowSigmoid(c.scores[r*E:(r+1)*E], p.there, c.bias, off, c.hp.expScale, c.picks[r*K:(r+1)*K], c.weights[r*K:(r+1)*K], expBias)
		} else {
			pickRow(c.scores[r*E:(r+1)*E], p.there, c.bias, off, c.hp.expScale, c.picks[r*K:(r+1)*K], c.weights[r*K:(r+1)*K])
		}
	}
}

// rowOf finds the lane and the place in it of row r of a stop with that many rows. The last layer of a pass that
// returns logits routes the wanted rows only, the pass's last ones (builder.crop).
func (b *builder) rowOf(r, rows int) (*lane, int) {
	r += b.T - rows
	for _, l := range b.lanes {
		if r >= l.t0 && r < l.t0+l.g.T {
			return l, r - l.t0
		}
	}
	return b.lanes[0], r
}

// admit brings the picked experts onto the device: each one missing takes the slot of the least recently picked
// expert that this stop did not pick, and the device's slot table follows. The host-picked graph reads the slots
// themselves and not that table, but the table must hold all the same: the routing may go back to the graph
// (SetExpertBias, Steer), whose next stop only writes it again if it loads something.
// ponytail: victims by a scan of the slots per miss, and misses deduplicated by a scan; a heap if a profile shows it.
func (p *pagedLayer) admit(picks []int32, st *PageStats) error {
	p.tick++
	var miss []int32
	for _, e := range picks {
		if e < 0 || int(e) >= len(p.slot) {
			return fmt.Errorf("the router picked expert %d of %d", e, len(p.slot))
		}
		if s := p.slot[e]; p.expert[s] == e {
			p.used[s] = p.tick
		} else if !slices.Contains(miss, e) {
			miss = append(miss, e)
		}
	}
	if len(miss) == 0 {
		return nil
	}
	start := time.Now()
	for _, e := range miss {
		v := -1
		for s, u := range p.used {
			if u < p.tick && (v < 0 || u < p.used[v]) {
				v = s
			}
		}
		if v < 0 {
			return fmt.Errorf("a pass picked more experts of a layer than the %d on the device", len(p.expert))
		}
		for _, pt := range p.parts {
			C.ggml_backend_tensor_set(pt.dst, unsafe.Pointer(&pt.src[int(e)*pt.size]), C.size_t(v*pt.size), C.size_t(pt.size))
			st.LoadBytes += int64(pt.size)
		}
		p.expert[v], p.slot[e], p.used[v] = e, int32(v), p.tick
	}
	C.ggml_backend_tensor_set(p.remap, unsafe.Pointer(&p.slot[0]), 0, C.size_t(4*len(p.slot)))
	st.Loads += int64(len(miss))
	st.Load += time.Since(start)
	return nil
}
