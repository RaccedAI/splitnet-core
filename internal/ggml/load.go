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
	"os"
	"slices"
	"sort"
	"strings"
	"syscall"
	"unsafe"

	"splitmeshai/internal/gguf"
)

// shard is one file of a GGUF model; a large one comes as <name>-0000k-of-0000n.gguf files, the first with the metadata.
type shard struct {
	path string
	g    *C.struct_gguf_context
	meta *C.struct_ggml_context // its tensors' types and shapes, no data
}

// openShards opens the GGUF file at path and, when it is one file of a split model, the others.
func openShards(path string) ([]shard, error) {
	open := func(p string) (shard, error) {
		cp := C.CString(p)
		defer C.free(unsafe.Pointer(cp))
		s := shard{path: p}
		if s.g = C.open_gguf(cp, &s.meta); s.g == nil {
			return s, fmt.Errorf("ggml: %s is not a readable GGUF file", p)
		}
		return s, nil
	}
	first, err := open(path)
	if err != nil {
		return nil, err
	}
	shards := []shard{first}
	u16 := func(key string) int {
		id := C.gguf_find_key(first.g, cstr(key))
		if id < 0 || C.gguf_get_kv_type(first.g, id) != C.GGUF_TYPE_UINT16 {
			return -1
		}
		return int(C.gguf_get_val_u16(first.g, id))
	}
	n, no := u16("split.count"), u16("split.no")
	if n <= 1 {
		return shards, nil
	}
	prefix, ok := strings.CutSuffix(path, fmt.Sprintf("-%05d-of-%05d.gguf", no+1, n))
	if no < 0 || no >= n || !ok {
		closeShards(shards)
		return nil, fmt.Errorf("ggml: %s is file %d of %d of a split model, but not named like one", path, no+1, n)
	}
	shards = make([]shard, n)
	shards[no] = first
	for i := range shards {
		if i != no {
			if shards[i], err = open(fmt.Sprintf("%s-%05d-of-%05d.gguf", prefix, i+1, n)); err != nil {
				closeShards(shards)
				return nil, err
			}
		}
	}
	return shards, nil
}

func closeShards(shards []shard) {
	for _, s := range shards {
		if s.g != nil {
			C.gguf_free(s.g)
			C.ggml_free(s.meta)
		}
	}
}

// metaTensor finds a tensor's description in whichever shard holds it.
func metaTensor(shards []shard, name string) (int, tensor) {
	for i, s := range shards {
		if t := C.ggml_get_tensor(s.meta, cstr(name)); t != nil {
			return i, t
		}
	}
	return -1, nil
}

// Load reads a layer range of the GGUF model at path (a file, any file of a split model, or a chunk file that split or
// pull wrote) onto the device, as o says.
func Load(path string, o Options) (*Chunk, error) {
	layer0, layer1, maxPos := o.Layer0, o.Layer1, o.MaxPos
	if err := initBackend(); err != nil {
		return nil, err
	}
	shards, err := openShards(path)
	if err != nil {
		return nil, err
	}
	defer closeShards(shards)
	hp, err := readHparams(shards[0].g)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	layout, err := gguf.Open(path) // the layer range a chunk file holds, the vocabulary size, which tensors to take
	if err != nil {
		return nil, err
	}
	defer layout.Close()
	if layer0 < 0 || layer1 < 0 {
		layer0, layer1 = layout.Layer0, layout.Layer1
	}
	if err := layout.CheckRange(layer0, layer1); err != nil {
		return nil, err
	}
	hp.vocab = layout.Vocab
	if hp.nCtxOrig > 0 {
		maxPos = min(maxPos, hp.nCtxOrig)
	}
	c := &Chunk{Layer0: layer0, Layer1: layer1, hp: hp, maxPos: maxPos, kvType: C.GGML_TYPE_F16, window: o.Window, kvLimit: o.KVBytes, taps: slices.Clone(o.Taps)}
	if hp.kpool > 0 && 256%hp.kpool != 0 { // a session's run starts at a multiple of 256 rows, its pooled keys at a whole block
		return nil, fmt.Errorf("%s: sparse attention with blocks of %d positions: the caches take blocks that divide 256", path, hp.kpool)
	}
	if o.Window != 0 && (o.Window < 2 || o.Window > MaxWindow) || o.MTP != "" && o.Window == 0 {
		return nil, fmt.Errorf("%s: a window of %d rows: it holds 2 to %d, and an MTP head needs one", path, o.Window, MaxWindow)
	}
	switch {
	case o.KV == "q8_0" && hp.headDim%32 == 0 && !hp.inkling: // a head's keys are whole blocks of the type; inkling2 q8 is later work
		c.kvType = C.GGML_TYPE_Q8_0
	case o.KV != "":
		return nil, fmt.Errorf("%s: no KV cache of type %q for heads of %d values (q8_0 takes a multiple of 32)", path, o.KV, hp.headDim)
	}
	c.stacks = map[string][]byte{}

	tied := layout.Tied
	var names []string
	for _, s := range shards {
		for i := C.int64_t(0); i < C.gguf_get_n_tensors(s.g); i++ {
			name := C.GoString(C.gguf_get_tensor_name(s.g, i))
			// the PLE table stays on the host: see mapTable
			keep := gguf.Keep(name, layer0, layer1, hp.nLayer, tied, hp.ple)
			if hp.inkling && layer1 == hp.nLayer && o.MTP != "" && (name == "token_embd.weight" || name == "token_embd_norm.weight") {
				keep = true // DSpark borrows the target embedding on the head
			}
			if name != "per_layer_token_embd.weight" && keep {
				names = append(names, name)
			}
		}
	}
	sort.Strings(names)
	if err := c.planSlots(shards, names, o.WeightsMem, o.SlotProfile); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	c.ctx = C.new_ctx(C.size_t(len(names)+2*(layer1-layer0)), 0)
	for _, name := range names {
		_, t := metaTensor(shards, name)
		if d := c.stackAxis(name, t); c.paged() && d >= 0 { // the same stack, of its layer's slots
			var il int
			fmt.Sscanf(name, "blk.%d.", &il) // planSlots checked it
			ne := t.ne
			ne[d] = i64(c.slots[il-layer0])
			C.ggml_set_name(C.ggml_new_tensor(c.ctx, t._type, 4, &ne[0]), cstr(name))
		} else {
			C.ggml_set_name(C.ggml_dup_tensor(c.ctx, t), cstr(name))
		}
	}
	for il := layer0; il < layer1 && c.paged(); il++ {
		C.ggml_set_name(C.ggml_new_tensor_2d(c.ctx, C.GGML_TYPE_I32, 1, i64(hp.nExpert)), cstr(slotsName(il)))
		// the weights of a pass's picks, for when the host routes (SetExpertBias)
		C.ggml_set_name(C.ggml_new_tensor_3d(c.ctx, C.GGML_TYPE_F32, 1, i64(hp.nExpertUsed), i64(c.Slots()/hp.nExpertUsed)), cstr(weightsName(il)))
	}
	if c.buf = C.ggml_backend_alloc_ctx_tensors(c.ctx, backend); c.buf == nil {
		C.ggml_free(c.ctx)
		return nil, errors.New("ggml: out of device memory for the weights")
	}
	if err := c.upload(shards, names); err != nil {
		c.Close()
		return nil, err
	}
	if err := c.bind(tied); err != nil {
		c.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if err := c.startPager(o); err != nil {
		c.Close()
		return nil, err
	}
	if hp.ple >= layer0 && hp.ple < layer1 {
		if c.ple, err = mapTable(shards, &hp); err != nil {
			c.Close()
			return nil, fmt.Errorf("%s: %w", path, err)
		}
	}
	if o.MTP != "" {
		if err := c.loadDraft(o.MTP); err != nil {
			c.Close()
			return nil, fmt.Errorf("the draft head %s: %w", o.MTP, err)
		}
	}
	if c.rowed = c.rowedDevice() && !hp.inkling; !c.rowed {
		log.Printf("ggml: %s attends for one session at a time, so sessions that share a pass run one by one through the layers' states", Device())
	}
	st, err := c.newState(0)
	if err != nil {
		c.Close()
		return nil, err
	}
	if st.buf != nil {
		c.stateBytes = int64(C.ggml_backend_buffer_get_size(st.buf))
	}
	st.free()
	log.Printf("ggml: %.2f GB of weights for layers [%d,%d)", float64(C.ggml_backend_buffer_get_size(c.buf))/1e9, layer0, layer1)
	if o.KV != "" {
		log.Printf("ggml: KV caches of type %s, %d bytes a position", o.KV, 2*c.nAttn*c.kvRow())
	}
	if c.nQSA > 0 { // what a long session's memory comes to: its raw indexer keys stop at the positions it passes while dense
		log.Printf("ggml: a session's caches take %d bytes a position, %d at %d positions", c.KVBytesPerPos(), c.kvBytes(maxPos)/int64(maxPos), maxPos)
	}
	if c.paged() {
		log.Printf("ggml: %d to %d of each layer's %d routed experts are on the device, the others are loaded from the mapped files when picked; passes of at most %d tokens",
			c.Slots(), slices.Max(c.slots), hp.nExpert, c.MaxRows())
	}
	if o.ExpertBias != 0 {
		c.SetExpertBias(o.ExpertBias)
	}
	return c, nil
}

// upload copies the named tensors' data from the files into their device buffers: of a paged stack of experts the
// first slots ones, and the files then stay mapped, for the others.
func (c *Chunk) upload(shards []shard, names []string) error {
	maps := make([][]byte, len(shards))
	defer func() {
		if c.paged() {
			c.maps = maps
			return
		}
		for _, m := range maps {
			if m != nil {
				syscall.Munmap(m)
			}
		}
	}()
	return copyTensors(c.ctx, shards, names, maps, func(name string, data []byte) {
		if _, t := metaTensor(shards, name); c.paged() && c.stackAxis(name, t) >= 0 {
			c.stacks[name] = data
		}
	})
}

// copyTensors copies the named tensors' data from the files into their tensors of ctx, as much of each as its tensor
// there holds. It maps the files it reads into maps, a place for each shard, and each, if any, hears of every tensor's
// bytes in its file.
func copyTensors(ctx *C.struct_ggml_context, shards []shard, names []string, maps [][]byte, each func(name string, data []byte)) error {
	mmap := func(i int) ([]byte, error) {
		if maps[i] != nil {
			return maps[i], nil
		}
		f, err := os.Open(shards[i].path)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		st, err := f.Stat()
		if err != nil {
			return nil, err
		}
		if maps[i], err = syscall.Mmap(int(f.Fd()), 0, int(st.Size()), syscall.PROT_READ, syscall.MAP_PRIVATE); err != nil {
			return nil, fmt.Errorf("mmap %s: %w", shards[i].path, err)
		}
		return maps[i], nil
	}
	for _, name := range names {
		i, src := metaTensor(shards, name)
		mm, err := mmap(i)
		if err != nil {
			return err
		}
		g := shards[i].g
		data := int(C.gguf_get_data_offset(g))
		t := C.ggml_get_tensor(ctx, cstr(name))
		off := data + int(C.gguf_get_tensor_offset(g, C.gguf_find_tensor(g, cstr(name))))
		n := int(C.ggml_nbytes(src)) // in the file; the device's stack is shorter when paged
		if off < data || off+n > len(mm) {
			return fmt.Errorf("%s: tensor %s lies outside the file", shards[i].path, name)
		}
		if each != nil {
			each(name, mm[off:off+n])
		}
		C.ggml_backend_tensor_set(t, unsafe.Pointer(&mm[off]), 0, C.ggml_nbytes(t))
	}
	return nil
}
