// Package gguf reads the layout of a GGUF model (one file, or the files of a split one) and builds the GGUF file of one
// of its layer ranges, which split writes and a consumer serves to pull clients. It is pure Go and never decodes a
// tensor: a chunk's tensor bytes are the source's, read from the mapped files. A model that is not on this machine is
// read through a Source, headers only (OpenSource), and its chunk comes as the byte runs to fetch (Spans).
package gguf

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
)

// Metadata keys a chunk file carries besides its source's (whose split.* keys it drops).
const (
	KeyLayer0 = "splitnet.layer0" // first layer of the chunk
	KeyLayer1 = "splitnet.layer1" // one past its last
	KeyModel  = "splitnet.model"  // the model id its consumers report
	KeyVocab  = "splitnet.vocab"  // rows of the token embedding, which only the first chunk holds
	KeySource = "splitnet.source" // what a chunk that was cut while it was fetched was cut from (Spans)
)

// File is a GGUF model, mapped read-only until Close.
type File struct {
	Path           string // the model's first file
	Arch           string // general.architecture
	NLayers        int    // decoder layers: block_count less the MTP layers (nextn_predict_layers)
	Embd           int    // embedding_length
	Hidden         int    // floats per token between chunks: embedding_length, times hyper_connection.count if any
	Vocab          int    // rows of token_embd.weight, else a chunk file's splitnet.vocab
	Layer0, Layer1 int    // the layers whose tensors the files hold: a chunk file's range, else all
	Model          string // a chunk file's model id, else ""
	PLE            int    // the layer with the PLE n-gram embedding (it reads token ids), -1 if none
	Tied           bool   // there is no output.weight: the head reads token_embd.weight
	Context        int    // context_length, 0 if the file does not say
	Experts        int    // routed experts of each layer (expert_count), 0 for a dense model
	ExpertsUsed    int    // how many of them a token runs (expert_used_count)
	MTP            int    // MTP blocks after the decoder layers (nextn_predict_layers), which a chunk never takes
	LoopStart      int    // inkling2_loop: first layer of the core, 0 if none
	LoopEnd        int    // inkling2_loop: one past the last core layer, 0 if none

	version uint32
	align   int
	kvs     []kv
	tensors []tensorInfo
	files   []string // the model's files, in the order of their tensors
	maps    [][]byte // the mapped ones; none for a model read through a Source
}

type kv struct {
	key string
	typ uint32
	raw []byte // the whole entry as stored: key, type, value
	val []byte // the value as stored
}

type tensorInfo struct {
	name string
	meta []byte // dimension count, dimensions and type, as stored
	dims []uint64
	file int    // which of the model's files holds it
	off  int64  // where its bytes start in that file
	size int64  // how many they are: up to the next tensor's offset or the file's end
	data []byte // those bytes in the mapped file; nil for a model read through a Source
}

// GGUF value types (gguf.h).
const (
	typeUint16 = 2
	typeUint32 = 4
	typeInt32  = 5
	typeBool   = 7
	typeString = 8
	typeArray  = 9
)

// scalarSize is the size of each scalar value type, by type id.
var scalarSize = map[uint32]int{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

var le = binary.LittleEndian

// Find returns the model file at path: path itself unless it is a directory, else the one .gguf file in it (mmproj
// and mtp files aside) or the first file of the one split model in it. It returns "" and no error for a directory
// without .gguf files.
func Find(path string) (string, error) {
	st, err := os.Stat(path)
	if err != nil || !st.IsDir() {
		return path, err
	}
	matches, err := filepath.Glob(filepath.Join(path, "*.gguf"))
	if err != nil {
		return "", err
	}
	var files, firsts []string
	for _, m := range matches {
		if base := filepath.Base(m); !strings.HasPrefix(base, "mmproj") && !strings.HasPrefix(base, "mtp-") && !strings.HasPrefix(base, "dspark-") {
			files = append(files, m)
			if strings.Contains(filepath.Base(m), "-00001-of-") {
				firsts = append(firsts, m)
			}
		}
	}
	switch {
	case len(files) == 0:
		return "", nil
	case len(files) == 1:
		return files[0], nil
	case len(firsts) == 1: // a split model: Open finds the other files
		return firsts[0], nil
	}
	return "", fmt.Errorf("%s holds %d model .gguf files: name one", path, len(files))
}

// FindMTP returns the model's MTP head beside the model file at path (a file, or a directory): the one mtp-*.gguf
// file in its directory, as a model's repo names the head it publishes apart. It returns "" and no error when there
// is none.
func FindMTP(path string) (string, error) {
	if st, err := os.Stat(path); err != nil {
		return "", err
	} else if !st.IsDir() {
		path = filepath.Dir(path)
	}
	heads, err := filepath.Glob(filepath.Join(path, "mtp-*.gguf"))
	if err != nil || len(heads) == 0 {
		return "", err
	}
	if len(heads) > 1 {
		return "", fmt.Errorf("%s holds %d MTP heads (mtp-*.gguf): name one", path, len(heads))
	}
	return heads[0], nil
}

// FindDSpark returns the model's DSpark drafter beside the model file at path: the one dspark-*.gguf file in its
// directory. It returns "" and no error when there is none.
func FindDSpark(path string) (string, error) {
	if st, err := os.Stat(path); err != nil {
		return "", err
	} else if !st.IsDir() {
		path = filepath.Dir(path)
	}
	heads, err := filepath.Glob(filepath.Join(path, "dspark-*.gguf"))
	if err != nil || len(heads) == 0 {
		return "", err
	}
	if len(heads) > 1 {
		return "", fmt.Errorf("%s holds %d DSpark drafters (dspark-*.gguf): name one", path, len(heads))
	}
	return heads[0], nil
}

// Open maps the GGUF model at path (a file, any file of a split model, or a directory Find resolves) and reads its
// layout.
func Open(path string) (*File, error) {
	p, err := Find(path)
	if err != nil {
		return nil, err
	}
	if p == "" {
		return nil, fmt.Errorf("%s holds no .gguf file", path)
	}
	f := &File{PLE: -1}
	if err := f.open(p, f.mapFile); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}

// open reads the layout of the model that p is a file of. read gives one file's header: p's, then those of the other
// files when p belongs to a split model.
func (f *File) open(p string, read func(name string) (*header, error)) error {
	f.Path = p
	first, err := read(p)
	if err != nil {
		return err
	}
	n, no := first.u16("split.count"), first.u16("split.no")
	shards, names := []*header{first}, []string{p}
	if n > 1 {
		prefix, ok := strings.CutSuffix(p, fmt.Sprintf("-%05d-of-%05d.gguf", no+1, n))
		if no < 0 || no >= n || !ok {
			return fmt.Errorf("%s is file %d of %d of a split model, but not named like one", p, no+1, n)
		}
		shards, names = make([]*header, n), make([]string, n)
		for i := range shards {
			names[i] = fmt.Sprintf("%s-%05d-of-%05d.gguf", prefix, i+1, n)
			if shards[i] = first; i != no {
				if shards[i], err = read(names[i]); err != nil {
					return err
				}
			}
		}
		f.Path = names[0]
	}
	h := shards[0] // the file with the metadata
	f.version, f.kvs, f.align, f.files = h.version, h.kvs, h.align, names
	for i, s := range shards {
		for _, t := range s.tensors {
			t.file = i
			f.tensors = append(f.tensors, t)
		}
	}
	return f.readModel(h)
}

// readModel fills the model's fields from the metadata and the tensors.
func (f *File) readModel(h *header) error {
	f.Arch = h.str("general.architecture")
	blocks, nextn := h.u32(f.Arch+".block_count"), max(h.u32(f.Arch+".nextn_predict_layers"), 0)
	if f.Arch == "" || blocks <= nextn {
		return fmt.Errorf("%s: no general.architecture or %s.block_count", f.Path, f.Arch)
	}
	f.NLayers, f.MTP = blocks-nextn, nextn
	embd := h.u32(f.Arch + ".embedding_length")
	f.Embd = embd
	f.Hidden = embd * max(1, h.u32(f.Arch+".hyper_connection.count")) // as ggml.Chunk.Hidden computes it
	if f.Arch == "inkling2" || f.Arch == "inkling2_loop" {
		visits := f.NLayers
		if f.Arch == "inkling2_loop" {
			start, end, count := h.u32(f.Arch+".loop.start"), h.u32(f.Arch+".loop.end"), h.u32(f.Arch+".loop.count")
			varying, _ := h.flag(f.Arch + ".loop.varying")
			if varying || start <= 0 || start >= end || end > f.NLayers || count < 2 {
				return fmt.Errorf("%s: unsupported inkling2_loop core [%d,%d) with %d passes, varying %v", f.Path, start, end, count, varying)
			}
			f.LoopStart, f.LoopEnd = start, end
			visits += (count - 1) * (end - start)
		}
		if bs := h.u32(f.Arch + ".attn_res.block_size"); bs > 0 {
			f.Hidden = embd * (1 + visits/bs)
		}
	}
	f.Context = max(h.u32(f.Arch+".context_length"), 0) // u32 is -1 for a key the file lacks
	f.Experts, f.ExpertsUsed = max(h.u32(f.Arch+".expert_count"), 0), max(h.u32(f.Arch+".expert_used_count"), 0)
	if layers := h.ints(f.Arch + ".ple.layers"); len(layers) > 0 {
		f.PLE = layers[0]
	}
	f.Layer0, f.Layer1, f.Model = 0, f.NLayers, h.str(KeyModel)
	if l0, l1 := h.u32(KeyLayer0), h.u32(KeyLayer1); l0 >= 0 && l1 >= 0 {
		f.Layer0, f.Layer1 = l0, l1
	}
	if f.Layer0 < 0 || f.Layer0 >= f.Layer1 || f.Layer1 > f.NLayers {
		return fmt.Errorf("%s: chunk range [%d,%d) of %d layers", f.Path, f.Layer0, f.Layer1, f.NLayers)
	}
	f.Tied, f.Vocab = true, h.u32(KeyVocab)
	for _, t := range f.tensors {
		switch {
		case t.name == "output.weight":
			f.Tied = false
		case t.name == "token_embd.weight" && len(t.dims) == 2:
			f.Vocab = int(t.dims[1])
		}
	}
	if f.Arch == "inkling2" || f.Arch == "inkling2_loop" {
		unpadded := h.u32(f.Arch + ".vocab_size_unpadded")
		if unpadded <= 0 {
			return fmt.Errorf("%s: no %s.vocab_size_unpadded", f.Path, f.Arch)
		}
		if f.Vocab > 0 && unpadded > f.Vocab {
			return fmt.Errorf("%s: %s.vocab_size_unpadded %d exceeds the %d vocabulary rows", f.Path, f.Arch, unpadded, f.Vocab)
		}
		f.Vocab = unpadded
	}
	if f.Vocab <= 0 {
		return fmt.Errorf("%s: no token_embd.weight to read the vocabulary size from", f.Path)
	}
	return nil
}

// Close unmaps the files; images that Chunk returned must not be read afterwards.
func (f *File) Close() {
	for _, m := range f.maps {
		syscall.Munmap(m)
	}
	f.maps = nil
}

// Keep reports whether tensor name belongs to the chunk of layers [l0, l1) of an nlayers-layer model: the layers' own
// tensors, the token embedding on the first chunk and on the last (DSpark borrows it on the head), the head on the last,
// and the PLE n-gram table on the chunk with the PLE layer (ple, -1 for none). A weight's scales, which an NVFP4
// conversion may carry beside it as <name>.scale and <name>.input_scale, go where <name>.weight goes. Anything else is
// left out, the MTP layers past nlayers among them.
func Keep(name string, l0, l1, nlayers int, tied bool, ple int) bool {
	for _, suffix := range []string{".input_scale", ".scale"} {
		if base, ok := strings.CutSuffix(name, suffix); ok {
			name = base + ".weight"
			break
		}
	}
	switch {
	case name == "token_embd.weight":
		return l0 == 0 || l1 == nlayers
	case name == "token_embd_norm.weight":
		return l0 == 0 || l1 == nlayers
	case name == "output_norm.weight" || name == "output.weight" || name == "output_res_query.weight" || strings.HasPrefix(name, "output_hc_"):
		return l1 == nlayers
	case name == "per_layer_token_embd.weight":
		return ple >= l0 && ple < l1
	}
	rest, ok := strings.CutPrefix(name, "blk.")
	num, _, _ := strings.Cut(rest, ".")
	n, err := strconv.Atoi(num)
	return ok && err == nil && n >= l0 && n < l1
}

// CheckRange says why the files cannot give the chunk of layers [l0, l1).
func (f *File) CheckRange(l0, l1 int) error {
	switch {
	case l0 < 0 || l0 >= l1 || l1 > f.NLayers:
		return fmt.Errorf("bad layer range [%d,%d) for %d layers", l0, l1, f.NLayers)
	case l0 < f.Layer0 || l1 > f.Layer1:
		return fmt.Errorf("%s holds layers [%d,%d) of %d only, not [%d,%d)", f.Path, f.Layer0, f.Layer1, f.NLayers, l0, l1)
	case f.PLE >= l0 && f.PLE < l1 && l0 != 0:
		return fmt.Errorf("layers [%d,%d) hold the PLE layer %d, which reads token ids: only the first chunk has them", l0, l1, f.PLE)
	case f.Arch == "inkling2_loop" && l0 < f.LoopEnd && l1 > f.LoopStart && (l0 > f.LoopStart || l1 < f.LoopEnd):
		return fmt.Errorf("inkling2_loop core [%d,%d) stays on one chunk: layers [%d,%d)", f.LoopStart, f.LoopEnd, l0, l1)
	}
	return nil
}

// Chunk is the GGUF file of layers [l0, l1), which carries id as its model id: every metadata entry but split.*,
// plus the chunk's range, model id and vocabulary size, and the tensors Keep picks, in the source's order. It reads the
// tensor bytes from the files' maps, so it is valid until Close.
func (f *File) Chunk(l0, l1 int, id string) (*Image, error) {
	if f.maps == nil {
		return nil, fmt.Errorf("%s is not mapped", f.Path)
	}
	hdr, kept, err := f.chunk(l0, l1, id, "")
	if err != nil {
		return nil, err
	}
	zeros := make([]byte, f.align)
	segs := [][]byte{hdr}
	for _, t := range kept {
		segs = append(segs, t.data)
		if r := pad(len(t.data), f.align) - len(t.data); r > 0 { // the last tensor of a file may be unpadded
			segs = append(segs, zeros[:r])
		}
	}
	return ImageOf(segs...), nil
}

// chunk lays out the GGUF file of layers [l0, l1): its header, padded to where the tensor bytes start, and the tensors
// that follow it, each padded to the alignment. A source that is not empty is one more metadata entry, KeySource.
func (f *File) chunk(l0, l1 int, id, source string) ([]byte, []tensorInfo, error) {
	if err := f.CheckRange(l0, l1); err != nil {
		return nil, nil, err
	}
	var kept []tensorInfo
	for _, t := range f.tensors {
		if Keep(t.name, l0, l1, f.NLayers, f.Tied, f.PLE) {
			kept = append(kept, t)
		}
	}
	var hdr []byte
	n := 0
	for _, e := range f.kvs {
		if !chunkKey(e.key) {
			hdr = append(hdr, e.raw...)
			n++
		}
	}
	hdr = appendU32KV(hdr, KeyLayer0, l0)
	hdr = appendU32KV(hdr, KeyLayer1, l1)
	hdr = appendU32KV(hdr, KeyVocab, f.Vocab)
	hdr = appendStringKV(hdr, KeyModel, id)
	n += 4
	if source != "" {
		hdr = appendStringKV(hdr, KeySource, source)
		n++
	}
	hdr = append(le.AppendUint64(le.AppendUint64(le.AppendUint32([]byte("GGUF"), f.version), uint64(len(kept))), uint64(n)), hdr...)
	off := 0
	for _, t := range kept {
		hdr = le.AppendUint64(append(appendString(hdr, t.name), t.meta...), uint64(off))
		off += pad(int(t.size), f.align)
	}
	return append(hdr, make([]byte, pad(len(hdr), f.align)-len(hdr))...), kept, nil
}

// ConfigHash is the SHA-256 of the metadata, entries sorted by key, without split.* and splitnet.*: a model's file, its
// split files and its chunk files all have the same one, which the bridge checks consumers of one model against.
func (f *File) ConfigHash() string {
	var es []kv
	for _, e := range f.kvs {
		if !chunkKey(e.key) {
			es = append(es, e)
		}
	}
	slices.SortFunc(es, func(a, b kv) int { return strings.Compare(a.key, b.key) })
	h := sha256.New()
	for _, e := range es {
		h.Write(e.raw)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func chunkKey(k string) bool {
	return strings.HasPrefix(k, "split.") || strings.HasPrefix(k, "splitnet.")
}

func pad(n, align int) int { return (n + align - 1) / align * align }

func appendString(b []byte, s string) []byte { return append(le.AppendUint64(b, uint64(len(s))), s...) }

func appendU32KV(b []byte, key string, v int) []byte {
	return le.AppendUint32(le.AppendUint32(appendString(b, key), typeUint32), uint32(v))
}

func appendStringKV(b []byte, key, v string) []byte {
	return appendString(le.AppendUint32(appendString(b, key), typeString), v)
}

// header is one file's metadata and tensor layout.
type header struct {
	version uint32
	align   int
	kvs     []kv
	tensors []tensorInfo
}

var errShort = errors.New("truncated")

// mapFile maps the GGUF file at path and reads its header.
func (f *File) mapFile(path string) (*header, error) {
	fh, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	st, err := fh.Stat()
	if err != nil {
		return nil, err
	}
	if st.Size() == 0 {
		return nil, fmt.Errorf("%s is empty", path)
	}
	m, err := syscall.Mmap(int(fh.Fd()), 0, int(st.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("mmap %s: %w", path, err)
	}
	f.maps = append(f.maps, m)
	h, err := parse(m, int64(len(m)))
	if err != nil {
		return nil, fmt.Errorf("%s is not a readable GGUF file: %w", path, err)
	}
	for i := range h.tensors {
		t := &h.tensors[i]
		t.data = m[t.off : t.off+t.size]
	}
	return h, nil
}

// parse reads the header of a GGUF file of size bytes (versions 2 and 3, little-endian) from b, the bytes it starts
// with, and finds where each tensor's bytes lie in the file. A b that ends before the header does is errShort.
func parse(b []byte, size int64) (*header, error) {
	p := &parser{b: b}
	if string(p.take(4)) != "GGUF" {
		return nil, errors.New("no GGUF magic")
	}
	h := &header{version: p.u32(), align: 32}
	nt, nkv := p.u64(), p.u64()
	if p.err == nil && (h.version < 2 || h.version > 3) {
		return nil, fmt.Errorf("version %d (this reads 2 and 3)", h.version)
	}
	for i := uint64(0); i < nkv && p.err == nil; i++ {
		start := p.off
		key := p.str()
		typ := p.u32()
		vstart := p.off
		p.skipValue(typ)
		if p.err == nil {
			h.kvs = append(h.kvs, kv{key: key, typ: typ, raw: b[start:p.off], val: b[vstart:p.off]})
		}
	}
	if a := h.u32("general.alignment"); a >= 0 {
		if a == 0 || a&(a-1) != 0 || a > 1<<20 {
			return nil, fmt.Errorf("alignment %d", a)
		}
		h.align = a
	}
	offs := make([]uint64, 0)
	for i := uint64(0); i < nt && p.err == nil; i++ {
		name := p.str()
		mstart := p.off
		nd := p.u32()
		var dims []uint64
		if nd > 4 && p.err == nil { // GGML_MAX_DIMS
			p.err = fmt.Errorf("tensor %s has %d dimensions", name, nd)
		}
		for j := uint32(0); j < nd && p.err == nil; j++ {
			dims = append(dims, p.u64())
		}
		p.u32() // type
		meta := b[mstart:p.off]
		offs = append(offs, p.u64())
		if p.err == nil {
			h.tensors = append(h.tensors, tensorInfo{name: name, meta: meta, dims: dims})
		}
	}
	if p.err != nil {
		return nil, p.err
	}
	data := int64(pad(p.off, h.align))
	if data > size {
		return nil, errShort
	}
	for i := range h.tensors {
		end := uint64(size - data)
		if i+1 < len(h.tensors) {
			end = offs[i+1]
		}
		if offs[i] > end || end > uint64(size-data) || offs[i]%uint64(h.align) != 0 {
			return nil, fmt.Errorf("tensor %s lies outside the file or out of order", h.tensors[i].name)
		}
		h.tensors[i].off, h.tensors[i].size = data+int64(offs[i]), int64(end-offs[i])
	}
	return h, nil
}

// find returns the entry for key, or nil.
func (h *header) find(key string) *kv {
	for i := range h.kvs {
		if h.kvs[i].key == key {
			return &h.kvs[i]
		}
	}
	return nil
}

// u32 reads a UINT32 entry, -1 if there is none.
func (h *header) u32(key string) int {
	if e := h.find(key); e != nil && e.typ == typeUint32 {
		return int(le.Uint32(e.val))
	}
	return -1
}

// u16 reads a UINT16 entry, -1 if there is none.
func (h *header) u16(key string) int {
	if e := h.find(key); e != nil && e.typ == typeUint16 {
		return int(le.Uint16(e.val))
	}
	return -1
}

// str reads a STRING entry, "" if there is none.
func (h *header) str(key string) string {
	if e := h.find(key); e != nil && e.typ == typeString {
		return string(e.val[8:])
	}
	return ""
}

// flag reads a BOOL entry. ok is false if there is none.
func (h *header) flag(key string) (v, ok bool) {
	if e := h.find(key); e != nil && e.typ == typeBool && len(e.val) > 0 {
		return e.val[0] != 0, true
	}
	return false, false
}

// ints reads an array of INT32 or UINT32, nil if there is none.
func (h *header) ints(key string) []int {
	e := h.find(key)
	if e == nil || e.typ != typeArray {
		return nil
	}
	at, n := le.Uint32(e.val), le.Uint64(e.val[4:])
	if at != typeInt32 && at != typeUint32 {
		return nil
	}
	out := make([]int, n)
	for i := range out {
		out[i] = int(int32(le.Uint32(e.val[12+4*i:])))
	}
	return out
}

// parser reads little-endian values from b, keeping the first error; past one it reads zeros.
type parser struct {
	b   []byte
	off int
	err error
}

func (p *parser) take(n uint64) []byte {
	if p.err == nil && n > uint64(len(p.b)-p.off) {
		p.err = errShort
	}
	if p.err != nil {
		return nil
	}
	b := p.b[p.off : p.off+int(n)]
	p.off += int(n)
	return b
}

func (p *parser) u32() uint32 {
	if b := p.take(4); b != nil {
		return le.Uint32(b)
	}
	return 0
}

func (p *parser) u64() uint64 {
	if b := p.take(8); b != nil {
		return le.Uint64(b)
	}
	return 0
}

func (p *parser) str() string { return string(p.take(p.u64())) }

// skipValue reads past a value of type typ: a scalar, a string, or an array of either.
func (p *parser) skipValue(typ uint32) {
	if size, ok := scalarSize[typ]; ok {
		p.take(uint64(size))
		return
	}
	switch typ {
	case typeString:
		p.str()
	case typeArray:
		at, n := p.u32(), p.u64()
		if size, ok := scalarSize[at]; ok {
			if n > uint64(len(p.b)) {
				p.err = errShort
			}
			p.take(n * uint64(size))
			return
		}
		if at != typeString {
			p.err = fmt.Errorf("array of value type %d", at)
		}
		for i := uint64(0); i < n && p.err == nil; i++ {
			p.str()
		}
	default:
		p.err = fmt.Errorf("value type %d", typ)
	}
}
