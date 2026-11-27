package gguf

import (
	"errors"
	"fmt"
)

// Source gives the bytes of a model's files where they are not on this machine: a Hugging Face repo's, read a range
// at a time.
type Source interface {
	// Size is the length of the file name.
	Size(name string) (int64, error)
	// ReadAt fills p with the file's bytes from off on.
	ReadAt(name string, p []byte, off int64) error
}

const (
	headerStep = 1 << 20   // a header is read this much at first, then twice what it has, until it is whole
	headerMax  = 256 << 20 // a header past this is not read (a Qwen's, which carries the vocabulary, is some 10 MB)
)

// OpenSource reads the layout of the GGUF model that name is a file of (the one file, or any file of a split model)
// through src. It reads the files' headers and no tensor: the File it returns has nothing mapped, so it gives Spans
// and no Chunk, and needs no Close.
func OpenSource(src Source, name string) (*File, error) {
	f := &File{PLE: -1}
	err := f.open(name, func(name string) (*header, error) {
		h, err := readHeader(src, name, headerStep, headerMax)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		return h, nil
	})
	if err != nil {
		return nil, err
	}
	return f, nil
}

// readHeader reads the header of the file name from src: its first step bytes, and as often twice as much as it takes
// to hold the header, up to limit, each time only the bytes it does not have yet.
func readHeader(src Source, name string, step, limit int64) (*header, error) {
	size, err := src.Size(name)
	if err != nil {
		return nil, err
	}
	var b []byte
	for n := step; ; n *= 2 {
		n = min(n, size, limit)
		have := int64(len(b))
		b = append(b, make([]byte, n-have)...)
		if err := src.ReadAt(name, b[have:], have); err != nil {
			return nil, err
		}
		h, err := parse(b, size)
		switch {
		case !errors.Is(err, errShort):
			return h, err
		case n == size:
			return nil, err // the file itself ends inside its header
		case n == limit:
			return nil, fmt.Errorf("its header is longer than %d MB", limit>>20)
		}
	}
}

// Span is a run of bytes of a chunk file: Data as it is (the chunk's header, padding), or, with File set, the Len
// bytes at Off of that file of the model.
type Span struct {
	Data     []byte
	File     string
	Off, Len int64
}

// Size is the span's length in bytes.
func (s Span) Size() int64 {
	if s.File == "" {
		return int64(len(s.Data))
	}
	return s.Len
}

// Spans is the chunk file of layers [l0, l1) as the runs of bytes it is made of, in order, for a model whose tensors
// have yet to be fetched: the chunk's header first, then the tensors Keep picks as runs of the model's files, those
// that lie end to end as one run (a layer range of one file is a few). It is the file Chunk builds but for one
// metadata entry, KeySource, holding source: what tells a chunk that was fetched this way from another one of the
// same layers.
func (f *File) Spans(l0, l1 int, id, source string) ([]Span, error) {
	hdr, kept, err := f.chunk(l0, l1, id, source)
	if err != nil {
		return nil, err
	}
	spans := []Span{{Data: hdr}}
	for _, t := range kept {
		name := f.files[t.file]
		if last := &spans[len(spans)-1]; last.File == name && last.Off+last.Len == t.off {
			last.Len += t.size
		} else if t.size > 0 {
			spans = append(spans, Span{File: name, Off: t.off, Len: t.size})
		}
		if r := pad(int(t.size), f.align) - int(t.size); r > 0 { // the last tensor of a file may be unpadded
			spans = append(spans, Span{Data: make([]byte, r)})
		}
	}
	return spans, nil
}

// Files are the names of the model's files, in the order of their tensors: one, or the files of a split model.
func (f *File) Files() []string { return f.files }

// Even is range i (from 0) of the n that cut nlayers layers into chunks whose sizes differ by at most one: the ranges
// split -n writes, and the one pull -layers i/n fetches.
func Even(nlayers, n, i int) (l0, l1 int) { return i * nlayers / n, (i + 1) * nlayers / n }
