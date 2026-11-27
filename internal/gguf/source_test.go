package gguf

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"splitmeshai/internal/gguf/gguftest"
)

// memSource is a model's files in memory, read as a Source; it counts the bytes read of each.
type memSource struct {
	files map[string][]byte
	read  map[string]int
}

func (m *memSource) Size(name string) (int64, error) {
	b, ok := m.files[name]
	if !ok {
		return 0, errors.New("no such file")
	}
	return int64(len(b)), nil
}

func (m *memSource) ReadAt(name string, p []byte, off int64) error {
	if off+int64(len(p)) > int64(len(m.files[name])) {
		return errors.New("read past the end")
	}
	m.read[name] += copy(p, m.files[name][off:])
	return nil
}

// assemble is the file spans describe, its file spans read from files.
func assemble(spans []Span, files map[string][]byte) []byte {
	var b []byte
	for _, s := range spans {
		if s.File == "" {
			b = append(b, s.Data...)
		} else {
			b = append(b, files[s.File][s.Off:s.Off+s.Len]...)
		}
	}
	return b
}

// TestSpans reads a model's layout through a Source, as one file and as a split model's, and checks the chunk files
// its Spans describe against the ones Chunk builds from the mapped files: the same bytes without a source, and with
// one a file that opens as that chunk and holds the same tensors. Only headers are read for it, and a layer range of
// one file is one run of it.
func TestSpans(t *testing.T) {
	const layers = 8
	for _, shards := range []int{1, 3} {
		t.Run(fmt.Sprint(shards, " files"), func(t *testing.T) {
			files := gguftest.Model("tiny", layers, shards)
			dir := t.TempDir()
			var names []string
			for name, b := range files {
				names = append(names, name)
				if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
					t.Fatal(err)
				}
			}
			slices.Sort(names)
			local, err := Open(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer local.Close()

			src := &memSource{files: files, read: map[string]int{}}
			f, err := OpenSource(src, names[len(names)-1]) // any file of a split model names it
			if err != nil {
				t.Fatal(err)
			}
			if f.Arch != "qwen35" || f.NLayers != layers || f.Hidden != gguftest.Hidden || f.Vocab != gguftest.Vocab || f.Tied ||
				f.ConfigHash() != local.ConfigHash() || f.Path != names[0] || !slices.Equal(f.Files(), names) {
				t.Fatalf("read %s as %s with %d layers, hidden %d, vocab %d, files %v", f.Path, f.Arch, f.NLayers, f.Hidden, f.Vocab, f.Files())
			}
			for i, name := range names { // of each file its header, and at most as much again
				hdr := len(files[name])
				for _, ti := range local.tensors {
					if ti.file == i {
						hdr = min(hdr, int(ti.off))
					}
				}
				if n := src.read[name]; n < hdr-local.align || n > max(headerStep, 2*hdr) || n >= len(files[name]) {
					t.Errorf("read %d bytes of %s for its layout: it is %d bytes, %d of them its header", n, name, len(files[name]), hdr)
				}
			}
			if _, err := f.Chunk(0, layers, "tiny"); err == nil {
				t.Error("a model that is not mapped gave a chunk image")
			}

			for _, r := range [][2]int{{0, 3}, {3, 6}, {6, 8}, {0, 8}, {4, 5}} {
				im, err := local.Chunk(r[0], r[1], "tiny")
				if err != nil {
					t.Fatal(err)
				}
				want := make([]byte, im.Size())
				if _, err := im.ReadAt(want, 0); err != nil {
					t.Fatal(err)
				}
				spans, err := f.Spans(r[0], r[1], "tiny", "")
				if err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(assemble(spans, files), want) {
					t.Errorf("layers %v: the spans are not the chunk file", r)
				}
				runs := 0
				for _, s := range spans {
					if s.File != "" {
						runs++
					}
				}
				if shards == 1 && r == [2]int{3, 6} && runs != 1 {
					t.Errorf("layers %v of one file are %d runs of it, want 1", r, runs)
				}

				spans, err = f.Spans(r[0], r[1], "tiny", "o/r: tiny.gguf 00ff")
				if err != nil {
					t.Fatal(err)
				}
				got := assemble(spans, files)
				if len(got) <= len(want) || !bytes.Contains(spans[0].Data, []byte("o/r: tiny.gguf 00ff")) {
					t.Errorf("layers %v: the chunk does not name its source", r)
				}
				path := filepath.Join(t.TempDir(), "model.gguf")
				if err := os.WriteFile(path, got, 0o644); err != nil {
					t.Fatal(err)
				}
				c, err := Open(path)
				if err != nil {
					t.Fatalf("layers %v: %v", r, err)
				}
				if c.Layer0 != r[0] || c.Layer1 != r[1] || c.Model != "tiny" || c.NLayers != layers || c.ConfigHash() != local.ConfigHash() {
					t.Errorf("layers %v open as [%d,%d) of %d, model %q, same hash %v", r, c.Layer0, c.Layer1, c.NLayers, c.Model, c.ConfigHash() == local.ConfigHash())
				}
				cim, err := c.Chunk(r[0], r[1], "tiny") // without the source again: the file split writes
				if err != nil {
					t.Fatal(err)
				}
				again := make([]byte, cim.Size())
				if _, err := cim.ReadAt(again, 0); err != nil || !bytes.Equal(again, want) {
					t.Errorf("layers %v: the chunk a consumer of the fetched file serves is not the one of the whole model (%v)", r, err)
				}
				c.Close()
			}
			if _, err := f.Spans(2, 9, "tiny", ""); err == nil {
				t.Error("layers beyond the model gave spans")
			}
		})
	}
}

// A file that ends inside its header, a split model with a file missing and a header without end are errors, each
// after a bounded read.
func TestOpenSourceRefuses(t *testing.T) {
	whole := gguftest.Model("tiny", 2, 1)["tiny.gguf"]
	for _, n := range []int{0, 3, 24, 1000, 1 << 20, 1<<20 + 5} {
		src := &memSource{files: map[string][]byte{"cut.gguf": whole[:n]}, read: map[string]int{}}
		if _, err := OpenSource(src, "cut.gguf"); err == nil || !strings.Contains(err.Error(), "cut.gguf") {
			t.Errorf("the first %d bytes: %v, want an error naming the file", n, err)
		}
	}
	split := gguftest.Model("tiny", 4, 3)
	delete(split, "tiny-00002-of-00003.gguf")
	src := &memSource{files: split, read: map[string]int{}}
	if _, err := OpenSource(src, "tiny-00001-of-00003.gguf"); err == nil || !strings.Contains(err.Error(), "tiny-00002-of-00003.gguf: no such file") {
		t.Errorf("a split model without its second file: %v", err)
	}
	// an array that claims more strings than any file holds: the header is read up to its limit and no further
	endless := append([]byte("GGUF\x03\x00\x00\x00"), make([]byte, 16)...)
	endless[16] = 1 // one metadata entry
	endless = append(endless, "\x01\x00\x00\x00\x00\x00\x00\x00k\x09\x00\x00\x00\x08\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\x7f"...)
	endless = append(endless, make([]byte, 5<<20)...)
	src = &memSource{files: map[string][]byte{"endless.gguf": endless}, read: map[string]int{}}
	if _, err := readHeader(src, "endless.gguf", 1<<10, 4<<20); err == nil || !strings.Contains(err.Error(), "header is longer than 4 MB") || src.read["endless.gguf"] != 4<<20 {
		t.Errorf("a header without end: %v after %d bytes, want a refusal after %d", err, src.read["endless.gguf"], 4<<20)
	}
}
