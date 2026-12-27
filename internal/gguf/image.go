package gguf

import (
	"bufio"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
)

// Image is the byte image of a file made of segments laid end to end: a chunk file's new header followed by the
// tensor bytes of the mapped model files. It reads those bytes where they are, so a consumer can serve the chunk file
// split would write without writing it, and split writes exactly this image.
type Image struct {
	segs [][]byte
	ends []int64 // cumulative end offset of each segment
}

// ImageOf is the image of segs, one after another.
func ImageOf(segs ...[]byte) *Image {
	im := &Image{segs: segs, ends: make([]int64, len(segs))}
	var end int64
	for i, s := range segs {
		end += int64(len(s))
		im.ends[i] = end
	}
	return im
}

// Size is the image's length in bytes.
func (im *Image) Size() int64 { return im.ends[len(im.ends)-1] }

// ReadAt implements io.ReaderAt over the image.
func (im *Image) ReadAt(p []byte, off int64) (int, error) {
	if off < 0 {
		return 0, errors.New("gguf: negative offset")
	}
	if off >= im.Size() {
		return 0, io.EOF
	}
	n := 0
	i := sort.Search(len(im.ends), func(i int) bool { return im.ends[i] > off })
	for n < len(p) && i < len(im.segs) {
		start := im.ends[i] - int64(len(im.segs[i]))
		n += copy(p[n:], im.segs[i][off+int64(n)-start:])
		i++
	}
	if n < len(p) {
		return n, io.EOF
	}
	return n, nil
}

// WriteTo writes the whole image.
func (im *Image) WriteTo(w io.Writer) (int64, error) {
	var n int64
	for _, s := range im.segs {
		k, err := w.Write(s)
		n += int64(k)
		if err != nil {
			return n, err
		}
	}
	return n, nil
}

// WriteFile writes the image to path through a temporary file in the same directory, so a cut-off run leaves no
// half-written model.gguf behind. progress (nil: none) is written the same bytes as the file, to count them; an error
// it returns stops the write.
func (im *Image) WriteFile(path string, progress io.Writer) error {
	if progress == nil {
		progress = io.Discard
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".gguf-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if err := tmp.Chmod(0o644); err != nil { // CreateTemp makes it 0600; model files are world-readable
		return err
	}
	bw := bufio.NewWriterSize(tmp, 4<<20)
	_, err = im.WriteTo(io.MultiWriter(bw, progress))
	if err == nil {
		err = bw.Flush()
	}
	if err == nil { // a file that is removed needs no sync, so a stopped write ends at once
		err = tmp.Sync()
	}
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

// SideFiles are the small files of a model directory that a chunk directory carries along with its model.gguf (those
// that exist), so a chunk directory also serves a server's tokenizer and template needs. Names are slash-separated;
// Qwen4 keeps its tokenizer and template in tokenizer-compat/.
var SideFiles = []string{
	"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
	"tokenizer-compat/tokenizer.json", "tokenizer-compat/chat_template.jinja",
}

// CopySideFiles copies the side files that exist in src into dst and names them.
func CopySideFiles(src, dst string) (copied []string, err error) {
	for _, name := range SideFiles {
		rel := filepath.FromSlash(name)
		b, err := os.ReadFile(filepath.Join(src, rel))
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, err
		}
		out := filepath.Join(dst, rel)
		if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
			return nil, err
		}
		if err := os.WriteFile(out, b, 0o644); err != nil {
			return nil, err
		}
		copied = append(copied, name)
	}
	return copied, nil
}
