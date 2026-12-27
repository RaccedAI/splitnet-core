package consumer

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"slices"
	"sync"

	"splitmeshai/internal/gguf"
	"splitmeshai/internal/wire"
)

// Files is what a consumer serves so pull can fetch its chunk through the bridge: the chunk's image under the name
// split gives it (model.gguf), which carries the model id the consumer reports (so a pulled copy joins the same
// model), plus those of the directory's gguf.SideFiles that exist. Nothing else in the directory is served, not even a
// chunk directory's own files. The SHA-256 sums are computed once, in the background from NewFiles on. They only let pull
// resume and check a download: the bytes and the sums come from the same consumer, so they prove nothing about the
// consumer itself.
type Files struct {
	dir       string
	names     []string // sorted
	image     *gguf.Image
	imageName string

	once  sync.Once
	infos []wire.FileInfo
	err   error
}

// NewFiles serves image as name and the side files of dir that exist, and starts hashing them in the background.
func NewFiles(dir, name string, image *gguf.Image) *Files {
	f := &Files{dir: dir, image: image, imageName: name, names: []string{name}}
	for _, n := range gguf.SideFiles {
		if regular(filepath.Join(dir, filepath.FromSlash(n))) {
			f.names = append(f.names, n)
		}
	}
	slices.Sort(f.names)
	go f.once.Do(f.hash)
	return f
}

// regular reports whether path is a regular file, following symlinks (Hugging Face caches link their files).
func regular(path string) bool {
	st, err := os.Stat(path)
	return err == nil && st.Mode().IsRegular()
}

// Manifest lists the served files with sizes and SHA-256 sums, waiting for the hashing to finish.
func (f *Files) Manifest() ([]wire.FileInfo, error) {
	f.once.Do(f.hash)
	return slices.Clone(f.infos), f.err
}

// ReadAt reads from the served file name at off like io.ReaderAt: a short read at the end comes with io.EOF. Names
// that are not served fail, so no path outside the list is ever opened.
func (f *Files) ReadAt(name string, p []byte, off int64) (int, error) {
	r, done, err := f.open(name)
	if err != nil {
		return 0, err
	}
	defer done()
	return r.ReadAt(p, off)
}

// hash computes every file's size and sum. It logs a failure at once, since pull clients only meet it in a manifest.
func (f *Files) hash() {
	buf := make([]byte, 1<<20)
	for _, n := range f.names {
		fi, err := f.sum(n, buf)
		if err != nil {
			f.err = err
			log.Printf("%v; pull clients cannot download this chunk", err)
			return
		}
		f.infos = append(f.infos, fi)
	}
}

// sum is the size and SHA-256 of the served file name.
func (f *Files) sum(name string, buf []byte) (wire.FileInfo, error) {
	r, done, err := f.open(name)
	if err != nil {
		return wire.FileInfo{}, err
	}
	defer done()
	h := sha256.New()
	if _, err := io.CopyBuffer(h, r, buf); err != nil {
		return wire.FileInfo{}, fmt.Errorf("consumer: hashing %s: %w", name, err)
	}
	return wire.FileInfo{Name: name, Size: r.Size(), SHA256: hex.EncodeToString(h.Sum(nil))}, nil
}

// open returns a served file as a section reader and what to call when done with it.
func (f *Files) open(name string) (*io.SectionReader, func() error, error) {
	if _, ok := slices.BinarySearch(f.names, name); !ok {
		return nil, nil, fmt.Errorf("consumer: %q is not a served file", name)
	}
	if name == f.imageName {
		return io.NewSectionReader(f.image, 0, f.image.Size()), func() error { return nil }, nil
	}
	fh, err := os.Open(filepath.Join(f.dir, filepath.FromSlash(name)))
	if err != nil {
		return nil, nil, fmt.Errorf("consumer: %w", err)
	}
	st, err := fh.Stat()
	if err != nil {
		fh.Close()
		return nil, nil, fmt.Errorf("consumer: %w", err)
	}
	return io.NewSectionReader(fh, 0, st.Size()), fh.Close, nil
}
