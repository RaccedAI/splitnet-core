package hub

import (
	"bytes"
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"hash"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// file is one file to fetch: its slash-separated path below the output dir, its size, and the hash the finished file
// must have (newHash starts a fresh hasher over the whole content, sum is the hex digest it must end with). A file
// that no source lists a hash of has head instead: the bytes it must start with, which name what it holds.
type file struct {
	name    string
	size    int64
	newHash func() hash.Hash
	sum     string
	head    []byte
}

// source is where files come from: the Hugging Face Hub, or a consumer behind a bridge. fetch resumes and verifies the
// files; the source only says how to read one.
type source interface {
	// open returns f's bytes from off on, and the offset they really start at: off, or 0 when the source can only send
	// the whole file again.
	open(ctx context.Context, f file, off int64) (body io.ReadCloser, from int64, err error)
}

// fetchAll brings every file into out through src, in the order given and skipping the files already in place, then
// reports "label: N files, size" on progress. A list that checkNames refuses is refused before anything is fetched.
func fetchAll(ctx context.Context, src source, label string, files []file, out string, progress io.Writer) error {
	if err := checkNames(files); err != nil {
		return err
	}
	var total int64
	for _, f := range files {
		total += f.size
	}
	for _, f := range files {
		dst := filepath.Join(out, filepath.FromSlash(f.name))
		if check(dst, f) == nil {
			fmt.Fprintf(progress, "%23s %s\n", "already here", f.name)
			continue
		}
		if err := fetch(ctx, src, f, dst, progress); err != nil {
			return fmt.Errorf("%s: %w", f.name, err)
		}
	}
	fmt.Fprintf(progress, "%s: %d files, %s in %s\n", label, len(files), humanSize(total), out)
	return nil
}

// checkNames refuses a list that cannot be fetched safely, because its names come from a peer: a name that is not
// plain text (a control character would be echoed to the terminal and put on disk), a path that lands outside the
// output dir, and a file X listed together with X.part, the buffer X is downloaded through.
func checkNames(files []file) error {
	listed := make(map[string]bool, len(files))
	for _, f := range files {
		listed[f.name] = true
	}
	for _, f := range files {
		switch p := filepath.FromSlash(f.name); {
		case !printable(f.name):
			return fmt.Errorf("refusing file name %q: it is not plain text", f.name)
		case !filepath.IsLocal(p) || filepath.Clean(p) == ".":
			return fmt.Errorf("refusing file path %q", f.name)
		case listed[f.name+".part"]:
			return fmt.Errorf("refusing file %q: the list also has %q, the buffer it is downloaded through", f.name, f.name+".part")
		}
	}
	return nil
}

// fetch downloads f into dst through dst+".part", continuing the .part a cut-off run left behind. The file only gets
// its final name once it matches f; a transfer that fails keeps the .part for the rerun, a mismatch removes it.
func fetch(ctx context.Context, src source, f file, dst string, progress io.Writer) error {
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	part := dst + ".part"
	w, err := os.OpenFile(part, os.O_WRONLY|os.O_CREATE, 0o644)
	if err != nil {
		return err
	}
	defer w.Close()
	have, err := w.Seek(0, io.SeekEnd)
	if err != nil {
		return err
	}
	restart := func() error { // the .part cannot be continued: start the file over
		have = 0
		if err := w.Truncate(0); err != nil {
			return err
		}
		_, err := w.Seek(0, io.SeekStart)
		return err
	}
	// longer than the file, or starting as another file does: not a piece of it
	if have > f.size || !startsWith(part, f.head[:min(have, int64(len(f.head)))]) {
		if err := restart(); err != nil {
			return err
		}
	}
	if have < f.size {
		body, from, err := src.open(ctx, f, have)
		if err != nil {
			return fmt.Errorf("%w (rerun to resume)", err)
		}
		defer body.Close()
		if from != have { // the source sends the whole file
			if err := restart(); err != nil {
				return err
			}
		}
		m := &meter{w: w, out: progress, name: f.name, n: have, total: f.size}
		copied, err := io.Copy(m, io.LimitReader(body, f.size-have)) // a source cannot make the .part longer than the file
		m.print()
		fmt.Fprintln(progress)
		if err == nil && have+copied < f.size {
			err = io.ErrUnexpectedEOF // the source stopped early; what arrived stays for the rerun
		}
		if err != nil {
			return fmt.Errorf("%w (rerun to resume)", err)
		}
	}
	if err := w.Close(); err != nil {
		return err
	}
	if err := check(part, f); err != nil {
		os.Remove(part) // so the rerun starts this file over
		return fmt.Errorf("%w; the partial file was removed (rerun to download it again)", err)
	}
	return os.Rename(part, dst)
}

// check returns nil if the file at p is f: the listed size and the listed hash, or, for a file with a head instead
// of a hash, the size and that head.
// ponytail: a finished .part is hashed in a second pass over the disk, and nothing is read from a bridge meanwhile; the
// last file of a pull may take longer than the bridge's idle limit (a minute) to verify, which then logs the download
// as failed although the pull succeeded. Hash while writing if that ever hurts.
func check(p string, f file) error {
	r, err := os.Open(p)
	if err != nil {
		return err
	}
	defer r.Close()
	st, err := r.Stat()
	if err != nil {
		return err
	}
	if st.Size() != f.size {
		return fmt.Errorf("%d bytes, want %d", st.Size(), f.size)
	}
	if f.head != nil {
		if !startsWith(p, f.head) {
			return errors.New("it does not start as the file asked for does")
		}
		return nil
	}
	h := f.newHash()
	if _, err := io.Copy(h, r); err != nil {
		return err
	}
	if got := hex.EncodeToString(h.Sum(nil)); !strings.EqualFold(got, f.sum) {
		return fmt.Errorf("hash %s, want %s", got, f.sum)
	}
	return nil
}

// startsWith reports whether the file at p starts with head.
func startsWith(p string, head []byte) bool {
	if len(head) == 0 {
		return true
	}
	r, err := os.Open(p)
	if err != nil {
		return false
	}
	defer r.Close()
	got := make([]byte, len(head))
	_, err = io.ReadFull(r, got)
	return err == nil && bytes.Equal(got, head)
}

// meter passes writes on to w and redraws a status line for them on out at most once a second.
type meter struct {
	w, out   io.Writer
	name     string
	n, total int64
	last     time.Time
}

func (m *meter) Write(b []byte) (int, error) {
	n, err := m.w.Write(b)
	m.n += int64(n)
	if time.Since(m.last) >= time.Second {
		m.print()
	}
	return n, err
}

func (m *meter) print() {
	m.last = time.Now()
	fmt.Fprintf(m.out, "\r%10s / %-10s %s", humanSize(m.n), humanSize(m.total), m.name)
}

func humanSize(n int64) string {
	if n < 1e6 {
		return fmt.Sprintf("%.1f kB", float64(n)/1e3)
	}
	return fmt.Sprintf("%.1f MB", float64(n)/1e6)
}
