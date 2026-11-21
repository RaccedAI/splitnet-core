package hub

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// memSource serves files from memory, as the file's own bytes from off on followed by extra, which a misbehaving
// source adds, and counts how often it was asked.
type memSource struct {
	data, extra []byte
	opens       int
}

func (s *memSource) open(_ context.Context, _ file, off int64) (io.ReadCloser, int64, error) {
	s.opens++
	return io.NopCloser(io.MultiReader(bytes.NewReader(s.data[off:]), bytes.NewReader(s.extra))), off, nil
}

// sha256File is the file called name that holds data.
func sha256File(name string, data []byte) file {
	sum := sha256.Sum256(data)
	return file{name: name, size: int64(len(data)), newHash: sha256.New, sum: hex.EncodeToString(sum[:])}
}

// A list whose names a peer chose is refused as a whole, before any file is fetched or anything is written.
func TestFetchAllRefusesNames(t *testing.T) {
	for _, c := range []struct {
		name  string
		names []string
		err   string // "" = fine
	}{
		{"plain names", []string{"config.json", "sub/a b.json", "x.part"}, ""},
		{"parent dir", []string{"config.json", "../evil"}, "refusing file path"},
		{"sneaking out", []string{"a/../../evil"}, "refusing file path"},
		{"absolute", []string{"/etc/passwd"}, "refusing file path"},
		{"the dir itself", []string{"."}, "refusing file path"},
		{"empty", []string{""}, "refusing file path"},
		{"escape sequence", []string{"x\x1b]0;owned\x07\r\x1b[2Kconfig.json"}, "not plain text"},
		{"newline", []string{"a\nb"}, "not plain text"},
		{"bidi override", []string{"model\u202ejson.exe"}, "not plain text"},
		{"not UTF-8", []string{"a\xffb"}, "not plain text"},
		{"a file and its .part", []string{"a", "b", "a.part"}, `refusing file "a"`},
		{"a .part without its file", []string{"a.part", "b"}, ""},
	} {
		t.Run(c.name, func(t *testing.T) {
			var files []file
			for _, n := range c.names {
				files = append(files, sha256File(n, []byte("x")))
			}
			src, out := &memSource{data: []byte("x")}, t.TempDir()
			err := fetchAll(context.Background(), src, "label", files, out, io.Discard)
			if c.err == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), c.err) {
				t.Fatalf("fetchAll: %v, want an error containing %q", err, c.err)
			}
			if left, _ := os.ReadDir(out); src.opens != 0 || len(left) != 0 {
				t.Fatalf("%d files fetched and %d entries written before the refusal", src.opens, len(left))
			}
		})
	}
}

// A source that sends more than the file is long cannot make the .part, or the file, longer.
func TestFetchBoundsTheBody(t *testing.T) {
	data := bytes.Repeat([]byte("splitnet"), 100)
	src := &memSource{data: data, extra: bytes.Repeat([]byte{'x'}, 1<<20)}
	out := t.TempDir()
	if err := fetchAll(context.Background(), src, "label", []file{sha256File("w", data)}, out, io.Discard); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(filepath.Join(out, "w")); !bytes.Equal(got, data) {
		t.Fatalf("file of %d bytes, want the %d it is listed with", len(got), len(data))
	}
	if _, err := os.Stat(filepath.Join(out, "w.part")); err == nil {
		t.Fatal("the .part was left behind")
	}
}
