package consumer

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"splitmeshai/internal/gguf"
)

func TestNewFilesServesCompat(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "tokenizer-compat"), 0o755); err != nil {
		t.Fatal(err)
	}
	tok := []byte(`{"model":{"type":"BPE"}}`)
	tmpl := []byte("qwen4")
	if err := os.WriteFile(filepath.Join(dir, "tokenizer-compat", "tokenizer.json"), tok, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer-compat", "chat_template.jinja"), tmpl, 0o644); err != nil {
		t.Fatal(err)
	}
	f := NewFiles(dir, "model.gguf", gguf.ImageOf([]byte("gguf")))
	infos, err := f.Manifest()
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, fi := range infos {
		names = append(names, fi.Name)
	}
	want := []string{"model.gguf", "tokenizer-compat/chat_template.jinja", "tokenizer-compat/tokenizer.json"}
	if !slices.Equal(names, want) {
		t.Fatalf("manifest %q, want %q", names, want)
	}
	got := make([]byte, len(tok))
	if n, err := f.ReadAt("tokenizer-compat/tokenizer.json", got, 0); err != nil || n != len(tok) || string(got) != string(tok) {
		t.Fatalf("read tokenizer: %d %v %q", n, err, got)
	}
}
