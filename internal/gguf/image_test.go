package gguf

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestCopySideFilesCompat(t *testing.T) {
	src, dst := t.TempDir(), t.TempDir()
	if err := os.Mkdir(filepath.Join(src, "tokenizer-compat"), 0o755); err != nil {
		t.Fatal(err)
	}
	files := map[string]string{
		"config.json":                          `{"num_hidden_layers": 8}`,
		"tokenizer-compat/tokenizer.json":      `{"model":{"type":"BPE"}}`,
		"tokenizer-compat/chat_template.jinja": "qwen4",
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(src, filepath.FromSlash(name)), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	copied, err := CopySideFiles(src, dst)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"config.json", "tokenizer-compat/tokenizer.json", "tokenizer-compat/chat_template.jinja"}
	if !slices.Equal(copied, want) {
		t.Fatalf("copied %q, want %q", copied, want)
	}
	for name, body := range files {
		got, err := os.ReadFile(filepath.Join(dst, filepath.FromSlash(name)))
		if err != nil || string(got) != body {
			t.Errorf("%s: %q (%v), want %q", name, got, err, body)
		}
	}
}
