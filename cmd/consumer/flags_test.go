package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestDefaultDraft(t *testing.T) {
	with, without := t.TempDir(), t.TempDir()
	for _, f := range []string{filepath.Join(with, "m.gguf"), filepath.Join(with, "mtp-m.gguf"), filepath.Join(without, "m.gguf")} {
		if err := os.WriteFile(f, nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		model, mtp string
		seed       bool
		want       int
	}{
		{with, "", false, 3}, {filepath.Join(with, "m.gguf"), "", false, 3}, {with, "", true, 0},
		{without, "", false, 0}, {without, "head.gguf", false, 3}, {without, "head.gguf", true, 0}, {"", "", false, 0},
	} {
		if got := defaultDraft(tc.model, tc.mtp, tc.seed); got != tc.want {
			t.Errorf("defaultDraft(%q, %q, %v) = %d, want %d", tc.model, tc.mtp, tc.seed, got, tc.want)
		}
	}
}

func TestParseLayers(t *testing.T) {
	for _, tc := range []struct {
		in     string
		l0, l1 int
		ok     bool
	}{
		{"", -1, -1, true}, {"0:8", 0, 8, true}, {"8:24", 8, 24, true},
		{"8", 0, 0, false}, {"8:8", 0, 0, false}, {"9:8", 0, 0, false}, {"-1:8", 0, 0, false}, {"a:b", 0, 0, false}, {"0:8x", 0, 0, false},
	} {
		l0, l1, err := parseLayers(tc.in)
		if (err == nil) != tc.ok || l0 != tc.l0 || l1 != tc.l1 {
			t.Errorf("parseLayers(%q) = %d, %d, %v", tc.in, l0, l1, err)
		}
	}
}

func TestParseSize(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want int64
		ok   bool
	}{
		{"4GiB", 4 << 30, true}, {"512MiB", 512 << 20, true}, {"1KiB", 1024, true}, {"2TiB", 2 << 40, true}, {"123", 123, true}, {"0", 0, true},
		{"", 0, false}, {"GiB", 0, false}, {"4GB", 0, false}, {"-1", 0, false}, {"1.5GiB", 0, false}, {"9000000TiB", 0, false},
	} {
		got, err := parseSize(tc.in)
		if (err == nil) != tc.ok || got != tc.want {
			t.Errorf("parseSize(%q) = %d, %v", tc.in, got, err)
		}
	}
}
