//go:build ggml

package ggml

import (
	"math"
	"os"
	"testing"
)

func TestInkling2LoadForward(t *testing.T) {
	path := "../../models/tiny-inkling2/tiny-inkling2.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skip("needs " + path)
	}
	c, err := Load(path, Options{Layer0: -1, Layer1: -1, MaxPos: 512})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if c.Hidden() != 64*3 || c.Vocab() != 280 {
		t.Fatalf("hidden %d vocab %d", c.Hidden(), c.Vocab())
	}
	toks := []int32{72, 105, 32, 116, 104, 101, 114, 101, 33, 32, 72, 111}
	run := func(pass int) []float32 {
		s, err := c.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer s.Release()
		var logits []float32
		for i := 0; i < len(toks); i += pass {
			part := toks[i:min(i+pass, len(toks))]
			res, err := c.Forward([]Step{{S: s, Tokens: part, T: len(part), Head: true}})
			if err != nil {
				t.Fatal(err)
			}
			logits = res[0].Logits
		}
		return logits
	}
	one, many := run(1), run(12)
	worst := 0.0
	for i := range one {
		worst = max(worst, math.Abs(float64(one[i]-many[i])))
	}
	if worst > 0.05 {
		t.Errorf("prefill and decode differ by %g", worst)
	}
}

func TestInkling2LoopLoadForward(t *testing.T) {
	path := "../../models/tiny-inkling2-loop/tiny-inkling2-loop.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skip("needs " + path)
	}
	c, err := Load(path, Options{Layer0: -1, Layer1: -1, MaxPos: 512})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if c.Hidden() != 64*4 || c.Vocab() != 280 || len(c.layers) != 9 {
		t.Fatalf("hidden %d vocab %d visits %d", c.Hidden(), c.Vocab(), len(c.layers))
	}
	pre, err := Load(path, Options{Layer0: 0, Layer1: 3, MaxPos: 512})
	if err != nil {
		t.Fatal(err)
	}
	pre.Close()
	if _, err := Load(path, Options{Layer0: 0, Layer1: 4, MaxPos: 512}); err == nil {
		t.Fatal("a range that splits the inkling2_loop core loaded")
	}
	if _, err := Load(path, Options{Layer0: 3, Layer1: 5, MaxPos: 512}); err == nil {
		t.Fatal("a partial inkling2_loop core loaded")
	}
	toks := []int32{72, 105, 32, 116, 104, 101, 114, 101, 33, 32, 72, 111}
	run := func(pass int) []float32 {
		s, err := c.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer s.Release()
		var logits []float32
		for i := 0; i < len(toks); i += pass {
			part := toks[i:min(i+pass, len(toks))]
			res, err := c.Forward([]Step{{S: s, Tokens: part, T: len(part), Head: true}})
			if err != nil {
				t.Fatal(err)
			}
			logits = res[0].Logits
		}
		return logits
	}
	one, many := run(1), run(12)
	worst := 0.0
	for i := range one {
		worst = max(worst, math.Abs(float64(one[i]-many[i])))
	}
	if worst > 0.05 {
		t.Errorf("prefill and decode differ by %g", worst)
	}
}
