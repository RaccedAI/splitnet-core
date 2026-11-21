package sample

import (
	"math"
	"reflect"
	"testing"
)

func TestTopKAndPick(t *testing.T) {
	nan := float32(math.NaN())
	logits := []float32{1, 5, 3, 5, nan, 7, 2, 7, 0}
	if got := TopK(logits, 4, 0); !reflect.DeepEqual(got, []Cand{{5, 7}, {7, 7}, {1, 5}, {3, 5}}) {
		t.Fatalf("TopK 4 = %v", got)
	}
	if got := TopK(logits, 0, 0); len(got) != 8 || got[0].ID != 5 || got[1].ID != 7 || got[7].ID != 8 {
		t.Fatalf("TopK all = %v", got)
	}
	if got := TopK(logits, 2, 6); !reflect.DeepEqual(got, []Cand{{5, 7}, {1, 5}}) {
		t.Fatalf("TopK with maxToken 6 = %v", got)
	}
	c := TopK(logits, 20, 0)
	if Pick(c, 0, 0.95, 1, 0) != 5 {
		t.Fatal("greedy must pick the first max")
	}
	// temperature sampling stays inside the top-p mass and prefers the best candidates
	counts := map[int32]int{}
	for step := range 2000 {
		counts[Pick(c, 1, 0.9, 42, step)]++
	}
	if counts[5]+counts[7] < 1500 || counts[8] != 0 || len(counts) < 3 {
		t.Fatalf("sample distribution %v", counts)
	}
	if Pick([]Cand{{3, 1}}, 1, 1, 1, 0) != 3 {
		t.Fatal("a single candidate")
	}
}

// A draw depends on (seed, step) alone: a head that resumes at step k draws what the first one would have.
func TestPickResumes(t *testing.T) {
	c := TopK([]float32{2, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3}, 0, 0)
	run := func(seed int64, from, to int) []int32 {
		var out []int32
		for step := from; step < to; step++ {
			out = append(out, Pick(c, 1, 1, seed, step))
		}
		return out
	}
	whole := run(7, 0, 64)
	if !reflect.DeepEqual(append(run(7, 0, 20), run(7, 20, 64)...), whole) {
		t.Fatal("a run resumed at step 20 differs from the uninterrupted one")
	}
	if reflect.DeepEqual(run(8, 0, 64), whole) {
		t.Fatal("another seed drew the same 64 tokens")
	}
}

func TestWant(t *testing.T) {
	for _, c := range []struct {
		temp float32
		topK int
		want int
	}{{0, 20, 1}, {1, 20, 20}, {1, 256, 256}, {1, 257, 0}, {1, 0, 0}} {
		if got := Want(c.temp, c.topK); got != c.want {
			t.Errorf("Want(%v, %d) = %d, want %d", c.temp, c.topK, got, c.want)
		}
	}
}
