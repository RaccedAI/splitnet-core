package consumer

import (
	"slices"
	"testing"
)

// lookup gives what followed the longest earlier run of the last tokens, the latest of two as long, as many tokens as
// asked for also where the run reaches the tokens' end, and nothing without a run of the length asked for.
func TestLookupRuns(t *testing.T) {
	for _, c := range []struct {
		name     string
		toks     []int32
		least, n int
		want     []int32
	}{
		{"what followed the run before", []int32{1, 2, 3, 4, 5, 1, 2, 3}, 3, 2, []int32{4, 5}},
		{"a run shorter than asked for", []int32{1, 2, 3, 4, 5, 1, 2, 3}, 4, 2, nil},
		{"the longest run, not the latest", []int32{1, 2, 3, 9, 7, 2, 3, 8, 1, 2, 3}, 2, 3, []int32{9, 7, 2}},
		{"the latest of two as long", []int32{5, 2, 3, 9, 6, 2, 3, 8, 7, 2, 3}, 2, 1, []int32{8}},
		{"a text that repeats goes on repeating", []int32{1, 2, 3, 1, 2, 3}, 3, 7, []int32{1, 2, 3, 1, 2, 3, 1}},
		{"one token over and over", []int32{7, 7, 7, 7}, 2, 3, []int32{7, 7, 7}},
		{"two tokens in turn", []int32{9, 0, 5, 0, 5, 0}, 3, 5, []int32{5, 0, 5, 0, 5}},
		{"no token twice", []int32{1, 2, 3, 4}, 1, 3, nil},
		{"one token", []int32{1}, 1, 3, nil},
		{"none", nil, 1, 3, nil},
	} {
		if got := lookup(c.toks, c.least, c.n); !slices.Equal(got, c.want) {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
		}
	}
	long := make([]int32, 0, 3*lookupCap)
	for i := range 3 * lookupCap { // a run past the cap ends the search at the latest place
		long = append(long, int32(i%lookupCap))
	}
	if got := lookup(long, lookupCap, 2); !slices.Equal(got, []int32{0, 1}) {
		t.Errorf("a run of the cap's length: %v", got)
	}
}

func BenchmarkLookup(b *testing.B) {
	toks := make([]int32, 65536)
	for i := range toks {
		toks[i] = int32(i*7919%5000 + i%7)
	}
	for b.Loop() {
		lookup(toks, 6, 7)
	}
}
