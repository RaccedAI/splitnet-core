package main

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"splitmeshai/internal/gguf"
)

// defaultDraft is -draft when the command line does not set it: 3 guesses on a consumer that loads its weights, where
// the model's MTP head (mtp-*.gguf) or DSpark drafter (dspark-*.gguf) is beside the model or -mtp names one; else none.
// A model without a head cannot draft with one: its windows are -lookup's.
func defaultDraft(model, mtp string, seed bool) int {
	if seed {
		return 0
	}
	if mtp != "" {
		return 3
	}
	if head, err := gguf.FindMTP(model); err == nil && head != "" {
		return 3
	}
	if head, err := gguf.FindDSpark(model); err == nil && head != "" {
		return 3
	}
	return 0
}

// defaultLookup is -lookup when the command line does not set it: 7 guesses, the most a window holds, on a consumer that
// loads its weights, with or without an MTP head; a seeder hosts no sessions. Measured with 7: a guess takes no pass
// to make, and lookup guesses only after a run of tokens that stood before. What it
// costs is the rows the consumer then keeps pending: nothing on an RTX PRO 6000, and 2 to 10% of every pass on an M1
// Pro, which a model without a head pays for this default (chosen on 2026-12-20, before that was measured; -lookup 0
// there, or a default by the device as defaultBeside's, are the ways out).
func defaultLookup(seed bool) int {
	if seed {
		return 0
	}
	return 7
}

// defaultBeside is -draft-beside when the command line does not set it: as many guesses as -draft on a CUDA device,
// where a row is cheap beside what a pass costs whatever it holds and every guess beside other sessions gained (Flash-Next
// on an RTX PRO 6000: four clients 38% with one guess, 56% with three), else one: on an M1 Pro a row costs the same in
// any pass, and a second guess beside others lost what the first had gained. Other devices were not measured.
func defaultBeside(device string, draft int) int {
	if strings.HasPrefix(device, "CUDA") {
		return draft
	}
	return 1
}

// parseLayers reads "a:b"; "" gives -1, -1: a chunk file's own range, else every layer.
func parseLayers(s string) (int, int, error) {
	if s == "" {
		return -1, -1, nil
	}
	a, b, _ := strings.Cut(s, ":")
	l0, err0 := strconv.Atoi(a)
	l1, err1 := strconv.Atoi(b)
	if err0 != nil || err1 != nil || l0 < 0 || l1 <= l0 {
		return 0, 0, fmt.Errorf("bad -layers %q (want a:b with 0 <= a < b)", s)
	}
	return l0, l1, nil
}

// parseSize reads a byte count with an optional KiB, MiB, GiB or TiB suffix.
func parseSize(s string) (int64, error) {
	num, mul := s, int64(1)
	for i, unit := range []string{"KiB", "MiB", "GiB", "TiB"} {
		if n, ok := strings.CutSuffix(s, unit); ok {
			num, mul = n, 1<<(10*(i+1))
		}
	}
	n, err := strconv.ParseInt(num, 10, 64)
	if err != nil || n < 0 || n > math.MaxInt64/mul {
		return 0, fmt.Errorf("bad size %q (want e.g. 4GiB, 512MiB or a byte count)", s)
	}
	return n * mul, nil
}
