package main

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"splitmeshai/internal/gguf"
)

// defaultDraft is -draft when the command line does not set it: 3 guesses on a consumer that loads its weights, where
// the model's MTP head is beside the model (mtp-*.gguf) or -mtp names one; else none. A model without a head cannot
// draft, and a window would only change how its passes are built.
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
	return 0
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
