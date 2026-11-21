package main

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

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
