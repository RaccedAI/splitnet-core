package main

import (
	"fmt"
	"strconv"
	"strings"

	"splitmeshai/internal/gguf"
)

// layerRange is the layers [a, b) of one chunk.
type layerRange struct{ a, b int }

// plan returns the layer ranges of the chunks: those of -ranges if given, else -n equal ones. Either way they tile the
// model: in layer order, from 0 to nlayers, no gap and no overlap.
func plan(cfg config, nlayers int) ([]layerRange, error) {
	var rs []layerRange
	var err error
	if cfg.Ranges != "" {
		rs, err = parseRanges(cfg.Ranges)
	} else {
		rs, err = evenRanges(nlayers, cfg.N)
	}
	if err != nil {
		return nil, err
	}
	return rs, checkTiling(rs, nlayers)
}

// parseRanges parses a comma-separated list of first:last pairs such as "0:8,8:16,16:24".
func parseRanges(s string) ([]layerRange, error) {
	var rs []layerRange
	for _, part := range strings.Split(s, ",") {
		lo, hi, ok := strings.Cut(strings.TrimSpace(part), ":")
		a, errA := strconv.Atoi(lo)
		b, errB := strconv.Atoi(hi)
		if !ok || errA != nil || errB != nil {
			return nil, fmt.Errorf("bad range %q, want first:end such as 0:8", part)
		}
		rs = append(rs, layerRange{a, b})
	}
	return rs, nil
}

// evenRanges cuts nlayers layers into n chunks whose sizes differ by at most one.
func evenRanges(nlayers, n int) ([]layerRange, error) {
	if n < 1 {
		return nil, fmt.Errorf("-n must be at least 1, got %d", n)
	}
	if n > nlayers {
		return nil, fmt.Errorf("-n %d: the model has only %d layers", n, nlayers)
	}
	rs := make([]layerRange, n)
	for i := range rs {
		rs[i].a, rs[i].b = gguf.Even(nlayers, n, i)
	}
	return rs, nil
}

// checkTiling says why rs, taken in order, do not tile the layers [0, nlayers).
func checkTiling(rs []layerRange, nlayers int) error {
	at := 0 // the layer the next range must start at
	for _, r := range rs {
		switch {
		case r.a < 0 || r.a >= r.b || r.b > nlayers:
			return fmt.Errorf("range %d:%d is empty or outside the model's layers [0,%d)", r.a, r.b, nlayers)
		case r.a > at:
			return fmt.Errorf("gap: layers [%d,%d) are in no range", at, r.a)
		case r.a < at:
			return fmt.Errorf("overlap: range %d:%d starts before layer %d, where the previous range ends", r.a, r.b, at)
		}
		at = r.b
	}
	if at < nlayers {
		return fmt.Errorf("gap: layers [%d,%d) are in no range", at, nlayers)
	}
	return nil
}
