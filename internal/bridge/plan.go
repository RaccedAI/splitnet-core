package bridge

import (
	"fmt"
	"sort"
	"strings"

	"splitmeshai/internal/wire"
)

// plan finds the chain of ranges that tiles [0, n) with the fewest hops, by a shortest-path DP over layer boundaries
// (ranges sorted by start, so every range ending at a boundary is seen before any range starting there). When no
// chain exists it returns nil and the layers no range covers; an empty missing list with a nil path means the ranges
// overlap or leave no boundary in common ("do not line up").
func plan(n int, ranges []wire.Range) (path, missing []wire.Range) {
	rs := append([]wire.Range(nil), ranges...)
	sort.Slice(rs, func(i, j int) bool {
		if rs[i].Layer0 != rs[j].Layer0 {
			return rs[i].Layer0 < rs[j].Layer0
		}
		return rs[i].Layer1 > rs[j].Layer1
	})
	const inf = 1 << 30
	best := make([]int, n+1)
	prev := make([]wire.Range, n+1)
	for i := range best {
		best[i] = inf
	}
	best[0] = 0
	for _, r := range rs {
		if !r.Valid(n) || best[r.Layer0] == inf {
			continue
		}
		if best[r.Layer0]+1 < best[r.Layer1] {
			best[r.Layer1] = best[r.Layer0] + 1
			prev[r.Layer1] = r
		}
	}
	if best[n] < inf {
		for at := n; at > 0; at = prev[at].Layer0 {
			path = append([]wire.Range{prev[at]}, path...)
		}
		return path, nil
	}
	covered := make([]bool, n)
	for _, r := range rs {
		for l := max(r.Layer0, 0); l < min(r.Layer1, n); l++ {
			covered[l] = true
		}
	}
	for l := 0; l < n; {
		if covered[l] {
			l++
			continue
		}
		m := l
		for m < n && !covered[m] {
			m++
		}
		missing = append(missing, wire.Range{Layer0: l, Layer1: m})
		l = m
	}
	return nil, missing
}

// rangeList formats ranges with their consumer counts for error texts: "[0,8)x2 [16,24)x1".
func rangeList(counts map[wire.Range]int) string {
	rs := make([]wire.Range, 0, len(counts))
	for r := range counts {
		rs = append(rs, r)
	}
	sort.Slice(rs, func(i, j int) bool {
		if rs[i].Layer0 != rs[j].Layer0 {
			return rs[i].Layer0 < rs[j].Layer0
		}
		return rs[i].Layer1 < rs[j].Layer1
	})
	parts := make([]string, len(rs))
	for i, r := range rs {
		parts[i] = fmt.Sprintf("%sx%d", r, counts[r])
	}
	return strings.Join(parts, " ")
}
