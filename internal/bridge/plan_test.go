package bridge

import (
	"reflect"
	"testing"

	"splitmeshai/internal/wire"
)

func rng(a, b int) wire.Range { return wire.Range{Layer0: a, Layer1: b} }

func TestPlan(t *testing.T) {
	for _, c := range []struct {
		name    string
		ranges  []wire.Range
		path    []wire.Range
		missing []wire.Range
	}{
		{"three chunks", []wire.Range{rng(8, 16), rng(0, 8), rng(16, 24)}, []wire.Range{rng(0, 8), rng(8, 16), rng(16, 24)}, nil},
		{"fewest hops", []wire.Range{rng(0, 24), rng(0, 12), rng(12, 24)}, []wire.Range{rng(0, 24)}, nil},
		{"alternative chain", []wire.Range{rng(0, 12), rng(12, 24), rng(0, 8), rng(8, 20)}, []wire.Range{rng(0, 12), rng(12, 24)}, nil},
		{"gap", []wire.Range{rng(0, 8), rng(16, 24)}, nil, []wire.Range{rng(8, 16)}},
		{"two gaps", []wire.Range{rng(8, 10)}, nil, []wire.Range{rng(0, 8), rng(10, 24)}},
		{"do not line up", []wire.Range{rng(0, 10), rng(8, 24)}, nil, nil},
		{"nothing", nil, nil, []wire.Range{rng(0, 24)}},
		{"duplicates", []wire.Range{rng(0, 24), rng(0, 24)}, []wire.Range{rng(0, 24)}, nil},
		{"invalid ignored", []wire.Range{rng(0, 30), rng(-1, 5), rng(0, 24)}, []wire.Range{rng(0, 24)}, nil},
	} {
		path, missing := plan(24, c.ranges)
		if !reflect.DeepEqual(path, c.path) || !reflect.DeepEqual(missing, c.missing) {
			t.Errorf("%s: plan = %v, %v; want %v, %v", c.name, path, missing, c.path, c.missing)
		}
	}
	if s := rangeList(map[wire.Range]int{rng(16, 24): 1, rng(0, 8): 2}); s != "[0,8)x2 [16,24)x1" {
		t.Errorf("rangeList = %q", s)
	}
}
