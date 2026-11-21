package ggml

import (
	"encoding/csv"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// Flash-Next's recorded curves and what routes.py's best split made of them (splitnet-moe-research,
// moe-split/data/routing): 48 layers, 512 experts, 10 per token.
const (
	flashLayers, flashExperts, flashUsed = 48, 512, 10
	flashProfile                         = "testdata/flash-next-layers.csv"
)

// The allocator, with a slot as the unit of memory and routes.py's start of 26 slots per layer, must do at least as
// well as that script's split over its grid, hand out the whole budget, and reproduce the equal split's loads. With
// the floor Load uses it must keep every layer at 3/4 of the equal share and still load less than the equal split.
func TestAllocSlots(t *testing.T) {
	p, err := readSlotProfile(flashProfile, flashLayers, flashExperts)
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/flash-next-alloc.csv")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	total := func(slots []int) (sum float64) {
		for l, s := range slots {
			sum += p.at(p.loads[l], s, flashExperts)
		}
		return sum
	}
	bytes := slices.Repeat([]int64{1}, flashLayers)
	for _, r := range rows[1:] {
		mean, _ := strconv.Atoi(r[0])
		uniform, _ := strconv.ParseFloat(r[1], 64)
		best, _ := strconv.ParseFloat(r[2], 64)
		budget := int64(mean * flashLayers)
		if got := total(slices.Repeat([]int{mean}, flashLayers)); got < uniform-0.01 || got > uniform+0.01 {
			t.Errorf("mean %d: the equal split loads %.3f per token by the profile, routes.py says %.3f", mean, got, uniform)
		}
		slots, err := allocSlots(p, p.loads, bytes, budget, 26, flashExperts)
		if err != nil {
			t.Fatal(err)
		}
		sum := 0
		for _, s := range slots {
			sum += s
		}
		if got := total(slots); got > best*1.005 || sum != int(budget) || slices.Min(slots) < 26 || slices.Max(slots) > flashExperts {
			t.Errorf("mean %d: %.3f loads per token (routes.py's split: %.3f), %d of %d slots handed out, %d to %d per layer",
				mean, got, best, sum, budget, slices.Min(slots), slices.Max(slots))
		}
		floor := max(flashUsed, 3*mean/4)
		slots, err = allocSlots(p, p.loads, bytes, budget, floor, flashExperts)
		if err != nil {
			t.Fatal(err)
		}
		if got := total(slots); slices.Min(slots) < floor || got >= uniform {
			t.Errorf("mean %d with a floor of %d: fewest %d, %.3f loads per token against the equal split's %.3f", mean, floor, slices.Min(slots), got, uniform)
		}
	}
	if _, err := allocSlots(p, p.loads, bytes, 47*26, 26, flashExperts); err == nil {
		t.Error("a budget under the floor: want an error")
	}
	// expensive layers get fewer slots for the same saving
	costly := slices.Clone(bytes)
	costly[0] = 100
	if slots, _ := allocSlots(p, p.loads, costly, 128*flashLayers, 26, flashExperts); slots[0] != 26 {
		t.Errorf("layer 0 at 100 times the cost got %d slots, want the floor", slots[0])
	}
}

func TestReadSlotProfile(t *testing.T) {
	for _, c := range []struct {
		name            string
		layers, experts int
	}{{"another layer count", 40, 512}, {"fewer experts than its slots", 48, 256}, {"more layers than it has", 49, 512}} {
		if _, err := readSlotProfile(flashProfile, c.layers, c.experts); err == nil {
			t.Errorf("%s: want an error", c.name)
		}
	}
	dir := t.TempDir()
	for name, body := range map[string]string{
		"not a profile":  "a,b\n1,2\n",
		"bad number":     "layer,slots,loads_per_generated_token\n0,x,1\n",
		"one point":      "layer,slots,loads_per_generated_token\n0,2,1\n",
		"falling counts": "layer,slots,loads_per_generated_token\n0,4,1\n0,2,2\n",
	} {
		path := filepath.Join(dir, strings.ReplaceAll(name, " ", "_"))
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := readSlotProfile(path, 1, 8); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
}

// at joins the points with straight lines, reaches no loads with every expert on the device, and carries the first
// segment on below the first point.
func TestProfileAt(t *testing.T) {
	p := &slotProfile{slots: []int{4, 8}}
	loads := []float64{6, 2}
	for s, want := range map[int]float64{4: 6, 6: 4, 8: 2, 12: 1, 16: 0, 2: 8} {
		if got := p.at(loads, s, 16); got != want {
			t.Errorf("at %d slots: %g loads, want %g", s, got, want)
		}
	}
}
