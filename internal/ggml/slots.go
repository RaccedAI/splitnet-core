package ggml

import (
	"encoding/csv"
	"fmt"
	"os"
	"slices"
	"strconv"
)

// slotProfile is how many experts each layer loads per generated token, by the number of its experts on the device:
// the layers.csv that splitnet-moe-research's routes.py writes from a model's recorded picks (columns layer, slots,
// loads_per_generated_token; every layer at the same slot counts).
type slotProfile struct {
	slots []int       // the slot counts measured, increasing
	loads [][]float64 // per layer of the model, the loads at each of them
}

// readSlotProfile reads a layers.csv and refuses one that is not of a model with these layers and experts.
func readSlotProfile(path string, layers, experts int) (*slotProfile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if len(rows) < 2 || len(rows[0]) != 3 || rows[0][0] != "layer" || rows[0][1] != "slots" {
		return nil, fmt.Errorf("%s: not a layers.csv (want the columns layer, slots, loads_per_generated_token)", path)
	}
	p := &slotProfile{loads: make([][]float64, layers)}
	for _, r := range rows[1:] {
		l, err1 := strconv.Atoi(r[0])
		s, err2 := strconv.Atoi(r[1])
		v, err3 := strconv.ParseFloat(r[2], 64)
		switch {
		case err1 != nil || err2 != nil || err3 != nil || v < 0:
			return nil, fmt.Errorf("%s: bad row %v", path, r)
		case l < 0 || l >= layers:
			return nil, fmt.Errorf("%s: it has a layer %d, and the model has %d layers", path, l, layers)
		case s < 1 || s > experts:
			return nil, fmt.Errorf("%s: it has %d slots in a layer, and the model has %d experts per layer", path, s, experts)
		}
		if l == 0 {
			p.slots = append(p.slots, s)
		}
		p.loads[l] = append(p.loads[l], v)
	}
	if !slices.IsSorted(p.slots) || len(slices.Compact(slices.Clone(p.slots))) != len(p.slots) || len(p.slots) < 2 {
		return nil, fmt.Errorf("%s: layer 0's slot counts %v are not at least two, increasing", path, p.slots)
	}
	for l, v := range p.loads {
		if len(v) != len(p.slots) {
			return nil, fmt.Errorf("%s: layer %d has %d rows, layer 0 has %d (is it of a model with %d layers?)", path, l, len(v), len(p.slots), layers)
		}
	}
	return p, nil
}

// at is the loads per token of a layer with s of its experts on the device: the measured points joined by straight
// lines, the last one to no loads with every expert there, and the first segment carried on below the first point.
func (p *slotProfile) at(loads []float64, s, experts int) float64 {
	xs, ys := p.slots, loads
	if last := len(xs) - 1; xs[last] < experts {
		xs, ys = append(slices.Clone(xs), experts), append(slices.Clone(ys), 0)
	}
	i := 1
	for i < len(xs)-1 && s > xs[i] {
		i++
	}
	return ys[i-1] + (ys[i]-ys[i-1])*float64(s-xs[i-1])/float64(xs[i]-xs[i-1])
}

// allocSlots shares budget bytes of device memory among the layers' expert slots, as routes.py's best split does, one
// slot at a time: every layer starts with floor slots, and the next slot goes to the layer where it saves the most
// loads per byte (the lowest layer on a tie), while one that saves any still fits. What is left then goes, a slot at a
// time, to the layer with the fewest, since a pass holds as many tokens as the fewest slots allow. loads are the
// profile's rows of these layers, bytes what one expert of each takes; a layer never gets more than experts.
func allocSlots(p *slotProfile, loads [][]float64, bytes []int64, budget int64, floor, experts int) ([]int, error) {
	slots := make([]int, len(bytes))
	for i := range slots {
		slots[i] = min(floor, experts)
		budget -= int64(slots[i]) * bytes[i]
	}
	if budget < 0 {
		return nil, fmt.Errorf("%d slots in each of %d layers do not fit the device memory for the experts", floor, len(bytes))
	}
	// ponytail: a scan of the layers per slot (48 layers, a few thousand slots); a heap if a model has many more
	for {
		best, gain := -1, 0.0
		for i, s := range slots {
			if s >= experts || bytes[i] > budget {
				continue
			}
			if g := (p.at(loads[i], s, experts) - p.at(loads[i], s+1, experts)) / float64(bytes[i]); g > gain {
				best, gain = i, g
			}
		}
		if best < 0 {
			break
		}
		slots[best]++
		budget -= bytes[best]
	}
	for {
		least := -1
		for i, s := range slots {
			if s < experts && bytes[i] <= budget && (least < 0 || s < slots[least]) {
				least = i
			}
		}
		if least < 0 {
			return slots, nil
		}
		slots[least]++
		budget -= bytes[least]
	}
}
