//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"splitmeshai/internal/wire"
)

// paged loads the whole model with room for slots of each layer's routed experts on the device.
func paged(t *testing.T, path string, slots int, o Options) *Chunk {
	t.Helper()
	all := load(t, path, -1, -1) // for the size of its experts
	o.Layer0, o.Layer1, o.MaxPos, o.WeightsMem = -1, -1, 4096, all.fixed+int64(slots)*all.perSlot
	all.Close()
	c, err := Load(path, o)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(c.Close)
	return c
}

// TestPagedProfile gives the layers unequal numbers of slots from a profile in which the first layers load the most,
// with room for half of each layer's experts on average. The first layer must get more than the last, none under the
// floor, a pass must hold what the fewest slots allow, and the logits must still be the whole model's, bit for bit.
func TestPagedProfile(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		whole := load(t, path, -1, -1)
		E, K, n := whole.hp.nExpert, whole.hp.nExpertUsed, whole.NLayers()
		if E == 0 {
			t.Skip("no routed experts")
		}
		var csv strings.Builder
		csv.WriteString("layer,slots,loads_per_generated_token\n")
		for l := range n {
			for _, s := range []int{K, E / 2, E - 1} { // loads fall with the slots, and from layer to layer
				fmt.Fprintf(&csv, "%d,%d,%g\n", l, s, float64(n-l)*float64(E-s)/float64(E))
			}
		}
		profile := filepath.Join(t.TempDir(), "layers.csv")
		if err := os.WriteFile(profile, []byte(csv.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		mean := E / 2
		c := paged(t, path, mean, Options{SlotProfile: profile})
		floor := max(K, 3*mean/4)
		if c.slots[0] <= c.slots[n-1] || c.Slots() < floor || c.Slots() != slices.Min(c.slots) || c.MaxRows() != c.Slots()/K {
			t.Fatalf("slots %v (fewest %d, passes of %d tokens), want more in the first layer than the last and none under %d", c.slots, c.Slots(), c.MaxRows(), floor)
		}
		var used int64
		for i, s := range c.slots {
			used += int64(s) * c.slotBytes[i]
		}
		if budget := int64(mean) * c.perSlot; used > budget || budget-used >= slices.Max(c.slotBytes) {
			t.Errorf("the slots take %d bytes of %d: over, or a slot was left out", used, budget)
		}
		for _, rc := range refs {
			pass := min(rc.Pass, c.MaxRows()) // the same cuts for both: CUDA's kernels round differently by row count
			want := run(t, []*Chunk{whole}, rc.Tokens, pass)
			got := run(t, []*Chunk{c}, rc.Tokens, pass)
			if !slices.Equal(got, want) {
				t.Errorf("%s: paged with slots %v and whole differ (argmax %d and %d)", rc.Name, c.slots, argmax(got), argmax(want))
			}
		}
		t.Logf("slots per layer %v, passes of %d tokens, %d experts loaded", c.slots, c.MaxRows(), c.Stats.Loads)
		if c.Stats.Loads == 0 {
			t.Error("no expert was loaded")
		}
		if _, err := Load(path, Options{Layer0: -1, Layer1: -1, MaxPos: 4096, WeightsMem: c.fixed + int64(mean)*c.perSlot, SlotProfile: "testdata/flash-next-layers.csv"}); err == nil && (n != flashLayers || E != flashExperts) {
			t.Error("a profile of another model: want an error")
		}
	})
}

// TestHostRouting checks the routing done on the host, as with any bias, against the graph's: a bias too small to
// move a pick leaves the host picking what the router picks, so a chunk with half of each layer's experts on the
// device must give the whole model's logits (within 1e-3: the host's weights round differently from the device's)
// and load exactly the experts the graph-routed chunk loads.
//
// On CUDA that holds for the tiny models only. The host orders the router's scores exactly, the device's top-k
// orders their rounded softmax, and where two experts' scores are that close the two pick differently: on the
// 35B-A3B in 2 of 10000 picks (measured on a V100: 6110 loads against 6089 for 97024 picks). Either expert is as
// good to the router, and the logits then differ like those of two pass sizes do there (up to 0.5), so on CUDA the
// test asks for the same best token, logits within 1, and loads within one in a hundred. On the CPU the tiny
// model's long prompt does the same, by less: see the bound in the test.
func TestHostRouting(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		whole := load(t, path, -1, -1)
		E, K := whole.hp.nExpert, whole.hp.nExpertUsed
		if E == 0 {
			t.Skip("no routed experts")
		}
		slots := max(K, E/2)
		bound, slack := 1e-3, int64(0) // how far the logits and the loads may be apart
		if strings.HasPrefix(Device(), "CUDA") && E > 64 {
			bound, slack = 1, 1
		} else if strings.HasPrefix(Device(), "CPU") {
			// linux/amd64, ggml 1.2.0 with GGML_NATIVE=OFF: the tiny model's long prompt and its split files differed
			// by 0.00242 with the same best token, and the host loaded 2058 experts where the graph loaded 2054.
			// The merged layout matched within 1e-3 and loaded the same 2054. 0.01 leaves room for another CPU's
			// rounding; the next token must still match.
			bound, slack = 0.01, 1
		}
		// One chunk on the device at a time: three of a real model do not fit a 32 GB Mac.
		cut := func(rc refCase) int { return min(rc.Pass, slots/K) } // the same cuts for all three: CUDA's kernels round differently by row count
		want := make([][]float32, len(refs))
		for i, rc := range refs {
			want[i] = run(t, []*Chunk{whole}, rc.Tokens, cut(rc))
		}
		whole.Close()
		graph := paged(t, path, slots, Options{})
		for _, rc := range refs {
			run(t, []*Chunk{graph}, rc.Tokens, cut(rc))
		}
		byGraph, graphOnHost := graph.Stats, graph.hostRouted()
		graph.Close()
		host := paged(t, path, slots, Options{ExpertBias: 1e-6})
		if !host.hostRouted() || graphOnHost {
			t.Fatal("the chunks do not route where they were told to")
		}
		for i, rc := range refs {
			got := run(t, []*Chunk{host}, rc.Tokens, cut(rc))
			worst := 0.0
			for j := range got {
				worst = max(worst, math.Abs(float64(got[j]-want[i][j])))
			}
			t.Logf("%s: host-routed and whole differ by up to %.3g (argmax %d and %d)", rc.Name, worst, argmax(got), argmax(want[i]))
			if worst > bound || argmax(got) != argmax(want[i]) {
				t.Errorf("%s: host-routed and whole differ by up to %.3g (argmax %d and %d)", rc.Name, worst, argmax(got), argmax(want[i]))
			}
		}
		t.Logf("%d of %d experts per layer on the device: %d experts loaded with the graph routing, %d with the host", slots, E, byGraph.Loads, host.Stats.Loads)
		allowed := slack * byGraph.Loads / 100
		if slack > 0 {
			allowed = max(allowed, 1) // 1% of fewer than 100 loads is otherwise 0
		}
		if d := host.Stats.Loads - byGraph.Loads; max(d, -d) > allowed || host.Stats.Loads == 0 || host.Stats.Picks != byGraph.Picks {
			t.Errorf("the host loaded %d experts for %d picks, the graph %d for %d", host.Stats.Loads, host.Stats.Picks, byGraph.Loads, byGraph.Picks)
		}
	})
}

// TestBiasOff checks that a chunk that routed on the host goes back to the graph's routing whole. With all but one of
// each layer's experts on the device, most stops load nothing, and a stop that loads nothing leaves the device's slot
// table as it is: so the table must already say where the host put the experts it loaded while it routed. The chunk
// runs the prompts with a bias too small to move a pick, then without one, and must then give the whole model's
// logits bit for bit, as a chunk that never had a bias does (TestPaged).
func TestBiasOff(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		whole := load(t, path, -1, -1)
		E, K := whole.hp.nExpert, whole.hp.nExpertUsed
		if E == 0 {
			t.Skip("no routed experts")
		}
		slots := max(K, E-1)
		cut := func(rc refCase) int { return min(rc.Pass, slots/K) }
		want := make([][]float32, len(refs))
		for i, rc := range refs {
			want[i] = run(t, []*Chunk{whole}, rc.Tokens, cut(rc))
		}
		whole.Close()
		c := paged(t, path, slots, Options{})
		c.SetExpertBias(1e-6)
		for _, rc := range refs {
			run(t, []*Chunk{c}, rc.Tokens, cut(rc))
		}
		byHost := c.Stats.Loads
		c.SetExpertBias(0)
		for i, rc := range refs {
			if got := run(t, []*Chunk{c}, rc.Tokens, cut(rc)); !slices.Equal(got, want[i]) {
				t.Errorf("%s: after a bias and back, paged and whole differ (argmax %d and %d)", rc.Name, argmax(got), argmax(want[i]))
			}
		}
		if byHost == 0 {
			t.Error("the host loaded no expert, so the test checked nothing")
		}
	})
}

// TestSteer steers a chunk with half of each layer's experts on the device, and reads its report. The counts add up
// to the stops' own; a muted expert is not picked again, and a boosted one by every token; a steering the chunk
// cannot take changes nothing; and with the steering taken back the chunk gives the whole model's logits again, bit
// for bit. A chunk with every expert on the device reports what it has, counts nothing and takes no steering.
func TestSteer(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		whole := load(t, path, -1, -1)
		E, K, n := whole.hp.nExpert, whole.hp.nExpertUsed, whole.NLayers()
		if E == 0 {
			t.Skip("no routed experts")
		}
		if m := whole.MoE(); m.Paged || m.Counted || m.Experts != E || m.Used != K || m.Usage != nil || m.Resident != nil {
			t.Errorf("a chunk with every expert on the device reports %+v", m)
		}
		if whole.Steer(wire.Steer{Bias: 1}) == nil || whole.Steer(wire.Steer{Offsets: []wire.Offset{{Delta: 1}}}) == nil || whole.Steer(wire.Steer{}) != nil {
			t.Error("a chunk with every expert on the device takes no steering, and no steering is none")
		}
		slots := max(K, E/2)
		cut := func(rc refCase) int { return min(rc.Pass, slots/K) }
		want := make([][]float32, len(refs))
		for i, rc := range refs {
			want[i] = run(t, []*Chunk{whole}, rc.Tokens, cut(rc))
		}
		whole.Close()

		c := paged(t, path, slots, Options{})
		prompts := func() {
			for _, rc := range refs {
				for _, x := range run(t, []*Chunk{c}, rc.Tokens, cut(rc)) {
					if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
						t.Fatalf("%s: a logit is %g", rc.Name, x)
					}
				}
			}
		}
		prompts()
		m, row := c.MoE(), (E+7)/8
		var picks uint64
		var loads int64
		for _, u := range m.Usage {
			picks += u
		}
		for _, l := range m.LayerLoads {
			loads += l
		}
		if !m.Paged || !m.Counted || len(m.Usage) != n*E || int64(picks) != m.Picks || m.Picks != c.Stats.Picks || loads != m.Loads || m.Loads == 0 ||
			m.Passes != c.Stats.Passes || len(m.Slots) != n || len(m.Resident) != n*row || m.Bias != 0 || m.Offsets != nil {
			t.Fatalf("the report: %d picks counted of %d, %d loads by layer of %d, %+v", picks, m.Picks, loads, m.Loads, m)
		}
		for l := range n { // as many experts on the device as the layer has slots
			there := 0
			for e := range E {
				there += int(m.Resident[l*row+e/8] >> (e % 8) & 1)
			}
			if there != m.Slots[l] {
				t.Errorf("layer %d: %d experts on the device, %d slots", l, there, m.Slots[l])
			}
		}
		// A layer in the middle: every row of a pass routes there (the last layer of a pass for logits routes one).
		layer := n / 2
		use := func(m wire.MoE) []uint64 { return m.Usage[layer*E : (layer+1)*E] }
		most, least := 0, 0
		for e, u := range use(m) {
			if u > use(m)[most] {
				most = e
			}
			if u < use(m)[least] {
				least = e
			}
		}
		nan := float32(math.NaN())
		for _, bad := range []wire.Steer{{Bias: 101}, {Bias: nan}, {Offsets: []wire.Offset{{Layer: layer, Expert: E, Delta: 1}}},
			{Offsets: []wire.Offset{{Layer: n, Delta: 1}}}, {Bias: 1, Offsets: []wire.Offset{{Layer: layer, Delta: nan}}}} {
			if err := c.Steer(bad); err == nil {
				t.Errorf("the steering %+v was taken", bad)
			}
		}
		if c.hostRouted() || c.bias != 0 {
			t.Fatal("a steering that was refused changed the routing")
		}
		if err := c.Steer(wire.Steer{Offsets: []wire.Offset{{Layer: layer, Expert: most, Delta: -100}, {Layer: layer, Expert: least, Delta: 100}}}); err != nil || !c.hostRouted() {
			t.Fatalf("steering: %v, on the host %v", err, c.hostRouted())
		}
		prompts()
		after := c.MoE()
		var rows uint64
		for e := range E {
			rows += use(after)[e] - use(m)[e]
		}
		rows /= uint64(K)
		if d := use(after)[most] - use(m)[most]; d != 0 {
			t.Errorf("layer %d: the muted expert %d was picked %d times", layer, most, d)
		}
		if d := use(after)[least] - use(m)[least]; d != rows || rows == 0 {
			t.Errorf("layer %d: the boosted expert %d was picked by %d of %d tokens", layer, least, d, rows)
		}
		if len(after.Offsets) != 2 || after.Offsets[0].Layer != layer || after.Offsets[1].Layer != layer {
			t.Errorf("the report's offsets: %+v", after.Offsets)
		}
		if err := c.Steer(wire.Steer{}); err != nil || c.hostRouted() || c.MoE().Offsets != nil {
			t.Fatalf("taking the steering back: %v, on the host %v", err, c.hostRouted())
		}
		for i, rc := range refs {
			if got := run(t, []*Chunk{c}, rc.Tokens, cut(rc)); !slices.Equal(got, want[i]) {
				t.Errorf("%s: after a steering and back, paged and whole differ (argmax %d and %d)", rc.Name, argmax(got), argmax(want[i]))
			}
		}
	})
}
