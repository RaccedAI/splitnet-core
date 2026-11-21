package server

import (
	"encoding/json"
	"net/http"
	"slices"
	"strings"
	"testing"

	"splitmeshai/internal/wire"
)

// GET /v1/moe is public and gives the bridge's report under the names the web UI reads, a consumer's words with their
// addresses taken out, and asks the bridge once for clients that poll together. POST /v1/moe/steer needs the admin
// token, sends the body as the consumer's whole steering, answers with the consumer's entry after it, drops the report
// kept from before, and turns what the bridge calls a bad steering into a 400.
func TestMoE(t *testing.T) {
	fb := newFake(t)
	fb.moe = wire.MoEReply{Model: "m", Consumers: []wire.ConsumerMoE{
		{ID: "b:c-1", Host: "h1", Layers: wire.Range{Layer1: 12}, MoE: &wire.MoE{Experts: 4, Used: 2, Paged: true, Counted: true, Bias: 0.5,
			Picks: 8, Loads: 3, Load: 7e6, Slots: slices.Repeat([]int{2}, 12), Usage: make([]uint64, 48), Resident: slices.Repeat([]byte{3}, 12)}},
		{ID: "b:c-2", Host: "h2", Layers: wire.Range{Layer0: 12, Layer1: 24}, Err: "no answer from 10.1.2.3:4567"},
	}}
	_, ts := newTest(t, fb, nil)
	get := func() wire.MoEReply {
		t.Helper()
		code, b := do(t, http.MethodGet, ts.URL+"/v1/moe", nil, "")
		var rep wire.MoEReply
		if err := json.Unmarshal(b, &rep); code != http.StatusOK || err != nil || rep.Model != "m" || len(rep.Consumers) != 2 {
			t.Fatalf("GET /v1/moe: HTTP %d %s (%v)", code, b, err)
		}
		for _, name := range []string{`"experts_used":2`, `"paged":true`, `"counted":true`, `"load_ns":7000000`, `"slots":[2,`, `"usage":[0,`,
			`"resident":"AwMDAwMDAwMDAwMD"`, `"layers":{"layer0":12,"layer1":24}`, `"error":"no answer from \u003caddr\u003e"`} {
			if !strings.Contains(string(b), name) {
				t.Fatalf("GET /v1/moe: no %s in %s", name, b)
			}
		}
		return rep
	}
	calls := func() (int, []wire.SteerArgs) {
		fb.mu.Lock()
		defer fb.mu.Unlock()
		return fb.moeCalls, slices.Clone(fb.steers)
	}
	if rep := get(); rep.Consumers[0].MoE == nil || rep.Consumers[0].MoE.Bias != 0.5 || rep.Consumers[1].MoE != nil {
		t.Fatalf("the report: %+v", rep)
	}
	get()
	if n, _ := calls(); n != 1 {
		t.Errorf("two reports within a second asked the bridge %d times, want once", n)
	}

	steering := map[string]any{"consumer": "b:c-1", "bias": 0, "offsets": []map[string]any{{"layer": 3, "expert": 1, "delta": -100}}}
	for _, token := range []string{"", "wrong"} {
		if code, _ := do(t, http.MethodPost, ts.URL+"/v1/moe/steer", steering, token); code != http.StatusUnauthorized {
			t.Errorf("steering with token %q: HTTP %d, want 401", token, code)
		}
	}
	if _, steers := calls(); len(steers) != 0 {
		t.Fatalf("a steering without the token reached the bridge: %+v", steers)
	}
	code, b := do(t, http.MethodPost, ts.URL+"/v1/moe/steer", steering, testToken)
	var got wire.ConsumerMoE
	want := wire.Steer{Offsets: []wire.Offset{{Layer: 3, Expert: 1, Delta: -100}}}
	if err := json.Unmarshal(b, &got); code != http.StatusOK || err != nil || got.ID != "b:c-1" || got.MoE == nil || got.MoE.Bias != 0 ||
		!slices.Equal(got.MoE.Offsets, want.Offsets) {
		t.Fatalf("steering: HTTP %d %s (%v)", code, b, err)
	}
	if _, steers := calls(); len(steers) != 1 || steers[0].Consumer != "b:c-1" || steers[0].Bias != 0 || !slices.Equal(steers[0].Offsets, want.Offsets) {
		t.Fatalf("the bridge got %+v", steers)
	}
	get()
	if n, _ := calls(); n != 2 {
		t.Errorf("the report after a steering asked the bridge %d times in all, want 2: the one kept is of before", n)
	}
	for name, body := range map[string]any{
		"an offset out of range":    map[string]any{"consumer": "b:c-1", "offsets": []map[string]any{{"layer": 3, "expert": 1, "delta": 101}}},
		"a layer it does not host":  map[string]any{"consumer": "b:c-1", "offsets": []map[string]any{{"layer": 12, "expert": 1, "delta": 1}}},
		"a bias out of range":       map[string]any{"consumer": "b:c-1", "bias": 100.5},
		"a consumer without report": map[string]any{"consumer": "b:c-2", "bias": 1},
		"no consumer":               map[string]any{"bias": 1},
		"a bias that is no number":  map[string]any{"consumer": "b:c-1", "bias": "high"},
	} {
		code, b := do(t, http.MethodPost, ts.URL+"/v1/moe/steer", body, testToken)
		if code != http.StatusBadRequest || !strings.Contains(string(b), "invalid_request_error") {
			t.Errorf("%s: HTTP %d %s, want a 400", name, code, b)
		}
	}
}
