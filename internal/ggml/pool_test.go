//go:build ggml

package ggml

import (
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"
)

// TestSpace walks a space through random runs taken, extended, moved and given back, growing it as growKV does when
// none fits: the live runs and the free spans always tile the space without overlapping, free spans never touch, and
// once every run is given back the space is one free span.
func TestSpace(t *testing.T) {
	var sp space
	live := map[int]int{} // run start: rows
	r := rand.New(rand.NewPCG(1, 2))
	take := func(at, have, n int) {
		to := sp.find(at, have, n)
		if to < 0 {
			sp.grow(sp.n + n)
			if to = sp.find(at, have, n); to < 0 {
				t.Fatalf("no run of %d rows after growing to %d", n, sp.n)
			}
		}
		if have > 0 && to == at {
			sp.carve(at+have, n-have)
		} else {
			sp.carve(to, n)
			if have > 0 {
				sp.release(at, have)
				delete(live, at)
			}
		}
		live[to] = n
	}
	check := func() {
		var all []span
		for at, n := range live {
			all = append(all, span{at, n})
		}
		all = append(all, sp.free...)
		slices.SortFunc(all, func(a, b span) int { return a.at - b.at })
		end := 0
		for _, s := range all {
			if s.at != end || s.n <= 0 {
				t.Fatalf("runs and free spans %v do not tile a space of %d", all, sp.n)
			}
			end += s.n
		}
		if end != sp.n {
			t.Fatalf("runs and free spans %v end at %d in a space of %d", all, end, sp.n)
		}
		for i := 1; i < len(sp.free); i++ {
			if sp.free[i-1].at+sp.free[i-1].n >= sp.free[i].at {
				t.Fatalf("free spans %v touch", sp.free)
			}
		}
	}
	pick := func() int {
		ats := make([]int, 0, len(live))
		for at := range live {
			ats = append(ats, at)
		}
		slices.Sort(ats)
		return ats[r.IntN(len(ats))]
	}
	for range 20000 {
		n := 1 + r.IntN(300)
		switch op := r.IntN(4); {
		case op == 0 || len(live) == 0:
			take(0, 0, n)
		case op == 1:
			at := pick()
			take(at, live[at], live[at]+n)
		default:
			at := pick()
			sp.release(at, live[at])
			delete(live, at)
		}
		check()
	}
	for len(live) > 0 {
		at := pick()
		sp.release(at, live[at])
		delete(live, at)
	}
	if want := []span{{0, sp.n}}; !slices.Equal(sp.free, want) {
		t.Errorf("everything released leaves %v free, not %v", sp.free, want)
	}
}

// exact reports whether two runs must agree bit for bit (on Metal), and same holds logits to that or, elsewhere, to
// drift.
func exact() bool {
	return strings.HasPrefix(Device(), "MTL") && os.Getenv("SPLITMESH_TEST_FUSION") == ""
}

func same(got, want []float32) bool {
	if exact() {
		return maxDiff(got, want) == 0
	}
	return moved(want, got) <= drift
}

// feedPasses feeds s n more of the prompt's tokens, cycled, in passes of up to pass, and returns each pass's logits.
func feedPasses(t *testing.T, c *Chunk, s *Session, toks []int32, n, pass int) (out [][]float32) {
	for n > 0 {
		ids := make([]int32, min(pass, n))
		for j := range ids {
			ids[j] = toks[(s.pos+j)%len(toks)]
		}
		res, err := c.Forward([]Step{{S: s, Tokens: ids, T: len(ids), Head: true}})
		if err != nil {
			t.Fatal(err)
		}
		out, n = append(out, res[0].Logits), n-len(ids)
	}
	return out
}

// TestPool decodes a session while others grow, are released and make the pool move, and gives, pass for pass, the
// logits of the same session alone. The last session's end frees the pool, and the next one starts another.
func TestPool(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c := load(t, path, -1, -1)
		toks := refs[len(refs)-1].Tokens
		feed := func(s *Session, n, pass int) [][]float32 { return feedPasses(t, c, s, toks, n, pass) }
		a, b, d := session(t, c), session(t, c), session(t, c)
		got, moves, buf := feed(a, 200, 64), 0, c.pool.buf
		for i := range 120 {
			switch i {
			case 10:
				feed(b, 1500, 500) // past the free rows of the first pool
			case 30:
				feed(d, 600, 300)
			case 50:
				b.Release()
			case 70:
				feed(d, 1200, 400) // past the rows after its run
			case 90:
				feed(session(t, c), 2500, 500)
			}
			got = append(got, feed(a, 1, 1)...)
			if c.pool.buf != buf {
				moves, buf = moves+1, c.pool.buf
			}
		}
		if moves < 2 {
			t.Errorf("the pool moved %d times while the session ran", moves)
		}
		alone := session(t, c)
		want := append(feed(alone, 200, 64), feed(alone, 120, 1)...)
		for i := range want {
			if !same(got[i], want[i]) {
				t.Fatalf("pass %d: other logits than the session's alone (%.3g apart)", i, maxDiff(got[i], want[i]))
			}
		}
		if a.Bytes() != alone.Bytes() || a.Bytes() < c.kvBytes(512) {
			t.Errorf("a session of 320 positions holds %d bytes, alone %d", a.Bytes(), alone.Bytes())
		}
		for len(c.sessions) > 0 {
			c.sessions[0].Release()
		}
		if c.pool.buf != nil || c.bank != nil {
			t.Error("the last session ended, and the memory that sessions share is still held")
		}
		if got := feed(session(t, c), 200, 64); !same(got[0], want[0]) || !same(got[len(got)-1], want[len(got)-1]) {
			t.Error("a session after that gives other logits")
		}
	})
}

// TestFork forks sessions at marks, while dense and sparse, inside a block and at its end, with the source at the mark
// or run on past it: the fork gives the logits and indexer keys of a fresh session fed the same passes, and the source
// those it gives on its own. The last layer alone, which attends, is forked too: there every layer has caches to copy.
func TestFork(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c := load(t, path, -1, -1)
		toks := refs[len(refs)-1].Tokens
		keys := func(a, b *Session) bool {
			if exact() {
				return slices.Equal(indexerKeys(c, a), indexerKeys(c, b))
			}
			return maxDiff(indexerKeys(c, a), indexerKeys(c, b)) <= 0.01
		}
		for _, pass := range []int{7, 1} {
			feed := func(s *Session, tb []int32) (out [][]float32) {
				for i := 0; i < len(tb); i += pass {
					part := tb[i:min(i+pass, len(tb))]
					res, err := c.Forward([]Step{{S: s, Tokens: part, T: len(part), Head: true}})
					if err != nil {
						t.Fatal(err)
					}
					out = append(out, res[0].Logits)
				}
				return out
			}
			for _, tc := range []struct{ m, on int }{{5, 0}, {100, 30}, {101, 0}, {103, 30}} {
				src, other := session(t, c), toks[200:230]
				feed(src, toks[:tc.m])
				mk := mark(t, src)
				feed(src, toks[tc.m:tc.m+tc.on])
				f, err := c.Fork(src, mk)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(f.Release)
				fresh := session(t, c)
				feed(fresh, toks[:tc.m])
				got, want := feed(f, other), feed(fresh, other)
				for i := range want {
					if !same(got[i], want[i]) {
						t.Fatalf("passes of %d, a fork at %d: pass %d gives other logits than a fresh session's", pass, tc.m, i)
					}
				}
				if !keys(f, fresh) {
					t.Errorf("passes of %d, a fork at %d: other indexer keys than a fresh session's", pass, tc.m)
				}
				own := session(t, c)
				feed(own, toks[:tc.m])
				feed(own, toks[tc.m:tc.m+tc.on])
				got, want = feed(src, other), feed(own, other)
				for i := range want {
					if !same(got[i], want[i]) || !keys(src, own) {
						t.Fatalf("passes of %d, a fork at %d: the source ran on otherwise than on its own", pass, tc.m)
					}
				}
			}
		}
		s, other := session(t, c), session(t, c)
		feed := func(s *Session) { feedPasses(t, c, s, toks, 10, 10) }
		feed(s)
		feed(other)
		released, mk := mark(t, s), mark(t, s)
		released.Release()
		feed(s)
		later := mark(t, s)
		if err := s.Rewind(mk); err != nil {
			t.Fatal(err)
		}
		n := len(c.sessions)
		if _, err := c.Fork(s, released); err == nil {
			t.Error("a fork at a released mark")
		}
		if _, err := c.Fork(other, mk); err == nil {
			t.Error("a fork at another session's mark")
		}
		if _, err := c.Fork(s, later); err == nil {
			t.Error("a fork at a mark past the session's position")
		}
		s.Release()
		if _, err := c.Fork(s, mk); err == nil {
			t.Error("a fork of a released session")
		}
		if len(c.sessions) != n-1 {
			t.Errorf("%d live sessions after refused forks and a release, not %d", len(c.sessions), n-1)
		}

		if last := c.NLayers() - 1; c.hp.loopCount > 0 && last >= c.hp.loopStart && last < c.hp.loopEnd {
			return // the last layer of the tiny loop model sits in the core
		}
		l := load(t, path, c.NLayers()-1, c.NLayers())
		r, x := rand.New(rand.NewPCG(3, 4)), make([]float32, 40*l.Hidden())
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		rows := func(s *Session, from, to int) []float32 {
			res, err := l.Forward([]Step{{S: s, X: x[from*l.Hidden() : to*l.Hidden()], T: to - from, Head: true}})
			if err != nil {
				t.Fatal(err)
			}
			return res[0].Logits
		}
		src := session(t, l)
		rows(src, 0, 30)
		f, err := l.Fork(src, mark(t, src))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(f.Release)
		if got, want := rows(f, 30, 40), rows(src, 30, 40); !same(got, want) {
			t.Errorf("the last layer's fork gives logits %.3g from its source's", maxDiff(got, want))
		}
	})
}
