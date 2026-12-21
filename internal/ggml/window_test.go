//go:build ggml

package ggml

import (
	"math"
	"slices"
	"strings"
	"testing"
)

// loadW loads layers [l0, l1) of the model at path with a window of w rows, and its MTP head when mtp names one.
func loadW(t *testing.T, path string, l0, l1, w int, mtp string) *Chunk {
	c, err := Load(path, Options{Layer0: l0, Layer1: l1, MaxPos: 4096, Window: w, MTP: mtp})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(c.Close)
	return c
}

// A pass of a window test's script: T rows, of which the first keep are the tokens that follow and the others are
// not, left pending and then rolled back to the kept ones; or with plain a pass that leaves nothing pending, of the
// tokens that follow.
type winPass struct {
	T, keep int
	plain   bool
}

// winScript covers windows of every width up to four rows with every count of rows kept, some followed by another
// window and some by a pass that leaves nothing pending, of one row and of several.
var winScript = []winPass{{4, 1, false}, {4, 4, false}, {3, 2, false}, {1, 1, true}, {4, 3, false}, {2, 1, false}, {2, 2, false},
	{3, 3, true}, {4, 2, false}, {4, 1, false}, {3, 1, false}, {1, 1, true}, {1, 1, true}, {4, 4, false}, {4, 3, false}, {2, 1, false}}

// windows runs toks through chunks from a new session of each: the first m as a prompt in passes of seven, then
// script, whose dropped rows are tokens of junk. It returns the logits of every row that was kept, in order, which are
// those of the positions from m on, and the sessions as the script left them.
func windows(t *testing.T, chunks []*Chunk, toks []int32, m int, script []winPass, junk []int32) ([][]float32, []*Session) {
	ss := make([]*Session, len(chunks))
	for i, c := range chunks {
		ss[i] = session(t, c)
	}
	pass := func(rows []int32, window bool) [][]float32 {
		var x []float32
		for i, c := range chunks {
			st := Step{S: ss[i], X: x, T: len(rows), Window: window}
			if i == 0 {
				st.Tokens = rows
			}
			if i == len(chunks)-1 {
				st.Head, st.Rows = true, true
			}
			res, err := c.Forward([]Step{st})
			if err != nil {
				t.Fatalf("a pass of %d rows at %d (window %v): %v", len(rows), ss[i].Pos(), window, err)
			}
			if x = res[0].Hidden; st.Head {
				x = res[0].Logits
			}
		}
		out := make([][]float32, len(rows))
		for r := range out {
			out[r] = x[r*len(x)/len(rows) : (r+1)*len(x)/len(rows)]
		}
		return out
	}
	for i := 0; i < m; i += 7 {
		pass(toks[i:min(i+7, m)], false)
	}
	var out [][]float32
	pos, j := m, 0
	for _, p := range script {
		rows := slices.Clone(toks[pos : pos+p.T])
		for r := p.keep; r < p.T; r++ {
			rows[r], j = junk[j%len(junk)], j+1
		}
		out = append(out, pass(rows, !p.plain)[:p.keep]...)
		pos += p.keep
		for i, s := range ss {
			if err := s.Rollback(pos); err != nil {
				t.Fatalf("chunk %d: %v", i, err)
			}
			if s.Pos() != pos {
				t.Fatalf("chunk %d is at %d after a rollback to %d", i, s.Pos(), pos)
			}
		}
	}
	return out, ss
}

// TestWindow runs windows, passes that leave their rows pending, and rolls each back to the rows that were right, from
// positions where the tiny models attend densely, turn sparse inside a window, and are sparse, at a block's start and
// inside one. Two sessions whose windows differ only in the rows that were dropped give the same logits bit for bit,
// for every row kept: a dropped row leaves no trace. And they are the logits of the same tokens run one at a time, as
// far as a pass of several rows computes what passes of one do (drift), on a chunk without a window too.
func TestWindow(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c := loadW(t, path, -1, -1, 4, "")
		toks := refs[len(refs)-1].Tokens // the long prompt
		n := 0
		for _, p := range winScript {
			n += p.keep
		}
		one := make([]winPass, n) // the same tokens, one at a time
		for i := range one {
			one[i] = winPass{1, 1, true}
		}
		logits := func(c *Chunk, m int, script []winPass, junk []int32) [][]float32 {
			out, ss := windows(t, []*Chunk{c}, toks, m, script, junk)
			ss[0].Release()
			return out
		}
		starts := []int{5, 9, 10, 21, 100}
		want, worst := map[int][][]float32{}, map[int]float64{}
		for _, m := range starts {
			if len(toks) < m+n+4 {
				t.Fatalf("the long prompt has %d tokens", len(toks))
			}
			a, b := logits(c, m, winScript, toks[150:]), logits(c, m, winScript, toks[200:])
			want[m] = logits(c, m, one, nil)
			for i := range a {
				if !slices.Equal(a[i], b[i]) {
					t.Errorf("from %d, position %d: other logits after other dropped rows, by up to %.3g", m, m+i, maxDiff(a[i], b[i]))
					break
				}
				worst[m] = max(worst[m], moved(want[m][i], a[i]))
			}
		}
		// what a rollback takes
		s := session(t, c)
		for _, rows := range [][]int32{toks[:3], toks[3:7]} {
			if _, err := c.Forward([]Step{{S: s, Tokens: rows, T: len(rows), Window: true}}); err != nil {
				t.Fatal(err)
			}
		}
		if s.Pending() != 4 || s.Rollback(8) == nil || s.Rollback(2) == nil {
			t.Errorf("%d rows pending at %d, or a rollback past them or before them was taken", s.Pending(), s.Pos())
		}
		if _, err := s.Mark(); err == nil {
			t.Error("a mark was taken with rows pending")
		}
		if err := s.Rollback(5); err != nil || s.Pos() != 5 || s.Pending() != 2 || s.Rollback(6) == nil || s.Rollback(3) != nil || s.Pending() != 0 {
			t.Errorf("rollbacks to 5, 6 and 3: at %d with %d pending (%v)", s.Pos(), s.Pending(), err)
		}
		for _, bad := range []Step{{S: s, Tokens: toks[:5], T: 5, Window: true}, {S: s, Tokens: toks[:1], T: 1, Window: true},
			{S: s, Tokens: toks[:3], T: 3, Window: true, MarkAt: 2}} {
			if _, err := c.Forward([]Step{bad}); err == nil {
				t.Errorf("a window of %d rows with a mark after %d was taken", bad.T, bad.MarkAt)
			}
		}
		s.Release()
		c.Close() // one copy of the model at a time: a large one fits the device once

		plain := load(t, path, -1, -1)
		for _, m := range starts {
			off := 0.0
			for i, old := range logits(plain, m, one, nil) {
				off = max(off, moved(old, want[m][i]))
			}
			if worst[m] > drift || off > drift {
				t.Errorf("from %d: windows are %.3g nats from one token at a time, which is %.3g from a chunk without a window", m, worst[m], off)
			}
			t.Logf("from %d: windows %.3g nats from one token at a time; that %.3g from a chunk without a window", m, worst[m], off)
		}
		if _, err := plain.Forward([]Step{{S: session(t, plain), Tokens: toks[:3], T: 3, Window: true}}); err == nil {
			t.Error("a chunk without a window left rows pending")
		}
	})
}

// TestWindowMark takes marks between windows, at the end of a pass and inside one, and rewinds to them after more
// windows: the session then gives the logits it gave from there the first time, bit for bit. And a model in two
// chunks, each rolled back alike, gives the logits of one chunk.
func TestWindowMark(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c := loadW(t, path, -1, -1, 4, "")
		toks := refs[len(refs)-1].Tokens
		for _, m := range []int{9, 21} {
			for _, at := range []int{5, 3} { // a pass of five rows, marked at its end and inside
				_, ss := windows(t, []*Chunk{c}, toks, m, winScript[:6], toks[150:])
				s := ss[0]
				defer s.Release()
				pos := s.Pos()
				res, err := c.Forward([]Step{{S: s, Tokens: toks[pos : pos+5], T: 5, MarkAt: at}})
				if err != nil || res[0].Mark == nil {
					t.Fatalf("no mark after %d of 5 rows at %d: %v", at, pos, err)
				}
				mk := res[0].Mark
				after := func() (out [][]float32) {
					for p, k := s.Pos(), 0; k < 4; k++ {
						rows := slices.Concat(toks[p:p+2], toks[150+k:152+k])
						res, err := c.Forward([]Step{{S: s, Tokens: rows, T: 4, Head: true, Rows: true, Window: true}})
						if err != nil {
							t.Fatal(err)
						}
						if p += 2; s.Rollback(p) != nil {
							t.Fatalf("no rollback to %d", p)
						}
						out = append(out, res[0].Logits[:len(res[0].Logits)/2])
					}
					return out
				}
				if at < 5 { // the rows after the mark, as a session that went on from it runs them
					if err := s.Rewind(mk); err != nil {
						t.Fatal(err)
					}
				}
				first := after()
				if err := s.Rewind(mk); err != nil || s.Pos() != pos+at || s.Pending() != 0 {
					t.Fatalf("rewound to %d: at %d with %d pending (%v)", pos+at, s.Pos(), s.Pending(), err)
				}
				for k, again := range after() {
					if !slices.Equal(first[k], again) {
						t.Errorf("from %d, a mark after %d of 5 rows: window %d after a rewind differs by up to %.3g", m, at, k, maxDiff(first[k], again))
						break
					}
				}
			}
		}
		n := c.NLayers()
		whole, ss := windows(t, []*Chunk{c}, toks, 9, winScript, toks[150:])
		ss[0].Release()
		c.Close() // one copy of the model at a time
		halves, _ := windows(t, []*Chunk{loadW(t, path, 0, n/2, 4, ""), loadW(t, path, n/2, n, 4, "")}, toks, 9, winScript, toks[150:])
		for i := range whole {
			if !slices.Equal(whole[i], halves[i]) {
				t.Errorf("position %d: one chunk and two differ by up to %.3g", 9+i, maxDiff(whole[i], halves[i]))
				break
			}
		}
	})
}

// TestWindowBatch steps two sessions of a chunk with a window in one pass, as a consumer with -draft does once a
// second session comes: one from the rows it kept of a window, which that pass replays, the other from its prompt;
// then a window of each alone and both in one pass again. Every row's logits are those of the same passes with the two
// stepped one after the other: within 0.005 on Metal, where the 0.8B's rows come out 0.001 apart at most and no row
// stands out, and within TestBatch's bound of 1 with the same argmax elsewhere.
func TestWindowBatch(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c := loadW(t, path, -1, -1, 4, "")
		toks := refs[len(refs)-1].Tokens // the long prompt: session a reads it from its start, b from its token 30
		bound := 5e-3
		if !strings.HasPrefix(Device(), "MTL") {
			bound = 1
		}
		run := func(batch bool) (out [][]float32) {
			a, b := session(t, c), session(t, c)
			off := map[*Session]int{a: 0, b: 30}
			fwd := func(steps ...Step) {
				res, err := c.Forward(steps)
				if err != nil {
					t.Fatalf("a pass of %d sessions, the first at %d: %v", len(steps), steps[0].S.Pos(), err)
				}
				for _, r := range res {
					if r.Logits != nil {
						out = append(out, r.Logits)
					}
				}
			}
			next := func(s *Session, n int) []int32 { return slices.Clone(toks[off[s]+s.Pos() : off[s]+s.Pos()+n]) }
			window := func(s *Session, n, keep int) { // n rows of which the last n-keep are other tokens, and go
				rows, at := next(s, n), s.Pos()
				copy(rows[keep:], toks[150:])
				fwd(Step{S: s, Tokens: rows, T: n, Window: true})
				if err := s.Rollback(at + keep); err != nil {
					t.Fatal(err)
				}
			}
			both := func(n int) {
				for ; n > 0; n-- {
					sa, sb := Step{S: a, Tokens: next(a, 1), T: 1, Head: true}, Step{S: b, Tokens: next(b, 1), T: 1, Head: true}
					if batch {
						fwd(sa, sb)
					} else {
						fwd(sa)
						fwd(sb)
					}
				}
			}
			fwd(Step{S: a, Tokens: next(a, 9), T: 9})
			fwd(Step{S: b, Tokens: next(b, 20), T: 20})
			window(a, 4, 2)
			both(3)
			window(a, 4, 3)
			both(3)
			window(b, 3, 2)
			both(2)
			window(a, 2, 1)
			window(b, 4, 4)
			both(3)
			a.Release()
			b.Release()
			return out
		}
		want, got := run(false), run(true)
		worst := 0.0
		for i := range want {
			d := 0.0
			for j := range want[i] {
				d = max(d, math.Abs(float64(got[i][j]-want[i][j])))
			}
			if worst = max(worst, d); d > bound || argmax(got[i]) != argmax(want[i]) {
				t.Fatalf("row %d (step %d, session %d): together and one after the other differ by %.3g (argmax %d and %d)", i, i/2, i%2, d,
					argmax(got[i]), argmax(want[i]))
			}
		}
		t.Logf("two sessions in one pass, with windows between: %d rows within %.3g of one after the other", len(want), worst)
	})
}

// TestWindowAhead saves a session's state behind a window and runs another window right behind it, as a stage does on
// a head's guess that every row of the first was right. With the state put back, the session goes on from any row of
// the first window with the logits of one that never ran the second, bit for bit on Metal and within drift elsewhere
// (same), whatever rows that held; and where
// every row of the first was right it goes on behind them without the state, as one that never saved does. A model in
// two chunks does alike, and so does a session that sits in the bank beside another by the time its state comes back.
// What Save kept is good at its position for the pass after the window, and no longer.
func TestWindowAhead(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		toks := refs[len(refs)-1].Tokens // the long prompt
		// run reads m tokens and runs a window of the four that follow; with ahead, a window of those rows behind it,
		// from a saved state; then it goes on from keep rows of the first window with a script of windows. It returns
		// the logits of every row kept.
		run := func(chunks []*Chunk, m, keep int, ahead []int32) (out [][]float32) {
			ss := make([]*Session, len(chunks))
			for i, c := range chunks {
				ss[i] = session(t, c)
			}
			pass := func(rows []int32, window bool) [][]float32 {
				var x []float32
				for i, c := range chunks {
					st := Step{S: ss[i], X: x, T: len(rows), Window: window}
					if i == 0 {
						st.Tokens = rows
					}
					if i == len(chunks)-1 {
						st.Head, st.Rows = true, true
					}
					res, err := c.Forward([]Step{st})
					if err != nil {
						t.Fatalf("a pass of %d rows at %d (window %v): %v", len(rows), ss[i].Pos(), window, err)
					}
					if x = res[0].Hidden; st.Head {
						x = res[0].Logits
					}
				}
				rowsOut := make([][]float32, len(rows))
				for r := range rowsOut {
					rowsOut[r] = x[r*len(x)/len(rows) : (r+1)*len(x)/len(rows)]
				}
				return rowsOut
			}
			for i := 0; i < m; i += 7 {
				pass(toks[i:min(i+7, m)], false)
			}
			out = pass(toks[m:m+4], true)[:keep]
			if ahead != nil {
				for i, s := range ss {
					if err := s.Save(); err != nil || s.SaveBytes() != 0 {
						t.Fatalf("chunk %d: saving at %d: %v, and a next save would take %d bytes", i, s.Pos(), err, s.SaveBytes())
					}
				}
				pass(ahead, true)
				for i, s := range ss {
					if keep == 4 { // every row was right: the rows behind them go, and nothing comes back
						continue
					}
					if err := s.Restore(m + 4); err != nil || s.Pos() != m+4 || s.Pending() != 4 {
						t.Fatalf("chunk %d: back to %d: at %d with %d pending (%v)", i, m+4, s.Pos(), s.Pending(), err)
					}
					if s.Restore(m+4) == nil {
						t.Fatalf("chunk %d: a state came back twice", i)
					}
				}
			}
			pos := m + keep
			roll := func() {
				for i, s := range ss {
					if err := s.Rollback(pos); err != nil || s.Pos() != pos {
						t.Fatalf("chunk %d: a rollback to %d: at %d (%v)", i, pos, s.Pos(), err)
					}
				}
			}
			roll()
			for j, p := range winScript[:9] {
				rows := slices.Clone(toks[pos : pos+p.T])
				for r := p.keep; r < p.T; r++ {
					rows[r] = toks[150+j+r]
				}
				out = append(out, pass(rows, !p.plain)[:p.keep]...)
				pos += p.keep
				roll()
			}
			for _, s := range ss {
				s.Release()
			}
			return out
		}
		// rows compared, those of them computed after a state came back (behind the first window, in a run that
		// took rows of it back), those not the same bits, and the most a logit of one differs
		rows, after, parted, worst := 0, 0, 0, 0.0
		held := func(what string, m, keep int, want, got [][]float32) {
			t.Helper()
			for i := range want {
				d := maxDiff(want[i], got[i])
				if rows++; d != 0 {
					parted++
				}
				if i >= keep && keep < 4 {
					after++
				}
				if worst = max(worst, d); !same(got[i], want[i]) {
					t.Errorf("from %d, %d rows kept, %s: row %d differs by up to %.3g from a session that ran no window ahead", m, keep, what, i, d)
					return
				}
			}
		}
		c := loadW(t, path, -1, -1, 4, "")
		n := c.NLayers()
		starts := []int{5, 9, 10, 21, 100} // dense, turning sparse inside the windows, sparse
		want := map[[2]int][][]float32{}
		for _, m := range starts {
			for keep := 1; keep <= 4; keep++ {
				want[[2]int{m, keep}] = run([]*Chunk{c}, m, keep, nil)
				held("junk ahead", m, keep, want[[2]int{m, keep}], run([]*Chunk{c}, m, keep, toks[160:164]))
				held("the right rows ahead", m, keep, want[[2]int{m, keep}], run([]*Chunk{c}, m, keep, toks[m+4:m+8]))
				held("two rows ahead", m, keep, want[[2]int{m, keep}], run([]*Chunk{c}, m, keep, toks[170:172]))
			}
		}

		// what a save is good for
		s := session(t, c)
		fwd := func(rows []int32, window bool) {
			t.Helper()
			if _, err := c.Forward([]Step{{S: s, Tokens: rows, T: len(rows), Window: window}}); err != nil {
				t.Fatal(err)
			}
		}
		fwd(toks[:6], false)
		if s.SaveBytes() == 0 != (s.Bytes() == 0) || s.Restore(6) == nil {
			t.Errorf("before any save: a first one would take %d bytes of a session of %d, or a state came back", s.SaveBytes(), s.Bytes())
		}
		before := s.Bytes() + s.SaveBytes()
		fwd(toks[6:10], true)
		if err := s.Save(); err != nil || s.Bytes() != before {
			t.Fatalf("a save at 10: %v; the session holds %d bytes, want %d", err, s.Bytes(), before)
		}
		fwd(toks[10:13], true)
		if s.Restore(13) == nil || s.Restore(6) == nil {
			t.Error("a state came back at a position it was not saved at")
		}
		fwd(toks[13:15], true) // the pass after the window ahead went on from it: nothing is left to go back to
		if s.Restore(10) == nil {
			t.Error("a state came back after the session went on past the window it was saved for")
		}
		mk := func() *Mark {
			fwd(toks[15:16], false)
			return mark(t, s)
		}()
		fwd(toks[16:20], true)
		if err := s.Save(); err != nil {
			t.Fatal(err)
		}
		if err := s.Rewind(mk); err != nil || s.Restore(20) == nil {
			t.Errorf("a state came back after a rewind to a mark before it (%v)", err)
		}
		s.Release()

		// A session whose state comes back while it sits in the bank, where a pass with another session has put it.
		together := func(ahead bool) (out [][]float32) {
			a, b := session(t, c), session(t, c)
			fwd := func(steps ...Step) []Result {
				res, err := c.Forward(steps)
				if err != nil {
					t.Fatalf("a pass of %d sessions, the first at %d: %v", len(steps), steps[0].S.Pos(), err)
				}
				return res
			}
			fwd(Step{S: a, Tokens: toks[:21], T: 21})
			fwd(Step{S: b, Tokens: toks[30:39], T: 9})
			fwd(Step{S: a, Tokens: toks[21:25], T: 4, Window: true})
			bw := Step{S: b, Tokens: toks[39:43], T: 4, Window: true}
			if ahead {
				if err := a.Save(); err != nil {
					t.Fatal(err)
				}
				fwd(Step{S: a, Tokens: toks[180:184], T: 4, Window: true}, bw) // a sits beside b from here on
				if err := a.Restore(25); err != nil {
					t.Fatal(err)
				}
			} else {
				fwd(bw)
			}
			if err := a.Rollback(23); err != nil {
				t.Fatal(err)
			}
			for k := range 4 {
				res := fwd(Step{S: a, Tokens: toks[23+k : 24+k], T: 1, Head: true}, Step{S: b, Tokens: toks[43+k : 44+k], T: 1, Head: true})
				out = append(out, res[0].Logits)
			}
			a.Release()
			b.Release()
			return out
		}
		bound := 5e-3 // as TestWindowBatch: a session that joins another in the bank a pass earlier or later
		if !strings.HasPrefix(Device(), "MTL") {
			bound = 1
		}
		plain, back := together(false), together(true)
		for k := range plain {
			if d := maxDiff(plain[k], back[k]); d > bound || argmax(plain[k]) != argmax(back[k]) {
				t.Errorf("beside another session, step %d after the state came back: %.3g from a session that ran no window ahead", k, d)
			}
		}
		c.Close() // one copy of the model at a time

		halves := []*Chunk{loadW(t, path, 0, n/2, 4, ""), loadW(t, path, n/2, n, 4, "")}
		for _, m := range []int{9, 21} {
			for _, keep := range []int{2, 4} {
				held("in two chunks", m, keep, want[[2]int{m, keep}], run(halves, m, keep, toks[160:164]))
			}
		}
		t.Logf("on %s: %d rows compared with a session that ran no window ahead, %d of them computed after a state came back; %d not to the bit, at most %.3g apart",
			Device(), rows, after, parted, worst)
	})
}
