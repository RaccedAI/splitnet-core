//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"slices"
	"testing"
)

// company is sessions of one chunk that a test steps, each through tokens of its own.
type company struct {
	t    *testing.T
	c    *Chunk
	toks []int32
	ss   []*Session
	off  map[*Session]int // where in toks a session reads from
	out  [][]float32      // the logits of every row asked for, in order

	together int // passes that ran several sessions together through the stateful ops
}

func (co *company) join(off, prompt int) *Session {
	s := session(co.t, co.c)
	co.ss = append(co.ss, s)
	co.off[s] = off
	for n := prompt; n > 0; n -= min(n, 500) { // the prompt in passes of its own
		co.pass(Step{S: s, Tokens: co.next(s, min(n, 500)), T: min(n, 500)})
	}
	return s
}

// next is the n tokens session s runs next: the test's, over and over.
func (co *company) next(s *Session, n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = co.toks[(co.off[s]+s.Pos()+i)%len(co.toks)]
	}
	return out
}

func (co *company) pass(steps ...Step) []Result {
	res, err := co.c.Forward(steps)
	if err != nil {
		co.t.Fatalf("a pass of %d steps, the first at %d: %v", len(steps), steps[0].S.Pos(), err)
	}
	for _, r := range res {
		if r.Logits != nil {
			co.out = append(co.out, r.Logits)
		}
	}
	if gs := co.c.cur.groups; len(gs[len(gs)-1].lanes) > 1 {
		co.together++
	}
	return res
}

// step runs one token of each of the sessions: all in one pass.
func (co *company) step(ss ...*Session) {
	var steps []Step
	for _, s := range ss {
		steps = append(steps, Step{S: s, Tokens: co.next(s, 1), T: 1, Head: true})
	}
	co.pass(steps...)
}

// apart holds two runs' logits, of passes in which every op but the stateful ones is the same, to each other. On Metal
// without fusion the delta rule and the convs give a session in a batch what they give it alone, to the bit, and so
// does attention over as many cache rows. Where the sessions' lengths differ, or the attention is sparse, the kernel
// sums a token's rows in another order (alone, ggml-metal gathers the rows a token picked first): the logits then move
// in their last digits. Elsewhere, where kernels are picked by an op's shape, the distribution may move (drift).
func apart(t *testing.T, c *Chunk, what string, want, got [][]float32, alike bool) {
	if len(want) != len(got) {
		t.Fatalf("%s: %d rows, want %d", what, len(got), len(want))
	}
	worst, nats, next := 0.0, 0.0, 0
	for i := range want {
		worst, nats = max(worst, maxDiff(want[i], got[i])), max(nats, moved(want[i], got[i]))
		if argmax(want[i]) == argmax(got[i]) {
			next++
		}
	}
	t.Logf("%s: %d rows, logits within %.3g, %.3g nats, the same next token in %d", what, len(want), worst, nats, next)
	bound := math.Inf(1)
	if exact() {
		if bound = 5e-3; alike && c.nQSA == 0 {
			bound = 0
		}
	}
	if !(worst <= bound) || !(nats <= drift) || exact() && next < len(want) {
		t.Errorf("%s: logits differ by up to %.3g, %.3g nats, and %d of %d rows pick another token", what, worst, nats, len(want)-next, len(want))
	}
}

// TestTogether steps sessions in passes they share, on a chunk that runs them together through the stateful ops and on
// one that runs them there one by one (rowed off), and compares the logits of every pass: two to eight sessions, which
// join and leave on the way, attend densely, sparsely and both in one pass, turn sparse while they step, come from
// prompts inside and at the end of a block, go on from a window's rows, and run the MTP head's block too.
func TestTogether(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		toks := refs[len(refs)-1].Tokens
		for _, w := range []int{0, 4} {
			c, err := Load(path, Options{Layer0: -1, Layer1: -1, MaxPos: 4096, Window: w})
			if err != nil {
				t.Fatal(err)
			}
			if !c.rowed {
				t.Skipf("%s attends for one session at a time", Device())
			}
			run := func(rowed bool, play func(co *company)) [][]float32 {
				c.rowed = rowed
				co := &company{t: t, c: c, toks: toks, off: map[*Session]int{}}
				play(co)
				for _, s := range co.ss {
					s.Release()
				}
				if rowed && co.together == 0 {
					t.Errorf("no pass ran sessions together")
				}
				return co.out
			}
			for _, play := range []struct {
				name string
				f    func(co *company)
				like bool // sessions of like length, which attend over as many cache rows together as alone
			}{
				{"of like length", func(co *company) {
					for i := range 8 {
						co.join(17*i, 20+i)
					}
					for range 12 {
						co.step(co.ss...)
					}
				}, true},
				{"joining and leaving", func(co *company) {
					a, b := co.join(0, 5), co.join(40, 9) // the tiny models turn sparse at 12 positions, in company
					for range 10 {
						co.step(a, b)
					}
					d, e, f := co.join(80, 30), co.join(120, 31), co.join(10, 60)
					for range 5 {
						co.step(a, b, d, e, f)
					}
					for range 5 {
						co.step(b, d, f) // two leave, and one sits in a seat past the third
					}
					co.step(a)
					for range 5 {
						co.step(e, a, f, b)
					}
					for i := range 3 {
						co.join(30*i, 40+i)
					}
					for range 4 {
						co.step(co.ss...)
					}
				}, true},
				{"of unlike length", func(co *company) {
					for i, n := range []int{3, 600, 40, 255, 254, 1300, 11, 12} {
						co.join(13*i, n)
					}
					for range 8 {
						co.step(co.ss...)
					}
				}, false},
				{"turning sparse", func(co *company) { // where a real model does, beside one that is and one that is not
					n := 12
					if c.nQSA > 0 {
						n = c.sparseFrom()
					}
					for i, n := range []int{n - 2, n + 30, 20} {
						co.join(13*i, n)
					}
					for range 6 {
						co.step(co.ss...)
					}
				}, false},
				{"with windows between", func(co *company) {
					for i := range 8 {
						co.join(17*i, 24+i)
					}
					for range 2 {
						co.step(co.ss...) // seats them all
					}
					for k := range 4 {
						for i, s := range co.ss[:5] { // some rows kept, some dropped, so each goes on from another count
							if w == 0 {
								break
							}
							rows, at, keep := co.next(s, 2+(i+k)%3), s.Pos(), 1+(i+k)%2
							for j := keep; j < len(rows); j++ {
								rows[j] = co.toks[150+j]
							}
							co.pass(Step{S: s, Tokens: rows, T: len(rows), Window: true})
							if err := s.Rollback(at + keep); err != nil {
								t.Fatal(err)
							}
						}
						co.step(co.ss...)
						co.step(co.ss[:4+k]...)
					}
				}, true},
			} {
				want, got := run(false, play.f), run(true, play.f)
				apart(t, c, fmt.Sprintf("window %d, sessions %s", w, play.name), want, got, play.like)
			}
			c.Close()
		}
	})
}

// TestTogetherDrafts steps sessions together on a chunk with the MTP head, whose block then runs over each one's rows
// with the last block's output of that session's row before, and behind a window's rows that were kept: the head's
// guesses for every session afterwards, and their logits, are those of sessions run one by one. So are the guesses
// for all of them from one draft, of which each wants another count, held to those of a draft a session. A session
// that brings one token beside the others' windows runs as many rows as they do together; one by one the test brings
// those rows, so that both passes hold the same rows: CUDA's kernels go by a pass's rows, and Flash-Next's guesses
// then parted at a near-tie.
func TestTogetherDrafts(t *testing.T) {
	forMTP(t, func(t *testing.T, path, mtp string, cases []mtpCase) {
		c := loadW(t, path, -1, -1, 4, mtp)
		if !c.rowed {
			t.Skipf("%s attends for one session at a time", Device())
		}
		var toks []int32
		for _, mc := range cases {
			toks = append(toks, mc.Tokens...)
		}
		run := func(rowed bool) (guesses []int32, logits, out [][]float32) {
			c.rowed = rowed
			co := &company{t: t, c: c, toks: toks, off: map[*Session]int{}}
			for i := range 5 {
				co.join(13*i, []int{3, 9, 25, 30, 41}[i])
			}
			draft := func() {
				var toks []int32
				var ns []int
				var one [][]float32
				for i, s := range co.ss {
					toks, ns = append(toks, co.next(s, 1)[0]), append(ns, 1+(i+1)%3)
					ids, ls, err := draftOne(c, s, toks[i], ns[i], 4)
					if err != nil || len(ids) != ns[i] {
						t.Fatalf("%d guesses of %d: %v", len(ids), ns[i], err)
					}
					for d := range ids {
						guesses, one = append(guesses, ids[d][0]), append(one, ls[d])
					}
				}
				ids, ls, err := c.draft(co.ss, toks, ns, 4)
				if err != nil {
					t.Fatal(err)
				}
				var all []int32
				var both [][]float32
				for i := range ids {
					for d := range ids[i] {
						all, both = append(all, ids[i][d][0]), append(both, ls[i][d])
					}
				}
				if at := len(guesses) - len(all); at < 0 || !slices.Equal(all, guesses[at:]) {
					t.Errorf("rowed %v: one draft for all guesses %v, a draft a session %v", rowed, all, guesses[max(at, 0):])
				}
				apart(t, c, fmt.Sprintf("rowed %v: one draft for all against a draft a session", rowed), one, both, true)
				logits = append(logits, one...)
			}
			for range 3 {
				co.step(co.ss...)
			}
			draft()
			steps := []Step{}
			for i, s := range co.ss { // windows of three rows, of which one to three count, and single tokens beside them
				tok := co.next(s, 1)
				switch {
				case i < 3:
					steps = append(steps, Step{S: s, Tokens: co.next(s, 3), T: 3, Window: true})
				case rowed: // together it runs as many rows as the windows, its token again, and those are dropped
					steps = append(steps, Step{S: s, Tokens: tok, T: 1})
				default: // one by one the test brings those rows, so that both passes hold the same rows: some devices' kernels go by them
					steps = append(steps, Step{S: s, Tokens: []int32{tok[0], tok[0], tok[0]}, T: 3, Window: true})
				}
			}
			co.pass(steps...)
			for i, s := range co.ss {
				keep := 1 // of its three rows: a single token's one
				if i < 3 {
					keep = 1 + i
				} else if rowed {
					continue // the engine dropped the rows it added
				}
				if err := s.Rollback(s.Pos() - 3 + keep); err != nil {
					t.Fatal(err)
				}
			}
			for range 4 {
				co.step(co.ss...)
			}
			draft()
			if rowed == (co.together == 0) {
				t.Errorf("rowed %v: %d passes ran sessions together", rowed, co.together)
			}
			for _, s := range co.ss {
				s.Release()
			}
			return guesses, logits, co.out
		}
		ids, ls, out := run(false)
		ids2, ls2, out2 := run(true)
		apart(t, c, "the model's rows", out, out2, true)
		apart(t, c, "the head's guesses", ls, ls2, true)
		if !slices.Equal(ids, ids2) {
			t.Errorf("guesses %v after passes together, %v one by one", ids2, ids)
		}
	})
}

// TestTogetherWindows steps sessions by windows in passes they share: of one to four rows a session, of which some are
// kept, single tokens among them, with a part of another session's prompt beside them in some passes. Together through
// the stateful ops, every session runs as many rows as the longest window has, its last token again where it brought
// fewer, and those rows are dropped: so a kept row's logits are what they are when other tokens were dropped and when
// the session brought every row of the group itself, bit for bit on Metal. Elsewhere they are held to drift (same): on
// CUDA the tiny models' attention runs on the CPU, and a row's last digits there turn on what the pass's other rows
// hold once a part of a prompt is beside the steps, for single tokens as well and before windows went together (0.002
// in a logit; none on the 0.8B or on Flash-Next). Passes of those rows give what they give with the sessions one by
// one through the stateful ops, and a session's own rows are within drift of each step in a pass of its own: a pass of
// other rows takes other kernels, and on a model with routed experts a pick may turn on that.
func TestTogetherWindows(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c, toks := loadW(t, path, -1, -1, 4, ""), refs[len(refs)-1].Tokens
		if !c.rowed {
			t.Skipf("%s attends for one session at a time", Device())
		}
		type mode struct {
			rowed, alone, whole bool
			junk                int // where in toks the dropped rows' tokens come from
		}
		play := func(prompts []int, m mode) (out [][]float32, graphs int) {
			c.rowed = m.rowed
			defer func() { c.rowed = true }()
			co := &company{t: t, c: c, toks: toks, off: map[*Session]int{}}
			for i, n := range prompts {
				co.join(13*i, n)
			}
			long := session(t, c)
			co.off[long] = 60
			co.pass(Step{S: long, Tokens: co.next(long, 5), T: 5}) // its cache has its rows of the pool before the others' graphs are built
			for range 2 {
				co.step(co.ss...) // seats them all
			}
			var last *builder
			for k := range 6 {
				var steps []Step
				var keep []int
				for i, s := range co.ss {
					T := 1 + (i+2*k)%4 // every pass has a session with four rows
					keep = append(keep, 1+(3*i+k)%T)
					if m.whole {
						T = 4
					}
					rows := co.next(s, T)
					for j := keep[i]; j < T; j++ { // the rows that go, and with whole those that fill it up to the longest too
						rows[j] = toks[m.junk+i+j]
					}
					steps = append(steps, Step{S: s, Tokens: rows, T: T, Head: true, Window: T > 1, Rows: T > 1})
				}
				if k%2 == 1 { // a part of a prompt, the last with the head
					steps = append(steps, Step{S: long, Tokens: co.next(long, 20), T: 20, Head: k == 5, Quiet: k != 5})
					keep = append(keep, 1)
				}
				var res []Result
				if m.alone {
					for _, st := range steps {
						res = append(res, co.pass(st)...)
					}
				} else if res = co.pass(steps...); k%2 == 0 {
					if c.cur != last {
						graphs++
					}
					last = c.cur
				}
				for i, st := range steps {
					if st.Quiet {
						continue
					}
					vocab := len(res[i].Logits)
					if st.Rows {
						vocab /= st.T
					}
					for j := range keep[i] { // of a prompt the last row's alone
						out = append(out, res[i].Logits[j*vocab:(j+1)*vocab])
					}
					if st.S != long {
						if err := st.S.Rollback(st.S.Pos() - st.T + keep[i]); err != nil {
							t.Fatal(err)
						}
					}
				}
			}
			co.out = nil
			co.step(co.ss...) // from the rows each kept
			if m.rowed && !m.alone && co.together == 0 {
				t.Errorf("no pass ran sessions together")
			}
			for _, s := range append(co.ss, long) {
				s.Release()
			}
			return append(out, co.out...), graphs
		}
		held := func(what string, want, got [][]float32) { // to the bit on Metal, within drift elsewhere (same)
			for i := range want {
				if len(want) != len(got) || !same(got[i], want[i]) {
					t.Errorf("%s: %d rows, want %d; row %d differs by up to %.3g, %.3g nats", what, len(got), len(want), i, maxDiff(want[i], got[i]), moved(want[i], got[i]))
					break
				}
			}
		}
		// sessions that turn sparse inside a window, which then go by themselves, beside dense and sparse ones
		mixed := []int{3, 9, 10, 7, 21, 30, 44, 100}
		base, _ := play(mixed, mode{rowed: true, junk: 150})
		other, _ := play(mixed, mode{rowed: true, junk: 200})
		held("other tokens dropped", base, other)
		whole, _ := play(mixed, mode{rowed: true, whole: true, junk: 150})
		oneByOne, _ := play(mixed, mode{whole: true, junk: 150})
		apart(t, c, "windows together against one by one", oneByOne, whole, false)
		alone, _ := play(mixed, mode{alone: true, junk: 150})
		nats, next := 0.0, 0
		for i := range alone {
			if nats = max(nats, moved(alone[i], base[i])); argmax(alone[i]) == argmax(base[i]) {
				next++
			}
		}
		if t.Logf("windows together are %.3g nats from each step in a pass of its own, the same next token in %d of %d", nats, next, len(alone)); len(alone) != len(base) || !(nats <= drift) {
			t.Errorf("windows together: %d rows, each step alone %d, up to %.3g nats apart", len(base), len(alone), nats)
		}
		// sessions that are sparse from the start where the model has such layers: every one steps with the others in every pass
		steady := []int{12, 13, 17, 21, 30, 44, 100, 64}
		if c.nQSA > 0 {
			for i := range steady {
				steady[i] += c.sparseFrom() - 12
			}
		}
		base, graphs := play(steady, mode{rowed: true, junk: 150})
		whole, _ = play(steady, mode{rowed: true, whole: true, junk: 170})
		held("every row of the group brought by the session itself", base, whole)
		if graphs != 1 {
			t.Errorf("three passes of eight sessions' windows built %d graphs, want one", graphs)
		}
	})
}

// TestTogetherAlone steps eight prompts' sessions together and each by itself, and counts how many pick the same
// tokens, greedily. A pass of eight rows multiplies with other kernels than one of a single row, with sessions run
// together or one by one through the stateful ops, so the texts may part; each step's distribution may not be further
// than drift from the one alone.
func TestTogetherAlone(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c, toks := load(t, path, -1, -1), refs[len(refs)-1].Tokens
		const n, steps = 8, 24
		prompt := func(i int) []int32 { return toks[11*i : 11*i+30+5*i] }
		play := func(together, rowed bool) (picks [n][]int32, logits [][]float32) {
			was := c.rowed
			defer func() { c.rowed = was }()
			c.rowed = c.rowed && rowed
			co := &company{t: t, c: c}
			var next [n]int32
			for i := range n {
				s := session(t, c)
				co.ss = append(co.ss, s)
				next[i] = int32(argmax(co.pass(Step{S: s, Tokens: prompt(i), T: len(prompt(i)), Head: true})[0].Logits))
			}
			co.out = nil
			for range steps {
				var pass []Step
				for i, s := range co.ss {
					picks[i] = append(picks[i], next[i])
					pass = append(pass, Step{S: s, Tokens: []int32{next[i]}, T: 1, Head: true})
				}
				var res []Result
				if together {
					res = co.pass(pass...)
				} else {
					for _, st := range pass {
						res = append(res, co.pass(st)...)
					}
				}
				for i := range res {
					next[i] = int32(argmax(res[i].Logits))
				}
			}
			for _, s := range co.ss {
				s.Release()
			}
			return picks, co.out
		}
		alone, la := play(false, true)
		oneByOne, _ := play(true, false)
		together, lt := play(true, true)
		same, before := 0, 0
		for i := range n {
			if slices.Equal(alone[i], oneByOne[i]) {
				before++
			}
			if slices.Equal(alone[i], together[i]) {
				same++
				for k := range steps { // as long as they run the same tokens, the rows can be compared
					if d := moved(la[k*n+i], lt[k*n+i]); !(d <= drift) {
						t.Errorf("session %d, step %d: %.3g nats from the session alone", i, k, d)
					}
				}
			}
		}
		t.Logf("%d of %d sessions pick the same %d tokens together as alone, %d when they go one by one through the stateful ops", same, n, steps, before)
	})
}

// TestTogetherGraphs counts the graphs that passes of several sessions build: one for each count of sessions, whoever
// they are, with a prompt of another session and a session that steps alone in between; a new one only when the longest
// session passes the rows its graph has room for.
func TestTogetherGraphs(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c := load(t, path, -1, -1)
		if !c.rowed {
			t.Skipf("%s attends for one session at a time", Device())
		}
		co := &company{t: t, c: c, toks: refs[len(refs)-1].Tokens, off: map[*Session]int{}}
		if !c.movePool(8192, 8192, nil, 0) { // so that it does not move on the way, which would drop the graphs
			t.Fatal("no pool of 8192 rows")
		}
		for i := range 8 {
			co.join(17*i, 30+i)
		}
		built := map[int]*builder{}
		step := func(what string, again bool, ss ...*Session) {
			co.step(ss...)
			if g := built[len(ss)]; again && g != c.cur {
				t.Errorf("%s: a pass of %d sessions built a graph, as one before it had", what, len(ss))
			}
			built[len(ss)] = c.cur
		}
		a := co.ss
		co.step(a...) // the first time so many strangers meet they go one by one
		for n := 8; n >= 2; n-- {
			step("first", false, a[:n]...)
		}
		step("a third", true, a[0], a[1], a[3])
		step("another third, in another order", true, a[4], a[1], a[0])
		step("all", true, a...)
		step("one leaves", true, a[0], a[1], a[2], a[4], a[5], a[6], a[7])
		co.join(50, 100)
		step("a prompt between", true, a[1], a[2], a[4], a[5], a[6], a[7], co.ss[8], a[0])
		co.step(a[3])
		step("one alone between", true, a...)
		a[2].Release()
		co.ss = slices.Delete(slices.Clone(co.ss), 2, 3)
		step("one released", true, co.ss...)
		// eight others at once: their first pass goes one by one, and the next together again
		var others []*Session
		for i := range 8 {
			others = append(others, co.join(9*i, 40+i))
		}
		co.step(others...)
		if len(c.cur.groups) != 8 {
			t.Errorf("a pass of eight sessions that never met ran in %d groups, want each by itself", len(c.cur.groups))
		}
		if co.step(others...); len(c.cur.groups) != 1 {
			t.Errorf("the same eight sessions' next pass ran in %d groups, want 1", len(c.cur.groups))
		}
	})
}

// TestMixed runs a part of a prompt in one pass with the steps of other sessions, and the same steps in passes of their
// own: the parts of a prompt with nothing to return (Quiet), with a mark inside and at their end, and the last one with
// the head, beside one, two and seven sessions. A pass of other rows takes other kernels, so the distributions are held
// to drift; what the pass returns for whom, the marks and the sessions' positions are exact.
func TestMixed(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		for _, w := range []int{0, 4} {
			c, toks := loadW(t, path, -1, -1, w, ""), refs[len(refs)-1].Tokens
			play := func(mixed bool, others int) [][]float32 {
				co := &company{t: t, c: c, toks: toks, off: map[*Session]int{}}
				for i := range others {
					co.join(17*i, 20+3*i)
				}
				co.out = nil
				long := session(t, c)
				co.off[long] = 60
				rest := slices.Clone(co.ss)
				for _, p := range []struct {
					T, mark int
					last    bool
				}{{32, 0, false}, {16, 9, false}, {1, 0, false}, {48, 48, false}, {23, 16, true}} {
					at := long.Pos()
					st := Step{S: long, Tokens: co.next(long, p.T), T: p.T, MarkAt: p.mark, Head: p.last, Quiet: !p.last}
					steps := []Step{}
					for i, s := range rest {
						if i == len(rest)/2 { // anywhere among the others
							steps = append(steps, st)
						}
						steps = append(steps, Step{S: s, Tokens: co.next(s, 1), T: 1, Head: true})
					}
					var res []Result
					if mixed {
						res = co.pass(steps...)
					} else {
						for _, st := range steps {
							res = append(res, co.pass(st)...)
						}
					}
					for i, r := range res {
						own := steps[i].S == long
						if (r.Logits != nil) == (own && !p.last) || r.Hidden != nil || (r.Mark != nil) != (own && p.mark > 0) {
							t.Fatalf("window %d, %d others, %+v: step %d got logits %v, hidden %v, mark %v", w, others, p, i, r.Logits != nil, r.Hidden != nil, r.Mark)
						}
					}
					if long.Pos() != at+p.T {
						t.Fatalf("a prompt at %d after %d tokens from %d", long.Pos(), p.T, at)
					}
				}
				for _, s := range append(rest, long) {
					s.Release()
				}
				return co.out
			}
			for _, others := range []int{1, 2, 7} {
				want, got := play(false, others), play(true, others)
				nats, next := 0.0, 0
				for i := range want {
					if nats = max(nats, moved(want[i], got[i])); argmax(want[i]) == argmax(got[i]) {
						next++
					}
				}
				t.Logf("window %d, a prompt beside %d: %d rows within %.3g nats, the same next token in %d", w, others, len(want), nats, next)
				if len(want) != len(got) || !(nats <= drift) {
					t.Errorf("window %d, a prompt beside %d: %d rows, want %d, up to %.3g nats apart", w, others, len(got), len(want), nats)
				}
			}
			c.Close()
		}
	})
}

// TestQuiet checks that a step that returns nothing leaves the session as one that returns its rows does, on the whole
// model and on its last layer alone, whose attention a quiet step needs for nothing but its caches.
func TestQuiet(t *testing.T) {
	forModels(t, func(t *testing.T, path string, refs []refCase, _ float64) {
		c, toks := load(t, path, -1, -1), refs[len(refs)-1].Tokens
		n := c.NLayers()
		cuts := [][]int{{0, n}, {0, n - 1, n}}
		if c.hp.loopCount > 0 { // last layer of the tiny loop model sits in the core
			cuts = [][]int{{0, n}, {0, c.hp.loopStart, n}}
		}
		c.Close()
		for _, cut := range cuts {
			var parts []*Chunk
			for i := range cut[1:] {
				parts = append(parts, load(t, path, cut[i], cut[i+1]))
			}
			var out [2][]float32
			for i, quiet := range []bool{false, true} {
				ss := make([]*Session, len(parts))
				for j, c := range parts {
					ss[j] = session(t, c)
				}
				for _, p := range []int{100, 1, 60, 29} {
					var x []float32
					for j, c := range parts {
						at, last := ss[j].Pos(), j == len(parts)-1
						st := Step{S: ss[j], X: x, T: p, Head: last && p == 29, Quiet: last && p != 29 && quiet}
						if j == 0 {
							st.Tokens = toks[at : at+p]
						}
						res, err := c.Forward([]Step{st})
						if err != nil || (res[0].Hidden == nil) != (st.Quiet || st.Head) {
							t.Fatalf("cut %v, quiet %v, %d rows: hidden rows %v, %v", cut, st.Quiet, p, res[0].Hidden != nil, err)
						}
						x, out[i] = res[0].Hidden, res[0].Logits
					}
				}
				for _, s := range ss {
					s.Release()
				}
			}
			if !slices.Equal(out[0], out[1]) {
				t.Errorf("cut %v: after quiet passes the logits differ by up to %.3g", cut, maxDiff(out[0], out[1]))
			}
			for _, c := range parts {
				c.Close()
			}
		}
	})
}
