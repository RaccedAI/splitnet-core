package bridge

import (
	"net"
	"net/rpc"
	"slices"
	"strings"
	"testing"
	"time"

	"splitmeshai/internal/wire"
)

// A prompt's passes are under way together on a path of several stages that all hold a frame until its turn: as many
// as the path has stages, or as the bridge is set to; one at a time on a path of one consumer, and on one with a stage
// that ends a session on a frame ahead of its position, as a consumer older than that bit does.
func TestAheadFor(t *testing.T) {
	cur, old := &node{info: wire.Info{Encs: wire.Encs}}, &node{info: wire.Info{Encs: wire.Encs &^ (1 << wire.EncAhead)}}
	long := slices.Repeat([]*node{cur}, 12)
	for _, c := range []struct {
		ahead int
		path  []*node
		want  int
	}{
		{0, []*node{cur}, 0}, {0, []*node{cur, cur}, 2}, {0, []*node{cur, cur, cur, cur}, 4}, {0, long, wire.MaxAhead},
		{1, []*node{cur, cur, cur}, 1}, {6, []*node{cur, cur}, 6}, {6, []*node{cur}, 0},
		{0, []*node{cur, old, cur}, 0}, {4, []*node{old, cur}, 0}, {0, []*node{{}, cur}, 0},
	} {
		if got := (&Bridge{cfg: Config{Ahead: c.ahead}}).aheadFor(c.path); got != c.want {
			t.Errorf("set to %d, a path of %d stages: %d passes under way at once, want %d", c.ahead, len(c.path), got, c.want)
		}
	}
}

// On a ring the passes of a prompt are under way together: the first stage begins one while the stages after it still
// run the ones before, where with one pass at a time it begins each once the head has handed the one before on. The
// middle stage is the slowest here, so frames wait for it. The tokens are the same either way.
func TestAhead(t *testing.T) {
	prompt := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8} // six passes of the test bridge's two tokens
	run := func(ahead int) *session {
		n := newNetwork(t, func(c *Config) { c.Ahead = ahead })
		n.startConsumer("a", 0, 8, slow(2*time.Millisecond))
		n.startConsumer("b", 8, 16, slow(30*time.Millisecond))
		n.startConsumer("c", 16, 24, slow(2*time.Millisecond))
		n.awaitComplete(true)
		return generate(t, n.server("s"), prompt, 4)
	}
	// The consumers share this process's clock, so their records compare: how many passes the first stage began before
	// the head had handed the pass before on, and how long a frame waited for the middle stage at most.
	early := func(s *session) (n int, waited time.Duration) {
		handed := map[int]int64{}
		for _, h := range s.got[0].Hops {
			if h.Index == 2 {
				handed[h.Pos] = h.Send
			}
		}
		for _, h := range s.got[0].Hops {
			if h.Index == 0 && h.Pos > 0 && h.Start < handed[h.Pos-2] {
				n++
			}
			if h.Index == 1 {
				waited = max(waited, time.Duration(h.Start-h.Recv))
			}
		}
		return n, waited
	}
	one, all := run(1), run(0)
	if len(one.got[0].Hops) != 18 || len(all.got[0].Hops) != 18 {
		t.Fatalf("the prompt's passes left %d and %d records, want 18 each", len(one.got[0].Hops), len(all.got[0].Hops))
	}
	if !slices.Equal(one.ids(), all.ids()) || !slices.Equal(one.ids(), echo(8, 4)) {
		t.Errorf("tokens %v with the passes under way together, %v one at a time, want %v", all.ids(), one.ids(), echo(8, 4))
	}
	if n, _ := early(one); n != 0 {
		t.Errorf("one pass at a time: the first stage began %d passes before the one before had been round", n)
	}
	if n, waited := early(all); n < 4 || waited < 10*time.Millisecond {
		t.Errorf("three passes under way: the first stage began %d of 5 before the one before had been round, and a frame waited %v for the slow stage at most", n, waited)
	}
	for i, h := range all.got[0].Hops { // in the order of the passes all the same
		if h.Index != i%3 || h.Pos != 2*(i/3) {
			t.Fatalf("record %d of the prompt's is of stage %d at %d", i, h.Index, h.Pos)
		}
	}
}

// A relayed frame that finds no room in the queue of the connection it goes out on is dropped, and its session ends as
// lost, which its server replays; the connection stays, with every other session through it. A warm frame takes no
// place in a queue that has frames to write.
func TestStuck(t *testing.T) {
	ca, cb := net.Pipe() // cb is never read
	defer cb.Close()
	c := wire.NewConn(ca)
	defer c.Close(nil)
	n := newNetwork(t)
	slowed := n.startConsumer("a", 0, 12, slow(20*time.Millisecond))
	n.startConsumer("b", 12, 24)
	n.awaitComplete(true)
	_ = slowed

	// A session of this bridge's whose second stage is a consumer that reads nothing.
	deaf := &node{id: "deaf", conn: c}
	r := &run{id: 99, path: []*node{deaf}, wake: make(chan struct{})}
	n.b.sessions.mu.Lock()
	n.b.sessions.m[r.id] = r
	n.b.sessions.mu.Unlock()
	big := &wire.Frame{Kind: wire.KindHidden, Session: r.id, T: 1, Payload: make([]byte, 6<<20)}
	warm := &wire.Frame{Kind: wire.KindWarm, Session: r.id}
	ended := func() (bool, string, string) {
		r.mu.Lock()
		defer r.mu.Unlock()
		return r.done, r.why, r.err
	}
	sent := 0
	for done, _, _ := ended(); !done; done, _, _ = ended() {
		n.b.pass(deaf, "x", &wire.Relay{Session: r.id, Frame: big.Append(nil)})
		n.b.pass(deaf, "x", &wire.Relay{Session: r.id, Frame: warm.Append(nil)}) // behind frames: dropped, and no harm
		if sent++; sent > 64 {
			t.Fatal("a queue that nobody reads from kept taking frames")
		}
	}
	if _, why, err := ended(); sent < 8 || why != wire.WhyLost || !strings.Contains(err, wire.ErrSessionLost) || c.Err() != nil {
		t.Fatalf("after %d frames of 6 MB: the session ended %q (%s); the connection: %v", sent, why, err, c.Err())
	}
	if q := c.Queued(); q < 60<<20 || q > 64<<20 || q%int64(big.Size()) != 0 {
		t.Errorf("%d bytes are queued: not whole frames of %d, so warm frames are among them", q, big.Size())
	}

	// The network's own sessions go on, and one that is told stuck ends as lost.
	s, err := start(n.server("s"), make([]int32, 400), 4)
	if err != nil {
		t.Fatal(err)
	}
	n.b.stuck(s.id, "b", "a")
	if err := s.read(5); err != nil || s.end.Why != wire.WhyLost || !strings.Contains(s.end.Err, wire.ErrSessionLost) {
		t.Fatalf("a session whose frame found no room: ended %+v, %v", s.end, err)
	}
	other := generate(t, n.server("t"), []int32{5}, 2) // the consumers are still there
	if !slices.Equal(other.ids(), echo(5, 2)) {
		t.Errorf("a session after it: %v", other.ids())
	}
}

// looks has the consumer, a head, guess up to n tokens from the session's own tokens after a run of least of them that
// stood before, and for a second window too after a run of sure.
func looks(n, least, sure int) consumerOpt {
	return func(s *setup) { s.cfg.Lookup, s.cfg.LookupMin, s.cfg.LookupSure = n, least, sure }
}

// spec has the consumer run windows ahead, and send them when it is a head.
func spec(s *setup) { s.cfg.DraftAhead = 1 }

// On a ring whose every stage keeps a state to go back to, a head sends the guesses it looks up beyond one window as
// a second window right behind the first, and the stages before it run that one before the first has been round.
// Whatever is guessed, the session gives the tokens of a ring that sends one token a trip: with stages that fold every
// row they run into what they hand on, a row that ran a wrong guess would show in every token after it. Kept, at its
// end or in the middle of an answer, the session's stages are all where its tokens end, and it goes on from there as
// the plain one does. One stage that keeps no such state means no window ahead on the path.
func TestWindowsAhead(t *testing.T) {
	prompt := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
	const maxNew = 60
	type ring struct {
		srv    *rpc.Client
		stages [3]*proc
	}
	build := func(memory bool, each [3][]consumerOpt) (r ring) {
		n := newNetwork(t, func(c *Config) { c.Pass = 4 })
		for i, name := range []string{"a", "b", "c"} {
			opts := []consumerOpt{windows(8), slow(time.Millisecond)}
			if memory {
				opts = append(opts, keeps(2))
			}
			r.stages[i] = n.startConsumer(name, 8*i, 8*i+8, append(opts, each[i]...)...)
		}
		n.awaitComplete(true)
		r.srv = n.server("s")
		return r
	}
	saved := func(r ring) (saves, restores [3]int32) {
		for i, p := range r.stages {
			saves[i], restores[i] = p.eng.saves.Load(), p.eng.restores.Load()
		}
		return
	}
	// ahead counts the passes that reached the first stage before the head had handed the pass before them on: the
	// windows that ran ahead. The consumers share this process's clock, and the records come in the head's order.
	ahead := func(s *session) (n int) {
		handed := map[int]int64{} // by where a pass ends: when the head handed it on
		for _, tk := range s.got[1:] {
			for _, h := range tk.Hops {
				switch h.Index {
				case 0:
					if at, ok := handed[h.Pos]; ok && h.Recv < at {
						n++
					}
				case 2:
					handed[h.Pos+h.T] = h.Send
				}
			}
		}
		return n
	}
	look, all := []consumerOpt{looks(7, 1, 1)}, []consumerOpt{spec}
	for _, memory := range []bool{true, false} {
		plain := build(memory, [3][]consumerOpt{})
		p := runOut(t, plain.srv, 1, 0, prompt, nil, maxNew)
		want := p.ids()
		end := len(prompt) + maxNew - 1
		var then []int32
		rest := []int32{want[maxNew-1], 7, 7, 2}
		if memory {
			if rep, err := p.keep(); err != nil || rep.End != end {
				t.Fatalf("kept without guesses: %+v, %v", rep, err)
			}
			then = runOut(t, plain.srv, 1, end, rest, nil, 3).ids()
		}
		for _, c := range []struct {
			name   string
			each   [3][]consumerOpt
			aheads bool
		}{
			{"lookup, no window ahead", [3][]consumerOpt{nil, nil, look}, false},
			{"windows ahead", [3][]consumerOpt{all, all, append(look, spec)}, true},
			{"a middle stage that keeps no state for them", [3][]consumerOpt{all, nil, append(look, spec)}, false},
			{"a head that sends none", [3][]consumerOpt{all, all, look}, false},
		} {
			r := build(memory, c.each)
			s := runOut(t, r.srv, 1, 0, prompt, nil, maxNew)
			if !slices.Equal(s.ids(), want) {
				t.Errorf("memory %v, %s: tokens %v, without guesses %v", memory, c.name, s.ids(), want)
			}
			saves, restores := saved(r)
			n := ahead(s)
			t.Logf("memory %v, %s: %d passes ran ahead; states saved %v, put back %v", memory, c.name, n, saves, restores)
			switch {
			case !c.aheads && (n != 0 || saves != [3]int32{} || restores != [3]int32{}):
				t.Errorf("memory %v, %s: %d passes ran ahead, states saved %v and put back %v, want none", memory, c.name, n, saves, restores)
			case c.aheads && (saves[0] == 0 || saves[0] != saves[1] || saves[2] != 0 || restores[2] != 0):
				t.Errorf("memory %v, %s: states saved %v and put back %v: want one for each window ahead at the stages before the head, and none at the head", memory, c.name, saves, restores)
			case c.aheads && memory && restores[0]+restores[1] == 0:
				t.Errorf("memory %v, %s: no state was ever put back, so no window before a window ahead was wrong: the test covers nothing of that", memory, c.name)
			case c.aheads && !memory && (n == 0 || restores != [3]int32{}):
				// Without memory the ring's tokens soon repeat, so every guess is right: the head has the rows of
				// the windows it sent ahead, whose records show them at the first stage before the window before
				// them had been round.
				t.Errorf("memory %v, %s: %d passes ran ahead by the records, and states were put back %v: want some and none", memory, c.name, n, restores)
			}
			if !memory {
				continue
			}
			if rep, err := s.keep(); err != nil || rep.End != end {
				t.Fatalf("%s: kept: %+v, %v; its tokens end at %d", c.name, rep, err, end)
			}
			cont := runOut(t, r.srv, 1, end, rest, nil, 3)
			if !slices.Equal(cont.ids(), then) {
				t.Errorf("%s: continued from its end: %v, without guesses: %v", c.name, cont.ids(), then)
			}
			cont.free() // a head guesses only while its consumer is a stage of one session, where its engine mixes no windows
			if !c.aheads {
				continue
			}
			// Kept in the middle of an answer, with windows under way: every stage is where the tokens end, and the
			// session goes on from there with the tokens that follow in the plain run. Only a stop that meets a step
			// of a single token, which no stage can take back, may leave the stages apart, as ever.
			kept := 0
			for id := uint64(2); id < 14; id++ {
				s, err := runAt(r.srv, id, 0, prompt, nil, maxNew)
				if err == nil {
					err = s.read(3 + 3*int(id))
				}
				if err != nil {
					t.Fatal(err)
				}
				rep, err := s.keep()
				if err != nil {
					if !strings.Contains(err.Error(), "keep nothing that all of them can continue from") {
						t.Fatalf("%s: kept after %d tokens: %v", c.name, len(s.got), err)
					}
					continue
				}
				if rep.End < len(prompt) || rep.End > end {
					t.Fatalf("%s: kept after %d tokens at %d", c.name, len(s.got), rep.End)
				}
				kept++
				at := rep.End - len(prompt) // the token that goes there is the last one its head reported
				more := runOut(t, r.srv, id, rep.End, want[at:at+1], nil, 4)
				if at+5 <= maxNew && !slices.Equal(more.ids(), want[at+1:at+5]) {
					t.Errorf("%s: kept at %d and continued: %v, want %v", c.name, rep.End, more.ids(), want[at+1:at+5])
				}
				more.free()
			}
			if kept < 6 {
				t.Errorf("%s: of 12 sessions stopped in the middle of an answer %d were kept where their tokens end", c.name, kept)
			}
		}
	}
	// Some windows wrong and some right in one answer: the ring's tokens come to 63 and stay there, and the prompt
	// holds a 63 before other tokens, so the first guesses from it are wrong, a state comes back for the window that
	// was sent behind them, and from then on the answer repeats itself and the windows ahead are right.
	prompt = []int32{63, 9, 8, 7, 6, 5, 4, 3, 2, 1}
	want := runOut(t, build(false, [3][]consumerOpt{}).srv, 1, 0, prompt, nil, maxNew).ids()
	r := build(false, [3][]consumerOpt{all, all, append(look, spec)})
	s := runOut(t, r.srv, 1, 0, prompt, nil, maxNew)
	saves, restores := saved(r)
	if n := ahead(s); !slices.Equal(s.ids(), want) || n == 0 || restores[0] == 0 || restores[0] != restores[1] || saves[0] <= restores[0] {
		t.Errorf("wrong guesses, then right ones: %d passes ran ahead by the records, states saved %v and put back %v; tokens %v, want %v", n, saves, restores,
			s.ids(), want)
	}
}
