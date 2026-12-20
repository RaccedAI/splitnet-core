package bridge

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"path/filepath"
	"strings"
	"testing"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

// A run asks for a prefix mark past its start, before its end and apart from its marks, or for a copy of another
// session at a position, with no prefix of its own.
func TestValidateFork(t *testing.T) {
	ok := wire.RunArgs{Session: 5, Tokens: make([]int32, 10), Sampling: wire.Sampling{MaxNew: 1}}
	for _, c := range []struct {
		name string
		mod  func(a *wire.RunArgs)
		err  bool
	}{
		{"a prefix", func(a *wire.RunArgs) { a.Prefix = 4 }, false},
		{"a prefix at the last token", func(a *wire.RunArgs) { a.Prefix = 9 }, false},
		{"a prefix after the start of a continue", func(a *wire.RunArgs) { a.At, a.Prefix = 4, 5 }, false},
		{"a prefix at the start", func(a *wire.RunArgs) { a.At, a.Prefix = 4, 4 }, true},
		{"a prefix at the end", func(a *wire.RunArgs) { a.Prefix = 10 }, true},
		{"a negative prefix", func(a *wire.RunArgs) { a.Prefix = -1 }, true},
		{"a prefix that is a mark", func(a *wire.RunArgs) { a.Marks, a.Prefix = []int{4}, 4 }, true},
		{"a prefix beside a mark", func(a *wire.RunArgs) { a.Marks, a.Prefix = []int{4}, 3 }, false},
		{"a copy", func(a *wire.RunArgs) { a.At, a.From = 4, 6 }, false},
		{"a copy with marks", func(a *wire.RunArgs) { a.At, a.From, a.Marks = 4, 6, []int{7} }, false},
		{"a copy from the start", func(a *wire.RunArgs) { a.From = 6 }, true},
		{"a copy of itself", func(a *wire.RunArgs) { a.At, a.From = 4, 5 }, true},
		{"a copy with a prefix", func(a *wire.RunArgs) { a.At, a.From, a.Prefix = 4, 6, 6 }, true},
	} {
		a := ok
		c.mod(&a)
		if err := validateRun(&a); (err != nil) != c.err {
			t.Errorf("%s: %v", c.name, err)
		}
	}
}

// The stages' answers to Keep give a prefix when they all hold it at one position, else none.
func TestKeepReplyPrefix(t *testing.T) {
	a, b, c := &node{id: "a"}, &node{id: "b"}, &node{id: "c"}
	for _, tc := range []struct {
		name string
		at   [3]int
		want int
	}{
		{"all", [3]int{7, 7, 7}, 7},
		{"one without", [3]int{7, 0, 7}, 0},
		{"two places", [3]int{7, 7, 8}, 0},
		{"none", [3]int{}, 0},
		{"a stage that cannot say", [3]int{-1, -1, -1}, 0},
	} {
		got := keepReply(map[*node]wire.Kept{a: {Pos: 9, Prefix: tc.at[0]}, b: {Pos: 9, Prefix: tc.at[1]}, c: {Pos: 9, Prefix: tc.at[2]}})
		if got.Prefix != tc.want || got.End != 9 {
			t.Errorf("%s: %+v, want prefix %d", tc.name, got, tc.want)
		}
	}
}

// forkTest is a bridge with a session in its table, on nodes that have no connections: a copy that the bridge refuses
// before it assigns anything.
func forkTest(t *testing.T, fork ...bool) (b *Bridge, src *run, path []*node) {
	t.Helper()
	_, key, _ := ed25519.GenerateKey(rand.Reader)
	b, err := New(Config{Key: key, Authorized: auth.NewAuthorized(filepath.Join(t.TempDir(), "authorized_keys"))})
	if err != nil {
		t.Fatal(err)
	}
	for i, f := range fork {
		path = append(path, &node{id: string(rune('a' + i)), info: wire.Info{Fork: f, Keep: 1}})
	}
	src = &run{id: 10, owner: 1, path: path, kept: true, prefix: 6, wake: make(chan struct{})}
	b.sessions.m[10] = src
	return b, src, path
}

func copyArgs(session, from uint64, at int) wire.RunArgs {
	return wire.RunArgs{Session: session, From: from, At: at, Tokens: []int32{1, 2}, Sampling: wire.Sampling{MaxNew: 1}}
}

// A copy needs a source of the same owner that is kept or running and has its prefix mark where the copy starts, on
// stages that all copy; and a number that is free. Refused, it leaves the source and its nodes as they were.
func TestForkRefused(t *testing.T) {
	for _, c := range []struct {
		name  string
		forks []bool
		mod   func(b *Bridge, src *run, path []*node)
		args  wire.RunArgs
		owner uint64
		want  string
	}{
		{"unknown source", []bool{true, true}, nil, copyArgs(11, 99, 6), 1, "unknown session 63"},
		{"another owner", []bool{true, true}, nil, copyArgs(11, 10, 6), 2, "unknown session a"},
		{"another position", []bool{true, true}, nil, copyArgs(11, 10, 5), 1, "prefix mark at 6"},
		{"no prefix mark", []bool{true, true}, func(_ *Bridge, src *run, _ []*node) { src.prefix = 0 }, copyArgs(11, 10, 6), 1, "prefix mark at 0"},
		{"a stage that does not copy", []bool{true, false}, nil, copyArgs(11, 10, 6), 1, "copies no sessions"},
		{"a stage that left", []bool{true, true}, func(_ *Bridge, _ *run, path []*node) { path[1].dead.Store(true) }, copyArgs(11, 10, 6), 1, "left"},
		{"a source torn down", []bool{true, true}, func(_ *Bridge, src *run, _ []*node) { src.down = true }, copyArgs(11, 10, 6), 1, "neither running nor kept"},
		{"a source that is over", []bool{true, true}, func(_ *Bridge, src *run, _ []*node) { src.kept = false }, copyArgs(11, 10, 6), 1, "neither running nor kept"},
		{"a number in use", []bool{true, true}, func(b *Bridge, _ *run, _ []*node) { b.sessions.m[11] = &run{id: 11} }, copyArgs(11, 10, 6), 1, "exists"},
	} {
		b, src, path := forkTest(t, c.forks...)
		if c.mod != nil {
			c.mod(b, src, path)
		}
		before := src.polled
		_, err := b.start(context.Background(), c.owner, c.args)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want an error with %q", c.name, err, c.want)
		}
		if !src.polled.Equal(before) || len(b.sessions.m) < 1 || b.sessions.m[10] != src || b.sessions.m[11] != nil && c.want != "exists" {
			t.Errorf("%s: the refusal changed the table or the source", c.name)
		}
		for _, n := range path {
			if n.sessions.Load() != 0 {
				t.Errorf("%s: node %s counts %d sessions", c.name, n.id, n.sessions.Load())
			}
		}
	}
}

// A copy onto a path with a stage at its session limit is refused before any stage hears of it: one that has room would
// evict kept sessions for a copy that comes to nothing. The source stays one.
func TestForkNoRoom(t *testing.T) {
	b, src, path := forkTest(t, true, true)
	path[1].info.MaxSessions = 1
	path[1].sessions.Store(1)
	_, err := b.start(context.Background(), 1, copyArgs(11, 10, 6))
	if err == nil || !strings.HasPrefix(err.Error(), wire.ErrBusy) || strings.Contains(err.Error(), wire.ErrNoSource) {
		t.Errorf("a copy onto a full path: %v, want %q", err, wire.ErrBusy)
	}
	if path[0].sessions.Load() != 0 || path[1].sessions.Load() != 1 || len(b.sessions.m) != 1 || src.prefix != 6 {
		t.Errorf("the refusal left %d and %d sessions on the path, %d in the table, the prefix at %d", path[0].sessions.Load(), path[1].sessions.Load(),
			len(b.sessions.m), src.prefix)
	}
}

// A bridge's own consumers are sources of the sessions of the peer that runs them, running or kept, and of no other's.
func TestEdgesSource(t *testing.T) {
	e := &edges{m: map[uint64]*sessEdges{}}
	home, other := &peer{fp: "h"}, &peer{fp: "o"}
	n, m := &node{id: "n"}, &node{id: "m"}
	e.learn(1, home, n, "x", "y")
	e.learn(1, home, m, "y", "z")
	e.keep(1, home, m)
	for _, c := range []struct {
		name    string
		session uint64
		home    *peer
		n       *node
		want    bool
	}{
		{"a stage", 1, home, n, true},
		{"a node that keeps its state", 1, home, m, true},
		{"another peer's claim", 1, other, n, false},
		{"this bridge's own claim", 1, nil, n, false},
		{"no session", 2, home, n, false},
		{"a node that is no stage", 1, home, &node{id: "q"}, false},
	} {
		if got := e.source(c.session, c.home, c.n); got != c.want {
			t.Errorf("%s: %v", c.name, got)
		}
	}
	e.end(1, home, n)
	if e.source(1, home, n) {
		t.Error("a stage that ended is a source")
	}
}
