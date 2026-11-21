package wire

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net"
	"reflect"
	"sync"
	"testing"
	"time"
)

func TestFrame(t *testing.T) {
	x := []float32{1.5, -2, 3e-9, 0}
	f := Frame{Kind: KindHidden, Last: true, Session: 0xfedcba9876543210, Pos: 300, T: 2, Payload: Floats(x),
		Hops: []HopRec{{Stage: 0, Pos: 300, T: 2, In: 8, Out: 16, Recv: 1, Start: 2, Send: 3}, {Stage: 1, Direct: true, Pos: 300, T: 2, In: 16, Out: 16, Recv: -4, Start: 5, Send: 1 << 62}}}
	b := f.Append(nil)
	if len(b) != f.Size() {
		t.Fatalf("%d bytes, Size says %d", len(b), f.Size())
	}
	got, err := ParseFrame(b)
	if err != nil || !reflect.DeepEqual(got, f) || !reflect.DeepEqual(FloatsOf(got.Payload), x) {
		t.Fatalf("round trip: %+v, %v", got, err)
	}
	ids := []int32{0, 7, 248319}
	if got := TokensOf(Tokens(ids)); !reflect.DeepEqual(got, ids) {
		t.Fatalf("token ids came back as %v", got)
	}
	next := Frame{Kind: KindNext, Session: 1, Pos: 128}
	if got, err := ParseFrame(next.Append(nil)); err != nil || got.Kind != KindNext || got.Pos != 128 || len(got.Payload) != 0 || got.Hops != nil {
		t.Fatalf("a frame without payload: %+v, %v", got, err)
	}
	// A prompt comes as one frame of tokens, however many passes it will take; nothing else may have that many rows.
	prompt := Frame{Kind: KindTokens, Session: 1, T: MaxTokens, Payload: Tokens(make([]int32, MaxTokens))}
	if got, err := ParseFrame(prompt.Append(nil)); err != nil || got.T != MaxTokens {
		t.Fatalf("a prompt of %d tokens: %v", MaxTokens, err)
	}
	prompt.T++
	if _, err := ParseFrame(prompt.Append(nil)); err == nil {
		t.Error("a frame of more tokens than a session may be fed was taken")
	}
	// anything that is not exactly one frame is refused
	bad := map[string][]byte{
		"short":           b[:20],
		"truncated":       b[:len(b)-1],
		"trailing":        append(bytes.Clone(b), 0),
		"another version": append([]byte{2}, b[1:]...),
		"unknown kind":    append([]byte{1, 9}, b[2:]...),
		"unknown flag":    append([]byte{1, 1, 0, 2}, b[4:]...),
	}
	rows := bytes.Clone(b)
	le.PutUint32(rows[16:], MaxT+1)
	bad["too many rows"] = rows
	hops := bytes.Clone(b)
	le.PutUint16(hops[24:], MaxHops+1)
	bad["too many hops"] = hops
	for name, x := range bad {
		if _, err := ParseFrame(x); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
}

// pair is two connected ends, each serving with its own handler.
func pair(t *testing.T, a, b func(*Conn, *Msg)) (*Conn, *Conn) {
	t.Helper()
	ca, cb := net.Pipe()
	x, y := NewConn(ca), NewConn(cb)
	go x.Serve(func(m *Msg) { a(x, m) })
	go y.Serve(func(m *Msg) { b(y, m) })
	t.Cleanup(func() { x.Close(nil); y.Close(nil) })
	return x, y
}

func TestConn(t *testing.T) {
	var mu sync.Mutex
	var seen []uint64
	handled := 0
	x, y := pair(t, func(*Conn, *Msg) {}, func(c *Conn, m *Msg) {
		mu.Lock()
		handled++
		mu.Unlock()
		switch {
		case m.Hello != nil:
			c.Reply(m, &Msg{Welcome: &Welcome{Node: "n1"}}, nil)
		case m.Manifest != nil:
			c.Reply(m, nil, errors.New("no files here"))
		case m.End != nil:
			mu.Lock()
			seen = append(seen, m.End.Session)
			mu.Unlock()
		}
	})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	r, err := x.Call(ctx, &Msg{Hello: &Hello{Proto: Proto}})
	if err != nil || r.Welcome == nil || r.Welcome.Node != "n1" {
		t.Fatalf("call: %+v, %v", r, err)
	}
	var re RemoteError
	if _, err := x.Call(ctx, &Msg{Manifest: &ManifestCall{}}); !errors.As(err, &re) || re != "no files here" {
		t.Fatalf("a call answered with an error: %v", err)
	}
	// a probe is answered by the other end's Serve itself: no handler sees it
	mu.Lock()
	before := handled
	mu.Unlock()
	if d, err := x.Ping(ctx); err != nil || d <= 0 {
		t.Fatalf("a probe: %v, %v", d, err)
	}
	mu.Lock()
	if handled != before {
		t.Errorf("the probe reached the handler")
	}
	mu.Unlock()
	// one-way messages arrive in the order they were sent, a large frame among them
	frame := bytes.Repeat([]byte{7}, 5<<20)
	for i := range uint64(50) {
		if i == 25 {
			if !x.Send(&Msg{To: "n2", Relay: &Relay{Session: 9, Frame: frame}}) {
				t.Fatal("send")
			}
		}
		if !x.Send(&Msg{End: &End{Session: i}}) {
			t.Fatal("send")
		}
	}
	for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(time.Millisecond) {
		mu.Lock()
		n := len(seen)
		mu.Unlock()
		if n == 50 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("%d of 50 messages arrived", n)
		}
	}
	for i, s := range seen {
		if s != uint64(i) {
			t.Fatalf("message %d is %d: out of order", i, s)
		}
	}
	// a call whose connection dies fails with why, and so does everything after
	y.Close(errors.New("gone"))
	if _, err := x.Call(ctx, &Msg{Hello: &Hello{}}); err == nil {
		t.Fatal("a call on a dead connection: want an error")
	}
	if x.Send(&Msg{End: &End{}}) || x.Err() == nil {
		t.Fatal("a send on a dead connection must fail")
	}
}

// An end that knows no probes (an older binary drops what it does not know) never answers one: the probe ends with
// its deadline, and the connection stays up.
func TestPingUnanswered(t *testing.T) {
	ca, cb := net.Pipe()
	x := NewConn(ca)
	go x.Serve(func(*Msg) {})
	go io.Copy(io.Discard, cb)
	t.Cleanup(func() { x.Close(nil); cb.Close() })
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if d, err := x.Ping(ctx); !errors.Is(err, context.DeadlineExceeded) || d != 0 {
		t.Fatalf("a probe nobody answers: %v, %v", d, err)
	}
	if x.Err() != nil || !x.Send(&Msg{End: &End{}}) {
		t.Fatalf("the connection after it: %v", x.Err())
	}
}

// A peer that sends more than a message may hold is cut off, and one that does not read is dropped rather than
// waited for.
func TestConnLimits(t *testing.T) {
	x, y := pair(t, func(*Conn, *Msg) {}, func(*Conn, *Msg) {})
	if !x.Send(&Msg{Relay: &Relay{Frame: make([]byte, MaxMsg+8192)}}) {
		t.Fatal("send")
	}
	select {
	case <-y.Done():
	case <-time.After(5 * time.Second):
		t.Fatal("an oversized message did not end the connection")
	}

	ca, cb := net.Pipe() // cb is never read
	defer cb.Close()
	z := NewConn(ca)
	defer z.Close(nil)
	ok := true
	for i := 0; i < 2*queueLen && ok; i++ {
		ok = z.Send(&Msg{End: &End{}})
	}
	if ok || !errors.Is(z.Err(), ErrOverflow) {
		t.Fatalf("a peer that never reads: sends kept succeeding (%v)", z.Err())
	}

	ca, cb = net.Pipe()
	defer cb.Close()
	z = NewConn(ca)
	defer z.Close(nil)
	big := make([]byte, 30<<20)
	z.Send(&Msg{Data: &ReadReply{Data: big}})
	z.Send(&Msg{Data: &ReadReply{Data: big}})
	if z.Send(&Msg{Data: &ReadReply{Data: big}}) || !errors.Is(z.Err(), ErrOverflow) {
		t.Fatal("90 MiB queued for a peer that never reads: want an overflow")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	ca, cb = net.Pipe()
	defer cb.Close()
	z = NewConn(ca)
	defer z.Close(nil)
	z.Send(&Msg{Data: &ReadReply{Data: big}})
	z.Send(&Msg{Data: &ReadReply{Data: big}})
	if err := z.SendWait(ctx, &Msg{Data: &ReadReply{Data: big}}); !errors.Is(err, context.DeadlineExceeded) || z.Err() != nil {
		t.Fatalf("SendWait on a full queue: %v (connection: %v)", err, z.Err())
	}
}
