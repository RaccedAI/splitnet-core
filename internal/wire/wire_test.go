package wire

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"math/rand"
	"net"
	"reflect"
	"slices"
	"sync"
	"testing"
	"time"
)

func TestFrame(t *testing.T) {
	x := []float32{1.5, -2, 3e-9, 0}
	f := Frame{Kind: KindHidden, Last: true, Session: 0xfedcba9876543210, Run: 0xbeef, Pos: 300, T: 2, Payload: Floats(x),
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
	enc := f // hidden states come in an encoding, and nothing else does
	enc.Enc = EncFP4
	if got, err := ParseFrame(enc.Append(nil)); err != nil || got.Enc != EncFP4 {
		t.Fatalf("a frame of hidden states in an encoding: %+v, %v", got, err)
	}
	turned := f // a head's turn and its window ahead ride in the flags, beside last or without it
	for _, c := range []struct {
		turn        uint8
		ahead, last bool
	}{{1, false, true}, {MaxTurn - 1, true, false}, {37, true, true}, {0, true, false}} {
		turned.Turn, turned.Ahead, turned.Last = c.turn, c.ahead, c.last
		if got, err := ParseFrame(turned.Append(nil)); err != nil || !reflect.DeepEqual(got, turned) {
			t.Fatalf("a frame of turn %d (ahead %v, last %v): %+v, %v", c.turn, c.ahead, c.last, got, err)
		}
	}
	tok := Frame{Kind: KindTokens, Enc: EncDeflate, Session: 1, T: 1, Payload: Tokens([]int32{5})}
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
		"short":            b[:20],
		"truncated":        b[:len(b)-1],
		"trailing":         append(bytes.Clone(b), 0),
		"another version":  append([]byte{2}, b[1:]...),
		"unknown kind":     append([]byte{1, 9}, b[2:]...),
		"unknown encoding": append([]byte{1, 1, EncFP4 + 1}, b[3:]...),
		"encoded tokens":   tok.Append(nil),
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
	return pairOf(t, NewConn, a, b)
}

// pairOf is pair with the ends that wrap makes: NewConn's, or NewJSONConn's.
func pairOf(t *testing.T, wrap func(net.Conn) *Conn, a, b func(*Conn, *Msg)) (*Conn, *Conn) {
	t.Helper()
	ca, cb := net.Pipe()
	x, y := wrap(ca), wrap(cb)
	go x.Serve(func(m *Msg) { a(x, m) })
	go y.Serve(func(m *Msg) { b(y, m) })
	t.Cleanup(func() { x.Close(nil); y.Close(nil) })
	return x, y
}

// A connection does the same whichever way its messages are written.
func TestConn(t *testing.T) {
	t.Run("gob", func(t *testing.T) { testConn(t, NewConn) })
	t.Run("json", func(t *testing.T) { testConn(t, NewJSONConn) })
}

// What a browser reads and writes: a message without what it does not set, a session's number and a seed as strings
// of digits, since they do not fit a number of JavaScript's, and a frame as base64.
func TestJSON(t *testing.T) {
	const big = 1<<63 | 12345 // far above 2^53
	for want, v := range map[string]any{
		`{"Ping":true}`:        &Msg{Ping: true},
		`{"Re":7,"Ping":true}`: &Msg{Re: 7, Ping: true},
		`{"To":"n2","Relay":{"Session":"9223372036854788153","Frame":"AQID"}}`: &Msg{To: "n2", Relay: &Relay{Session: big, Frame: []byte{1, 2, 3}}},
		`{"MoE":{}}`: &Msg{MoE: &MoECall{}},
		`{"Session":"7","Model":"","Tokens":[1],"Temp":0.7,"TopP":0,"TopK":0,"Seed":"-5","Step0":0,"Stop":null,"MaxNew":1,"MaxToken":0,"At":0,"Marks":null}`: RunArgs{Session: 7, Tokens: []int32{1}, Sampling: Sampling{Temp: 0.7, Seed: -5, MaxNew: 1}},
	} {
		if b, err := json.Marshal(v); err != nil || string(b) != want {
			t.Errorf("%+v as JSON: %s, %v; want %s", v, b, err, want)
		}
	}
	var m Msg
	if err := json.Unmarshal([]byte(`{"From":"n1","Assigned":{"Session":"9223372036854788153","Busy":true}}`), &m); err != nil ||
		m.From != "n1" || m.Assigned == nil || m.Assigned.Session != big || !m.Assigned.Busy {
		t.Errorf("a message from JSON: %+v, %v", m, err)
	}
	if err := json.Unmarshal([]byte(`{"Assigned":{"Session":5}}`), &m); err == nil {
		t.Error("a session that is a bare number in a message: want an error")
	}
	for _, in := range []string{`"9223372036854788153"`, `9223372036854788153`} {
		var id SessionID
		if err := json.Unmarshal([]byte(in), &id); err != nil || id != big {
			t.Errorf("the session %s as a call's argument: %d, %v", in, id, err)
		}
	}
	if err := json.Unmarshal([]byte(`"seven"`), new(SessionID)); err == nil {
		t.Error("a session that is no number: want an error")
	}
}

func testConn(t *testing.T, wrap func(net.Conn) *Conn) {
	var mu sync.Mutex
	var seen []uint64
	handled := 0
	x, y := pairOf(t, wrap, func(*Conn, *Msg) {}, func(c *Conn, m *Msg) {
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
	// What can be lost is dropped where there is no room for it, and the connection stays.
	if z.Offer(&Msg{Data: &ReadReply{Data: big}}) || z.Err() != nil || !z.Offer(&Msg{End: &End{}}) {
		t.Fatalf("Offer on a full queue: the connection: %v", z.Err())
	}
	// A message that goes alone waits while a large one is queued, however much room there is, and goes at once
	// behind small ones, however many of them wait: three frames of a step's rows are more than a direct link's
	// message, and on a slow connection as many wait at any moment for as long as other sessions answer.
	ca, cb = net.Pipe()
	defer cb.Close()
	z = NewConn(ca)
	defer z.Close(nil)
	small, large := &Msg{Data: &ReadReply{Data: make([]byte, 48<<10)}}, &Msg{Data: &ReadReply{Data: make([]byte, 1<<20)}}
	z.Send(small) // with the writer, which nobody reads from
	z.Send(small)
	z.Send(small)
	ctx1, cancel1 := context.WithTimeout(context.Background(), time.Second)
	defer cancel1()
	if err := z.SendAlone(ctx1, large); err != nil {
		t.Fatalf("SendAlone behind small messages: %v", err)
	}
	ctx2, cancel2 := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel2()
	if err := z.SendAlone(ctx2, large); !errors.Is(err, context.DeadlineExceeded) || z.Err() != nil {
		t.Fatalf("SendAlone behind a large message: %v (connection: %v)", err, z.Err())
	}
}

func abs32(v float32) float32 { return float32(math.Abs(float64(v))) }

func gauss(r *rand.Rand, n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(r.NormFloat64())
	}
	return x
}

// Hidden states come back from the raw and the deflated encoding bit for bit, whatever they are, and from FP4 to
// within a sixth of the largest value of their block, with the largest of their row as they were: one huge value costs
// the others nothing. What is not exactly the rows it should be is refused, and no bytes make the decoder fail or give
// what is not a number.
func TestHidden(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	const w, rows = 1024, 3
	x := gauss(r, rows*w)
	copy(x, []float32{0, float32(math.Copysign(0, -1)), math.MaxFloat32, -math.SmallestNonzeroFloat32, float32(math.Inf(1)),
		float32(math.Inf(-1)), math.Float32frombits(0x7fc00001), math.Float32frombits(0xffffffff)})
	for _, enc := range []uint8{EncRaw, EncDeflate} {
		used, b := Hidden(enc, x, w)
		got := HiddenOf(used, b, rows, w)
		if used != enc || !slices.EqualFunc(got, x, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
			t.Fatalf("encoding %d: sent as %d in %d bytes, and not the same bits came back", enc, used, len(b))
		}
		if enc == EncDeflate && len(b) > 4*len(x)*9/10 {
			t.Errorf("%d floats deflate to %d bytes", len(x), len(b))
		}
	}
	noise := make([]float32, w) // floats of random bits do not deflate, and go raw
	for i := range noise {
		noise[i] = math.Float32frombits(r.Uint32())
	}
	if used, b := Hidden(EncDeflate, noise, w); used != EncRaw || len(b) != 4*w {
		t.Errorf("floats of random bits went as encoding %d in %d bytes", used, len(b))
	}

	x = gauss(r, rows*w)
	x[w+7], x[3], x[2*w+9] = 1000, float32(math.NaN()), float32(math.Inf(-1))
	used, f := Hidden(EncFP4, x, w)
	got := HiddenOf(used, f, rows, w)
	if used != EncFP4 || len(f) != rows*fp4Len(w) || fp4Len(w) != 608 || got == nil {
		t.Fatalf("FP4: %d rows of %d went as encoding %d in %d bytes (a row is %d), decoded: %v", rows, w, used, len(f), fp4Len(w), got != nil)
	}
	x[3], x[2*w+9] = 0, 0 // what goes for them
	for row := range rows {
		in, out := x[row*w:(row+1)*w], got[row*w:(row+1)*w]
		order := make([]int, w)
		for i := range order {
			order[i] = i
		}
		slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(abs32(in[b]), abs32(in[a])) })
		exact := map[int]bool{}
		for _, i := range order[:w/fp4Exact] {
			if exact[i] = true; out[i] != in[i] {
				t.Errorf("row %d: value %d, one of its largest, went in as %g and came back as %g", row, i, in[i], out[i])
			}
		}
		for o := 0; o < w; o += fp4Block {
			var m float32
			for i := o; i < o+fp4Block; i++ {
				if !exact[i] {
					m = max(m, abs32(in[i]))
				}
			}
			for i := o; i < o+fp4Block; i++ {
				if !exact[i] && abs32(out[i]-in[i]) > m/6*1.001 {
					t.Errorf("row %d: value %d went in as %g and came back as %g, in a block of at most %g", row, i, in[i], out[i], m)
				}
			}
		}
	}
	// The format, pinned: a scale of 1 (0x3f80), then 1, -0.5, 0.25 (halfway to the first level: down) and the top level.
	if _, b := Hidden(EncFP4, []float32{1, -0.5, 0.25, 6}, 4); !bytes.Equal(b, []byte{0x80, 0x3f, 0x92, 0x70}) ||
		!slices.Equal(HiddenOf(EncFP4, b, 1, 4), []float32{1, -0.5, 0, 6}) {
		t.Errorf("1, -0.5, 0.25, 6 in FP4: % x, back as %v", b, HiddenOf(EncFP4, b, 1, 4))
	}
	if _, b := Hidden(EncFP4, make([]float32, 64), 64); !bytes.Equal(b, make([]byte, 36)) || !slices.Equal(HiddenOf(EncFP4, b, 1, 64), make([]float32, 64)) {
		t.Errorf("64 zeros in FP4: % x", b)
	}

	_, raw := Hidden(EncRaw, x, w)
	_, z := Hidden(EncDeflate, x, w)
	patch := func(at int, v uint32) []byte {
		b := bytes.Clone(f)
		le.PutUint32(b[at:], v)
		return b
	}
	scale := 8 * (w / fp4Exact) // where the first scale of a row is, after its exact values
	for name, c := range map[string]struct {
		enc  uint8
		b    []byte
		rows int
	}{
		"raw, a byte short":                     {EncRaw, raw[:len(raw)-1], rows},
		"raw, as a row more":                    {EncRaw, raw, rows + 1},
		"FP4, a byte short":                     {EncFP4, f[:len(f)-1], rows},
		"FP4, a byte more":                      {EncFP4, append(bytes.Clone(f), 0), rows},
		"FP4, a scale past the largest":         {EncFP4, patch(scale, uint32(fp4MaxScale+1)|uint32(f[scale+2])<<16|uint32(f[scale+3])<<24), rows},
		"FP4, an exact value outside its row":   {EncFP4, patch(0, w), rows},
		"FP4, an exact value that is no number": {EncFP4, patch(4, 0x7fc00000), rows},
		"deflate, cut short":                    {EncDeflate, z[:len(z)-1], rows},
		"deflate, a byte more":                  {EncDeflate, append(bytes.Clone(z), 0), rows},
		"deflate, as a row fewer":               {EncDeflate, z, rows - 1},
		"deflate, as a row more":                {EncDeflate, z, rows + 1},
		"deflate that is none":                  {EncDeflate, raw, rows},
		"an unknown encoding":                   {EncFP4 + 1, raw, rows},
		"no rows":                               {EncRaw, nil, 0},
		"more rows than a frame holds":          {EncDeflate, z, MaxFrame/4/w + 1},
	} {
		if HiddenOf(c.enc, c.b, c.rows, w) != nil {
			t.Errorf("%s: taken", name)
		}
	}
	if HiddenOf(EncRaw, nil, 1, 0) != nil {
		t.Error("rows of no width: taken")
	}
	// A frame holds more rows in FP4 than raw, and a stage takes as many as it holds: of Flash-Next's 10240 floats a
	// token 1379 against 204.
	const wide = 10240
	if fp, raw := MaxRows(EncFP4, wide), MaxRows(EncRaw, wide); fp != 1379 || raw != 204 || MaxRows(EncDeflate, wide) != raw {
		t.Errorf("a frame holds %d rows of %d floats in FP4 and %d raw", fp, wide, raw)
	}
	zeros := make([]byte, (MaxRows(EncFP4, wide)+1)*fp4Len(wide)) // rows of zeros, in FP4
	if n := MaxRows(EncRaw, wide) + 1; HiddenOf(EncFP4, zeros[:n*fp4Len(wide)], n, wide) == nil {
		t.Error("FP4, a row more than a frame holds raw: refused")
	}
	if HiddenOf(EncFP4, zeros, len(zeros)/fp4Len(wide), wide) != nil {
		t.Error("FP4, a row more than a frame holds: taken")
	}
	finite := func(what string, x []float32) (decoded bool) {
		for _, v := range x {
			if v-v != 0 {
				t.Fatalf("%s decode to %g", what, v)
			}
		}
		return x != nil
	}
	if !finite("the largest scales", HiddenOf(EncFP4, bytes.Repeat([]byte{fp4MaxScale & 0xff, fp4MaxScale >> 8, 0xff, 0xff}, 2), 2, 4)) {
		t.Error("the largest scale: refused")
	}
	junk, decoded := make([]byte, fp4Len(300)), 0
	for range 10000 {
		r.Read(junk)
		if finite("random bytes", HiddenOf(EncFP4, junk[:fp4Len(64)], 1, 64)) {
			decoded++
		}
		le.PutUint32(junk, uint32(r.Intn(300))) // its one exact value is in the row: the rest decides
		finite("random bytes", HiddenOf(EncFP4, junk, 1, 300))
		HiddenOf(EncDeflate, junk, 1, 300)
	}
	if decoded < 1000 {
		t.Errorf("only %d of 10000 random rows were decoded: the check of their values checked little", decoded)
	}
}

// BenchmarkHidden is a prompt's pass of Flash-Next, 128 tokens of 10240 floats, to and from each encoding.
func BenchmarkHidden(b *testing.B) {
	const rows, w = 128, 10240
	x := gauss(rand.New(rand.NewSource(1)), rows*w)
	for enc, name := range []string{"raw", "deflate", "fp4"} {
		_, p := Hidden(uint8(enc), x, w)
		b.Run(name+"/encode", func(b *testing.B) {
			for b.Loop() {
				Hidden(uint8(enc), x, w)
			}
		})
		b.Run(name+"/decode", func(b *testing.B) {
			for b.Loop() {
				HiddenOf(uint8(enc), p, rows, w)
			}
		})
	}
}
