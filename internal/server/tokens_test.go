package server

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"splitmeshai/internal/wire"
	"splitmeshai/internal/ws"
)

// socket is a token socket of a test server, as the script of a page holds one.
type socket struct {
	t   *testing.T
	c   net.Conn
	dec *json.Decoder
	enc *json.Encoder
}

// tokenMsg is a message of a token socket: a token, the end of a generation, or an error.
type tokenMsg struct {
	Token  *int32     `json:"token"`
	Trace  *traceStep `json:"trace"`
	Finish string     `json:"finish_reason"`
	Usage  usage      `json:"usage"`
	Error  *apiError  `json:"error"`
}

func dialTokens(t *testing.T, url string) *socket {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	c, err := ws.Dial(ctx, "ws"+strings.TrimPrefix(url, "http")+"/v1/tokens", 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	c.SetDeadline(time.Now().Add(30 * time.Second)) // a test that waits for a message that never comes fails
	return &socket{t, c, json.NewDecoder(c), json.NewEncoder(c)}
}

func (s *socket) send(v any) {
	s.t.Helper()
	if err := s.enc.Encode(v); err != nil {
		s.t.Fatal(err)
	}
}

func (s *socket) next() tokenMsg {
	s.t.Helper()
	var m tokenMsg
	if err := s.dec.Decode(&m); err != nil {
		s.t.Fatal(err)
	}
	return m
}

// answer reads a generation to its end: the tokens it gave, and the message that ended it.
func (s *socket) answer() ([]int32, tokenMsg) {
	s.t.Helper()
	var ids []int32
	for {
		m := s.next()
		if m.Token == nil {
			return ids, m
		}
		if m.Trace != nil && m.Trace.Token != *m.Token {
			s.t.Fatalf("token %d with the trace of token %d", *m.Token, m.Trace.Token)
		}
		ids = append(ids, *m.Token)
	}
}

// A client that tokenizes for itself gets the ids the model samples, the stop token too, and then how the generation
// ended. The next request on its socket continues the session the first one left, from the mark the client gave, and
// says so in its usage; the trace comes with the tokens when asked for.
func TestTokens(t *testing.T) {
	fb, s, url := keepTest(t, 8)
	ids1, mark1 := promptOf(t, s, turn1)
	ids2, mark2 := promptOf(t, s, turn2)
	sock := dialTokens(t, url)
	sock.send(map[string]any{"tokens": ids1, "mark": mark1, "temperature": 0, "stop": "there"}) // stop strings are not read
	got, end := sock.answer()
	if want := encode(t, "Hello there.<|im_end|>"); !slices.Equal(got, want) || end.Finish != "stop" || end.Error != nil ||
		end.Usage["prompt_tokens"] != len(ids1) || end.Usage["completion_tokens"] != len(want) || end.Usage["cached_tokens"] != 0 {
		t.Fatalf("the first answer: %v, ended %+v; want %v", got, end, want)
	}
	sock.send(map[string]any{"tokens": ids2, "mark": mark2, "trace": true})
	m := sock.next()
	if m.Token == nil || m.Trace == nil || m.Trace.Cached != mark1 || m.Trace.TokensIn != len(ids2)-mark1 {
		t.Fatalf("the second answer's first message: %+v, trace %+v", m, m.Trace)
	}
	got, end = sock.answer()
	if want := encode(t, "Fine.<|im_end|>"); !slices.Equal(append([]int32{*m.Token}, got...), want) || end.Finish != "stop" ||
		end.Usage["cached_tokens"] != mark1 || end.Usage["prompt_tokens"] != len(ids2) {
		t.Fatalf("the second answer: %v after %d, ended %+v; want %v", got, *m.Token, end, want)
	}
	runs, frees, _ := fb.recorded()
	if len(runs) != 2 || len(frees) != 0 {
		t.Fatalf("%d runs, frees %x", len(runs), frees)
	}
	first, second := runs[0], runs[1]
	if !slices.Equal(first.Tokens, ids1) || !slices.Equal(first.Marks, []int{mark1}) || first.Temp != 0 || len(first.Stop) == 0 {
		t.Errorf("the first run: %d tokens, marks %v, temp %v, stop ids %v", len(first.Tokens), first.Marks, first.Temp, first.Stop)
	}
	if second.Session != first.Session || second.At != mark1 || !slices.Equal(second.Tokens, ids2[mark1:]) || !slices.Equal(second.Marks, []int{mark2}) {
		t.Errorf("the second run: session %x at %d with %d tokens, marks %v", second.Session, second.At, len(second.Tokens), second.Marks)
	}
}

// The next request may arrive after finish_reason and before Keep returns. That is not a disconnect: the completed
// answer is kept, and the next turn continues it.
func TestTokensKeepBeforeNext(t *testing.T) {
	fb, s, url := keepTest(t, 8)
	ids1, mark1 := promptOf(t, s, turn1)
	ids2, mark2 := promptOf(t, s, turn2)
	keeping, release := make(chan struct{}), make(chan struct{})
	var held sync.Once
	fb.mu.Lock()
	fb.onKeep = func(session uint64, r *wire.KeepReply) error {
		fb.mu.Lock()
		for _, a := range fb.runs {
			if a.Session == session {
				r.Marks, r.Prefix = a.Marks, a.Prefix
			}
		}
		fb.mu.Unlock()
		held.Do(func() { close(keeping) })
		select {
		case <-release:
		case <-fb.quit:
		}
		return nil
	}
	fb.mu.Unlock()
	sock := dialTokens(t, url)
	sock.send(map[string]any{"tokens": ids1, "mark": mark1})
	if _, end := sock.answer(); end.Finish != "stop" {
		t.Fatalf("the first answer: %+v", end)
	}
	sock.send(map[string]any{"tokens": ids2, "mark": mark2, "trace": true})
	select {
	case <-keeping:
	case <-time.After(10 * time.Second):
		t.Fatal("the first answer was not kept")
	}
	close(release)
	m := sock.next()
	if m.Token == nil || m.Trace == nil || m.Trace.Cached != mark1 || m.Trace.TokensIn != len(ids2)-mark1 {
		t.Fatalf("the second answer's first message: %+v, trace %+v", m, m.Trace)
	}
	if _, end := sock.answer(); end.Finish != "stop" || end.Usage["cached_tokens"] != mark1 {
		t.Fatalf("the second answer: %+v", end)
	}
	runs, frees, _ := fb.recorded()
	if len(runs) != 2 || runs[1].Session != runs[0].Session || runs[1].At != mark1 || len(frees) != 0 {
		t.Fatalf("runs %+v, frees %x", runs, frees)
	}
}

// max_tokens ends an answer as it does over HTTP, and a request that cannot be served gets an error that leaves the
// socket open for the next one.
func TestTokensRejects(t *testing.T) {
	fb := newFake(t)
	fb.script = encode(t, "One two three four five six.")
	s, ts := newTest(t, fb, nil)
	sock := dialTokens(t, ts.URL)
	for name, c := range map[string]struct {
		req  any
		kind string
		say  string
	}{
		"no tokens":            {map[string]any{"max_tokens": 4}, "invalid_request_error", "empty"},
		"an id past the vocab": {map[string]any{"tokens": []int32{1, s.tk.NumTokens()}}, "invalid_request_error", "vocabulary"},
		"a negative id":        {map[string]any{"tokens": []int32{-1}}, "invalid_request_error", "vocabulary"},
		"a mark past the end":  {map[string]any{"tokens": []int32{1, 2}, "mark": 3}, "invalid_request_error", "mark"},
		"no max_tokens":        {map[string]any{"tokens": []int32{1}, "max_tokens": 0}, "invalid_request_error", "max_tokens"},
		"text for tokens":      {map[string]any{"tokens": "Hello"}, "invalid_request_error", "invalid JSON"},
		"too long a prompt":    {map[string]any{"tokens": make([]int32, 2049)}, "context_length_exceeded", "2049"},
	} {
		sock.send(c.req)
		if m := sock.next(); m.Error == nil || m.Error.Type != c.kind || !strings.Contains(m.Error.Message, c.say) {
			t.Errorf("%s: %+v, error %+v; want a %s that says %q", name, m, m.Error, c.kind, c.say)
		}
	}
	sock.send(map[string]any{"tokens": []int32{1, 2, 3}, "max_tokens": 2})
	got, end := sock.answer()
	if !slices.Equal(got, fb.script[:2]) || end.Finish != "length" || end.Usage["completion_tokens"] != 2 {
		t.Fatalf("after the refusals: %v, ended %+v", got, end)
	}
	if runs, _, _ := fb.recorded(); len(runs) != 1 || runs[0].MaxNew != 2 {
		t.Fatalf("runs: %+v", runs)
	}
}

// What a client says during a generation ends it: a cancel, after which the socket takes the next request; a new
// request, which then runs; and hanging up, which frees the session and the slot. A second generation at once is
// refused while the first holds the only slot.
func TestTokensCancel(t *testing.T) {
	fb := newFake(t)
	fb.script = encode(t, "One two three four five six seven eight nine ten.")
	// The fake gives out one token, and holds every poll after it until release: the poll of a session that was
	// cancelled meanwhile goes on then, to nobody.
	var mu sync.Mutex
	var free atomic.Int32
	gate := make(chan struct{})
	release := func() {
		mu.Lock()
		close(gate)
		gate = make(chan struct{})
		mu.Unlock()
	}
	fb.hook = func(int) error {
		if free.Add(-1) < 0 {
			mu.Lock()
			g := gate
			mu.Unlock()
			<-g
		}
		return nil
	}
	t.Cleanup(release)
	s, ts := newTest(t, fb, func(c *Config) { c.MaxConcurrent, c.Keep = 1, 8 })
	sock := dialTokens(t, ts.URL)
	req := map[string]any{"tokens": []int32{1, 2, 3}}

	free.Store(1)
	sock.send(req)
	if m := sock.next(); m.Token == nil || *m.Token != fb.script[0] {
		t.Fatalf("the first token: %+v", m)
	}
	other := dialTokens(t, ts.URL)
	other.send(req)
	if m := other.next(); m.Error == nil || m.Error.Type != "rate_limited" {
		t.Fatalf("a second generation with one slot: %+v", m)
	}
	sock.send(map[string]any{"cancel": true})
	if m := sock.next(); m.Finish != "cancelled" || m.Usage["completion_tokens"] != 1 {
		t.Fatalf("after a cancel: %+v", m)
	}
	waitFree(t, fb)
	release()

	free.Store(1)
	sock.send(req)
	if m := sock.next(); m.Token == nil {
		t.Fatalf("after the cancel, the next request: %+v", m)
	}
	for free.Load() >= 0 { // until the poll of the one under way is held, or it would take the next one's token
		time.Sleep(time.Millisecond)
	}
	free.Store(1)
	sock.send(map[string]any{"tokens": []int32{4, 5}, "max_tokens": 1}) // in place of the one under way
	if m := sock.next(); m.Finish != "cancelled" {
		t.Fatalf("the generation a new request replaced: %+v", m)
	}
	if got, end := sock.answer(); len(got) != 1 || end.Finish != "length" {
		t.Fatalf("the new request: %v, ended %+v", got, end)
	}
	waitFree(t, fb)
	release()

	free.Store(1)
	sock.send(req)
	if m := sock.next(); m.Token == nil {
		t.Fatalf("the last request: %+v", m)
	}
	sock.c.Close()
	waitFree(t, fb)
	release()
	for start := time.Now(); len(s.sem) != 0 || len(s.sockets) != 1; time.Sleep(time.Millisecond) { // other's is still open
		if time.Since(start) > 10*time.Second {
			t.Fatalf("after the client hung up: %d slots and %d sockets held", len(s.sem), len(s.sockets))
		}
	}
	fb.mu.Lock()
	defer fb.mu.Unlock()
	if len(fb.runs) != 4 || !slices.Equal(fb.keeps, []uint64{fb.runs[2].Session}) || len(fb.frees) != 3 || len(fb.live) != 0 {
		t.Fatalf("only the completed answer should be kept: runs %d, keeps %x, frees %x, live %d", len(fb.runs), fb.keeps, fb.frees, len(fb.live))
	}
}

// Cancellation must finish promptly even if Run has not installed the session yet. A Free sent before then
// would succeed without releasing anything.
func TestTokensCancelDuringRun(t *testing.T) {
	for _, resume := range []bool{false, true} {
		fb, s, url := keepTest(t, 8)
		sock := dialTokens(t, url)
		ids, mark := promptOf(t, s, turn1)
		if resume {
			sock.send(map[string]any{"tokens": ids, "mark": mark})
			if _, end := sock.answer(); end.Finish != "stop" {
				t.Fatal(end)
			}
			ids, _ = promptOf(t, s, turn2)
		}
		started, release := make(chan wire.RunArgs, 1), make(chan struct{})
		fb.mu.Lock()
		fb.onRun = func(_ int, a wire.RunArgs) error {
			started <- a
			select {
			case <-release:
			case <-fb.quit:
			}
			return nil
		}
		fb.mu.Unlock()
		sock.send(map[string]any{"tokens": ids})
		a := <-started
		sock.send(map[string]any{"cancel": true})
		if m := sock.next(); m.Finish != "cancelled" || (a.At > 0) != resume {
			t.Fatalf("continue=%v: at %d, answer %+v", resume, a.At, m)
		}
		if _, frees, _ := fb.recorded(); len(frees) > 0 {
			t.Fatalf("freed before Run returned: %x", frees)
		}
		close(release)
		if freed := waitFree(t, fb); freed != a.Session {
			t.Fatalf("freed %x, want %x", freed, a.Session)
		}
	}
}

// A page of another site may not open the socket, unless the server lists its origin: a browser would let it.
func TestTokensOrigin(t *testing.T) {
	_, ts := newTest(t, newFake(t), func(c *Config) { c.Origins = []string{"https://app.example"} })
	host := strings.TrimPrefix(ts.URL, "http://")
	for origin, want := range map[string]int{
		"":                       http.StatusSwitchingProtocols, // what is no browser sends none
		"http://" + host:         http.StatusSwitchingProtocols,
		"https://app.example":    http.StatusSwitchingProtocols,
		"https://evil.example":   http.StatusForbidden,
		"https://app.example.io": http.StatusForbidden,
		"null":                   http.StatusForbidden, // a page from a file
	} {
		req, err := http.NewRequest(http.MethodGet, ts.URL+"/v1/tokens", nil)
		if err != nil {
			t.Fatal(err)
		}
		for k, v := range map[string]string{"Upgrade": "websocket", "Connection": "Upgrade", "Sec-WebSocket-Version": "13", "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==", "Origin": origin} {
			if v != "" {
				req.Header.Set(k, v)
			}
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != want {
			t.Errorf("a page of %q: HTTP %d, want %d", origin, resp.StatusCode, want)
		}
	}
	s, _ := newTest(t, newFake(t), func(c *Config) { c.Origins = []string{"*"} })
	if !s.allowed("https://evil.example", "localhost:8080") {
		t.Error(`-origins "*" lets every page in`)
	}
}
