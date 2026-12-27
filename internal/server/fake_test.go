package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/rpc"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"splitmeshai/internal/chat"
	"splitmeshai/internal/tok"
	"splitmeshai/internal/wire"
)

const (
	modelDir  = "../../models/Qwen3.5-0.8B-Q4_K_M"
	testToken = "test-admin-token"
)

// loadTok loads the real tokenizer once per test binary: it takes seconds under -race.
var loadTok = sync.OnceValues(func() (*tok.Tokenizer, error) { return tok.Load(modelDir) })

// testTokenizer is the 0.8B model's tokenizer; the test is skipped without the model.
func testTokenizer(t *testing.T) *tok.Tokenizer {
	t.Helper()
	if _, err := os.Stat(filepath.Join(modelDir, "tokenizer.json")); err != nil {
		if os.Getenv("SPLITMESH_REQUIRE_MODELS") != "" {
			t.Fatalf("no model at %s", modelDir)
		}
		t.Skipf("no model at %s", modelDir)
	}
	tk, err := loadTok()
	if err != nil {
		t.Fatal(err)
	}
	return tk
}

// encode tokenizes text with special tokens recognized, the way a script of sampled tokens is written.
func encode(t *testing.T, text string) []int32 {
	t.Helper()
	ids, err := testTokenizer(t).Encode(text)
	if err != nil {
		t.Fatal(err)
	}
	return ids
}

// fakeBridge is the Bridge service as a server sees it, served over net.Pipe. A session generates script, across
// sessions in order, one token per Next, until a stop id or its budget, and every RunArgs is recorded. onRun, when
// set, runs first in Run and may fail it. hook, when set, runs before each token is given out (n counts them from 0
// over the fake's life) and may block; an error with the session-lost prefix ends the session as lost, any other
// fails the Next.
type fakeBridge struct {
	mu       sync.Mutex
	script   []int32
	next     int
	hops     []wire.Hop
	onRun    func(n int, a wire.RunArgs) error
	hook     func(n int) error
	onKeep   func(session uint64, r *wire.KeepReply) error
	runs     []wire.RunArgs
	live     map[uint64]*fakeRun
	held     map[uint64]int // the sessions kept, with their prefix marks
	noFork   bool           // its consumers take no prefix mark and copy nothing
	frees    []uint64
	keeps    []uint64
	comp     wire.Composition
	reqs     []wire.ConnRequest
	approved []wire.ApproveArgs
	denied   []wire.DenyArgs
	moe      wire.MoEReply // what MoE gives out
	moeCalls int
	steers   []wire.SteerArgs
	afters   []uint64
	events   chan wire.EventsReply
	quit     chan struct{}
	gone     chan struct{} // closed by hangup, so polls of a closed connection end
	conns    []net.Conn
	dials    int
	dialErr  error
	freed    chan uint64
}

// fakeRun is one session of the fake.
type fakeRun struct {
	args  wire.RunArgs
	given int
	end   *wire.NextReply
}

func newFake(t *testing.T) *fakeBridge {
	f := &fakeBridge{events: make(chan wire.EventsReply), quit: make(chan struct{}), gone: make(chan struct{}), freed: make(chan uint64, 64), live: map[uint64]*fakeRun{}, held: map[uint64]int{}}
	t.Cleanup(func() {
		close(f.quit)
		f.hangup()
	})
	return f
}

func (f *fakeBridge) Run(a wire.RunArgs, r *wire.RunReply) error {
	f.mu.Lock()
	n, onRun := len(f.runs), f.onRun
	f.runs = append(f.runs, a)
	f.mu.Unlock()
	if onRun != nil {
		if err := onRun(n, a); err != nil {
			return err
		}
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, kept := f.held[a.From]; a.From > 0 && (f.noFork || f.live[a.From] == nil && !kept) {
		return fmt.Errorf("unknown session %x", a.From)
	}
	f.live[a.Session] = &fakeRun{args: a}
	r.Model = a.Model
	if !f.noFork {
		r.Prefix = a.Prefix
	}
	return nil
}

func (f *fakeBridge) Next(a wire.NextArgs, r *wire.NextReply) error {
	f.mu.Lock()
	run, n, hook := f.live[a.Session], f.next, f.hook
	f.mu.Unlock()
	switch {
	case run == nil:
		return fmt.Errorf("unknown session %x", a.Session)
	case run.end != nil:
		*r = *run.end
		return nil
	case a.After != run.given:
		return fmt.Errorf("fake: asked for the tokens after %d, %d were given", a.After, run.given)
	}
	if hook != nil {
		if err := hook(n); err != nil {
			if !strings.HasPrefix(err.Error(), wire.ErrSessionLost) {
				return err
			}
			run.end = &wire.NextReply{Done: true, Why: wire.WhyLost, Err: err.Error()}
			*r = *run.end
			return nil
		}
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.next >= len(f.script) {
		return errors.New("fake: script exhausted")
	}
	id := f.script[f.next]
	f.next++
	run.given++
	r.Tokens = []wire.TokenEvent{{Step: run.args.Step0 + run.given - 1, ID: id, Hops: f.hops}}
	switch {
	case slices.Contains(run.args.Stop, id):
		run.end = &wire.NextReply{Done: true, Why: wire.WhyStop}
	case run.given >= run.args.MaxNew:
		run.end = &wire.NextReply{Done: true, Why: wire.WhyLength}
	}
	if run.end != nil {
		r.Done, r.Why = true, run.end.Why
	}
	return nil
}

// Keep records the keeping and ends the run, answering like the bridge: with onKeep's answer when it is set, else with
// the run's marks and, when its head ended it, its end, short of the last token, which never ran.
func (f *fakeBridge) Keep(session uint64, r *wire.KeepReply) error {
	f.mu.Lock()
	f.keeps = append(f.keeps, session)
	run, onKeep := f.live[session], f.onKeep
	delete(f.live, session)
	if run != nil {
		f.held[session] = run.args.Prefix
	}
	if run != nil && onKeep == nil {
		r.Marks, r.Prefix = run.args.Marks, f.held[session]
		if f.noFork {
			r.Prefix = 0
		}
		if run.end != nil && run.given > 0 {
			r.End = run.args.At + len(run.args.Tokens) + run.given - 1
		}
	}
	f.mu.Unlock()
	switch {
	case run == nil:
		return fmt.Errorf("unknown session %x", session)
	case onKeep != nil:
		return onKeep(session, r)
	}
	return nil
}

func (f *fakeBridge) Free(session uint64, _ *wire.Empty) error {
	f.mu.Lock()
	f.frees = append(f.frees, session)
	delete(f.live, session)
	delete(f.held, session)
	f.mu.Unlock()
	f.freed <- session
	return nil
}

func (f *fakeBridge) Composition(_ wire.Empty, r *wire.Composition) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	*r = f.comp
	return nil
}

func (f *fakeBridge) Requests(_ wire.Empty, r *[]wire.ConnRequest) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	*r = f.reqs
	return nil
}

func (f *fakeBridge) Approve(a wire.ApproveArgs, _ *wire.Empty) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.approved = append(f.approved, a)
	return f.pending(a.ID)
}

func (f *fakeBridge) Deny(a wire.DenyArgs, _ *wire.Empty) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.denied = append(f.denied, a)
	return f.pending(a.ID)
}

// MoE gives out the fake's report of the routed experts, and counts the asking.
func (f *fakeBridge) MoE(_ string, r *wire.MoEReply) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.moeCalls++
	*r = f.moe
	return nil
}

// Steer records the steering and answers like the bridge: with the consumer's entry as steered, or with an ErrSteer
// for a consumer the report does not list and for a steering its layers cannot take.
func (f *fakeBridge) Steer(a wire.SteerArgs, r *wire.ConsumerMoE) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.steers = append(f.steers, a)
	for _, c := range f.moe.Consumers {
		if c.ID != a.Consumer || c.MoE == nil {
			continue
		}
		if err := a.Steer.Check(c.Layers, c.MoE.Experts); err != nil {
			return fmt.Errorf("%s: %v", wire.ErrSteer, err)
		}
		m := *c.MoE
		m.Bias, m.Offsets = a.Bias, a.Offsets
		*r = c
		r.MoE = &m
		return nil
	}
	return fmt.Errorf("%s: no consumer %q", wire.ErrSteer, a.Consumer)
}

// pending fails like the bridge for an id it has no request for.
func (f *fakeBridge) pending(id string) error {
	if !slices.ContainsFunc(f.reqs, func(q wire.ConnRequest) bool { return q.ID == id }) {
		return fmt.Errorf("no pending request %q", id)
	}
	return nil
}

func (f *fakeBridge) Events(a wire.EventsArgs, r *wire.EventsReply) error {
	f.mu.Lock()
	f.afters = append(f.afters, a.After)
	gone := f.gone
	f.mu.Unlock()
	select {
	case rep := <-f.events:
		*r = rep
	case <-time.After(a.Wait):
		r.Next = a.After
	case <-gone:
		return errors.New("fake: hung up")
	case <-f.quit:
		return errors.New("fake: closed")
	}
	return nil
}

// dial connects a client to the fake over a new pipe, as the server's bridge client does to a bridge.
func (f *fakeBridge) dial(context.Context) (*rpc.Client, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.dials++
	if f.dialErr != nil {
		return nil, f.dialErr
	}
	srv := rpc.NewServer()
	if err := srv.RegisterName("Bridge", f); err != nil {
		return nil, err
	}
	client, conn := net.Pipe()
	f.conns = append(f.conns, conn)
	go srv.ServeConn(conn)
	return rpc.NewClient(client), nil
}

// hangup closes every connection, as a bridge that exits does.
func (f *fakeBridge) hangup() {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, c := range f.conns {
		c.Close()
	}
	f.conns = nil
	close(f.gone)
	f.gone = make(chan struct{})
}

// recorded returns copies of the runs and frees so far, and how many tokens were given out.
func (f *fakeBridge) recorded() ([]wire.RunArgs, []uint64, int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.runs), slices.Clone(f.frees), f.next
}

// newTest builds a Server for the 0.8B model on fb, with test limits that mod may change, and serves its Handler.
func newTest(t *testing.T, fb *fakeBridge, mod func(*Config)) (*Server, *httptest.Server) {
	t.Helper()
	tk := testTokenizer(t)
	md, err := loadModelFiles(modelDir)
	if err != nil {
		t.Fatal(err)
	}
	tmpl, err := chat.LoadTemplate(modelDir)
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{ModelDir: modelDir, ModelID: "m", BridgeAddr: "bridge.test:7100", MaxBody: 64 << 10, MaxPromptTokens: 2048,
		MaxTokensLimit: 64, DefaultMaxTokens: 32, MaxConcurrent: 4}
	if mod != nil {
		mod(&cfg)
	}
	md.hasGenDefaults = false // the tests expect the server's own defaults
	s, err := newServer(cfg, tk, md, tmpl)
	if err != nil {
		t.Fatal(err)
	}
	s.adminToken, s.replayPause = testToken, time.Millisecond
	s.bridge = &bridgeClient{dial: fb.dial}
	ts := httptest.NewServer(s.Handler())
	t.Cleanup(ts.Close)
	return s, ts
}

// do sends a request with a JSON body (nil: none) and the admin token when token is set; it returns the status and
// the response body.
func do(t *testing.T, method, url string, body any, token string) (int, []byte) {
	t.Helper()
	var rd io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			t.Fatal(err)
		}
		rd = bytes.NewReader(b)
	}
	req, err := http.NewRequest(method, url, rd)
	if err != nil {
		t.Fatal(err)
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return resp.StatusCode, b
}

// chatBody is a chat request with one user message plus extra fields.
func chatBody(content string, extra map[string]any) map[string]any {
	b := map[string]any{"messages": []map[string]string{{"role": "user", "content": content}}}
	for k, v := range extra {
		b[k] = v
	}
	return b
}

// chatResponse is a non-streamed chat answer or an error document.
type chatResponse struct {
	Choices []struct {
		Message struct {
			Content   string `json:"content"`
			Reasoning string `json:"reasoning_content"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage usage     `json:"usage"`
	Error *apiError `json:"error"`
}

// usage is a response's usage, with prompt_tokens_details.cached_tokens as cached_tokens.
type usage map[string]int

func (u *usage) UnmarshalJSON(b []byte) error {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	*u = usage{}
	for k, v := range raw {
		if k == "prompt_tokens_details" {
			var d struct {
				Cached int `json:"cached_tokens"`
			}
			if err := json.Unmarshal(v, &d); err != nil {
				return err
			}
			(*u)["cached_tokens"] = d.Cached
			continue
		}
		var n int
		if err := json.Unmarshal(v, &n); err != nil {
			return err
		}
		(*u)[k] = n
	}
	return nil
}

// streamChunk is one event of a chat stream.
type streamChunk struct {
	Choices []struct {
		Delta struct {
			Role      string `json:"role"`
			Content   string `json:"content"`
			Reasoning string `json:"reasoning_content"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
	Trace *traceStep `json:"trace"`
	Usage usage      `json:"usage"`
	Error *apiError  `json:"error"`
}

// postChat POSTs a chat request and decodes the answer: the document (or the error document of a stream that never
// opened), or the stream's chunks and whether it ended in [DONE].
func postChat(t *testing.T, url string, body map[string]any) (int, chatResponse, []streamChunk, bool) {
	t.Helper()
	code, b := do(t, http.MethodPost, url+"/v1/chat/completions", body, "")
	if body["stream"] != true || code != http.StatusOK {
		var r chatResponse
		if err := json.Unmarshal(b, &r); err != nil {
			t.Fatalf("%s: %v", b, err)
		}
		return code, r, nil, false
	}
	var chunks []streamChunk
	done := false
	for _, data := range sseData(string(b)) {
		if data == "[DONE]" {
			done = true
			continue
		}
		var c streamChunk
		if err := json.Unmarshal([]byte(data), &c); err != nil {
			t.Fatalf("%s: %v", data, err)
		}
		chunks = append(chunks, c)
	}
	return code, chatResponse{}, chunks, done
}

// sseData returns the payloads of the data lines of an event stream.
func sseData(s string) []string {
	var out []string
	for _, line := range strings.Split(s, "\n") {
		if d, ok := strings.CutPrefix(line, "data: "); ok {
			out = append(out, d)
		}
	}
	return out
}

// text joins the content (or reasoning) deltas of a stream.
func text(chunks []streamChunk, reasoning bool) string {
	var b strings.Builder
	for _, c := range chunks {
		if len(c.Choices) > 0 {
			if reasoning {
				b.WriteString(c.Choices[0].Delta.Reasoning)
			} else {
				b.WriteString(c.Choices[0].Delta.Content)
			}
		}
	}
	return b.String()
}

// count is how many times id occurs in ids.
func count(ids []int32, id int32) int {
	n := 0
	for _, v := range ids {
		if v == id {
			n++
		}
	}
	return n
}

// waitFree waits for the fake to see a Free.
func waitFree(t *testing.T, fb *fakeBridge) uint64 {
	t.Helper()
	select {
	case session := <-fb.freed:
		return session
	case <-time.After(10 * time.Second):
		t.Fatal("no Bridge.Free")
		return 0
	}
}
