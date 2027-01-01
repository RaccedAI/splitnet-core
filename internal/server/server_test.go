package server

import (
	"bufio"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"net/rpc"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

// tlsBridge is a bridge listening on 127.0.0.1 that admits server keys according to verdict and serves fb to them.
func tlsBridge(t *testing.T, fb *fakeBridge, verdict *atomic.Int32) string {
	key, err := auth.LoadKey(filepath.Join(t.TempDir(), "key"))
	if err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	adm := &auth.Admitter{Key: key, Decide: func(p auth.Peer) auth.Verdict {
		if p.Role != auth.RoleServer {
			return auth.Refused
		}
		return auth.Verdict(verdict.Load())
	}}
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			go func() {
				c, _, err := adm.Admit(conn)
				if err != nil {
					return
				}
				srv := rpc.NewServer()
				srv.RegisterName("Bridge", fb)
				srv.ServeConn(c)
			}()
		}
	}()
	return ln.Addr().String()
}

// New loads everything from the model dir and the key files, and dials the bridge over TLS only when asked.
func TestNew(t *testing.T) {
	testTokenizer(t) // skips without the model
	fb := newFake(t)
	var verdict atomic.Int32
	verdict.Store(int32(auth.Pending))
	dir := t.TempDir()
	cfg := Config{ModelDir: modelDir, BridgeAddr: tlsBridge(t, fb, &verdict), KeyFile: filepath.Join(dir, "key"),
		AdminToken: filepath.Join(dir, "admin_token"), MaxBody: 1 << 20, MaxPromptTokens: 100, MaxTokensLimit: 10,
		DefaultMaxTokens: 1000, MaxConcurrent: 1}
	s, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	id := filepath.Base(modelDir) // a model file's id is its directory's name
	if s.model != id || s.cfg.DefaultMaxTokens != 10 || s.nlayers != 24 || len(s.ids.eos) < 2 {
		t.Errorf("model %q (want %q), default max_tokens %d, %d layers, end tokens %v", s.model, id, s.cfg.DefaultMaxTokens, s.nlayers, s.ids.eos)
	}
	if fi, err := os.Stat(cfg.AdminToken); err != nil || fi.Mode().Perm() != 0o600 || len(s.adminToken) != 64 {
		t.Errorf("admin token file %v, %v", fi, err)
	}
	key, err := auth.LoadKey(cfg.KeyFile)
	if err != nil {
		t.Fatal(err)
	}
	fb.mu.Lock()
	fb.comp = wire.Composition{Models: []wire.ModelComposition{{ID: id, NLayers: 24, Complete: true}}}
	fb.mu.Unlock()
	ts := httptest.NewServer(s.Handler())
	defer ts.Close()
	health := func() (int, string, string) {
		code, b := do(t, http.MethodGet, ts.URL+"/health", nil, "")
		var h struct {
			Status string
			Error  *apiError
		}
		json.Unmarshal(b, &h)
		msg := ""
		if h.Error != nil {
			msg = h.Error.Message
		}
		return code, h.Status, msg
	}
	if code, status, msg := health(); code != 503 || status != "bridge_unauthorized" || !strings.Contains(msg, auth.Public(key)) {
		t.Errorf("pending key: HTTP %d %s %q", code, status, msg)
	}
	verdict.Store(int32(auth.Admitted))
	if code, status, msg := health(); code != 200 || status != "ok" {
		t.Errorf("admitted key: HTTP %d %s %q", code, status, msg)
	}
	if _, err := os.Stat(auth.KnownBridges(cfg.KeyFile)); err != nil { // the bridge's key, pinned on first contact
		t.Error(err)
	}
}

// Run serves until its context ends, then shuts down even with an event stream and a token socket open.
func TestRun(t *testing.T) {
	fb := newFake(t)
	s, _ := newTest(t, fb, nil)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	s.cfg.Listen = ln.Addr().String()
	ln.Close()
	ctx, cancel := context.WithCancel(context.Background())
	ran := make(chan error, 1)
	go func() { ran <- s.Run(ctx) }()
	var resp *http.Response
	for deadline := time.Now().Add(10 * time.Second); ; time.Sleep(10 * time.Millisecond) {
		if resp, err = http.Get("http://" + s.cfg.Listen + "/v1/events"); err == nil || time.Now().After(deadline) {
			break
		}
	}
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if line, _ := bufio.NewReader(resp.Body).ReadString('\n'); !strings.Contains(line, kindHello) {
		t.Fatalf("first line %q", line)
	}
	sock := dialTokens(t, "http://"+s.cfg.Listen) // net/http's Shutdown knows nothing of it
	cancel()
	select {
	case err := <-ran:
		if err != nil {
			t.Errorf("Run: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Run did not return")
	}
	if _, err := sock.c.Read(make([]byte, 1)); err == nil {
		t.Error("the token socket is still open after Run")
	}
}

// A Qwen4 model dir as pull makes it: the tokenizer and the template come from its tokenizer-compat/, a request's
// effort alone turns the thinking on or off, the prompt is Qwen4's, and the answer after its tight think block is
// split as ever. The jinja's conflicting settings are a 400.
func TestQwen4(t *testing.T) {
	const dir = "../../models/Qwen4-35B-A3B-Q2_K"
	if _, err := os.Stat(filepath.Join(dir, "tokenizer-compat", "tokenizer.json")); err != nil {
		t.Skip("no Qwen4 model dir at " + dir)
	}
	tmp := t.TempDir()
	s, err := New(Config{ModelDir: dir, ModelID: "m", BridgeAddr: "bridge.test:7100", KeyFile: filepath.Join(tmp, "key"),
		AdminToken: filepath.Join(tmp, "admin_token"), MaxBody: 64 << 10, MaxPromptTokens: 2048, MaxTokensLimit: 64,
		DefaultMaxTokens: 32, MaxConcurrent: 4})
	if err != nil {
		t.Fatal(err)
	}
	if !s.tmpl.Qwen4 || s.nlayers != 40 || len(s.ids.eos) != 2 {
		t.Fatalf("template %+v, %d layers, end tokens %v", s.tmpl, s.nlayers, s.ids.eos)
	}
	for _, c := range []struct {
		name               string
		kwargs             map[string]any
		script             string
		effort, tail       string // in the prompt
		content, reasoning string
	}{
		{"the server's default", nil, "Hello.<|im_end|>", "off", "<think></think>", "Hello.", ""},
		{"an effort", map[string]any{"reasoning_effort": "low"}, "Plan it.</think>Done.<|im_end|>", "low", "<think>", "Done.", "Plan it."},
		{"no reasoning after all", map[string]any{"enable_thinking": true}, "</think>Done.<|im_end|>", "high", "<think>", "Done.", ""},
		{"effort off", map[string]any{"reasoning_effort": "off"}, "Hello.<|im_end|>", "off", "<think></think>", "Hello.", ""},
	} {
		fb := newFake(t)
		if fb.script, err = s.tk.Encode(c.script); err != nil {
			t.Fatal(err)
		}
		s.bridge = &bridgeClient{dial: fb.dial}
		ts := httptest.NewServer(s.Handler())
		code, r, _, _ := postChat(t, ts.URL, chatBody("Hi", map[string]any{"chat_template_kwargs": c.kwargs}))
		ts.Close()
		runs, _, _ := fb.recorded()
		if code != http.StatusOK || len(r.Choices) != 1 || len(runs) != 1 {
			t.Fatalf("%s: HTTP %d: %+v after %d sessions", c.name, code, r, len(runs))
		}
		want := "<|im_start|>system\nReasoning effort is set to " + c.effort + ".<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n" + c.tail
		if got := s.tk.Decode(runs[0].Tokens); got != want {
			t.Errorf("%s: prompt %q, want %q", c.name, got, want)
		}
		if m := r.Choices[0].Message; m.Content != c.content || m.Reasoning != c.reasoning {
			t.Errorf("%s: content %q, reasoning %q; want %q, %q", c.name, m.Content, m.Reasoning, c.content, c.reasoning)
		}
	}
	ts := httptest.NewServer(s.Handler())
	defer ts.Close()
	conflict := map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": false, "reasoning_effort": "high"}}
	if code, r, _, _ := postChat(t, ts.URL, chatBody("Hi", conflict)); code != http.StatusBadRequest || r.Error == nil || !strings.Contains(r.Error.Message, "conflicting") {
		t.Errorf("thinking off with an effort: HTTP %d %+v", code, r.Error)
	}
}

// An Inkling-2 model dir chats with the Inkling template: thinking off is effort none, an effort names the level, and
// enable_thinking against that effort is a 400.
func TestInkling2(t *testing.T) {
	const dir = "../../models/Inkling-2-Mini"
	if _, err := os.Stat(filepath.Join(dir, "tokenizer.json")); err != nil {
		t.Skip("no Inkling-2 model dir at " + dir)
	}
	tmp := t.TempDir()
	s, err := New(Config{ModelDir: dir, ModelID: "m", BridgeAddr: "bridge.test:7100", KeyFile: filepath.Join(tmp, "key"),
		AdminToken: filepath.Join(tmp, "admin_token"), MaxBody: 64 << 10, MaxPromptTokens: 2048, MaxTokensLimit: 64,
		DefaultMaxTokens: 32, MaxConcurrent: 4})
	if err != nil {
		t.Fatal(err)
	}
	if !s.tmpl.Inkling2 {
		t.Fatalf("template %+v", s.tmpl)
	}
	script := "<|content_text|>Hello.<|end_message|><|content_model_end_sampling|>"
	for _, c := range []struct {
		name, effort string
		kwargs       map[string]any
		content      string
	}{
		{"the server's default", "0", nil, "Hello."},
		{"thinking off", "0", map[string]any{"enable_thinking": false}, "Hello."},
		{"an effort", "0.2", map[string]any{"reasoning_effort": "low"}, "Hello."},
		{"thinking on", "0.9", map[string]any{"enable_thinking": true}, "Hello."},
	} {
		fb := newFake(t)
		if fb.script, err = s.tk.Encode(script); err != nil {
			t.Fatal(err)
		}
		s.bridge = &bridgeClient{dial: fb.dial}
		ts := httptest.NewServer(s.Handler())
		code, r, _, _ := postChat(t, ts.URL, chatBody("Hi", map[string]any{"chat_template_kwargs": c.kwargs}))
		ts.Close()
		runs, _, _ := fb.recorded()
		if code != http.StatusOK || len(r.Choices) != 1 || len(runs) != 1 {
			t.Fatalf("%s: HTTP %d: %+v after %d sessions", c.name, code, r, len(runs))
		}
		want := "<|message_system|><|content_text|>Thinking effort level: " + c.effort + "<|end_message|><|message_user|><|content_text|>Hi<|end_message|>"
		if got := s.tk.Decode(runs[0].Tokens); got != want {
			t.Errorf("%s: prompt %q, want %q", c.name, got, want)
		}
		if m := r.Choices[0].Message; m.Content != c.content {
			t.Errorf("%s: content %q, want %q", c.name, m.Content, c.content)
		}
	}
	ts := httptest.NewServer(s.Handler())
	defer ts.Close()
	conflict := map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": false, "reasoning_effort": "high"}}
	if code, r, _, _ := postChat(t, ts.URL, chatBody("Hi", conflict)); code != http.StatusBadRequest || r.Error == nil || !strings.Contains(r.Error.Message, "conflicting") {
		t.Errorf("thinking off with an effort: HTTP %d %+v", code, r.Error)
	}
}

// A chunk dir that carries only tokenizer-compat/, as split and pull -bridge now write for Qwen4, starts the server.
func TestChunkDirCompat(t *testing.T) {
	testTokenizer(t)
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "tokenizer-compat"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"config.json", "chat_template.jinja", "tokenizer.json"} {
		src := filepath.Join(modelDir, name)
		dst := filepath.Join(dir, name)
		if name != "config.json" {
			dst = filepath.Join(dir, "tokenizer-compat", name)
		}
		b, err := os.ReadFile(src)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(dst, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	tmp := t.TempDir()
	s, err := New(Config{ModelDir: dir, ModelID: "m", BridgeAddr: "bridge.test:7100", KeyFile: filepath.Join(tmp, "key"),
		AdminToken: filepath.Join(tmp, "admin_token"), MaxBody: 64 << 10, MaxPromptTokens: 2048, MaxTokensLimit: 64,
		DefaultMaxTokens: 32, MaxConcurrent: 4})
	if err != nil {
		t.Fatal(err)
	}
	if s.tk == nil || s.nlayers <= 0 {
		t.Fatalf("server started without a tokenizer or layers: %+v", s)
	}
}
