// Package server is the network's HTTP front end: an OpenAI-compatible API (chat and raw completions, streamed with an
// optional per-step pipeline trace) that tokenizes and renders prompts locally and generates through the bridge, plus
// the network composition, connection-request approval (admin token), the bridge's event stream, and the routed
// experts' reports and steering (admin token) for the web UI.
// It starts without a bridge and dials it on first use; while the bridge is unreachable the endpoints answer 503.
package server

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/chat"
	"splitmeshai/internal/tok"
	"splitmeshai/internal/wire"
)

// Config is what a server serves and its limits.
type Config struct {
	ModelDir   string // tokenizer, config, sampling defaults and chat template
	ModelID    string // "" means the id ModelDir gives; consumers must report the same id
	BridgeAddr string
	Listen     string
	UIDir      string // the built web UI served at /, or "" for none
	KeyFile    string // this host's key ("" means auth.KeyFile); the bridge must admit it as a server
	AdminToken string // the admin token file ("" means auth.AdminTokenFile), created on first use

	MaxBody          int64 // bytes of a request body
	MaxPromptTokens  int   // tokens of a rendered prompt
	MaxTokensLimit   int   // max_tokens is clamped to this
	DefaultMaxTokens int   // max_tokens when the request has none
	MaxConcurrent    int   // generations at once; more get 429
	Thinking         bool  // enable_thinking when the request does not say
	Keep             int   // sessions the bridge keeps for this server after their requests, for later ones to continue (0: none)

	Origins []string // origins besides the server's own whose pages may open the token socket; "*" is every one
}

// Server serves the API for one model through one bridge.
type Server struct {
	cfg         Config
	tk          *tok.Tokenizer
	tmpl        chat.Template
	ids         tokenIDs
	model       string // the model id sent to the bridge
	nlayers     int
	host        string
	temp        float32 // sampling defaults
	topP        float32
	topK        int
	adminToken  string // the admin token
	bridge      *bridgeClient
	keep        *keeper // nil: sessions are freed after their requests
	sem         chan struct{}
	sockets     chan struct{} // a place for each open token socket (tokens)
	hub         *hub
	bodyTimeout time.Duration // to receive a request body
	replayPause time.Duration // before the first replay of a lost session; doubled for each one after
	replayWait  time.Duration // how long a replay may keep finding the pipeline incomplete or busy

	moeMu  sync.Mutex // held while asking the bridge, so that one asks at a time (moeReport)
	moeAt  time.Time  // when moeRep was got
	moeRep wire.MoEReply
}

// New loads what cfg names: the model's tokenizer, config, sampling defaults and chat template, this host's key and
// the admin token. It does not dial the bridge.
func New(cfg Config) (*Server, error) {
	if cfg.KeyFile == "" {
		cfg.KeyFile = auth.KeyFile
	}
	if cfg.AdminToken == "" {
		cfg.AdminToken = auth.AdminTokenFile
	}
	// Qwen4's repo keeps the tokenizer and template files for HF in tokenizer-compat/, and pull keeps a repo's folders
	tokDir := cfg.ModelDir
	has := func(dir string) bool { _, err := os.Stat(filepath.Join(dir, "tokenizer.json")); return err == nil }
	if compat := filepath.Join(tokDir, "tokenizer-compat"); !has(tokDir) && has(compat) {
		tokDir = compat
	}
	tk, err := tok.Load(tokDir)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: %w", err)
	}
	md, err := loadModelFiles(cfg.ModelDir) // the consumers hold the weights
	if err != nil {
		return nil, err
	}
	tmpl, err := chat.LoadTemplate(tokDir)
	if err != nil {
		return nil, err
	}
	s, err := newServer(cfg, tk, md, tmpl)
	if err != nil {
		return nil, err
	}
	key, err := auth.LoadKey(cfg.KeyFile)
	if err != nil {
		return nil, err
	}
	if s.adminToken, err = LoadAdminToken(cfg.AdminToken); err != nil {
		return nil, err
	}
	s.bridge = dialer(cfg.BridgeAddr, key, auth.KnownBridges(cfg.KeyFile))
	return s, nil
}

// newServer builds a server from loaded model files; the caller sets the admin token and the bridge client.
func newServer(cfg Config, tk *tok.Tokenizer, md modelFiles, tmpl chat.Template) (*Server, error) {
	if cfg.MaxBody <= 0 || cfg.MaxPromptTokens <= 0 || cfg.MaxTokensLimit <= 0 || cfg.DefaultMaxTokens <= 0 || cfg.MaxConcurrent <= 0 {
		return nil, errors.New("server: limits must be positive")
	}
	cfg.DefaultMaxTokens = min(cfg.DefaultMaxTokens, cfg.MaxTokensLimit)
	host, _ := os.Hostname()
	s := &Server{cfg: cfg, tk: tk, tmpl: tmpl, ids: specialIDs(tk, md.EOS), model: cfg.ModelID, nlayers: md.NLayers,
		host: auth.SanitizeName(host), temp: 1, topP: 0.95, topK: 20, sem: make(chan struct{}, cfg.MaxConcurrent),
		sockets: make(chan struct{}, maxSockets), hub: newHub(),
		bodyTimeout: 30 * time.Second, replayPause: time.Second, replayWait: replayWait}
	if md.hasGenDefaults {
		s.temp, s.topP, s.topK = md.Temp, md.TopP, md.TopK
	}
	if cfg.Keep > 0 {
		s.keep = &keeper{max: cfg.Keep}
	}
	if s.model == "" {
		s.model = md.ID
	}
	return s, nil
}

// Handler routes the API, and the web UI when configured. The events stream carries events only while Run runs.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.chatCompletions)
	mux.HandleFunc("POST /v1/completions", s.completions)
	mux.HandleFunc("GET /v1/tokens", s.tokens)
	mux.HandleFunc("GET /v1/models", s.models)
	mux.HandleFunc("GET /health", s.health)
	mux.HandleFunc("GET /v1/network", s.network)
	mux.HandleFunc("GET /v1/network/requests", s.requests)
	mux.HandleFunc("POST /v1/network/requests/{id}/approve", s.approve)
	mux.HandleFunc("POST /v1/network/requests/{id}/deny", s.deny)
	mux.HandleFunc("GET /v1/events", s.events)
	mux.HandleFunc("GET /v1/moe", s.moe)
	mux.HandleFunc("POST /v1/moe/steer", s.steer)
	if s.cfg.UIDir != "" {
		mux.Handle("GET /", http.FileServer(http.Dir(s.cfg.UIDir)))
	}
	return mux
}

// Run serves cfg.Listen and polls the bridge's events until ctx ends, then shuts down: request contexts derive from
// ctx, so generations and event streams stop at once, and connections still open 5 s later are closed.
func (s *Server) Run(ctx context.Context) error {
	ln, err := net.Listen("tcp", s.cfg.Listen)
	if err != nil {
		return err
	}
	srv := &http.Server{Handler: s.Handler(), ReadHeaderTimeout: 10 * time.Second, IdleTimeout: 120 * time.Second,
		BaseContext: func(net.Listener) context.Context { return ctx }}
	pctx, stopPolling := context.WithCancel(ctx)
	polled := make(chan struct{})
	go func() {
		defer close(polled)
		s.pollEvents(pctx)
	}()
	served := make(chan error, 1)
	go func() { served <- srv.Serve(ln) }()
	log.Printf("serving %s on %s through bridge %s (defaults: temp %.2f top_p %.2f top_k %d, max_tokens %d)",
		s.model, ln.Addr(), s.cfg.BridgeAddr, s.temp, s.topP, s.topK, s.cfg.DefaultMaxTokens)
	select {
	case err = <-served:
	case <-ctx.Done():
		sctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		if srv.Shutdown(sctx) != nil {
			srv.Close() // SSE streams that did not end in time
		}
		cancel()
		for range cap(s.sockets) { // Shutdown waits for no token socket: each ends with ctx, and gives its place back
			s.sockets <- struct{}{}
		}
	}
	stopPolling()
	<-polled
	s.bridge.close()
	if errors.Is(err, http.ErrServerClosed) {
		err = nil
	}
	return err
}
