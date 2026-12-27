// Command server serves an OpenAI-compatible API, the network status and the web UI on top of a bridge. It tokenizes
// and renders prompts itself and has the bridge's consumers generate, a session per request. The bridge must admit this
// host's key in the server role: add its roles=server line to the bridge's authorized keys by hand, or run it with the
// bridge's own key file (same user and -key, as run.sh does).
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os/signal"
	"strconv"
	"strings"
	"syscall"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/server"
	"splitmeshai/internal/version"
)

func main() {
	version.ExitIfRequested()
	var cfg server.Config
	flag.StringVar(&cfg.ModelDir, "model", "", "model dir: tokenizer, config, sampling defaults and chat template (a chunk dir works)")
	flag.StringVar(&cfg.ModelID, "model-id", "", "model id to ask the bridge for (default: a chunk file's own, else the dir's name)")
	flag.StringVar(&cfg.BridgeAddr, "bridge", "localhost:7100", "bridge address")
	flag.StringVar(&cfg.Listen, "listen", "127.0.0.1:8080", "HTTP listen address (generation requires no credentials)")
	flag.StringVar(&cfg.UIDir, "ui", "", "directory of the built web UI to serve at / (e.g. web/dist)")
	flag.StringVar(&cfg.KeyFile, "key", auth.KeyFile, "this host's key, created if missing; bridge keys are pinned in known_bridges next to it")
	flag.StringVar(&cfg.AdminToken, "admin-token", auth.AdminTokenFile, "admin token file for approving connection requests, created with a random token if missing")
	cfg.MaxBody = 1 << 20
	flag.Func("max-body", "largest request body, e.g. 1MiB, 512KiB or a byte count (default 1MiB)",
		func(s string) (err error) { cfg.MaxBody, err = parseSize(s); return err })
	flag.IntVar(&cfg.MaxPromptTokens, "max-prompt-tokens", 32768, "largest prompt in tokens")
	flag.IntVar(&cfg.MaxTokensLimit, "max-tokens-limit", 32768, "max_tokens is clamped to this")
	flag.IntVar(&cfg.DefaultMaxTokens, "max-tokens", 1024, "max_tokens when a request has none")
	flag.IntVar(&cfg.MaxConcurrent, "max-concurrent", 8, "generations at once; more are answered 429")
	flag.BoolVar(&cfg.Thinking, "thinking", false, "think before answering when a request does not say (enable_thinking)")
	flag.IntVar(&cfg.Keep, "keep", 8, "finished sessions the bridge keeps for this server, so that a request repeating one's "+
		"conversation continues it instead of running the whole prompt (0: none)")
	flag.Func("origins", "origins besides this server's own whose pages may open the token socket (/v1/tokens), separated by commas, "+
		"e.g. https://app.example.org; * for every one", func(s string) error {
		cfg.Origins = strings.FieldsFunc(s, func(r rune) bool { return r == ',' || r == ' ' })
		return nil
	})
	flag.Parse()
	if cfg.ModelDir == "" {
		log.Fatal("-model is required")
	}
	s, err := server.New(cfg)
	if err != nil {
		log.Fatal(err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	if err := s.Run(ctx); err != nil {
		log.Fatal(err)
	}
}

// parseSize reads a byte count with an optional KiB or MiB suffix.
func parseSize(s string) (int64, error) {
	num, mul := s, int64(1)
	if n, ok := strings.CutSuffix(s, "KiB"); ok {
		num, mul = n, 1<<10
	} else if n, ok := strings.CutSuffix(s, "MiB"); ok {
		num, mul = n, 1<<20
	}
	n, err := strconv.ParseInt(num, 10, 64)
	if err != nil || n <= 0 || n > 1<<40/mul {
		return 0, fmt.Errorf("bad size %q (want e.g. 1MiB, 512KiB or a byte count)", s)
	}
	return n * mul, nil
}
