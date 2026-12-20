package server

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"splitmeshai/internal/chat"
	"splitmeshai/internal/tok"
)

const (
	maxStops     = 4
	maxStopBytes = 256
)

// sampling is the part of a request both completion endpoints share.
type sampling struct {
	MaxTokens           *int            `json:"max_tokens"`
	MaxCompletionTokens *int            `json:"max_completion_tokens"`
	Temperature         *float32        `json:"temperature"`
	TopP                *float32        `json:"top_p"`
	TopK                *int            `json:"top_k"`
	Seed                *int64          `json:"seed"`
	Stop                json.RawMessage `json:"stop"`
	Stream              bool            `json:"stream"`
}

// chatRequest is a /v1/chat/completions body.
type chatRequest struct {
	sampling
	Messages []struct {
		Role             string          `json:"role"`
		Content          json.RawMessage `json:"content"`
		ReasoningContent string          `json:"reasoning_content"`
	} `json:"messages"`
	Trace            bool              `json:"trace"` // an extension: a trace chunk per generated token
	Tools            []json.RawMessage `json:"tools"`
	WebSearchOptions json.RawMessage   `json:"web_search_options"`
	Kwargs           struct {
		EnableThinking  *bool  `json:"enable_thinking"`
		ReasoningEffort string `json:"reasoning_effort"`
	} `json:"chat_template_kwargs"`
}

// completionRequest is a /v1/completions body.
type completionRequest struct {
	sampling
	Prompt json.RawMessage `json:"prompt"`
}

// genParams are the sampling settings and the shape of one generation.
type genParams struct {
	temp, topP float32
	topK       int
	seed       int64
	max        int // completion tokens
	stop       []string
	thinking   bool // the prompt opens a think block, so the output starts as reasoning
	mark       int  // where the generation prompt starts: sessions mark their state there (0: nowhere)
	prefix     int  // where the system prompt ends, which sessions of other chats may start as copies from (0: nowhere)
}

// decode reads the JSON body into v, at most cfg.MaxBody bytes of it within s.bodyTimeout (the server has no
// ReadTimeout: it would cut streams short). The body is read to its end, which is what lets net/http notice a client
// that goes away while the request is generating; the read deadline is cleared then, so that watch has none. After an
// error it stays, bounding what net/http still reads of the body.
func (s *Server) decode(w http.ResponseWriter, r *http.Request, v any) *apiError {
	rc := http.NewResponseController(w)
	rc.SetReadDeadline(time.Now().Add(s.bodyTimeout)) // not supported by every writer: then there is none
	body := http.MaxBytesReader(w, r.Body, s.cfg.MaxBody)
	err := json.NewDecoder(body).Decode(v)
	if err == nil {
		_, err = io.Copy(io.Discard, body)
	}
	var big *http.MaxBytesError
	switch {
	case err == nil:
		rc.SetReadDeadline(time.Time{})
		return nil
	case errors.As(err, &big):
		return &apiError{http.StatusRequestEntityTooLarge, "request_too_large", fmt.Sprintf("the body is over %d bytes", big.Limit)}
	case errors.Is(err, os.ErrDeadlineExceeded):
		return &apiError{http.StatusRequestTimeout, "request_timeout", fmt.Sprintf("the body took over %s", s.bodyTimeout)}
	}
	return invalid("invalid JSON: " + err.Error())
}

// params reads the sampling settings, with the model's defaults for what the request leaves out.
func (s *Server) params(q *sampling) (genParams, *apiError) {
	p := genParams{temp: s.temp, topP: s.topP, topK: s.topK, max: s.cfg.DefaultMaxTokens}
	if q.Temperature != nil {
		p.temp = *q.Temperature
	}
	if q.TopP != nil {
		p.topP = *q.TopP
	}
	if q.TopK != nil {
		p.topK = *q.TopK
	}
	if q.Seed != nil {
		p.seed = *q.Seed
	}
	if q.MaxCompletionTokens != nil {
		p.max = *q.MaxCompletionTokens
	} else if q.MaxTokens != nil {
		p.max = *q.MaxTokens
	}
	switch {
	case p.max <= 0:
		return p, invalid("max_tokens must be positive")
	case p.topP < 0 || p.topP > 1 || p.topK < 0 || p.topK > 1<<20:
		return p, invalid("top_p must be in [0, 1] and top_k in [0, 1048576]")
	}
	p.max = min(p.max, s.cfg.MaxTokensLimit)
	if len(q.Stop) > 0 && string(q.Stop) != "null" {
		var one string
		if json.Unmarshal(q.Stop, &one) == nil {
			p.stop = []string{one}
		} else if json.Unmarshal(q.Stop, &p.stop) != nil {
			return p, invalid("stop must be a string or an array of strings")
		}
		if len(p.stop) > maxStops {
			return p, invalid(fmt.Sprintf("stop takes at most %d strings", maxStops))
		}
		for _, st := range p.stop {
			if st == "" || len(st) > maxStopBytes { // a long one would be held back and rescanned on every token
				return p, invalid(fmt.Sprintf("stop strings must be 1 to %d bytes", maxStopBytes))
			}
		}
	}
	return p, nil
}

// messages converts the chat messages, returning their total size in bytes.
func (req *chatRequest) messages() ([]chat.Message, int, *apiError) {
	if len(req.Messages) == 0 {
		return nil, 0, invalid("messages is required")
	}
	msgs := make([]chat.Message, 0, len(req.Messages))
	size := 0
	for _, m := range req.Messages {
		text, err := contentText(m.Content)
		if err != nil {
			return nil, 0, invalid(err.Error())
		}
		msgs = append(msgs, chat.Message{Role: m.Role, Content: text, Reasoning: m.ReasoningContent})
		size += len(text) + len(m.ReasoningContent)
	}
	return msgs, size, nil
}

// contentText accepts a string or an array of {"type": "text", "text": ...} parts.
func contentText(raw json.RawMessage) (string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s, nil
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", errors.New("content must be a string or an array of parts")
	}
	var b strings.Builder
	for _, p := range parts {
		if p.Type != "text" {
			return "", fmt.Errorf("unsupported content part type %q (text only)", p.Type)
		}
		b.WriteString(p.Text)
	}
	return b.String(), nil
}

// checkSize refuses input of more than 8 bytes per allowed prompt token before tokenizing it, so oversized input costs
// no tokenizer time (real text averages about 4 bytes per token).
func (s *Server) checkSize(n int) *apiError {
	if limit := 8 * s.cfg.MaxPromptTokens; n > limit {
		return tooLong(fmt.Sprintf("the input is %d bytes, limit %d (%d tokens)", n, limit, s.cfg.MaxPromptTokens))
	}
	return nil
}

// checkPrompt refuses a tokenized prompt over the limit, or a tokenizer error.
func (s *Server) checkPrompt(ids []int32, err error) *apiError {
	switch {
	case errors.Is(err, tok.ErrTooLong):
		return tooLong(err.Error())
	case err != nil:
		return invalid(err.Error())
	case len(ids) > s.cfg.MaxPromptTokens:
		return tooLong(fmt.Sprintf("prompt is %d tokens, limit %d", len(ids), s.cfg.MaxPromptTokens))
	case len(ids) == 0:
		return invalid("the prompt is empty")
	}
	return nil
}

// acquire takes a generation slot, or reports that all are taken.
func (s *Server) acquire() bool {
	select {
	case s.sem <- struct{}{}:
		return true
	default:
		return false
	}
}

func (s *Server) release() { <-s.sem }

func rateLimited() *apiError {
	return &apiError{http.StatusTooManyRequests, "rate_limited", "too many generations in progress; retry shortly"}
}

// randomID is 24 random hex digits.
func randomID() string {
	var b [12]byte
	rand.Read(b[:]) // never fails (crypto/rand since Go 1.24)
	return hex.EncodeToString(b[:])
}
