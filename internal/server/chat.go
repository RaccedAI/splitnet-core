package server

import (
	"bytes"
	"context"
	"fmt"
	"log"
	"net/http"
	"strings"
	"time"

	"splitmeshai/internal/chat"
)

// minPrefix is the fewest tokens a system prompt has for a chat to ask for a copy of another's state at its end: a
// shorter one saves less than a pass of the prompt costs to hold a mark for and to copy.
const minPrefix = 1024

// chatCompletions serves POST /v1/chat/completions: messages rendered with the model's chat template (message text is
// never read as control tokens), and the answer as one document or, with stream, as chunks (plus trace chunks with
// trace).
func (s *Server) chatCompletions(w http.ResponseWriter, r *http.Request) {
	var req chatRequest
	if e := s.decode(w, r, &req); e != nil {
		writeError(w, e)
		return
	}
	p, e := s.params(&req.sampling)
	if e != nil {
		writeError(w, e)
		return
	}
	msgs, e := s.chatInput(&req)
	if e != nil {
		writeError(w, e)
		return
	}
	if !s.acquire() {
		writeError(w, rateLimited())
		return
	}
	defer s.release()
	p.thinking = s.cfg.Thinking
	effort := req.Kwargs.ReasoningEffort
	if req.Kwargs.EnableThinking != nil {
		p.thinking = *req.Kwargs.EnableThinking
	} else if e := req.Kwargs.ReasoningEffort; s.tmpl.Qwen4 && e != "" { // Qwen4's effort says it alone: off or not
		p.thinking = e != "off"
	} else if s.tmpl.Inkling2 && effort != "" {
		p.thinking = effort != "none"
	}
	if s.tmpl.Inkling2 {
		switch {
		case req.Kwargs.EnableThinking != nil && !*req.Kwargs.EnableThinking && effort != "" && effort != "none":
			writeError(w, invalid(fmt.Sprintf("chat: conflicting thinking settings: enable_thinking false with reasoning effort %q", effort)))
			return
		case req.Kwargs.EnableThinking != nil && *req.Kwargs.EnableThinking && effort == "none":
			writeError(w, invalid("chat: conflicting thinking settings: enable_thinking true with reasoning effort \"none\""))
			return
		case !p.thinking:
			effort = "none"
		}
	}
	prompt, err := s.tmpl.Render(msgs, chat.Options{Thinking: p.thinking, Effort: effort})
	if err != nil {
		writeError(w, invalid(err.Error()))
		return
	}
	// The system turns and the rest are encoded apart: they meet at a control token, so the ids are the whole prompt's.
	sys := prompt.System()
	ids, err := sys.Tokens(s.tk)
	shared := len(ids)
	if err == nil {
		var rest []int32
		rest, err = prompt[len(sys):].Tokens(s.tk)
		ids = append(ids, rest...)
	}
	if e := s.checkPrompt(ids, err); e != nil {
		writeError(w, e)
		return
	}
	if gen, err := s.tmpl.Generation(p.thinking).Tokens(s.tk); err == nil {
		p.mark = len(ids) - len(gen)
	}
	if s.keep != nil && shared >= minPrefix && shared != p.mark { // after a prompt of system turns alone comes the mark
		p.prefix = shared
	}
	t0 := time.Now()
	var g *gen
	if req.Stream {
		g, err = s.streamChat(w, r, ids, p, req.Trace)
	} else {
		g, err = s.answerChat(w, r, ids, p)
	}
	logGen("chat", g, t0, err)
}

// chatInput returns the request's messages, or why it cannot be served: tools are not supported, the client's own or
// a built-in web search.
func (s *Server) chatInput(req *chatRequest) ([]chat.Message, *apiError) {
	switch {
	case len(req.Tools) > 0:
		return nil, unsupported("tools are not supported")
	case bytes.HasPrefix(bytes.TrimSpace(req.WebSearchOptions), []byte("{")):
		return nil, unsupported("web search is not supported")
	}
	msgs, size, e := req.messages()
	if e == nil {
		e = s.checkSize(size)
	}
	return msgs, e
}

// streamChat streams the answer as chat.completion.chunk events, opening with the role chunk and ending in a chunk
// with the finish reason and usage and "[DONE]". The stream opens with the first output, so an error before any is
// an HTTP status; one after is a final {"error": ...} event.
func (s *Server) streamChat(w http.ResponseWriter, r *http.Request, ids []int32, p genParams, trace bool) (*gen, error) {
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	id, created := "chatcmpl-"+randomID(), time.Now().Unix()
	chunk := func(delta map[string]any, finish any) map[string]any {
		return map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": s.model,
			"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}}}
	}
	sw := newSSE(w, cancel, sseEvent(chunk(map[string]any{"role": "assistant", "content": ""}, nil)))
	defer sw.close()
	out := sink{
		text: func(text string, reasoning bool) {
			key := "content"
			if reasoning {
				key = "reasoning_content"
			}
			sw.data(chunk(map[string]any{key: text}, nil))
		},
	}
	if trace {
		out.trace = func(st traceStep) {
			c := chunk(map[string]any{}, nil)
			c["trace"] = st
			sw.data(c)
		}
	}
	g, err := s.generate(ctx, ids, p, out)
	defer g.close(ctx) // after the last chunk, before the slot is released
	if err != nil {
		sw.fail(err)
		return g, err
	}
	last := chunk(map[string]any{}, g.finish)
	last["usage"] = g.usage()
	sw.data(last)
	sw.write("data: [DONE]\n\n")
	return g, sw.err
}

// answerChat generates the whole answer and writes it as one chat.completion.
func (s *Server) answerChat(w http.ResponseWriter, r *http.Request, ids []int32, p genParams) (*gen, error) {
	var content, reasoning strings.Builder
	g, err := s.generate(r.Context(), ids, p, sink{
		text: func(text string, isReasoning bool) {
			if isReasoning {
				reasoning.WriteString(text)
			} else {
				content.WriteString(text)
			}
		},
	})
	defer g.close(r.Context()) // after the response, before the slot is released
	if err != nil {
		fail(w, err)
		return g, err
	}
	msg := map[string]any{"role": "assistant", "content": content.String()}
	if reasoning.Len() > 0 {
		msg["reasoning_content"] = reasoning.String()
	}
	choice := map[string]any{"index": 0, "message": msg, "finish_reason": g.finish}
	writeJSON(w, http.StatusOK, map[string]any{"id": "chatcmpl-" + randomID(), "object": "chat.completion",
		"created": time.Now().Unix(), "model": s.model, "choices": []any{choice}, "usage": g.usage()})
	return g, nil
}

// logGen logs one generation request, with the prompt's positions a continued session reused and from where. The
// error is quoted: bridge errors carry consumers' text.
func logGen(kind string, g *gen, t0 time.Time, err error) {
	d, cached, failed := time.Since(t0), "", ""
	if g.at > 0 {
		cached = fmt.Sprintf(" cached=%d from=%s", g.at, g.from)
	}
	if err != nil {
		failed = fmt.Sprintf(" err=%q", err.Error())
	}
	log.Printf("%s: prompt=%d%s generated=%d sessions=%d finish=%s in %s (%.2f tok/s)%s", kind, len(g.prompt), cached, g.used, g.attempt,
		g.finish, d.Round(time.Millisecond), float64(g.used)/d.Seconds(), failed)
}
