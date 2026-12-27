package server

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"time"
)

// completions serves POST /v1/completions: a raw prompt, tokenized with special tokens recognized (its author writes
// the whole prompt, control tokens included), answered as one text_completion or streamed in chunks.
func (s *Server) completions(w http.ResponseWriter, r *http.Request) {
	var req completionRequest
	if e := s.decode(w, r, &req); e != nil {
		writeError(w, e)
		return
	}
	var prompt string
	if json.Unmarshal(req.Prompt, &prompt) != nil {
		var list []string
		if json.Unmarshal(req.Prompt, &list) != nil || len(list) != 1 {
			writeError(w, invalid("prompt must be a string (or a one-element array)"))
			return
		}
		prompt = list[0]
	}
	p, e := s.params(&req.sampling)
	if e == nil {
		e = s.checkSize(len(prompt))
	}
	if e != nil {
		writeError(w, e)
		return
	}
	if !s.acquire() {
		writeError(w, rateLimited())
		return
	}
	defer s.release()
	ids, err := s.tk.Encode(prompt)
	if e := s.checkPrompt(ids, err); e != nil {
		writeError(w, e)
		return
	}
	t0 := time.Now()
	id, created := "cmpl-"+randomID(), time.Now().Unix()
	obj := func(text string, finish any) map[string]any {
		return map[string]any{"id": id, "object": "text_completion", "created": created, "model": s.model,
			"choices": []any{map[string]any{"index": 0, "text": text, "finish_reason": finish}}}
	}
	var g *gen
	if req.Stream {
		ctx, cancel := context.WithCancel(r.Context())
		defer cancel()
		sw := newSSE(w, cancel, "")
		defer sw.close()
		g, err = s.generate(ctx, ids, p, sink{text: func(text string, _ bool) { sw.data(obj(text, nil)) }})
		defer g.close(ctx) // after the last chunk, before the slot is released
		if err != nil {
			sw.fail(err)
		} else {
			last := obj("", g.finish)
			last["usage"] = g.usage()
			sw.data(last)
			sw.write("data: [DONE]\n\n")
		}
	} else {
		var b strings.Builder
		g, err = s.generate(r.Context(), ids, p, sink{text: func(text string, _ bool) { b.WriteString(text) }})
		defer g.close(r.Context()) // after the response, before the slot is released
		if err != nil {
			fail(w, err)
		} else {
			out := obj(b.String(), g.finish)
			out["usage"] = g.usage()
			writeJSON(w, http.StatusOK, out)
		}
	}
	logGen("completions", g, t0, err)
}
