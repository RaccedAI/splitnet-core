package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"

	"splitmeshai/internal/ws"
)

// maxSockets is how many token sockets may be open at once: an idle one holds no generation slot, but it is a
// goroutine and a connection all the same.
const maxSockets = 256

// tokensRequest is what a client of GET /v1/tokens sends: a prompt it has tokenized itself, with the sampling fields
// of the HTTP API. Of those, stop and stream are not read: the client has the text that a stop string is looked for
// in, and a socket is a stream. Mark is how many of the tokens come before the generation prompt, which is where the
// kept session is marked for the next turn (0: nowhere). Trace asks for every token's trace step. Cancel ends the
// generation under way, and starts none.
type tokensRequest struct {
	sampling
	Tokens []int32 `json:"tokens"`
	Mark   int     `json:"mark"`
	Trace  bool    `json:"trace"`
	Cancel bool    `json:"cancel"`

	bad error // what was wrong with the message, which then holds nothing else
}

// tokens serves GET /v1/tokens, a WebSocket for a client that has the tokenizer itself, as a page in a browser can:
// token ids in, token ids out, each message a JSON document. A request is answered with one {"token"} per sampled
// token, the stop token too, and then {"finish_reason", "usage"}, or with {"error"}. A socket carries one generation
// at a time and any number in a row; what its client says during one ends it. Generations are the HTTP API's: the
// same limits, replay and kept sessions.
//
// Other sites' pages are kept off the HTTP API by the browser, which lets them read no answer of another origin; it
// lets them open a WebSocket to anywhere. So the socket takes a page of the server's own origin, or of one that
// -origins lists.
func (s *Server) tokens(w http.ResponseWriter, r *http.Request) {
	if o := r.Header.Get("Origin"); o != "" && !s.allowed(o, r.Host) {
		writeError(w, &apiError{http.StatusForbidden, "forbidden_origin", fmt.Sprintf("pages of %s may not use this server: -origins lists the ones that may", o)})
		return
	}
	select {
	case s.sockets <- struct{}{}:
		defer func() { <-s.sockets }()
	default:
		writeError(w, &apiError{http.StatusServiceUnavailable, "too_many_streams", "too many sockets; retry later"})
		return
	}
	c, err := ws.Accept(w, r, int(s.cfg.MaxBody))
	if err != nil {
		return // answered
	}
	defer c.Close()
	stop := context.AfterFunc(r.Context(), func() { c.Close() }) // Shutdown knows nothing of a hijacked connection
	defer stop()

	// The socket is read all along, so that a client that hangs up or cancels is heard during a generation.
	gone := make(chan struct{})
	defer close(gone)
	reqs := make(chan *tokensRequest)
	go func() {
		defer close(reqs)
		for dec := json.NewDecoder(c); ; {
			q := new(tokensRequest)
			if err := dec.Decode(q); err != nil {
				var wrong *json.UnmarshalTypeError
				if !errors.As(err, &wrong) {
					return // the client is gone, or sent what is no JSON
				}
				q = &tokensRequest{bad: err}
			}
			select {
			case reqs <- q:
			case <-gone:
				return
			}
		}
	}()
	enc := json.NewEncoder(c)
	send := func(v any) error {
		c.SetWriteDeadline(time.Now().Add(sseWriteTimeout)) // a client that stops reading holds no generation slot
		defer c.SetWriteDeadline(time.Time{})               // or the answer to a later ping would find it passed
		return enc.Encode(v)
	}
	for q := range reqs {
		for q != nil && !q.Cancel {
			ctx, cancel := context.WithCancel(r.Context())
			done := make(chan struct{})
			go func() {
				defer close(done)
				s.answerTokens(ctx, r.Context(), cancel, send, q)
			}()
			var next *tokensRequest
			select {
			case <-done:
			case next = <-reqs: // nil: the client is gone
				cancel()
				<-done
			}
			cancel()
			q = next
		}
	}
}

// allowed reports whether a page of that origin may open the token socket of the server at host: one of the server's
// own, or of an origin that -origins lists, which "*" does for all.
func (s *Server) allowed(origin, host string) bool {
	if u, err := url.Parse(origin); err == nil && strings.EqualFold(u.Host, host) {
		return true
	}
	return slices.Contains(s.cfg.Origins, origin) || slices.Contains(s.cfg.Origins, "*")
}

// answerTokens answers one request of a token socket through send. cancel ends its generation, which a client that
// reads no more is no reason to go on with. client is the socket's lifetime: a following request cancels ctx, but a
// completed answer is kept unless the client is gone.
func (s *Server) answerTokens(ctx, client context.Context, cancel context.CancelFunc, send func(any) error, q *tokensRequest) {
	fail := func(e *apiError) {
		if e != nil {
			send(map[string]any{"error": e})
		}
	}
	if q.bad != nil {
		fail(invalid("invalid JSON: " + q.bad.Error()))
		return
	}
	q.Stop = nil
	p, e := s.params(&q.sampling)
	if e == nil {
		e = s.checkPrompt(q.Tokens, nil)
	}
	switch vocab := s.tk.NumTokens(); {
	case e != nil:
	case slices.ContainsFunc(q.Tokens, func(id int32) bool { return id < 0 || id >= vocab }):
		e = invalid(fmt.Sprintf("tokens must be ids of the model's vocabulary, 0 to %d", vocab-1))
	case q.Mark < 0 || q.Mark > len(q.Tokens):
		e = invalid(fmt.Sprintf("mark must be a position in the %d tokens", len(q.Tokens)))
	}
	if e != nil {
		fail(e)
		return
	}
	if !s.acquire() {
		fail(rateLimited())
		return
	}
	defer s.release()
	p.mark = q.Mark
	t0 := time.Now()
	// The trace has every sampled token once, in order, whichever session gave it: a replay's and a continue's too.
	g, err := s.generate(ctx, q.Tokens, p, sink{text: func(string, bool) {}, trace: func(st traceStep) {
		m := map[string]any{"token": st.Token}
		if q.Trace {
			m["trace"] = st
		}
		if send(m) != nil {
			cancel()
		}
	}})
	defer g.close(client) // after the last message, before the slot is released
	switch {
	case err == nil:
		if send(map[string]any{"finish_reason": g.finish, "usage": g.usage()}) != nil {
			cancel()
			g.free() // the client did not get the completed answer
		}
	case errors.Is(err, context.Canceled): // by the client: if it is still there, it waits to hear that this is over
		send(map[string]any{"finish_reason": "cancelled", "usage": g.usage()})
	default:
		fail(classify(err))
	}
	logGen("tokens", g, t0, err)
}
