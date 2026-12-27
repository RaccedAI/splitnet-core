package server

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/rpc"
	"regexp"
	"strings"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

// apiError is an error as API clients see it: an HTTP status and {"error": {"type", "message"}}.
type apiError struct {
	Status  int    `json:"-"`
	Type    string `json:"type"`
	Message string `json:"message"`
}

func (e *apiError) Error() string { return e.Type + ": " + e.Message }

// invalid is a 400 invalid_request_error.
func invalid(msg string) *apiError {
	return &apiError{http.StatusBadRequest, "invalid_request_error", msg}
}

// tooLong is a 400 context_length_exceeded.
func tooLong(msg string) *apiError {
	return &apiError{http.StatusBadRequest, "context_length_exceeded", msg}
}

// unsupported is a 400 unsupported.
func unsupported(msg string) *apiError {
	return &apiError{http.StatusBadRequest, "unsupported", msg}
}

// unauthorized is a 401: the admin token is missing or wrong.
func unauthorized() *apiError {
	return &apiError{http.StatusUnauthorized, "unauthorized", "this needs the admin token (Authorization: Bearer <token>)"}
}

// addrs matches IP addresses with or without a port, as Go's net errors print them: 10.0.0.3:51544, [fe80::1%en0]:7100,
// and bare IPv6 (full, or compressed with ::).
var addrs = regexp.MustCompile(`\[[0-9a-fA-F.]*:[0-9a-fA-F:.]*(%[\w.-]+)?\](:\d+)?|\b\d{1,3}(\.\d{1,3}){3}(:\d+)?` +
	`|(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{1,4}|(?:[0-9a-fA-F]{1,4}:)+:(?:[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4})*)?|::(?:[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4})*)`)

// redact replaces the IP addresses in s with "<addr>". Bridge errors and event messages quote transport errors that
// name peers' addresses, which only admins may see. Colon-separated decimal groups alone (a clock time, host:port text
// such as "localhost:7100: key refused") are not addresses and stay.
func redact(s string) string {
	return addrs.ReplaceAllStringFunc(s, func(m string) string {
		if m[0] == '[' || strings.ContainsAny(m, ".abcdefABCDEF") || strings.Contains(m, "::") || strings.Count(m, ":") == 7 {
			return "<addr>"
		}
		return m
	})
}

// classify maps an error of a bridge call (or of generation) to what the client gets; nil when the client is gone.
// The bridge's errors arrive as rpc.ServerError text and are told apart by their stable proto prefixes. Addresses in
// the text are redacted: any client may read it.
func classify(err error) *apiError {
	var ae *apiError
	var se rpc.ServerError
	switch {
	case err == nil, errors.Is(err, context.Canceled):
		return nil
	case errors.As(err, &ae):
		return ae
	case errors.As(err, &se):
		msg := redact(string(se))
		switch {
		case strings.HasPrefix(msg, wire.ErrIncomplete), strings.HasPrefix(msg, wire.ErrNoModel):
			return &apiError{http.StatusServiceUnavailable, "pipeline_incomplete", msg}
		case strings.HasPrefix(msg, wire.ErrSessionLost):
			return &apiError{http.StatusServiceUnavailable, "session_lost", msg}
		case strings.HasPrefix(msg, wire.ErrBusy):
			return &apiError{http.StatusServiceUnavailable, "pipeline_busy", msg}
		}
		return &apiError{http.StatusBadGateway, "bridge_error", msg}
	case errors.Is(err, auth.ErrRefused), errors.Is(err, auth.ErrPending):
		return &apiError{http.StatusServiceUnavailable, "bridge_unauthorized", redact(err.Error())}
	}
	return &apiError{http.StatusServiceUnavailable, "bridge_unavailable", redact(err.Error())}
}

// A lost consumer may still be redialing when the first replay starts. Only retry admission failures
// during replay: a new request on an incomplete or busy pipeline still gets an immediate response.
func retryGeneration(err error, replaying bool) bool {
	e := classify(err)
	return e != nil && (e.Type == "session_lost" || replaying && (e.Type == "pipeline_incomplete" || e.Type == "pipeline_busy"))
}

// writeJSON writes v with the given status.
func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

// writeError writes e as the error document; a nil e (the client is gone) writes nothing.
func writeError(w http.ResponseWriter, e *apiError) {
	if e != nil {
		writeJSON(w, e.Status, map[string]any{"error": e})
	}
}

// fail writes the error of a bridge call.
func fail(w http.ResponseWriter, err error) { writeError(w, classify(err)) }
