package server

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"time"
)

// sseWriteTimeout bounds one write of a stream, so a client that stops reading cannot hold a generation slot.
const sseWriteTimeout = 30 * time.Second

// sseWriter writes a text/event-stream response. The stream opens (status 200, headers, then head) with its first
// event, so a request that fails before any can still answer with the error's own status (fail). The first write
// error sticks: later writes are dropped and cancel (if set) is called, which stops the generation feeding the stream.
type sseWriter struct {
	w      http.ResponseWriter
	rc     *http.ResponseController
	cancel context.CancelFunc
	head   string // events sent first when the stream opens
	open   bool
	err    error
}

// newSSE prepares a stream on w; nothing is sent before its first event.
func newSSE(w http.ResponseWriter, cancel context.CancelFunc, head string) *sseWriter {
	return &sseWriter{w: w, rc: http.NewResponseController(w), cancel: cancel, head: head}
}

// sseEvent is v as one "data:" event.
func sseEvent(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		b, _ = json.Marshal(map[string]any{"error": &apiError{Type: "internal_error", Message: err.Error()}})
	}
	return "data: " + string(b) + "\n\n"
}

// data sends v as one "data:" event.
func (e *sseWriter) data(v any) { e.write(sseEvent(v)) }

// write sends s (already in event-stream form) and flushes it, opening the stream first.
func (e *sseWriter) write(s string) {
	if e.err != nil {
		return
	}
	if !e.open {
		e.open = true
		e.w.Header().Set("Content-Type", "text/event-stream")
		e.w.Header().Set("Cache-Control", "no-cache")
		e.w.WriteHeader(http.StatusOK)
		s = e.head + s
	}
	e.rc.SetWriteDeadline(time.Now().Add(sseWriteTimeout)) // not supported by every writer: then there is none
	if _, e.err = io.WriteString(e.w, s); e.err == nil {
		e.err = e.rc.Flush()
	}
	if e.err != nil && e.cancel != nil {
		e.cancel()
	}
}

// fail reports the error of a generation: as a final {"error": ...} event once the stream is open, else as the error
// document with its HTTP status. A client that is gone gets nothing.
func (e *sseWriter) fail(err error) {
	switch ae := classify(err); {
	case ae == nil:
	case e.open:
		e.data(map[string]any{"error": ae})
	default:
		writeError(e.w, ae)
	}
}

// close clears the write deadline: net/http keeps it for the next request on the connection otherwise.
func (e *sseWriter) close() { e.rc.SetWriteDeadline(time.Time{}) }
