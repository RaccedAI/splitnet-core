package consumer

import "splitmeshai/internal/wire"

// Session is one sequence's state on the engine: its next position and the device memory it holds. The consumer
// releases every session it creates exactly once.
type Session interface {
	Pos() int
	Bytes() int64
	BytesAt(n int) int64 // what the session will hold once it reaches n positions, cache growth included
	Release()
}

// Request is one session's share of an engine pass: T tokens (Tokens on the chunk with the embedding, else T*Hidden
// floats of X) at the session's position, and what to return for the last row. Head asks the chunk with the output
// layer for it: the TopK best candidates below MaxToken (0: no limit) when TopK > 0, in falling order of logit, else
// every logit. The engine fills Hidden (Head false), Logits (Head, TopK 0) or TopIDs and TopLogits (Head, TopK > 0),
// or Err when it rejected this request. MarkAt > 0 asks for a mark of the session's state after that many of its T
// rows (T for the end of the pass; fewer only when the request is alone in its batch): the engine sets Mark to it, or
// leaves it nil when it rejected the request or could not take the mark. The consumer owns a Mark it is handed.
type Request struct {
	Session  Session
	Tokens   []int32
	X        []float32
	T        int
	Head     bool
	TopK     int
	MaxToken int32
	MarkAt   int

	Mark           Mark
	Hidden, Logits []float32
	TopIDs         []int32
	TopLogits      []float32
	Err            error
}

// Mark is a copy of a session's state at one position (Request.MarkAt), held in device memory: Bytes of it. Release
// frees it, and may be called again.
type Mark interface {
	Pos() int
	Bytes() int64
	Release()
}

// Engine runs a chunk's layers. The consumer calls it from one goroutine at a time.
type Engine interface {
	// NewSession allocates the state of a new sequence at position 0.
	NewSession() (Session, error)
	// Forward runs every request of batch in one pass and advances each session by its T. len(batch) > 1 only when
	// every T == 1, the sessions are distinct and they share Head and MaxToken. A request the engine rejects gets Err; a
	// non-nil return means the device failed (the sessions are undefined then), and the consumer stops.
	Forward(batch []*Request) error
	// KVBytesPerPos is the device memory one more position costs a session.
	KVBytesPerPos() int64
	// Rewind puts a mark of the session back: the session is at the mark's position again, with the state it had
	// there, and runs on from it. It refuses a mark past the session's position.
	Rewind(Session, Mark) error
}

// Router is what an Engine whose chunk has routed experts offers besides: a report of them, and a way to steer their
// routers. The consumer calls both from the goroutine that calls Forward, between two passes.
type Router interface {
	MoE() wire.MoE
	// Steer replaces the steering in force, or returns why the chunk cannot take this one, having changed nothing.
	Steer(wire.Steer) error
}
