package consumer

import "splitmeshai/internal/wire"

// Session is one sequence's state on the engine: its next position and the device memory it holds. The consumer
// releases every session it creates exactly once.
type Session interface {
	Pos() int
	Bytes() int64
	BytesAt(n int) int64   // what the session will hold once it reaches n positions, cache growth included
	CopyBytes(n int) int64 // a fresh copy at n positions; at 0, just the state a mark copies
	Release()
}

// Request is one session's share of an engine pass: T tokens (Tokens on the chunk with the embedding, else T*Hidden
// floats of X) at the session's position, and what to return for the last row. Head asks the chunk with the output
// layer for it: the TopK best candidates below MaxToken (0: no limit) when TopK > 0, in falling order of logit, else
// every logit. The engine fills Hidden (Head false), Logits (Head, TopK 0) or TopIDs and TopLogits (Head, TopK > 0),
// or Err when it rejected this request. Quiet asks for none of these: nothing reads what the pass gives, as on the
// head's chunk before a prompt's last pass. MarkAt > 0 asks for a mark of the session's state after that many of its T
// rows (T for the end of the pass; fewer only in a request of several rows): the engine sets Mark to it, or leaves it
// nil when it rejected the request or could not take the mark. The consumer owns a Mark it is handed.
//
// Window leaves the request's rows pending: the session's next pass may go on from any of them (Engine.Rollback). It
// has 2 to Config.Window rows and no mark, and comes alone in its batch unless Config.Mix says the engine takes it with
// others. Rows, with Head, asks for what the last row gets for every row, one row's after the other's. IDs, for an
// engine that drafts (Drafter) on a chunk without the embedding, are the rows' token ids.
type Request struct {
	Session  Session
	Tokens   []int32
	X        []float32
	T        int
	Head     bool
	TopK     int
	MaxToken int32
	MarkAt   int
	Window   bool
	Rows     bool
	IDs      []int32
	Quiet    bool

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
	// NewBytes is the device memory a new session holds once it reaches n positions, cache growth included.
	NewBytes(n int) int64
	// Forward runs every request of batch in one pass and advances each session by its T. A batch of several holds
	// distinct sessions: single-row steps that share Head and MaxToken, and, where Config.Mix says the engine takes
	// them, windows beside those, and one request of several rows (or a session's first) before them, which is no
	// window and asks for no row's candidates but its last's, with their MaxToken when it has Head. A request the
	// engine rejects gets Err; a non-nil return means the device failed (the sessions are undefined then), and the
	// consumer stops.
	Forward(batch []*Request) error
	// Fork starts a new session as a copy of s at its mark m, at m's position with the state s had there; s and m stay
	// as they are.
	Fork(s Session, m Mark) (Session, error)
	// Rewind puts a mark of the session back: the session is at the mark's position again, with the state it had
	// there, and runs on from it. It refuses a mark past the session's position.
	Rewind(Session, Mark) error
	// Rollback has the session go on from pos, a position among the rows its last pass left pending (Request.Window)
	// or the one before them: the rows from pos on are dropped. An engine refuses any other position but the
	// session's own, and so every one when it keeps no rows pending.
	Rollback(s Session, pos int) error
}

// Tapper is an engine that captures DSpark visit taps and carries them on the hidden hop.
type Tapper interface {
	SetTaps(taps []int)
	Hop() int
}

// Drafter is what an Engine whose chunk has the model's MTP head offers besides: guesses of sessions' next tokens,
// which cost a fraction of a pass. The consumer calls it from the goroutine that calls Forward, between two passes.
type Drafter interface {
	// Draft rolls each session of batch, distinct ones, back to its Pos (Engine.Rollback) and guesses the N tokens that
	// follow its Token there, where Token is what the session's next pass runs first: IDs gets as many as the engine
	// has, in order, or Err why it has none.
	Draft(batch []*Draft)
}

// Draft is one session's share of a Drafter's pass.
type Draft struct {
	Session Session
	Pos     int
	Token   int32
	N       int

	IDs []int32
	Err error
}

// Saver is what an Engine offers besides that can take a session back past its last pass: to the rows that pass's own
// start had pending. A stage needs that for a window that runs ahead of the one before it being settled (stage). The
// consumer calls it from the goroutine that calls Forward, between two passes.
type Saver interface {
	// Reserve makes room on the device for what Save keeps of the session, once: SaveBytes more than the session held.
	// A session that has it saves without asking for memory.
	Reserve(Session) error
	// Save keeps the session's state as it is, the rows its last pass left pending included, in place of what it kept
	// before. What it kept is good until the second pass of the session from then has run, or the session is rewound.
	Save(Session) error
	// Restore puts back what Save kept at position pos: the session is there again, with the rows pending then. It
	// refuses when nothing good is kept from pos, and the session then stays as it is.
	Restore(s Session, pos int) error
	// SaveBytes is the device memory that Reserve, or a first Save without it, takes on top of what the session holds:
	// none once it has been taken. A nil session is one not yet created.
	SaveBytes(Session) int64
	// Saved is the position of what Save kept, while that is good, else 0.
	Saved(Session) int
}

// Router is what an Engine whose chunk has routed experts offers besides: a report of them, and a way to steer their
// routers. The consumer calls both from the goroutine that calls Forward, between two passes.
type Router interface {
	MoE() wire.MoE
	// Steer replaces the steering in force, or returns why the chunk cannot take this one, having changed nothing.
	Steer(wire.Steer) error
}
