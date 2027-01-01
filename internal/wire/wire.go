// Package wire holds everything that crosses a connection: the net/rpc types a server or a pull client exchanges with
// its bridge (rpc.go), the messages of the duplex stream between a consumer and its bridge and between two bridges
// (msg.go, conn.go), and the frames that pipeline stages hand each other (frame.go). It carries no logic beyond
// encoding, so every binary can import it without pulling in anything else.
package wire

import "fmt"

// Limits both ends of a connection agree on.
const (
	// Proto is the version of the duplex protocol; a Hello with another one is refused.
	Proto = 1
	// MaxT is the most tokens one pass may carry.
	MaxT = 4096
	// MaxTokens is the most tokens a session may be fed at once: its prompt, which the first stage cuts into passes.
	MaxTokens = 65536
	// MaxFrame is the largest frame, so the most hidden state one pass may hand on.
	MaxFrame = 8 << 20
	// MaxAhead is the most passes of one prompt that may be under way on a path at once (Assign.Ahead), and the most
	// frames a stage holds that came ahead of its position.
	MaxAhead = 8
	// MaxMsg is the largest message of the duplex stream: a relayed frame and its envelope.
	MaxMsg = MaxFrame + 64<<10
	// MaxJSON is the largest message of that stream as JSON, in which a frame is base64.
	MaxJSON = MaxMsg/3*4 + 4096
	// ConsumerReadLen is the largest piece of a file a bridge asks a consumer for.
	ConsumerReadLen = 1 << 20
	// MaxReadLen is the largest piece of a file a pull client asks a bridge for.
	MaxReadLen = 4 << 20
)

// Stable prefixes of the errors a bridge returns. net/rpc only carries strings, so callers match these prefixes; the
// text after the colon says what exactly is wrong.
const (
	// ErrIncomplete: the model's consumers do not tile it, e.g. "pipeline incomplete: model \"x\": no consumer hosts
	// layers [8,16) (have [0,8)x2 [16,24)x1)".
	ErrIncomplete = "pipeline incomplete"
	// ErrSessionLost: a consumer or bridge the session ran through left, or had no room for one of its frames; the
	// server replays it on a new session.
	ErrSessionLost = "session lost"
	// ErrBusy: every consumer of some range is at its session limit.
	ErrBusy = "pipeline busy"
	// ErrNoSource, anywhere in a refused copy's error: its source (RunArgs.From) is gone, or has no prefix mark there.
	ErrNoSource = "no source to copy"
	// ErrNoModel: no consumer hosts the requested model.
	ErrNoModel = "no such model"
	// ErrTwin: a bridge refuses a peer's connection because the two keep the one that the other of them dialed.
	ErrTwin = "twin connection"
	// ErrSteer: a steering that its consumer cannot take, or a consumer that cannot be steered; the caller's mistake.
	ErrSteer = "bad steering"
)

// Empty is the argument or reply of methods that carry nothing.
type Empty struct{}

// Range is the half-open layer range [Layer0, Layer1).
type Range struct {
	Layer0 int `json:"layer0"`
	Layer1 int `json:"layer1"`
}

// String formats the range as "[a,b)".
func (r Range) String() string { return fmt.Sprintf("[%d,%d)", r.Layer0, r.Layer1) }

// Valid reports whether the range is non-empty and lies inside a model of n layers.
func (r Range) Valid(n int) bool { return 0 <= r.Layer0 && r.Layer0 < r.Layer1 && r.Layer1 <= n }

// Info describes what a consumer process hosts. The consumer fills everything but ID, Key and Addr, which its bridge
// sets from the connection: ID is the node id, "<bridge fingerprint>:<key fingerprint>-<n>", which names the consumer
// to every bridge of the network. Vocab is the model's vocab_size on every consumer, head or not. A seeder (Seed)
// only serves the chunk's files to pull clients: it loaded no weights and takes no sessions. Arch, Context, Experts
// and ExpertsUsed describe the model for whoever looks at the network: its architecture, its context length, and the
// routed experts of each layer with how many a token runs (0 for a dense model, and from a consumer older than
// these fields, which says none of the four). Encs is how it reads hidden states besides raw, a bit per encoding
// (bit EncFP4 for EncFP4): none from a consumer older than the encodings, to which every stage then sends raw. Its
// bit EncRows says that it reads as many rows as a frame holds in its encoding, not only as many as fit raw, its
// bit EncInner that it marks its state at a row inside a pass, its bit EncAhead that it holds a frame that comes
// ahead of its position until its turn, and its bit EncSpec that it runs a window ahead of the one before it being
// settled and follows a head's turns. Keep is how many sessions it keeps for a continue after
// their run (wire.Keep): 0 from one that keeps none, or that is older than kept sessions. A bridge older than them
// does not know the field either, so it never passes it on to its peers: Keep > 0 also says that every bridge between
// the consumer and the one that reads it forwards Keep. Window is how many rows of a pass it keeps pending, so that
// the pass after it may go on from any of them: 0 from one that keeps none, started without -draft or built before
// windows, and from behind a bridge that old. Fork says that it marks a prefix (Assign.Prefix) and starts a session as a
// copy of another's state there (Assign.From); like Keep it also says that every bridge on the way passes both on.
type Info struct {
	ID          string `json:"id"`
	Key         string `json:"key,omitempty"`
	Addr        string `json:"addr,omitempty"`
	Model       string `json:"model"`
	ConfigHash  string `json:"config_hash"`
	Layers      Range  `json:"layers"`
	NLayers     int    `json:"nlayers"`
	Hidden      int    `json:"hidden"`
	Embd        int    `json:"embd,omitempty"`
	Taps        []int  `json:"taps,omitempty"`
	Vocab       int    `json:"vocab"`
	HasEmbed    bool   `json:"embed"`
	HasHead     bool   `json:"head"`
	Host        string `json:"host"`
	MaxSessions int    `json:"max_sessions"`
	ServesFiles bool   `json:"serves_files"`
	Seed        bool   `json:"seed,omitempty"`
	Arch        string `json:"arch,omitempty"`
	Context     int    `json:"context,omitempty"`
	Experts     int    `json:"experts,omitempty"`
	ExpertsUsed int    `json:"experts_used,omitempty"`
	Encs        uint8  `json:"encs,omitempty"`
	Keep        int    `json:"keep,omitempty"`
	Window      int    `json:"window,omitempty"`
	Fork        bool   `json:"fork,omitempty"`
}

// Hop is the floats of one hidden-state row: Info.Hidden, plus one embedding row for each DSpark tap.
func (in Info) Hop() int {
	if len(in.Taps) == 0 || in.Embd <= 0 {
		return in.Hidden
	}
	return in.Hidden + len(in.Taps)*in.Embd
}

// FileInfo describes one file a consumer serves.
type FileInfo struct {
	Name   string `json:"name"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

// Manifest lists the files of the chunk a consumer serves.
type Manifest struct {
	Files []FileInfo
}

// ReadArgs asks for Len bytes (at most ConsumerReadLen) of a served file from Off.
type ReadArgs struct {
	Name string
	Off  int64
	Len  int
}

// ReadReply carries the bytes read; a short read means the end of the file.
type ReadReply struct {
	Data []byte
}
