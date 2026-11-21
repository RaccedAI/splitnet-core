package wire

import "time"

// Method names of the Bridge service, served by a bridge to servers (all) and to pull clients (Composition, Manifest,
// Read, Done).
const (
	BridgeRun         = "Bridge.Run"
	BridgeNext        = "Bridge.Next"
	BridgeFree        = "Bridge.Free"
	BridgeComposition = "Bridge.Composition"
	BridgeRequests    = "Bridge.Requests"
	BridgeApprove     = "Bridge.Approve"
	BridgeDeny        = "Bridge.Deny"
	BridgeEvents      = "Bridge.Events"
	BridgeManifest    = "Bridge.Manifest"
	BridgeRead        = "Bridge.Read"
	BridgeDone        = "Bridge.Done"
)

// Why a session's generation ended.
const (
	WhyStop   = "stop"   // the head sampled one of the stop ids (the last token reported)
	WhyLength = "length" // MaxNew tokens were generated
	WhyLost   = "lost"   // a consumer or bridge on its path left, or it stalled: a new session can replay it
	WhyFailed = "failed" // a stage refused or failed it: a replay would fail the same way
	WhyFreed  = "freed"  // its server freed it or went away
)

// Sampling is how the head turns its logits into tokens. The draw of step k depends on (Seed, k) alone, so a session
// that replays another's tokens and starts at Step0 continues its sequence.
type Sampling struct {
	Temp, TopP float32
	TopK       int
	Seed       int64
	Step0      int     // steps taken before this session: its first token is step Step0
	Stop       []int32 // ids that end the generation
	MaxNew     int     // most tokens to generate
	MaxToken   int32   // ids at or above it are padding rows and are never sampled (0: no limit)
}

// RunArgs starts a session: the bridge picks one consumer per chunk, has them run Tokens through the model and
// generate until a stop id or MaxNew tokens. Session is the server's name for it, a random number; Model "" means the
// only hosted model. Run returns once every stage has taken the session and the tokens are on their way.
type RunArgs struct {
	Session uint64
	Model   string
	Tokens  []int32
	Sampling
}

// RunReply names the model and the consumers the session runs on, in pipeline order.
type RunReply struct {
	Model string
	Path  []string
}

// Hop is one stage's part in a pass, as its consumer measured it: when the frame arrived, when its engine pass began
// and when the result was handed on, in nanoseconds of that consumer's clock. Across consumers the clocks differ, so
// the time between one hop's Send and the next one's Recv is exact only as a sum round the ring. Byte counts are
// payload sizes. Direct says the frame came in over a direct link, not through the relay.
type Hop struct {
	Index    int    `json:"chunk"` // 0-based position of the stage on the path
	Consumer string `json:"consumer"`
	Layers   Range  `json:"layers"`
	Pos      int    `json:"pos"`
	T        int    `json:"t"`
	InBytes  int    `json:"in_bytes"`
	OutBytes int    `json:"out_bytes"`
	Recv     int64  `json:"recv_ns"`
	Start    int64  `json:"start_ns"`
	Send     int64  `json:"send_ns"`
	Direct   bool   `json:"direct"`
}

// TokenEvent is one generated token with the hops of everything that ran since the token before: the prompt's passes
// for the first, one decode step for the others.
type TokenEvent struct {
	Step int
	ID   int32
	Hops []Hop
}

// NextArgs long-polls a session for the tokens after the first After of them, waiting up to Wait (at most 30 s).
type NextArgs struct {
	Session uint64
	After   int
	Wait    time.Duration
}

// NextReply returns the tokens generated since. Done says the session has ended, and Why how (the Why constants);
// Err is the detail when it was lost or failed.
type NextReply struct {
	Tokens []TokenEvent
	Done   bool
	Why    string
	Err    string
}

// PeerInfo identifies a connected server, pull client or peer bridge, or the bridge itself.
type PeerInfo struct {
	ID     string    `json:"id"`
	Key    string    `json:"key,omitempty"`
	Host   string    `json:"host"`
	Addr   string    `json:"addr,omitempty"`
	Role   string    `json:"role"`
	Joined time.Time `json:"joined"`
}

// ConsumerStatus is one consumer of a chunk group as the composition reports it. Seed marks one that only seeds the
// chunk's files, Bridge the bridge it is attached to when that is a peer of the one asked, and NAT how its peers can
// reach it ("direct", "mapped", "stun", or "" when it has no UDP).
type ConsumerStatus struct {
	ID          string    `json:"id"`
	Key         string    `json:"key,omitempty"`
	Host        string    `json:"host"`
	Addr        string    `json:"addr,omitempty"`
	Sessions    int       `json:"sessions"`
	MaxSessions int       `json:"max_sessions"`
	Joined      time.Time `json:"joined"`
	LastSeen    time.Time `json:"last_seen"`
	Seed        bool      `json:"seed,omitempty"`
	Bridge      string    `json:"bridge,omitempty"`
	NAT         string    `json:"nat,omitempty"`
}

// ChunkGroup is one layer range of a model and the consumers hosting it.
type ChunkGroup struct {
	Layers    Range            `json:"layers"`
	Embed     bool             `json:"embed"`
	Head      bool             `json:"head"`
	Consumers []ConsumerStatus `json:"consumers"`
}

// ModelComposition is one hosted model: its chunk groups and whether they tile it. Problem is the exact error text
// (an ErrIncomplete message) when they do not.
type ModelComposition struct {
	ID       string       `json:"id"`
	NLayers  int          `json:"nlayers"`
	Hidden   int          `json:"hidden"`
	Vocab    int          `json:"vocab"`
	Complete bool         `json:"complete"`
	Problem  string       `json:"problem,omitempty"`
	Missing  []Range      `json:"missing,omitempty"`
	Chunks   []ChunkGroup `json:"chunks"`
}

// DownloadInfo is one chunk download in flight through the bridge.
type DownloadInfo struct {
	ID       string    `json:"id"`
	Model    string    `json:"model"`
	Layers   Range     `json:"layers"`
	Consumer string    `json:"consumer"`
	Client   string    `json:"client"`
	File     string    `json:"file"`
	Bytes    int64     `json:"bytes"`
	Total    int64     `json:"total"`
	Started  time.Time `json:"started"`
	Updated  time.Time `json:"updated"`
}

// Composition is everything a bridge knows of the network: the models with their chunk groups (its own consumers and
// its peers'), the bridges it peers with, the connected servers and pull clients, and the downloads in flight.
// Pending connection requests are not part of it (Requests is admin-only).
type Composition struct {
	Bridge    PeerInfo           `json:"bridge"`
	Peers     []PeerInfo         `json:"peers"`
	Models    []ModelComposition `json:"models"`
	Servers   []PeerInfo         `json:"servers"`
	Pulls     []PeerInfo         `json:"pulls"`
	Downloads []DownloadInfo     `json:"downloads"`
}

// ConnRequest is a peer whose key the bridge does not admit yet. It lives 30 s past the peer's last retry.
type ConnRequest struct {
	ID        string        `json:"id"`
	Key       string        `json:"key"`
	Host      string        `json:"host"`
	Addr      string        `json:"addr"`
	Role      string        `json:"role"`
	First     time.Time     `json:"first"`
	Last      time.Time     `json:"last"`
	ExpiresIn time.Duration `json:"expires_in_ns"`
}

// ApproveArgs admits the key of the pending request ID for the role it asked for; Comment goes into authorized_keys
// (defaults to the request's host).
type ApproveArgs struct {
	ID, Comment string
}

// DenyArgs refuses the pending request ID for a while.
type DenyArgs struct {
	ID string
}

// ManifestArgs asks for the files of chunk number Chunk (1-based, in layer order) of Model.
type ManifestArgs struct {
	Model string
	Chunk int
}

// ManifestReply opens a download: its id, the consumer serving it, the layer range and the files with sizes and hashes.
type ManifestReply struct {
	Download, Model, Consumer string
	Layers                    Range
	Files                     []FileInfo
}

// DownloadRead asks for Len bytes (at most MaxReadLen) of a file of a download from Off.
type DownloadRead struct {
	Download, File string
	Off            int64
	Len            int
}

// DoneArgs ends a download; Err is empty when it succeeded.
type DoneArgs struct {
	Download, Err string
}

// EventsArgs long-polls for events with Seq > After, waiting up to Wait (at most 30 s) for one to arrive.
type EventsArgs struct {
	After uint64
	Wait  time.Duration
}

// EventsReply returns up to 256 events; Next is the last Seq returned (or After when none); Lost says the ring no longer
// holds everything after After, so the client should refetch the composition.
type EventsReply struct {
	Events []Event
	Next   uint64
	Lost   bool
}
