package wire

import (
	"fmt"
	"strconv"
	"strings"
	"time"
)

// Method names of the Bridge service, served by a bridge to servers (all) and to pull clients (Composition, Manifest,
// Read, Done).
const (
	BridgeRun         = "Bridge.Run"
	BridgeNext        = "Bridge.Next"
	BridgeFree        = "Bridge.Free"
	BridgeKeep        = "Bridge.Keep"
	BridgeComposition = "Bridge.Composition"
	BridgeRequests    = "Bridge.Requests"
	BridgeApprove     = "Bridge.Approve"
	BridgeDeny        = "Bridge.Deny"
	BridgeEvents      = "Bridge.Events"
	BridgeManifest    = "Bridge.Manifest"
	BridgeRead        = "Bridge.Read"
	BridgeDone        = "Bridge.Done"
	BridgeMoE         = "Bridge.MoE"
	BridgeSteer       = "Bridge.Steer"
)

// Why a session's generation ended.
const (
	WhyStop   = "stop"   // the head sampled one of the stop ids (the last token reported)
	WhyLength = "length" // MaxNew tokens were generated
	WhyLost   = "lost"   // a consumer or bridge on its path left, it stalled, or a bridge had no room for one of its frames: a new session can replay it
	WhyFailed = "failed" // a stage refused or failed it: a replay would fail the same way
	WhyFreed  = "freed"  // its server freed it or went away
)

// Sampling is how the head turns its logits into tokens. The draw of step k depends on (Seed, k) alone, so a session
// that replays another's tokens and starts at Step0 continues its sequence. As JSON the seed is a string of digits,
// like a session's number (Msg).
type Sampling struct {
	Temp, TopP float32
	TopK       int
	Seed       int64   `json:",string"`
	Step0      int     // steps taken before this session: its first token is step Step0
	Stop       []int32 // ids that end the generation
	MaxNew     int     // most tokens to generate
	MaxToken   int32   // ids at or above it are padding rows and are never sampled (0: no limit)
}

// RunArgs starts a session: the bridge picks one consumer per chunk, has them run Tokens through the model and
// generate until a stop id or MaxNew tokens. Session is the server's name for it, a random number; Model "" means the
// only hosted model. Run returns once every stage has taken the session and the tokens are on their way.
//
// Marks are positions, at most MaxMarks of them, past At and up to the end of Tokens, at which every stage takes a mark
// (Assign.Marks). At > 0 continues the session Session that Keep kept, on the path it ran on, from one of the marks or
// the end that Keep reported: Tokens are what comes from position At on.
//
// Prefix > 0, past At and before the end of Tokens, asks every stage for one more mark there, which the session holds
// until it ends, whatever marks come after it: the end of what other sessions may share, such as a long system prompt.
// The reply says whether the path's stages take it. From > 0 starts the new session Session as a copy of the same
// owner's session From, one that Keep kept or one that is still running, at From's prefix mark, which is at At: every
// stage copies its state there, and Tokens are what comes from At on. The copy runs on From's path and asks for no
// Prefix; From stays as it is, also when the copy fails.
type RunArgs struct {
	Session uint64 `json:",string"`
	Model   string
	Tokens  []int32
	Sampling
	At     int
	Marks  []int
	From   uint64 `json:",string,omitempty"`
	Prefix int    `json:",omitempty"`
}

// SessionID is a session's number where it is the whole argument of a call (Bridge.Keep, Bridge.Free). As JSON it may
// come as the Session fields do, a string of digits, or bare; gob sends and reads it as the unsigned integer it is.
type SessionID uint64

func (s *SessionID) UnmarshalJSON(b []byte) error {
	n, err := strconv.ParseUint(strings.Trim(string(b), `"`), 10, 64)
	*s = SessionID(n)
	return err
}

// KeepReply is what a kept session can be continued from (RunArgs.At): the marks every stage holds, and End, the
// position every stage is at, when they all are at the same one (0: they are not). Prefix is where every stage holds the
// session's prefix mark, from which other sessions can start as copies (RunArgs.From); 0: nowhere.
type KeepReply struct {
	Marks  []int
	End    int
	Prefix int `json:",omitempty"`
}

// RunReply names the model and the consumers the session runs on, in pipeline order. Prefix is RunArgs.Prefix when every
// one of them takes a mark there, which they all have once the session's first token is out; 0 when one does not.
type RunReply struct {
	Model  string
	Path   []string
	Prefix int `json:",omitempty"`
}

// Hop is one stage's part in a pass, as its consumer measured it: when the frame arrived, when its engine pass began
// and when the result was handed on, in nanoseconds of that consumer's clock. Across consumers the clocks differ, so
// the time between one hop's Send and the next one's Recv is exact only as a sum round the ring. Byte counts are
// payload sizes. Direct says the frame came in over a direct link, not through the relay; a pass of a prompt that the
// first stage started by itself was brought by no frame, and says that it arrived when it was started, not over a
// link. Ping is what the session's
// home bridge knows of the round trip between the stage before and this one by the way the frame came: the two
// consumers' link when Direct, else their connections to their bridges (and between those); 0 when it does not know.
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
	Ping     int64  `json:"ping_ns,omitempty"`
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
	Session uint64 `json:",string"`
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

// PeerInfo identifies a connected server, pull client or peer bridge, or the bridge itself. RTT is the round trip of
// a peer bridge's connection, as last measured (0: not known).
type PeerInfo struct {
	ID     string        `json:"id"`
	Key    string        `json:"key,omitempty"`
	Host   string        `json:"host"`
	Addr   string        `json:"addr,omitempty"`
	Role   string        `json:"role"`
	Joined time.Time     `json:"joined"`
	RTT    time.Duration `json:"rtt_ns,omitempty"`
}

// ConsumerStatus is one consumer of a chunk group as the composition reports it. Seed marks one that only seeds the
// chunk's files, Bridge the bridge it is attached to when that is a peer of the one asked, and NAT how its peers can
// reach it ("direct", "mapped", "stun", or "" when it has no UDP). RTT is the round trip of its connection to its own
// bridge, as that bridge last measured it (0: not known). Kept counts the sessions it keeps for a continue, which
// Sessions does not.
type ConsumerStatus struct {
	ID          string        `json:"id"`
	Key         string        `json:"key,omitempty"`
	Host        string        `json:"host"`
	Addr        string        `json:"addr,omitempty"`
	Sessions    int           `json:"sessions"`
	MaxSessions int           `json:"max_sessions"`
	Kept        int           `json:"kept,omitempty"`
	Joined      time.Time     `json:"joined"`
	LastSeen    time.Time     `json:"last_seen"`
	Seed        bool          `json:"seed,omitempty"`
	Bridge      string        `json:"bridge,omitempty"`
	NAT         string        `json:"nat,omitempty"`
	RTT         time.Duration `json:"rtt_ns,omitempty"`
}

// ChunkGroup is one layer range of a model and the consumers hosting it.
type ChunkGroup struct {
	Layers    Range            `json:"layers"`
	Embed     bool             `json:"embed"`
	Head      bool             `json:"head"`
	Consumers []ConsumerStatus `json:"consumers"`
}

// ModelComposition is one hosted model: its chunk groups and whether they tile it. Problem is the exact error text
// (an ErrIncomplete message) when they do not. Arch, Context, Experts and ExpertsUsed are what its consumers say of
// it (Info); they are empty while only consumers that do not say are connected.
type ModelComposition struct {
	ID          string       `json:"id"`
	NLayers     int          `json:"nlayers"`
	Hidden      int          `json:"hidden"`
	Vocab       int          `json:"vocab"`
	Arch        string       `json:"arch,omitempty"`
	Context     int          `json:"context,omitempty"`
	Experts     int          `json:"experts,omitempty"`
	ExpertsUsed int          `json:"experts_used,omitempty"`
	Complete    bool         `json:"complete"`
	Problem     string       `json:"problem,omitempty"`
	Missing     []Range      `json:"missing,omitempty"`
	Chunks      []ChunkGroup `json:"chunks"`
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

// Offset moves the score the router of a layer (counted in the model) gives one of its experts, before the picks:
// a positive Delta has tokens pick the expert more and weigh it more, a negative one less, and -100 as good as never.
type Offset struct {
	Layer  int     `json:"layer"`
	Expert int     `json:"expert"`
	Delta  float32 `json:"delta"`
}

// MaxOffsets is the most offsets one Steer carries.
const MaxOffsets = 4096

// Steer is how a consumer's routers are steered, all of it: a Steer replaces the one before. Bias is added to the
// score of the experts that are on the device when a token picks, which chooses experts without changing their
// weights (consumer -expert-bias); Offsets move single experts' scores. Steering holds for every session that runs
// through the consumer, until the next Steer or the consumer's restart.
type Steer struct {
	Bias    float32  `json:"bias"`
	Offsets []Offset `json:"offsets,omitempty"`
}

// Check refuses a steering that a consumer hosting layers, with that many routed experts in each, cannot take.
func (s *Steer) Check(layers Range, experts int) error {
	switch {
	case !(s.Bias >= 0 && s.Bias <= 100): // a NaN is neither
		return fmt.Errorf("a bias of %g: it takes 0 to 100", s.Bias)
	case len(s.Offsets) > MaxOffsets:
		return fmt.Errorf("%d offsets: it takes %d at most", len(s.Offsets), MaxOffsets)
	}
	for _, o := range s.Offsets {
		switch {
		case o.Layer < layers.Layer0 || o.Layer >= layers.Layer1 || o.Expert < 0 || o.Expert >= experts:
			return fmt.Errorf("an offset for expert %d of layer %d: the consumer hosts layers %s with %d experts each", o.Expert, o.Layer, layers, experts)
		case !(o.Delta >= -100 && o.Delta <= 100):
			return fmt.Errorf("an offset of %g: it takes -100 to 100", o.Delta)
		}
	}
	return nil
}

// MoE is a consumer's report of the routed experts of its layers. Paged says only some of them are on the device
// (consumer -gpu-weights): the others are loaded when a token picks them, the picks can be made on the host, and so
// the consumer can be steered. Counted says its passes stop after each layer's routing, which is what counts: Passes,
// Picks (rows x layers x experts per token), and with paging Loads, LoadBytes, the time loading took (Load) and the
// stops in all (Stop), all since the consumer loaded its chunk. Per layer of the chunk: Slots, the experts on the
// device (none: all of them), and LayerLoads. Usage is the picks of each expert, at [layer*Experts+expert] with layer
// counted in the chunk, and Resident a bit per expert in the same order, (Experts+7)/8 bytes a layer, low bit first:
// set for the experts on the device now. Bias and Offsets are the steering in force.
type MoE struct {
	Experts    int           `json:"experts"`
	Used       int           `json:"experts_used"`
	Paged      bool          `json:"paged"`
	Counted    bool          `json:"counted"`
	Bias       float32       `json:"bias"`
	Offsets    []Offset      `json:"offsets,omitempty"`
	Passes     int64         `json:"passes"`
	Picks      int64         `json:"picks"`
	Loads      int64         `json:"loads"`
	LoadBytes  int64         `json:"load_bytes"`
	Load       time.Duration `json:"load_ns"`
	Stop       time.Duration `json:"stop_ns"`
	Slots      []int         `json:"slots,omitempty"`
	LayerLoads []int64       `json:"layer_loads,omitempty"`
	Usage      []uint64      `json:"usage,omitempty"`
	Resident   []byte        `json:"resident,omitempty"`
}

// Sane reports whether the report can be that of a consumer hosting that many layers with that many routed experts
// each: its lengths fit and its numbers are finite, so that it can be shown.
func (m *MoE) Sane(layers, experts int) bool {
	finite := func(v float32) bool { return v-v == 0 }
	fits := func(n, want int) bool { return n == 0 || n == want }
	ok := m.Experts == experts && finite(m.Bias) && fits(len(m.Slots), layers) && fits(len(m.LayerLoads), layers) &&
		fits(len(m.Usage), layers*experts) && fits(len(m.Resident), layers*((experts+7)/8)) && len(m.Offsets) <= MaxOffsets
	for _, o := range m.Offsets {
		ok = ok && finite(o.Delta)
	}
	return ok
}

// SteerArgs steers the routers of the consumer with that node id, one of the bridge's own.
type SteerArgs struct {
	Consumer string
	Steer
}

// ConsumerMoE is one consumer of a model with routed experts: its report (MoE), or why there is none (Err). Bridge
// names the peer bridge it is attached to, which is the one to ask about it and to steer it through.
type ConsumerMoE struct {
	ID     string `json:"id"`
	Host   string `json:"host"`
	Layers Range  `json:"layers"`
	Bridge string `json:"bridge,omitempty"`
	Err    string `json:"error,omitempty"`
	MoE    *MoE   `json:"moe,omitempty"`
}

// MoEReply reports the routed experts of a model's consumers, in layer order: those that host layers and say the
// model has routed experts (Info.Experts), so none for a dense model.
type MoEReply struct {
	Model     string        `json:"model"`
	Consumers []ConsumerMoE `json:"consumers"`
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
