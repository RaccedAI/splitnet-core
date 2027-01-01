package wire

import "time"

// Msg is the one message type of the duplex stream between a consumer and its bridge and between two bridges: an
// envelope with exactly one of its pointers set. A call sets ID and its answer Re (Conn.Call); the others go one way.
//
// To names the node a message is for when that is not the receiver itself: a bridge passes it on to its own consumer,
// to the peer bridge the node id names, or to the session's home bridge. From is the node a relayed message came from,
// set by the bridge that took it from its consumer, never by the consumer.
//
// The json tags are for a browser, which gets these messages as JSON (NewJSONConn): what a message does not set is
// left out of it, and a session's number is a string of digits there, since servers pick it at random among 64 bits
// and a number of JavaScript's is exact only up to 2^53. gob reads no tags.
type Msg struct {
	ID, Re   uint64 `json:",omitempty"`
	Err      string `json:",omitempty"` // of a call that failed; without Re: why the sender hangs up
	From, To string `json:",omitempty"`
	Ping     bool   `json:",omitempty"` // nothing else: the heartbeat of a quiet connection, or with an ID a probe to answer (Conn.Ping)

	Hello    *Hello        `json:",omitempty"`
	Welcome  *Welcome      `json:",omitempty"`
	Announce *Announce     `json:",omitempty"`
	Registry *Registry     `json:",omitempty"`
	Assign   *Assign       `json:",omitempty"`
	Assigned *Assigned     `json:",omitempty"`
	End      *End          `json:",omitempty"`
	Keep     *Keep         `json:",omitempty"`
	Kept     *Kept         `json:",omitempty"`
	Relay    *Relay        `json:",omitempty"`
	Token    *Token        `json:",omitempty"`
	Progress *Progress     `json:",omitempty"`
	Fail     *Fail         `json:",omitempty"`
	Link     *Link         `json:",omitempty"`
	Links    *Links        `json:",omitempty"`
	MoE      *MoECall      `json:",omitempty"` // a call, answered with Stats
	Steer    *Steer        `json:",omitempty"` // a call, answered with Stats: the report after the steering
	Stats    *MoE          `json:",omitempty"`
	Manifest *ManifestCall `json:",omitempty"`
	Files    *Manifest     `json:",omitempty"`
	Read     *ReadArgs     `json:",omitempty"`
	Data     *ReadReply    `json:",omitempty"`
}

// Hello opens a connection, as a call: a consumer says what it hosts, a bridge that it peers. The answer is a Welcome,
// or an error that says why the bridge will not have it.
type Hello struct {
	Proto int
	Info  *Info // a consumer's chunk; nil from a bridge
}

// Welcome answers a Hello. Node is the consumer's node id; to a bridge it is the answering bridge's fingerprint.
type Welcome struct {
	Node string
}

// How a consumer's peers can reach its UDP socket.
const (
	NATDirect = "direct" // its bridge sees the address it sends from
	NATMapped = "mapped" // behind a NAT that granted a port mapping (NAT-PMP)
	NATStun   = "stun"   // behind a NAT: both sides send at once to the address its bridge saw (a hole punch)
)

// Announce is how a consumer's UDP socket can be reached: the address its bridge saw (or its NAT mapped), its own
// local address, which of the three it is, and the X25519 public key its links are sealed with. A consumer without
// UDP announces nothing and is only ever relayed to.
type Announce struct {
	Addr, Local string
	Kind        string
	Pub         []byte
}

// Node is one consumer as its bridge tells a peer bridge about it. RTT is the round trip of its connection to that
// bridge, and Links what it last said of its direct links (Links.RTT); 0 and none while they are not known. Kept counts
// the sessions it keeps (Keep), which Sessions does not.
type Node struct {
	Info     Info // ID is the node id
	Sessions int
	Kept     int
	Joined   time.Time
	Announce *Announce
	RTT      time.Duration
	Links    map[string]time.Duration
}

// Registry is every consumer attached to the sending bridge, and nothing it heard from others. It replaces what the
// receiver knew of that bridge.
type Registry struct {
	Nodes []Node
}

// Assign makes a consumer a stage of a session: it takes frames from Pred, runs its layers and hands the result to
// Succ. First cuts the tokens it is fed into passes of at most Pass; Head samples (Sampling) and closes the ring by
// sending each token, and "next" after a pass that is not the prompt's last, to its Succ, the first stage. Index is
// the stage's place on the path, and Enc how it encodes the hidden states it sends (EncRaw, EncDeflate, EncFP4): what
// Succ reads, by its Info. The consumer answers with Assigned.
//
// Marks are positions at which every stage takes a mark, a copy of the session's state there: a pass holds at most
// one, and every stage marks at its row. The first stage ends a pass at a mark that is not at the pass's end unless
// Inner says that every stage of the path marks inside a pass (EncInner), or the stage is the whole path: an older
// bridge never sets Inner, and the first stage then ends a pass at each mark as before. At > 0 continues a session
// the stage keeps (Keep): it goes back to its mark at At, or stays where it is when that is At, before it answers.
// Run counts the session's runs, 0 for its first and one more for each continue: every frame carries it, and a stage
// drops the frames of another run.
//
// Window is how many rows of a pass every stage of the path keeps pending (Info.Window, the least of them; 0 when one
// keeps none): a pass of 2 to Window rows that holds no mark is a window, and the frame after it may start anywhere
// past the window's first row, which says that only the rows before it count. A head that drafts sends the token it
// sampled and its guesses of the next ones as one frame of tokens, which the stages run as a window; it then picks a
// token for each row, keeps the rows whose guess was the pick before, and starts its next frame behind them. To a
// head that is not the first stage, the bridge sends the session's tokens as it sends them to the first, since the
// head's guesses read them.
//
// Prefix > 0 is a position at which every stage takes a mark besides Marks, which it holds until the session ends and
// counts toward no limit: where the part of the prompt ends that other sessions may share. A pass holds no mark of
// Marks besides it. From > 0 starts the session as a copy of the session From's state at From's prefix mark, which is
// at At: the stage holds From, running or kept, copies it before it answers, and leaves it as it is. A bridge sets
// either only when every stage of the path says Info.Fork.
//
// Ahead is how many passes of a prompt the first stage may have under way at once: it runs the next one as soon as it
// has handed one on, while fewer than that many wait for the head's "next", which so no longer starts each pass but
// says that one went through. 0 and 1 are one pass at a time, as before. A bridge sets more only on a path of several
// stages that all say EncAhead: frames then reach a stage out of order, a small one over a link before a large one
// through the relay.
//
// Spec > 0 lets a head send a window ahead: when its guesses are more than a window holds (those it looks up, after a
// long run), it sends a second window of them right behind the first, marked Frame.Ahead, on the guess that every row
// of the first is right. The stages before it run that window at once, from a state they keep to go back to, and the
// head then counts its turns (Frame.Turn), which tell a stage a frame that takes rows back from a copy of an older
// one. A bridge sets it only where every stage of the path says EncSpec; the stages themselves go by each frame's
// flags, so one that got no Spec, behind a bridge older than the field, follows all the same.
type Assign struct {
	Session     uint64 `json:",string"`
	Home        string // the bridge that runs the session, as the forwarding bridge fills it in
	Index       int
	Pred, Succ  string
	First, Head bool
	Pass        int
	Enc         uint8
	Sampling    *Sampling
	At          int
	Marks       []int
	Inner       bool
	Run         uint16
	Window      int
	From        uint64 `json:",string,omitempty"`
	Prefix      int    `json:",omitempty"`
	Ahead       int    `json:",omitempty"`
	Spec        int    `json:",omitempty"`
	Taps        []int  `json:",omitempty"`
}

// MaxMarks is the most marks a run asks for, and the most a stage holds for a session.
const MaxMarks = 2

// Assigned answers an Assign, from the stage in From: Err "" says the stage is ready, Busy that it is at its session
// limit.
type Assigned struct {
	Session uint64 `json:",string"`
	Busy    bool
	Err     string
}

// End ends a session on a stage, which frees its state.
type End struct {
	Session uint64 `json:",string"`
	Why     string
}

// Keep ends a session's run on a stage without freeing its state, so that a later Assign with At can continue it. The
// stage answers with Kept. Pos, when it is not 0, is the position the session's tokens reach, as its bridge counts
// them: a stage whose last pass was a window keeps its state there, dropping the rows past it that the head did not
// keep, or had no time to say it kept.
type Keep struct {
	Session uint64 `json:",string"`
	Pos     int    `json:",omitempty"`
}

// Kept answers a Keep, from the stage in From: the position its state is at, the positions of the marks it holds
// (ascending, none past Pos), and where its prefix mark is (0: it has none). Err says why the stage keeps nothing; its
// state is gone then.
type Kept struct {
	Session uint64 `json:",string"`
	Pos     int
	Marks   []int
	Err     string
	Prefix  int `json:",omitempty"`
}

// Relay carries a frame for the stage To through the bridges, when the two stages have no direct link or the frame is
// too large for it. The home bridge feeds a session's tokens to its first stage the same way.
type Relay struct {
	Session uint64 `json:",string"`
	Frame   []byte
}

// HopRec is a stage's record of one pass, as frames carry it round the ring: the fields of Hop that only the stage
// knows.
type HopRec struct {
	Stage             uint8
	Direct            bool
	Pos, T            uint32
	In, Out           uint32
	Recv, Start, Send int64
}

// Token is the head's report of a sampled token: the session's Step-th, with the records of every pass since the
// token before. Why is set when it is the last one (WhyStop: this token is a stop id; WhyLength).
type Token struct {
	Session uint64 `json:",string"`
	Step    int
	ID      int32
	Why     string
	Hops    []HopRec
}

// Progress is the head's report that a pass of the prompt went through, which tells the home bridge that the session
// is alive during a long prompt.
type Progress struct {
	Session uint64 `json:",string"`
	Pos     int
}

// Fail ends a session from below: a stage could not run it (Node, Err), or a bridge lost the node. Lost says a new
// session may fare better.
type Fail struct {
	Session uint64 `json:",string"`
	Node    string
	Err     string
	Lost    bool
}

// Link asks a consumer to keep a direct link to the consumer Peer: at one of Addrs, sealed for the public key Pub.
// Passive tells it to stay silent until it hears the peer, so that it never sends into a NAT uninvited. The same
// message again changes nothing.
type Link struct {
	Peer    string
	Addrs   []string
	Pub     []byte
	Method  string
	Passive bool
}

// Links is a consumer's report of its direct links that are up: for each peer consumer the link's round trip, the
// smoothed time from handing it a frame to the peer's confirmation. Only a link that has carried a frame has one, so
// in a ring that is the link to a stage's successor. It replaces the report before it.
type Links struct {
	RTT map[string]time.Duration
}

// MoECall asks a consumer for the report of its routed experts; the answer is a MoE (Msg.Stats).
type MoECall struct{}

// ManifestCall asks a consumer for the files it serves; the answer is a Manifest (Msg.Files).
type ManifestCall struct{}
