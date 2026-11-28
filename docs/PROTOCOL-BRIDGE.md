# Bridge protocol

What a server and a consumer speak to their bridge. The code is `internal/bridge`; admission is `internal/auth`, and
every type on the wire is in `internal/wire`. The other components: [PROTOCOL-SERVER.md](PROTOCOL-SERVER.md),
[PROTOCOL-CONSUMER.md](PROTOCOL-CONSUMER.md).

A bridge listens on one address (`-listen`, `:7100`):

| Port | Speaks | To |
|---|---|---|
| TCP | TLS 1.3, then Go's `net/rpc` | Servers, pull clients |
| TCP | TLS 1.3, then a stream of messages | Consumers, peer bridges |
| UDP, the same number | STUN | Consumers, which learn the address their UDP socket sends from |

Both TCP protocols are `encoding/gob`, so the structs of `internal/wire` are the schema, and their comments say what
every field means. gob drops a field its reader does not know and leaves one its writer did not send at zero. That is
how builds mix: a field added later reads as zero from an older peer, which is its value for "as before".

## Admission

Every TCP connection starts the same way, whatever its role.

1. **TLS 1.3**, each side with a self-signed certificate of its ed25519 key. Of a certificate only the key and the
   common name are read. The client's common name is `<role>@<hostname>`, the role one of `consumer`, `server`, `pull`
   and `bridge`.
2. **The client checks the bridge's key.** It must be the client's own (one user's processes on one machine), or the
   key that `known_bridges` pins for the address dialed. An address without a line there gets one: the key it shows.
3. **The bridge sends one byte**: `1` admitted, `2` pending, `0` refused. After `2` and `0` it closes.

The bridge admits its own key (in any role but `bridge`) and the keys that `authorized_keys` lists for the role. Any
other key gets `2` and becomes a connection request, which lives 30 s past the client's last try; clients dial again
every 2 s. An admin approves it, which appends the key to `authorized_keys` for the role it asked for, or denies it,
which refuses the key for 10 minutes. A request is for one role and hostname: while it is pending, the same key in
another role gets `0`.

Limits: 5 s for the handshake and the verdict; 32 handshakes at once (`-max-handshakes`) and 4 from one address, past
which a connection is closed before its handshake; 64 pending requests (`-max-requests`) and 4 from one address, past
which a key gets `0`.

## For servers: the `Bridge` service

An admitted `server` connection is a `net/rpc` connection (gob codec) on which the server calls and the bridge
answers. Calls may overlap. A `pull` connection has the last four methods only.

| Method | Argument | Reply | What |
|---|---|---|---|
| `Bridge.Run` | `RunArgs` | `RunReply` | Start a session, or continue a kept one |
| `Bridge.Next` | `NextArgs` | `NextReply` | Long-poll a session's tokens |
| `Bridge.Keep` | `uint64` | `KeepReply` | End a session's run, and keep its state on its consumers |
| `Bridge.Free` | `uint64` | `Empty` | End a session |
| `Bridge.Events` | `EventsArgs` | `EventsReply` | Long-poll the bridge's events |
| `Bridge.Requests` | `Empty` | `[]ConnRequest` | The pending connection requests |
| `Bridge.Approve`, `Deny` | `ApproveArgs`, `DenyArgs` | `Empty` | Admit one, or refuse it |
| `Bridge.MoE` | `string` (a model) | `MoEReply` | The routed experts' reports of the model's consumers |
| `Bridge.Steer` | `SteerArgs` | `ConsumerMoE` | Replace a consumer's router steering |
| `Bridge.Composition` | `Empty` | `Composition` | Everything the bridge knows of the network |
| `Bridge.Manifest` | `ManifestArgs` | `ManifestReply` | Open a download of a chunk's files |
| `Bridge.Read` | `DownloadRead` | `ReadReply` | Up to 4 MiB of one of its files |
| `Bridge.Done` | `DoneArgs` | `Empty` | End the download |

A session belongs to the connection that started it: to any other its number is an `unknown session`, and a `Free` of
it does nothing. When the connection closes, the bridge frees its sessions, kept ones too.

**Run.** `Session` is the server's name for the session: a random number, not 0, that no session on the bridge has.
`Model` "" is the only hosted one. `Tokens` are 1 to 65536 ids. `Sampling` is for the last stage, which samples: `Temp`,
`TopP` (1 at most), `TopK` (0 to 1048576), `Seed`, `Stop` (the ids that end the generation), `MaxNew` (1 to 65536),
`MaxToken` (ids from it up are never sampled: 0 for no such limit, the model's vocabulary at most) and `Step0` (the
tokens sampled before this session, in a replay). The bridge picks a path: the chain of layer ranges with the fewest
hops, and on each range the consumer with the fewest sessions, one of its own before a peer's. It sends each an
`Assign` and waits up to 10 s for all to answer; a consumer that answers busy is routed around. Only then does it feed
the tokens to the first stage. Run returns the model and the path, the consumers' ids in order, once the tokens are on
their way.

**Next.** It returns the tokens after the first `After`, at once when there are any or the session is done, else when
one arrives or `Wait` is over (30 s at most, and by default): an empty reply means ask again. `After` also
acknowledges, and the bridge forgets the tokens before it. A `TokenEvent` is the token's `Step` and `ID` and the `Hops`
of the passes since the token before (the first 4096). `Done` comes with `Why`:

| `Why` | |
|---|---|
| `stop` | The head sampled a stop id, the last token returned |
| `length` | `MaxNew` tokens were generated |
| `lost` | A consumer or bridge of the path left, or there was no token and no pass of the prompt for `-stall` (2 min). `Err` starts with `session lost`. A new session can replay it: `Tokens` are the prompt and what was sampled, `Step0` how many were |
| `failed` | A stage refused or failed it, or the head reported a token that cannot be the next. `Err` says which. A replay would fail too |
| `freed` | The server freed or kept it while the poll waited |

A session that is done with `stop` or `length` still holds its place on its consumers. The server ends every session,
with `Free` or with `Keep`.

**Keep, and continue.** `Keep` stops the session's stages without releasing their state, and says where the session
can be continued from: `Marks`, the marked positions that every stage holds, and `End`, the position every stage
stopped at (0 when they differ). A position counts the tokens the stages have run. The token the head reported last
has not run, so after `stop` or `length` `End` is one less than the prompt and the sampled tokens together. A session
that was kept while it still generated may have run past the tokens its server read, and its `End` is then of no use.
Every consumer of the path must keep sessions (`Info.Keep`).

To continue, `Run` again with the same `Session`, `At` one of those positions and `Tokens` the ones from position `At`
on. It runs on the same consumers, and `Next` counts from 0 again. `RunArgs.Marks` asks every stage to mark its state
at those positions during the run: at most 2, ascending, past `At` and not past the end of `Tokens`. A session whose
`Keep` or continue fails is of no more use: the server frees it, and starts a new one with the whole prompt. The bridge
frees a kept session when a consumer of its path leaves or drops its state, and when nobody continued it for
`-session-idle` (10 min), which is also when it frees a live one that nobody polls.

**Errors.** `net/rpc` carries an error as its text, so the ones a server acts on start with fixed words:
`pipeline incomplete` (the consumers do not tile the model), `no such model`, `pipeline busy` (every chain has a
consumer at its session limit), `session lost` (replay it), `bad steering` (the caller's mistake) and
`no pending request`.

**Events.** `Events` returns up to 256 events with a `Seq` above `After`, and `Next`, the `After` of the next call. It
waits like `Next`. The bridge holds the last 1024. `Lost` says that some after `After` are gone: read the composition
again. `Seq` starts at 1 in every bridge process, so after a reconnect compare `Composition.Bridge.Joined`, when the
process started, and ask from 0 if it changed.

**Experts.** `MoE` asks each of the bridge's own consumers that has routed experts, all at once, 5 s each. A peer
bridge's consumer is listed with `Bridge` set and not asked. `Steer` reaches the bridge's own consumers only.

**Downloads.** `Manifest{Model, Chunk}` (chunks count from 1, in layer order) opens a download from one of the bridge's
own consumers of that range that serves files, and lists them with sizes and SHA-256 sums. A `Read` starts inside the
file, so a reader stops by the listed size; the bridge fetches it from that consumer in pieces of 1 MiB.
`Done{Download, Err}` ends the download. There are at most 8 at once, and one that nobody read from for 60 s fails.

## For consumers: the message stream

An admitted `consumer` connection carries `Msg` envelopes, one gob stream each way. A `Msg` has one of its payload
pointers set, and:

| Field | |
|---|---|
| `ID`, `Re` | A call has an `ID`, and its answer that number as `Re`. Calls are `Hello`, `MoE`, `Steer`, `Manifest`, `Read` and the probe |
| `Err` | In an answer: the call failed |
| `To` | The node a message is for, when that is not its receiver. A consumer sets it on a `Relay` |
| `From` | The node a passed-on message came from. Only bridges set it |
| `Ping` | With nothing else: a heartbeat. With an `ID`: a probe, answered with `{Re, Ping}` |

A side that sent nothing for 5 s sends a heartbeat, and one that hears nothing for 20 s closes. A message is at most
8 MiB plus 64 KiB. Nothing the bridge sends waits for a consumer: one with 256 messages or 64 MiB of frames queued for
it is dropped. The bridge probes every consumer every 5 s, and that round trip is its `rtt_ns`.

**Joining.** The consumer's first message is the call `Hello{Proto: 1, Info}`. The answer is `Welcome{Node}`: its node
id, `<the bridge's fingerprint>:<its key's fingerprint>-<n>`, where a fingerprint is the first 12 hex digits of the
SHA-256 of a public key and n counts the bridge's joins. Or it is an error, after which the bridge closes: another
`Proto`, an `Info` that no consumer can have, or a model id that others host with another layer count, hidden size,
vocabulary or `ConfigHash`.

`Info` says what the consumer hosts: `Model`, `ConfigHash`, `Layers`, `NLayers`, `Hidden`, `Vocab`, `HasEmbed` (it has
layer 0), `HasHead` (it has the last layer), `MaxSessions`, `ServesFiles`, `Seed` (files only: no sessions), `Arch`,
`Context`, `Experts`, `ExpertsUsed`, `Encs` (the encodings of hidden states it reads besides raw, a bit each) and
`Keep` (the sessions it keeps). `ID`, `Key`, `Addr` and `Host` are the bridge's to fill in, from the connection.

**Messages.**

| From | Message | |
|---|---|---|
| Consumer | `Announce{Addr, Local, Kind, Pub}` | How its UDP socket can be reached, and the key of its links. A consumer that sends none is only relayed to |
| Bridge | `Assign{…}` | Be a stage of a session. Answered with `Assigned` |
| Consumer | `Assigned{Session, Busy, Err}` | Ready; or at its session limit (`Busy`); or why not (`Err`) |
| Bridge | `Link{Peer, Addrs, Pub, Method, Passive}` | Keep a direct link to the consumer `Peer` |
| Both | `Relay{Session, Frame}` | A frame: from a consumer for the stage `To`, from the bridge with the stage it came `From` |
| Consumer | `Progress{Session, Pos}` | The head: a pass of the prompt went through |
| Consumer | `Token{Session, Step, ID, Why, Hops}` | The head: a sampled token. `Why` on the last one: `stop` or `length` |
| Consumer | `Fail{Session, Err}` | It cannot go on with the session, or dropped the state it kept |
| Bridge | `Keep{Session}` | Stop the run and keep the state. Answered with `Kept` |
| Consumer | `Kept{Session, Pos, Marks, Err}` | Where its state is and which marks it holds; or why it keeps nothing (`Err`) |
| Bridge | `End{Session}` | The session is over: release its state |
| Consumer | `Links{RTT}` | The round trips of its direct links that are up, by peer. It replaces the report before |
| Bridge | `MoE`, `Steer` | Calls, answered with `Stats` within 5 s |
| Bridge | `Manifest`, `Read` | Calls, answered with `Files` (15 min: it may still be hashing) and `Data` (2 min) |

`End` and `Fail` have more fields, which nothing reads.

**A session.**

1. The bridge sends every stage its `Assign`: `Session`, `Index` (its place on the path), `Pred` and `Succ` (the node
   ids before and after it; the path is a ring, so the last stage's `Succ` is the first), `First`, `Head`, `Pass` (the
   prompt tokens of one pass: `-pass`, 128, or as many as fit a frame), `Enc` (how it sends hidden states: `-hidden`,
   or raw when `Succ` does not read that), `Sampling` (the head's), and `At`, `Marks` and `Run` (see Keep). It also
   sends a `Link` to both ends of every edge that can have one.
2. When every stage has answered `Assigned`, the first one gets the prompt: a `Relay` without `From`, holding a frame
   of token ids at position `At`. So no frame reaches a stage before its `Assign`.
3. The stages run the session among themselves ([PROTOCOL-CONSUMER.md](PROTOCOL-CONSUMER.md)). The bridge passes on
   the frames they give it, and takes the head's `Progress` and `Token` for the server's `Next`.
4. The bridge ends it with `End` to every stage: freed, lost or failed. Or it sends `Keep`, waits up to 10 s for every
   `Kept`, and later continues it with an `Assign` that has `At` and a `Run` one higher.

**What the bridge holds a consumer to.**

- A `Relay` is passed on only along an edge of a session the bridge knows: `To` must be the stage after the sender in
  that session. Any other is dropped, with no answer. A warm frame is also dropped when the receiver's queue is full.
- A `Token` must come from the head, be the session's next step, have an id below the vocabulary and below `MaxToken`,
  and a `Why` of "", `stop` or `length`. Any other fails the session.
- `Progress` counts from the head only. It tells the bridge that a session is alive during a long prompt.
- An `Announce` must hold two IPv4 addresses with ports, a `Kind` of `direct`, `mapped` or `stun`, and a key of 32
  bytes. A consumer that connects from a public address must announce that address. Any other gets no links.
- A `Links` of more than 64 peers is ignored.

A consumer whose connection ends is gone: its sessions are lost, the sessions it kept are freed, the downloads from it
fail, and when it dials again it gets a new node id.

**Links.** When a session starts, the bridge works out for every edge whether its two ends can link up: both announced,
and their addresses are of one reach (this host, a private network, the internet). An end that can be dialed (`direct`,
`mapped`) is told `Passive`: stay silent until the other is heard. Of two such, the one whose address is the greater
as text waits. Two behind NATs both send at once (`Method` `stun`), and two behind one public address also get each
other's `Local` address. Every session start sends these again: that changes nothing for a link that is up, and has a
failed one tried again.

## Between bridges

A `bridge` connection carries the same stream. Its `Hello` has no `Info`, and the answer's `Node` is the other bridge's
fingerprint. When two bridges dialed each other, both keep the connection that the one with the lower fingerprint
dialed, and the other is refused with `twin connection`. Each bridge sends a `Registry` of its own consumers (`Info`,
session counts, `Announce`, round trips) when it changes, and every 5 s. A session's home bridge, the one whose server
started it, sends `Assign`, `End`, `Keep`, `Link` and `Relay` with `To` a consumer of its peer, and the peer passes them
on, with the home's fingerprint in `Assign.Home`. What that consumer reports comes back with `From`. A bridge speaks
only for its own consumers, and relays only along the edges of sessions it was told of.

## STUN

On the UDP port of its TCP port's number the bridge answers a STUN Binding Request (RFC 5389, type `0x0001`) with a
Binding Success (`0x0101`) holding one XOR-MAPPED-ADDRESS: the IPv4 address and port the request came from. It answers
nothing else and checks no key. A consumer asks every 20 s, which also keeps its NAT's mapping alive.
