# Consumer protocol

What a consumer speaks: to its bridge, to the consumers next to it in a session, and to its NAT. The code is
`internal/consumer` (sessions), `internal/mesh` (UDP) and `internal/wire` (frames). The other components:
[PROTOCOL-BRIDGE.md](PROTOCOL-BRIDGE.md), [PROTOCOL-SERVER.md](PROTOCOL-SERVER.md).

A consumer accepts no connection. It dials its bridge, and has one UDP socket (`-udp`, any port):

| To | Over | What |
|---|---|---|
| Its bridge | TLS, in the role `consumer` | Its orders and reports, and every frame that does not go direct |
| Its bridge's UDP port | STUN | Which address the socket sends from |
| Its NAT | NAT-PMP (RFC 6886) | A port mapping, so that it can be dialed |
| The consumers next to it | Sealed datagrams | Frames of up to 64 KiB |

With `-direct=false` there is no socket, and every frame takes the bridge. A consumer that only seeds files has none
either, and neither has one in a browser ([In a browser](#in-a-browser)).

## On the bridge connection

The admission, the message envelope and what the bridge holds a consumer to are in PROTOCOL-BRIDGE.md. The consumer's
part:

1. It dials, again every 2 s while the bridge cannot be reached or its key awaits approval. Then it calls
   `Hello{Proto: 1, Info}` and gets its node id in a `Welcome`, within 10 s. A bridge that admits the key and refuses
   the chunk is dialed again after a pause that doubles, up to a minute.
2. With a socket, once STUN has answered, it sends `Announce`, and again when its address or kind changes.
3. It serves the bridge's messages until the connection ends. Then every session ends and every state is released,
   the kept ones too, and it dials again. It serves one bridge connection at a time.

| From the bridge | The consumer |
|---|---|
| `Assign` | Becomes a stage of the session and answers `Assigned` |
| `Relay` | Hands the frame to the session's stage |
| `Link` | Makes the link to that consumer, or keeps it |
| `Keep` | Stops the stage, keeps the state, answers `Kept` |
| `End` | Stops the stage and releases the state |
| `MoE`, `Steer` | Answers `Stats`, the report of its routed experts (after the steering), between two passes |
| `Manifest`, `Read` | Answers `Files` and `Data`: its chunk's files |

It refuses an `Assign` with `Assigned.Err` when: it only seeds files; `First` and `Head` are not what its layers make
it; `Pass` is not 1 to 4096 or `Index` not 0 to 255; it does not know `Enc`; a head gets no usable `Sampling`; `At` is
negative or past `-max-pos`; `Marks` are more than 2, do not ascend from past `At`, or go past `-max-pos`; `Prefix` is
negative, past `-max-pos` or one of `Marks`; `From` is set without `At`, with a `Prefix` or to the session itself; `At`
is set and it cannot continue the session (Kept sessions, below) or copy `From` (Copies, below); or it has the session
already. At `-max-sessions` live sessions it answers `Busy`, and the bridge tries another consumer of the range. A slot still held by an ended session delays the answer until the worker releases it.

## A session

The stages of a session are a ring: each takes frames from its `Pred` and sends to its `Succ`, and the `Succ` of the
last stage, the head, is the first. A stage runs its session's frames one at a time, in the order of their positions.
One frame is under way per session, but for a prompt's passes (Passes under way) and a window sent ahead (Windows
ahead).

| Stage | Takes | Sends |
|---|---|---|
| First (it has layer 0) | Token ids: the prompt from the bridge, then each sampled token from the head | The hidden states of one pass |
| Between | Hidden states | Hidden states |
| Head (it has the last layer) | Hidden states | After a pass that is not the prompt's last: `Progress` to the bridge and `next` to the first stage, with the position after the pass. Else it samples: `Token` to the bridge, and the token to the first stage, with its guesses of the next ones when it drafts |

- **Passes.** The first stage cuts the tokens it holds into passes of at most `Assign.Pass`. A pass holds one of
  `Assign.Marks` and `Assign.Prefix` at most: it ends at the first of two. Without `Assign.Inner`, a first stage that
  is not the whole path ends a pass at every mark, as every first stage did before stages marked inside a pass. The pass
  that takes the last token it holds is flagged last. On `next` it runs the next one, unless it has already.
- **Passes under way.** With `Assign.Ahead` above 1, a first stage runs the next pass of a prompt as soon as it has
  handed one on, while fewer than that many of its passes are unanswered and no other session of its consumer is
  mid-answer (Holding a prompt; with `-prompt-hold 0` it does not ask). Beside such a session it has one pass under
  way, as with `Assign.Ahead` 1: those under way when the session began to answer come round first, and the next one
  starts on the `next` of the last of them. `next` at a position answers the passes
  that end there or before, a copy of it none, and the head's token all of them; a `next` for a position the stage
  has not reached fails the session. The consumer's first stages also keep what they have under way together under
  56 MiB of frames when one of them runs a pass so, by the size of its last frame; a session's only pass under way is
  not asked. So the stages work at the same time, and the frames of a prompt, which take the relay, cross it one
  behind the other. A stage hands its bridge a frame of more than 64 KiB only when no other frame or file piece of
  that size waits in that connection's queue or is being written, and frames that wait for that go in the order they
  came: the connection's other messages wait behind one such frame, and the frame behind the smaller ones that were
  there before it, as when one pass was under way. With `Assign.Ahead` 0 or 1, one pass is under way at a time.
- **Holding a prompt.** While another session of its consumer is mid-answer, a first stage cuts a prompt into passes of
  the consumer's hold rows at most, so that the other session's next token waits about `-prompt-hold` for a pass, not as
  long as a pass of `Assign.Pass` takes. The hold is 128 rows at first and `-prompt-rows` at least: the consumer takes a
  quarter off it after a pass of a prompt of that many rows that took longer than `-prompt-hold`, and adds a quarter
  after one that took less than three quarters as long. A session is mid-answer from its first pass of one row (or
  window) after its prompt to its next pass of a prompt, or its end. Where the engine takes no more rows in a pass than
  the experts on the GPU allow, each pass runs alone; else a pass of a prompt shares the engine's pass with the steps
  of other sessions, single tokens and windows, as those share one with each other. With several prompts at once, one has a pass in each in
  turn.
- **Positions.** A stage counts the rows it has run, and every frame says the position of its first row; the head's
  `next` and its token say the position after the pass. A frame behind the stage's position is a copy of one it has
  had, and is dropped, unless it starts inside a window (below). A frame ahead of it is held until the frames before
  it have run: with several passes under way, a small one comes over a link while a large one before it is still on
  the relay. A stage holds 8 frames so, and one more fails the session; a copy of one it holds is dropped. A consumer
  says in bit 5 of its `Encs` that it holds such frames, and one older than that fails the session on the first.
- **Windows.** With `Assign.Window` above 0, a pass of 2 to that many rows that holds no mark is a window: its rows
  are pending. The frame after it may start at any position past the window's first row. One that starts before the
  window's end says that only the rows before it count: the stage goes on from there, as if the rows from there on had
  never run, and writes over their rows of its caches. One that starts where the window did is a copy of the window's
  frame, and is dropped. A consumer keeps rows pending with `-draft` or `-lookup` (both by default: `-lookup 7` where
  it loads its weights, `-draft 3` where the model's MTP head or DSpark drafter is beside the model), and says how many in
  `Info.Window`; `Assign.Window` is the least on the path, so one stage that keeps none (`-draft 0 -lookup 0`) means
  no windows. With DSpark the head also lists `Info.Taps` and the bridge copies them to every `Assign.Taps`.
- **Drafts.** A head whose consumer has the model's MTP head or DSpark drafter (`-draft` with an `mtp-*.gguf` or `dspark-*.gguf` beside the model) sends
  each token with up to `-draft` guesses of the tokens after it, as one frame of token ids, no longer than
  `Assign.Window` or `Assign.Pass`: the stages run it as a window. When it comes round, the head samples for every
  row in turn and reports each token, as long as the row after it ran the token just sampled; the next frame starts
  behind the last row that did. The sampling of a step is as ever, so the tokens are those of a head that sends one a
  pass, as far as a pass of several rows computes what passes of one do. A head makes no guesses in the last tokens
  of a budget, which a window would overrun. The windows of several sessions share an engine pass as single tokens
  do, and the engine guesses for several heads at once; there every session runs as many rows as the longest window
  has, so while another session of its consumer is mid-answer a head sends `-draft-beside` guesses at most. Only
  where a window runs alone (`-gpu-weights`, Limits) a head guesses just while its consumer is a stage of one session. The engine's
  guesses read the tokens of every row the head has run: its own, and the prompt's, which the bridge sends it.
  With `-lookup`, 7 by default, a head first looks for the session's last tokens earlier among the tokens it holds of the session,
  the prompt's and those it sampled, and sends the ones that followed them there as its guesses, up to `-lookup`:
  after a run of 16 tokens instead of the engine's guesses, after a run of 6 where the engine makes none. A head that
  is the first stage keeps the session's tokens for it. While another session of its consumer is mid-answer these are
  no more guesses than the engine's then, and none where no engine guesses.
- **Windows ahead.** With `Assign.Spec`, a head whose looked-up guesses are more than a window holds (after a run of
  16 tokens it asks for as many again as the first window has rows, as far as the tokens and positions left hold
  them, 2 at least, and not while another session of its consumer is mid-answer) sends them as a second frame of
  token ids right behind the first, with the flag `ahead`: at the position where the first window ends, on the guess
  that every row of that one is right. A stage before the head keeps a copy of the session's state before it runs
  such a window, in place of the copy before, in room it takes with the session's first pass, so that no window runs
  ahead without a way back; a head runs it like any window, when its turn comes. When the first
  window comes round right to its last row and the pick after it is the second's first token, the head sends nothing:
  the second window is under way with that token in it, and its rows are picked for when it comes. Else the head
  takes rows back, and the second window counts for nothing.
- **Turns.** A head that sends windows ahead counts its turns in every frame it sends, modulo 64, from 0: one more
  each time it takes rows back, of the window it had or of the one behind it. Every stage sends on the turn and the
  `ahead` flag of the frame it ran, and says in bit 4 of its `Encs` that it follows them. A frame of the stage's own
  turn goes by its position, as above. The first frame of the next turn, one without `ahead`, says that the rows from
  its position on never counted: it may start past the first row of the stage's last pass, when that was a window, up
  to the stage's position, and behind a window that ran ahead also among the rows of the window before that one, past
  its first; the stage then first puts back the state it kept, where the frame starts before the window that ran
  ahead. Such a frame that starts anywhere else is dropped. A frame of a turn up to 31 after the stage's own that is
  not that first frame is held, as a frame ahead of its position is; one of a turn before is dropped, by the head
  too, which runs nothing for it. A head that sends no windows ahead counts no turns, and its frames are of turn 0.
- **Runs.** Every frame carries its `Assign.Run`. A stage drops the frames of another run: late ones, from before a
  continue.
- **Senders.** A stage takes frames from its `Pred` only. The first stage also takes token ids that come with no
  `From`: the prompt, from the session's home bridge. So does a head on a path with a `Window`, which runs nothing
  for them.
- **Sampling.** The head picks among the `TopK` best logits below `MaxToken`: the best one when `Temp` is 0 or less,
  else by a softmax with `Temp`, cut to the `TopP` mass and drawn from a PCG generator seeded with `Seed` and the
  token's step. So step k depends on `Seed` and k alone, and a head that starts at `Step0` continues another's
  sequence. A token in `Stop`, or the `MaxNew`-th, is reported with `Why` and not sent on. The head then waits for
  `End`.
- **Failing.** A stage that cannot go on tells the bridge `Fail{Session, Err}` and forgets the session: a frame it did
  not expect, a token id outside the vocabulary, a payload that is not `T` rows, a position past `-max-pos`, a pass
  over the memory budget, more than 32 frames waiting for it, more than 8 held for their turn, or, on a path with
  `Assign.Spec`, no room in the memory budget for the copy of its state that a stage before the head keeps (Windows
  ahead).

A consumer with every layer is first stage and head at once, and hands its frames to itself.

## Frames

What stages hand each other, in the same bytes over a link and through the bridge. Integers are little-endian.

| Offset | Type | |
|---|---|---|
| 0 | u8 | Version: 1 |
| 1 | u8 | Kind: 0 tokens, 1 hidden, 2 next, 3 warm |
| 2 | u8 | Encoding of the payload: 0 raw, and for hidden states also 1 deflate, 2 fp4 |
| 3 | u8 | Flags. Bit 0: last, the head samples after this pass. Bits 1 to 6: the head's turn. Bit 7: ahead, a window sent before the one before it came round (Windows ahead, Turns) |
| 4 | u64 | Session |
| 12 | u32 | Position of the first row |
| 16 | u32 | T: rows |
| 20 | u32 | Bytes of payload |
| 24 | u16 | Hop records, 64 at most |
| 26 | u16 | Run |
| 28 | | The payload, then the hop records |

A frame is at most 8 MiB and has at most 4096 rows (65536 of token ids); of hidden states no more rows than fit a frame
in its encoding, with 4096 bytes left for the header and the hop records: an FP4 row has one length, and a raw or a
deflated one counts as raw. A consumer from before the count went by encoding takes no more rows than fit raw, whatever
the encoding: bit 7 of the `Encs` in its `Info` is not set, and the bridge keeps a session's passes to what the stage
that reads them takes. Bit 6 says that a consumer marks at a row inside a pass, bit 5 that it holds a frame that
comes ahead of its position, and bit 4 that it follows a head's turns and runs a window ahead. A frame that does not
parse (another version, kind or encoding, a length that does not add up) is dropped without a `Fail`, and its session
stalls. A consumer from before the turn and `ahead` bits drops a frame that sets one, so a head sets them only with
`Assign.Spec`.

| Kind | Payload | |
|---|---|---|
| Tokens | T ids, i32 each | For the first stage: the prompt, a sampled token, or one with the head's guesses after it. From the bridge to a head that drafts: the prompt, to read |
| Hidden | T rows of `Info.Hidden` floats, encoded; with `Assign.Taps`, each row is `Info.Hidden + len(Taps)*Info.Embd` floats: the packed residual, then one embedding row per tap | From a stage to the next |
| Next | None | From the head to the first stage: the passes up to its position went through |
| Warm | None | No meaning. Sent every 100 ms along an edge that is relayed, while nothing waits in the sender's queue to its bridge, so that the TCP connections on the way keep their windows open. A bridge passes it on only to a connection with nothing queued. The receiver drops it |

**Hop records.** Every stage before the head appends 42 bytes to the frame it sends on. The head adds its own and
reports them to the bridge in `Token.Hops`: those of the passes since the token before, the first 4096 of them. A
record is: u8 stage index, u8 whether the frame came over a link, u32 position, u32 rows, u32 bytes in, u32 bytes out,
then three i64 of that consumer's clock in nanoseconds: the frame arrived, the engine pass began, the result was
handed on. A pass that the first stage starts by itself (Passes under way) has no frame that brought it: its record
says that it arrived when the stage started it, and not over a link.

**Encodings.** A stage sends hidden states as its `Assign.Enc` says, and reads whichever a frame says it is in.

| | |
|---|---|
| 0 raw | float32 values |
| 1 deflate | The same bytes as four planes, every float's top byte first and its lowest last, in one DEFLATE stream (RFC 1951). Nothing is lost. A payload that would not get smaller goes raw |
| 2 fp4 | Four bits a value: the values change a little. Each row is on its own. First the row's ⌊w/256⌋ largest magnitudes as they are (u32 index, f32 value), which count as 0 below. Then for every 32 values a u16 scale and a nibble each, the low nibble first: bit 3 is the sign and bits 0 to 2 choose 0, 0.5, 1, 1.5, 2, 3, 4 or 6 times the scale, which is the float32 whose top 16 bits are the u16. A row of w values is 8⌊w/256⌋ + 2⌈w/32⌉ + ⌈w/2⌉ bytes. The writer takes as scale the top 16 bits of a sixth of the block's largest magnitude, gives each value the nearest level, and writes one that is not a number as 0. A reader refuses a scale above `0x7e2a`, and an exact value that is not a number or not in the row |

## Getting a frame to the next stage

| The frame | Goes |
|---|---|
| No link to `Succ` is up, or it is over 64 KiB (the passes of a prompt) | Through the bridge: `Msg{To: Succ, Relay{Session, Frame}}` |
| Up to 1024 bytes: one datagram | Over the link and through the bridge at once |
| Any other | Over the link, and through the bridge if the link does not confirm it in time |

So a frame can arrive twice, which its position sorts out.

## Direct links

**Its address.** STUN tells the consumer which address its socket sends from, and it asks again every 20 s. It
announces the `Kind` `direct` when that is the socket's own address; `mapped` when its NAT granted a port mapping,
with the mapped address; else `stun`. With it go `Local`, its own address and port, and `Pub`, an X25519 key made when
the process started.

**Making a link.** The bridge's `Link` names the peer, 1 to 4 addresses to try, its key, and whether to stay passive.
An end sends a probe to every address every 50 ms; a passive end only once it has heard the peer. A link is up when
an end has heard the peer say that the peer hears it. When both ends are behind NATs (`Method` `stun`), an end's
probes have a TTL of 2 for 500 ms, or until it hears the peer: they are meant to open its own NAT and die before the
peer's. A link that is not up after 5 s has failed. It is tried again when the peer is heard, or when a `Link` comes
30 s after the try began. A link that is up sends a probe when it sent nothing for 2 s, goes down after 7 s without
hearing the peer, and is closed when no session needed it for a minute. A datagram belongs to a link by its tag and
key, wherever it comes from, and a link that is up sends to the address it last heard the peer from.

**Datagrams.** An 8-byte tag that names the link and the direction, then the plaintext sealed with AES-256-GCM: a
random 12-byte nonce, the ciphertext, the 16-byte tag, with the 8-byte tag as additional data. The keys come from the
X25519 secret of the two `Pub` through HKDF-SHA256 (salt: the two public keys, the lower first; info:
`splitmesh link 1`): 80 bytes, two keys and then two tags, of which the end with the lower public key sends with the
first. A datagram that starts with no link's tag, or does not open, is dropped. So a bridge that passes the `Pub` keys
on unchanged can neither read nor forge one. It is trusted to: nothing ties a key to its consumer.

| Plaintext | |
|---|---|
| `P`, flags (u8) | A probe. Flag 1: "I hear you" |
| `D`, seq (u32), block (u8), blocks (u8), data | One block of the message `seq`, of `blocks` in all |
| `R`, seq (u32), missing (u64) | Send these blocks of `seq` again: bit i for block i |
| `A`, seq (u32) | All of `seq` arrived |

These integers are big-endian.

**Messages.** A frame goes as one message: up to 64 blocks, each of 1024 bytes but the last, sent all at once. `seq`
counts up with every message a socket sends, on any of its links. The receiver delivers a message when every block is
there, and sends `A`. When the last block comes and others are missing it sends `R` at once, else 15 ms after the
latest block. A message that is not whole after 2 s is dropped, and a link puts 64 together at once at most. A
receiver remembers which of the 64 numbers up to the newest it delivered: a late copy of one of those gets `A` alone,
and an older one no answer. The sender waits for `A` for 250 ms while the link has no round trip yet, then four
smoothed round trips, 60 ms at least, before the frame goes through the bridge. Two messages of more than one block in
a row without an `A` take the link down. The consumer tells its bridge the round trips of its links (`Links`): a new
one at once, a changed one every 2 s.

## Kept sessions

- **Marks.** A stage whose pass reaches one of `Assign.Marks`, at its end or at a row inside it, keeps a copy of the
  session's state as it is at that position, in device memory. It holds a session's last two marks, which count toward
  `-max-kv-bytes` with the session.
- **The prefix mark.** With `Assign.Prefix`, a stage also marks the session there: where the part of the prompt ends
  that other sessions may start from (Copies, below). It holds this mark apart from the others, so neither their limit
  nor later marks push it out, and keeps it until the session goes or is continued from before it.
- **Keep.** On `Keep` a stage stops at once and takes no more frames. A pass under way still runs to its end: its
  result goes nowhere, but it counts in the answer, `Kept{Pos, Marks, Prefix}`: where the state is, where its marks
  are, and where its prefix mark is (0: it has none). So the stages of a session that was stopped in the middle of a
  step can be at different positions. A stage whose last pass was a window keeps its state at `Keep.Pos`, where the
  bridge counts the session's tokens to end, when that lies among the window's rows or right before them: the head kept
  some of those rows, and may not have said so yet. Behind a window that ran ahead that may also be a row of the
  window before it: the stage then puts back the state it kept before the window ahead, and goes from there.
- **Continue.** An `Assign` with `At` for a session the consumer keeps: the stage puts its mark at `At` back, or stays
  as it is when its state is at `At`, drops the marks past `At`, the prefix mark too, and only then answers `Assigned`.
  It never goes back to the prefix mark: what starts there is a copy. A `Prefix` past `At` is marked on the way, as on
  a new session. A stage whose state is gone, or is neither at `At` nor marked there, answers with `Err` and releases
  what it has.
- **Eviction.** A consumer keeps `-keep-sessions` sessions (8), and drops the least recently used one for one more.
  A live session that needs memory takes it from the kept ones, and state that nothing used for an hour goes too. A
  consumer that drops a kept state tells its bridge with a `Fail`, and the bridge frees the session.

## Copies

A consumer with an engine says `Info.Fork`: it takes `Assign.Prefix` and `Assign.From`.

- **Copy.** An `Assign` with `From` and `At` starts the session as a copy of the session `From`, kept or running, at
  its prefix mark, which must be at `At`. Before it answers `Assigned`, the stage copies `From`'s state there into a
  new state of the session; then it runs from `At` as a continued stage does. `From` stays as it is, and counts as just
  used, so that a source in use is evicted late.
- **Limits.** A copy is one session more: at `-max-sessions` live sessions the stage answers `Busy`. Its positions up to `At` count
  toward `-max-kv-bytes`: kept sessions go for it as for a live one, least recently used first, but never `From`; when
  that is not enough the copy is refused.
- **Refusals.** No state of `From`, or no prefix mark of it at `At`, and the stage answers `Assigned` with `Err` and
  leaves; `From` is untouched.

## Files

With `-serve-files`, the default, a consumer answers `Manifest` with its chunk's files, each with its size and
SHA-256: `model.gguf`, its layer range as `split` would write it, and those of `config.json`, `generation_config.json`,
`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `tokenizer-compat/tokenizer.json` and
`tokenizer-compat/chat_template.jinja` that its model directory has. The sums are worked
out once, after the start, and a `Manifest` waits for them. `Read{Name, Off, Len}` returns up to 1 MiB of one file; a
short answer is the file's end. With `-seed-only` a consumer does only this: it says so in `Info.Seed`, loads no
weights and refuses every `Assign`.

## In a browser

A page can be a consumer through its bridge's WebSocket port ([PROTOCOL-BRIDGE.md](PROTOCOL-BRIDGE.md), For browsers):
the same messages as JSON, and the frames the same bytes, in base64. This implementation has no such consumer, only
the way in for one. What a browser lacks sets it apart:

- **No UDP socket.** It announces nothing and gets no `Link`. Every frame it sends is a `Msg{To: Succ, Relay}`, and
  every frame it gets comes from the bridge.
- **No 64-bit numbers.** A session's number and `Seed` come as strings of digits, and the session is 64 bits in a
  frame as well: a number of JavaScript's holds neither. A head draws from the whole seed and the step, as above, or
  its tokens are not those of another head with that seed.
- **Its own clock.** The three times of a hop record are Unix time in nanoseconds on the other consumers, and the
  server takes the time between two consumers from them (`link_ns`). A page that counts from elsewhere makes those
  two numbers of its neighbours wrong, and no others.
- **Slowed timers.** A tab in the background may not send for 20 s by a timer. The bridge probes every 5 s: answering
  each probe is enough.

## Limits

| What | Flag | Default |
|---|---|---|
| Sessions it is a stage of | `-max-sessions` | 8 |
| Sessions it keeps | `-keep-sessions` | 8 |
| Positions of a session | `-max-pos` | 65536, and the model's context at most |
| GPU memory of all sessions | `-max-kv-bytes` | 4 GiB, marks included. Kept sessions go first; then the pass is refused |
| Sessions whose steps share an engine pass, a single token or a window each | `-batch` | 8, and with them one pass of a prompt, where the engine mixes (Holding a prompt); without that a window runs alone |
| How long a pass of a prompt may take while another session is mid-answer, and the fewest rows it has | `-prompt-hold`, `-prompt-rows` | 70ms, 128, and never fewer rows than it keeps pending (`-draft`); with `-prompt-hold 0` it has `Assign.Pass` rows |
| How long such a pass, or the guesses before it, waits for the sessions it is the whole path of | `-batch-wait` | 500µs, and eight times as long with a pass of a prompt in it |
| Rows of a pass it keeps pending, and guesses a head sends with a token | `-draft` | 3 where the model's `mtp-*.gguf` is beside it, else 0: none. With `-draft n`, n+1 rows and n guesses, 7 at most |
| Guesses a head sends from the session's own tokens, where its last ones stood before | `-lookup` | 7; 0: none. With `-lookup n`, up to n guesses, 7 at most, after a run of 16 tokens, or of 6 where the MTP head makes no guesses; the rows a pass keeps pending are the larger of `-draft` and `-lookup`, and one more. While another session is mid-answer: as many as the MTP head's then |
| Guesses a head sends while another session of its consumer is mid-answer | `-draft-beside` | as many as `-draft` on a CUDA device, else 1; never more than `-draft` |
| Windows of looked-up guesses a head sends behind one that has not come round, and copies of a session's state a stage before a head keeps for them | `-draft-ahead` | 0: none; 1 at most. The copy is as large as a mark and counts toward `-max-kv-bytes` from the session's first pass on, on a path where the head may send such windows: a session without room for it fails as one that is too large |
| Passes of a prompt a first stage has under way | the bridge's `-ahead` | `Assign.Ahead`, 8 at most; and 56 MiB of frames for all sessions it is the first stage of, beyond each one's first |
| Frames held ahead of a stage's position or turn; frames waiting for a stage | | 8; 32 |
| An engine pass | | 5 min, then the process exits: the device hangs |
