# Prefix caching by keeping sessions

Status: a plan, written on 2026-11-27, and built the same day, with sessions through peer bridges kept in the first
version too. [PROTOCOL-SERVER.md](PROTOCOL-SERVER.md) describes kept sessions, and [LEFT-OUT.md](LEFT-OUT.md) what the build leaves out.

Today a KV cache lives for one request. Every chat request renders and tokenizes the whole conversation
(`internal/server/chat.go`), starts a bridge session under a new random id with all the tokens
(`internal/server/generate.go`), and frees it when the response is written: the bridge tells every stage to end it and the
consumer releases its state. Turn N of a chat pays the prefill for turns 1 to N-1 again, through every stage of the ring.

The plan: when a request ends, its session stays on its consumers instead of being freed. A later request whose prompt
starts with the same tokens continues that session, so only the tokens after the shared part go through the ring. For
scale, a 926-token prompt takes 3.3 to 8.5 s to first token over a 30 ms, 20 Mbit/s relay ([LEFT-OUT.md](LEFT-OUT.md)); a continued turn
would send only its new tokens.

## Design

Two terms:

- A **kept session** is one whose request has ended but whose state every stage still holds.
- A **mark** is a host-memory copy of a session's recurrent state at one position: the conv and delta-net state of each
  recurrent layer, plus Flash-Next's PLE history. KV rows need no copy, because rows past the position are overwritten as
  the session runs on.

A kept session can be continued from two kinds of position:

1. **A mark.** The server asks for one per request, at the end of the rendered messages, just before the generation
   prompt. The next turn of the same chat always shares the prompt up to there. Each session holds its last two, which
   also covers regenerating and editing the last message.
2. **Its end**, when the head ended it (stop token or `max_tokens`). The ring is then at rest with every stage at the
   same position, so nothing is restored; a stage whose last pass was a window goes back to where the tokens end
   (PROTOCOL-CONSUMER.md, Keep).

What that buys depends on the chat template:

- **Qwen3.5** drops the think block from earlier assistant turns, so the next prompt diverges from the kept session right
  after `<|im_start|>assistant\n`. It continues from the mark: the previous answer and the new message are computed, the
  history before them is not.
- **Qwen3.8** keeps think blocks. When the client sends `reasoning_content` back (the web UI does) and the re-rendered
  turn tokenizes to what was generated, it continues from the end and only the new message is computed. Otherwise it
  falls back to the mark.

The server does the matching. It takes the longest common token prefix of the new prompt and each kept session, and
continues the one with the furthest usable position, sending only the tokens after it. If the continue fails (state
evicted, a consumer gone or at its session limit), it starts a fresh session as today.

## Phases

### 1. Engine (`internal/ggml/session.go`)

- `Session.Mark()` copies the recurrent tensors and `pleTail` to the host, the way `growKV` already copies through it.
- `Session.Rewind(mark)` writes them back and sets `pos`.
- Test: run to position n with a mark at m, rewind, run m to n again, and get the same logits bit for bit. On the 0.8B
  and the tiny qwen4exp files, across a KV growth and with sparse attention active.

### 2. Consumer (`internal/consumer`)

- The `Session` interface gains `Mark` and `Rewind`.
- The first stage cuts its passes at the marks; every stage takes the mark with the pass that ends on it, in the worker.
- A new `Keep` message stops the stage without releasing its state. It is answered with the session's position and marks
  once any running pass is done.
- `Assign` gains `At`: the stage rewinds on the worker before it answers.
- The session table holds kept entries next to live ones. A live session that needs room (count, or bytes under
  `-max-kv-bytes`) evicts the least recently used kept one, and the consumer tells its bridge.
- Frames carry a continue counter in the header's reserved field, so a late frame of the earlier run is dropped instead
  of failing the new one.
- `Info.Keeps` says the consumer can do this, as `Info.Encs` does for encodings. New flag `-keep-sessions`.

### 3. Wire and bridge (`internal/wire`, `internal/bridge/sessions.go`)

- `RunArgs` gains `At` and `Marks`.
- A new RPC `Bridge.Keep` returns the marks every stage holds, the end position when the head ended the session, and how
  long the bridge will hold it.
- A kept run stays in the session table with its path but unpinned, so it does not count toward a consumer's
  `sessions/max_sessions`.
- It is freed after `-session-idle`, when a consumer on its path leaves or evicts it, and when its server's connection
  closes.
- A continue checks the owner and that every node on the path is alive and under its limit, then re-pins, assigns with
  `At`, and feeds the tokens at that position.
- Only paths whose stages are all this bridge's own consumers, and all say `Keeps`, are kept.
- Everything new is an added field, which older binaries drop. A server only continues what it kept over its current
  bridge connection, so an older bridge, which would ignore `At` and run the suffix as a whole prompt, is never sent one.

### 4. Server (`internal/chat/render.go`, `internal/server`)

- `Render` reports where the generation prompt starts, which is the mark. It falls at a control token, and
  `Prompt.Tokens` encodes the text between control tokens run by run, so the tokens before it do not depend on what
  follows.
- `/v1/completions` marks the prompt's end.
- A new `keep.go` holds up to `-keep` sessions with their tokens, least recently used first out, all dropped when the
  bridge connection is redialed.
- `generate` tries a continue before a fresh run. Handlers call `Keep` instead of `Free` when the generation finished;
  errors and disconnects free as today.
- Reporting: `usage.prompt_tokens_details.cached_tokens`, a `cached` field on the first trace step, and the log line.

### 5. UI and docs

- The chat's meta line and the Stats prompt line show the reused tokens; the consumers table shows kept sessions.
- [PROTOCOL-SERVER.md](PROTOCOL-SERVER.md), [PROTOCOL-BRIDGE.md](PROTOCOL-BRIDGE.md), [PROTOCOL-CONSUMER.md](PROTOCOL-CONSUMER.md) and [LEFT-OUT.md](LEFT-OUT.md).

### 6. Measure

On the Mac and the V100s: bytes of a mark per model, time to first token of later turns with and without, and how often
a continue is from the end and not the mark.

### Separable, later

- Sessions through peer bridges: forwarding `Keep` and its answer, letting a continue's `Assign` through `edges.learn`,
  and a capability between bridges.
- Copying a prefix into a new session, so two chats can share a system prompt.

## Tests need a stand-in engine with memory

`fakeEngine` and `echoEngine` compute each row from the current input alone, so a continue from the wrong state would
still pass. For the new tests only, the echo session gets a running value over everything it was fed, saved by marks and
folded into the head's output.

The end-to-end cases:

- A continued session gives the tokens of a fresh one over the whole prompt, from a mark and from the end.
- An eviction, a consumer leaving and a full consumer each fall back to a fresh session.
- A late frame of the earlier run is dropped.

## Costs and limits

| What | How much |
|---|---|
| One more pass per prompt | The cut at the mark splits the last pass, so the first token waits one more pass: a trip round the ring where passes go one at a time, less where several are under way. That is about a decode step: 9 ms on one machine, upward of 92 ms on the four-country Flash-Next ring. Misses pay it too |
| Mark size | `(convK-1)*convDim + sV*sV*hV` floats per recurrent layer of the chunk. The real shapes were not read when this was written (no model files in that session); at Qwen3-Next-like shapes that is about 2 MB a layer. Host memory is bounded by (`-max-sessions` + `-keep-sessions`) × 2 marks |
| Device memory | Kept sessions hold their KV rows on every consumer of the path until they expire or are evicted |
| Rounding | A continued session runs the same prompt in other pass sizes, so its logits differ in rounding from a from-scratch run, as a replay's already do. A seeded request can give different tokens on a hit and on a miss |
| Shared between clients | The chat endpoints have no authentication, so any client's prompt can continue any kept session with the same prefix. Time to first token then shows that a prefix was used recently |
| Misses by design | Two chats that share only a system prompt, an edit further back than the last message, sessions through a peer bridge, and anything after a consumer reconnect or a bridge restart |

## What can be checked where

When this was written, `go test -short ./...` passed in a cloud session without ggml or model files. Phases 2 to 4 can be
built and tested there against the stand-in engines. Phases 1 and 6 need ggml, the model files and a GPU. The chat-level
server tests skip without `models/Qwen3.5-0.8B-Q4_K_M`.

## Open decisions

| Decision | Recommended | The other way |
|---|---|---|
| Where the matching lives | The server: the bridge never stores prompts, and the index sits next to the replay logic | The bridge: several servers could share kept sessions, but it would hold every kept prompt's tokens |
| On by default | Yes (`server -keep 8`, `consumer -keep-sessions 8`), accepting the extra pass on every request | Opt-in, so that nothing changes for a network that does not ask for it |
| Peer bridges | Later, as its own phase | In the first version, which adds the forwarding and a capability between bridges to phases 2 and 3 |
