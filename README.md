# splitmeshai

One large language model, run by many ordinary machines. A model is cut into layer ranges; each machine hosts one
range on its GPU and passes its result straight to the machine with the next range, and the last one picks the token
and hands it back to the first. Nobody holds the whole model, and nobody has to: a 35B mixture of experts runs across
two cards that could not load it alone.

The idea, from the product notes this implementation follows: AI the way torrents work. You seed a slice of a model
and run the whole thing together with others. The machines are yours or those of people you chose, every one is
approved by a person before it joins, and nothing leaves that circle. There is no meter and no policy that changes
under you. What a network computes can be run again and checked, and the open problems (how to split, what to send,
how to keep it fast across the internet) are worked on in the open.

The Go code has no third-party modules. The GPU work goes through [ggml](https://github.com/ggml-org/ggml)
by cgo: Metal on macOS, CUDA on Linux. Models are GGUF files of the Qwen3.5, Qwen3.8 and Qwen4 families, dense or
mixtures of experts. It serves an OpenAI-compatible API and a web UI.

What was left out of this implementation, what is planned and what has not been verified is in
[docs/LEFT-OUT.md](docs/LEFT-OUT.md). What each component speaks is in [docs/PROTOCOL-SERVER.md](docs/PROTOCOL-SERVER.md)
(to its clients), [docs/PROTOCOL-BRIDGE.md](docs/PROTOCOL-BRIDGE.md) (to servers and consumers) and
[docs/PROTOCOL-CONSUMER.md](docs/PROTOCOL-CONSUMER.md) (to its bridge and to other consumers).

## Quick start

```sh
brew install pkg-config ggml go node          # macOS; Linux: see Build
./build.sh
M=models/Qwen3.5-0.8B-Q4_K_M
bin/pull -out $M bartowski/Qwen_Qwen3.5-0.8B-GGUF Qwen_Qwen3.5-0.8B-Q4_K_M.gguf
bin/pull -out $M Qwen/Qwen3.5-0.8B config.json tokenizer.json tokenizer_config.json chat_template.jinja
./run.sh $M 3
```

A model dir is one `.gguf` file (or the shards of a split one) next to the config, tokenizer and chat template files
of the model's original repository, which the server reads. `pull owner/repo [file...]` downloads a public Hugging
Face repo, or only the files of those names or patterns (`'*Q4_K_M*.gguf'`), since a GGUF repo holds every
quantization. It checks each file against the size and hash the Hub lists, and a rerun resumes a cut-off download.

Qwen4's repository keeps the tokenizer and chat template files in `tokenizer-compat/`. `pull` keeps a repo's folders,
and the server reads them from there when the model dir has no `tokenizer.json` of its own:

```sh
M=models/Qwen4-35B-A3B-Q2_K
bin/pull -out $M ggml-org/Qwen4-35B-A3B-GGUF 'Qwen4-35B-A3B-Q2_K-*.gguf'
bin/pull -out $M Qwen/Qwen4-35B-A3B config.json generation_config.json tokenizer-compat/tokenizer.json tokenizer-compat/chat_template.jinja
```

`run.sh` builds everything and starts a bridge, three consumers that share this machine's GPU, and the server with
the web UI on <http://localhost:8080/>. `FED=1 ./run.sh ...` starts two bridges that peer, with every second consumer
on the second one. `DIRECT=0` keeps every frame on the relay, and `BRIDGE_FLAGS='-hidden deflate'` gives the bridge
flags. The file's header lists the other switches.

```sh
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Name three primary colors."}], "temperature": 0}'
```

## How it works

| Binary | What it does |
|---|---|
| `consumer` | Hosts one layer range of a model on the GPU, or only seeds its files. One connection to its bridge, one UDP socket for links to other consumers |
| `bridge` | Admits everything that connects, knows who hosts what, plans each session's path, helps consumers link up, relays what cannot go direct, peers with other bridges, relays downloads |
| `server` | The OpenAI-compatible HTTP API: tokenizer, chat template, streaming, replay of lost sessions; serves the web UI |
| `split`, `pull` | Cut a GGUF model into chunk files; fetch a model from Hugging Face, one layer range of it without the rest, or one chunk through a bridge |

**A session.** The server sends the prompt's tokens to its bridge. The bridge picks one consumer per layer range (the
chain with the fewest hops, the least busy consumer of each range, one of its own before a peer's), tells each one
its place (`Assign`) and, once all have answered, hands the prompt to the first. From there the consumers run the
session among themselves, as a ring. The first cuts the prompt into passes of 1024 tokens. Each stage runs its layers
and hands the hidden states to the next. The last stage, the head, samples the token, reports it to the bridge and
sends it to the first stage, which starts the next step. The bridge is not in that loop. The server long-polls the
bridge for the tokens and streams them.

One frame is under way per session at any time, and each frame carries its position. A stage drops a frame behind its
position and ends the session on a gap, so a frame that arrives twice is harmless.

**Links.** Every consumer opens one UDP socket and asks its bridge which address it sends from (STUN, on the UDP port
with the number of the bridge's TCP port). Behind a NAT it also asks the NAT for a port mapping (NAT-PMP). When a
session runs through two consumers, their bridge tells both how to reach the other. One that can be dialled waits
for the other; two behind NATs send at once to punch a hole; two behind the same NAT also try each other's own
address. A hole punch's first probes, for half a second, have a TTL of 2: they open the sender's own NAT and die
before the other's, since a NAT that hears from the other end before its own end sent anything may spoil the hole
(vast.ai's Docker hosts do). Every datagram is sealed with AES-256-GCM under keys that only the two consumers have (X25519), so a bridge
can neither read nor forge a link's traffic.

A frame of up to 64 KiB (any decode step) goes over the link as blocks of 1 KiB, all at once; the receiver asks once
for what is missing and confirms the whole. A frame that is not confirmed in time is sent again through the bridge,
and two in a row take the link down until the two ends find each other again. Larger frames (the passes of a prompt)
and consumers without a link use the relay. A frame of one datagram is sent both ways at once, and one that the link
loses does not count against it: nothing can ask for it again. While an edge is relayed, a tiny warm frame goes
along it ten times a second, so that no TCP connection on the way falls back to its starting window between two
steps.

**What goes between stages.** `bridge -hidden` sets how the stages of that bridge's sessions send each other hidden
states. `raw` is their float32 values as they are: 4 KB a token on the 0.8B, 40 KB on Flash-Next. `deflate`
sends the same values compressed, a sixth smaller, and the output stays what it was to the bit. `fp4`, the default,
sends four bits a value, in blocks of 32 that share a scale, and of every 256 values of a row the largest as it is,
because a model's hidden states have a few values tens or hundreds of times the others: 4.75 bits a value, about a
seventh of the bytes. A decode step of the 0.8B is then one datagram and a pass of up to 107 tokens of its prompt
fits a link. FP4 changes the output: the next token's distribution moves a little (see Measured), and a greedy
answer takes another wording after a few tokens. A stage sends what its bridge tells it and reads whatever way a
frame says it is in, and a consumer from before the encodings is sent raw ones.

**Federation.** `bridge -peer host:port` connects two bridges. Each tells the other of its own consumers, and a
session of either may then run through both. The bridge whose server started a session is its home: it plans, signals
the links and collects the tokens, and the other bridge passes messages on to its consumers. Two bridges that only
share a peer reach each other's consumers through it, for its sessions. A bridge relays a frame only along an edge of
a session it knows, and a peer only speaks for its own consumers.

**Trust.** Peering with a bridge means trusting the consumers it admits with your users' prompts, and it trusting
yours. A bridge is trusted to pass consumers' link keys on unchanged. The chat endpoints take no token: put a proxy
in front of a server that faces the internet. Kept sessions are the server's, not a client's: any request that repeats
a kept conversation continues it, and a short time to its first token tells the client that someone sent that
conversation recently. `server -keep 0` keeps none.

**Browsers.** A page can take part below the text API, over WebSocket. With its own tokenizer it sends and gets
token ids: from a server (`/v1/tokens`), which then does the rest as for a chat, or from a bridge (`bridge -ws`),
whose sessions it runs itself in the role `app`. And a page can be a consumer of a bridge, with every frame through
that bridge. A bridge admits a page by its own key, as it admits everything else: the page signs a challenge where a
program shows a certificate. An app's key runs sessions and does nothing else, since a key in a page is used by
whatever script runs there. The ports are plain HTTP: off one machine, put a proxy that speaks TLS in front. No page
that hosts layers exists here, only the way in for one
([docs/PROTOCOL-BRIDGE.md](docs/PROTOCOL-BRIDGE.md#for-browsers-websocket)).

**When something fails.** A consumer or a peer bridge that goes away takes its sessions with it. The server then
starts a new session from the prompt and the tokens it already has, and the answer continues in the same HTTP
response (up to three times). The sampler draws step k from the request's seed and k alone, so the new head
continues the same sequence. A session without progress for `-stall` counts as lost too.

**Kept sessions.** A chat's next turn repeats the whole conversation, so instead of running all of it again the
server has the bridge keep a finished session on its consumers (`server -keep 8`) and continues it. While a prompt
goes through, every stage takes a mark where the generation prompt starts, at the end of the conversation before the
new turn: a copy in GPU memory of its recurrent state there (the conv and delta-net state of each recurrent layer,
and Flash-Next's PLE history; 20 MB for the whole 0.8B, 66 MB for the 35B-A3B). A stage takes it at a row inside a
pass: the first stage ends a pass there only when a stage of the path is older than that, which costs a prompt one
more trip round the ring. The KV rows need no copy: a session that runs on from an earlier position overwrites the
rows past it. After the request the server asks the bridge to keep the session: every stage stops, keeps its state
and says where it is and which marks it holds. A later request whose prompt shares a prefix with a kept session
continues it from the furthest mark in the shared part, or from its end when every stage stopped at the same
position. The bridge assigns the same consumers again, each puts its mark back, and only the rest of the prompt runs.
With the Qwen3.5 template, which renders earlier answers without their thinking, a turn continues from the mark
before the previous answer: that answer, the new message and the generation prompt run. With the Qwen3.8 and Qwen4
templates, which keep the thinking when the client sends `reasoning_content` back (the web UI does), a turn continues
from the end when the answer encodes to the tokens that were sampled, and only the new message runs. A stage holds a
session's last two marks: a regenerated answer runs only the generation prompt, and an edit of the last message
continues from the turn before. A consumer keeps up to `-keep-sessions 8` sessions, and a live session that needs GPU memory takes
it from the least recently used kept one. The bridge frees a kept session after `-session-idle`, when a consumer of
its path leaves or drops its state, and when its server goes. Sessions through a peer bridge's consumers are kept the
same way. A continue that fails for any reason frees the session, and a new one runs the whole prompt. A continued
session runs its prompt in other passes than a new one would, so its logits differ in rounding, as a replay's already
do: a seeded request can come out differently with and without a kept session.

**Mixtures of experts.** `-gpu-weights 8GiB` keeps only as many of each layer's routed experts on the GPU as fit, and
loads the others from the mapped file when a token picks them. `-slot-profile layers.csv` gives the layers that load
more a larger share (the file comes from the routing recordings of splitnet-moe-research). `-expert-bias 0.5` makes
the router lean to the experts that are already on the GPU: far fewer loads for a small change in the output. With a
bias the picks are made on the host, between two parts of the pass, and that is where the routers are steered while
the consumer runs: `POST /v1/moe/steer` (the web UI's MoE screen) sets the bias and adds an offset to the score a
layer's router gives any of its experts, which mutes or boosts that expert for every session through the consumer,
until it restarts. A consumer counts what its routers pick and load, and `GET /v1/moe` reports it. One with every
expert on the GPU counts only with `-expert-stats`, and cannot be steered: its routers pick in the graph.

## Setup

### Build

`./build.sh` builds `bin/{bridge,consumer,server,split,pull}` and the web UI (when npm is installed). The consumer
needs ggml where pkg-config finds it: `brew install pkg-config ggml` on macOS; on Linux, pkg-config and ggml v0.29.0
built with `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70` (70: V100) and installed to `/usr/local`, then
`ldconfig`. With `-DGGML_CUDA_GRAPHS=ON` as well, a decode step of one session takes 2 to 3% less and a prompt pass 1
to 4% more, with the same output (Flash-Next on an RTX PRO 6000; not measured on a V100). Without ggml everything still
builds, and a consumer can only seed files.

### Run the processes by hand

```sh
bin/bridge                                                              # :7100, TCP and UDP
bin/consumer -model models/Qwen3.5-0.8B-Q4_K_M -layers 0:12
bin/consumer -model models/Qwen3.5-0.8B-Q4_K_M -layers 12:24
bin/server -model models/Qwen3.5-0.8B-Q4_K_M -ui web/dist               # :8080
```

Or split first, so that each consumer host only needs its own chunk:

```sh
bin/split -model models/Qwen3.5-0.8B-Q4_K_M -out chunks/small -n 2
bin/consumer -model chunks/small/chunk1
```

Or let each host fetch its own chunk from Hugging Face, so that no machine downloads the whole model:

```sh
bin/pull -layers 2/8 -model-id Qwen3.5-0.8B-Q4_K_M bartowski/Qwen_Qwen3.5-0.8B-GGUF Qwen_Qwen3.5-0.8B-Q4_K_M.gguf
bin/consumer -model models/Qwen_Qwen3.5-0.8B-GGUF-chunk2of8
```

`-layers i/n` is chunk i of the n that `split -n` cuts, `-layers a:b` any layer range. A GGUF file starts with a
header that says where each tensor lies, so pull reads the headers of the model's files and then asks the Hub for the
bytes of that range's tensors alone: 51.5 MB of the 0.8B's 580 MB for chunk 2 of 8 (the first chunk also holds the
token embedding and the last the head: 266 and 264 MB of this small model). What it writes is the `model.gguf` that
split cuts from the whole model, with one more metadata entry, `splitnet.source`, naming the files it was cut from
and the hashes the Hub lists for them; by it a rerun knows a chunk that is in place and resumes one that was cut off.
The Hub lists a hash of a whole file and none of its parts, so these bytes are not checked against one: every request
goes to the commit the repo's main branch had when the pull began, and must be answered with exactly the range asked
for. `-model-id` is the id the chunk's consumer reports, which is the name of the server's model dir.

Any number of consumers can host the same range, and consumers of different splits of one model can mix. Consumers
can sit on other machines and behind NATs: they dial the bridge, so only the bridge's port must be reachable (TCP for
everything, UDP for STUN). On a host that maps the two to different outside ports, tell the consumers with
`-stun host:port`. A consumer on the bridge's own machine that should link with consumers elsewhere needs a public
STUN server (`-stun stun.l.google.com:19302`), since the bridge only sees its loopback address.

### Approval

Everything that connects to a bridge does so over TLS 1.3 as an ed25519 key, in one of five roles (`consumer`,
`server`, `pull`, `bridge`, and `app`, which runs sessions on tokens of its own and nothing else; a page in a browser
is an `app` or a `consumer` on the port of `bridge -ws`, where it signs a challenge with its key in place of the
TLS). The bridge admits its own key (`~/.splitmesh/key`, which every binary creates on first
start, so one user's processes on one machine need no setup) and the keys its `~/.splitmesh/authorized_keys` lists
for the role: `[roles=consumer,server ]<key> [comment]` per line. A key it does not know becomes a connection
request, which an admin approves or denies in the web UI or over HTTP with the admin token
(`~/.splitmesh/admin_token`):

```sh
T=$(cat ~/.splitmesh/admin_token)
curl -H "Authorization: Bearer $T" localhost:8080/v1/network/requests
curl -X POST -H "Authorization: Bearer $T" localhost:8080/v1/network/requests/<id>/approve
```

A client that is not admitted logs the line to add. In turn a client only talks to a bridge that holds its own key or
the key pinned for that address in `known_bridges`, which pins the first key an address shows, as ssh does.

### Peering two bridges

```sh
bin/bridge -print-key                         # on bridge A: its line
echo "roles=bridge <that line>" >> ~/.splitmesh/authorized_keys      # on bridge B
bin/bridge -peer bridge-b.example:7100        # on bridge A
```

Either side may dial, or both: they keep one connection.

### Pull through a bridge

```sh
bin/pull -bridge bridgehost:7100 -list
bin/pull -bridge bridgehost:7100 -model Qwen3.5-0.8B-Q4_K_M -chunk 2
```

A consumer serves its chunk's files to pull clients through the bridge (`-serve-files`, on by default), and one
started with `-seed-only` does only that: no weights loaded, no GPU, no sessions. Every file is checked against the
hash its source lists, and a cut-off download resumes.

### On other machines

| Script | What it does |
|---|---|
| `./deploy.sh [user@host]` | Installs the bridge on a Linux host as the systemd service `splitmesh-bridge` on port 7100 (TCP, and UDP for STUN). Rerun to update: its key and the keys it admits stay. `BRIDGE_FLAGS='-hidden deflate'` gives it flags, for as long as every run has them |
| `./package.sh` | Puts `consumer` (built for this host) and `split` and `pull` (macOS and Linux) in `dist/`, and builds Docker images of the bridge and of the server with the web UI |
| `./vast.sh run <model> [A\|B\|C]` | Rents 8, 4 or 2 V100 instances on vast.ai. Each builds ggml and the consumer, pulls its chunk through the bridge (with `HF=`, its layer range from Hugging Face) and hosts it. `./vast.sh cleanup` destroys every instance on the account |

Each file's header says how to use it.

## Reference

### API

| Endpoint | What |
|---|---|
| `POST /v1/chat/completions` | chat, whole or streamed; `"trace": true` adds a trace chunk per token |
| `POST /v1/completions` | a raw prompt |
| `GET /v1/tokens` | a WebSocket for a client with its own tokenizer: `{"tokens": […]}` in, a `{"token"}` per sampled token and `{"finish_reason", "usage"}` out |
| `GET /v1/models`, `GET /health` | the model served; 200 when the consumers tile it, else 503 with what is missing |
| `GET /v1/network` | the bridge's view: peers, models (architecture, context, experts) with their chunk groups and consumers (each with `rtt_ns`, the round trip to its bridge), servers, downloads |
| `GET /v1/network/requests`, `POST …/{id}/approve`, `…/deny` | connection requests (admin token) |
| `GET /v1/events` | server-sent events of what happens on the bridge |
| `GET /v1/moe` | the model's consumers with routed experts: what their routers picked and loaded, where the experts are, how they are steered |
| `POST /v1/moe/steer` | a consumer's steering from now on: `{"consumer", "bias", "offsets": [{"layer", "expert", "delta"}]}` (admin token) |

Chat requests take `messages`, `temperature`, `top_p`, `top_k`, `seed`, `max_tokens`, `stop` and `stream`;
`chat_template_kwargs: {"enable_thinking": true}` switches thinking on, and the `<think>` block comes back as
`reasoning_content`. A Qwen4 model takes `"reasoning_effort"` there too (`xhigh`, `high`, `low`, or `off` for no
thinking). Tool calling is not supported: `tools` in a request is a 400. An answer's `usage` has
`prompt_tokens_details.cached_tokens`: the prompt's tokens that a kept session already held, which did not run.

A trace chunk describes one token's trip round the ring (Qwen3.5-0.8B, three consumers on one M1 Pro):

```json
{"attempt": 1, "pos": 24, "tokens_in": 1, "token": 1814, "piece": " world", "step_ns": 8653000,
 "hops": [{"chunk": 0, "consumer": "9ee4938f7fa8:9ee4938f7fa8-2", "layers": {"layer0": 0, "layer1": 8}, "pos": 24, "t": 1,
           "in_bytes": 4, "out_bytes": 3462, "ns": 2195000, "compute_ns": 2186000, "link_ns": 79000, "ping_ns": 212000,
           "direct": true},
          {"chunk": 1, "…": "…"}, {"chunk": 2, "…": "…"}]}
```

`ns` is the time the frame spent at the stage and `compute_ns` the engine pass in it, both on that consumer's clock.
`link_ns` is the time from the stage before handing the frame off to this one receiving it, across two machines'
clocks: only its sum round the ring is exact. A session's first step has `pos` 0, `tokens_in` the tokens its prompt
ran, and `cached` the ones a kept session it continued already held. `in_bytes` and `out_bytes` are the payloads as they were sent, so
they show the bridge's `-hidden`. `direct` says the frame came over the two consumers' link. `ping_ns`
is the round trip between the two stages by the way the frame came: for a direct hop the link's own, which the
sending consumer measures from a frame to its confirmation and tells its bridge (at once for a new link, then every
2 s while it changes); for a relayed hop the sum
of the two consumers' connections to their bridges (and of the connections between those, when they differ), which
a bridge probes every 5 s. It is left out while not known. `step_ns` is the time from the token before, on the
head's clock. `attempt` is above 1 after a replay. A consumer's id is
`<its bridge's fingerprint>:<its key's fingerprint>-<n>`.

`GET /v1/moe` lists `consumers`, in layer order, each with `id`, `host`, `layers` and either `moe` or `error` (a
consumer of a peer bridge has `bridge` instead: ask that bridge's server). `moe` holds `experts` and `experts_used`,
`paged` (some experts are in host memory, so it can be steered), `counted`, the totals since the consumer loaded
(`passes`, `picks`, `loads`, `load_bytes`, `load_ns`, `stop_ns`), per layer `slots` and `layer_loads`, `usage` (the
picks of each expert, at `[layer * experts + expert]` with the layer counted in the consumer's range), `resident`
(base64, a bit per expert in the same order, `(experts + 7) / 8` bytes a layer, low bit first), and the steering in
force: `bias` and `offsets`. The server asks the bridge at most once a second. A steering replaces the one before:
`bias` takes 0 to 100, a `delta` -100 to 100, a `layer` is counted in the model, and what the consumer cannot take
is a 400.

Errors come as `{"error": {"type", "message"}}`: 400 `invalid_request_error`, `context_length_exceeded`,
`unsupported`; 401 `unauthorized`; 404 `not_found`; 408 `request_timeout`; 413 `request_too_large`; 429
`rate_limited`; 502 `bridge_error`; 503 `pipeline_incomplete`, `pipeline_busy`, `session_lost` (after the replays),
`bridge_unavailable`, `bridge_unauthorized`, `too_many_streams`.

### Web UI

Served at `/` with `server -ui web/dist`. Four screens:

| Screen | What it shows |
|---|---|
| Chat | The conversation, with the model's thinking; under an answer, how many of its prompt's tokens a kept session already held. Left: past chats, kept in the browser's localStorage, and a search across them. Right: the model, the consumers by layer range with the running chat's path, and tokens per second as a number and a chart |
| Network | The network as a graph (browser, server, bridge, peer bridges above it, the model's consumers by layer range with how each can be reached over UDP and its ping), the consumers of the running chat highlighted, each token flying round the ring, direct links drawn as arcs. A chart of ping, compute and transfer time per token; the consumers as a table; per-chunk latency cards with the step log, exportable as JSON or CSV; downloads |
| MoE | For a model with routed experts: which experts each layer's tokens pick (a heat map, with what is on the GPU), how many picks were already there, the loads and slots per layer, and the steering: a bias per consumer and an offset per expert, set with the admin token |
| Connect | The commands that add a machine to this network, filled in with its bridge and chunks, and the connection requests to approve |

A chat keeps streaming while another screen is open. `cd web && npm run dev` for development, `npm test` for its
tests.

### Flags

`-h` lists every flag. The ones that change behaviour:

| Binary | Flag | Default | Meaning |
|---|---|---|---|
| `consumer` | `-layers` | the chunk's own range, else all | layer range `a:b` of a full model |
| `consumer` | `-direct`, `-udp` | true, `:0` | link up with neighbouring consumers over UDP; the socket's address |
| `consumer` | `-natpmp` | `auto` | the NAT to ask for a port mapping: an address, `auto` (a guess), `off` |
| `consumer` | `-stun` | the bridge's address | where to ask which address the UDP socket sends from |
| `consumer` | `-batch`, `-max-sessions` | 8, 8 | single-token steps of different sessions per GPU pass; sessions at once |
| `consumer` | `-batch-wait` | 500µs | on a consumer that hosts every layer: how long a GPU pass waits for the steps of the other sessions that are mid-answer, so that they share it; `0`: it takes the steps that are queued |
| `consumer` | `-keep-sessions` | 8 | finished sessions whose state it keeps for the next turn of their chat; they hold GPU memory until a live session needs it |
| `consumer` | `-max-pos`, `-max-kv-bytes` | 65536, 4GiB | positions a session may reach; GPU memory all sessions may hold, their marks too |
| `consumer` | `-gpu-weights` | everything on the GPU | most GPU memory for the weights; routed experts that do not fit are loaded when picked |
| `consumer` | `-slot-profile` | the same number per layer | a `layers.csv` of expert loads by layer and slot count |
| `consumer` | `-expert-bias` | 0 | added to the router's score of the experts on the GPU; `100` loads none. The start value: `POST /v1/moe/steer` changes it |
| `consumer` | `-expert-stats` | false | count the routers' picks for `GET /v1/moe` with every expert on the GPU too; each layer's picks are then read back from it, at about the cost of `-gpu-weights`' own stops |
| `consumer` | `-serve-files`, `-seed-only` | true, false | let pull clients fetch this chunk; do only that |
| `bridge` | `-listen` | `:7100` | TCP for everything that dials in, UDP for STUN |
| `bridge` | `-ws` | none | a second address, for pages in a browser: WebSocket over plain HTTP, as an `app` or a `consumer` |
| `bridge` | `-peer` | none | a bridge to peer with (repeatable) |
| `bridge` | `-pass` | 1024 | prompt tokens per pass, 4096 at most, and no more than fit an 8 MiB frame of every stage that hands hidden states on, as it sends them: 1379 of Flash-Next's rows in `fp4`, 204 in the other two, and 204 to a consumer built before the count went by encoding. A model on one consumer hands on none. Larger passes run a prompt faster, hold a consumer's other sessions up for longer at a time and take more GPU memory (Flash-Next: 1.8 GB more at 4000 than at 1024) |
| `bridge` | `-hidden` | `fp4` | how stages send each other hidden states: `fp4` (4-bit floats, a seventh of the bytes: the output changes a little), `deflate` (float32 compressed, a sixth smaller and the same values), `raw` (float32 as they are) |
| `bridge` | `-stall`, `-session-idle` | 2m, 10m | a session without progress is lost; one nobody polls is ended |
| `bridge` | `-print-key` | | print this bridge's key line and exit |
| `server` | `-model`, `-bridge`, `-listen`, `-ui` | | the model dir (tokenizer, template), its bridge, the HTTP address, the UI's files |
| `server` | `-thinking`, `-max-tokens`, `-max-concurrent` | false, 1024, 8 | defaults and limits of a request |
| `server` | `-keep` | 8 | finished sessions the bridge keeps for this server, so that the next turn of a chat continues one; 0: none |
| `server` | `-origins` | none | origins besides the server's own whose pages may open `/v1/tokens`, separated by commas; `*`: every one |

State lives in `~/.splitmesh` (`key`, `authorized_keys`, `known_bridges`, `admin_token`). For measurements the
consumer reads `SPLITMESH_ROUTES` (a file that gets every router pick), `SPLITMESH_PAGE_LOG`, `SPLITMESH_MAX_ROWS`,
`SPLITMESH_PASS_LOG` (a file that gets a line per GPU pass: when, at which position, its rows, its sessions, whether its
graph was built or the one before rerun, and the microseconds before and in the computation), `SPLITMESH_KV=q8_0` (an
8-bit KV cache, where the default is float16: ggml-cuda then reads it with other kernels, without the one that gathers
only a token's picked rows) and `SPLITMESH_PASS=N` (a consumer that is a session's whole path cuts passes of N tokens
whatever its bridge says; the bridge holds `-pass` to 4096).

### Test

```sh
go test ./...                          # no GPU needed: the network runs with a stand-in engine
go test -race ./...
go test -tags ggml ./internal/ggml     # the engine, on this machine's GPU; needs the models in models/
SPLITMESH_TEST_35B=1 go test -tags ggml -run /35B ./internal/ggml
SPLITMESH_TEST_QWEN4=1 go test -tags ggml -run /Qwen4 ./internal/ggml
cd web && npm test
```

The engine's tests compare its logits with llama.cpp's flash attention (`-fa on -ctk f16 -ctv f16`) on the same files
(`internal/ggml/testdata`), on Metal and, with references of their own, on CUDA. `uv run --with tokenizers python3
internal/ggml/testdata/refs.py OUT_DIR` remakes the references (`--old`, `--cuda` and `--only` choose what); CUDA's are
an RTX PRO 6000 Blackwell's, and another kind of GPU needs them remade on it. They are also their llama.cpp's and
ggml's (Metal's: Homebrew's 1.1.1 on 1.2.0): after an upgrade of either, remake them, or the long prompts no longer
match. The tests and the references run with ggml's fusion of ops off, on both backends. Model tests skip when their file is missing. One set of cases
(`--only tiny-wide`) loads the tiny qwen4exp model with a wider budget of positions, so that a token chooses among many
blocks with close scores: there a pick turns on how the indexer's keys are rounded, which the other cases never show.
Its CUDA references are not kept here but made on the box that runs the test: ggml-cuda leaves the tiny models'
attention to the CPU, so their logits are their host's (0.0003 to 0.0005 between two hosts of one card), and that is
enough to move a pick in these cases.

### Layout

```
cmd/{bridge,consumer,server,split,pull}   flags and wiring
internal/bridge  consumer  server  hub    what each binary does
internal/mesh                             the UDP socket: STUN, NAT-PMP, links, sealed datagrams, message transfer
internal/wire                             everything that crosses a connection: rpc types, messages, frames
internal/ggml                             the engine (cgo, build tag ggml)
internal/gguf  tok  chat  auth  sample    GGUF files, tokenizer, chat template, keys, sampler
internal/ws                               the WebSocket a browser comes through
web/                                      the React UI
```

Dependencies point inward: `cmd` uses the packages of the second row, which use the ones below. Chunk files keep the
`splitnet.*` metadata keys of the implementation this one follows, so chunks cut by it still load.

## Measured

On an M1 Pro (32 GB) unless said otherwise, greedy decoding, medians of the decode steps of one answer. Outside the
paragraph that compares them, the hidden states went raw: what is now `-hidden raw` was the only way then, and
`fp4`, today's default, adds 0.1 ms to a token of the 0.8B on one machine, as `deflate` does. Outside the last
two paragraphs a pass carried 128 prompt tokens, the default then.

**The ring (Qwen3.5-0.8B Q4_K_M).** One consumer: 8.5 ms per token. Three consumers on one machine: 9.4 through the
relay, 9.3 over direct links, 9.3 across two peered bridges; the answers are the same text. With the bridge 20 ms
away from the consumers (a delaying proxy in between): 156.5 ms per token through the relay, 10.6 over direct links.
A prompt of 6312 tokens goes through three consumers in 4.5 s.

**Kept sessions** (`server -keep 8` against `-keep 0`; one bridge, a chat of six turns with a system prompt of about
940 tokens, greedy, its time to the first token as the client sees it; after a warm-up, `-keep 8` ran before and
after `-keep 0`, since the 35B-A3B's experts page in for minutes):

| | 0.8B, three consumers | | 35B-A3B, two with `-gpu-weights 4GiB` | |
|---|---|---|---|---|
| | `-keep 0` | `-keep 8` | `-keep 0` | `-keep 8` |
| The first turn (the whole prompt, ~950 tokens) | 0.65 s | 0.65 s | 10.3 s | 10.5 to 11.3 s |
| Each later turn | 0.65 to 0.74 s | 55 to 67 ms | 10.7 to 12.4 s | 0.42 to 0.89 s |
| The six turns' first tokens, in all | 4.1 s | 0.97 s | 67.5 s | 13.2 to 14.4 s |
| Prompt tokens run in the six turns | 6154 | 1141 | 6200 | 1174 |
| The last turn again (a regenerate) | 0.70 s | 21 ms | 11.5 s | 0.10 s |

A later turn runs the previous answer, the new message and the generation prompt (33 to 72 tokens), a regenerate only
the generation prompt (7). The answers were the same text under both settings, with thinking too (0.8B). The cut at
the mark cost the 0.8B's first turn nothing measurable, and the 35B-A3B's 0.2 s at most. A mark is 6.7 MB on each of
the 0.8B's three consumers and 33 MB on each of the 35B-A3B's two: 20 and 66 MB for the whole models.

The same chats on Flash-Next (Q4_K_M as two consumers of 24 layers with `-gpu-weights 29GiB`, on rented V100s in
Minnesota and Colorado, through the bridge in Paris with `-hidden fp4`, the server on this Mac, 2026-11-27):

| | `-keep 0` | `-keep 8` |
|---|---|---|
| The first turn (the whole prompt) | 21.1 s | 20.9 to 25.1 s |
| Each later turn | 20.9 to 25.7 s | 1.21 to 1.43 s |
| The six turns' first tokens, in all | 139.6 s | 27.4 to 31.9 s |
| The same with thinking | 156.3 s | 29.1 to 30.0 s |
| A regenerate | 23.7 s | 0.37 s |

A prompt's passes are large frames, which cross the Atlantic twice through the bridge's relay: that, more than the
GPUs, makes a whole prompt's 21 s. A later turn ran 17 to 23 tokens. Qwen3.8's template keeps the thinking, and 14
of the 15 continues were from the end: the answers, with thinking or without, encoded back to the tokens that had
been sampled; the other was the regenerate's, from the mark. The plain chat's answers were the same text under both
settings. The thinking chat's parted at its third turn: a continued session runs other passes than a new one, CUDA
rounds by a pass's rows, and that moved a near-tie in the reasoning.

**Across the internet, through two NATs.** The first half of the 0.8B on this Mac behind a home router, the second
on a rented V100 in a container in Minnesota: the two consumers punched a link, 50 of 50 hidden-state frames went
over it, a token took 155.8 ms (two crossings of 73 and 68 ms plus 14 ms of compute), and the answer was the same
text as on the Mac alone.

**A link that loses blocks** (loopback, a decode frame of 17 blocks, 2000 frames, from send to delivery):

| Blocks lost | Median | 99th percentile | Frames repaired | Not confirmed in time |
|---|---|---|---|---|
| 0% | 0.21 ms | 0.44 ms | 0 | 0 |
| 0.1% | 0.21 ms | 0.45 ms | 32 | 0 |
| 1% | 0.24 ms | 0.46 ms | 284 | 0 |
| 5% | 0.26 ms | 19.1 ms | 1121 | 0 |

A repair costs one round trip, or 15 ms when the last block is among the lost.

**What goes between stages** (`bridge -hidden`; the 0.8B as three consumers and the 35B-A3B as two with
`-gpu-weights 4GiB`, one greedy chat with a prompt of 201 tokens under each):

| | `raw` | `deflate` | `fp4` |
|---|---|---|---|
| Bytes a token and hop, 0.8B | 4096 | 3460 | 608 |
| Bytes a token and hop, 35B-A3B | 8192 | 6880 | 1216 |
| The prompt between the 0.8B's stages | 1.65 MB | 1.38 MB | 0.24 MB |
| ms per token, 0.8B | 9.8 | 9.9 | 9.9 |
| The answer | | raw's, token for token | another wording from the 4th token on (0.8B), the 18th (35B-A3B) |

On one machine the time stays, since bytes cost nothing there; what fewer bytes do to a link with latency or loss
was not measured. Over 16 prompts and two cuts FP4 moves the next token's distribution by 0.008 nats on the 0.8B (KL
divergence; 0.036 at most), its most likely token staying in 15, and by 0.003 (0.009) on the 35B-A3B, staying in all
16 (`TestEncodings`). While the format was chosen, the 35B-A3B's moved twice as far without the exact values.
Encoding a prompt pass of Flash-Next's size (128 tokens of 10240 floats, 5.2 MB) takes 8 ms deflated and 9 ms in
FP4, decoding it 12 ms and 1.4 ms, against 1.7 ms each way raw. With a consumer built before the encodings in a ring
under `fp4`, the frames to and from it stay raw and the other edge carries FP4.

Over a slow relay: a proxy between each consumer and the bridge adds latency and caps the rate, each way, and there
are no direct links, so a frame between two stages crosses two such links. The 0.8B as three consumers, a prompt of
926 tokens in 8 passes (7.6 MB of hidden states raw, 6.3 deflated, 1.1 in FP4):

| Each link | | `raw` | `deflate` | `fp4` |
|---|---|---|---|---|
| 10 ms, 300 Mbit/s | the first token | 1.62 s | 1.57 s | 1.29 s |
| | each token after | 95 ms | 96 ms | 95 ms |
| 30 ms, 100 Mbit/s | the first token | 3.49 s | 3.33 s | 2.52 s |
| | each token after | 218 ms | 220 ms | 221 ms |
| 30 ms, 20 Mbit/s | the first token | 8.52 s | 7.56 s | 3.29 s |
| | each token after | 225 ms | 225 ms | 223 ms |

A decode step is six links of latency whatever its bytes, and a prompt is bytes. The proxy stands for a link's rate
and latency and not for TCP on a real path (no slow start, no loss), which favours large frames.

Over a direct link that loses blocks, with 20 ms added each way (two ends on loopback behind the lossy network of
the links' tests; frames the size of each model's decode step, 300 of each, the mean time from send to delivery):

| Blocks lost | A decode step of | `raw` | `deflate` | `fp4` |
|---|---|---|---|---|
| 1% | the 0.8B (5, 4, 1 blocks) | 22.6 ms | 22.8 ms | 20.4 ms |
| | the 35B-A3B (9, 7, 2) | 23.9 ms | 23.9 ms | 21.8 ms |
| | Flash-Next (41, 34, 7) | 34.9 ms | 33.3 ms | 23.2 ms |
| 5% | the 0.8B | 27.8 ms | 28.4 ms | 20.4 ms |
| | the 35B-A3B | 34.6 ms | 33.4 ms | 24.7 ms |
| | Flash-Next | 58.8 ms | 58.7 ms | 31.5 ms |

Without loss each takes 20.5 to 22.6 ms. A repair costs a round trip, and a frame of fewer blocks needs one less
often: of Flash-Next's raw frames 31% were repaired at 1% and 87% at 5%, of its FP4 frames 6% and 25%. A frame of
one block that is lost is not repaired by its link: it comes through the relay, where it is sent as well (0.7% and
3.3% of the 0.8B's FP4 frames here), and it no longer counts toward taking the link down.

**Two sessions on one pipeline.** Decode alone: 9.1 ms per token. While another session runs prompts of 6312
tokens: 88 ms, almost all of it waiting in each consumer's one engine queue behind 128-token passes (20 to 39 ms
at a stage against 3 to 11 ms of compute). The links stay at 0.2 ms. `bridge -pass` trades the two.

**A request that is cancelled.** The ring runs ahead of its server. With the bridge 20 ms away and 10.6 ms per
token, a client that hangs up leaves 8 to 12 tokens sampled and never delivered.

**Router bias, Qwen3.5-35B-A3B Q2_K, half of each layer's 256 experts on the device** (4 texts, 255 decode steps
each; ms per token):

| Device | Bias | ms/token | of it loading | Loads per token | NLL per token |
|---|---|---|---|---|---|
| M1 Pro | 0 | 52.5 | 7.9 | 19.1 | 0.737 |
| M1 Pro | 0.5, picked on the host | 47.1 | 2.0 | 5.9 | 0.758 |
| M1 Pro | 0.5, added in the graph | 47.9 | 2.2 | 5.9 | 0.758 |
| V100 | 0 | 22.8 | 7.3 | 18.9 | 0.738 |
| V100 | 0.5, picked on the host | 18.4 | 2.4 | 5.9 | 0.764 |
| V100 | 0.5, added in the graph | 18.3 | 2.4 | 5.9 | 0.757 |

The two ways of adding the bias cost the same within the noise of the runs (0.5 to 1.3 ms), on both devices. The
host-side pick is the one kept; the in-graph one was measured and removed.

**The 35B-A3B on one V100 (32 GB), as a pipeline.** One consumer with the whole model (12.6 GB) on the GPU: 8.2 ms
per token. Two consumers with 134 of 256 experts each (7.5 GB together): 31.2 ms per token and the same text; with
`-expert-bias 0.5`: 25.8 ms.

**Flash-Next on one card, beside vLLM and Basalt** (2026-12-08, a rented RTX PRO 6000 Blackwell with 96 GB: Q4_K_M
as one consumer of all 48 layers under `-hidden raw`, on ggml v0.29.0 built there with CUDA 13.0 and
`-DCMAKE_CUDA_ARCHITECTURES=120`; vLLM with primitive-ai's NVFP4 checkpoint and its MTP draft of 3 tokens; Basalt
v0.7.1 with its NVFP4-DQ6_K pack, drafting as it ships and, for 4 of the rounds, switched off. One engine loaded at a
time and the same streamed requests to each: greedy, thinking off, 12 rounds of 19 requests drawn from 15 public
datasets, then 4 and 8 clients in a closed loop for 3 minutes each. Medians; an answer's tokens are counted again
with the model's tokenizer, since a drafting engine sends several in a chunk):

| | vLLM | splitmeshai | Basalt | Basalt, no drafting |
|---|---|---|---|---|
| Decode, tokens a second | 158 | 132 | 308 | 196 |
| The same prompts' decode rate against vLLM's | | 0.74 | 1.96 | 1.18 |
| The first token of a prompt under 500 tokens | 138 ms | 105 ms | 130 ms | 168 ms |
| The first token of a prompt of 16,200 tokens | 1.39 s | 12.5 s | 1.76 s | 1.77 s |
| A prompt's tokens a second, at 4k and at 16k | 11,211 and 11,660 | 1,380 and 1,290 | 8,329 and 9,189 | 8,054 and 9,152 |
| Decode after a prompt of 4k and of 16k | 150 and 152 | 95 and 60 | 296 and 307 | 192 and 193 |
| Tokens a second over whole requests of the eight short kinds of prompt: 1, 4, 8 clients | 156, 388, 472 | 120, 138, 188 | 270, 322, 370 | 163 with 1 |
| The same over all 16 kinds of prompt, 1 client | 133 | 72 | 218 | 148 |
| A chat's later turns: the first token; prompt tokens kept, of 549 | 140 ms; 0 | 65 ms; 500 | 91 ms; 500 | 239 ms; 506 |
| From the start of the processes to the first answer | 239 s | 42 s | 20 s | 19 s |
| Most GPU memory in use, MiB | 95,197 | 85,756 | 78,954 | 77,232 |
| Round 1 sent again: the same text | 4 of 19 | 18 of 19 | 19 of 19 | |

All 48 layers fit on the card: 84.4 GB of weights (81,292 MiB in use after the load) and the 35.2 GB n-gram table on
the host, read from the mapped file. With no draft a token takes 7.6 ms whatever is being written, 129 to 133 tokens
a second over twelve kinds of answer, where vLLM's draft makes 133 (a story) to 231 (JSON) of its rate and Basalt's
236 to 524; on stories the three-token draft buys vLLM nothing over splitmeshai (133 against 131). A prompt is where
splitmeshai loses: its passes run at 1,300 tokens a second, a ninth of vLLM's rate, and a token after a long prompt
is slower (95 a second after 4k, 60 after 16k). Clients share the consumer's one engine queue: on short prompts
eight get 188 tokens a second between them where one gets 120, and vLLM's eight get 472 where one gets 156. Kept
sessions show in a chat's later turns, the fastest of the three. The three engines counted the same prompt tokens as
the Hugging Face tokenizer on a 16k document, a seven-message chat and a Japanese prompt, and passed the same answer
checks within what 12 items can show (HumanEval 11 of 12 each; MMLU 9 for splitmeshai's Q4_K_M, 11 for the two NVFP4
engines). One host, one evening, one run of each engine.

**Flash-Next on one card, with larger passes and shared decode passes** (2026-12-10, another rented RTX PRO 6000
Blackwell, the requests and settings of the paragraph above. "Before" is that paragraph's build, commit `62a24e9`, run
again that day. The other columns are the build that keeps a session's pooled indexer keys, grows its caches on the
GPU, reruns one decode graph for 256 tokens and has a decode pass wait for the other sessions' steps, at three
settings of `-pass`. Medians; 12 rounds for the first two columns, 4 for the others):

| | Before, `-pass 128` | `-pass 128` | `-pass 512` | `-pass 1024` |
|---|---|---|---|---|
| The first token of a prompt of 350 tokens | 265 ms | 263 ms | 161 ms | 166 ms |
| of 730 tokens | 505 ms | 501 ms | 316 ms | 214 ms |
| of 1,413 tokens | 967 ms | 968 ms | 528 ms | 423 ms |
| of 4,080 tokens | 2.92 s | 2.89 s | 1.41 s | 1.05 s |
| of 16,184 tokens | 12.4 s | 12.3 s | 6.22 s | 4.77 s |
| A prompt's tokens a second at 16k | 1,306 | 1,314 | 2,602 | 3,388 |
| Decode, tokens a second: short prompts, after 4k, after 16k | 135, 97, 61 | 136, 105, 69 | 135, 106, 69 | 136, 105, 69 |
| Tokens a second with 4 and with 8 clients | 141 and 187 | 214 and 254 | | 224 and 270 |
| Most GPU memory in use, MiB | 85,050 | 84,850 | 85,520 | 86,368 |

A pass costs less a row the more rows it has: 85 to 98 ms for 128 rows, 169 to 200 for 512 and 253 to 307 for 1024
(the higher figures past 2052 positions, where attention is sparse). So `-pass` is now 1024, which leaves vLLM's
prompt rate at 3.4 times splitmeshai's where it was 9 times; a prompt of 350 tokens is one pass at 512 already and
gains nothing more. After a long prompt a token no longer waits for a graph: a decode step's graph was built every
fourth token there and is now built twice in 256 (a step after 4k: 9.44 ms at the median and 9.55 at the 95th
percentile, against 9.60 and 12.35). The step at which a session's caches grow takes 13 to 20 ms at 4,097 positions
and 21 ms at 16,385, against 40 ms and 127 to 294 ms, and the caches take 51.5 KB a position at 16k where they took
55.3. With several clients a decode pass waits up to 0.5 ms for the steps of the other sessions that are mid-answer
(`-batch-wait`): each of 15,963 passes then carried them all, where without the wait one in ten did, at 142 and 193
tokens a second. Passes of 1024 tokens hold the other sessions up for longer at a time: with 8 clients one gap between
two tokens in a thousand is over 210 ms, against 155 ms with passes of 128. Between a prompt's last pass and the
generation prompt's, where the session's state is copied to the host for the next turn, the consumer's pass log shows
9 ms, and 40 to 57 ms in one request of seven; the earlier build's first tokens jump the same way.

At `-pass 128` the answers were the earlier build's word for word in 219 of 228 requests. The other 9 follow the 16k
prompts, where the earlier build gave another text than its own repeat an hour later in 3 of 3: ggml's top-k on CUDA
does not promise the same pick among more than 4096 candidates, and a 16k context has 4160 blocks. The logits of 2,940
passes of the two small test models were the same in both builds, bit for bit. Another `-pass` rounds a prompt longer
than the smaller pass differently, in the earlier build too: 16 to 18 of 76 answers were another text at 204, 512 and
1024 than at 128, none of them after a prompt of at most 128 tokens.

With ggml built with `-DGGML_CUDA_GRAPHS=ON` the same build decodes at 139, 108 and 70 tokens a second and gives the
same logits, runs a prompt pass 1 to 4% slower and gains nothing with several clients (217 and 253);
`GGML_CUDA_GRAPH_OPT=1` adds nothing to that. Without ggml's fused kernels (`GGML_CUDA_DISABLE_FUSION=1`) a token
takes a fifth longer (113 a second). One host, one afternoon, one run of each setting.

A consumer built before a frame's rows went by its encoding takes fewer of them, and the bridge sees that (the 0.8B as
two consumers on the M1 Pro, `-pass 4096`, a prompt of 4,137 tokens): with such a consumer second, the passes are of
the 2,047 rows it takes; with it first, or with two of this build, the prompt goes in a pass of 4,096 rows and one of
the rest. The same answer each way.

**Flash-Next on one card, with flash attention on a float16 cache and marks inside a pass** (2026-12-11, a third rented
RTX PRO 6000 Blackwell, the requests and settings of the two paragraphs above. "Before" is the build of the paragraph
above, commit `a8668ce`, run again that day; this host is slower than that paragraph's, and the same build decodes short
prompts at 113 tokens a second on it where it did 136. The other columns are the build that attends with ggml's flash
attention on a float16 cache and takes a prompt's mark at a row inside a pass, at two settings of `-pass`. Medians; 12
rounds for the first two columns, 4 for the third):

| | Before, `-pass 1024` | `-pass 1024` | `-pass 4096` |
|---|---|---|---|
| The first token of a prompt under 200 tokens | 103 ms | 61 ms | 65 ms |
| of 350 tokens | 163 ms | 126 ms | 130 ms |
| of 730 tokens | 217 ms | 175 ms | 178 ms |
| of 1,413 tokens | 411 ms | 365 ms | 271 ms |
| of 4,080 tokens | 973 ms | 902 ms | 727 ms |
| of 16,184 tokens | 4.36 s | 3.80 s | 3.23 s |
| A prompt's tokens a second at 16k, and its passes | 3,707 in 17 | 4,256 in 16 | 5,019 in 4 |
| The first token of a chat's later turns | 72 to 80 ms | 40 to 43 ms | 39 to 42 ms |
| Decode, tokens a second: short prompts, after 4k, after 16k | 113, 102, 67 | 114, 104, 104 | 115, 106, 105 |
| Tokens a second with 4 and with 8 clients | 217 and 259 | 237 and 289 | |
| A session's caches, KB a position | 55.3 | 30.7 | 30.7 |
| Most GPU memory in use, MiB | 86,408 | 85,024 | 86,254 |

The 16,184-token prompt alone, 5 rounds at each size of pass (a frame carries 4,096 rows at most, so the passes of 8,000
are a consumer's own, through `SPLITMESH_PASS`):

| Rows a pass | 1,024 | 2,000 | 4,000 | 8,000 |
|---|---|---|---|---|
| Passes | 16 | 9 | 5 | 3 |
| The first token | 3.80 s | 3.38 s | 3.12 s | 3.09 s |
| The prompt's tokens a second | 4,256 | 4,782 | 5,177 | 5,230 |
| Most GPU memory in use, MiB | 85,024 | 86,036 | 86,852 | 88,482 |

After a long prompt a token costs what it costs after a shorter one: a step takes 9.58 ms after 16k and 9.53 after 4k,
where it took 14.87 and 9.75, so the 0.42 ms a step gained per 1,000 tokens of context are gone. Before, every step
copied each attention layer's cached values and scored all of its rows; flash attention reads the keys and values where
they lie. From 4,102 cached rows on, ggml's CUDA kernel for one to four query rows reads only the rows the indexer
picked, 2,051 at most. At 16k that saves nothing a client can measure: with `SPLITMESH_KV=q8_0`, a cache that kernel
does not take, a step after 16k takes 9.47 ms. The 8-bit cache holds 19.2 KB a position and costs a chat's later turn 2
ms; 5 of 36 of its answers are the float16 cache's text, and llama.cpp's references are made with float16.

A prompt's passes get no such kernel below about 33,000 cached rows: they read the whole cache as before, and gain from
what a pass costs. A row of a 1,024-row pass costs 228 µs at the start of the 16k prompt and 247 at its end, where it
cost 214 and 309; in passes of 4,000 rows it costs 181 to 199, and in passes of 8,000 the same, so the gain ends near
the 4,096 rows a pass may have. A pass of exactly 4,096 rows takes 814 ms where one of 4,000 takes 723, which is why
`-pass 4000` runs the 16k prompt faster than `-pass 4096`.

The generation prompt no longer runs as a pass of its own, and a mark is a copy on the GPU and not one to host memory. A
request takes one pass less, 16 for the 16k prompt and one for a chat's later turn; the first token of a prompt under
200 tokens comes after 61 ms where it took 103, and that of a later turn after 40 to 43 ms where it took 72 to 80. The
rounds peak 1.4 GB lower.

Four and eight clients get 237 and 289 tokens a second between them where they got 217 and 259, and with eight one gap
between two tokens in a thousand is over 174 ms where it was over 196. A session's caches take 30.7 KB a position where
they took 55.3.

The answers are no longer the earlier build's: 79 of 228 are the same text, and the others part from it after 26 tokens
at the median. Float16 keys and values and other attention kernels round otherwise, and a prompt's last rows, the
generation prompt's, now run in the prompt's own wide pass and not in a pass of 7 rows, which CUDA multiplies with other
kernels. Each build repeats itself: half an hour later the earlier one gave its own text again in 71 of 76 requests and
this one in 73 of 76, all but one of the others after 16k prompts. What an answer can be checked against came out alike
over the 12 rounds, earlier build first: MMLU's letter 9 and 9 of 12, GSM8K's number 6 and 5, HotpotQA's answer 10 and
10, JSON that parses 12 and 12, HumanEval's tests 11 and 11.

The references before were llama.cpp's with the attention the engine had then (`-fa off`, float32 caches). In the small
models' twelve cases the next token is the same under both. Over every pass of the engine's dump test the two builds
pick the same next token in 3,918 of 3,960 passes on the M1 Pro, all 990 of the 0.8B's among them, and in 4,848 of 4,950
on the card, never where the earlier build's choice led by more than 0.33.

On the card the engine's logits are those of llama.cpp v0.9.0 built there to 5e-6 in the small models' twelve cases,
once ggml-cuda's fusion of ops is off on both sides, as the tests now run; with it on, in eleven. Flash-Next itself was
held against llama.cpp there too, on the first 4,300 tokens of a 16k document, in passes of 1,024 and one token at a
time. Against llama.cpp with flash attention on float32 caches its logits are the same to 5e-6 both ways, as the earlier
build's were against llama.cpp with the attention of its day. Against llama.cpp with float16 caches, the references'
setting, they are the same to 5e-6 under 2,052 positions and 0.3 to 0.5 apart at 4,300, with the same next token:
llama.cpp keeps the indexer's keys in the type of its cache, the engine kept them float32, and a pick among a thousand
blocks can then fall otherwise. llama.cpp is 0.39 from itself there between passes of 1,024 and of one, and the engine
0.60.

The indexer's keys are float16 since, the raw and the pooled ones: rounded when they are stored, as llama.cpp's cache
rounds them, and pooled and scored as stored. Every number above is of float32 keys. That evening a fourth RTX PRO 6000
Blackwell ran both builds on one host, the one above (float32 keys) and this one: 6 rounds each with 4 and 8 clients,
then 4 rounds each again. With ggml-cuda's fusion of ops off on both sides, as the tests run, Flash-Next's logits are
llama.cpp's to 5e-6 at 279 tokens and at 4,300, in passes of 1,024 and one token at a time; float32 keys leave them
0.34 and 0.55 apart at 4,300. With the fusion on, as a consumer runs, one token at a time is the same to 5e-6 as well
(float32 keys: 0.29) and passes of 1,024 are 0.11 apart (0.51): which ops ggml fuses depends on the graph, and the two
graphs are not the same there. Nothing a client measures moved. After a 16k prompt the two builds decode at 126.6 and
126.2 tokens a second, 126.8 both in the repeat, and a step takes 7.86 and 7.87 ms; the 16k prompt's first token
comes after 3.53 and 3.56 s, a chat's later turns' after 36 to 40 and 38 to 41 ms, and 4 and 8 clients get 245 and
302 tokens a second under either. (That host is the faster one: short prompts decode at 138 tokens a second on it,
114 on the morning's.) A session's caches take 27.6 KB a position where they took 30.7, 19 MB less for a session of
16k; with the 8-bit cache, whose indexer keys are float16 too, that count comes to 16.1. Where attention is dense,
under 2,052 prompt tokens, all 102 answers are the float32 build's text; of the 12 past it 11 are another text, where
a build run twice gives another text than its own in 2 of 8 to 6 of 12. The engine's tests on that card: 132 pass and
the same 6 fail.

What a small model shows is measured on both. The tiny test model with a budget of 256 positions in place of its 8, so
that a token picks 64 blocks of up to a thousand, gives the logits of llama.cpp's float16 cache to 5e-6 over 4,000
tokens in passes of 250 and over 1,500 one at a time (`TestIndexerKeys`): on the M1 Pro, where float32 keys left it
0.010 and 0.035 from them, and on the card, where they left 0.011 in the first. On the card that holds only against
references made by llama-debug with the engine's four CPU threads: the tiny model's attention runs on the CPU there, a
pass of one row sums in an order that depends on the thread count, and with llama-debug's own count the second case is
0.0016 off. On the M1 Pro twenty-one more such prompts of 400 to 4,000 tokens, at budgets of 64 and 256, match to 5e-6
too, where float32 keys left eighteen of them 0.00005 to 0.014 off; the next token is the same in every one, with
either keys. With its own budget of 8 the tiny model never showed the difference, at 3,000 tokens either.

A ring takes a mark inside a pass only when every stage says it can (the 0.8B as two consumers on the M1 Pro, a prompt
of 4,137 tokens): with a consumer of the earlier build first or second, the first stage still ends a pass at the mark
and the prompt takes 6 passes; with two of this build it takes 5. The second turn continued from the kept session each
way, 4,130 tokens cached. One host, one morning, one run of each setting.
