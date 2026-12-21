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
bin/pull -out $M ggml-org/Qwen4-35B-A3B-GGUF mtp-Qwen4-35B-A3B-Q4_0.gguf   # its MTP head, for drafting
./run.sh $M 2
```

With the MTP head beside the model the consumers draft by default (`-draft 3`): they send each sampled token round
with three guesses of the tokens after it, which the model's MTP head makes, and keep those that were right (How it
works, Drafts): an answer takes fewer trips. With or without a head they also guess from the session's own text where
it repeats (`-lookup 7`, the default too), which triples the speed of a code edit where no head guesses and adds a
half where one does (Measured, Drafts by lookup). `-draft 0` turns the head's guesses off and `-lookup 0` those from
the text; with both a consumer sends one token a trip, as it did before either. On Metal a drafted answer was the
undrafted text in every short chat tried and in 15 of 18 longer answers, the three stories of 768 tokens parting from
it. On CUDA a pass of several rows rounds otherwise than a pass of one, and over half of Flash-Next's answers come out
as another text, which the answers' checks do not tell from the undrafted one (Measured, Drafts). With lookup alone,
as a model without a head runs, fewer part: 1 of 18 on Metal and 19 of 72 on the card.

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

Each frame carries its position, and a stage runs its session's frames in the order of their positions. It drops a
frame behind its position, so one that arrives twice is harmless, and holds one that comes ahead of it until the
frames before it have run.

**Overlap.** Of a prompt, several passes are under way at once on a path of several consumers: as many as it has
consumers, eight at most (`bridge -ahead`). The first stage runs the next pass as soon as it has handed one on, and the head's `next`
after each pass, which used to start the next one, now says that one has been round. So the consumers work at the same
time, and a prompt's frames, which are too large for a link, cross the relay one behind the other, where each waited
for the one before to come all the way round. While another session of the first stage's consumer is mid-answer, the
prompt's passes go one at a time as before: on a relayed link that session's frames wait behind the prompt's, behind
one frame so and behind all that are under way otherwise (`-prompt-hold 0`, which lets a prompt hold answers up, lets
its passes go ahead there too). That is why frames reach a stage out of order: a prompt's small last
pass goes over a link and is there before the large one before it has left the relay. A consumer hands its bridge the
next large frame when the one before is written, so a connection's other messages wait behind one frame, as they did;
and what the first stages of one consumer have under way together stays within what a relay queues. A relay queue
that is full all the same costs the session whose frame found no room, which its server replays, and no longer the
consumer's connection. With one consumer on the path that is older than this, each pass waits for the one before, as
ever.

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
along it up to ten times a second, when nothing else waits in the connection's queue, so that no TCP connection on the
way falls back to its starting window between two steps.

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
continues the same sequence. A session without progress for `-stall` counts as lost too, and so does one whose frame
found a bridge's relay queue full.

**Kept sessions.** A chat's next turn repeats the whole conversation, so instead of running all of it again the
server has the bridge keep a finished session on its consumers (`server -keep 8`) and continues it. While a prompt
goes through, every stage takes a mark where the generation prompt starts, at the end of the conversation before the
new turn: a copy in GPU memory of its recurrent state there (the conv and delta-net state of each recurrent layer,
and Flash-Next's PLE history; 20 MB for the whole 0.8B, 66 MB for the 35B-A3B). A stage takes it at a row inside a
pass: the first stage ends a pass there only when a stage of the path is older than that, which costs a prompt one
more pass. The KV rows need no copy: a session that runs on from an earlier position overwrites the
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

**Shared system prompts.** Two chats that start with the same long system prompt run it once. When a chat's system
turns come to 1,024 tokens or more, every stage takes one more mark where they end, which the session holds for as long
as it lives. A new chat that starts with the same tokens, while that session is answering or kept, starts as a copy of
it: the bridge puts the new session on the same consumers, each copies the mark and the cache's rows before it on its
GPU, and only the tokens after the system prompt run. The first chat goes on undisturbed, and its own next turn still
continues its own session. A stage of the path that is older than this means no copies, and a copy that fails for any
reason costs a whole read of the prompt, as before. Chats that start at the same moment each read the prompt, since
there is no mark to copy yet. `server -keep 0` turns this off too.

**Several sessions.** A consumer runs what waits for its GPU together: the steps of up to eight sessions, a token
each or a token with its guesses (Drafts, below), and a part of one prompt beside them, in one pass that reads every
weight once for all of them. The ops that
read a session's own state take several sessions at once as well. The caches of all sessions are rows of one tensor a
layer, of which each session has a run; sessions that step together have their delta-net and conv states side by side
in another; and so one op a layer runs the delta rule for all of them, and one attention attends for each over a list
of its own rows (ggml's `ggml_flash_attn_ext_rows`). The graph of such a pass names no session: one that joins or
leaves costs a copy of its state on the GPU, and the next pass reruns the graph of the last pass of as many sessions,
whatever ran in between. ggml has that attention for Metal and, of CUDA, from Turing cards on. On a V100 sessions that
share a pass go one by one through those ops, as they do on a ring when the sessions that meet in a pass are others
each time, where the copies would cost more than they save.

A long prompt would hold the other sessions up, since a pass of 1,024 rows takes many times what a token takes. So
while another session of its consumer is mid-answer, the first stage cuts a prompt to passes that take about
`-prompt-hold` (70 ms): the consumer times each, and takes a quarter more or fewer rows for the next. Those passes
carry the other sessions' next tokens, so an answer goes on at one token a pass while the prompt is read. On a GPU too
slow for that a pass has `-prompt-rows` tokens of the prompt (128) all the same: a few at a time would take the prompt
several times as long and win the others little.

**Drafts.** Qwen3.8-Flash-Next and Qwen4-35B-A3B come with an MTP head: one more block after the model's layers,
which reads the last block's output at a position and the token that follows, and guesses the token after that one.
Their repos publish it as a file of its own, `mtp-*.gguf` (1 to 8 GB), which goes beside the model's files. The
consumer with the output layer loads it when it is there (`-draft 3`, the default then), and then sends each token it samples to the
first stage together with the head's guesses of the next three, as one frame. The stages run those four rows as one
pass, a window. When it comes round, the head samples for every row in turn, as long as the row after it ran the
token it just sampled, reports those tokens, and starts its next frame behind the last row that was right. So one
trip round the ring gives up to four tokens, for a pass of four rows. A token is drawn as ever, from the seed and its
step alone, so the answer is the one that a token a trip gives, as far as a pass of four rows computes what passes of
one do. On Metal it did, to the text, in the short chats tried and in 15 of 18 answers of up to 768 tokens, the three
longest parting (the 0.8B's rows of a window are 0.001 nats from its single tokens there; Qwen4-35B-A3B's logits
move by tenths within a few hundred tokens). On CUDA a row's logits depend more on how many rows its pass has, with
or without a window, as they do when several sessions share a pass, and Flash-Next's greedy answer is another text in
over half of the requests (Measured, Drafts).

A stage keeps a window's rows pending: the next frame says by where it starts how many of them count, and the stage
goes on from there, with nothing copied and nothing run again. The delta net's state stays the one before the window,
and the next pass first replays the rows that count from their inputs, which the stage kept (ggml's
`ggml_gated_delta_net_ext`, as llama.cpp's `rs_replay` does it). A conv history holds the window's columns behind its
own, and the next pass reads from behind those that count. The raw keys of the sparse attention's indexer lie each at
its position's place, for the last positions, and a dropped row's keys and values in the caches are written over. So
every stage of a session's path has to keep rows pending, which a consumer does by default, eight of them: `-draft 3`,
the default where the model's MTP head is beside the model, asks for four, and `-lookup 7` (below) for eight. Each
says in its `Info` how many rows it keeps pending, and a path with a stage that keeps none (`-draft 0 -lookup 0`), or
a bridge or a consumer built before this, sends one token a trip as before. A consumer that keeps no rows builds the
graphs it always did.

The head's block has caches of its own, which every pass of the head's consumer fills for its rows, a prompt's too:
one more block's work there, and the experts of every row of a pass in its last layer, where a prompt pass ran one
row's. It reads the tokens of the rows it runs, so the bridge sends a head that is not the first stage the prompt as
well. The file's size comes on top of the weights in GPU memory (1.1 GB for Qwen4-35B-A3B's head in Q4_0, 2.2 GB for
Flash-Next's), and one more attention layer's cache in every session.

With several sessions on a consumer their windows share a pass as single tokens do, a part of a prompt beside them,
and the head's block guesses for all of them at once, a pass of it a guess. Through the ops that read a session's
state the windows go together, by as many rows as the longest of them has: a session with fewer rows, or with a single
token, runs its last token again for the rest, and those rows are dropped when the pass is over, as wrong guesses are.
So a guess costs every session of the pass a row, and wins a token only where it is right: while other sessions are
answered beside its own, a head sends `-draft-beside` guesses at most: by default as many as alone on a CUDA device,
and one elsewhere. On an M1 Pro, where a row costs as much in a pass of 32 as in a pass of 4, three guesses beside
others cost four and eight clients a tenth of their speed, while one guess gains four clients a tenth and costs eight
nothing; eight are faster still with no head at all. On an RTX PRO 6000, where a pass of 32 rows costs twice one of 8,
every guess pays: one gives four and eight clients of Flash-Next 38% and 24% more, three 56% and 42% (Measured, Drafts
beside other sessions). Only with `-gpu-weights`, where a pass of several sessions holds single rows, a head still
guesses only while its consumer runs no other session.

With `-lookup 7`, the default, a head also guesses from the session's own text. Where the session's last tokens stood
before, in the prompt or in the answer so far, it sends the tokens that followed them there as its guesses, up to
seven: an answer that copies its prompt, as an edited function does, comes in windows of eight rows for as long as it
copies, and what repeats every few tokens, a table's rule or a list of zeros, is guessed to go on so. Such a guess
takes no pass to make and is checked as any other is, so a wrong one costs its rows and nothing else. After a run of
sixteen tokens that stood before, lookup's guesses go instead of the MTP head's: by then a text is being copied, and
96 to 100% of them were right on the models tried. After a shorter run, which is as often a JSON key or a turn of
phrase, a third of them are right in JSON, where nine in ten of the head's own are, so the head guesses there; only
where no head guesses (a model that has none, or `-draft 0`) a run of six is enough. Every consumer of the path takes
the flag, as with `-draft`: each keeps the larger of the two and one more row pending. The head looks through the
tokens of the turn it answers; in a chat that goes on from a kept session, the turns before are not among them
(docs/LEFT-OUT.md). While other sessions are answered beside its own, lookup sends no more guesses than the MTP head
would then, and none without a head: a longer window would cost every session of the pass its rows. It is the default
since 2026-12-20, on every consumer that loads its weights, and `-lookup 0` turns it off. On Metal a consumer that
keeps rows pending computes every pass 2 to 10% slower, which a model without a head pays for this default, and with
several clients for nothing (Measured, Drafts by lookup and the block after it).

With `-draft-ahead 1` on every consumer of a path, a head that looks up more guesses than a window holds sends them
too. After a run of sixteen tokens it asks lookup for two windows' worth, and sends the second window right behind
the first, marked as one that runs ahead: on the guess that every row of the first is right. The stages before the
head run it at once, each from a copy of the session's state that it keeps for the purpose, since the pass of the
second window takes the rows of the first for good. The head, which gets the windows in their order, has the second
one's rows when the first was right to its end and the pick after it is the second's first token: sixteen tokens for
one trip round the ring. When not, it takes rows back as ever; a stage that has to go back into the first window puts
its copy back first, and the second window is dropped where it is met. A head that sends such windows counts its
turns, one for each time it takes rows back, and every frame says its turn: position alone no longer tells a frame
that takes rows back from a late copy of an older one. Only lookup's guesses go ahead: the MTP head's fit one window,
and a second window is worth its rows only where nearly every guess is right. It is off by default.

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
needs ggml 1.1.0 or newer where pkg-config finds it (it uses ggml's delta rule that replays rows):
`brew install pkg-config ggml` on macOS; on Linux, pkg-config and ggml v1.2.0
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
clocks: only its sum round the ring is exact. A pass of a prompt that the first stage started by itself, with several
under way, was brought by no frame: its `link_ns` is 0, its `direct` false, and its `ns` runs from when it started. A session's first step has `pos` 0, `tokens_in` the tokens its prompt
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
| `consumer` | `-batch`, `-max-sessions` | 8, 8 | sessions whose steps share a GPU pass, a token or a token and its guesses each, beside a part of one prompt; sessions at once |
| `consumer` | `-batch-wait` | 500µs | on a consumer that hosts every layer: how long a GPU pass waits for the steps of the other sessions that are mid-answer, so that they share it, eight times as long when it carries a part of a prompt; `0`: it takes the steps that are queued |
| `consumer` | `-prompt-hold`, `-prompt-rows` | 70ms, 128 | how long a GPU pass that carries a part of a prompt may take while another session of the consumer is mid-answer, whose next token waits for it; and the fewest prompt tokens in such a pass, however long they take. Shorter passes hold the others up for less and take the prompt longer: on a ring by a round trip each where passes go one at a time (`bridge -ahead 1`), by less where several are under way; `-prompt-hold 0`: passes as long as the bridge's `-pass` |
| `consumer` | `-keep-sessions` | 8 | finished sessions whose state it keeps for the next turn of their chat; they hold GPU memory until a live session needs it |
| `consumer` | `-max-pos`, `-max-kv-bytes` | 65536, 4GiB | positions a session may reach; GPU memory all sessions may hold, their marks too. Their caches share a tensor a layer. When one no longer fits, that tensor is made anew a quarter larger than what they all take, as far as the limit allows, and the GPU holds the old one beside it while the caches are copied; its memory goes back when the last session ends. Not counted: a second place for the recurrent state of each session that steps together with others (118 MB a session on Flash-Next) |
| `consumer` | `-gpu-weights` | everything on the GPU | most GPU memory for the weights; routed experts that do not fit are loaded when picked |
| `consumer` | `-slot-profile` | the same number per layer | a `layers.csv` of expert loads by layer and slot count |
| `consumer` | `-expert-bias` | 0 | added to the router's score of the experts on the GPU; `100` loads none. The start value: `POST /v1/moe/steer` changes it |
| `consumer` | `-expert-stats` | false | count the routers' picks for `GET /v1/moe` with every expert on the GPU too; each layer's picks are then read back from it, at about the cost of `-gpu-weights`' own stops |
| `consumer` | `-draft` | 3 where the model's `mtp-*.gguf` is beside it (or `-mtp` names one), else 0 | tokens the head guesses after each one it samples, 0 to 7, with the model's MTP head; `0` turns these guesses off. Every consumer of a session's path needs it: it has them keep a pass of up to that many rows and one more pending |
| `consumer` | `-draft-beside` | as many as `-draft` on a CUDA device, else 1 | `-draft`: the most guesses while other sessions are answered beside the head's own, whose steps share its GPU passes and run as many rows as its window has; `0` for none then. On an RTX PRO 6000 every guess beside others gained, on an M1 Pro only the first (Measured) |
| `consumer` | `-lookup` | 7 (0 with `-seed-only`) | tokens the head guesses after each one it samples, 0 to 7, from the session's own tokens: those that followed where its last ones stood before, after a run of 16 of them instead of the MTP head's guesses, after a run of 6 where no head guesses. It needs no MTP head. Every consumer of a session's path needs it, as with `-draft`: each keeps the larger of the two and one more row pending. Beside other sessions: no more guesses than the MTP head's then. `0` turns these guesses off, and with `-draft 0` too a consumer keeps no rows pending, which on Metal saves a model without a head 2 to 10% of every pass (Measured) |
| `consumer` | `-draft-ahead` | 0 | `-lookup`: 1 has the head send a second window of looked-up guesses right behind the first after a run of 16 tokens, before the first has come round, and the consumers before it run it from a copy of the session's state that they keep to go back to. Every consumer of a session's path needs it; those before the one with the output layer each hold room for one more copy of a session's recurrent state, as large as a mark, for every session of such a path, within `-max-kv-bytes` |
| `consumer` | `-mtp` | the one `mtp-*.gguf` beside the model | `-draft`, on the consumer with the output layer: the MTP head's file |
| `consumer` | `-serve-files`, `-seed-only` | true, false | let pull clients fetch this chunk; do only that |
| `bridge` | `-listen` | `:7100` | TCP for everything that dials in, UDP for STUN |
| `bridge` | `-ws` | none | a second address, for pages in a browser: WebSocket over plain HTTP, as an `app` or a `consumer` |
| `bridge` | `-peer` | none | a bridge to peer with (repeatable) |
| `bridge` | `-pass` | 1024 | prompt tokens per pass, 4096 at most, and no more than fit an 8 MiB frame of every stage that hands hidden states on, as it sends them: 1379 of Flash-Next's rows in `fp4`, 204 in the other two, and 204 to a consumer built before the count went by encoding. A model on one consumer hands on none. Larger passes run a prompt faster and take more GPU memory (Flash-Next: 1.8 GB more at 4000 than at 1024) |
| `bridge` | `-ahead` | 0: as many as a path has consumers | passes of one prompt under way at once on a path of several consumers, 8 at most: the first runs the next pass as soon as it has handed one on, unless another session of its consumer is mid-answer. `1`: one at a time, each after the one before has been round |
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
(`internal/ggml/testdata`), on Metal and, with references of their own, on CUDA. `uv run --with 'tokenizers<1' python3
internal/ggml/testdata/refs.py OUT_DIR` remakes the references (`--old`, `--cuda` and `--only` choose what; version 1
of that package has no `decode`); CUDA's are an RTX PRO 6000 Blackwell's, and another kind of GPU needs them remade on
it. They are also their llama.cpp's and ggml's (Metal's: Homebrew's 1.1.1 on 1.2.0): after an upgrade of either,
remake them, or the long prompts no longer match. The tests and the references run with ggml's fusion of ops off, on
both backends. Model tests skip when their file is missing. One set of cases (`--only tiny-wide`) loads the tiny
qwen4exp model with a wider budget of positions, so that a token chooses among many blocks with close scores: there a
pick turns on how the indexer's keys are rounded, which the other cases never show. Its CUDA references are not kept
here but made on the box that runs the test: ggml-cuda leaves the tiny models' attention to the CPU, so their logits
are their host's (0.0003 to 0.0005 between two hosts of one card), and that is enough to move a pick in these cases.

The MTP head's tests replay what llama.cpp's `llama-speculative-simple` logs when the head is its draft
(`--spec-type draft-mtp`; `refs.py --only tiny-mtp,tiny-merged-mtp,qwen4-mtp` remakes those references): of every
round the likeliest tokens of each guess with their probabilities, how many guesses the model kept, and the token it
picked, all of which the engine must give too. `testdata/tiny_qwen4exp.py --mtp` writes the tiny models' heads, in
both layouts the two models' repos use. A CUDA device has references of its own here too (`--cuda`), and among them
Flash-Next's own head on four prompts (`--only flash-mtp`, and `SPLITMESH_TEST_FLASH=1` for the test, on a card that
holds the model), made on an RTX PRO 6000 Blackwell. llama.cpp drops one newline from the end of a prompt it reads
from a file, so `refs.py` writes one more after a prompt that ends in one: without it a chat prompt, which ends in
two, ran with one in llama.cpp and with two in the engine, in as many tokens.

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
two paragraphs a pass carried 128 prompt tokens, the default then. Only the last two blocks ran with `-lookup`, which
is the default since 2026-12-20: a set-up that does not name it ran without it, as `-lookup 0` does now, and its
`-draft 0` kept no rows pending.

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

**Drafts.** Qwen4-35B-A3B (ggml-org's Q2_K, with its MTP head in Q4_0) on the M1 Pro on 2026-12-15, with ggml 1.2.0:
six greedy chats with the thinking off, one at a time, the last of them a second turn of the first, as one consumer of
all 40 layers and as two of 20, each without drafts and with `-draft 3`. Seconds for the whole
request and tokens a second; of the consumer's own counts, those of the one consumer:

| | tokens | one consumer | with `-draft 3` | two consumers | with `-draft 3` | guesses right | tokens a window |
|---|---|---|---|---|---|---|---|
| A Python function | 96 | 4.26 s, 22.5 | 2.91 s, 33.0 | 4.57 s, 21.0 | 2.79 s, 34.5 | 68 of 78 | 3.52 |
| Why the sky is blue, in three sentences | 96, 83 in two | 4.20 s, 22.9 | 4.03 s, 23.9 | 3.98 s, 20.8 | 3.83 s, 21.7 | 54 of 120 | 2.35 |
| A JSON object | 37 | 1.83 s, 20.2 | 1.40 s, 26.4 | 2.03 s, 18.2 | 1.50 s, 24.7 | 25 of 33 | 3.27 |
| A sentence put in the past tense | 16 | 0.99 s, 16.1 | 0.78 s, 20.6 | 1.06 s, 15.1 | 0.81 s, 19.8 | 11 of 12 | 3.75 |
| The first ten primes | 35 | 1.66 s, 21.1 | 1.12 s, 31.3 | 1.77 s, 19.8 | 1.17 s, 29.9 | 25 of 27 | 3.78 |
| The second turn: the function, iterative | 96 | 3.83 s, 25.1 | 2.19 s, 43.8 | 3.99 s, 24.1 | 2.46 s, 39.1 | 71 of 72 | 3.96 |

The one consumer gives the same text with drafts as without in all six. The two give it in four: under the default
`-hidden fp4` the other two part near their end (the sky's last word is "violet" for "purple"), and with `-hidden raw`
all six are the same again, and the one consumer's. A row of a pass of four differs from a pass of one in its last
digits, and FP4's levels make more of that than the layers themselves do. Every second turn continued from the end of
its kept session, 136 of its 154 prompt tokens cached, drafted or not. With three clients at once on the one drafting
consumer, whose head guesses only while one session is alive, all six answers were the undrafted text too, and a
window's three guesses took 9.5 ms. A window of four rows costs this GPU what a
little over two single tokens do, so prose, where under half the guesses are right, gains 4%, and code, where nine in
ten are, takes 23 ms a token where it took 40. The head's file takes 1.08 GB beside the model's 16.33 GB of weights.
One morning, one run of each setting.

**Drafts on CUDA.** Qwen3.8-Flash-Next (bartowski's Q4_K_M, its MTP head in Q4_0) on a rented RTX PRO 6000 Blackwell
on 2026-12-15, with ggml 1.2.0 built there and the bake-off's requests and settings (greedy, thinking off,
`-hidden raw`, one client, 8 rounds of 19 requests): the build before this one (`34f7c0f`), this one without the
flag, and with one, three and seven guesses; then the model's two halves as two consumers on that one card, without
guesses and with three. Tokens a second after an answer's first token, the median of a kind's answers:

| | before | no flag | `-draft 1` | `-draft 3` | `-draft 7` | two consumers | with `-draft 3` |
|---|---|---|---|---|---|---|---|
| All answers | 139.6 | 139.5 | 194.8 | 213.4 | 195.6 | 131.1 | 200.7 |
| A story | 139.7 | 139.6 | 182.4 | 175.7 | 144.0 | 131.3 | 165.8 |
| A chat's four turns | 139.6 | 139.5 | 191.1 | 200.0 | 178.1 | 131.2 | 188.8 |
| A summary of the news | 139.4 | 139.3 | 193.7 | 199.4 | 181.7 | 129.8 | 191.0 |
| A translation | 139.5 | 139.5 | 196.8 | 222.4 | 190.3 | 131.4 | 206.5 |
| A word problem | 139.7 | 139.6 | 209.7 | 273.3 | 308.0 | 131.3 | 258.8 |
| SQL | 139.1 | 138.8 | 204.0 | 266.9 | 319.8 | 130.4 | 251.7 |
| A Python function | 139.7 | 139.7 | 210.6 | 286.4 | 403.6 | 131.2 | 269.8 |
| JSON | 139.6 | 139.4 | 210.3 | 291.3 | 415.7 | 131.0 | 274.8 |
| After a prompt of 16k tokens | 128.1 | 128.0 | 174.4 | 183.5 | 168.6 | 120.3 | 173.0 |
| Over whole requests, all kinds | 115.6 | 115.4 | 148.5 | 157.5 | 147.5 | 93.2 | 121.1 |
| Guesses right | | | 12,144 of 15,010 | 19,631 of 33,325 | 19,109 of 56,374 | | 17,437 of 29,527 |
| By their place, % | | | 81 | 78, 57, 40 | 75, 53, 36, 25, 18, 14, 11 | | 78, 57, 41 |
| Tokens a window | | | 1.81 | 2.76 | 3.35 | | 2.77 |
| A token's pass, or a window's and its guesses, ms | 7.11 | 7.12 | 8.81 and 0.51 | 11.83 and 1.34 | 14.30 and 3.07 | | |
| The first token: a prompt under 500 tokens, of 16k | 50 ms, 3.08 s | 50 ms, 3.11 s | 52 ms, 3.23 s | 52 ms, 3.22 s | 52 ms, 3.25 s | 62 ms, 6.81 s | 63 ms, 7.05 s |
| 4 and 8 clients, together | 250, 329 | 250, 329 | | 240, 312 | | | |
| GPU memory in use, MiB | 81,408 | 81,408 | 83,516 | 83,526 | 83,548 | 82,101 | 84,217 |

Without the flag this build is the one before it: the same text in all 152 answers, at the same speed. With three
guesses a window of four rows takes 11.8 ms where a token took 7.1, the guesses 1.3 ms more, and 2.76 tokens land: half
as fast again overall, a quarter on a story, twice on code and JSON. Seven guesses take code and JSON to 400 tokens a
second and a story back to 144: a seventh guess is right one time in nine, and a window of eight rows with its guesses
costs what two and a half tokens did. One guess is a story's best (182). The flag is one number for every answer, and
no head stops at a guess it is unsure of (docs/LEFT-OUT.md). A prompt costs 4 to 6% more with the head, whose block
runs over its rows. With 4 and 8 clients the head makes no guesses, and its block's work leaves them 240 and 312
tokens a second where they had 250 and 329. A chat's later turns go on from their kept sessions as before, 328 prompt
tokens cached at the median and the first token after 36 ms for 34. Two consumers on the one card lose 6% to the
second hop, drafted or not, and a long prompt takes them twice as long, two processes sharing a GPU; a ring of
machines was not run.

A drafted answer is not the undrafted text there, as it was on Metal in the chats above. Of the 128 requests that stand alone (a chat's
later turns carry the answers before them), 55, 59 and 57 give the undrafted text with one, three and seven guesses,
and the others part from it after 43 to 49 tokens at the median: every code edit and HotpotQA answer is the same,
every SQL query and JSON object but one, and no story. The three set-ups that were sent round 1 once more (before, no
flag, three guesses) gave their own text again in 19 of 19. The windows are not what moves it. On eleven prompts of
24 to 2,400 tokens, in the tests' setting (ggml's fusion of ops off), 128 tokens were decoded one at a time and then
run again as plain passes of two, four and eight rows: the best logit of a row is 0.18 to 0.22 from the same row alone
on average, 8.6 at most, and 41 to 49 of the 1,408 rows pick another token, where the one-at-a-time run repeats to
the digit. Windows of four give exactly the plain passes' numbers, with every row kept and with the head's guesses and
the rollbacks they bring. So a row's logits depend on how many rows its pass has, as the larger passes above showed
for a prompt's last rows, and this model makes tenths of last digits. Why was not measured: CUDA's matmuls round
their activations to 8 bits and every layer picks 10 experts of 512, and either falls otherwise on a last digit; on
that card the 0.8B's windows are 0.006 nats from its single tokens at most. The cut moves it too: the two consumers
give the one consumer's text in 100 of the 128 without guesses and in 104 with three, where on Metal they gave it in
all. What can be checked came out alike over the 8 rounds, in the table's order from before to `-draft 7`: MMLU's
letter 5, 5, 5, 5 and 5 of 8; GSM8K's number 3, 3, 3, 4 and 2; HotpotQA's answer 6 each; JSON that parses 8 each;
HumanEval's tests 7 each.

The engine against llama.cpp 1.1.1 on that card, built there on the same ggml and run with the head as its draft:
Flash-Next's own head gives llama.cpp's rounds on four prompts, every guess's likeliest tokens to 0.002 in
probability, the guesses kept and the token picked after them (`TestMTP`): 3 of 3 guesses kept on 279 tokens of
prose that end soon, 49 of 54 on a chat of 30, 16 of 24 on 2,400 tokens, past where attention turns sparse, 17 of 45
on 2,040, which turn sparse while it drafts. llama.cpp's rounds are those passes of four rows, and its single tokens
were the engine's to 5e-6 on 2026-12-11: its own drafted rows are as far from its undrafted ones. The tiny models'
heads match in both layouts, and the
engine's other tests give what they gave before: 107 pass where the build before passes 89, and the same 4 fail in
both (`TestHostRouting` on the tiny models, on CUDA). One host, one morning, one run of each set-up; 1.5 hours of the
card.

**Several clients, a long prompt beside them, a shared system prompt** (2026-12-17, a rented RTX PRO 6000 Blackwell
with ggml 1.2.0 built there: Flash-Next Q4_K_M as one consumer of all 48 layers, the bake-off's requests and settings,
greedy, thinking off, `-hidden raw` and, but for one row, `-draft 0`. "Before" is commit `b09da20`, run the same
evening on the same card. The clients are closed loops of 3 minutes on short prompts. Beside the long prompt seven
clients are mid-answer when one more sends 16,184 tokens, six times. Medians):

| | before | now |
|---|---|---|
| Tokens a second with 4 and with 8 clients | 239 and 317 | 274 and 389 |
| The same at the defaults, with the MTP head beside the model | 229 and 299 | 261 and 377 |
| A pass of 4 and of 8 sessions, a token each | 14.8 and 21.6 ms | 13.0 and 17.4 ms |
| Between two tokens of the seven while the 16k prompt is read: the median, and 99 of 100 | 226 and 325 ms | 64 and 69 ms |
| That prompt's first token | 3.7 s | 8.8 s |
| The first token of a chat with the 2,048-token system prompt of another | 401 ms | 34 ms |
| One client: decode, tokens a second, on short prompts, after 4k and after 16k | 136, 127, 125 | 138, 128, 126 |
| One client: the first token of a prompt under 500 tokens, and of 16k | 53 ms, 3.34 s | 54 ms, 3.20 s |
| Most GPU memory in use with one client, and with eight, MiB | 85,031 to 85,639, and 85,569 | 85,331 to 86,627, and 87,835 |

Eight sessions' steps take a fifth less time. A profile of such passes, eight sessions that read a text each, shows
what is gone and what is left: 3,016 kernels a pass where there were 5,037, and the delta rule, the convs, the
attention and the small ops around them 1.4 ms where they took 4.2. The largest part reads the picked experts, 7.8 ms
in either build, and 5.4 for eight tokens of one text: eight texts send their tokens to more experts. The graph of a
shared pass is built when a pass first has as many sessions, and when the longest of them outgrows it: 78 times in
24,574 such passes, where the build before built one whenever a session joined, left or ended a block of 256
positions, 2,013 times in 22,282.

What `-prompt-hold` trades, by the same run beside the long prompt:

| | before | `-prompt-hold 0` | `120ms` | `70ms`, the default | `27ms -prompt-rows 16` |
|---|---|---|---|---|---|
| Between two tokens of the seven, the median | 226 ms | 209 ms | 104 ms | 64 ms | 29 ms |
| 99 of 100 come within | 325 ms | 234 ms | 113 ms | 69 ms | 35 ms |
| Tokens a second of the seven meanwhile | 33 | 41 | 75 | 116 | 212 |
| The long prompt's first token | 3.7 s | 3.5 s | 5.7 s | 8.8 s | 45 s |

A prompt pays for short passes: this model sends every row to 10 of 512 experts a layer, and few rows to many experts
are read slowly. A pass of 128 prompt rows takes 48 ms, one of 256 takes 71, one of 512 95 and one of 1,024 186; with
seven other sessions' steps in it, 128 rows take 59.

One client's answers are the build before's word for word in all 76 requests, and the chats that started from
another's system prompt gave the text of a whole read, 4 of 4. With several clients a token's probabilities depend on
who shares the pass, as they did before: CUDA's matmuls round by a pass's rows, and this model makes tenths of last
digits. Seven sessions' steps in one pass leave the next token's distribution 0.034 nats from each session's own pass
on average, and another token is the likeliest in 30 of 336. Beside a part of a prompt it is 0.034 and 30 as well.
Running the stateful ops for all sessions at once adds less. It gives the same bits as running them one by one where
ggml-cuda cuts the attention's sums alike, in all 623 rows of sessions of up to 256 positions. This card runs 188
blocks of attention at a time, so it cuts them otherwise once the sessions times the cache rows of the longest pass
about 3,000: in 30 tries of 2 to 8 sessions and 256 to 2,048 rows the bits were the same in the 11 below that and in
none above. There the distribution moves by 0.007 nats on average, and 6 of 256 rows pick another token. Of eight
prompts two gave the same 24 tokens together as alone, in either build's way. The whole tree's tests on that card: 546
tests and subtests pass where the build before passes 482, and the same 4 fail in both (`TestHostRouting` on the tiny
models). One host, one evening, each set-up once but for one client's rounds and the 8 clients, which a second run of
each build gave again to 1%; 2 hours of the card.

On the M1 Pro the same day, the build before and this one at their defaults, raw frames and no drafts: the 0.8B as one
consumer and as two, and Qwen4-35B-A3B (Q2_K) as one, with seven other clients beside the long prompt and four on
Qwen4:

| | 0.8B, before | now | as two consumers, before | now | Qwen4, before | now |
|---|---|---|---|---|---|---|
| Tokens a second with 8 clients | 264 | 303 and 306 | 171 | 176 | 47 | 48 |
| A pass of eight sessions | 25.4 ms | 21.0 and 21.7 ms | | | 122 ms | 116 ms |
| Between two tokens of the others while a 16k prompt is read: the median, and 99 of 100 | 0.67, 0.90 s | 0.12, 0.17 s | 0.71, 0.99 s | 0.12, 0.22 s | 6.1, 6.7 s | 1.0, 1.3 s |
| That prompt's first token | 11.0 s | 16.0 s | 12.6 s | 14.5 s | 98 s | 135 s |
| The first token of a chat with another's system prompt | 999 ms | 36 ms | 1,038 ms | 38 ms | 6.5 s | 0.40 s |

This GPU cannot run 128 rows of a prompt beside the others' tokens within 70 ms, so they wait as long as
`-prompt-rows` takes. With a floor of 64 rows Qwen4's others waited 0.63 s and the prompt took 174 s, with 16 rows
0.30 and 379.

**Drafts beside other sessions** (2026-12-19, Qwen4-35B-A3B in Q2_K with its MTP head in Q4_0 on the M1 Pro, ggml
1.2.0: one consumer of all 40 layers, raw frames, `server -keep 0`. One, 4 and 8 clients for 75 s each, who send eight
short prompts in turn, greedy, 96 tokens at most: a function, an SQL query, a JSON object, ten primes, a sentence put
in the past tense, three sentences on the sky, a translation, a short story. Before the runs one client sends them all
once, which is not measured. "Before" is the build of 2026-12-17, whose head guesses only while its consumer runs one
session. Tokens a second over a run):

| | 1 client | 4 clients | 8 clients |
|---|---|---|---|
| Before, `-draft 0` | 23.6 | 46.0 | 55.7 |
| Before, the defaults (`-draft 3`) | 29.9 | 44.4 | 51.9 |
| Now, `-draft 0` | 24.0 | 46.7 | 56.3 |
| Now, the defaults (`-draft 3`, `-draft-beside 1`) | 29.7 | 49.3 | 52.0 |
| Now, `-draft-beside 2` | 29.9 | 42.4 | 47.0 |
| Now, `-draft-beside 3` | 29.6 | 39.5 | 48.0 |
| A pass of the clients' steps with 0, 1, 2 and 3 guesses, ms | 36, 48, 58, 64 | 65, 106, 154, 187 | 102, 199, 304, 344 |
| Answers that are one client's text, with 0, 1, 2 and 3 guesses beside others | all | 58 of 60, 62 of 62, 46 of 55, 46 of 53 | 70 of 74, 58 of 67, 43 of 60, 37 of 61 |

The windows do share their passes: with 8 clients and three guesses a pass holds 32 rows, of 8 sessions. On this GPU a
row costs about 10 ms whatever the pass holds, so that pass takes 344 ms where a token of each takes 102, and gives
each session 2.72 tokens (2,340 of 4,024 guesses right; 1.82 tokens with one guess, 2.33 with two). That is a loss:
48.0 tokens a second where the build before gives 51.9, and 56 without the head. One guess beside others, the default,
is what pays here: 4 clients get 49.3 where they had 44.4, and 46 without the head, and 8 get what they had, 52.0 for
51.9. Without the head 8 clients are 7 to 8% faster still: a pass of 16 rows takes 199 ms and gives each session 1.82
tokens, where one of 8 rows takes 102. What an answer is decides as much. With 8 clients and three guesses the
function, the query and the primes come at 8.1, 7.6 and 7.8 tokens a second a client, from 7.2, 7.0 and 6.6 before,
and the story and the translation at 4.3 and 4.5, from 6.7 and 5.9: every session runs as many rows as the longest
window, and only those whose guesses are right get tokens for them. One client alone runs the passes it ran before, at
the same speed, and the head's block alone costs several clients 3 to 7% (the build before with `-draft 3` against
`-draft 0`).

One client's answers are the undrafted text in every set-up, 30 to 38 of them each. With several clients a pass of
more than eight rows multiplies the experts with another kernel than a single row's, and more answers part from one
client's text, at the near-ties where a few part without any guesses: the story's lighthouse is "the Vindoy Fyr" for
"the Vindoyar light", the query starts a line earlier. The engine's tests hold that apart from a fault
(`TestTogetherWindows`, on the tiny models, the 0.8B and Qwen4-35B-A3B): passes of the same rows give the same bits
with the sessions together through the stateful ops as one by one on the 0.8B and on Qwen4, a kept row's logits are
bit for bit what they are when other tokens were dropped or when its session brought every row of the group itself,
and they are 0.0004 nats (the 0.8B) and 0.03 (Qwen4) from the same steps in passes of their own. One session alone
gives the bits of the build before on the 0.8B, the tiny models and Qwen4, with windows and with the head's guesses,
and so do single tokens of several sessions (hashes of the logits of fixed scripts, in both builds).

With prompts of up to 1,500 tokens between the answers (4 clients for 90 s on the pool of the runs above, the
defaults) the build before gives 38.5 tokens a second and this one 40.7: a part of a prompt of 128 rows takes 632 ms
beside the others' windows of two rows and 613 beside their single tokens, and a pass of their four windows 106 ms
where one of their four tokens takes 70. No request failed in any run.

One host, one evening, the set-ups one after another. The defaults ran twice (29.9, 48.9 and 52.1 the second time,
with 59 of 62 and 60 of 69 answers one client's text), and so did the build before at its defaults: its first run gave
25.2, 40.3 and 49.6, with passes up to 5% slower than the same passes of every other run and longer waits between
them, and the table has its second. What made an earlier round of these runs useless is the n-gram table: before each
pass the engine reads the pass's rows of its 11.5 GB from the model file, here on an external SSD, and a token whose
rows the file cache does not hold costs about 4 ms. In that round one client of the build before spent 11 of its 76 s
there and came to 24.6 tokens a second, hence the prompts sent once before the runs. What a card gives is the next
block: there every guess pays, so on a CUDA device the default is as many guesses beside others as alone.

**Drafts beside other sessions, on a card** (2026-12-19, Qwen3.8-Flash-Next in Q4_K_M with its MTP head in Q4_0 on one
RTX PRO 6000 Blackwell on vast.ai, ggml 1.2.0: one consumer of all 48 layers, raw frames; Phase 3's pools, closed
loops of 4, 8 and 1 clients over the bake-off's prompts, greedy, 180 s each. "Before" is the build of 2026-12-17 on
the same card the same evening. Tokens a second over a pool):

| | 1 client | 4 clients | 8 clients |
|---|---|---|---|
| Before, `-draft 0` | 136.9 | 282.6 | 405.9 |
| Before, the defaults (`-draft 3`) | 218.8 | 273.4 | 391.1 |
| Now, `-draft 0` | 137.0 | 282.8 | 405.5 |
| Now, `-draft-beside 1`, the default when this ran | 221.7 | 377.8 | 486.2 |
| Now, `-draft-beside 2` | | 399.5 | 543.2 |
| Now, `-draft-beside 3`, the default on a CUDA device since | | 427.0 | 555.6 |
| A pass of the clients' steps with 0, 1, 2 and 3 guesses, ms | 7.0, and 11.5 with three | 12.6, 16.2, 20.5, 22.3 | 17.0, 24.5, 28.9, 33.4 |
| Tokens a window with 1, 2 and 3 guesses | 3.07 with three | 1.88, 2.57, 3.10 | 1.87, 2.56, 3.06 |
| First token, median ms: before, and now with 1, 2 and 3 guesses beside others | | 67, 72, 79, 82 | 74, 85, 93, 99 |
| Answers that are the text of the build before with `-draft 0`: now with `-draft 0`, and with 1, 2 and 3 guesses beside others | 145 of 145 | 193 of 308, 162 of 309, 157 of 309, 157 of 309 | 248 of 438, 180 of 343, 164 of 321, 143 of 290 |

Here a row is cheap beside what a pass costs whatever it holds: the tokens of 8 sessions take 17.0 ms, with a guess
each 24.5 and with three 33.4, and a session gets 1.87 and 3.06 tokens for them (87% of the single guesses are right,
69% of the three). So every guess pays. One guess beside others, the default when this ran, gives 4 clients 38% more
than the build before and 8 clients 24% more; three give 56% and 42% more, 427 and 556 tokens a second, where the Mac
above loses a tenth with them, and are the default on a CUDA device since. No kind of answer loses to the build
before: with 8 clients and three guesses a client's function completions come at 87 tokens a second from 49 and its
translations at 60 from 48, and for prose two guesses do as well as three (translations at 61). One client alone, and
both builds without guesses, are where they were. The head's block alone costs several clients 3 to 4% here. A first
token takes 11 ms longer at the median with one guess beside 7 others and 25 ms longer with three, and the longest
wait inside an answer is the prompt hold's in every set-up, 59 to 71 ms at the median. No request failed, of 147 to
615 a pool.

With several clients on CUDA two runs of one build give the same text for about three answers in five, since which
sessions share a pass turns on their timing and a row's logits on its pass (Phase 3's build against its own repeat on
its card: 188 of 301 with 4 clients, 237 of 414 with 8). Both builds without guesses agree that often here, and one
client's answers are the same in all 145. With guesses beside others about half are the undrafted text, as with one
client and three guesses (71 of 147 in the build before).

The engine's tests ran on that card for both trees. On the small models the build before passes 546 tests and subtests
and fails 4 (`TestHostRouting` on the tiny models, as it did); this build failed those and, as it was sent,
`TestTogetherWindows` on the tiny models, where a kept row moved by 0.003 in a logit with the tokens that were dropped
beside it and the test asked for the same bits. That is the tiny models on CUDA, whose attention the CPU runs: with a
part of a prompt in the pass a row's last digits turn on what the other rows hold, for single tokens as well and in
the build before (0.0016 with 60 rows of a prompt beside 8 tokens, the same figure in both trees), and never on the
0.8B or on Flash-Next in the passes tried, dense and sparse, with a part of a prompt and without. The test now asks
for the same bits on Metal and holds other devices to the drift such comparisons are held to there, and passes on the
card on the four small models. On Flash-Next itself, which only a box with its 120 GB runs, windows together give the
bits of one by one in the same passes (89 rows), and so do the head's guesses and the model's rows around them
(`TestTogetherDrafts`, which as sent compared passes of 15 and of 11 rows, and one guess of 22 parted at a near-tie).
Against each step in a pass of its own 82 of 89 rows pick the same token and the furthest is 0.86 nats apart, over the
tests' 0.1: `TestTogether` and `TestMixed` are over it there in both builds, as they were (0.24 and 0.37 nats, 63 of
64 and 33 of 36 rows), and one session's windows of four are 0.04 from passes of one (69 of 72 rows).

One host, one evening, one run of each set-up (Phase 3's repeats on its card were within 0.4%): 94 minutes at $1.53 an
hour, $2.54. Not run: a ring, `-gpu-weights` beside it, another kind of card.

**Drafts by lookup, and Phase 4's gates** (2026-12-19, Qwen3.8-Flash-Next in Q4_K_M with its MTP head in Q4_0 on one
RTX PRO 6000 Blackwell on vast.ai, ggml 1.2.0: one consumer of all 48 layers, raw frames, greedy; rounds 1 to 4 of the
bake-off's requests, 76 a set-up and one at a time, then Phase 3's pools of 4 and 8 clients for 180 s. "Before" is the
Phase 3 build of 2026-12-17 on the same card; `-lookup` was off by default that day, and a column that does not name
it ran without it. Tokens a second after an answer's first token, the median of a kind's
answers, four of each and the sixteen turns of the chat; the last column lets lookup go before the head after a run of
6 tokens, where the default is 16):

| | before, `-draft 0` | `-draft 0` | `-draft 3`, the default then | `-draft 0 -lookup 7` | `-draft 3 -lookup 7`, the default now | with a run of 6 |
|---|---|---|---|---|---|---|
| Code edits | 141.9 | 141.8 | 298.6 | 420.5 | 450.3 | 472.0 |
| Completing a function | 141.6 | 141.7 | 292.6 | 288.3 | 382.3 | 393.3 |
| JSON | 138.6 | 141.5 | 289.5 | 154.0 | 291.0 | 272.0 |
| SQL | 138.4 | 140.9 | 270.8 | 141.9 | 270.1 | 270.3 |
| Word problems | 141.8 | 141.8 | 275.4 | 143.6 | 275.5 | 272.0 |
| A translation | 139.6 | 141.6 | 241.5 | 142.4 | 247.5 | 246.7 |
| A summary of 4,080 tokens | 131.2 | 131.3 | 192.4 | 132.0 | 192.7 | 187.7 |
| A chat's turns | 140.7 | 141.7 | 204.9 | 142.5 | 204.8 | 204.5 |
| Stories | 140.4 | 141.8 | 179.2 | 142.6 | 179.0 | 179.1 |
| All answers of 16 tokens or more, 68 of the 76: their tokens over their seconds | 138.7 | 139.9 | 207.3 | 151.5 | 212.4 | 211.2 |
| 4 and 8 clients, tokens a second together | 273.1, 390.8 | 281.8, 403.6 | 427.7, 556.5 | | 424.7, 540.7 | |

Lookup alone, on a model with or without a head, triples a code edit and doubles a function's completion, where the
answer copies the prompt: its windows there land 7.5 and 7.7 tokens, 93% and 96% of its guesses right. Elsewhere it
finds few runs of six tokens that stood before, guesses right a third of the time in JSON and a quarter to a sixth in
a summary, and costs nothing that shows: every other kind runs within 1.5% of what it does without it, mostly a little
above. A window of eight rows takes 14.5 ms where a token takes 7.0 and a window of four 11.55, so seven wrong guesses
cost one token's time.

Beside the head, with the default run of 16, a code edit runs at 450 tokens a second for 299 and a completion at 382
for 293; lookup makes 69% and 40% of their windows, and 98% of its guesses are right. No other kind moves by more than
a run moves it: their medians are within 0.7% of the head's alone but for a translation, 247.5 for 241.5 with lookup
in 3% of its windows, a single request is within 3% either way, and all 76 answers are the text the head alone gives.
With a run of 6 before the head a code edit gains another 5% and a completion 3%, and JSON loses 6% (lookup takes 18%
of its windows there and is right in a third of its guesses, where the head's three are right 93 to 98% of the time),
a summary 3%, a word problem 1%: over all answers 211.2 tokens a second for 212.4. Of the two run lengths, 16 is the
default. Lookup itself was off by default in these runs and is on since 2026-12-20 (the block after this one).

The plan's gates for the phase, on this card: with drafting off the build is the build before (141.7 tokens a second
for 140.5 on prompts under 500 tokens, 129.9 for 128.0 after a 16k prompt, first tokens and the 87,820 MiB of GPU
memory alike, 72 of 72 answers the same text, and 4 of 4 of the 16k ones). A window of four rows takes 11.55 ms (the
gate was 13) and one of eight 14.0 to 14.7. The set-ups that ran the rounds alone peak at 85,244 MiB of GPU memory
with nothing pending, at 85,814 with lookup alone and its eight rows, and at 88,002 to 88,102 with the head, whose
file is 2.19 GB. The head lands 2.76 tokens a window and gives 228.7 tokens a second on prompts under 500 tokens and
187.1 after a 16k prompt (gates: 2, about 200, about 165). With 4 and 8 clients that day's defaults give 427.7 and
556.5 tokens a second where the build before gave 273.1 and 390.8 without guesses and 266.7 and 387.8 at its own
defaults, as the block above found on another card that evening (427.0 and 555.6). With `-lookup 7` beside them, as
the defaults are now, the clients get 424.7 and 540.7: there lookup sends no more guesses than the head, the pools
hold no code edits and about one request in ten is a function's completion, and the passes of 8 clients compute for
88% of the time where they did for 91%, with 8.3 s of 182 s spent before a pass computes for 4.1 s. A pass itself
computes as long: 33.33 ms for 33.26 with 32 rows of 8 sessions, and 22.40 for 22.36 with 16 rows of 4. What takes the
time between the passes was not looked into.

The same tokens is the gate that does not hold as it was written, on either device. On the card a drafted answer is
another text as often as on 2026-12-15: 30 of 72 answers are the undrafted text with the head, 53 of 72 with lookup
alone, 30 of 72 with both, and with a temperature of 0.7 and one seed 11 of 36 with head and lookup. What can be
checked comes out alike: in the greedy set-ups MMLU's letter is right in 2 of 4 in each, GSM8K's number in 1 of 4
without guesses and in 2 of 4 with any, HotpotQA's answer in 3 of 4 and the JSON parses in 4 of 4, and the sampled
pair has 1 of 2, 0 of 2, 1 of 2 and 2 of 2 on both sides. HumanEval's tests were not run. Both trees' engine tests ran
on that card first: 546 pass in the build before and 559 in this one, and `TestHostRouting` fails in both.

On the M1 Pro the same day (Qwen4-35B-A3B in Q2_K, one consumer, raw frames, `server -keep 0`; three answers of each
of six kinds, each set-up after one unmeasured cycle of its requests; tokens a second, the median of a kind's
answers):

| | `-draft 0` | `-draft 3` | `-draft 0 -lookup 7` | `-draft 3 -lookup 7` | with a run of 6 |
|---|---|---|---|---|---|
| Code edits | 26.6 | 41.0 | 32.6 | 45.9 | 44.0 |
| Completing a function | 26.5 | 47.6 | 46.5 | 61.0 | 59.5 |
| JSON | 25.7 | 46.9 | 25.2 | 47.9 | 43.2 |
| SQL | 24.7 | 43.9 | 24.2 | 44.3 | 43.5 |
| A summary of 600 to 1,000 tokens | 26.6 | 34.9 | 25.8 | 35.0 | 34.5 |
| Stories of 768 tokens | 25.8 | 22.4 | 26.1 | 22.5 | 21.7 |
| All 18, the median of the answers | 26.2 | 42.3 | 26.4 | 43.9 | 41.6 |
| All 18, their tokens over their seconds | 25.9 | 29.4 | 28.7 | 30.4 | 30.0 |

There a row costs 8 to 9 ms in any pass (a pass of one, four and eight rows takes 37, 65 and 97 ms), so seven wrong
guesses cost over a token and a half's time: with a run of 6 before the head JSON lost a tenth, which is why the
default is not 6, and a story is slower with the head's three guesses than without any, under a third of them being
right. The stories are most of the tokens, so over all tokens the head gains 14% where the median answer gains 61%,
and lookup alone gains 11%. The 0.8B, which has no head, runs its code edits at 326 tokens a second with `-lookup 7`
for 115. Short chats of 1, 4 and 8 clients come to 30.1, 48.0 and 52.7 tokens a second with lookup beside the head for
29.6, 47.8 and 53.9. The table is of the build as it stood an hour before it went into the tree, without the guesses
that go on repeating and with lookup's guesses beside others held to `-draft-beside`; the tree's build gave the same
texts on these requests and the same counts of guesses but for one window of a story, where a guess that went on
repeating made seven of six, and 26.6 and 42.6 tokens a second at the median answer in the first two columns.

What moves a drafted text was measured there with a build that logs every sampled token's three likeliest and their
logits. The undrafted set-up run twice with a temperature gives the same logits to the last digit, 3,373 tokens of 12
answers, and every greedy set-up gave its own again from the tree's build hours later, drafted or not, 4,778 tokens of
18 answers each. With lookup alone an answer's logits are the undrafted run's to the last digit up to its first
window, 0.0001 to 0.0005 from them in the rows right after it, and up to 2.9 later in some answers, as far as with the
head; 17 of 18 stay the undrafted text, and the one that parts does so 214 tokens after its first window, at a token
whose two likeliest were 0.73 apart in the undrafted run and 0.95 the other way in this one. With the head the logits
differ from an answer's first token on, the prompt's passes running its block too: by 0.0002 to 0.1 at the median of
an answer and by up to 2.9, and 15 of 18 answers are the undrafted text. The three that part are the stories of 768
tokens, at tokens 119, 264 and 294, with lookup beside the head as without. With a temperature of 0.7 and one seed a
repeat of the undrafted run gives its text in 12 of 12, the head in 9 and head and lookup in 8. So "on Metal it was
the undrafted text" holds for the short chats of 2026-12-15 and not for long or sampled answers: a pass of several
rows rounds otherwise than passes of one, and in this model those last digits become tenths of a logit, and more,
within a few hundred tokens. Which of its layers does that was not measured.

Two rings ran that night through a throwaway bridge on a rented box in France, with this Mac's server behind it (fp4
frames, as rings run; round 1 of the bake-off's requests, 19 of them one at a time, then four clients for 180 s; every
consumer of a ring with the same flags; ms a token after an answer's first, on the client's clock):

| | no guesses | `-draft 3` | `-draft 3 -lookup 7` |
|---|---|---|---|
| Two consumers of 24 layers, in Utah and Texas: ms a token | 58.1 | 24.2 | 23.8 |
| Their tokens a round trip, over the round | 1 | 2.77 | 2.85 |
| The round's one code edit and one function completion, ms a token | 57.8, 57.2 | 17.7, 18.2 | 10.7, 14.2 |
| Four clients on them, tokens a second | 56.4 | 116.9 | 120.5 |
| Four consumers of 12 layers, in Germany, Finland, Belgium and Czechia: ms a token | 120.9 | 51.4 | 47.9 |
| Their tokens a round trip, over the round | 1 | 2.78 | 2.88 |
| The round's one code edit and one function completion, ms a token | 121.8, 120.9 | 35.2, 39.3 | 23.6, 28.5 |
| Four clients on them, tokens a second | 25.7 | 68.2 | 68.5 |

A token on a ring is a trip round it, and the links are most of a trip: 83% of the 120 ms the ring of four takes,
whose four stages compute for 20 ms of them. A window of four rows makes the trip 137 ms, the stages taking 6.6 to 9.6
ms each where they took 3.8 to 6.5, and lands 2.78 tokens: a token takes 51.4 ms where it took 120.9, and 24.2 for
58.1 on the ring of two. So the plan's two gates for a ring hold on both, two tokens a round trip and half the
undrafted time. Lookup adds what a round holds of copied text: its code edit comes at 23.6 ms a token on the ring of
four and at 10.7 on the ring of two, 6.06 tokens a trip. Four clients get 68.2 tokens a second for 25.7, and 116.9 for
56.4. The head's guesses are right 84%, 66% and 53% of the time by place on the ring of four. A long prompt's first
token comes no sooner with guesses, and later in most of these runs: 70, 90 and 69 s for 16,187 tokens on the ring of
four in the table's order, 27, 34 and 31 s on the ring of two, and without guesses 0.8, 2.8 and 17.9 s for 27, 488 and
4,073 tokens on the ring of four and 1.4, 2.7 and 7.9 s on the ring of two. Drafted answers are the undrafted text in
6 or 7 of the 19, about as often as on one card.

The ring of two is an RTX 6000 Ada and an RTX PRO 6000, 44 ms apart there and back, both links direct. The ring of
four is two RTX 6000 Ada, an A40 and an A100, 26 to 33 ms apart, and two of its links ran through the bridge in every
run: those into the Czech box and out of it, which took 29 and 48 ms by the stages' clocks where the direct ways are
16 and 14. Why no hole was punched there was not looked into. That ring is the second of the night. The first had a
box in Bulgaria as its third stage: its link back to the first stage was direct in the undrafted run, 119.9 ms a
token, and relayed in every run after the consumers were started again, 55.5 with head and lookup, and then that box's
connection to the bridge timed out again and again and took its sessions with it. The box was replaced and all three
variants were run again. None of the 260 requests of the ring of four in the table failed, and none of the 409 of the
ring of two.

One card and two rings, one night, one run of each set-up. Three boxes were rented for the card: the first never
started, and the host of the second had set the card's power limit to 500 W of its 600, which held its clock at 27% of
the maximum under load and made a token's pass take 15.7 ms for 7.0 (the session's `box.sh burn` now tells that in 12
seconds, before anything is built). $13.19 in all by the account's credit: by their hours $3.61 for the card's two
boxes that ran and $7.87 for the rings' eight, and the rest for what they downloaded. Every instance is destroyed. Not
run: Qwen4-35B-A3B on CUDA, a ring with `-gpu-weights`, HumanEval's tests, and the Mac's timed runs with lookup from
the tree as it stands.

**`-lookup 7` by default** (2026-12-20). A consumer that loads its weights takes `-lookup 7` when its command line
does not name the flag, so by the tables above a model with a head runs as the columns `-draft 3 -lookup 7` do and one
without a head as `-draft 0 -lookup 7` does; a seeder takes none. Checked on the M1 Pro that day with the tree's
build: started without the flag, Qwen4-35B-A3B with its head gives the 18 answers of the 19th's `-draft 3 -lookup 7`
run, text for text and with the same share of lookup's windows in every kind, and the 0.8B gives the 6 answers of a
run with `-draft 0 -lookup 7`, as one consumer and as three through a bridge, its head behind two stages, with 7.57
tokens a window on its code edits each time.

What the default costs is the rows every consumer now keeps pending: eight, where a model with a head kept four and
one without a head none. On the card that costs nothing a pass shows. A single token's pass takes 6.96 ms with eight
rows pending for 7.01 with none, the pools' passes of 16 and 32 rows take 22.40 and 33.33 ms with eight pending for
22.36 and 33.26 with four, and after the load the consumer holds 81,500 MiB of GPU memory for 81,452 with none, and
83,598 for 83,576 with the head and four. On Metal a consumer that keeps rows pending computes every pass slower, with
nothing pending and no guess sent. The 0.8B, which has no head, with short chats of 1, 4 and 8 clients for 30 s each,
three runs of each set-up, in none of which lookup found a run to guess from (ms: the median compute time of the
passes in which that many sessions ran a token each):

| | 1 session | 4 sessions | 8 sessions |
|---|---|---|---|
| A pass with `-lookup 0`, no rows pending, ms | 8.38, 8.51, 8.41 | 16.51, 16.92, 17.04 | 20.75, 21.28, 21.58 |
| A pass at the default, eight rows pending | 8.71, 8.68, 8.68 | 18.09, 18.08, 17.72 | 23.71, 23.53, 22.93 |
| A pass with `-lookup 1` and with `-lookup 3`, two and four rows pending, a run each | 8.65, 8.63 | 17.67, 17.76 | 22.95, 23.06 |
| The clients' tokens a second together with `-lookup 0` | 110.1, 106.6, 107.0 | 210.5, 206.4, 202.1 | 307.7, 306.9, 301.4 |
| At the default | 101.5, 101.3, 107.4 | 192.4, 190.9, 195.5 | 272.1, 277.7, 284.7 |

So a pass costs 3% more with one session, 7% with four and 10% with eight, whatever the number of rows kept, and the
clients get 4%, 6.5% and 9% fewer tokens a second. Qwen4-35B-A3B's single token took 37.54 ms with
`-draft 0 -lookup 7` for 36.80 with `-draft 0` on the 19th, 2%. A model with a head has paid that since `-draft 3`
became its default. A model without a head pays it for this one, and with several clients for nothing, since lookup
sends no guesses beside other sessions where no head guesses. What in a chunk's way of keeping rows costs it was not
found: a scratch build that leaves the delta rule's replay inputs out computes those passes in 8.74, 18.18 and 23.22
ms, and the same build with them in 8.74, 18.26 and 23.70. A fourth run of the default is not in the table: its
single-session passes took 12.08 ms and its one client got 69.9 tokens a second, with 17.74 and 22.96 ms for four and
eight sessions as in the other three, and what slowed its first half minute was not looked into. Not run: several
clients of a model without a head on a card, and several sessions of a larger model without one on Metal.

**Passes under way on a ring, windows ahead, and Phase 5's gates** (2026-12-20, Qwen3.8-Flash-Next in Q4_K_M with its
MTP head in Q4_0 on two rings of rented cards, ggml 1.2.0, through a throwaway bridge on a rented box in France with
this Mac's server behind it: fp4 frames, greedy, every consumer with `-draft 3 -lookup 7`. The ring of two is an RTX
PRO 5000 in Nebraska with layers 0 to 24 and an RTX PRO 6000 Max-Q in Virginia with the rest, 39 to 42 ms apart there
and back at the least, with a direct link for the frames of a step, 107 and 89 ms from the bridge. The ring of four
has twelve layers a card: an RTX 6000 Ada in France, an A100 in Sweden, an RTX 6000 Ada in Finland and an RTX 5090 in
Italy, which its host holds at 575 W of its 600, 15 to 52 ms from the bridge; the Swedish box punched no link, so
every frame into it and out of it took the relay. "Before" is the Phase 4 build, commit `7e6bd67`, on the same boxes,
in runs between the others. A long prompt is one of three texts of about 4,070 and of about 16,180 tokens, 16 tokens
asked of each: 4 and 16 passes of 1,024 rows, 25 and 98 MB of frames. Seconds to the first token: a run's median with
its prompts in brackets, and a run again after a semicolon):

| | ring of two, 4,070 tokens | ring of two, 16,180 | ring of four, 4,070 | ring of four, 16,180 |
|---|---|---|---|---|
| Before | 8.6 (8.4, 8.6, 9.3); 10.7 (7.5, 10.7, 11.0) | 33.6 (33.2, 33.6, 36.0); 39.2 (26.7, 39.2, 40.1) | 12.2 (10.9, 12.2, 15.7); 14.1 (10.7, 14.1, 16.1) | 55.5 (43.0, 55.5, 67.1); 61.7 (42.5, 61.7, 78.5) |
| This build with `bridge -ahead 1`: one pass under way | 10.0 (9.2, 10.0, 10.1) | 36.0 (34.2, 36.0, 44.1) | 17.6 (14.4, 17.6, 23.0) | 64.2 (57.6, 64.2, 90.8) |
| This build: as many under way as the ring has consumers | 4.6 (4.0, 4.6, 5.0); 5.3 (5.0, 5.3, 7.1) | 14.4 (12.3, 14.4, 15.1); 16.6 (15.3, 16.6, 18.4) | 6.8 (4.2, 6.8, 8.3); 4.0 (3.9, 4.2); 6.8 (5.6, 6.8, 7.0); 6.2 (5.9, 6.2, 6.5) | 17.8 (16.5, 17.8, 18.3); 13.7 (12.0, 15.4); 17.2 (17.0, 17.2, 38.7); 17.2 (17.1, 17.2, 20.2) |
| `-ahead 2` | | | 10.1 (8.7, 10.1, 21.8) | 47.7 (30.7, 47.7, 52.4) |
| `-ahead 4` on the ring of two, `-ahead 8` on the ring of four | 5.1 (4.2, 5.1, 7.4) | 14.8 (10.7, 14.8, 36.6) | 6.1 (4.2, 6.1, 6.3) | 17.4 (16.9, 17.4, 20.7) |
| The default, in passes of 512 rows | 5.7 (5.7, 5.7, 6.1) | 18.6 (18.2, 18.6, 19.6) | | |
| The default, in passes of 1,370 rows | 9.2 (6.0, 9.2, 11.2) | 21.4 (20.3, 21.4, 36.4) | | |

A 16k prompt's first token comes after 14.4 s where it took 33.6, and after 16.6 for 39.2 when both were run again:
0.43 and 0.42 of the time, where the plan asked for two thirds on this ring and called half the ideal. On the ring of
four it comes after 17.2 s for 58.6, by the medians of all eleven and all six prompts of the two builds. A 4k prompt
takes about half its time on both rings. With one pass under way this build read a prompt in 36.0 s on the ring of
two, between the control's 33.6 and 39.2. On the ring of four it took 64.2 s, and 17.6 for a 4k prompt, slower than
the control's two runs (55.5 and 61.7; 12.2 and 14.1), the nearer of which was half an hour before it on a hop that
slowed through the afternoon; no control run stands beside that one.

The consumers' own logs of their passes say what changed. Before, and with `-ahead 1`, no two stages computed at the
same moment: none of 1,398 whole passes of long prompts ran while another stage ran one (the consumers' clocks are
compared through the decode frames, and what that leaves in doubt, 20 ms on the ring of two and 35 on the ring of
four, is cut off both ends of every pass). The first stage started a pass every 2.1 to 2.4 s on the ring of two and
every 3.6 to 4.1 s on the ring of four, and sat idle for nine tenths of that and more. With the default it starts one
every 0.84 and 1.07 s on the ring of two and every 0.39 to 1.01 s on the ring of four, by its four runs. There 191 of
the 1,324 passes of those runs ran while another stage ran one, and the stages' times of a prompt's passes add up to
1.07 to 1.50 of the prompt's own time at the median prompt of a run (0.54 to 1.73 over single prompts), where they
came to a third of it. On the ring of two they come to 0.6 of it, and 4 of
174 and 8 of 120 passes ran beside another stage's: its stages take 0.45 and 0.12 s for a pass and a frame about a
second to cross the relay, so a pass there runs mostly while the frames before it are on their way.

The relay sets the pace on both rings, and its speed moved from minute to minute. Megabits of frames a second over a
whole 16k prompt: 20 to 29 before and 43 to 64 with the default on the ring of two, 10 to 18 and 39 to 66 on the ring
of four, with one prompt there at 20. Sent by itself, a 6 MB frame took 1.0 to 2.0 s from one US card through France
to the other, 1.5 at the median of each of the control's first three prompts and 0.9 to 1.8 in its second run. With
two passes under way it took 0.7 to 1.2 s at the median of a prompt, and 1.1 to 1.4 in the second run, the wait behind
the frame before it counted in. Every box restarts a connection's window after it has idled
(`tcp_slow_start_after_idle` is 1 on all seven), and no warm frame goes along a relay whose two ends have a direct
link, as these two have; no run here took the causes apart. Twice the path itself gave way. One prompt of the
`-ahead 4` run had a frame leave the first card every 2.15 s for all of its 36.6 s, 21.5 Mbit/s over the prompt. And
in one run on the ring of four the bridge's path to the Swedish box stood still for 20 s, which dropped that consumer;
it was back two seconds later, and the run lost two of its six prompts, its whole round and the first twelve requests
of its four clients, 33 of the ring's 1,043 requests. None of the ring of two's 927 failed.

More passes under way than the ring has consumers read a prompt no sooner, and fewer later: four on the ring of two in
14.8 s for 14.4, eight on the ring of four in 17.4 for 17.8, and two there in 47.7. More rows a pass did not either,
in one run of each: 18.6 s in passes of 512 rows and 21.4 in passes of 1,370, which is what an 8 MiB frame holds,
while the first stage's engine works a fifth of a prompt's time. Nothing here says the size of a frame holds a prompt
up, and a pass that spans several frames, left open since Phase 2, stays unbuilt.

A prompt's passes go ahead only while no other session of the first consumer is mid-answer. The table's runs of the
default on the ring of two, and its first on the ring of four, were made before that rule, and so were these, with a
16k prompt sent while two clients ran short requests one after another. On the ring of two the prompt took 29.0 and
14.7 s for 39.1 and 39.4, and the clients made 59.0 and 51.7 tokens a second while it was read for 65.1 both times
(58.7 and 67.7 before it came, for 68.2 and 68.1), none waiting longer for a token than 0.25 s for 0.44. On the ring
of four it took 23.8 s for 69.9, and the clients made 6.1 tokens a second for 20.6 and waited up to 3.4 s for one for
1.7. The frames of their steps take the relay into the Swedish box and out of it, where the prompt's go too, and by
the hop records they took 0.9 s on the way into it at the mean, for 0.14 with the control. With eight passes under
way the prompt took 16.7 s and the clients made 7.3.

With the rule the ring of four reads such a prompt one pass at a time again, and at first still slower than the
control, each time beside the run before it: in 79.3, 94.9, 82.7 and 117.5 s for 69.9, 72.3, 75.1 and 76.7, the
clients at 19.1, 16.1, 20.5 and 14.6 tokens a second for 20.6, 22.4, 21.7 and 21.4. Two runs with the builds mixed,
one of each, pointed at the consumers: the Phase 4 build's under this build's bridge took 75.2 s, this build's under
the Phase 4 build's bridge 139.4. What a consumer did differently there was to hold a large frame back until at most
64 KiB of frames of any size waited in its connection's queue, and on a slow connection the steps of two clients can
keep more than that waiting for as long as they answer. A large frame now waits for another large one only, and takes
its place behind the small ones as it did before the phase. With that the prompt took 66.0, 80.5 and 121.6 s, in that
order between the control's 76.7, 61.6 and 124.7: in the control's last run the hop into the Swedish box took 1.9 s a
frame, where it had taken 0.5 to 1.1. Three runs on a hop that moved so far do not prove the cause; they no longer
show the difference. Neither change ran on the ring of two, which was gone by then.

Four clients on short requests for three minutes get what they got: on the ring of four 60.3 tokens a second with the
build as it stands and 60.4 twice before the last change, for the control's 62.7, 60.4 and 61.5, and 56.5 in the run
that lost the Swedish box for a moment. On the ring of two, before the rule, 116.5 and 131.7 for 121.6 and 126.7; two
runs on the ring of four before it, 52.2 and 51.0, each met seconds in which the relayed hop passed nothing.

With `-draft-ahead 1` a head that has looked up more guesses than a window holds sends a second window behind the
first (ms a token in the round, one request at a time, of which each kind has one answer; the two figures are two
runs):

| | ring of two: before | this build | with `-draft-ahead 1` | ring of four: before | this build | with `-draft-ahead 1` |
|---|---|---|---|---|---|---|
| The code edit, 103 tokens | 10.8 | 10.9 | 7.7 | 25.9 | 27.1 | 22.0, 19.4 |
| The function's completion, 383 tokens | 12.5 | 12.6 | 9.8 | 31.3 | 31.6 | 24.2, 26.0 |
| JSON | 15.8 | 15.8 | 16.2 | 37.5 | 42.7 | 36.7, 40.0 |
| SQL | 17.1 | 17.7 | 16.9 | 39.6 | 39.9 | 39.1, 43.8 |
| A word problem | 16.8 | 17.2 | 17.0 | 41.4 | 41.1 | 41.0, 44.2 |
| A translation | 18.7 | 18.8 | 18.8 | 52.3 | 52.6 | 51.2, 55.9 |
| A story of 767 tokens | 27.1 | 27.5 | 27.8 | 62.3 | 62.8 | 64.7, 67.8 |
| All 19 answers: their tokens over their seconds | 22.2 | 22.6 | 21.8 | 51.6 | 52.3 | 57.4, 54.1 |
| A window's trip round the ring, median ms | 62.8 | 63.6 | 62.6 | 146.9 | 148.6 | 148.4, 157.3 |

A second window goes out in the code edit and in the function's completion, behind 5 of the one's 17 windows and 16 of
the other's 75, and saves those trips: 19 to 29% of the time of a code edit's token and 18 to 23% of a completion's.
None of the 63 windows sent ahead in the three runs was taken back, and in each run all 19 answers are the text of the
run without. No other kind sends one. Those run as they did on the ring of two, within 0.8 ms a token. On the ring of
four the first run met the relayed hop's stalls in three answers, one of them 1.8 s between two tokens, and in the
second every trip took 9 ms longer than in the run it stands beside: its SQL, word problem, translation and story are
3 to 5 ms a token slower, and over all answers both runs come out behind. For a window ahead a stage before the head
keeps a copy of the session's recurrent state, 60 to 250 MiB more on a card at the end of these runs. The flag stays
off by default until a ring of cards has taken a window back, which neither did. A ring has put the copy back once, in
forty windows with Qwen4-35B-A3B on this Mac; a card has in the engine's test, on a rented RTX PRO 6000 Blackwell that
evening, with and without ggml-cuda's fusion of ops, on the 0.8B and on two tiny `qwen4exp` models, whose attention
the CPU runs there. Of the 1,290 rows a model that the test compares for a session alone, the 855 computed after a
state came back among them, every one has the bits of a session that ran no window ahead; a model in two chunks and a
session beside another in the bank passed there within the looser bounds the test sets off Metal (0.1 nats; a logit
within 1 and the same first choice). One long window from the head in its place (`-draft 7`, one run on the ring of
four) lands 3.42 tokens a window for 2.91 at 176 ms a trip for 149: JSON at 21.4 ms a token for 42.7 and SQL at 26.3
for 39.9, a story at 68.7 for 62.8 and the completion at 48.6 for 31.6, all answers at 57.3 for 52.3, and 6 of the 19
the default's text.

The plan's gates for the phase. The records show stages busy at the same time, where they never were: met on both
rings, on the ring of two mostly as passes that run while frames cross. The ring of two reads a prompt in two thirds
of the Phase 4 build's time or less: in 0.43 and 0.42 of it. With windows ahead the same seed gives the same tokens:
on the stand-in rings of the tests token for token, in the engine's test a session alone goes on bit for bit after a
window is taken back, on Metal and on CUDA, and on the rings every answer is the text of the run without; reruns are
counted, and there were none. A token on the ring of four takes less time than with the Phase 4 build: the code edit's
and the completion's do, 22.0 and 19.4 ms for 25.9 and 24.2 and 26.0 for 31.3, and over a whole round the two runs do
not, for what the hop did in them.

Before the rings, on this Mac: the 0.8B as three consumers behind relay legs slowed to 10 Mbit/s, where a pass's frame
takes a second to cross, read a 16k prompt in 17.1 s for the Phase 4 build's 45.0, and in 14.1 with eight passes under
way, every answer the control's text; and
Qwen4-35B-A3B as two consumers gave four code answers the same text with and without `-draft-ahead 1`, in 14.7, 9.0,
6.2 and 18.2 s for 18.3, 10.3, 7.2 and 19.5.

One afternoon, a ring of each kind, one to seven runs a set-up, and a relay whose speed no run controls: 1,970
requests in 31 runs, $11.91 by the account's credit, of which $11.09 by the seven boxes' hours, every instance
destroyed. Not run: the rule for answering sessions and the change to a large frame's wait on the ring of two, or on
any ring whose links are all direct; a window taken back by a ring of cards; a relay queue that overflows; a path
through a peer bridge or with a consumer older than this build; and Qwen4-35B-A3B on a ring.

**Flash-Next on one card, beside vLLM and Basalt again, after the five phases** (2026-12-20, a rented RTX PRO 6000
Blackwell with 96 GB whose host holds it to 400 W, as the card of 2026-12-08 was held by that day's power record: the
requests, the settings, the vLLM build and the Basalt release of that paragraph. splitmeshai as the tree stood after
Phase 5, on ggml 1.2.0 built there, Q4_K_M with the model's MTP head in Q4_0 beside it, one consumer of all 48 layers
with no flag but the model's folder: `-draft 3`, `-lookup 7` and passes of 1,024 rows by default. Medians; the last
column is the paragraph of 2026-12-08, from its host):

| | vLLM | splitmeshai | Basalt | Basalt, no drafting | splitmeshai on 2026-12-08 |
|---|---|---|---|---|---|
| Decode, tokens a second | 148 | 159 | 341 | 197 | 132 |
| The same prompts' decode rate against vLLM's | | 1.11 | 2.37 | 1.26 | 0.74 |
| The first token of a prompt under 500 tokens | 211 ms | 58 ms | 145 ms | 189 ms | 105 ms |
| The first token of a prompt of 16,200 tokens | 1.49 s | 3.61 s | 1.97 s | 2.01 s | 12.5 s |
| A prompt's tokens a second, at 4k and at 16k | 10,434 and 10,870 | 4,784 and 4,480 | 7,048 and 8,224 | 6,809 and 8,038 | 1,380 and 1,290 |
| Decode after a prompt of 4k and of 16k | 143 and 151 | 139 and 138 | 328 and 352 | 197 and 197 | 95 and 60 |
| Tokens a second over whole requests of the eight short kinds of prompt: 1, 4, 8 clients | 141, 321, 383 | 173, 394, 507 | 290, 343, 372 | 161 with 1 | 120, 138, 188 |
| The same over all 16 kinds of prompt, 1 client | 119 | 125 | 229 | 144 | 72 |
| A chat's later turns: the first token; prompt tokens kept, of 549 | 213 ms; 0 | 44 ms; 500 | 82 ms; 500 | 238 ms; 506 | 65 ms; 500 |
| From the start of the processes to the first answer | 488 s | 46 s | 30 s | 30 s | 42 s |
| Most GPU memory in use, MiB | 95,194 | 91,159 | 78,163 | 77,231 | 85,756 |
| The longest wait inside an answer, 95th percentile | 0.03 s | 0.03 s | 0.02 s | 0.02 s | 0.13 s |
| Round 1 sent again: the same text | 4 of 19 | 19 of 19 | 19 of 19 | | 18 of 19 |
| Answer checks passed: MMLU, HotpotQA, JSON, HumanEval | 9, 10, 12, 11 of 12 | 9, 10, 12, 11 of 12 | 11, 10, 12, 11 of 12 | 3, 3, 4, 3 of 4 | 9, 10, 12, 11 of 12 |

At its defaults splitmeshai decodes 1.11 times as fast as vLLM on the same prompts (1.08 to 1.13 by the prompts' 95%
interval), where it stood at 0.74, and Basalt 2.37 times. A window of the head's guesses and lookup's lands 2.82
tokens over all answers (26,112 of 44,169 guesses right; lookup's 2,186 of 2,359, in 337 of the 14,311 windows): 5.4
and 5.5 on a function's completion and a code edit, which run at 320 and 331 tokens a second for vLLM's 212 and 211,
and 2.30 on a story, 132 for 124. After a prompt of 4k and of 16k it decodes at 139 and 138 for vLLM's 143 and 151,
the two kinds where it is not ahead. A prompt is still where it loses: 4,480 tokens a second, 0.41 of vLLM's rate and
0.54 of Basalt's, so the first token of a 16k document takes 3.6 s for 1.5 and 2.0. Under 500 tokens of prompt its
first token comes in 58 ms for 211 and 145, and on a chat's later turns in 44 ms for 213 and 82. Four and eight
clients get 394 and 507 tokens a second between them where vLLM's get 321 and 383 and Basalt's 343 and 372: in three
minutes its eight clients had 552 answers, vLLM's 423 and Basalt's 403, at 4,567 tokens a watt-hour for 4,034 and
3,352. One client alone gets more from Basalt, 290 for 173, and Basalt with its drafting off still decodes at 197,
above splitmeshai with its own. Round 1 sent again is the same text 19 of 19 times, and the answer checks are level
within what 12 items show (HumanEval 11 of 12 for each engine, as on 2026-12-08; MMLU 9, 9 and 11, where vLLM had 11
that day).

Against 2026-12-08, splitmeshai decodes at 159 tokens a second for 132, reads a prompt at 4,480 for 1,290, so that a
16k document's first token comes after 3.61 s for 12.5, decodes after that document at 138 for 60, and gives one, four
and eight clients 173, 394 and 507 for 120, 138 and 188. It holds 5,403 MiB more of the card, about 2,100 of them the
head's weights. The plan's estimates for one card were a prompt at several thousand tokens a second, about 165 after a
16k prompt and about 350 for eight clients. The hosts of the two days are not one, though, and splitmeshai's build of
2026-12-08 did not run on this one, so no figure here parts the build from the host. Their cards are level: a probe on
the idle card multiplies matrices 48.1 times a second for 49.0, and Basalt with drafting off decodes at 197 for 196.
Beside the card this host has two EPYC 7452 where that one had an EPYC 9374F, and a newer driver, and the two engines
whose software did not change moved apart on it: vLLM decodes at 148 for 158, serves eight clients at 383 for 472 and
takes 211 ms to a short prompt's first token for 138, while Basalt decodes at 341 for 308. With these defaults on the
card of 2026-12-19, a third host, the same four rounds ran a chat's turns at 205 tokens a second for 152 here, a story
at 179 for 133 and a code edit at 450 for 388.

One host, one evening, one run of each engine: 138 minutes at $1.34 an hour, 67 of them downloading 440 GB over the
host's 110 MB/s, $4.03 by the account's credit, a first card included, which its host held to 450 W and which was
given up after three minutes, before the record of 2026-12-08 had been read for that day's limit, and the instance
destroyed; $15.94 with the rings. NVFP4 weights, which the plan let ride in this session if a GGUF of them existed and
passed a check, did not: one exists, and ggml 1.2.0 refuses a matrix product on an NVFP4 weight that comes without a
scale, which the engine did not pass that day (it does since 2026-12-21: the block after this one). While the card
waited for a download, with nothing being measured, the engine's `TestWindow` and `TestWindowAhead` ran on it, which is
the card of the paragraph above.

**NVFP4 weights for Flash-Next, against Q4_K_M** (2026-12-21, a rented RTX PRO 6000 Blackwell with 96 GB whose host
holds it to 550 W, beside 16 threads of an EPYC 7543: the requests and the sequence of the block above, splitmeshai as
the tree stood that day on ggml 1.2.0 built there, one consumer of all 48 layers with no flag but the model's folder,
the model's MTP head in Q4_0 beside both. Q4_K_M is bartowski's file. NVFP4 is WhiskyAKM's conversion: 808 matrices in
NVFP4 without scale tensors, so every product takes a scale of 1, the token tables in IQ4_NL, and its 48
`compress_ratios`, which it has at 0, set to the Q4_K_M file's, so that both attend sparsely alike. Medians):

| | Q4_K_M | NVFP4 |
|---|---|---|
| Decode, tokens a second | 207 | 201 |
| The same prompts' decode rate against Q4_K_M's | | 0.98 |
| Decode with `-draft 0 -lookup 0`, rounds 1 to 4 | 120 | 112 |
| The first token of a prompt under 500 tokens | 55 ms | 48 ms |
| The first token of a prompt of 16,200 tokens | 3.03 s | 2.38 s |
| A prompt's tokens a second, at 4k and at 16k | 5,629 and 5,334 | 7,240 and 6,785 |
| Tokens a second over whole requests of the eight short kinds of prompt: 1, 4, 8 clients | 220, 412, 536 | 218, 462, 590 |
| The same over all 16 kinds of prompt, 1 client | 158 | 162 |
| From the start of the processes to the first answer | 46 s | 46 s |
| Weights on the card; most GPU memory in use, MiB | 84.4 GB; 91,096 | 71.2 GB; 78,428 |
| Watts with 1 and with 8 clients | 423 and 499 | 411 and 427 |
| Round 1 sent again: the same text | 19 of 19 | 19 of 19 |
| Answer checks passed: MMLU, HotpotQA, JSON, HumanEval | 9, 10, 12, 11 of 12 | 10, 9, 12, 11 of 12 |
| The next token that Q4_K_M picks, over 2,710 positions of four prompts | | 72.4% |

ggml-cuda 1.2.0 runs every product on NVFP4 weights on the card, and no op of either model went to the CPU. A token's
own pass is slower on them: 112 tokens a second for 120 with drafting off, and 0.98 of Q4_K_M's rate on the same
prompts with it on (0.98 to 0.99; 66.0% of the guesses right for 67.0%). A prompt is read 26 to 29% faster, so a 16k
document's first token comes after 2.38 s for 3.03, four and eight clients get 462 and 590 tokens a second for 412 and
536, and the card holds 12,668 MiB less. The gain at a prompt is the card's, not the format's: on NVFP4 weights a
Blackwell card's batched products round their input to 4 bits as well, with instructions it has for that, and the
engine asks for no other precision. With 8-bit inputs (`GGML_CUDA_MMQ_PREC=q8`, rounds 1 to 4) the same file reads a
prompt at 5,091 and 4,887 tokens a second, 9% below Q4_K_M, and decodes at 197.

What it costs is the answer's fidelity, which the checks of 12 items a kind do not see. The NVFP4 file picks Q4_K_M's
next token in 72.4% of 2,710 positions, and in 75.3% with 8-bit inputs; after a prompt of 2,400 tokens the two files'
distributions are 1.54 nats apart (0.77). Q4_K_M is a quantization too, so the measure was given a scale on
Qwen3.5-0.8B, whose unquantized file was put on the same card: against it Q8_0 agrees in 98.4% of the same positions,
Q6_K in 96.4, Q5_K_M in 94.5, Q4_K_M in 90.2, Q4_0 in 85.3, Q3_K_M in 79.9 and Q2_K in 62.9, and NVFP4 as ggml's
quantizer rounds it in 74.0 without scales (78.1 with 8-bit inputs) and in 77.4 with a scale a matrix (83.6). A
conversion made that way stands between Q2_K and Q4_0, not beside Q4_K_M. The file is that: two of its tensors are,
block for block, ggml's own rounding of the values the Q4_K_M file keeps in BF16. A second conversion,
CompiledThoughts's (the routed experts in NVFP4 with a scale an expert, everything else Q8_0, 127.8 GB, 73.4 GB of it
on the card), was put in its place for four rounds: it picks Q4_K_M's token in 82.8% of the positions (83.7), reads a
prompt at 6,176 and 5,938 tokens a second, 11% above Q4_K_M, and decodes at 208 for 207 (113 with drafting off).

One host, one morning, one run of each: 69 minutes at $1.507 an hour and 357 GB of downloads, $2.71 by the account's
credit, the instance destroyed. Not run: the conversion as published, which attends densely at every length; its own
MTP head; NVFP4 with `-gpu-weights` or on a ring; a card without the 4-bit instructions; and a calibrated NVFP4 file
against the unquantized model, which is what would say whether the format, and not this rounding of it, can stand
beside Q4_K_M. The engine's NVFP4 tests ran on the card as well (docs/LEFT-OUT.md).
