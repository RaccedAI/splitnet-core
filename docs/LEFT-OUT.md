# What is not in splitmeshai

Four lists: what splitnet had and this implementation leaves out, what meshpocai had and this one did not take, what
is planned and not built, and what was built and not verified. Each entry says why, or what to do when it is wanted.
The measurements behind the claims are in the README's last section.

## 1. Left out of splitnet

Dropped on purpose. The code is still in `~/splitnet`.

| What | Why, and what replaces it |
|---|---|
| The own-kernel `gpu` engine (splitnet's Metal and CUDA kernels) and `consumer -engine` | You chose ggml and GGUF only. There is one engine, so no flag |
| The MLX safetensors loader and every MLX 4-bit model dir | Same choice. Models are GGUF files |
| `quantize` (an unquantized Hugging Face checkpoint to 4 bits) | It wrote MLX files. Quantized GGUFs are downloaded |
| `consumer -prefill fp16` and `-kv fp16` | Options of the dropped engine. The KV cache is float16, as llama.cpp's is by default |
| Built-in web search (`web_search_options`, `-search-key`, `-tool-rounds`) and the capture of the model's tool calls | You chose to leave it out. `tools` in a request is a 400, a `tool` message is refused, and `/health` has no `features` |
| The bridge driving every hop (`Consumer.Forward`) and sampling | Replaced by the ring: consumers hand frames to each other and the head samples. `sample_ns` and `round` are gone from the trace |
| The bridge's `-ping` loop | Every connection now carries heartbeats both ways (5 s idle, dead after 20 s of silence). The bridge also probes each of its consumers and peers every 5 s for the round trip (`wire.Conn.Ping`), which `/v1/network` shows as `rtt_ns` |
| `bridge -batch` | Renamed `-pass` (prompt tokens per pass) |
| A session being evicted when a consumer is over `-max-sessions` | A consumer now refuses one more session, and the bridge routes around it |
| Rerunning a lost request only when nothing was sent yet | A lost session is now replayed from its tokens at any point, up to three times |
| Compatibility with splitnet's network | Nothing speaks the old protocol, and state is in `~/.splitmesh`, not `~/.splitnet`. A splitnet bridge and this one cannot be mixed. Chunk files are compatible: they keep the `splitnet.*` metadata keys |

Changed without being dropped, and worth knowing when reading old numbers: a trace hop's `ns` used to be the bridge's
round trip to the consumer; it is now the time the frame spent at the stage, and the time between stages is
`link_ns`. A consumer's id is now `<bridge fingerprint>:<key fingerprint>-<n>`.

## 2. Not taken from meshpocai

| What | Why |
|---|---|
| The low-TTL hole punch, for NATs that ban a sender after an unsolicited packet | Cutting it made link signalling one message instead of three. A simpler form came back after vast.ai's Docker hosts needed it: for the first 500 ms of a hole punch the probes are primers of TTL 2, with no messages added |
| The ICMP watcher that proved the low-TTL primers died on the way | It only served the low-TTL punch, and needed root. The primers' TTL is fixed instead (`primeTTL`) |
| The delay-based transfer window (its LEDBAT-like pacing of block requests) | A frame on a link is at most 64 blocks, all sent at once, so there is nothing to pace. Anything larger takes the relay |
| Rounds, epochs and re-splitting the model among the peers present | Here a consumer hosts the layer range it was started with, as in splitnet |
| The JSON-lines control plane and its telemetry events | The consumer's one TLS connection to its bridge carries the control messages |
| Ping and pong datagrams | A message's acknowledgement gives the round trip, which a consumer tells its bridge every 2 s (`wire.Links`). A link that carries no frames has none |
| The QEMU NAT lab | Not ported. The tests force the NAT kinds on loopback instead, and one run crossed two real NATs |

## 3. Planned, not built

From your note for later:

| What | Where it would go |
|---|---|
| Prefetching and overlapping hops (hiding network latency) | One frame is under way per session today. A stage's loop in `internal/consumer/stage.go` and the position check are what would change |

Three of that note are built. Speculative decoding, the second: with `consumer -draft 3`, the default where the
model's MTP head is beside it, the head guesses the next
tokens with the model's MTP head and sends them on with each token it samples, and the stages run them in one pass,
of which the session keeps the tokens that were right (README, How it works). Compression of what goes between stages, the third: `bridge -hidden fp4`, the
default, sends the hidden states as 4-bit floats, a seventh of the bytes, and `-hidden deflate` as their float32
compressed, a sixth smaller and the same to the bit (`wire.Hidden`, the frame's encoding byte). Manual steering of the routers, the fourth:
`Chunk.Steer` and the offsets of `pickRow`, set through `POST /v1/moe/steer`. What they leave out is in the next
list.

Found while building, and left for later:

| What | Today |
|---|---|
| Large frames over direct links (the passes of a prompt, chunk downloads) | They take the relay. It needs a real congestion window |
| Pulling a chunk from a consumer of another bridge | Refused with a message naming that bridge: pull from it |
| A hash for a layer range pulled from Hugging Face | `pull -layers` has none to check: the Hub hashes whole files. It holds every request to one commit and to the exact range, and trusts TLS and the Hub for the bytes. A consumer of the chunk serves the very file `split` cuts, so its SHA-256 can be compared with another machine's cut of the same file; nothing does that |
| Several layer ranges, or a private repo, in one `pull -layers` | One range a run: a host of two ranges runs it twice, and reads the headers twice. No login, as for a whole pull |
| Routing between bridges that do not peer, beyond a session's home | Two bridges reach each other only directly or through the home of the session. Nothing is advertised onward |
| Choosing a path by network distance | The bridge picks the fewest hops and the least busy consumer. It knows round trips now (its consumers', their links') and does not route by them |
| Deflate on top of FP4 | They are two values of one flag. FP4's codes are close to evenly used, so deflating its frames of real hidden states makes a decode step 1% larger and a prompt pass 2 to 4% smaller (0.8B, 35B-A3B) |
| The encoding per request, or per edge by how fast it is | `bridge -hidden`, for all its sessions. A request's own would travel in `RunArgs` and `Assign`, as the pass size does |
| FP4 read on the GPU | It is decoded on the host into the float32 the engine takes. ggml has 4-bit float types (MXFP4, NVFP4), neither with a row's exact values |
| The encoding in the trace | A hop has its bytes, and the UI tells the encoding from the bytes a value |
| Steering one request | Steering is a consumer's: it holds for every session through it, a peer bridge's too. A request's own offsets would travel in `Assign` to every stage and apply per row in `Chunk.pickOnHost` |
| Steering a consumer with every expert on the GPU | Its routers pick in the graph, and `Chunk.Steer` refuses. `-gpu-weights` under the weights' size is the way today; picking on the host without paging needs the per-layer weight table that only a paged layer has |
| Reports and steering of a peer bridge's consumers | `Bridge.MoE` asks its own consumers and lists a peer's with that bridge's name. A federated model is steered bridge by bridge, each through its own server |
| Steering that outlives a consumer | It is in the consumer's memory: one that restarts, and a new one for the same layers, starts from its `-expert-bias` alone |
| Picks and loads per token in the trace | `GET /v1/moe` gives a consumer's totals. A hop record has no room for more without a new frame version |
| Tokens per second of the whole network | The web UI shows the speed of its own chat, from its trace. Nothing counts the tokens of all sessions |
| Chats kept anywhere but the browser | The web UI keeps them in localStorage, as one entry: when it is full the oldest chats go |
| IPv6 for direct links | STUN, NAT-PMP and the links are IPv4. A consumer that reaches its bridge over IPv6 only stays on the relay |
| New keys for a long-lived link | A link stops carrying messages after 2^30 data datagrams (days of full load); they take the relay until a consumer restarts |
| Link keys vouched for by the consumers' own keys | The bridge passes the X25519 keys on and is trusted not to swap them |
| A window against replayed datagrams | A replayed frame is dropped by its position; a replayed probe can keep a dead link looking alive until its next message times out |
| Client tool calling | Not supported. The chat template code no longer renders tools |
| Authentication of the chat endpoints | None, as in splitnet. Put a proxy in front |
| Kept sessions per client | Kept sessions are the server's: any request that repeats a kept conversation continues it, and its time to first token shows that someone sent it recently. `server -keep 0` turns keeping off |
| A shared system prompt | A session continues only the conversation it ran. Two chats that share only a system prompt, or a long document, both run it: copying a kept prefix's state into a new session would let them share it |
| Continuing anywhere in a kept session | Only from its marks (two, at the starts of its generation prompts) and its end. On a chunk without recurrent layers any position would do, since the KV cache is all its state: the marks are the same for every model today |
| Edits further back than the last message | A stage holds a session's last two marks, so an edit of the message before the last runs the conversation from its start |
| Matching across servers | Each server matches the prompts it is sent against the sessions it kept. Two servers on one bridge share nothing |
| Regenerate and edit in the web UI | The UI sends every turn of a chat, so it continues kept sessions, but has no buttons for a regenerated answer or an edited message: API clients only |
| Kept state across a consumer's reconnect or a bridge's restart | A consumer drops what it keeps with its connection to its bridge, and the bridge forgets its kept sessions when it restarts: the next turn runs the whole conversation |
| Incentives, and checking another machine's work | A session can be replayed with the same seed and gives the same tokens, which is the hook. Nothing checks |
| Drafts by prompt lookup | A head drafts with the model's MTP head only. A drafter that proposes what followed the session's last tokens the time before needs no model, and would send its guesses the same way |
| A cut-off for unlikely drafts | A head sends as many guesses as `-draft` says, however sure the MTP head is of them: a wrong first guess costs the rows of all of them. llama.cpp stops at a probability (`--spec-draft-p-min`), Basalt at a product of acceptance rates. What it would be worth, by Flash-Next on an RTX PRO 6000: JSON runs at 416 tokens a second with seven guesses and 291 with three, a story at 144 and 176, and at 182 with one (README, Measured) |
| Windows of several sessions in one pass | A window is a pass of its own, where single tokens of several sessions share one. So a head drafts only while its consumer is a stage of one session, and with more each token goes alone, as before, while the head's block still runs for its caches: 4 and 8 clients of Flash-Next get 240 and 312 tokens a second together on an RTX PRO 6000 where they get 250 and 329 without the flag. Sharing needs the engine's sessions as a batch dimension |
| Several guesses in one pass | The engine runs the MTP block once a guess, for one session: `Chunk.Draft` |
| The MTP head through a bridge | A consumer serves its chunk's files to `pull -bridge`, not the model's `mtp-*.gguf`: the consumer with the output layer pulls that from Hugging Face |
| A model file with the MTP block inside | The head is read from a file of its own, as both models' repos publish it. A conversion that keeps the block in the model's file loads as the model alone, as ever |
| MTP heads of the Qwen3.5 models | Only `qwen4exp`'s is built |
| The MTP block's experts paged, counted or steered | They are all on the GPU, beside what `-gpu-weights` allows the model's, and `/v1/moe` does not show the block |
| A drafted session kept after a stop string | The bridge keeps a session where the tokens its head reported end. A head that drafts reports a window's tokens at once, so a server that stops reading at a stop string more often finds that end past its own tokens, and continues the next turn from the mark instead |
| A drafted token's trace | A window's hop records come with the first token it gives. The tokens after it have none, and a step time of 0: the web UI counts them into the speed, and the times table shows them empty |
| Passes that shrink while other sessions decode | One engine queue per consumer: a decode step waits behind a prompt pass (measured with passes of 128 tokens: 9 ms becomes 88; a pass of 1024 tokens of Flash-Next takes 0.25 to 0.3 s on an RTX PRO 6000). `bridge -pass` is the only knob |
| Finding the NAT's address properly | `/proc/net/route` on Linux, else a guess (`x.y.z.1`). `-natpmp <address>` names it. No PCP or UPnP |
| Releasing a NAT port mapping at exit | It runs out by itself (an hour at most) |
| More than three peer bridges or pull clients in the UI's graph | A fourth runs off the left edge |
| A page that hosts layers | The bridge takes a consumer from a browser, over WebSocket and in JSON (`bridge -ws`), and that is all of it: no engine runs layers in a page, and no JavaScript client is part of this. The protocol documents are what a page is written from |
| TLS on the bridge's WebSocket port | It is plain HTTP. A page of an https site needs `wss://`, so a proxy in front speaks TLS. The bridge takes a page's address from a proxy on its own host (`X-Forwarded-For`) and from no other, so behind a proxy elsewhere every page counts as that proxy to the limits of admission |
| A connection tied to its signature | A page signs the bridge's challenge, and nothing ties that to the connection as a certificate is tied to its TLS session. A bridge that a page trusts wrongly can pass on the challenge of another and be admitted there as the page. TLS in front, and a page that knows its bridge by its key, are what stands against it |
| Frames as bytes on the WebSocket | A frame is base64 in its JSON message: a third more bytes, read three times over. A binary message per frame, when a consumer in a browser has prompt passes that matter |
| A page fetching files through the bridge | The WebSocket port has no `pull`. A page brings its tokenizer, and a consumer its chunk, from elsewhere |
| Stop ids of the client's on `/v1/tokens` | The model's own end an answer; a client cancels at its stop string |
| A request that goes away while its session starts | The server learns a session's number once `Bridge.Run` returns, so a request cancelled before that leaves its session running until the bridge's `-session-idle`. That was so for an HTTP client that hangs up in that moment; the token socket's cancel makes the moment a little likelier |

The smaller shortcuts are marked `ponytail:` in the code, each with its ceiling and the way up.

## 4. Built, not verified

| What | How far it was checked |
|---|---|
| NAT-PMP against a real gateway | Only against the test's own gateway. The one real router asked (a home router) refused the request, and the consumer fell back to hole punching as it should |
| Hole punching | One pair of real NATs: a home router and a rented host's container NAT. Other kinds (symmetric NATs, carrier-grade NAT) were not met. In a ring of four vast.ai containers in four countries (2026-11-21) three of the four links punched and the fourth (Poland to Germany) stayed on the relay: the probes of the end that heard of the link first reached the other's NAT (Linux conntrack, Docker) before that end had sent anything, which spoils the mapping for as long as they keep coming. Primers of TTL 2 fixed it there, and all four links punched. Other paths' hop counts were not checked against that TTL |
| Links under real packet loss | Loss, duplication and reordering were injected on loopback. The one run across the internet lost too little to exercise repair |
| Warm frames | Tested that they flow along relayed edges and stop with the session. Their effect on step time needs a distant relay and large frames, which was not set up |
| Federation across machines | Two and three bridges in one process (tests) and two on one machine (`FED=1`). Never across two hosts |
| A consumer dying under a real session | Tested with stand-in engines on a real bridge, and the server's replay with a stand-in bridge. Not with a real model |
| Per-layer slot counts on a real model's speed | The allocator reproduces the research repo's stored result for Flash-Next, and the engine gives the same logits with unequal slots (Metal and V100). Whether prompts get faster or slower end to end was not measured |
| Qwen3.8-Flash-Next (`qwen4exp`) end to end | The engine's tests pass on the tiny `qwen4exp` models in three layouts. The 120 GB Q4_K_M ran on 2026-11-21 as four consumers of 12 layers on rented V100s in four countries, through the bridge in Paris: coherent greedy answers, 91.8 ms per token (10.9 tok/s) once all four links punched, 23 ms of it compute. Its logits were not compared with llama.cpp's in this implementation |
| Qwen4-35B-A3B (`qwen4exp`) beyond one Mac | ggml-org's Q2_K on an M1 Pro (Metal, ggml 1.2.0) on 2026-12-14. The engine's logits are llama.cpp 1.1.1's to 5e-6 on four prompts, one of 2400 tokens, which crosses into the sparse attention; for that the PLE's conv had to be built as that llama.cpp builds it. The engine's other tests pass on the model (chunks against the whole, paged and steered experts, marks and rewinds, FP4, a quantized cache), `TestHostRouting` and the 2400-token case of `TestPaged` aside (both below). The tokenizer gives Hugging Face's ids on 1956 texts, and a prompt the ids the model's README prints for its one example; the chat format is the model's own template's, as jinja2 renders it, in ten cases. As two consumers of 20 layers with the server on that Mac: coherent greedy answers with the thinking off and on at 24 tok/s, and two second turns that continued from the end of their kept sessions. Nothing ran on CUDA or across machines. No other file was loaded: another quantization, an n-gram table in another type than IQ4_NL, a conversion with a fused `attn_qkv`, which `bind` would refuse by the missing tensor's name. No long chat, no prompt near the million positions of its context, and no run beside the model's own Python encoder (`tiktoken`), whose ids were only read from its README. Images, video and audio are not taken, as for every model here |
| Drafting (`-draft`) beyond one Mac and one card | An M1 Pro on 2026-12-15 (Metal, ggml 1.2.0). The engine against llama.cpp 1.1.1 run with the MTP head as its draft (`TestMTP`): on the tiny models, in both layouts the heads come in, and on Qwen4-35B-A3B with the head its repo publishes, every guess's likeliest tokens with their probabilities, the guesses the model kept and every token it picked are llama.cpp's round for round, as one chunk and as two: on prose (16 of 48 guesses kept), on a chat about code (48 of 51), on a prompt of 2,400 tokens, past where the attention turns sparse, and on one of 2,040 that turns sparse while it drafts. Windows on the tiny models and the 0.8B (`TestWindow`, `TestWindowMark`): sessions whose windows differ only in the rows dropped give the same logits bit for bit, after marks and rewinds too, and two chunks give one chunk's. The stage, and a ring of three, with stand-in engines that fold every row they run into what they hand on (`TestDrafts`, `TestWindows`): the tokens of a run without guesses whatever is guessed, and a kept session at its tokens' end on every stage. Qwen4-35B-A3B through a real bridge and server, as one consumer and as two (README, Measured). One RTX PRO 6000 Blackwell on 2026-12-15 (CUDA, ggml 1.2.0, llama.cpp 1.1.1 built there): `TestMTP` on the tiny models and on Qwen3.8-Flash-Next with its own head, four prompts' rounds as llama.cpp's (two of them past where its attention turns sparse); the window tests on the tiny models and the 0.8B, within 0.006 nats of single tokens there on the 0.8B, where Metal's are within 0.0013; Flash-Next through a real bridge and server with one, three and seven guesses, with 4 and 8 clients, and as two consumers on the one card (README, Measured). On CUDA a drafted answer is another text than the undrafted one in over half of the requests, since a row's logits depend there on how many rows its pass has: that a drafted run gives the undrafted tokens was seen on Metal only, in six chats of up to 96 tokens. Not run: Qwen4-35B-A3B on CUDA; a ring across machines or bridges; a V100, on which ggml 1.2.0 was never built; a consumer older than windows in a real ring (the stand-in ring has a stage without one); `-gpu-weights` or the 8-bit cache beside a window or the head; a temperature above 0 through a real model (that a draw is its step's alone is `sample`'s test and the stand-in rings'); a chat through a real network long enough to turn sparse (the engine's tests do that, and the card's 16k prompts decode past it) |
| CUDA beyond one Tesla V100 | Tesla V100 and V100S, one card per host (Flash-Next on four hosts). No other GPU, no multi-GPU host (`GPUS=n` in `run.sh` is untested here) |
| The last change to `TestHostRouting` | It now holds one copy of the model at a time, so it fits a 32 GB Mac. That arrangement ran on Metal; on the V100 the same checks ran in their earlier arrangement |
| `vast.sh` on vast.ai | Two runs with `HF`, in which every instance pulled the whole model from Hugging Face: 2026-11-21 on four instances, 2026-11-27 on two (scenario `C`, where one instance's ssh never answered and a hand-rented replacement was deployed with its `deploy()`): the calls of vast's API, the CUDA build, the check that the consumer is on the GPU and the consumers' requests. The pull of a chunk through a bridge ran only in a container without a GPU. With `HF` an instance now pulls its layer range alone (`pull -layers`), and that script has not run since |
| `pull -layers` on a large model, and its chunk on a GPU | Against the real Hub on 2026-11-27, from a cloud container: chunks 1, 2 and 8 of 8 of Qwen3.5-0.8B Q4_K_M (one file of 580 MB) and the three chunks of a split model of three files (`ggml-org/models`, stories15M), a rerun and a resume. A consumer of each serves the chunk `split` cuts from the whole download, byte for byte, and a seeder of one served it through a bridge. No engine loaded such a chunk (no ggml there), though it differs from `split`'s by one metadata entry. Nothing of Flash-Next's size was pulled: ranges of tens of GB in one request, a pull that runs for hours, the Hub's rate limits |
| `deploy.sh` on a real server | A first install on racccoin.org on 2026-11-21, in place of splitnet's bridge (whose unit is disabled there). Before that it ran against a systemd host in a container: a first install, an update under running consumers, a taken port. `package.sh`'s images ran its recipe on Docker Desktop for macOS, arm64 only |
| Long runs | Nothing ran for hours: NAT mappings kept alive by the 20 s announcements, reconnects after long outages, memory over time |
| A security review | None. The mesh tests cover tampered, forged and replayed datagrams; nobody attacked it |
| Steering beyond one expert on one Mac | On an M1 Pro, through a real bridge and server: of the 35B-A3B's layer 1 the most picked expert was muted and never picked again, a rarely picked one boosted and picked by every token, the text changed, and with the steering taken back the same prompt gave the same text as before it. `TestSteer` checks the same on the tiny models. Nothing ran on CUDA, nobody looked at what many offsets or large ones do to a text, and a layer range with two consumers was never steered |
| The web UI's screens on a real network | The four screens ran in one browser against one machine's network: the tiny model, and the 35B-A3B with half its experts on the GPU (chat with thinking, the times chart, the heat map of 40 layers by 256 experts, a steering from the screen, a connection request approved from Connect). Not against a remote bridge, a peered one, a model with a missing range, or more than two consumers |
| `-hidden fp4` on what a model writes | The next token's distribution over 16 prompts of the 0.8B and the 35B-A3B on Metal (`TestEncodings`), and one greedy answer of each through a real bridge, read by eye: as coherent as raw's, in another wording. No long texts and no perplexity. On Flash-Next, five chats on rented V100s (2026-11-21) read as coherent and left raw's wording after 11 to 71 tokens, and the runs in README, Measured, of 2026-11-27 used it. Its random tiny stand-in moves three times as far as the 0.8B, which says little about the real one, and its four streams a token may want more exact values than one in 256 |
| `-hidden deflate` and `fp4` on time | On one machine: a relay slowed by a proxy (latency and a rate, no direct links) with the 0.8B, and a direct link with 40 ms of round trip and lost blocks carrying frames of each model's size (README, Measured). Never over real links, where TCP's slow start and real loss come in, never with Flash-Next itself, and never with a slow relay and direct links at once |
| A network with consumers older than the encodings | The bridge's choice has a test, and four runs had a consumer built before them among three stages (the first, the middle and the last under `fp4`, the last under `deflate`): the frames to and from it stayed raw, and the sessions ran. No older bridge was tried: by gob's rules it drops the setting, and its sessions stay raw |
| `BRIDGE_FLAGS` in `deploy.sh` | The unit it writes was read, with and without the variable. It was not deployed |
| Kept sessions beyond one Mac | The engine's mark and rewind give the same logits bit for bit on Metal (`TestMarkRewind`: the 0.8B, the 35B-A3B and the tiny `qwen4exp` in three layouts); no engine test compared a rewound session's logits on CUDA. Real chats continued kept sessions on this Mac (the middle range behind a peered bridge too) and on Flash-Next across two V100 hosts in the US through the bridge in Paris (2026-11-27, README, Measured). A peered bridge on another host never kept one |
| Continuing from the end of a chat turn | On Flash-Next's Qwen3.8 template, every later turn of two six-turn chats, with thinking and without, continued from the end: the answers encoded back to the tokens that were sampled. Long answers, other clients (one that trims or drops `reasoning_content` falls back to the mark) and the other Qwen3.8 models were not tried. The Qwen3.5 models render earlier answers without their thinking, so their turns continue from marks |
| Round trips between machines | The bridge's probes and the links' reports ran on loopback only (tests, `run.sh`), where both are under a millisecond. A probe waits behind the frames its connection relays, so under load it says more than the network's latency |
| The WebSocket ports from a browser | One browser (Chromium 156, the desktop app's own) against one machine's network on 2026-11-28, over plain `ws://` to localhost. A page was admitted as an app once its request was approved, and ran, kept, continued and freed sessions numbered above 2^53. The token socket gave the same ids twice, the second time from the kept session, was cancelled, and refused a page of another origin. A toy page was the one consumer of a model of its own, answered the bridge's probes for half a minute and served a session that another socket of the page ran. No Firefox and no Safari, nothing through a proxy (`wss://`, `X-Forwarded-For`), no tab in the background, and no page that runs layers. The tests run a real consumer with the echo engine over the WebSocket in Go |

On CUDA the host-side pick and the device's own top-k disagree where two experts' scores are closer than the
rounding of their softmax: on the 35B-A3B in 2 of 10000 picks. The outputs then differ like those of two pass sizes
do there (logits up to 0.5 apart, the same best token). `TestHostRouting` documents and bounds it. On Metal with
ggml 1.2.0 the two disagree as well (2026-12-14, an M1 Pro): in 2 of the 35B-A3B's 6086 loads, with logits 0.06
apart, and in 11 of Qwen4-35B-A3B's 25771, with logits 0.43 apart after 2400 tokens, the same best token each time.
The test still asks Metal for the same experts and logits within 1e-3, so there it fails on both models.

Once Qwen4-35B-A3B's attention is sparse (past 2052 positions), its logits depend on which passes ask for them
(2026-12-14, Metal). 2400 tokens in passes of 8 end in the same logits, bit for bit, with the head on every pass, on
every 64th or on the last alone, and in others, 0.38 apart with the same best token, with the head on every 4th or
every 16th. It was so before the PLE's conv changed (0.027 apart then), and each way is the same from run to run. A
pass with the head differs from one without only after its last layer's attention, so no state should turn on it:
the cause is not found. The tiny models show nothing of it, with a budget of 256 positions either, and Flash-Next was
not tried. `TestPaged` meets it, because a paged chunk runs a pass in parts and asks only the last for the head: on
that model its 2400-token case fails in passes of 128 (0.38 as one chunk, 0.0002 as two) and passed in passes of
512.
