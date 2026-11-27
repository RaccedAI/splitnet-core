# Parallel experts: a plan

Nothing here is built. This plans how the routed experts of one layer can sit on several machines and run a token's
picks at the same time, which MoE serving calls expert parallelism. Today a stage holds every expert of its layers,
on its GPU or paged in from its own file (`internal/ggml/paging.go`), and no consumer ever calls another for one.

In short: a stage keeps part of its layers' experts and calls other consumers for the rest, in the stop after each
layer's routing that paging already makes. It buys capacity, not speed, and across the internet it is slower than a
longer ring unless calls are rare. Step 0 needs no engine work and step 1 the engine alone; between them they give
the number that decides how far to take it.

## 1. What changes

```
today     stage [0,20) ───frame──▶ stage [20,40) ───▶ round the ring
          every expert of its layers: on its GPU, or loaded from its own file when picked

planned   stage [0,20) ───frame──▶ stage [20,40) ───▶ round the ring
          the experts it holds        │ after each layer's routing: one call to each expert host
                                      ▼ that holds an expert a token picked, all of them at once
          expert hosts: the other experts of those layers, on their GPUs
```

| Term | Meaning |
|---|---|
| Stage | A consumer on a session's path, as now. Started with `-experts`, it puts only that set of each layer's routed experts on its GPU. Everything else of its layers (mixers, routers, shared expert, norms) it holds whole |
| Expert host | A consumer that holds routed experts of a layer range and nothing else of it. It is on no session's path and keeps no session state |
| Call | A layer, some rows of that layer's FFN input, and each row's picks with their weights. The answer is each row's weighted sum of those experts |
| Round | The calls of one layer of one pass, sent at once. It takes as long as the slowest host called |

The stage's router picks, on the host, as it does with `-expert-bias` today. Picks the stage holds run in its graph.
The others go out as a round, and what comes back is added to the layer's sum.

## 2. What it costs, and what it buys

A stage with `-experts` pays per token:

| Cost | Size | Where the number is from |
|---|---|---|
| The stop after each layer's routing | About 0.2 ms a layer on a V100 | Inferred from two README runs of the 35B-A3B that may not compare exactly: 22.8 ms a token paged, 7.3 of it loading, against 8.2 with everything on the GPU, over 40 layers |
| A round, in each layer where a token picks an expert the stage lacks | One round trip to the slowest host called, plus its compute | Not measured |

How many layers make a round is the number that decides everything. What is known comes from paging and from
recorded picks, where a load is the same miss:

| Model | Experts on the device | Misses a token |
|---|---|---|
| 35B-A3B, 40 layers of 256 experts | Half | 19.1, and 5.9 with a bias of 0.5 (NLL a token 0.737 to 0.758) |
| Flash-Next, 48 layers of 512 experts, 10 a token | A quarter, half, three quarters | 61.7, 19.4, 5.4 (`testdata/flash-next-layers.csv`) |

Rounds a token are at most these, since a layer makes one round however many of its picks miss. But paging's set
follows the text (least recently used goes), and a fixed set will miss more. By how much is not known.

A round costs a round trip, and one more stage in the ring costs one crossing. So between machines the same distance
apart, parallel experts beat a longer ring only below half a round a token, and the stops make that less. Within one
site against a ring across sites the picture turns: at a guessed 0.5 ms a round, the 17 ms a crossing of the
Flash-Next run of 2026-11-21 and the stops above, the break-even is 18 rounds a token on the 35B-A3B's 40 layers and
15 on Flash-Next's 48. At 6 rounds a token the rounds alone are 3 ms on one site and 200 ms across those four hosts.

What it buys is capacity:

- The stage needs no GPU memory, no host memory and no disk for the experts it lacks. Paging needs its chunk's whole
  file on the stage's disk, and in host memory to load fast.
- A pass is not capped. Paging holds every pick of a pass on the device at once, so a pass carries slots over
  experts-per-token tokens (`MaxRows`, `paging.go:229`) and a prompt takes that many more passes.
- Nothing is copied to the GPU while a token waits (0.4 ms a load on a V100 and on an M1 Pro, from the README table).
- A machine too small for a layer range can host experts, so more machines join without a longer ring.

It does not make a token faster than a machine that holds its whole range does.

## 3. Decisions

| Decision | Why |
|---|---|
| Hosts compute, weights do not travel | A call moves 8 KB a row each way on the 35B-A3B and 10 KB on Flash-Next. An expert of the 35B-A3B at Q2_K is about 1 MB, and a cold one may never be picked again |
| An expert host keeps no session state | Any host with the expert can answer any call, a lost host costs a retry and not a session, and there is no Assign, position or cache to keep in step |
| The round happens in the stop after a layer's routing, and the pass waits there | The stop exists: it reads the router's logits and writes picks and weights (`Chunk.routed`, `paging.go:326`). The cost is that the consumer's one worker waits too, and its other sessions with it |
| A bridge gives a stage its expert hosts when they join, not per session | Hosts keep no state, so a session has nothing to set up. Sessions and the ring's planner then see one new thing only: a stage whose experts are not all covered is not live |
| Expert hosts of the stage's own bridge, the nearest first | A round's latency is the whole cost, and the bridge knows round trips. It keeps peering out of the first version |
| A stage that calls answers no calls | A consumer has one engine thread. Two stages waiting in a stop for each other would wait until the timeout |
| A call is cut to fit a link message; one without a link, or a round of more than a few messages, takes the relay | Rows are independent, so cutting is free. 7 rows of the 35B-A3B or 6 of Flash-Next fit 64 KiB raw, and a link sends a message's blocks all at once |
| Calls go raw or deflated, never FP4 | FP4 was fitted to the hidden states between stages. Nothing is known of it on FFN inputs and expert sums |
| A host that does not answer in time: the next host with that expert. None left: the session is lost and replayed | Replay exists. `wire.Fail.Lost` exists too, and nothing sets or reads it yet |
| `-experts` excludes `-gpu-weights` at first | One way to miss at a time. Both together is the first thing on the later list |

Older binaries: a consumer with a set says protocol 2, which an older bridge refuses, and a plain consumer keeps
saying 1. A bridge tells its peers only of stages that are covered and of no expert host, so an older peer routes
through a covered stage as through any consumer.

## 4. Steps

Each step ends in something that runs and is tested. After step 3 a network runs end to end from full model files.

### Step 0. The number, from recordings you have

No engine work. From a routes file (`SPLITMESH_ROUTES`, the RTD2 format of `record.go`, which the research repo's
`routes.py` reads): rank each layer's experts by picks over half of the sessions, and for the other half count, per
decoded token, the layers with a pick outside the top H. That is rounds a token without a bias, for H at a quarter,
half and three quarters of the experts. A bias needs the logits, which step 1 measures.

### Step 1. The engine, in one process (`internal/ggml`)

- `Options` gets the set of each layer's experts to hold and a function the chunk calls for the others.
- Load: stacks of the set's size, as paged stacks are made (`load.go:147`), with the chosen experts copied in
  (`upload`, `load.go:245`, copies the first ones today). One more tensor a layer for a round's answer, next to the
  one for the picks' weights (`load.go:155`).
- Graph: such a layer always routes on the host (`experts`, `moe.go:22`). Its FFN input is kept as an output so the
  stop can read it, and the answer tensor is added to the layer's sum. A layer with no experts of its own builds no
  expert graph.
- Stop (`routed`, `paging.go:326`): after `pickOnHost`, picks in the set get their slot and weight, the others weight 0
  and a place in the round. Read the FFN input, call, write the answer. Nothing loads, so `admit` is skipped.
- `pickRow` stays as it is: its `resident` becomes "in the set", so the bias leans to the stage's own experts.
- `MaxRows` becomes the rows the two tensors are made for (128, the bridge's default pass), not slots over
  experts-per-token.
- Serving: `Chunk.Experts(layer, picks, rows)` runs a small graph over the stacks, on a scheduler of its own so that
  the pass graph the chunk keeps (`c.prev`) stays allocated. A chunk loaded experts-only binds the stacks alone.
- `MoE()` reports the set as `resident`, and rounds, picks called for and time waited. `Steer` takes such a chunk.

Checked by: a chunk with a set plus a second chunk answering its calls gives the whole model's best token, with
logits no further from it than a run in passes of another size is (the bounds of `TestBatch`), on the tiny qwen4exp
and the 35B-A3B; picks here and picks called for add up; a bias of 100 calls nothing; a pick outside the set with
nobody to call fails the pass and leaves the session as it was.

Then the measurement, on the harness of `TestExpertBiasCost`: sets of a quarter, half and three quarters by usage,
biases 0, 0.5 and 1, giving rounds a token and NLL a token. This is the table that says where to stop.

### Step 2. Calls between consumers (`internal/wire`, `internal/consumer`, `cmd/consumer`)

- `wire.Info`: the set (a bit per layer and expert, in the layout of `MoE.Resident`; empty means all), experts-only,
  and the width of an expert's input, which is `Hidden` over the stream count.
- Two frame kinds, call and answer (`frame.go:13`, and the check at `frame.go:103`). The header's position carries
  the call's number and its reserved field the layer. The payload is each row's picks, then the rows.
- Two messages: the bridge tells a stage its expert hosts with their sets, nearest first, and tells an expert host
  the stages it answers. Each replaces the list before.
- `Engine` gets two optional interfaces, as `Router` is one (`engine.go:48`): one takes the function to call from a
  stop, one computes a call.
- A new `experts.go`. Stage side: group the missed picks by the first host that has each, send the calls at once
  (`mesh.Send`, else the relay, by the rule of `edge.go:33`), wait for every answer or a deadline of a few link round
  trips, move a late host's picks to the next host, and fail the pass as lost when none is left. Answers are matched
  by number, so late and doubled ones are dropped. Host side: `deliver` (`consumer.go:333`) hands a call from a
  stage on its list to the worker as a job between passes (`worker.go:27`), and the answer goes back the way the
  call came.
- `upkeep` (`edge.go:57`) keeps the links between a stage and its hosts alive, and warms the relayed ones.
- Flags: `-experts`, `-experts-only`. `-expert-bias` applies with `-experts`; `-gpu-weights` does not.

Checked by, with stand-in engines and no GPU: a round to two hosts at once; a silent host and the next one answering;
no host left and the pass lost; a doubled answer; a call too large for a link; a call from a stranger dropped.

### Step 3. The bridge (`internal/bridge`)

- Registry: expert hosts are kept beside `g.ranges` and never routed through. On every join and drop, each stage with
  a set is given the hosts that complete it: its own bridge's, layers overlapping, nearest first, two for an expert
  where there are two. It hears of them, they of it, and both are asked for a link (`links.go:35`).
- A stage that is not covered is left out of `liveRanges` and `free` (`registry.go:286`), and `problem()` names the
  layers and experts nobody hosts.
- Relay: call and answer frames pass between a stage and its hosts, by a table of those pairs beside `edges`
  (`edges.go:109`). The kind is the frame's second byte, read as `IsWarm` reads it.
- Loss: a host that leaves has its stages covered again; one left uncovered loses its sessions (`lose`,
  `sessions.go:362`). `fromStage` (`bridge.go:316`) ends a session as lost, not failed, when `Fail.Lost` is set.
- Peers: `gossip` (`peers.go:192`) leaves out expert hosts and stages that are not covered.
- Hello: protocol 1 or 2 (`bridge.go:238`). Composition: a chunk group lists its expert hosts and which stages are
  covered.

Checked by, with the echo engine taught to call for a pick a layer: a stage alone leaves the model incomplete with
the right text; a host joins and a session runs; with two hosts one leaves and the session goes on; the last one
leaves and the session is replayed; a peer bridge runs a session through a covered stage.

### Step 4. Files (`internal/gguf`, `cmd/split`, `cmd/pull`, the bridge's downloads)

- `File.Chunk` (`gguf.go:235`) takes a set: each stack is cut to the set's experts and its last dimension rewritten.
  An expert is one run of its stack's bytes, which paging relies on already (`paging.go:262`). A new key holds the
  set, and an experts-only chunk keeps the `*_exps.weight` tensors alone (`Keep`, `gguf.go:204`). The config hash
  skips `splitnet.*`, so it does not change.
- `split` cuts a layer range into a stage's chunk and expert chunks: by a usage file (layer, expert, picks, which is
  what `usage` of `GET /v1/moe` holds) or by count. A consumer reads its set from its chunk, as it reads its range.
- A chunk is named by its range and its set, in the bridge's downloads and `pull -list` (`chunkRange`,
  `registry.go:421`).

Checked by: a cut chunk loads and gives the same logits as the same set taken from the full file; pull fetches one.

### Step 5. What shows, and what is written down

- `GET /v1/moe` and the MoE screen: where each expert is (here, or on which host), rounds a token and the time they
  take. Network screen: expert hosts under their stage. Connect: the commands for both kinds of consumer.
- README (how it works, flags, trust: an expert host sees the FFN inputs of the rows it is called for) and
  `LEFT-OUT.md`.
- Measured: the 35B-A3B on one machine whole, paged, and as a stage with hosts; the same with the delaying proxy
  between them; Flash-Next on rented hosts of one site, against the ring of 2026-11-21.

## 5. For you to decide

| Question | What I would do |
|---|---|
| One site, or anywhere? | One site first: expert hosts of the stage's own bridge, the nearest first. The plan lets a distant host work, and step 1's table says whether it is worth using |
| No host answers: replay, or go on without the pick? | Replay. Going on (the other picks' weights rescaled) never stalls, but the output then depends on who was reachable |
| Sets by recorded usage, or by expert number? | By usage. Number ranges need no file, but with half the experts and 8 or 10 picks a layer almost every layer makes a round |
| Chunk files by set now or later? | Later, as ordered: steps 1 to 3 run from full model files (`-experts`, like `-layers`), and a small machine downloads the whole range until step 4 |

## 6. Left for later

| What | Why not now |
|---|---|
| Paging and calls together | A stage with its file could call first and load behind it, or load when no host answers. Two ways to miss in one stop |
| A set that follows the text without the file | Fetch a called expert's weights into a free slot afterwards. It is paging with the network as its file |
| Stages answering each other's calls | Needs calls answered while a pass waits, or passes cut at their layers so that the worker is free during a round |
| Passes without stops when nothing misses | The stop costs its 0.2 ms a layer either way. Routing in the graph over the stage's own experts, reading the true picks at the end and running again from the first layer that missed would save it, and needs the recurrent state put back |
| Expert hosts of another bridge | The pairs would have to be learned by both bridges, as a session's edges are |
| FP4 for calls, and two hosts asked at once | Both want measuring first |
| Calls of several stages in one pass of a host | A host runs them one by one until a profile says otherwise |
| Rounds per token in the trace | A hop record has no room without a new frame version, as for picks and loads today |

## 7. Not known yet

| What | How it gets known |
|---|---|
| How often a fixed set misses, with and without a bias | Steps 0 and 1 |
| Whether a pass may wait in ggml's eval callback for a network round trip, on Metal and on CUDA | The paging stop reads and writes tensors there, and ggml's scheduler synchronizes the backend before it calls back, as I remember its source. This container has no ggml, so it is the first thing to try in step 1 |
| What reading the FFN input back adds to a stop | Step 1 |
| How far a host's sums are from the stage's own | A host computes a row in a pass of another size than the stage would, and ggml's kernels round by row count (the notes above `models` in `qwen35_test.go`). Expect the difference two pass sizes make |
| A prompt's traffic | A pass of 128 tokens makes a round in nearly every layer, for the rows that miss, through the relay. Step 2 counts the bytes |
| Whether one hot set suits every text | Step 0, by ranking on some sessions and counting on others |
