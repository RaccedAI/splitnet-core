# Plan: a draft model for Qwen3.8-Flash-Next

Fine-tune Qwen3.5-0.8B so that it predicts what Qwen3.8-Flash-Next (the 180B model the mesh serves) will write next,
measure what that buys against running without a draft, and bring the data and the model home before the rented
machines are destroyed.

Written 2026-11-24. Nothing here has run on the real models. What was checked while writing is in
[section 10](#10-what-was-checked-while-writing), and every number that is an assumption is marked as one.

## 1. The short version

- **The pair fits.** The target is `Qwen/Qwen3.8-Flash-Next`, in the Q4_K_M GGUF the mesh already serves (119.6 GB).
  The draft starts from `Qwen/Qwen3.5-0.8B` (Apache-2.0). Both use the same 248,320 token ids, so the draft needs no
  tokenizer work: it reads the target's ids and predicts the target's ids.
- **Method.** On one rented multi-GPU machine, llama.cpp runs the target over about 50,000 prompts and records, for
  every token it writes, its 40 most likely next tokens with their probabilities. The 0.8B is then trained to
  reproduce those probabilities, and exported as GGUF.
- **What "better draft" means here.** The mesh's head draws each token from the request's seed and the step number
  alone. A drafted token can therefore be accepted exactly when it equals the token the head draws, and a run with a
  draft writes the same text as a run without one. The number to raise is **tokens per ring pass**.
- **Measurement, three levels.** (1) Replay: tokens per pass, computed exactly from recorded target text, for the
  stock 0.8B and the tuned one. (2) llama.cpp on one machine, with and without the draft: real tokens per second.
  (3) The mesh: replayed acceptance combined with pass times measured on the real ring.
- **Expect level 2 to show a slowdown.** On one machine llama.cpp is currently slower with a draft on this model
  family, whatever the draft's quality ([issue #32776](https://github.com/ggml-org/llama.cpp/issues/32776): 0.41 to
  0.60 of the no-draft speed with 52 to 56% of the drafted tokens accepted). A token of the mesh's ring costs
  91.8 ms, of which about 69 ms is links between machines. That part is paid once per pass, however many tokens the
  pass checks, and that is where a draft pays.
- **Pilot first.** A pilot of 2M recorded tokens costs about a day and $20 to $40 and ends in a go/no-go gate.
  The full run (20M tokens by default) is about two more days and brings the total to roughly $80 to $175, under
  the assumptions of section 5.5.
- **A day can be bought back.** NVIDIA's cloud does not make this cheaper: its free catalog does not host the
  target, and its GPU rental is not below vast.ai's. But the engine inside NVIDIA's container for this model, vLLM,
  writes rollouts several times faster than llama.cpp. Used for the train shards only, behind a check that its FP8
  labels serve as well as Q4_K_M ones, it ends the run after about 24 machine-hours instead of 44, for about the
  same money (section 5.6).
- **Nothing is lost at cleanup.** A trusted machine pulls the run directory from the rented machines every 15
  minutes. Before anything is destroyed, `collect.sh verify` compares every file with the manifest's checksums.
  The new repository destroys only the instances it labelled. `./vast.sh cleanup` of this repository destroys every
  instance on the account, mesh consumers included.

```mermaid
flowchart LR
  P["Prompt manifest<br/>50k prompts, hashed"] --> T
  subgraph teacher["Teacher machine"]
    T["llama-server<br/>Flash-Next Q4_K_M"] --> R["Rollouts<br/>ids + top-40 log-probs"]
    B["Level 2<br/>draft against no draft"]
  end
  subgraph trainer["Trainer machine"]
    F["Fine-tune the 0.8B<br/>KL + TVD on the top 40"] --> X["Export GGUF<br/>bf16, Q8_0, Q4_K_M"]
    F --> Y["Level 1 replay<br/>tokens per pass"]
  end
  subgraph mesh["The mesh"]
    M["Pass times and<br/>draft step time"]
  end
  R --> F
  X --> B
  X --> M
  Y --> J["Level 3 projection"]
  M --> J
  B --> C["Collect and verify"]
  J --> C
  C --> D["Destroy labelled instances"]
```

## 2. Facts the plan rests on

| Fact | Value | Source |
|---|---|---|
| "Qwen 3.8 180B" | `Qwen/Qwen3.8-Flash-Next`: 125B language model with 6B active per token (512 experts, 10 routed + 1 shared), a 51B n-gram embedding and a 4B MTP block. 48 layers (36 Gated DeltaNet, 12 sparse attention), hidden size 2560, architecture `qwen4exp` | [model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |
| The file the mesh serves | `bartowski/Qwen3.8-Flash-Next-GGUF`, folder `Qwen3.8-Flash-Next-Q4_K_M/`: four shards, 119.6 GB, made with llama.cpp b10665 | [GGUF repo](https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF), `vast.sh` |
| Draft base | `Qwen/Qwen3.5-0.8B`: 24 layers (18 Gated DeltaNet, 6 attention), hidden size 1024, tied embeddings, Apache-2.0. GGUF sizes: bf16 1.56 GB, Q8_0 0.84 GB, Q4_K_M 0.58 GB | [model card](https://huggingface.co/Qwen/Qwen3.5-0.8B), [GGUF repo](https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF) |
| Vocabulary | 248,320 ids in both. The 33 added tokens have the same ids (248044 to 248076). The two `tokenizer.json` files differ in the pre-tokenizer (`\p{M}`), which changes how text becomes ids, not what an id means | both `config.json` and `tokenizer_config.json`, `internal/tok/pretok.go` |
| The mesh's sampler | The draw of step k depends on (seed, k) alone. Server defaults for Flash-Next come from its `generation_config.json`: temperature 1.0, top_p 0.95, top_k 20. Thinking is off unless asked, `max_tokens` 1024 | `internal/sample`, `internal/server/server.go`, README |
| The mesh's ring | Flash-Next on four V100s in four countries: 91.8 ms per token, 23 ms of it compute | `docs/LEFT-OUT.md` |
| llama.cpp speculation | `--spec-type draft-simple -md <gguf> --spec-draft-n-max N` (default 3), `--spec-type draft-mtp` for the target's own MTP head. `/metrics` counts drafted and accepted tokens, also per draft position. Newest release b12675 (2026-11-24) | [speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md), [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) |
| llama.cpp on hybrid models | Open issue, 2026-11-22: with the stock 0.8B drafting three tokens a pass for Qwen3.5-4B and 9B, 52 to 56% of the drafted tokens are accepted and the server runs at 0.41 to 0.60 of the no-draft speed. A non-hybrid control loses 10 to 18%. Rolling back Gated DeltaNet state is done by checkpoint and restore | [issue #32776](https://github.com/ggml-org/llama.cpp/issues/32776), [PR #19493](https://github.com/ggml-org/llama.cpp/pull/19493) |
| vast.ai billing | Storage is billed while an instance exists, stopped or not. Destroying removes everything. At zero credit instances stop, and without a payment method they are scheduled for deletion | [pricing](https://docs.vast.ai/documentation/instances/pricing) |
| vast.ai copy | `vastai copy C.<id>:/path local:/path` uses rsync. Do not copy to `/root` or `/` | [copy reference](https://docs.vast.ai/cli/reference/copy.md) |
| NVIDIA's offer | The hosted API catalog does not list Flash-Next (its Qwen language models are Qwen2.5-Coder-32B, Qwen3-Next-80B and QwQ-32B). The self-hosted container `vllm-model-free-nim:2.1.4-qwen3.8-flash-next` runs vLLM, with a tuned FP8 recipe for two H200 or two B200 GPUs. It is free for development under the Developer Program, on up to 16 GPUs | [hosted LLM list](https://docs.api.nvidia.com/nim/reference/llm-apis), [NIM guide](https://docs.nvidia.com/nim/large-language-models/2.1.4/get-started/advanced/get-started-qwen3.8-flash-next), [NIM FAQ](https://docs.api.nvidia.com/nim/docs/product) |
| vLLM with this model | Needs vLLM 0.30 or later. The FP8 weights are 172.78 GiB, and the n-gram table can stay in 51 GB of host RAM. The recipe reports 1,282 to 1,831 output tokens/s at 32 concurrent requests on one to eight MI355X GPUs. `--max-logprobs` lifts the cap of 20, `--logprobs-mode raw_logprobs` (the default) reports values before temperature and truncation, and `--return-tokens-as-token-ids` gives ids | [recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next), [server docs](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/), [CLI](https://docs.vllm.ai/en/latest/cli/serve.html) |
| Licences | Target: Qwen Community License 1.0, gated repo. It states no restriction on training with the model's outputs. A "Model as a Service or AI Work Assistant business" needs a separate licence for commercial use of the software or derivative works. Draft base: Apache-2.0 | [LICENSE](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) |

## 3. What a draft does in the mesh, and what to optimise

Today one frame is under way per session and each ring trip yields one token. With a draft next to the head
(`docs/LEFT-OUT.md`, section 3), the head would draw token *n*, let the draft propose the next γ tokens, and send
all γ+1 round the ring as one pass. With the logits of every row back, the head draws step *n*+1 as it always does
and compares it with the first proposal, then step *n*+2 with the second, and stops at the first disagreement. A
pass yields *a*+1 tokens, where *a* is the number of leading proposals that matched.

Two consequences shape this plan.

**The output does not change.** Every token is still the head's own draw from (seed, step). A session with a draft
replays to the same tokens as one without, so the property that a network's work can be run again and checked holds.

**Only the target's own text matters.** A proposal counts only while all proposals before it matched, and then the
draft's context is exactly the text the target writes. So the right training data is text the target wrote, with the
target's probabilities at each position, and acceptance can be computed offline from such text without the target
running. This is why the plan does not use the draft's own generations as training data, which the best-known recipe
for draft distillation does ([DistillSpec](https://arxiv.org/abs/2310.08461)).

**The number to raise** is τ(γ), the mean tokens per pass with γ proposals. The mesh's time per token is then

```
with a draft:   ( T_ring(γ+1) + γ · t_draft + t_rollback ) / τ(γ)
without:          T_ring(1)                                            = 91.8 ms today
```

`T_ring(k)` is the time of a pass of k tokens round the ring, and `t_draft` one step of the draft on the head's GPU.
Both can be measured on the mesh as it is (section 8.3).

**Four ways to accept**, all reported by the replay:

| Rule | Target draws | Draft proposes | Accepted when | Needs in the mesh |
|---|---|---|---|---|
| G | greedy (temperature 0) | its top token | the two top tokens are equal | nothing new |
| A | `Pick(seed, step)` | its top token | the draw equals the draft's top token; probability p′(argmax q) | nothing new |
| B | `Pick(seed, step)` | `Pick` on its own candidates with the same (seed, step) | the two draws are equal | the draft is told seed and step |
| C | Gumbel-max, noise from (seed, step, token id) | the same, on its own candidates | the two draws are equal; probability at least (1−TVD)/(1+TVD) | a new `Pick` (same seed, other tokens than today) |

p′ and q′ are the target's and the draft's distributions after top_k, temperature and top_p. Under rule A no draft
can be accepted more often than the target's own top probability, which at temperature 1.0 is often far from 1. Rule C
removes that ceiling ([Daliri, Musco, Suresh](https://arxiv.org/abs/2408.07978)). On a toy pair of models at the
mesh's default sampler, γ = 4 gave 1.7 tokens per pass under A, 1.9 under B and 3.1 under C. That is a toy, so it
only says the comparison is worth making on the real pair.

## 4. Code: the new repository

Working name `splitmesh-draft`. It owns the code, the configs, the reports, the manifests of every run and the
draft model's released files. Raw data stays out of git (section 9).

```
splitmesh-draft/
  README.md  MODEL_CARD.md
  versions.env              llama.cpp tag, image, every model and dataset repo with its revision
  pyproject.toml  uv.lock   pinned Python dependencies
  configs/
    prompts.yaml            sources, weights, splits, licences
    run.pilot.yaml  run.full.yaml     token budgets, profiles, K, parallel slots
    train.yaml              loss mix, optimiser, schedule
    bench.yaml              arms, draft lengths, prompts of level 2
  draftkit/
    vocab.py                token tables of two GGUFs, id for id; HF tokenizer against GGUF
    prompts.py              builds the prompt manifest, deterministic and hashed
    render.py               messages to ids with the target's chat template and tokenizer
    teacher.py              async llama-server client: rollouts with top-K log-probs into shards
    shards.py               Parquet schema, writer, reader, manifest with sha256
    sampler.py              port of internal/sample (TopK, Pick, Go's PCG), and the coupled draws
    replay.py               tokens per pass under rules G, A, B, C, exact
    losses.py               KL and TVD on top-K plus tail
    train.py                the fine-tune loop, checkpoints, replay on a subset during training
    export.py               checkpoint to GGUF bf16, Q8_0, Q4_K_M, with the target's tokenizer files
    bench.py                level 2: the same requests against servers started with and without a draft
    meshtrace.py            reads T_ring(k) and draft step times from the mesh's trace chunks
    project.py              level 3: replayed acceptance and measured times to tokens per second
    report.py               tables and charts into reports/<run>/
  infra/
    vast.sh                 rent, list, ssh, destroy, by label only (the REST calls of splitmeshai/vast.sh)
    bootstrap_teacher.sh  bootstrap_trainer.sh
    sync_pull.sh            the trusted machine pulls the run directory, every 15 minutes
    collect.sh              final pull, verification against the manifest, then "safe to destroy"
  tests/                    sampler against Go vectors, replay against a brute-force loop, losses, shards
  runs/                     gitignored; one directory per run, pulled from the machines
  reports/                  committed: one report per run
```

Roughly 2,000 lines of Python and 300 of shell. Every step is resumable and addressed by shard, so it survives a
lost instance and can be spread over several teacher machines (machine *i* of *N* takes the shards with index mod
*N* = *i*).

### 4.1 Prompts (`prompts.py`, `render.py`)

The manifest is one JSON line per rollout: source, row id, messages, profile, seed, split. It is built once from
pinned dataset revisions with a fixed seed, and its sha256 names the run.

| Share | Kind | Candidate sources (confirm each licence when pinning) |
|---|---|---|
| 35% | chat and instructions | `HuggingFaceH4/ultrachat_200k`, `OpenAssistant/oasst2`, `databricks/databricks-dolly-15k` |
| 20% | code | `ise-uiuc/Magicoder-OSS-Instruct-75K` |
| 15% | reasoning and maths | `openai/gsm8k` (train split) |
| 10% | other languages | `CohereLabs/aya_dataset` |
| 10% | long inputs | `abisee/cnn_dailymail` articles with a summarise or question instruction |
| 10% | your own prompts | `prompts/own/*.jsonl`. The web UI keeps chats in the browser only, so this is a manual export |

Splits: `train`; `eval`, 600 prompts of the same sources that training never sees; `transfer`, 200 prompts of one
source left out of training altogether (default: the long-input source), which shows whether the draft learned the
target or the prompts.

Prompts are rendered with the chat template and tokenizer files of the mesh's own model dir
(`models/Qwen3.8-Flash-Next-Q4_K_M/`), so the ids are the ones the mesh's server sends. The server receives ids,
never text.

Profiles (the sampler settings a rollout is drawn with; none uses a presence penalty, since the mesh has none):

| Profile | Thinking | temperature / top_p / top_k | Train share | Eval prompts |
|---|---|---|---|---|
| `mesh-default` | off | 1.0 / 0.95 / 20 | 60% | all 800 |
| `thinking` | on, effort mixed | 1.0 / 0.95 / 20 | 20% | 300 |
| `greedy` | off | temperature 0 | 10% | all 800 |
| `card-instruct` | off | 0.7 / 0.80 / 20 | 10% | 300 |

The profile only decides which text gets written. The recorded probabilities are always the raw ones.

### 4.2 Rollouts (`teacher.py`, `shards.py`)

One request per rollout to llama-server's `/completion`, as many in flight as the server has slots (the prompt's
ids are cut short here):

```json
{"prompt": [248045, 8948, 198], "n_predict": 1024, "n_probs": 40, "return_tokens": true,
 "cache_prompt": false, "samplers": ["top_k", "temperature", "top_p"], "top_k": 20, "temperature": 1.0,
 "top_p": 0.95, "min_p": 0, "repeat_penalty": 1.0, "presence_penalty": 0, "seed": 81723}
```

`samplers` puts temperature before top_p, the order of the mesh's `Pick`. `n_probs` returns, per written token, the
top 40 ids with their log-probabilities. Without `post_sampling_probs`, which this never sets, they should be a
plain softmax over the raw logits: the server's README implies that without saying it. The greedy profile sends
temperature −1, for which the README says probabilities are still computed.

The recorder refuses a response unless the ids of `tokens` and of the probability list agree, the log-probs are in
descending order and their probabilities sum to at most 1. On the first 20 prompts it also checks that the recorded
log-probs do not move when the temperature changes, which settles the point the README leaves open.

A shard is one Parquet file (zstd) of about 500 rollouts:

| Column | Type | Meaning |
|---|---|---|
| `sample_id`, `split`, `source`, `profile`, `seed` | string, int64 | from the manifest |
| `prompt_ids` | list&lt;int32&gt; | what the server was sent |
| `gen_ids`, `gen_logp` | list&lt;int32&gt;, list&lt;float32&gt; | the T tokens the target wrote, and the log-probability of each |
| `top_ids`, `top_logp` | list&lt;int32&gt;, list&lt;float32&gt; | T × 40, row-major, descending probability |
| `stop`, `ms`, `server_build` | string, float32, string | `eos` or `limit`, wall time, llama.cpp tag |

About 320 bytes per token before compression: 20M tokens are some 6 GB.

### 4.3 The loss (`losses.py`) and the fine-tune (`train.py`)

The teacher gives 40 probabilities per position. The rest of its mass is one "tail" bucket, and the student's mass
outside those 40 ids is the matching bucket. KL and TVD computed this way never exceed the full-vocabulary values.

```python
def kd_loss(logits, top_ids, top_logp, w_kl=0.5, w_tv=0.5, w_ce=0.0):
    """logits [N, V]: the student at the N positions that predict a recorded token.
    top_ids, top_logp [N, K]: the teacher's top K at those positions, descending."""
    logq = F.log_softmax(logits.float(), dim=-1)        # float32: bf16 is too coarse over 248,320 logits
    lq = logq.gather(-1, top_ids)                       # student log-probs on the teacher's top K
    lp = top_logp.float()
    p, q = lp.exp(), lq.exp()
    p_tail = (1 - p.sum(-1)).clamp_min(1e-6)
    q_tail = (1 - q.sum(-1)).clamp_min(1e-6)
    kl = (p * (lp - lq)).sum(-1) + p_tail * (p_tail.log() - q_tail.log())
    tv = 0.5 * ((p - q).abs().sum(-1) + (p_tail - q_tail).abs())
    ce = -lq[:, 0]                                      # the teacher's most likely token
    return (w_kl * kl + w_tv * tv + w_ce * ce).mean()
```

- **Model.** The text model of `Qwen/Qwen3.5-0.8B` (`Qwen3_5ForCausalLM` through `AutoModelForCausalLM`), all
  weights trained, no adapter. The vision tower is not loaded. One community card puts native support at
  transformers 5.9 or later; the rehearsal pins the version that works.
- **Input.** `prompt_ids + gen_ids[:-1]`. The loss is taken only at the positions that predict a recorded token.
  The output layer is applied to the hidden states of those positions alone: a full logits tensor for 32,000 tokens
  of this vocabulary would be 32 GB.
- **Starting values.** AdamW, learning rate 2e-5 with cosine decay and 200 warm-up steps, weight decay 0.01, bf16
  autocast, gradient clipping at 1.0, sequences cut at 2,048 tokens, 4,096 loss positions per micro-batch and 8
  micro-batches per step, 3 epochs. A checkpoint per half epoch.
- **Sweep on the pilot data.** KL alone, TVD alone, half and half, half and half plus 0.2 of the cross-entropy on
  the teacher's top token, each at 2e-5; then the best of them at 1e-5 and 5e-5. Published work finds that the best
  divergence depends on the task and on how tokens are drawn, so this is measured and not chosen in advance.
- **Selection.** The checkpoint and the configuration with the highest primary score: τ(4) on `eval`, averaged
  over rule G on `greedy` and rule A on `mesh-default`, the two rules that need nothing new in the mesh. Every
  checkpoint is kept, so choosing again by rule C later costs minutes.
- **Learning curve.** The winning configuration is also trained on 12.5, 25 and 50% of the pilot data. The slope
  decides the size of the full run (gate G3).

### 4.4 Replay (`sampler.py`, `replay.py`)

For every recorded rollout the draft runs once over `prompt_ids + gen_ids`, which gives its distribution at every
position of the target's text. From that and the recorded top 40:

- **Rules G and A** are a comparison per position: is the draft's top token the token the target wrote? The passes
  a speculative run needs follow by walking the text: count leading matches up to γ, advance by that plus one,
  repeat. This is exact.
- **Rules B and C** give, per position, the probability that the draft's coupled draw is the token the target wrote,
  in closed form (B: the overlap of the two tokens' intervals in the two cumulative distributions, over the
  target's interval; C: 1 / Σⱼ max(p′ⱼ/p′ᵧ, q′ⱼ/q′ᵧ), over p′ᵧ). The expected passes follow from a backward pass
  over the positions. This is exact in expectation.

The candidate sets are those of the mesh's sampler: top 20 by logit, softmax with the temperature, cut to the top_p
mass. Forty recorded log-probs cover that for any top_k up to 40.

Outputs per draft, profile, rule and γ from 1 to 16: τ(γ), the share of passes with at least *j* accepted, the
accepted share by position in the draft, all by source and split. Each comes with a 95% interval from resampling
rollouts.

`sampler.py` is a port of `internal/sample`. Its test compares it with vectors printed by the Go package itself.
The port in the appendix passed that test on 4,000 vectors.

### 4.5 Export (`export.py`)

1. Save the checkpoint with the **target's** `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`,
   so that no tool tokenizes text for the draft with the 0.8B's pre-tokenizer.
2. `convert_hf_to_gguf.py --outtype bf16` from the pinned llama.cpp, then `llama-quantize` to Q8_0 and Q4_K_M.
3. Checks: the token table equals the target's id for id; llama-server starts with the target and
   `--spec-type draft-simple -md <draft>`; `llama-perplexity --kl-divergence` of each quantisation against bf16 on
   10,000 tokens of eval text (its "same top p" is the top-token agreement; the logits file it needs is about
   0.5 MB per token).
4. In splitmeshai: `bin/consumer -model <draft dir>` loads it, and its logits match llama.cpp's on references made
   the way `internal/ggml/qwen35_test.go` describes. The engine reads both tensor layouts the converter may write
   (`attn_qkv_gate` and `ssm_beta_alpha`, or the unmerged ones).

## 5. Infra preparation

### 5.1 Before renting

| Item | Why |
|---|---|
| vast.ai balance of at least twice the run's estimate, or auto-billing | At zero credit instances stop; without a payment method they are scheduled for deletion |
| vast.ai API key and an SSH key pair on the trusted machine only | `infra/vast.sh` attaches the public key to each instance, as `vast.sh` does here |
| A read-only Hugging Face token | Only if a pinned dataset is gated. The GGUF repos are public, and the tokenizer and template come from the mesh's model dir |
| The trusted machine | Your laptop or the bridge host. It holds the keys, runs `sync_pull.sh` and receives everything. No rented machine gets a credential that can write anywhere |
| `versions.env` filled in | llama.cpp tag (b12675 or newer; the MTP files need b11564), image, the revision hash of every model and dataset repo |
| A decision on your own prompts | They go to machines owned by third parties. Leave the 10% out, or rent only datacenter hosts |
| Credit forms sent (section 5.7) | The programmes that fit take days to answer, and most are for new customers only |

### 5.2 Machines

| Role | What it does | Offer filter | Third-party price snapshot, Nov 2026 |
|---|---|---|---|
| teacher | llama-server with the target: rollouts, then level 2 | 2 to 4 GPUs, at least 46 GB each and 150 GB together; 120 GB RAM; 400 GB NVMe; 500 Mbit/s down, 200 up; at most $0.01 per GB either way; reliability above 0.98; on-demand; rentable for 4 days | 2 × A100 80 GB: $1.70 to $2.90/h (two trackers disagree). 2 × H100: about $3.90/h |
| trainer | the pilot's sweep, learning curve and replay | 1 GPU of 24 GB or more (48 GB halves the time); 48 GB RAM; 120 GB disk | RTX 4090: about $0.50/h at the median |
| rehearsal | the whole pipeline at 1% with a small stand-in target | 1 GPU of 24 GB, or your Mac | as the trainer |

The final training does not run on the trainer. Once the rollouts are written the teacher's GPUs are free, and it
must stay rented for level 2 anyway, so it trains the final model itself.

By the file's layout, about 85 GB of the target goes to the GPUs: the 35 GB n-gram table stays in the file and is
read on demand, as `internal/ggml/qwen4exp.go` notes of llama.cpp. So the teacher needs RAM for the page cache and
a fast disk. Prices are set by hosts and move: `infra/vast.sh rent` prints the live price and the run's estimate,
and asks before it rents.

```sh
Q='num_gpus>=2 num_gpus<=4 gpu_ram>=46 gpu_total_ram>=150 cpu_ram>=120 disk_space>=400 inet_down>=500 inet_up>=200'
Q="$Q inet_down_cost<=0.01 inet_up_cost<=0.01 reliability>0.98 cuda_vers>=12.4 duration>=4 rentable=true"
vastai search offers "$Q" -t on-demand --storage 400 -o 'dph'
```

`infra/vast.sh` takes its REST calls from `vast.sh` of this repository, which ran on vast.ai on 2026-11-21. It
differs in three ways: the offer filters above, a label `draft-<run>-<role>` on every instance, and a `destroy`
that removes only instances whose label starts with `draft-<run>-`.

```sh
infra/vast.sh rent teacher $RUN    # shows the offer, its price and the run's estimate, asks, rents, attaches the key
infra/vast.sh rent trainer $RUN
infra/vast.sh list $RUN            # id, role, GPU, price, ssh command
```

### 5.3 What the bootstraps do

`bootstrap_teacher.sh`: build llama.cpp at the pinned tag with `-DGGML_CUDA=ON` (targets `llama-server`,
`llama-quantize`, `llama-perplexity`); create the Python environment; download the four Q4_K_M shards at the pinned
revision and record their sha256; download the stock 0.8B GGUFs and the target's MTP file
(`mtp-Qwen3.8-Flash-Next-Q8_0.gguf`, 4.14 GB) for level 2; print `llama-server --help` into the run directory.

```sh
llama-server -m models/target/Qwen3.8-Flash-Next-Q4_K_M/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00004.gguf \
  -ngl all -sm layer -np "$NP" -c $((NP * 4096)) --metrics --host 127.0.0.1 --port 8080
```

`bootstrap_trainer.sh`: the Python environment with torch and the pinned transformers, the base model, the mesh's
tokenizer and template files, and llama.cpp built for CPU (for the converter and `llama-quantize`). It runs on the
trainer, and again on the teacher machine before stage 5.

Everything a run writes goes under `/workspace/run/` on each machine. That one directory is what gets pulled.

### 5.4 Sync during the run

`sync_pull.sh` runs on the trusted machine from a timer:

```sh
rsync -a --partial -e "ssh -p $PORT -i $KEY" root@$HOST:/workspace/run/ runs/$RUN/$ROLE/
```

Data moves between the two rented machines the same way, through the trusted machine or with
`vastai copy C.<teacher>:/workspace/run/rollouts C.<trainer>:/workspace/run/rollouts`. A machine that dies takes
at most 15 minutes of work with it, and a new one resumes from the shards already pulled.

### 5.5 Budget

Every figure below is an assumption until stage 2 measures the first one.

| Quantity | Assumed | Replaced by |
|---|---|---|
| Teacher throughput, all slots together | 200 tokens/s (plausible range 100 to 400) | calibration, stage 2 |
| Training throughput on a 24 GB GPU | 5,000 to 20,000 tokens/s | rehearsal, stage 1 |
| Tokens per rollout | 400 on average, 1,024 at most | the pilot |

| Part | Machine-hours | Cost at $1.70 to $3.90/h (teacher), $0.50/h (trainer) |
|---|---|---|
| Rehearsal | 3 h on a 24 GB GPU | $2 |
| Bring-up and calibration | 3 h teacher | $5 to $12 |
| Eval rollouts (0.9M tokens) and pilot (2M) | 4 h teacher | $7 to $16 |
| Pilot sweep, learning curve, replay | 8 h trainer | $4 |
| Full rollouts (18M more tokens) | 25 h teacher | $43 to $98 |
| Final training and export, on the teacher machine | 5 h teacher | $9 to $20 |
| Level 2 | 3 h teacher | $5 to $12 |
| Mesh measurements for level 3 | 2 h of four V100s | $2 |
| Disk and traffic | 400 GB for 3 days, 125 GB down, 25 GB up | $5 to $10 |
| **Pilot only** (the first four rows, the mesh row, a day of disk) | about 1 day | **about $20 to $40** |
| **Everything** | about 3 days | **about $80 to $175** |

The full rollouts are the row that moves: at 100 tokens/s they take 50 hours, at 400 tokens/s 13, which puts the
total anywhere from $60 to $275. Two teacher machines halve the wall clock for the same money.

While the trainer sweeps, the teacher is rented and has nothing to do. By default it keeps writing train shards,
which are the start of stage 4 if G3 passes. If G3 fails, those hours (six in section 6's schedule, $10 to $23)
come on top of the pilot figure. Stopping the instance instead saves them and risks losing the machine: a stopped
instance keeps its disk, not its GPUs.

### 5.6 Buying time: a faster teacher

Can NVIDIA's cloud make this cheaper or faster? What it offers for this model, as of 2026-11-24:

| Offer | What it is | Use here |
|---|---|---|
| Hosted API catalog | Free endpoints for prototyping. Flash-Next is not among them | None. There is no free teacher |
| NIM container | vLLM with a tuned FP8 recipe for two H200 or two B200 GPUs, free for development | The engine is the useful part, and vLLM installs with pip on any rented machine |
| Brev, DGX Cloud Lepton | GPU instances resold from partner clouds. Their prices could not be read. Trackers put such clouds at roughly $3 to $6 per H100 or H200 hour, against $1.70 to $3.00 per H100 on vast.ai | A place to rent two H200s on a day vast.ai has none |
| Inception | A startup programme with cloud credits, amounts not stated. It excludes consultancies, crypto-related companies and cloud providers | It would cover the run if you qualify. Approval is not instant |

So the bill does not come down through NVIDIA. The hours do, through the engine.

**Why the engine matters.** llama.cpp decodes a handful of sequences side by side, and this plan assumes 200
tokens/s from it. vLLM batches hundreds. For this model its recipe reports 1,282 to 1,831 output tokens/s at 32
concurrent requests on one to eight MI355X GPUs, and NVIDIA reports above 16,000 per GPU on GB300 with TensorRT-LLM.
vLLM also returns what the recorder needs: up to 40 log-probs per token, taken before temperature and truncation,
and tokens as ids.

**What it does not serve** is the Q4_K_M file: the recipe and NVIDIA's container run the FP8 weights. So its
labels are not exactly those of the model the mesh serves. Two rules keep that honest.

1. vLLM writes train shards only. The eval and transfer rollouts and all of level 2 stay on llama.cpp with the
   Q4_K_M file, so every result is still measured against the served model.
2. A label check decides. The pilot is written twice: 2M tokens by vLLM and 1M by llama.cpp. The winning
   configuration is trained once on 1M tokens of each. If the draft trained on FP8 labels is within 1% of the other
   in the primary score, on the Q4_K_M eval set, the full run uses vLLM's shards. If not, stage 4 runs as planned.

The two quantisations differ by little next to the distance between a 0.8B draft and its target, so the check is
expected to pass. It costs about an hour, which is cheap enough not to assume.

**The fast path** rents a second teacher at stage 2: two H200 or two B200, 300 GB of disk, 96 GB of RAM, vLLM 0.30
or later.

```sh
vllm serve Qwen/Qwen3.8-Flash-Next-FP8 --tensor-parallel-size 2 --enable-expert-parallel \
  --engram-config '{"cpu_offload":true}' --max-num-seqs 128 --max-model-len 8192 --generation-config vllm \
  --max-logprobs 40 --return-tokens-as-token-ids --host 127.0.0.1 --port 8000
```

`teacher.py` gets a second backend for `/v1/completions`: the prompt as ids, `"logprobs": 40`, `"top_k": 20`, the
profile's temperature and top_p, a seed. The recorded log-probs are raw either way, so a difference between the
two engines' sampler order could only change which text gets written. The shards keep their columns and gain one,
`teacher` (`q4_k_m` or `fp8`).

Its part of G2: at least 600 tokens/s with 40 log-probs per token, prompts accepted as ids, ids returned, and
log-probs that do not move with temperature. Near 500 it writes no more tokens per dollar than llama.cpp at 200,
so 600 leaves a margin. If this part of G2 fails, destroy the machine and continue as planned, two hours of rental
poorer.

The target's MTP head can speed the teacher up further:

```sh
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

Use it only if the recorded log-probs are the same with and without it.

Its schedule, in hours from the first rental. Both teachers come up from hour 3. vLLM has written the pilot by 5.6
and the 18M train tokens by 10.6, and is destroyed. llama.cpp has written the eval rollouts and its 1M pilot tokens
by 8.7, and is destroyed. The sweep and the label check end at 15, which is G3. The trainer runs the final training
from 15 to 20. A llama.cpp teacher is rented again at 17 for level 2, which runs from 20 to 23. Collection ends at
24.

| Stage 4 written by | The run ends after | Cost | Spent before G3 decides | New risk |
|---|---|---|---|---|
| one llama.cpp teacher (sections 5.5 and 6) | 44 h | $80 to $175 | $10 to $23 | none |
| four llama.cpp teachers, three of them rented at G3 | 32 h | $100 to $215 | $10 to $23 | none |
| a vLLM teacher at 1,000 tokens/s, at $4 to $10/h | 24 h | $65 to $140 | $20 to $50 | FP8 labels, behind the label check |

At 500 tokens/s the last row costs $90 to $200 and ends after 25 hours. At 2,000 it costs $55 to $115. With vLLM
the sweep on the trainer becomes the longest step: three trainer GPUs instead of one cut it from 9 hours to 3 for
about $5, and the run then ends after about 20.

**What does lower the bill** is vast.ai's interruptible rental for the long stage of the one-teacher schedule:
often half the on-demand price. An outbid instance is paused with its disk intact, the shards resume, and the pulls
have already copied what was written. It trades hours for dollars, so it does not suit the fast path.

### 5.7 Credits

Read on the providers' own pages on 2026-11-24. The run costs $65 to $175, so a programme is worth its form only
if it needs no move to another provider, or if you will use what is left over.

| Programme | What it gives | Who can get it | For this run |
|---|---|---|---|
| vast.ai Startup Program | Credits that match your verified spend, dollar for dollar. Its examples go to $2,500. "No upfront giveaways. No free trials" | Startups already running workloads. A form; criteria and review time are not stated | The first to apply for. Nothing in the plan changes, and what this run and the mesh's consumers cost comes back as credit |
| RunPod startup programme, Starter | $1,000, valid one year | Raised under $1M. A live website, a company email on its own domain, LinkedIn, an AI product with real GPU workloads. Not yet a RunPod customer | Would pay for the whole run. Pods have SSH, and prices are close to vast.ai's (A100 80 GB $1.19 to $2.19, H200 $3.59 to $5.29 per GPU-hour). `infra/vast.sh` needs a RunPod twin |
| Modal, Starter plan | $30 every month, no application. GPUs need a payment method on file | Anyone | Two H200s cost about $11 an hour there with CPU and memory, so $30 buys the 2.6 hours of section 5.6's vLLM trial. It runs functions, not SSH sessions, so the trial needs a small wrapper |
| AWS Activate, Founders | $1,000, for some up to $5,000. An answer in 5 to 10 business days | Self-funded, before Series B, founded within 10 years | Enough money, but a new account's GPU quota is 0 and list prices are several times vast.ai's. Worth it only if you want AWS credits anyway |
| Microsoft for Startups | $200 on identity verification, $5,000 once the company is verified as a legal entity | A registered company | The same: GPU capacity is "subject to availability" and quota comes by request |
| Lightning AI | 30 credits: 5 at sign-up, 25 more with a card | Anyone | One GPU per session, and 4-hour sessions on large GPUs. The trainer at most |

Looked at and not useful here:

- **The big clouds' free trials.** Google's $300 cannot buy GPUs or request quota until the account is upgraded. AWS
  gives up to $200 and Azure $200, with the same quota wall.
- **Nebius.** Its $5,000 and $50,000 offers need $5M or more raised from approved investors, and its sign-up
  credits are for its token API, not for GPUs.
- **What NVIDIA Inception unlocks** (a third-party guide lists $1,000 at Lambda). Inception excludes crypto-related
  companies and consultancies.
- **AMD's developer programme.** 100 free hours, on single Radeon GPUs of its China site.
- **Grants for researchers**: Modal up to $10,000, Lambda up to $5,000, RunPod case by case. Third-party guides
  also list EuroHPC for companies in the EU. All need a lab or an EU company behind the application.
- **The vendor's hosted API** (`qwen3.8-flash`, $0.47 per million output tokens). It returns at most 5 candidates
  per token, and not for this model, so it cannot stand in for the teacher at any price.

## 6. Execution

| Stage | Where | What | Leaves when |
|---|---|---|---|
| 0 | your machine | Write the code. Unit tests on tiny models. Build and hash the prompt manifest. Compare the token tables of the two GGUFs | **G0** |
| 1 | rehearsal GPU | The whole pipeline at 1% with Qwen3.5-4B as the target: rollouts, training, export, replay, level 2, sync, collect, destroy | **G1** |
| 2 | teacher | Rent, bootstrap, start the server. Calibrate: tokens/s at 1, 4, 8, 16, 32 slots. Record the no-draft baseline | **G2** |
| 3 | teacher + trainer | Eval rollouts first, then 2M pilot tokens. Replay the stock 0.8B. Sweep, learning curve. Measure `T_ring(k)` and the draft step on the mesh | **G3** |
| 4 | teacher | The rest of the rollouts, to the size G3 set. It starts while stage 3's sweep runs (section 5.5) | all shards written and pulled |
| 5 | teacher | Train the chosen configuration on everything, on the teacher's free GPUs. Select the checkpoint. Export | **G4** |
| 6 | teacher | Level 2 with every arm. Final replay and projection. Write the report | report complete |
| 7 | trusted machine | `collect.sh pull`, `collect.sh verify` | **G5** |
| 8 | trusted machine | `infra/vast.sh destroy <run>`. Publish the model. Commit reports and manifests | no labelled instance left |

Stage 3's mesh measurement and stage 2's calibration cost little and can end the project early. They come before
the expensive stage 4 on purpose. The mesh measurement uses the stock 0.8B, whose step costs what the tuned one's
will.

The rehearsal's pair is the one of the llama.cpp issue (Qwen3.5-4B, the stock 0.8B, three drafted tokens, greedy),
where 56% of the drafted tokens were accepted. The rehearsal should land in that neighbourhood, which checks the
harness against a number someone else measured.

The commands, in order (each resumes where it stopped):

```sh
draftkit prompts build configs/prompts.yaml --out runs/$RUN/manifest/prompts.jsonl      # stage 0
draftkit vocab-check models/target/*-00001-of-00004.gguf models/stock/*Q4_K_M.gguf       # G0
draftkit teacher calibrate --slots 1,4,8,16,32 --out /workspace/run/teacher/calibration  # stage 2
draftkit teacher rollout --split eval,transfer --out /workspace/run/rollouts             # stage 3
draftkit teacher rollout --split train --tokens 2e6 --out /workspace/run/rollouts
draftkit replay --draft Qwen/Qwen3.5-0.8B --out /workspace/run/replay/stock
draftkit train configs/train.yaml --sweep pilot --out /workspace/run/train
draftkit meshtrace --server http://localhost:8080 --pass 1,2,3,4,5,8,10 --out runs/$RUN/mesh
draftkit project --replay runs/$RUN/trainer/replay --mesh runs/$RUN/mesh                 # G3
draftkit teacher rollout --split train --tokens 20e6 --out /workspace/run/rollouts       # stage 4
draftkit train configs/train.yaml --config best --out /workspace/run/train/final         # stage 5
draftkit export --checkpoint /workspace/run/train/final/best --out /workspace/run/export
draftkit bench configs/bench.yaml --out /workspace/run/bench                             # stage 6
draftkit report runs/$RUN
```

| Gate | Passes when | If it fails |
|---|---|---|
| G0 | The token tables are equal id for id | The plan's main assumption is wrong. Stop |
| G1 | Every artefact exists; the server's accepted share is within 5 points of what replay predicts for the same requests; `collect.sh verify` passes; no labelled instance is left after destroy | Fix the code. Nothing big has been rented yet |
| G2 | At least 100 tokens/s; the server accepts ids, returns 40 log-probs per token and they do not move with temperature; every flag this plan names exists in `--help`. On the fast path, section 5.6's conditions for vLLM as well | Another machine (more or newer GPUs), or the fallback teacher of section 11 |
| G3 | (a) The tuned draft beats the stock one by 10% in the primary score on `eval` and 5% on `transfer`. (b) With the measured `T_ring(k)` and draft step, and no rollback cost, the projection for the pilot's tuned draft gives at least 1.2 times the no-draft speed. (c) The learning curve sets the full size: stop where doubling the data adds under 1.5%. (d) On the fast path, the label check of section 5.6 | (a) Revisit loss and learning rate once, then stop. (b) Stop: no draft pays on this ring. (c) Skip stage 4. (d) Stage 4 runs on llama.cpp |
| G4 | The GGUF loads in llama.cpp and in `bin/consumer`; Q4_K_M agrees with bf16 on the top token within 1 point | Ship Q8_0 |
| G5 | Every file in the manifests is on the trusted machine with the same sha256, and every row of section 9's inventory is present | Do not destroy. Pull again |

The thresholds are defaults. Change them before the run, not after seeing the numbers.

## 7. Arms

| Arm | Draft | Levels |
|---|---|---|
| none | no draft | 2, 3 |
| stock | `Qwen_Qwen3.5-0.8B-Q4_K_M.gguf` as downloaded | 1, 2, 3 |
| tuned | the fine-tuned 0.8B, Q4_K_M (Q8_0 as a variant in level 2) | 1, 2, 3 |
| mtp | the target's own MTP head: `--spec-type draft-mtp` with `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` | 2 |
| ngram | no model, `--spec-type ngram-mod` | 2 |
| stock-2B (optional) | `Qwen3.5-2B`, untuned | 1 |

`stock` is what makes the result about the fine-tune: without it, "the draft helps" and "the fine-tune helps"
cannot be told apart. `mtp` is the comparison that could make this draft unnecessary: the head already holds the
hidden state that block reads, and it ships with the model. `stock-2B` answers whether a larger untuned draft would
have been the cheaper way.

## 8. Measurement: draft against no draft

### 8.1 Level 1, replay

Runs on the trainer for every checkpoint and for `stock`, on the `eval` and `transfer` rollouts, none of which
training saw. It needs no target. It reports section 4.4's outputs.

It is exact for the mesh's way of accepting. It cannot say what a pass costs.

### 8.2 Level 2, llama.cpp on the teacher machine

One server start per configuration, one slot, the same 40 eval prompts with fixed seeds, 150 new tokens each, under
`greedy` and `mesh-default`. Arms `stock` and `tuned` run with `--spec-draft-n-max` 1, 2, 3, 4 and 8. That is 14
configurations of about ten minutes each.

```sh
llama-server -m $TARGET -ngl all -np 1 -c 8192 --metrics \
  --spec-type draft-simple -md $DRAFT --spec-draft-ngl all --spec-draft-n-max 4
```

Recorded per request: the returned ids, `timings` (prompt and predicted tokens per second), time to first token and
per-token arrival times from the stream. Recorded per configuration: the `/metrics` counters before and after
(`llamacpp:spec_decode_num_draft_tokens_total`, `..._accepted_tokens_total`, `..._drafts_total`,
`..._accepted_tokens_per_pos_total`), the server log, `nvidia-smi` memory and power once a second.

What it is for:

- **Real tokens per second with and without a draft, on one machine.** Expect the draft arms below the no-draft
  arm: the target's per-token compute is small (6B active), a pass that checks k tokens costs a sparse model close
  to k times a single token, and llama.cpp rolls Gated DeltaNet state back by checkpoint. The report states this
  result as it comes out, next to the issue it matches.
- **A second opinion on acceptance.** llama-server samples the target at each drafted position and keeps the
  proposal when the two are equal, which is rule G at temperature 0 and rule A otherwise (so its 2025 sources read;
  the rehearsal confirms it on the pinned build). Its accepted share must agree with replay's prediction for the
  same requests.
- **Losslessness.** Under `greedy`, the ids with a draft must equal the ids without. The issue above reports that
  they sometimes do not, so the mismatch rate is reported.
- **The MTP head and the n-gram draft**, which exist nowhere else in this plan.

### 8.3 Level 3, the mesh

Two measurements on the mesh as it is today, then arithmetic.

- **`T_ring(k)`.** Start a bridge with `-pass k` for k = 1, 2, 3, 4, 5, 8 and 10 (`BRIDGE_FLAGS`, or a second
  bridge on another port), with `-hidden fp4` and with `deflate`. Send one prompt of about 400 tokens with
  `"trace": true`. The first token's trace chunk holds the hops of every pass of the prompt, each with `t`, `ns`,
  `compute_ns` and `link_ns`: `meshtrace.py` sums them per pass. A prompt pass computes logits for its last row
  only, so a verification pass costs slightly more at the head.
- **`t_draft`.** Run the draft GGUF as a single consumer on a V100 and read `compute_ns` per token from the trace.

With `deflate`, a row of Flash-Next's hidden states is about 34 KB, so any pass of two or more rows exceeds the
64 KiB a direct link carries and takes the relay. With `fp4` a row is about 6 KB and ten rows fit a link. Draft
lengths up to 9 therefore go with `fp4`.

`project.py` then gives tokens per second for every arm and γ, with `t_rollback` as a stated parameter, since the
mesh has no rollback yet. For orientation only, with the measured 69 ms of links and 23 ms of compute, an assumed
5 ms per draft step, each extra row costing half a single-token step, and every proposal accepted independently
with probability α:

| α | Best γ | Tokens per pass | Tokens/s | Against 10.9 without |
|---|---|---|---|---|
| 0.5 | 2 | 1.75 | 14.0 | 1.29× |
| 0.6 | 2 | 1.96 | 15.7 | 1.44× |
| 0.7 | 3 | 2.53 | 17.9 | 1.65× |
| 0.8 | 4 | 3.36 | 21.3 | 1.96× |
| 0.9 | 7 | 5.70 | 27.5 | 2.52× |

If each extra row cost a full step instead of half, the same rows read 1.15×, 1.23×, 1.36×, 1.54× and 1.86×. The
table shows what ten points of acceptance are worth. Where the stock 0.8B stands is not known: in the issue
above, 52 to 56% of three drafted tokens were accepted on smaller targets of its own family under greedy decoding,
which for independent proposals is an α of about 0.72. Against Flash-Next, and under the default sampler, it is
the first thing the pilot measures.

### 8.4 The report

`reports/<run>/report.md`, built by `report.py` from the raw files alone:

| | Tokens per pass, γ = 4 (G, A, C) | llama.cpp tokens/s (greedy, default) | Projected mesh tokens/s |
|---|---|---|---|
| none | 1 | measured | 10.9, measured |
| stock | replayed | measured | projected |
| tuned | replayed | measured | projected |
| mtp, ngram | not applicable | measured | not applicable |

Below it: τ(γ) curves per arm, acceptance by draft position, results by source and by profile (thinking apart),
`eval` against `transfer`, the learning curve, the quantisation check, the greedy mismatch rate, and what the run
cost.

A draft-against-no-draft number measured in the mesh itself needs the mesh's speculative path, which is planned and
not built. `bench.py` talks to any OpenAI-compatible endpoint, so on the day that path exists the same prompts run
against `bin/server` unchanged, and `"trace": true` supplies the per-token times.

## 9. Collection, then cleanup

Everything below is under `/workspace/run/` on one of the two machines and is pulled to `runs/<run>/`.

| What | From | Size (20M-token run) |
|---|---|---|
| `manifest/`: prompt manifest, configs, `versions.env`, the offers rented with their prices, `pip freeze`, `llama-server --help`, GPU and driver, sha256 of every model file used | both | MBs |
| `rollouts/train/*.parquet` | teacher | 4 to 6 GB |
| `rollouts/eval/`, `rollouts/transfer/` | teacher | 0.3 GB |
| `teacher/`: server logs, calibration, `/metrics` scrapes | teacher | under 1 GB |
| `train/<config>/`: config, `metrics.jsonl`, every checkpoint as bf16 safetensors (about 1.6 GB each) | trainer, teacher | 10 to 20 GB |
| `export/`: the draft as bf16, Q8_0 and Q4_K_M GGUF, the quantisation check | teacher | 3 GB |
| `replay/`: per-position acceptance (Parquet), τ tables (CSV) | trainer, teacher | under 1 GB |
| `bench/`: per-request JSONL, per-token times, server logs, counters, `nvidia-smi` logs | teacher | under 0.5 GB |
| `mesh/`: the trace chunks behind `T_ring(k)` and `t_draft` | trusted machine | MBs |
| `report/` | trusted machine | MBs |

The target's 120 GB are not collected: the manifest pins their revision and checksums. Each machine writes
`MANIFEST.sha256` over its run directory when a stage ends.

```sh
infra/collect.sh pull   $RUN     # a last rsync from every labelled instance
infra/collect.sh verify $RUN     # sha256 of every manifest line, then the inventory above, row by row
infra/vast.sh destroy   $RUN     # refuses unless verify passed; destroys only draft-$RUN-* instances
infra/vast.sh list               # shows what is left on the account
```

`verify` exits non-zero on the first missing or differing file and on any missing row of the inventory. A stopped
instance still bills its disk, so the run ends with destroy, not stop.

Afterwards, from the trusted machine:

- The three GGUFs and the final safetensors become release assets of `splitmesh-draft`, with their sha256 in
  `MODEL_CARD.md`. A model dir for the mesh is the GGUF next to the 0.8B's `config.json` and the target's tokenizer
  and template files.
- `bin/pull owner/repo` fetches public Hugging Face repos, so mesh machines can pull the draft that way once it is
  published there, or it is seeded through a bridge.
- `reports/<run>/` and `runs/<run>/manifest/` are committed. A second copy of `runs/<run>/` goes wherever you keep
  backups.

Read the target's licence before the draft is made public (section 2).

## 10. What was checked while writing

- The facts of section 2, on the pages linked there, on 2026-11-24.
- **Replay equals the live loop.** On a toy pair of models with the mesh's sampler semantics, a speculative loop in
  which the draft conditions on its own proposals wrote the same tokens as the no-draft run and needed the same
  number of passes as replay counted on the no-draft text, in 60 of 60 requests for each of 21 settings (rules G,
  A, B, C, γ of 2, 4 and 8, three sampler profiles). The closed forms of rules A, B and C agreed with 20,000 to
  200,000 draws within 0.002, and the expected passes with the live loop's mean within 1.5%.
- **The sampler port.** The Python port in the appendix returned the same uniform number and the same token as
  `internal/sample.Pick` on 4,000 random candidate sets, including ties, top-p cuts and negative seeds.
- **Top-K plus tail** KL and TVD stayed at or below the full-vocabulary values on 1,000 random pairs.
- **The loss.** `kd_loss` as printed in section 4.3 gave the values of a direct computation to six decimals,
  zero when the student equals the teacher, and finite gradients with bf16 inputs and at its clamps.

Not checked: any flag against a built llama.cpp, the target under llama.cpp on a rented machine, any throughput,
any price beyond third-party snapshots, the transformers version that trains the 0.8B, vLLM with this model.

## 11. Risks and open decisions

| Risk | What the plan does about it |
|---|---|
| llama.cpp is too slow with the target, or a named flag has moved | G2. Section 5.6's vLLM teacher is also the fallback. Its labels come from FP8 weights, a slightly different quantisation than the mesh serves, which is what its label check is for |
| The mesh's engine and llama.cpp disagree on Flash-Next (their logits were never compared, per `LEFT-OUT.md`) | Before stage 4, 50 greedy prompts through the mesh and through llama.cpp: the share of equal tokens bounds what the mesh can accept from a draft aligned to llama.cpp |
| Passes of k rows cost the ring close to k single steps | Measured in stage 3, before the money is spent. G3 (b) stops the project |
| The draft learns the prompts, not the target | The `transfer` split, and G3 (a)'s second condition |
| Thinking text drafts badly (the 0.8B's card warns of thinking loops) | Reported apart. The thinking share of the full run is set after the pilot |
| A machine disappears mid-run | Pulls every 15 minutes, shards resume, on-demand instances |
| Credit runs out over a weekend | Section 5.1's balance rule |
| Account-wide cleanup while a mesh is up | `infra/vast.sh destroy` goes by label. `./vast.sh cleanup` here does not |

Decisions that are yours:

1. **Where the draft model lives in public**, if anywhere: release assets of the new repository, a Hugging Face
   repo that `bin/pull` can read, or both. The plan assumes release assets and decides the rest after the licence
   is read.
2. **Whether your own prompts go into the data.** They improve the match to real traffic and they leave your hands.
3. **The size of the full run.** 20M tokens is a default. G3 (c) replaces it with what the learning curve says.
4. **Which acceptance rule the mesh will build.** The report gives G, A, B and C side by side. Rule C changes what
   a seed produces.
5. **Whether to try the fast path of section 5.6.** It saves about 20 machine-hours and adds a second engine to
   write a recorder for. Trying it costs two hours of a two-H200 machine if vLLM disappoints.

Out of scope here, and needed before the mesh can use any draft: a pass whose rows the head samples one by one,
rollback of positions on every stage, and the draft's place next to the head. For Gated DeltaNet layers rollback
means keeping the state per row of the last pass. By the layer shapes on the model cards that is about 113 MB per
row across the target's 36 such layers at float32, and 19 MB for the draft's 18.

## Appendix: the sampler port

Checked against `internal/sample` as described in section 10. `ids` and `lg` are the candidates in descending
logit order, ties to the lower id, logits as float32.

```python
import math
import numpy as np

M64, M128 = (1 << 64) - 1, (1 << 128) - 1
PCG_MUL = (2549297995355413924 << 64) | 4865540595714422341
PCG_INC = (6364136223846793005 << 64) | 1442695040888963407

def pcg_float64(seed, step):
    """rand.New(rand.NewPCG(uint64(seed), uint64(step))).Float64() of Go's math/rand/v2."""
    state = ((((seed & M64) << 64) | (step & M64)) * PCG_MUL + PCG_INC) & M128
    hi, lo = state >> 64, state & M64
    hi ^= hi >> 32
    hi = (hi * 0xDA942042E4DD58B5) & M64
    hi ^= hi >> 48
    hi = (hi * (lo | 1)) & M64
    return ((hi << 11 & M64) >> 11) / (1 << 53)

def top_k(logits, k):
    lg = np.asarray(logits, dtype=np.float32)
    ids = np.argsort(-lg, kind="stable")[:k]
    return ids, lg[ids]

def pick(ids, lg, temp, top_p, seed, step):
    if temp <= 0 or len(ids) == 1:
        return int(ids[0])
    probs = [math.exp(float(np.float32(np.float32(x - lg[0]) / np.float32(temp)))) for x in lg]
    total = sum(probs)
    if 0 < top_p < 1:
        cum = 0.0
        for i, p in enumerate(probs):
            cum += p / total
            if cum >= float(np.float32(top_p)):
                probs = probs[:i + 1]
                break
        total = sum(probs)
    r = pcg_float64(seed, step) * total
    for i, p in enumerate(probs):
        r -= p
        if r <= 0:
            return int(ids[i])
    return int(ids[len(probs) - 1])
```

## Sources

- [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and its
  [LICENSE](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)
- [bartowski/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF)
- [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B),
  [bartowski/Qwen_Qwen3.5-0.8B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF)
- llama.cpp: [speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md),
  [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md),
  [issue #32776](https://github.com/ggml-org/llama.cpp/issues/32776),
  [PR #19493](https://github.com/ggml-org/llama.cpp/pull/19493)
- vast.ai: [pricing](https://docs.vast.ai/documentation/instances/pricing),
  [data movement](https://docs.vast.ai/documentation/instances/storage/data-movement),
  [search offers](https://docs.vast.ai/cli/reference/search-offers.md),
  [create instance](https://docs.vast.ai/cli/reference/create-instance.md),
  [copy](https://docs.vast.ai/cli/reference/copy.md)
- Prices: [markaicode.com snapshot of 2026-11-16](https://markaicode.com/pricing/vast-ai-pricing/),
  [H200 trackers](https://www.thundercompute.com/blog/nvidia-h200-pricing),
  [GPU price index](https://uvik.net/blog/gpu-price-index/)
- NVIDIA: [hosted LLM list](https://docs.api.nvidia.com/nim/reference/llm-apis),
  [NIM guide for Flash-Next](https://docs.nvidia.com/nim/large-language-models/2.1.4/get-started/advanced/get-started-qwen3.8-flash-next),
  [NIM FAQ](https://docs.api.nvidia.com/nim/docs/product),
  [blog on GB300](https://developer.nvidia.com/blog/experiment-with-qwen3-8-flash-next-on-nvidia-gb300-nvl72-for-agentic-coding/),
  [DGX Cloud Lepton](https://www.nvidia.com/en-us/data-center/dgx-cloud-lepton/),
  [Inception](https://www.nvidia.com/en-us/startups/)
- vLLM: [recipe for Flash-Next](https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next),
  [server docs](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/),
  [CLI reference](https://docs.vllm.ai/en/latest/cli/serve.html)
- vast.ai [rental types](https://docs.vast.ai/documentation/reference/faq/rental-types)
- Credits: [vast.ai startup programme](https://vast.ai/startup),
  [RunPod startup programme](https://www.runpod.io/startup-program), [RunPod prices](https://www.runpod.io/pricing),
  [Modal prices](https://modal.com/pricing), [Modal for startups](https://modal.com/startups),
  [AWS Activate](https://aws.amazon.com/startups/credits),
  [AWS instance quotas](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html),
  [Microsoft for Startups](https://learn.microsoft.com/en-us/startups/microsoft-for-startups/unlock-more-benefits),
  [Google Cloud free trial](https://docs.cloud.google.com/free/docs/free-cloud-features),
  [Lightning AI](https://lightning.ai/pricing), [Nebius offer](https://nebius.com/nebius-nvidia-inception-credit-offering),
  [Lambda research grant](https://lambda.com/research),
  [Alibaba Cloud API reference](https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions)
- [DistillSpec](https://arxiv.org/abs/2310.08461) (Zhou et al., ICLR 2024)
- [Coupling without Communication and Drafter-Invariant Speculative Decoding](https://arxiv.org/abs/2408.07978)
  (Daliri, Musco, Suresh)
