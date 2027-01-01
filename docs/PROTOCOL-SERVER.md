# Server protocol

What a client of `server` speaks: the OpenAI HTTP API with a few extensions, a WebSocket of token ids for a client
that has the tokenizer itself, and the endpoints the web UI watches and runs the network through. The code is
`internal/server`. The other components: [PROTOCOL-BRIDGE.md](PROTOCOL-BRIDGE.md),
[PROTOCOL-CONSUMER.md](PROTOCOL-CONSUMER.md).

Plain HTTP on `-listen` (default `127.0.0.1:8080`), JSON both ways. The generation endpoints take no credentials.
The admin endpoints take the token of `~/.splitmesh/admin_token` as
`Authorization: Bearer <token>`. A server serves one model, and a request's `model` is not read.

| Endpoint | Token | What |
|---|---|---|
| `POST /v1/chat/completions` | | A chat, whole or streamed |
| `POST /v1/completions` | | A raw prompt, whole or streamed |
| `GET /v1/tokens` | | A WebSocket: token ids in, token ids out |
| `GET /v1/models` | | The one model served |
| `GET /health` | | 200 when the consumers tile the model, else 503 |
| `GET /v1/network` | optional | The bridge's view of the network |
| `GET /v1/events` | optional | Server-sent events of what happens on the bridge |
| `GET /v1/network/requests` | required | The pending connection requests |
| `POST /v1/network/requests/{id}/approve`, `…/deny` | required | Admit one, or refuse it |
| `GET /v1/moe` | | The routed experts of the model's consumers |
| `POST /v1/moe/steer` | required | A consumer's router steering from now on |

Where the token is optional, the answer without it leaves out what only an admin may see, and a wrong token is a 401.

## Public hosting

Keep the server behind a reverse proxy that terminates TLS (HTTPS and WSS). If the proxy needs a non-loopback
`-listen` address, restrict access to that address to the proxy. Keep admin routes private.

- Authenticate clients before forwarding `/v1/chat/completions`, `/v1/completions` or a `/v1/tokens` WebSocket
  upgrade. Neither the admin token nor the socket's origin check authenticates generation requests.
- Rate-limit requests and connections per client. A socket can carry many generations: limit messages per client
  at a WebSocket-aware gateway or keep `/v1/tokens` private. `-max-concurrent` caps simultaneous generations
  server-wide (default 8, then 429 `rate_limited`).

## Generation

### Request

Both endpoints take the fields below, and ignore the ones they do not know.

| Field | Default | |
|---|---|---|
| `max_tokens`, `max_completion_tokens` | 1024 (`-max-tokens`) | Positive, and cut to `-max-tokens-limit` (32768). Of the two, `max_completion_tokens` wins |
| `temperature` | the model's `generation_config.json`, else 1 | 0 or less is greedy |
| `top_p` | the same file, else 0.95 | 0 to 1 |
| `top_k` | the same file, else 20 | 0 to 1048576; 0 is no cut |
| `seed` | random | Token k is drawn from the seed and k alone. 0 counts as none |
| `stop` | none | A string, or up to 4, of 1 to 256 bytes each. The answer ends before the first one found in its content |
| `stream` | false | Answer as server-sent events |

`/v1/completions` adds `prompt`: a string, or an array of one. Special tokens spelled in it are read as such, since
its author writes the whole prompt.

`/v1/chat/completions` adds:

| Field | |
|---|---|
| `messages` | Required. `role` is `system` (the first message only), `user` (at least one) or `assistant`; with a Qwen4 model, `system` or `developer` anywhere, and no `user` is needed; with an Inkling-2 model, `system` anywhere. `content` is a string or an array of `{"type": "text", "text"}` parts, and is never read as control tokens. An assistant message may have `reasoning_content` |
| `chat_template_kwargs.enable_thinking` | Think before answering. Default: `server -thinking` |
| `chat_template_kwargs.reasoning_effort` | Qwen3.8: `xhigh` (the default), `medium` or `low`, with thinking on. Qwen4: `xhigh`, `high` (the default) or `low` with thinking on, `off` with it off; alone it decides the thinking (`off` or not), and against `enable_thinking` it is a 400. Inkling-2: `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. Omitted `enable_thinking` follows `server -thinking`: off is `none` (0), on with no effort is `high` (0.9). `enable_thinking: false` with an effort other than `none`, or `enable_thinking: true` with `none`, is a 400. Qwen3.5's template does not read it |
| `trace` | With `stream`: a trace per token |
| `tools`, `web_search_options` | Not supported: 400 `unsupported` |

### Answer

```json
{"id": "chatcmpl-4c34ee73bb38d913a0cf7af6", "object": "chat.completion", "created": 1795887335, "model": "Qwen3.5-0.8B-Q4_K_M",
 "choices": [{"index": 0, "finish_reason": "stop",
              "message": {"role": "assistant", "content": "…", "reasoning_content": "…"}}],
 "usage": {"prompt_tokens": 25, "completion_tokens": 6, "total_tokens": 31, "prompt_tokens_details": {"cached_tokens": 0}}}
```

`finish_reason` is `stop` (the model ended its turn, or a stop string) or `length` (`max_tokens`). `reasoning_content`
is there when the model thought. `cached_tokens` are the prompt tokens that did not run, because a kept session
already held them, or because the session started as a copy of one that held the prompt's system turns (see Shared
system prompts). `/v1/completions` answers the same with `"object": "text_completion"`, an id of `cmpl-…` and
`choices[0].text` in place of `message`.

### Stream

With `stream` the answer is `text/event-stream`, one `data: <JSON>` line an event. A chat's events are the answer
above with `"object": "chat.completion.chunk"` and `choices[0].delta` in place of `message`:

| When | `delta` |
|---|---|
| First | `{"role": "assistant", "content": ""}` |
| Per piece of text | `{"reasoning_content": "…"}` while the model thinks, then `{"content": "…"}` |
| Per token, with `trace` | `{}`, and `trace` next to `choices`. It comes before the token's text |
| Last | `{}`, with the `finish_reason` (`null` until then) and `usage` |

Then `data: [DONE]`. A completion's events have `choices[0].text` in place of `delta`, and no first event.

The stream opens with the first output. An error before that is an HTTP status with the error document; one after it
is a last event `data: {"error": {"type", "message"}}`, and no `[DONE]` follows.

### Trace

One token's trip round the ring of consumers:

```json
{"attempt": 1, "pos": 13, "tokens_in": 1, "token": 135894, "piece": "…", "step_ns": 8020000,
 "hops": [{"chunk": 0, "consumer": "db9abc3214b1:db9abc3214b1-1", "layers": {"layer0": 0, "layer1": 4}, "pos": 13, "t": 1,
           "in_bytes": 4, "out_bytes": 1742, "ns": 2476000, "compute_ns": 2468000, "link_ns": 91000, "ping_ns": 240352,
           "direct": true},
          {"chunk": 1, "…": "…"}]}
```

| Field | |
|---|---|
| `attempt` | Sessions the request has used: above 1 after a replay |
| `pos`, `tokens_in` | Where the step ran from and how many tokens it ran: one, but for a session's first step, which has `pos` 0 and the tokens of the prompt that ran |
| `cached` | On a session's first step: the prompt tokens a kept session already held |
| `token`, `piece` | The sampled id and its text |
| `step_ns` | The time from the token before, on the last consumer's clock |
| `hops` | One per stage and pass, 4096 at most: `chunk` (the stage's place on the path), `consumer`, `layers`, `pos`, `t` (tokens), `in_bytes` and `out_bytes` as sent, `ns` at the stage, `compute_ns` of it in the engine, `link_ns` from the stage before (two machines' clocks: only its sum round the ring is exact), `ping_ns` (the round trip of that edge, when known), `direct` (the frame came over the consumers' UDP link, not through the bridge). A pass of a prompt that the first stage started by itself, with several under way, has `link_ns` 0 and `direct` false: no frame brought it |

### Tokens

`GET /v1/tokens` is a WebSocket for a client that has the tokenizer itself, as a page in a browser can: it sends the
prompt as token ids and gets the answer as token ids. Every message is one JSON document, sent as text.

| From | Message | |
|---|---|---|
| Client | `{"tokens": [248045, 846, …], …}` | A request: the prompt, 1 token or more, each an id of the model's vocabulary |
| Server | `{"token": 9906}` | A sampled token. With `trace` in the request, `"trace"` is next to it: the trace above |
| Server | `{"finish_reason", "usage"}` | The answer's end: `stop`, `length` or `cancelled`, and the usage above |
| Server | `{"error": {"type", "message"}}` | In place of the answer, or of its end: an error below, without its status |
| Client | `{"cancel": true}` | End the generation under way |

A request also takes `max_tokens`, `max_completion_tokens`, `temperature`, `top_p`, `top_k` and `seed`, as above, and:

| Field | |
|---|---|
| `mark` | How many of the tokens come before the generation prompt: the part of the prompt that the next turn repeats. The kept session is marked there, so the next turn continues it even when its prompt parts from this one after the mark. 0, the default: no mark |
| `trace` | Each token's trace with it |

`stop` is not read: the client has the text, and cancels when its stop string shows. The model's own end of a turn
ends the answer with `stop`, and the token that says so is the last one sent.

A socket carries one generation at a time, and any number one after another. A message that comes during a
generation ends it, and the answer then ends with `cancelled`: a cancel does that alone, and a request is answered
next. Hanging up ends the generation too. Replay and kept sessions are as below.

The limits are the ones below, with a message for a request body: a longer one closes the socket. A socket holds a
generation slot only while it generates. 256 sockets may be open; one more is a 503 `too_many_streams`.

A browser lets any page open a WebSocket to any server, where it lets no page read another origin's HTTP answer. So a
page's handshake is refused with a 403 `forbidden_origin` unless its `Origin` is the server's own, which is the `Host`
it asks for, or one that `-origins` lists (`*`: every one). Behind a proxy that changes `Host`, list the origin. A
handshake without an `Origin` is no browser's, and is taken like any request of the HTTP API.

### What a client can count on

**Thinking.** With thinking on, the reasoning comes as `reasoning_content` and the rest as `content`. Stop strings are
looked for in the content only.

**Replay.** A session lost on the way (a consumer left, nothing moved for the bridge's `-stall`, or a bridge had no room for one of its frames) is started again
from the prompt and the tokens already sampled, in the same response: up to three times, after 1, 2 and 4 s. The
client sees a pause, and `attempt` in the trace. Only after that is it a `session_lost`.

**Kept sessions.** After an answer the server keeps its session on the consumers (`-keep`, 8). A request whose prompt
starts with the tokens of a kept one continues it and runs only the rest, which `cached_tokens` counts. So a chat
client sends the whole conversation every turn, unchanged, and for Qwen3.8 each answer's `reasoning_content` with it.
A seeded request can come out differently with and without a kept session: the logits differ in rounding. Kept
sessions are the server's, not a client's: see [Public hosting](../README.md#public-hosting).

**Shared system prompts.** A chat completion whose system turns (from the start of the prompt up to the first turn that is
not a system one) are at least 1,024 tokens asks the bridge for a mark at the end of them. Another chat that starts with
the same tokens, while the first is kept or still running, starts as a copy of that session's state there and runs only
the rest: `cached_tokens` counts the shared part, and the trace's `cached` on its first step. A kept session that the
prompt can be continued from at or past the end of the system turns is continued instead, and the first chat's own next
turn continues its own session, not the copy. A copy the bridge refuses, such as one whose source went, is as if there
were no source: the prompt runs as it would without one, and the source is not freed. Only chat completions do this, and only with `-keep`.

**Cancelling.** Closing the connection ends the generation. The consumers may have sampled a few tokens more.

| Limit | Flag | Default | Past it |
|---|---|---|---|
| Request body | `-max-body` | 1 MiB | 413 `request_too_large` |
| Time to send the body | | 30 s | 408 `request_timeout` |
| Prompt | `-max-prompt-tokens` | 32768 tokens, and 8 bytes of input a token | 400 `context_length_exceeded` |
| Generations at once | `-max-concurrent` | 8 | 429 `rate_limited` |
| A stream nobody reads | | 30 s a write | The stream is closed |

## Errors

`{"error": {"type": "…", "message": "…"}}`, with IP addresses in the message replaced by `<addr>`. A path or method
the server does not have gets Go's plain-text 404 or 405 instead.

| Status | `type` | When |
|---|---|---|
| 400 | `invalid_request_error` | The JSON or a field is wrong |
| 400 | `context_length_exceeded` | The prompt is over the limit |
| 400 | `unsupported` | `tools`, web search |
| 401 | `unauthorized` | The admin token is missing or wrong |
| 403 | `forbidden_origin` | A page of another origin opens the token socket |
| 404 | `not_found` | No connection request of that id |
| 408, 413, 429 | `request_timeout`, `request_too_large`, `rate_limited` | The limits above |
| 502 | `bridge_error` | The bridge or a consumer refused or failed the request; the message says which |
| 503 | `pipeline_incomplete` | No consumers host the model, or they do not tile it |
| 503 | `pipeline_busy` | Every chain of consumers has one at its session limit |
| 503 | `session_lost` | The session was lost, and so were its replays |
| 503 | `bridge_unavailable`, `bridge_unauthorized` | The bridge cannot be reached, or does not admit the server's key (yet) |
| 503 | `too_many_streams` | 256 event streams are open, or 256 token sockets |

## The network

**`GET /v1/models`** answers `{"object": "list", "data": [{"id", "object": "model", "created": 0, "owned_by":
"splitnet"}]}`.

**`GET /health`** answers `{"status", "model", "host", "bridge", "split": {"complete", "missing"}, "limits"}`. `status`
is `ok` with a 200. With a 503 it is `pipeline_incomplete` (`missing` lists the layer ranges nobody hosts),
`bridge_unavailable` or `bridge_unauthorized`, and `error` holds the error.

**`GET /v1/network`** is the bridge's composition and `self`, this server (`model`, `host`, `bridge`):

| Key | Each entry |
|---|---|
| `bridge` (one), `peers`, `servers`, `pulls` | `id` (its key's fingerprint), `key`, `host`, `addr`, `role`, `joined`, and a peer's `rtt_ns` |
| `models` | `id`, `nlayers`, `hidden`, `vocab`, `arch`, `context`, `experts`, `experts_used`, `complete`, `chunks`, and when not complete `problem` and `missing` |
| `models[].chunks` | `layers`, `embed`, `head`, `consumers` |
| `models[].chunks[].consumers` | `id`, `key`, `host`, `addr`, `sessions`, `max_sessions`, `kept`, `joined`, `last_seen`, `seed` (it serves files only), `bridge` (the peer bridge it is on), `nat` (`direct`, `mapped` or `stun`; none without UDP), `rtt_ns` |
| `downloads` | `id`, `model`, `layers`, `consumer`, `client`, `file`, `bytes`, `total`, `started`, `updated` |

A layer range is `{"layer0", "layer1"}`, half open. Times are RFC 3339, `_ns` fields nanoseconds. An empty list may
come as `null`, and a field with nothing to say is left out. Without the token every `addr` but the bridge's is empty.

**`GET /v1/events`** is a stream of `data: <JSON>` events, with a `: ping` comment every 15 s:

| `kind` | |
|---|---|
| `hello` | Opens every stream: fetch `/v1/network` |
| `resync` | Events were missed, or the bridge restarted: fetch it again |
| `consumer_joined`, `consumer_left` | |
| `server_joined`, `server_left` | A server or a pull client: `role` says which |
| `split_complete`, `split_incomplete` | The model's consumers tile it, or no longer do |
| `session_started`, `session_ended` | A kept session ends when it is freed |
| `download_started`, `download_progress`, `download_done`, `download_failed` | |
| `request_pending`, `request_approved`, `request_denied`, `request_expired` | With the token only |

The bridge's events have `seq`, `time`, and those of `model`, `layers`, `consumer`, `key`, `host`, `role`, `session`,
`download`, `file`, `bytes`, `total` and `msg` that apply. A stream that falls 64 messages behind is closed: connect
again. With 256 streams open, one more without the token is refused (`too_many_streams`).

**Connection requests.** `GET /v1/network/requests` answers `{"requests": [{"id", "key", "host", "addr", "role",
"first", "last", "expires_in_ms"}]}`. A request lives 30 s past its sender's last try. `POST …/{id}/approve` answers
`{"id", "status": "approved"}`; its optional body `{"comment": "…"}` is written after the key, cut to 64 characters of
`[A-Za-z0-9._@-]`. `POST …/{id}/deny` answers the same with `"denied"`.

**Routed experts.** `GET /v1/moe` answers `{"model", "consumers": […]}`: the consumers with routed experts in layer
order, each with `id`, `host`, `layers` and one of `moe` (its report), `error`, or `bridge` (it is on that peer bridge:
ask that bridge's server). The server asks the bridge at most once a second. `POST /v1/moe/steer` takes `{"consumer",
"bias", "offsets": [{"layer", "expert", "delta"}]}`, which replaces that consumer's steering, and answers the
consumer's entry after it; a steering the consumer cannot take is a 400. The report's fields are listed under Routed experts above.
