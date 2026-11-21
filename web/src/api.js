// The server API as the UI uses it: SSE parsing, JSON calls with the admin token, the chat stream, the event stream and
// the locally stored token. Pure apart from fetch and localStorage, so node --test runs it with a fake fetch.

const TOKEN_KEY = 'splitmesh.adminToken'
const RETRY_MS = 2000 // reconnect delay of the event stream
const GET_MS = 4500 // under the UI's 5 s polls, so polls of a hung server never pile up on the 6 connections per host

/** APIError is a non-2xx answer or an in-stream error; its message reads "type: message" as the UI shows it. */
export class APIError extends Error {
  constructor(status, type, message) {
    super(message ? `${type}: ${message}` : type)
    this.name = 'APIError'
    this.status = status
    this.type = type
  }
}

// apiError reads the {error: {type, message}} body of a failed response; a body that is not one (a proxy's HTML page)
// becomes http_<status>.
async function apiError(res) {
  let type = `http_${res.status}`, message = res.statusText
  try {
    const e = (await res.json()).error
    if (e?.type) { type = e.type; message = e.message ?? '' }
  } catch { /* not JSON */ }
  return new APIError(res.status, type, message)
}

const authHeaders = token => (token ? { Authorization: `Bearer ${token}` } : {})

/**
 * sseData yields the payload of every `data:` line of an SSE body. Lines may end in LF or CRLF; comment lines
 * (": ping") and other fields are skipped. The body is cancelled when the consumer stops early.
 */
export async function* sseData(body) {
  const reader = body.getReader(), dec = new TextDecoder()
  let buf = ''
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) return
      buf += dec.decode(value, { stream: true })
      const lines = buf.split('\n')
      buf = lines.pop()
      for (const raw of lines) {
        const line = raw.endsWith('\r') ? raw.slice(0, -1) : raw
        if (line.startsWith('data:')) yield line.slice(line.startsWith('data: ') ? 6 : 5)
      }
    }
  } finally {
    reader.cancel().catch(() => {})
  }
}

/**
 * getJSON GETs url, with the admin token when one is given, and throws an APIError for a non-2xx answer. Without a
 * signal it gives up after 4.5 s (a TimeoutError).
 */
export async function getJSON(url, { token, signal = AbortSignal.timeout(GET_MS) } = {}) {
  const res = await fetch(url, { signal, headers: authHeaders(token) })
  if (!res.ok) throw await apiError(res)
  return res.json()
}

/**
 * postJSON POSTs body as JSON, with the admin token when one is given, and throws an APIError for a non-2xx answer.
 * It resolves to the decoded answer, or null for an empty one (204).
 */
export async function postJSON(url, body, { token, signal } = {}) {
  const res = await fetch(url, {
    method: 'POST', signal, body: JSON.stringify(body),
    headers: { 'Content-Type': 'application/json', ...authHeaders(token) },
  })
  if (!res.ok) throw await apiError(res)
  const text = await res.text()
  return text ? JSON.parse(text) : null
}

/**
 * getHealth returns the /health document; a 503 carries one too (pipeline incomplete, bridge unavailable). Without a
 * signal it gives up after 4.5 s, like getJSON.
 */
export async function getHealth({ signal = AbortSignal.timeout(GET_MS) } = {}) {
  const res = await fetch('/health', { signal })
  if (!res.ok && res.status !== 503) throw await apiError(res)
  return res.json()
}

/**
 * streamChat POSTs a streaming, traced chat completion and feeds the chunks to the callbacks: onDelta({content,
 * reasoning_content}), onTrace(step), onUsage(usage, finishReason). It resolves at [DONE] and rejects with an APIError
 * for an error answer, an in-stream error or a stream that ends early, or with the AbortError when signal aborts.
 */
export async function streamChat(body, { signal, onDelta, onTrace, onUsage } = {}) {
  const res = await fetch('/v1/chat/completions', {
    method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...body, stream: true, trace: true }),
  })
  if (!res.ok) throw await apiError(res)
  for await (const data of sseData(res.body)) {
    if (data === '[DONE]') return
    const ev = JSON.parse(data)
    if (ev.error) throw new APIError(res.status, ev.error.type ?? 'server_error', ev.error.message ?? '')
    if (ev.trace) onTrace?.(ev.trace)
    const choice = ev.choices?.[0], d = choice?.delta
    if (d?.content || d?.reasoning_content) onDelta?.(d)
    if (ev.usage) onUsage?.(ev.usage, choice?.finish_reason)
  }
  throw new APIError(res.status, 'stream_error', 'the stream ended before [DONE]')
}

// sleep waits ms, or less when signal aborts.
function sleep(ms, signal) {
  return new Promise(resolve => {
    if (signal.aborted) return resolve()
    const done = () => { clearTimeout(t); signal.removeEventListener('abort', done); resolve() }
    const t = setTimeout(done, ms)
    signal.addEventListener('abort', done)
  })
}

/**
 * subscribeEvents streams /v1/events into onEvent until signal aborts, reconnecting retryMs after the stream ends or
 * fails. It uses fetch, not EventSource, so the admin token (which adds the request_* events) travels as a header.
 * Every connection starts with a "hello" event, so a reconnect tells the caller to refetch what it may have missed.
 */
export async function subscribeEvents({ token, signal, onEvent, retryMs = RETRY_MS }) {
  while (!signal.aborted) {
    try {
      const res = await fetch('/v1/events', { signal, headers: authHeaders(token) })
      if (!res.ok) throw await apiError(res)
      for await (const data of sseData(res.body)) onEvent(JSON.parse(data))
    } catch (err) {
      if (signal.aborted) return
      console.warn('events:', err.message)
    }
    await sleep(retryMs, signal)
  }
}

/** tokenStore keeps the admin token in localStorage; storage that is missing or throws (private mode) reads as empty. */
export const tokenStore = {
  get() {
    try { return globalThis.localStorage?.getItem(TOKEN_KEY) ?? '' } catch { return '' }
  },
  set(token) {
    try {
      if (token) globalThis.localStorage?.setItem(TOKEN_KEY, token)
      else globalThis.localStorage?.removeItem(TOKEN_KEY)
    } catch { /* not persisted: the token lives for this page only */ }
  },
}
