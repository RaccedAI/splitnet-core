import { test } from 'node:test'
import assert from 'node:assert/strict'
import { APIError, getHealth, getJSON, postJSON, sseData, streamChat, subscribeEvents, tokenStore } from './api.js'

// body streams the given strings as separate chunks.
const body = (...parts) => new ReadableStream({
  start(c) { for (const p of parts) c.enqueue(new TextEncoder().encode(p)); c.close() },
})
const collect = async it => { const out = []; for await (const x of it) out.push(x); return out }

// withFetch runs fn with globalThis.fetch answering each call from responses in turn, and returns the calls.
async function withFetch(responses, fn) {
  const calls = [], saved = globalThis.fetch
  globalThis.fetch = async (url, opts) => { calls.push({ url, opts }); return responses.shift()?.() ?? new Response('', { status: 500 }) }
  try { await fn() } finally { globalThis.fetch = saved }
  return calls
}

test('sseData: LF and CRLF lines, chunk splits inside a line and a CRLF and a UTF-8 rune, comments skipped', async () => {
  const euro = new TextEncoder().encode('data: €\n\n')
  const split = new ReadableStream({ start(c) { c.enqueue(euro.slice(0, 7)); c.enqueue(euro.slice(7)); c.close() } })
  assert.deepEqual(await collect(sseData(split)), ['€'])
  assert.deepEqual(await collect(sseData(body(
    ': ping\r\n\r\n', 'data: {"a":1}\r', '\n\r\ndata: x', 'y\r\n\r\n', 'event: k\ndata:z\n\n', 'data: [DONE]\n\n', 'data: cut',
  ))), ['{"a":1}', 'xy', 'z', '[DONE]'])
})

test('getJSON, postJSON, getHealth: the token header only with a token, JSON bodies, errors carry the status', async () => {
  const json = (v, status = 200) => () => new Response(JSON.stringify(v), { status })
  const calls = await withFetch([json({ a: 1 }), json({ b: 2 }), json({ ok: true }), () => new Response(null, { status: 204 })], async () => {
    assert.deepEqual(await getJSON('/v1/network'), { a: 1 })
    assert.deepEqual(await getJSON('/v1/network/requests', { token: 'x' }), { b: 2 })
    assert.deepEqual(await postJSON('/v1/network/requests/r1/approve', { comment: 'c' }, { token: 'x' }), { ok: true })
    assert.equal(await postJSON('/v1/network/requests/r1/deny', {}, { token: 'x' }), null, 'an empty answer resolves')
  })
  assert.deepEqual(calls.map(c => c.opts.headers.Authorization), [undefined, 'Bearer x', 'Bearer x', 'Bearer x'])
  assert.ok(calls[0].opts.signal instanceof AbortSignal, 'a GET has a deadline')
  const post = calls[2].opts
  assert.deepEqual([post.method, post.body, post.headers['Content-Type']], ['POST', '{"comment":"c"}', 'application/json'])

  const unauthorized = json({ error: { type: 'unauthorized', message: 'm' } }, 401)
  for (const call of [() => getJSON('/v1/network/requests', { token: 'bad' }), () => postJSON('/x', {}, { token: 'bad' })]) {
    await withFetch([unauthorized], () => assert.rejects(call(), err => err instanceof APIError && err.status === 401 && err.message === 'unauthorized: m'))
  }
  await withFetch([json({ status: 'pipeline_incomplete' }, 503)], async () => assert.deepEqual(await getHealth(), { status: 'pipeline_incomplete' }))
  await withFetch([json({ error: { type: 'server_error', message: 'boom' } }, 500)],
    () => assert.rejects(getHealth(), err => err instanceof APIError && err.status === 500 && err.message === 'server_error: boom'))
})

test('streamChat: dispatches deltas, trace and usage; sends stream+trace; errors read "type: message"', async () => {
  const sse = (...evs) => () => new Response(body(...evs.map(e => `data: ${typeof e === 'string' ? e : JSON.stringify(e)}\r\n\r\n`)))
  const got = []
  const cb = {
    onDelta: d => got.push(['delta', d]), onTrace: t => got.push(['trace', t.pos]),
    onUsage: (u, f) => got.push(['usage', u.completion_tokens, f]),
  }
  const calls = await withFetch([sse(
    { choices: [{ delta: { role: 'assistant', content: '' } }] },
    { choices: [{ delta: { reasoning_content: 'hm' } }] },
    { choices: [{ delta: {}, finish_reason: null }], trace: { pos: 0, hops: [] } },
    { choices: [{ delta: { content: 'hi' } }] },
    { choices: [{ delta: {}, finish_reason: 'stop' }], usage: { completion_tokens: 2 } },
    '[DONE]',
  )], () => streamChat({ messages: [] }, cb))
  assert.deepEqual(got, [['delta', { reasoning_content: 'hm' }], ['trace', 0], ['delta', { content: 'hi' }], ['usage', 2, 'stop']])
  assert.equal(calls[0].url, '/v1/chat/completions')
  assert.deepEqual(JSON.parse(calls[0].opts.body), { messages: [], stream: true, trace: true })

  const fails = [
    [() => new Response('{"error":{"type":"pipeline_incomplete","message":"no consumer hosts layers [8,16)"}}', { status: 503 }),
      'pipeline_incomplete: no consumer hosts layers [8,16)', 503],
    [() => new Response('<html>bad gateway</html>', { status: 502, statusText: 'Bad Gateway' }), 'http_502: Bad Gateway', 502],
    [sse({ error: { type: 'session_lost', message: 'consumer x left' } }), 'session_lost: consumer x left', 200],
    [sse({ choices: [{ delta: { content: 'a' } }] }), 'stream_error: the stream ended before [DONE]', 200],
  ]
  for (const [res, message, status] of fails) {
    await withFetch([res], () => assert.rejects(streamChat({}, {}), err => err instanceof APIError && err.message === message && err.status === status))
  }
})

test('subscribeEvents: sends the token, reconnects after the stream ends, stops on abort', async () => {
  const ac = new AbortController(), got = []
  const calls = await withFetch([
    () => new Response(body('data: {"kind":"hello","seq":3}\n\n: ping\n\n')),
    () => new Response(body('data: {"kind":"hello","seq":3}\n\ndata: {"kind":"consumer_joined","seq":4}\n\n')),
  ], () => subscribeEvents({
    token: 't0k', signal: ac.signal, retryMs: 5,
    onEvent: ev => { got.push(ev.kind); if (ev.seq === 4) ac.abort() },
  }))
  assert.deepEqual(got, ['hello', 'hello', 'consumer_joined'])
  assert.equal(calls.length, 2)
  assert.equal(calls[0].opts.headers.Authorization, 'Bearer t0k')
})

test('tokenStore: round trip, clear, and storage that throws reads as empty', () => {
  const saved = Object.getOwnPropertyDescriptor(globalThis, 'localStorage')
  const use = value => Object.defineProperty(globalThis, 'localStorage', { value, configurable: true, writable: true })
  const m = new Map()
  try {
    use({ getItem: k => m.get(k) ?? null, setItem: (k, v) => m.set(k, v), removeItem: k => m.delete(k) })
    tokenStore.set('abc')
    assert.equal(m.get('splitmesh.adminToken'), 'abc')
    assert.equal(tokenStore.get(), 'abc')
    tokenStore.set('')
    assert.equal(tokenStore.get(), '')
    use({ getItem() { throw new Error('denied') }, setItem() { throw new Error('denied') } })
    assert.equal(tokenStore.get(), '')
    tokenStore.set('x') // must not throw
  } finally {
    if (saved) Object.defineProperty(globalThis, 'localStorage', saved)
    else delete globalThis.localStorage
  }
})
