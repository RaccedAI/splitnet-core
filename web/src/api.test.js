import { test } from 'node:test'
import assert from 'node:assert/strict'
import { APIError, getHealth, getJSON, postJSON, sseData, streamChat, subscribeEvents, tokenStore } from './api.js'

// body streams the given strings as separate chunks.
const encoder = new TextEncoder()
const body = (...parts) => ReadableStream.from(parts.map(p => encoder.encode(p)))

// mockFetch answers each call from the test's response queue in order.
function mockFetch(t, ...responses) {
  const { mock } = t.mock.method(globalThis, 'fetch', async () => responses.shift() ?? new Response('', { status: 500 }))
  return { mock, responses }
}

test('sseData: LF and CRLF lines, chunk splits inside a line and a CRLF and a UTF-8 rune, comments skipped', async () => {
  const euro = encoder.encode('data: €\n\n')
  const split = ReadableStream.from([euro.slice(0, 7), euro.slice(7)])
  assert.deepEqual(await Array.fromAsync(sseData(split)), ['€'])
  assert.deepEqual(await Array.fromAsync(sseData(body(
    ': ping\r\n\r\n', 'data: {"a":1}\r', '\n\r\ndata: x', 'y\r\n\r\n', 'event: k\ndata:z\n\n', 'data: [DONE]\n\n', 'data: cut',
  ))), ['{"a":1}', 'xy', 'z', '[DONE]'])
})

test('getJSON, postJSON, getHealth: the token header only with a token, JSON bodies, errors carry the status', async t => {
  const { mock, responses } = mockFetch(t,
    Response.json({ a: 1 }), Response.json({ b: 2 }), Response.json({ ok: true }), new Response(null, { status: 204 }),
  )
  assert.deepEqual(await getJSON('/v1/network'), { a: 1 })
  assert.deepEqual(await getJSON('/v1/network/requests', { token: 'x' }), { b: 2 })
  assert.deepEqual(await postJSON('/v1/network/requests/r1/approve', { comment: 'c' }, { token: 'x' }), { ok: true })
  assert.equal(await postJSON('/v1/network/requests/r1/deny', {}, { token: 'x' }), null, 'an empty answer resolves')
  const opts = mock.calls.map(c => c.arguments[1])
  assert.deepEqual(opts.map(o => o.headers.Authorization), [undefined, 'Bearer x', 'Bearer x', 'Bearer x'])
  assert.ok(opts[0].signal instanceof AbortSignal, 'a GET has a deadline')
  const post = opts[2]
  assert.deepEqual([post.method, post.body, post.headers['Content-Type']], ['POST', '{"comment":"c"}', 'application/json'])

  for (const call of [() => getJSON('/v1/network/requests', { token: 'bad' }), () => postJSON('/x', {}, { token: 'bad' })]) {
    responses.push(Response.json({ error: { type: 'unauthorized', message: 'm' } }, { status: 401 }))
    await assert.rejects(call(), err => err instanceof APIError && err.status === 401 && err.message === 'unauthorized: m')
  }
  responses.push(Response.json({ status: 'pipeline_incomplete' }, { status: 503 }))
  assert.deepEqual(await getHealth(), { status: 'pipeline_incomplete' })
  responses.push(Response.json({ error: { type: 'server_error', message: 'boom' } }, { status: 500 }))
  await assert.rejects(getHealth(), err => err instanceof APIError && err.status === 500 && err.message === 'server_error: boom')
})

test('streamChat: dispatches deltas, trace and usage; sends stream+trace; errors read "type: message"', async t => {
  const sse = (...evs) => new Response(body(...evs.map(e => `data: ${typeof e === 'string' ? e : JSON.stringify(e)}\r\n\r\n`)))
  const got = []
  const cb = {
    onDelta: d => got.push(['delta', d]), onTrace: t => got.push(['trace', t.pos]),
    onUsage: (u, f) => got.push(['usage', u.completion_tokens, f]),
  }
  const { mock, responses } = mockFetch(t, sse(
    { choices: [{ delta: { role: 'assistant', content: '' } }] },
    { choices: [{ delta: { reasoning_content: 'hm' } }] },
    { choices: [{ delta: {}, finish_reason: null }], trace: { pos: 0, hops: [] } },
    { choices: [{ delta: { content: 'hi' } }] },
    { choices: [{ delta: {}, finish_reason: 'stop' }], usage: { completion_tokens: 2 } },
    '[DONE]',
  ))
  await streamChat({ messages: [] }, cb)
  assert.deepEqual(got, [['delta', { reasoning_content: 'hm' }], ['trace', 0], ['delta', { content: 'hi' }], ['usage', 2, 'stop']])
  const [url, opts] = mock.calls[0].arguments
  assert.equal(url, '/v1/chat/completions')
  assert.deepEqual(JSON.parse(opts.body), { messages: [], stream: true, trace: true })

  const fails = [
    [Response.json({ error: { type: 'pipeline_incomplete', message: 'no consumer hosts layers [8,16)' } }, { status: 503 }),
      'pipeline_incomplete: no consumer hosts layers [8,16)', 503],
    [new Response('<html>bad gateway</html>', { status: 502, statusText: 'Bad Gateway' }), 'http_502: Bad Gateway', 502],
    [sse({ error: { type: 'session_lost', message: 'consumer x left' } }), 'session_lost: consumer x left', 200],
    [sse({ choices: [{ delta: { content: 'a' } }] }), 'stream_error: the stream ended before [DONE]', 200],
  ]
  for (const [res, message, status] of fails) {
    responses.push(res)
    await assert.rejects(streamChat({}, {}), err => err instanceof APIError && err.message === message && err.status === status)
  }
})

test('subscribeEvents: sends the token, reconnects after the stream ends, stops on abort', async t => {
  const ac = new AbortController(), got = []
  const { mock } = mockFetch(t,
    new Response(body('data: {"kind":"hello","seq":3}\n\n: ping\n\n')),
    new Response(body('data: {"kind":"hello","seq":3}\n\ndata: {"kind":"consumer_joined","seq":4}\n\n')),
  )
  await subscribeEvents({
    token: 't0k', signal: ac.signal, retryMs: 5,
    onEvent: ev => { got.push(ev.kind); if (ev.seq === 4) ac.abort() },
  })
  assert.deepEqual(got, ['hello', 'hello', 'consumer_joined'])
  assert.equal(mock.callCount(), 2)
  assert.equal(mock.calls[0].arguments[1].headers.Authorization, 'Bearer t0k')
})

test('tokenStore: round trip, clear, and storage that throws reads as empty', t => {
  const m = new Map()
  let store = { getItem: k => m.get(k) ?? null, setItem: (k, v) => m.set(k, v), removeItem: k => m.delete(k) }
  if (!('localStorage' in globalThis)) Object.defineProperty(globalThis, 'localStorage', { configurable: true, get: () => undefined })
  t.mock.getter(globalThis, 'localStorage', () => store)
  tokenStore.set('abc')
  assert.equal(m.get('splitmesh.adminToken'), 'abc')
  assert.equal(tokenStore.get(), 'abc')
  tokenStore.set('')
  assert.equal(tokenStore.get(), '')
  store = { getItem() { throw new Error('denied') }, setItem() { throw new Error('denied') } }
  assert.equal(tokenStore.get(), '')
  tokenStore.set('x') // must not throw
})
