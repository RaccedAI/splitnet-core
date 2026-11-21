import { test } from 'node:test'
import assert from 'node:assert/strict'
import { downloadFlights, stepFlights } from './flights.js'

const L = (layer0, layer1) => ({ layer0, layer1 })
const hop = (chunk, consumer, layers, t, in_bytes, out_bytes, ns, direct = false, link_ns = 0) =>
  ({ chunk, consumer, layers, t, in_bytes, out_bytes, ns, compute_ns: ns / 2, link_ns, direct })
const model = { hidden: 1024, vocab: 248320 }
const route = fs => fs.map(f => `${f.from}>${f.to}${f.side ? ' side' : ''}${f.back ? ' back' : ''}`)
const decode = direct => ({
  pos: 10, tokens_in: 1, token: 42, piece: ' hi', step_ns: 10e6,
  hops: [hop(0, 'c0a', L(0, 8), 1, 4, 4096, 2e6, direct), hop(1, 'c1b', L(8, 16), 1, 4096, 4096, 2e6, direct), hop(2, 'c3a', L(24, 32), 1, 4096, 4, 2e6, direct)],
})

test('stepFlights: a relayed decode step goes head > bridge > first stage and on through the bridge, then the token to the browser', () => {
  const fs = stepFlights(decode(false), model)
  assert.deepEqual(route(fs), [
    'c3a>bridge back', 'bridge>c0a back', 'c0a>bridge', 'bridge>c1b', 'c1b>bridge', 'bridge>c3a',
    'c3a>bridge back', 'bridge>server back', 'server>browser back',
  ])
  assert.deepEqual(fs.map(f => f.label), [
    '1 tok · 4 B', '1 tok · 4 B', '1×1024 f32 · 4.0 KB', '1×1024 f32 · 4.0 KB', '1×1024 f32 · 4.0 KB', '1×1024 f32 · 4.0 KB',
    'token 42', 'token 42', '" hi"',
  ])
  assert.deepEqual(fs.map(f => [f.delay, f.dur]), fs.map((_, i) => [150 * i, 150]), 'sub-ms legs get the minimum flight, end to end')
})

test('stepFlights: a hop of hidden states is labelled by how it was sent, which its bytes tell', () => {
  const sent = bytes => {
    const step = decode(true)
    step.hops[1].in_bytes = bytes
    return stepFlights(step, model)[1].label
  }
  assert.equal(sent(608), '1×1024 fp4 · 608 B')
  assert.equal(sent(3452), '1×1024 f32 deflate · 3.4 KB')
  assert.equal(sent(4096), '1×1024 f32 · 4.0 KB')
  assert.equal(stepFlights(decode(true))[1].label, '1×0 f32 · 4.0 KB', 'a model of unknown width')
})

test('stepFlights: direct hops fly along the ring, one flight each; peers relay through their own bridges', () => {
  assert.deepEqual(route(stepFlights(decode(true), model)), [
    'c3a>c0a side back', 'c0a>c1b side', 'c1b>c3a side', 'c3a>bridge back', 'bridge>server back', 'server>browser back',
  ])
  const via = new Map([['c0a', 'bridge'], ['c1b', 'peer:p1'], ['c3a', 'peer:p1']])
  assert.deepEqual(route(stepFlights(decode(false), model, via)), [
    'c3a>peer:p1 back', 'peer:p1>bridge back', 'bridge>c0a back', 'c0a>bridge', 'bridge>peer:p1', 'peer:p1>c1b', 'c1b>peer:p1', 'peer:p1>c3a',
    'c3a>peer:p1 back', 'peer:p1>bridge back', 'bridge>server back', 'server>browser back',
  ])
})

test('stepFlights: a prompt comes from the server; between its passes the head tells the first stage to go on; slow steps compress', () => {
  const fs = stepFlights({
    pos: 0, tokens_in: 200, token: 7, piece: 'a', step_ns: 7000e6,
    hops: [
      hop(0, 'c0a', L(0, 8), 128, 512, 524288, 1e9), hop(1, 'c1a', L(8, 16), 128, 524288, 524288, 1e9), hop(2, 'c3a', L(24, 32), 128, 524288, 0, 1e9),
      hop(0, 'c0a', L(0, 8), 72, 288, 294912, 1e9, true), hop(1, 'c1a', L(8, 16), 72, 294912, 294912, 1e9), hop(2, 'c3a', L(24, 32), 72, 294912, 4, 1e9),
    ],
  }, model)
  assert.deepEqual(route(fs), [
    'server>bridge', 'bridge>c0a', 'c0a>bridge', 'bridge>c1a', 'c1a>bridge', 'bridge>c3a',
    'c3a>c0a side back', 'c0a>bridge', 'bridge>c1a', 'c1a>bridge', 'bridge>c3a', 'c3a>bridge back', 'bridge>server back', 'server>browser back',
  ])
  assert.equal(fs[0].label, '128 tok · 512 B')
  assert.equal(fs[6].label, '72 tok · 288 B')
  // 6000 ms of legs squeezed into 2500 ms, plus the minimum flight for the three zero-length legs of the token.
  const last = fs.at(-1)
  assert.equal(Math.round(last.delay + last.dur), 2500 + 3 * 150)
})

test('stepFlights: a one-stage ring only shows the prompt going in and the tokens coming out', () => {
  const one = (pos, tokens_in) => ({ pos, tokens_in, token: 7, piece: 'a', step_ns: 1e6, hops: [hop(0, 'c0', L(0, 24), tokens_in, 4 * tokens_in, 4, 1e6, true)] })
  assert.deepEqual(route(stepFlights(one(0, 5), model)), ['server>bridge', 'bridge>c0', 'c0>bridge back', 'bridge>server back', 'server>browser back'])
  assert.deepEqual(route(stepFlights(one(5, 1), model)), ['c0>bridge back', 'bridge>server back', 'server>browser back'])
  assert.deepEqual(route(stepFlights({ pos: 0, tokens_in: 1, token: 7, piece: 'a', step_ns: 0 }, model)), ['server>browser back'])
})

test('stepFlights: a long prefill (256 passes of 128 tokens over 3 chunks) animates in seconds, not minutes', () => {
  const hops = Array.from({ length: 768 }, (_, i) => hop(i % 3, `c${i % 3}`, L(8 * (i % 3), 8 * (i % 3) + 8), 128, 512, i % 3 === 2 ? 0 : 524288, 1e6))
  const fs = stepFlights({ pos: 0, tokens_in: 32768, token: 7, piece: 'a', step_ns: 800e6, hops }, model)
  assert.equal(fs.length, 2 * 768 + 3)
  const last = fs.at(-1)
  assert.ok(last.delay + last.dur < 2 * 2500, `${last.delay + last.dur} ms`)
})

test('downloadFlights: active downloads with an event get consumer > bridge > pull client, keyed by seq', () => {
  const fs = downloadFlights({
    a: { id: 'a', consumer: 'c1', client: 'laptop', bytes: 50, total: 200, seq: 12, state: 'active' },
    b: { id: 'b', consumer: 'c2', client: 'desk', bytes: 3 << 20, seq: 13, state: 'active' },
    done: { id: 'done', consumer: 'c1', client: 'laptop', bytes: 9, total: 9, seq: 14, state: 'done' },
    snap: { id: 'snap', consumer: 'c1', client: 'laptop', state: 'active' },
  })
  assert.deepEqual(fs.map(f => [f.key, f.from, f.to, f.label, f.delay, f.dur]), [
    ['dl12a', 'c1', 'bridge', '25%', 0, 400], ['dl12b', 'bridge', 'pull:laptop', '25%', 400, 400],
    ['dl13a', 'c2', 'bridge', '3.00 MB', 0, 400], ['dl13b', 'bridge', 'pull:desk', '3.00 MB', 400, 400],
  ])
})
