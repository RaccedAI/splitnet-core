import { test } from 'node:test'
import assert from 'node:assert/strict'
import { activePath, applyEvent, bridgeFor, initialLive, missingLabel, needsRefetch, rangeLabel, ringEdges, sh } from './network.js'

const L = (layer0, layer1) => ({ layer0, layer1 })

test('applyEvent: download events upsert by id, keep rows 60 s after their last event, resync clears', () => {
  const t0 = 1_000_000
  let s = initialLive
  s = applyEvent(s, { seq: 5, kind: 'download_started', time: '2026-10-31T12:00:00Z', download: 'd1', model: 'qwen',
    layers: L(8, 16), consumer: 'c1', host: 'laptop', total: 300 }, t0)
  s = applyEvent(s, { seq: 6, kind: 'download_progress', time: '2026-10-31T12:00:02Z', download: 'd1',
    layers: L(0, 0), file: 'model.safetensors', bytes: 100, total: 300 }, t0 + 2000)
  assert.deepEqual(s.downloads.d1, {
    id: 'd1', model: 'qwen', layers: L(8, 16), consumer: 'c1', client: 'laptop', file: 'model.safetensors', bytes: 100,
    total: 300, started: '2026-10-31T12:00:00Z', updated: '2026-10-31T12:00:02Z', seq: 6, seen: t0 + 2000, state: 'active',
  })
  s = applyEvent(s, { seq: 7, kind: 'download_failed', time: '2026-10-31T12:00:03Z', download: 'd1', layers: L(0, 0), msg: 'consumer left' }, t0 + 3000)
  assert.equal(s.downloads.d1.state, 'failed')
  assert.equal(s.downloads.d1.msg, 'consumer left')
  assert.equal(s.downloads.d1.bytes, 100, 'fields an event omits are kept')

  s = applyEvent(s, { seq: 8, kind: 'download_progress', time: '2026-10-31T12:00:04Z', download: 'd2', layers: L(0, 8), bytes: 1 }, t0 + 4000)
  s = applyEvent(s, { kind: 'tick' }, t0 + 62_999)
  assert.deepEqual(Object.keys(s.downloads), ['d1', 'd2'], 'still inside 60 s of the last event')
  s = applyEvent(s, { kind: 'tick' }, t0 + 63_000)
  assert.deepEqual(Object.keys(s.downloads), ['d2'], 'the failed row expired')
  s = applyEvent(s, { seq: 9, kind: 'consumer_joined', consumer: 'c9' }, t0 + 63_001)
  assert.deepEqual(Object.keys(s.downloads), ['d2'], 'other kinds leave downloads alone')
  assert.equal(applyEvent(s, { kind: 'resync' }, t0 + 63_002), initialLive)
})

test('needsRefetch: structural kinds only', () => {
  const yes = ['hello', 'resync', 'consumer_joined', 'consumer_left', 'server_joined', 'server_left', 'request_pending',
    'request_approved', 'request_denied', 'request_expired', 'split_complete', 'split_incomplete']
  const no = ['download_started', 'download_progress', 'download_done', 'download_failed', 'session_started',
    'session_ended', 'tick', 'hello_world', undefined]
  for (const kind of yes) assert.equal(needsRefetch({ kind }), true, kind)
  for (const kind of no) assert.equal(needsRefetch({ kind }), false, String(kind))
})

test('applyEvent snapshot: fills what events missed, never rolls fresher data back, keeps rows alive while listed', () => {
  const t0 = 2_000_000
  const snap = (bytes, updated, extra = {}) => ({ id: 'd1', model: 'qwen', layers: L(8, 16), consumer: 'c1', client: 'laptop',
    file: 'model.safetensors', bytes, total: 300, started: '2026-10-31T12:00:00Z', updated, ...extra })
  // A page opened mid-download: the first progress event knows no consumer or client; the poll's older snapshot adds
  // them without rolling bytes back.
  let s = applyEvent(initialLive, { seq: 40, kind: 'download_progress', time: '2026-10-31T12:00:09Z', download: 'd1', layers: L(0, 0), bytes: 150, total: 300 }, t0)
  s = applyEvent(s, { kind: 'snapshot', downloads: [snap(120, '2026-10-31T12:00:08Z'), snap(5, '2026-10-31T12:00:08Z', { id: 'd2' })] }, t0 + 100)
  assert.deepEqual(s.downloads.d1, {
    id: 'd1', model: 'qwen', layers: L(8, 16), consumer: 'c1', client: 'laptop', file: 'model.safetensors', bytes: 150,
    total: 300, started: '2026-10-31T12:00:00Z', updated: '2026-10-31T12:00:09Z', seq: 40, seen: t0 + 100, state: 'active',
  })
  assert.deepEqual(Object.keys(s.downloads), ['d1', 'd2'])
  // A fresher snapshot wins (events lost); a snapshot taken before the done event cannot reopen the download.
  s = applyEvent(s, { kind: 'snapshot', downloads: [snap(200, '2026-10-31T12:00:12Z')] }, t0 + 5000)
  assert.deepEqual([s.downloads.d1.bytes, s.downloads.d1.seq], [200, 40])
  s = applyEvent(s, { seq: 41, kind: 'download_done', time: '2026-10-31T12:00:13Z', download: 'd1', layers: L(0, 0), bytes: 300 }, t0 + 6000)
  s = applyEvent(s, { kind: 'snapshot', downloads: [snap(290, '2026-10-31T12:00:13Z')] }, t0 + 7000)
  assert.deepEqual([s.downloads.d1.state, s.downloads.d1.bytes], ['done', 300])
  // A final event wins even when its time is not newer than the snapshot's (a wall-clock step on the bridge).
  const stepped = applyEvent(applyEvent(initialLive, { kind: 'snapshot', downloads: [snap(290, '2026-10-31T12:00:13.001Z')] }, t0),
    { seq: 42, kind: 'download_done', time: '2026-10-31T12:00:13Z', download: 'd1', layers: L(0, 0), bytes: 300 }, t0)
  assert.deepEqual([stepped.downloads.d1.state, stepped.downloads.d1.bytes], ['done', 300])
  // d2 was listed last at t0+100; d1 at t0+7000.
  s = applyEvent(s, { kind: 'snapshot', downloads: null }, t0 + 60_100)
  assert.deepEqual(Object.keys(s.downloads), ['d1'])
  s = applyEvent(s, { kind: 'tick' }, t0 + 67_000)
  assert.deepEqual(Object.keys(s.downloads), [])
})

test('activePath: chunk index -> consumer of the latest step', () => {
  const steps = [
    { hops: [{ chunk: 0, consumer: 'old0' }, { chunk: 1, consumer: 'old1' }, { chunk: 2, consumer: 'old2' }] },
    { hops: [{ chunk: 0, consumer: 'a' }, { chunk: 1, consumer: 'b' }] }, // a restarted session on a 2-chunk path
  ]
  assert.deepEqual([...activePath(steps)], [[0, 'a'], [1, 'b']])
  assert.deepEqual([...activePath([...steps, { hops: [] }, {}])], [[0, 'a'], [1, 'b']], 'tokens that came with the one before')
  assert.equal(activePath([]).size, 0)
})

test('rangeLabel and missingLabel number layers inclusively', () => {
  assert.equal(rangeLabel(L(8, 16)), '8–15')
  assert.equal(rangeLabel(L(3, 4)), '3')
  assert.equal(missingLabel([L(8, 16), L(23, 24)]), 'layers 8–15, 23')
  assert.equal(missingLabel([]), '')
  assert.equal(missingLabel(undefined), '')
})

test('ringEdges: the hops of a step as edges, the latest hop of an edge deciding; the prompt and a one-stage ring have none', () => {
  const h = (chunk, consumer, direct) => ({ chunk, consumer, direct })
  assert.deepEqual(ringEdges({ pos: 9, hops: [h(0, 'a', true), h(1, 'b', false), h(2, 'c', true)] }), [
    { from: 'c', to: 'a', direct: true, closing: true }, { from: 'a', to: 'b', direct: false, closing: false }, { from: 'b', to: 'c', direct: true, closing: false },
  ])
  assert.deepEqual(ringEdges({ pos: 0, hops: [h(0, 'a', false), h(1, 'b', false), h(0, 'a', true), h(1, 'b', true)] }), [
    { from: 'a', to: 'b', direct: true, closing: false }, { from: 'b', to: 'a', direct: true, closing: true },
  ])
  assert.deepEqual(ringEdges({ pos: 3, hops: [h(0, 'a', true)] }), [])
  assert.deepEqual(ringEdges(undefined), [])
})

test('bridgeFor: a loopback bridge is named by the page\'s host when the page came from elsewhere', () => {
  assert.equal(bridgeFor('localhost:7100', '192.168.1.20'), '192.168.1.20:7100')
  assert.equal(bridgeFor('127.0.0.1:7100', 'mesh.example'), 'mesh.example:7100')
  assert.equal(bridgeFor('[::1]:7100', 'mesh.example'), 'mesh.example:7100')
  assert.equal(bridgeFor('localhost:7100', 'localhost'), 'localhost:7100', 'the page is on the bridge\'s machine')
  assert.equal(bridgeFor('bridge.example:7100', '192.168.1.20'), 'bridge.example:7100')
  assert.equal(bridgeFor('localhost.example:7100', 'x'), 'localhost.example:7100', 'not a loopback name')
  assert.equal(bridgeFor(undefined, 'x'), '')
})

test('sh: plain words pass, anything else is single-quoted', () => {
  assert.equal(sh('Qwen3.5-0.8B-Q4_K_M'), 'Qwen3.5-0.8B-Q4_K_M')
  assert.equal(sh('bridge.example:7100'), 'bridge.example:7100')
  assert.equal(sh('m; rm -rf ~'), "'m; rm -rf ~'")
  assert.equal(sh("it's $(x)"), "'it'\\''s $(x)'")
  assert.equal(sh(''), "''")
})
