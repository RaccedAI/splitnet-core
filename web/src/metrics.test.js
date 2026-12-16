import { test } from 'node:test'
import assert from 'node:assert/strict'
import { axisTicks, moeFacts, moeModel, moeRates, rates, timings } from './metrics.js'

const hop = (compute_ns, link_ns, ping_ns) => ({ compute_ns, link_ns, ...(ping_ns ? { ping_ns } : {}) })

test('timings: a row per generated token, the prompt left out, ping null when no hop has one', () => {
  const steps = [
    { pos: 0, step_ns: 9e9, hops: [hop(5e9, 1e9, 3e6)] }, // the prompt's passes
    { pos: 7, step_ns: 5e6, hops: [hop(2e6, 1e6, 4e5), hop(1e6, 5e5)] },
    { pos: 8, step_ns: 5e6, hops: [hop(3e6, 2e6), hop(1e6, 0)] },
    { pos: 9, step_ns: 5e6 },
  ]
  assert.deepEqual(timings(steps), [
    { compute: 3, transfer: 1.5, ping: 0.4 },
    { compute: 4, transfer: 2, ping: null },
    { compute: 0, transfer: 0, ping: null },
  ])
})

test('rates: tokens per second over the last n steps', () => {
  const steps = [{ pos: 0, step_ns: 1e9 }, { pos: 5, step_ns: 1e8 }, { pos: 6, step_ns: 1e8 }, { pos: 7, step_ns: 4e8 }]
  assert.deepEqual(rates(steps, 2), [10, 10, 4])
  assert.deepEqual(rates([], 2), [])
  // tokens that came with the one before them, from drafts that were right, count without a time of their own
  const drafted = [{ pos: 0, step_ns: 1e9 }, { pos: 5, step_ns: 0 }, { pos: 6, step_ns: 2e8 }, { pos: 7, step_ns: 0 }, { pos: 8, step_ns: 0 }, { pos: 9, step_ns: 2e8 }]
  assert.deepEqual(rates(drafted, 4), [10, 15, 20, 10])
})

// bits packs per-layer lists of resident experts as the server does: (experts+7)>>3 bytes a layer, low bit first.
function bits(experts, ...layers) {
  const per = (experts + 7) >> 3, b = new Uint8Array(per * layers.length)
  layers.forEach((ids, k) => ids.forEach(e => { b[k * per + (e >> 3)] |= 1 << (e & 7) }))
  return btoa(String.fromCharCode(...b))
}

test('moeModel: consumers stitched by layer, usage and loads summed, the resident bits decoded', () => {
  const reply = { model: 'm', consumers: [
    { id: 'a', layers: { layer0: 0, layer1: 2 }, moe: { experts: 10, experts_used: 2, paged: true, counted: true, bias: 0.5,
      passes: 4, picks: 16, loads: 3, load_ns: 6e6, load_bytes: 100, slots: [4, 6], layer_loads: [1, 2],
      offsets: [{ layer: 1, expert: 9, delta: -100 }],
      usage: [5, 0, 0, 0, 0, 0, 0, 0, 0, 3, /* layer 1 */ 0, 8, 0, 0, 0, 0, 0, 0, 0, 0],
      resident: bits(10, [0, 9], [1, 8]) } },
    { id: 'b', layers: { layer0: 1, layer1: 2 }, moe: { experts: 10, experts_used: 2, paged: true, counted: true, bias: 0,
      passes: 1, picks: 2, loads: 1, load_ns: 1e6, load_bytes: 50, slots: [5], layer_loads: [1],
      usage: [0, 1, 1, 0, 0, 0, 0, 0, 0, 0], resident: bits(10, [2]) } },
    { id: 'c', layers: { layer0: 2, layer1: 3 }, moe: { experts: 10, experts_used: 2, paged: false, counted: false, bias: 0, passes: 9, picks: 0, loads: 0 } },
    { id: 'd', layers: { layer0: 2, layer1: 3 }, bridge: 'ffff' },
    { id: 'e', layers: { layer0: 2, layer1: 3 }, error: 'no answer' },
  ] }
  const m = moeModel(reply)
  assert.equal(m.experts, 10)
  assert.equal(m.used, 2)
  assert.equal(m.layer0, 0)
  assert.deepEqual(m.totals, { passes: 14, picks: 18, loads: 4, load_ns: 7e6, load_bytes: 150 })
  assert.deepEqual(m.offsets, [{ layer: 1, expert: 9, delta: -100 }])
  assert.equal(m.onGPU, (4 + 6 + 5 + 10) / 40)
  const [l0, l1, l2] = m.rows
  assert.deepEqual([l0.total, l0.max, l0.loads, l0.slots, l0.consumers], [8, 5, 1, [4], ['a']])
  assert.deepEqual(l0.resident.flatMap((on, e) => (on ? [e] : [])), [0, 9])
  assert.deepEqual(l1.usage, [0, 9, 1, 0, 0, 0, 0, 0, 0, 0], 'two consumers of one layer add up')
  assert.deepEqual([l1.loads, l1.slots, l1.consumers], [3, [6, 5], ['a', 'b']])
  assert.deepEqual(l1.resident.flatMap((on, e) => (on ? [e] : [])), [1, 2, 8])
  assert.deepEqual([l2.usage, l2.resident, l2.paged, l2.consumers], [null, null, false, ['c']], 'not counted, nothing paged')
  assert.equal(moeModel({ consumers: [{ id: 'x', layers: { layer0: 0, layer1: 1 }, error: 'no answer' }] }), null)
  assert.equal(moeModel(null), null)

  const facts = moeFacts(m)
  assert.equal(facts.length, 4)
  assert.match(facts[0], /^The busiest expert of each layer takes 78% of the picks/) // (5 + 9) / 18, a tenth of 10 experts being one
  assert.match(facts[1], /^16 of 20 experts were never picked/)
  assert.match(facts[2], /expert 1 of layer 1, with 90%/)
  assert.match(facts[3], /^Layer 1 loads most: 75%/)
  assert.deepEqual(moeFacts(moeModel({ consumers: [reply.consumers[2]] })), [])
})

test('moeRates: per interval, null without passes and across a restart', () => {
  const t = (passes, picks, loads, load_ns) => ({ passes, picks, loads, load_ns })
  const r = moeRates([t(0, 0, 0, 0), t(10, 100, 20, 4e7), t(10, 100, 20, 4e7), t(20, 200, 20, 4e7), t(2, 10, 1, 1e6)])
  assert.deepEqual(r.hit, [0.8, null, 1, null])
  assert.deepEqual(r.loads, [2, null, 0, null])
  assert.deepEqual(r.loadMs, [4, null, 0, null])
})

test('axisTicks: clean steps from 0 to at or above the largest value', () => {
  assert.deepEqual(axisTicks(7), [0, 2, 4, 6, 8])
  assert.deepEqual(axisTicks(8), [0, 2, 4, 6, 8])
  assert.deepEqual(axisTicks(0.42), [0, 0.2, 0.4, 0.6])
  assert.deepEqual(axisTicks(100), [0, 50, 100])
  assert.deepEqual(axisTicks(3), [0, 1, 2, 3])
  assert.deepEqual(axisTicks(0), [0, 1])
  assert.deepEqual(axisTicks(NaN), [0, 1])
})
