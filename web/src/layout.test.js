import { test } from 'node:test'
import assert from 'node:assert/strict'
import { layoutGraph } from './layout.js'

const L = (layer0, layer1) => ({ layer0, layer1 })
const consumer = id => ({ id, host: `${id}-host`, sessions: 1, max_sessions: 8 })
const round = v => Math.round(v * 100) / 100

// 2×[0,8) 3×[8,16) on a 32-layer model whose [16,24) has no consumer and whose last range [24,32) has one; groups
// arrive out of layer order. c1b is attached to the peer bridge p1, c1c to a bridge this one does not peer with.
const network = {
  bridge: { id: 'b', host: 'hub', addr: '203.0.113.7:7100', role: 'bridge' },
  self: { model: 'qwen', host: 'mac' },
  models: [
    { id: 'other', nlayers: 4, chunks: [{ layers: L(0, 4), embed: true, head: true, consumers: [consumer('o1')] }] },
    {
      id: 'qwen', nlayers: 32, hidden: 1024, vocab: 248320, complete: false, missing: [L(16, 24)],
      chunks: [
        { layers: L(8, 16), consumers: [consumer('c1a'), { ...consumer('c1b'), bridge: 'p1' }, { ...consumer('c1c'), bridge: 'gone' }] },
        { layers: L(24, 32), head: true, consumers: [consumer('c3a')] },
        { layers: L(0, 8), embed: true, consumers: [consumer('c0a'), consumer('c0b')] },
      ],
    },
  ],
  peers: [{ id: 'p1', host: 'far', addr: '192.0.2.9:7100', role: 'bridge' }],
  pulls: [{ id: 'p1', host: 'laptop', addr: '198.51.100.2:5100', role: 'pull' }],
}

test('layoutGraph: the groups in layer order, a dashed missing node, peers above the bridge and pull clients under it', () => {
  const g = layoutGraph(network, 'qwen', [{ id: 'd1', client: 'laptop' }, { id: 'd2', client: 'desk' }])
  assert.equal(g.model.id, 'qwen')
  assert.equal(g.rows, 7) // 2 + 3 + 1 missing + 1
  assert.deepEqual(g.nodes.map(n => [n.id, n.kind, round(n.x), round(n.y)]), [
    ['browser', 'browser', 9, 50],
    ['server', 'server', 26, 50],
    ['bridge', 'bridge', 44, 50],
    ['peer:p1', 'peer', 44, 35.71],
    ['group:0-8', 'group', 72, 14.29],
    ['c0a', 'consumer', 72, 7.14],
    ['c0b', 'consumer', 72, 21.43],
    ['group:8-16', 'group', 72, 50],
    ['c1a', 'consumer', 72, 35.71],
    ['c1b', 'consumer', 72, 50],
    ['c1c', 'consumer', 72, 64.29],
    ['missing:16-24', 'missing', 72, 78.57],
    ['group:24-32', 'group', 72, 92.86],
    ['c3a', 'consumer', 72, 92.86],
    ['pull:laptop', 'pull', 44, 64.29],
    ['pull:desk', 'pull', 26, 64.29],
  ])
  const byId = Object.fromEntries(g.nodes.map(n => [n.id, n]))
  assert.deepEqual([round(byId['group:0-8'].h), round(byId['group:8-16'].h), round(byId['group:24-32'].h)], [28.57, 42.86, 14.29])
  assert.deepEqual([byId.c0a.embed, byId.c0a.layers, byId.c3a.head, byId.c1b.host], [true, L(0, 8), true, 'c1b-host'])
  assert.deepEqual([byId.server.host, byId.bridge.addr, byId['pull:laptop'].addr, byId['pull:desk'].addr, byId['peer:p1'].host],
    ['mac', '203.0.113.7:7100', '198.51.100.2:5100', undefined, 'far'])
  assert.deepEqual([byId.c1a.via, byId.c1b.via, byId.c1c.via], ['bridge', 'peer:p1', 'bridge'], 'a consumer of an unknown bridge hangs off the home bridge')
  assert.deepEqual(g.links.map(l => `${l.from}>${l.to}${l.dashed ? ' dashed' : ''}`), [
    'browser>server', 'server>bridge', 'bridge>peer:p1', 'bridge>c0a', 'bridge>c0b', 'bridge>c1a', 'peer:p1>c1b', 'bridge>c1c',
    'bridge>missing:16-24 dashed', 'bridge>c3a', 'bridge>pull:laptop', 'bridge>pull:desk',
  ])
})

test('layoutGraph: no composition, the only model when none is named, a named model that is not hosted', () => {
  const empty = layoutGraph(null, 'qwen')
  assert.deepEqual([empty.model, empty.rows, empty.nodes.map(n => n.id), empty.links.length], [null, 1, ['browser', 'server', 'bridge'], 2])
  const only = layoutGraph({ models: [network.models[0]] }, '')
  assert.deepEqual(only.nodes.slice(3).map(n => [n.id, round(n.y)]), [['group:0-4', 50], ['o1', 50]])
  assert.equal(layoutGraph(network, 'nope').model, null)
  const notHosted = layoutGraph({ models: [network.models[0]] }, 'qwen') // the only hosted model is another one
  assert.deepEqual([notHosted.model, notHosted.nodes.length], [null, 3])
})
