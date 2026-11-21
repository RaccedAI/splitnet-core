// Geometry of the pipeline graph, pure so node --test can check it. Positions are % of the graph box.

const X = { browser: 9, server: 26, bridge: 44, groups: 72 } // the groups column is wider: consumers say more
const ROW_DX = 18 // % between the nodes that share the row above the bridge (peer bridges) or under it (pull clients)

/** RING_X is where the ring's direct hops are drawn: the right edge of the consumer column. */
export const RING_X = 91

/** pullNodeId is the graph id of the pull client on host (downloads name their client by host). */
export const pullNodeId = host => `pull:${host}`

/** peerNodeId is the graph id of the peer bridge with that id (a consumer names the bridge it is attached to by it). */
export const peerNodeId = id => `peer:${id}`

/**
 * layoutGraph places the graph of one model. browser, server and bridge (the server's own, the home of its sessions)
 * sit across the middle; the right-hand column holds the model's chunk groups in layer order, each a "group" band with
 * its consumers stacked inside it, and a dashed "missing" node per layer range no consumer hosts. Peer bridges share
 * the row above the bridge and pull clients (connected ones plus the clients of the downloads in flight) the row under
 * it, the first of each right at the bridge and the others to its left. Every consumer links to the bridge it is
 * attached to (its control connection, and the relay its frames take when it has no direct link); peers, missing
 * ranges and pull clients link to the home bridge. modelId picks the model, and only an empty one means the only
 * hosted model (a named model that is not hosted draws no groups); rows is the number of node rows the box must fit;
 * model is the composition used.
 * ponytail: peers and pull clients each share one row, so a fourth one runs off the left edge.
 */
export function layoutGraph(network, modelId, downloads = []) {
  const models = network?.models ?? []
  const model = models.find(m => m.id === modelId) ?? (!modelId && models.length === 1 ? models[0] : null)
  const bands = [
    ...(model?.chunks ?? []).map(group => ({ layers: group.layers, group })),
    ...(model?.missing ?? []).map(layers => ({ layers })),
  ].sort((a, b) => a.layers.layer0 - b.layers.layer0 || b.layers.layer1 - a.layers.layer1)
  const size = b => (b.group ? Math.max(1, b.group.consumers?.length ?? 0) : 1)
  const slots = bands.reduce((n, b) => n + size(b), 0)
  const pulls = network?.pulls ?? [], peers = network?.peers ?? []
  const hosts = [...new Set([...pulls.map(p => p.host), ...downloads.map(d => d.client)].filter(Boolean))]
  const rows = Math.max(1, slots, hosts.length || peers.length ? 3 : 1)
  const y = slot => ((slot + 0.5) / rows) * 100

  const bridge = network?.bridge
  const nodes = [
    { id: 'browser', kind: 'browser', x: X.browser, y: 50 },
    { id: 'server', kind: 'server', x: X.server, y: 50, host: network?.self?.host },
    { id: 'bridge', kind: 'bridge', x: X.bridge, y: 50, host: bridge?.host, addr: bridge?.addr },
  ]
  const links = [{ from: 'browser', to: 'server' }, { from: 'server', to: 'bridge' }]
  peers.forEach((p, i) => {
    nodes.push({ id: peerNodeId(p.id), kind: 'peer', x: X.bridge - i * ROW_DX, y: 50 - 100 / rows, host: p.host, addr: p.addr })
    links.push({ from: 'bridge', to: peerNodeId(p.id) })
  })
  const known = new Set(peers.map(p => p.id))
  let slot = 0
  for (const b of bands) {
    const key = `${b.layers.layer0}-${b.layers.layer1}`, n = size(b)
    if (!b.group) {
      nodes.push({ id: `missing:${key}`, kind: 'missing', x: X.groups, y: y(slot), layers: b.layers })
      links.push({ from: 'bridge', to: `missing:${key}`, dashed: true })
    } else {
      const { embed, head } = b.group
      nodes.push({ id: `group:${key}`, kind: 'group', x: X.groups, y: y(slot + (n - 1) / 2), h: (n / rows) * 100 })
      ;(b.group.consumers ?? []).forEach((c, i) => {
        const via = known.has(c.bridge) ? peerNodeId(c.bridge) : 'bridge'
        nodes.push({ ...c, kind: 'consumer', x: X.groups, y: y(slot + i), layers: b.layers, embed, head, via })
        links.push({ from: via, to: c.id })
      })
    }
    slot += n
  }
  hosts.forEach((host, i) => {
    const id = pullNodeId(host)
    const addr = pulls.find(p => p.host === host)?.addr
    nodes.push({ id, kind: 'pull', x: X.bridge - i * ROW_DX, y: 50 + 100 / rows, host, addr })
    links.push({ from: 'bridge', to: id })
  })
  return { model, rows, nodes, links }
}
