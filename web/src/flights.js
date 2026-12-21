// Packet animations of the pipeline graph: the flights of one chat step round the ring, and the download packets.
import { fmtB, sum } from './format.js'
import { pullNodeId } from './layout.js'

const MIN_FLIGHT = 150, MAX_STEP = 2500 // ms: sub-ms legs still get a visible flight, slow steps are compressed
const DOWNLOAD_FLIGHT = 400 // ms per leg; progress events come at most every 500 ms per download

// timed lays legs end to end: each flight starts when the previous one lands. The minimum flight shrinks with the leg
// count, so the minimums add up to at most MAX_STEP and even a long prefill animates in under 2 × MAX_STEP.
function timed(legs) {
  const scale = Math.min(1, MAX_STEP / Math.max(1, sum(legs, l => l.ns / 1e6)))
  const floor = Math.min(MIN_FLIGHT, MAX_STEP / legs.length)
  let delay = 0
  return legs.map(l => {
    const dur = Math.max(floor, (l.ns / 1e6) * scale)
    const f = { ...l, delay, dur }
    delay += dur
    return f
  })
}

/**
 * stepFlights turns one trace step into sequential flights between graph nodes (ids as layoutGraph gives them). A
 * frame reaches each stage from the stage before it, and the first stage from the head: the sampled token of the step
 * before, or "next" between two passes of a prompt. (With several passes of a prompt under way no frame starts the
 * later ones, and the trace does not say which: they are drawn as if the head had sent for each.) A session's prompt reaches its first stage from the server through
 * the bridge. A hop that arrived over a direct link is one flight along the ring's side (side: true); a relayed one
 * goes through the two stages' bridges (via maps a consumer to its bridge's node; the home bridge when it has none).
 * Each flight lasts the link time plus the receiving stage's time. The token then goes head → home bridge → server →
 * browser. hidden only labels the payloads. How the hidden states of a hop were sent is not in the trace: their bytes
 * a value tell (4 raw, about 3.4 deflated, 0.6 in FP4).
 */
export function stepFlights(step, { hidden = 0 } = {}, via = new Map()) {
  const hops = step.hops ?? []
  const head = hops.at(-1)?.consumer
  const bridgeOf = id => via.get(id) ?? 'bridge'
  const legs = []
  hops.forEach((h, i) => {
    const prompt = i === 0 && step.pos === 0 // a session's first frame: its prompt, from the server
    const from = prompt ? 'server' : i === 0 ? head : hops[i - 1].consumer
    if (from === h.consumer) return // a one-stage ring loops inside its consumer
    const per = h.in_bytes / (h.t * hidden), enc = !(per < 4) ? 'f32' : per > 1 ? 'f32 deflate' : 'fp4'
    const label = `${h.chunk ? `${h.t}×${hidden} ${enc}` : `${h.t} tok`} · ${fmtB(h.in_bytes)}`
    const ns = h.link_ns + h.ns, back = !prompt && h.chunk === 0 // back: the leg that closes the ring
    if (h.direct && !prompt) {
      legs.push({ from, to: h.consumer, side: true, back, ns, label })
      return
    }
    const stops = [...new Set([from, prompt ? 'bridge' : bridgeOf(from), bridgeOf(h.consumer), h.consumer])]
    for (let k = 1; k < stops.length; k++) legs.push({ from: stops[k - 1], to: stops[k], back, ns: ns / (stops.length - 1), label })
  })
  if (head) {
    const up = [...new Set([head, bridgeOf(head), 'bridge', 'server'])]
    for (let k = 1; k < up.length; k++) legs.push({ from: up[k - 1], to: up[k], back: true, ns: 0, label: `token ${step.token}` })
  }
  legs.push({ from: 'server', to: 'browser', back: true, ns: 0, label: JSON.stringify(step.piece) })
  return timed(legs)
}

/**
 * downloadFlights gives the latest progress event of every active download a packet consumer → bridge → pull client.
 * Keys carry the event's seq, so each new event restarts the animation.
 */
export function downloadFlights(downloads) {
  return Object.values(downloads)
    .filter(d => d.state === 'active' && d.seq && d.consumer && d.client)
    .flatMap(d => {
      const label = d.total ? `${Math.floor((100 * (d.bytes ?? 0)) / d.total)}%` : fmtB(d.bytes ?? 0)
      return [
        { key: `dl${d.seq}a`, from: d.consumer, to: 'bridge', label, delay: 0, dur: DOWNLOAD_FLIGHT, download: true },
        { key: `dl${d.seq}b`, from: 'bridge', to: pullNodeId(d.client), label, delay: DOWNLOAD_FLIGHT, dur: DOWNLOAD_FLIGHT, download: true },
      ]
    })
}
