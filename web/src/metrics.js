// What the charts draw: series from the chat trace, and the model's routed experts from /v1/moe polls. Pure, so node
// --test checks it.
import { sum } from './format.js'

const decode = steps => steps.filter(s => s.pos > 0) // a session's first step (pos 0) is the passes of its prompt

/**
 * timings gives a row per generated token (the prompt's passes are left out: they dwarf a decode step), in
 * milliseconds: what its hops spent computing, what its frames spent between stages (transfer), and the round trips of
 * the paths they took (ping; null when no hop reports one, as from an older bridge).
 */
export function timings(steps) {
  return decode(steps).map(s => {
    const hops = s.hops ?? [], pinged = hops.filter(h => h.ping_ns > 0)
    return {
      compute: sum(hops, h => h.compute_ns) / 1e6,
      transfer: sum(hops, h => h.link_ns ?? 0) / 1e6,
      ping: pinged.length ? sum(pinged, h => h.ping_ns) / 1e6 : null,
    }
  })
}

/**
 * rates gives the tokens per second at each generated token, over the n steps up to it. A token that came with the
 * one before it, from a draft that was right, has no time of its own (step_ns 0): it counts, and the window's time is
 * with the token it came with. A stretch without any time gives no rate.
 */
export function rates(steps, n = 8) {
  const ns = decode(steps).map(s => Math.max(s.step_ns ?? 0, 0))
  return ns.map((_, i) => {
    const w = ns.slice(Math.max(0, i - n + 1), i + 1), t = sum(w, v => v)
    return t > 0 ? (w.length * 1e9) / t : null
  }).filter(v => v !== null)
}

/**
 * axisTicks are the gridline values of an axis from 0 that holds max: at most six, in steps of 1, 2 or 5 times a power
 * of ten, the last one at or above max.
 */
export function axisTicks(max) {
  if (!(max > 0)) return [0, 1]
  const raw = max / 4, p = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 5, 10].find(m => m * p >= raw) * p
  const out = []
  for (let i = 0; (i - 1) * step < max; i++) out.push(+(i * step).toPrecision(12))
  return out
}

/**
 * moeModel stitches a /v1/moe reply into one view of the model, or null when no consumer reports routed experts. rows
 * has one entry per layer some consumer reports: usage is the picks per expert summed over the consumers that count
 * them (null: nobody counts this layer), resident says which experts some consumer has on the GPU (null: all of them,
 * nothing is paged), loads the experts loaded for the layer, slots each paging consumer's experts on the GPU, and paged
 * that a consumer of the layer routes on the host, so it can be steered. offsets are the consumers' steering offsets,
 * totals the sums of their counters, onGPU the share of all experts that are on a GPU.
 */
export function moeModel(reply) {
  const cs = (reply?.consumers ?? []).filter(c => c.moe?.experts > 0)
  if (!cs.length) return null
  const experts = Math.max(...cs.map(c => c.moe.experts))
  const layer0 = Math.min(...cs.map(c => c.layers.layer0)), layer1 = Math.max(...cs.map(c => c.layers.layer1))
  const rows = Array.from({ length: layer1 - layer0 }, (_, i) => (
    { layer: layer0 + i, consumers: [], paged: false, usage: null, resident: null, total: 0, max: 0, loads: 0, slots: [] }))
  const totals = { passes: 0, picks: 0, loads: 0, load_ns: 0, load_bytes: 0 }
  const offsets = new Map()
  let slots = 0, cells = 0
  for (const c of cs) {
    const m = c.moe, E = m.experts, per = (E + 7) >> 3
    const res = m.slots && m.resident ? Uint8Array.from(atob(m.resident), ch => ch.charCodeAt(0)) : null
    for (const k of Object.keys(totals)) totals[k] += m[k] ?? 0
    for (const o of m.offsets ?? []) offsets.set(`${o.layer}:${o.expert}`, o)
    for (let l = c.layers.layer0; l < c.layers.layer1; l++) {
      const r = rows[l - layer0], k = l - c.layers.layer0
      r.consumers.push(c.id)
      r.paged ||= !!m.paged
      r.loads += m.layer_loads?.[k] ?? 0
      cells += E
      slots += m.slots?.[k] ?? E
      if (m.slots) r.slots.push(m.slots[k])
      if (m.counted && m.usage) {
        r.usage ??= new Array(experts).fill(0)
        for (let e = 0; e < E; e++) r.usage[e] += m.usage[k * E + e] ?? 0
      }
      if (res) {
        r.resident ??= new Array(experts).fill(false)
        for (let e = 0; e < E; e++) if ((res[k * per + (e >> 3)] >> (e & 7)) & 1) r.resident[e] = true
      }
    }
  }
  for (const r of rows) if (r.usage) for (const v of r.usage) { r.total += v; if (v > r.max) r.max = v }
  return { experts, used: cs[0].moe.experts_used, layer0, rows, offsets: [...offsets.values()], totals, onGPU: cells ? slots / cells : 1 }
}

/**
 * moeRates turns the totals of successive polls into rates per interval: hit, the share of picks whose expert was on
 * the GPU already; loads per pass; loadMs, the milliseconds of loading per pass. An interval without passes, or one
 * across a consumer's restart (the totals fall), is null.
 */
export function moeRates(history) {
  const hit = [], loads = [], loadMs = []
  for (let i = 1; i < history.length; i++) {
    const a = history[i - 1], b = history[i]
    const dp = b.passes - a.passes, dk = b.picks - a.picks, dl = b.loads - a.loads, dn = b.load_ns - a.load_ns
    const ok = dp > 0 && dk > 0 && dl >= 0 && dn >= 0
    hit.push(ok ? 1 - dl / dk : null)
    loads.push(ok ? dl / dp : null)
    loadMs.push(ok ? dn / dp / 1e6 : null)
  }
  return { hit, loads, loadMs }
}

const pct = v => `${(100 * v).toFixed(v < 0.1 ? 1 : 0)}%`

/** moeFacts reads a few plain sentences out of a model's counted picks; none before anything was picked. */
export function moeFacts(model) {
  const rows = model.rows.filter(r => r.total > 0)
  const picks = sum(rows, r => r.total)
  if (!picks) return []
  const top = Math.ceil(model.experts / 10)
  let never = 0, head = 0, best = null
  for (const r of rows) {
    const sorted = [...r.usage].sort((a, b) => b - a)
    head += sum(sorted.slice(0, top), v => v)
    never += r.usage.filter(v => v === 0).length
    if (!best || r.max / r.total > best.share) best = { layer: r.layer, expert: r.usage.indexOf(r.max), share: r.max / r.total }
  }
  const facts = [
    `${top > 1 ? `The busiest ${top} experts of each layer (a tenth) take` : 'The busiest expert of each layer takes'} ${pct(head / picks)} of the picks.`,
    `${never} of ${rows.length * model.experts} experts were never picked.`,
    `The most used: expert ${best.expert} of layer ${best.layer}, with ${pct(best.share)} of its layer's picks.`,
  ]
  const loads = sum(model.rows, r => r.loads)
  if (loads) {
    const worst = model.rows.reduce((a, r) => (r.loads > a.loads ? r : a))
    facts.push(`Layer ${worst.layer} loads most: ${pct(worst.loads / loads)} of all loads.`)
  }
  return facts
}
