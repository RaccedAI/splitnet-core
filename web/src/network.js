// Live network state folded from /v1/events, and helpers that read the composition and the chat trace.

const KEEP_MS = 60_000 // a download stays this long after it was last reported (done, failed, or gone quiet)
const REFETCH = /^(hello$|resync$|consumer_|server_|request_|split_)/
const ENDED = { download_done: 'done', download_failed: 'failed' }

/** initialLive is the empty live state: downloads by id, in the order they appeared. */
export const initialLive = { downloads: {} }

/** needsRefetch reports whether an event changes what /v1/network or the request list returns. */
export const needsRefetch = ev => REFETCH.test(ev?.kind ?? '')

// merge copies b's set fields over a (events carry only the fields of their kind).
function merge(a, b) {
  const o = { ...a }
  for (const [k, v] of Object.entries(b)) if (v !== undefined && v !== '') o[k] = v
  return o
}

const updated = d => Date.parse(d?.updated) || 0

/**
 * applyEvent is the reducer of the live state. Downloads are reported two ways, and both fold into one row per id:
 * download_* events (with the event's seq, so the graph animates each progress step) and {kind: 'snapshot',
 * downloads}, the composition's active list from the poll, which fills in what a page opened mid-download never saw
 * in events. The report with the later bridge time wins, the other fills the fields it lacks; done and failed are
 * final, and win whatever their time. A row is dropped 60 s after it was last reported, which also clears downloads whose final event was lost;
 * resync (the bridge restarted) drops them all. Other kinds only prune, so {kind: 'tick'} expires rows when nothing
 * else arrives.
 */
export function applyEvent(state, ev, now = Date.now()) {
  if (ev.kind === 'resync') return initialLive
  const downloads = {}
  for (const [id, d] of Object.entries(state.downloads)) if (now - d.seen < KEEP_MS) downloads[id] = d
  const fold = d => {
    const prev = downloads[d.id]
    const fresher = !prev || d.state !== 'active' || (prev.state === 'active' && updated(d) >= updated(prev))
    downloads[d.id] = { ...(fresher ? merge(prev, d) : merge(d, prev)), seen: now }
  }
  if (ev.kind === 'snapshot') {
    for (const d of ev.downloads ?? []) fold({ ...d, state: 'active' }) // Go sends an empty list as null
  } else if (ev.kind?.startsWith('download_') && ev.download) {
    fold({
      id: ev.download,
      model: ev.model,
      layers: ev.layers?.layer1 ? ev.layers : undefined, // the bridge always sends layers; {0,0} means none
      consumer: ev.consumer,
      client: ev.host,
      file: ev.file,
      bytes: ev.bytes,
      total: ev.total,
      msg: ev.msg,
      started: ev.kind === 'download_started' ? ev.time : undefined,
      updated: ev.time,
      seq: ev.seq,
      state: ENDED[ev.kind] ?? 'active',
    })
  }
  return { ...state, downloads }
}

/**
 * activePath maps each chunk index of the latest trace step to the consumer that served it: the consumers the
 * session in flight is assigned to. A step without hops is a token that came with the one before it (a draft that was
 * right), so the latest step that has some says it.
 */
export function activePath(steps) {
  return new Map((steps.findLast(s => s.hops?.length)?.hops ?? []).map(h => [h.chunk, h.consumer]))
}

/**
 * ringEdges lists the hops of a trace step as edges between consumers, each once: {from, to, direct, closing}, where
 * closing marks the head's frame to the first stage and direct says the frame came over the two consumers' own link
 * instead of through their bridges. The latest hop of an edge decides, so a link that came up mid-step shows. A
 * session's prompt comes from the server and is no edge, and a one-stage ring has none.
 */
export function ringEdges(step) {
  const hops = step?.hops ?? [], head = hops.at(-1)?.consumer, edges = new Map()
  hops.forEach((h, i) => {
    if (i === 0 && step.pos === 0) return
    const from = i === 0 ? head : hops[i - 1].consumer
    if (from !== h.consumer) edges.set(`${from}>${h.consumer}`, { from, to: h.consumer, direct: !!h.direct, closing: h.chunk === 0 })
  })
  return [...edges.values()]
}

/**
 * bridgeFor is the bridge address to put into the commands a visitor copies: the server's own, with the page's host in
 * place of a loopback one when the page itself was opened from elsewhere ("localhost:7100" means nothing over there).
 */
export function bridgeFor(addr, pageHost) {
  const m = /^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.exec(addr ?? '')
  if (!m || !pageHost || ['localhost', '127.0.0.1', '[::1]'].includes(pageHost)) return addr ?? ''
  return pageHost + (m[2] ?? '')
}

/** sh quotes s for a POSIX shell unless it is plainly safe: model ids come from consumers, and the commands are pasted. */
export const sh = s => (/^[\w.,:/@=+-]+$/.test(s) ? s : `'${s.replaceAll("'", `'\\''`)}'`)

/** rangeLabel prints the half-open layer range [a,b) the way the UI numbers layers: "8–15", or "8" for one layer. */
export const rangeLabel = r => (r.layer1 - r.layer0 === 1 ? `${r.layer0}` : `${r.layer0}–${r.layer1 - 1}`)

/** missingLabel names the layer ranges no consumer hosts: "layers 8–15, 24–31" (empty for none). */
export const missingLabel = ranges => (ranges?.length ? `layers ${ranges.map(rangeLabel).join(', ')}` : '')
