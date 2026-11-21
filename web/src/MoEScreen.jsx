import { useEffect, useMemo, useRef, useState } from 'react'
import { Spark, useWidth } from './Chart.jsx'
import { TokenForm } from './Requests.jsx'
import { getJSON, postJSON } from './api.js'
import { fmtB, fmtMs, fmtN } from './format.js'
import { moeFacts, moeModel, moeRates } from './metrics.js'
import { rangeLabel } from './network.js'

const POLL_MS = 2000, KEEP = 60 // the trends cover the last two minutes of polls
const AFTER_STEER_MS = 1200 // past the server's 1 s cache of /v1/moe, so the next poll is not an answer from before
const ROW = 14 // px of a layer's row in the heatmap: 10 of cells, a track for the experts on the GPU, a gap

const pct = v => `${(100 * v).toFixed(1)}%`
const short = id => id.split(':').pop()
const latest = xs => xs.findLast(v => v != null)
const range = xs => (xs.length ? (Math.min(...xs) === Math.max(...xs) ? `${xs[0]}` : `${Math.min(...xs)}–${Math.max(...xs)}`) : null)

// useDark follows the page's color scheme, so the canvas redraws when it changes.
function useDark() {
  const [dark, setDark] = useState(() => matchMedia('(prefers-color-scheme: dark)').matches)
  useEffect(() => {
    const m = matchMedia('(prefers-color-scheme: dark)'), f = () => setDark(m.matches)
    m.addEventListener('change', f)
    return () => m.removeEventListener('change', f)
  }, [])
  return dark
}

// say describes one cell of the heatmap in words: what the pointer reads, and what the selection shows.
function say(model, offsets, c) {
  const r = model.rows[c.layer - model.layer0]
  if (!r) return ''
  if (!r.usage) return `layer ${c.layer}: its consumer does not count picks`
  const v = r.usage[c.expert] ?? 0, o = offsets.find(o => o.layer === c.layer && o.expert === c.expert)
  return [
    `layer ${c.layer} · expert ${c.expert}: ${v.toLocaleString('en')} picks`,
    r.total ? `${pct(v / r.total)} of the layer's` : null,
    r.resident && (r.resident[c.expert] ? 'on the GPU' : 'not on the GPU'),
    o && `offset ${o.delta > 0 ? '+' : ''}${o.delta}`,
  ].filter(Boolean).join(' · ')
}

/**
 * Heatmap draws the picks of every layer (rows) and expert (columns) in one hue, darker for more, each layer scaled to
 * its own most-picked expert (a head's last layer routes fewer rows than the others). Under each row a thin track
 * marks the experts on the GPU; an expert with a steering offset is framed. Beside each row: the layer's expert loads
 * as a bar, and how many of its experts are on the GPU. The pointer reads a cell and a click selects it for steering;
 * the same numbers are in the table under it, and the steering form takes the layer and the expert as numbers.
 */
function Heatmap({ model, offsets, sel, onSel }) {
  const boxRef = useRef(null), cvRef = useRef(null)
  const w = useWidth(boxRef), dark = useDark()
  const [hover, setHover] = useState(null)
  const { rows, experts: E } = model, h = rows.length * ROW
  const maxLoads = Math.max(1, ...rows.map(r => r.loads))

  useEffect(() => {
    const cv = cvRef.current
    if (!cv || !w) return
    const dpr = window.devicePixelRatio || 1
    cv.width = Math.round(w * dpr)
    cv.height = Math.round(h * dpr)
    const g = cv.getContext('2d'), css = getComputedStyle(cv), color = name => css.getPropertyValue(name).trim()
    const ramp = [1, 2, 3, 4, 5, 6, 7].map(i => color(`--h${i}`)), cw = w / E
    g.scale(dpr, dpr)
    rows.forEach((r, k) => {
      const y = k * ROW
      if (!r.usage) {
        g.fillStyle = color('--box')
        g.fillRect(0, y, w, ROW - 4)
        return
      }
      for (let e = 0; e < E; e++) {
        const v = r.usage[e]
        if (v > 0) {
          g.fillStyle = ramp[Math.min(6, Math.ceil((v / r.max) * 7) - 1)]
          g.fillRect(e * cw, y, cw >= 5 ? cw - 1 : cw, ROW - 4)
        }
      }
      if (r.resident) {
        g.fillStyle = color('--muted')
        for (let e = 0; e < E; e++) if (r.resident[e]) g.fillRect(e * cw, y + ROW - 3, cw, 1.5)
      }
    })
    const frame = (c, stroke, width) => {
      g.strokeStyle = stroke
      g.lineWidth = width
      g.strokeRect(c.expert * cw - 1, (c.layer - model.layer0) * ROW - 1, Math.max(cw, 2) + 2, ROW - 2)
    }
    for (const o of offsets) frame(o, color('--s2'), 2)
    for (const c of [sel, hover]) if (c) frame(c, color('--fg'), 1.5)
  }, [model, offsets, sel, hover, w, h, E, rows, dark])

  const cell = e => {
    const r = e.currentTarget.getBoundingClientRect()
    const k = Math.min(rows.length - 1, Math.max(0, Math.floor((e.clientY - r.top) / ROW)))
    return { layer: model.layer0 + k, expert: Math.min(E - 1, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * E))) }
  }
  const shown = hover ?? sel
  return (
    <>
      <div className="heat">
        <div className="lay"><small>layer</small>{rows.map(r => <span key={r.layer}>{r.layer}</span>)}</div>
        <div className="cells" ref={boxRef}>
          <small>experts 0 to {E - 1}</small>
          <canvas ref={cvRef} style={{ height: h }} role="img"
            aria-label={`Picks of ${rows.length} layers by ${E} experts. The table under it gives each layer's numbers.`}
            onPointerMove={e => setHover(cell(e))} onPointerLeave={() => setHover(null)} onClick={e => onSel(cell(e))} />
        </div>
        <div className="side">
          <small>loads · on the GPU</small>
          {rows.map(r => (
            <span key={r.layer} title={`layer ${r.layer}: ${r.loads.toLocaleString('en')} experts loaded`}>
              <i style={{ width: `${(72 * r.loads) / maxLoads}px` }} />{r.loads ? fmtN(r.loads) : ''}
              <em>{range(r.slots) ?? (r.usage ? 'all' : '')}</em>
            </span>
          ))}
        </div>
      </div>
      <p className="muted readout" role="status">{shown ? say(model, offsets, shown) : 'Point at a cell to read it; click one to steer that expert.'}</p>
      <p className="muted scale">
        fewer picks {[1, 2, 3, 4, 5, 6, 7].map(i => <i key={i} style={{ background: `var(--h${i})` }} />)} more, within each layer
        · <i className="track" /> on the GPU · <i className="framed" /> steered
      </p>
      <details>
        <summary>Table</summary>
        <div className="rows">
          <table>
            <thead><tr><th>layer</th><th>picks</th><th>most picked expert</th><th>loads</th><th>experts on the GPU</th><th>consumers</th></tr></thead>
            <tbody>
              {rows.map(r => (
                <tr key={r.layer}>
                  <td>{r.layer}</td>
                  <td>{r.usage ? r.total.toLocaleString('en') : 'not counted'}</td>
                  <td>{r.total ? `${r.usage.indexOf(r.max)} (${pct(r.max / r.total)})` : '–'}</td>
                  <td>{r.loads.toLocaleString('en')}</td>
                  <td>{range(r.slots) ?? `all ${E}`}</td>
                  <td>{r.consumers.map(short).join(', ')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </>
  )
}

// Tile is one figure with its trend over the recent polls.
function Tile({ label, value, values, note }) {
  return (
    <div className="tile">
      <span>{label}</span>
      <b className="figure">{value}</b>
      {values && <Spark values={values} label={`${label} over the last two minutes`} />}
      <small className="muted">{note}</small>
    </div>
  )
}

/**
 * MoEScreen is the model's mixture of experts as its consumers report it, polled while the screen is open: how well
 * the experts on the GPUs serve the routers' picks, which experts each layer picks, and steering. Steering is what an
 * admin sets per consumer, live: the bias toward the experts on its GPU, and an offset to the router's score of any
 * expert of its layers. It is edited here as a draft and sent with Apply, each consumer getting its bias and the
 * offsets of its own layers.
 */
export default function MoEScreen({ modelId, arch, token, rejected, onToken, onRejected }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [history, setHistory] = useState([]) // the model's totals at each poll
  const [rev, setRev] = useState(0) // a steer restarts the polling
  const [sel, setSel] = useState(null) // the cell picked for steering: {layer, expert}
  const [delta, setDelta] = useState(2)
  const [draft, setDraft] = useState(null) // {offsets, bias: {consumer: bias}} while it differs from what runs
  const [applying, setApplying] = useState(false)
  const [failed, setFailed] = useState([])

  useEffect(() => {
    let stopped = false, timer
    const poll = async () => {
      try {
        const r = await getJSON('/v1/moe')
        if (stopped) return
        const t = moeModel(r)?.totals
        setData(r)
        setError('')
        if (t) setHistory(h => [...h.slice(1 - KEEP), t])
      } catch (err) {
        if (!stopped) setError(err.message)
      }
      if (!stopped) timer = setTimeout(poll, POLL_MS)
    }
    timer = setTimeout(poll, rev ? AFTER_STEER_MS : 0)
    return () => { stopped = true; clearTimeout(timer) }
  }, [rev])

  const model = useMemo(() => moeModel(data), [data])
  const trends = useMemo(() => moeRates(history), [history])
  const reports = (data?.consumers ?? []).filter(c => c.moe?.experts > 0)
  const running = useMemo(() => ({ offsets: model?.offsets ?? [], bias: Object.fromEntries(reports.map(c => [c.id, c.moe.bias ?? 0])) }), [data]) // model and reports derive from data
  const cur = draft ?? running

  if (!model) {
    const others = (data?.consumers ?? []).filter(c => c.error || c.bridge)
    return (
      <main className="screen">
        <section className="panel">
          <h3>Mixture of experts</h3>
          {error ? <p className="error">{error}</p>
            : !data ? <p className="muted">Asking the consumers…</p>
            : others.length ? others.map(c => <p key={c.id} className="muted">{short(c.id)} (layers {rangeLabel(c.layers)}): {c.error || `attached to the peer bridge ${c.bridge}: open that bridge's page`}</p>)
            : <p className="muted">No consumer of {modelId ?? 'the model'} reports routed experts: the model is dense{arch ? ` (${arch})` : ''}, or its consumers are older than this screen.</p>}
        </section>
      </main>
    )
  }

  const { totals } = model, E = model.experts, facts = moeFacts(model)
  const counted = model.rows.some(r => r.usage)
  const row = sel && model.rows[sel.layer - model.layer0]
  const why = !sel ? 'Pick an expert: click a cell, or type its layer and number.'
    : !row ? `No consumer reports layer ${sel.layer}.`
    : !row.paged ? `Layer ${sel.layer} is on a consumer that routes on its GPU; start it with -gpu-weights to steer it.`
    : !(sel.expert >= 0 && sel.expert < E) ? `Experts are numbered 0 to ${E - 1}.`
    : !(delta >= -100 && delta <= 100) ? 'An offset is between -100 and 100.' : ''
  const edit = change => setDraft({ ...cur, ...change })
  const setOffset = d => edit({ offsets: [...cur.offsets.filter(o => o.layer !== sel.layer || o.expert !== sel.expert), ...(d ? [{ layer: sel.layer, expert: sel.expert, delta: d }] : [])] })

  async function apply() {
    setApplying(true)
    const errs = []
    let denied = false
    for (const c of reports.filter(c => c.moe.paged)) {
      const { layer0, layer1 } = c.layers
      try {
        const now = await postJSON('/v1/moe/steer', { consumer: c.id, bias: cur.bias[c.id] ?? 0, offsets: cur.offsets.filter(o => o.layer >= layer0 && o.layer < layer1) }, { token })
        if (now?.id) setData(d => ({ ...d, consumers: d.consumers.map(x => (x.id === now.id ? now : x)) }))
      } catch (err) {
        if (err.status === 401) { denied = true; onRejected(); break }
        errs.push(`${short(c.id)}: ${err.message}`)
      }
    }
    setApplying(false)
    setFailed(errs)
    if (!errs.length && !denied) setDraft(null) // else the draft stays, to be applied again
    setRev(r => r + 1)
  }

  return (
    <main className="screen">
      <section className="panel">
        <h3>{data.model ?? modelId} · {E} experts, {model.used} per token</h3>
        {error && <p className="error">{error}</p>}
        <div className="tiles">
          <Tile label="Picks served from the GPU" value={totals.picks ? pct(latest(trends.hit) ?? 1 - totals.loads / totals.picks) : '–'} values={trends.hit}
            note={totals.picks ? `${pct(1 - totals.loads / totals.picks)} since the consumers loaded` : 'no pass yet'} />
          <Tile label="Expert loads per pass" value={totals.passes ? (latest(trends.loads) ?? totals.loads / totals.passes).toFixed(1) : '–'} values={trends.loads}
            note={`${fmtN(totals.loads)} loads, ${fmtB(totals.load_bytes)} since they loaded`} />
          <Tile label="Loading time per pass" value={totals.passes ? `${fmtMs((latest(trends.loadMs) ?? totals.load_ns / totals.passes / 1e6) * 1e6)} ms` : '–'} values={trends.loadMs}
            note={totals.passes ? `${fmtMs(totals.load_ns / totals.passes)} ms since they loaded` : 'no pass yet'} />
          <Tile label="Experts on the GPU" value={pct(model.onGPU)} note={`of ${model.rows.length} layers × ${E} experts`} />
        </div>
      </section>

      <section className="panel">
        <h3>Picks by layer and expert</h3>
        {!counted && (
          <p className="muted">
            No consumer counts its routers' picks. One started with <code>-gpu-weights</code> does (its experts are paged, and it can
            be steered); <code>-expert-stats</code> counts on a consumer that holds every expert on its GPU.
          </p>
        )}
        <Heatmap model={model} offsets={cur.offsets} sel={sel} onSel={setSel} />
        {facts.length > 0 && <ul className="facts">{facts.map(f => <li key={f}>{f}</li>)}</ul>}
      </section>

      <section className="panel steer">
        <h3>Steering</h3>
        <p className="muted">
          An offset is added to the router's score of one expert in one layer: above 0 it is picked and weighted more, -100
          mutes it. The bias leans a consumer's routers to the experts already on its GPU, which saves loads. Both apply to
          every session through that consumer, until it restarts.
        </p>
        {rejected && <p className="error">The server rejected the admin token (401), so it was cleared.</p>}
        {!token ? <TokenForm onToken={onToken} /> : <>
          <form className="row" onSubmit={e => { e.preventDefault(); if (!why) setOffset(delta) }}>
            <label>layer <input type="number" min={model.layer0} max={model.layer0 + model.rows.length - 1} value={sel?.layer ?? ''}
              onChange={e => setSel({ layer: +e.target.value, expert: sel?.expert ?? 0 })} /></label>
            <label>expert <input type="number" min="0" max={E - 1} value={sel?.expert ?? ''}
              onChange={e => setSel({ layer: sel?.layer ?? model.layer0, expert: +e.target.value })} /></label>
            <label>offset <input type="number" min="-100" max="100" step="0.5" value={delta} onChange={e => setDelta(+e.target.value)} /></label>
            <button disabled={!!why}>Set</button>
            <button type="button" className="secondary" disabled={!!why} onClick={() => setOffset(-100)}>Mute</button>
            <small className="muted">{why}</small>
          </form>
          {cur.offsets.length > 0 && (
            <ul className="chips">
              {cur.offsets.map(o => (
                <li key={`${o.layer}:${o.expert}`}>
                  <button type="button" className="link" onClick={() => setSel({ layer: o.layer, expert: o.expert })}>layer {o.layer} · expert {o.expert}</button>
                  <b>{o.delta > 0 ? '+' : ''}{o.delta}</b>
                  <button type="button" className="del" aria-label={`Remove the offset of layer ${o.layer}, expert ${o.expert}`}
                    onClick={() => edit({ offsets: cur.offsets.filter(x => x !== o) })}>×</button>
                </li>
              ))}
            </ul>
          )}
          <div className="row">
            <button type="button" disabled={!draft || applying} onClick={apply}>{applying ? 'Applying…' : 'Apply'}</button>
            <button type="button" className="secondary" disabled={!draft || applying} onClick={() => { setDraft(null); setFailed([]) }}>Revert</button>
            <button type="button" className="secondary" disabled={!cur.offsets.length || applying} onClick={() => edit({ offsets: [] })}>Clear offsets</button>
            <small className="muted">{draft ? 'Not applied yet.' : 'This is what the consumers run.'}</small>
            <button type="button" className="link" onClick={() => onToken('')}>forget the admin token</button>
          </div>
          {failed.map(f => <p key={f} className="error">{f}</p>)}
        </>}
      </section>

      <section className="panel">
        <h3>Consumers</h3>
        <div className="scroll">
          <table className="tab">
            <thead><tr><th>consumer</th><th>layers</th><th>host</th><th>experts on the GPU</th><th>served from the GPU</th><th>loads</th><th>loaded</th><th>bias</th></tr></thead>
            <tbody>
              {(data.consumers ?? []).map(c => {
                const m = c.moe
                if (!m) return (
                  <tr key={c.id}>
                    <td title={c.id}>{short(c.id)}</td><td>{rangeLabel(c.layers)}</td><td>{c.host}</td>
                    <td colSpan="5" className="muted">{c.error || (c.bridge ? `attached to the peer bridge ${c.bridge}: open that bridge's page` : 'no report')}</td>
                  </tr>
                )
                return (
                  <tr key={c.id}>
                    <td title={c.id}>{short(c.id)}</td>
                    <td>{rangeLabel(c.layers)}</td>
                    <td>{c.host}</td>
                    <td>{m.slots ? `${range(m.slots)} of ${m.experts} per layer` : 'all'}{!m.counted && ' · picks not counted'}</td>
                    <td>{m.picks ? pct(1 - m.loads / m.picks) : '–'}</td>
                    <td>{fmtN(m.loads ?? 0)}</td>
                    <td>{fmtB(m.load_bytes ?? 0)}</td>
                    <td>{token && m.paged
                      ? <input type="number" min="0" max="100" step="0.1" aria-label={`Bias of ${short(c.id)}`} value={cur.bias[c.id] ?? 0}
                          onChange={e => edit({ bias: { ...cur.bias, [c.id]: Math.min(100, Math.max(0, +e.target.value)) } })} />
                      : m.paged ? m.bias : <span className="muted" title="It routes on its GPU: start it with -gpu-weights to steer it">–</span>}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>
    </main>
  )
}
