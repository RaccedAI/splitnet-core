import { useEffect, useRef, useState } from 'react'
import { axisTicks } from './metrics.js'

/** useWidth is the content width of ref's element, kept current (0 while it is not laid out). */
export function useWidth(ref) {
  const [w, setW] = useState(0)
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width))
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [ref])
  return w
}

// path draws values as a line; a null value is a gap.
function path(values, x, y) {
  let d = '', pen = false
  values.forEach((v, i) => {
    if (v == null) { pen = false; return }
    d += `${pen ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`
    pen = true
  })
  return d
}

const lastOf = values => { for (let i = values.length - 1; i >= 0; i--) if (values[i] != null) return i; return -1 }
const fmt = v => (v == null ? '–' : v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2))
const L = 40, T = 8, B = 24 // room for the y labels, above the plot, and for the x labels

/**
 * Chart draws series ([{name, color, values}], a null value is a gap) as lines over their index, on one y axis from 0.
 * Two or more series get a legend, and their names at the line ends when those are far enough apart to carry them. A
 * crosshair follows the pointer (or the arrow keys, when the chart has the focus) and reads every series at that
 * index; the same values are in the table under it. unit follows the values, xName names the index ("token").
 */
export default function Chart({ series, title, unit = '', xName = '', height = 200 }) {
  const ref = useRef(null), w = useWidth(ref)
  const [at, setAt] = useState(null) // the index under the crosshair
  const [table, setTable] = useState(false)
  let n = 0, max = 0
  for (const s of series) {
    n = Math.max(n, s.values.length)
    for (const v of s.values) if (v > max) max = v
  }
  const ticks = axisTicks(max), top = ticks.at(-1), plotH = height - T - B
  const y = v => T + plotH * (1 - v / top)
  const ends = series.map(s => lastOf(s.values))
  const endY = series.flatMap((s, k) => (ends[k] < 0 ? [] : [y(s.values[ends[k]])])).sort((a, b) => a - b)
  const named = series.length > 1 && w > 420 && endY.every((v, k) => k === 0 || v - endY[k - 1] >= 14)
  const plotW = Math.max(1, w - L - (named ? 76 : 12))
  const x = i => L + (n > 1 ? (i / (n - 1)) * plotW : plotW / 2)
  const i = at == null || !n ? null : Math.min(at, n - 1)
  const move = d => setAt(a => Math.max(0, Math.min(n - 1, (a ?? n - 1) + d)))
  const keys = { ArrowLeft: () => move(-1), ArrowRight: () => move(1), Home: () => setAt(0), End: () => setAt(n - 1), Escape: () => setAt(null) }

  return (
    <div className="chart" ref={ref}>
      {series.length > 1 && (
        <div className="keys">{series.map(s => <span key={s.name}><i style={{ background: s.color }} />{s.name}</span>)}</div>
      )}
      <div className="plot">
        {w > 0 && n > 0 && (
          <svg width={w} height={height} role="img" aria-label={`${title}. Arrow keys read its values.`} tabIndex={0}
            onPointerMove={e => setAt(Math.max(0, Math.round(((e.clientX - e.currentTarget.getBoundingClientRect().left - L) / plotW) * (n - 1))))}
            onPointerLeave={() => setAt(null)} onBlur={() => setAt(null)} onFocus={() => setAt(a => a ?? n - 1)}
            onKeyDown={e => { if (keys[e.key]) { e.preventDefault(); keys[e.key]() } }}>
            {ticks.map(t => (
              <g key={t}>
                <line className="grid" x1={L} x2={L + plotW} y1={y(t)} y2={y(t)} />
                <text className="tick" x={L - 6} y={y(t)} dy="0.32em" textAnchor="end">{t}</text>
              </g>
            ))}
            {axisTicks(n).filter(t => Number.isInteger(t) && t >= 1 && t <= n).map(t => (
              <text key={t} className="tick" x={x(t - 1)} y={height - 6} textAnchor="middle">{t}</text>
            ))}
            {series.map(s => <path key={s.name} className="line" d={path(s.values, x, y)} style={{ stroke: s.color }} />)}
            {series.map((s, k) => ends[k] >= 0 && (
              <circle key={s.name} className="pt" cx={x(ends[k])} cy={y(s.values[ends[k]])} r="4" style={{ fill: s.color }} />
            ))}
            {named && series.map((s, k) => ends[k] >= 0 && (
              <text key={s.name} className="endname" x={x(ends[k]) + 9} y={y(s.values[ends[k]])} dy="0.32em">{s.name}</text>
            ))}
            {i != null && <line className="cross" x1={x(i)} x2={x(i)} y1={T} y2={T + plotH} />}
            {i != null && series.map(s => s.values[i] != null && (
              <circle key={s.name} className="pt" cx={x(i)} cy={y(s.values[i])} r="4" style={{ fill: s.color }} />
            ))}
          </svg>
        )}
        {i != null && (
          <div className="tip" style={x(i) > w / 2 ? { right: w - x(i) + 12 } : { left: x(i) + 12 }}>
            <small>{xName} {i + 1}</small>
            {series.map(s => (
              <div key={s.name}><i style={{ background: s.color }} /><b>{fmt(s.values[i])}{s.values[i] != null && unit && ` ${unit}`}</b> {s.name}</div>
            ))}
          </div>
        )}
      </div>
      <details onToggle={e => setTable(e.currentTarget.open)}>
        <summary>Table</summary>
        {table && (
          <div className="rows">
            <table>
              <thead><tr><th>{xName}</th>{series.map(s => <th key={s.name}>{s.name}{unit && `, ${unit}`}</th>)}</tr></thead>
              <tbody>
                {Array.from({ length: n }, (_, r) => (
                  <tr key={r}><td>{r + 1}</td>{series.map(s => <td key={s.name}>{fmt(s.values[r])}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </details>
    </div>
  )
}

/**
 * Spark is a stat tile's trend: values as a quiet line from 0 with the latest one marked. It has no axis and no hover;
 * the tile's figure says the value.
 */
export function Spark({ values, label, height = 32 }) {
  const ref = useRef(null), w = useWidth(ref)
  const last = lastOf(values), n = values.length
  let max = 0
  for (const v of values) if (v > max) max = v
  const x = i => 5 + (n > 1 ? (i / (n - 1)) * (w - 10) : (w - 10) / 2)
  const y = v => 5 + (height - 10) * (1 - (max ? v / max : 0))
  return (
    <div className="spark" ref={ref} style={{ height }}>
      {w > 0 && last >= 0 && (
        <svg width={w} height={height} role="img" aria-label={label}>
          <path className="line quiet" d={path(values, x, y)} />
          <circle className="pt" cx={x(last)} cy={y(values[last])} r="4" />
        </svg>
      )}
    </div>
  )
}
