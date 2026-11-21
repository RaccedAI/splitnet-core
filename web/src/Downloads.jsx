import { fmtB } from './format.js'
import { rangeLabel } from './network.js'

/** Downloads lists chunk downloads through the bridge (the live rows): progress, average rate and state. */
export default function Downloads({ rows }) {
  if (!rows.length) return null
  return (
    <section className="panel">
      <h3>Downloads</h3>
      <table className="downloads">
        <thead><tr><th>chunk</th><th>consumer → client</th><th>progress</th><th>rate</th><th>state</th></tr></thead>
        <tbody>
          {rows.map(d => {
            const bytes = d.bytes ?? 0, secs = (Date.parse(d.updated) - Date.parse(d.started)) / 1000
            return (
              <tr key={d.id}>
                <td>{d.model}{d.layers ? ` · layers ${rangeLabel(d.layers)}` : ''}</td>
                <td>{d.consumer} → {d.client}</td>
                <td>
                  <progress {...(d.total ? { value: bytes, max: d.total } : {})} /> {fmtB(bytes)}{d.total ? ` / ${fmtB(d.total)}` : ''}
                  {d.file && <small className="muted"> · {d.file}</small>}
                </td>
                <td>{secs > 0 ? `${fmtB(Math.round(bytes / secs))}/s` : '–'}</td>
                <td className={d.state === 'failed' ? 'error' : undefined}>{d.state}{d.msg ? `: ${d.msg}` : ''}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </section>
  )
}
