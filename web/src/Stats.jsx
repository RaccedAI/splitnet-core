import { useMemo } from 'react'
import { download, toCSV } from './export.js'
import { fmtB, fmtMs, sum } from './format.js'
import { rangeLabel } from './network.js'

/**
 * Stats sums up the trace of the chat request in flight or just finished: a latency card per chunk of the path (with
 * the consumer that served its last hop, and how its frames reached it) and the step log, exportable as JSON or CSV.
 * A step's hops are consumer-side times; "links" is the time its frames spent between consumers, measured across
 * their clocks, and a card's ping the mean round trip of the paths its frames came in over.
 */
export default function Stats({ steps }) {
  const chunks = useMemo(() => steps.reduce((n, s) => (s.hops ?? []).reduce((n, h) => Math.max(n, h.chunk + 1), n), 0), [steps])
  const agg = useMemo(() => {
    const a = Array.from({ length: chunks }, () => ({ n: 0, ns: 0, link: 0, ping: 0, pinged: 0, direct: 0, inB: 0, outB: 0, last: null }))
    for (const st of steps) for (const h of st.hops ?? []) {
      const c = a[h.chunk]
      c.n++; c.ns += h.ns; c.link += h.link_ns; c.direct += h.direct ? 1 : 0; c.inB += h.in_bytes; c.outB += h.out_bytes; c.last = h
      if (h.ping_ns > 0) { c.ping += h.ping_ns; c.pinged++ }
    }
    return a
  }, [steps, chunks])
  if (!steps.length) return null

  const cols = Array.from({ length: chunks }, (_, i) => i)
  return (
    <section className="panel">
      <p className="muted">
        prompt {steps[0].tokens_in + (steps[0].cached ?? 0)} tok{steps[0].cached ? ` · ${steps[0].cached} reused` : ''} · {steps.length} steps
        · {fmtB(sum(agg, c => c.outB))} moved between stages · {fmtMs(sum(steps, s => s.step_ns) / steps.length)} ms/step
      </p>
      <div className="cards">
        {agg.map((c, i) => (
          <div key={i} className="card">
            <b>chunk {i}</b>
            {c.last ? <>
              {' '}<small>layers {rangeLabel(c.last.layers)}</small>
              <div className="muted" title={`consumer of the last hop: ${c.last.consumer}`}>{c.last.consumer.split(':').pop()}</div>
              <div>last {fmtMs(c.last.ns)} ms <small>= compute {fmtMs(c.last.compute_ns)} + queue {fmtMs(c.last.ns - c.last.compute_ns)}</small></div>
              <div>mean {fmtMs(c.ns / c.n)} ms · {c.n} passes</div>
              <div>link in {fmtMs(c.link / c.n)} ms <small>{c.pinged > 0 && `· ping ${fmtMs(c.ping / c.pinged)} ms `}· {c.direct}/{c.n} direct</small></div>
              <div>in {fmtB(c.inB)} · out {fmtB(c.outB)}</div>
            </> : <div className="muted">idle</div>}
          </div>
        ))}
      </div>
      <table className="log">
        <caption>
          <button type="button" onClick={() => download('splitmeshai-log.json', JSON.stringify(steps, null, 2), 'application/json')}>export json</button>
          <button type="button" onClick={() => download('splitmeshai-log.csv', toCSV(steps), 'text/csv')}>export csv</button>
        </caption>
        <thead>
          <tr><th>step</th><th>pos</th><th>token</th>{cols.map(i => <th key={i}>c{i} ms</th>)}<th>links</th><th>total</th><th>direct</th></tr>
        </thead>
        <tbody>
          {steps.slice(-50).reverse().map((st, k) => {
            const idx = steps.length - 1 - k, hops = st.hops ?? []
            return (
              <tr key={idx}>
                <td>{st.pos === 0 ? (st.attempt > 1 ? `replay ${st.attempt - 1}` : 'prefill') : idx}</td>
                <td>{st.pos}{st.tokens_in > 1 ? `+${st.tokens_in}` : ''}</td>
                <td title={`id ${st.token}`}>{JSON.stringify(st.piece)}</td>
                {cols.map(i => <td key={i}>{fmtMs(sum(hops.filter(h => h.chunk === i), h => h.ns))}</td>)}
                <td>{fmtMs(sum(hops, h => h.link_ns))}</td>
                <td>{fmtMs(st.step_ns)}</td>
                <td>{hops.filter(h => h.direct).length}/{hops.length}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </section>
  )
}
