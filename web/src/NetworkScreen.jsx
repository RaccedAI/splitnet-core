import { useMemo } from 'react'
import Chart from './Chart.jsx'
import Downloads from './Downloads.jsx'
import Pipeline from './Pipeline.jsx'
import Stats from './Stats.jsx'
import { fmtMs } from './format.js'
import { timings } from './metrics.js'
import { rangeLabel } from './network.js'

const ms = ns => (ns > 0 ? `${fmtMs(ns)} ms` : '–')
const ago = t => { const s = Math.max(0, Math.round((Date.now() - Date.parse(t)) / 1000)); return Number.isFinite(s) ? `${s} s ago` : '–' }

/**
 * NetworkScreen is the network in detail: the graph, the times of each generated token of the latest answer (ping,
 * compute and transfer on one axis), the consumers as a table, the latency cards with the step log, and the
 * downloads.
 */
export default function NetworkScreen({ graph, error, serverHost, peers, steps, live, rows }) {
  const t = useMemo(() => timings(steps), [steps])
  const series = useMemo(() => [
    { name: 'ping', color: 'var(--s1)', values: t.map(r => r.ping) },
    { name: 'compute', color: 'var(--s2)', values: t.map(r => r.compute) },
    { name: 'transfer', color: 'var(--s3)', values: t.map(r => r.transfer) },
  ], [t])
  const consumers = (graph.model?.chunks ?? []).flatMap(g => (g.consumers ?? []).map(c => ({ ...c, layers: g.layers })))
  return (
    <main className="screen">
      <div className="scroll"><Pipeline graph={graph} error={error} serverHost={serverHost} steps={steps} live={live} /></div>
      <section className="panel">
        <h3>Times per token</h3>
        <p className="muted">
          For each generated token of the latest answer, summed over the stages of its ring: compute is the engine passes,
          transfer the time its frames spent between stages, ping the round trip of the paths they took (the two
          consumers' link, or their bridges for a relayed hop). The prompt's passes are left out.
        </p>
        {t.length
          ? <Chart title="Ping, compute and transfer time of each generated token, in milliseconds" xName="token" unit="ms" series={series} />
          : <p className="muted">Nothing yet: send a message in <a href="#/chat">Chat</a>.</p>}
      </section>
      {consumers.length > 0 && (
        <section className="panel">
          <h3>Consumers</h3>
          <div className="scroll">
            <table className="tab">
              <thead><tr><th>consumer</th><th>layers</th><th>host</th><th>sessions</th><th>ping</th><th>udp</th><th>last seen</th></tr></thead>
              <tbody>
                {consumers.map(c => (
                  <tr key={c.id}>
                    <td title={c.id}>{c.id.split(':').pop()}</td>
                    <td>{rangeLabel(c.layers)}</td>
                    <td>{[c.host, c.addr].filter(Boolean).join(' · ') || '–'}</td>
                    <td>{c.seed ? 'seeds files' : `${c.sessions}/${c.max_sessions}${c.kept ? ` · ${c.kept} kept` : ''}`}</td>
                    <td>{ms(c.rtt_ns)}</td>
                    <td>{c.seed ? '–' : c.nat || 'relay only'}</td>
                    <td>{ago(c.last_seen)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted">
            Ping is the consumer's round trip to its bridge, measured every few seconds.
            {peers?.length > 0 && ` Peer bridges: ${peers.map(p => `${p.host} ${ms(p.rtt_ns)}`).join(', ')}.`}
          </p>
        </section>
      )}
      <Stats steps={steps} />
      <Downloads rows={rows} />
    </main>
  )
}
