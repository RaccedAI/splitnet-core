import { useEffect, useMemo, useRef, useState } from 'react'
import { downloadFlights, stepFlights } from './flights.js'
import { fmtMs } from './format.js'
import { RING_X } from './layout.js'
import { activePath, rangeLabel, ringEdges } from './network.js'

const LOOPBACK = ['localhost', '127.0.0.1', '[::1]']
const ROLE = { browser: 'React · SSE', server: 'tokenizer', bridge: 'router · relay', peer: 'peer bridge', pull: 'downloads' }

// lines gives a node's title and its text lines; place is where it runs. A consumer shows its own part of its id
// (the rest names its bridge), how its peers reach it over UDP and its round trip to its bridge.
function lines(n, place) {
  const layers = n.layers && `layers ${rangeLabel(n.layers)}${n.embed ? ' · embed' : ''}${n.head ? ' · head' : ''}`
  const ping = n.rtt_ns > 0 ? ` · ping ${fmtMs(n.rtt_ns)} ms` : ''
  if (n.kind === 'consumer') return [n.id.split(':').pop(), layers, (n.seed ? 'seeds files only' : n.nat ? `udp ${n.nat}` : 'relay only') + ping, place]
  if (n.kind === 'missing') return ['missing', layers, 'no consumer']
  return [n.kind === 'peer' ? 'bridge' : n.kind, ROLE[n.kind], place]
}

// Dots animates flights between graph nodes; flights whose ends are not in the graph are skipped. A side flight runs
// along the ring's edge of the consumer column instead of through the nodes.
function Dots({ flights, at }) {
  return (
    <div className="dots">
      {flights.map((f, j) => {
        const a = at.get(f.from), b = at.get(f.to)
        if (!a || !b) return null
        const x0 = f.side ? RING_X : a.x, x1 = f.side ? RING_X : b.x
        return (
          <span key={f.key ?? j} className={f.download ? 'dot dl' : f.back ? 'dot back' : 'dot'} style={{
            '--x0': `${x0}%`, '--y0': `${a.y}%`, '--x1': `${x1}%`, '--y1': `${b.y}%`, '--dur': `${f.dur}ms`, '--delay': `${f.delay}ms`,
          }}>
            <i>{f.label}</i>
          </span>
        )
      })}
    </div>
  )
}

/**
 * Pipeline draws the network graph from layoutGraph: the consumers the session in flight is assigned to are
 * highlighted, the hops that went over a direct link are drawn as arcs along the ring's side, each trace step flies
 * round the ring, and every download progress event sends a packet consumer → bridge → pull client.
 */
export default function Pipeline({ graph, error, serverHost, steps, live }) {
  const at = useMemo(() => new Map(graph.nodes.map(n => [n.id, n])), [graph])
  const via = useMemo(() => new Map(graph.nodes.filter(n => n.via).map(n => [n.id, n.via])), [graph])
  const path = useMemo(() => new Set(activePath(steps).values()), [steps])
  const edges = useMemo(() => ringEdges(steps.at(-1)), [steps])
  // A node is "local", in place of its host, when it runs on the machine this page is viewed on: the page came from a
  // loopback address, so browser and server share a machine, and the node reports the server's hostname. Elsewhere it
  // shows its hostname, plus its address when the admin token reveals it.
  const here = !!serverHost && LOOPBACK.includes(location.hostname)
  const where = n => {
    if (n.kind === 'browser') return here ? 'local' : ''
    return here && n.host === serverHost ? 'local' : [n.host, n.addr].filter(Boolean).join(' · ')
  }

  // Animate the newest step unless the previous one is still in flight (fast models produce a step every ~30 ms).
  const [anim, setAnim] = useState(null)
  const untilRef = useRef(0)
  useEffect(() => {
    if (!steps.length) { setAnim(null); untilRef.current = 0; return }
    if (performance.now() < untilRef.current) return
    const flights = stepFlights(steps.at(-1), graph.model ?? {}, via)
    const end = flights.at(-1)
    untilRef.current = performance.now() + end.delay + end.dur
    setAnim({ key: steps.length, flights })
  }, [steps]) // not graph: the model only labels payloads, and a poll must not restart the animation

  // A relayed hop lights the lines from its two stages to their bridges; a direct one gets an arc of its own.
  const relayed = new Set(edges.filter(e => !e.direct).flatMap(e => [e.from, e.to]))
  const note = error || (!graph.model ? 'no consumer hosts the server’s model yet'
    : steps.length ? '' : 'send a message to watch each token travel round the ring')
  return (
    <div className="pipeline">
      <div className="graph" style={{ '--rows': graph.rows }}>
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          {graph.links.map(l => {
            const a = at.get(l.from), b = at.get(l.to)
            const cls = l.dashed ? 'dashed' : relayed.has(l.to) ? 'active' : undefined
            return <line key={`${l.from}>${l.to}`} x1={a.x} y1={a.y} x2={b.x} y2={b.y} className={cls} />
          })}
          {edges.filter(e => e.direct).map(e => {
            const a = at.get(e.from), b = at.get(e.to)
            if (!a || !b) return null
            const bulge = e.closing ? 9 : 4 // the leg that closes the ring swings round the others
            return <path key={`${e.from}>${e.to}`} className="ring" d={`M ${RING_X} ${a.y} Q ${RING_X + 2 * bulge} ${(a.y + b.y) / 2} ${RING_X} ${b.y}`} />
          })}
        </svg>
        {graph.nodes.map(n => {
          if (n.kind === 'group') {
            const box = { left: `${n.x}%`, top: `calc(${n.y - n.h / 2}% + 3px)`, height: `calc(${n.h}% - 6px)` }
            return <div key={n.id} className="band" style={box} />
          }
          const [title, ...rest] = lines(n, where(n)).filter(Boolean)
          const load = n.kind === 'consumer' && !n.seed ? `${n.sessions}/${n.max_sessions}` : ''
          return (
            <div key={n.id} className={`node ${n.kind}${path.has(n.id) ? ' active' : ''}`} style={{ left: `${n.x}%`, top: `${n.y}%` }}
              title={[n.kind === 'consumer' ? n.id : title, ...rest, load && `${load} sessions`].filter(Boolean).join('\n')}>
              <b>{title}{load && <span className="load"> {load}</span>}</b>
              {rest.map((l, i) => <small key={i}>{l}</small>)}
            </div>
          )
        })}
        {anim && <Dots key={anim.key} flights={anim.flights} at={at} />}
        <Dots flights={downloadFlights(live)} at={at} />
      </div>
      <p className="muted">
        {note}{' '}
        <span className="legend">
          <i className="sw" /> forward · <i className="sw back" /> closing the ring · <i className="sw dl" /> download · <i className="sw ring" /> direct link
        </span>
      </p>
    </div>
  )
}
