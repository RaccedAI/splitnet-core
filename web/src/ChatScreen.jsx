import { useMemo, useState } from 'react'
import Chart from './Chart.jsx'
import Chat from './Chat.jsx'
import { searchChats } from './chats.js'
import { fmtMs, sum } from './format.js'
import { rates } from './metrics.js'
import { activePath, rangeLabel } from './network.js'

// when says when a chat last changed: the time today, else the day.
function when(at) {
  const d = new Date(at)
  return d.toDateString() === new Date().toDateString()
    ? d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    : d.toLocaleDateString([], { month: 'short', day: 'numeric' })
}

// History lists the saved chats, newest first, or those the search finds, each with where it matched.
function History({ chat, onPick }) {
  const [q, setQ] = useState('')
  const found = useMemo(() => searchChats(chat.chats, q), [chat.chats, q])
  return (
    <>
      <button type="button" onClick={() => { chat.create(); onPick() }}>New chat</button>
      <input type="search" aria-label="Search chats" placeholder="Search chats" value={q} onChange={e => setQ(e.target.value)} />
      <ul>
        {found.map(({ chat: c, snippet }) => (
          <li key={c.id} className={c.id === chat.id ? 'on' : undefined}>
            <button type="button" className="pick" aria-current={c.id === chat.id ? 'true' : undefined}
              onClick={() => { chat.select(c.id); onPick() }}>
              <b>{c.title}</b>
              <small>{snippet ? <>{snippet.before}<mark>{snippet.match}</mark>{snippet.after}</> : when(c.at)}{c.id === chat.busy && ' · answering…'}</small>
            </button>
            <button type="button" className="del" aria-label={`Delete the chat ${c.title}`} title="Delete"
              onClick={() => { if (confirm(`Delete the chat "${c.title}"? It is only kept in this browser.`)) chat.remove(c.id) }}>×</button>
          </li>
        ))}
      </ul>
      {!found.length && <p className="muted">{q.trim() ? 'No chat matches.' : 'No chats yet.'}</p>}
    </>
  )
}

// ModelCard says what the server's model is, as its consumers report it.
function ModelCard({ health, model }) {
  const ok = health?.status === 'ok'
  const rows = model ? [
    ['Architecture', model.arch],
    ['Layers', model.nlayers],
    ['Hidden size', model.hidden],
    ['Vocabulary', model.vocab?.toLocaleString('en')],
    ['Context', model.context ? `${model.context.toLocaleString('en')} tokens` : null],
    ['Experts', model.experts ? `${model.experts}, ${model.experts_used} per token` : model.arch ? 'none (dense)' : null],
    ['Split', `${model.chunks.length} groups · ${sum(model.chunks, g => g.consumers?.length ?? 0)} consumers`],
  ].filter(r => r[1] != null && r[1] !== '') : []
  return (
    <section className="box">
      <h3>Model</h3>
      <b className="name">{health?.model ?? '…'}</b>
      {health && <span className={ok ? 'state ok' : 'state'}>{ok ? 'ready' : health.status?.replaceAll('_', ' ')}</span>}
      {model
        ? <dl>{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
        : ['ok', 'pipeline_incomplete'].includes(health?.status) && <p className="muted">No consumer hosts it yet.</p>}
    </section>
  )
}

// NetMini is the network at a glance: the model's layer ranges with their consumers (load, ping to the bridge), those
// of the latest answer's path marked.
function NetMini({ model, steps }) {
  const path = useMemo(() => new Set(activePath(steps).values()), [steps])
  return (
    <section className="box">
      <h3>Network</h3>
      {model ? (
        <ul className="groups">
          {model.chunks.map(g => (
            <li key={`${g.layers.layer0}-${g.layers.layer1}`}>
              <span>layers {rangeLabel(g.layers)}</span>
              {(g.consumers ?? []).map(c => (
                <span key={c.id} className={path.has(c.id) ? 'chip on' : 'chip'} title={path.has(c.id) ? `${c.id}\non the path of the latest answer` : c.id}>
                  {path.has(c.id) && '● '}{c.host || c.id.split(':').pop()}
                  <small> {c.seed ? 'seeds files' : `${c.sessions}/${c.max_sessions}`}{c.rtt_ns > 0 && ` · ${fmtMs(c.rtt_ns)} ms`}</small>
                </span>
              ))}
            </li>
          ))}
          {(model.missing ?? []).map(r => <li key={`m${r.layer0}`} className="error">layers {rangeLabel(r)}: no consumer</li>)}
        </ul>
      ) : <p className="muted">Nothing to show yet.</p>}
      <p className="muted">{model && '● on the path of the latest answer · sessions · ping to the bridge. '}<a href="#/network">Details</a></p>
    </section>
  )
}

// Speed is the generation speed of the answer in flight, or of the last one: the figure and its course per token.
function Speed({ steps, timing, busy }) {
  const series = useMemo(() => rates(steps), [steps])
  const decode = steps.filter(s => s.pos > 0), ns = sum(decode, s => Math.max(s.step_ns ?? 0, 0)) // a token from a draft has no time of its own
  const value = busy ? series.at(-1) : ns > 0 ? (decode.length * 1e9) / ns : null
  const first = timing?.first ? `first after ${((timing.first - timing.t0) / 1000).toFixed(1)} s` : null
  return (
    <section className="box">
      <h3>{busy ? 'Speed' : 'Speed of the last answer'}</h3>
      <b className="figure">{value ? value.toFixed(1) : '–'} <small>tok/s</small></b>
      {series.length > 1
        ? <Chart title="Tokens per second at each generated token" xName="token" unit="tok/s" height={130}
            series={[{ name: 'speed', color: 'var(--s1)', values: series }]} />
        : <p className="muted">{busy ? 'Measuring…' : 'Send a message to measure it.'}</p>}
      {steps.length > 0 && (
        <p className="muted">{[`${steps.length} tokens`, first].filter(Boolean).join(' · ')}. The line is the rate over the 8 tokens up to each one.</p>
      )}
    </section>
  )
}

/**
 * ChatScreen is the chat with its two side columns: the history with its search on the left; the model, the network
 * at a glance and the speed on the right. On a narrow screen the chat has the whole width and a side column opens
 * over it. It stays mounted while another screen is shown (hidden), so a draft and the scroll position are kept.
 */
export default function ChatScreen({ hidden, chat, health, model }) {
  const [panel, setPanel] = useState(null) // narrow screens: the side column that is open
  const close = <button type="button" className="secondary close" onClick={() => setPanel(null)}>Back to the chat</button>
  return (
    <main className="chatscreen" hidden={hidden} data-panel={panel ?? undefined}>
      <aside className="history" aria-label="Chats">
        {close}
        <History chat={chat} onPick={() => setPanel(null)} />
      </aside>
      <Chat health={health} chat={chat} active={!hidden} onPanel={setPanel} />
      <aside className="info" aria-label="Model and network">
        {close}
        <ModelCard health={health} model={model} />
        <NetMini model={model} steps={chat.steps} />
        <Speed steps={chat.steps} timing={chat.timing} busy={chat.busy !== null} />
      </aside>
    </main>
  )
}
