import { memo, useEffect, useRef, useState } from 'react'
import { unanswered } from './chats.js'
import { renderMarkdown } from './markdown.js'
import { missingLabel } from './network.js'

// memo: older messages keep identical strings, so only the streaming one re-parses per token.
const Markdown = memo(({ text }) => <div className="md" dangerouslySetInnerHTML={{ __html: renderMarkdown(text) }} />)

// unavailable says why chat cannot be used right now, or returns null when it can.
function unavailable(health) {
  if (!health) return 'Connecting to the server…'
  const detail = health.error ? ` (${[health.error.type, health.error.message].filter(Boolean).join(': ')})` : ''
  switch (health.status) {
    case 'ok': return null
    case 'pipeline_incomplete':
      return `Pipeline incomplete: no consumer hosts ${missingLabel(health.split?.missing) || 'some of the layers'}. Chat resumes when one joins.`
    case 'bridge_unavailable': return `The bridge is unavailable${detail}.`
    case 'bridge_unauthorized': return `The bridge does not admit this server's key${detail}.`
    case 'server_unreachable': return 'The server is unreachable.'
    default: return `Server status ${health.status}${detail}.`
  }
}

// Elapsed counts the seconds since a performance.now() time. It ticks by itself, so nothing round it re-renders.
function Elapsed({ since }) {
  const [, tick] = useState(0)
  useEffect(() => {
    const t = setInterval(() => tick(n => n + 1), 1000)
    return () => clearInterval(t)
  }, [])
  return <span aria-hidden="true">{Math.max(0, Math.floor((performance.now() - since) / 1000))} s</span>
}

const seconds = s => (s < 10 ? s.toFixed(1) : Math.round(s))

/**
 * Chat is the conversation of the open chat: it streams the answer with its thinking (open while the model thinks,
 * folded to "Thought for N s" once it answers), shows what it waits for (the server, the first token), and stays
 * disabled while the pipeline is incomplete or the bridge is unavailable. The answering itself lives in useChat, so
 * it goes on when this is hidden; active says this screen is the one shown. onPanel opens a side column on a narrow
 * screen.
 */
export default function Chat({ health, chat, active, onPanel }) {
  const [input, setInput] = useState('')
  const [thinking, setThinking] = useState(false)
  const [temp, setTemp] = useState(0.7)
  const [maxTokens, setMaxTokens] = useState(512)
  const boxRef = useRef(null)
  const stick = useRef(true) // the view follows the answer for as long as it is at its end
  const { msgs, busy, timing } = chat
  const here = busy !== null && busy === chat.id

  useEffect(() => { stick.current = true }, [chat.id, active]) // another chat, or back on this screen: at its end
  useEffect(() => {
    const el = boxRef.current
    if (stick.current) el.scrollTop = el.scrollHeight
  }, [msgs, chat.id, active])

  const down = unavailable(health)

  function send(text, retry) {
    if (!text || busy || down) return
    if (retry == null) setInput('')
    stick.current = true
    chat.send(text, { thinking, temperature: temp, maxTokens }, retry)
  }

  return (
    <section className="chat">
      <div className="chatbar">
        <button type="button" className="secondary" onClick={() => onPanel('history')}>Chats</button>
        <button type="button" className="secondary" onClick={() => onPanel('info')}>Model and network</button>
      </div>
      {down && <div className="banner" role="status">{down}</div>}
      {chat.unsaved && <div className="banner" role="status">Couldn’t save chat history. Recent changes may be lost on reload.</div>}
      <div className="msgs" ref={boxRef}
        onScroll={e => { const el = e.currentTarget; stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60 }}>
        {!msgs.length && (health
          ? <p className="empty">Ask {health.model ?? 'the model'} something. Your chats are kept in this browser only.</p>
          : <div className="skeleton" aria-hidden="true"><i /><i /><i /></div>)}
        {msgs.map((m, i) => {
          const live = here && i === msgs.length - 1 && m.role === 'assistant'
          return (
            <div key={i} className={`msg ${m.role}${live ? ' live' : ''}`}>
              {m.reasoning && (live && !m.content
                ? <div className="think now"><b role="status">Thinking… <Elapsed since={timing.first} /></b>{m.reasoning}</div>
                : (
                  <details className="think">
                    <summary>{m.thought != null ? `Thought for ${seconds(m.thought)} s` : 'Thinking'}</summary>{m.reasoning}
                  </details>
                ))}
              {m.role !== 'assistant' ? m.content
                : m.content ? <Markdown text={m.content} />
                : live && !m.reasoning && (
                  <div className="waiting" role="status">
                    <span className="typing" aria-hidden="true"><i /><i /><i /></span> Waiting for the first token <Elapsed since={timing.t0} />
                  </div>
                )}
              {m.meta && <div className={m.failed ? 'meta error' : 'meta'}>{m.meta}</div>}
              {m.role === 'user' && unanswered(msgs[i + 1]) && (
                <div className="meta"><button type="button" className="secondary" disabled={!!busy || !!down}
                  onClick={() => send(m.content, i)}>Retry</button></div>
              )}
            </div>
          )
        })}
      </div>
      <form className="composer" onSubmit={e => { e.preventDefault(); send(input.trim()) }}>
        <textarea rows={2} value={input} aria-label="Message" placeholder="Ask something… (Enter to send, Shift+Enter for a newline)"
          onChange={e => setInput(e.target.value)}
          onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); e.currentTarget.form.requestSubmit() } }} />
        <div className="row">
          <label><input type="checkbox" checked={thinking} onChange={e => setThinking(e.target.checked)} /> thinking</label>
          <label>temp <input type="number" step="0.1" min="0" max="2" value={temp} onChange={e => setTemp(+e.target.value)} /></label>
          <label>
            max tokens <input type="number" min="1" max={health?.limits?.max_tokens} step="1" value={maxTokens}
              onChange={e => setMaxTokens(+e.target.value)} />
          </label>
          {busy
            ? <button type="button" onClick={chat.stop}>{here ? 'Stop' : 'Stop the other chat'}</button>
            : <button type="submit" disabled={!input.trim() || !!down}>Send</button>}
        </div>
      </form>
    </section>
  )
}
