import { memo, useEffect, useRef, useState } from 'react'
import { streamChat } from './api.js'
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

/**
 * Chat is the conversation: it streams answers with their thinking, reports the pipeline trace through setSteps, and
 * stays disabled while the pipeline is incomplete or the bridge is unavailable.
 */
export default function Chat({ health, setSteps }) {
  const [msgs, setMsgs] = useState([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [thinking, setThinking] = useState(false)
  const [temp, setTemp] = useState(0.7)
  const [maxTokens, setMaxTokens] = useState(512)
  const abortRef = useRef(null)
  const endRef = useRef(null)
  useEffect(() => { endRef.current?.scrollIntoView({ block: 'end' }) }, [msgs])

  const down = unavailable(health)
  const patchLast = fn => setMsgs(m => [...m.slice(0, -1), fn(m.at(-1))])

  async function send(e) {
    e.preventDefault()
    const text = input.trim()
    if (!text || busy || down) return
    const history = [...msgs, { role: 'user', content: text }]
    setMsgs([...history, { role: 'assistant', content: '', reasoning: '' }])
    setInput(''); setSteps([]); setBusy(true)
    const ac = new AbortController()
    abortRef.current = ac
    const t0 = performance.now()
    try {
      await streamChat({
        model: health?.model, temperature: temp, max_tokens: maxTokens,
        chat_template_kwargs: { enable_thinking: thinking },
        messages: history.map(m => (m.reasoning
          ? { role: m.role, content: m.content, reasoning_content: m.reasoning }
          : { role: m.role, content: m.content })),
      }, {
        signal: ac.signal,
        onDelta: d => patchLast(m => ({ ...m, content: m.content + (d.content ?? ''), reasoning: m.reasoning + (d.reasoning_content ?? '') })),
        onTrace: st => setSteps(s => [...s, st]), // a replay (attempt above 1) goes on in the same log
        onUsage: (u, finish) => {
          const sec = (performance.now() - t0) / 1000, n = u.completion_tokens
          patchLast(m => ({ ...m, meta: `${finish} · ${n} tokens in ${sec.toFixed(1)} s · ${(n / sec).toFixed(1)} tok/s` }))
        },
      })
    } catch (err) {
      const stopped = err.name === 'AbortError'
      patchLast(m => ({ ...m, meta: stopped ? 'stopped' : err.message, failed: !stopped }))
    } finally {
      setBusy(false)
      abortRef.current = null
    }
  }

  return (
    <section className="chat">
      {down && <div className="banner" role="status">{down}</div>}
      <div className="msgs">
        {msgs.map((m, i) => (
          <div key={i} className={`msg ${m.role}`}>
            {m.reasoning && <details className="think"><summary>thinking</summary>{m.reasoning}</details>}
            {m.role === 'assistant' ? <Markdown text={m.content || (busy && i === msgs.length - 1 ? '…' : '')} /> : m.content}
            {m.meta && <div className={m.failed ? 'meta error' : 'meta'}>{m.meta}</div>}
          </div>
        ))}
        <div ref={endRef} />
      </div>
      <form className="composer" onSubmit={send}>
        <textarea rows={2} value={input} placeholder="Ask something… (Enter to send, Shift+Enter for a newline)"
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
            ? <button type="button" onClick={() => abortRef.current?.abort()}>Stop</button>
            : <button type="submit" disabled={!input.trim() || !!down}>Send</button>}
        </div>
      </form>
    </section>
  )
}
