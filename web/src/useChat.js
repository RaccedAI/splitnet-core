import { useCallback, useEffect, useRef, useState } from 'react'
import { streamChat } from './api.js'
import { loadChats, newChatId, nextTurn, saveChats, titleOf } from './chats.js'

/**
 * useChat is the chat session, kept above the screens so that an answer goes on streaming while another screen or
 * another chat is shown. It holds the saved chats (newest first), which of them is open (id; null is a new one that
 * its first message creates), the chat being answered (busy: one generation at a time), the pipeline trace of that
 * generation or of the last one (steps), and when it was sent and first answered (timing, performance.now values).
 * Chats are saved when a turn starts and whenever nothing is streaming; the trace is not saved.
 */
export function useChat(health) {
  const [chats, setChats] = useState(loadChats)
  const [id, setId] = useState(() => chats[0]?.id ?? null)
  const [busy, setBusy] = useState(null)
  const [steps, setSteps] = useState([])
  const [timing, setTiming] = useState(null)
  const [unsaved, setUnsaved] = useState(false)
  const abortRef = useRef(null)
  const last = useRef(chats)

  useEffect(() => {
    if (busy || chats === last.current) return // never write back an empty initial read
    last.current = chats
    setUnsaved(saveChats(chats) < chats.length)
  }, [chats, busy])

  const send = useCallback(async (text, { thinking, temperature, maxTokens }, retry) => {
    if (busy) return
    const cid = id ?? newChatId()
    const prev = chats.find(c => c.id === cid)
    const { history, messages } = nextTurn(prev?.msgs ?? [], text, retry)
    const chat = { id: cid, title: prev?.title ?? titleOf(text), at: Date.now(), msgs: history }
    const rest = chats.filter(c => c.id !== cid)
    setUnsaved(saveChats([chat, ...rest]) < rest.length + 1) // the question survives a reload if saved
    setChats([{ ...chat, msgs: [...history, { role: 'assistant', content: '', reasoning: '' }] }, ...rest])
    setId(cid); setBusy(cid); setSteps([])
    const patch = fn => setChats(cs => cs.map(c => (c.id === cid ? { ...c, msgs: [...c.msgs.slice(0, -1), fn(c.msgs.at(-1))] } : c)))
    const ac = new AbortController()
    abortRef.current = ac
    const t0 = performance.now()
    let first = 0, think0 = 0, thought = null // when the first text came, when thinking began, how long it took (s)
    setTiming({ t0, first: 0 })
    try {
      await streamChat({
        model: health?.model, temperature, max_tokens: maxTokens,
        chat_template_kwargs: { enable_thinking: thinking },
        messages,
      }, {
        signal: ac.signal,
        onDelta: d => {
          const now = performance.now()
          if (!first) { first = now; setTiming({ t0, first }) }
          if (d.reasoning_content && !think0) think0 = now
          if (d.content && think0 && thought === null) thought = (now - think0) / 1000
          patch(m => ({ ...m, content: m.content + (d.content ?? ''), reasoning: m.reasoning + (d.reasoning_content ?? ''),
            ...(thought !== null ? { thought } : {}) }))
        },
        onTrace: st => setSteps(s => [...s, st]), // a replay (attempt above 1) goes on in the same log
        onUsage: (u, finish) => {
          const sec = (performance.now() - t0) / 1000, n = u.completion_tokens
          const cached = u.prompt_tokens_details?.cached_tokens // a kept session of an earlier turn held them
          const reused = cached ? ` · ${cached} of ${u.prompt_tokens} prompt tokens reused` : ''
          patch(m => ({ ...m, meta: `${finish} · ${n} tokens in ${sec.toFixed(1)} s · ${(n / sec).toFixed(1)} tok/s${reused}` }))
        },
      })
    } catch (err) {
      const stopped = err.name === 'AbortError'
      patch(m => ({ ...m, meta: stopped ? 'stopped' : err.message, failed: !stopped }))
    } finally {
      if (think0 && thought === null) patch(m => ({ ...m, thought: (performance.now() - think0) / 1000 })) // it ended while thinking
      setBusy(null)
      abortRef.current = null
    }
  }, [busy, chats, id, health?.model])

  const stop = useCallback(() => abortRef.current?.abort(), [])
  const remove = useCallback(cid => {
    if (cid === busy) abortRef.current?.abort() // its late patches then find no chat
    setChats(cs => cs.filter(c => c.id !== cid))
    setId(cur => (cur === cid ? null : cur))
  }, [busy])

  return { chats, id, msgs: chats.find(c => c.id === id)?.msgs ?? [], busy, steps, timing, unsaved, send, stop, remove, select: setId, create: () => setId(null) }
}
