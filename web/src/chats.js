// The chat history: kept in localStorage, searched in memory. Pure apart from the store, so node --test runs it with a
// fake one. A chat is {id, title, at, msgs}: at is when it last changed (ms), msgs are {role, content, reasoning, meta,
// failed, thought}. Chats are kept newest first.

const KEY = 'splitmesh.chats'

/** loadChats reads the saved chats; a missing, unreadable or foreign value reads as none. */
export function loadChats(store) {
  try {
    const v = JSON.parse((store ?? globalThis.localStorage)?.getItem(KEY) ?? '[]')
    return Array.isArray(v) ? v.filter(c => c && typeof c.id === 'string' && Array.isArray(c.msgs)) : []
  } catch {
    return []
  }
}

/**
 * saveChats writes the chats and returns how many of them the store took, or -1 if the write failed.
 * A failed setItem leaves the previous snapshot intact. Only trim an initial save to an empty store;
 * never replace saved chats with a partial list or clear them unless the user deleted them.
 */
export function saveChats(chats, store) {
  try {
    store ??= globalThis.localStorage
    if (!store) return -1
    for (let keep = chats; ; keep = keep.slice(0, -1)) {
      try {
        store.setItem(KEY, JSON.stringify(keep))
        return keep.length
      } catch (err) {
        if (err?.name !== 'QuotaExceededError' || keep.length <= 1 || store.getItem(KEY) != null) return -1
      }
    }
  } catch {
    return -1
  }
}

// A reload can leave just the question. Older stopped answers have meta but no failed flag.
export const unanswered = reply => reply?.role !== 'assistant' || reply.failed || reply.meta === 'stopped'

/** nextTurn keeps failures visible in history, but sends only completed pairs and the new question. */
export function nextTurn(msgs, text, retry) {
  const history = msgs.slice(), messages = []
  if (retry != null && history[retry]?.role === 'user' && unanswered(history[retry + 1])) {
    history.length = retry // drop this turn and anything after it; the question is appended below
  }
  for (const [i, m] of history.entries()) {
    const reply = history[i + 1]
    if (m.role !== 'user' || unanswered(reply)) continue
    messages.push({ role: 'user', content: m.content }, { role: 'assistant', content: reply.content,
      ...(reply.reasoning ? { reasoning_content: reply.reasoning } : {}) })
  }
  const question = { role: 'user', content: text }
  return { history: [...history, question], messages: [...messages, question] }
}

/** newChatId makes a chat's id. Not crypto.randomUUID: that is missing on a page served over plain http from a LAN address. */
export const newChatId = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8)

/** titleOf names a chat after its first message. */
export const titleOf = text => text.trim().replace(/\s+/g, ' ').slice(0, 60) || 'New chat'

const oneLine = s => s.replace(/\s+/g, ' ')
const LEAD = 16 // characters of a snippet before its match: few, so the match shows in the narrow history column

/**
 * searchChats returns the chats whose title or message text contains q, ignoring case, in their order: [{chat,
 * snippet}], where snippet is {before, match, after} around the first message that matches (null when only the title
 * does). An empty q returns every chat without a snippet. Thinking is not searched.
 */
export function searchChats(chats, q) {
  q = q.trim()
  if (!q) return chats.map(chat => ({ chat, snippet: null }))
  const re = new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'i') // a regexp, so the match's place is in the text as it is
  const out = []
  for (const chat of chats) {
    let snippet = null
    for (const m of chat.msgs) {
      const text = m.content ?? '', hit = re.exec(text)
      if (hit) {
        const i = hit.index, j = i + hit[0].length
        snippet = { before: (i > LEAD ? '…' : '') + oneLine(text.slice(Math.max(0, i - LEAD), i)).trimStart(), match: hit[0], after: oneLine(text.slice(j, j + 60)) }
        break
      }
    }
    if (snippet || re.test(chat.title ?? '')) out.push({ chat, snippet })
  }
  return out
}
