// The chat history: kept in localStorage, searched in memory. Pure apart from the store, so node --test runs it with a
// fake one. A chat is {id, title, at, msgs}: at is when it last changed (ms), msgs are {role, content, reasoning, meta,
// failed, thought}. Chats are kept newest first.

const KEY = 'splitmesh.chats'

/** loadChats reads the saved chats; a missing, unreadable or foreign value reads as none. */
export function loadChats(store = globalThis.localStorage) {
  try {
    const v = JSON.parse(store?.getItem(KEY) ?? '[]')
    return Array.isArray(v) ? v.filter(c => c && typeof c.id === 'string' && Array.isArray(c.msgs)) : []
  } catch {
    return []
  }
}

/**
 * saveChats writes the chats and returns how many of them the store took.
 * ponytail: one JSON blob, rewritten whole; when the store is full the oldest chats are left out until it fits (they
 * stay on screen until the page reloads). IndexedDB if histories outgrow localStorage's few megabytes.
 */
export function saveChats(chats, store = globalThis.localStorage) {
  for (let keep = chats; ; keep = keep.slice(0, -1)) {
    try {
      store?.setItem(KEY, JSON.stringify(keep))
      return keep.length
    } catch (err) {
      if (err?.name !== 'QuotaExceededError' || !keep.length) return 0 // no storage at all (private mode): this page only
    }
  }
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
