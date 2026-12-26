import { test } from 'node:test'
import assert from 'node:assert/strict'
import { loadChats, saveChats, searchChats, titleOf } from './chats.js'

// fakeStore is a localStorage of at most cap characters per value; a larger one is refused as a browser refuses it.
function fakeStore(cap = Infinity) {
  const m = new Map()
  return {
    getItem: k => m.get(k) ?? null,
    setItem(k, v) {
      if (v.length > cap) throw Object.assign(new Error('full'), { name: 'QuotaExceededError' })
      m.set(k, v)
    },
  }
}

const chat = (id, title, ...texts) => ({ id, title, at: 1, msgs: texts.map((content, i) => ({ role: i % 2 ? 'assistant' : 'user', content })) })

test('saveChats and loadChats: a round trip; a full store keeps the newest chats; garbage reads as none', t => {
  const chats = [chat('c', 'newest', 'x'.repeat(100)), chat('b', 'middle', 'y'.repeat(100)), chat('a', 'oldest', 'z'.repeat(100))]
  const store = fakeStore()
  assert.equal(saveChats(chats, store), 3)
  assert.deepEqual(loadChats(store), chats)

  const small = fakeStore(JSON.stringify(chats.slice(0, 2)).length)
  assert.equal(saveChats(chats, small), 2, 'the oldest did not fit')
  assert.deepEqual(loadChats(small).map(c => c.id), ['c', 'b'])
  assert.equal(saveChats(chats, fakeStore(1)), 0, 'nothing fits')

  const broken = { getItem: () => '{"not":"a list"}', setItem() { throw new Error('denied') } }
  assert.deepEqual(loadChats(broken), [])
  assert.equal(saveChats(chats, broken), 0, 'a store that refuses everything is given up on at once')
  assert.deepEqual(loadChats({ getItem: () => 'not json' }), [])
  assert.deepEqual(loadChats({ getItem: () => '[{"id":"ok","msgs":[]},{"id":7},null]' }), [{ id: 'ok', msgs: [] }])
  t.mock.getter(globalThis, 'localStorage', () => undefined)
  assert.deepEqual(loadChats(), [])
})

test('searchChats: title or message text, any case, with a snippet round the first match', () => {
  const chats = [
    chat('1', 'Primary colors', 'Name three primary colors.', 'Red, yellow and blue.'),
    chat('2', 'Routers', 'How does the MoE router pick?\nWith a softmax (top-k).', 'It scores every expert, then keeps the best eight of them.'),
  ]
  assert.deepEqual(searchChats(chats, '  ').map(r => r.chat.id), ['1', '2'], 'an empty query lists every chat')
  assert.deepEqual(searchChats(chats, 'YELLOW'), [{ chat: chats[0], snippet: { before: 'Red, ', match: 'yellow', after: ' and blue.' } }])
  assert.deepEqual(searchChats(chats, 'routers'), [{ chat: chats[1], snippet: null }], 'only the title matches')
  const [hit] = searchChats(chats, '(top-k)')
  assert.equal(hit.snippet.match, '(top-k)', 'the query is text, not a pattern')
  assert.equal(hit.snippet.before, '…With a softmax ', 'cut to 16 characters, newlines as spaces')
  assert.deepEqual(searchChats(chats, 'zebra'), [])
})

test('titleOf: the first 60 characters on one line', () => {
  assert.equal(titleOf('  Name\n three   colors. '), 'Name three colors.')
  assert.equal(titleOf('x'.repeat(100)).length, 60)
  assert.equal(titleOf('   '), 'New chat')
})
