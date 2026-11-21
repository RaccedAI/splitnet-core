import { useCallback, useEffect, useReducer, useState } from 'react'
import ChatScreen from './ChatScreen.jsx'
import ConnectScreen from './ConnectScreen.jsx'
import MoEScreen from './MoEScreen.jsx'
import NetworkScreen from './NetworkScreen.jsx'
import { getHealth, getJSON, subscribeEvents, tokenStore } from './api.js'
import { sum } from './format.js'
import { layoutGraph } from './layout.js'
import { applyEvent, initialLive, needsRefetch } from './network.js'
import { useChat } from './useChat.js'

const POLL_MS = 5000, REFETCH_MS = 250
const SCREENS = [['chat', 'Chat'], ['network', 'Network'], ['moe', 'MoE'], ['connect', 'Connect']]

// screenOf is the screen the address names (#/network, #/moe, #/connect); anything else is the chat.
function screenOf() {
  const s = location.hash.replace(/^#\/?/, '')
  return SCREENS.some(([k]) => k === s) ? s : 'chat'
}

// headline sums up the server and its model's composition for the page header.
function headline(health, model) {
  if (!health) return '…'
  const status = health.status && health.status !== 'ok' ? health.status.replaceAll('_', ' ') : null
  const consumers = sum(model?.chunks ?? [], g => g.consumers?.length ?? 0)
  const groups = model?.chunks && `${model.chunks.length} groups · ${consumers} consumers · ${model.nlayers} layers · hidden ${model.hidden}`
  return [health.model, status, groups].filter(Boolean).join(' · ')
}

/**
 * App is the shell: the header with the four screens' links, and the screen the address names. It owns what the
 * screens share and what must outlive them: the server's health, the bridge composition, the live state folded from
 * the event stream, the admin token, and the chat session with the trace of its latest answer. It polls /health and
 * /v1/network every 5 s, and 250 ms after an event that changes the composition. The chat screen stays mounted
 * (hidden) under the others, so its draft and scroll position are kept.
 */
export default function App() {
  const [screen, setScreen] = useState(screenOf)
  const [token, setToken] = useState(tokenStore.get)
  const [rejected, setRejected] = useState(false)
  const [health, setHealth] = useState(null)
  const [network, setNetwork] = useState(null)
  const [netError, setNetError] = useState('')
  const [live, dispatch] = useReducer(applyEvent, initialLive)
  const [rev, setRev] = useState(0) // counts refreshes; the request list reloads on each
  const [asked, setAsked] = useState(false) // a machine asked to join since Connect was last open
  const chat = useChat(health)

  useEffect(() => {
    const f = () => setScreen(screenOf())
    addEventListener('hashchange', f)
    return () => removeEventListener('hashchange', f)
  }, [])
  useEffect(() => { if (screen === 'connect') setAsked(false) }, [screen, asked])

  const saveToken = useCallback(t => { tokenStore.set(t); setToken(t); setRejected(false) }, [])
  const rejectToken = useCallback(() => { tokenStore.set(''); setToken(''); setRejected(true) }, [])

  const refresh = useCallback(async () => {
    const [h, n] = await Promise.allSettled([getHealth(), getJSON('/v1/network', { token })])
    setHealth(h.status === 'fulfilled' ? h.value : { status: 'server_unreachable' })
    if (n.status === 'fulfilled') {
      setNetwork(n.value)
      setNetError('')
      dispatch({ kind: 'snapshot', downloads: n.value.downloads })
    } else if (n.reason.status === 401 && token) {
      rejectToken()
    } else {
      setNetwork(null)
      setNetError(n.reason.message)
    }
    setRev(r => r + 1)
  }, [token, rejectToken])

  // Poll, and expire finished downloads even when no events arrive.
  useEffect(() => {
    refresh()
    const t = setInterval(() => { refresh(); dispatch({ kind: 'tick' }) }, POLL_MS)
    return () => clearInterval(t)
  }, [refresh])

  // Fold events into the live state; a structural one refetches shortly after, so bursts cost one refetch.
  useEffect(() => {
    const ac = new AbortController()
    let timer = null
    subscribeEvents({
      token, signal: ac.signal,
      onEvent: ev => {
        dispatch(ev)
        if (ev.kind === 'request_pending') setAsked(true)
        if (needsRefetch(ev) && !timer) timer = setTimeout(() => { timer = null; refresh() }, REFETCH_MS)
      },
    })
    return () => { ac.abort(); clearTimeout(timer) }
  }, [token, refresh])

  const rows = Object.values(live.downloads)
  const graph = layoutGraph(network, network?.self?.model ?? health?.model, rows.filter(d => d.state === 'active'))
  return (
    <div className="app">
      <header>
        <b>splitmeshai</b>
        <nav aria-label="Screens">
          {SCREENS.map(([k, label]) => (
            <a key={k} href={`#/${k}`} aria-current={screen === k ? 'page' : undefined}>
              {label}{k === 'connect' && asked && <i className="badge" role="img" aria-label="a machine asks to join" />}
            </a>
          ))}
        </nav>
        <small>{headline(health, graph.model)}</small>
      </header>
      <ChatScreen hidden={screen !== 'chat'} chat={chat} health={health} model={graph.model} />
      {screen === 'network' && (
        <NetworkScreen graph={graph} error={netError} serverHost={network?.self?.host ?? health?.host} peers={network?.peers}
          steps={chat.steps} live={live.downloads} rows={rows} />
      )}
      {screen === 'moe' && (
        <MoEScreen modelId={health?.model} arch={graph.model?.arch} token={token} rejected={rejected} onToken={saveToken} onRejected={rejectToken} />
      )}
      {screen === 'connect' && (
        <ConnectScreen bridgeAddr={health?.bridge ?? network?.self?.bridge} model={graph.model} modelId={health?.model}
          token={token} rejected={rejected} onToken={saveToken} onRejected={rejectToken} rev={rev} />
      )}
    </div>
  )
}
