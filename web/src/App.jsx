import { useCallback, useEffect, useReducer, useState } from 'react'
import Chat from './Chat.jsx'
import Downloads from './Downloads.jsx'
import Pipeline from './Pipeline.jsx'
import Requests from './Requests.jsx'
import Stats from './Stats.jsx'
import { getHealth, getJSON, subscribeEvents, tokenStore } from './api.js'
import { sum } from './format.js'
import { layoutGraph } from './layout.js'
import { applyEvent, initialLive, needsRefetch } from './network.js'

const POLL_MS = 5000, REFETCH_MS = 250

// headline sums up the server and its model's composition for the page header.
function headline(health, model) {
  if (!health) return '…'
  const status = health.status && health.status !== 'ok' ? health.status.replaceAll('_', ' ') : null
  const consumers = sum(model?.chunks ?? [], g => g.consumers?.length ?? 0)
  const groups = model?.chunks && `${model.chunks.length} groups · ${consumers} consumers · ${model.nlayers} layers · hidden ${model.hidden}`
  return [health.model, status, groups].filter(Boolean).join(' · ')
}

/**
 * App owns what the panels share: the server's health, the bridge composition, the live state folded from the event
 * stream, the admin token and the trace of the chat request in flight. It polls /health and /v1/network every 5 s,
 * and 250 ms after an event that changes the composition.
 */
export default function App() {
  const [token, setToken] = useState(tokenStore.get)
  const [rejected, setRejected] = useState(false)
  const [health, setHealth] = useState(null)
  const [network, setNetwork] = useState(null)
  const [netError, setNetError] = useState('')
  const [live, dispatch] = useReducer(applyEvent, initialLive)
  const [steps, setSteps] = useState([])
  const [rev, setRev] = useState(0) // counts refreshes; the request list reloads on each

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
        if (needsRefetch(ev) && !timer) timer = setTimeout(() => { timer = null; refresh() }, REFETCH_MS)
      },
    })
    return () => { ac.abort(); clearTimeout(timer) }
  }, [token, refresh])

  const rows = Object.values(live.downloads)
  const graph = layoutGraph(network, network?.self?.model ?? health?.model, rows.filter(d => d.state === 'active'))
  return (
    <div className="app">
      <header>splitmeshai <small>· {headline(health, graph.model)}</small></header>
      <main className="cols">
        <Chat health={health} setSteps={setSteps} />
        <section className="side">
          <Pipeline graph={graph} error={netError} serverHost={network?.self?.host ?? health?.host} steps={steps}
            live={live.downloads} />
          <Downloads rows={rows} />
          <Requests token={token} rejected={rejected} onToken={saveToken} onRejected={rejectToken} rev={rev} />
          <Stats steps={steps} />
        </section>
      </main>
    </div>
  )
}
