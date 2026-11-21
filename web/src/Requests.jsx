import { useCallback, useEffect, useState } from 'react'
import { getJSON, postJSON } from './api.js'

/** TokenForm asks for the admin token; the server prints where it keeps it. */
export function TokenForm({ onToken }) {
  function save(e) {
    e.preventDefault()
    const t = String(new FormData(e.currentTarget).get('token') ?? '').trim()
    if (t) onToken(t)
  }
  return (
    <form className="row" onSubmit={save}>
      <input name="token" type="password" autoComplete="off" aria-label="admin token" placeholder="admin token (~/.splitmesh/admin_token)" />
      <button>Save</button>
      <small className="muted">kept in this browser only</small>
    </form>
  )
}

/**
 * Requests lists the peers waiting for the bridge to admit their key, with a countdown to expiry, and lets the admin
 * approve (with an optional authorized_keys comment) or deny each. It reloads whenever rev changes. A failed approve
 * or deny stays shown until one succeeds. A 401 means the token is wrong: onRejected clears it and the panel says so.
 */
export default function Requests({ token, rejected, onToken, onRejected, rev }) {
  const [data, setData] = useState(null) // {requests, at}: at is when expires_in_ms was measured
  const [error, setError] = useState('') // why the last load failed
  const [actError, setActError] = useState('') // why the last approve or deny failed
  const [comments, setComments] = useState({})
  const [acting, setActing] = useState(null)
  const [, setTick] = useState(0)

  const load = useCallback(async () => {
    if (!token) return
    try {
      const r = await getJSON('/v1/network/requests', { token })
      setData({ requests: Array.isArray(r) ? r : r?.requests ?? [], at: performance.now() })
      setError('')
    } catch (err) {
      if (err.status === 401) onRejected()
      else setError(err.message)
    }
  }, [token, onRejected])
  useEffect(() => { load() }, [load, rev])

  const pending = token && data?.requests.length > 0
  useEffect(() => { // tick the countdowns
    if (!pending) return
    const t = setInterval(() => setTick(n => n + 1), 1000)
    return () => clearInterval(t)
  }, [pending])

  async function act(r, verb) {
    const comment = comments[r.id]?.trim()
    setActing(r.id)
    try {
      await postJSON(`/v1/network/requests/${encodeURIComponent(r.id)}/${verb}`, verb === 'approve' && comment ? { comment } : {}, { token })
      setActError('')
    } catch (err) {
      if (err.status === 401) return onRejected()
      setActError(`${verb} ${r.host}: ${err.message}`)
    } finally {
      setActing(null)
    }
    load()
  }

  return (
    <section className="panel requests">
      <h3>Connection requests{pending ? ` (${data.requests.length})` : ''}</h3>
      {rejected && <p className="error">The server rejected the admin token (401), so it was cleared. Enter it again to manage requests.</p>}
      {!token ? <TokenForm onToken={onToken} /> : <>
        {actError && <p className="error">{actError}</p>}
        {error && <p className="error">{error}</p>}
        {!pending ? <p className="muted">No pending requests.</p> : (
          <ul>
            {data.requests.map(r => {
              const left = Math.max(0, Math.ceil((r.expires_in_ms - (performance.now() - data.at)) / 1000))
              return (
                <li key={r.id}>
                  <div><b>{r.host}</b> asks to join as <b>{r.role}</b> <small className="muted">from {r.addr} · expires in {left} s</small></div>
                  <code>{r.key}</code>
                  <div className="row">
                    <input aria-label={`comment for ${r.host}`} placeholder={`comment (default ${r.host})`} maxLength={64}
                      value={comments[r.id] ?? ''} onChange={e => setComments(c => ({ ...c, [r.id]: e.target.value }))} />
                    <button type="button" disabled={acting === r.id} onClick={() => act(r, 'approve')}>Approve</button>
                    <button type="button" className="secondary" disabled={acting === r.id} onClick={() => act(r, 'deny')}>Deny</button>
                  </div>
                </li>
              )
            })}
          </ul>
        )}
        <button type="button" className="link" onClick={() => onToken('')}>forget the admin token</button>
      </>}
    </section>
  )
}
