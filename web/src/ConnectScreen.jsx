import { useState } from 'react'
import Requests from './Requests.jsx'
import { bridgeFor, rangeLabel, sh } from './network.js'

// Cmd is a command to copy. A click on its text selects all of it; the button copies it where the page may (the
// clipboard needs https or localhost).
function Cmd({ children }) {
  const [copied, setCopied] = useState(false)
  const copy = () => navigator.clipboard.writeText(children).then(() => {
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }, () => {})
  return (
    <div className="cmd">
      <code>{children}</code>
      {navigator.clipboard && <button type="button" className="secondary" onClick={copy}>{copied ? 'Copied' : 'Copy'}</button>}
    </div>
  )
}

/**
 * ConnectScreen is the manual for joining the network with a machine: build, list, pull a chunk, host it, with the
 * commands filled in for this network (its bridge, its model, the chunk with the fewest consumers unless another is
 * picked), and then the connection requests, where an admin approves the machine. Names in the commands come from
 * consumers, so they are quoted for the shell.
 */
export default function ConnectScreen({ bridgeAddr, model, modelId, token, rejected, onToken, onRejected, rev }) {
  const [picked, setPicked] = useState(null)
  const bridge = sh(bridgeFor(bridgeAddr, location.hostname) || 'BRIDGE_HOST:7100')
  const id = model?.id ?? modelId ?? 'MODEL'
  const chunks = (model?.chunks ?? []).map((g, i) => {
    const seeders = (g.consumers ?? []).filter(c => c.seed).length
    return { n: i + 1, layers: g.layers, hosts: (g.consumers?.length ?? 0) - seeders, seeders }
  })
  const fewest = chunks.reduce((a, c) => (!a || c.hosts < a.hosts ? c : a), null)
  const n = chunks.some(c => c.n === picked) ? picked : fewest?.n
  return (
    <main className="screen">
      <section className="panel">
        <h3>Join this network with a machine</h3>
        <p className="muted">
          A machine hosts one layer range of {id} on its GPU. It dials the bridge, so only the bridge has to be reachable
          (its port, TCP and UDP); the machine itself may sit behind a NAT.
        </p>
        <ol className="steps">
          <li>
            <b>Build the tools</b>
            <span className="muted">Needs Go, pkg-config and ggml for the GPU (macOS: brew install go pkg-config ggml; Linux: the README Quick start). Without ggml a consumer can only seed files.</span>
            <Cmd>git clone https://github.com/RaccedAI/splitnet-core.git &amp;&amp; cd splitnet-core &amp;&amp; ./build.sh</Cmd>
          </li>
          <li>
            <b>See what the network hosts</b>
            <span className="muted">The first command from a new machine waits until an admin approves its key (below): once for pull, once for consumer.</span>
            <Cmd>{`bin/pull -bridge ${bridge} -list`}</Cmd>
            {chunks.length > 0 && (
              <div className="scroll">
                <table className="tab">
                  <thead><tr><th>pick</th><th>chunk</th><th>layers</th><th>consumers</th><th>seeders</th><th /></tr></thead>
                  <tbody>
                    {chunks.map(c => (
                      <tr key={c.n}>
                        <td><input type="radio" name="chunk" aria-label={`Chunk ${c.n}, layers ${rangeLabel(c.layers)}`} checked={c.n === n} onChange={() => setPicked(c.n)} /></td>
                        <td>{c.n}</td><td>{rangeLabel(c.layers)}</td><td>{c.hosts}</td><td>{c.seeders || '–'}</td>
                        <td className="muted">{c.n === fewest.n && 'fewest consumers'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </li>
          {n ? <>
            <li>
              <b>Download chunk {n}</b>
              <span className="muted">It lands in models/{id}-chunk{n}, each file checked against the hash its source lists. A cut-off download resumes.</span>
              <Cmd>{`bin/pull -bridge ${bridge} -model ${sh(id)} -chunk ${n}`}</Cmd>
            </li>
            <li>
              <b>Host it</b>
              <span className="muted">
                It joins once approved, and rejoins by itself. For a mixture of experts that does not fit the GPU, add -gpu-weights with
                your budget (8GiB): the experts that do not fit are loaded when a token picks them.
              </span>
              <Cmd>{`bin/consumer -model ${sh(`models/${id}-chunk${n}`)} -bridge ${bridge}`}</Cmd>
            </li>
          </> : (
            <li>
              <b>Host a layer range</b>
              <span className="muted">Nobody hosts {id} yet, so there is no chunk to pull. Start from a directory with the whole model (MODEL_DIR) and name the layers, for example the first twelve.</span>
              <Cmd>{`bin/consumer -model MODEL_DIR -layers 0:12 -bridge ${bridge}`}</Cmd>
            </li>
          )}
        </ol>
        {(model?.missing ?? []).map(r => (
          <div key={r.layer0}>
            <p className="error">Layers {rangeLabel(r)} have no consumer, so nobody can pull them. They are hosted from a directory with the whole model (MODEL_DIR):</p>
            <Cmd>{`bin/consumer -model MODEL_DIR -layers ${r.layer0}:${r.layer1} -bridge ${bridge}`}</Cmd>
          </div>
        ))}
      </section>
      <Requests token={token} rejected={rejected} onToken={onToken} onRejected={onRejected} rev={rev} />
    </main>
  )
}
