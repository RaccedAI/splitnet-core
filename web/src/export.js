// Export helpers for the step log: a pure CSV builder (so node --test can run it) and a native file download.

// csvCell quotes a cell when needed. Text starting with = + - @ (or a tab or CR) gets a leading ' so a spreadsheet
// shows it instead of running it as a formula: pieces are model output.
function csvCell(v) {
  if (typeof v !== 'string') return String(v)
  if (/^[=+\-@\t\r]/.test(v)) v = `'${v}`
  return /[",\r\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v
}

/**
 * toCSV renders the step log as CSV: one row per step (all of them, not just the 50 the table shows), raw
 * nanoseconds. Columns mirror the table: c{i}_ns is the sum of chunk i's hops in that step, link_ns the time its
 * frames spent between consumers, direct_hops how many of its hops came over a direct link.
 */
export function toCSV(steps) {
  const n = steps.reduce((n, s) => (s.hops ?? []).reduce((n, h) => Math.max(n, h.chunk + 1), n), 0)
  const head = ['step', 'attempt', 'pos', 'tokens_in', 'token', 'piece', ...Array.from({ length: n }, (_, i) => `c${i}_ns`),
    'link_ns', 'direct_hops', 'hops', 'step_ns']
  const rows = steps.map((s, i) => {
    const per = Array(n).fill(0), hops = s.hops ?? []
    let link = 0, direct = 0
    for (const h of hops) { per[h.chunk] += h.ns; link += h.link_ns ?? 0; direct += h.direct ? 1 : 0 }
    return [i, s.attempt ?? 1, s.pos, s.tokens_in, s.token, s.piece, ...per, link, direct, hops.length, s.step_ns]
  })
  return [head, ...rows].map(r => r.map(csvCell).join(',')).join('\n') + '\n'
}

/** download saves text as a file named name through a temporary object URL. */
export function download(name, text, type) {
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob([text], { type })), download: name })
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000) // not synchronously: Firefox/Safari may not have started the download yet
}
