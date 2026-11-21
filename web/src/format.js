// Number formatting shared by the graph labels, the stats cards and the downloads list.

/** fmtB formats a byte count: "512 B", "1.5 KB", "2.25 MB", "1.10 GB". */
export const fmtB = n =>
  n < 1024 ? `${n} B`
    : n < 1 << 20 ? `${(n / 1024).toFixed(1)} KB`
    : n < 1 << 30 ? `${(n / (1 << 20)).toFixed(2)} MB`
    : `${(n / (1 << 30)).toFixed(2)} GB`

/** fmtMs formats nanoseconds as milliseconds, with two decimals below 10 ms. */
export const fmtMs = ns => { const v = ns / 1e6; return v < 10 ? v.toFixed(2) : v.toFixed(1) }

const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 })

/** fmtN formats a count compactly: "912", "1.2K", "3.4M". */
export const fmtN = n => compact.format(n)

/** sum adds f(x) over xs. */
export const sum = (xs, f) => xs.reduce((a, x) => a + f(x), 0)
