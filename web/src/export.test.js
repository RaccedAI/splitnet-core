import { test } from 'node:test'
import assert from 'node:assert/strict'
import { toCSV } from './export.js'

test('toCSV mirrors the log table: per-chunk hop sums, link time, direct hops, quoted pieces', () => {
  const steps = [
    { attempt: 1, pos: 0, tokens_in: 200, token: 7, piece: 'a,"b"\nc', step_ns: 1000,
      hops: [{ chunk: 0, ns: 100, link_ns: 0 }, { chunk: 0, ns: 150, link_ns: 5 }, { chunk: 1, ns: 300, link_ns: 7, direct: true }] },
    { attempt: 2, pos: 200, tokens_in: 1, token: 8, piece: ' x', step_ns: 400,
      hops: [{ chunk: 0, ns: 120, link_ns: 9, direct: true }, { chunk: 1, ns: 180, link_ns: 11, direct: true }] },
  ]
  assert.equal(toCSV(steps),
    'step,attempt,pos,tokens_in,token,piece,c0_ns,c1_ns,link_ns,direct_hops,hops,step_ns\n' +
    '0,1,0,200,7,"a,""b""\nc",250,300,12,1,3,1000\n' +
    '1,2,200,1,8, x,120,180,20,2,2,400\n')
  assert.equal(toCSV([]), 'step,attempt,pos,tokens_in,token,piece,link_ns,direct_hops,hops,step_ns\n')
})

test('toCSV: pieces that a spreadsheet would run as a formula get a leading quote', () => {
  const steps = ['=1+2', '+x', '-', '@SUM(A1)', '\tq', '=a,"b"', 'ok-', ' =x'].map((piece, i) =>
    ({ pos: i, tokens_in: 1, token: i, piece, step_ns: 10, hops: [{ chunk: 0, ns: -3, link_ns: 1 }] }))
  const pieces = toCSV(steps).trim().split('\n').slice(1).map(r => r.split(',').slice(5, -5).join(','))
  assert.deepEqual(pieces, ["'=1+2", "'+x", "'-", "'@SUM(A1)", "'\tq", `"'=a,""b"""`, 'ok-', ' =x'])
  assert.match(toCSV(steps), /,-3,1,0,1,10\n/, 'numbers stay numbers, negative ones too')
})
