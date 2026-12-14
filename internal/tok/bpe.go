package tok

// smallPiece is the piece length up to which the plain scan beats the heap.
const smallPiece = 16

// bpe appends the ids of one pretokenized piece. Symbols start as the piece's bytes; the pair with the lowest merge
// rank (leftmost on ties) is merged until none is left, as HF's merge loop does. With ignore_merges a piece that is a
// vocab entry is that token, whatever the merges would make of it, as in HF and llama.cpp.
func (t *Tokenizer) bpe(piece string, out []int32) []int32 {
	if id, ok := t.whole[piece]; ok {
		return append(out, id)
	}
	n := len(piece)
	if n <= smallPiece {
		return t.bpeSmall(piece, out)
	}
	ids := make([]int32, n)
	next := make([]int32, n)
	prev := make([]int32, n)
	for i := 0; i < n; i++ {
		ids[i], prev[i], next[i] = t.byteID[piece[i]], int32(i-1), int32(i+1)
	}
	h := pairHeap(make([]pair, 0, n))
	push := func(i int32) {
		j := next[i]
		if j >= int32(n) {
			return
		}
		if m, ok := t.merges[pairKey(ids[i], ids[j])]; ok {
			h.push(pair{rank: m.rank, pos: i, l: ids[i], r: ids[j], id: m.id})
		}
	}
	for i := int32(0); i+1 < int32(n); i++ {
		push(i)
	}
	for len(h) > 0 {
		p := h.pop()
		i, j := p.pos, next[p.pos]
		if ids[i] != p.l || j >= int32(n) || ids[j] != p.r { // stale: one side was merged away
			continue
		}
		ids[i] = p.id
		ids[j] = -1
		next[i] = next[j]
		if next[i] < int32(n) {
			prev[next[i]] = i
		}
		if prev[i] >= 0 {
			push(prev[i])
		}
		push(i)
	}
	for i := int32(0); i < int32(n); i = next[i] {
		out = append(out, ids[i])
	}
	return out
}

// bpeSmall is the same merge loop over a short array, scanning for the best pair each round.
func (t *Tokenizer) bpeSmall(piece string, out []int32) []int32 {
	var buf [smallPiece]int32
	syms := buf[:len(piece)]
	for i := 0; i < len(piece); i++ {
		syms[i] = t.byteID[piece[i]]
	}
	for len(syms) > 1 {
		best, bestRank, bestID := -1, int32(0), int32(0)
		for i := 0; i+1 < len(syms); i++ {
			if m, ok := t.merges[pairKey(syms[i], syms[i+1])]; ok && (best < 0 || m.rank < bestRank) {
				best, bestRank, bestID = i, m.rank, m.id
			}
		}
		if best < 0 {
			break
		}
		syms[best] = bestID
		syms = append(syms[:best+1], syms[best+2:]...)
	}
	return append(out, syms...)
}

// pair is a candidate merge in the heap: the rank decides, the position breaks ties leftmost; l and r let a popped
// entry check that the symbols it saw are still adjacent.
type pair struct {
	rank, pos, l, r, id int32
}

// pairHeap is a min-heap of pairs by (rank, pos), hand-rolled so pushes and pops allocate nothing.
type pairHeap []pair

func (a pair) less(b pair) bool { return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos) }

func (h *pairHeap) push(p pair) {
	*h = append(*h, p)
	s := *h
	i := len(s) - 1
	for i > 0 {
		parent := (i - 1) / 2
		if !s[i].less(s[parent]) {
			break
		}
		s[i], s[parent] = s[parent], s[i]
		i = parent
	}
}

func (h *pairHeap) pop() pair {
	s := *h
	top := s[0]
	last := len(s) - 1
	s[0] = s[last]
	s = s[:last]
	i := 0
	for {
		l, r := 2*i+1, 2*i+2
		m := i
		if l < len(s) && s[l].less(s[m]) {
			m = l
		}
		if r < len(s) && s[r].less(s[m]) {
			m = r
		}
		if m == i {
			break
		}
		s[i], s[m] = s[m], s[i]
		i = m
	}
	*h = s
	return top
}
