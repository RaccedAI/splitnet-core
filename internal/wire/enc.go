package wire

import (
	"bytes"
	"compress/flate"
	"io"
	"math"
	"sync"
)

// How a frame of hidden states encodes them. A stage sends them the way its Assign says, and reads whatever way a
// frame says it is in.
const (
	// EncRaw: little-endian float32. Token ids only come this way, as little-endian int32.
	EncRaw = iota
	// EncDeflate: the same floats without loss: their bytes as four planes, every float's top byte first, deflated.
	EncDeflate
	// EncFP4: four bits a value, which changes the values a little (fp4Row).
	EncFP4

	// EncRows is no encoding but one more bit of Info.Encs: a consumer that sets it reads as many rows as a frame holds
	// in its encoding (MaxRows). One without it, built before the count went by encoding, reads no more than a frame
	// holds raw, whatever the encoding, so its bridge sends it no more.
	EncRows = 7

	// EncInner is no encoding either but one more bit of Info.Encs: a consumer that sets it marks its state at a row
	// inside a pass, so the first stage of a path whose every stage says it need not end a pass at a mark.
	EncInner = 6

	// EncAhead is no encoding either but one more bit of Info.Encs: a consumer that sets it holds a frame that comes
	// ahead of its position until the frames before it have run, where an older one ends the session on it. On a
	// path whose every stage says it, the first stage may have several passes of a prompt under way (Assign.Ahead).
	EncAhead = 5

	// EncSpec is one more bit of Info.Encs that is no encoding: a consumer that sets it follows a head's turns
	// (Frame.Turn) and runs a window ahead of the one before it being settled (Frame.Ahead), keeping its state from
	// before that window to go back to. On a path whose every stage says it, a head may send such windows
	// (Assign.Spec). A consumer says it when its engine keeps such a state and it is started to (consumer -draft-ahead).
	EncSpec = 4

	// Encs is what a consumer of this build says in Info.Encs: a bit for each encoding it reads besides EncRaw, and
	// the bits EncRows, EncInner and EncAhead. EncSpec is said by its own rule.
	Encs = 1<<EncDeflate | 1<<EncFP4 | 1<<EncRows | 1<<EncInner | 1<<EncAhead
)

const (
	// fp4Block is how many values share a scale, and fp4Exact how many values of a row there are for each one that is
	// sent as it is. Measured on the hidden states of the 0.8B and the 35B-A3B (TestEncodings of internal/ggml):
	// smaller blocks and more exact values cost more bytes than they gain, and without the exact ones the 35B-A3B's
	// output moves twice as far.
	fp4Block, fp4Exact = 32, 256
	// fp4MaxScale is the largest scale, as its 16 bits: six times the next one is past float32.
	fp4MaxScale = 0x7e2a
)

// fp4Levels are the magnitudes that the low three bits of a nibble stand for, in units of the block's scale: the 4-bit
// float of the Open Compute MX formats, with two bits of exponent and one of mantissa. fp4Mids lie halfway between.
var (
	fp4Levels = [8]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6}
	fp4Mids   = [7]float32{0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5}
)

// fp4Len is the length of a row of w values in FP4.
func fp4Len(w int) int { return 8*(w/fp4Exact) + 2*((w+fp4Block-1)/fp4Block) + (w+1)/2 }

// mag is the bits of v's magnitude, which order as the magnitudes do.
func mag(v float32) uint32 { return math.Float32bits(v) &^ (1 << 31) }

// fp4Row appends a row to b in FP4, with tmp (as long as the row) to work in. A row is on its own, so that its bytes
// do not depend on the pass it came in:
//
//	len/fp4Exact × (u32 index, f32 value)   its largest magnitudes, as they are (of equal ones, the first)
//	per block of fp4Block values:  u16 scale, then a nibble a value, the low one first
//
// A value is its nibble's sign (bit 3) times its level times the block's scale, which is the top half of the float32
// of a sixth of the block's largest magnitude: its largest value is the top level, to under 1%. A model's hidden
// states have a few values tens or hundreds of times the others, and one of those in a block would leave the other 31
// no levels; so those go as they are, and count as 0 in their blocks. An Inf or a NaN goes as 0. Every step is one
// float32 operation, so every machine writes the same bytes.
func fp4Row(b []byte, row, tmp []float32) []byte {
	x := tmp[:len(row)]
	for i, v := range row {
		if v-v != 0 {
			v = 0
		}
		x[i] = v
	}
	if k := len(x) / fp4Exact; k > 0 {
		top, least := make([]int, 0, k), uint32(0) // the k largest so far, the largest first, and the last of them
		for i, v := range x {
			a := mag(v)
			if len(top) == k && a <= least {
				continue
			}
			if len(top) < k {
				top = append(top, 0)
			}
			j := len(top) - 1
			for top[j] = i; j > 0 && a > mag(x[top[j-1]]); j-- {
				top[j], top[j-1] = top[j-1], top[j]
			}
			least = mag(x[top[len(top)-1]])
		}
		for _, i := range top {
			b = le.AppendUint32(le.AppendUint32(b, uint32(i)), math.Float32bits(x[i]))
			x[i] = 0
		}
	}
	for ; len(x) > 0; x = x[min(fp4Block, len(x)):] {
		blk := x[:min(fp4Block, len(x))]
		var m uint32
		for _, v := range blk {
			m = max(m, mag(v))
		}
		code := math.Float32bits(math.Float32frombits(m)/6) >> 16
		scale := math.Float32frombits(code << 16)
		b = le.AppendUint16(b, uint16(code))
		var cut [len(fp4Mids)]float32
		for i, mid := range fp4Mids {
			cut[i] = mid * scale
		}
		for j, v := range blk {
			c := byte(math.Float32bits(v) >> 28 & 8) // the sign; then a level up for every halfway mark below the value
			for a, i := math.Float32frombits(mag(v)), 0; i < len(cut); i++ {
				if a > cut[i] {
					c++
				}
			}
			if j&1 == 0 {
				b = append(b, c)
			} else {
				b[len(b)-1] |= c << 4
			}
		}
	}
	return b
}

// fp4RowOf decodes a row of len(x) values from the start of b, which is at least that long, and reports whether it is
// one: a scale past the largest and an exact value that is not a number or not in the row are not.
func fp4RowOf(x []float32, b []byte) bool {
	exact := b[:8*(len(x)/fp4Exact)]
	b = b[len(exact):]
	for blk := x; len(blk) > 0; blk = blk[min(fp4Block, len(blk)):] {
		n := min(fp4Block, len(blk))
		code := le.Uint16(b)
		if code > fp4MaxScale {
			return false
		}
		scale := math.Float32frombits(uint32(code) << 16)
		for j := range n {
			c := b[2+j/2] >> (4 * (j & 1))
			blk[j] = math.Float32frombits(math.Float32bits(fp4Levels[c&7]*scale) | uint32(c&8)<<28)
		}
		b = b[2+(n+1)/2:]
	}
	for ; len(exact) > 0; exact = exact[8:] {
		i, v := le.Uint32(exact), math.Float32frombits(le.Uint32(exact[4:]))
		if i >= uint32(len(x)) || v-v != 0 {
			return false
		}
		x[i] = v
	}
	return true
}

// deflaters are the writers of EncDeflate, which at 300 KB are too large to make one for every frame. Huffman codes
// alone: a search for repeats finds none in floats, and costs ten times the time.
var deflaters = sync.Pool{New: func() any {
	w, _ := flate.NewWriter(nil, flate.HuffmanOnly)
	return w
}}

// Hidden encodes the hidden states x, rows of width floats, as a frame's payload: the way enc says, or raw when
// deflating them would not make them smaller. It returns the encoding it used with the payload.
func Hidden(enc uint8, x []float32, width int) (uint8, []byte) {
	switch n := len(x); {
	case enc == EncDeflate:
		p := make([]byte, 4*n)
		for i, v := range x {
			u := math.Float32bits(v)
			p[i], p[n+i], p[2*n+i], p[3*n+i] = byte(u>>24), byte(u>>16), byte(u>>8), byte(u)
		}
		z := bytes.NewBuffer(make([]byte, 0, 4*n))
		w := deflaters.Get().(*flate.Writer)
		w.Reset(z)
		w.Write(p[:n])
		w.Flush() // the top bytes get codes of their own: signs and exponents repeat, mantissas do not
		w.Write(p[n:])
		w.Close()
		deflaters.Put(w)
		if z.Len() < 4*n {
			return EncDeflate, z.Bytes()
		}
	case enc == EncFP4 && width > 0:
		b, tmp := make([]byte, 0, n/width*fp4Len(width)), make([]float32, width)
		for ; len(x) >= width; x = x[width:] {
			b = fp4Row(b, x[:width], tmp)
		}
		return EncFP4, b
	}
	return EncRaw, Floats(x)
}

// MaxRows is how many rows of width hidden states a frame holds in the encoding enc, with 4096 bytes left for its
// header and hop records. A row in FP4 has one length; a deflated one may come out raw, so it counts as raw.
func MaxRows(enc uint8, width int) int {
	row := 4 * width
	if enc == EncFP4 {
		row = fp4Len(width)
	}
	return (MaxFrame - 4096) / row
}

// HiddenOf decodes a frame's payload as rows of width hidden states in the encoding enc. It returns nil unless b is
// exactly that, and for more rows than a frame holds in that encoding: no stage sends more, and so a few deflated
// bytes cannot make a consumer allocate without bound.
func HiddenOf(enc uint8, b []byte, rows, width int) []float32 {
	if rows < 1 || width < 1 || rows > MaxRows(enc, width) {
		return nil
	}
	n := rows * width
	switch {
	case enc == EncRaw && len(b) == 4*n:
		return FloatsOf(b)
	case enc == EncDeflate:
		// Exactly 4n bytes, and then nothing: neither in the stream nor behind it.
		// ponytail: a new reader for every frame (some 40 KB); pool them as the writers are if a profile shows them.
		src := bytes.NewReader(b)
		r, p := flate.NewReader(src), make([]byte, 4*n)
		if _, err := io.ReadFull(r, p); err != nil {
			return nil
		}
		if k, err := r.Read(make([]byte, 1)); k != 0 || err != io.EOF || src.Len() != 0 {
			return nil
		}
		x := make([]float32, n)
		for i := range x {
			x[i] = math.Float32frombits(uint32(p[i])<<24 | uint32(p[n+i])<<16 | uint32(p[2*n+i])<<8 | uint32(p[3*n+i]))
		}
		return x
	case enc == EncFP4 && len(b) == rows*fp4Len(width):
		x := make([]float32, n)
		for r := range rows {
			if !fp4RowOf(x[r*width:(r+1)*width], b[r*fp4Len(width):]) {
				return nil
			}
		}
		return x
	}
	return nil
}
