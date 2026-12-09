package tok

import (
	"cmp"
	"slices"
	"unicode/utf8"
)

// NFC is the normalizer of the Qwen tokenizer.json files, and nfc gives what HF's tokenizers library gives for it: the
// tables in nfc_tables.go are that library's, of Unicode 9.0.0, so a mark or a composite of a later version passes
// through unchanged, there and here.
//
// The text is taken a segment at a time: a character that nothing before it can change (class 0, quick check yes)
// and what follows it up to the next such character. A segment whose characters all have quick check yes, with its
// marks in the order of their classes, is in NFC as it stands (UAX #15, section 9); any other is decomposed, put in
// order and composed.

// nfcRange is a run of characters in nfc_tables.go: one canonical combining class and one quick check value, 1 for
// maybe and 2 for no.
type nfcRange struct {
	lo, hi  rune
	ccc, qc uint8
}

// What nfcInfo tells of a character: its canonical combining class in the low byte, and these bits.
const (
	nfcMaybe = 1 << 8 // quick check: it joins the starter before it when a composite of the two exists
	nfcNo    = 2 << 8 // quick check: NFC always replaces it (a singleton or a composition exclusion)
	nfcSplit = 4 << 8 // it has a canonical decomposition
)

// nfcPage gives the block of a character in nfcBlock by its high bits, and the block its info by its low eight. Block
// 0 is that of every page without an entry.
var nfcPage [(utf8.MaxRune + 1) >> 8]uint16

var nfcBlock = func() [][256]uint16 {
	b := make([][256]uint16, 1)
	set := func(r rune, v uint16) {
		if nfcPage[r>>8] == 0 {
			nfcPage[r>>8] = uint16(len(b))
			b = append(b, [256]uint16{})
		}
		b[nfcPage[r>>8]][r&0xFF] |= v
	}
	for _, p := range nfcProps {
		for r := p.lo; r <= p.hi; r++ {
			set(r, uint16(p.ccc)|uint16(p.qc)<<8) // nfcMaybe or nfcNo
		}
	}
	for _, d := range nfcDecomps {
		set(d[0], nfcSplit)
	}
	return b
}()

func nfcInfo(r rune) uint16 { return nfcBlock[nfcPage[r>>8]][r&0xFF] }

// nfcComposites maps the two characters of each decomposition that composition undoes to their composite.
var nfcComposites = func() map[[2]rune]rune {
	m := map[[2]rune]rune{}
	for _, d := range nfcDecomps {
		if d[2] != 0 && nfcInfo(d[0])&nfcNo == 0 {
			m[[2]rune{d[1], d[2]}] = d[0]
		}
	}
	return m
}()

// nfcChar is a character of a segment that is being normalized.
type nfcChar struct {
	r     rune
	ccc   uint8
	maybe bool
}

// nfc returns s in NFC. Text that is in NFC already, as nearly all text is, is returned as it is, uncopied; bytes
// that are not UTF-8 stay as they are.
func nfc(s string) string {
	seg, end := nfcDirty(s, 0)
	if seg == len(s) {
		return s
	}
	out, buf, i := make([]byte, 0, len(s)), []nfcChar(nil), 0 // s[:i] is in out
	for seg < len(s) {
		out = append(out, s[i:seg]...)
		out, buf = nfcSegment(out, buf[:0], s[seg:end])
		i = end
		seg, end = nfcDirty(s, i)
	}
	return string(append(out, s[i:]...))
}

// nfcDirty returns the first segment of s from i on that is not in NFC as it stands, s[seg:end]: seg is len(s) when
// there is none. A segment starts at i.
func nfcDirty(s string, i int) (seg, end int) {
	seg = i
	clean, last := true, uint8(0) // the segment at hand is in NFC so far; the class of its last character
	for i < len(s) {
		if s[i] < utf8.RuneSelf && clean { // ASCII: each character a segment in NFC
			for i++; i < len(s) && s[i] < utf8.RuneSelf; i++ {
			}
			seg, last = i-1, 0
			continue
		}
		r, w := utf8.DecodeRuneInString(s[i:])
		p := nfcInfo(r)
		switch {
		case p&(nfcMaybe|nfcNo) != 0 || uint8(p) != 0 && uint8(p) < last:
			clean = false
		case uint8(p) == 0: // nothing before r changes it, or changes with it: the segment ends
			if !clean {
				return seg, i
			}
			seg = i
			if r == utf8.RuneError && w == 1 { // a byte that is not UTF-8 is in no segment
				seg++
			}
		}
		last = uint8(p)
		i += w
	}
	if clean {
		seg = len(s)
	}
	return seg, len(s)
}

// nfcSegment appends the NFC of seg to out; buf is scratch, returned for the next call.
func nfcSegment(out []byte, buf []nfcChar, seg string) ([]byte, []nfcChar) {
	for _, r := range seg {
		buf = nfcDecompose(buf, r)
	}
	for i := 0; i < len(buf); i++ { // canonical ordering: the marks of a run by class, those of one class as they came
		j := i
		for j < len(buf) && buf[j].ccc != 0 {
			j++
		}
		if j-i > 1 {
			slices.SortStableFunc(buf[i:j], func(a, b nfcChar) int { return int(a.ccc) - int(b.ccc) })
		}
		i = j
	}
	n, starter := 0, -1 // buf[:n] is composed, and buf[starter] is its last starter
	for _, c := range buf {
		// c joins the starter when it follows it at once or after marks of lower classes only: they are in order, so
		// the last of them has the highest
		if c.maybe && starter >= 0 && (starter == n-1 || buf[n-1].ccc < c.ccc) {
			if m, ok := nfcCompose(buf[starter].r, c.r); ok {
				buf[starter].r = m
				continue
			}
		}
		if c.ccc == 0 {
			starter = n
		}
		buf[n] = c
		n++
	}
	for _, c := range buf[:n] {
		out = utf8.AppendRune(out, c.r)
	}
	return out, buf
}

// nfcDecompose appends the canonical decomposition of r: of its two characters only the first decomposes further. A
// Hangul syllable stays whole: its jamo would compose back into it, and a trailing consonant after it joins the
// syllable itself.
func nfcDecompose(buf []nfcChar, r rune) []nfcChar {
	p := nfcInfo(r)
	if p&nfcSplit != 0 {
		i, _ := slices.BinarySearchFunc(nfcDecomps[:], r, func(d [3]rune, r rune) int { return cmp.Compare(d[0], r) })
		buf = nfcDecompose(buf, nfcDecomps[i][1])
		if r = nfcDecomps[i][2]; r == 0 {
			return buf
		}
		p = nfcInfo(r)
	}
	return append(buf, nfcChar{r, uint8(p), p&nfcMaybe != 0})
}

// nfcCompose returns the composite of a starter and a character that can join it.
func nfcCompose(a, b rune) (rune, bool) {
	switch { // Hangul: a leading consonant and a vowel, then their syllable and a trailing consonant
	case a >= 0x1100 && a <= 0x1112 && b >= 0x1161 && b <= 0x1175:
		return 0xAC00 + ((a-0x1100)*21+b-0x1161)*28, true
	case a >= 0xAC00 && a <= 0xD7A3 && (a-0xAC00)%28 == 0 && b >= 0x11A8 && b <= 0x11C2:
		return a + b - 0x11A7, true
	}
	m, ok := nfcComposites[[2]rune{a, b}]
	return m, ok
}
