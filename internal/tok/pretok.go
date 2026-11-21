package tok

import (
	"unicode"
	"unicode/utf8"
)

// The pretokenizer is a hand-written port of Qwen's split regex (Go regexp lacks the (?!\S) lookahead):
//
//	(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// with \p{M} only when the model's tokenizer.json has it (the Qwen3.5 files do, the Qwen3.8 ones do not). It works on
// the bytes of the string: a piece is a sub-slice, and bytes that are not valid UTF-8 stay as they are.

func isNL(r rune) bool { return r == '\r' || r == '\n' }

func (t *Tokenizer) isLetter(r rune) bool {
	return unicode.IsLetter(r) || (t.marks && unicode.Is(unicode.M, r))
}

// pieceEnd returns the end of the piece that starts at byte i of s.
func (t *Tokenizer) pieceEnd(s string, i int) int {
	n := len(s)
	r0, w0 := utf8.DecodeRuneInString(s[i:])
	if r0 == '\'' && i+w0 < n { // contractions
		r1, w1 := utf8.DecodeRuneInString(s[i+w0:])
		l1 := unicode.ToLower(r1)
		if i+w0+w1 < n {
			r2, w2 := utf8.DecodeRuneInString(s[i+w0+w1:])
			l2 := unicode.ToLower(r2)
			if (l1 == 'r' && l2 == 'e') || (l1 == 'v' && l2 == 'e') || (l1 == 'l' && l2 == 'l') {
				return i + w0 + w1 + w2
			}
		}
		if l1 == 's' || l1 == 't' || l1 == 'm' || l1 == 'd' {
			return i + w0 + w1
		}
	}
	{ // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
		k, r, w := i, r0, w0
		if !unicode.IsLetter(r) && !unicode.IsNumber(r) && !isNL(r) {
			if k += w; k < n {
				r, w = utf8.DecodeRuneInString(s[k:])
			}
		}
		if k < n && t.isLetter(r) {
			for k < n && t.isLetter(r) {
				if k += w; k < n {
					r, w = utf8.DecodeRuneInString(s[k:])
				}
			}
			return k
		}
	}
	if unicode.IsNumber(r0) { // \p{N}
		return i + w0
	}
	{ //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
		k, r, w := i, r0, w0
		if r == ' ' {
			if k += w; k < n {
				r, w = utf8.DecodeRuneInString(s[k:])
			}
		}
		start := k
		for k < n && !unicode.IsSpace(r) && !t.isLetter(r) && !unicode.IsNumber(r) {
			if k += w; k < n {
				r, w = utf8.DecodeRuneInString(s[k:])
			}
		}
		if k > start {
			for k < n && isNL(r) {
				if k += w; k < n {
					r, w = utf8.DecodeRuneInString(s[k:])
				}
			}
			return k
		}
	}
	if unicode.IsSpace(r0) { // \s*[\r\n]+ | \s+(?!\S) | \s+
		e, r, w := i, r0, w0
		lastNL, lastStart := -1, i
		for e < n && unicode.IsSpace(r) {
			if isNL(r) {
				lastNL = e + w
			}
			lastStart = e
			if e += w; e < n {
				r, w = utf8.DecodeRuneInString(s[e:])
			}
		}
		if lastNL >= 0 {
			return lastNL
		}
		if e == n || lastStart == i {
			return e
		}
		return lastStart // all but the last whitespace, which prefixes the next piece
	}
	return i + w0
}
