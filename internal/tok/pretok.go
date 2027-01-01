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

// contractionEnd is the end of a contraction that starts at the apostrophe at i, or i when it is none.
func contractionEnd(s string, i, apos int) int {
	n := len(s)
	if i+apos >= n {
		return i
	}
	r1, w1 := utf8.DecodeRuneInString(s[i+apos:])
	l1 := unicode.ToLower(r1)
	if i+apos+w1 < n {
		r2, w2 := utf8.DecodeRuneInString(s[i+apos+w1:])
		l2 := unicode.ToLower(r2)
		if (l1 == 'r' && l2 == 'e') || (l1 == 'v' && l2 == 'e') || (l1 == 'l' && l2 == 'l') {
			return i + apos + w1 + w2
		}
	}
	if l1 == 's' || l1 == 't' || l1 == 'm' || l1 == 'd' {
		return i + apos + w1
	}
	return i
}

func (t *Tokenizer) isLetter(r rune) bool {
	return unicode.IsLetter(r) || (t.marks && unicode.Is(unicode.M, r))
}

// pieceEnd returns the end of the piece that starts at byte i of s.
func (t *Tokenizer) pieceEnd(s string, i int) int {
	if t.o200k {
		return t.pieceEndO200k(s, i)
	}
	n := len(s)
	r0, w0 := utf8.DecodeRuneInString(s[i:])
	if r0 == '\'' { // contractions
		if end := contractionEnd(s, i, w0); end > i {
			return end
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
		return spaceEnd(s, i, r0, w0)
	}
	return i + w0
}

func spaceEnd(s string, i int, r0 rune, w0 int) int {
	n := len(s)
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

func isO200kUpper(r rune) bool {
	return unicode.Is(unicode.Lu, r) || unicode.Is(unicode.Lt, r) || unicode.Is(unicode.Lm, r) || unicode.Is(unicode.Lo, r) || unicode.Is(unicode.M, r)
}

func isO200kLower(r rune) bool {
	return unicode.Is(unicode.Ll, r) || unicode.Is(unicode.Lm, r) || unicode.Is(unicode.Lo, r) || unicode.Is(unicode.M, r)
}

func (t *Tokenizer) pieceEndO200k(s string, i int) int {
	n := len(s)
	r0, w0 := utf8.DecodeRuneInString(s[i:])
	// tekken words, then optional o200k contractions
	{
		k, r, w := i, r0, w0
		if !unicode.IsLetter(r) && !unicode.IsNumber(r) && !isNL(r) && !unicode.Is(unicode.M, r) {
			if k += w; k < n {
				r, w = utf8.DecodeRuneInString(s[k:])
			} else {
				r = 0
			}
		}
		up, lo := 0, 0
		for k < n && isO200kUpper(r) {
			up++
			if k += w; k < n {
				r, w = utf8.DecodeRuneInString(s[k:])
			} else {
				k = n
			}
		}
		for k < n && isO200kLower(r) {
			lo++
			if k += w; k < n {
				r, w = utf8.DecodeRuneInString(s[k:])
			} else {
				k = n
			}
		}
		if lo > 0 || up > 0 {
			if k < n {
				if _, w1 := utf8.DecodeRuneInString(s[k:]); s[k] == '\'' {
					if end := contractionEnd(s, k, w1); end > k {
						return end
					}
				}
			}
			return k
		}
	}
	if unicode.IsNumber(r0) { // \p{N}{1,3}
		k, c := i+w0, 1
		for c < 3 && k < n {
			r, w := utf8.DecodeRuneInString(s[k:])
			if !unicode.IsNumber(r) {
				break
			}
			k += w
			c++
		}
		return k
	}
	{ //  ?[^\s\p{L}\p{N}]+[\r\n/]*
		k, r, w := i, r0, w0
		if r == ' ' {
			if k += w; k < n {
				r, w = utf8.DecodeRuneInString(s[k:])
			}
		}
		start := k
		for k < n && !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) {
			if k += w; k < n {
				r, w = utf8.DecodeRuneInString(s[k:])
			}
		}
		if k > start {
			for k < n && (isNL(r) || r == '/') {
				if k += w; k < n {
					r, w = utf8.DecodeRuneInString(s[k:])
				}
			}
			return k
		}
	}
	if unicode.IsSpace(r0) {
		return spaceEnd(s, i, r0, w0)
	}
	return i + w0
}
