package hub

import (
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Plain returns s as it can safely be shown to the user: unchanged when it is printable text, else quoted with
// everything that is not printable escaped. Ids, file names and messages that a peer sent go through it before they
// reach a terminal, where a control sequence in one could rewrite or hide what pull prints.
func Plain(s string) string {
	if printable(s) {
		return s
	}
	return strconv.Quote(s)
}

// printable reports whether s is valid UTF-8 made only of printable characters (letters, marks, numbers, punctuation,
// symbols and the ASCII space): no control, bidi override or line separator characters.
func printable(s string) bool {
	return utf8.ValidString(s) && !strings.ContainsFunc(s, func(r rune) bool { return !unicode.IsPrint(r) })
}
