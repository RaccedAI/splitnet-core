package tok

import (
	"strings"
	"unicode/utf8"
)

// Decoder turns a token stream into text, holding back incomplete UTF-8 sequences.
type Decoder struct {
	t   *Tokenizer
	buf []byte
}

// NewDecoder starts a stream.
func (t *Tokenizer) NewDecoder() *Decoder { return &Decoder{t: t} }

// Add appends a token and returns the text that is complete so far.
func (d *Decoder) Add(id int32) string {
	if int(id) >= 0 && int(id) < len(d.t.pieces) {
		d.buf = append(d.buf, d.t.pieces[id]...)
	}
	n := 0
	for n < len(d.buf) {
		if d.buf[n] < utf8.RuneSelf {
			n++
			continue
		}
		r, size := utf8.DecodeRune(d.buf[n:])
		if r == utf8.RuneError && size == 1 {
			if !utf8.FullRune(d.buf[n:]) {
				break
			}
		}
		n += size
	}
	out := string(d.buf[:n])
	d.buf = append([]byte(nil), d.buf[n:]...)
	return out
}

// Flush returns whatever is still held back.
func (d *Decoder) Flush() string {
	out := string(d.buf)
	d.buf = nil
	return out
}

// Decode is the non-streaming convenience.
func (t *Tokenizer) Decode(ids []int32) string {
	d := t.NewDecoder()
	var sb strings.Builder
	for _, id := range ids {
		sb.WriteString(d.Add(id))
	}
	sb.WriteString(d.Flush())
	return sb.String()
}
