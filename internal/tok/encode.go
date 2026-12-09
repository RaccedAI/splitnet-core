package tok

import (
	"fmt"
	"strings"
)

func checkLen(text string) error {
	if len(text) > MaxInputBytes {
		return fmt.Errorf("%w: %d bytes (max %d)", ErrTooLong, len(text), MaxInputBytes)
	}
	return nil
}

// Encode tokenizes a raw prompt; added (special) tokens are recognized anywhere, leftmost then longest, as HF does by
// default. Use it only for text whose author may insert control tokens on purpose.
func (t *Tokenizer) Encode(text string) ([]int32, error) {
	if err := checkLen(text); err != nil {
		return nil, err
	}
	var ids []int32
	seg := 0 // start of the text not yet encoded
	for i := 0; i < len(text); {
		k := strings.IndexByte(text[i:], '<')
		if k < 0 {
			break
		}
		i += k
		found := false
		for _, sp := range t.specials {
			if strings.HasPrefix(text[i:], sp) {
				ids = t.encodeText(text[seg:i], ids)
				ids = append(ids, t.special[sp])
				i += len(sp)
				seg = i
				found = true
				break
			}
		}
		if !found {
			i++
		}
	}
	return t.encodeText(text[seg:], ids), nil
}

// EncodeText tokenizes text as plain text: an added token's spelling in it stays ordinary pieces.
func (t *Tokenizer) EncodeText(text string) ([]int32, error) {
	if err := checkLen(text); err != nil {
		return nil, err
	}
	return t.encodeText(text, nil), nil
}

// encodeText appends the ids of text between added tokens. HF normalizes there too: it splits at the added tokens
// first, none of these files' being a "normalized" one.
func (t *Tokenizer) encodeText(text string, out []int32) []int32 {
	if t.nfc {
		text = nfc(text)
	}
	for i := 0; i < len(text); {
		j := t.pieceEnd(text, i)
		out = t.bpe(text[i:j], out)
		i = j
	}
	return out
}
