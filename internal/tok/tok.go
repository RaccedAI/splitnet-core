// Package tok is a byte-level BPE tokenizer for Qwen tokenizer.json files. EncodeText never recognizes added
// (special) tokens, so text from an API client can never become a control token; Encode does, for raw prompts whose
// caller owns the whole string. Chat templates live in internal/chat, which inserts control tokens by id.
//
// Text is put in NFC first, the normalizer of those files (nfc.go), so tokens decode to the NFC of the text: for
// nearly all text, the text itself.
//
// Merges are keyed by token ids and applied with a heap, so a piece of n bytes costs O(n log n) however hostile it
// is; the pretokenizer runs over the bytes without copying; added tokens are only looked for at '<'.
package tok

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode/utf8"
)

// MaxInputBytes bounds one Encode/EncodeText call; longer input returns ErrTooLong.
const MaxInputBytes = 4 << 20

// ErrTooLong is returned (wrapped) for input over MaxInputBytes.
var ErrTooLong = errors.New("tok: input too long")

// merge is one BPE rule: the rank of the pair and the id of the merged token.
type merge struct{ rank, id int32 }

// Tokenizer is an immutable tokenizer, safe to share between goroutines.
type Tokenizer struct {
	pieces   [][]byte         // id → raw bytes
	byteID   [256]int32       // byte → id of its one-byte symbol
	merges   map[uint64]merge // pair of ids → rule
	special  map[string]int32 // added tokens by spelling
	specials []string         // added tokens, longest first (all start with '<')
	marks    bool             // the pretokenizer counts combining marks as letters, as the model's regex does
	nfc      bool             // text is put in NFC first, the normalizer of tokenizer.json
	o200k    bool             // GPT-4o / Inkling-2 pretokenizer: case-split words and 1-3 digit numbers
	whole    map[string]int32 // ignore_merges (Qwen4): a piece that is a vocab entry is that token; nil: the merges decide
}

// maxTokenID bounds the ids a tokenizer.json may use (the vocab tables are sized by the largest one).
const maxTokenID = 1 << 24

func pairKey(a, b int32) uint64 { return uint64(uint32(a))<<32 | uint64(uint32(b)) }

// Load reads dir/tokenizer.json.
func Load(dir string) (*Tokenizer, error) {
	b, err := os.ReadFile(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	var tj struct {
		AddedTokens []struct {
			ID      int32  `json:"id"`
			Content string `json:"content"`
		} `json:"added_tokens"`
		Normalizer   *struct{ Type string } `json:"normalizer"`
		PreTokenizer json.RawMessage        `json:"pre_tokenizer"`
		Model        struct {
			Type   string           `json:"type"`
			Vocab  map[string]int32 `json:"vocab"`
			Merges []mergePair      `json:"merges"`
			Whole  bool             `json:"ignore_merges"`
		} `json:"model"`
	}
	if err := json.Unmarshal(b, &tj); err != nil {
		return nil, fmt.Errorf("tokenizer.json: %w", err)
	}
	if tj.Model.Type != "BPE" {
		return nil, fmt.Errorf("tokenizer.json: unsupported model type %q", tj.Model.Type)
	}
	pre := string(tj.PreTokenizer)
	t := &Tokenizer{merges: map[uint64]merge{}, special: map[string]int32{}, marks: strings.Contains(pre, `p{M}`),
		o200k: strings.Contains(pre, `\p{N}{1,3}`)}
	if n := tj.Normalizer; n != nil {
		if n.Type != "NFC" {
			return nil, fmt.Errorf("tokenizer.json: unsupported normalizer %q", n.Type)
		}
		t.nfc = true
	}
	enc, dec := byteTables()
	maxID := int32(-1)
	for _, id := range tj.Model.Vocab {
		if id < 0 || id >= maxTokenID {
			return nil, fmt.Errorf("tokenizer.json: token id %d out of range", id)
		}
		maxID = max(maxID, id)
	}
	for _, a := range tj.AddedTokens {
		if a.ID < 0 || a.ID >= maxTokenID {
			return nil, fmt.Errorf("tokenizer.json: added token id %d out of range", a.ID)
		}
		maxID = max(maxID, a.ID)
	}
	if maxID < 0 {
		return nil, fmt.Errorf("tokenizer.json: empty vocab")
	}
	t.pieces = make([][]byte, maxID+1)
	if tj.Model.Whole {
		t.whole = make(map[string]int32, len(tj.Model.Vocab))
	}
	for s, id := range tj.Model.Vocab {
		t.pieces[id] = toBytes(s, dec)
		if t.whole != nil {
			t.whole[string(t.pieces[id])] = id
		}
	}
	for i := 0; i < 256; i++ {
		id, ok := tj.Model.Vocab[string(enc[i])]
		if !ok {
			return nil, fmt.Errorf("tokenizer.json: no symbol for byte %d", i)
		}
		t.byteID[i] = id
	}
	for i, p := range tj.Model.Merges {
		a, oka := tj.Model.Vocab[p[0]]
		b, okb := tj.Model.Vocab[p[1]]
		m, okm := tj.Model.Vocab[p[0]+p[1]]
		if !oka || !okb || !okm {
			return nil, fmt.Errorf("tokenizer.json: merge %d (%q + %q) is not in the vocab", i, p[0], p[1])
		}
		t.merges[pairKey(a, b)] = merge{rank: int32(i), id: m} // a repeated pair keeps its last rule, as HF's map does
	}
	for _, a := range tj.AddedTokens {
		if !strings.HasPrefix(a.Content, "<") {
			return nil, fmt.Errorf("tokenizer.json: added token %q does not start with '<' (Encode looks for added tokens there only)", a.Content)
		}
		t.special[a.Content] = a.ID
		t.pieces[a.ID] = []byte(a.Content)
		t.specials = append(t.specials, a.Content)
	}
	sort.Slice(t.specials, func(i, j int) bool { return len(t.specials[i]) > len(t.specials[j]) })
	return t, nil
}

// mergePair also reads the older "a b" form of a merge, which HF splits at the space: byte-level pieces never hold one.
type mergePair [2]string

func (m *mergePair) UnmarshalJSON(b []byte) error {
	if len(b) == 0 || b[0] != '"' {
		return json.Unmarshal(b, (*[2]string)(m))
	}
	var s string
	if err := json.Unmarshal(b, &s); err != nil {
		return err
	}
	a, c, ok := strings.Cut(s, " ")
	if !ok || strings.Contains(c, " ") {
		return fmt.Errorf("merge %q is not two pieces joined by a space", s)
	}
	*m = mergePair{a, c}
	return nil
}

// byteTables is GPT-2's bytes_to_unicode: printable bytes map to themselves, the rest to U+0100 onwards.
func byteTables() (enc [256]rune, dec map[rune]byte) {
	dec = map[rune]byte{}
	n := 0
	for i := 0; i < 256; i++ {
		if (i >= '!' && i <= '~') || (i >= 0xA1 && i <= 0xAC) || (i >= 0xAE && i <= 0xFF) {
			enc[i] = rune(i)
		} else {
			enc[i] = rune(256 + n)
			n++
		}
		dec[enc[i]] = byte(i)
	}
	return enc, dec
}

func toBytes(s string, dec map[rune]byte) []byte {
	out := make([]byte, 0, len(s))
	for _, r := range s {
		if b, ok := dec[r]; ok {
			out = append(out, b)
		} else {
			out = utf8.AppendRune(out, r)
		}
	}
	return out
}

// NumTokens is max id + 1 (the model's vocab rows beyond this are padding).
func (t *Tokenizer) NumTokens() int32 { return int32(len(t.pieces)) }

// Special returns the id of an added token such as "<|im_end|>".
func (t *Tokenizer) Special(content string) (int32, bool) {
	id, ok := t.special[content]
	return id, ok
}
