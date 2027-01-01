package server

import (
	"strings"
	"unicode/utf8"

	"splitmeshai/internal/tok"
)

// tokenIDs are the special tokens generation watches for; a missing one is -1.
type tokenIDs struct {
	eos                        map[int32]bool // config EOS ids plus <|im_end|> and <|endoftext|>
	thinkEnd                   int32
	inkling                    bool
	think, text, endMsg, model int32
}

// specialIDs looks the special tokens up in tk.
func specialIDs(tk *tok.Tokenizer, eos []int32) tokenIDs {
	id := func(s string) int32 {
		if v, ok := tk.Special(s); ok {
			return v
		}
		return -1
	}
	ids := tokenIDs{eos: map[int32]bool{}, thinkEnd: id("</think>")}
	for _, e := range eos {
		ids.eos[e] = true
	}
	for _, s := range []string{"<|im_end|>", "<|endoftext|>", "<|content_model_end_sampling|>"} {
		if v := id(s); v >= 0 {
			ids.eos[v] = true
		}
	}
	if ids.think, ids.text, ids.endMsg, ids.model = id("<|content_thinking|>"), id("<|content_text|>"), id("<|end_message|>"), id("<|message_model|>"); ids.think >= 0 && ids.endMsg >= 0 {
		ids.inkling = true
	}
	return ids
}

// stopIDs are the ids that end a generation, for the head of the pipeline to stop at.
func (ids *tokenIDs) stopIDs() []int32 {
	out := make([]int32, 0, len(ids.eos))
	for id := range ids.eos {
		out = append(out, id)
	}
	return out
}

// turn turns the sampled tokens of one assistant turn into reasoning and content deltas: reasoning until </think>
// (when the prompt opened a think block), then content, trimmed of leading white space after </think>. Content that
// could still be the start of a stop string is held back; only the held tail and the new text are scanned, never
// what was emitted. A turn outlives the sessions that generate it: a session lost on the way is replayed, and its
// successor's tokens go on where the turn is.
type turn struct {
	ids       *tokenIDs
	dec       *tok.Decoder
	emit      func(text string, reasoning bool)
	stop      []string
	hold      int // bytes held back: the longest stop string minus one
	reasoning bool
	trimLead  bool
	held      string
}

// newTurn starts a turn; it begins in reasoning when the prompt ended in an open think block.
func newTurn(ids *tokenIDs, tk *tok.Tokenizer, p genParams, emit func(string, bool)) *turn {
	hold := 0
	for _, s := range p.stop {
		hold = max(hold, len(s)-1)
	}
	reasoning := p.thinking
	if ids.inkling {
		reasoning = false // Inkling-2 opens thinking with <|content_thinking|>, which the model emits
	}
	return &turn{ids: ids, dec: tk.NewDecoder(), emit: emit, stop: p.stop, hold: hold, reasoning: reasoning}
}

// add processes one sampled token and reports whether it ended the turn: an EOS token, or the end of a stop string.
// Everything up to there is emitted then.
func (t *turn) add(id int32) (ended bool) {
	switch {
	case t.ids.eos[id]:
		t.end()
		return true
	case t.ids.inkling && (id == t.ids.model || id == t.ids.think || id == t.ids.text || id == t.ids.endMsg):
		if rest := t.dec.Flush(); rest != "" {
			if t.reasoning {
				t.emit(rest, true)
			} else {
				t.content(rest)
			}
		}
		switch id {
		case t.ids.think:
			t.reasoning = true
		case t.ids.text, t.ids.endMsg:
			t.reasoning = false
		}
		return false
	case t.reasoning && id == t.ids.thinkEnd:
		if rest := t.dec.Flush(); rest != "" {
			t.emit(rest, true)
		}
		t.reasoning, t.trimLead = false, true
		return false
	}
	text := t.dec.Add(id)
	if t.reasoning {
		if text != "" {
			t.emit(text, true)
		}
		return false
	}
	return t.content(text)
}

// content emits text as content, holding back the tail that could start a stop string. It reports whether a stop
// string ended the turn; the text from the stop string on is dropped.
func (t *turn) content(text string) bool {
	if t.trimLead {
		text = strings.TrimLeft(text, " \n")
		t.trimLead = text == ""
	}
	if text == "" {
		return false
	}
	buf := t.held + text
	cut := -1
	for _, s := range t.stop {
		if i := strings.Index(buf, s); i >= 0 && (cut < 0 || i < cut) {
			cut = i
		}
	}
	if cut >= 0 {
		t.out(buf[:cut])
		t.held = ""
		return true
	}
	safe := max(len(buf)-t.hold, 0)
	for safe > 0 && safe < len(buf) && !utf8.RuneStart(buf[safe]) {
		safe--
	}
	t.out(buf[:safe])
	t.held = buf[safe:]
	return false
}

// out emits content.
func (t *turn) out(s string) {
	if s != "" {
		t.emit(s, false)
	}
}

// end emits what the turn still holds: the decoder's last bytes and the held-back content. It reports whether a stop
// string cut that short.
func (t *turn) end() bool {
	if rest := t.dec.Flush(); rest != "" {
		if t.reasoning {
			t.emit(rest, true)
		} else if t.content(rest) {
			return true
		}
	}
	t.out(t.held)
	t.held = ""
	return false
}
