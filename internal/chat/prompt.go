package chat

import (
	"fmt"
	"strings"

	"splitmeshai/internal/tok"
)

// controlTokens are the added tokens the templates spell in their own text. Render turns each one in template text
// into a Control segment, as HF's added-token matching does to the rendered string; message text never becomes one.
var controlTokens = [...]string{"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
	"<|message_user|>", "<|message_model|>", "<|message_system|>", "<|content_text|>", "<|content_thinking|>",
	"<|end_message|>", "<|content_model_end_sampling|>"}

// Segment is one piece of a prompt: plain text, or (Control) the spelling of one control token, encoded by its id.
// Own text is encoded by itself, not as one string with the text around it.
type Segment struct {
	Text    string
	Control bool
	Own     bool
}

// Prompt is a rendered prompt.
type Prompt []Segment

// String returns the rendered text, as the jinja template prints it.
func (p Prompt) String() string {
	var b strings.Builder
	for _, s := range p {
		b.WriteString(s.Text)
	}
	return b.String()
}

// Tokens encodes the prompt. Each run of adjacent text segments is encoded as one string with tk.EncodeText, so BPE
// sees the same pieces as for the whole rendered string while no text can become a control token; each control
// segment becomes its token's id. An Own segment is a run of its own, as Qwen4's encoder tokenizes a message's text
// apart from the role header before it: the line break of "user\n" and the first of "\nHi" are two tokens there, and
// one in one string.
func (p Prompt) Tokens(tk *tok.Tokenizer) ([]int32, error) {
	var ids []int32
	var run strings.Builder
	flush := func() error {
		if run.Len() == 0 {
			return nil
		}
		t, err := tk.EncodeText(run.String())
		if err != nil {
			return fmt.Errorf("chat: %w", err)
		}
		ids = append(ids, t...)
		run.Reset()
		return nil
	}
	for _, s := range p {
		if !s.Control && !s.Own {
			run.WriteString(s.Text)
			continue
		}
		if err := flush(); err != nil {
			return nil, err
		}
		if s.Own {
			run.WriteString(s.Text)
			if err := flush(); err != nil {
				return nil, err
			}
			continue
		}
		id, ok := tk.Special(s.Text)
		if !ok {
			return nil, fmt.Errorf("chat: the tokenizer has no control token %q", s.Text)
		}
		ids = append(ids, id)
	}
	if err := flush(); err != nil {
		return nil, err
	}
	return ids, nil
}

// System is the leading system turns of the prompt: its segments from the start up to the <|im_start|> that opens the
// first turn that is not a system one, none when the prompt does not start with a system turn. Every turn begins with a
// control token, so the tokens of System are the first tokens of the whole prompt, and their number is where the part
// that chats with the same system turns share ends.
func (p Prompt) System() Prompt {
	for i, s := range p {
		if s.Control && s.Text == "<|im_start|>" && !(i+1 < len(p) && strings.HasPrefix(p[i+1].Text, "system\n")) {
			return p[:i]
		}
		if s.Control && (s.Text == "<|message_user|>" || s.Text == "<|message_model|>") {
			return p[:i]
		}
	}
	return p
}

// lit appends template text, splitting it into text and control segments.
func (p *Prompt) lit(s string) {
	for {
		i, c := firstControl(s)
		if i < 0 {
			p.text(s)
			return
		}
		p.text(s[:i])
		*p = append(*p, Segment{Text: c, Control: true})
		s = s[i+len(c):]
	}
}

// text appends message text as it is.
func (p *Prompt) text(s string) {
	if s != "" {
		*p = append(*p, Segment{Text: s})
	}
}

// data appends message text as it is, to be encoded by itself.
func (p *Prompt) data(s string) {
	if s != "" {
		*p = append(*p, Segment{Text: s, Own: true})
	}
}

// firstControl finds the first control token spelled in s (none is a prefix of another), or returns -1.
func firstControl(s string) (int, string) {
	at, c := -1, ""
	for _, t := range controlTokens {
		if i := strings.Index(s, t); i >= 0 && (at < 0 || i < at) {
			at, c = i, t
		}
	}
	return at, c
}
