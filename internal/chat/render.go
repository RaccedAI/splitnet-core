package chat

import (
	"errors"
	"fmt"
	"strings"
	"unicode"
)

// Message is one chat turn. Role is "system" (first message only), "user" or "assistant". Reasoning is an
// assistant turn's reasoning_content; when it is empty, a SplitThink template takes the reasoning out of Content.
type Message struct {
	Role, Content, Reasoning string
}

// Options are the per-request template variables.
type Options struct {
	// Thinking is enable_thinking: the generation prompt opens a think block instead of closing an empty one.
	Thinking bool
	// Effort is reasoning_effort: "" (xhigh), "xhigh", "medium" or "low". Only templates with Effort use it, and only
	// with Thinking on; otherwise it is ignored, as the jinja ignores it.
	Effort string
}

// Render renders msgs as the template does with add_generation_prompt: the prompt ends with the generation prompt
// that opens the assistant's turn. Message text is trimmed as the template's |trim does.
func (t Template) Render(msgs []Message, o Options) (Prompt, error) {
	if len(msgs) == 0 {
		return nil, errors.New("chat: no messages")
	}
	effort, err := t.effortSentence(o)
	if err != nil {
		return nil, err
	}
	var p Prompt
	t.system(&p, msgs, effort)
	last, err := lastQuery(msgs)
	if err != nil {
		return nil, err
	}
	for i, m := range msgs {
		content := trim(m.Content)
		switch m.Role {
		case "system":
			if i > 0 {
				return nil, errors.New("chat: the system message must be the first message")
			}
		case "user":
			p.lit("<|im_start|>user\n")
			p.text(content)
			p.lit("<|im_end|>\n")
		case "assistant":
			reasoning := m.Reasoning
			if reasoning == "" && t.SplitThink && strings.Contains(content, "</think>") {
				reasoning, content = splitThink(content)
			}
			p.lit("<|im_start|>assistant\n")
			if t.PreserveThinking || i > last {
				p.lit("<think>\n")
				p.text(trim(reasoning))
				p.lit("\n</think>\n\n")
			}
			p.text(content)
			p.lit("<|im_end|>\n")
		default:
			return nil, fmt.Errorf("chat: unexpected message role %q", m.Role)
		}
	}
	return append(p, Generation(o.Thinking)...), nil
}

// Generation is the generation prompt that ends every prompt Render renders: the assistant turn opens with a think
// block, or with an empty one when thinking is off. It starts with a control token, so a prompt's ids end in its own:
// where they start is where the conversation before the new turn ends, which the next request, with this turn in its
// history, shares.
func Generation(thinking bool) Prompt {
	var p Prompt
	p.lit("<|im_start|>assistant\n")
	if thinking {
		p.lit("<think>\n")
	} else {
		p.lit("<think>\n\n</think>\n\n")
	}
	return p
}

// effortSentence is the template's reasoning_instructions.
func (t Template) effortSentence(o Options) (string, error) {
	if !t.Effort || !o.Thinking {
		return "", nil
	}
	switch o.Effort {
	case "", "xhigh":
		return effortXHigh, nil
	case "low":
		return effortLow, nil
	case "medium":
		return "", nil
	}
	return "", fmt.Errorf("chat: unsupported reasoning effort %q (xhigh, medium, low)", o.Effort)
}

// system renders the system turn: the effort sentence and the first message if it is a system one.
func (t Template) system(p *Prompt, msgs []Message, effort string) {
	hasSystem := msgs[0].Role == "system"
	content := ""
	if hasSystem {
		content = trim(msgs[0].Content)
	}
	switch {
	case !t.Effort: // Qwen3.5 renders a system message even when it is empty
		if hasSystem {
			p.lit("<|im_start|>system\n")
			p.text(content)
			p.lit("<|im_end|>\n")
		}
	case content != "":
		p.lit("<|im_start|>system\n")
		if effort != "" {
			p.lit(effort + "\n\n")
		}
		p.text(content)
		p.lit("<|im_end|>\n")
	case effort != "":
		p.lit("<|im_start|>system\n" + effort + "<|im_end|>\n")
	}
}

// lastQuery is the template's last_query_index: the last user message that is not a bare tool response.
func lastQuery(msgs []Message) (int, error) {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role != "user" {
			continue
		}
		if c := trim(msgs[i].Content); !(strings.HasPrefix(c, "<tool_response>") && strings.HasSuffix(c, "</tool_response>")) {
			return i, nil
		}
	}
	return 0, errors.New("chat: no user query in the messages")
}

// splitThink takes inline reasoning out of trimmed assistant content, as the Qwen3.5 template does.
func splitThink(content string) (reasoning, rest string) {
	reasoning, _, _ = strings.Cut(content, "</think>")
	reasoning = strings.TrimRight(reasoning, "\n")
	if i := strings.LastIndex(reasoning, "<think>"); i >= 0 {
		reasoning = reasoning[i+len("<think>"):]
	}
	rest = content[strings.LastIndex(content, "</think>")+len("</think>"):]
	return strings.TrimLeft(reasoning, "\n"), strings.TrimLeft(rest, "\n")
}

// trim is Jinja's |trim, Python's str.strip(): Unicode white space plus the separators U+001C..U+001F.
func trim(s string) string {
	return strings.TrimFunc(s, func(r rune) bool { return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f) })
}
