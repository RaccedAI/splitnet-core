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
	// with Thinking on; otherwise it is ignored, as the jinja ignores it. Qwen4's are "" (high), "xhigh", "high" and
	// "low" with Thinking on and "" or "off" with it off, and any other pairing is an error, as in its jinja.
	Effort string
}

// Render renders msgs as the template does with add_generation_prompt: the prompt ends with the generation prompt
// that opens the assistant's turn. Message text is trimmed as the template's |trim does.
func (t Template) Render(msgs []Message, o Options) (Prompt, error) {
	if len(msgs) == 0 {
		return nil, errors.New("chat: no messages")
	}
	if t.Inkling2 {
		return t.renderInkling2(msgs, o)
	}
	if t.Qwen4 {
		return t.renderQwen4(msgs, o)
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
	return append(p, t.Generation(o.Thinking)...), nil
}

// Generation is the generation prompt that ends every prompt Render renders: the assistant turn opens with a think
// block, or with an empty one when thinking is off. It starts with a control token, so a prompt's ids end in its own:
// where they start is where the conversation before the new turn ends, which the next request, with this turn in its
// history, shares.
func (t Template) Generation(thinking bool) Prompt {
	if t.Inkling2 {
		return nil
	}
	var p Prompt
	p.lit("<|im_start|>assistant\n")
	switch {
	case t.Qwen4 && thinking: // no newline: the model may close the block at once
		p.lit("<think>")
	case t.Qwen4:
		p.lit("<think></think>")
	case thinking:
		p.lit("<think>\n")
	default:
		p.lit("<think>\n\n</think>\n\n")
	}
	return p
}

// renderQwen4 renders Qwen4's format, as the model's encoding_qwen4.py builds it and its chat_template.jinja spells
// it: a system turn that names the effort, then a turn for every message where it stands (a system or developer
// message anywhere), each assistant turn with one tight think block. A system's or a user's text goes in as it was
// sent, an assistant's reasoning and content trimmed, and every text is encoded by itself (Prompt.data), as that
// encoder does. Every assistant turn keeps its reasoning: preserve_thinking, the default.
func (t Template) renderQwen4(msgs []Message, o Options) (Prompt, error) {
	effort, err := qwen4Effort(o)
	if err != nil {
		return nil, err
	}
	var p Prompt
	p.lit("<|im_start|>system\n")
	p.data("Reasoning effort is set to " + effort + ".")
	p.lit("<|im_end|>\n")
	for _, m := range msgs {
		switch m.Role {
		case "system", "developer":
			p.lit("<|im_start|>system\n")
			p.data(m.Content)
			p.lit("<|im_end|>\n")
		case "user":
			p.lit("<|im_start|>user\n")
			p.data(m.Content)
			p.lit("<|im_end|>\n")
		case "assistant":
			p.lit("<|im_start|>assistant\n<think>")
			p.data(trim(m.Reasoning))
			p.lit("</think>")
			p.data(trim(m.Content))
			p.lit("<|im_end|>\n")
		default:
			return nil, fmt.Errorf("chat: unexpected message role %q", m.Role)
		}
	}
	return append(p, t.Generation(o.Thinking)...), nil
}

// qwen4Effort is the effort a Qwen4 prompt names, by the encoder's table of enable_thinking and reasoning_effort.
func qwen4Effort(o Options) (string, error) {
	switch e := o.Effort; {
	case !o.Thinking && (e == "" || e == "off"):
		return "off", nil
	case o.Thinking && e == "":
		return "high", nil
	case o.Thinking && (e == "xhigh" || e == "high" || e == "low"):
		return e, nil
	case e == "off" || e == "xhigh" || e == "high" || e == "low":
		return "", fmt.Errorf("chat: conflicting thinking settings: enable_thinking %v with reasoning effort %q", o.Thinking, e)
	}
	return "", fmt.Errorf("chat: unsupported reasoning effort %q (xhigh, high, low, off)", o.Effort)
}

func (t Template) renderInkling2(msgs []Message, o Options) (Prompt, error) {
	effort, err := inklingEffort(o)
	if err != nil {
		return nil, err
	}
	var p Prompt
	emitted := false
	emitEffort := func() {
		p.lit("<|message_system|><|content_text|>Thinking effort level: " + effort + "<|end_message|>")
		emitted = true
	}
	roleTok := map[string]string{"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>"}
	for _, m := range msgs {
		tok, ok := roleTok[m.Role]
		if !ok {
			return nil, fmt.Errorf("chat: unexpected message role %q", m.Role)
		}
		if !emitted && m.Role != "system" {
			emitEffort()
		}
		if m.Role == "assistant" && m.Reasoning != "" {
			p.lit(tok + "<|content_thinking|>")
			p.data(m.Reasoning)
			p.lit("<|end_message|>")
		}
		if m.Content != "" || !(m.Role == "assistant" && m.Reasoning != "") {
			p.lit(tok + "<|content_text|>")
			p.data(m.Content)
			p.lit("<|end_message|>")
		}
		if m.Role == "assistant" {
			p.lit("<|content_model_end_sampling|>")
		}
	}
	if !emitted {
		emitEffort()
	}
	return p, nil
}

func inklingEffort(o Options) (string, error) {
	e := o.Effort
	if e == "" {
		return "0.9", nil // the jinja's default, whether or not enable_thinking is set
	}
	switch strings.TrimSpace(e) {
	case "none":
		return "0", nil
	case "minimal":
		return "0.1", nil
	case "low":
		return "0.2", nil
	case "medium":
		return "0.7", nil
	case "high":
		return "0.9", nil
	case "xhigh", "max":
		return "0.99", nil
	}
	return "", fmt.Errorf("chat: unsupported reasoning effort %q (none, minimal, low, medium, high, xhigh, max)", o.Effort)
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
