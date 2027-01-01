// Package chat renders the Qwen3.5, Qwen3.8, Qwen4 and Inkling-2 chat templates as prompts made of text and control-token
// segments, so text from API clients can never become a control token. The renderer is Go code that
// mirrors the shipped chat_template.jinja files branch by branch; a model's template file only decides which of those
// branches apply.
package chat

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// Template holds the features detected in a model's chat template. The zero value, for a model without one, renders
// Qwen ChatML with think blocks.
type Template struct {
	// Effort: the template knows reasoning_effort (Qwen3.8). With thinking on, an effort sentence opens the system
	// turn; an empty system message is dropped (templates without it render "<|im_start|>system\n<|im_end|>\n").
	Effort bool
	// SplitThink: an assistant message without reasoning has it split out of its content at "</think>" (Qwen3.5).
	SplitThink bool
	// PreserveThinking: the template has preserve_thinking, whose default keeps the think block of every assistant
	// turn instead of only those after the last user query (Qwen3.8).
	PreserveThinking bool
	// Qwen4: the template is Qwen4's, another format, which renderQwen4 renders: the two flags above are set for it
	// (its file has their words) and mean nothing.
	Qwen4 bool
	// Inkling2: Inkling-2's format, which renderInkling2 renders.
	Inkling2 bool
}

// ParseTemplate detects the features of a chat template's source.
func ParseTemplate(src string) Template {
	return Template{
		Effort:           strings.Contains(src, "reasoning_effort"),
		SplitThink:       strings.Contains(src, "content.split('</think>')"),
		PreserveThinking: strings.Contains(src, "preserve_thinking"),
		Qwen4:            strings.Contains(src, "'Reasoning effort is set to ' + effort"),
		Inkling2:         strings.Contains(src, "Thinking effort level:"),
	}
}

// LoadTemplate reads dir/chat_template.jinja or, when that file is missing, the chat_template string of
// dir/tokenizer_config.json, as HF does. A model with neither gets the zero Template and a nil error.
func LoadTemplate(dir string) (Template, error) {
	b, err := os.ReadFile(filepath.Join(dir, "chat_template.jinja"))
	if err == nil {
		return ParseTemplate(string(b)), nil
	}
	if !errors.Is(err, fs.ErrNotExist) {
		return Template{}, fmt.Errorf("chat template: %w", err)
	}
	b, err = os.ReadFile(filepath.Join(dir, "tokenizer_config.json"))
	if errors.Is(err, fs.ErrNotExist) {
		return Template{}, nil
	}
	if err != nil {
		return Template{}, fmt.Errorf("chat template: %w", err)
	}
	var cfg struct {
		ChatTemplate any `json:"chat_template"`
	}
	if err := json.Unmarshal(b, &cfg); err != nil {
		return Template{}, fmt.Errorf("chat template: tokenizer_config.json: %w", err)
	}
	// ponytail: the list form (named templates, never used by Qwen) counts as none; take its "default" entry if needed
	src, _ := cfg.ChatTemplate.(string)
	return ParseTemplate(src), nil
}

// The templates' own text, verbatim.
const (
	effortXHigh = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
	effortLow   = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
)
