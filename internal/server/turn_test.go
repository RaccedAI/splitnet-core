package server

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"splitmeshai/internal/tok"
)

// TestTurn feeds sampled tokens to a turn and checks what it emits and whether it ends. A turn still going when the
// tokens run out is ended as the budget would end it.
func TestTurn(t *testing.T) {
	tk := testTokenizer(t)
	ids := specialIDs(tk, nil)
	thinking := genParams{thinking: true}
	for _, c := range []struct {
		name               string
		script             string
		p                  genParams
		content, reasoning string
		ended              bool
	}{
		{name: "plain", script: "Hello there.<|im_end|>", content: "Hello there.", ended: true},
		{name: "length", script: "Hello wor", p: genParams{stop: []string{"world"}}, content: "Hello wor"},
		{name: "stop across tokens", script: "Hello there. More.<|im_end|>", p: genParams{stop: []string{"o t"}}, content: "Hell", ended: true},
		{name: "earliest stop wins", script: "abc def ghi<|im_end|>", p: genParams{stop: []string{"def", "c d"}}, content: "ab", ended: true},
		{name: "stop after a multibyte rune", script: "Prix: 5€ net, 6€ brut<|im_end|>", p: genParams{stop: []string{"€ b"}}, content: "Prix: 5€ net, 6", ended: true},
		{name: "endoftext is EOS", script: "Hi<|endoftext|>more", content: "Hi", ended: true},
		{name: "reasoning", script: "Plan it.</think>\n\n Answer.<|im_end|>", p: thinking, reasoning: "Plan it.", content: "Answer.", ended: true},
		{name: "think end outside reasoning is text", script: "a</think>b<|im_end|>", content: "a</think>b", ended: true},
		{name: "a tool call is text", script: "<tool_call>\n<function=web_search>\n</function>\n</tool_call><|im_end|>",
			content: "<tool_call>\n<function=web_search>\n</function>\n</tool_call>", ended: true},
	} {
		t.Run(c.name, func(t *testing.T) {
			var content, reasoning strings.Builder
			tr := newTurn(&ids, tk, c.p, func(s string, r bool) {
				if !utf8.ValidString(s) {
					t.Errorf("delta %q splits a rune", s)
				}
				if r {
					reasoning.WriteString(s)
				} else {
					content.WriteString(s)
				}
			})
			ended := false
			for _, id := range encode(t, c.script) {
				if ended = tr.add(id); ended {
					break
				}
			}
			if !ended {
				tr.end()
			}
			if ended != c.ended || content.String() != c.content || reasoning.String() != c.reasoning {
				t.Errorf("ended %v, content %.80q, reasoning %q; want %v, %.80q, %q", ended, content.String(), reasoning.String(), c.ended, c.content, c.reasoning)
			}
		})
	}
	if stop := ids.stopIDs(); len(stop) < 2 {
		t.Errorf("stop ids %v, want <|im_end|> and <|endoftext|> at least", stop)
	}
}

func TestInklingTurn(t *testing.T) {
	dir := "../../models/Inkling-2-Mini"
	if _, err := os.Stat(filepath.Join(dir, "tokenizer.json")); err != nil {
		t.Skip("no tokenizer at " + dir)
	}
	tk, err := tok.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	ids := specialIDs(tk, nil)
	if !ids.inkling {
		t.Fatal("Inkling-2 control tokens missing")
	}
	end, _ := tk.Special("<|content_model_end_sampling|>")
	if !ids.eos[end] {
		t.Fatal("<|content_model_end_sampling|> is not a stop id")
	}
	for _, c := range []struct {
		name, script, content, reasoning string
		ended                            bool
	}{
		{"plain", "<|content_text|>Hello there.<|end_message|><|content_model_end_sampling|>", "Hello there.", "", true},
		{"thinking", "<|content_thinking|>Plan it.<|end_message|><|content_text|>Answer.<|end_message|><|content_model_end_sampling|>", "Answer.", "Plan it.", true},
		{"model header", "<|message_model|><|content_text|>Hi<|end_message|><|content_model_end_sampling|>", "Hi", "", true},
	} {
		t.Run(c.name, func(t *testing.T) {
			var content, reasoning strings.Builder
			tr := newTurn(&ids, tk, genParams{}, func(s string, r bool) {
				if r {
					reasoning.WriteString(s)
				} else {
					content.WriteString(s)
				}
			})
			toks, err := tk.Encode(c.script)
			if err != nil {
				t.Fatal(err)
			}
			ended := false
			for _, id := range toks {
				if ended = tr.add(id); ended {
					break
				}
			}
			if !ended {
				tr.end()
			}
			if ended != c.ended || content.String() != c.content || reasoning.String() != c.reasoning {
				t.Errorf("ended %v, content %q, reasoning %q; want %v, %q, %q", ended, content.String(), reasoning.String(), c.ended, c.content, c.reasoning)
			}
		})
	}
}
