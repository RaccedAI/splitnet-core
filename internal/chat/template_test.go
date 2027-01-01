package chat

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadTemplate(t *testing.T) {
	for i, dir := range []string{"../../models/Qwen3.5-0.8B-Q4_K_M", "../../models/Qwen3.8-27B-MLX-4bit", qwen4Dir} {
		t.Run(templates[i].name, func(t *testing.T) {
			if _, err := os.Stat(filepath.Join(dir, "chat_template.jinja")); err != nil {
				t.Skip("no chat template at " + dir)
			}
			if got, err := LoadTemplate(dir); err != nil || got != templates[i].t {
				t.Errorf("LoadTemplate = %+v, %v; want %+v", got, err, templates[i].t)
			}
		})
	}
	t.Run("inkling2", func(t *testing.T) {
		dir := "../../models/Inkling-2-Mini"
		if _, err := os.Stat(filepath.Join(dir, "chat_template.jinja")); err != nil {
			t.Skip("no chat template at " + dir)
		}
		want := Template{Effort: true, Inkling2: true}
		if got, err := LoadTemplate(dir); err != nil || got != want {
			t.Errorf("LoadTemplate = %+v, %v; want %+v", got, err, want)
		}
	})
}

func TestParseTemplateInkling2(t *testing.T) {
	if got := ParseTemplate("Thinking effort level:"); !got.Inkling2 {
		t.Errorf("Inkling-2 template missed: %+v", got)
	}
	if got := ParseTemplate("<|content_thinking|>"); got.Inkling2 {
		t.Errorf("<|content_thinking|> alone counted as Inkling-2: %+v", got)
	}
}

// Without chat_template.jinja the template comes from tokenizer_config.json, as HF reads it. A file name with a "/"
// makes its first part a directory, so reading it fails.
func TestLoadTemplateFallback(t *testing.T) {
	cases := []struct {
		name  string
		files map[string]string
		want  Template
		err   bool
	}{
		{"no template", nil, Template{}, false},
		{"tokenizer_config.json without one", map[string]string{"tokenizer_config.json": `{"eos_token": "<|im_end|>"}`}, Template{}, false},
		{"tokenizer_config.json", map[string]string{"tokenizer_config.json": `{"chat_template": "{%- if tools %}{{ reasoning_effort }}"}`},
			Template{Effort: true}, false},
		{"named templates", map[string]string{"tokenizer_config.json": `{"chat_template": [{"name": "default", "template": "reasoning_effort"}]}`},
			Template{}, false},
		{"chat_template.jinja first", map[string]string{"chat_template.jinja": "content.split('</think>')",
			"tokenizer_config.json": `{"chat_template": "reasoning_effort"}`}, Template{SplitThink: true}, false},
		{"malformed tokenizer_config.json", map[string]string{"tokenizer_config.json": `{"chat_template": `}, Template{}, true},
		{"unreadable chat_template.jinja", map[string]string{"chat_template.jinja/x": ""}, Template{}, true},
		{"unreadable tokenizer_config.json", map[string]string{"tokenizer_config.json/x": ""}, Template{}, true},
	}
	for _, c := range cases {
		dir := t.TempDir()
		for name, body := range c.files {
			path := filepath.Join(dir, name)
			if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		got, err := LoadTemplate(dir)
		if got != c.want || (err != nil) != c.err {
			t.Errorf("%s: got %+v, %v; want %+v, error %v", c.name, got, err, c.want, c.err)
		}
	}
}
