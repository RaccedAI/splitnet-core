package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"

	"splitmeshai/internal/gguf"
)

// modelFiles is what the server reads of a model directory besides the tokenizer and the chat template: the ids that
// end an answer, the layer count (to say what is missing while nothing hosts the model), the sampling defaults, and
// the model id the consumers report.
type modelFiles struct {
	EOS            []int32
	NLayers        int
	Temp, TopP     float32
	TopK           int
	ID             string
	hasGenDefaults bool
}

// loadModelFiles reads dir/config.json (flat, or with the text model under text_config) and generation_config.json,
// which may be missing. The id is that of a chunk file split or pull wrote into dir, else the directory's name, which
// is what a consumer of a model file in it reports.
func loadModelFiles(dir string) (modelFiles, error) {
	var md modelFiles
	type text struct {
		Layers int             `json:"num_hidden_layers"`
		EOS    json.RawMessage `json:"eos_token_id"`
	}
	var cfg struct {
		text
		Text *text `json:"text_config"`
	}
	b, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return md, err
	}
	if err := json.Unmarshal(b, &cfg); err != nil {
		return md, fmt.Errorf("%s: %w", filepath.Join(dir, "config.json"), err)
	}
	t := cfg.text
	if cfg.Text != nil {
		if t.Layers = cfg.Text.Layers; len(cfg.Text.EOS) > 0 {
			t.EOS = cfg.Text.EOS
		}
	}
	if md.NLayers = t.Layers; md.NLayers <= 0 {
		return md, fmt.Errorf("%s: no num_hidden_layers", filepath.Join(dir, "config.json"))
	}
	var one int32
	if len(t.EOS) > 0 && json.Unmarshal(t.EOS, &one) == nil {
		md.EOS = []int32{one}
	} else if len(t.EOS) > 0 {
		json.Unmarshal(t.EOS, &md.EOS) // anything else leaves the tokenizer's own end tokens
	}
	var gen struct {
		Temperature float32 `json:"temperature"`
		TopK        int     `json:"top_k"`
		TopP        float32 `json:"top_p"`
	}
	if b, err := os.ReadFile(filepath.Join(dir, "generation_config.json")); err == nil {
		if json.Unmarshal(b, &gen) == nil && gen.Temperature > 0 {
			md.Temp, md.TopP, md.TopK, md.hasGenDefaults = gen.Temperature, gen.TopP, gen.TopK, true
		}
	} else if !errors.Is(err, fs.ErrNotExist) {
		return md, err
	}
	if abs, err := filepath.Abs(dir); err == nil {
		md.ID = filepath.Base(abs)
	}
	if path, err := gguf.Find(dir); err == nil && path != "" {
		if f, err := gguf.Open(path); err == nil {
			if f.Model != "" {
				md.ID = f.Model
			}
			f.Close()
		}
	}
	return md, nil
}
