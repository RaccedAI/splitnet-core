package main

import (
	"path/filepath"

	"splitmeshai/internal/consumer"
	"splitmeshai/internal/ggml"
	"splitmeshai/internal/gguf"
	"splitmeshai/internal/wire"
)

// loaded is a chunk ready to serve: its engine (nil for a seeder), what it tells the bridge, the files it serves (nil
// for none), and the engine's limits: the positions a session may reach, and the tokens a pass may carry (0: any).
type loaded struct {
	eng     consumer.Engine
	info    wire.Info
	files   *consumer.Files
	maxPos  int
	maxRows int
}

// load readies the layers o names of the GGUF model at path, negative bounds meaning the layers the files hold; path
// is a file, any file of a split model, a chunk file split or pull wrote, or a directory holding one of these
// (gguf.Find). The model id defaults to a chunk file's own, else to the file's directory name, which is what a server
// started on that directory reports. With serveFiles the consumer serves its layer range as one GGUF file, model.gguf,
// plus the directory's side files. The Info comes from the GGUF layout, in pure Go, so a seeder (seed: no engine, the
// files only mapped) needs no ggml build and reports what a consumer running the same layers does.
func load(path, modelID string, serveFiles, seed bool, o ggml.Options) (loaded, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return loaded{}, err
	}
	if o.Layer0 < 0 || o.Layer1 < 0 {
		o.Layer0, o.Layer1 = f.Layer0, f.Layer1
	}
	if modelID == "" {
		modelID = f.Model
	}
	if modelID == "" {
		modelID = filepath.Base(filepath.Dir(f.Path))
	}
	l := loaded{maxPos: o.MaxPos, info: wire.Info{Model: modelID, ConfigHash: f.ConfigHash(), Layers: wire.Range{Layer0: o.Layer0, Layer1: o.Layer1},
		NLayers: f.NLayers, Hidden: f.Hidden, Vocab: f.Vocab, HasEmbed: o.Layer0 == 0, HasHead: o.Layer1 == f.NLayers,
		Arch: f.Arch, Context: f.Context, Experts: f.Experts, ExpertsUsed: f.ExpertsUsed}}
	if !seed {
		if l.eng, l.maxPos, l.maxRows, err = loadEngine(f.Path, f.Hidden, o); err != nil {
			f.Close()
			return loaded{}, err
		}
	}
	if !serveFiles {
		f.Close()
		return l, nil
	}
	img, err := f.Chunk(o.Layer0, o.Layer1, modelID) // checks the range; reads the files' maps, which stay open for good
	if err != nil {
		return loaded{}, err
	}
	l.files = consumer.NewFiles(filepath.Dir(f.Path), "model.gguf", img)
	return l, nil
}
