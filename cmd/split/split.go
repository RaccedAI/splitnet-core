package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"splitmeshai/internal/gguf"
)

// config is what the command line asks for.
type config struct {
	Model  string // source model: a .gguf file or the dir holding it
	Out    string // output dir; chunk<i> dirs go below it
	N      int    // number of equal chunks, unless Ranges is set
	Ranges string // explicit layer ranges, "0:8,8:16,16:24"
	ID     string // model id written into the chunks; empty: a chunk file's own, else the source dir's name
	Check  bool   // plan and CheckRange only; write nothing
}

// run cuts the GGUF model in cfg.Model (a .gguf file, any file of a split one, or a directory gguf.Find resolves) into
// chunk1, chunk2, ... below cfg.Out (numbered from 1, as `pull -chunk` and its -list count the chunks of a bridge):
// each holds model.gguf, a GGUF file of its layer range with the metadata a consumer reads (layer range and model id),
// plus the config and tokenizer files the model has. It reports each chunk on w, with a status line while its weights
// are written. Nothing is written when the ranges do not tile the model, or put a qwen4exp model's PLE layer, which
// reads token ids, outside the first chunk, or cut an inkling2_loop core. -check stops after those checks.
// Cancelling ctx stops the chunk being written too, leaving no partial weights file.
func run(ctx context.Context, w io.Writer, cfg config) error {
	if cfg.Model == "" {
		return errors.New("-model is required")
	}
	if p, err := gguf.Find(cfg.Model); err != nil {
		return err
	} else if p == "" {
		return fmt.Errorf("%s holds no .gguf file", cfg.Model)
	}
	f, err := gguf.Open(cfg.Model)
	if err != nil {
		return err
	}
	defer f.Close()
	rs, err := plan(cfg, f.NLayers)
	if err != nil {
		return err
	}
	for _, r := range rs {
		if err := f.CheckRange(r.a, r.b); err != nil {
			return err
		}
	}
	if cfg.Check {
		return nil
	}
	src, err := filepath.Abs(filepath.Dir(f.Path))
	if err != nil {
		return err
	}
	id := cfg.ID
	if id == "" {
		id = f.Model // the source is a chunk file
	}
	if id == "" {
		id = filepath.Base(src) // what a consumer on the whole model reports
	}
	for i, r := range rs {
		if err := ctx.Err(); err != nil {
			return err
		}
		im, err := f.Chunk(r.a, r.b, id)
		if err != nil {
			return fmt.Errorf("chunk%d: %w", i+1, err)
		}
		if err := writeChunk(ctx, w, cfg.Out, i, r, src, im); err != nil {
			return err
		}
	}
	return nil
}

// writeChunk writes chunk i+1, layers r, into out/chunk<i+1>: the side files of the source dir src, and im as
// model.gguf, drawing a status line on w meanwhile and a summary (size and time) once it is in place.
func writeChunk(ctx context.Context, w io.Writer, out string, i int, r layerRange, src string, im *gguf.Image) error {
	name := fmt.Sprintf("chunk%d", i+1)
	dir := filepath.Join(out, name)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	if _, err := gguf.CopySideFiles(src, dir); err != nil {
		return err
	}
	start := time.Now()
	if err := im.WriteFile(filepath.Join(dir, "model.gguf"), &meter{ctx: ctx, out: w, name: name, total: im.Size()}); err != nil {
		fmt.Fprintln(w) // the status line stays, showing where it stopped
		return fmt.Errorf("%s: %w", name, err)
	}
	// longer than the status line, so it covers it
	fmt.Fprintf(w, "\r%s: layers [%d,%d), %.2f GB in %.1f s -> %s\n", name, r.a, r.b, float64(im.Size())/1e9, time.Since(start).Seconds(), dir)
	return nil
}

// meter counts the bytes of a chunk as they are written and redraws its status line on out at most once a second, as
// pull does for a download, and once the last byte is in, so the final flush and sync show 100%. Once ctx is done
// (Ctrl-C) it fails the write, which removes the chunk's temporary file.
type meter struct {
	ctx      context.Context
	out      io.Writer
	name     string
	n, total int64
	last     time.Time
}

func (m *meter) Write(b []byte) (int, error) {
	if err := m.ctx.Err(); err != nil {
		return 0, err
	}
	m.n += int64(len(b))
	if m.n == m.total || time.Since(m.last) >= time.Second {
		m.last = time.Now()
		fmt.Fprintf(m.out, "\r%s: %.2f GB of %.2f GB (%d%%)", m.name, float64(m.n)/1e9, float64(m.total)/1e9, 100*m.n/m.total)
	}
	return len(b), nil
}
