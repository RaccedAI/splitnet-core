package main

import (
	"context"
	"fmt"
	"io"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/hub"
	"splitmeshai/internal/wire"
)

const huggingFace = "https://huggingface.co"

// run does what cfg asks for. The listing goes to stdout, the progress of a download to stderr.
func run(ctx context.Context, cfg config, stdout, stderr io.Writer) error {
	switch {
	case cfg.Bridge != "":
	case cfg.Layers != hub.Layers{}:
		return hub.PullLayers(ctx, huggingFace, cfg.Repo, cfg.Rev, cfg.Out, cfg.Layers, cfg.ID, stderr, cfg.Files...)
	default:
		return hub.Pull(ctx, huggingFace, cfg.Repo, cfg.Rev, cfg.Out, stderr, cfg.Files...)
	}
	key, err := auth.LoadKey(cfg.Key)
	if err != nil {
		return err
	}
	known := auth.KnownBridges(cfg.Key)
	if cfg.List {
		comp, err := hub.ListComposition(ctx, cfg.Bridge, key, known, cfg.Wait)
		if err != nil {
			return err
		}
		printComposition(stdout, comp)
		return nil
	}
	return hub.PullChunk(ctx, cfg.Bridge, key, known, cfg.Wait, cfg.Model, cfg.Chunk, cfg.Out, stderr)
}

// printComposition lists the models of c with their chunks, numbered the way `pull -chunk` counts them: from 1, in the
// order the bridge lists them, which is the order it numbers them in (by first layer, then by last). A chunk's
// seeders, which serve its files but host nothing, are counted apart from its consumers.
func printComposition(w io.Writer, c wire.Composition) {
	if len(c.Models) == 0 {
		fmt.Fprintln(w, "the bridge hosts no models")
		return
	}
	for _, m := range c.Models {
		state := "complete"
		if !m.Complete {
			state = "incomplete"
			if m.Problem != "" {
				state += ": " + hub.Plain(m.Problem)
			}
		}
		fmt.Fprintf(w, "%s: %d layers, %s\n", hub.Plain(m.ID), m.NLayers, state)
		for i, g := range m.Chunks {
			seeders := 0
			for _, c := range g.Consumers {
				if c.Seed {
					seeders++
				}
			}
			fmt.Fprintf(w, "  chunk %d  layers %-9s  consumers %d", i+1, g.Layers, len(g.Consumers)-seeders)
			if seeders > 0 {
				fmt.Fprintf(w, "  seeders %d", seeders)
			}
			fmt.Fprintln(w)
		}
	}
}
