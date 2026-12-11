//go:build ggml

package main

import (
	"errors"
	"fmt"

	"splitmeshai/internal/consumer"
	"splitmeshai/internal/ggml"
	"splitmeshai/internal/wire"
)

// engine runs a chunk of a GGUF model through ggml as the consumer's Engine.
type engine struct{ c *ggml.Chunk }

func (e engine) NewSession() (consumer.Session, error) {
	s, err := e.c.NewSession()
	if err != nil {
		return nil, err
	}
	return s, nil
}

func (e engine) KVBytesPerPos() int64 { return e.c.KVBytesPerPos() }

// Rewind puts a mark of a session's recurrent state back, for continuing a kept session.
func (e engine) Rewind(s consumer.Session, m consumer.Mark) error {
	return s.(*ggml.Session).Rewind(m.(*ggml.Mark))
}

// MoE and Steer make the engine a consumer.Router: the report of the chunk's routed experts, and their steering.
func (e engine) MoE() wire.MoE            { return e.c.MoE() }
func (e engine) Steer(s wire.Steer) error { return e.c.Steer(s) }

// Forward runs a batch in one pass (single-token steps of several sessions share it), with the candidates picked on
// the device and the marks the requests ask for taken on it. A batch the engine refuses before running anything runs
// request by request, so only the one at fault fails.
func (e engine) Forward(batch []*consumer.Request) error {
	steps := make([]ggml.Step, len(batch))
	for i, r := range batch {
		steps[i] = ggml.Step{S: r.Session.(*ggml.Session), Tokens: r.Tokens, X: r.X, T: r.T, Head: r.Head, TopK: r.TopK, MaxID: r.MaxToken,
			MarkAt: r.MarkAt}
	}
	res, err := e.c.Forward(steps)
	switch {
	case errors.Is(err, ggml.ErrDevice):
		return err
	case err != nil && len(batch) > 1:
		for i := range batch {
			if err := e.Forward(batch[i : i+1]); err != nil {
				return err
			}
		}
		return nil
	case err != nil:
		batch[0].Err = err
		return nil
	}
	for i, r := range batch {
		r.Hidden, r.Logits, r.TopIDs, r.TopLogits = res[i].Hidden, res[i].Logits, res[i].TopIDs, res[i].TopLogits
		if m := res[i].Mark; m != nil { // a nil *ggml.Mark would be a Mark that is not nil
			r.Mark = m
		}
	}
	return nil
}

// loadEngine loads the layers o names of the GGUF model file at path onto the device, and returns with the engine the
// positions a session may reach and the tokens a pass may carry (0: any). hidden is the width the consumer reports,
// read from the GGUF layout as a seeder of the model reads it, so the engine must agree.
func loadEngine(path string, hidden int, o ggml.Options) (consumer.Engine, int, int, error) {
	c, err := ggml.Load(path, o)
	if err != nil {
		return nil, 0, 0, err
	}
	if c.Hidden() != hidden {
		c.Close()
		return nil, 0, 0, fmt.Errorf("%s: ggml passes %d floats per token between chunks, its GGUF layout says %d", path, c.Hidden(), hidden)
	}
	return engine{c}, c.MaxPos(), c.MaxRows(), nil
}
