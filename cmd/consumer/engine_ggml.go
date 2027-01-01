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

func (e engine) NewBytes(n int) int64 { return e.c.NewBytes(n) }

// Rewind puts a mark of a session's recurrent state back, for continuing a kept session.
func (e engine) Rewind(s consumer.Session, m consumer.Mark) error {
	return s.(*ggml.Session).Rewind(m.(*ggml.Mark))
}

// Fork starts a new session as a copy of s at its mark m, as for a session that starts from another's prefix.
func (e engine) Fork(s consumer.Session, m consumer.Mark) (consumer.Session, error) {
	fs, err := e.c.Fork(s.(*ggml.Session), m.(*ggml.Mark))
	if err != nil {
		return nil, err // not a nil *ggml.Session, which would be a Session that is not nil
	}
	return fs, nil
}

// Rollback has a session go on from a position among the rows its last pass left pending.
func (e engine) Rollback(s consumer.Session, pos int) error { return s.(*ggml.Session).Rollback(pos) }

// Save, Restore and SaveBytes make the engine a consumer.Saver: a copy of a session's state for a window that runs
// ahead, and the way back to it.
func (e engine) Reserve(s consumer.Session) error          { return s.(*ggml.Session).Reserve() }
func (e engine) Save(s consumer.Session) error             { return s.(*ggml.Session).Save() }
func (e engine) Restore(s consumer.Session, pos int) error { return s.(*ggml.Session).Restore(pos) }
func (e engine) SaveBytes(s consumer.Session) int64 {
	if s == nil {
		return e.c.NewBytes(0)
	}
	return s.(*ggml.Session).SaveBytes()
}
func (e engine) Saved(s consumer.Session) int { return s.(*ggml.Session).Saved() }

// drafter is the engine of a chunk with the model's MTP head, which makes it a consumer.Drafter.
type drafter struct{ engine }

func (e drafter) Draft(batch []*consumer.Draft) {
	var ss []*ggml.Session
	var tokens []int32
	var n []int
	var of []*consumer.Draft
	for _, d := range batch {
		s := d.Session.(*ggml.Session)
		if d.Err = s.Rollback(d.Pos); d.Err == nil {
			ss, tokens, n, of = append(ss, s), append(tokens, d.Token), append(n, d.N), append(of, d)
		}
	}
	if len(ss) == 0 {
		return
	}
	ids, err := e.c.Draft(ss, tokens, n)
	for i, d := range of {
		d.IDs, d.Err = ids[i], err
	}
}

// MoE and Steer make the engine a consumer.Router: the report of the chunk's routed experts, and their steering.
func (e engine) MoE() wire.MoE            { return e.c.MoE() }
func (e engine) Steer(s wire.Steer) error { return e.c.Steer(s) }

// Forward runs a batch in one pass (single-token steps of several sessions share it, and their windows and a part of a
// prompt with them where the chunk has no cap on a pass's rows), with the candidates picked on the device and the marks
// the requests ask for taken on it. A batch the engine refuses before running anything runs request by request, so only the one at fault
// fails.
func (e engine) Forward(batch []*consumer.Request) error {
	steps := make([]ggml.Step, len(batch))
	for i, r := range batch {
		steps[i] = ggml.Step{S: r.Session.(*ggml.Session), Tokens: r.Tokens, X: r.X, T: r.T, Head: r.Head, TopK: r.TopK, MaxID: r.MaxToken,
			MarkAt: r.MarkAt, Window: r.Window, Rows: r.Rows, IDs: r.IDs, Quiet: r.Quiet}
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

// device names the device the engine runs on, such as MTL0 or CUDA0, once a model is loaded.
func device() string { return ggml.Device() }

// loadEngine loads the layers o names of the GGUF model file at path onto the device, and returns with the engine the
// positions a session may reach, the tokens a pass may carry (0: any) and the rows one may leave pending (0: none).
// hidden is the width the consumer reports, read from the GGUF layout as a seeder of the model reads it, so the engine
// must agree.
func loadEngine(path string, hidden int, o ggml.Options) (consumer.Engine, int, int, int, error) {
	c, err := ggml.Load(path, o)
	if err != nil {
		return nil, 0, 0, 0, err
	}
	if c.Hidden() != hidden {
		c.Close()
		return nil, 0, 0, 0, fmt.Errorf("%s: ggml passes %d floats per token between chunks, its GGUF layout says %d", path, c.Hidden(), hidden)
	}
	e := engine{c}
	if c.HasMTP() {
		return drafter{e}, c.MaxPos(), c.MaxRows(), c.Window(), nil
	}
	return e, c.MaxPos(), c.MaxRows(), c.Window(), nil
}

func (e engine) SetTaps(taps []int) { e.c.SetTaps(taps) }
func (e engine) Hop() int           { return e.c.Hop() }
func (e engine) Taps() []int        { return e.c.Taps() }
