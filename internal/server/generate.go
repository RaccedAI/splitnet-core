package server

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"log"
	"net/rpc"
	"slices"
	"time"

	"splitmeshai/internal/wire"
)

const (
	freeTimeout = 5 * time.Second
	pollWait    = 20 * time.Second // one long poll for a session's tokens
	maxReplays  = 3                // sessions started for one request after its first was lost
)

// sink receives a generation's output in order: text deltas, and trace steps (nil: no trace).
type sink struct {
	text  func(text string, reasoning bool)
	trace func(traceStep)
}

// traceHop is one stage's part in a step, as the stream's trace chunks report it. NS is the time the frame spent at
// the stage, from its arrival to the result's hand-off, and ComputeNS the engine pass in it; both are that consumer's
// own measurements. LinkNS is the time from the stage before handing its frame off to this one receiving it, between
// two machines' clocks: it is as good as their clocks agree, and only its sum round the ring is exact. PingNS is the
// round trip between the two stages by the way the frame came, as the bridge knows it (wire.Hop.Ping), left out when
// it does not.
type traceHop struct {
	Chunk     int        `json:"chunk"`
	Consumer  string     `json:"consumer"`
	Layers    wire.Range `json:"layers"`
	Pos       int        `json:"pos"`
	T         int        `json:"t"`
	InBytes   int        `json:"in_bytes"`
	OutBytes  int        `json:"out_bytes"`
	NS        int64      `json:"ns"`
	ComputeNS int64      `json:"compute_ns"`
	LinkNS    int64      `json:"link_ns"`
	PingNS    int64      `json:"ping_ns,omitempty"`
	Direct    bool       `json:"direct"`
}

// traceStep is one generated token as the stream's trace chunks report it: the hops of everything the pipeline ran
// for it (the prompt's passes for a session's first token, one decode step for the others), and StepNS, the time from
// the token before to this one on the head's clock (for a session's first: from the prompt's arrival at the first
// stage). Attempt counts the sessions the request has used: above 1, an earlier one was lost and this one replayed its
// tokens (TokensIn then counts those too).
type traceStep struct {
	Attempt  int        `json:"attempt"`
	Pos      int        `json:"pos"`
	TokensIn int        `json:"tokens_in"`
	Token    int32      `json:"token"`
	Piece    string     `json:"piece"`
	StepNS   int64      `json:"step_ns"`
	Hops     []traceHop `json:"hops"`
}

// gen is one request's generation: the prompt, the tokens sampled so far, and the bridge session that is generating
// the rest. A session that is lost (a consumer left) is replaced by one that replays the prompt and those tokens, so
// the request goes on where it was.
type gen struct {
	s       *Server
	p       genParams
	out     sink
	prompt  []int32
	sampled []int32
	used    int    // tokens sampled: the completion budget spent
	session uint64 // the bridge session in use, 0 before the first and after its end was confirmed
	attempt int    // sessions started so far
	finish  string
}

// generate runs prompt to the end of the answer. The returned gen is never nil; the caller frees it (g.free) after
// writing the response, while it still holds the generation slot.
func (s *Server) generate(ctx context.Context, prompt []int32, p genParams, out sink) (*gen, error) {
	g := &gen{s: s, p: p, out: out, prompt: prompt}
	for g.p.seed == 0 { // picked here, once, so a replayed session draws what the lost one would have
		var b [8]byte
		rand.Read(b[:])
		g.p.seed = int64(binary.LittleEndian.Uint64(b[:]) >> 1)
	}
	t := newTurn(&s.ids, s.tk, p, out.text)
	pause := s.replayPause
	for {
		err := g.run(ctx, t)
		if !isLost(err) || g.attempt > maxReplays {
			return g, err
		}
		log.Printf("session %x: %q; replaying its %d tokens on a new one", g.session, err.Error(), len(g.prompt)+len(g.sampled))
		g.free()
		select {
		case <-ctx.Done():
			return g, ctx.Err()
		case <-time.After(pause):
			pause *= 2
		}
	}
}

// run generates on a new session, from the prompt and what was sampled before, until the answer ends or the session
// does.
func (g *gen) run(ctx context.Context, t *turn) error {
	s := g.s
	left := g.p.max - g.used
	if left <= 0 {
		g.finish = "length"
		if t.end() {
			g.finish = "stop"
		}
		return nil
	}
	g.attempt++
	var b [8]byte
	rand.Read(b[:])
	session := binary.LittleEndian.Uint64(b[:]) | 1 // never 0
	fed := slices.Concat(g.prompt, g.sampled)
	args := wire.RunArgs{Session: session, Model: s.model, Tokens: fed, Sampling: wire.Sampling{Temp: g.p.temp, TopP: g.p.topP, TopK: g.p.topK,
		Seed: g.p.seed, Step0: g.used, Stop: s.ids.stopIDs(), MaxNew: left, MaxToken: s.tk.NumTokens()}}
	if err := s.bridge.call(ctx, wire.BridgeRun, args, &wire.RunReply{}); err != nil {
		return err
	}
	g.session = session
	var headSend int64 // when the head handed the token before on
	for n := 0; ; {
		var r wire.NextReply
		if err := s.bridge.call(ctx, wire.BridgeNext, wire.NextArgs{Session: session, After: n, Wait: pollWait}, &r); err != nil {
			return err
		}
		for _, tk := range r.Tokens {
			if g.out.trace != nil {
				st := traceStep{Attempt: g.attempt, Pos: len(fed) + n - 1, TokensIn: 1, Token: tk.ID, Piece: s.tk.Decode([]int32{tk.ID})}
				if n == 0 {
					st.Pos, st.TokensIn = 0, len(fed)
				}
				st.Hops, st.StepNS, headSend = traceHops(tk.Hops, headSend)
				g.out.trace(st)
			}
			n++
			g.sampled, g.used = append(g.sampled, tk.ID), g.used+1
			if t.add(tk.ID) {
				g.finish = "stop"
				return nil
			}
		}
		switch {
		case !r.Done:
		case r.Why == wire.WhyLength || r.Why == wire.WhyStop: // the stop ids are this turn's own end: the head never saw one here
			g.finish = "length"
			if t.end() {
				g.finish = "stop"
			}
			return nil
		default: // lost, or failed
			return rpc.ServerError(r.Err)
		}
	}
}

// traceHops turns a token's hops into the trace's, and returns the step's time and when the head handed the token on.
// prev is when it handed on the one before (0: none).
func traceHops(hops []wire.Hop, prev int64) (out []traceHop, step, send int64) {
	last := prev
	for _, h := range hops {
		th := traceHop{Chunk: h.Index, Consumer: h.Consumer, Layers: h.Layers, Pos: h.Pos, T: h.T, InBytes: h.InBytes, OutBytes: h.OutBytes,
			NS: h.Send - h.Recv, ComputeNS: h.Send - h.Start, Direct: h.Direct}
		if last != 0 { // a session's first frame comes from its bridge, not from a stage
			th.LinkNS, th.PingNS = max(h.Recv-last, 0), h.Ping
		}
		out, last = append(out, th), h.Send
	}
	if len(hops) == 0 {
		return out, 0, prev
	}
	if send = hops[len(hops)-1].Send; prev != 0 {
		return out, send - prev, send
	}
	return out, max(send-hops[0].Recv, 0), send
}

// usage is the request's token usage.
func (g *gen) usage() map[string]int {
	return map[string]int{"prompt_tokens": len(g.prompt), "completion_tokens": g.used, "total_tokens": len(g.prompt) + g.used}
}

// free ends the bridge session in use, if any: its stages stop and drop its state. A ring left alone would run to the
// end of its budget.
func (g *gen) free() {
	if g.session == 0 {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), freeTimeout)
	defer cancel()
	if err := g.s.bridge.call(ctx, wire.BridgeFree, g.session, &wire.Empty{}); err != nil {
		log.Printf("free session %x: %q", g.session, err.Error())
	}
	g.session = 0
}
