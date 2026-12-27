package server

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"log"
	"net/rpc"
	"slices"
	"strings"
	"time"

	"splitmeshai/internal/wire"
)

const (
	freeTimeout = 5 * time.Second
	keepTimeout = 15 * time.Second // over the bridge's own wait for every stage to say what it keeps
	pollWait    = 20 * time.Second // one long poll for a session's tokens
	maxReplays  = 3                // lost sessions replayed for one request after its first was lost
	replayWait  = 30 * time.Second // how long a replay may keep finding the pipeline incomplete or busy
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
// tokens (TokensIn then counts those too). Cached, on a session's first step, is the prompt's positions it did not run,
// since it continued a session the bridge kept: TokensIn counts the rest, which ran.
type traceStep struct {
	Attempt  int        `json:"attempt"`
	Pos      int        `json:"pos"`
	TokensIn int        `json:"tokens_in"`
	Cached   int        `json:"cached,omitempty"`
	Token    int32      `json:"token"`
	Piece    string     `json:"piece"`
	StepNS   int64      `json:"step_ns"`
	Hops     []traceHop `json:"hops"`
}

// gen is one request's generation: the prompt, the tokens sampled so far, and the bridge session that is generating
// the rest. A session that is lost (a consumer left) is replaced by one that replays the prompt and those tokens, so
// the request goes on where it was. The first session may continue one that the bridge kept for this server after an
// earlier request, when the prompt shares a prefix with it: then it runs only the rest.
type gen struct {
	s       *Server
	p       genParams
	out     sink
	prompt  []int32
	sampled []int32
	used    int    // tokens sampled: the completion budget spent
	session uint64 // the bridge session in use, 0 before the first and after its end was confirmed
	at      int    // where that session continued a kept one or copied one: the positions it did not run (0: it ran them all)
	from    string // where it continued from: "end" or "mark" of a kept session, "prefix" of a session it copied
	source  uint64 // the session it copied
	prefix  int    // where the bridge says the session holds its prefix mark (0: nowhere)
	fresh   bool   // continue and copy nothing: a continue or a copy did not take
	attempt int    // sessions started so far
	finish  string
}

// generate runs prompt to the end of the answer. The returned gen is never nil; the caller closes it after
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
	lost := 0
	var until time.Time
	for {
		err := g.run(ctx, t)
		if ctx.Err() != nil {
			return g, ctx.Err()
		}
		if !retryGeneration(err, g.attempt > 1 && g.session == 0) {
			return g, err
		}
		if classify(err).Type == "session_lost" {
			lost++
			until = time.Now().Add(s.replayWait) // a later loss gets its own reconnect window
			if lost > maxReplays {
				return g, err
			}
		} else if until.IsZero() || !time.Now().Before(until) {
			return g, err
		}
		log.Printf("session %x: %q; replaying its %d tokens on a new one", g.session, err.Error(), len(g.prompt)+len(g.sampled))
		g.free()
		select {
		case <-ctx.Done():
			return g, ctx.Err()
		case <-time.After(pause):
			pause = min(pause*2, 8*time.Second)
		}
	}
}

// startSession also owns cleanup when the caller leaves before Run replies. Free must follow Run: a Free
// that reaches the bridge first would find no session. A failed continue still owns the state taken from keep.
func (s *Server) startSession(ctx context.Context, a wire.RunArgs, rep *wire.RunReply) error {
	pending, _, err := s.bridge.do(ctx, wire.BridgeRun, a, rep)
	id, continuing := a.Session, a.At > 0 && a.From == 0
	if pending != nil {
		go func() {
			if call := <-pending; call.Error == nil || continuing {
				s.freeSession(id)
			}
		}()
	} else if err != nil && continuing {
		s.freeSession(id)
	}
	return err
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
	fed := slices.Concat(g.prompt, g.sampled)
	sampling := wire.Sampling{Temp: g.p.temp, TopP: g.p.topP, TopK: g.p.topK, Seed: g.p.seed, Step0: g.used, Stop: s.ids.stopIDs(),
		MaxNew: left, MaxToken: s.tk.NumTokens()}
	// A kept session continues at or past the prefix, else a copy of one that shares it starts at the prefix, else a kept
	// session continues short of it.
	took := g.resume(ctx, fed, sampling, g.p.prefix)
	if !took && g.p.prefix > 0 {
		took = g.fork(ctx, fed, sampling) || g.resume(ctx, fed, sampling, 0)
	}
	if !took {
		session := newSession()
		args := wire.RunArgs{Session: session, Model: s.model, Tokens: fed, Sampling: sampling, Marks: g.marks(0, len(fed)), Prefix: g.p.prefix}
		var rep wire.RunReply
		if err := s.startSession(ctx, args, &rep); err != nil {
			return err
		}
		g.session, g.at, g.from, g.prefix = session, 0, "", rep.Prefix
	}
	session := g.session
	var headSend int64 // when the head handed the token before on
	for n := 0; ; {
		var r wire.NextReply
		if err := s.bridge.call(ctx, wire.BridgeNext, wire.NextArgs{Session: session, After: n, Wait: pollWait}, &r); err != nil {
			return err
		}
		if n == 0 && len(r.Tokens) > 0 && g.prefix > 0 && s.keep != nil { // the prefix mark is taken: others may copy from here
			s.keep.running(&kept{session: session, tokens: fed[:g.prefix], prefix: g.prefix, conn: s.bridge.dialed()})
		}
		for _, tk := range r.Tokens {
			if err := ctx.Err(); err != nil {
				return err
			}
			if g.out.trace != nil {
				st := traceStep{Attempt: g.attempt, Pos: len(fed) + n - 1, TokensIn: 1, Token: tk.ID, Piece: s.tk.Decode([]int32{tk.ID})}
				if n == 0 {
					st.Pos, st.TokensIn, st.Cached = 0, len(fed)-g.at, g.at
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
		case g.at > 0 && n == 0: // the continue or copy did not take: as if nothing had been kept, which costs no replay
			log.Printf("session %x: its continue at %d ended %s (%q); a new session runs the whole prompt", g.session, g.at, r.Why, r.Err)
			if g.from == "prefix" {
				s.keep.noSource(g.source)
			}
			g.free()
			g.attempt--
			g.fresh = true
			return g.run(ctx, t)
		default: // lost, or failed
			return rpc.ServerError(r.Err)
		}
	}
}

// newSession is a new random session number, never 0.
func newSession() uint64 {
	var b [8]byte
	rand.Read(b[:])
	return binary.LittleEndian.Uint64(b[:]) | 1
}

// resume has the request's first session continue one that the bridge keeps for this server: of those kept, the one
// fed shares a prefix with up to its furthest mark or end, from there, but not short of position from. It reports
// whether it did. A continue that the bridge refuses (the session was evicted, a consumer left or has no room) frees
// that session, and the next best is tried.
func (g *gen) resume(ctx context.Context, fed []int32, sampling wire.Sampling, from int) bool {
	s := g.s
	if s.keep == nil || g.attempt > 1 || g.fresh {
		return false
	}
	for ctx.Err() == nil {
		e, at, end := s.keep.take(fed, s.bridge.dialed(), from)
		if e == nil {
			return false
		}
		args := wire.RunArgs{Session: e.session, Model: s.model, Tokens: fed[at:], Sampling: sampling, At: at, Marks: g.marks(at, len(fed))}
		if g.p.prefix > at {
			args.Prefix = g.p.prefix
		}
		var rep wire.RunReply
		if err := s.startSession(ctx, args, &rep); err != nil {
			log.Printf("session %x: no continue at %d (%q)", e.session, at, err.Error())
			continue
		}
		g.session, g.at, g.from, g.prefix = e.session, at, map[bool]string{true: "end", false: "mark"}[end], rep.Prefix
		return true
	}
	return false
}

// fork has the request's first session start as a copy of a session this server has, kept or running, that shares the
// prompt's system prompt: its state at the prefix, so that only the rest runs. It reports whether it did. A copy that
// the bridge refuses is logged. When it is for the source, that is none any more, though its own chat may still continue
// it; for want of room, or when the client went away, it stays one.
func (g *gen) fork(ctx context.Context, fed []int32, sampling wire.Sampling) bool {
	s, prefix := g.s, g.p.prefix
	if s.keep == nil || g.attempt > 1 || g.fresh {
		return false
	}
	src := s.keep.source(fed, prefix, s.bridge.dialed())
	if src == nil {
		return false
	}
	args := wire.RunArgs{Session: newSession(), Model: s.model, Tokens: fed[prefix:], Sampling: sampling, At: prefix, Marks: g.marks(prefix, len(fed)), From: src.session}
	if err := s.startSession(ctx, args, &wire.RunReply{}); err != nil {
		log.Printf("session %x: no copy at %d (%q)", src.session, prefix, err.Error())
		if strings.Contains(err.Error(), wire.ErrNoSource) {
			s.keep.noSource(src.session)
		}
		return false
	}
	g.session, g.at, g.from, g.source, g.prefix = args.Session, prefix, "prefix", src.session, 0
	return true
}

// marks are where a session that runs positions at to n of the request marks its state: at the start of the
// generation prompt, the end of the conversation that the next turn's prompt repeats.
func (g *gen) marks(at, n int) []int {
	if m := g.p.mark; m > at && m <= n {
		return []int{m}
	}
	return nil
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

// usage is the request's token usage: of the prompt, the positions the session that answered did not run, since it
// continued a kept one, are cached.
func (g *gen) usage() map[string]any {
	return map[string]any{"prompt_tokens": len(g.prompt), "completion_tokens": g.used, "total_tokens": len(g.prompt) + g.used,
		"prompt_tokens_details": map[string]int{"cached_tokens": g.at}}
}

// free ends the bridge session in use, if any: its stages stop and drop its state. A ring left alone would run to the
// end of its budget.
func (g *gen) free() {
	if g.session == 0 {
		return
	}
	if g.s.keep != nil {
		g.s.keep.ended(g.session)
	}
	g.s.freeSession(g.session)
	g.session = 0
}

// close keeps only a completed answer. A failure or a disconnected client releases the session instead.
func (g *gen) close(request context.Context) {
	s := g.s
	if g.session == 0 || s.keep == nil || g.finish == "" || request.Err() != nil {
		g.free()
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), keepTimeout)
	defer cancel()
	var rep wire.KeepReply
	if err := s.bridge.call(ctx, wire.BridgeKeep, g.session, &rep); err != nil {
		log.Printf("keep session %x: %q", g.session, err.Error())
		g.free() // a bridge older than kept sessions has no Keep; one that could not keep it freed it already
		return
	}
	tokens := slices.Concat(g.prompt, g.sampled)
	if rep.End > len(tokens) {
		rep.End = 0 // the ring ran on past the tokens the request read
	}
	s.keep.ended(g.session)
	for _, id := range s.keep.put(&kept{session: g.session, tokens: tokens, marks: rep.Marks, end: rep.End, prefix: rep.Prefix, conn: s.bridge.dialed()}) {
		s.freeSession(id)
	}
	g.session = 0
}

// freeSession ends a bridge session: its stages stop and drop its state.
func (s *Server) freeSession(session uint64) {
	ctx, cancel := context.WithTimeout(context.Background(), freeTimeout)
	defer cancel()
	if err := s.bridge.call(ctx, wire.BridgeFree, session, &wire.Empty{}); err != nil {
		log.Printf("free session %x: %q", session, err.Error())
	}
}
