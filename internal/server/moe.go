package server

import (
	"context"
	"errors"
	"net/http"
	"net/rpc"
	"strings"
	"time"

	"splitmeshai/internal/wire"
)

// moeFresh is how long a report of the routed experts answers every client that asks.
const moeFresh = time.Second

// moeReport is the bridge's report of the model's routed experts, asked for at most once a second however many
// clients poll: every asking queues a call on each consumer's engine, between its passes. The callers that come
// while one is asking wait for it and take what it got.
func (s *Server) moeReport(ctx context.Context) (wire.MoEReply, error) {
	s.moeMu.Lock()
	defer s.moeMu.Unlock()
	if time.Since(s.moeAt) < moeFresh {
		return s.moeRep, nil
	}
	ctx, cancel := context.WithTimeout(ctx, bridgeTimeout)
	defer cancel()
	var rep wire.MoEReply
	if err := s.bridge.call(ctx, wire.BridgeMoE, s.model, &rep); err != nil {
		return rep, err
	}
	if rep.Consumers == nil {
		rep.Consumers = []wire.ConsumerMoE{} // an empty list, not null, for a dense model
	}
	for i := range rep.Consumers {
		rep.Consumers[i].Err = redact(rep.Consumers[i].Err) // a consumer's own words
	}
	s.moeRep, s.moeAt = rep, time.Now()
	return rep, nil
}

// moe serves GET /v1/moe: the model's consumers with routed experts, in layer order, each with its report (what its
// routers picked and loaded, where its experts are, how it is steered) or with why it has none.
func (s *Server) moe(w http.ResponseWriter, r *http.Request) {
	rep, err := s.moeReport(r.Context())
	if err != nil {
		fail(w, err)
		return
	}
	writeJSON(w, http.StatusOK, rep)
}

// steer serves POST /v1/moe/steer (admin): the body {"consumer", "bias", "offsets": [{"layer", "expert", "delta"}]}
// is the whole steering of that consumer's routers from now on, in place of what it had; what the body leaves out is
// none. The answer is the consumer's entry as GET /v1/moe lists it, after the steering. A steering the consumer cannot
// take is a 400.
func (s *Server) steer(w http.ResponseWriter, r *http.Request) {
	if ok, _ := s.admin(r); !ok {
		writeError(w, unauthorized())
		return
	}
	var body struct {
		Consumer string `json:"consumer"`
		wire.Steer
	}
	if e := s.decode(w, r, &body); e != nil {
		writeError(w, e)
		return
	}
	if body.Consumer == "" {
		writeError(w, invalid("consumer: the id of the consumer to steer is required"))
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), bridgeTimeout)
	defer cancel()
	var rep wire.ConsumerMoE
	err := s.bridge.call(ctx, wire.BridgeSteer, wire.SteerArgs{Consumer: body.Consumer, Steer: body.Steer}, &rep)
	var se rpc.ServerError
	switch {
	case errors.As(err, &se) && strings.HasPrefix(string(se), wire.ErrSteer):
		writeError(w, invalid(redact(string(se))))
	case err != nil:
		fail(w, err)
	default:
		s.moeMu.Lock()
		s.moeAt = time.Time{} // the report kept is of before
		s.moeMu.Unlock()
		writeJSON(w, http.StatusOK, rep)
	}
}
