package server

import (
	"context"
	"fmt"
	"net/http"
	"time"

	"splitmeshai/internal/wire"
)

// bridgeTimeout bounds the bridge calls of the status endpoints.
const bridgeTimeout = 10 * time.Second

// composition fetches the bridge's composition.
func (s *Server) composition(ctx context.Context) (wire.Composition, error) {
	ctx, cancel := context.WithTimeout(ctx, bridgeTimeout)
	defer cancel()
	var c wire.Composition
	err := s.bridge.call(ctx, wire.BridgeComposition, wire.Empty{}, &c)
	return c, err
}

// health serves GET /health: 200 with status ok when the bridge's consumers tile the model, else 503 with
// pipeline_incomplete (and the missing layer ranges), bridge_unavailable or bridge_unauthorized, and the error.
func (s *Server) health(w http.ResponseWriter, r *http.Request) {
	status, complete, missing := "ok", false, []wire.Range(nil)
	var e *apiError
	c, err := s.composition(r.Context())
	if err != nil {
		if e = classify(err); e == nil {
			return
		}
		status = e.Type
		if status != "bridge_unauthorized" {
			status = "bridge_unavailable"
		}
	} else {
		e = &apiError{http.StatusServiceUnavailable, "pipeline_incomplete", fmt.Sprintf("%s: no consumer hosts model %q", wire.ErrIncomplete, s.model)}
		missing = []wire.Range{{Layer0: 0, Layer1: s.nlayers}}
		for _, m := range c.Models {
			if m.ID == s.model {
				complete, missing, e.Message = m.Complete, m.Missing, m.Problem
			}
		}
		if complete {
			e = nil
		} else {
			status = e.Type
		}
	}
	doc := map[string]any{
		"status": status, "model": s.model, "host": s.host, "bridge": s.cfg.BridgeAddr,
		"split": map[string]any{"complete": complete, "missing": missing},
		"limits": map[string]any{"max_body": s.cfg.MaxBody, "max_prompt_tokens": s.cfg.MaxPromptTokens,
			"max_tokens": s.cfg.MaxTokensLimit, "default_max_tokens": s.cfg.DefaultMaxTokens,
			"max_concurrent": s.cfg.MaxConcurrent},
	}
	code := http.StatusOK
	if e != nil {
		doc["error"], code = e, http.StatusServiceUnavailable
	}
	writeJSON(w, code, doc)
}

// models serves GET /v1/models: the one model this server serves.
func (s *Server) models(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": []any{
		map[string]any{"id": s.model, "object": "model", "created": 0, "owned_by": "splitmeshai"}}})
}

// network serves GET /v1/network: the bridge's composition plus "self" (this server). Peer addresses are only shown
// with the admin token; a wrong token is a 401, so a client can tell it is stale.
func (s *Server) network(w http.ResponseWriter, r *http.Request) {
	admin, bad := s.admin(r)
	if bad {
		writeError(w, unauthorized())
		return
	}
	c, err := s.composition(r.Context())
	if err != nil {
		fail(w, err)
		return
	}
	c.Bridge.Addr = s.cfg.BridgeAddr // public anyway: /health has it
	if !admin {
		for i := range c.Models {
			for j := range c.Models[i].Chunks {
				for k := range c.Models[i].Chunks[j].Consumers {
					c.Models[i].Chunks[j].Consumers[k].Addr = ""
				}
			}
		}
		for i := range c.Servers {
			c.Servers[i].Addr = ""
		}
		for i := range c.Peers {
			c.Peers[i].Addr = ""
		}
		for i := range c.Pulls {
			c.Pulls[i].Addr = ""
		}
	}
	writeJSON(w, http.StatusOK, struct {
		wire.Composition
		Self map[string]string `json:"self"`
	}{c, map[string]string{"model": s.model, "host": s.host, "bridge": s.cfg.BridgeAddr}})
}
