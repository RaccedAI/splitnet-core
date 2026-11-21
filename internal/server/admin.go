package server

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"net/http"
	"net/rpc"
	"os"
	"path/filepath"
	"strings"

	"splitmeshai/internal/wire"
)

// noRequest is how the bridge's Approve and Deny begin the error for an id it has no request for.
// ponytail: matched as text; a proto prefix would make it part of the wire contract.
const noRequest = "no pending request"

// LoadAdminToken reads the admin token from path, creating the file (mode 0600) with a fresh token of 32 random
// bytes in hex on first use. Only the path is ever logged.
func LoadAdminToken(path string) (string, error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		if err = createToken(path); err == nil {
			b, err = os.ReadFile(path)
		}
	}
	if err != nil {
		return "", fmt.Errorf("admin token: %w", err)
	}
	t := strings.TrimSpace(string(b))
	if t == "" {
		return "", fmt.Errorf("admin token: %s is empty", path)
	}
	log.Printf("admin token in %s (send it as Authorization: Bearer <token> to approve connection requests)", path)
	return t, nil
}

// createToken writes a fresh token to path, unless another process got there first. The token goes to a temporary
// file that is then linked into place, so no reader ever sees a partial file.
func createToken(path string) error {
	var raw [32]byte
	rand.Read(raw[:]) // never fails (crypto/rand since Go 1.24)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".admin_token-*") // mode 0600
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	_, err = tmp.WriteString(hex.EncodeToString(raw[:]) + "\n")
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return err
	}
	if err := os.Link(tmp.Name(), path); err != nil && !errors.Is(err, fs.ErrExist) {
		return err
	}
	return nil
}

// admin reports whether r carries the admin token as a Bearer header (the scheme in any case); bad is set when it
// carries something else.
func (s *Server) admin(r *http.Request) (ok, bad bool) {
	h := r.Header.Get("Authorization")
	if h == "" {
		return false, false
	}
	scheme, t, _ := strings.Cut(h, " ")
	ok = strings.EqualFold(scheme, "Bearer") && s.adminToken != "" &&
		subtle.ConstantTimeCompare([]byte(strings.TrimSpace(t)), []byte(s.adminToken)) == 1
	return ok, !ok
}

// requests serves GET /v1/network/requests (admin): the pending connection requests, each with expires_in_ms.
func (s *Server) requests(w http.ResponseWriter, r *http.Request) {
	if ok, _ := s.admin(r); !ok {
		writeError(w, unauthorized())
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), bridgeTimeout)
	defer cancel()
	var reqs []wire.ConnRequest
	if err := s.bridge.call(ctx, wire.BridgeRequests, wire.Empty{}, &reqs); err != nil {
		fail(w, err)
		return
	}
	out := make([]map[string]any, len(reqs))
	for i, q := range reqs {
		out[i] = map[string]any{"id": q.ID, "key": q.Key, "host": q.Host, "addr": q.Addr, "role": q.Role,
			"first": q.First, "last": q.Last, "expires_in_ms": q.ExpiresIn.Milliseconds()}
	}
	writeJSON(w, http.StatusOK, map[string]any{"requests": out})
}

// approve serves POST /v1/network/requests/{id}/approve (admin). The optional body {"comment": ...} is reduced to
// [A-Za-z0-9._@-], at most 64 characters; the bridge writes it after the key (the request's host when empty).
func (s *Server) approve(w http.ResponseWriter, r *http.Request) {
	if ok, _ := s.admin(r); !ok {
		writeError(w, unauthorized())
		return
	}
	var body struct {
		Comment string `json:"comment"`
	}
	if r.ContentLength != 0 {
		if e := s.decode(w, r, &body); e != nil {
			writeError(w, e)
			return
		}
	}
	s.decide(w, r, wire.BridgeApprove, wire.ApproveArgs{ID: r.PathValue("id"), Comment: sanitizeComment(body.Comment)}, "approved")
}

// deny serves POST /v1/network/requests/{id}/deny (admin).
func (s *Server) deny(w http.ResponseWriter, r *http.Request) {
	if ok, _ := s.admin(r); !ok {
		writeError(w, unauthorized())
		return
	}
	s.decide(w, r, wire.BridgeDeny, wire.DenyArgs{ID: r.PathValue("id")}, "denied")
}

// decide sends an approval or a denial to the bridge; an id it has no request for is a 404.
func (s *Server) decide(w http.ResponseWriter, r *http.Request, method string, args any, status string) {
	ctx, cancel := context.WithTimeout(r.Context(), bridgeTimeout)
	defer cancel()
	err := s.bridge.call(ctx, method, args, &wire.Empty{})
	var se rpc.ServerError
	switch {
	case errors.As(err, &se) && strings.HasPrefix(string(se), noRequest):
		writeError(w, &apiError{http.StatusNotFound, "not_found", string(se)})
	case err != nil:
		fail(w, err)
	default:
		writeJSON(w, http.StatusOK, map[string]string{"id": r.PathValue("id"), "status": status})
	}
}

// sanitizeComment keeps the [A-Za-z0-9._@-] characters of c, at most 64 of them.
func sanitizeComment(c string) string {
	c = strings.Map(func(r rune) rune {
		if 'a' <= r && r <= 'z' || 'A' <= r && r <= 'Z' || '0' <= r && r <= '9' || strings.ContainsRune("._@-", r) {
			return r
		}
		return -1
	}, c)
	return c[:min(len(c), 64)]
}
