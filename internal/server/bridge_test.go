package server

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/rpc"
	"strings"
	"testing"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

// The bridge restarts: the call that finds the connection shut down redials once and is answered on the new one.
func TestBridgeRedial(t *testing.T) {
	fb := newFake(t)
	b := &bridgeClient{dial: fb.dial}
	var c wire.Composition
	if err := b.call(context.Background(), wire.BridgeComposition, wire.Empty{}, &c); err != nil {
		t.Fatal(err)
	}
	old := b.c
	fb.hangup()
	for old.Call(wire.BridgeComposition, wire.Empty{}, &c) != rpc.ErrShutdown { // until the client saw the hangup
	}
	if err := b.call(context.Background(), wire.BridgeComposition, wire.Empty{}, &c); err != nil || fb.dials != 2 {
		t.Errorf("call after the restart: %v after %d dials", err, fb.dials)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, sent, err := b.do(ctx, wire.BridgeComposition, wire.Empty{}, &c); !errors.Is(err, context.Canceled) || sent {
		t.Errorf("cancelled call: sent %v, %v", sent, err)
	}
}

func TestClassify(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 0)
	defer cancel()
	<-ctx.Done()
	for _, c := range []struct {
		err  error
		code int
		typ  string
	}{
		{rpc.ServerError(wire.ErrIncomplete + ": x"), 503, "pipeline_incomplete"},
		{rpc.ServerError(wire.ErrNoModel + ": x"), 503, "pipeline_incomplete"},
		{rpc.ServerError(wire.ErrSessionLost + ": x"), 503, "session_lost"},
		{rpc.ServerError(wire.ErrBusy + ": x"), 503, "pipeline_busy"},
		{rpc.ServerError("expected pos 5, got 3"), 502, "bridge_error"},
		{fmt.Errorf("dial: %w", auth.ErrRefused), 503, "bridge_unauthorized"},
		{fmt.Errorf("dial: %w", auth.ErrPending), 503, "bridge_unauthorized"},
		{&net.OpError{Op: "dial", Err: errors.New("connection refused")}, 503, "bridge_unavailable"},
		{rpc.ErrShutdown, 503, "bridge_unavailable"},
		{ctx.Err(), 503, "bridge_unavailable"},
		{tooLong("x"), 400, "context_length_exceeded"},
	} {
		if e := classify(c.err); e == nil || e.Status != c.code || e.Type != c.typ {
			t.Errorf("classify(%v) = %+v, want %d %s", c.err, e, c.code, c.typ)
		}
	}
	if e := classify(fmt.Errorf("step: %w", context.Canceled)); e != nil {
		t.Errorf("a gone client got %+v", e)
	}
}

func TestRedact(t *testing.T) {
	for in, want := range map[string]string{
		"read tcp 10.0.0.1:7100->10.0.0.3:51544: EOF":                    "read tcp <addr>-><addr>: EOF",
		"write tcp [fe80::1%en0]:7100->[2001:db8::2]:51544: broken pipe": "write tcp <addr>-><addr>: broken pipe",
		"dial tcp 192.168.1.5: no route to host; lookup on fd00::53":     "dial tcp <addr>: no route to host; lookup on <addr>",
	} {
		if got := redact(in); got != want {
			t.Errorf("redact(%q) = %q, want %q", in, got, want)
		}
	}
	for _, same := range []string{
		wire.ErrIncomplete + `: model "m": no consumer hosts layers [8,16) (have [0,8)x2 [16,24)x1)`,
		"expected pos 5, got 3", "consumer 3f9a2b-1 (layers [0,8)) left: bad reply", "Go 1.27 [12] 2026-10-31",
	} {
		if got := redact(same); got != same {
			t.Errorf("redact(%q) = %q", same, got)
		}
	}
	if e := classify(rpc.ServerError(wire.ErrSessionLost + ": consumer c (layers [0,8)) left: read tcp 10.0.0.1:7100->10.0.0.3:5: EOF")); e.Type != "session_lost" ||
		strings.Contains(e.Message, "10.0.0") {
		t.Errorf("classify: %+v", e)
	}
}
