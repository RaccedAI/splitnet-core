package server

import (
	"context"
	"crypto/ed25519"
	"errors"
	"log"
	"net/rpc"
	"sync"

	"splitmeshai/internal/auth"
)

// bridgeClient is the server's connection to the bridge. It dials on first use and dials again once a call finds the
// connection shut down (the bridge restarted). Every call waits on its context, not just on the bridge.
type bridgeClient struct {
	dial  func(ctx context.Context) (*rpc.Client, error)
	mu    sync.Mutex
	c     *rpc.Client
	dials uint64 // connections made so far
}

// dialer is the client of the bridge at addr, which the server dials as key in the server role, pinning the bridge's
// key in known. It writes nothing on the connection but RPCs.
func dialer(addr string, key ed25519.PrivateKey, known string) *bridgeClient {
	return &bridgeClient{dial: func(ctx context.Context) (*rpc.Client, error) {
		conn, err := auth.Dial(ctx, addr, key, known, auth.RoleServer)
		if err != nil {
			return nil, err
		}
		return rpc.NewClient(conn), nil
	}}
}

// client returns the connection, dialing when there is none or when it is still failed, the one a call found shut
// down (a call that sees another caller replaced it reuses the new one).
// ponytail: dials under the lock, so calls queue behind a dial to an unreachable bridge (≤ 5 s each); dial in the
// background if that ever matters.
func (b *bridgeClient) client(ctx context.Context, failed *rpc.Client) (*rpc.Client, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.c != nil && b.c != failed {
		return b.c, nil
	}
	if b.c != nil {
		b.c.Close()
		b.c = nil
		log.Printf("lost the bridge connection; redialing")
	}
	c, err := b.dial(ctx)
	if err != nil {
		return nil, err
	}
	b.c = c
	b.dials++
	return c, nil
}

// dialed is the number of connections made so far: a call during which it did not change went over connection
// number dialed(), and a new value means a new connection, maybe to a new bridge process.
func (b *bridgeClient) dialed() uint64 {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.dials
}

// call runs method on the bridge and waits for its reply or ctx.
func (b *bridgeClient) call(ctx context.Context, method string, args, reply any) error {
	_, _, err := b.do(ctx, method, args, reply)
	return err
}

// do is call for callers that must know more: sent reports whether the request went out on a connection, and when
// ctx ends before the reply, inflight is the call's Done channel, so the caller can wait for the bridge to finish it.
// Only rpc.ErrShutdown leads to a redial and a resend: such a call was never sent. A call that was in flight when the
// connection broke fails; the next one redials.
func (b *bridgeClient) do(ctx context.Context, method string, args, reply any) (inflight <-chan *rpc.Call, sent bool, err error) {
	var failed *rpc.Client
	for {
		if err := ctx.Err(); err != nil {
			return nil, sent, err
		}
		c, err := b.client(ctx, failed)
		if err != nil {
			return nil, sent, err
		}
		call := c.Go(method, args, reply, make(chan *rpc.Call, 1))
		select {
		case <-call.Done:
			shutdown := errors.Is(call.Error, rpc.ErrShutdown)
			if shutdown && failed == nil {
				failed = c
				continue
			}
			return nil, !shutdown, call.Error
		case <-ctx.Done():
			return call.Done, true, ctx.Err()
		}
	}
}

// close closes the connection, if any.
func (b *bridgeClient) close() {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.c != nil {
		b.c.Close()
		b.c = nil
	}
}
