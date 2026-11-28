package bridge

import (
	"context"
	"errors"
	"log"
	"net"
	"net/http"
	"net/netip"
	"strings"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
	"splitmeshai/internal/ws"
)

// maxAppMsg is the largest message an app sends: a prompt of wire.MaxTokens ids is under half of it.
const maxAppMsg = 1 << 20

// ServeWS serves the bridge's WebSocket port on ln until ctx ends: the way in for a page in a browser, which can
// neither show a certificate nor speak gob. A page connects at auth.WSPath and its role, as an app or as a consumer,
// is admitted by its signature of a challenge (auth.AdmitWS) behind the limits a handshake of the TLS port has, and is
// then served as any peer of its role, in JSON. The port is plain HTTP: off one machine it belongs behind a proxy that
// speaks TLS, without which a browser will not use it from an https page, and anyone on the way can take a connection
// over once it is admitted.
func (b *Bridge) ServeWS(ctx context.Context, ln net.Listener) error {
	mux := http.NewServeMux()
	mux.HandleFunc("GET "+auth.WSPath+"{role}", func(w http.ResponseWriter, r *http.Request) { b.admitWS(ctx, w, r) })
	// The handshake limits start once a request's head is read, so that has its own.
	srv := &http.Server{Handler: mux, ReadHeaderTimeout: 10 * time.Second, MaxHeaderBytes: 16 << 10}
	stop := context.AfterFunc(ctx, func() { srv.Close() })
	defer stop()
	if err := srv.Serve(ln); ctx.Err() == nil {
		return err
	}
	return ctx.Err()
}

// admitWS admits one browser, and serves it until its connection ends.
func (b *Bridge) admitWS(ctx context.Context, w http.ResponseWriter, r *http.Request) {
	role := auth.Role(r.PathValue("role"))
	if role != auth.RoleApp && role != auth.RoleConsumer {
		http.NotFound(w, r)
		return
	}
	addr := seen(r)
	ip := hostOf(addr)
	if !b.acquire(ip) {
		http.Error(w, "too many handshakes: try again", http.StatusServiceUnavailable)
		return
	}
	c, err := ws.Accept(w, r, 4096) // what a browser says before it is admitted is short
	if err != nil {
		b.release(ip)
		return
	}
	peer, err := b.admitter.AdmitWS(c, role, addr, r.Header.Get("Origin"))
	b.release(ip)
	if err != nil {
		if !errors.Is(err, auth.ErrPending) {
			log.Printf("%v", err)
		}
		return
	}
	if c.Max = maxAppMsg; role == auth.RoleConsumer {
		c.Max = wire.MaxJSON
	}
	b.serve(ctx, c, peer, true)
}

// seen is the address a browser connects from: the connection's own, or, when that is this host's, as a proxy's here
// is, the one the proxy says it took the connection from, the last of X-Forwarded-For. Without that every browser
// behind the proxy would be one address to the limits of the handshakes and of the pending requests.
func seen(r *http.Request) string {
	if ap, err := netip.ParseAddrPort(r.RemoteAddr); err == nil && ap.Addr().Unmap().IsLoopback() {
		if xff := r.Header.Values("X-Forwarded-For"); len(xff) > 0 {
			last := xff[len(xff)-1]
			if a, err := netip.ParseAddr(strings.TrimSpace(last[strings.LastIndex(last, ",")+1:])); err == nil {
				return a.Unmap().String()
			}
		}
	}
	return r.RemoteAddr
}
