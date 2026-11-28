package bridge

import (
	"context"
	"errors"
	"math"
	"net"
	"net/http/httptest"
	"net/rpc"
	"net/rpc/jsonrpc"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"splitmeshai/internal/auth"
	cons "splitmeshai/internal/consumer"
	"splitmeshai/internal/wire"
)

// What comes in a browser's way: through the WebSocket port, in JSON. The tests have no browser: auth.DialWS signs the
// challenge as a page would, and the messages are those a page would read and write.

// ws serves the bridge's WebSocket port on a loopback port, and returns its address.
func (n *network) ws() string {
	n.t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		n.t.Fatal(err)
	}
	go n.b.ServeWS(n.up, ln)
	return ln.Addr().String()
}

// app dials the WebSocket port as an app, under the key named name, and speaks what it has of the Bridge service.
func (n *network) app(ws, name string) *rpc.Client {
	n.t.Helper()
	conn, err := auth.DialWS(n.ctx, ws, n.key(name, auth.RoleApp), auth.RoleApp)
	if err != nil {
		n.t.Fatal(err)
	}
	c := jsonrpc.NewClient(conn)
	n.t.Cleanup(func() { c.Close() })
	return c
}

// startWSConsumer is startConsumer for a consumer that comes as a browser's does: once, through the WebSocket port,
// with no socket for direct links.
func (n *network) startWSConsumer(ws, name string, l0, l1 int, opts ...consumerOpt) *proc {
	n.t.Helper()
	inf := echoInfo(name, l0, l1)
	eng := &echoEngine{inf: inf}
	s := &setup{cfg: cons.Config{Engine: eng, Info: inf, MaxSessions: 8, MaxPos: 1 << 20, MaxBatch: 8, Wire: wire.NewJSONConn}, eng: eng}
	for _, o := range opts {
		o(s)
	}
	c, err := cons.New(s.cfg)
	if err != nil {
		n.t.Fatal(err)
	}
	p := &proc{c: c, key: n.key(name, auth.RoleConsumer), done: make(chan error, 1)}
	ctx, cancel := context.WithCancel(n.ctx)
	p.stop = cancel
	n.t.Cleanup(cancel)
	conn, err := auth.DialWS(ctx, ws, p.key, auth.RoleConsumer)
	if err != nil {
		n.t.Fatal(err)
	}
	context.AfterFunc(ctx, func() { conn.Close() })
	go func() {
		_, err := c.ServeConn(ctx, conn)
		p.done <- err
	}()
	return p
}

// A consumer that came through the WebSocket port is a stage like any other, the head here, of a session whose number
// no number of JavaScript's holds: the session runs, is kept and is continued from a mark as on gob, with every frame
// through the bridge. An app runs, keeps, continues and frees sessions of its own, and gets the tokens a server gets;
// it may name a session in quotes, and has nothing of the service besides.
func TestWebSocket(t *testing.T) {
	n := newNetwork(t)
	ws := n.ws()
	n.startConsumer("a", 0, 8, keeps(2))
	n.startWSConsumer(ws, "b", 8, 24, keeps(2))
	n.awaitComplete(true)
	srv := n.server("s")

	const big = 1<<63 | 77
	prompt := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
	s := runOut(t, srv, big, 0, prompt, []int{6}, 3)
	for _, tk := range s.got {
		for _, h := range tk.Hops {
			if h.Direct {
				t.Fatalf("a hop over a direct link, which a consumer on a WebSocket has none of: %+v", h)
			}
		}
	}
	if rep, err := s.keep(); err != nil || rep.End != 12 || !slices.Equal(rep.Marks, []int{6}) {
		t.Fatalf("kept through the WebSocket consumer: %+v, %v", rep, err)
	}
	other := []int32{8, 8, 8, 8, 8}
	cont := runOut(t, srv, big, 6, other, nil, 3)
	cont.free()
	fresh := runOut(t, srv, big+2, 0, append(slices.Clone(prompt[:6]), other...), nil, 3)
	fresh.free()
	if !slices.Equal(cont.ids(), fresh.ids()) || len(cont.ids()) != 3 {
		t.Fatalf("continued from the mark: %v, a fresh session: %v", cont.ids(), fresh.ids())
	}

	app := n.app(ws, "page")
	as, err := start(app, prompt, 3)
	if err == nil {
		err = as.read(4)
	}
	if err != nil || !slices.Equal(as.ids(), s.ids()) || as.end.Why != wire.WhyLength || len(as.path) != 2 {
		t.Fatalf("an app's session: %v on %v, ended %+v, %v; the server's gave %v", as.ids(), as.path, as.end, err, s.ids())
	}
	var kept wire.KeepReply
	quoted := strconv.FormatUint(as.id, 10) // as a page names it: a string of digits
	if err := app.Call(wire.BridgeKeep, quoted, &kept); err != nil || kept.End != 12 {
		t.Fatalf("an app keeps its session, named in quotes: %+v, %v", kept, err)
	}
	rest := []int32{7, 7, 2}
	ac := runOut(t, app, as.id, 12, rest, nil, 3)
	fresh = runOut(t, srv, big+4, 0, slices.Concat(prompt, as.ids()[:2], rest), nil, 3)
	fresh.free()
	if !slices.Equal(ac.ids(), fresh.ids()) {
		t.Fatalf("an app's continue from the end: %v, a fresh session: %v", ac.ids(), fresh.ids())
	}
	if err := app.Call(wire.BridgeFree, quoted, &wire.Empty{}); err != nil {
		t.Fatal(err)
	}
	await(t, "the app's session to go", func() bool { return n.b.sessions.get(as.id) == nil })
	for _, m := range []string{wire.BridgeApprove, wire.BridgeRequests, wire.BridgeComposition, wire.BridgeEvents, wire.BridgeSteer, wire.BridgeManifest} {
		if err := app.Call(m, wire.Empty{}, &wire.Empty{}); err == nil || !strings.Contains(err.Error(), "can't find") {
			t.Errorf("%s for an app: %v, want no such method", m, err)
		}
	}
	// The same service over the TLS port, for a program that is no page.
	conn, err := auth.Dial(n.ctx, n.addr, n.key("page", ""), n.known, auth.RoleApp)
	if err != nil {
		t.Fatal(err)
	}
	native := rpc.NewClient(conn)
	defer native.Close()
	if ns := generate(t, native, prompt, 3); !slices.Equal(ns.ids(), s.ids()) {
		t.Fatalf("an app on the TLS port: %v, want %v", ns.ids(), s.ids())
	}
	if err := native.Call(wire.BridgeApprove, wire.ApproveArgs{}, &wire.Empty{}); err == nil || !strings.Contains(err.Error(), "can't find") {
		t.Errorf("Bridge.Approve for an app on the TLS port: %v", err)
	}

	// An infinite temperature would not go into the JSON of the head's Assign: no session starts with one.
	inf := wire.RunArgs{Session: 9, Tokens: []int32{1}, Sampling: wire.Sampling{Temp: float32(math.Inf(1)), MaxNew: 1}}
	if err := srv.Call(wire.BridgeRun, inf, &wire.RunReply{}); err == nil || !strings.Contains(err.Error(), "bad sampling") {
		t.Fatalf("a session of infinite temperature: %v", err)
	}
}

// A key the bridge does not list becomes a connection request through the WebSocket port as through the TLS one:
// approved, it is admitted as the app it asked to be and as nothing more. The port has no way in for a server, a pull
// client or a bridge.
func TestWebSocketAdmission(t *testing.T) {
	n := newNetwork(t)
	ws := n.ws()
	srv := n.server("s")
	page := n.key("page", "")
	if _, err := auth.DialWS(n.ctx, ws, page, auth.RoleApp); !errors.Is(err, auth.ErrPending) {
		t.Fatalf("an unlisted key: %v, want it pending", err)
	}
	var reqs []wire.ConnRequest
	if err := srv.Call(wire.BridgeRequests, wire.Empty{}, &reqs); err != nil || len(reqs) != 1 || reqs[0].Role != "app" || reqs[0].Key != auth.Public(page) || reqs[0].Host == "" {
		t.Fatalf("the request: %+v, %v", reqs, err)
	}
	if err := srv.Call(wire.BridgeApprove, wire.ApproveArgs{ID: reqs[0].ID}, &wire.Empty{}); err != nil {
		t.Fatal(err)
	}
	c, err := auth.DialWS(n.ctx, ws, page, auth.RoleApp)
	if err != nil {
		t.Fatalf("the approved key: %v", err)
	}
	c.Close()
	if e, ok, err := n.b.cfg.Authorized.Lookup(auth.Public(page)); err != nil || !ok || !e.Allows(auth.RoleApp) || e.Allows(auth.RoleServer) || e.Allows(auth.RoleConsumer) {
		t.Fatalf("the approved line: %+v %v %v", e, ok, err)
	}
	if _, err := auth.DialWS(n.ctx, ws, page, auth.RoleConsumer); !errors.Is(err, auth.ErrPending) {
		t.Fatalf("the app's key as a consumer: %v, want it pending", err)
	}
	for _, role := range []auth.Role{auth.RoleServer, auth.RolePull, auth.RoleBridge, "admin"} {
		if _, err := auth.DialWS(n.ctx, ws, n.b.cfg.Key, role); err == nil || !strings.Contains(err.Error(), "404") {
			t.Errorf("the bridge's own key as %s on the WebSocket port: %v, want no such place", role, err)
		}
	}
}

// A consumer on a WebSocket has no socket for direct links, so what it says of one is dropped: it could only aim its
// neighbours' probes at somebody.
func TestWebSocketAnnounce(t *testing.T) {
	n := newNetwork(t)
	conn, err := auth.DialWS(n.ctx, n.ws(), n.key("page", auth.RoleConsumer), auth.RoleConsumer)
	if err != nil {
		t.Fatal(err)
	}
	wc := wire.NewJSONConn(conn)
	defer wc.Close(nil)
	go wc.Serve(func(*wire.Msg) {})
	inf := echoInfo("page", 0, e2eLayers)
	r, err := wc.Call(n.ctx, &wire.Msg{Hello: &wire.Hello{Proto: wire.Proto, Info: &inf}})
	if err != nil || r.Welcome == nil {
		t.Fatalf("the hello: %+v, %v", r, err)
	}
	node := n.b.registry.get(r.Welcome.Node)
	if node == nil {
		t.Fatalf("no node %q", r.Welcome.Node)
	}
	wc.Send(&wire.Msg{Announce: &wire.Announce{Addr: "127.0.0.1:9", Local: "127.0.0.1:9", Kind: wire.NATDirect, Pub: make([]byte, 32)}})
	wc.Send(&wire.Msg{Links: &wire.Links{RTT: map[string]time.Duration{"x": 1}}})
	if _, err := wc.Ping(n.ctx); err != nil { // answered behind the two
		t.Fatal(err)
	}
	if a, l := node.announced(), node.linked(); a != nil || l != nil {
		t.Fatalf("the bridge took a WebSocket consumer's word for a socket: %+v, links %v", a, l)
	}
}

// Behind a proxy on the bridge's own host a browser's address is the one the proxy saw, and nobody else's word is
// taken for one.
func TestSeen(t *testing.T) {
	for _, c := range []struct{ remote, forwarded, want string }{
		{"127.0.0.1:5000", "1.2.3.4, 5.6.7.8", "5.6.7.8"},
		{"[::1]:5000", " 2001:db8::1 ", "2001:db8::1"},
		{"127.0.0.1:5000", "", "127.0.0.1:5000"},
		{"127.0.0.1:5000", "1.2.3.4, a proxy", "127.0.0.1:5000"},
		{"9.9.9.9:5000", "1.2.3.4", "9.9.9.9:5000"},
	} {
		r := httptest.NewRequest("GET", "/ws/app", nil)
		r.RemoteAddr = c.remote
		if c.forwarded != "" {
			r.Header.Set("X-Forwarded-For", c.forwarded)
		}
		if got := seen(r); got != c.want {
			t.Errorf("from %s, forwarded for %q: %s, want %s", c.remote, c.forwarded, got, c.want)
		}
	}
}
