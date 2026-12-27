// bridge is the meeting point of a network: it admits consumers, servers, pull clients and peer bridges on one TLS
// port, pins sessions to consumer groups, helps their consumers link up directly (it answers STUN on the UDP port of
// the same number), relays the frames of those that have no direct link, and relays chunk downloads. With -ws it also
// takes pages in a browser, over WebSocket.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net"
	"os/signal"
	"syscall"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/bridge"
	"splitmeshai/internal/mesh"
	"splitmeshai/internal/version"
	"splitmeshai/internal/wire"
)

func main() {
	version.ExitIfRequested()
	listen := flag.String("listen", ":7100", "listen address for consumers, servers, pull clients and peer bridges (TCP), and for the "+
		"consumers' STUN requests (UDP)")
	wsListen := flag.String("ws", "", "listen address for pages in a browser, which reach the bridge over WebSocket as an app (sessions on tokens "+
		"of their own tokenizer) or as a consumer; none by default. Plain HTTP: off this machine, put a proxy that speaks TLS in front")
	keyFile := flag.String("key", auth.KeyFile, "this host's key file, created if missing: the bridge presents it to peers and admits it without listing")
	authorized := flag.String("authorized-keys", auth.AuthorizedFile, "keys admitted, one per line (read on every connection, appended on approval)")
	pass := flag.Int("pass", 1024, "prompt tokens per pass through the pipeline, 4096 at most, and no more than fit a frame of every "+
		"stage that hands hidden states on (-hidden): a model on one consumer hands on none")
	hidden := flag.String("hidden", "fp4", "how the stages of a session send each other hidden states: fp4 (4-bit floats, about a seventh of "+
		"the bytes: the output changes a little), deflate (float32, compressed: about a sixth smaller and the same values) or raw (float32 as they are)")
	ahead := flag.Int("ahead", 0, "passes of one prompt under way at once on a path of several consumers: the first runs the next pass "+
		"as soon as it has handed one on, so the consumers work at the same time and a prompt's passes cross the relay one behind the "+
		"other (default 0: as many as the path has consumers, 8 at most; 1: one at a time, each after the one before has been round)")
	maxHandshakes := flag.Int("max-handshakes", 32, "concurrent admissions (and 4 per address)")
	maxRequests := flag.Int("max-requests", 64, "pending connection requests kept")
	stall := flag.Duration("stall", 2*time.Minute, "a session without a token or a pass of its prompt for this long counts as lost")
	sessionIdle := flag.Duration("session-idle", 10*time.Minute, "a session its server stopped asking for is ended after this")
	printKey := flag.Bool("print-key", false, "print this bridge's key as a line for another bridge's authorized keys file (put roles=bridge "+
		"before it to let this bridge peer with that one), and exit")
	var peers []string
	flag.Func("peer", "host:port of a bridge to peer with (may be given more than once): the two then share their consumers, so that "+
		"a session of either runs through both. That bridge must admit this one's key as a bridge, and each trusts the consumers "+
		"the other admits with its users' prompts", func(s string) error {
		if _, _, err := net.SplitHostPort(s); err != nil {
			return err
		}
		peers = append(peers, s)
		return nil
	})
	flag.Parse()
	enc, ok := map[string]uint8{"raw": wire.EncRaw, "deflate": wire.EncDeflate, "fp4": wire.EncFP4}[*hidden]
	if !ok {
		log.Fatalf("-hidden %s: it takes raw, deflate or fp4", *hidden)
	}
	if *ahead < 0 || *ahead > wire.MaxAhead {
		log.Fatalf("-ahead %d: it takes 0 to %d", *ahead, wire.MaxAhead)
	}
	key, err := auth.LoadKey(*keyFile)
	if err != nil {
		log.Fatal(err)
	}
	if *printKey {
		fmt.Println(auth.Line(key))
		return
	}
	log.Printf("bridge key %s (from %s, pinned by peers on first contact); admitting it and the keys listed in %s", auth.Public(key), *keyFile, *authorized)
	b, err := bridge.New(bridge.Config{Key: key, Authorized: auth.NewAuthorized(*authorized), Known: auth.KnownBridges(*keyFile), Pass: *pass, Enc: enc, Ahead: *ahead,
		MaxHandshakes: *maxHandshakes, MaxRequests: *maxRequests, Stall: *stall, SessionIdle: *sessionIdle})
	if err != nil {
		log.Fatal(err)
	}
	ln, err := net.Listen("tcp", *listen)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("bridge listening on %s; its sessions' hidden states go between stages as %s", *listen, *hidden)
	// Consumers ask this port which address their UDP socket sends from, which is what their direct links are made
	// to. Without it they still work: every frame then takes the relay.
	if ua, err := net.ResolveUDPAddr("udp4", net.JoinHostPort(hostOf(*listen), portOf(ln))); err != nil {
		log.Printf("no STUN: %v", err)
	} else if udp, err := net.ListenUDP("udp4", ua); err != nil {
		log.Printf("no STUN, so no direct links between consumers: %v", err)
	} else {
		go func() { log.Printf("STUN stopped: %v", mesh.ServeSTUN(udp)) }()
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	for _, addr := range peers {
		go b.Peer(ctx, addr)
	}
	if *wsListen != "" {
		wln, err := net.Listen("tcp", *wsListen)
		if err != nil {
			log.Fatal(err)
		}
		log.Printf("browsers reach the bridge at ws://%s%s{app,consumer}", wln.Addr(), auth.WSPath)
		go func() {
			if err := b.ServeWS(ctx, wln); err != nil && ctx.Err() == nil {
				log.Fatal(err)
			}
		}()
	}
	if err := b.Serve(ctx, ln); err != nil && ctx.Err() == nil {
		log.Fatal(err)
	}
}

// hostOf is the host part of a listen address ("" for every address), and portOf the port a listener got.
func hostOf(listen string) string {
	host, _, _ := net.SplitHostPort(listen)
	return host
}

func portOf(ln net.Listener) string {
	_, port, _ := net.SplitHostPort(ln.Addr().String())
	return port
}
