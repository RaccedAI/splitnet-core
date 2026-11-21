package bridge

import (
	"context"
	crand "crypto/rand"
	"encoding/hex"
	"fmt"
	"log"
	"math/rand/v2"
	"sync"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

const (
	downloadIdle    = 60 * time.Second
	progressEvery   = 500 * time.Millisecond
	manifestTimeout = 15 * time.Minute // the consumer may still be hashing a large file
)

// download is one chunk download a pull client is making through the bridge.
type download struct {
	rd        sync.Mutex // one relay at a time: the client reads sequentially anyway, and this bounds the bytes in flight
	info      wire.DownloadInfo
	connID    uint64
	c         *node
	files     map[string]wire.FileInfo
	lastEvent time.Time
}

// downloads relays chunk files from consumers to pull clients and keeps the UI informed.
type downloads struct {
	mu  sync.Mutex
	m   map[string]*download
	max int
	reg *registry
	ev  *events
	now func() time.Time
	cfg *Config
}

func newDownloads(max int, reg *registry, ev *events, now func() time.Time, cfg *Config) *downloads {
	return &downloads{m: map[string]*download{}, max: max, reg: reg, ev: ev, now: now, cfg: cfg}
}

// manifest opens a download of chunk args.Chunk of args.Model for the pull client peer on connection connID.
func (d *downloads) manifest(ctx context.Context, connID uint64, peer auth.Peer, args wire.ManifestArgs) (wire.ManifestReply, error) {
	model, rg, cs, err := d.reg.chunkRange(args.Model, args.Chunk)
	if err != nil {
		return wire.ManifestReply{}, err
	}
	var best []*node
	elsewhere := ""
	for _, c := range cs {
		if c.info.ServesFiles && !c.local() {
			elsewhere = c.peer.host // ponytail: no downloads across bridges yet; pull from the bridge the chunk's consumers are on
		}
		if !c.info.ServesFiles || c.dead.Load() || !c.local() {
			continue
		}
		if len(best) > 0 && c.sessions.Load() < best[0].sessions.Load() {
			best = best[:0]
		}
		if len(best) == 0 || c.sessions.Load() == best[0].sessions.Load() {
			best = append(best, c)
		}
	}
	switch {
	case len(best) == 0 && elsewhere != "":
		return wire.ManifestReply{}, fmt.Errorf("layers %s of model %q are served by consumers of the bridge %s: pull them from that bridge", rg, model, elsewhere)
	case len(best) == 0:
		return wire.ManifestReply{}, fmt.Errorf("no consumer of layers %s of model %q serves files", rg, model)
	}
	d.mu.Lock()
	n := len(d.m)
	d.mu.Unlock()
	if n >= d.max {
		return wire.ManifestReply{}, fmt.Errorf("too many downloads in progress (%d)", d.max)
	}
	c := best[rand.IntN(len(best))]
	mctx, cancel := context.WithTimeout(ctx, manifestTimeout)
	defer cancel()
	rep, err := c.conn.Call(mctx, &wire.Msg{Manifest: &wire.ManifestCall{}})
	if err == nil && rep.Files == nil {
		err = wire.RemoteError("no manifest in the answer")
	}
	if err != nil {
		return wire.ManifestReply{}, fmt.Errorf("consumer %s: %w", c.id, err)
	}
	m := rep.Files
	idb := make([]byte, 6)
	crand.Read(idb)
	id := hex.EncodeToString(idb)
	now := d.now()
	dl := &download{connID: connID, c: c, files: map[string]wire.FileInfo{}, lastEvent: now,
		info: wire.DownloadInfo{ID: id, Model: model, Layers: rg, Consumer: c.id, Client: peer.Host, Started: now, Updated: now}}
	for _, f := range m.Files {
		dl.files[f.Name] = f
		dl.info.Total += f.Size
	}
	d.mu.Lock()
	if len(d.m) >= d.max { // checked again: the manifest call above took a while
		d.mu.Unlock()
		return wire.ManifestReply{}, fmt.Errorf("too many downloads in progress (%d)", d.max)
	}
	d.m[id] = dl
	d.mu.Unlock()
	d.ev.add(wire.Event{Kind: wire.EvDownloadStarted, Download: id, Model: model, Layers: rg, Consumer: c.id, Host: peer.Host, Total: dl.info.Total})
	return wire.ManifestReply{Download: id, Model: model, Consumer: c.id, Layers: rg, Files: m.Files}, nil
}

// read relays a piece of a download's file from its consumer, in pieces the consumer accepts.
func (d *downloads) read(ctx context.Context, connID uint64, args wire.DownloadRead) (wire.ReadReply, error) {
	d.mu.Lock()
	dl := d.m[args.Download]
	d.mu.Unlock()
	if dl == nil || dl.connID != connID {
		return wire.ReadReply{}, fmt.Errorf("no download %q on this connection", args.Download)
	}
	dl.rd.Lock()
	defer dl.rd.Unlock()
	f, ok := dl.files[args.File]
	if !ok {
		return wire.ReadReply{}, fmt.Errorf("download %s has no file %q", args.Download, args.File)
	}
	if args.Len <= 0 || args.Len > wire.MaxReadLen || args.Off < 0 || args.Off >= f.Size {
		return wire.ReadReply{}, fmt.Errorf("bad read of %q: off %d len %d (size %d, max %d)", args.File, args.Off, args.Len, f.Size, wire.MaxReadLen)
	}
	n := int(min(int64(args.Len), f.Size-args.Off))
	out := make([]byte, 0, n)
	for len(out) < n {
		piece := min(n-len(out), wire.ConsumerReadLen)
		hctx, cancel := context.WithTimeout(ctx, d.cfg.ReadTimeout)
		rep, err := dl.c.conn.Call(hctx, &wire.Msg{Read: &wire.ReadArgs{Name: args.File, Off: args.Off + int64(len(out)), Len: piece}})
		cancel()
		if err == nil && rep.Data == nil {
			err = wire.RemoteError("no data in the answer")
		}
		if err != nil {
			log.Printf("download %s: consumer %s: %v", dl.info.ID, dl.c.id, err)
			d.fail(dl, "consumer "+dl.c.id+" failed the read")
			return wire.ReadReply{}, fmt.Errorf("consumer %s: %w", dl.c.id, err)
		}
		rr := rep.Data
		if len(rr.Data) == 0 || len(rr.Data) > piece {
			d.fail(dl, "consumer returned a bad piece")
			return wire.ReadReply{}, fmt.Errorf("consumer %s returned %d bytes for a %d-byte read", dl.c.id, len(rr.Data), piece)
		}
		out = append(out, rr.Data...)
	}
	now := d.now()
	d.mu.Lock()
	dl.info.Bytes += int64(len(out))
	dl.info.File, dl.info.Updated = args.File, now
	progress := now.Sub(dl.lastEvent) >= progressEvery
	if progress {
		dl.lastEvent = now
	}
	info := dl.info
	d.mu.Unlock()
	if progress {
		d.ev.add(wire.Event{Kind: wire.EvDownloadProgress, Download: info.ID, Model: info.Model, Layers: info.Layers, Consumer: info.Consumer, Host: info.Client, File: info.File, Bytes: info.Bytes, Total: info.Total})
	}
	return wire.ReadReply{Data: out}, nil
}

// done ends a download the client finished or gave up on.
func (d *downloads) done(connID uint64, args wire.DoneArgs) error {
	d.mu.Lock()
	dl := d.m[args.Download]
	if dl == nil || dl.connID != connID {
		d.mu.Unlock()
		return fmt.Errorf("no download %q on this connection", args.Download)
	}
	delete(d.m, args.Download)
	kind, msg := wire.EvDownloadDone, ""
	if args.Err != "" {
		kind, msg = wire.EvDownloadFailed, args.Err
	}
	ev := d.event(kind, dl, msg)
	d.mu.Unlock()
	d.ev.add(ev)
	return nil
}

// event describes dl; the caller holds d.mu, since read updates dl.info under it.
func (d *downloads) event(kind string, dl *download, msg string) wire.Event {
	info := dl.info
	return wire.Event{Kind: kind, Download: info.ID, Model: info.Model, Layers: info.Layers, Consumer: info.Consumer, Host: info.Client, File: info.File, Bytes: info.Bytes, Total: info.Total, Msg: msg}
}

func (d *downloads) fail(dl *download, msg string) {
	d.mu.Lock()
	_, live := d.m[dl.info.ID]
	delete(d.m, dl.info.ID)
	var ev wire.Event
	if live {
		ev = d.event(wire.EvDownloadFailed, dl, msg)
	}
	d.mu.Unlock()
	if live {
		d.ev.add(ev)
	}
}

// expire fails downloads idle for too long and those of the consumer c (when c is not nil) or the connection connID.
func (d *downloads) expire(connID uint64, c *node) {
	now := d.now()
	d.mu.Lock()
	var gone []*download
	for _, dl := range d.m {
		if (connID != 0 && dl.connID == connID) || (c != nil && dl.c == c) || (connID == 0 && c == nil && now.Sub(dl.info.Updated) > downloadIdle) {
			gone = append(gone, dl)
		}
	}
	d.mu.Unlock()
	for _, dl := range gone {
		switch {
		case c != nil:
			d.fail(dl, "consumer "+c.id+" left")
		case connID != 0:
			d.fail(dl, "the client went away")
		default:
			d.fail(dl, "idle for too long")
		}
	}
}

// list snapshots the downloads in flight.
func (d *downloads) list() []wire.DownloadInfo {
	d.mu.Lock()
	defer d.mu.Unlock()
	out := make([]wire.DownloadInfo, 0, len(d.m))
	for _, dl := range d.m {
		out = append(out, dl.info)
	}
	return out
}
