package hub

import (
	"cmp"
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/rpc"
	"slices"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/wire"
)

const (
	retryEvery  = 2 * time.Second // how often a pull client redials a bridge that does not admit it yet or is not reachable
	doneTimeout = 5 * time.Second // Bridge.Done must go out even when the pull was cancelled, so it gets its own limit
)

// ListComposition connects to the bridge at bridgeAddr as a pull client and returns what it hosts: its models, their
// chunk groups and consumers. key is this host's key and known the known_bridges file that pins the bridge's key
// (auth.KnownBridges of the key file). The bridge may take up to wait to admit the key: see PullChunk.
func ListComposition(ctx context.Context, bridgeAddr string, key ed25519.PrivateKey, known string, wait time.Duration) (wire.Composition, error) {
	c, err := dial(ctx, bridgeAddr, key, known, wait)
	if err != nil {
		return wire.Composition{}, err
	}
	defer c.Close()
	var comp wire.Composition
	if err := call(ctx, c, wire.BridgeComposition, wire.Empty{}, &comp); err != nil {
		return wire.Composition{}, fmt.Errorf("composition of %s: %w", bridgeAddr, err)
	}
	return comp, nil
}

// PullChunk downloads chunk number chunk (counted from 1, in layer order) of the model modelID from a consumer that
// serves it, through the bridge at bridgeAddr, into out, and writes its progress to progress (nil: none). It makes
// one connection to the bridge, as a pull client. A bridge that has not admitted key yet (it records a connection
// request that its operator can approve) or cannot be reached is redialed every 2 s for up to wait; a bridge that
// refuses the key, or presents another key than the pinned one, ends the pull at once. Wait bounds that admission
// only: ctx bounds the download. Each file is checked against the sha256 in the bridge's manifest, a cut-off download
// resumes from its <name>.part and files already in place are skipped. The bridge is told how the download ended.
// The manifest comes from the consumer that serves the bytes, so the hash guards the transfer and the resume, not
// against a consumer that serves something else.
func PullChunk(ctx context.Context, bridgeAddr string, key ed25519.PrivateKey, known string, wait time.Duration, modelID string, chunk int, out string, progress io.Writer) error {
	if progress == nil {
		progress = io.Discard
	}
	c, err := dial(ctx, bridgeAddr, key, known, wait)
	if err != nil {
		return err
	}
	defer c.Close()
	fmt.Fprintf(progress, "connected to %s; asking for %s chunk %d (a consumer that is still hashing its files takes a while)\n", bridgeAddr, modelID, chunk)
	var m wire.ManifestReply
	if err := call(ctx, c, wire.BridgeManifest, wire.ManifestArgs{Model: modelID, Chunk: chunk}, &m); err != nil {
		return fmt.Errorf("manifest of %s chunk %d: %w", modelID, chunk, err)
	}
	err = download(ctx, c, m, chunk, out, progress)
	done := wire.DoneArgs{Download: m.Download}
	if err != nil {
		done.Err = err.Error()
	}
	// Best effort, and with a deadline of its own so a cancelled pull still reports: the bridge ends a download by
	// itself once the connection closes.
	dctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), doneTimeout)
	defer cancel()
	_ = call(dctx, c, wire.BridgeDone, done, &wire.Empty{})
	return err
}

// download fetches the files of manifest m, an open download on the bridge behind c.
func download(ctx context.Context, c *rpc.Client, m wire.ManifestReply, chunk int, out string, progress io.Writer) error {
	if len(m.Files) == 0 {
		return errors.New("the bridge listed no files")
	}
	files := make([]file, len(m.Files))
	for i, f := range m.Files {
		if sum, err := hex.DecodeString(f.SHA256); err != nil || len(sum) != sha256.Size || f.Size < 0 {
			return fmt.Errorf("%q: the bridge listed size %d and sha256 %q", f.Name, f.Size, f.SHA256)
		}
		files[i] = file{name: f.Name, size: f.Size, newHash: sha256.New, sum: f.SHA256}
	}
	// The bridge ends a download that has not been read from for a minute, and hashing a file that is in place, or one
	// that has just arrived, is no reading. The biggest file takes by far the longest to hash, so it goes last: no
	// read has to wait for it.
	// ponytail: several files that each take a minute to hash still starve the reads between them; hash while writing,
	// or read a byte now and then, if a chunk ever has more than one big file.
	slices.SortStableFunc(files, func(a, b file) int { return cmp.Compare(a.size, b.size) })
	label := fmt.Sprintf("%s chunk %d", Plain(m.Model), chunk)
	fmt.Fprintf(progress, "%s, layers %s, from consumer %s\n", label, m.Layers, Plain(m.Consumer))
	return fetchAll(ctx, &bridgeSource{c: c, download: m.Download}, label, files, out, progress)
}

// dial connects to the bridge as a pull client and speaks net/rpc on it. A bridge that has not admitted the key yet
// or cannot be reached is redialed every retryEvery for up to wait; that bounds the admission only, the connection
// outlives it. An answer that dialing again will not change is returned at once.
func dial(ctx context.Context, addr string, key ed25519.PrivateKey, known string, wait time.Duration) (*rpc.Client, error) {
	wctx, cancel := context.WithTimeout(ctx, wait) // once connected, the connection no longer depends on it
	defer cancel()
	var last error
	var logged time.Time
	for {
		conn, err := auth.Dial(wctx, addr, key, known, auth.RolePull)
		if err == nil {
			return rpc.NewClient(conn), nil
		}
		if !transient(err) {
			return nil, fmt.Errorf("bridge %s: %w", addr, err)
		}
		if last == nil || err.Error() != last.Error() || time.Since(logged) >= time.Minute { // like auth.Redial: a long wait stays visible
			log.Printf("waiting for bridge %s: %v", addr, err)
			logged = time.Now()
		}
		last = err
		select {
		case <-wctx.Done():
			err := wctx.Err()
			if ctx.Err() == nil { // not cancelled, so the wait itself ran out
				err = fmt.Errorf("not admitted within %s: %w", wait, err)
			}
			return nil, fmt.Errorf("bridge %s: %w (last: %w)", addr, err, last)
		case <-time.After(retryEvery):
		}
	}
}

// transient reports whether dialing again may succeed where err failed: the bridge has not decided on the key yet, or
// cannot be reached right now (connection refused or reset, a timeout, or EOF, which is how a bridge with all its
// handshake slots taken answers). Anything else is an answer: the bridge refuses the key, or presents another key than
// the one pinned for its address.
func transient(err error) bool {
	var netErr net.Error
	return errors.Is(err, auth.ErrPending) || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) || errors.As(err, &netErr)
}

// call runs one RPC and returns when it completes or ctx ends; with ctx already ended it sends nothing. Once ctx has
// ended during the call it may still write its reply, so every call gets a reply of its own, which is not looked at
// after an error.
// ponytail: no per-call limit besides ctx; a bridge that stalls is ended by Ctrl-C or by closing the connection.
func call(ctx context.Context, c *rpc.Client, method string, args, reply any) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	done := c.Go(method, args, reply, make(chan *rpc.Call, 1)).Done
	select {
	case r := <-done:
		return r.Error
	case <-ctx.Done():
		return ctx.Err()
	}
}

// bridgeSource is a download open on a bridge.
type bridgeSource struct {
	c        *rpc.Client
	download string
}

// open reads f through Bridge.Read from off on; the bridge can start anywhere, so it never restarts the file.
func (b *bridgeSource) open(ctx context.Context, f file, off int64) (io.ReadCloser, int64, error) {
	return &bridgeReader{ctx: ctx, c: b.c, download: b.download, name: f.name, off: off, size: f.size}, off, nil
}

// bridgeReader reads one file of a download in pieces of at most wire.MaxReadLen, one Bridge.Read each. It keeps the
// pull's ctx because io.Reader has no way to pass one.
type bridgeReader struct {
	ctx            context.Context
	c              *rpc.Client
	download, name string
	off, size      int64  // where the next piece starts, and the file's length
	buf            []byte // the part of the last piece not handed out yet
}

func (r *bridgeReader) Read(p []byte) (int, error) {
	if len(r.buf) == 0 {
		if r.off >= r.size {
			return 0, io.EOF
		}
		want := min(r.size-r.off, wire.MaxReadLen)
		var rep wire.ReadReply
		args := wire.DownloadRead{Download: r.download, File: r.name, Off: r.off, Len: int(want)}
		if err := call(r.ctx, r.c, wire.BridgeRead, args, &rep); err != nil {
			return 0, fmt.Errorf("read %s at %d: %w", r.name, r.off, err)
		}
		if n := int64(len(rep.Data)); n == 0 || n > want {
			return 0, fmt.Errorf("read %s at %d: the bridge sent %d bytes for a request of %d", r.name, r.off, n, want)
		}
		r.buf = rep.Data
		r.off += int64(len(rep.Data))
	}
	n := copy(p, r.buf)
	r.buf = r.buf[n:]
	return n, nil
}

func (r *bridgeReader) Close() error { return nil }
