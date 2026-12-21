package wire

import (
	"context"
	"encoding/gob"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"sync"
	"sync/atomic"
	"time"
)

const (
	queueLen     = 256              // messages that may wait for a connection's writer
	maxQueued    = 64 << 20         // bytes of frames and file pieces among them
	heartbeat    = 5 * time.Second  // a connection that sent nothing for this long sends a Ping
	readIdle     = 20 * time.Second // one that hears nothing for this long is dead
	writeTimeout = 30 * time.Second
	// aloneSlack is the most a message weighs that a message which goes alone (SendAlone) does not wait for: as much
	// as a direct link carries in one message. The small frames of other sessions' steps never hold a large one back,
	// however many of them wait (on a slow connection their stream need not thin out, and the large frame's session
	// would wait for as long as they come); a heavier message always does.
	aloneSlack = 64 << 10
)

// RemoteError is the error of a call that the other side answered with one, as opposed to a connection that failed.
type RemoteError string

func (e RemoteError) Error() string { return string(e) }

// ErrOverflow closes a connection whose peer does not read as fast as it is sent to.
var ErrOverflow = errors.New("wire: the connection's send queue is full")

// Conn is one end of a duplex stream of messages: a gob stream each way, or a stream of JSON documents to a browser
// (NewJSONConn). Sends go through a bounded queue and one writer, so a slow peer blocks nobody but itself and is
// dropped when its queue fills; inbound messages are handed to Serve's handler one at a time, in order. A quiet
// connection carries heartbeats both ways, and one that goes silent is closed.
type Conn struct {
	c      net.Conn
	enc    interface{ Encode(any) error }
	dec    interface{ Decode(any) error }
	lr     *io.LimitedReader // what dec reads: set to max before every message, which so has a largest size
	max    int64
	out    chan *Msg
	queued atomic.Int64
	large  atomic.Int64        // the messages heavier than aloneSlack among those that wait, the one being written included
	alone  chan struct{}       // held by the sender whose message goes alone next (SendAlone): they go in the order they came
	last   atomic.Pointer[Msg] // the message after which the writer hangs up (Goodbye)
	done   chan struct{}
	once   sync.Once
	err    error

	mu     sync.Mutex
	calls  map[uint64]chan *Msg
	nextID uint64
}

// NewConn wraps an established connection and starts its writer. Nothing is read until Serve.
func NewConn(c net.Conn) *Conn {
	lr := &io.LimitedReader{R: c}
	return newConn(c, gob.NewEncoder(c), gob.NewDecoder(lr), lr, MaxMsg+4096) // the decoder reads ahead by up to a buffer
}

// NewJSONConn is NewConn for a bridge's WebSocket, which has a browser at its other end: the same messages, each a
// JSON document (docs/PROTOCOL-BRIDGE.md).
//
// ponytail: a frame rides in its message as base64, a third longer and read three times over; a binary WebSocket
// message per frame when a browser consumer's prompt passes are what holds a session up.
func NewJSONConn(c net.Conn) *Conn {
	lr := &io.LimitedReader{R: c}
	return newConn(c, json.NewEncoder(c), json.NewDecoder(lr), lr, MaxJSON)
}

func newConn(c net.Conn, enc interface{ Encode(any) error }, dec interface{ Decode(any) error }, lr *io.LimitedReader, max int64) *Conn {
	w := &Conn{c: c, enc: enc, dec: dec, lr: lr, max: max, out: make(chan *Msg, queueLen), alone: make(chan struct{}, 1), done: make(chan struct{}),
		calls: map[uint64]chan *Msg{}}
	go w.write()
	return w
}

// count puts a message among those that wait (n 1) or takes it out (n -1), and gives the bytes that wait after that.
func (w *Conn) count(m *Msg, n int64) int64 {
	wt := weight(m)
	if wt > aloneSlack {
		w.large.Add(n)
	}
	return w.queued.Add(n * wt)
}

// weight is what a message counts toward maxQueued.
func weight(m *Msg) int64 {
	switch {
	case m.Relay != nil:
		return int64(len(m.Relay.Frame))
	case m.Data != nil:
		return int64(len(m.Data.Data))
	}
	return 0
}

func (w *Conn) write() {
	t := time.NewTimer(heartbeat)
	defer t.Stop()
	ping := &Msg{Ping: true}
	for {
		m := ping
		select {
		case m = <-w.out:
		case <-t.C:
		case <-w.done:
			return
		}
		w.c.SetWriteDeadline(time.Now().Add(writeTimeout))
		err := w.enc.Encode(m)
		w.count(m, -1) // it counted until it was written
		if err != nil || m == w.last.Load() {
			w.Close(err)
			return
		}
		t.Reset(heartbeat)
	}
}

// Serve reads messages until the connection ends, and returns why. Answers go to their calls; everything else goes
// to handle, which must not block: it runs between two reads.
func (w *Conn) Serve(handle func(*Msg)) error {
	for {
		w.lr.N = w.max
		w.c.SetReadDeadline(time.Now().Add(readIdle))
		m := new(Msg)
		if err := w.dec.Decode(m); err != nil {
			w.Close(err)
			<-w.done
			return w.err
		}
		switch {
		case m.Re != 0:
			w.mu.Lock()
			ch := w.calls[m.Re]
			delete(w.calls, m.Re)
			w.mu.Unlock()
			if ch != nil {
				ch <- m
			}
		case m.Ping:
			if m.ID != 0 { // a probe (Ping), not the heartbeat: its answer is the round trip
				w.Offer(&Msg{Re: m.ID, Ping: true})
			}
		default:
			handle(m)
		}
	}
}

// Send queues a message and reports whether it did. It never blocks: a connection whose queue is full is closed, since
// what it would have carried cannot be made up for.
func (w *Conn) Send(m *Msg) bool {
	select {
	case <-w.done:
		return false
	default:
	}
	if w.count(m, 1) > maxQueued {
		w.Close(ErrOverflow)
		return false
	}
	select {
	case w.out <- m:
		return true
	default:
		w.Close(ErrOverflow)
		return false
	}
}

// Offer queues a message if there is room and drops it if there is none, among the messages that wait or among the
// bytes of their frames and file pieces: for what the next one like it makes up for, and for a frame whose session can
// be lost without the connection, and every other session through it, going too.
func (w *Conn) Offer(m *Msg) bool {
	select {
	case <-w.done:
		return false
	default:
	}
	if w.count(m, 1) > maxQueued {
		w.count(m, -1)
		return false
	}
	select {
	case w.out <- m:
		return true
	default:
		w.count(m, -1)
		return false
	}
}

// SendWait queues a message, waiting for room: for a sender that can afford to be held back, as a stage with its own
// output can.
func (w *Conn) SendWait(ctx context.Context, m *Msg) error { return w.sendWait(ctx, m, maxQueued) }

// SendAlone queues a message once no message heavier than aloneSlack waits before it, the one being written included.
// A stage sends its large frames so: however many of them it has ready, the connection's other messages wait behind
// one of them at most, as when a session had one frame under way, and the frame takes its place behind the small ones
// that wait, as it did then. Those that wait to go alone go in the order they came, so that none of several sessions'
// frames waits for more turns than there are sessions.
func (w *Conn) SendAlone(ctx context.Context, m *Msg) error {
	select {
	case w.alone <- struct{}{}:
	case <-ctx.Done():
		return ctx.Err()
	case <-w.done:
		return w.err
	}
	defer func() { <-w.alone }()
	for w.large.Load() > 0 {
		select {
		case <-time.After(time.Millisecond):
		case <-ctx.Done():
			return ctx.Err()
		case <-w.done:
			return w.err
		}
	}
	return w.sendWait(ctx, m, maxQueued)
}

// Queued is how many bytes of frames and file pieces wait for the connection's writer, the one it is writing included.
func (w *Conn) Queued() int64 { return w.queued.Load() }

// sendWait queues a message when the bytes that wait, with its own, are limit at most, or nothing of weight waits.
func (w *Conn) sendWait(ctx context.Context, m *Msg, limit int64) error {
	for w.queued.Load()+weight(m) > limit && w.queued.Load() > 0 {
		select {
		case <-time.After(time.Millisecond):
		case <-ctx.Done():
			return ctx.Err()
		case <-w.done:
			return w.err
		}
	}
	w.count(m, 1)
	select {
	case w.out <- m:
		return nil
	case <-ctx.Done():
		w.count(m, -1)
		return ctx.Err()
	case <-w.done:
		return w.err
	}
}

// Call sends m and waits for its answer. An answer that carries an error comes back as a RemoteError.
func (w *Conn) Call(ctx context.Context, m *Msg) (*Msg, error) {
	ch := make(chan *Msg, 1)
	w.mu.Lock()
	w.nextID++
	m.ID = w.nextID
	w.calls[m.ID] = ch
	w.mu.Unlock()
	forget := func() {
		w.mu.Lock()
		delete(w.calls, m.ID)
		w.mu.Unlock()
	}
	if !w.Send(m) {
		forget()
		<-w.done
		return nil, w.err
	}
	select {
	case r := <-ch:
		if r.Err != "" {
			return nil, RemoteError(r.Err)
		}
		return r, nil
	case <-ctx.Done():
		forget()
		return nil, ctx.Err()
	case <-w.done:
		return nil, w.err
	}
}

// Ping measures a round trip of the connection: the time from queueing a probe to the other end's answer to it, which
// that end's Serve gives by itself, behind whatever the two queues hold. An end older than the probe never answers:
// the call then ends with ctx.
func (w *Conn) Ping(ctx context.Context) (time.Duration, error) {
	t0 := time.Now()
	if _, err := w.Call(ctx, &Msg{Ping: true}); err != nil {
		return 0, err
	}
	return time.Since(t0), nil
}

// Reply answers the call m with r, or with an error when err is not nil.
func (w *Conn) Reply(m *Msg, r *Msg, err error) bool {
	if err != nil {
		r = &Msg{Err: err.Error()}
	}
	r.Re = m.ID
	return w.Send(r)
}

// Goodbye answers the call m with an error and hangs up once the answer is written, so the other side learns why.
func (w *Conn) Goodbye(m *Msg, err error) {
	r := &Msg{Re: m.ID, Err: err.Error()}
	w.last.Store(r)
	if !w.Send(r) {
		w.Close(err)
	}
}

// Close ends the connection; err is what Serve and pending calls report (nil: closed here).
func (w *Conn) Close(err error) {
	w.once.Do(func() {
		if err == nil {
			err = net.ErrClosed
		}
		w.err = fmt.Errorf("connection to %s: %w", w.c.RemoteAddr(), err)
		close(w.done)
		w.c.Close()
	})
}

// Done is closed once the connection has ended, and Err then says why.
func (w *Conn) Done() <-chan struct{} { return w.done }

func (w *Conn) Err() error {
	select {
	case <-w.done:
		return w.err
	default:
		return nil
	}
}
