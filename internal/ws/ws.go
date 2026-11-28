// Package ws is the WebSocket a browser reaches a bridge or a server through: as much of RFC 6455 as that takes, and
// no more. Every message is one JSON document, and a Conn is a net.Conn, so whatever reads and writes a stream of
// them (encoding/json's Decoder and Encoder, net/rpc/jsonrpc) works on it as on a TCP connection. No extension and no
// subprotocol is agreed on.
package ws

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
)

// The kinds of frame.
const (
	opMore  = 0 // one more fragment of a message
	opText  = 1
	opBytes = 2
	opClose = 8
	opPing  = 9
	opPong  = 10
)

// Conn is one end of a WebSocket. Read gives the messages the other end sent, one after another, each of them whole
// before its first byte: its fragments joined, at most Max bytes, and valid JSON, so that a decoder which reads from a
// Conn never holds more than one message. A ping met on the way is answered, and a close is echoed and read as io.EOF.
// Write sends its argument as one text message. The deadlines and the addresses are the connection's own.
type Conn struct {
	net.Conn
	Max    int // bytes of a message; a longer one ends the connection
	br     *bufio.Reader
	client bool   // it masks what it writes, as a client must, and reads only what is not masked
	rest   []byte // of the message being read
	wmu    sync.Mutex
	said   bool // the close frame went out (bye); under wmu
}

// accept is the answer to a handshake's key.
func accept(key string) string {
	sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	return base64.StdEncoding.EncodeToString(sum[:])
}

// Accept makes the request a WebSocket of messages of at most max bytes. A request it cannot do that with is answered,
// and Accept returns why.
func Accept(w http.ResponseWriter, r *http.Request, max int) (*Conn, error) {
	key := r.Header.Get("Sec-WebSocket-Key")
	if !strings.EqualFold(r.Header.Get("Upgrade"), "websocket") || r.Header.Get("Sec-WebSocket-Version") != "13" || key == "" {
		w.Header().Set("Sec-WebSocket-Version", "13")
		http.Error(w, "this is a WebSocket endpoint", http.StatusUpgradeRequired)
		return nil, errors.New("ws: not a WebSocket handshake")
	}
	c, rw, err := http.NewResponseController(w).Hijack()
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return nil, err
	}
	c.SetDeadline(time.Time{}) // net/http's, for the head of the request
	if _, err = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + accept(key) + "\r\n\r\n"); err == nil {
		err = rw.Flush()
	}
	if err != nil {
		c.Close()
		return nil, err
	}
	return &Conn{Conn: c, Max: max, br: rw.Reader}, nil // the reader may hold what the client sent after its handshake
}

// Dial is the client's side of Accept: it opens the WebSocket at a ws:// address. Go has no browser, so the tests
// reach a WebSocket through it.
func Dial(ctx context.Context, addr string, max int) (*Conn, error) {
	u, err := url.Parse(addr)
	if err != nil || u.Scheme != "ws" {
		return nil, fmt.Errorf("ws: %q is not a ws:// address", addr)
	}
	c, err := (&net.Dialer{}).DialContext(ctx, "tcp", u.Host)
	if err != nil {
		return nil, err
	}
	stop := context.AfterFunc(ctx, func() { c.SetDeadline(time.Now()) })
	defer stop()
	var nonce [16]byte
	rand.Read(nonce[:])
	key := base64.StdEncoding.EncodeToString(nonce[:])
	br := bufio.NewReader(c) // kept: the other end may speak first, right behind its answer
	if _, err = fmt.Fprintf(c, "GET %s HTTP/1.1\r\nHost: %s\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n",
		u.RequestURI(), u.Host, key); err == nil {
		var resp *http.Response
		if resp, err = http.ReadResponse(br, nil); err == nil && (resp.StatusCode != http.StatusSwitchingProtocols || resp.Header.Get("Sec-WebSocket-Accept") != accept(key)) {
			err = fmt.Errorf("ws: %s answered %s", addr, resp.Status)
		}
	}
	if err != nil {
		c.Close()
		return nil, err
	}
	return &Conn{Conn: c, Max: max, br: br, client: true}, nil
}

func (c *Conn) Read(p []byte) (int, error) {
	if len(c.rest) == 0 {
		var err error
		if c.rest, err = c.message(); err != nil {
			return 0, err
		}
	}
	n := copy(p, c.rest)
	c.rest = c.rest[n:]
	return n, nil
}

// message reads the frames of the next message, and serves the pings and the close among them.
func (c *Conn) message() ([]byte, error) {
	var msg bytes.Buffer
	for {
		var h [8]byte
		if _, err := io.ReadFull(c.br, h[:2]); err != nil {
			return nil, err
		}
		fin, op, masked, n := h[0]&0x80 != 0, h[0]&0x0f, h[1]&0x80 != 0, uint64(h[1]&0x7f)
		switch {
		case h[0]&0x70 != 0:
			return nil, errors.New("ws: a frame of an extension, and none was agreed on")
		case masked == c.client:
			return nil, errors.New("ws: a client masks its frames and a server does not, and this one has it the other way round")
		case n == 126:
			if _, err := io.ReadFull(c.br, h[:2]); err != nil {
				return nil, err
			}
			n = uint64(binary.BigEndian.Uint16(h[:]))
		case n == 127:
			if _, err := io.ReadFull(c.br, h[:]); err != nil {
				return nil, err
			}
			n = binary.BigEndian.Uint64(h[:])
		}
		var key [4]byte
		if masked {
			if _, err := io.ReadFull(c.br, key[:]); err != nil {
				return nil, err
			}
		}
		// A control frame is short and comes whole, between the fragments of a message or in front of it.
		body, start := &msg, msg.Len()
		if op >= opClose {
			if !fin || n > 125 {
				return nil, errors.New("ws: a control frame in fragments, or over 125 bytes")
			}
			body, start = new(bytes.Buffer), 0
		} else if n > uint64(max(c.Max-msg.Len(), 0)) {
			return nil, fmt.Errorf("ws: a message of over %d bytes", c.Max)
		}
		if _, err := io.CopyN(body, c.br, int64(n)); err != nil { // the buffer grows as the bytes come, not by what the frame says
			return nil, err
		}
		p := body.Bytes()[start:]
		if masked {
			for i := range p {
				p[i] ^= key[i&3]
			}
		}
		switch op {
		case opMore, opText, opBytes:
			if !fin {
				continue
			}
			if !json.Valid(msg.Bytes()) {
				return nil, errors.New("ws: a message that is not a JSON document")
			}
			return msg.Bytes(), nil
		case opClose:
			c.wmu.Lock()
			c.bye(p[:min(len(p), 2)]) // with its status, as the other end waits for
			c.wmu.Unlock()
			return nil, io.EOF
		case opPing:
			if err := c.frame(opPong, p); err != nil {
				return nil, err
			}
		case opPong:
		default:
			return nil, fmt.Errorf("ws: a frame of the unknown kind %d", op)
		}
	}
}

func (c *Conn) Write(p []byte) (int, error) {
	if err := c.frame(opText, p); err != nil {
		return 0, err
	}
	return len(p), nil
}

// frame writes one whole frame. Read's answers and Write's messages come from different goroutines.
func (c *Conn) frame(op byte, p []byte) error {
	c.wmu.Lock()
	defer c.wmu.Unlock()
	return c.send(op, p)
}

// send is frame for a caller that holds wmu.
func (c *Conn) send(op byte, p []byte) error {
	h := make([]byte, 2, 14)
	h[0] = 0x80 | op
	switch n := len(p); {
	case n < 126:
		h[1] = byte(n)
	case n < 1<<16:
		h[1] = 126
		h = binary.BigEndian.AppendUint16(h, uint16(n))
	default:
		h[1] = 127
		h = binary.BigEndian.AppendUint64(h, uint64(n))
	}
	if c.client {
		h[1] |= 0x80
		h = append(h, 0, 0, 0, 0)
		key := h[len(h)-4:]
		rand.Read(key)
		q := make([]byte, len(p))
		for i := range p {
			q[i] = p[i] ^ key[i&3]
		}
		p = q
	}
	_, err := (&net.Buffers{h, p}).WriteTo(c.Conn)
	return err
}

// bye sends the close frame, once: a browser calls an end without one an error, and a second one too. The caller
// holds wmu.
func (c *Conn) bye(status []byte) {
	if !c.said {
		c.said = true
		c.send(opClose, status)
	}
}

// Close says goodbye, when the connection is free to say it on at once and it was not said yet, and hangs up. It does
// not wait for a peer that reads nothing.
func (c *Conn) Close() error {
	if c.wmu.TryLock() {
		c.Conn.SetWriteDeadline(time.Now().Add(100 * time.Millisecond))
		c.bye([]byte{0x03, 0xe8}) // 1000: a normal end
		c.wmu.Unlock()
	}
	return c.Conn.Close()
}
