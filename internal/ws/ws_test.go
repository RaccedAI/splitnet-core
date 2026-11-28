package ws

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// The handshake's answer is the one RFC 6455 gives for its own example.
func TestAccept(t *testing.T) {
	if got := accept("dGhlIHNhbXBsZSBub25jZQ=="); got != "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=" {
		t.Fatalf("the answer to the RFC's key: %s", got)
	}
}

// Messages of every length class go both ways through a real handshake, as a stream of JSON documents that a decoder
// and an encoder read and write; a request that is no handshake is told so.
func TestDial(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := Accept(w, r, 1<<20)
		if err != nil {
			return
		}
		defer c.Close()
		json.NewEncoder(c).Encode("hello") // the server speaks first, right behind its 101
		dec, enc := json.NewDecoder(c), json.NewEncoder(c)
		for {
			var v string
			if dec.Decode(&v) != nil || enc.Encode(v) != nil {
				return
			}
		}
	}))
	defer ts.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	c, err := Dial(ctx, "ws"+strings.TrimPrefix(ts.URL, "http")+"/any/path", 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	dec, enc := json.NewDecoder(c), json.NewEncoder(c)
	var got string
	if err := dec.Decode(&got); err != nil || got != "hello" {
		t.Fatalf("what the server said first: %q, %v", got, err)
	}
	for _, n := range []int{0, 100, 125, 126, 60000, 70000, 500000} { // 7, 16 and 64 bits of length
		want := strings.Repeat("x", n)
		if err := enc.Encode(want); err != nil {
			t.Fatal(err)
		}
		if err := dec.Decode(&got); err != nil || got != want {
			t.Fatalf("a message of %d bytes came back as one of %d: %v", n, len(got), err)
		}
	}
	resp, err := http.Get(ts.URL)
	if err != nil || resp.StatusCode != http.StatusUpgradeRequired {
		t.Fatalf("a plain GET: %v, %v", resp, err)
	}
	resp.Body.Close()
	if _, err := Dial(ctx, ts.URL, 1); err == nil {
		t.Fatal("an http:// address: want an error")
	}
}

// server is the server's end of a pipe, and the client's as bare bytes.
func server(t *testing.T, max int) (*Conn, net.Conn) {
	a, b := net.Pipe()
	t.Cleanup(func() { a.Close(); b.Close() })
	return &Conn{Conn: a, Max: max, br: bufio.NewReader(a)}, b
}

// masked is a client's frame: the first byte, then the payload under a key.
func masked(first byte, payload string) []byte {
	key := [4]byte{1, 2, 3, 4}
	b := []byte{first, 0x80 | byte(len(payload)), key[0], key[1], key[2], key[3]}
	for i := range len(payload) {
		b = append(b, payload[i]^key[i&3])
	}
	return b
}

// A message comes out whole from its masked fragments, the ping between them is answered, and a close is echoed.
func TestFrames(t *testing.T) {
	c, raw := server(t, 64)
	go func() {
		raw.Write(masked(0x01, `{"a":`)) // text, more to come
		raw.Write(masked(0x89, "hi"))    // a ping in between
		raw.Write(masked(0x80, `1}`))    // the last fragment
		raw.Write(masked(0x82, `[2]`))   // a message of bytes is read like one of text
		raw.Write(masked(0x88, "\x03\xe9gone"))
	}()
	pong := make(chan []byte, 2)
	go func() {
		for _, n := range []int{4, 4} { // the pong with its payload, then the close with its status
			b := make([]byte, n)
			if _, err := io.ReadFull(raw, b); err != nil {
				return
			}
			pong <- b
		}
	}()
	dec := json.NewDecoder(c)
	var m map[string]int
	if err := dec.Decode(&m); err != nil || m["a"] != 1 {
		t.Fatalf("the message in fragments: %v, %v", m, err)
	}
	if got := <-pong; string(got) != "\x8a\x02hi" {
		t.Fatalf("the answer to the ping: %x", got)
	}
	var l []int
	if err := dec.Decode(&l); err != nil || len(l) != 1 || l[0] != 2 {
		t.Fatalf("the message of bytes: %v, %v", l, err)
	}
	if err := dec.Decode(&l); !errors.Is(err, io.EOF) {
		t.Fatalf("after the close: %v", err)
	}
	if got := <-pong; string(got) != "\x88\x02\x03\xe9" {
		t.Fatalf("the close that answers a close: %x", got)
	}
	more := make(chan int, 1)
	go func() {
		n, _ := raw.Read(make([]byte, 8))
		more <- n
	}()
	c.Close()
	if n := <-more; n != 0 {
		t.Fatalf("Close said goodbye again, in %d bytes, after the close was answered: a browser calls that an error", n)
	}
}

// What a connection ends on: a message over its limit, by one frame or by several; one that is not JSON; a frame that
// is not masked; a control frame in fragments; a frame of an extension.
func TestRefused(t *testing.T) {
	for name, frames := range map[string][][]byte{
		"over the limit":           {masked(0x81, `"0123456789"`)},
		"over the limit in pieces": {masked(0x01, `"01234`), masked(0x80, `56789"`)},
		"a length it never sends":  {{0x81, 0xff, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 1, 2, 3, 4}},
		"not JSON":                 {masked(0x81, `{"a":`)},
		"not masked":               {{0x81, 0x02, '1', '2'}},
		"a ping in fragments":      {masked(0x09, "hi")},
		"an extension's frame":     {masked(0xc1, `1`)},
		"an unknown kind":          {masked(0x83, `1`)},
	} {
		c, raw := server(t, 10)
		go func() {
			for _, f := range frames {
				raw.Write(f)
			}
		}()
		if _, err := c.Read(make([]byte, 64)); err == nil || errors.Is(err, io.EOF) {
			t.Errorf("%s: read %v, want an error", name, err)
		}
		raw.Close()
	}
}

// A client masks what it sends, and a server reads it back as it was; Close says goodbye first.
func TestMask(t *testing.T) {
	a, b := net.Pipe()
	defer a.Close()
	defer b.Close()
	cl := &Conn{Conn: a, Max: 64, br: bufio.NewReader(a), client: true}
	sv := &Conn{Conn: b, Max: 64, br: bufio.NewReader(b)}
	go func() {
		cl.Write([]byte(`"masked"`))
		cl.Close()
	}()
	var s string
	dec := json.NewDecoder(sv)
	if err := dec.Decode(&s); err != nil || s != "masked" {
		t.Fatalf("a client's message: %q, %v", s, err)
	}
	go io.Copy(io.Discard, a) // the echo of the close has nobody to read it otherwise
	if err := dec.Decode(&s); !errors.Is(err, io.EOF) {
		t.Fatalf("after the client's Close: %v", err)
	}
}
