package server

import (
	"bufio"
	"fmt"
	"net"
	"net/http"
	"testing"
	"time"
)

// A body that does not arrive within the body timeout is a 408. Once the body is in, the deadline is gone: a
// generation outlasting it is not mistaken for a client that went away.
func TestBodyTimeout(t *testing.T) {
	fb := newFake(t)
	fb.script = encode(t, "Hello there.<|im_end|>")
	fb.hook = func(n int) error {
		if n == 1 {
			time.Sleep(300 * time.Millisecond)
		}
		return nil
	}
	s, ts := newTest(t, fb, nil)
	s.bodyTimeout = 100 * time.Millisecond
	if code, _, chunks, done := postChat(t, ts.URL, chatBody("Hi", map[string]any{"stream": true})); code != 200 || !done ||
		text(chunks, false) != "Hello there." {
		t.Errorf("slow generation: HTTP %d, [DONE] %v, content %q", code, done, text(chunks, false))
	}
	conn, err := net.Dial("tcp", ts.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	conn.SetDeadline(time.Now().Add(10 * time.Second))
	fmt.Fprint(conn, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\n{\"messages\":")
	if resp, err := http.ReadResponse(bufio.NewReader(conn), nil); err != nil || resp.StatusCode != http.StatusRequestTimeout {
		t.Errorf("stalled body: %v, %v", resp, err)
	}
}
