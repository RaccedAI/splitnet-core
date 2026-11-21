package server

import "testing"

// Addresses are redacted; clock times and the host:port text of the bridge's own messages are not.
func TestRedactKeepsText(t *testing.T) {
	cases := map[string]string{
		"localhost:7300: awaiting approval: add roles=consumer AbC= host": "localhost:7300: awaiting approval: add roles=consumer AbC= host",
		"bridgehost:7100: key refused":                                    "bridgehost:7100: key refused",
		"2026/10/31 14:37:28 x":                                           "2026/10/31 14:37:28 x",
		"dial tcp 10.0.0.3:51544: connect: connection refused":            "dial tcp <addr>: connect: connection refused",
		"read tcp 192.168.1.5:52000->192.168.1.9:7100: EOF":               "read tcp <addr>-><addr>: EOF",
		"dial tcp [::1]:7100: refused":                                    "dial tcp <addr>: refused",
		"[fe80::1%en0]:7100":                                              "<addr>",
		"host fe80::1 left":                                               "host <addr> left",
		"2001:db8:85a3:0:0:8a2e:370:7334 x":                               "<addr> x",
		"::1 is local":                                                    "<addr> is local",
	}
	for in, want := range cases {
		if got := redact(in); got != want {
			t.Errorf("redact(%q) = %q, want %q", in, got, want)
		}
	}
}
