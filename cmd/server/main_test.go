package main

import "testing"

func TestParseSize(t *testing.T) {
	for _, c := range []struct {
		in   string
		want int64 // 0: an error
	}{
		{"1MiB", 1 << 20}, {"512KiB", 512 << 10}, {"1048576", 1 << 20}, {"1", 1},
		{"0", 0}, {"-1", 0}, {"1GiB", 0}, {"x", 0}, {"", 0}, {"MiB", 0}, {"2000000MiB", 0},
	} {
		got, err := parseSize(c.in)
		if got != c.want || (err != nil) != (c.want == 0) {
			t.Errorf("parseSize(%q) = %d, %v; want %d", c.in, got, err, c.want)
		}
	}
}
