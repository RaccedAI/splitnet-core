package hub

import "testing"

func TestPlain(t *testing.T) {
	for _, c := range []struct{ name, in, want string }{
		{"id", "Qwen3.5-0.8B-MLX-4bit", "Qwen3.5-0.8B-MLX-4bit"},
		{"empty", "", ""},
		{"spaces and punctuation", "my model, v2 (4-bit)", "my model, v2 (4-bit)"},
		{"other scripts", "модель-日本語", "модель-日本語"},
		{"escape sequence", "x\x1b]0;owned\x07", `"x\x1b]0;owned\a"`},
		{"carriage return", "ok\rhidden", `"ok\rhidden"`},
		{"newline", "a\nb", `"a\nb"`},
		{"tab", "a\tb", `"a\tb"`},
		{"NUL", "a\x00b", `"a\x00b"`},
		{"C1 control", "a\u009bb", `"a\u009bb"`},
		{"bidi override", "gpj\u202etxt", `"gpj\u202etxt"`},
		{"line separator", "a\u2028b", `"a\u2028b"`},
		{"not UTF-8", "a\xffb", `"a\xffb"`},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := Plain(c.in); got != c.want {
				t.Fatalf("Plain(%q) = %s, want %s", c.in, got, c.want)
			}
		})
	}
}
