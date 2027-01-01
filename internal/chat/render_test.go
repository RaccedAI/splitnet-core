package chat

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// The shipped templates' features (TestParseTemplate checks them against the files).
var templates = []struct {
	name string
	t    Template
}{
	{"qwen3.5", Template{SplitThink: true}},
	{"qwen3.8", Template{Effort: true, PreserveThinking: true}},
	{"qwen4", Template{Effort: true, PreserveThinking: true, Qwen4: true}},
}

// goldenCases render with every template into testdata/<template>_<name>.golden (hand-derived from the jinja files and
// cross-checked once with jinja2; Qwen4's are what jinja2 renders of the model's file, without the generation tags of
// HF's loss mask).
var goldenCases = []struct {
	name string
	msgs []Message
	o    Options
	only []string // the templates that have the branch; none: all of them
}{
	{name: "user", msgs: []Message{{Role: "user", Content: "Hi"}}},
	{name: "system", msgs: []Message{{Role: "system", Content: "Be terse."}, {Role: "user", Content: "Hi"}}},
	// |trim is Python's str.strip(), which also strips U+001C..U+001F
	{name: "thinking", msgs: []Message{{Role: "user", Content: "\x1c\u3000 Hi\n\u0085\x1f"}}, o: Options{Thinking: true}},
	{name: "effort_xhigh", msgs: []Message{{Role: "system", Content: "Be terse."}, {Role: "user", Content: "Hi"}},
		o: Options{Thinking: true, Effort: "xhigh"}, only: []string{"qwen3.8", "qwen4"}},
	{name: "effort_low", msgs: []Message{{Role: "system", Content: "Be terse."}, {Role: "user", Content: "Hi"}},
		o: Options{Thinking: true, Effort: "low"}},
	{name: "effort_medium", msgs: []Message{{Role: "system", Content: "Be terse."}, {Role: "user", Content: "Hi"}},
		o: Options{Thinking: true, Effort: "medium"}, only: []string{"qwen3.8"}},
	{name: "empty_system", msgs: []Message{{Role: "system", Content: " \n"}, {Role: "user", Content: "Hi"}}},
	{name: "multiturn", msgs: []Message{
		{Role: "user", Content: "What is 2+2?"},
		{Role: "assistant", Content: "4", Reasoning: "\nAdd them. "},
		{Role: "user", Content: "And 3+3?"},
	}},
	{name: "inline_think", msgs: []Message{
		{Role: "user", Content: "Hi"},
		{Role: "assistant", Content: "<think>\nPlan a greeting.\n</think>\n\nHello!"},
		{Role: "user", Content: "Bye"},
	}},
	{name: "inline_think_last", msgs: []Message{ // after the last query: Qwen3.5 renders the split-out reasoning
		{Role: "user", Content: "Hi"},
		{Role: "assistant", Content: "<think>\nPlan a greeting.\n</think>\n\nHello!"},
	}},
	// Qwen4: a system (developer) message in its place, an answer without reasoning, a user's text untrimmed
	{name: "late_system", msgs: []Message{
		{Role: "user", Content: "Hi"},
		{Role: "assistant", Content: " Hello! \n"},
		{Role: "developer", Content: "Be terse."},
		{Role: "user", Content: "\nBye"},
	}, o: Options{Thinking: true}, only: []string{"qwen4"}},
}

// applies reports whether the template named name has the case's branch.
func applies(only []string, name string) bool { return len(only) == 0 || slices.Contains(only, name) }

// goldenRenders renders every golden case with every template it applies to.
func goldenRenders(t *testing.T) map[string]Prompt {
	t.Helper()
	out := map[string]Prompt{}
	for _, c := range goldenCases {
		for _, tp := range templates {
			if !applies(c.only, tp.name) {
				continue
			}
			p, err := tp.t.Render(c.msgs, c.o)
			if err != nil {
				t.Fatalf("%s_%s: %v", tp.name, c.name, err)
			}
			out[tp.name+"_"+c.name] = p
		}
	}
	return out
}

func TestInkling2Render(t *testing.T) {
	tmpl := ParseTemplate("Thinking effort level: <|content_thinking|>")
	if !tmpl.Inkling2 {
		t.Fatal("ParseTemplate missed Inkling-2")
	}
	got, err := tmpl.Render([]Message{{Role: "user", Content: "Hi"}}, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if g := tmpl.Generation(true); len(g) != 0 {
		t.Errorf("generation prompt %q, want empty", g.String())
	}
	if sys := got.System(); sys.String() != "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" {
		t.Errorf("System() = %q", sys.String())
	}
}

func TestInkling2Golden(t *testing.T) {
	tmpl := Template{Effort: true, Inkling2: true}
	check := func(name string, msgs []Message, o Options) {
		t.Helper()
		p, err := tmpl.Render(msgs, o)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		want, err := os.ReadFile(filepath.Join("testdata", "inkling2_"+name+".golden"))
		if err != nil {
			t.Fatal(err)
		}
		if got := p.String(); got != string(want) {
			t.Errorf("%s:\n got %q\nwant %q", name, got, want)
		}
	}
	for _, c := range goldenCases {
		if len(c.only) == 0 {
			check(c.name, c.msgs, c.o)
		}
	}
	check("late_system", []Message{
		{Role: "user", Content: "Hi"},
		{Role: "assistant", Content: "Hello", Reasoning: "Plan"},
		{Role: "system", Content: "Be terse"},
		{Role: "user", Content: "Bye"},
	}, Options{Effort: "low"})
	check("none", []Message{{Role: "user", Content: "Hi"}}, Options{Effort: "none"})
}

func TestRenderGolden(t *testing.T) {
	renders := goldenRenders(t)
	files, _ := filepath.Glob(filepath.Join("testdata", "*.golden"))
	n := 0
	for _, f := range files {
		if !strings.HasPrefix(filepath.Base(f), "inkling2_") {
			n++
		}
	}
	if n != len(renders) {
		t.Errorf("%d golden files for %d renders", n, len(renders))
	}
	for name, p := range renders {
		want, err := os.ReadFile(filepath.Join("testdata", name+".golden"))
		if err != nil {
			t.Fatal(err)
		}
		if got := p.String(); got != string(want) {
			t.Errorf("%s:\n got %q\nwant %q", name, got, want)
		}
	}
}

func TestRenderErrors(t *testing.T) {
	hi := Message{Role: "user", Content: "Hi"}
	qwen35, qwen38, qwen4 := templates[0].t, templates[1].t, templates[2].t
	cases := []struct {
		name string
		t    Template
		msgs []Message
		o    Options
		err  string // "" renders fine, as the jinja does
	}{
		{"no messages", qwen35, nil, Options{}, "no messages"},
		{"system not first", qwen35, []Message{hi, {Role: "system", Content: "x"}}, Options{}, "must be the first"},
		{"no user query", qwen38, []Message{{Role: "system", Content: "x"}, {Role: "assistant", Content: "y"}}, Options{}, "no user query"},
		{"only a tool response", qwen35, []Message{{Role: "user", Content: " <tool_response>\nx\n</tool_response>"}}, Options{}, "no user query"},
		{"unknown role", qwen35, []Message{hi, {Role: "developer", Content: "x"}}, Options{}, `role "developer"`},
		{"bad effort", qwen38, []Message{hi}, Options{Thinking: true, Effort: "max"}, `effort "max"`},
		{"bad effort, thinking off", qwen38, []Message{hi}, Options{Effort: "max"}, ""},
		{"bad effort, no effort support", qwen35, []Message{hi}, Options{Thinking: true, Effort: "max"}, ""},
		{"tool response then a query", qwen35, []Message{hi, {Role: "user", Content: "<tool_response>\nx\n</tool_response>"}}, Options{}, ""},
		// Qwen4's jinja raises for the same pairings, and takes a system message anywhere and a conversation without a query
		{"qwen4 medium", qwen4, []Message{hi}, Options{Thinking: true, Effort: "medium"}, `effort "medium"`},
		{"qwen4 unknown effort, thinking off", qwen4, []Message{hi}, Options{Effort: "max"}, `effort "max"`},
		{"qwen4 effort with thinking off", qwen4, []Message{hi}, Options{Effort: "high"}, "conflicting"},
		{"qwen4 off with thinking on", qwen4, []Message{hi}, Options{Thinking: true, Effort: "off"}, "conflicting"},
		{"qwen4 off", qwen4, []Message{hi}, Options{Effort: "off"}, ""},
		{"qwen4 high", qwen4, []Message{hi}, Options{Thinking: true, Effort: "high"}, ""},
		{"qwen4 system not first", qwen4, []Message{hi, {Role: "system", Content: "x"}}, Options{}, ""},
		{"qwen4 no user query", qwen4, []Message{{Role: "assistant", Content: "y"}}, Options{}, ""},
		{"qwen4 tool message", qwen4, []Message{hi, {Role: "tool", Content: "x"}}, Options{}, `role "tool"`},
	}
	for _, c := range cases {
		_, err := c.t.Render(c.msgs, c.o)
		switch {
		case c.err == "" && err != nil:
			t.Errorf("%s: %v", c.name, err)
		case c.err != "" && (err == nil || !strings.Contains(err.Error(), c.err)):
			t.Errorf("%s: got %v, want an error containing %q", c.name, err, c.err)
		}
	}
}
