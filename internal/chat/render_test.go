package chat

import (
	"os"
	"path/filepath"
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
}

// goldenCases render with every template into testdata/<template>_<name>.golden (hand-derived from the jinja files and
// cross-checked once with jinja2).
var goldenCases = []struct {
	name       string
	msgs       []Message
	o          Options
	qwen38Only bool // a branch only the Qwen3.8 template has
}{
	{name: "user", msgs: []Message{{Role: "user", Content: "Hi"}}},
	{name: "system", msgs: []Message{{Role: "system", Content: "Be terse."}, {Role: "user", Content: "Hi"}}},
	// |trim is Python's str.strip(), which also strips U+001C..U+001F
	{name: "thinking", msgs: []Message{{Role: "user", Content: "\x1c\u3000 Hi\n\u0085\x1f"}}, o: Options{Thinking: true}},
	{name: "effort_xhigh", msgs: []Message{{Role: "system", Content: "Be terse."}, {Role: "user", Content: "Hi"}},
		o: Options{Thinking: true, Effort: "xhigh"}, qwen38Only: true},
	{name: "effort_low", msgs: []Message{{Role: "system", Content: "Be terse."}, {Role: "user", Content: "Hi"}},
		o: Options{Thinking: true, Effort: "low"}},
	{name: "effort_medium", msgs: []Message{{Role: "system", Content: "Be terse."}, {Role: "user", Content: "Hi"}},
		o: Options{Thinking: true, Effort: "medium"}, qwen38Only: true},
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
}

// goldenRenders renders every golden case with every template it applies to.
func goldenRenders(t *testing.T) map[string]Prompt {
	t.Helper()
	out := map[string]Prompt{}
	for _, c := range goldenCases {
		for _, tp := range templates {
			if c.qwen38Only && tp.name != "qwen3.8" {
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

func TestRenderGolden(t *testing.T) {
	renders := goldenRenders(t)
	files, _ := filepath.Glob(filepath.Join("testdata", "*.golden"))
	if len(files) != len(renders) {
		t.Errorf("%d golden files for %d renders", len(files), len(renders))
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
	qwen35, qwen38 := templates[0].t, templates[1].t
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
