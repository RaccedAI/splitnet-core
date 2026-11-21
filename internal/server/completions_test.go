package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"
)

// /v1/completions takes a raw prompt whose special tokens count, answered whole or streamed.
func TestCompletions(t *testing.T) {
	prompt := "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
	for _, stream := range []bool{false, true} {
		fb := newFake(t)
		fb.script = encode(t, "Hello there.<|im_end|>")
		_, ts := newTest(t, fb, nil)
		code, b := do(t, http.MethodPost, ts.URL+"/v1/completions", map[string]any{"prompt": []string{prompt}, "stream": stream}, "")
		runs, frees, given := fb.recorded()
		want := encode(t, prompt)
		if code != 200 || len(runs) != 1 || given != 4 || fmt.Sprint(runs[0].Tokens) != fmt.Sprint(want) || len(frees) != 1 {
			t.Fatalf("stream %v: HTTP %d %s; %d sessions, %d tokens, fed %v (want %v)", stream, code, b, len(runs), given, runs, want)
		}
		var got strings.Builder
		finish := ""
		docs := []string{string(b)}
		if stream {
			if docs = sseData(string(b)); docs[len(docs)-1] != "[DONE]" {
				t.Errorf("stream ended with %q", docs[len(docs)-1])
			}
			docs = docs[:len(docs)-1]
		}
		for _, d := range docs {
			var r struct {
				Choices []struct {
					Text         string  `json:"text"`
					FinishReason *string `json:"finish_reason"`
				} `json:"choices"`
			}
			json.Unmarshal([]byte(d), &r)
			got.WriteString(r.Choices[0].Text)
			if r.Choices[0].FinishReason != nil {
				finish = *r.Choices[0].FinishReason
			}
		}
		if got.String() != "Hello there." || finish != "stop" {
			t.Errorf("stream %v: text %q, finish %q", stream, got.String(), finish)
		}
	}
	fb := newFake(t)
	_, ts := newTest(t, fb, nil)
	for _, body := range []map[string]any{{"prompt": ""}, {"prompt": 5}, {"prompt": []string{"a", "b"}}} {
		if code, b := do(t, http.MethodPost, ts.URL+"/v1/completions", body, ""); code != 400 {
			t.Errorf("%v: HTTP %d %s", body, code, b)
		}
	}
}
