//go:build ggml

package ggml

import (
	"slices"
	"testing"
)

func loadDraft(t *testing.T, path, dspark string, l0, l1, w int, taps []int) *Chunk {
	t.Helper()
	c, err := Load(path, Options{Layer0: l0, Layer1: l1, MaxPos: 4096, MaxRows: 4, Window: w, MTP: dspark, Taps: taps})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(c.Close)
	return c
}

func TestDSpark(t *testing.T) {
	if err := initBackend(); err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name, model, draft string
		taps               []int
		split              [][2]int
	}{
		{"tiny-inkling2", "../../models/tiny-inkling2/tiny-inkling2.gguf", "../../models/tiny-inkling2/dspark-tiny-inkling2.gguf", []int{1, 3, 5, 6}, nil},
		{"tiny-inkling2-split", "../../models/tiny-inkling2/tiny-inkling2.gguf", "../../models/tiny-inkling2/dspark-tiny-inkling2.gguf", []int{1, 3, 5, 6}, [][2]int{{0, 3}, {3, 6}}},
		{"tiny-inkling2-loop", "../../models/tiny-inkling2-loop/tiny-inkling2-loop.gguf", "../../models/tiny-inkling2-loop/dspark-tiny-inkling2-loop.gguf", []int{1, 4, 7, 9}, nil},
		{"tiny-inkling2-loop-split", "../../models/tiny-inkling2-loop/tiny-inkling2-loop.gguf", "../../models/tiny-inkling2-loop/dspark-tiny-inkling2-loop.gguf", []int{1, 4, 7, 9}, [][2]int{{0, 3}, {3, 6}}},
	}
	prompt := []int32{72, 105, 32, 116, 104, 101, 114, 101}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			needModel(t, tc.model)
			needModel(t, tc.draft)
			loadAll := func() []*Chunk {
				if len(tc.split) == 0 {
					return []*Chunk{loadDraft(t, tc.model, tc.draft, -1, -1, 8, tc.taps)}
				}
				var cs []*Chunk
				for i, r := range tc.split {
					mtp := ""
					if i == len(tc.split)-1 {
						mtp = tc.draft
					}
					cs = append(cs, loadDraft(t, tc.model, mtp, r[0], r[1], 8, tc.taps))
				}
				return cs
			}
			pass := func(chunks []*Chunk, ss []*Session, toks []int32, window, rows bool) []float32 {
				var x, logits []float32
				for i, c := range chunks {
					st := Step{S: ss[i], X: x, T: len(toks), Head: i == len(chunks)-1, Rows: rows && i == len(chunks)-1, Window: window}
					if i == 0 {
						st.Tokens = toks
					}
					res, err := c.Forward([]Step{st})
					if err != nil {
						t.Fatal(err)
					}
					if st.Head {
						logits = res[0].Logits
					} else {
						x = res[0].Hidden
					}
				}
				return logits
			}
			sessions := func(chunks []*Chunk) []*Session {
				ss := make([]*Session, len(chunks))
				for i, c := range chunks {
					ss[i] = session(t, c)
				}
				return ss
			}
			one := func(chunks []*Chunk) []int32 {
				ss := sessions(chunks)
				logits := pass(chunks, ss, prompt, false, false)
				next := int32(argmax(logits))
				out := []int32{next}
				for len(out) < 8 {
					next = int32(argmax(pass(chunks, ss, []int32{next}, false, false)))
					out = append(out, next)
				}
				return out
			}
			drafted := func(chunks []*Chunk) []int32 {
				head := chunks[len(chunks)-1]
				ss := sessions(chunks)
				tok := int32(argmax(pass(chunks, ss, prompt, false, false)))
				var out []int32
				for len(out) < 8 {
					out = append(out, tok)
					if len(out) == 8 {
						break
					}
					guess, err := head.Draft([]*Session{ss[len(ss)-1]}, []int32{tok}, []int{3})
					if err != nil {
						t.Fatal(err)
					}
					rows := append([]int32{tok}, guess[0]...)
					logits := pass(chunks, ss, rows, true, true)
					n := len(logits) / len(rows)
					keep := 1
					next := tok
					for i, g := range guess[0] {
						pick := int32(argmax(logits[i*n : (i+1)*n]))
						if pick != g {
							next = pick
							break
						}
						keep++
						next = pick
						out = append(out, pick)
						if len(out) == 8 {
							break
						}
					}
					if keep == len(rows) && len(out) < 8 {
						next = int32(argmax(logits[(len(rows)-1)*n:]))
					}
					pos := ss[0].Pos() - (len(rows) - keep)
					for _, s := range ss {
						if err := s.Rollback(pos); err != nil {
							t.Fatal(err)
						}
					}
					tok = next
				}
				return out
			}
			want := one(loadAll())
			got := drafted(loadAll())
			if slices.Equal(want, got) {
				return
			}
			// a pass of several rows can pick another near-tie than a pass of one
			chunks := loadAll()
			ss := sessions(chunks)
			logits := pass(chunks, ss, prompt, false, false)
			for i, tok := range got {
				best := argmax(logits)
				if best != int(tok) && logits[best]-logits[tok] > drift {
					t.Errorf("token %d: draft-and-verify chose %d, one token at a time chose %d (%.3g nats); streams %v vs %v",
						i, tok, best, logits[best]-logits[tok], got, want)
					return
				}
				logits = pass(chunks, ss, []int32{tok}, false, false)
			}
		})
	}
}
