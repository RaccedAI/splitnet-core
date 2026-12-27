package hub

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"path"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"splitmeshai/internal/gguf"
)

// Layers names a layer range of a model whose layer count may not be known yet: [L0, L1), or, with Of set, chunk
// Chunk (from 1) of Of equal ones, as split -n cuts them.
type Layers struct{ L0, L1, Chunk, Of int }

// ParseLayers reads a layer range as pull takes it: a:b for the layers [a, b), or i/n for chunk i of n equal ones.
func ParseLayers(s string) (Layers, error) {
	bad := fmt.Errorf("bad layers %q: want a:b with 0 <= a < b, or i/n for chunk i (from 1) of n equal ones", s)
	if lo, hi, ok := strings.Cut(s, ":"); ok {
		a, errA := strconv.Atoi(lo)
		b, errB := strconv.Atoi(hi)
		if errA != nil || errB != nil || a < 0 || a >= b {
			return Layers{}, bad
		}
		return Layers{L0: a, L1: b}, nil
	}
	i, n, _ := strings.Cut(s, "/")
	c, errC := strconv.Atoi(i)
	of, errO := strconv.Atoi(n)
	if errC != nil || errO != nil || c < 1 || c > of {
		return Layers{}, bad
	}
	return Layers{Chunk: c, Of: of}, nil
}

func (l Layers) String() string {
	if l.Of > 0 {
		return fmt.Sprintf("%d/%d", l.Chunk, l.Of)
	}
	return fmt.Sprintf("%d:%d", l.L0, l.L1)
}

// of is the range in a model of nlayers layers.
func (l Layers) of(nlayers int) (l0, l1 int, err error) {
	if l.Of == 0 {
		return l.L0, l.L1, nil // the model's layout checks it
	}
	if l.Of > nlayers {
		return 0, 0, fmt.Errorf("layers %s: the model has only %d layers", l, nlayers)
	}
	l0, l1 = gguf.Even(nlayers, l.Of, l.Chunk-1)
	return l0, l1, nil
}

// PullLayers fetches one layer range of a GGUF model from the public Hugging Face repo (owner/name) at the base URL
// hub and writes it into out as model.gguf: the chunk file split would cut from the whole model, without fetching the
// whole model. It reads the header of each of the model's files, which says where every tensor lies, and then only the
// bytes of the tensors the range holds, so layers [l0, l1) cost about (l1-l0)/n of an n-layer model's download and
// disk, plus the token embedding on the first chunk and the head on the last. The model is the one .gguf file among
// those only picks (all the repo's without it), or the files of the one split model among them; what else only picks
// is downloaded whole, as Pull does. id is the model id the chunk carries ("": the model file's name).
//
// No hash covers a part of a file, so what vouches for these bytes is TLS and the Hub alone: every request is made to
// the one commit rev was at when the pull began, and must be answered with exactly the range asked for of a file of
// the listed size. The chunk names the files it was cut from, with the hashes the Hub lists for them, in its metadata
// (gguf.KeySource): a rerun resumes a cut-off model.gguf.part, or leaves a finished model.gguf alone, only if it
// starts with the very header this pull would write, and starts over otherwise.
func PullLayers(ctx context.Context, hub, repo, rev, out string, layers Layers, id string, progress io.Writer, only ...string) error {
	if progress == nil {
		progress = io.Discard
	}
	if rev == "" {
		rev = "main"
	}
	client := newClient()
	defer client.CloseIdleConnections() // the transport is this call's own
	src := &hubSource{base: hub, repo: repo, rev: rev, client: client}
	if err := src.pin(ctx); err != nil {
		return err
	}
	fmt.Fprintf(progress, "%s: %s\n", repo, src.rev)
	all, err := src.list(ctx)
	if err != nil {
		return err
	}
	picked, err := pick(all, only)
	if err == nil {
		err = checkNames(picked)
	}
	if err != nil {
		return err
	}
	first, err := modelFile(picked)
	if err != nil {
		return err
	}
	rs := &ranges{ctx: ctx, hub: src, files: make(map[string]file, len(all))}
	for _, f := range all {
		rs.files[f.name] = f
	}
	m, err := gguf.OpenSource(rs, first)
	if err != nil {
		return err
	}
	l0, l1, err := layers.of(m.NLayers)
	if err != nil {
		return err
	}
	if id == "" {
		id = modelName(first)
	}
	var whole int64
	from := make([]string, len(m.Files()))
	for i, name := range m.Files() {
		f := rs.files[name] // there: its header was read
		from[i] = f.name + " " + f.sum
		whole += f.size
	}
	rs.spans, err = m.Spans(l0, l1, id, repo+": "+strings.Join(from, ", "))
	if err != nil {
		return err
	}
	chunk := file{name: "model.gguf", head: rs.spans[0].Data}
	for _, s := range rs.spans {
		chunk.size += s.Size()
	}
	var rest []file // what was picked besides the model
	for _, f := range picked {
		if !slices.Contains(m.Files(), f.name) {
			rest = append(rest, f)
		}
	}
	if len(rest) > 0 {
		if err := fetchAll(ctx, src, repo, rest, out, progress); err != nil {
			return err
		}
	}
	label := fmt.Sprintf("%s, layers [%d,%d) of %d", Plain(id), l0, l1, m.NLayers)
	fmt.Fprintf(progress, "%s: %s of %s's %s\n", label, humanSize(chunk.size), first, humanSize(whole))
	return fetchAll(ctx, rs, label, []file{chunk}, out, progress)
}

// modelFile is the GGUF model among files: the one .gguf file (mmproj files aside), or the first file of a split model
// when the others are files of it too.
func modelFile(files []file) (string, error) {
	var models, firsts []string
	for _, f := range files {
		if base := path.Base(f.name); strings.HasSuffix(base, ".gguf") && !strings.HasPrefix(base, "mmproj") {
			models = append(models, f.name)
			if strings.Contains(base, "-00001-of-") {
				firsts = append(firsts, f.name)
			}
		}
	}
	switch {
	case len(models) == 0:
		return "", fmt.Errorf("no .gguf file among the %d files picked", len(files))
	case len(models) == 1:
		return models[0], nil
	case len(firsts) == 1:
		stem, _, _ := strings.Cut(firsts[0], "-00001-of-")
		if !slices.ContainsFunc(models, func(m string) bool { return !strings.HasPrefix(m, stem+"-") }) {
			return firsts[0], nil
		}
	}
	return "", fmt.Errorf("%d model .gguf files picked, name one: %s", len(models), strings.Join(models, ", "))
}

var shardSuffix = regexp.MustCompile(`-\d{5}-of-\d{5}$`)

// modelName is the id a chunk of the model file name gets when none is given: the file's name without its folder,
// .gguf, and a split model's file number.
func modelName(name string) string {
	return shardSuffix.ReplaceAllString(strings.TrimSuffix(path.Base(name), ".gguf"), "")
}

// ranges reads a repo's files a range at a time: the headers of a model's files, as a gguf.Source, and then spans, the
// chunk file cut from them, as the source of a fetch. It keeps the pull's ctx because neither io.Reader nor
// gguf.Source has a way to pass one.
type ranges struct {
	ctx   context.Context
	hub   *hubSource
	files map[string]file // the repo's, by name
	spans []gguf.Span
}

func (r *ranges) Size(name string) (int64, error) {
	f, ok := r.files[name]
	if !ok {
		return 0, errors.New("the repo has no such file")
	}
	return f.size, nil
}

func (r *ranges) ReadAt(name string, p []byte, off int64) error {
	body, err := r.hub.openRange(r.ctx, r.files[name], off, int64(len(p)))
	if err != nil {
		return err
	}
	defer body.Close()
	_, err = io.ReadFull(body, p)
	return err
}

// open reads the chunk file from off on, one request per span of a model file, each opened when the one before it has
// been read; it can start anywhere, so it never restarts the file.
func (r *ranges) open(ctx context.Context, _ file, off int64) (io.ReadCloser, int64, error) {
	sr := &spanReader{ctx: ctx, r: r, skip: off}
	for sr.i < len(r.spans) && sr.skip >= r.spans[sr.i].Size() {
		sr.skip -= r.spans[sr.i].Size()
		sr.i++
	}
	return sr, off, nil
}

// spanReader reads a chunk file's spans one after another.
type spanReader struct {
	ctx  context.Context
	r    *ranges
	i    int           // the span being read
	skip int64         // how much of it is behind
	body io.ReadCloser // what is left of it, once opened
}

func (s *spanReader) Read(p []byte) (int, error) {
	for len(p) > 0 {
		if s.i == len(s.r.spans) {
			return 0, io.EOF
		}
		sp := s.r.spans[s.i]
		if s.body == nil {
			if sp.File == "" {
				s.body = io.NopCloser(bytes.NewReader(sp.Data[s.skip:]))
			} else if body, err := s.r.hub.openRange(s.ctx, s.r.files[sp.File], sp.Off+s.skip, sp.Len-s.skip); err != nil {
				return 0, err
			} else {
				s.body = body
			}
		}
		n, err := s.body.Read(p[:min(int64(len(p)), sp.Size()-s.skip)])
		s.skip += int64(n)
		if s.skip == sp.Size() { // the span is read: the next one starts on the next call
			s.body.Close()
			s.body, s.skip, s.i = nil, 0, s.i+1
			return n, nil
		}
		if err == io.EOF {
			err = io.ErrUnexpectedEOF // the response ended before the range did: what arrived stays, for the rerun
		}
		if n > 0 || err != nil {
			return n, err
		}
	}
	return 0, nil
}

func (s *spanReader) Close() error {
	if s.body == nil {
		return nil
	}
	return s.body.Close()
}
