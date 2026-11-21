// Package hub downloads model files: from the Hugging Face Hub (Pull), or one chunk of a model from a consumer that
// serves it, through a bridge (PullChunk, with ListComposition to see what there is). No login, no Python. Every file is
// checked against the size and hash its source lists before it gets its final name, a cut-off download resumes from its
// <name>.part, and files already in place are skipped.
package hub

import (
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"hash"
	"io"
	"net/http"
	"net/url"
	"path"
	"strings"
	"time"
)

const (
	listTimeout   = 30 * time.Second // the whole listing request, body included
	headerTimeout = time.Minute      // how long a response may take to start after the request went out
	maxListing    = 8 << 20          // bytes of listing accepted (a page of 1000 files is ~200 kB)
)

// Pull downloads every file of the public Hugging Face repo (owner/name) from the Hub at the base URL hub, such as
// https://huggingface.co, into out, and writes its progress to progress (nil: none). Each file is checked against the
// size and hash the Hub lists for it (sha256 for LFS files, the git blob sha1 for the rest); a rerun resumes a cut-off
// download and skips the files already in place. With only, it downloads just the files those names or patterns match:
// one quantization of a GGUF repo, or the config and tokenizer files of a repo of unquantized weights.
func Pull(ctx context.Context, hub, repo, out string, progress io.Writer, only ...string) error {
	if progress == nil {
		progress = io.Discard
	}
	client := newClient()
	defer client.CloseIdleConnections() // the transport is this call's own
	src := &hubSource{base: hub, repo: repo, client: client}
	files, err := src.list(ctx)
	if err == nil {
		files, err = pick(files, only)
	}
	if err != nil {
		return err
	}
	return fetchAll(ctx, src, repo, files, out, progress)
}

// pick returns the files a pattern matches, or all of them when there are no patterns. A pattern is matched against
// the file's whole path as path.Match does, so a * stays within a directory. One that matches nothing is an error and
// names the files there are: a mistyped name would otherwise pull nothing.
func pick(files []file, patterns []string) ([]file, error) {
	if len(patterns) == 0 {
		return files, nil
	}
	var picked []file
	var names []string
	hit := make([]bool, len(patterns))
	for _, f := range files {
		names = append(names, f.name)
		keep := false
		for i, p := range patterns {
			ok, err := path.Match(p, f.name)
			if err != nil {
				return nil, fmt.Errorf("file pattern %q: %w", p, err)
			}
			hit[i], keep = hit[i] || ok, keep || ok
		}
		if keep {
			picked = append(picked, f)
		}
	}
	for i, p := range patterns {
		if !hit[i] {
			return nil, fmt.Errorf("no file matches %q; the repo has: %s", p, Plain(strings.Join(names, ", ")))
		}
	}
	return picked, nil
}

// newClient is an http.Client that gives up on a host that does not connect or answer. It has no limit on the whole
// request, which would cut off a big download.
// ponytail: a body that stalls with the connection still up is not timed out; Ctrl-C and a rerun resume it.
func newClient() *http.Client {
	t := http.DefaultTransport.(*http.Transport).Clone() // dial 30 s, TLS handshake 10 s, proxy from the environment
	t.ResponseHeaderTimeout = headerTimeout
	return &http.Client{Transport: t}
}

// hubSource is a Hugging Face Hub repo.
// ponytail: its main branch only (tree/main, resolve/main); a revision parameter if a pinned one is ever wanted.
type hubSource struct {
	base, repo string
	client     *http.Client
}

// url is the Hub URL of the path elem... with the given query. Elements are taken literally: a file name with a % or
// a # in it is escaped, not interpreted.
func (h *hubSource) url(query string, elem ...string) (string, error) {
	u, err := url.Parse(h.base)
	if err != nil {
		return "", err
	}
	u.Path, u.RawQuery = path.Join(append([]string{u.Path}, elem...)...), query
	return u.String(), nil
}

// listed is an entry of the Hub's file listing.
type listed struct {
	Type, Path string
	Size       int64
	Oid        string                // git blob sha1
	LFS        *struct{ Oid string } // sha256 of the content, for LFS files
}

// asFile is the entry as a file to fetch.
func (l listed) asFile() file {
	if l.LFS != nil {
		return file{name: l.Path, size: l.Size, newHash: sha256.New, sum: l.LFS.Oid}
	}
	return file{name: l.Path, size: l.Size, sum: l.Oid, newHash: func() hash.Hash {
		h := sha1.New()
		fmt.Fprintf(h, "blob %d\x00", l.Size) // git's blob id
		return h
	}}
}

// list returns the files of the repo's main branch.
func (h *hubSource) list(ctx context.Context) ([]file, error) {
	u, err := h.url("recursive=true", "api/models", h.repo, "tree/main")
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, listTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	resp, err := h.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	switch {
	case resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusNotFound:
		// the Hub answers 401 for a repo that doesn't exist, as for a private one
		return nil, fmt.Errorf("%s: no such public model repo on Hugging Face (%s)", h.repo, resp.Status)
	case resp.StatusCode != http.StatusOK:
		return nil, fmt.Errorf("listing %s: %s", h.repo, resp.Status)
	case strings.Contains(resp.Header.Get("Link"), `rel="next"`):
		// ponytail: one page of the listing (1000 files); follow the Link header if a model repo ever has more
		return nil, fmt.Errorf("%s: more files than one listing page", h.repo)
	}
	var tree []listed
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxListing)).Decode(&tree); err != nil {
		return nil, fmt.Errorf("listing %s: %w", h.repo, err)
	}
	var files []file
	for _, l := range tree {
		if l.Type == "file" {
			files = append(files, l.asFile())
		}
	}
	return files, nil
}

// open reads f from the Hub, asking for the bytes from off on; a Hub that answers with the whole file is read from 0.
// ponytail: a 206 is not checked for the range it carries; a wrong one shows up as a hash mismatch, and the rerun starts over.
func (h *hubSource) open(ctx context.Context, f file, off int64) (io.ReadCloser, int64, error) {
	u, err := h.url("", h.repo, "resolve/main", f.name)
	if err != nil {
		return nil, 0, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, 0, err
	}
	if off > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", off))
	}
	resp, err := h.client.Do(req)
	if err != nil {
		return nil, 0, err
	}
	switch resp.StatusCode {
	case http.StatusPartialContent:
		return resp.Body, off, nil
	case http.StatusOK: // the whole file
		return resp.Body, 0, nil
	}
	resp.Body.Close()
	return nil, 0, fmt.Errorf("GET %s: %s", u, resp.Status)
}
