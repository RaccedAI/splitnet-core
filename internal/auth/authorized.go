package auth

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

// Entry is one authorized_keys line: a key, the roles it may connect as (nil means any) and a comment.
type Entry struct {
	Key     string
	Roles   []Role
	Comment string
}

// Allows reports whether the entry admits role r.
func (e Entry) Allows(r Role) bool {
	if e.Roles == nil {
		return true
	}
	for _, x := range e.Roles {
		if x == r {
			return true
		}
	}
	return false
}

// String is the entry as a line of authorized_keys (without the newline).
func (e Entry) String() string {
	var sb strings.Builder
	if len(e.Roles) > 0 {
		rs := make([]string, len(e.Roles))
		for i, r := range e.Roles {
			rs[i] = string(r)
		}
		sb.WriteString("roles=" + strings.Join(rs, ",") + " ")
	}
	sb.WriteString(e.Key)
	if e.Comment != "" {
		sb.WriteString(" " + e.Comment)
	}
	return sb.String()
}

// ParseLine parses one line of authorized_keys; ok is false for blank, comment and malformed lines, which never match
// anything. A roles= field anywhere but first is malformed (it would otherwise read as a comment on an all-roles line).
func ParseLine(line string) (e Entry, ok bool) {
	f := strings.Fields(line)
	if len(f) == 0 || strings.HasPrefix(f[0], "#") || (len(f) > 1 && strings.HasPrefix(f[1], "roles=")) {
		return Entry{}, false
	}
	if strings.HasPrefix(f[0], "roles=") {
		for _, r := range strings.Split(strings.TrimPrefix(f[0], "roles="), ",") {
			role := Role(r)
			if !role.Valid() {
				return Entry{}, false
			}
			e.Roles = append(e.Roles, role)
		}
		if f = f[1:]; len(e.Roles) == 0 || len(f) == 0 {
			return Entry{}, false
		}
	}
	if _, err := ParsePublic(f[0]); err != nil {
		return Entry{}, false
	}
	e.Key, e.Comment = f[0], strings.Join(f[1:], " ")
	return e, true
}

// Authorized is a bridge's authorized_keys file. It is read on every lookup, so lines added or removed by hand apply
// from the next connection, and Add appends to it when the operator approves a connection request.
type Authorized struct {
	path string
	mu   sync.Mutex
}

// NewAuthorized wraps the file at path (which need not exist yet).
func NewAuthorized(path string) *Authorized { return &Authorized{path: path} }

// Path is the file's path.
func (a *Authorized) Path() string { return a.path }

// Lookup finds what the file grants key: the roles of every line listing it add up (a line without roles= grants
// all), and the first line's comment is kept. A missing file is an empty list.
func (a *Authorized) Lookup(key string) (Entry, bool, error) {
	entries, err := a.read()
	if err != nil {
		return Entry{}, false, err
	}
	var found Entry
	ok := false
	for _, e := range entries {
		if e.Key != key {
			continue
		}
		if !ok {
			found, ok = e, true
			continue
		}
		if found.Roles == nil || e.Roles == nil {
			found.Roles = nil
		} else {
			found.Roles = append(found.Roles, e.Roles...)
		}
	}
	return found, ok, nil
}

func (a *Authorized) read() ([]Entry, error) {
	b, err := os.ReadFile(a.path)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return nil, fmt.Errorf("%s: %w", a.path, err)
	}
	var out []Entry
	for _, line := range strings.Split(string(b), "\n") {
		if e, ok := ParseLine(line); ok {
			out = append(out, e)
		}
	}
	return out, nil
}

// Add appends a line admitting key as role, with the comment sanitized so it can never smuggle a second line in. A
// key the file already admits as role is left as it is; one listed for other roles gets a further line. The file is
// created with mode 0600 if missing.
func (a *Authorized) Add(key string, role Role, comment string) error {
	if _, err := ParsePublic(key); err != nil {
		return err
	}
	if !role.Valid() {
		return fmt.Errorf("auth: bad role %q", role)
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if e, ok, err := a.Lookup(key); err != nil || (ok && e.Allows(role)) {
		return err
	}
	e := Entry{Key: key, Roles: []Role{role}, Comment: SanitizeName(comment)}
	prefix := ""
	if b, err := os.ReadFile(a.path); err == nil && len(b) > 0 && b[len(b)-1] != '\n' {
		prefix = "\n"
	}
	if err := os.MkdirAll(filepath.Dir(a.path), 0o700); err != nil {
		return err
	}
	f, err := os.OpenFile(a.path, os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o600)
	if err != nil {
		return err
	}
	_, err = f.WriteString(prefix + e.String() + "\n")
	if serr := f.Sync(); err == nil {
		err = serr
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}
