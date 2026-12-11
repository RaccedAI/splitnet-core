package ggml

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// The routes file must stay what splitnet-moe-research's routes.py reads: "RTD2", five u16, then records of u32
// session, u32 position, u8 layer, u8 phase and the expert ids as u16.
func TestRecorder(t *testing.T) {
	dir := t.TempDir()
	routes, pageLog := filepath.Join(dir, "r.rtd"), filepath.Join(dir, "pages.csv")
	if r, err := newRecorder("", "", 8, 2, 4, 0, 4); r != nil || err != nil {
		t.Fatalf("no files asked for: %v, %v", r, err)
	}
	if r, err := newRecorder(routes, pageLog, 0, 0, 4, 0, 4); r != nil || err != nil {
		t.Fatalf("a model without routed experts: %v, %v", r, err)
	}
	r, err := newRecorder(routes, pageLog, 512, 3, 48, 12, 24)
	if err != nil {
		t.Fatal(err)
	}
	r.row(7, 100, 13, true, []int32{500, 1, 256})
	r.row(8, 0, 23, false, []int32{2, 3, 4})
	start := time.Now()
	r.pass(start, 7, 100, 1, 12, 24, 371, PageStats{Passes: 1, Picks: 6, Loads: 2, Load: 1500 * time.Microsecond, Stop: 2 * time.Millisecond})
	r.close()

	var want bytes.Buffer
	want.WriteString("RTD2")
	binary.Write(&want, binary.LittleEndian, []uint16{512, 3, 48, 12, 24})
	binary.Write(&want, binary.LittleEndian, struct {
		S, P  uint32
		L, Ph uint8
		E     [3]uint16
	}{7, 100, 13, 1, [3]uint16{500, 1, 256}})
	binary.Write(&want, binary.LittleEndian, struct {
		S, P  uint32
		L, Ph uint8
		E     [3]uint16
	}{8, 0, 23, 0, [3]uint16{2, 3, 4}})
	if got, _ := os.ReadFile(routes); !bytes.Equal(got, want.Bytes()) {
		t.Errorf("routes file:\n got %v\nwant %v", got, want.Bytes())
	}
	got, _ := os.ReadFile(pageLog)
	lines := strings.Split(strings.TrimSpace(string(got)), "\n")
	if len(lines) != 2 || lines[0] != "unix_us,session,pos,rows,layer0,layer1,slots,picks,loads,load_us,stop_us,compute_us" ||
		!strings.Contains(lines[1], ",7,100,1,12,24,371,6,2,1500,2000,") {
		t.Errorf("page log:\n%s", got)
	}
	if _, err := newRecorder(filepath.Join(dir, "none", "r.rtd"), "", 8, 2, 4, 0, 4); err == nil {
		t.Error("a routes file that cannot be made: want an error")
	}
}

// The pass log's line, pinned for whoever reads the file.
func TestPassLine(t *testing.T) {
	var b strings.Builder
	passLine(&b, time.UnixMicro(1796900000000123), 4096, 3, []uint64{4, 9, 7}, true, 1500*time.Microsecond, 7*time.Millisecond)
	passLine(&b, time.UnixMicro(1796900000009000), 4097, 1, []uint64{4}, false, 0, 7*time.Millisecond)
	if want := "1796900000000123,4096,3,4 9 7,1,1500,7000\n1796900000009000,4097,1,4,0,0,7000\n"; b.String() != want {
		t.Errorf("pass log lines:\n%s", b.String())
	}
	dir := t.TempDir()
	if f, err := openPassLog(""); f != nil || err != nil {
		t.Errorf("no file asked for: %v, %v", f, err)
	}
	f, err := openPassLog(filepath.Join(dir, "passes.csv"))
	if err != nil {
		t.Fatal(err)
	}
	f.Close()
	if got, _ := os.ReadFile(filepath.Join(dir, "passes.csv")); string(got) != "unix_us,pos,rows,sessions,built,prep_us,compute_us\n" {
		t.Errorf("the header: %q", got)
	}
	if _, err := openPassLog(filepath.Join(dir, "none", "passes.csv")); err == nil {
		t.Error("a pass log that cannot be made: want an error")
	}
}
