package ggml

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"strings"
	"time"
)

// PageStats counts a chunk's stops after its routers and what they loaded: picks are rows x layers x experts per
// token.
type PageStats struct {
	Passes, Picks, Loads, LoadBytes int64
	Load, Stop                      time.Duration // copying experts to the device; the stops in all, loads included
}

func (s *PageStats) add(p PageStats) {
	s.Passes, s.Picks, s.Loads, s.LoadBytes = s.Passes+p.Passes, s.Picks+p.Picks, s.Loads+p.Loads, s.LoadBytes+p.LoadBytes
	s.Load, s.Stop = s.Load+p.Load, s.Stop+p.Stop
}

// recorder writes a chunk's measurements, for splitnet-moe-research's tools: every router pick to the routes file, and
// a line per pass to the page log.
//
// The routes file starts with "RTD2" and five u16: experts, experts per token, the model's layers, the chunk's first
// layer and the one past its last. Then a record per row and layer: u32 session (the process's count of them), u32
// position, u8 layer, u8 phase (1: the pass's only token of its session, as in decode; 0: one of several, as in
// prefill), and the expert ids as u16, best first. The last layer of a pass that returns logits routes its last row
// only, so the rows before it have no record there.
type recorder struct {
	routes  *bufio.Writer
	pageLog *os.File
	files   []*os.File
	rec     []byte
}

// newRecorder opens the files named (either may be ""). It returns nil when neither is, or the model has no routed
// experts to record.
func newRecorder(routes, pageLog string, experts, used, layers, layer0, layer1 int) (*recorder, error) {
	if routes == "" && pageLog == "" || experts == 0 {
		return nil, nil
	}
	r := &recorder{rec: make([]byte, 10+2*used)}
	open := func(path string) (*os.File, error) {
		if path == "" {
			return nil, nil
		}
		f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
		if err == nil {
			r.files = append(r.files, f)
		}
		return f, err
	}
	f, err := open(routes)
	if err != nil {
		return nil, err
	}
	if f != nil {
		r.routes = bufio.NewWriter(f)
		r.routes.WriteString("RTD2")
		binary.Write(r.routes, binary.LittleEndian, []uint16{uint16(experts), uint16(used), uint16(layers), uint16(layer0), uint16(layer1)})
	}
	if r.pageLog, err = open(pageLog); err != nil {
		r.close()
		return nil, err
	}
	if r.pageLog != nil {
		fmt.Fprintf(r.pageLog, "unix_us,session,pos,rows,layer0,layer1,slots,picks,loads,load_us,stop_us,compute_us\n")
	}
	return r, nil
}

// row records the experts one token picked at one layer.
func (r *recorder) row(session uint64, pos, layer int, decode bool, ids []int32) {
	if r.routes == nil {
		return
	}
	binary.LittleEndian.PutUint32(r.rec, uint32(session))
	binary.LittleEndian.PutUint32(r.rec[4:], uint32(pos))
	r.rec[8], r.rec[9] = byte(layer), 0
	if decode {
		r.rec[9] = 1
	}
	for k, e := range ids {
		binary.LittleEndian.PutUint16(r.rec[10+2*k:], uint16(e))
	}
	r.routes.Write(r.rec)
}

// pass ends a pass: the routes written so far reach the file, and the page log gets the pass's line. slots is the
// mean number of experts per layer on the device.
func (r *recorder) pass(start time.Time, session uint64, pos, rows, layer0, layer1, slots int, st PageStats) {
	if r.routes != nil {
		r.routes.Flush()
	}
	if r.pageLog != nil {
		fmt.Fprintf(r.pageLog, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", start.UnixMicro(), session, pos, rows, layer0, layer1, slots,
			st.Picks, st.Loads, st.Load.Microseconds(), st.Stop.Microseconds(), time.Since(start).Microseconds())
	}
}

func (r *recorder) close() {
	if r.routes != nil {
		r.routes.Flush()
	}
	for _, f := range r.files {
		f.Close()
	}
}

// openPassLog makes the pass log at path with its header; "" is no log.
func openPassLog(path string) (*os.File, error) {
	if path == "" {
		return nil, nil
	}
	f, err := os.Create(path)
	if err == nil {
		_, err = f.WriteString("unix_us,pos,rows,sessions,built,prep_us,compute_us\n")
	}
	return f, err
}

// passLine writes a pass's line of the pass log: when it began, the position its first session was at, its rows, the
// sessions that shared it (each the process's count of them, as in the routes file, with spaces between), whether its
// graph was built (1) or the one before rerun (0), and the microseconds before the computation, which a cache that
// grows and a graph that is built take, and of the computation with its results read back.
func passLine(w io.Writer, start time.Time, pos, rows int, sessions []uint64, built bool, prep, compute time.Duration) {
	b := 0
	if built {
		b = 1
	}
	fmt.Fprintf(w, "%d,%d,%d,%s,%d,%d,%d\n", start.UnixMicro(), pos, rows, strings.Trim(fmt.Sprint(sessions), "[]"), b,
		prep.Microseconds(), compute.Microseconds())
}
