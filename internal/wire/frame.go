package wire

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// Kind is what a frame carries.
type Kind uint8

const (
	// KindTokens: T token ids for the first stage, from the home bridge (a prompt) or the head (the sampled token).
	KindTokens Kind = iota
	// KindHidden: the hidden states of T tokens, from one stage to the next.
	KindHidden
	// KindNext: no payload; the head tells the first stage that the passes of the prompt up to its position went
	// through: with one pass under way at a time, that the next may start.
	KindNext
	// KindWarm: no payload and no meaning; sent along a relayed edge, while nothing else waits to go, so that the TCP
	// connections on it stay warm.
	KindWarm
)

const (
	frameVersion = 1
	frameHeader  = 28
	hopLen       = 42
	// MaxHops is the most hop records a frame carries.
	MaxHops = 64
	// MaxTurn is how many turns a frame's Turn tells apart: it counts modulo this.
	MaxTurn = 64
)

// Frame is what pipeline stages hand each other, over a direct link or through the relay, in the same bytes:
//
//	0  u8  version (1)         12 u32 pos: the position of the first row, which orders a session's frames
//	1  u8  kind                16 u32 T: rows
//	2  u8  encoding (Enc...)   20 u32 payload bytes
//	3  u8  flags               24 u16 hop records
//	4  u64 session             26 u16 run (Assign.Run)
//	28 payload, then the hop records
//
// The flags are bit 0, Last; bits 1 to 6, Turn; bit 7, Ahead. Last marks the pass that ends a prompt: the head samples
// after it. Run is the run of the session the frame belongs to; a sender older than runs writes 0, which is a
// session's first. Hops are the records of the stages the pass has been through.
//
// Turn and Ahead are a head's, on a path where it sends windows ahead (Assign.Spec), and every stage copies them from
// the frame it ran to the one it hands on. Turn counts, modulo MaxTurn, the times the head took rows back: a frame of
// the turn after a stage's own says that the rows from its position on never counted, where position alone could not
// tell that frame from a copy of an older one that starts there. Ahead marks a window that the head sent before it
// had the window before it back, on the guess that every row of that one was right. A consumer older than these bits
// drops a frame that sets one, so a head sets them only where every stage of the path says EncSpec.
type Frame struct {
	Kind    Kind
	Enc     uint8
	Last    bool
	Ahead   bool
	Turn    uint8
	Session uint64
	Run     uint16
	Pos, T  int
	Payload []byte
	Hops    []HopRec
}

var le = binary.LittleEndian

// IsWarm reports whether the encoded frame b is a warm frame, which nobody misses when it is dropped.
func IsWarm(b []byte) bool { return len(b) >= frameHeader && Kind(b[1]) == KindWarm }

// Append appends the frame's encoding to b.
func (f *Frame) Append(b []byte) []byte {
	flags := f.Turn % MaxTurn << 1
	if f.Last {
		flags |= 1
	}
	if f.Ahead {
		flags |= 1 << 7
	}
	b = append(b, frameVersion, byte(f.Kind), f.Enc, flags)
	b = le.AppendUint64(b, f.Session)
	b = le.AppendUint32(b, uint32(f.Pos))
	b = le.AppendUint32(b, uint32(f.T))
	b = le.AppendUint32(b, uint32(len(f.Payload)))
	b = le.AppendUint16(b, uint16(len(f.Hops)))
	b = le.AppendUint16(b, f.Run)
	b = append(b, f.Payload...)
	for _, h := range f.Hops {
		var direct uint8
		if h.Direct {
			direct = 1
		}
		b = append(b, h.Stage, direct)
		b = le.AppendUint32(b, h.Pos)
		b = le.AppendUint32(b, h.T)
		b = le.AppendUint32(b, h.In)
		b = le.AppendUint32(b, h.Out)
		b = le.AppendUint64(b, uint64(h.Recv))
		b = le.AppendUint64(b, uint64(h.Start))
		b = le.AppendUint64(b, uint64(h.Send))
	}
	return b
}

// Size is the length of the frame's encoding.
func (f *Frame) Size() int { return frameHeader + len(f.Payload) + hopLen*len(f.Hops) }

// ParseFrame decodes a frame, refusing anything that is not exactly one. The payload aliases b.
func ParseFrame(b []byte) (Frame, error) {
	if len(b) < frameHeader || len(b) > MaxFrame {
		return Frame{}, fmt.Errorf("a frame of %d bytes", len(b))
	}
	if b[0] != frameVersion {
		return Frame{}, fmt.Errorf("frame version %d", b[0])
	}
	f := Frame{Kind: Kind(b[1]), Enc: b[2], Last: b[3]&1 != 0, Turn: b[3] >> 1 % MaxTurn, Ahead: b[3]>>7 != 0, Session: le.Uint64(b[4:]),
		Pos: int(le.Uint32(b[12:])), T: int(le.Uint32(b[16:])), Run: le.Uint16(b[26:])}
	n, hops := int(le.Uint32(b[20:])), int(le.Uint16(b[24:]))
	switch {
	case f.Kind > KindWarm || f.Enc > EncFP4 || f.Enc != EncRaw && f.Kind != KindHidden:
		return Frame{}, errors.New("a frame of an unknown kind or encoding")
	case hops > MaxHops || n != len(b)-frameHeader-hopLen*hops:
		return Frame{}, fmt.Errorf("a frame of %d bytes that claims %d of payload and %d hops", len(b), n, hops)
	case f.T > MaxT && (f.Kind != KindTokens || f.T > MaxTokens): // tokens come a whole prompt at a time
		return Frame{}, fmt.Errorf("a frame of %d rows", f.T)
	}
	f.Payload = b[frameHeader : frameHeader+n : frameHeader+n]
	for h := b[frameHeader+n:]; len(h) > 0; h = h[hopLen:] {
		f.Hops = append(f.Hops, HopRec{Stage: h[0], Direct: h[1] != 0, Pos: le.Uint32(h[2:]), T: le.Uint32(h[6:]), In: le.Uint32(h[10:]),
			Out: le.Uint32(h[14:]), Recv: int64(le.Uint64(h[18:])), Start: int64(le.Uint64(h[26:])), Send: int64(le.Uint64(h[34:]))})
	}
	return f, nil
}

// Tokens encodes token ids as a payload, and Floats hidden states.
func Tokens(ids []int32) []byte {
	b := make([]byte, 4*len(ids))
	for i, id := range ids {
		le.PutUint32(b[4*i:], uint32(id))
	}
	return b
}

func Floats(x []float32) []byte {
	b := make([]byte, 4*len(x))
	for i, v := range x {
		le.PutUint32(b[4*i:], math.Float32bits(v))
	}
	return b
}

// TokensOf decodes a payload of token ids, and FloatsOf one of hidden states; a payload that is not whole values
// loses its tail, which the length checks of their callers catch.
func TokensOf(b []byte) []int32 {
	ids := make([]int32, len(b)/4)
	for i := range ids {
		ids[i] = int32(le.Uint32(b[4*i:]))
	}
	return ids
}

func FloatsOf(b []byte) []float32 {
	x := make([]float32, len(b)/4)
	for i := range x {
		x[i] = math.Float32frombits(le.Uint32(b[4*i:]))
	}
	return x
}
