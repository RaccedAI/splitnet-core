// Package gguftest makes a small GGUF model for tests that need one without a download: random weights under the
// tensor names and metadata keys this repo's reader goes by, as one file or as the files of a split model.
package gguftest

import (
	"encoding/binary"
	"fmt"
	"math/rand"
)

const (
	Vocab  = 256 // rows of the token embedding
	Hidden = 256 // floats per token: a layer is 0.8 MB

	align  = 32
	tokens = 40000 // strings of the tokenizer's vocabulary: as in a real model, most of the header, over a megabyte
)

var le = binary.LittleEndian

type tensor struct {
	name string
	dims []uint64
	data []byte
}

// Model is a random qwen35 model of the given layers, as its files by name: name.gguf, or, with shards over 1, the
// files name-00001-of-0000N.gguf of a split model, the first of which holds the metadata. Each layer has two matrices
// and a vector that needs padding; the token embedding comes first and an untied head last, and the last tensor of
// each file is left unpadded. The same arguments give the same bytes.
func Model(name string, layers, shards int) map[string][]byte {
	rnd := rand.New(rand.NewSource(int64(layers)))
	var ts []tensor
	add := func(name string, dims ...uint64) {
		n := 4 // float32
		for _, d := range dims {
			n *= int(d)
		}
		data := make([]byte, n)
		rnd.Read(data)
		ts = append(ts, tensor{name, dims, data})
	}
	add("token_embd.weight", Hidden, Vocab)
	for i := range layers {
		add(fmt.Sprintf("blk.%d.attn_q.weight", i), Hidden, Hidden)
		add(fmt.Sprintf("blk.%d.ffn_norm.weight", i), Hidden-1)
		add(fmt.Sprintf("blk.%d.ffn_up.weight", i), Hidden, 2*Hidden)
	}
	add("output_norm.weight", Hidden-1)
	add("output.weight", Hidden, Vocab)

	vocab := le.AppendUint64(le.AppendUint32(nil, 8), tokens) // an array of strings
	for i := range tokens {
		vocab = str(vocab, fmt.Sprintf("token-%06d-of-the-vocabulary", i))
	}
	meta := [][]byte{
		kv("general.architecture", 8, str(nil, "qwen35")),
		kv("qwen35.block_count", 4, le.AppendUint32(nil, uint32(layers))),
		kv("qwen35.embedding_length", 4, le.AppendUint32(nil, Hidden)),
		kv("qwen35.context_length", 4, le.AppendUint32(nil, 4096)),
		kv("tokenizer.ggml.tokens", 9, vocab),
	}
	if shards <= 1 {
		return map[string][]byte{name + ".gguf": file(meta, ts)}
	}
	files := map[string][]byte{}
	for i := range shards {
		kvs := [][]byte{
			kv("split.no", 2, le.AppendUint16(nil, uint16(i))),
			kv("split.count", 2, le.AppendUint16(nil, uint16(shards))),
			kv("split.tensors.count", 5, le.AppendUint32(nil, uint32(len(ts)))),
		}
		if i == 0 {
			kvs = append(meta, kvs...)
		}
		part := ts[i*len(ts)/shards : (i+1)*len(ts)/shards]
		files[fmt.Sprintf("%s-%05d-of-%05d.gguf", name, i+1, shards)] = file(kvs, part)
	}
	return files
}

// file is a GGUF file (version 3) of the metadata entries kvs and the tensors ts.
func file(kvs [][]byte, ts []tensor) []byte {
	b := le.AppendUint64(le.AppendUint64(le.AppendUint32([]byte("GGUF"), 3), uint64(len(ts))), uint64(len(kvs)))
	for _, e := range kvs {
		b = append(b, e...)
	}
	off := 0
	for _, t := range ts {
		b = le.AppendUint32(str(b, t.name), uint32(len(t.dims)))
		for _, d := range t.dims {
			b = le.AppendUint64(b, d)
		}
		b = le.AppendUint64(le.AppendUint32(b, 0), uint64(off)) // type 0: float32
		off = pad(off + len(t.data))
	}
	b = append(b, make([]byte, pad(len(b))-len(b))...)
	for i, t := range ts {
		b = append(b, t.data...)
		if i < len(ts)-1 {
			b = append(b, make([]byte, pad(len(b))-len(b))...)
		}
	}
	return b
}

func pad(n int) int { return (n + align - 1) / align * align }

func str(b []byte, s string) []byte { return append(le.AppendUint64(b, uint64(len(s))), s...) }

// kv is a metadata entry: its key, its value type and its value as stored.
func kv(key string, typ uint32, val []byte) []byte {
	return append(le.AppendUint32(str(nil, key), typ), val...)
}
