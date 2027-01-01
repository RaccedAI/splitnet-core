//go:build ggml

// Package ggml runs a layer range of a GGUF model on the device ggml picks (Metal, CUDA, else the CPU): Go builds
// each pass's graph from ggml's ops, and ggml brings the kernels and every quantization format GGUF files use. It
// runs qwen35 (Qwen3.5 dense), qwen35moe, qwen4exp (Qwen3.8-Flash-Next, Qwen4-35B-A3B), inkling2 and inkling2_loop, following llama.cpp's
// src/models graphs, and computes them as llama.cpp does, through ggml's scheduler, which lets the backend reorder and
// fuse ops. Build with -tags ggml; cgo finds ggml through pkg-config (Homebrew's ggml on macOS, a CMake install with
// -DGGML_CUDA=ON on Linux).
package ggml

/*
#cgo pkg-config: ggml
#cgo LDFLAGS: -lggml-base
#include "cgo.h"
*/
import "C"

import (
	"errors"
	"log"
	"sync"
)

type tensor = *C.struct_ggml_tensor

// ErrDevice wraps a failed graph computation: the device state is unknown afterwards, so the process should exit.
var ErrDevice = errors.New("ggml: device error")

var (
	once    sync.Once
	backend C.ggml_backend_t
	cpu     C.ggml_backend_t // the scheduler's fallback, nil when backend is the CPU
	initErr error
)

func initBackend() error {
	once.Do(func() {
		C.ggml_backend_load_all()
		if backend = C.ggml_backend_init_best(); backend == nil {
			initErr = errors.New("ggml: no usable backend")
			return
		}
		if C.ggml_backend_dev_type(C.ggml_backend_get_device(backend)) != C.GGML_BACKEND_DEVICE_TYPE_CPU {
			if cpu = C.ggml_backend_init_by_type(C.GGML_BACKEND_DEVICE_TYPE_CPU, nil); cpu == nil {
				initErr = errors.New("ggml: no CPU backend")
				return
			}
		}
		log.Printf("ggml: %s (%s)", Device(), C.GoString(C.ggml_backend_dev_description(C.ggml_backend_get_device(backend))))
	})
	return initErr
}

// Device names the backend ggml picked, such as MTL0 or CUDA0 ("" before the first Load).
func Device() string {
	if backend == nil {
		return ""
	}
	return C.GoString(C.ggml_backend_name(backend))
}

// cstr is a C copy of s that lives as long as the process: the names it is used for are few and reused.
var cstrs sync.Map

func cstr(s string) *C.char {
	if p, ok := cstrs.Load(s); ok {
		return p.(*C.char)
	}
	p, _ := cstrs.LoadOrStore(s, C.CString(s))
	return p.(*C.char)
}

func i64(n int) C.int64_t { return C.int64_t(n) }
