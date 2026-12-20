//go:build !ggml

package main

import (
	"errors"

	"splitmeshai/internal/consumer"
	"splitmeshai/internal/ggml"
)

// device names the device the engine runs on: none in this build.
func device() string { return "" }

func loadEngine(string, int, ggml.Options) (consumer.Engine, int, int, int, error) {
	return nil, 0, 0, 0, errors.New("running a model needs a consumer built with -tags ggml (TAGS=ggml ./build.sh), with ggml where pkg-config finds it; -seed-only does not")
}
