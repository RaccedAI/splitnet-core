// split cuts a GGUF model into self-contained per-chunk directories: the config and tokenizer files plus model.gguf,
// a GGUF file of one layer range, in chunk1, chunk2, ... below -out (numbered from 1, like `pull -chunk`). A consumer
// started on one of them (or `pull -bridge` for the chunk) needs nothing else.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"syscall"

	"splitmeshai/internal/version"
)

func main() {
	version.ExitIfRequested()
	var cfg config
	flag.StringVar(&cfg.Model, "model", "", "source model: a .gguf file, or the dir holding it (required)")
	flag.StringVar(&cfg.Out, "out", "chunks", "output dir (chunk1, chunk2, ...)")
	flag.IntVar(&cfg.N, "n", 3, "number of equal chunks")
	flag.StringVar(&cfg.Ranges, "ranges", "", "explicit layer ranges that tile the model, in order, e.g. 0:8,8:16,16:24 (overrides -n)")
	flag.StringVar(&cfg.ID, "model-id", "", "model id written into the chunks (default: named after the model dir)")
	flag.BoolVar(&cfg.Check, "check", false, "plan the ranges and refuse any the model cannot give, without writing chunks")
	flag.Usage = func() {
		fmt.Fprintln(flag.CommandLine.Output(), "usage: split -model dir|file.gguf [-out chunks] [-n 3 | -ranges 0:8,8:16,16:24] [-model-id id] [-check]")
		flag.PrintDefaults()
	}
	flag.Parse()
	if flag.NArg() != 0 {
		flag.Usage()
		os.Exit(2)
	}
	log.SetFlags(0)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	context.AfterFunc(ctx, stop) // a second Ctrl-C ends the process at once
	if err := run(ctx, os.Stderr, cfg); err != nil {
		log.Fatal(err)
	}
}
