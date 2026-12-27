// pull downloads a model into a local dir: a public Hugging Face repo or some files of one ("pull owner/repo
// [file...]"), one layer range of a GGUF model there, cut out of its files as they are fetched ("pull -layers a:b
// owner/repo [file...]"), or one chunk of a model from a consumer that serves it, through a bridge ("pull -bridge
// host:port -model ID -chunk N"). Every whole file is checked against the size and hash its source lists, and a rerun
// resumes a cut-off download and skips the files in place.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/hub"
	"splitmeshai/internal/version"
)

const usage = `usage: pull [-rev rev] [-out dir] owner/repo [file...]
       pull -layers a:b|i/n [-rev rev] [-model-id ID] [-out dir] owner/repo [file...]
       pull -bridge host:port -list
       pull -bridge host:port -model ID -chunk N [-out dir]

owner/repo is a public Hugging Face repo. Without files it is downloaded whole; with them, only the files of those
names or patterns ('*Q4_K_M*.gguf'), since a GGUF repo holds every quantization. A model dir takes two pulls into one
-out: the .gguf, and the config.json, tokenizer.json, tokenizer_config.json and chat_template.jinja of the repo it
was made from (Qwen4 keeps the tokenizer and template in tokenizer-compat/). With -layers, the GGUF model among the files (one .gguf, or the files of one split model) is not
downloaded: only the bytes of layers [a,b), or of chunk i of n equal ones as split -n cuts them, are fetched and
written as model.gguf, the chunk file split would cut, which a consumer hosts as it is. No hash covers a part of a
file, so those bytes are vouched for by TLS and the Hub alone. -rev names the Hugging Face revision (default main);
every machine of a deployment must pass the same -rev. With -bridge, -list shows the models the bridge hosts
with their chunk numbers; -model and -chunk download that chunk (counted from 1, in layer order) from a consumer that
serves it, through the bridge.

`

// config is what the command line asks for: Repo for a Hugging Face pull, Bridge for the other two forms.
type config struct {
	Repo   string        // owner/repo on Hugging Face
	Files  []string      // names or patterns of its files to pull; none: all of them
	Layers hub.Layers    // the layer range to cut out of the repo's GGUF model; zero: the files as they are
	ID     string        // the model id that chunk carries; empty: the model file's name
	Bridge string        // host:port of a bridge
	List   bool          // list what the bridge hosts instead of pulling
	Model  string        // id of the model whose chunk to pull
	Chunk  int           // number of that chunk, from 1
	Out    string        // output dir
	Rev    string        // Hugging Face revision; empty or main: main
	Key    string        // this host's key file
	Wait   time.Duration // how long the bridge may take to admit the key
}

func main() {
	version.ExitIfRequested()
	cfg, err := parse(os.Args[1:], os.Stderr)
	switch {
	case errors.Is(err, flag.ErrHelp):
		return
	case err != nil:
		os.Exit(2)
	}
	log.SetFlags(0)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	context.AfterFunc(ctx, stop) // a second Ctrl-C ends the process at once
	if err := run(ctx, cfg, os.Stdout, os.Stderr); err != nil {
		log.Fatal(hub.Plain(err.Error())) // the message may carry text a peer sent
	}
}

// parse reads the command line args (without the program name); problems and usage go to errOut.
func parse(args []string, errOut io.Writer) (config, error) {
	var cfg config
	fs := flag.NewFlagSet("pull", flag.ContinueOnError)
	fs.SetOutput(errOut)
	fs.StringVar(&cfg.Out, "out", "", "output dir (default models/<repo name>, with -layers models/<repo name>-layers<a>-<b> or -chunk<i>of<n>,\nwith -bridge models/<model>-chunk<N>)")
	fs.Func("layers", "fetch only this layer range of the repo's GGUF model, as the chunk file model.gguf: a:b for layers [a,b),\nor i/n for chunk i (from 1) of n equal ones", func(s string) (err error) {
		cfg.Layers, err = hub.ParseLayers(s)
		return err
	})
	fs.StringVar(&cfg.ID, "model-id", "", "with -layers: the model id the chunk carries, which its consumer reports (default: the model file's name)")
	fs.StringVar(&cfg.Rev, "rev", "", "Hugging Face revision to pin (default main); every machine of a deployment must use the same one")
	fs.StringVar(&cfg.Bridge, "bridge", "", "host:port of a bridge: pull through it, from a consumer, instead of from Hugging Face")
	fs.BoolVar(&cfg.List, "list", false, "with -bridge: list its models with their chunk numbers, layer ranges and consumers")
	fs.StringVar(&cfg.Model, "model", "", "with -bridge: id of the model to pull a chunk of")
	fs.IntVar(&cfg.Chunk, "chunk", 0, "with -bridge: number of the chunk to pull, counted from 1 in layer order (see -list)")
	fs.StringVar(&cfg.Key, "key", auth.KeyFile, "with -bridge: this host's key, which the bridge must admit")
	fs.DurationVar(&cfg.Wait, "wait", 5*time.Minute, "with -bridge: how long to wait for the bridge to admit this key")
	fs.Usage = func() {
		fmt.Fprint(errOut, usage)
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return config{}, err
	}
	if err := cfg.resolve(fs.Args()); err != nil {
		fmt.Fprintf(errOut, "pull: %v\n", err)
		fs.Usage()
		return config{}, err
	}
	return cfg, nil
}

// resolve checks the flags and the remaining arguments against each other, takes the repo and the files to pull from
// them and fills in the default output dir.
func (c *config) resolve(args []string) error {
	cut := c.Layers != hub.Layers{}
	if c.Bridge == "" {
		if c.List || c.Model != "" || c.Chunk != 0 {
			return errors.New("-list, -model and -chunk need -bridge")
		}
		if c.Rev == "" {
			c.Rev = "main"
		}
		if c.ID != "" && !cut {
			return errors.New("-model-id needs -layers")
		}
		if len(args) == 0 {
			return errors.New("want owner/repo")
		}
		owner, name, ok := strings.Cut(args[0], "/")
		if !ok || !pathElem(owner) || !pathElem(name) || strings.Contains(name, "/") {
			return fmt.Errorf("%q is not owner/repo", args[0])
		}
		c.Repo, c.Files = args[0], append([]string(nil), args[1:]...) // nil when there are none
		switch {
		case c.Out != "":
		case c.Layers.Of > 0: // each range its own dir: they all hold a model.gguf
			c.Out = filepath.Join("models", fmt.Sprintf("%s-chunk%dof%d", name, c.Layers.Chunk, c.Layers.Of))
		case cut:
			c.Out = filepath.Join("models", fmt.Sprintf("%s-layers%d-%d", name, c.Layers.L0, c.Layers.L1))
		default:
			c.Out = filepath.Join("models", name)
		}
		return nil
	}
	if cut || c.ID != "" || c.Rev != "" {
		return errors.New("-layers, -model-id and -rev are for a Hugging Face repo, not with -bridge")
	}
	if len(args) != 0 {
		return fmt.Errorf("unexpected argument %q with -bridge", args[0])
	}
	_, port, err := net.SplitHostPort(c.Bridge)
	if err != nil {
		return fmt.Errorf("-bridge: %w", err)
	}
	if n, err := strconv.ParseUint(port, 10, 16); err != nil || n == 0 {
		return fmt.Errorf("-bridge: port %q is not a number from 1 to 65535", port)
	}
	if c.Wait <= 0 {
		return errors.New("-wait must be positive")
	}
	if c.List {
		if c.Model != "" || c.Chunk != 0 || c.Out != "" {
			return errors.New("-list takes no -model, -chunk or -out")
		}
		return nil
	}
	if c.Model == "" || c.Chunk < 1 {
		return errors.New("-bridge needs -list, or -model and -chunk (counted from 1)")
	}
	if c.Out == "" {
		c.Out = filepath.Join("models", fmt.Sprintf("%s-chunk%d", auth.SanitizeName(c.Model), c.Chunk))
	}
	return nil
}

// pathElem reports whether s can be one element of a repo's path: not empty, and neither "." nor "..", which would
// leave models/ for the default output dir and collapse the Hub URL.
func pathElem(s string) bool { return s != "" && s != "." && s != ".." }
