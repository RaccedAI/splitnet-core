// Command consumer hosts one layer range of a GGUF model on this machine's GPU and serves it to a bridge. It dials the
// bridge, which must admit its key (or approve its connection request), and dials again whenever the connection drops.
package main

import (
	"context"
	"flag"
	"log"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"splitmeshai/internal/auth"
	"splitmeshai/internal/consumer"
	"splitmeshai/internal/ggml"
	"splitmeshai/internal/version"
	"splitmeshai/internal/wire"
)

const (
	maxBatch    = 8               // most sessions' steps in one pass
	maxPosCap   = 65536           // default cap on a session's positions
	passTimeout = 5 * time.Minute // an engine pass longer than this has hung the device
	sessionIdle = time.Hour       // the bridge ends sessions itself; this sweep only catches leaks
)

func main() {
	version.ExitIfRequested()
	model := flag.String("model", "", "the model: a .gguf file, any file of a split one, or a dir holding one (a chunk dir written by split or pull included)")
	layers := flag.String("layers", "", "layer range a:b of a full model (default: a chunk file's own range, else every layer)")
	modelID := flag.String("model-id", "", "model id to report (default: a chunk file's own, else the dir's name)")
	bridge := flag.String("bridge", "localhost:7100", "bridge address")
	keyFile := flag.String("key", auth.KeyFile, "this host's key, created if missing; bridge keys are pinned in known_bridges next to it")
	maxSessions := flag.Int("max-sessions", 8, "most sessions it is a stage of at once; one more is refused")
	keepSessions := flag.Int("keep-sessions", 8, "finished sessions whose state it keeps, so that the next turn of their chat "+
		"continues them instead of running the whole conversation again (0: none); they hold GPU memory until a live "+
		"session needs it")
	maxKV := int64(4 << 30)
	flag.Func("max-kv-bytes", "GPU memory all sessions together may hold, e.g. 4GiB or 512MiB (default 4GiB)",
		func(s string) (err error) { maxKV, err = parseSize(s); return err })
	batch := flag.Int("batch", maxBatch, "most sessions whose steps share a GPU pass, a token or with -draft a token and its guesses each (1: no batching)")
	batchWait := flag.Duration("batch-wait", 500*time.Microsecond, "on a consumer that hosts every layer: how long a GPU pass waits for the "+
		"steps of the other sessions that are mid-answer, which follow their last token at once, so that they share it (0: it takes "+
		"the steps that are queued)")
	promptHold := flag.Duration("prompt-hold", 70*time.Millisecond, "how long a GPU pass that carries a part of a prompt may take while "+
		"another session of this consumer is mid-answer, whose next token waits for it: the prompt is then cut into passes that take "+
		"about that long (0: passes as long as the bridge says)")
	promptRows := flag.Int("prompt-rows", 128, "the fewest prompt tokens in a pass that -prompt-hold cuts, however long they take")
	serveFiles := flag.Bool("serve-files", true, "let pull clients download this chunk through the bridge")
	seedOnly := flag.Bool("seed-only", false, "only seed this chunk's files to pull clients through the bridge: load no weights and "+
		"host no sessions (needs no ggml build)")
	direct := flag.Bool("direct", true, "link up with the consumers before and after this one in a session over UDP, so that their "+
		"frames skip the bridge (false: every frame takes the bridge's relay)")
	udp := flag.String("udp", ":0", "-direct: the UDP address of those links (default: any port)")
	natpmp := flag.String("natpmp", "auto", "-direct, behind a NAT: the NAT's address, to ask it for a port mapping over NAT-PMP; "+
		"auto guesses it, off does not ask (links are then made by hole punching)")
	stun := flag.String("stun", "", "-direct: host:port of the bridge's UDP port, when it is not its TCP port's number (a host that maps "+
		"the two apart)")
	o := ggml.Options{}
	flag.IntVar(&o.MaxPos, "max-pos", maxPosCap, "most positions a session may reach (at most the model's context length)")
	flag.Func("gpu-weights", "most GPU memory for the weights, e.g. 15GiB; of each layer's routed experts those that do not fit stay in "+
		"host memory (the mapped model file) and are loaded when a token picks them (default: every weight on the GPU)",
		func(s string) (err error) { o.WeightsMem, err = parseSize(s); return err })
	flag.StringVar(&o.SlotProfile, "slot-profile", "", "-gpu-weights: a layers.csv of the model's expert loads by layer and slot count "+
		"(splitnet-moe-research's routes.py writes it), so that layers that load more keep more experts on the GPU (default: the same number in each)")
	bias := flag.Float64("expert-bias", 0, "-gpu-weights: added to the router's score (log probability) of the experts that are on the GPU, "+
		"e.g. 0.5, so that tokens pick fewer experts that must be loaded; 100 loads none. A token's output then depends on which experts "+
		"were there (default 0: the router's own picks)")
	draft := flag.Int("draft", 0, "tokens to guess after each sampled one, 0 to 7 (default 3 where the model's MTP head, an mtp-*.gguf "+
		"file, or DSpark drafter, a dspark-*.gguf file, is beside the model or -mtp names one, else 0: none; -draft 0 turns these guesses off). The consumer with the output layer "+
		"makes the guesses, with the model's MTP head or DSpark drafter, and sends them on with the token; every consumer then runs them in one pass, of "+
		"which the session keeps the tokens that were right. So every consumer of a session's path needs the flag: it has them keep a pass "+
		"of up to that many rows and one more pending")
	beside := flag.Int("draft-beside", 0, "-draft: the most tokens to guess while other sessions are answered beside this one (default: as "+
		"many as -draft on a CUDA device, else 1; -draft-beside 0: none then). Their steps share its GPU passes and run as many rows as it "+
		"does, so every guess costs each of them a row: little beside what a pass costs on a card, as much as a token of its own on an M1")
	flag.StringVar(&o.MTP, "mtp", "", "-draft, on the consumer with the output layer: the model's MTP head or DSpark drafter, a GGUF file (default: the one "+
		"mtp-*.gguf or dspark-*.gguf file beside the model, as the model's repo names it)")
	lookup := flag.Int("lookup", 0, "tokens to guess after each sampled one, 0 to 7, from the session's own text: where its last tokens "+
		"stood before, in the prompt or the answer, the consumer with the output layer guesses what followed them there, which is right "+
		"for as long as an answer repeats, as an edited function repeats its prompt. After a run of 16 such tokens these guesses go "+
		"instead of the MTP head's, and after a run of 6 where no head guesses. It needs no MTP head, and every consumer of a session's "+
		"path needs the flag, as with -draft: each keeps a pass of the larger of the two and one more pending. While other sessions are "+
		"answered beside this one these guesses are no more than the MTP head's would be (-draft-beside), since every session of a pass "+
		"runs as many rows as the longest window in it, and none without a head (default 7 on a consumer that loads its weights; "+
		"-lookup 0 turns these guesses off, and with -draft 0 beside it a consumer keeps no rows pending)")
	ahead := flag.Int("draft-ahead", 0, "-lookup: windows of further guesses sent behind a token's own, 0 or 1 (default 0: none). After a run of "+
		"16 tokens that stood before, where an answer copies its prompt, the consumer with the output layer then sends a second window of "+
		"guesses right behind the first, without waiting for the first to come round, and the consumers before it run it at once, from a "+
		"copy of the session's state that they go back to when the first window was not right to its end. It pays on a ring, where a "+
		"window is a trip round it. Every consumer of a session's path needs the flag, as with -draft: those before the one with "+
		"the output layer each hold room for that copy, as large as a mark, for every session of such a path")
	flag.BoolVar(&o.Watch, "expert-stats", false, "count every router pick for the web UI's MoE screen also when every routed expert is on "+
		"the GPU: each layer's picks are then read back from it, which costs about as much per token as -gpu-weights' own stops do (with "+
		"-gpu-weights the picks are counted anyway)")
	flag.Parse()
	draftSet, besideSet, lookupSet := false, false, false
	flag.Visit(func(f *flag.Flag) {
		draftSet, besideSet, lookupSet = draftSet || f.Name == "draft", besideSet || f.Name == "draft-beside", lookupSet || f.Name == "lookup"
	})
	if !draftSet {
		*draft = defaultDraft(*model, o.MTP, *seedOnly)
	}
	if !lookupSet {
		*lookup = defaultLookup(*seedOnly)
	}
	var err error
	if o.Layer0, o.Layer1, err = parseLayers(*layers); err != nil {
		log.Fatal(err)
	}
	o.ExpertBias = float32(*bias)
	o.KVBytes = maxKV
	switch {
	case *model == "":
		log.Fatal("-model is required")
	case (o.WeightsMem > 0 || o.Watch) && *seedOnly:
		log.Fatal("-gpu-weights and -expert-stats apply to consumers that load their weights")
	case !(*bias >= 0 && *bias <= 100), (*bias != 0 || o.SlotProfile != "") && o.WeightsMem == 0: // not NaN either
		log.Fatal("-expert-bias takes 0 to 100; it and -slot-profile apply with -gpu-weights")
	case *batch < 1 || *batch > maxBatch, *maxSessions < 1, o.MaxPos < 1, *keepSessions < 0:
		log.Fatalf("-batch takes 1..%d; -max-sessions and -max-pos must be positive, -keep-sessions not negative", maxBatch)
	case *batchWait < 0 || *batchWait > 10*time.Millisecond:
		log.Fatal("-batch-wait takes 0 to 10ms: every pass of several sessions may wait that long")
	case *promptHold < 0 || *promptHold > 10*time.Second || *promptRows < 1 || *promptRows > wire.MaxT:
		log.Fatalf("-prompt-hold takes 0 to 10s, -prompt-rows 1 to %d", wire.MaxT)
	case *seedOnly && !*serveFiles:
		log.Fatal("-seed-only serves the chunk's files, so it takes no -serve-files=false")
	case *draft < 0 || *draft >= ggml.MaxWindow, *draft == 0 && o.MTP != "", *draft > 0 && *seedOnly, *beside < 0:
		log.Fatalf("-draft takes 0 to %d, on a consumer that loads its weights; -mtp goes with it, and -draft-beside is not negative", ggml.MaxWindow-1)
	case *lookup < 0 || *lookup >= ggml.MaxWindow, *lookup > 0 && *seedOnly:
		log.Fatalf("-lookup takes 0 to %d, on a consumer that loads its weights", ggml.MaxWindow-1)
	case *ahead < 0 || *ahead > 1, *ahead > 0 && *lookup == 0:
		log.Fatal("-draft-ahead takes 0 or 1, and goes with -lookup: its windows are of the guesses that one looks up")
	}
	if *draft > 0 && !draftSet {
		log.Printf("-draft %d by default: the model's MTP head or DSpark drafter is beside it (-draft 0 turns its guesses off)", *draft)
	}
	if *lookup > 0 && !lookupSet {
		log.Printf("-lookup %d by default: guesses from a session's own text, where it repeats (-lookup 0 turns them off)", *lookup)
	}
	guesses := max(*draft, *lookup)
	if guesses > 0 {
		o.Window = guesses + 1 // the token and its guesses
	}
	// For measurements (splitnet-moe-research reads the first two files): every router pick, a line per pass with what
	// its routers loaded, a line per pass with its sessions and whether its graph was built, a cap on a pass's tokens,
	// the type of the KV caches, and the tokens of a pass of a session this consumer is the whole path of, whatever its
	// bridge says, which holds a pass to 4096.
	o.Routes, o.PageLog, o.PassLog = os.Getenv("SPLITMESH_ROUTES"), os.Getenv("SPLITMESH_PAGE_LOG"), os.Getenv("SPLITMESH_PASS_LOG")
	o.MaxRows, _ = strconv.Atoi(os.Getenv("SPLITMESH_MAX_ROWS"))
	o.KV = os.Getenv("SPLITMESH_KV")
	ownPass, _ := strconv.Atoi(os.Getenv("SPLITMESH_PASS"))
	lookupMin, _ := strconv.Atoi(os.Getenv("SPLITMESH_LOOKUP_MIN"))   // and how many tokens must have stood before for -lookup to guess,
	lookupSure, _ := strconv.Atoi(os.Getenv("SPLITMESH_LOOKUP_SURE")) // and to guess before the MTP head does

	key, err := auth.LoadKey(*keyFile) // before the model, so a key problem shows at once
	if err != nil {
		log.Fatal(err)
	}
	l, err := load(*model, *modelID, *serveFiles, *seedOnly, *draft > 0, o)
	if err != nil {
		log.Fatal(err)
	}
	if l.maxPos < o.MaxPos { // so a longer context fails here, plainly
		log.Printf("sessions may reach %d positions, the model's context length, not -max-pos %d", l.maxPos, o.MaxPos)
	}
	if l.maxRows > 0 { // a pass holds no more sessions than the experts on the GPU allow
		*batch = min(*batch, l.maxRows)
	}
	if !besideSet { // by the device, which is known once the model is loaded
		if *beside = defaultBeside(device(), *draft); *draft > 0 && l.info.HasHead {
			log.Printf("-draft-beside %d by default on %s: that many guesses at most while other sessions are answered beside one", *beside, device())
		}
	}
	if guesses > 0 && l.window < guesses+1 { // nor more rows
		if l.window == 0 {
			log.Printf("this model keeps no rows pending: -draft %d and -lookup %d are off", *draft, *lookup)
		} else {
			log.Printf("a pass holds %d rows with these experts on the GPU: -draft %d and -lookup %d come to windows of %d rows", l.maxRows, *draft, *lookup, l.window)
		}
	}
	host, _ := os.Hostname()
	l.info.Host = auth.SanitizeName(host)
	cfg := consumer.Config{Engine: l.eng, Info: l.info, Files: l.files, MaxSessions: *maxSessions, KeepSessions: *keepSessions, SessionIdle: sessionIdle,
		MaxPos: l.maxPos, MaxKVBytes: maxKV, Pass: ownPass, MaxBatch: *batch, BatchWait: *batchWait, PassTimeout: passTimeout,
		Window: l.window, Draft: min(*draft, max(l.window-1, 0)), DraftBeside: *beside, Lookup: min(*lookup, max(l.window-1, 0)), LookupMin: lookupMin, LookupSure: lookupSure,
		DraftAhead: *ahead,
		Mix:        l.maxRows == 0, PromptHold: *promptHold, PromptRows: *promptRows,
		OnHang: func(d time.Duration) {
			log.Fatalf("an engine pass has run for %v: the device hangs; exiting, to be restarted", d)
		}}
	if *direct {
		cfg.Direct, cfg.STUN = *udp, *stun
		if cfg.Gateway = *natpmp; cfg.Gateway == "off" {
			cfg.Gateway = ""
		}
	}
	c, err := consumer.New(cfg)
	if err != nil {
		log.Fatal(err)
	}
	what := "hosting"
	if *seedOnly {
		what = "seeding the files of" // nothing loaded: pull clients get them, sessions never come here
	}
	log.Printf("%s layers %s of %d of model %q (embed %v, head %v) for bridge %s",
		what, l.info.Layers, l.info.NLayers, l.info.Model, l.info.HasEmbed, l.info.HasHead, *bridge)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := c.Run(ctx, *bridge, key, auth.KnownBridges(*keyFile)); err != nil {
		log.Fatal(err) // the GPU failed and its state is unknown: exit, to be restarted
	}
}
