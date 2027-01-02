package ggml

// Options are what Load takes besides the model's path. This file builds without ggml, so a consumer that only seeds
// files can name them too.
type Options struct {
	Layer0, Layer1 int // the layer range; negative bounds mean every layer the files hold
	MaxPos         int // most positions a session may reach; the model's context length if that is less
	// KVBytes is the device memory the caches of all the chunk's sessions may take together (0: no limit): their pool
	// has room to spare as it grows, but not past it, and goes past it only as far as the caches themselves do.
	KVBytes int64

	// WeightsMem is the most device memory the weights may take; 0 puts every weight on the device. Of each layer's
	// routed experts only as many as fit are then on the device, and the others are copied there from the mapped files
	// when a token picks them (paging.go).
	WeightsMem int64
	// SlotProfile, with paged experts, is a layers.csv of loads per token by layer and slot count, as
	// splitnet-moe-research's routes.py writes it from recorded picks: layers that load more get more of the slots.
	// "" gives every layer the same number.
	SlotProfile string
	// ExpertBias, with paged experts, is added to the router's score (the log probability) of the experts that are on
	// the device, so that tokens pick fewer experts that must be loaded. A token's logits then depend on which
	// experts were there, so on the passes before it.
	ExpertBias float32

	// Watch has the passes of a chunk with routed experts stop after each layer's routing even when every expert is on
	// the device, so that the picks are counted (Chunk.MoE). A stop reads the picks back from the device, which costs
	// about as much per token as the paging's own stops do; a chunk with paged experts stops and counts anyway.
	Watch bool

	// For measurements: MaxRows caps the tokens of a pass (0: no cap), so that chunks with and without paging can run
	// passes of one length, which the kernels' rounding depends on; Routes names a file that gets every pick of every
	// pass, and PageLog one that gets a line per pass ("" for none). Both make the passes of a chunk with routed experts
	// stop after each layer's routing, as Watch does. PassLog names a file that gets a line per pass of any chunk at no
	// such cost: when, at which position, how many rows, of which sessions, whether its graph was built, and how long.
	MaxRows         int
	Routes, PageLog string
	PassLog         string
	// KV is the type of a session's key and value caches: "" for float16, llama.cpp's default too. "q8_0", 8 bits a
	// value, is for measurements: on CUDA only float16 caches get the kernel that reads a token's picked rows alone.
	KV string

	// Window is how many rows a pass may leave pending (Step.Window), 2 to MaxWindow: the token a head sampled and
	// its drafts of the tokens after it, of which a later pass keeps as many as were right (Session.Rollback). 0, the
	// default, keeps none pending, and the chunk builds the graphs of one that never heard of windows.
	Window int
	// MTP names the model's drafter: a qwen4exp MTP head (mtp-*.gguf) or an Inkling-2 DSpark sidecar (dspark-*.gguf).
	// A chunk with the output layer and a Window drafts with it (Chunk.Draft). "" loads none.
	MTP string
	// Taps are the DSpark visit IDs this chunk captures and, on a hop, carries beside the packed residual. Empty: none.
	Taps []int
}

// MaxWindow is the most rows a window holds: ggml keeps the experts' matmul on its kernel for single rows up to it.
const MaxWindow = 8
