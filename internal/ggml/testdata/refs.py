# Remakes the llama.cpp reference logits next to this script (llamacpp*.json, see qwen35_test.go): for each model whose
# file exists it reads the cases (name, tokens, pass) from the committed JSON, decodes the tokens to the prompt text with
# the model's tokenizer, runs llama-debug on it in passes of <pass> tokens with Metal's and CUDA's fusion of ops off,
# checks that llama-debug used exactly the stored token ids, and writes llama.cpp's 32 largest last-position logits,
# best first (ties to the lower id). Default is flash attention on a float16 cache; --old makes the -fa off f32-cache
# references. --dump-full keeps each case's full logits (float32, vocab-sized) as DIR/<file>-<case>.bin. llama-debug
# runs with 4 CPU threads, as the engine's CPU backend does: what ggml-cuda leaves to the CPU (the tiny models'
# attention, whose heads are 32 wide) sums in an order that depends on the thread count when a pass has one row.
#
#   uv run --with tokenizers python3 internal/ggml/testdata/refs.py OUT_DIR [--models DIR] [--bin llama-debug]
#       [--cuda] [--old] [--only 0.8B,tiny,tiny-merged,35B,tiny-wide,qwen4] [--dump-full DIR]
import argparse, array, glob, heapq, json, os, subprocess, sys, tempfile

from tokenizers import Tokenizer

here = os.path.dirname(os.path.abspath(__file__))
MODELS = {  # name: model file, tokenizer, references
    "0.8B": ("Qwen3.5-0.8B-Q4_K_M/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3.5-0.8B-Q4_K_M/tokenizer.json", "llamacpp.json"),
    "tiny": ("tiny-qwen4exp/tiny-qwen4exp.gguf", "Qwen3.5-0.8B-Q4_K_M/tokenizer.json", "llamacpp-tiny-qwen4exp.json"),
    "tiny-merged": ("tiny-qwen4exp-merged/tiny-qwen4exp-merged.gguf", "Qwen3.5-0.8B-Q4_K_M/tokenizer.json",
                    "llamacpp-tiny-qwen4exp-merged.json"),
    "35B": ("Qwen3.5-35B-A3B-Q2_K/Qwen_Qwen3.5-35B-A3B-Q2_K.gguf", "Qwen3.5-35B-A3B-Q2_K/tokenizer.json",
            "llamacpp-35b-a3b.json"),
    "tiny-wide": ("tiny-qwen4exp/tiny-qwen4exp.gguf", "Qwen3.5-0.8B-Q4_K_M/tokenizer.json", "llamacpp-tiny-qwen4exp-wide.json"),
    "qwen4": ("Qwen4-35B-A3B-Q2_K/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf", "Qwen4-35B-A3B-Q2_K/tokenizer-compat/tokenizer.json",
              "llamacpp-qwen4-35b-a3b.json"),
}
# TestIndexerKeys's cases: the tiny model with a budget of 256 positions, where a pick turns on the indexer keys' type
EXTRA = {"tiny-wide": ["--override-kv", "qwen4exp.attention.indexer.top_k=int:256"]}

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--models", default=os.path.join(here, "../../../models"))
ap.add_argument("--bin", default="llama-debug")
ap.add_argument("--cuda", action="store_true")
ap.add_argument("--old", action="store_true")
ap.add_argument("--only", default=",".join(MODELS))
ap.add_argument("--dump-full")
a = ap.parse_args()
suffix = "-cuda" if a.cuda else ""  # the references of a CUDA device have files of their own
os.makedirs(a.out, exist_ok=True)
cache = ["-fa", "off", "-ctk", "f32", "-ctv", "f32"] if a.old else ["-fa", "on", "-ctk", "f16", "-ctv", "f16"]

for name in a.only.split(","):
    gguf_path, tok_path, refs = MODELS[name]
    model = os.path.join(a.models, gguf_path)
    if not os.path.exists(model):
        print(f"{name}: no {model}, skipped", file=sys.stderr)
        continue
    tok = Tokenizer.from_file(os.path.join(a.models, tok_path))
    cases = []
    for c in json.load(open(os.path.join(here, refs))):
        with tempfile.TemporaryDirectory() as d:
            text = tok.decode(c["tokens"], skip_special_tokens=False)
            open(os.path.join(d, "prompt.txt"), "w").write(text)
            cmd = [a.bin, "-m", model, "-f", os.path.join(d, "prompt.txt"), "--no-escape", "--save-logits",
                   "--logits-output-dir", d, *cache, *EXTRA.get(name, []), "-ngl", "99", "-t", "4",
                   "-b", str(max(512, len(c["tokens"]))), "-ub", str(c["pass"])]  # -b: the whole prompt
            r = subprocess.run(cmd, env={**os.environ, "GGML_METAL_FUSION_DISABLE": "1", "GGML_CUDA_DISABLE_FUSION": "1"},
                               capture_output=True, text=True)
            if r.returncode:
                sys.exit(f"{name} {c['name']}: llama-debug failed\n{r.stdout}{r.stderr}")
            ids = list(array.array("i", open(glob.glob(os.path.join(d, "*-tokens.bin"))[0], "rb").read()))
            if ids != c["tokens"]:
                sys.exit(f"{name} {c['name']}: llama-debug tokenized to {ids}, stored {c['tokens']}")
            logits_path = [p for p in glob.glob(os.path.join(d, "*.bin")) if not p.endswith("-tokens.bin")][0]
            logits = array.array("f", open(logits_path, "rb").read())  # last position only, vocab floats
            if a.dump_full:
                os.makedirs(a.dump_full, exist_ok=True)
                open(os.path.join(a.dump_full, f"{refs[:-5]}{suffix}-{c['name']}.bin"), "wb").write(logits.tobytes())
        top = heapq.nsmallest(32, range(len(logits)), key=lambda i: (-logits[i], i))
        cases.append({"name": c["name"], "pass": c["pass"], "tokens": c["tokens"],
                      "top": [[i, round(logits[i], 5)] for i in top]})
        print(f"{name} {c['name']}: top {top[0]} {logits[top[0]]:.5f}", file=sys.stderr)
    with open(os.path.join(a.out, refs[:-5] + suffix + ".json"), "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(c, separators=(",", ":")) for c in cases) + "\n]\n")
