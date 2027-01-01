# Remakes the llama.cpp reference logits next to this script (llamacpp*.json, see models_test.go): for each model whose
# file exists it reads the cases (name, tokens, pass) from the committed JSON, decodes the tokens to the prompt text with
# the model's tokenizer, runs llama-debug on it in passes of <pass> tokens with Metal's and CUDA's fusion of ops off,
# checks that llama-debug used exactly the stored token ids, and writes llama.cpp's 32 largest last-position logits,
# best first (ties to the lower id). Default is flash attention on a float16 cache; --old makes the -fa off f32-cache
# references. --dump-full keeps each case's full logits (float32, vocab-sized) as DIR/<file>-<case>.bin. llama-debug
# runs with 4 CPU threads, as the engine's CPU backend does: what ggml-cuda leaves to the CPU (the tiny models'
# attention, whose heads are 32 wide) sums in an order that depends on the thread count when a pass has one row.
#
#   uv run --with 'tokenizers<1' python3 internal/ggml/testdata/refs.py OUT_DIR [--models DIR] [--bin llama-debug]
#       [--cuda] [--cpu] [--old] [--only 0.8B,tiny,tiny-merged,35B,tiny-wide,qwen4,tiny-inkling2,tiny-inkling2-loop] [--dump-full DIR]
# --cpu runs llama-debug on the CPU (-ngl 0) without weight repacking (--no-repack) and writes *-cpu.json.
# Those references must use the ggml the engine links, built with GGML_NATIVE=OFF: llama.cpp's own ggml differs and
# moves batched CPU logits. Put that library first on the loader path, ahead of llama.cpp's.
#
# The MTP heads' references (llamacpp*-mtp.json, see mtp_test.go) are made only when --only names them (tiny-mtp,
# tiny-merged-mtp, qwen4-mtp, flash-mtp), with llama-speculative-simple from beside --bin: for each case (name, tokens, pass, n)
# it runs the prompt with the model's MTP head as its draft, three drafts a round, greedy, for n tokens, and keeps what
# its log says of every round: the three likeliest tokens of each draft with their probabilities among the ten
# likeliest, how many drafts the model kept, and the token it sampled after them. It runs for 8 tokens more than n and
# keeps the rounds that start before n: in the last ones llama.cpp runs fewer drafts than it logs.
import argparse, array, glob, heapq, json, os, re, subprocess, sys, tempfile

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
    "tiny-inkling2": ("tiny-inkling2/tiny-inkling2.gguf", "tiny-inkling2/tokenizer.json", "llamacpp-tiny-inkling2.json"),
    "tiny-inkling2-loop": ("tiny-inkling2-loop/tiny-inkling2-loop.gguf", "tiny-inkling2-loop/tokenizer.json",
                           "llamacpp-tiny-inkling2-loop.json"),
}
# TestIndexerKeys's cases: the tiny model with a budget of 256 positions, where a pick turns on the indexer keys' type
EXTRA = {"tiny-wide": ["--override-kv", "qwen4exp.attention.indexer.top_k=int:256"]}
MTP = {  # name: model file, its MTP head, tokenizer, references
    "tiny-mtp": ("tiny-qwen4exp/tiny-qwen4exp.gguf", "tiny-qwen4exp/mtp-tiny-qwen4exp.gguf", "Qwen3.5-0.8B-Q4_K_M/tokenizer.json",
                 "llamacpp-tiny-qwen4exp-mtp.json"),
    "tiny-merged-mtp": ("tiny-qwen4exp-merged/tiny-qwen4exp-merged.gguf", "tiny-qwen4exp-merged/mtp-tiny-qwen4exp-merged.gguf",
                        "Qwen3.5-0.8B-Q4_K_M/tokenizer.json", "llamacpp-tiny-qwen4exp-merged-mtp.json"),
    "qwen4-mtp": ("Qwen4-35B-A3B-Q2_K/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf", "Qwen4-35B-A3B-Q2_K/mtp-Qwen4-35B-A3B-Q4_0.gguf",
                  "Qwen4-35B-A3B-Q2_K/tokenizer-compat/tokenizer.json", "llamacpp-qwen4-35b-a3b-mtp.json"),
    "flash-mtp": ("Qwen3.8-Flash-Next-Q4_K_M/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00004.gguf",
                  "Qwen3.8-Flash-Next-Q4_K_M/mtp-Qwen3.8-Flash-Next-Q4_0.gguf", "Qwen3.8-Flash-Next-Q4_K_M/tokenizer.json",
                  "llamacpp-flash-next-mtp.json"),
}

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--models", default=os.path.join(here, "../../../models"))
ap.add_argument("--bin", default="llama-debug")
ap.add_argument("--cuda", action="store_true")
ap.add_argument("--cpu", action="store_true")  # llama.cpp on the CPU: -ngl 0, files ending in -cpu.json
ap.add_argument("--old", action="store_true")
ap.add_argument("--only", default=",".join(MODELS))
ap.add_argument("--dump-full")
a = ap.parse_args()
if a.cuda and a.cpu:
    sys.exit("refs.py: --cuda and --cpu are different devices")
suffix = "-cuda" if a.cuda else "-cpu" if a.cpu else ""  # a device's references have files of their own
ngl = "0" if a.cpu else "99"
# The engine loads weights as the file stores them. llama.cpp repacks CPU weights by default, which moves
# Qwen3.5-0.8B logits by a few tenths, so CPU references are made without that repack.
repack = ["--no-repack"] if a.cpu else []
os.makedirs(a.out, exist_ok=True)
cache = ["-fa", "off", "-ctk", "f32", "-ctv", "f32"] if a.old else ["-fa", "on", "-ctk", "f16", "-ctv", "f16"]

fusion_off = {**os.environ, "GGML_METAL_FUSION_DISABLE": "1", "GGML_CUDA_DISABLE_FUSION": "1"}


def prompt_file(d, text):
    """The prompt as a file for -f, which drops one newline from the end of what it reads: a text that ends in one gets
    one more. Without it llama.cpp runs a prompt that ends in two newlines with one, and as many tokens."""
    path = os.path.join(d, "prompt.txt")
    open(path, "w").write(text + "\n" * text.endswith("\n"))
    return path

CAND = re.compile(r"draft candidate\s+(\d+), pos\s+(\d+):\s+(\d+) \(\s*([\d.]+)\)")
DONE = re.compile(r"accepted (\d+)/(\d+) draft tokens, the last target token is: \((\d+)\)")


def mtp_refs(name):
    """Remakes the references of an MTP head: each case's rounds, read from llama-speculative-simple's log."""
    gguf_path, mtp_path, tok_path, refs = MTP[name]
    model, head = os.path.join(a.models, gguf_path), os.path.join(a.models, mtp_path)
    if not os.path.exists(model) or not os.path.exists(head):
        print(f"{name}: no {model} or no {head}, skipped", file=sys.stderr)
        return
    tok = Tokenizer.from_file(os.path.join(a.models, tok_path))
    cases = []
    for c in json.load(open(os.path.join(here, refs))):
        text = tok.decode(c["tokens"], skip_special_tokens=False)
        if tok.encode(text, add_special_tokens=False).ids != c["tokens"]:  # its log shows only how many tokens it read
            sys.exit(f"{name} {c['name']}: the prompt's text does not encode back to its tokens")
        with tempfile.TemporaryDirectory() as d:
            cmd = [os.path.join(os.path.dirname(a.bin), "llama-speculative-simple"), "-m", model, "-md", head, "--spec-type", "draft-mtp",
                   "--spec-draft-n-max", "3", "-f", prompt_file(d, text), "--no-escape", "-n", str(c["n"] + 8), "--temp", "0",
                   *cache, *repack, "-ngl", ngl, "-t", "4", "-b", str(max(512, len(c["tokens"]))), "-ub", str(c["pass"]), "-lv", "5",
                   *os.environ.get("REFS_EXTRA", "").split()]  # more of its arguments, for a model that fills its card
            r = subprocess.run(cmd, env=fusion_off, capture_output=True, text=True, errors="replace")
        if r.returncode:
            sys.exit(f"{name} {c['name']}: llama-speculative-simple failed\n{r.stderr[-4000:]}")
        rounds, drafts = [], []
        for line in r.stderr.splitlines():
            if m := CAND.search(line):
                k, step, tid, p = int(m[1]), int(m[2]), int(m[3]), float(m[4])
                if step == len(drafts):
                    drafts.append([])
                if len(drafts[step]) == k:
                    drafts[step].append([tid, p])
            elif m := DONE.search(line):
                rounds.append({"drafts": drafts, "accepted": int(m[1]), "token": int(m[3])})
                drafts = []
        hist = re.search(r"hist size = (\d+), call_count = 1,", r.stderr)
        if not rounds or not hist or int(hist[1]) != len(c["tokens"]) - 1:  # it drafts after all but the prompt's last token
            sys.exit(f"{name} {c['name']}: {len(rounds)} rounds in the log, after {hist and hist[1]} of {len(c['tokens'])} tokens")
        landed, whole = 0, []  # near the end of its budget it runs fewer drafts than it logs: the rounds before that
        for r in rounds:
            if landed < c["n"]:
                whole, landed = whole + [r], landed + r["accepted"] + 1
        rounds = whole
        cases.append({"name": c["name"], "pass": c["pass"], "n": c["n"], "tokens": c["tokens"], "rounds": rounds})
        kept = sum(r["accepted"] for r in rounds)
        print(f"{name} {c['name']}: {len(rounds)} rounds, {kept} of {sum(len(r['drafts']) for r in rounds)} drafts kept", file=sys.stderr)
    with open(os.path.join(a.out, refs[:-5] + suffix + ".json"), "w") as f:
        f.write("[\n" + ",\n".join(json.dumps(c, separators=(",", ":")) for c in cases) + "\n]\n")


for name in a.only.split(","):
    if name in MTP:
        mtp_refs(name)
        continue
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
            cmd = [a.bin, "-m", model, "-f", prompt_file(d, text), "--no-escape", "--save-logits",
                   "--logits-output-dir", d, *cache, *repack, *EXTRA.get(name, []), "-ngl", ngl, "-t", "4",
                   "-b", str(max(512, len(c["tokens"]))), "-ub", str(c["pass"])]  # -b: the whole prompt
            r = subprocess.run(cmd, env=fusion_off, capture_output=True, text=True, errors="replace")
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
