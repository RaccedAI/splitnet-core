#!/usr/bin/env bash
# nvfp4.sh: builds requant.c and writes the NVFP4 copies of the test models that internal/ggml's TestNVFP4, TestNVFP4MTP
# and TestNVFP4Trained load, beside the models they are made of (on the disk models/tiny-qwen4exp lives on, linked
# into models/):
#   tiny-qwen4exp-nvfp4/         the model and its MTP head, NVFP4 without scale tensors (a scale of 1)
#   tiny-qwen4exp-merged-nvfp4/  the same of the model in llama.cpp's merged layouts
#   tiny-qwen4exp-nvfp4-scales/  the model with scale tensors: -expert (one an expert, and input scales, as the
#                                published conversions carry them), -tensor (one a matrix), -rows (one a row),
#                                -gateup (gate and up experts merged into one stack, one scale an expert), and two
#                                files a loader must refuse, -bad-shape and -bad-table
#   tiny-qwen4exp-nvfp4-f32/     the twins of three of them (no scales, expert, rows): the same blocks written back
#                                in F32, times their scales, which is what a product on the NVFP4 file should see
#   Qwen3.5-0.8B-nvfp4/          the trained Qwen3.5-0.8B, its matrices requantized from the Q4_K_M file's values and
#                                its token table as it was: without scales, and with one a matrix (-tensor)
# About 2.5 GB in all. Needs ggml 1.4.0 (pkg-config), the tiny models (internal/ggml/testdata/tiny_qwen4exp.py) and,
# for the last folder, models/Qwen3.5-0.8B-Q4_K_M (skipped without it).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
src=$(cd "$repo/models/tiny-qwen4exp" && pwd -P)
store=$(dirname "$src")
echo "repo $repo, models stored in $store"
tool=$(mktemp -d)
trap 'rm -rf "$tool"' EXIT
cc -O2 "$here/requant.c" $(pkg-config --cflags --libs ggml) -lggml-base -lm -o "$tool/requant"
dir() { # dir NAME: a folder of that name beside the tiny models, linked into models/
    mkdir -p "$store/$1"
    [ -e "$repo/models/$1" ] || ln -s "$store/$1" "$repo/models/$1"
}
dir tiny-qwen4exp-nvfp4
dir tiny-qwen4exp-merged-nvfp4
dir tiny-qwen4exp-nvfp4-scales
dir tiny-qwen4exp-nvfp4-f32
m=$repo/models
"$tool/requant" "$m/tiny-qwen4exp/tiny-qwen4exp.gguf" "$m/tiny-qwen4exp-nvfp4/tiny-qwen4exp-nvfp4.gguf"
"$tool/requant" "$m/tiny-qwen4exp/mtp-tiny-qwen4exp.gguf" "$m/tiny-qwen4exp-nvfp4/mtp-tiny-qwen4exp-nvfp4.gguf"
"$tool/requant" "$m/tiny-qwen4exp-merged/tiny-qwen4exp-merged.gguf" "$m/tiny-qwen4exp-merged-nvfp4/tiny-qwen4exp-merged-nvfp4.gguf"
"$tool/requant" "$m/tiny-qwen4exp-merged/mtp-tiny-qwen4exp-merged.gguf" "$m/tiny-qwen4exp-merged-nvfp4/mtp-tiny-qwen4exp-merged-nvfp4.gguf"
for mode in expert tensor rows bad-shape bad-table; do
    "$tool/requant" --scales $mode "$m/tiny-qwen4exp/tiny-qwen4exp.gguf" "$m/tiny-qwen4exp-nvfp4-scales/tiny-qwen4exp-nvfp4-$mode.gguf"
done
for mode in none expert rows; do
    "$tool/requant" --scales $mode --dequant "$m/tiny-qwen4exp/tiny-qwen4exp.gguf" "$m/tiny-qwen4exp-nvfp4-f32/tiny-qwen4exp-nvfp4-$mode-f32.gguf"
done
"$tool/requant" --gate-up --scales expert "$m/tiny-qwen4exp/tiny-qwen4exp.gguf" "$m/tiny-qwen4exp-nvfp4-scales/tiny-qwen4exp-nvfp4-gateup.gguf"
small=$m/Qwen3.5-0.8B-Q4_K_M/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf
if [ -e "$small" ]; then
    dir Qwen3.5-0.8B-nvfp4
    "$tool/requant" --keep-tables "$small" "$m/Qwen3.5-0.8B-nvfp4/Qwen3.5-0.8B-nvfp4.gguf"
    "$tool/requant" --keep-tables --scales tensor "$small" "$m/Qwen3.5-0.8B-nvfp4/Qwen3.5-0.8B-nvfp4-tensor.gguf"
fi
ls -l "$m"/*nvfp4*/
