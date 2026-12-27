# Writes a tiny qwen4exp GGUF with random weights, for checking the engine's qwen4exp graph against llama.cpp on a
# small machine: hidden size 128, 8 layers (two of them full attention), 4 hyper-connection streams, 8 experts (2 per
# token), the PLE n-gram embedding at layer 1 with its table in Q5_0, and the sparse-attention indexer at
# Qwen3.8-Flash-Next's 4 heads of 128 (the shape ggml's fused lightning indexer takes) with a budget of 8 positions, so
# that from position 11 on attention is sparse. BF16 goes where Flash-Next's Q4_K_M file has it. The tokenizer metadata
# comes from another Qwen3.5-family GGUF, so that llama.cpp can tokenize prompts; the engine reads token ids and never
# looks at it. A third path gets the same weights in llama.cpp's merged layouts (attn_qkv_gate, ssm_beta_alpha,
# hc_*_down_inject), stored as F32 since the merged parts' types differ.
#
# With --mtp it writes, instead of those files, the model's MTP head next to each as mtp-<name>: the file that
# convert_hf_to_gguf.py --mtp makes, as the model repos publish it (block_count one more, nextn_predict_layers 1, the
# token embedding, the output layer, one full-attention block after the trunk and its nextn.* tensors, no PLE), with
# the mixers' projections apart next to the first path (Qwen3.8-Flash-Next's) and merged next to the third (Qwen4's).
# Its tensors are drawn after the trunk's, so the trunk's files come out the same with and without it.
#
#   uv run --with gguf --with numpy python3 tiny_qwen4exp.py ../../../models/Qwen3.5-0.8B-Q4_K_M/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf \
#       ../../../models/tiny-qwen4exp/tiny-qwen4exp.gguf [../../../models/tiny-qwen4exp-merged/tiny-qwen4exp-merged.gguf] [--mtp]
import os
import sys

import gguf
import numpy as np

args = [a for a in sys.argv[1:] if a != "--mtp"]
src, out, merged_out = args[0], args[1], args[2] if len(args) > 2 else None
rng = np.random.default_rng(42)
A = "qwen4exp"
L, D, H, KV, HD, NROT = 8, 128, 4, 2, 32, 16  # layers, hidden (4 PLE heads of 32, Q5_0's block), heads, kv heads, head size, rotary dims
SK, HK, HV, CONVK = 128, 2, 4, 4  # gated delta net: head size (the model's: Metal's kernel takes few), key heads, value heads, conv width
E, EU, FE, FS = 8, 2, 32, 32  # experts, per token, expert width, shared expert width
HC, LR = 4, 8  # hyper-connection streams, low rank
IH, ID, TOPK, KPOOL = 4, 128, 8, 4  # indexer heads, head size, budget, positions per pooled block (compress ratio)
NG, HPN, PCK = 3, 2, 4  # PLE n-gram size, heads per n-gram, conv width
NPH = (NG - 1) * HPN
PHD = D // NPH
OFFS, SIZES, PLE_ROWS = [0, 101, 204, 311], [101, 103, 107, 109], 448
U32, I32, U64 = gguf.GGUFValueType.UINT32, gguf.GGUFValueType.INT32, gguf.GGUFValueType.UINT64
BF16, Q5_0 = gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.Q5_0

tensors = {}  # name: (values, numpy dtype or quantization type to store them as)
reader = gguf.GGUFReader(src)
VOCAB = len(reader.fields["tokenizer.ggml.tokens"].contents())


def t(name, ne, kind="w", dtype=np.float32, into=tensors):
    """Adds tensor name of ggml shape ne: a matrix scaled by its fan-in, a norm gain near 1, or small values."""
    shape = tuple(reversed(ne))
    if kind == "norm":
        a = 1 + 0.1 * rng.standard_normal(shape)
    elif kind == "small":
        a = 0.1 * rng.standard_normal(shape)
    elif kind == "neg":
        a = -np.exp(rng.uniform(-1, 1, shape))
    else:
        a = rng.standard_normal(shape) / np.sqrt(ne[0])
    a = a.astype(np.float32)
    if dtype == BF16:  # rounded now, so the merged copy's F32 holds the same values
        a = gguf.quants.dequantize(gguf.quants.quantize(a, BF16), BF16)
    into[name] = (a, dtype)


hcd = HC * D
t("token_embd.weight", [D, VOCAB], "small", np.float16)
t("output.weight", [D, VOCAB], dtype=np.float16)
t("output_hc_norm.weight", [hcd], "norm")
t("output_hc_down.weight", [hcd, LR], dtype=BF16)
t("output_hc_up.weight", [LR, hcd], dtype=BF16)
tensors["per_layer_token_embd.weight"] = (rng.standard_normal((PLE_ROWS, PHD)).astype(np.float32) / np.sqrt(PHD), Q5_0)
for il in range(L):
    p = f"blk.{il}."
    for m in ("attn", "ffn"):
        t(p + f"hc_{m}_norm.weight", [hcd], "norm")
        t(p + f"hc_{m}_down.weight", [hcd, LR])
        t(p + f"hc_{m}_inject.weight", [hcd, HC], "small", BF16)
        t(p + f"hc_{m}_up.weight", [LR, hcd])
    if (il + 1) % 4 == 0:
        t(p + "attn_q.weight", [D, HD * H * 2])
        t(p + "attn_k.weight", [D, HD * KV])
        t(p + "attn_v.weight", [D, HD * KV])
        t(p + "attn_output.weight", [HD * H, D])
        t(p + "attn_q_norm.weight", [HD], "norm")
        t(p + "attn_k_norm.weight", [HD], "norm")
        t(p + "indexer.q_proj.weight", [D, IH * ID], dtype=BF16)
        t(p + "indexer.k_proj.weight", [D, ID], dtype=BF16)
        t(p + "indexer.q_norm.weight", [ID], "norm")
        t(p + "indexer.k_norm.weight", [ID], "norm")
    else:
        conv = 2 * SK * HK + SK * HV
        t(p + "attn_qkv.weight", [D, conv])
        t(p + "attn_gate.weight", [D, SK * HV])
        t(p + "ssm_conv1d.weight", [CONVK, conv], "small")
        t(p + "ssm_dt.bias", [HV], "small")
        t(p + "ssm_a", [HV], "neg")
        t(p + "ssm_alpha.weight", [D, HV])
        t(p + "ssm_beta.weight", [D, HV])
        t(p + "ssm_norm.weight", [SK], "norm")
        t(p + "ssm_out.weight", [SK * HV, D])
    if il == 1:
        t(p + "ple_key.weight", [D, hcd])
        t(p + "ple_value.weight", [D, D])
        t(p + "ple_norm_key.weight", [hcd], "norm")
        t(p + "ple_norm_query.weight", [hcd], "norm")
        t(p + "ple_norm_conv.weight", [hcd], "norm")
        t(p + "ple_conv1d.weight", [PCK, hcd], "small", np.float16)
    t(p + "ffn_gate_inp.weight", [D, E])
    t(p + "ffn_gate_exps.weight", [D, FE, E], dtype=np.float16)
    t(p + "ffn_up_exps.weight", [D, FE, E], dtype=np.float16)
    t(p + "ffn_down_exps.weight", [FE, D, E], dtype=np.float16)
    t(p + "ffn_gate_inp_shexp.weight", [D])
    t(p + "ffn_gate_shexp.weight", [D, FS])
    t(p + "ffn_up_shexp.weight", [D, FS])
    t(p + "ffn_down_shexp.weight", [FS, D])

# the MTP head: the trunk's embedding and output layer, a full-attention block at index L and what feeds and reads it
mtp = {k: tensors[k] for k in ("output.weight", "token_embd.weight")}
p = f"blk.{L}."
for m in ("attn", "ffn"):
    t(p + f"hc_{m}_norm.weight", [hcd], "norm", into=mtp)
    t(p + f"hc_{m}_down.weight", [hcd, LR], into=mtp)
    t(p + f"hc_{m}_inject.weight", [hcd, HC], "small", BF16, into=mtp)
    t(p + f"hc_{m}_up.weight", [LR, hcd], into=mtp)
t(p + "attn_q.weight", [D, HD * H * 2], into=mtp)
t(p + "attn_k.weight", [D, HD * KV], into=mtp)
t(p + "attn_v.weight", [D, HD * KV], into=mtp)
t(p + "attn_output.weight", [HD * H, D], into=mtp)
t(p + "attn_q_norm.weight", [HD], "norm", into=mtp)
t(p + "attn_k_norm.weight", [HD], "norm", into=mtp)
t(p + "indexer.q_proj.weight", [D, IH * ID], dtype=BF16, into=mtp)
t(p + "indexer.k_proj.weight", [D, ID], dtype=BF16, into=mtp)
t(p + "indexer.q_norm.weight", [ID], "norm", into=mtp)
t(p + "indexer.k_norm.weight", [ID], "norm", into=mtp)
t(p + "ffn_gate_inp.weight", [D, E], into=mtp)
t(p + "ffn_gate_exps.weight", [D, FE, E], dtype=np.float16, into=mtp)
t(p + "ffn_up_exps.weight", [D, FE, E], dtype=np.float16, into=mtp)
t(p + "ffn_down_exps.weight", [FE, D, E], dtype=np.float16, into=mtp)
t(p + "ffn_gate_inp_shexp.weight", [D], into=mtp)
t(p + "ffn_gate_shexp.weight", [D, FS], into=mtp)
t(p + "ffn_up_shexp.weight", [D, FS], into=mtp)
t(p + "ffn_down_shexp.weight", [FS, D], into=mtp)
t(p + "nextn.eh_proj.weight", [2 * D, D], into=mtp)
t(p + "nextn.enorm.weight", [D], "norm", into=mtp)
t(p + "nextn.hnorm.weight", [hcd], "norm", into=mtp)
t(p + "nextn.hc_head_norm.weight", [hcd], "norm", into=mtp)
t(p + "nextn.hc_head_down.weight", [hcd, LR], dtype=BF16, into=mtp)
t(p + "nextn.hc_head_up.weight", [LR, hcd], dtype=BF16, into=mtp)


def write(path, merged, head=False):
    """Writes the model, or with head its MTP head alone."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n = L + 1 if head else L
    w = gguf.GGUFWriter(path, A)
    w.add_name("tiny random qwen4exp" + (" MTP" if head else ""))
    for k, v in [("block_count", n), ("context_length", 262144), ("embedding_length", D), ("attention.head_count", H),
                 ("attention.head_count_kv", KV), ("expert_count", E), ("expert_used_count", EU), ("attention.key_length", HD),
                 ("attention.value_length", HD), ("expert_feed_forward_length", FE), ("expert_shared_feed_forward_length", FS),
                 ("ssm.conv_kernel", CONVK), ("ssm.state_size", SK), ("ssm.group_count", HK), ("ssm.time_step_rank", HV),
                 ("ssm.inner_size", SK * HV), ("full_attention_interval", 4), ("rope.dimension_count", NROT),
                 ("hyper_connection.count", HC), ("hyper_connection.low_rank", LR), ("attention.indexer.head_count", IH),
                 ("attention.indexer.key_length", ID), ("attention.indexer.top_k", TOPK), ("ple.ngram_size", NG),
                 ("ple.heads_per_ngram", HPN), ("ple.conv_kernel", PCK), ("ple.eos_token_id", 248044),
                 ("ple.image_token_id", 248056), ("embedding_length_per_layer_input", PHD)]:
        if not head or not (k.startswith("ple.") or k == "embedding_length_per_layer_input"):  # the head reads no PLE
            w.add_key_value(f"{A}.{k}", v, U32)
    if head:
        w.add_key_value(f"{A}.nextn_predict_layers", 1, U32)
    w.add_key_value(f"{A}.rope.freq_base", 1e7, gguf.GGUFValueType.FLOAT32)
    w.add_key_value(f"{A}.attention.layer_norm_rms_epsilon", 1e-6, gguf.GGUFValueType.FLOAT32)
    for k, v, ty in [("rope.dimension_sections", [3, 3, 2, 0], I32),
                     ("attention.compress_ratios", [KPOOL if (i + 1) % 4 == 0 else 0 for i in range(L)] + [KPOOL] * (n - L), I32),
                     ("ple.layers", [1], I32),
                     ("ple.layer_multipliers", [23703573157769, 20109073645365, 8052911324071], U64),
                     ("ple.head_offsets", OFFS, U64), ("ple.head_vocab_sizes", SIZES, U64)]:
        if not head or not k.startswith("ple."):
            w.add_key_value(f"{A}.{k}", v, gguf.GGUFValueType.ARRAY, ty)
    for k, f in reader.fields.items():
        if k.startswith("tokenizer."):
            w.add_key_value(k, f.contents(), f.types[0], f.types[1] if len(f.types) > 1 else None)
    ts = dict(mtp if head else tensors)
    if merged:  # [first part's rows | second part's rows], as llama.cpp's create_merged reads them
        for name in list(ts):
            for a, b, m in [("attn_qkv", "attn_gate", "attn_qkv_gate"), ("ssm_beta", "ssm_alpha", "ssm_beta_alpha"),
                            ("hc_attn_down", "hc_attn_inject", "hc_attn_down_inject"),
                            ("hc_ffn_down", "hc_ffn_inject", "hc_ffn_down_inject")]:
                if name.endswith(f".{a}.weight"):
                    p = name[: -len(f"{a}.weight")]
                    ts[p + m + ".weight"] = (np.concatenate([ts.pop(name)[0], ts.pop(p + b + ".weight")[0]]), np.float32)
    for name, (a, dtype) in ts.items():
        if dtype in (BF16, Q5_0):
            w.add_tensor(name, gguf.quants.quantize(a, dtype), raw_dtype=dtype)
        else:
            w.add_tensor(name, a.astype(dtype))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


for path, merged in [(out, False), (merged_out, True)]:
    if path and "--mtp" in sys.argv:
        write(os.path.join(os.path.dirname(path), "mtp-" + os.path.basename(path)), merged, True)
    elif path:
        write(path, merged)
