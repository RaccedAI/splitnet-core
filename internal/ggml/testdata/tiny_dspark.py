# Writes a tiny Inkling-2 DSpark drafter (dflash GGUF, f_rnn layout) with random weights.
# Hidden size must match the target tiny inkling2 / inkling2_loop file. Vocab is the unpadded
# size (280), as on the published drafters; the target output.weight stays padded (288).
#
#   uv run --with gguf --with numpy python3 tiny_dspark.py ../../../models/tiny-inkling2/dspark-tiny-inkling2.gguf 64 280 1,3,5,6
import sys

import gguf
import numpy as np

out, D, VOCAB, taps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")]
rng = np.random.default_rng(44)
A = "dflash"
L, H, KV, HD, FF = 3, 4, 2, 16, 32
BLOCK, RANK, SWA = 8, 8, 16
U32, F32, BOOL = gguf.GGUFValueType.UINT32, gguf.GGUFValueType.FLOAT32, gguf.GGUFValueType.BOOL
SWA_PAT = [True, False, True]

tensors = {}


def t(name, ne, kind="w"):
    shape = tuple(reversed(ne)) if len(ne) > 1 else (ne[0],)
    if kind == "norm":
        a = 1 + 0.1 * rng.standard_normal(shape)
    elif kind == "small":
        a = 0.1 * rng.standard_normal(shape)
    else:
        a = rng.standard_normal(shape) / np.sqrt(ne[0])
    tensors[name] = a.astype(np.float32)


t("output_norm.weight", [D], "norm")
t("mask_embd.weight", [D, BLOCK - 1], "small")
t("markov_w1.weight", [RANK, VOCAB], "small")
t("markov_w2.weight", [RANK, VOCAB], "small")
tensors["markov_w2.bias"] = (0.01 * rng.standard_normal(VOCAB)).astype(np.float32)
t("joint_proj.weight", [2 * D + 2 * RANK, 3 * RANK], "small")
tensors["joint_proj.bias"] = (0.01 * rng.standard_normal(3 * RANK)).astype(np.float32)
t("markov_ctx_mix.weight", [len(taps)], "small")
t("markov_ctx_norm.weight", [D], "norm")
for il in range(L):
    p = f"blk.{il}."
    t(p + "attn_norm.weight", [D], "norm")
    t(p + "attn_q.weight", [D, HD * H])
    t(p + "attn_k.weight", [D, HD * KV])
    t(p + "attn_v.weight", [D, HD * KV])
    t(p + "attn_output.weight", [HD * H, D])
    t(p + "attn_q_norm.weight", [HD], "norm")
    t(p + "attn_k_norm.weight", [HD], "norm")
    t(p + "ctx_mix.weight", [len(taps)], "small")
    t(p + "ctx_norm.weight", [D], "norm")
    t(p + "attn_k_ctx.weight", [D, HD * KV])
    t(p + "attn_v_ctx.weight", [D, HD * KV])
    t(p + "attn_k_ctx_norm.weight", [HD], "norm")
    t(p + "ffn_norm.weight", [D], "norm")
    t(p + "ffn_gate.weight", [D, FF])
    t(p + "ffn_up.weight", [D, FF])
    t(p + "ffn_down.weight", [FF, D])

w = gguf.GGUFWriter(out, A)
w.add_name("tiny random dspark")
w.add_context_length(4096)
w.add_embedding_length(D)
w.add_block_count(L)
w.add_head_count(H)
w.add_head_count_kv(KV)
w.add_key_length(HD)
w.add_value_length(HD)
w.add_layer_norm_rms_eps(1e-6)
w.add_rope_dimension_count(HD)
w.add_rope_freq_base(1e6)
w.add_sliding_window(SWA)
w.add_key_value(f"{A}.attention.sliding_window_pattern", SWA_PAT, gguf.GGUFValueType.ARRAY, BOOL)
w.add_key_value(f"{A}.block_size", BLOCK, U32)
w.add_key_value(f"{A}.target_layers", taps, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32)
w.add_key_value(f"{A}.has_markov_context", True, BOOL)
w.add_key_value(f"{A}.sample_from_anchor", False, BOOL)
w.add_key_value(f"{A}.final_logit_softcapping", 30.0, F32)
for name, a in tensors.items():
    w.add_tensor(name, a)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", out)
