# Writes a tiny inkling2_loop GGUF with random weights, for checking the engine's Mini loop graph against llama.cpp:
# hidden 64, 6 physical layers (SWA, SWA, global, repeating), AttnRes blocks of 3, core [3,6) run twice (9 visits),
# short conv of 4, 8 SiTU experts (2 per token), padded vocab. A byte-level tokenizer is written into the GGUF and as
# tokenizer.json beside it, so llama.cpp can score the file without a real Inkling-2 vocab.
#
#   uv run --with gguf --with numpy python3 tiny_inkling2_loop.py ../../../models/tiny-inkling2-loop/tiny-inkling2-loop.gguf
import json
import os
import sys

import gguf
import numpy as np

out = sys.argv[1]
rng = np.random.default_rng(43)
A = "inkling2_loop"
L, D, H, KV, HD = 6, 64, 4, 2, 32
E, EU, FF = 8, 2, 32
BS, CONV, SWA = 3, 4, 16
NREL, EXTENT = 8, 32
UNPAD, PAD = 280, 288
START, END, PASSES, RANK = 3, 6, 2, 8
U32, F32 = gguf.GGUFValueType.UINT32, gguf.GGUFValueType.FLOAT32
SWA_PAT = [(il % 3) != 2 for il in range(L)]

tensors = {}


def t(name, ne, kind="w"):
    shape = tuple(reversed(ne))
    if kind == "norm":
        a = 1 + 0.1 * rng.standard_normal(shape)
    elif kind == "small":
        a = 0.1 * rng.standard_normal(shape)
    else:
        a = rng.standard_normal(shape) / np.sqrt(ne[0])
    tensors[name] = a.astype(np.float32)


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


b2u = bytes_to_unicode()
tokens = [b2u[i] for i in range(256)]
specials = ["<|endoftext|>", "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|content_text|>",
            "<|content_thinking|>", "<|end_message|>", "<|content_model_end_sampling|>"]
tokens += specials
while len(tokens) < UNPAD:
    tokens.append(f"<|unused_{len(tokens)}|>")
assert len(tokens) == UNPAD

t("token_embd.weight", [D, PAD], "small")
t("token_embd_norm.weight", [D], "norm")
t("output.weight", [D, PAD])
t("output_norm.weight", [D], "norm")
t("output_res_query.weight", [D], "small")
for il in range(L):
    p = f"blk.{il}."
    swa = SWA_PAT[il]
    extent = SWA if swa else EXTENT
    t(p + "attn_q.weight", [D, HD * H])
    t(p + "attn_k.weight", [D, HD * KV])
    t(p + "attn_v.weight", [D, HD * KV])
    t(p + "attn_output.weight", [HD * H, D])
    t(p + "attn_gate.weight", [D, HD * H])
    t(p + "attn_q_clip.weight", [HD, H], "norm")
    t(p + "attn_sink_proj.weight", [D, H], "small")
    t(p + "attn_rel.weight", [D, NREL * H])
    t(p + "attn_rel_bias.weight", [NREL, extent], "small")
    t(p + "attn_rel_clip.weight", [NREL, H], "norm")
    t(p + "attn_k_conv.weight", [CONV, HD * KV], "small")
    t(p + "attn_v_conv.weight", [CONV, HD * KV], "small")
    t(p + "attn_post_conv.weight", [CONV, D], "small")
    t(p + "ffn_post_conv.weight", [CONV, D], "small")
    if swa:
        t(p + "attn_norm.weight", [D], "norm")
    else:
        t(p + "attn_q_inp_norm.weight", [D], "norm")
        t(p + "attn_k_inp_norm.weight", [D], "norm")
        t(p + "attn_v_inp_norm.weight", [D], "norm")
        t(p + "attn_k_conv_proj.weight", [D, CONV * KV], "small")
        t(p + "attn_v_conv_proj.weight", [D, CONV * KV], "small")
    if il > 0:
        t(p + "attn_res_query.weight", [D, 1 if swa else 3], "small")
    t(p + "ffn_res_query.weight", [D], "small")
    t(p + "ffn_norm.weight", [D], "norm")
    t(p + "ffn_gate_inp.weight", [D, E])
    tensors[p + "exp_probs_b.bias"] = (0.01 * rng.standard_normal(E)).astype(np.float32)
    t(p + "ffn_gate_up_exps.weight", [D, 2 * FF, E])
    t(p + "ffn_down_exps.weight", [FF, D, E])
    if START <= il < END:
        t(p + "loop_msg_query.weight", [D, 4], "small")
        for name in ("q", "k", "v", "ffn"):
            t(p + f"loop_{name}_ctrl_down.weight", [2 * D, RANK], "small")
            t(p + f"loop_{name}_ctrl_gain.weight", [RANK, D], "small")
            t(p + f"loop_{name}_ctrl_forget.weight", [RANK, D], "small")

os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
w = gguf.GGUFWriter(out, A)
w.add_name("tiny random inkling2_loop")
w.add_context_length(4096)
w.add_embedding_length(D)
w.add_block_count(L)
w.add_head_count([H] * L)
w.add_head_count_kv([KV] * L)
w.add_key_length(HD)
w.add_value_length(HD)
w.add_layer_norm_rms_eps(1e-6)
w.add_rope_dimension_count(0)
w.add_expert_count(E)
w.add_expert_used_count(EU)
w.add_expert_feed_forward_length(FF)
w.add_vocab_size(PAD)
w.add_key_value(f"{A}.vocab_size_unpadded", UNPAD, U32)
w.add_sliding_window(SWA)
w.add_key_value(f"{A}.attention.sliding_window_pattern", SWA_PAT, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.BOOL)
w.add_key_value(f"{A}.shortconv.l_cache", CONV, U32)
w.add_key_value(f"{A}.attn_res.block_size", BS, U32)
w.add_key_value(f"{A}.attention.qk_clip", 8.0, F32)
w.add_key_value(f"{A}.attention.relative_length", NREL, U32)
w.add_key_value(f"{A}.attention.relative_extent", EXTENT, U32)
w.add_key_value(f"{A}.attention.relative_clip", 4.0, F32)
w.add_key_value(f"{A}.attention.log_scale_floor", 16, U32)
w.add_key_value(f"{A}.attention.log_scale_alpha", 0.1, F32)
w.add_key_value(f"{A}.activation.situ_beta", 4.0, F32)
w.add_key_value(f"{A}.activation.situ_linear_beta", 25.0, F32)
w.add_key_value(f"{A}.expert_weights_scale", 8.0, F32)
w.add_key_value(f"{A}.final_logit_softcapping", 30.0, F32)
w.add_key_value(f"{A}.loop.start", START, U32)
w.add_key_value(f"{A}.loop.end", END, U32)
w.add_key_value(f"{A}.loop.count", PASSES, U32)
w.add_key_value(f"{A}.loop.gate_rank", RANK, U32)
w.add_key_value(f"{A}.loop.varying", False, gguf.GGUFValueType.BOOL)
w.add_tokenizer_model("gpt2")
w.add_tokenizer_pre("inkling2")
w.add_token_list(tokens)
w.add_token_types([1] * 256 + [3] * (UNPAD - 256))
w.add_key_value("tokenizer.ggml.merges", ["a b"], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING)
w.add_eos_token_id(256)
w.add_bos_token_id(256)
for name, a in tensors.items():
    w.add_tensor(name, a)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

vocab = {tok: i for i, tok in enumerate(tokens)}
tj = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [{"id": 256 + i, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
                      "normalized": False, "special": True} for i, s in enumerate(tokens[256:])],
    "normalizer": None,
    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    "post_processor": None,
    "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
              "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
              "vocab": vocab, "merges": []},
}
with open(os.path.join(os.path.dirname(out), "tokenizer.json"), "w") as f:
    json.dump(tj, f)
