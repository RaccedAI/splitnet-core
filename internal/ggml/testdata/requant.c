// requant [--scales MODE] [--gate-up] [--dequant] [--keep-tables] IN.gguf OUT.gguf: a copy of a GGUF with its matrices in NVFP4, the
// token tables in IQ4_NL and the output matrix in Q6_K, which is how the NVFP4 GGUF of Qwen3.8-Flash-Next on Hugging Face
// holds them (routers, norms, convolutions, indexer and inject tensors as they were). A small model made this way tries
// a loader on those types without the 100 GB file. nvfp4.sh writes the copies the engine's TestNVFP4 loads.
//
// Without --scales the NVFP4 blocks hold the values themselves, as ggml's quantizer writes them and that file has them:
// a product then takes a scale of 1. With it an NVFP4 matrix is stored divided by a scale, written beside <name>.weight
// as <name>.scale in F32, the way the conversions that keep scales do it: the largest value a scale covers divided by
// 6*240, which puts the blocks' own FP8 scales at the top of the range ggml's encoder keeps apart (ggml 1.2.0 rounds
// every block scale from 248 up to 448, FP8's largest).
//   tensor  one scale for each NVFP4 matrix and each stack of routed experts, [1]
//   expert  for the stacks of routed experts only, one an expert, [experts], and an <name>.input_scale [experts] of
//           ones beside it: what magnitudedev's and CompiledThoughts's NVFP4 GGUFs of the model carry (their input
//           scales are calibrated; this tool has no activations to calibrate on, and ggml 1.2.0's kernels read none)
//   rows    one for each row: [rows] for a matrix, [rows, experts] for a stack
// and two that a loader must refuse: bad-shape (as expert, with one scale too many) and bad-table (no scales but one
// beside the token embedding, whose rows are gathered, not multiplied).
// --gate-up first merges each layer's ffn_gate_exps and ffn_up_exps into ffn_gate_up_exps, gate rows then up rows of
// each expert, the layout llama.cpp reads as merged experts. --dequant writes each NVFP4 matrix back in F32 instead,
// its blocks' values times its scale and no scale tensors: the weights a product on the NVFP4 file should see.
// --keep-tables leaves the token tables and the output matrix as they were, so that a copy differs from its model in
// the NVFP4 matrices alone.
//
// Built against ggml 1.2.0:  cc -O2 requant.c $(pkg-config --cflags --libs ggml) -lggml-base -lm -o requant
#include <ggml.h>
#include <gguf.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int ends(const char *s, const char *suffix) {
    size_t n = strlen(s), m = strlen(suffix);
    return n >= m && !strcmp(s + n - m, suffix);
}

static int keep_tables;

static enum ggml_type want(const struct ggml_tensor *t) {
    const char *n = t->name;
    static const char *keep[] = {"ffn_gate_inp", "norm", "conv", "indexer", "inject", NULL};
    if (ggml_n_dims(t) < 2) return t->type;
    if (!strcmp(n, "token_embd.weight") || !strcmp(n, "per_layer_token_embd.weight")) return keep_tables ? t->type : GGML_TYPE_IQ4_NL;
    if (!strcmp(n, "output.weight")) return keep_tables ? t->type : GGML_TYPE_Q6_K;
    for (int i = 0; keep[i]; i++) if (strstr(n, keep[i])) return t->type;
    return GGML_TYPE_NVFP4;
}

// floats are t's values in F32.
static float *floats(const struct ggml_tensor *t) {
    int64_t n = ggml_nelements(t);
    float *f = malloc(n * sizeof(float));
    switch (t->type) {
    case GGML_TYPE_F32: memcpy(f, t->data, n * sizeof(float)); break;
    case GGML_TYPE_F16: ggml_fp16_to_fp32_row(t->data, f, n); break;
    case GGML_TYPE_BF16: ggml_bf16_to_fp32_row(t->data, f, n); break;
    default: {
        const struct ggml_type_traits *tr = ggml_get_type_traits(t->type);
        if (!tr->to_float) { fprintf(stderr, "%s: no way back from %s\n", t->name, tr->type_name); exit(1); }
        tr->to_float(t->data, f, n);
    }
    }
    return f;
}

// named makes a tensor of ne in ctx (which allocates no data) over data, called as the first size bytes of like
// followed by suffix.
static struct ggml_tensor *named(struct ggml_context *ctx, const char *like, size_t size, const char *suffix, int nd, const int64_t *ne, void *data) {
    struct ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, nd, ne);
    char name[GGML_MAX_NAME];
    snprintf(name, sizeof name, "%.*s%s", (int) size, like, suffix);
    ggml_set_name(t, name);
    t->data = data;
    return t;
}

int main(int argc, char **argv) {
    const char *mode = "none";
    int gate_up = 0, dequant = 0, a = 1;
    for (; a < argc && !strncmp(argv[a], "--", 2); a++) {
        if (!strcmp(argv[a], "--gate-up")) gate_up = 1;
        else if (!strcmp(argv[a], "--dequant")) dequant = 1;
        else if (!strcmp(argv[a], "--keep-tables")) keep_tables = 1;
        else if (!strcmp(argv[a], "--scales") && a + 1 < argc) mode = argv[++a];
        else break;
    }
    int per_tensor = !strcmp(mode, "tensor"), per_row = !strcmp(mode, "rows"), bad_shape = !strcmp(mode, "bad-shape"),
        bad_table = !strcmp(mode, "bad-table"), per_expert = !strcmp(mode, "expert") || bad_shape;
    if (argc - a != 2 || (strcmp(mode, "none") && !per_tensor && !per_row && !per_expert && !bad_table)) {
        fprintf(stderr, "usage: requant [--scales tensor|expert|rows|bad-shape|bad-table] [--gate-up] [--dequant] [--keep-tables] IN.gguf OUT.gguf\n");
        return 2;
    }
    struct ggml_context *ctx = NULL;
    struct gguf_init_params p = {.no_alloc = false, .ctx = &ctx};
    struct gguf_context *in = gguf_init_from_file(argv[a], p);
    if (!in) { fprintf(stderr, "cannot read %s\n", argv[a]); return 1; }
    struct ggml_init_params xp = {.mem_size = (3 * gguf_get_n_tensors(in) + 16) * ggml_tensor_overhead(), .no_alloc = true};
    struct ggml_context *extra = ggml_init(xp); // the tensors this tool adds: merged stacks and scales, over malloc'd data
    struct gguf_context *out = gguf_init_empty();
    gguf_set_kv(out, in);
    int changed = 0, kept = 0, odd = 0, scaled = 0, merged = 0;
    for (struct ggml_tensor *it = ggml_get_first_tensor(ctx); it; it = ggml_get_next_tensor(ctx, it)) {
        struct ggml_tensor *t = it;
        if (!strcmp(t->name, "GGUF tensor data binary blob")) continue; // where gguf's loader keeps the file's data: no tensor of the model
        const char *gate = "ffn_gate_exps.weight", *up = "ffn_up_exps.weight";
        if (gate_up && ends(t->name, up)) continue; // goes with its gate
        if (gate_up && ends(t->name, gate)) {
            char other[GGML_MAX_NAME];
            size_t stem = strlen(t->name) - strlen(gate);
            snprintf(other, sizeof other, "%.*s%s", (int) stem, t->name, up);
            struct ggml_tensor *u = ggml_get_tensor(ctx, other);
            if (!u || !ggml_are_same_shape(t, u)) { fprintf(stderr, "%s: no %s of its shape\n", t->name, other); return 1; }
            int64_t per = t->ne[0] * t->ne[1], ne[3] = {t->ne[0], 2 * t->ne[1], t->ne[2]};
            float *g = floats(t), *v = floats(u), *m = malloc(2 * per * t->ne[2] * sizeof(float));
            for (int64_t e = 0; e < t->ne[2]; e++) {
                memcpy(m + 2 * per * e, g + per * e, per * sizeof(float));
                memcpy(m + 2 * per * e + per, v + per * e, per * sizeof(float));
            }
            free(g);
            free(v);
            t = named(extra, t->name, stem, "ffn_gate_up_exps.weight", 3, ne, m);
            merged++;
        }
        enum ggml_type to = want(t);
        gguf_add_tensor(out, t);
        if (bad_table && !strcmp(t->name, "token_embd.weight")) {
            float *one = malloc(sizeof(float));
            *one = 1;
            gguf_add_tensor(out, named(extra, "token_embd", strlen("token_embd"), ".scale", 1, (int64_t[]){1}, one));
        }
        if (to == t->type) { kept++; continue; }
        int64_t n = ggml_nelements(t), row = t->ne[0];
        if (row % ggml_blck_size(to) || row % ggml_blck_size(t->type)) { // a row must hold whole blocks of both types
            printf("  as it was (%s): %s, rows of %lld\n", ggml_type_name(t->type), t->name, (long long) row);
            odd++;
            continue;
        }
        float *f = floats(t);
        int stack = ends(t->name, "_exps.weight");
        // what one scale covers: the tensor, an expert, or a row; nothing (s stays NULL) for a matrix that gets none
        int64_t unit = per_tensor ? n : per_expert ? row * t->ne[1] : row, ns = n / unit;
        float *s = NULL;
        if (to == GGML_TYPE_NVFP4 && (per_tensor || per_row || (per_expert && stack))) {
            s = malloc((ns + 1) * sizeof(float));
            for (int64_t i = 0; i < ns; i++) {
                float amax = 0;
                for (int64_t j = 0; j < unit; j++) amax = fmaxf(amax, fabsf(f[i * unit + j]));
                s[i] = amax > 0 ? amax / (6.0f * 240.0f) : 1;
                for (int64_t j = 0; j < unit; j++) f[i * unit + j] /= s[i];
            }
            s[ns] = 1; // the one too many of bad-shape
        }
        void *q = malloc(ggml_row_size(to, row) * (n / row));
        size_t got = ggml_quantize_chunk(to, f, q, 0, n / row, row, NULL);
        if (got != ggml_row_size(to, row) * (n / row)) { fprintf(stderr, "%s: %zu bytes, expected %zu\n", t->name, got, ggml_row_size(to, row) * (size_t) (n / row)); return 1; }
        if (dequant && to == GGML_TYPE_NVFP4) {
            ggml_get_type_traits(to)->to_float(q, f, n);
            for (int64_t i = 0; s && i < n; i++) f[i] *= s[i / unit];
            gguf_set_tensor_type(out, t->name, GGML_TYPE_F32);
            gguf_set_tensor_data(out, t->name, f);
            free(q);
        } else {
            gguf_set_tensor_type(out, t->name, to);
            gguf_set_tensor_data(out, t->name, q);
            free(f);
            if (s) {
                size_t stem = strlen(t->name) - strlen(".weight");
                int64_t ne[2] = {per_row ? t->ne[1] : ns + bad_shape, t->ne[2]};
                gguf_add_tensor(out, named(extra, t->name, stem, ".scale", per_row && stack ? 2 : 1, ne, s));
                scaled++;
                if (per_expert) {
                    float *ones = malloc((ns + 1) * sizeof(float));
                    for (int64_t i = 0; i <= ns; i++) ones[i] = 1;
                    gguf_add_tensor(out, named(extra, t->name, stem, ".input_scale", 1, ne, ones));
                }
            }
        }
        changed++;
        if (changed <= 12) printf("  %s -> %s: %s\n", ggml_type_name(t->type), ggml_type_name(to), t->name);
    }
    if (!gguf_write_to_file(out, argv[a + 1], false)) { fprintf(stderr, "cannot write %s\n", argv[a + 1]); return 1; }
    printf("%d tensors requantized%s, %d as they were, %d of those for their row length; %d stacks of experts merged; %d NVFP4 tensors with a scale beside them (%s); NVFP4 blocks hold %lld values\n",
           changed, dequant ? " (the NVFP4 ones written back in F32)" : "", kept + odd, odd, merged, scaled, mode, (long long) ggml_blck_size(GGML_TYPE_NVFP4));
    return 0;
}
