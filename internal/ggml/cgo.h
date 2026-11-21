// C helpers shared by the package's cgo files. paging.go, which exports goRouted to C, may only declare, so it
// does not include this file.
#pragma once

#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <gguf.h>

static inline struct gguf_context *open_gguf(const char *path, struct ggml_context **meta) {
	struct gguf_init_params p = { .no_alloc = true, .ctx = meta };
	return gguf_init_from_file(path, p);
}

// new_ctx makes a context for tensor metadata only (data lives in backend buffers), with room for a graph.
static inline struct ggml_context *new_ctx(size_t tensors, size_t graph) {
	struct ggml_init_params p = {
		.mem_size = tensors*ggml_tensor_overhead() + (graph ? ggml_graph_overhead_custom(graph, false) : 0),
		.mem_buffer = NULL,
		.no_alloc = true,
	};
	return ggml_init(p);
}

// new_sched schedules graphs on gpu, with the CPU (last, as the scheduler wants it) for any op gpu cannot run. Like
// llama.cpp, it computes through the scheduler, which lets the backend reorder a graph for concurrency first.
static inline ggml_backend_sched_t new_sched(ggml_backend_t gpu, ggml_backend_t cpu, size_t graph) {
	ggml_backend_t b[2] = { gpu, cpu };
	return ggml_backend_sched_new(cpu ? b : b+0, NULL, cpu ? 2 : 1, graph, false, false);
}

// A watched pass stops after each node named "routed.<layer>", a layer's picked experts, and hands it to Go. The op
// is checked too: ggml names a reshape of the node after it. The node is a copy of the picks, or the top-k the host
// overwrites when it picks itself.
extern _Bool goRouted(struct ggml_tensor *t, uintptr_t chunk);

static inline bool routed_cb(struct ggml_tensor *t, bool ask, void *chunk) {
	if ((t->op != GGML_OP_CONT && t->op != GGML_OP_TOP_K) || strncmp(t->name, "routed.", 7) != 0) return false;
	return ask || goRouted(t, (uintptr_t) chunk);
}

static inline void watch_routed(ggml_backend_sched_t sched, uintptr_t chunk) {
	ggml_backend_sched_set_eval_callback(sched, routed_cb, (void *) chunk);
}

static inline int first_unsupported(ggml_backend_t be, struct ggml_cgraph *gf) {
	for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
		if (!ggml_backend_supports_op(be, ggml_graph_node(gf, i))) return i;
	}
	return -1;
}
