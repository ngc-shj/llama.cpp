#pragma once

#include "common-context.cuh"
#include "ggml-backend-impl.h"

#include <initializer_list>
#include <vector>

static inline bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
// check_inputs: also check inputs (sources without an op): an out node can reuse the memory of an input that only the fused nodes read
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const ggml_tensor * may_alias    = nullptr,
                                          const bool          check_inputs = false);

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// GGML_CUDA_MM_GROUP=0 turns the grouping of products of the same src1 off
bool ggml_cuda_mul_mat_group_enabled();

// move the later products of the same src1 behind the first, for one launch of few-row MMQ (called from graph_optimize)
void ggml_cuda_group_mul_mats(ggml_cgraph * cgraph);

// [TAG_CONVERT_SCRATCH] reserve the converted copy of producer outputs read by quantized matmuls (called from graph_optimize)
void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] the rows of src1 as type, written by its producer in this evaluation, or nullptr
const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type);
// A model-specific fusion: if the subgraph at node i is one it handles, it computes it and returns the number of nodes
// to skip (0: none); otherwise -1. Before it launches anything it checks its range with ggml_cuda_fusion_range_ok().
// The directory arch/<name>/ defines
//   int ggml_cuda_fusion_<name>(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);
// and the build lists it in a generated table (arch-fusions.cu), in the order of the names; ggml_cuda_try_fuse tries
// them before its own fusions
typedef int (*ggml_cuda_fusion_fn)(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);

const std::vector<ggml_cuda_fusion_fn> & ggml_cuda_fusions();

// a registered fusion computed node i alone, see ggml_cuda_try_fuse()
#define GGML_CUDA_FUSED_ONE (-1)

// helpers of fusion.cu shared with the registered fusions

// a fusion that runs the nodes [first, last] at once and writes only outs: every other node of the range is never
// computed, so it must not be seen outside the range (no output flag, read by no node after it)
bool ggml_cuda_fusion_range_ok(const ggml_cgraph * cgraph, int first, int last, std::initializer_list<const ggml_tensor *> outs);

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};
bool ggml_cuda_match_moe_weighted_reduction(const ggml_cgraph * cgraph, int node_idx, ggml_cuda_moe_weighted_reduction_match & match);
// mul_mat_id at i -> reshape [-> repeat] -> get_rows(ids) -> mul: the per-expert weight scale; the index of the mul or -1
// (i itself when the scale is a source of the node, ggml_mul_mat_id_ext)
int  ggml_cuda_mmid_scale_mul(const ggml_cgraph * cgraph, const int i, const ggml_tensor *& scale);
