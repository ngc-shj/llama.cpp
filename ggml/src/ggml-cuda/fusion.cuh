#pragma once

#include "common.cuh"

#include <initializer_list>
#include <vector>

// A model-specific fusion: if the subgraph at node i is one it handles, it computes it and returns the number of nodes
// to skip (0: none); otherwise -1. Before it launches anything it checks its range with ggml_cuda_fusion_range_ok().
// The directory arch/<name>/ defines
//   int ggml_cuda_fusion_<name>(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);
// and the build lists it in a generated table (arch-fusions.cu), in the order of the names; ggml_cuda_try_fuse tries
// them before its own fusions
typedef int (*ggml_cuda_fusion_fn)(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);

const std::vector<ggml_cuda_fusion_fn> & ggml_cuda_fusions();

// helpers of ggml-cuda.cu shared with the registered fusions

// a fusion that runs the nodes [first, last] at once and writes only outs: every other node of the range is never
// computed, so it must not be seen outside the range (no output flag, read by no node after it)
bool ggml_cuda_fusion_range_ok(const ggml_cgraph * cgraph, int first, int last, std::initializer_list<const ggml_tensor *> outs);
bool ggml_cuda_is_view_or_noop(const ggml_tensor * t);
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph, const int node_idx, const int node_count,
        const int * out_nodes, const int out_count, const bool is_topk_moe = false);

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};
bool ggml_cuda_match_moe_weighted_reduction(const ggml_cgraph * cgraph, int node_idx, ggml_cuda_moe_weighted_reduction_match & match);
bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b);
// mul_mat_id at i -> reshape [-> repeat] -> get_rows(ids) -> mul: the per-expert weight scale; the index of the mul or -1
int  ggml_cuda_mmid_scale_mul(const ggml_cgraph * cgraph, const int i, const ggml_tensor *& scale);
