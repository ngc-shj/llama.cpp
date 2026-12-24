#include "spec-tree.cuh"
#include "common-math.cuh"
#include "convert.cuh"

// the frontier of a tree of at most 31 nodes over at most 32 candidates per row
#define SPEC_TREE_MAX_FRONT 1024

// one warp; the arithmetic of ggml_compute_forward_spec_tree in the same order, so the CPU builds the same tree
static __global__ void k_spec_tree(
        const char * __restrict__ lat, const int64_t nb1, const int n_block, const int top_k, const int n_nodes,
        const float temp, const int32_t * __restrict__ pos, int32_t * __restrict__ dst) {
    __shared__ float   f_logp[SPEC_TREE_MAX_FRONT];
    __shared__ int16_t f_depth[SPEC_TREE_MAX_FRONT];
    __shared__ int16_t f_k[SPEC_TREE_MAX_FRONT];
    __shared__ int16_t f_parent[SPEC_TREE_MAX_FRONT];
    __shared__ bool    f_taken[SPEC_TREE_MAX_FRONT];

    const int lane   = threadIdx.x;
    const int n_rows = n_nodes + 1;
    const int pos0   = pos[0];

    int n_front = 0;

    const auto row = [&](int d) { return (const float *) (lat + d*nb1); };

    const auto expand = [&](float logp, int depth, int pred, int node) {
        const float * scores = row(depth) + top_k + pred*top_k;
        float s_max = 0.0f;
        float lse   = 0.0f;
        if (lane == 0) {
            s_max = scores[0];
            for (int k = 1; k < top_k; ++k) {
                s_max = fmaxf(s_max, scores[k]);
            }
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                sum = __fadd_rn(sum, expf(__fdiv_rn(__fsub_rn(scores[k], s_max), temp)));
            }
            lse = logf(sum);
        }
        s_max = __shfl_sync(0xffffffff, s_max, 0);
        lse   = __shfl_sync(0xffffffff, lse,   0);
        for (int k = lane; k < top_k; k += WARP_SIZE) {
            const int i = n_front + k;
            f_logp[i]   = __fsub_rn(__fadd_rn(logp, __fdiv_rn(__fsub_rn(scores[k], s_max), temp)), lse);
            f_depth[i]  = depth;
            f_k[i]      = k;
            f_parent[i] = node;
            f_taken[i]  = false;
        }
        n_front += top_k;
        __syncwarp();
    };

    // rows of the result: token, parent row, position, ancestor bits
    int32_t * out_tok = dst;
    int32_t * out_par = dst + 1*n_rows;
    int32_t * out_pos = dst + 2*n_rows;
    int32_t * out_anc = dst + 3*n_rows;

    if (lane == 0) {
        out_tok[0] = 0;
        out_par[0] = -1;
        out_pos[0] = pos0;
        out_anc[0] = 1;
    }

    if (n_block > 1) {
        expand(0.0f, 1, 0, -1);
    }

    int n = 0;
    for (; n < n_nodes; ++n) {
        // the best child, ties to the earlier one
        float best_logp = -INFINITY;
        int   best      = -1;
        for (int i = lane; i < n_front; i += WARP_SIZE) {
            if (!f_taken[i] && (best < 0 || f_logp[i] > best_logp)) {
                best_logp = f_logp[i];
                best      = i;
            }
        }
#pragma unroll
        for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
            const float o_logp = __shfl_xor_sync(0xffffffff, best_logp, off);
            const int   o_best = __shfl_xor_sync(0xffffffff, best,      off);
            if (o_best >= 0 && (best < 0 || o_logp > best_logp || (o_logp == best_logp && o_best < best))) {
                best_logp = o_logp;
                best      = o_best;
            }
        }
        if (best < 0) {
            break;
        }
        const int depth  = f_depth[best];
        const int k      = f_k[best];
        const int r      = n + 1;
        const int pr     = f_parent[best] + 1;
        __syncwarp();
        if (lane == 0) {
            f_taken[best] = true;
            out_tok[r] = (int32_t) row(depth)[k];
            out_par[r] = pr;
            out_pos[r] = pos0 + depth;
            out_anc[r] = out_anc[pr] | (int32_t) (1u << r);
        }
        __syncwarp();
        if (depth + 1 < n_block) {
            expand(best_logp, depth + 1, k, n);
        }
    }
    if (lane == 0) {
        for (int r = n + 1; r < n_rows; ++r) {
            out_tok[r] = 0;
            out_par[r] = r - 1;
            out_pos[r] = out_pos[r - 1] + 1;
            out_anc[r] = out_anc[r - 1] | (int32_t) (1u << r);
        }
    }
}

void ggml_cuda_spec_tree(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * lat = dst->src[0];
    const ggml_tensor * pos = dst->src[1];
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int   n_nodes = ggml_get_op_params_i32(dst, 0);
    const int   top_k   = ggml_get_op_params_i32(dst, 1);
    const float temp    = ggml_get_op_params_f32(dst, 2);
    GGML_ASSERT((int64_t) (n_nodes + 1)*top_k <= SPEC_TREE_MAX_FRONT);

    k_spec_tree<<<1, WARP_SIZE, 0, ctx.stream()>>>((const char *) lat->data, lat->nb[1], (int) lat->ne[1], top_k, n_nodes, temp,
            (const int32_t *) pos->data, (int32_t *) dst->data);
}

template <typename T>
static __global__ void k_tree_mask(
        const T * __restrict__ src, T * __restrict__ dst, const int64_t n_kv, const char * __restrict__ tree,
        const int64_t tree_nb1, const int32_t * __restrict__ cols, const int n_tree) {
    const int64_t c = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int     r = blockIdx.y;
    if (c >= n_kv) {
        return;
    }
    if (r >= n_tree) {
        dst[r*n_kv + c] = src[r*n_kv + c];
        return;
    }
    const int32_t * pos = (const int32_t *) (tree + 2*tree_nb1);
    const int32_t * anc = (const int32_t *) (tree + 3*tree_nb1);
    const int src_row = min(max(pos[r] - pos[0], 0), r);
    T v = src[src_row*n_kv + c];
    for (int k = 0; k < n_tree; ++k) {
        if (cols[k] == c) {
            v = ggml_cuda_cast<T>(((uint32_t) anc[r] >> k) & 1 ? 0.0f : -INFINITY);
        }
    }
    dst[r*n_kv + c] = v;
}

void ggml_cuda_tree_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask = dst->src[0];
    const ggml_tensor * tree = dst->src[1];
    const ggml_tensor * cols = dst->src[2];

    const int64_t n_kv   = mask->ne[0];
    const int64_t n_rows = mask->ne[1];
    const int     n_tree = (int) tree->ne[0];

    const dim3 grid((n_kv + 255)/256, n_rows);
    if (dst->type == GGML_TYPE_F16) {
        k_tree_mask<half><<<grid, 256, 0, ctx.stream()>>>((const half *) mask->data, (half *) dst->data, n_kv,
                (const char *) tree->data, tree->nb[1], (const int32_t *) cols->data, n_tree);
    } else {
        k_tree_mask<float><<<grid, 256, 0, ctx.stream()>>>((const float *) mask->data, (float *) dst->data, n_kv,
                (const char *) tree->data, tree->nb[1], (const int32_t *) cols->data, n_tree);
    }
}

// one block row per token, see ggml_kq_mask_pos
template <typename T>
static __global__ void k_kq_mask_pos(const int32_t * __restrict__ pos, T * __restrict__ dst, const int64_t n_kv, const int64_t n_q) {
    const int64_t j = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= n_kv) {
        return;
    }
    const int i = blockIdx.y;
    const int32_t p0  = pos[j];
    const int32_t p1  = pos[n_kv + i];
    const int32_t win = pos[n_kv + n_q];
    dst[i*n_kv + j] = ggml_cuda_cast<T>(ggml_cuda_kq_mask_pos_keep(p0, p1, win) ? 0.0f : -INFINITY);
}

void ggml_cuda_kq_mask_pos(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * pos = dst->src[0];

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_q      = dst->ne[1];
    const int64_t n_stream = dst->ne[3];

    const dim3 grid((n_kv + 255)/256, n_q);
    for (int64_t s = 0; s < n_stream; ++s) {
        const int32_t * row = (const int32_t *) pos->data + s*pos->ne[0];
        if (dst->type == GGML_TYPE_F16) {
            k_kq_mask_pos<half><<<grid, 256, 0, ctx.stream()>>>(row, (half *) dst->data + s*n_kv*n_q, n_kv, n_q);
        } else {
            k_kq_mask_pos<float><<<grid, 256, 0, ctx.stream()>>>(row, (float *) dst->data + s*n_kv*n_q, n_kv, n_q);
        }
    }
}
