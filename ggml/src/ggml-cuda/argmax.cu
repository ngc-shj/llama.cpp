#include <algorithm>
#include <cstdint>

#include "argmax.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(
        const float * __restrict__ x, int32_t * __restrict__ dst,
        const int32_t ncols, const int64_t s00, const int64_t s01) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * s01;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col * s00];
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

// a few long rows (a vocabulary-sized logits row of a draft or a sampler) on one block each leave the GPU idle:
// 200k columns took 27 us; split each row over blocks, then reduce the partial maxima (ties: the lower column)
#define ARGMAX_SPLIT_BLOCKS 64

static __global__ void argmax_f32_split(const float * __restrict__ x, float * __restrict__ pval, int32_t * __restrict__ pidx,
        const int64_t ncols, const int64_t chunk) {
    const int64_t row = blockIdx.y;
    const int64_t beg = blockIdx.x * chunk;
    const int64_t end = min(ncols, beg + chunk);
    const float * rowx = x + row * ncols;

    float maxval = -FLT_MAX;
    int   argmax = INT_MAX;
    for (int64_t col = beg + threadIdx.x; col < end; col += blockDim.x) {
        const float val = rowx[col];
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval || (val == maxval && col < argmax)) {
            maxval = val;
            argmax = col;
        }
    }
    __shared__ float s_val[32];
    __shared__ int   s_idx[32];
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (lane_id == 0) {
        s_val[warp_id] = maxval;
        s_idx[warp_id] = argmax;
    }
    __syncthreads();
    if (warp_id == 0) {
        const int n_warps = blockDim.x / WARP_SIZE;
        maxval = lane_id < n_warps ? s_val[lane_id] : -FLT_MAX;
        argmax = lane_id < n_warps ? s_idx[lane_id] : INT_MAX;
#pragma unroll
        for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
            const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
            const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
            if (val > maxval || (val == maxval && col < argmax)) {
                maxval = val;
                argmax = col;
            }
        }
        if (lane_id == 0) {
            pval[row * gridDim.x + blockIdx.x] = maxval;
            pidx[row * gridDim.x + blockIdx.x] = argmax;
        }
    }
}

static __global__ void argmax_f32_reduce(const float * __restrict__ pval, const int32_t * __restrict__ pidx,
        int32_t * __restrict__ dst, const int n_part) {
    const int64_t row = blockIdx.x;
    float maxval = -FLT_MAX;
    int   argmax = INT_MAX;
    for (int i = threadIdx.x; i < n_part; i += WARP_SIZE) {
        const float val = pval[row * n_part + i];
        const int   col = pidx[row * n_part + i];
        if (val > maxval || (val == maxval && col < argmax)) {
            maxval = val;
            argmax = col;
        }
    }
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval || (val == maxval && col < argmax)) {
            maxval = val;
            argmax = col;
        }
    }
    if (threadIdx.x == 0) {
        dst[row] = argmax == INT_MAX ? -1 : argmax;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_matrix(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    if (nrows <= 32 && ne00 >= 32768) {
        const int64_t chunk = (ne00 + ARGMAX_SPLIT_BLOCKS - 1) / ARGMAX_SPLIT_BLOCKS;
        ggml_cuda_pool_alloc<float>   pval(ctx.pool(), nrows * ARGMAX_SPLIT_BLOCKS);
        ggml_cuda_pool_alloc<int32_t> pidx(ctx.pool(), nrows * ARGMAX_SPLIT_BLOCKS);
        argmax_f32_split<<<dim3(ARGMAX_SPLIT_BLOCKS, nrows, 1), 256, 0, stream>>>(src0_d, pval.get(), pidx.get(), ne00, chunk);
        argmax_f32_reduce<<<nrows, WARP_SIZE, 0, stream>>>(pval.get(), pidx.get(), dst_d, ARGMAX_SPLIT_BLOCKS);
        return;
    }

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    GGML_ASSERT(ne00 <= INT32_MAX - num_threads);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(
        src0_d, dst_d, ne00, src0->nb[0] / sizeof(float), src0->nb[1] / sizeof(float));
}
