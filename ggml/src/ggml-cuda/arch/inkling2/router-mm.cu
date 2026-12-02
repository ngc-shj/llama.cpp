#include "router-mm.cuh"

// The generic choice for this shape is the matrix kernel, whose 4 blocks for 128 rows read the 1.2 MB of weights at
// ~120 GB/s (9.8 us per pass of a 4-token verify). One block per row instead, so every load of the row is in flight at
// once; each thread keeps a partial sum per column.
#define ROUTER_MM_MAX_COLS 8
#define ROUTER_MM_THREADS  128

template <int ncols>
static __global__ void router_mm_f32(const float * __restrict__ w, const float * __restrict__ x, float * __restrict__ dst,
        const int64_t k, const int64_t stride_w, const int64_t stride_x, const int64_t stride_d) {
    const int64_t row = blockIdx.x;
    const float4 * w4 = (const float4 *) (w + row * stride_w);

    float sum[ncols] = {};
#pragma unroll 4
    for (int64_t i = threadIdx.x; i < k/4; i += ROUTER_MM_THREADS) {
        const float4 a = w4[i];
#pragma unroll
        for (int c = 0; c < ncols; ++c) {
            const float4 b = ((const float4 *) (x + c * stride_x))[i];
            sum[c] += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
        }
    }

    __shared__ float s_sum[ncols][ROUTER_MM_THREADS / WARP_SIZE];
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
#pragma unroll
    for (int c = 0; c < ncols; ++c) {
        sum[c] = warp_reduce_sum(sum[c]);
        if (lane == 0) {
            s_sum[c][warp] = sum[c];
        }
    }
    __syncthreads();
    if (threadIdx.x < ncols) {
        float r = 0.0f;
#pragma unroll
        for (int j = 0; j < ROUTER_MM_THREADS / WARP_SIZE; ++j) {
            r += s_sum[threadIdx.x][j];
        }
        dst[threadIdx.x * stride_d + row] = r;
    }
}

bool ggml_cuda_router_mm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    if (dst->op != GGML_OP_MUL_MAT || w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t k = w->ne[0], nrows = w->ne[1], ncols = x->ne[1];
    if (nrows > 512 || ncols < 2 || ncols > ROUTER_MM_MAX_COLS || k % 4 != 0 ||
            w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
            w->nb[0] != sizeof(float) || x->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            w->nb[1] % 16 != 0 || x->nb[1] % 16 != 0 || (uintptr_t) w->data % 16 != 0 || (uintptr_t) x->data % 16 != 0 ||
            !w->buffer || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    const int64_t stride_w = w->nb[1] / sizeof(float);
    const int64_t stride_x = x->nb[1] / sizeof(float);
    const int64_t stride_d = dst->nb[1] / sizeof(float);
    const float * w_d = (const float *) w->data;
    const float * x_d = (const float *) x->data;
    float * d_d = (float *) dst->data;
    const dim3 grid(nrows);
    cudaStream_t stream = ctx.stream();
    switch (ncols) {
        case 2: router_mm_f32<2><<<grid, ROUTER_MM_THREADS, 0, stream>>>(w_d, x_d, d_d, k, stride_w, stride_x, stride_d); break;
        case 3: router_mm_f32<3><<<grid, ROUTER_MM_THREADS, 0, stream>>>(w_d, x_d, d_d, k, stride_w, stride_x, stride_d); break;
        case 4: router_mm_f32<4><<<grid, ROUTER_MM_THREADS, 0, stream>>>(w_d, x_d, d_d, k, stride_w, stride_x, stride_d); break;
        case 5: router_mm_f32<5><<<grid, ROUTER_MM_THREADS, 0, stream>>>(w_d, x_d, d_d, k, stride_w, stride_x, stride_d); break;
        case 6: router_mm_f32<6><<<grid, ROUTER_MM_THREADS, 0, stream>>>(w_d, x_d, d_d, k, stride_w, stride_x, stride_d); break;
        case 7: router_mm_f32<7><<<grid, ROUTER_MM_THREADS, 0, stream>>>(w_d, x_d, d_d, k, stride_w, stride_x, stride_d); break;
        case 8: router_mm_f32<8><<<grid, ROUTER_MM_THREADS, 0, stream>>>(w_d, x_d, d_d, k, stride_w, stride_x, stride_d); break;
        default: GGML_ABORT("unreachable");
    }
    return true;
}
