#include "depth-mix.cuh"

// softmax attention of a few queries over a short stack of states, per token (one block each):
//   xn     = rms_norm(x)                                   x [n]
//   states = [stack_0 .. stack_{nb-1}, xn]                 stack columns [n] with stride stack_nb1
//   p      = softmax_b(scale*states^T q)                   q [n, nq]
//   out    = states p                                      out [n, nq]
// one block does the norm, the scores, the softmax and the weighted sum
static constexpr int DEPTH_MIX_THREADS = 256;

static __global__ void depth_mix_f32(
        const float * __restrict__ x, const float eps, float * __restrict__ xn_out, const float * __restrict__ xn_in,
        const int64_t x_nbt, const int64_t xn_out_nbt, const int64_t xn_in_nbt,
        const char * __restrict__ stack, const int64_t stack_nb1, const int64_t stack_nb2, const int nb,
        const char * __restrict__ q, const int64_t q_nb1, const int64_t q_nb2, const int nq,
        const float scale,
        char * __restrict__ out, const int64_t out_nb1, const int64_t out_nb2,
        const int n,
        const float * __restrict__ nw, const float neps, float * __restrict__ nout) {
    extern __shared__ float smem[];
    {
        const int64_t t = blockIdx.x;
        x      = x      ? (const float *) ((const char *) x      + t*x_nbt)      : nullptr;
        xn_out = xn_out ? (float *)       ((char *)       xn_out + t*xn_out_nbt) : nullptr;
        xn_in  = xn_in  ? (const float *) ((const char *) xn_in  + t*xn_in_nbt)  : nullptr;
        stack += t*stack_nb2;
        q     += t*q_nb2;
        out   += t*out_nb2;
    }
    float * xn  = smem;          // [n]
    float * red = xn + n;        // [32]
    float * p   = red + 32;      // [(nb + 1)*nq]
    float * o   = p + (nb + 1)*nq; // [n] with nout: the result before its norm

    const int tid    = threadIdx.x;
    const int lane   = tid % WARP_SIZE;
    const int warp   = tid / WARP_SIZE;
    const int nwarps = DEPTH_MIX_THREADS / WARP_SIZE;

    if (xn_in) {
        // cur is normalized already
        for (int i = tid; i < n; i += DEPTH_MIX_THREADS) {
            xn[i] = xn_in[i];
        }
    } else {
    float ss = 0.0f;
    for (int i = tid; i < n; i += DEPTH_MIX_THREADS) {
        ss += x[i]*x[i];
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) {
        red[warp] = ss;
    }
    __syncthreads();
    if (warp == 0) {
        ss = lane < nwarps ? red[lane] : 0.0f;
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            red[0] = ss;
        }
    }
    __syncthreads();
    const float rs = rsqrtf(red[0]/n + eps);
    for (int i = tid; i < n; i += DEPTH_MIX_THREADS) {
        xn[i] = x[i]*rs;
        if (xn_out) {
            xn_out[i] = xn[i];
        }
    }
    }
    __syncthreads();

    const int nd = (nb + 1)*nq;
    for (int d = warp; d < nd; d += nwarps) {
        const int b  = d / nq;
        const int iq = d % nq;
        const float * col = b < nb ? (const float *) (stack + b*stack_nb1) : xn;
        const float * qq  = (const float *) (q + iq*q_nb1);
        float dot = 0.0f;
        for (int i = lane; i < n; i += WARP_SIZE) {
            dot += col[i]*qq[i];
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            p[b*nq + iq] = scale*dot;
        }
    }
    __syncthreads();

    if (tid < nq) {
        float mx = -INFINITY;
        for (int b = 0; b <= nb; ++b) {
            mx = fmaxf(mx, p[b*nq + tid]);
        }
        float sum = 0.0f;
        for (int b = 0; b <= nb; ++b) {
            const float e = expf(p[b*nq + tid] - mx);
            p[b*nq + tid] = e;
            sum += e;
        }
        const float inv = 1.0f/sum;
        for (int b = 0; b <= nb; ++b) {
            p[b*nq + tid] *= inv;
        }
    }
    __syncthreads();

    for (int i = tid; i < n; i += DEPTH_MIX_THREADS) {
        float acc[GGML_CUDA_DEPTH_MIX_MAX_Q] = { 0.0f };
        for (int b = 0; b <= nb; ++b) {
            const float v = b < nb ? ((const float *) (stack + b*stack_nb1))[i] : xn[i];
#pragma unroll
            for (int iq = 0; iq < GGML_CUDA_DEPTH_MIX_MAX_Q; ++iq) {
                if (iq < nq) {
                    acc[iq] += v*p[b*nq + iq];
                }
            }
        }
        if (nout) {
            o[i] = acc[0];
            continue;
        }
#pragma unroll
        for (int iq = 0; iq < GGML_CUDA_DEPTH_MIX_MAX_Q; ++iq) {
            if (iq < nq) {
                ((float *) (out + iq*out_nb1))[i] = acc[iq];
            }
        }
    }
    if (nout) {
        // rms_norm(result)*nw of the single query: the block holds the whole result
        __syncthreads();
        float ss = 0.0f;
        for (int i = tid; i < n; i += DEPTH_MIX_THREADS) {
            ss += o[i]*o[i];
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            red[warp] = ss;
        }
        __syncthreads();
        if (warp == 0) {
            ss = lane < nwarps ? red[lane] : 0.0f;
            ss = warp_reduce_sum(ss);
            if (lane == 0) {
                red[0] = ss;
            }
        }
        __syncthreads();
        const float rs = rsqrtf(red[0]/n + neps);
        for (int i = tid; i < n; i += DEPTH_MIX_THREADS) {
            nout[i] = o[i]*rs*nw[i];
        }
    }
}


// many tokens: one pass over the block columns for all the logits (each element read once for every query), float4
// loads, and one block reduction for all of them; NB1 = blocks + 1 (the current one), NQ queries
static constexpr int DEPTH_MIX2_THREADS = 256;
template <int NB1, int NQ>
static __global__ void __launch_bounds__(DEPTH_MIX2_THREADS) depth_mix2_f32(
        const float * __restrict__ x, const float eps, float * __restrict__ xn_out, const float * __restrict__ xn_in,
        const int64_t x_nbt, const int64_t xn_out_nbt, const int64_t xn_in_nbt,
        const char * __restrict__ stack, const int64_t stack_nb1, const int64_t stack_nb2,
        const char * __restrict__ q, const int64_t q_nb1, const float scale,
        char * __restrict__ out, const int64_t out_nb1, const int64_t out_nb2, const int n,
        const float * __restrict__ nw, const float neps, float * __restrict__ nout, const int64_t nout_nbt) {
    constexpr int NB = NB1 - 1, ND = NB1*NQ, NW = DEPTH_MIX2_THREADS/WARP_SIZE;
    __shared__ float red[NW][ND + 1];
    __shared__ float p[ND];
    const int64_t t = blockIdx.x;
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int n4 = n/4;
    stack += t*stack_nb2;
    out   += t*out_nb2;
    const float4 * xr = (const float4 *) (xn_in ? (const char *) xn_in + t*xn_in_nbt : (const char *) x + t*x_nbt);
    float4 * xo = xn_out ? (float4 *) ((char *) xn_out + t*xn_out_nbt) : nullptr;

    float rs = 1.0f;
    if (!xn_in) {
        float ss = 0.0f;
        for (int i = tid; i < n4; i += DEPTH_MIX2_THREADS) {
            const float4 v = xr[i];
            ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            red[warp][0] = ss;
        }
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            tot += red[w][0];
        }
        rs = rsqrtf(tot/n + eps);
        __syncthreads();
    }

    float part[NB1][NQ] = {};
    for (int i = tid; i < n4; i += DEPTH_MIX2_THREADS) {
        float4 qv[NQ];
#pragma unroll
        for (int iq = 0; iq < NQ; ++iq) {
            qv[iq] = ((const float4 *) (q + iq*q_nb1))[i];
        }
#pragma unroll
        for (int b = 0; b < NB1; ++b) {
            float4 c;
            if (b < NB) {
                c = ((const float4 *) (stack + b*stack_nb1))[i];
            } else {
                c = xr[i];
                c.x *= rs; c.y *= rs; c.z *= rs; c.w *= rs;
                if (xo) {
                    xo[i] = c;
                }
            }
#pragma unroll
            for (int iq = 0; iq < NQ; ++iq) {
                part[b][iq] += c.x*qv[iq].x + c.y*qv[iq].y + c.z*qv[iq].z + c.w*qv[iq].w;
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB1; ++b) {
#pragma unroll
        for (int iq = 0; iq < NQ; ++iq) {
            const float v = warp_reduce_sum(part[b][iq]);
            if (lane == 0) {
                red[warp][b*NQ + iq] = v;
            }
        }
    }
    __syncthreads();
    if (tid < ND) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            sum += red[w][tid];
        }
        p[tid] = scale*sum;
    }
    __syncthreads();
    if (tid < NQ) {
        float mx = -INFINITY;
#pragma unroll
        for (int b = 0; b < NB1; ++b) {
            mx = fmaxf(mx, p[b*NQ + tid]);
        }
        float sum = 0.0f;
#pragma unroll
        for (int b = 0; b < NB1; ++b) {
            const float e = expf(p[b*NQ + tid] - mx);
            p[b*NQ + tid] = e;
            sum += e;
        }
        const float inv = 1.0f/sum;
#pragma unroll
        for (int b = 0; b < NB1; ++b) {
            p[b*NQ + tid] *= inv;
        }
    }
    __syncthreads();

    for (int i = tid; i < n4; i += DEPTH_MIX2_THREADS) {
        float4 acc[NQ] = {};
#pragma unroll
        for (int b = 0; b < NB1; ++b) {
            float4 c;
            if (b < NB) {
                c = ((const float4 *) (stack + b*stack_nb1))[i];
            } else {
                c = xr[i];
                c.x *= rs; c.y *= rs; c.z *= rs; c.w *= rs;
            }
#pragma unroll
            for (int iq = 0; iq < NQ; ++iq) {
                const float w = p[b*NQ + iq];
                acc[iq].x += w*c.x; acc[iq].y += w*c.y; acc[iq].z += w*c.z; acc[iq].w += w*c.w;
            }
        }
#pragma unroll
        for (int iq = 0; iq < NQ; ++iq) {
            ((float4 *) (out + iq*out_nb1))[i] = acc[iq];
        }
    }
    // rms_norm -> mul(nw) of the result (one query): the block holds the whole row of its token
    if (NQ == 1 && nw) {
        float ss = 0.0f;
        for (int i = tid; i < n4; i += DEPTH_MIX2_THREADS) {
            const float4 v = ((const float4 *) out)[i];
            ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            red[warp][0] = ss;
        }
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            tot += red[w][0];
        }
        const float rn = rsqrtf(tot/n + neps);
        float4 * no = (float4 *) ((char *) nout + t*nout_nbt);
        for (int i = tid; i < n4; i += DEPTH_MIX2_THREADS) {
            const float4 v = ((const float4 *) out)[i];
            const float4 w = ((const float4 *) nw)[i];
            no[i] = make_float4(v.x*rn*w.x, v.y*rn*w.y, v.z*rn*w.z, v.w*rn*w.w);
        }
    }
}

// the same with the row of a thread held in registers (n up to DEPTH_MIX2R_ITERS*4*256): one block per token is a
// chain of reductions, so every load is issued once, up front, instead of once per pass; the sums keep the order of
// depth_mix2_f32 (per thread over i, then the warp butterfly, then the warps in order), so both round alike
static constexpr int DEPTH_MIX2R_ITERS = 3;
template <int NB1, int NQ>
static __global__ void __launch_bounds__(DEPTH_MIX2_THREADS) depth_mix2r_f32(
        const float * __restrict__ x, const float eps, float * __restrict__ xn_out, const float * __restrict__ xn_in,
        const int64_t x_nbt, const int64_t xn_out_nbt, const int64_t xn_in_nbt,
        const char * __restrict__ stack, const int64_t stack_nb1, const int64_t stack_nb2,
        const char * __restrict__ q, const int64_t q_nb1, const float scale,
        char * __restrict__ out, const int64_t out_nb1, const int64_t out_nb2, const int n,
        const float * __restrict__ nw, const float neps, float * __restrict__ nout, const int64_t nout_nbt) {
    constexpr int NB = NB1 - 1, ND = NB1*NQ, NW = DEPTH_MIX2_THREADS/WARP_SIZE, IT = DEPTH_MIX2R_ITERS;
    __shared__ float red[NW][ND + 1];
    __shared__ float p[ND];
    const int64_t t = blockIdx.x;
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int n4 = n/4;
    stack += t*stack_nb2;
    out   += t*out_nb2;
    const float4 * xr = (const float4 *) (xn_in ? (const char *) xn_in + t*xn_in_nbt : (const char *) x + t*x_nbt);
    float4 * xo = xn_out ? (float4 *) ((char *) xn_out + t*xn_out_nbt) : nullptr;

    float4 cv[IT][NB1], qv[IT][NQ];
#pragma unroll
    for (int u = 0; u < IT; ++u) {
        const int i = tid + u*DEPTH_MIX2_THREADS;
        if (i < n4) {
#pragma unroll
            for (int iq = 0; iq < NQ; ++iq) {
                qv[u][iq] = ((const float4 *) (q + iq*q_nb1))[i];
            }
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                cv[u][b] = ((const float4 *) (stack + b*stack_nb1))[i];
            }
            cv[u][NB] = xr[i];
        }
    }

    float rs = 1.0f;
    if (!xn_in) {
        float ss = 0.0f;
#pragma unroll
        for (int u = 0; u < IT; ++u) {
            if (tid + u*DEPTH_MIX2_THREADS < n4) {
                const float4 v = cv[u][NB];
                ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
            }
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            red[warp][0] = ss;
        }
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            tot += red[w][0];
        }
        rs = rsqrtf(tot/n + eps);
        __syncthreads();
    }

    float part[NB1][NQ] = {};
#pragma unroll
    for (int u = 0; u < IT; ++u) {
        const int i = tid + u*DEPTH_MIX2_THREADS;
        if (i < n4) {
            float4 & c = cv[u][NB];
            c.x *= rs; c.y *= rs; c.z *= rs; c.w *= rs;
            if (xo) {
                xo[i] = c;
            }
#pragma unroll
            for (int b = 0; b < NB1; ++b) {
                const float4 cb = cv[u][b];
#pragma unroll
                for (int iq = 0; iq < NQ; ++iq) {
                    part[b][iq] += cb.x*qv[u][iq].x + cb.y*qv[u][iq].y + cb.z*qv[u][iq].z + cb.w*qv[u][iq].w;
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB1; ++b) {
#pragma unroll
        for (int iq = 0; iq < NQ; ++iq) {
            const float v = warp_reduce_sum(part[b][iq]);
            if (lane == 0) {
                red[warp][b*NQ + iq] = v;
            }
        }
    }
    __syncthreads();
    if (tid < ND) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            sum += red[w][tid];
        }
        p[tid] = scale*sum;
    }
    __syncthreads();
    if (tid < NQ) {
        float mx = -INFINITY;
#pragma unroll
        for (int b = 0; b < NB1; ++b) {
            mx = fmaxf(mx, p[b*NQ + tid]);
        }
        float sum = 0.0f;
#pragma unroll
        for (int b = 0; b < NB1; ++b) {
            const float e = expf(p[b*NQ + tid] - mx);
            p[b*NQ + tid] = e;
            sum += e;
        }
        const float inv = 1.0f/sum;
#pragma unroll
        for (int b = 0; b < NB1; ++b) {
            p[b*NQ + tid] *= inv;
        }
    }
    __syncthreads();

    float4 acc[IT][NQ] = {};
#pragma unroll
    for (int u = 0; u < IT; ++u) {
        const int i = tid + u*DEPTH_MIX2_THREADS;
        if (i < n4) {
#pragma unroll
            for (int b = 0; b < NB1; ++b) {
                const float4 c = cv[u][b];
#pragma unroll
                for (int iq = 0; iq < NQ; ++iq) {
                    const float w = p[b*NQ + iq];
                    acc[u][iq].x += w*c.x; acc[u][iq].y += w*c.y; acc[u][iq].z += w*c.z; acc[u][iq].w += w*c.w;
                }
            }
#pragma unroll
            for (int iq = 0; iq < NQ; ++iq) {
                ((float4 *) (out + iq*out_nb1))[i] = acc[u][iq];
            }
        }
    }
    // rms_norm -> mul(nw) of the result (one query): the block holds the whole row of its token
    if (NQ == 1 && nw) {
        float ss = 0.0f;
#pragma unroll
        for (int u = 0; u < IT; ++u) {
            if (tid + u*DEPTH_MIX2_THREADS < n4) {
                const float4 v = acc[u][0];
                ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
            }
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            red[warp][0] = ss;
        }
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            tot += red[w][0];
        }
        const float rn = rsqrtf(tot/n + neps);
        float4 * no = (float4 *) ((char *) nout + t*nout_nbt);
#pragma unroll
        for (int u = 0; u < IT; ++u) {
            const int i = tid + u*DEPTH_MIX2_THREADS;
            if (i < n4) {
                const float4 v = acc[u][0];
                const float4 w = ((const float4 *) nw)[i];
                no[i] = make_float4(v.x*rn*w.x, v.y*rn*w.y, v.z*rn*w.z, v.w*rn*w.w);
            }
        }
    }
}

// the one-pass kernel for nb + 1 <= 16 blocks and nq <= 3 queries without the norm of the result, else false
static bool depth_mix2_launch(cudaStream_t stream, const int n_t, const int nb, const int nq,
        const float * x, const float eps, float * xn_out, const float * xn_in, const int64_t x_nbt, const int64_t xn_out_nbt,
        const int64_t xn_in_nbt, const char * stack, const int64_t stack_nb1, const int64_t stack_nb2,
        const char * q, const int64_t q_nb1, const float scale, char * out, const int64_t out_nb1, const int64_t out_nb2, const int n,
        const float * nw = nullptr, const float neps = 0.0f, float * nout = nullptr, const int64_t nout_nbt = 0) {
    const bool aligned = n % 4 == 0 && stack_nb1 % 16 == 0 && stack_nb2 % 16 == 0 && q_nb1 % 16 == 0 && out_nb1 % 16 == 0 &&
        out_nb2 % 16 == 0 && x_nbt % 16 == 0 && xn_out_nbt % 16 == 0 && xn_in_nbt % 16 == 0 &&
        uintptr_t(stack) % 16 == 0 && uintptr_t(q) % 16 == 0 && uintptr_t(out) % 16 == 0 &&
        uintptr_t(x) % 16 == 0 && uintptr_t(xn_out) % 16 == 0 && uintptr_t(xn_in) % 16 == 0;
    if (!aligned || nb + 1 > 16 || nq < 1 || nq > 3 || (nout && (nq != 1 || nout_nbt % 16 != 0 ||
            uintptr_t(nout) % 16 != 0 || uintptr_t(nw) % 16 != 0))) {
        return false;
    }
    // the register-resident kernel for up to 6 columns (its registers would spill beyond)
    const bool in_regs = n/4 <= DEPTH_MIX2R_ITERS*DEPTH_MIX2_THREADS && nb + 1 <= 6;
#define DM2(NB1, NQ) if (in_regs && NB1 <= 6) { \
        depth_mix2r_f32<(NB1 <= 6 ? NB1 : 1), NQ><<<n_t, DEPTH_MIX2_THREADS, 0, stream>>>(x, eps, xn_out, xn_in, x_nbt, xn_out_nbt, \
        xn_in_nbt, stack, stack_nb1, stack_nb2, q, q_nb1, scale, out, out_nb1, out_nb2, n, nw, neps, nout, nout_nbt); \
    } else { \
        depth_mix2_f32<NB1, NQ><<<n_t, DEPTH_MIX2_THREADS, 0, stream>>>(x, eps, xn_out, xn_in, x_nbt, xn_out_nbt, \
        xn_in_nbt, stack, stack_nb1, stack_nb2, q, q_nb1, scale, out, out_nb1, out_nb2, n, nw, neps, nout, nout_nbt); \
    }
#define DM2_NB(NQ) switch (nb + 1) { \
        case  1: DM2( 1, NQ); break; case  2: DM2( 2, NQ); break; case  3: DM2( 3, NQ); break; case  4: DM2( 4, NQ); break; \
        case  5: DM2( 5, NQ); break; case  6: DM2( 6, NQ); break; case  7: DM2( 7, NQ); break; case  8: DM2( 8, NQ); break; \
        case  9: DM2( 9, NQ); break; case 10: DM2(10, NQ); break; case 11: DM2(11, NQ); break; case 12: DM2(12, NQ); break; \
        case 13: DM2(13, NQ); break; case 14: DM2(14, NQ); break; case 15: DM2(15, NQ); break; case 16: DM2(16, NQ); break; }
    switch (nq) {
        case 1: DM2_NB(1); break;
        case 2: DM2_NB(2); break;
        case 3: DM2_NB(3); break;
    }
#undef DM2_NB
#undef DM2
    return true;
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx,
        const ggml_tensor * norm, const ggml_tensor * stack, const ggml_tensor * q,
        const ggml_tensor * softmax, ggml_tensor * out, const ggml_tensor * nw, float neps, ggml_tensor * nout) {
    const ggml_tensor * x = norm->src[0];

    const int n  = (int) x->ne[0];
    const int nb = (int) stack->ne[1];
    const int nq = (int) q->ne[1];

    GGML_ASSERT(nq <= GGML_CUDA_DEPTH_MIX_MAX_Q && ggml_is_contiguous_rows(x) && ggml_is_contiguous(norm));
    GGML_ASSERT(stack->nb[0] == sizeof(float) && q->nb[0] == sizeof(float) && out->nb[0] == sizeof(float));

    const float eps   = ggml_get_op_params_f32(norm, 0);
    const float scale = ggml_get_op_params_f32(softmax, 0);

    const int n_t = (int) out->ne[2];

    // the norm read by nothing after the mix may share memory with out (the allocator frees it at the concat):
    // the blocks of the other tokens would write it over their outputs, so it is not written then
    const char * norm_lo = (const char *) norm->data, * out_lo = (const char *) out->data;
    const bool write_norm = norm_lo + ggml_nbytes(norm) <= out_lo || out_lo + ggml_nbytes(out) <= norm_lo;

    if (depth_mix2_launch(ctx.stream(), n_t, nb, nq, (const float *) x->data, eps,
            write_norm ? (float *) norm->data : nullptr, nullptr, x->nb[2], norm->nb[2], 0,
            (const char *) stack->data, stack->nb[1], stack->nb[2], (const char *) q->data, q->nb[1], scale,
            (char *) out->data, out->nb[1], out->nb[2], n,
            nw ? (const float *) nw->data : nullptr, neps, nout ? (float *) nout->data : nullptr, nout ? nout->nb[1] : 0)) {
        return;
    }
    GGML_ASSERT(!nout || n_t == 1);
    const size_t smem = (2*n + 32 + (nb + 1)*nq)*sizeof(float);
    depth_mix_f32<<<n_t, DEPTH_MIX_THREADS, smem, ctx.stream()>>>(
        (const float *) x->data, eps, write_norm ? (float *) norm->data : nullptr, nullptr,
        x->nb[2], norm->nb[2], 0,
        (const char *) stack->data, stack->nb[1], stack->nb[2], nb,
        (const char *) q->data, q->nb[1], 0, nq, // q is shared by the tokens
        scale,
        (char *) out->data, out->nb[1], out->nb[2],
        n, nw ? (const float *) nw->data : nullptr, neps, nout ? (float *) nout->data : nullptr);
}

void ggml_cuda_op_depth_mix_normed(ggml_backend_cuda_context & ctx,
        const ggml_tensor * xn, const ggml_tensor * stack, const ggml_tensor * q,
        const ggml_tensor * softmax, ggml_tensor * out, const ggml_tensor * nw, float neps, ggml_tensor * nout) {
    const int n  = (int) xn->ne[0];
    const int nb = (int) stack->ne[1];
    const int nq = (int) q->ne[1];

    GGML_ASSERT(nq <= GGML_CUDA_DEPTH_MIX_MAX_Q && ggml_is_contiguous(xn));
    GGML_ASSERT(stack->nb[0] == sizeof(float) && q->nb[0] == sizeof(float) && out->nb[0] == sizeof(float));

    const float scale = ggml_get_op_params_f32(softmax, 0);

    const int n_t = (int) out->ne[2];
    if (nout && depth_mix2_launch(ctx.stream(), n_t, nb, nq, nullptr, 0.0f, nullptr, (const float *) xn->data,
            0, 0, xn->nb[2], (const char *) stack->data, stack->nb[1], stack->nb[2], (const char *) q->data, q->nb[1], scale,
            (char *) out->data, out->nb[1], out->nb[2], n, (const float *) nw->data, neps, (float *) nout->data, nout->nb[1])) {
        return;
    }
    GGML_ASSERT(!nout || n_t == 1);

    const size_t smem = (2*n + 32 + (nb + 1)*nq)*sizeof(float);
    depth_mix_f32<<<n_t, DEPTH_MIX_THREADS, smem, ctx.stream()>>>(
        nullptr, 0.0f, nullptr, (const float *) xn->data,
        0, 0, xn->nb[2],
        (const char *) stack->data, stack->nb[1], stack->nb[2], nb,
        (const char *) q->data, q->nb[1], 0, nq, // q is shared by the tokens
        scale,
        (char *) out->data, out->nb[1], out->nb[2],
        n, nw ? (const float *) nw->data : nullptr, neps, nout ? (float *) nout->data : nullptr);
}
