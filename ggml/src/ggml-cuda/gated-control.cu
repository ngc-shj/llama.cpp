#include "gated-control.cuh"

// a low-rank gate on two vectors, per token:
//   h   = down^T [rms_norm(cur); rms_norm(msg)]           down [2n, rank]
//   out = cur - tanh(forget^T h)*cur + tanh(gain^T h)*msg  forget, gain [rank, n]
// two kernels: the down projection needs all of both norms, the gated mix needs all of h

static constexpr int GATED_CONTROL_THREADS = 256;

template <int nthreads>
static __device__ float block_reduce_sum(float v, float * red) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    v = lane < nthreads/WARP_SIZE ? red[lane] : 0.0f;
    v = warp_reduce_sum(v);
    __syncthreads();
    return v;
}

// one block per output r of the down projection and token; every block normalizes both inputs itself
static __global__ void gated_control_down_f32(
        const float * __restrict__ cur, const float * __restrict__ msg, const float eps,
        const char * __restrict__ down, const int64_t down_nb1,
        float * __restrict__ h, const int n) {
    __shared__ float red[32];
    const int r    = blockIdx.x;
    const int rank = gridDim.x;
    cur += (int64_t) blockIdx.y*n;
    msg += (int64_t) blockIdx.y*n;
    h   += (int64_t) blockIdx.y*rank;

    float sc = 0.0f, sm = 0.0f;
    for (int i = threadIdx.x; i < n; i += GATED_CONTROL_THREADS) {
        sc += cur[i]*cur[i];
        sm += msg[i]*msg[i];
    }
    sc = block_reduce_sum<GATED_CONTROL_THREADS>(sc, red);
    sm = block_reduce_sum<GATED_CONTROL_THREADS>(sm, red);
    const float rc = rsqrtf(sc/n + eps);
    const float rm = rsqrtf(sm/n + eps);

    const float * w = (const float *) (down + r*down_nb1);
    float dot = 0.0f;
    for (int i = threadIdx.x; i < n; i += GATED_CONTROL_THREADS) {
        dot += w[i]*cur[i]*rc + w[n + i]*msg[i]*rm;
    }
    dot = block_reduce_sum<GATED_CONTROL_THREADS>(dot, red);
    if (threadIdx.x == 0) {
        h[r] = dot;
    }
}

// one warp per channel e: the forget and gain rows of e are contiguous over the rank, read coalesced by the lanes
static __global__ void gated_control_mix_f32(
        const float * __restrict__ cur, const float * __restrict__ msg, const float * __restrict__ h,
        const char * __restrict__ forget, const int64_t forget_nb1,
        const char * __restrict__ gain,   const int64_t gain_nb1,
        float * __restrict__ out, const int n, const int rank) {
    const int e    = blockIdx.x*(blockDim.x/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (e >= n) {
        return;
    }
    cur += (int64_t) blockIdx.y*n;
    msg += (int64_t) blockIdx.y*n;
    out += (int64_t) blockIdx.y*n;
    h   += (int64_t) blockIdx.y*rank;
    const float * wf = (const float *) (forget + e*forget_nb1);
    const float * wg = (const float *) (gain   + e*gain_nb1);
    float f = 0.0f, g = 0.0f;
    for (int r = lane; r < rank; r += WARP_SIZE) {
        const float hr = h[r];
        f += wf[r]*hr;
        g += wg[r]*hr;
    }
    f = warp_reduce_sum(f);
    g = warp_reduce_sum(g);
    if (lane == 0) {
        out[e] = cur[e] - tanhf(f)*cur[e] + tanhf(g)*msg[e];
    }
}

// many tokens (a prefill batch): the per-token kernels above would normalize both inputs once per output of the down
// projection, and give the mix one warp per output; instead
//   the norms once per token,
//   the down projection as a matmul over blocks of tokens with the inputs normalized on load, K split for enough blocks,
//   the mix over tiles of channels x tokens, the forget and gain rows staged through shared memory

static __global__ void gated_control_rms_f32(const float * __restrict__ cur, const float * __restrict__ msg, const float eps,
        float * __restrict__ rs, const int n) {
    __shared__ float red[32];
    cur += (int64_t) blockIdx.x*n;
    msg += (int64_t) blockIdx.x*n;
    float sc = 0.0f, sm = 0.0f;
    for (int i = threadIdx.x; i < n; i += GATED_CONTROL_THREADS) {
        sc += cur[i]*cur[i];
        sm += msg[i]*msg[i];
    }
    sc = block_reduce_sum<GATED_CONTROL_THREADS>(sc, red);
    sm = block_reduce_sum<GATED_CONTROL_THREADS>(sm, red);
    if (threadIdx.x == 0) {
        rs[2*blockIdx.x + 0] = rsqrtf(sc/n + eps);
        rs[2*blockIdx.x + 1] = rsqrtf(sm/n + eps);
    }
}

// part[s][t][r] = sum over the K slice s of down[r, k]*x[k, t], x = [cur*rs_cur; msg*rs_msg]; RT >= rank rows
template <int RT>
static __global__ void __launch_bounds__(256) gated_control_down_tok_f32(
        const char * __restrict__ down, const int64_t down_nb1,
        const float * __restrict__ cur, const float * __restrict__ msg, const float * __restrict__ rs,
        float * __restrict__ part, const int n, const int rank, const int64_t n_t, const int k_split) {
    constexpr int KC = 32, NC = 64, RPT = RT/16;
    __shared__ float ws[KC][RT + 4];
    __shared__ float vs[KC][NC + 4];

    const int     tid = threadIdx.x;
    const int     r0  = (tid / 16)*RPT;
    const int     c0  = (tid % 16)*4;
    const int64_t t0  = int64_t(blockIdx.x)*NC;
    const int     K   = 2*n;
    const int k_beg = blockIdx.y*k_split;
    const int k_end = min(K, k_beg + k_split);

    float acc[RPT][4] = {};

    for (int k0 = k_beg; k0 < k_end; k0 += KC) {
        for (int e = tid; e < RT*KC; e += 256) {
            const int r = e / KC, k = e % KC;
            ws[k][r] = r < rank ? ((const float *) (down + r*down_nb1))[k0 + k] : 0.0f;
        }
        // a chunk lies in one half: n is a multiple of KC
        const bool    is_msg = k0 >= n;
        const float * src    = is_msg ? msg : cur;
        const int     kk     = is_msg ? k0 - n : k0;
        for (int e = tid; e < NC*KC/4; e += 256) {
            const int     c = e / (KC/4), k = (e % (KC/4))*4;
            const int64_t t = t0 + c;
            float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < n_t) {
                const float s = rs[2*t + is_msg];
                x = *(const float4 *) (src + t*n + kk + k);
                x.x *= s; x.y *= s; x.z *= s; x.w *= s;
            }
            vs[k + 0][c] = x.x; vs[k + 1][c] = x.y; vs[k + 2][c] = x.z; vs[k + 3][c] = x.w;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < KC; ++k) {
            const float4 x = *(const float4 *) &vs[k][c0];
#pragma unroll
            for (int r = 0; r < RPT; ++r) {
                const float a = ws[k][r0 + r];
                acc[r][0] += a*x.x; acc[r][1] += a*x.y; acc[r][2] += a*x.z; acc[r][3] += a*x.w;
            }
        }
        __syncthreads();
    }

    part += int64_t(blockIdx.y)*n_t*rank;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int64_t t = t0 + c0 + c;
        if (t >= n_t) {
            break;
        }
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
            if (r0 + r < rank) {
                part[t*rank + r0 + r] = acc[r][c];
            }
        }
    }
}

static __global__ void gated_control_down_reduce_f32(const float * __restrict__ part, float * __restrict__ h,
        const int64_t ne, const int n_split) {
    const int64_t e = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (e >= ne) {
        return;
    }
    float sum = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        sum += part[s*ne + e];
    }
    h[e] = sum;
}

// a block is 256 channels x 32 tokens, one channel per thread: per rank step a thread reads its forget and gain weights
// (float4 over 4 ranks, the next 4 in flight) and the 32 h values (8 LDS.128, broadcast), then 64 FMAs
static constexpr int GATED_MIX_NT = 256, GATED_MIX_CH = GATED_MIX_NT, GATED_MIX_TOK = 32;

static __global__ void __launch_bounds__(GATED_MIX_NT) gated_control_mix_tok_f32(
        const float * __restrict__ cur, const float * __restrict__ msg, const float * __restrict__ h,
        const char * __restrict__ forget, const int64_t forget_nb1,
        const char * __restrict__ gain,   const int64_t gain_nb1,
        float * __restrict__ out, const int n, const int rank, const int64_t n_t) {
    extern __shared__ __align__(16) float hs[]; // [rank][GATED_MIX_TOK]

    const int     tid = threadIdx.x;
    const int     c   = blockIdx.x*GATED_MIX_CH + tid;
    const int64_t t0  = int64_t(blockIdx.y)*GATED_MIX_TOK;

    for (int i = tid; i < GATED_MIX_TOK*rank; i += GATED_MIX_NT) {
        const int     r = i / GATED_MIX_TOK, tt = i % GATED_MIX_TOK;
        const int64_t t = t0 + tt;
        hs[i] = t < n_t ? h[t*rank + r] : 0.0f;
    }
    __syncthreads();

    const bool ok = c < n;
    const float * wf = (const float *) (forget + (ok ? c : 0)*forget_nb1);
    const float * wg = (const float *) (gain   + (ok ? c : 0)*gain_nb1);

    float f[GATED_MIX_TOK] = {}, g[GATED_MIX_TOK] = {};
    // the weights of the next 4 ranks are read before the FMAs of these
    float4 na = __ldg((const float4 *) wf), nb = __ldg((const float4 *) wg);
    for (int r0 = 0; r0 < rank; r0 += 4) {
        const float4 a = na, b = nb;
        if (r0 + 4 < rank) {
            na = __ldg((const float4 *) (wf + r0 + 4));
            nb = __ldg((const float4 *) (wg + r0 + 4));
        }
        const float fa[4] = { a.x, a.y, a.z, a.w }, gb[4] = { b.x, b.y, b.z, b.w };
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const float4 * h4 = (const float4 *) (hs + (r0 + rr)*GATED_MIX_TOK);
#pragma unroll
            for (int q = 0; q < GATED_MIX_TOK/4; ++q) {
                const float4 v = h4[q];
                const float hv[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    f[4*q + k] += fa[rr]*hv[k];
                    g[4*q + k] += gb[rr]*hv[k];
                }
            }
        }
    }

    if (!ok) {
        return;
    }
#pragma unroll
    for (int tt = 0; tt < GATED_MIX_TOK; ++tt) {
        const int64_t t = t0 + tt;
        if (t >= n_t) {
            break;
        }
        const float cv = cur[t*n + c], mv = msg[t*n + c];
        out[t*n + c] = cv - tanhf(f[tt])*cv + tanhf(g[tt])*mv;
    }
}

static void ggml_cuda_op_gated_control_tok(ggml_backend_cuda_context & ctx,
        const float * cur, const float * msg, float eps, const ggml_tensor * down, float * h,
        const ggml_tensor * forget, const ggml_tensor * gain, float * out, const int n, const int rank, const int64_t n_t) {
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<float> rs(ctx.pool(), 2*n_t);
    gated_control_rms_f32<<<n_t, GATED_CONTROL_THREADS, 0, stream>>>(cur, msg, eps, rs.get(), n);

    const int64_t n_col_blocks = (n_t + 63)/64;
    const int     n_sm         = ggml_cuda_info().devices[ctx.device].nsm;
    const int     K            = 2*n;
    int n_split = (int) std::min<int64_t>(K/32, std::max<int64_t>(1, (2*n_sm + n_col_blocks - 1)/n_col_blocks));
    const int k_split = ((K/32 + n_split - 1)/n_split)*32;
    n_split = (K + k_split - 1)/k_split;
    ggml_cuda_pool_alloc<float> part(ctx.pool(), int64_t(n_split)*n_t*rank);
    gated_control_down_tok_f32<64><<<dim3(n_col_blocks, n_split), 256, 0, stream>>>(
        (const char *) down->data, down->nb[1], cur, msg, rs.get(), part.get(), n, rank, n_t, k_split);
    const int64_t ne = n_t*rank;
    gated_control_down_reduce_f32<<<(ne + 255)/256, 256, 0, stream>>>(part.get(), h, ne, n_split);

    gated_control_mix_tok_f32<<<dim3((n + GATED_MIX_CH - 1)/GATED_MIX_CH, (n_t + GATED_MIX_TOK - 1)/GATED_MIX_TOK),
            GATED_MIX_NT, GATED_MIX_TOK*rank*sizeof(float), stream>>>(
        cur, msg, h, (const char *) forget->data, forget->nb[1], (const char *) gain->data, gain->nb[1], out, n, rank, n_t);
}

void ggml_cuda_op_gated_control(ggml_backend_cuda_context & ctx,
        const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * down, ggml_tensor * h,
        const ggml_tensor * forget, const ggml_tensor * gain, ggml_tensor * out) {
    const int n    = (int) cur->ne[0];
    const int rank = (int) down->ne[1];
    const int n_t  = (int) (ggml_nelements(cur)/n);

    GGML_ASSERT(ggml_is_contiguous(cur) && ggml_is_contiguous(msg) && ggml_is_contiguous(h) && ggml_is_contiguous(out));
    GGML_ASSERT(down->ne[0] == 2*n && forget->ne[0] == rank && gain->ne[0] == rank && forget->ne[1] == n && gain->ne[1] == n);

    if (n_t > 64 && n % 32 == 0 && rank <= 64 && rank % 4 == 0 && forget->nb[1] % 16 == 0 && gain->nb[1] % 16 == 0 && down->nb[0] == sizeof(float) &&
            forget->nb[0] == sizeof(float) && gain->nb[0] == sizeof(float)) {
        ggml_cuda_op_gated_control_tok(ctx, (const float *) cur->data, (const float *) msg->data, eps, down, (float *) h->data,
            forget, gain, (float *) out->data, n, rank, n_t);
        return;
    }

    cudaStream_t stream = ctx.stream();

    gated_control_down_f32<<<dim3(rank, n_t), GATED_CONTROL_THREADS, 0, stream>>>(
        (const float *) cur->data, (const float *) msg->data, eps,
        (const char *) down->data, down->nb[1],
        (float *) h->data, n);

    const int warps = 8;
    gated_control_mix_f32<<<dim3((n + warps - 1)/warps, n_t), warps*WARP_SIZE, 0, stream>>>(
        (const float *) cur->data, (const float *) msg->data, (const float *) h->data,
        (const char *) forget->data, forget->nb[1],
        (const char *) gain->data,   gain->nb[1],
        (float *) out->data, n, rank);
}
