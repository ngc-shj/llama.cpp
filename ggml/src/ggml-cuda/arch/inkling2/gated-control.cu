#include "gated-control.cuh"

#include <map>
#include <mutex>

// a low-rank gate on two vectors, per token:
//   h   = down^T [rms_norm(cur); rms_norm(msg)]           down [2n, rank]
//   out = cur - tanh(forget^T h)*cur + tanh(gain^T h)*msg  forget, gain [rank, n]
// two kernels: the down projection needs all of both norms, the gated mix needs all of h

static constexpr int GATED_CONTROL_THREADS = 256;

// controls of the same shape launched together, job j in blockIdx.z: the q, k and v controls of a looped layer are small
// grids each (rank blocks per token), so three launches leave the GPU mostly idle
struct gated_control_jobs {
    const float * cur[GATED_CONTROL_MAX_JOBS];
    const float * msg[GATED_CONTROL_MAX_JOBS];
    const char  * down[GATED_CONTROL_MAX_JOBS];
    int64_t       down_nb1[GATED_CONTROL_MAX_JOBS];
    float       * h[GATED_CONTROL_MAX_JOBS];
    const char  * forget[GATED_CONTROL_MAX_JOBS];
    int64_t       forget_nb1[GATED_CONTROL_MAX_JOBS];
    const char  * gain[GATED_CONTROL_MAX_JOBS];
    int64_t       gain_nb1[GATED_CONTROL_MAX_JOBS];
    float       * out[GATED_CONTROL_MAX_JOBS];
    // the norm after the control, see gated_control_mix_f32; nw[j] null: none
    const float * nw[GATED_CONTROL_MAX_JOBS];
    float         neps[GATED_CONTROL_MAX_JOBS];
    float       * nout[GATED_CONTROL_MAX_JOBS];
    float        * part;  // [job][token][block] sums of squares
    unsigned int * count; // [job][token] blocks done, zero between launches
};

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

// one block per output r of the down projection and token, one pass: the norms factor out of the two halves of the
// dot product, so the sums of squares and the two half dots are gathered together and reduced once
static __global__ void gated_control_down_f32(const gated_control_jobs jobs, const float eps, const int n) {
    constexpr int NW = GATED_CONTROL_THREADS/WARP_SIZE;
    __shared__ float red[4][NW];
    const int r    = blockIdx.x;
    const int rank = gridDim.x;
    const int j    = blockIdx.z;
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    const float * cur = jobs.cur[j] + (int64_t) blockIdx.y*n;
    const float * msg = jobs.msg[j] + (int64_t) blockIdx.y*n;
    float       * h   = jobs.h[j]   + (int64_t) blockIdx.y*rank;
    const float * w   = (const float *) (jobs.down[j] + r*jobs.down_nb1[j]);

    float sc = 0.0f, sm = 0.0f, dc = 0.0f, dm = 0.0f;
    if (n % 4 == 0 && uintptr_t(cur) % 16 == 0 && uintptr_t(msg) % 16 == 0 && uintptr_t(w) % 16 == 0) {
        const int n4 = n/4;
        for (int i = threadIdx.x; i < n4; i += GATED_CONTROL_THREADS) {
            const float4 c = ((const float4 *) cur)[i], m = ((const float4 *) msg)[i];
            const float4 wc = ((const float4 *) w)[i], wm = ((const float4 *) (w + n))[i];
            sc += c.x*c.x + c.y*c.y + c.z*c.z + c.w*c.w;
            sm += m.x*m.x + m.y*m.y + m.z*m.z + m.w*m.w;
            dc += wc.x*c.x + wc.y*c.y + wc.z*c.z + wc.w*c.w;
            dm += wm.x*m.x + wm.y*m.y + wm.z*m.z + wm.w*m.w;
        }
    } else {
        for (int i = threadIdx.x; i < n; i += GATED_CONTROL_THREADS) {
            sc += cur[i]*cur[i];
            sm += msg[i]*msg[i];
            dc += w[i]*cur[i];
            dm += w[n + i]*msg[i];
        }
    }
    sc = warp_reduce_sum(sc);
    sm = warp_reduce_sum(sm);
    dc = warp_reduce_sum(dc);
    dm = warp_reduce_sum(dm);
    if (lane == 0) {
        red[0][warp] = sc; red[1][warp] = sm; red[2][warp] = dc; red[3][warp] = dm;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sc = sm = dc = dm = 0.0f;
#pragma unroll
        for (int k = 0; k < NW; ++k) {
            sc += red[0][k]; sm += red[1][k]; dc += red[2][k]; dm += red[3][k];
        }
        h[r] = dc*rsqrtf(sc/n + eps) + dm*rsqrtf(sm/n + eps);
    }
}

static constexpr int GATED_CONTROL_TOK = 4;

// one warp per channel e and group of GATED_CONTROL_TOK tokens: the forget and gain rows of e are contiguous over the
// rank, read coalesced by the lanes once for the group, with h, cur and msg loaded before the first FMA. With the norm,
// the row of a token is spread over the blocks: each block adds up the squares of its channels, and the last block of
// the row to finish (a counter per row) sums those and writes the normalized row; the counter goes back to zero for the
// next launch. One block is usually last for all rows of its group: warp t sums the partials of row t, in the order
// of a 256-thread block reducing them (thread b takes b, b + 256, ..., then the warps' sums in order), and all threads
// then write the rows
static constexpr int GATED_MIX_WARPS = 8;
static constexpr int GATED_MIX_RITERS = 2; // rank up to 64 held in registers

static __global__ void __launch_bounds__(256) gated_control_mix_f32(const gated_control_jobs jobs, const int n, const int rank, const int n_t) {
    constexpr int NT = GATED_CONTROL_TOK, RI = GATED_MIX_RITERS, NWB = GATED_MIX_WARPS;
    __shared__ float red[NT][NWB];
    __shared__ bool  last[NT];
    __shared__ float scale[NT];
    const int warp = threadIdx.x / WARP_SIZE;
    const int e    = blockIdx.x*NWB + warp;
    const int lane = threadIdx.x % WARP_SIZE;
    const int j  = blockIdx.z;
    const int t0 = blockIdx.y*NT;
    const int nt = min(NT, n_t - t0);
    float v[NT] = {};
    if (e < n) {
        const float * wf = (const float *) (jobs.forget[j] + e*jobs.forget_nb1[j]);
        const float * wg = (const float *) (jobs.gain[j]   + e*jobs.gain_nb1[j]);
        const float * h  = jobs.h[j] + (int64_t) t0*rank;
        float f[NT] = {}, g[NT] = {};
        float cv[NT], mv[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < nt) {
                cv[t] = jobs.cur[j][(int64_t) (t0 + t)*n + e];
                mv[t] = jobs.msg[j][(int64_t) (t0 + t)*n + e];
            }
        }
        if (rank <= RI*WARP_SIZE) {
            float a[RI], b[RI], hr[RI][NT];
#pragma unroll
            for (int u = 0; u < RI; ++u) {
                const int r = lane + u*WARP_SIZE;
                if (r < rank) {
                    a[u] = wf[r]; b[u] = wg[r];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (t < nt) {
                            hr[u][t] = h[(int64_t) t*rank + r];
                        }
                    }
                }
            }
#pragma unroll
            for (int u = 0; u < RI; ++u) {
                const int r = lane + u*WARP_SIZE;
                if (r < rank) {
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (t < nt) {
                            f[t] += a[u]*hr[u][t];
                            g[t] += b[u]*hr[u][t];
                        }
                    }
                }
            }
        } else {
            for (int r = lane; r < rank; r += WARP_SIZE) {
                const float a = wf[r], b = wg[r];
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t < nt) {
                        const float hv = h[(int64_t) t*rank + r];
                        f[t] += a*hv;
                        g[t] += b*hv;
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < nt) {
                f[t] = warp_reduce_sum(f[t]);
                g[t] = warp_reduce_sum(g[t]);
                v[t] = cv[t] - tanhf(f[t])*cv[t] + tanhf(g[t])*mv[t];
                if (lane == 0) {
                    jobs.out[j][(int64_t) (t0 + t)*n + e] = v[t];
                }
            }
        }
    }
    const float * nw = jobs.nw[j];
    if (nw == nullptr) {
        return;
    }

    __threadfence();
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            red[t][warp] = v[t]*v[t];
        }
    }
    __syncthreads();
    if (threadIdx.x < nt) {
        const int     t   = threadIdx.x;
        const int64_t row = (int64_t) j*n_t + t0 + t;
        float s = 0.0f;
        for (int w = 0; w < NWB; ++w) {
            s += red[t][w];
        }
        jobs.part[row*gridDim.x + blockIdx.x] = s;
        __threadfence();
        last[t] = atomicAdd(jobs.count + row, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    bool any = false;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        any |= t < nt && last[t];
    }
    if (!any) {
        return;
    }
    __threadfence();
    // the rows this block is last for, reduced side by side, each in the order of a 256-thread block reducing it alone
    // (thread b takes b, b + 256, ..., then the warps' sums in order); the other blocks wrote through L2, read past L1
    float x[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        x[t] = 0.0f;
        if (t < nt && last[t]) {
            const int64_t row = (int64_t) j*n_t + t0 + t;
            for (int b = threadIdx.x; b < gridDim.x; b += blockDim.x) {
                x[t] += __ldcg(jobs.part + row*gridDim.x + b);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        x[t] = warp_reduce_sum(x[t]);
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            red[t][warp] = x[t];
        }
    }
    __syncthreads();
    if (threadIdx.x < nt && last[threadIdx.x]) {
        const int t = threadIdx.x;
        float s = 0.0f;
        for (int w = 0; w < NWB; ++w) {
            s += red[t][w];
        }
        scale[t] = rsqrtf(s/n + jobs.neps[j]);
        jobs.count[(int64_t) j*n_t + t0 + t] = 0;
    }
    __syncthreads();
    // up to NT rows of n written by one block: float4 when aligned, the loads of the rows side by side
    bool vec = n % 4 == 0 && uintptr_t(nw) % 16 == 0;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < nt && last[t]) {
            vec = vec && uintptr_t(jobs.out[j] + (int64_t) (t0 + t)*n) % 16 == 0 && uintptr_t(jobs.nout[j] + (int64_t) (t0 + t)*n) % 16 == 0;
        }
    }
    if (vec) {
        for (int c = threadIdx.x; c < n/4; c += blockDim.x) {
            const float4 wv = ((const float4 *) nw)[c];
            float4 o[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < nt && last[t]) {
                    o[t] = __ldcg((const float4 *) (jobs.out[j] + (int64_t) (t0 + t)*n) + c);
                }
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < nt && last[t]) {
                    // nout may be out itself: each element is read before it is written, by the same thread
                    const float sc = scale[t];
                    float4 r;
                    r.x = sc*o[t].x*wv.x; r.y = sc*o[t].y*wv.y; r.z = sc*o[t].z*wv.z; r.w = sc*o[t].w*wv.w;
                    ((float4 *) (jobs.nout[j] + (int64_t) (t0 + t)*n))[c] = r;
                }
            }
        }
        return;
    }
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < nt && last[t]) {
                const float * out  = jobs.out[j]  + (int64_t) (t0 + t)*n;
                float       * nout = jobs.nout[j] + (int64_t) (t0 + t)*n;
                // nout may be out itself: each element is read before it is written, by the same thread
                nout[c] = scale[t]*__ldcg(out + c)*nw[c];
            }
        }
    }
}

// the row counters of the norm, per device and stream; zeroed once when they are made, after that each launch leaves
// them at zero (inside a graph capture the memset becomes part of the graph, which is harmless)
static unsigned int * gated_control_counters(cudaStream_t stream) {
    static std::mutex mutex;
    static std::map<std::pair<int, cudaStream_t>, unsigned int *> counters;
    std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_pair(ggml_cuda_get_device(), stream);
    auto it = counters.find(key);
    if (it == counters.end()) {
        unsigned int * p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, GATED_CONTROL_MAX_JOBS*64*sizeof(unsigned int)));
        CUDA_CHECK(cudaMemsetAsync(p, 0, GATED_CONTROL_MAX_JOBS*64*sizeof(unsigned int), stream));
        it = counters.emplace(key, p).first;
    }
    return it->second;
}

// many tokens (a prefill batch): the per-token kernels above would normalize both inputs once per output of the down
// projection, and give the mix one warp per output; instead
//   the down projection as a matmul over blocks of tokens on the raw inputs, K split within each half, with the sums of
//   squares of the halves gathered on the way so the reduction applies the two norms,
//   the mix over tiles of channels x tokens, the forget and gain rows staged through shared memory

// part[s][t][r] = sum over the K slice s of down[r, k]*x[k, t], x = [cur; msg] unnormalized, and sq[s][t] the sum of the
// squares of the slice: the norms of the two halves are applied by the reduction (the rms pass over the inputs is gone).
// Slices 0 .. n_half - 1 cover cur, the rest msg, k_split each; RT >= rank rows
template <int RT>
static __global__ void __launch_bounds__(256) gated_control_down_tok_f32(
        const char * __restrict__ down, const int64_t down_nb1,
        const float * __restrict__ cur, const float * __restrict__ msg,
        float * __restrict__ part, float * __restrict__ sq, const int n, const int rank, const int64_t n_t, const int k_split,
        const int n_half) {
    constexpr int KC = 32, NC = 64, RPT = RT/16;
    __shared__ float ws[KC][RT + 4];
    __shared__ float vs[KC][NC + 4];

    const int     tid = threadIdx.x;
    const int     r0  = (tid / 16)*RPT;
    const int     c0  = (tid % 16)*4;
    const int64_t t0  = int64_t(blockIdx.x)*NC;
    const int s_idx = blockIdx.y;
    const int k_beg = s_idx < n_half ? s_idx*k_split : n + (s_idx - n_half)*k_split;
    const int k_end = min(s_idx < n_half ? n : 2*n, k_beg + k_split);

    float acc[RPT][4] = {};
    float sqt = 0.0f; // the sum of squares of token t0 + tid over the slice (tid < NC)

    // the next chunk is read into registers while this one is multiplied
    constexpr int NWL = RT*KC/256, NXL = NC*KC/4/256;
    static_assert(RT*KC % 256 == 0 && NC*KC/4 % 256 == 0, "bad chunk");
    float wl[NWL]; float4 xl[NXL];
    auto load = [&](const int k0) {
#pragma unroll
        for (int u = 0; u < NWL; ++u) {
            const int e = u*256 + tid, r = e / KC, k = e % KC;
            wl[u] = r < rank ? ((const float *) (down + r*down_nb1))[k0 + k] : 0.0f;
        }
        // a chunk lies in one half: n is a multiple of KC
        const bool    is_msg = k0 >= n;
        const float * src    = is_msg ? msg : cur;
        const int     kk     = is_msg ? k0 - n : k0;
#pragma unroll
        for (int u = 0; u < NXL; ++u) {
            const int     e = u*256 + tid, c = e / (KC/4), k = (e % (KC/4))*4;
            const int64_t t = t0 + c;
            xl[u] = t < n_t ? *(const float4 *) (src + t*n + kk + k) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    if (k_beg < k_end) {
        load(k_beg);
    }
    for (int k0 = k_beg; k0 < k_end; k0 += KC) {
#pragma unroll
        for (int u = 0; u < NWL; ++u) {
            const int e = u*256 + tid;
            ws[e % KC][e / KC] = wl[u];
        }
#pragma unroll
        for (int u = 0; u < NXL; ++u) {
            const int e = u*256 + tid, c = e / (KC/4), k = (e % (KC/4))*4;
            vs[k + 0][c] = xl[u].x; vs[k + 1][c] = xl[u].y; vs[k + 2][c] = xl[u].z; vs[k + 3][c] = xl[u].w;
        }
        __syncthreads();
        if (k0 + KC < k_end) {
            load(k0 + KC);
        }
        if (tid < NC) {
#pragma unroll
            for (int k = 0; k < KC; ++k) {
                sqt += vs[k][tid]*vs[k][tid];
            }
        }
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

    if (tid < NC && t0 + tid < n_t) {
        sq[int64_t(s_idx)*n_t + t0 + tid] = sqt;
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

// h[t][r] = rs_cur(t)*(sum over the cur slices) + rs_msg(t)*(sum over the msg slices), rs = rsqrt(mean square + eps)
static __global__ void gated_control_down_reduce_f32(const float * __restrict__ part, const float * __restrict__ sq,
        float * __restrict__ h, const int64_t n_t, const int rank, const int n_half, const int n, const float eps) {
    const int64_t e = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (e >= n_t*rank) {
        return;
    }
    const int64_t t  = e / rank;
    const int64_t ne = n_t*rank;
    float pc = 0.0f, pm = 0.0f, sc = 0.0f, sm = 0.0f;
    for (int s = 0; s < n_half; ++s) {
        pc += part[s*ne + e];
        sc += sq[s*n_t + t];
    }
    for (int s = n_half; s < 2*n_half; ++s) {
        pm += part[s*ne + e];
        sm += sq[s*n_t + t];
    }
    h[e] = rsqrtf(sc/n + eps)*pc + rsqrtf(sm/n + eps)*pm;
}

// a block is 256 channels x 32 tokens, one channel per thread: per rank step a thread reads its forget and gain weights
// from the transposed copies [rank][n] (adjacent threads, adjacent channels: coalesced; the rows of the weights were
// 256 bytes apart per thread), the next 4 ranks in flight, and the 32 h values (8 LDS.128, broadcast), then 64 FMAs
static constexpr int GATED_MIX_NT = 256, GATED_MIX_CH = GATED_MIX_NT, GATED_MIX_TOK = 32;

static __global__ void __launch_bounds__(GATED_MIX_NT) gated_control_mix_tok_f32(
        const float * __restrict__ cur, const float * __restrict__ msg, const float * __restrict__ h,
        const float * __restrict__ forget_t, const float * __restrict__ gain_t,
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
    const float * wf = forget_t + (ok ? c : 0);
    const float * wg = gain_t   + (ok ? c : 0);

    float f[GATED_MIX_TOK] = {}, g[GATED_MIX_TOK] = {};
    // the weights of the next 4 ranks are read before the FMAs of these
    float na[4], nb[4];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        na[rr] = __ldg(wf + int64_t(rr)*n);
        nb[rr] = __ldg(wg + int64_t(rr)*n);
    }
    for (int r0 = 0; r0 < rank; r0 += 4) {
        float fa[4], gb[4];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            fa[rr] = na[rr];
            gb[rr] = nb[rr];
        }
        if (r0 + 4 < rank) {
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                na[rr] = __ldg(wf + int64_t(r0 + 4 + rr)*n);
                nb[rr] = __ldg(wg + int64_t(r0 + 4 + rr)*n);
            }
        }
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

// w [n][rank] (rows of nb1 bytes) -> wt [rank][n]
static __global__ void gated_control_transpose_f32(const char * __restrict__ w, const int64_t nb1, float * __restrict__ wt,
        const int n, const int rank) {
    __shared__ float tile[32][33];
    const int c0 = blockIdx.x*32, r0 = blockIdx.y*32;
    for (int i = threadIdx.y; i < 32; i += blockDim.y) {
        const int c = c0 + i, r = r0 + threadIdx.x;
        tile[i][threadIdx.x] = c < n && r < rank ? ((const float *) (w + c*nb1))[r] : 0.0f;
    }
    __syncthreads();
    for (int i = threadIdx.y; i < 32; i += blockDim.y) {
        const int r = r0 + i, c = c0 + threadIdx.x;
        if (r < rank && c < n) {
            wt[int64_t(r)*n + c] = tile[threadIdx.x][i];
        }
    }
}

static void ggml_cuda_op_gated_control_tok(ggml_backend_cuda_context & ctx,
        const float * cur, const float * msg, float eps, const ggml_tensor * down, float * h,
        const ggml_tensor * forget, const ggml_tensor * gain, float * out, const int n, const int rank, const int64_t n_t) {
    cudaStream_t stream = ctx.stream();

    // K split into slices of whole chunks within each half, enough blocks for the SMs
    const int64_t n_col_blocks = (n_t + 63)/64;
    const int     n_sm         = ggml_cuda_info().devices[ctx.device].nsm;
    int n_half = (int) std::min<int64_t>(n/32, std::max<int64_t>(1, (n_sm + n_col_blocks - 1)/n_col_blocks));
    const int k_split = ((n/32 + n_half - 1)/n_half)*32;
    n_half = (n + k_split - 1)/k_split;
    ggml_cuda_pool_alloc<float> part(ctx.pool(), int64_t(2*n_half)*n_t*rank);
    ggml_cuda_pool_alloc<float> sq(ctx.pool(), int64_t(2*n_half)*n_t);
    gated_control_down_tok_f32<64><<<dim3(n_col_blocks, 2*n_half), 256, 0, stream>>>(
        (const char *) down->data, down->nb[1], cur, msg, part.get(), sq.get(), n, rank, n_t, k_split, n_half);
    const int64_t ne = n_t*rank;
    gated_control_down_reduce_f32<<<(ne + 255)/256, 256, 0, stream>>>(part.get(), sq.get(), h, n_t, rank, n_half, n, eps);

    GGML_ASSERT(rank % 4 == 0);
    ggml_cuda_pool_alloc<float> forget_t(ctx.pool(), int64_t(rank)*n), gain_t(ctx.pool(), int64_t(rank)*n);
    const dim3 tgrid((n + 31)/32, (rank + 31)/32);
    gated_control_transpose_f32<<<tgrid, dim3(32, 8), 0, stream>>>((const char *) forget->data, forget->nb[1], forget_t.get(), n, rank);
    gated_control_transpose_f32<<<tgrid, dim3(32, 8), 0, stream>>>((const char *) gain->data,   gain->nb[1],   gain_t.get(),   n, rank);
    gated_control_mix_tok_f32<<<dim3((n + GATED_MIX_CH - 1)/GATED_MIX_CH, (n_t + GATED_MIX_TOK - 1)/GATED_MIX_TOK),
            GATED_MIX_NT, GATED_MIX_TOK*rank*sizeof(float), stream>>>(
        cur, msg, h, forget_t.get(), gain_t.get(), out, n, rank, n_t);
}

void ggml_cuda_op_gated_control_n(ggml_backend_cuda_context & ctx, const int n_jobs,
        const ggml_tensor * const * cur, const ggml_tensor * const * msg, float eps,
        const ggml_tensor * const * down, ggml_tensor * const * h,
        const ggml_tensor * const * forget, const ggml_tensor * const * gain, ggml_tensor * const * out,
        const ggml_tensor * const * nw, const float * neps, ggml_tensor * const * nout) {
    GGML_ASSERT(n_jobs >= 1 && n_jobs <= GATED_CONTROL_MAX_JOBS);
    const int n    = (int) cur[0]->ne[0];
    const int rank = (int) down[0]->ne[1];
    const int n_t  = (int) (ggml_nelements(cur[0])/n);

    ggml_cuda_pool_alloc<float> h_scratch(ctx.pool());
    if (n_jobs > 1) {
        h_scratch.alloc((size_t) n_jobs*rank*n_t);
    }

    gated_control_jobs jobs = {};
    for (int j = 0; j < n_jobs; ++j) {
        GGML_ASSERT(ggml_is_contiguous(cur[j]) && ggml_is_contiguous(msg[j]) && ggml_is_contiguous(h[j]) && ggml_is_contiguous(out[j]));
        GGML_ASSERT(cur[j]->ne[0] == n && ggml_nelements(cur[j]) == (int64_t) n*n_t && down[j]->ne[1] == rank);
        GGML_ASSERT(down[j]->ne[0] == 2*n && forget[j]->ne[0] == rank && gain[j]->ne[0] == rank && forget[j]->ne[1] == n && gain[j]->ne[1] == n);
        jobs.cur[j]        = (const float *) cur[j]->data;
        jobs.msg[j]        = (const float *) msg[j]->data;
        jobs.down[j]       = (const char *) down[j]->data;
        jobs.down_nb1[j]   = down[j]->nb[1];
        jobs.h[j]          = n_jobs > 1 ? h_scratch.get() + (size_t) j*rank*n_t : (float *) h[j]->data;
        jobs.forget[j]     = (const char *) forget[j]->data;
        jobs.forget_nb1[j] = forget[j]->nb[1];
        jobs.gain[j]       = (const char *) gain[j]->data;
        jobs.gain_nb1[j]   = gain[j]->nb[1];
        jobs.out[j]        = (float *) out[j]->data;
        if (nout && nout[j]) {
            GGML_ASSERT(n_t <= 64 && ggml_is_contiguous(nout[j]) && ggml_nelements(nout[j]) == (int64_t) n*n_t);
            GGML_ASSERT(ggml_is_contiguous(nw[j]) && ggml_nelements(nw[j]) == n && nw[j]->type == GGML_TYPE_F32);
            jobs.nw[j]   = (const float *) nw[j]->data;
            jobs.neps[j] = neps[j];
            jobs.nout[j] = (float *) nout[j]->data;
        }
    }

    cudaStream_t stream = ctx.stream();
    const int n_blocks = (n + GATED_MIX_WARPS - 1)/GATED_MIX_WARPS;

    ggml_cuda_pool_alloc<float> part(ctx.pool());
    if (nout) {
        part.alloc((size_t) n_jobs*n_t*n_blocks);
        jobs.part  = part.get();
        jobs.count = gated_control_counters(stream);
    }

    gated_control_down_f32<<<dim3(rank, n_t, n_jobs), GATED_CONTROL_THREADS, 0, stream>>>(jobs, eps, n);

    gated_control_mix_f32<<<dim3(n_blocks, (n_t + GATED_CONTROL_TOK - 1)/GATED_CONTROL_TOK, n_jobs), GATED_MIX_WARPS*WARP_SIZE, 0, stream>>>(jobs, n, rank, n_t);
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

    ggml_cuda_op_gated_control_n(ctx, 1, &cur, &msg, eps, &down, &h, &forget, &gain, &out);
}
