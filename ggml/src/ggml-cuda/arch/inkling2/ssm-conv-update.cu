#include "ssm-conv-update.cuh"
#include "../../cpy.cuh"

// causal conv with its state update and a scaled residual, for few tokens per sequence:
//   x     = concat(past, cur^T)              past [d_conv - 1, nr, n_s], cur^T [n_t, nr, n_s]
//   state = x[n_t:]                          the last d_conv - 1 columns, channel-major per sequence
//   out   = scale*(res + ssm_conv(x, w))     res [nr, n_t*n_s]
// optionally plus a second residual after the scale (no norm then), or normalized per head of SSM_CONV_UPDATE_THREADS channels (l2_norm or rms_norm of the head)
// one thread per channel: the concat, the state copy, the conv, the add, the scale and the norm are one kernel
#define SSM_CONV_UPDATE_THREADS 128

struct ssm_conv_update_args {
    const char * past;  int64_t past_nb1, past_nb2;
    const char * cur;   int64_t cur_nb0, cur_nb1, cur_nb2;
    const char * w;     int64_t w_nb1;
    const char * res;   int64_t res_nb1;
    const char * res2;  int64_t res2_nb1;
    const char * dyn;   int64_t dyn_nb1; int head_size;
    char       * state; int kw; int64_t slot_nb, chan_nb, seq_nb;
    char       * out;   int64_t out_nb1;
    int nr, n_t; float scale, eps;
};

// block bx of the channels of sequence s
template <int d_conv, int norm>
static __device__ __forceinline__ void ssm_conv_update_res_block(const ssm_conv_update_args & a, const int bx, const int s) {
    const char * __restrict__ past = a.past;  const int64_t past_nb1 = a.past_nb1, past_nb2 = a.past_nb2;
    const char * __restrict__ cur  = a.cur;   const int64_t cur_nb0 = a.cur_nb0, cur_nb1 = a.cur_nb1, cur_nb2 = a.cur_nb2;
    const char * __restrict__ w    = a.w;     const int64_t w_nb1 = a.w_nb1;
    const char * __restrict__ res  = a.res;   const int64_t res_nb1 = a.res_nb1;
    const char * __restrict__ res2 = a.res2;  const int64_t res2_nb1 = a.res2_nb1;
    const char * __restrict__ dyn  = a.dyn;   const int64_t dyn_nb1 = a.dyn_nb1; const int head_size = a.head_size;
    char * __restrict__ state = a.state; const int kw = a.kw; const int64_t slot_nb = a.slot_nb, chan_nb = a.chan_nb, seq_nb = a.seq_nb;
    char * __restrict__ out   = a.out;   const int64_t out_nb1 = a.out_nb1;
    const int nr = a.nr, n_t = a.n_t; const float scale = a.scale, eps = a.eps;

    const int c = bx*blockDim.x + threadIdx.x;
    __shared__ float red[SSM_CONV_UPDATE_THREADS/WARP_SIZE];

    const bool active = c < nr;

    float win[d_conv];
    float wc[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; ++j) {
        wc[j] = active ? ((const float *) (w + c*w_nb1))[j] : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < d_conv - 1; ++j) {
        win[j] = active ? ((const float *) (past + c*past_nb1 + s*past_nb2))[j] : 0.0f;
    }

    for (int t = 0; t < n_t; ++t) {
        win[d_conv - 1] = active ? *(const float *) (cur + t*cur_nb0 + c*cur_nb1 + s*cur_nb2) : 0.0f;

        const int64_t tok = (int64_t) s*n_t + t;

        float sum = 0.0f;
        if (dyn) {
            // the input-dependent taps of the head: lag l reads the window d_conv - 1 - l back
            const float * tap = (const float *) (dyn + tok*dyn_nb1) + (c/head_size)*d_conv;
#pragma unroll
            for (int j = 0; j < d_conv; ++j) {
                sum += win[j]*(wc[j] + (active ? tap[d_conv - 1 - j] : 0.0f));
            }
        } else {
#pragma unroll
            for (int j = 0; j < d_conv; ++j) {
                sum += win[j]*wc[j];
            }
        }

        float y = active ? scale*(((const float *) (res + tok*res_nb1))[c] + sum) : 0.0f;

        if constexpr (norm != 0) {
            // the block is one head: reduce the squares over it
            float sq = warp_reduce_sum(y*y);
            if (threadIdx.x % WARP_SIZE == 0) {
                red[threadIdx.x / WARP_SIZE] = sq;
            }
            __syncthreads();
            sq = 0.0f;
#pragma unroll
            for (int k = 0; k < SSM_CONV_UPDATE_THREADS/WARP_SIZE; ++k) {
                sq += red[k];
            }
            __syncthreads();
            // l2_norm: x/max(|x|, eps), rms_norm: x/sqrt(mean(x^2) + eps)
            y *= norm == 1 ? rsqrtf(fmaxf(sq, eps*eps)) : rsqrtf(sq/SSM_CONV_UPDATE_THREADS + eps);
        }

        if (active) {
            if (res2) {
                y += ((const float *) (res2 + tok*res2_nb1))[c];
            }
            ((float *) (out + tok*out_nb1))[c] = y;
        }

#pragma unroll
        for (int j = 0; j < d_conv - 1; ++j) {
            win[j] = win[j + 1];
        }

        // the window after token t is rollback slot n_t - 1 - t, for the last kw tokens
        if (active && t >= n_t - kw) {
            float * st = (float *) (state + (n_t - 1 - t)*slot_nb + c*chan_nb + s*seq_nb);
#pragma unroll
            for (int j = 0; j < d_conv - 1; ++j) {
                st[j] = win[j];
            }
        }
    }
}

// the same for up to SSM_CONV_UPDATE_NT tokens (a verify step): every load of the tokens is issued before the first
// conv, and the norms of the tokens are reduced side by side with one barrier; each output keeps the expressions and
// the order of ssm_conv_update_res_block, so both round alike
#define SSM_CONV_UPDATE_NT 4

template <int d_conv, int norm>
static __device__ __forceinline__ void ssm_conv_update_res_block_nt(const ssm_conv_update_args & a, const int bx, const int s) {
    constexpr int NT = SSM_CONV_UPDATE_NT, NW = SSM_CONV_UPDATE_THREADS/WARP_SIZE;
    const char * __restrict__ past = a.past;  const int64_t past_nb1 = a.past_nb1, past_nb2 = a.past_nb2;
    const char * __restrict__ cur  = a.cur;   const int64_t cur_nb0 = a.cur_nb0, cur_nb1 = a.cur_nb1, cur_nb2 = a.cur_nb2;
    const char * __restrict__ w    = a.w;     const int64_t w_nb1 = a.w_nb1;
    const char * __restrict__ res  = a.res;   const int64_t res_nb1 = a.res_nb1;
    const char * __restrict__ res2 = a.res2;  const int64_t res2_nb1 = a.res2_nb1;
    const char * __restrict__ dyn  = a.dyn;   const int64_t dyn_nb1 = a.dyn_nb1; const int head_size = a.head_size;
    char * __restrict__ state = a.state; const int kw = a.kw; const int64_t slot_nb = a.slot_nb, chan_nb = a.chan_nb, seq_nb = a.seq_nb;
    char * __restrict__ out   = a.out;   const int64_t out_nb1 = a.out_nb1;
    const int nr = a.nr, n_t = a.n_t; const float scale = a.scale, eps = a.eps;

    const int c = bx*blockDim.x + threadIdx.x;
    __shared__ float red[NT][NW];

    const bool active = c < nr;

    // x = concat(past, cur^T) of this channel: the window of token t is x[t .. t + d_conv - 1]
    float x[d_conv - 1 + NT];
    float wc[d_conv];
    float rv[NT], r2[NT], tap[NT][d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; ++j) {
        wc[j] = active ? ((const float *) (w + c*w_nb1))[j] : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < d_conv - 1; ++j) {
        x[j] = active ? ((const float *) (past + c*past_nb1 + s*past_nb2))[j] : 0.0f;
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < n_t) {
            const int64_t tok = (int64_t) s*n_t + t;
            x[d_conv - 1 + t] = active ? *(const float *) (cur + t*cur_nb0 + c*cur_nb1 + s*cur_nb2) : 0.0f;
            rv[t] = active ? ((const float *) (res + tok*res_nb1))[c] : 0.0f;
            r2[t] = active && res2 ? ((const float *) (res2 + tok*res2_nb1))[c] : 0.0f;
            if (dyn) {
                const float * tp = (const float *) (dyn + tok*dyn_nb1) + (c/head_size)*d_conv;
#pragma unroll
                for (int j = 0; j < d_conv; ++j) {
                    tap[t][j] = active ? tp[d_conv - 1 - j] : 0.0f;
                }
            }
        }
    }

    float y[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        y[t] = 0.0f;
        if (t < n_t) {
            float sum = 0.0f;
            if (dyn) {
#pragma unroll
                for (int j = 0; j < d_conv; ++j) {
                    sum += x[t + j]*(wc[j] + tap[t][j]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < d_conv; ++j) {
                    sum += x[t + j]*wc[j];
                }
            }
            y[t] = active ? scale*(rv[t] + sum) : 0.0f;
        }
    }

    if constexpr (norm != 0) {
        // the block is one head: reduce the squares over it, the tokens side by side
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float sq = warp_reduce_sum(y[t]*y[t]);
            if (threadIdx.x % WARP_SIZE == 0) {
                red[t][threadIdx.x / WARP_SIZE] = sq;
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float sq = 0.0f;
#pragma unroll
            for (int k = 0; k < NW; ++k) {
                sq += red[t][k];
            }
            // l2_norm: x/max(|x|, eps), rms_norm: x/sqrt(mean(x^2) + eps)
            y[t] *= norm == 1 ? rsqrtf(fmaxf(sq, eps*eps)) : rsqrtf(sq/SSM_CONV_UPDATE_THREADS + eps);
        }
    }

    if (!active) {
        return;
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < n_t) {
            const int64_t tok = (int64_t) s*n_t + t;
            float yt = y[t];
            if (res2) {
                yt += r2[t];
            }
            ((float *) (out + tok*out_nb1))[c] = yt;
            // the window after token t is rollback slot n_t - 1 - t, for the last kw tokens
            if (t >= n_t - kw) {
                float * st = (float *) (state + (n_t - 1 - t)*slot_nb + c*chan_nb + s*seq_nb);
#pragma unroll
                for (int j = 0; j < d_conv - 1; ++j) {
                    st[j] = x[t + 1 + j];
                }
            }
        }
    }
}

template <int d_conv, int norm>
static __global__ void ssm_conv_update_res_f32(const ssm_conv_update_args a) {
    if (a.n_t <= SSM_CONV_UPDATE_NT) {
        ssm_conv_update_res_block_nt<d_conv, norm>(a, blockIdx.x, blockIdx.y);
    } else {
        ssm_conv_update_res_block<d_conv, norm>(a, blockIdx.x, blockIdx.y);
    }
}

// two independent chains of the same kernel size in one launch: the blocks of a, then those of b
template <int d_conv, int norm_a, int norm_b>
static __global__ void ssm_conv_update_res_pair_f32(const ssm_conv_update_args a, const int nblk_a, const ssm_conv_update_args b) {
    if ((int) blockIdx.x < nblk_a) {
        if (a.n_t <= SSM_CONV_UPDATE_NT) {
            ssm_conv_update_res_block_nt<d_conv, norm_a>(a, blockIdx.x, blockIdx.y);
        } else {
            ssm_conv_update_res_block<d_conv, norm_a>(a, blockIdx.x, blockIdx.y);
        }
    } else {
        if (b.n_t <= SSM_CONV_UPDATE_NT) {
            ssm_conv_update_res_block_nt<d_conv, norm_b>(b, blockIdx.x - nblk_a, blockIdx.y);
        } else {
            ssm_conv_update_res_block<d_conv, norm_b>(b, blockIdx.x - nblk_a, blockIdx.y);
        }
    }
}

// many tokens (a prefill batch): one thread per (channel, token), the window of each output read directly
// (the conv is d_conv taps long), so the tokens run in parallel; the block is one head of channels for the norm
template <int d_conv, int norm>
static __global__ void ssm_conv_update_res_tok_f32(
        const char * __restrict__ past, const int64_t past_nb1, const int64_t past_nb2,
        const char * __restrict__ cur,  const int64_t cur_nb0,  const int64_t cur_nb1, const int64_t cur_nb2,
        const char * __restrict__ w,    const int64_t w_nb1,
        const char * __restrict__ res,  const int64_t res_nb1,
        const char * __restrict__ res2, const int64_t res2_nb1,
        const char * __restrict__ dyn,  const int64_t dyn_nb1, const int head_size,
        char       * __restrict__ state, const int kw, const int64_t slot_nb, const int64_t chan_nb, const int64_t seq_nb,
        char       * __restrict__ out,   const int64_t out_nb1,
        const int nr, const int n_t, const float scale, const float eps) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int s = blockIdx.z;
    __shared__ float red[SSM_CONV_UPDATE_THREADS/WARP_SIZE];

    const bool active = c < nr;

    // x = concat(past, cur^T): column u < d_conv - 1 is the past, the rest the tokens
    float win[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; ++j) {
        const int u = t + j;
        win[j] = !active ? 0.0f : u < d_conv - 1
            ? ((const float *) (past + c*past_nb1 + s*past_nb2))[u]
            : *(const float *) (cur + (int64_t) (u - (d_conv - 1))*cur_nb0 + c*cur_nb1 + s*cur_nb2);
    }

    // the same expressions as ssm_conv_update_res_f32, so both round alike (a rounding apart grows over the loops)
    float wc[d_conv];
#pragma unroll
    for (int j = 0; j < d_conv; ++j) {
        wc[j] = active ? ((const float *) (w + c*w_nb1))[j] : 0.0f;
    }

    const int64_t tok = (int64_t) s*n_t + t;
    float sum = 0.0f;
    if (dyn) {
        const float * tap = (const float *) (dyn + tok*dyn_nb1) + (c/head_size)*d_conv;
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            sum += win[j]*(wc[j] + (active ? tap[d_conv - 1 - j] : 0.0f));
        }
    } else {
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            sum += win[j]*wc[j];
        }
    }

    float y = active ? scale*(((const float *) (res + tok*res_nb1))[c] + sum) : 0.0f;

    if constexpr (norm != 0) {
        float sq = warp_reduce_sum(y*y);
        if (threadIdx.x % WARP_SIZE == 0) {
            red[threadIdx.x / WARP_SIZE] = sq;
        }
        __syncthreads();
        sq = 0.0f;
#pragma unroll
        for (int k = 0; k < SSM_CONV_UPDATE_THREADS/WARP_SIZE; ++k) {
            sq += red[k];
        }
        y *= norm == 1 ? rsqrtf(fmaxf(sq, eps*eps)) : rsqrtf(sq/SSM_CONV_UPDATE_THREADS + eps);
    }

    if (active) {
        if (res2) {
            y += ((const float *) (res2 + tok*res2_nb1))[c];
        }
        ((float *) (out + tok*out_nb1))[c] = y;

        // the window after token t is rollback slot n_t - 1 - t, for the last kw tokens
        if (t >= n_t - kw) {
            float * st = (float *) (state + (n_t - 1 - t)*slot_nb + c*chan_nb + s*seq_nb);
#pragma unroll
            for (int j = 0; j < d_conv - 1; ++j) {
                st[j] = win[j + 1];
            }
        }
    }
}

void ggml_cuda_op_ssm_conv_update_res(ggml_backend_cuda_context & ctx,
        const ggml_tensor * concat, const ggml_tensor * state_dst, const ggml_tensor * conv,
        const ggml_tensor * res, ggml_tensor * out, float scale, int norm, float eps, const ggml_tensor * res2,
        const ggml_tensor * dyn, int head_size, int kw, int64_t slot_nb, int64_t chan_nb, int64_t seq_nb) {
    const ggml_tensor * past = concat->src[0];
    const ggml_tensor * xt   = concat->src[1];
    const ggml_tensor * w    = conv->src[1];

    const int d_conv = (int) w->ne[0];
    const int nr     = (int) xt->ne[1];
    const int n_t    = (int) xt->ne[0];
    const int n_s    = (int) xt->ne[2];

    GGML_ASSERT(past->ne[0] == d_conv - 1 && past->ne[1] == nr && past->ne[2] == n_s);
    GGML_ASSERT(past->nb[0] == sizeof(float) && w->nb[0] == sizeof(float));
    GGML_ASSERT(res->nb[0] == sizeof(float) && out->nb[0] == sizeof(float));
    GGML_ASSERT(state_dst->type == GGML_TYPE_F32);
    GGML_ASSERT(norm == 0 || nr % SSM_CONV_UPDATE_THREADS == 0);

    // the token stride of out: [nr, n_tokens], or [head size, n_heads, n_tokens] after a head norm
    GGML_ASSERT(out->ne[0] == nr || out->ne[0]*out->ne[1] == nr);
    const int64_t out_nb_tok = out->ne[0] == nr ? out->nb[1] : out->nb[2];
    GGML_ASSERT(!res2 || res2->ne[0] == nr);

    const int threads = SSM_CONV_UPDATE_THREADS;
    const dim3 blocks((nr + threads - 1)/threads, n_s, 1);
    cudaStream_t stream = ctx.stream();

    // a few tokens: one thread per channel walks them; many: one thread per (channel, token)
    const bool by_token = n_t > 32;
    const dim3 blocks_tok((nr + threads - 1)/threads, n_t, n_s);

    // one thread per token reads the window of the tokens before its own: an output in place of the input
    // (the residual is the input) would be written under the reads of the neighbours, so read a copy then
    const char * cur_data = (const char *) xt->data;
    ggml_cuda_pool_alloc<char> cur_copy(ctx.pool());
    const size_t span = (size_t) ((n_t - 1)*xt->nb[0] + (int64_t) (nr - 1)*xt->nb[1] + (int64_t) (n_s - 1)*xt->nb[2]) + sizeof(float);
    const char * out_lo = (const char *) out->data;
    const char * out_hi = out_lo + ggml_nbytes(out);
    if (by_token && out_lo < cur_data + span && cur_data < out_hi) {
        cur_copy.alloc(span);
        ggml_cuda_memcpy_2d_d2d(cur_copy.get(), 0, cur_data, 0, span, 1, stream);
        cur_data = cur_copy.get();
    }

    const ssm_conv_update_args args = {
        (const char *) past->data, (int64_t) past->nb[1], (int64_t) past->nb[2],
        (const char *) xt->data, (int64_t) xt->nb[0], (int64_t) xt->nb[1], (int64_t) xt->nb[2],
        (const char *) w->data, (int64_t) w->nb[1],
        (const char *) res->data, (int64_t) res->nb[1],
        res2 ? (const char *) res2->data : nullptr, res2 ? (int64_t) res2->nb[1] : 0,
        dyn ? (const char *) dyn->data : nullptr, dyn ? (int64_t) dyn->nb[1] : 0, head_size,
        (char *) state_dst->data, kw, slot_nb, chan_nb, seq_nb,
        (char *) out->data, out_nb_tok,
        nr, n_t, scale, eps };
#define SSM_CONV_UPDATE_RES(DC, NORM) \
    if (by_token) { \
        ssm_conv_update_res_tok_f32<DC, NORM><<<blocks_tok, threads, 0, stream>>>( \
            (const char *) past->data, past->nb[1], past->nb[2], \
            cur_data, xt->nb[0], xt->nb[1], xt->nb[2], \
            (const char *) w->data, w->nb[1], \
            (const char *) res->data, res->nb[1], \
            res2 ? (const char *) res2->data : nullptr, res2 ? res2->nb[1] : 0, \
            dyn ? (const char *) dyn->data : nullptr, dyn ? dyn->nb[1] : 0, head_size, \
            (char *) state_dst->data, kw, slot_nb, chan_nb, seq_nb, \
            (char *) out->data, out_nb_tok, \
            nr, n_t, scale, eps); \
    } else { \
        ssm_conv_update_res_f32<DC, NORM><<<blocks, threads, 0, stream>>>(args); \
    }
#define SSM_CONV_UPDATE_RES_NORM(DC) \
    switch (norm) { \
        case 0: SSM_CONV_UPDATE_RES(DC, 0); break; \
        case 1: SSM_CONV_UPDATE_RES(DC, 1); break; \
        case 2: SSM_CONV_UPDATE_RES(DC, 2); break; \
        default: GGML_ABORT("ssm_conv_update_res: unsupported norm %d", norm); \
    }

    switch (d_conv) {
        case 2: SSM_CONV_UPDATE_RES_NORM(2); break;
        case 3: SSM_CONV_UPDATE_RES_NORM(3); break;
        case 4: SSM_CONV_UPDATE_RES_NORM(4); break;
        case 5: SSM_CONV_UPDATE_RES_NORM(5); break;
        default: GGML_ABORT("ssm_conv_update_res: unsupported kernel size %d", d_conv);
    }
#undef SSM_CONV_UPDATE_RES_NORM
#undef SSM_CONV_UPDATE_RES
}

// the arguments of one chain for the channel-per-thread kernel, false where it would take the token-parallel one
static bool ssm_conv_update_chain_args(const ggml_cuda_ssm_conv_chain & ch, ssm_conv_update_args & args, int & d_conv, int & n_s) {
    const ggml_tensor * past = ch.concat->src[0];
    const ggml_tensor * xt   = ch.concat->src[1];
    const ggml_tensor * w    = ch.conv->src[1];
    d_conv = (int) w->ne[0];
    n_s    = (int) xt->ne[2];
    const int nr  = (int) xt->ne[1];
    const int n_t = (int) xt->ne[0];
    if (n_t > 32 || (ch.norm != 0 && nr % SSM_CONV_UPDATE_THREADS != 0) || past->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) ||
            ch.res->nb[0] != sizeof(float) || ch.out->nb[0] != sizeof(float) || ch.state->type != GGML_TYPE_F32 ||
            (ch.out->ne[0] != nr && ch.out->ne[0]*ch.out->ne[1] != nr) || (ch.res2 && ch.res2->ne[0] != nr)) {
        return false;
    }
    const int64_t out_nb_tok = ch.out->ne[0] == nr ? ch.out->nb[1] : ch.out->nb[2];
    args = {
        (const char *) past->data, (int64_t) past->nb[1], (int64_t) past->nb[2],
        (const char *) xt->data, (int64_t) xt->nb[0], (int64_t) xt->nb[1], (int64_t) xt->nb[2],
        (const char *) w->data, (int64_t) w->nb[1],
        (const char *) ch.res->data, (int64_t) ch.res->nb[1],
        ch.res2 ? (const char *) ch.res2->data : nullptr, ch.res2 ? (int64_t) ch.res2->nb[1] : 0,
        ch.dyn ? (const char *) ch.dyn->data : nullptr, ch.dyn ? (int64_t) ch.dyn->nb[1] : 0, ch.head_size,
        (char *) ch.state->data, ch.kw, ch.slot_nb, ch.chan_nb, ch.seq_nb,
        (char *) ch.out->data, out_nb_tok,
        nr, n_t, ch.scale, ch.eps };
    return true;
}

bool ggml_cuda_op_ssm_conv_update_res_pair(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_chain & a,
        const ggml_cuda_ssm_conv_chain & b) {
    ssm_conv_update_args aa, ab;
    int dc_a, dc_b, ns_a, ns_b;
    if (!ssm_conv_update_chain_args(a, aa, dc_a, ns_a) || !ssm_conv_update_chain_args(b, ab, dc_b, ns_b) ||
            dc_a != dc_b || ns_a != ns_b || dc_a != 4 || a.norm < 0 || a.norm > 2 || b.norm < 0 || b.norm > 2) {
        return false;
    }
    const int threads = SSM_CONV_UPDATE_THREADS;
    const int nblk_a  = (aa.nr + threads - 1)/threads;
    const int nblk_b  = (ab.nr + threads - 1)/threads;
    const dim3 blocks(nblk_a + nblk_b, ns_a, 1);
    cudaStream_t stream = ctx.stream();
#define SSM_CONV_PAIR(NA, NB) ssm_conv_update_res_pair_f32<4, NA, NB><<<blocks, threads, 0, stream>>>(aa, nblk_a, ab)
    switch (a.norm*3 + b.norm) {
        case 0: SSM_CONV_PAIR(0, 0); break;
        case 1: SSM_CONV_PAIR(0, 1); break;
        case 2: SSM_CONV_PAIR(0, 2); break;
        case 3: SSM_CONV_PAIR(1, 0); break;
        case 4: SSM_CONV_PAIR(1, 1); break;
        case 5: SSM_CONV_PAIR(1, 2); break;
        case 6: SSM_CONV_PAIR(2, 0); break;
        case 7: SSM_CONV_PAIR(2, 1); break;
        case 8: SSM_CONV_PAIR(2, 2); break;
    }
#undef SSM_CONV_PAIR
    return true;
}
