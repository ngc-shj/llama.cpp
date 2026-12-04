#include "rel-bias-mask.cuh"
#include "../../cpy.cuh"
#include "../../convert.cuh"

// the attention mask with a relative-position bias gathered from a per-query table, in F16:
//   out[kv, t, h, s] = mask[kv, t, s] + table[idx[kv, q], h, q] - sinks[h, q]      q = s*n_t + t
static __global__ void rel_bias_mask_f16(
        const char * __restrict__ table, const int64_t tb_nb1, const int64_t tb_nb2,
        const char * __restrict__ sinks, const int64_t sk_nb0, const int64_t sk_nb1,
        const char * __restrict__ idx,   const int64_t ix_nb1,
        const char * __restrict__ mask,  const int64_t mk_nb1, const int64_t mk_nb2, const int64_t mk_nb3,
        char       * __restrict__ out,   const int64_t o_nb1,  const int64_t o_nb2,  const int64_t o_nb3,
        const int64_t n_kv, const int64_t n_t, const int64_t n_head, const int64_t n_s) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_kv*n_t*n_head*n_s) {
        return;
    }
    const int64_t kv = i % n_kv;
    const int64_t t  = (i / n_kv) % n_t;
    const int64_t h  = (i / (n_kv*n_t)) % n_head;
    const int64_t s  = i / (n_kv*n_t*n_head);
    const int64_t q  = s*n_t + t;

    const int32_t bin = ((const int32_t *) (idx + q*ix_nb1))[kv];
    const float   b   = ((const float *) (table + h*tb_nb1 + q*tb_nb2))[bin] - *(const float *) (sinks + h*sk_nb0 + q*sk_nb1);
    const float   m   = ((const float *) (mask + t*mk_nb1 + s*mk_nb3))[kv];

    ((half *) (out + t*o_nb1 + h*o_nb2 + s*o_nb3))[kv] = __float2half(m + b);
}

// the same values, one thread per key of a (query, group of heads): the index and the mask of the key are read once for
// the heads of the group, and no thread divides 64-bit indices
#define REL_BIAS_MASK_HEADS 8
static __global__ void rel_bias_mask_f16_keys(
        const char * __restrict__ table, const int64_t tb_nb1, const int64_t tb_nb2,
        const char * __restrict__ sinks, const int64_t sk_nb0, const int64_t sk_nb1,
        const char * __restrict__ idx,   const int64_t ix_nb1,
        const char * __restrict__ mask,  const int64_t mk_nb1, const int64_t mk_nb3,
        char       * __restrict__ out,   const int64_t o_nb1,  const int64_t o_nb2,  const int64_t o_nb3,
        const int n_kv, const int n_t, const int n_head) {
    const int kv = blockIdx.x*blockDim.x + threadIdx.x;
    const int q  = blockIdx.y;
    const int t  = q % n_t;
    const int s  = q / n_t;
    const int h0 = blockIdx.z*REL_BIAS_MASK_HEADS;
    if (kv >= n_kv) {
        return;
    }
    const int32_t bin = ((const int32_t *) (idx + q*ix_nb1))[kv];
    const float   m   = ((const float *) (mask + t*mk_nb1 + s*mk_nb3))[kv];
    const int h1 = min(h0 + REL_BIAS_MASK_HEADS, n_head);
    for (int h = h0; h < h1; ++h) {
        const float b = ((const float *) (table + h*tb_nb1 + q*tb_nb2))[bin] - *(const float *) (sinks + h*sk_nb0 + q*sk_nb1);
        ((half *) (out + t*o_nb1 + h*o_nb2 + s*o_nb3))[kv] = __float2half(m + b);
    }
}

void ggml_cuda_op_rel_bias_mask(ggml_backend_cuda_context & ctx,
        const ggml_tensor * table, const ggml_tensor * sinks, const ggml_tensor * idx,
        const ggml_tensor * mask, ggml_tensor * out) {
    GGML_ASSERT(table->type == GGML_TYPE_F32 && sinks->type == GGML_TYPE_F32 && idx->type == GGML_TYPE_I32);
    GGML_ASSERT(mask->type == GGML_TYPE_F32 && out->type == GGML_TYPE_F16);
    GGML_ASSERT(table->nb[0] == sizeof(float) && idx->nb[0] == sizeof(int32_t) && mask->nb[0] == sizeof(float) && out->nb[0] == sizeof(half));

    const int64_t n_kv = out->ne[0], n_t = out->ne[1], n_head = out->ne[2], n_s = out->ne[3];
    const int64_t n    = n_kv*n_t*n_head*n_s;
    const int threads  = 256;

    if (n_kv <= INT32_MAX && n_t*n_s <= 65535) {
        const dim3 grid((n_kv + threads - 1)/threads, n_t*n_s, (n_head + REL_BIAS_MASK_HEADS - 1)/REL_BIAS_MASK_HEADS);
        rel_bias_mask_f16_keys<<<grid, threads, 0, ctx.stream()>>>(
            (const char *) table->data, table->nb[1], table->nb[2],
            (const char *) sinks->data, sinks->nb[0], sinks->nb[1],
            (const char *) idx->data,   idx->nb[1],
            (const char *) mask->data,  mask->nb[1], mask->nb[3],
            (char *) out->data, out->nb[1], out->nb[2], out->nb[3],
            (int) n_kv, (int) n_t, (int) n_head);
        return;
    }
    rel_bias_mask_f16<<<(n + threads - 1)/threads, threads, 0, ctx.stream()>>>(
        (const char *) table->data, table->nb[1], table->nb[2],
        (const char *) sinks->data, sinks->nb[0], sinks->nb[1],
        (const char *) idx->data,   idx->nb[1],
        (const char *) mask->data,  mask->nb[1], mask->nb[2], mask->nb[3],
        (char *) out->data, out->nb[1], out->nb[2], out->nb[3],
        n_kv, n_t, n_head, n_s);
}

#define REL_BIAS_TABLE_N_REL 16
#define REL_BIAS_TABLE_COLS  32

// one thread per bin with its w column in registers, a block of columns (head, token) with r and the sink in shared memory;
// F16 (the positional bias of a prefill) or F32 (the indexed bias of a verify), the dot in the order of mul_mat_f32_short_k
template <typename T, int COLS>
static __global__ void rel_bias_table_k(
        const float * __restrict__ w,
        const char * __restrict__ r, const int64_t r_nb1, const int64_t r_nb2,
        const char * __restrict__ sinks, const int64_t s_nb1, const int64_t s_nb2,
        T * __restrict__ out, const int n_bins, const int n_head, const int64_t n_cols) {
    constexpr int NR = REL_BIAS_TABLE_N_REL;
    __shared__ float rs[COLS][NR + 1];

    // the w row of the bin is read before r is staged: both loads are in flight behind the barrier
    const int bin = blockIdx.x*blockDim.x + threadIdx.x;
    float wr[NR];
    if (bin < n_bins) {
        const float4 * w4 = (const float4 *) (w + int64_t(bin)*NR);
#pragma unroll
        for (int c = 0; c < NR/4; ++c) {
            const float4 v = w4[c];
            wr[4*c + 0] = v.x; wr[4*c + 1] = v.y; wr[4*c + 2] = v.z; wr[4*c + 3] = v.w;
        }
    }

    const int64_t col0 = int64_t(blockIdx.y)*COLS;
    for (int e = threadIdx.x; e < COLS*(NR + 1); e += blockDim.x) {
        const int     jc  = e / (NR + 1);
        const int     c   = e % (NR + 1);
        const int64_t col = col0 + jc;
        float v = 0.0f;
        if (col < n_cols) {
            const int     h = col % n_head;
            const int64_t t = col / n_head;
            v = c < NR ? ((const float *) (r + h*r_nb1 + t*r_nb2))[c] : *(const float *) (sinks + h*s_nb1 + t*s_nb2);
        }
        rs[jc][c] = v;
    }
    __syncthreads();

    if (bin >= n_bins) {
        return;
    }
    for (int jc = 0; jc < COLS && col0 + jc < n_cols; ++jc) {
        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < NR; ++c) {
            dot += wr[c]*rs[jc][c];
        }
        out[(col0 + jc)*n_bins + bin] = ggml_cuda_cast<T>(dot - rs[jc][NR]);
    }
}

void ggml_cuda_op_rel_bias_table(ggml_backend_cuda_context & ctx,
        const ggml_tensor * w, const ggml_tensor * r, const ggml_tensor * sinks, ggml_tensor * out) {
    GGML_ASSERT(w->ne[0] == REL_BIAS_TABLE_N_REL && ggml_is_contiguous(w) && uintptr_t(w->data) % 16 == 0 && r->nb[0] == sizeof(float));
    GGML_ASSERT((out->type == GGML_TYPE_F16 || out->type == GGML_TYPE_F32) && ggml_is_contiguous(out));
    const int     n_bins = (int) w->ne[1];
    const int     n_head = (int) r->ne[1];
    const int64_t n_cols = r->ne[1]*r->ne[2];
    // the output may lie over r or the sinks (dead after the sub in the graph order): the blocks read copies then
    auto overlaps = [out](const ggml_tensor * t, size_t span) {
        const char * a = (const char *) t->data, * o = (const char *) out->data;
        return a < o + ggml_nbytes(out) && o < a + span;
    };
    const char * r_data = (const char *) r->data, * s_data = (const char *) sinks->data;
    const size_t r_span = ggml_nbytes(r), s_span = ggml_nbytes(sinks);
    ggml_cuda_pool_alloc<char> r_copy(ctx.pool()), s_copy(ctx.pool());
    if (overlaps(r, r_span)) {
        r_copy.alloc(r_span);
        ggml_cuda_memcpy_2d_d2d(r_copy.get(), 0, r_data, 0, r_span, 1, ctx.stream());
        r_data = r_copy.get();
    }
    if (overlaps(sinks, s_span)) {
        s_copy.alloc(s_span);
        ggml_cuda_memcpy_2d_d2d(s_copy.get(), 0, s_data, 0, s_span, 1, ctx.stream());
        s_data = s_copy.get();
    }

    if (out->type == GGML_TYPE_F16) {
        const dim3 blocks((n_bins + 127)/128, (n_cols + REL_BIAS_TABLE_COLS - 1)/REL_BIAS_TABLE_COLS, 1);
        rel_bias_table_k<half, REL_BIAS_TABLE_COLS><<<blocks, 128, 0, ctx.stream()>>>(
            (const float *) w->data, r_data, r->nb[1], r->nb[2],
            s_data, sinks->nb[1], sinks->nb[2],
            (half *) out->data, n_bins, n_head, n_cols);
    } else {
        // a verify: few columns, more blocks of fewer columns
        constexpr int cols = 4;
        const dim3 blocks((n_bins + 127)/128, (n_cols + cols - 1)/cols, 1);
        rel_bias_table_k<float, cols><<<blocks, 128, 0, ctx.stream()>>>(
            (const float *) w->data, r_data, r->nb[1], r->nb[2],
            s_data, sinks->nb[1], sinks->nb[2],
            (float *) out->data, n_bins, n_head, n_cols);
    }
}
