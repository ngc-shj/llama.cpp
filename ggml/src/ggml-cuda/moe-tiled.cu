#include "moe-tiled.cuh"
#include "common-float.cuh"
#include "cpy.cuh"
#include <type_traits>
#include "mmid.cuh"

// NVFP4 expert weights in tiles (GGML_TENSOR_FLAG_NVFP4_TILED, repacked by the model at load):
//   per expert, per tile of 256 rows, per stage of 32 k: [256 rows][2 sub-blocks][8 B] quants, then [256 rows][2] scales
//   (a stage is 4608 bytes, contiguous: the rows a block reads together are adjacent in memory)
// with GGML_TENSOR_FLAG_NVFP4_TILED_GLU the rows of a gate_up weight [gate; up] are interleaved by 8 within each 16:
//   tile rt, row r: group r/16, w = r%16 -> logical row (w < 8 ? 0 : n_ff) + rt*128 + (r/16)*8 + w%8
// so a 16-row MMA tile holds the gate and the up rows of the same 8 outputs.

static constexpr int MT_ROWS  = 256;   // rows per tile
static constexpr int MT_K     = 32;    // k per stage
static constexpr int MT_STAGE = MT_ROWS*18;

static __device__ __forceinline__ int mt_logical_row(const int p, const bool glu, const int n_ff) {
    if (!glu) {
        return p;
    }
    const int rt = p / MT_ROWS, r = p % MT_ROWS, w = r % 16;
    return (w < 8 ? 0 : n_ff) + rt*(MT_ROWS/2) + (r/16)*8 + w % 8;
}

static __device__ __forceinline__ float mt_situ(const float g, const float u, const float b, const float lb) {
    const float act = (tanhf(g*__frcp_rn(b))*b) * (1.0f/(1.0f + expf(-g)));
    return act * (tanhf(u*__frcp_rn(lb))*lb);
}

// ---------------------------------------------------------------------------------------------------------------------
// prefill: tiles of 128 rows x 128 columns (one expert each, columns sorted by expert), FP16 MMA

static constexpr int MG_BN = 128;
// BM rows per block, 2 warps per 64 rows: BM 128 gives 4 warps and two blocks per SM, whose decode and MMA phases overlap
template <int BM> static constexpr __host__ __device__ int mg_nt() { return BM/64*2*32; }
static constexpr int MG_SA = MT_K + 8; // padded shared row, halves
// the activation rows are MT_K halves (64 bytes) without padding, their 16-byte chunks swizzled by row pair: the cp.async
// of a warp writes 8 rows of 64 bytes and an ldmatrix reads 8 rows of one chunk, both without bank conflicts
static __device__ __forceinline__ int mg_bsw(const int row, const int chunk) {
    return row*MT_K + 8*(chunk ^ ((row >> 1) & 3));
}

static __device__ __forceinline__ void mg_ldsm_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * p) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
static __device__ __forceinline__ void mg_mma(uint32_t & d0, uint32_t & d1, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(d0), "+r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ void mg_cp16(void * s, const void * g) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(g));
}
static __device__ __forceinline__ void mg_commit() { asm volatile("cp.async.commit_group;"); }
static __device__ __forceinline__ void mg_wait0()  { asm volatile("cp.async.wait_group 0;"); }

// 4 nibbles (one per byte) -> 4 halves of 2*e2m1 (the high byte from a table, the low byte zero)
static __device__ __forceinline__ void mg_e2m1x4(const uint32_t x, uint32_t & h01, uint32_t & h23) {
    const uint32_t m   = x & 0x07070707u;
    const uint32_t sel = __byte_perm(m | (m >> 4), 0, 0x0020);
    const uint32_t hb  = __byte_perm(0x42403C00u, 0x4A484644u, sel) | ((x & 0x08080808u) << 4);
    h01 = __byte_perm(hb, 0, 0x1404);
    h23 = __byte_perm(hb, 0, 0x3424);
}

// the weights are scaled by 2^-8 in F16 (exact) so that a k16 x 2 sum in F16 cannot overflow; undone in F32
template <int BM, bool glu, bool situ>
static __global__ void __launch_bounds__(mg_nt<BM>(), 256/mg_nt<BM>()) moe_tiled_gemm(
        const uint8_t * __restrict__ W, const int64_t w_nb2, const int K,
        const __half * __restrict__ X, const ggml_cuda_mm_id_tile_spec * __restrict__ tiles, const int32_t * __restrict__ ids_dst,
        const float * __restrict__ escale, float * __restrict__ dst, const int64_t dst_nb1, const int n_ff,
        const float b, const float lb, const int32_t * __restrict__ x_rows, __half * __restrict__ out16,
        const float * __restrict__ red_w, const float * __restrict__ red_s, const int red_n) {
    // x_rows: the X row of each sorted column (X then holds each token once), else X has a row per sorted column;
    // out16: the situ output in F16, a row of n_ff per sorted column (the input of a down projection on the same tiles);
    // red_w: the weighted sum over the red_n slots of each token instead of a row per slot: the output row r of a column
    // is added, times red_w[r] (and red_s[r]), into row r / red_n of dst, zeroed before (it stays in L2)
    extern __shared__ __align__(16) __half mg_smem[];
    constexpr int NT = mg_nt<BM>();
    __half (*As)[BM][MG_SA]    = (__half (*)[BM][MG_SA]) mg_smem;
    __half * Bs0 = mg_smem + 2*BM*MG_SA; // 2 buffers of MG_BN rows of MT_K halves

    const ggml_cuda_mm_id_tile_spec ts = tiles[blockIdx.y];
    if (ts.col_low >= ts.col_high) {
        return;
    }
    const int e = ts.expert, col_low = ts.col_low, ncols = ts.col_high - ts.col_low;
    // rows n0 .. n0 + BM - 1: rows ro .. ro + BM - 1 of the 256-row tile rt
    const int n0 = blockIdx.x*BM, rt = n0 / MT_ROWS, ro = n0 % MT_ROWS;
    const int S  = K / MT_K;

    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int wm = warp / 2, wn = warp % 2;

    const uint8_t * Wt = W + e*w_nb2 + (size_t) rt*S*MT_STAGE;
    const __half  * Xc = X + (size_t) col_low*K;

    uint32_t wq[2][2][2]; uint8_t wsc[2][2];
    auto fetch_w = [&](const int set, const int st) {
        const uint8_t * tile = Wt + (size_t) st*MT_STAGE;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = u*NT + tid, wr = idx / 2, wsb = idx % 2;
            const uint2 q2 = *(const uint2 *) (tile + ((ro + wr)*2 + wsb)*8);
            wq[set][u][0] = q2.x; wq[set][u][1] = q2.y;
            wsc[set][u] = tile[MT_ROWS*16 + (ro + wr)*2 + wsb];
        }
    };
    auto store_w = [&](const int set, const int buf) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = u*NT + tid, wr = idx / 2, wsb = idx % 2;
            // ue4m3 x is e4m3(x)/2: the bits x << 7 are e4m3(x)*2^-8 in F16, subnormals included, and halving is exact
            const uint32_t sb = (wsc[set][u] & 0x7F) == 0x7F ? 0u : uint32_t(wsc[set][u]);
            const uint32_t sh = (sb << 7) | (sb << 23);
            const __half2 s2 = __hmul2(*(const __half2 *) &sh, __float2half2_rn(0.5f));
            uint32_t v[8];
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                uint32_t a0, a1, c0, c1;
                mg_e2m1x4(wq[set][u][w] & 0x0F0F0F0Fu, a0, a1);
                mg_e2m1x4((wq[set][u][w] >> 4) & 0x0F0F0F0Fu, c0, c1);
                const __half2 ha = __hmul2(*(const __half2 *) &a0, s2), hb = __hmul2(*(const __half2 *) &a1, s2);
                const __half2 hc = __hmul2(*(const __half2 *) &c0, s2), hd = __hmul2(*(const __half2 *) &c1, s2);
                v[2*w + 0] = *(const uint32_t *) &ha; v[2*w + 1] = *(const uint32_t *) &hb;
                v[4 + 2*w + 0] = *(const uint32_t *) &hc; v[4 + 2*w + 1] = *(const uint32_t *) &hd;
            }
            uint4 * d = (uint4 *) &As[buf][wr][wsb*16];
            d[0] = make_uint4(v[0], v[1], v[2], v[3]);
            d[1] = make_uint4(v[4], v[5], v[6], v[7]);
        }
    };
    // column groups of 32 past the columns of the tile are neither loaded nor multiplied; a thread per 16-byte chunk (a
    // warp reads 8 rows of 64 contiguous bytes), its source rows looked up once (the stages only add st*MT_K)
    constexpr int NXU = 4*MG_BN/NT;
    const __half * Xb = x_rows ? X : Xc;
    int xoff[NXU]; // element offset of the chunk in Xb, -1: past the columns
#pragma unroll
    for (int u = 0; u < NXU; ++u) {
        const int idx = u*NT + tid, xt = idx / 4, ch = idx % 4;
        xoff[u] = (xt & ~31) >= ncols ? -1 : (x_rows ? x_rows[col_low + min(xt, ncols - 1)] : xt)*K + ch*8;
    }
    auto load_x = [&](const int buf, const int st) {
#pragma unroll
        for (int u = 0; u < NXU; ++u) {
            if (xoff[u] < 0) {
                continue;
            }
            const int idx = u*NT + tid;
            mg_cp16(Bs0 + buf*MG_BN*MT_K + mg_bsw(idx / 4, idx % 4), Xb + xoff[u] + st*MT_K);
        }
    };

    float acc[4][8][4] = {};

    fetch_w(0, 0);
    load_x(0, 0);
    mg_commit();
    if (S > 1) {
        fetch_w(1, 1);
    }
    store_w(0, 0);
    mg_wait0();
    __syncthreads();

    auto stage = [&](auto pc, const int st) {
        constexpr int P = decltype(pc)::value;
        const int  buf  = st % 2;
        const bool more = st + 1 < S;
        if (more) {
            load_x(buf ^ 1, st + 1);
            mg_commit();
        }
        if (st + 2 < S) {
            fetch_w(P, st + 2);
        }
#pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            // the column groups of 32 alternate between the two warps of a row block: both have work in partial tiles
            if ((2*nh + wn)*32 >= ncols) {
                continue;
            }
            uint32_t d[4][4][2] = {};
#pragma unroll
            for (int kk = 0; kk < MT_K; kk += 16) {
                uint32_t a[4][4], bf[4][2];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mg_ldsm_x4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], &As[buf][wm*64 + mi*16 + (lane % 16)][kk + (lane / 16)*8]);
                }
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mg_ldsm_x4(bf[2*nj][0], bf[2*nj][1], bf[2*nj + 1][0], bf[2*nj + 1][1],
                        Bs0 + buf*MG_BN*MT_K + mg_bsw((2*nh + wn)*32 + nj*16 + (lane / 16)*8 + (lane % 8), kk/8 + (lane / 8) % 2));
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mg_mma(d[mi][ni][0], d[mi][ni][1], a[mi][0], a[mi][1], a[mi][2], a[mi][3], bf[ni][0], bf[ni][1]);
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const float2 f0 = __half22float2(*(const __half2 *) &d[mi][ni][0]);
                    const float2 f1 = __half22float2(*(const __half2 *) &d[mi][ni][1]);
                    float * c4 = acc[mi][4*nh + ni];
                    c4[0] += f0.x; c4[1] += f0.y; c4[2] += f1.x; c4[3] += f1.y;
                }
            }
        }
        if (more) {
            store_w(1 - P, buf ^ 1);
            mg_wait0();
        }
        __syncthreads();
    };
    for (int st = 0; st < S; st += 2) {
        stage(std::integral_constant<int, 0>{}, st);
        stage(std::integral_constant<int, 1>{}, st + 1);
    }

    // accumulator rows are weight rows (g and g + 8 of each 16), columns are the sorted columns of this tile
    const float sc = 256.0f * (escale ? escale[e] : 1.0f);
    const int g = lane / 4, t4 = lane % 4;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int t = (2*(ni/4) + wn)*32 + (ni%4)*8 + 2*t4 + c;
            if (t >= ncols) {
                continue;
            }
            const int r  = ids_dst[col_low + t];
            const float rm = red_w ? red_w[r]*(red_s ? red_s[r] : 1.0f) : 1.0f;
            float  * o   = out16 ? nullptr : (float *) ((char *) dst + (int64_t) (red_w ? r / red_n : r)*dst_nb1);
            __half * o16 = out16 ? out16 + (int64_t) (col_low + t)*n_ff : nullptr;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int p = n0 + wm*64 + mi*16 + g;
                const float v0 = acc[mi][ni][c]*sc, v1 = acc[mi][ni][2 + c]*sc;
                if constexpr (situ) {
                    // rows p and p + 8 are the gate and the up row of one output
                    const int   q = rt*(MT_ROWS/2) + ((ro + wm*64 + mi*16)/16)*8 + g;
                    const float y = mt_situ(v0, v1, b, lb);
                    if (o16) {
                        o16[q] = __float2half(y);
                    } else {
                        o[q] = y;
                    }
                } else if (red_w) {
                    atomicAdd(&o[mt_logical_row(p,     glu, n_ff)], v0*rm);
                    atomicAdd(&o[mt_logical_row(p + 8, glu, n_ff)], v1*rm);
                } else {
                    o[mt_logical_row(p,     glu, n_ff)] = v0;
                    o[mt_logical_row(p + 8, glu, n_ff)] = v1;
                }
            }
        }
    }
}

// the (token, slot) pairs sorted by expert in one block: a histogram, the offsets and the tiles of MG_BN columns from the
// first column of each expert, then the pairs scattered (in any order within an expert: every column is computed alike).
// ids_src1: the src1 row of the column as it*sis1 + slot % ne11 in units of nb11; ids_dst: it*n_used + slot
static constexpr int MT_SORT_THREADS = 1024;
static __global__ void __launch_bounds__(MT_SORT_THREADS) moe_tiled_sort(const int32_t * __restrict__ ids, const int si1,
        const int n_tok, const int n_used, const int ne11, const int sis1, const int n_exp,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tiles, const int n_tiles) {
    extern __shared__ int mt_sort[];
    int * cnt = mt_sort;         // [n_exp] counts, then cursors
    int * off = cnt + n_exp;     // [n_exp] first column
    int * toff = off + n_exp;    // [n_exp] first tile
    const int tid = threadIdx.x, n_pairs = n_tok*n_used;
    for (int e = tid; e < n_exp; e += MT_SORT_THREADS) {
        cnt[e] = 0;
    }
    __syncthreads();
    for (int pi = tid; pi < n_pairs; pi += MT_SORT_THREADS) {
        atomicAdd(&cnt[ids[(pi / n_used)*si1 + pi % n_used]], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int c = 0, t = 0;
        for (int e = 0; e < n_exp; ++e) {
            off[e] = c;
            toff[e] = t;
            c += cnt[e];
            t += (cnt[e] + MG_BN - 1)/MG_BN;
        }
        for (int j = t; j < n_tiles; ++j) {
            tiles[j] = { 0, 0, 0, 0 };
        }
    }
    __syncthreads();
    for (int e = tid; e < n_exp; e += MT_SORT_THREADS) {
        const int lo = off[e], hi = lo + cnt[e];
        for (int j = 0; lo + j*MG_BN < hi; ++j) {
            tiles[toff[e] + j] = { e, lo + j*MG_BN, min(hi, lo + (j + 1)*MG_BN), 0 };
        }
        cnt[e] = lo;
    }
    __syncthreads();
    for (int pi = tid; pi < n_pairs; pi += MT_SORT_THREADS) {
        const int it = pi / n_used, slot = pi % n_used;
        const int pos = atomicAdd(&cnt[ids[it*si1 + slot]], 1);
        ids_src1[pos] = it*sis1 + slot % ne11;
        ids_dst[pos]  = it*n_used + slot;
    }
}

// the src1 columns of the sorted order in F16, one block per column
static __global__ void moe_tiled_gather_f16(const char * __restrict__ src1, const int64_t nb11, const int32_t * __restrict__ ids_src1,
        __half * __restrict__ X, const int K, const int n) {
    const int c = blockIdx.x;
    const float * x = c < n ? (const float *) (src1 + (int64_t) ids_src1[c]*nb11) : nullptr;
    __half * y = X + (size_t) c*K;
    for (int k = 2*threadIdx.x; k < K; k += 2*blockDim.x) {
        const float2 v = x ? *(const float2 *) (x + k) : make_float2(0.0f, 0.0f);
        *(__half2 *) (y + k) = __floats2half2_rn(v.x, v.y);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// few columns (decode, verification): one block per 64 rows and (token, slot), the K range in 4 groups of stages,
// F32 throughout, the groups summed in a fixed order

static constexpr int MV_ROWS = 64, MV_KG = 4;

template <bool glu, bool situ>
static __global__ void __launch_bounds__(MV_ROWS*MV_KG) moe_tiled_gemv(
        const uint8_t * __restrict__ W, const int64_t w_nb2, const int K,
        const char * __restrict__ src1, const int64_t nb11, const int64_t nb12, const int ne11,
        const int32_t * __restrict__ ids, const int si1, const int n_used,
        const float * __restrict__ escale, float * __restrict__ dst, const int64_t dst_nb1, const int n_ff,
        const float b, const float lb) {
    extern __shared__ __half2 mv_x2[];   // x/16 in F16 (exact scaling): a sum of 16 products in F16 cannot overflow
    __shared__ float red[MV_KG][MV_ROWS];

    const int pair = blockIdx.y, it = pair / n_used, iex = pair % n_used;
    const int e    = ids[it*si1 + iex];
    // with ne11 == 1 nb11 need not be a column stride: address the token by nb12
    const float * x = (const float *) (src1 + it*nb12 + (iex % ne11)*nb11);
    for (int k = 2*threadIdx.x; k < K; k += 2*blockDim.x) {
        mv_x2[k/2] = __floats2half2_rn(x[k]*0.0625f, x[k + 1]*0.0625f);
    }
    __syncthreads();

    const int rl = threadIdx.x % MV_ROWS, kg = threadIdx.x / MV_ROWS;
    const int p  = blockIdx.x*MV_ROWS + rl, rt = p / MT_ROWS, r = p % MT_ROWS;
    const int S  = K / MT_K;
    const uint8_t * Wt = W + e*w_nb2 + (size_t) rt*S*MT_STAGE;

    float sum = 0.0f;
    // several stages in flight per thread: the loads of the unrolled iterations issue before their math
#pragma unroll 4
    for (int st = kg; st < S; st += MV_KG) {
        const uint8_t * tile = Wt + (size_t) st*MT_STAGE;
        const uint4    q  = __ldg((const uint4 *) (tile + r*16));
        const uint16_t sc = __ldg((const unsigned short *) (tile + MT_ROWS*16 + r*2));
        const uint32_t qw[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            // values j (low nibbles) and j + 8 (high nibbles) of the 8 bytes of this sub-block, 2*e2m1 as halves
            const __half2 * xs = mv_x2 + (st*MT_K + sb*16)/2;
            __half2 acc = __float2half2_rn(0.0f);
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                uint32_t l01, l23, h01, h23;
                mg_e2m1x4(qw[2*sb + w] & 0x0F0F0F0Fu, l01, l23);
                mg_e2m1x4((qw[2*sb + w] >> 4) & 0x0F0F0F0Fu, h01, h23);
                acc = __hfma2(*(const __half2 *) &l01, xs[2*w + 0], acc);
                acc = __hfma2(*(const __half2 *) &l23, xs[2*w + 1], acc);
                acc = __hfma2(*(const __half2 *) &h01, xs[4 + 2*w + 0], acc);
                acc = __hfma2(*(const __half2 *) &h23, xs[4 + 2*w + 1], acc);
            }
            const float2 a = __half22float2(acc);
            sum += (a.x + a.y)*ggml_cuda_ue4m3_to_fp32((uint8_t) (sc >> (8*sb)));
        }
    }
    red[kg][rl] = sum;
    __syncthreads();
    if (kg != 0) {
        return;
    }
    float acc = 0.0f;
#pragma unroll
    for (int g = 0; g < MV_KG; ++g) {
        acc += red[g][rl];
    }
    const float v = acc * (16.0f * (escale ? escale[e] : 1.0f));
    float * o = (float *) ((char *) dst + (int64_t) (it*n_used + iex)*dst_nb1);
    if constexpr (situ) {
        // the first MV_ROWS threads hold the rows, 16-row groups within a warp: the up row of a gate row is 8 lanes on
        const int w = rl % 16;
        const float up = __shfl_down_sync(0xffffffff, v, 8);
        if (w < 8) {
            o[rt*(MT_ROWS/2) + (r/16)*8 + w] = mt_situ(v, up, b, lb);
        }
    } else {
        o[mt_logical_row(p, glu, n_ff)] = v;
    }
}

// ---------------------------------------------------------------------------------------------------------------------

bool ggml_cuda_mmid_tiled(const ggml_tensor * src0) {
    return src0->type == GGML_TYPE_NVFP4 && (src0->flags & GGML_TENSOR_FLAG_NVFP4_TILED);
}

void ggml_cuda_mul_mat_id_tiled(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_tensor * escale, const bool situ, const float b, const float lb) {
    GGML_ASSERT(ggml_cuda_mmid_tiled(src0));
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    GGML_ASSERT(src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) && src1->ne[3] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(dst->nb[2] == dst->ne[1]*dst->nb[1]);

    const bool glu   = (src0->flags & GGML_TENSOR_FLAG_NVFP4_TILED_GLU) != 0;
    const int  K     = (int) src0->ne[0];
    const int  N     = (int) src0->ne[1];
    const int  n_ff  = N / 2;
    const int  n_exp = (int) src0->ne[2];
    const int  n_used  = (int) ids->ne[0];
    const int  n_tok   = (int) ids->ne[1];
    const int  n_pairs = n_used*n_tok;
    GGML_ASSERT(K % (2*MT_K) == 0 && N % MT_ROWS == 0 && (!situ || glu));
    GGML_ASSERT(dst->ne[0] == (situ ? n_ff : N) && dst->ne[1] == n_used && dst->ne[2] == n_tok);

    const int si1  = (int) (ids->nb[1] / sizeof(int32_t));
    const int ne11 = (int) src1->ne[1];
    const float * es = escale ? (const float *) escale->data : nullptr;
    cudaStream_t stream = ctx.stream();

    if (n_tok <= 16) {
        // the blocks read src1 while others write dst: a dst placed over the dead src1 (as the fused graphs allow) reads a copy
        const char * src1_d = (const char *) src1->data;
        ggml_cuda_pool_alloc<char> src1_copy(ctx.pool());
        {
            const char * d0 = (const char *) dst->data;
            const size_t n1 = ggml_nbytes(src1), nd = ggml_nbytes(dst);
            if (d0 < src1_d + n1 && src1_d < d0 + nd) {
                src1_copy.alloc(n1);
                ggml_cuda_memcpy_2d_d2d(src1_copy.get(), 0, src1_d, 0, n1, 1, stream);
                src1_d = src1_copy.get();
            }
        }
        // the same for the ids and the expert scales: a block reads them after others may have written dst over them
        const char * d0 = (const char *) dst->data;
        const size_t nd = ggml_nbytes(dst);
        const int32_t * ids_d = (const int32_t *) ids->data;
        int ids_s1 = si1;
        ggml_cuda_pool_alloc<int32_t> ids_copy(ctx.pool());
        if (d0 < (const char *) ids->data + ggml_nbytes(ids) && (const char *) ids->data < d0 + nd) {
            ids_copy.alloc(n_pairs);
            CUDA_CHECK(cudaMemcpy2DAsync(ids_copy.get(), n_used*sizeof(int32_t), ids->data, ids->nb[1], n_used*sizeof(int32_t), n_tok,
                cudaMemcpyDeviceToDevice, stream));
            ids_d  = ids_copy.get();
            ids_s1 = n_used;
        }
        const float * es_d = es;
        ggml_cuda_pool_alloc<float> es_copy(ctx.pool());
        if (es && d0 < (const char *) es + ggml_nbytes(escale) && (const char *) es < d0 + nd) {
            es_copy.alloc(ggml_nelements(escale));
            ggml_cuda_memcpy_2d_d2d(es_copy.get(), 0, es, 0, ggml_nbytes(escale), 1, stream);
            es_d = es_copy.get();
        }
        const dim3 grid(N / MV_ROWS, n_pairs);
        const size_t smem = K*sizeof(__half);
#define MV(G, SI) moe_tiled_gemv<G, SI><<<grid, MV_ROWS*MV_KG, smem, stream>>>((const uint8_t *) src0->data, src0->nb[2], K, \
            src1_d, src1->nb[1], src1->nb[2], ne11, ids_d, ids_s1, n_used, es_d, (float *) dst->data, dst->nb[1], n_ff, b, lb)
        if (situ)     { MV(true, true); }
        else if (glu) { MV(true, false); }
        else          { MV(false, false); }
#undef MV
        return;
    }

    // columns sorted by expert, in tiles of MG_BN; the helper addresses src1 columns as it*sis1 + iex % ne11 in units of nb11,
    // so a single-column src1 gets nb11 = nb12
    const int64_t nb11 = ne11 == 1 ? src1->nb[2] : src1->nb[1];
    GGML_ASSERT(src1->nb[2] % nb11 == 0);
    const int sis1_g = (int) (src1->nb[2] / nb11);
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_pairs);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_pairs);
    const int ntj = (n_pairs + MG_BN - 1)/MG_BN + n_exp;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(), ntj);
    moe_tiled_sort<<<1, MT_SORT_THREADS, 3*n_exp*sizeof(int), stream>>>((const int32_t *) ids->data, si1, n_tok, n_used, ne11, sis1_g,
        n_exp, ids_src1.get(), ids_dst.get(), tiles.get(), ntj);

    // the sorted columns in F16, padded by a tile for the unconditional loads of the last one
    ggml_cuda_pool_alloc<__half> X(ctx.pool(), (size_t) (n_pairs + MG_BN)*K);
    moe_tiled_gather_f16<<<n_pairs + MG_BN, 256, 0, stream>>>((const char *) src1->data, nb11, ids_src1.get(), X.get(), K, n_pairs);

    // 128 rows per block: two blocks per SM overlap their decode and MMA phases (256 rows: one block per SM, 17% slower;
    // 64 rows: twice the activation reads, 40% slower)
    constexpr int bm = 128;
    const size_t smem = (2*bm*MG_SA + 2*MG_BN*MT_K)*sizeof(__half);
    const dim3 grid(N / bm, ntj);
#define MG(B, G, SI) do { \
        static bool attr = false; \
        if (!attr) { CUDA_CHECK(cudaFuncSetAttribute(moe_tiled_gemm<B, G, SI>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem)); attr = true; } \
        moe_tiled_gemm<B, G, SI><<<grid, mg_nt<B>(), smem, stream>>>((const uint8_t *) src0->data, src0->nb[2], K, X.get(), tiles.get(), \
            ids_dst.get(), es, (float *) dst->data, dst->nb[1], n_ff, b, lb, nullptr, nullptr, nullptr, nullptr, 0); \
    } while (0)
    if (situ)     { MG(bm, true, true); }
    else if (glu) { MG(bm, true, false); }
    else          { MG(bm, false, false); }
#undef MG
}

// the token rows of src1 in F16, once each (no copy per expert slot)
static __global__ void moe_tiled_rows_f16(const char * __restrict__ src1, const int64_t nb, __half * __restrict__ X, const int K) {
    const float * x = (const float *) (src1 + (int64_t) blockIdx.x*nb);
    __half * y = X + (size_t) blockIdx.x*K;
    for (int k = 2*threadIdx.x; k < K; k += 2*blockDim.x) {
        const float2 v = *(const float2 *) (x + k);
        *(__half2 *) (y + k) = __floats2half2_rn(v.x, v.y);
    }
}

void ggml_cuda_moe_tiled_block(ggml_backend_cuda_context & ctx,
        const ggml_tensor * gu, const ggml_tensor * y, const ggml_tensor * ids, const ggml_tensor * gu_scale, float b, float lb,
        const ggml_tensor * dn, const ggml_tensor * dn_scale, ggml_tensor * dst,
        const ggml_tensor * red_s, const ggml_tensor * red_w, ggml_tensor * red_dst) {
    GGML_ASSERT(ggml_cuda_mmid_tiled(gu) && (gu->flags & GGML_TENSOR_FLAG_NVFP4_TILED_GLU) && ggml_cuda_mmid_tiled(dn) &&
                !(dn->flags & GGML_TENSOR_FLAG_NVFP4_TILED_GLU));
    GGML_ASSERT(y->type == GGML_TYPE_F32 && y->nb[0] == sizeof(float) && dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float));
    const int K1    = (int) gu->ne[0];
    const int N1    = (int) gu->ne[1];
    const int n_ff  = N1 / 2;
    const int K2    = (int) dn->ne[0];
    const int N2    = (int) dn->ne[1];
    const int n_exp = (int) gu->ne[2];
    const int n_used  = (int) ids->ne[0];
    const int n_tok   = (int) ids->ne[1];
    const int n_pairs = n_used*n_tok;
    GGML_ASSERT(K2 == n_ff && K1 % (2*MT_K) == 0 && K2 % (2*MT_K) == 0 && N1 % MT_ROWS == 0 && N2 % MT_ROWS == 0);
    GGML_ASSERT(dst->ne[0] == N2 && dst->ne[1] == n_used && dst->ne[2] == n_tok && dst->nb[2] == dst->ne[1]*dst->nb[1]);

    const int si1  = (int) (ids->nb[1] / sizeof(int32_t));
    const int ne11 = (int) y->ne[1];
    const int64_t nb11 = ne11 == 1 ? y->nb[2] : y->nb[1];
    GGML_ASSERT(y->nb[2] % nb11 == 0);
    const int sis1 = (int) (y->nb[2] / nb11);
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_pairs);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_pairs);
    const int ntj = (n_pairs + MG_BN - 1)/MG_BN + n_exp;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(), ntj);
    moe_tiled_sort<<<1, MT_SORT_THREADS, 3*n_exp*sizeof(int), stream>>>((const int32_t *) ids->data, si1, n_tok, n_used, ne11, sis1,
        n_exp, ids_src1.get(), ids_dst.get(), tiles.get(), ntj);

    // the src1 rows (n_tok*ne11 of them, in units of nb11) in F16
    const int n_rows = n_tok*ne11;
    ggml_cuda_pool_alloc<__half> Y(ctx.pool(), (size_t) n_rows*K1);
    moe_tiled_rows_f16<<<n_rows, 256, 0, stream>>>((const char *) y->data, nb11, Y.get(), K1);

    // the situ output in F16, sorted, padded by a tile for the unconditional loads of the last one
    ggml_cuda_pool_alloc<__half> H(ctx.pool(), (size_t) (n_pairs + MG_BN)*n_ff);
    CUDA_CHECK(cudaMemsetAsync(H.get() + (size_t) n_pairs*n_ff, 0, (size_t) MG_BN*n_ff*sizeof(__half), stream));

    constexpr int bm = 128;
    const size_t smem = (2*bm*MG_SA + 2*MG_BN*MT_K)*sizeof(__half);
    static bool attr = false;
    if (!attr) {
        CUDA_CHECK(cudaFuncSetAttribute(moe_tiled_gemm<bm, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        CUDA_CHECK(cudaFuncSetAttribute(moe_tiled_gemm<bm, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
        attr = true;
    }
    moe_tiled_gemm<bm, true, true><<<dim3(N1 / bm, ntj), mg_nt<bm>(), smem, stream>>>((const uint8_t *) gu->data, gu->nb[2], K1,
        Y.get(), tiles.get(), ids_dst.get(), gu_scale ? (const float *) gu_scale->data : nullptr, nullptr, 0, n_ff, b, lb,
        ids_src1.get(), H.get(), nullptr, nullptr, 0);
    if (red_dst) {
        // the weighted sum of the slots: the down tiles add into the rows of the tokens. Zeroed only now: the output may
        // lie over the inputs of the block (dead after it in the graph), which the first projection has read by then
        GGML_ASSERT(red_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(red_dst) && red_dst->ne[0] == N2 && ggml_nrows(red_dst) == n_tok);
        GGML_ASSERT(red_w && ggml_is_contiguous(red_w) && ggml_nelements(red_w) == n_pairs && (!red_s || ggml_nelements(red_s) == n_pairs));
        CUDA_CHECK(cudaMemsetAsync(red_dst->data, 0, ggml_nbytes(red_dst), stream));
    }
    moe_tiled_gemm<bm, false, false><<<dim3(N2 / bm, ntj), mg_nt<bm>(), smem, stream>>>((const uint8_t *) dn->data, dn->nb[2], K2,
        H.get(), tiles.get(), ids_dst.get(), dn_scale ? (const float *) dn_scale->data : nullptr,
        (float *) (red_dst ? red_dst->data : dst->data), red_dst ? red_dst->nb[1] : dst->nb[1], N2 / 2, 0.0f, 0.0f,
        nullptr, nullptr, red_dst ? (const float *) red_w->data : nullptr, red_dst && red_s ? (const float *) red_s->data : nullptr, n_used);
}
