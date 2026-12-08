#include "common.h"
#include "dequantize.h"
#include "qwen4exp-impl.h"

#ifndef QWEN4_Q6K_WORD
#define QWEN4_Q6K_WORD 1
#endif


// kernel_mul_mv_q6_K_f32_impl for NR consecutive rows from src0_row0, partial sums per lane
template <short NR, short NE00>
static inline void qwen4exp_q6_K_rows(
        device const char  * src0_row0,
        uint64_t             nb01,
        device const float * yy,
        ushort               tiisg,
        thread float       * sumf) {
    constexpr int ne00 = NE00;
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = ne00/QK_K;

    device const block_q6_K * x = (device const block_q6_K *) src0_row0;

    float yl[16];

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i0 = 0; i0 < nb; i0 += 2) {
        const int i = i0 + ix;
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < NR; ++row) {
#if QWEN4_Q6K_WORD
            // four weights per 32-bit word, and the fp operations of the per-byte code written out in the order its
            // compiled form runs them (measured bitwise against kernel_mul_mv_q6_K_f32): per sum a product, then fmas
            // over l; then sums[2]*sc[4] and fmas of sums[0], sums[1], sums[3]; then fma(d, ., sumf)
            {
                const uint w1 = as_type<uint>(uchar4(*(device const packed_uchar4 *) q1));
                const uint w2 = as_type<uint>(uchar4(*(device const packed_uchar4 *) q2));
                const uint wh = as_type<uint>(uchar4(*(device const packed_uchar4 *) qh));
                const float4 f0 = float4(int4(as_type<uchar4>((w1 & 0x0F0F0F0Fu)        | ((wh & 0x03030303u) << 4))) - 32);
                const float4 f1 = float4(int4(as_type<uchar4>((w2 & 0x0F0F0F0Fu)        | ((wh & 0x0C0C0C0Cu) << 2))) - 32);
                const float4 f2 = float4(int4(as_type<uchar4>(((w1 >> 4) & 0x0F0F0F0Fu) |  (wh & 0x30303030u)))       - 32);
                const float4 f3 = float4(int4(as_type<uchar4>(((w2 >> 4) & 0x0F0F0F0Fu) | ((wh & 0xC0C0C0C0u) >> 2))) - 32);
                float s0 = yl[0]*f0[0], s1 = yl[1]*f1[0], s2 = yl[2]*f2[0], s3 = yl[3]*f3[0];
                FOR_UNROLL (short l = 1; l < 4; ++l) {
                    s0 = fma(yl[4*l + 0], f0[l], s0);
                    s1 = fma(yl[4*l + 1], f1[l], s1);
                    s2 = fma(yl[4*l + 2], f2[l], s2);
                    s3 = fma(yl[4*l + 3], f3[l], s3);
                }
                float u = s2*(float) sc[4];
                u = fma(s0, (float) sc[0], u);
                u = fma(s1, (float) sc[2], u);
                u = fma(s3, (float) sc[6], u);
                sumf[row] = fma((float) dh[0], u, sumf[row]);
            }
#else
            float4 sums = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);
#endif

            q1 += nb01;
            q2 += nb01;
            qh += nb01;
            sc += nb01;
            dh += nb01/2;
        }
    }
}

// qwen4exp_q6_K_rows for MT vectors, written as the one-vector code with a loop over the vectors around each
// expression, so that every vector sums bitwise as with qwen4exp_q6_K_rows
template <short NR, short NE00, short MT>
static inline void qwen4exp_q6_K_rows_mt(
        device const char  * src0_row0,
        uint64_t             nb01,
        device const float * const thread * yy,
        ushort               tiisg,
        thread float      (* sumf)[NR]) {
    constexpr int ne00 = NE00;
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = ne00/QK_K;

    device const block_q6_K * x = (device const block_q6_K *) src0_row0;

    float yl[MT][16];

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i0 = 0; i0 < nb; i0 += 2) {
        const int i = i0 + ix;
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        FOR_UNROLL (short m = 0; m < MT; ++m) {
            device const float * y = yy[m] + i * QK_K + y_offset;

            // four float4 loads (y_offset is a multiple of 4)
            const float4 a0 = *(device const float4 *) (y +  0);
            const float4 a1 = *(device const float4 *) (y + 32);
            const float4 a2 = *(device const float4 *) (y + 64);
            const float4 a3 = *(device const float4 *) (y + 96);
            FOR_UNROLL (short l = 0; l < 4; ++l) {
                yl[m][4*l + 0] = a0[l];
                yl[m][4*l + 1] = a1[l];
                yl[m][4*l + 2] = a2[l];
                yl[m][4*l + 3] = a3[l];
            }
        }

        for (short row = 0; row < NR; ++row) {
#if QWEN4_Q6K_WORD
            // the weights once for every vector, each vector in the fp order of qwen4exp_q6_K_rows
            const uint w1 = as_type<uint>(uchar4(*(device const packed_uchar4 *) q1));
            const uint w2 = as_type<uint>(uchar4(*(device const packed_uchar4 *) q2));
            const uint wh = as_type<uint>(uchar4(*(device const packed_uchar4 *) qh));
            const float4 f0 = float4(int4(as_type<uchar4>((w1 & 0x0F0F0F0Fu)        | ((wh & 0x03030303u) << 4))) - 32);
            const float4 f1 = float4(int4(as_type<uchar4>((w2 & 0x0F0F0F0Fu)        | ((wh & 0x0C0C0C0Cu) << 2))) - 32);
            const float4 f2 = float4(int4(as_type<uchar4>(((w1 >> 4) & 0x0F0F0F0Fu) |  (wh & 0x30303030u)))       - 32);
            const float4 f3 = float4(int4(as_type<uchar4>(((w2 >> 4) & 0x0F0F0F0Fu) | ((wh & 0xC0C0C0C0u) >> 2))) - 32);
            const float c0 = sc[0], c2 = sc[2], c4 = sc[4], c6 = sc[6];
            const float dd = dh[0];
            FOR_UNROLL (short m = 0; m < MT; ++m) {
                float s0 = yl[m][0]*f0[0], s1 = yl[m][1]*f1[0], s2 = yl[m][2]*f2[0], s3 = yl[m][3]*f3[0];
                FOR_UNROLL (short l = 1; l < 4; ++l) {
                    s0 = fma(yl[m][4*l + 0], f0[l], s0);
                    s1 = fma(yl[m][4*l + 1], f1[l], s1);
                    s2 = fma(yl[m][4*l + 2], f2[l], s2);
                    s3 = fma(yl[m][4*l + 3], f3[l], s3);
                }
                float u = s2*c4;
                u = fma(s0, c0, u);
                u = fma(s1, c2, u);
                u = fma(s3, c6, u);
                sumf[m][row] = fma(dd, u, sumf[m][row]);
            }
#else
            FOR_UNROLL (short m = 0; m < MT; ++m) {
                float4 sums = {0.f, 0.f, 0.f, 0.f};

                FOR_UNROLL (short l = 0; l < 4; ++l) {
                    sums[0] += yl[m][4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                    sums[1] += yl[m][4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                    sums[2] += yl[m][4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                    sums[3] += yl[m][4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
                }

                sumf[m][row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);
            }
#endif

            q1 += nb01;
            q2 += nb01;
            qh += nb01;
            sc += nb01;
            dh += nb01/2;
        }
    }
}

// one simdgroup per NR consecutive Q8_0 rows of NE00 values from src0_row0, partial sums per lane (the caller reduces
// them with simd_sum): the routed experts of the MTP layer, whose draft only has to be deterministic
template <short NR, short NE00>
static inline void qwen4exp_q8_0_rows_sg(
        device const char  * src0_row0,
        uint64_t             nb01,
        device const float * yy,
        ushort               tiisg,
        thread float       * sumf) {
    constexpr short NQ = 8;
    constexpr int   nb = NE00/QK8_0;

    const short ix = tiisg/(N_SIMDWIDTH/NQ);
    const short il = tiisg%(N_SIMDWIDTH/NQ);

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/4) {
        float yl[NQ];
        device const float * y = yy + ib*QK8_0 + il*NQ;
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            yl[i] = y[i];
        }
        FOR_UNROLL (short row = 0; row < NR; ++row) {
            device const block_q8_0 * xb = (device const block_q8_0 *) (src0_row0 + row*nb01) + ib;
            device const int8_t * qs = xb->qs + il*NQ;
            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i]*yl[i];
            }
            sumf[row] += sumq*xb->d;
        }
    }
}

// qwen4exp_q6_K_rows over rows staged in threadgroup memory
template <short NR, short NE00>
static inline void qwen4exp_q6_K_rows_tg(
        threadgroup const char * src0_row0,
        uint64_t             nb01,
        device const float * yy,
        ushort               tiisg,
        thread float       * sumf) {
    constexpr int ne00 = NE00;
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = ne00/QK_K;

    threadgroup const block_q6_K * x = (threadgroup const block_q6_K *) src0_row0;

    float yl[16];

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i0 = 0; i0 < nb; i0 += 2) {
        const int i = i0 + ix;
        threadgroup const uint8_t * q1 = x[i].ql + q_offset_l;
        threadgroup const uint8_t * q2 = q1 + 32;
        threadgroup const uint8_t * qh = x[i].qh + q_offset_h;
        threadgroup const int8_t  * sc = x[i].scales + is;
        threadgroup const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < NR; ++row) {
            float4 sums = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);

            q1 += nb01;
            q2 += nb01;
            qh += nb01;
            sc += nb01;
            dh += nb01/2;
        }
    }
}

// kernel_mul_mv_q8_0_f32_impl partial sums of NR0 rows for simdgroup sgv of N_SG_Q8_0
template <short NR0>
static inline void qwen4exp_q8_0_rows(
        device const char  * const * rows,
        device const float * y,
        int                  ne00,
        short                sgv,
        ushort               tiisg,
        thread float       * sumf) {
    constexpr short NQ = 8;

    const int nb = ne00/QK8_0;

    const short ix = tiisg/(N_SIMDWIDTH/NQ);
    const short il = tiisg%(N_SIMDWIDTH/NQ);

    const int ib0 = sgv*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += N_SG_Q8_0*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ((device const block_q8_0 *) rows[row])[ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*((device const block_q8_0 *) rows[row])[ib].d;
        }

        yb += N_SG_Q8_0*NQ*QK8_0;
    }
}

// helper_mv_reduce_and_write without the write: the row totals, valid in every thread
template <short NR0>
static inline void qwen4exp_mv_reduce(
        thread float      * sumf,
        thread float      * tot,
        threadgroup float * shmem,
        ushort              tiisg,
        ushort              sgitg) {
    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = shmem + N_SIMDWIDTH*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        tot[row] = simd_sum(shmem_f32[row][tiisg]);
    }
}


// Qwen4 hyper-connection mix for one token, the chain
//   RMS_NORM + MUL (grouped norm) -> MUL_MAT (hc_down|hc_inject, Q8_0) -> SCALE -> silu -> MUL_MAT (hc_up, Q8_0) -> DSV4_HC_PRE
// in two dispatches instead of six. Each kernel repeats the reductions of the kernels it replaces in the same order
// (kernel_rms_norm_fuse_impl, kernel_mul_mv_q8_0_f32_impl with N_SG_Q8_0 simdgroups and N_R0_Q8_0 rows,
// kernel_dsv4_hc_pre_gated_f32), so the results are bitwise those of the unfused chain.

// grid: n_hc threadgroups of nth_norm (512) threads: the per-stream RMS scale exactly as kernel_rms_norm_fuse_impl<float4>
// reduces it, written to scale[s] for kernel_qwen4exp_hc_down_q8_0
kernel void kernel_qwen4exp_hc_rms(
        constant ggml_metal_kargs_qwen4exp_hc_mix & args,
        device const char * x,
        device       char * scale,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    x     += tgpig.y*args.nb_x2;
    scale += tgpig.y*args.nb_sc1;

    device const float4 * x4 = (device const float4 *) (x + tgpig.x*args.nb_x1);

    const int ne00_t = args.n_embd/4;

    float sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < ne00_t; i00 += ntg.x) {
        sumf += dot(x4[i00], x4[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean = sumf/args.n_embd;
    if (tpitg.x == 0) {
        ((device float *) scale)[tgpig.x] = 1.0f/sqrt(mean + args.eps);
    }
}

// grid: one threadgroup per NR0 rows of hc_down|hc_inject (the per-row reduction does not depend on NR0), N_SG_Q8_0 simdgroups
// x [n_embd, n_hc] -> xn [n_embd, n_hc] (written by threadgroup 0), lo [n_rows] = scale_lo * (W_down|inject @ xn)
// specialized for n_embd = NE, n_hc = 4 and the 512-thread rms_norm split, so every loop has a constant trip count and
// the loads of a thread can be issued together
template <short NR0, int NE>
kernel void kernel_qwen4exp_hc_down_q8_0(
        constant ggml_metal_kargs_qwen4exp_hc_mix & args,
        device const char * x,
        device const char * w_norm,
        device const char * w_down,
        device       char * xn,
        device       char * lo,
        device const char * scale_in,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NQ   = 8;
    constexpr short NHC  = 4;

    x        += tgpig.y*args.nb_x2;
    xn       += tgpig.y*args.nb_xn2;
    lo       += tgpig.y*args.nb_lo1;
    scale_in += tgpig.y*args.nb_sc1;
    constexpr short NSG  = N_SG_Q8_0;
    constexpr short NVSG = NE/4/N_SIMDWIDTH;      // simdgroups of the unfused rms_norm, one float4 per thread
    constexpr short NIT  = NE*NHC/QK8_0/(NSG*NQ); // matvec blocks per thread

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    float scale[NHC];
    FOR_UNROLL (short s = 0; s < NHC; ++s) {
        scale[s] = ((device const float *) scale_in)[s];
    }

    const int r0 = tgpig.x*NR0;

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        ax[row] = (device const block_q8_0 *) (w_down + (uint64_t) min(r0 + row, args.n_rows - 1)*args.nb_down1);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(N_SIMDWIDTH/NQ);
    const short il = tiisg%(N_SIMDWIDTH/NQ);

    const int ib0 = sgitg*NQ + ix;

    FOR_UNROLL (short it = 0; it < NIT; ++it) {
        const int ib = ib0 + it*NSG*NQ;
        const int j0 = ib*QK8_0 + il*NQ;
        const short s = (it*NSG*NQ*QK8_0)/NE; // ib0*QK8_0 + il*NQ < NSG*NQ*QK8_0 <= NE
        device const float * xs = (device const float *) (x      + s*args.nb_x1)  + (j0 - s*NE);
        device const float * ws = (device const float *) (w_norm + s*args.nb_wn1) + (j0 - s*NE);

        float yl[NQ];
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            yl[i] = (xs[i]*scale[s])*ws[i];
        }

        // the loop covers every element once per threadgroup: threadgroup 0 stores the normed streams from the same
        // registers (a separate store loop can round differently under fast math)
        if (tgpig.x == 0) {
            device float * xns = (device float *) (xn + s*args.nb_xn1) + (j0 - s*NE);
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                xns[i] = yl[i];
            }
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }
    }

    // helper_mv_reduce_and_write
    threadgroup float * shmem_mv[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        shmem_mv[row] = shmem_f32 + N_SIMDWIDTH*row;
        if (sgitg == 0) {
            shmem_mv[row][tiisg] = 0.0f;
        }
        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_mv[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < args.n_rows; ++row) {
        const float tot = simd_sum(shmem_mv[row][tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            ((device float *) lo)[r0 + row] = args.scale_lo*tot + 0.0f;
        }
    }
}

// the hc_down|hc_inject matvec over xn already in memory (written by the rms_norm_mul kernel itself), as
// kernel_mul_mv_q8_0_f32_impl with N_SG_Q8_0 simdgroups and NR0 rows per threadgroup, then the scale
template <short NR0>
kernel void kernel_qwen4exp_hc_down_xn_q8_0(
        constant ggml_metal_kargs_qwen4exp_hc_mix & args,
        device const char * xn,
        device const char * w_down,
        device       char * lo,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    xn += tgpig.y*args.nb_xn2;
    lo += tgpig.y*args.nb_lo1;

    const int r0 = tgpig.x*NR0;

    device const char * rows[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        rows[row] = w_down + (uint64_t) min(r0 + row, args.n_rows - 1)*args.nb_down1;
    }

    float sumf[NR0] = { 0.f };
    float tot[NR0];
    qwen4exp_q8_0_rows<NR0>(rows, (device const float *) xn, args.n_embd*args.n_hc, sgitg, tiisg, sumf);
    qwen4exp_mv_reduce<NR0>(sumf, tot, (threadgroup float *) shmem, tiisg, sgitg);

    if (tiisg == 0 && sgitg == 0) {
        for (short row = 0; row < NR0 && r0 + row < args.n_rows; ++row) {
            ((device float *) lo)[r0 + row] = args.scale_lo*tot[row] + 0.0f;
        }
    }
}

typedef decltype(kernel_qwen4exp_hc_down_xn_q8_0<2>) kernel_qwen4exp_hc_down_xn_q8_0_t;

// several tokens: the rows of one threadgroup for every token in turn (the weights are read from memory once), each
// token reduced as kernel_qwen4exp_hc_down_xn_q8_0 reduces it
template <short NR0, short NT>
kernel void kernel_qwen4exp_hc_down_xn_nt_q8_0(
        constant ggml_metal_kargs_qwen4exp_hc_mix & args,
        device const char * xn,
        device const char * w_down,
        device       char * lo,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int r0 = tgpig.x*NR0;

    device const char * rows[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        rows[row] = w_down + (uint64_t) min(r0 + row, args.n_rows - 1)*args.nb_down1;
    }

    float tot[NT][NR0];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        float sumf[NR0] = { 0.f };
        qwen4exp_q8_0_rows<NR0>(rows, (device const float *) (xn + t*args.nb_xn2), args.n_embd*args.n_hc, sgitg, tiisg, sumf);
        qwen4exp_mv_reduce<NR0>(sumf, tot[t], (threadgroup float *) shmem, tiisg, sgitg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tiisg == 0 && sgitg == 0) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            for (short row = 0; row < NR0 && r0 + row < args.n_rows; ++row) {
                ((device float *) (lo + t*args.nb_lo1))[r0 + row] = args.scale_lo*tot[t][row] + 0.0f;
            }
        }
    }
}

typedef decltype(kernel_qwen4exp_hc_down_xn_nt_q8_0<2, 2>) kernel_qwen4exp_hc_down_xn_nt_q8_0_t;

template [[host_name("kernel_qwen4exp_hc_down_xn_nt2_q8_0")]] kernel kernel_qwen4exp_hc_down_xn_nt_q8_0_t kernel_qwen4exp_hc_down_xn_nt_q8_0<2, 2>;
template [[host_name("kernel_qwen4exp_hc_down_xn_nt3_q8_0")]] kernel kernel_qwen4exp_hc_down_xn_nt_q8_0_t kernel_qwen4exp_hc_down_xn_nt_q8_0<2, 3>;
template [[host_name("kernel_qwen4exp_hc_down_xn_nt4_q8_0")]] kernel kernel_qwen4exp_hc_down_xn_nt_q8_0_t kernel_qwen4exp_hc_down_xn_nt_q8_0<2, 4>;

template [[host_name("kernel_qwen4exp_hc_down_xn_q8_0_nr1")]] kernel kernel_qwen4exp_hc_down_xn_q8_0_t kernel_qwen4exp_hc_down_xn_q8_0<1>;
template [[host_name("kernel_qwen4exp_hc_down_xn_q8_0_nr2")]] kernel kernel_qwen4exp_hc_down_xn_q8_0_t kernel_qwen4exp_hc_down_xn_q8_0<2>;
template [[host_name("kernel_qwen4exp_hc_down_xn_q8_0_nr4")]] kernel kernel_qwen4exp_hc_down_xn_q8_0_t kernel_qwen4exp_hc_down_xn_q8_0<4>;

typedef decltype(kernel_qwen4exp_hc_down_q8_0<2, 2048>) kernel_qwen4exp_hc_down_q8_0_t;

template [[host_name("kernel_qwen4exp_hc_down_q8_0_nr1")]]  kernel kernel_qwen4exp_hc_down_q8_0_t kernel_qwen4exp_hc_down_q8_0<1, 2048>;
template [[host_name("kernel_qwen4exp_hc_down_q8_0_nr2")]]  kernel kernel_qwen4exp_hc_down_q8_0_t kernel_qwen4exp_hc_down_q8_0<2, 2048>;
template [[host_name("kernel_qwen4exp_hc_down_q8_0_nr4")]]  kernel kernel_qwen4exp_hc_down_q8_0_t kernel_qwen4exp_hc_down_q8_0<4, 2048>;
template [[host_name("kernel_qwen4exp_hc_down_q8_0_nr10")]] kernel kernel_qwen4exp_hc_down_q8_0_t kernel_qwen4exp_hc_down_q8_0<10, 2048>;

// grid: one simdgroup per output element e: the hc_up rows s*n_embd + e of every stream s, then the gated mean
// lo [n_lo] (scaled, before silu), xn [n_embd, n_hc] -> mixed [n_embd]
kernel void kernel_qwen4exp_hc_up_pre_q8_0(
        constant ggml_metal_kargs_qwen4exp_hc_mix & args,
        device const char * lo,
        device const char * w_up,
        device const char * xn,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort   nsg[[simdgroups_per_threadgroup]]) {
    constexpr short NQ = 8;

    lo  += tgpig.y*args.nb_lo1;
    xn  += tgpig.y*args.nb_xn2;
    dst += tgpig.y*args.nb_pre1;

    const int e = tgpig.x*nsg + sgitg;
    if (e >= args.n_embd) {
        return;
    }

    const int nb = args.n_lo/QK8_0;

    const short ix = tiisg/(N_SIMDWIDTH/NQ);
    const short il = tiisg%(N_SIMDWIDTH/NQ);

    // the unfused matvec runs N_SG_Q8_0 simdgroups over the blocks of a row; with n_lo/QK8_0 <= NQ blocks only its
    // first simdgroup has any, so a row is one simd_sum, and the cross-simdgroup sum only adds zeros
    float yl[NQ];
    if (ix < nb) {
        // silu as the unary kernel computes it, on float4
        device const float4 * ls = (device const float4 *) ((device const float *) lo + ix*QK8_0 + il*NQ);
        for (short i = 0; i < NQ/4; ++i) {
            const float4 v = ls[i];
            const float4 r = v / (1 + exp(-v));
            for (short k = 0; k < 4; ++k) {
                yl[4*i + k] = r[k];
            }
        }
    }

    constexpr short n_hc = 4;

    float gate[n_hc];
    FOR_UNROLL (short s = 0; s < n_hc; ++s) {
        float sumf = 0.f;
        if (ix < nb) {
            device const block_q8_0 * ax = (device const block_q8_0 *) (w_up + (uint64_t) (s*args.n_embd + e)*args.nb_up1);
            device const int8_t * qs = ax[ix].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf += sumq*ax[ix].d;
        }
        gate[s] = simd_sum(sumf);
    }

    // kernel_dsv4_hc_pre_gated_f32
    device const char * xb = xn + e*sizeof(float);
    float result = 0.0f;
    FOR_UNROLL (short ih = 0; ih < n_hc; ++ih) {
        const float g  = 1.0f/(1.0f + exp(-gate[ih]));
        const float xv = *(device const float *) (xb + ih*args.nb_xn1);
        result = fma(xv, g, result);
    }

    if (tiisg == 0) {
        ((device float *) dst)[e] = args.scale_pre*result;
    }
}

// Qwen4 MoE block of one token: routed experts (Q6_K, MUL_MAT_ID) and the shared expert (Q8_0), the weighted sum,
// the sigmoid-gated shared output, the residual and DSV4_HC_POST, in two kernels. As above, each matvec repeats the
// reduction of the kernel it replaces (kernel_mul_mv_q6_K_f32_impl with N_R0_Q6_K rows per simdgroup,
// kernel_mul_mv_q8_0_f32_impl with N_SG_Q8_0 simdgroups), and the elementwise steps use the same expressions as
// kernel_swiglu, kernel_moe_reduce_f32 and kernel_dsv4_hc_post_nocomb_f32.

// grid: n_used*n_ff/(N_R0_Q6_K*4) threadgroups for the routed experts (4 independent simdgroups each), then
// n_ff/N_R0_Q8_0 threadgroups for the shared expert (N_SG_Q8_0 simdgroups on N_R0_Q8_0 rows)

// kernel_topk_moe_f32 (softmax gating, normalized weights, no probability bias) for one token in one simdgroup:
// the ids and weights of the top_k experts go to threadgroup memory
template <int N_EXPERT, int TOP_K>
static inline void qwen4exp_topk_moe(
        device const float * logits_row,
        float clamp, float bias, float scale,
        threadgroup int32_t * ids_tg,
        threadgroup float   * wts_tg,
        ushort tiisg) {
    const int n_expert   = N_EXPERT;
    const int top_k      = TOP_K;
    const int lane       = (int) tiisg;
    const int n_per_lane = (n_expert + 31) / 32;

    float wt[32];
    float output_weights[32];
    FOR_UNROLL (int i = 0; i < 32; ++i) {
        wt[i]            = -INFINITY;
        output_weights[i] = 0.0f;
    }

    for (int i = lane; i < n_expert; i += 32) {
        const float v = logits_row[i];
        wt[i / 32] = isnan(v) ? -FLT_MAX : v;
    }

    {
        float max_val = -INFINITY;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            max_val = max(max_val, wt[i]);
        }
        max_val = simd_max(max_val);

        float sum_val = 0.0f;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] = exp(wt[i] - max_val);
            sum_val += wt[i];
        }
        sum_val = simd_sum(sum_val);

        const float inv_sum = 1.0f / sum_val;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] *= inv_sum;
        }
    }

    float wt_sum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float best_val  = -INFINITY;
        float best_key  = -INFINITY;
        int   best_expert = -1;

        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const int   expert = lane + i * 32;
            const float key    = wt[i];
            if (expert < n_expert && (key > best_key || (key == best_key && expert < best_expert))) {
                best_val    = wt[i];
                best_key    = key;
                best_expert = expert;
            }
        }

        FOR_UNROLL (int mask = 16; mask > 0; mask >>= 1) {
            const float val    = simd_shuffle_xor(best_val, mask);
            const float key    = simd_shuffle_xor(best_key, mask);
            const int   expert = simd_shuffle_xor(best_expert, mask);
            if (key > best_key || (key == best_key && expert < best_expert)) {
                best_val    = val;
                best_key    = key;
                best_expert = expert;
            }
        }

        if ((best_expert & 31) == lane) {
            wt[best_expert / 32] = -INFINITY;
        }

        if ((k & 31) == lane) {
            output_weights[k / 32] = best_val;
        }

        if ((best_expert & 31) == lane) {
            ids_tg[k] = best_expert;
            wt_sum += best_val;
        }
    }

    wt_sum = simd_sum(wt_sum);
    wt_sum = max(wt_sum, clamp) + bias;
    const float inv = 1.0f / wt_sum;
    FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
        output_weights[i] *= inv;
    }

    FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
        const int idx = i * 32 + lane;
        if (idx < top_k) {
            wts_tg[idx] = output_weights[i] * scale;
        }
    }
}


// the gate and up rows r0.. of expert id for the n_u tokens ut[] that selected it (in slots ue[]), the weights read once:
// each token sums as for one (qwen4exp_q6_K_rows / _multi), so its swiglu is that of the one-token kernel
template <short NR, short MT>
static inline void qwen4exp_moe_up_users(
        constant ggml_metal_kargs_qwen4exp_moe & args,
        device const char * x,
        device const char * gate_exps,
        device const char * up_exps,
        device       char * swiglu_exps,
        int32_t id, int r0, thread const short * ut, thread const short * ue, ushort tiisg) {
    device const float * yv[MT];
    FOR_UNROLL (short m = 0; m < MT; ++m) {
        yv[m] = (device const float *) (x + ut[m]*args.nb_x1);
    }

    float g[MT][NR] = { { 0.f } };
    float u[MT][NR] = { { 0.f } };
    qwen4exp_q6_K_rows_mt<NR, 2048, MT>(gate_exps + id*args.nb_gate_e2 + r0*args.nb_gate_e1, args.nb_gate_e1, yv, tiisg, g);
    qwen4exp_q6_K_rows_mt<NR, 2048, MT>(up_exps   + id*args.nb_up_e2   + r0*args.nb_up_e1,   args.nb_up_e1,   yv, tiisg, u);

    FOR_UNROLL (short m = 0; m < MT; ++m) {
        FOR_UNROLL (short row = 0; row < NR; ++row) {
            const float x0 = simd_sum(g[m][row]);
            const float x1 = simd_sum(u[m][row]);
            if (tiisg == 0) {
                const float silu = x0 / (1.0f + exp(-x0));
                ((device float *) (swiglu_exps + ut[m]*args.nb_ge2))[ue[m]*args.n_ff + r0 + row] = silu*x1;
            }
        }
    }
}

template <short NR, bool Q8 = false>
static inline void qwen4exp_moe_up_impl(
        constant ggml_metal_kargs_qwen4exp_moe & args,
        device const char * x,
        device       char * ids,
        device const char * gate_exps,
        device const char * up_exps,
        device const char * gate_sh,
        device const char * up_sh,
        device       char * swiglu_exps,
        device       char * swiglu_sh,
        device const char * w_sgate,
        device const char * inject,
        device       char * sig_out,
        device       char * post_out,
        device const char * logits,
        device       char * wts_out,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    // several tokens with the ids in memory: simdgroup slot (tgpig.y, e) runs the unique expert of that index, for every
    // token that selected it, so an expert is read once per verify instead of once per token
    if (!Q8 && args.dedup && (int) tgpig.x < args.n_used*args.n_ff/(NR*4)) {
        const int sg = tgpig.x*4 + sgitg;
        const int e  = sg/(args.n_ff/NR);
        const int r0 = (sg%(args.n_ff/NR))*NR;
        const int uq = tgpig.y*args.n_used + e;

        // lane l holds slot l (token l/n_used, slot l%n_used); the first lane of an id ranks the unique ids
        const int n_slot = args.nt*args.n_used;
        const int my = (int) tiisg < n_slot ? ((device const int32_t *) (ids + (tiisg/args.n_used)*args.nb_ids1))[tiisg%args.n_used] : -1;
        bool first = (int) tiisg < n_slot;
        for (short j = 0; j < 32; ++j) {
            const int o = simd_shuffle(my, j);
            if (j < (short) tiisg && o == my) {
                first = false;
            }
        }
        const uint rank = simd_prefix_exclusive_sum(first ? 1u : 0u);
        const simd_vote::vote_t owner = (simd_vote::vote_t) simd_ballot(first && rank == (uint) uq);
        if (owner == 0) {
            return;
        }
        const int32_t id = simd_shuffle(my, (ushort) ctz(owner));

        simd_vote::vote_t users = (simd_vote::vote_t) simd_ballot(my == id);
        short ut[4], ue[4], n_u = 0;
        while (users != 0 && n_u < 4) {
            const int l = ctz(users);
            users &= users - 1;
            ut[n_u] = l/args.n_used; ue[n_u] = l%args.n_used; n_u++;
        }

        switch (n_u) {
            case 1: qwen4exp_moe_up_users<NR, 1>(args, x, gate_exps, up_exps, swiglu_exps, id, r0, ut, ue, tiisg); break;
            case 2: qwen4exp_moe_up_users<NR, 2>(args, x, gate_exps, up_exps, swiglu_exps, id, r0, ut, ue, tiisg); break;
            case 3: qwen4exp_moe_up_users<NR, 3>(args, x, gate_exps, up_exps, swiglu_exps, id, r0, ut, ue, tiisg); break;
            default: qwen4exp_moe_up_users<NR, 4>(args, x, gate_exps, up_exps, swiglu_exps, id, r0, ut, ue, tiisg); break;
        }
        return;
    }

    // token tgpig.y of the ubatch
    {
        const int it = tgpig.y;
        x           += it*args.nb_x1;
        ids         += it*args.nb_ids1;
        swiglu_exps += it*args.nb_ge2;
        swiglu_sh   += it*args.nb_gs1;
        inject      += it*args.nb_inj1;
        sig_out     += it*args.nb_sig1;
        post_out    += it*args.nb_post1;
        logits      += it*args.nb_lg1;
        wts_out     += it*args.nb_w2;
    }

    device const float * y = (device const float *) x;

    const int n_tg_routed = args.n_used*args.n_ff/(NR*4);
    const int n_tg_shared = args.n_ff/N_R0_Q8_0;

    // the last threadgroup: sigmoid(w_sgate . x) as kernel_mul_mv_t_t_4_impl<float> (N_SG_Q8_0 = 4 simdgroups, 16 floats
    // per thread) and the unary sigmoid kernel, and 2*sigmoid(inject) as the unary sigmoid and scale kernels on float4
    if ((int) tgpig.x == n_tg_routed + n_tg_shared) {
        constexpr short NF = 16;
        const short ix = tiisg/(N_SIMDWIDTH/NF);
        const short il = tiisg%(N_SIMDWIDTH/NF);
        const int ib0 = sgitg*NF + ix;

        device const float4 * y4 = (device const float4 *) x;
        device const float4 * w4 = (device const float4 *) w_sgate;

        float sumf[1] = { 0.f };
        for (int ib = ib0; ib < args.n_embd/32; ib += 4*NF) {
            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF/4; ++i) {
                sumq += dot(w4[(ib*32 + il*NF)/4 + i], y4[(ib*32 + il*NF)/4 + i]);
            }
            sumf[0] += sumq;
        }
        float tot[1];
        qwen4exp_mv_reduce<1>(sumf, tot, (threadgroup float *) shmem, tiisg, sgitg);

        if (sgitg == 0 && tiisg == 0) {
            const float g = tot[0];
            *(device float *) sig_out = 1 / (1 + exp(-g));

            const float4 iv = *(device const float4 *) inject;
            const float4 sg = 1 / (1 + exp(-iv));
            *(device float4 *) post_out = args.post_scale*sg + args.post_bias;
        }
        return;
    }

    if ((int) tgpig.x < n_tg_routed) {
        const int sg = tgpig.x*4 + sgitg;
        const int e  = sg/(args.n_ff/NR);
        const int r0 = (sg%(args.n_ff/NR))*NR;

        int32_t id;
        if (args.has_topk) {
            // the routing of this token, recomputed by every threadgroup (one simdgroup, 256 logits): no separate
            // top-k dispatch on the critical path; threadgroup 0 stores the ids and weights for the down kernel
            threadgroup int32_t * ids_tg = (threadgroup int32_t *) shmem;
            threadgroup float   * wts_tg = (threadgroup float *) (shmem + 64);
            if (sgitg == 0) {
                qwen4exp_topk_moe<256, 8>((device const float *) logits, args.tk_clamp, args.tk_bias, args.tk_scale, ids_tg, wts_tg, tiisg);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            id = ids_tg[e];
            if (tgpig.x == 0 && sgitg == 0 && tiisg < 8) {
                ((device int32_t *) ids)[tiisg] = ids_tg[tiisg];
                ((device float   *) wts_out)[tiisg] = wts_tg[tiisg];
            }
        } else {
            id = ((device const int32_t *) ids)[e];
        }

        float g[NR] = { 0.f };
        float u[NR] = { 0.f };
        if (Q8) {
            qwen4exp_q8_0_rows_sg<NR, 2048>(gate_exps + id*args.nb_gate_e2 + r0*args.nb_gate_e1, args.nb_gate_e1, y, tiisg, g);
            qwen4exp_q8_0_rows_sg<NR, 2048>(up_exps   + id*args.nb_up_e2   + r0*args.nb_up_e1,   args.nb_up_e1,   y, tiisg, u);
        } else {
            qwen4exp_q6_K_rows<NR, 2048>(gate_exps + id*args.nb_gate_e2 + r0*args.nb_gate_e1, args.nb_gate_e1, y, tiisg, g);
            qwen4exp_q6_K_rows<NR, 2048>(up_exps   + id*args.nb_up_e2   + r0*args.nb_up_e1,   args.nb_up_e1,   y, tiisg, u);
        }

        FOR_UNROLL (short row = 0; row < NR; ++row) {
            const float x0 = simd_sum(g[row]);
            const float x1 = simd_sum(u[row]);
            if (tiisg == 0) {
                const float silu = x0 / (1.0f + exp(-x0));
                ((device float *) swiglu_exps)[e*args.n_ff + r0 + row] = silu*x1;
            }
        }
        return;
    }

    // shared expert: rows r0, r0 + 1 of ffn_gate_shexp and ffn_up_shexp
    const int r0 = (tgpig.x - n_tg_routed)*N_R0_Q8_0;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    device const char * rows_g[N_R0_Q8_0];
    device const char * rows_u[N_R0_Q8_0];
    FOR_UNROLL (short row = 0; row < N_R0_Q8_0; ++row) {
        rows_g[row] = gate_sh + (r0 + row)*args.nb_gate_sh1;
        rows_u[row] = up_sh   + (r0 + row)*args.nb_up_sh1;
    }

    float sg[N_R0_Q8_0] = { 0.f };
    float su[N_R0_Q8_0] = { 0.f };
    float tg[N_R0_Q8_0];
    float tu[N_R0_Q8_0];

    qwen4exp_q8_0_rows<N_R0_Q8_0>(rows_g, y, args.n_embd, sgitg, tiisg, sg);
    qwen4exp_mv_reduce<N_R0_Q8_0>(sg, tg, shmem_f32, tiisg, sgitg);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    qwen4exp_q8_0_rows<N_R0_Q8_0>(rows_u, y, args.n_embd, sgitg, tiisg, su);
    qwen4exp_mv_reduce<N_R0_Q8_0>(su, tu, shmem_f32, tiisg, sgitg);

    if (tiisg == 0 && sgitg == 0) {
        FOR_UNROLL (short row = 0; row < N_R0_Q8_0; ++row) {
            const float x0 = tg[row];
            const float x1 = tu[row];
            const float silu = x0 / (1.0f + exp(-x0));
            ((device float *) swiglu_sh)[r0 + row] = silu*x1;
        }
    }
}

template <short NR, bool Q8>
kernel void kernel_qwen4exp_moe_up(
        constant ggml_metal_kargs_qwen4exp_moe & args,
        device const char * x,
        device       char * ids,
        device const char * gate_exps,
        device const char * up_exps,
        device const char * gate_sh,
        device const char * up_sh,
        device       char * swiglu_exps,
        device       char * swiglu_sh,
        device const char * w_sgate,
        device const char * inject,
        device       char * sig_out,
        device       char * post_out,
        device const char * logits,
        device       char * wts_out,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    qwen4exp_moe_up_impl<NR, Q8>(args, x, ids, gate_exps, up_exps, gate_sh, up_sh, swiglu_exps, swiglu_sh,
            w_sgate, inject, sig_out, post_out, logits, wts_out, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_qwen4exp_moe_up<2, false>) kernel_qwen4exp_moe_up_t;

template [[host_name("kernel_qwen4exp_moe_up_nr1")]]    kernel kernel_qwen4exp_moe_up_t kernel_qwen4exp_moe_up<1, false>;
template [[host_name("kernel_qwen4exp_moe_up_nr2")]]    kernel kernel_qwen4exp_moe_up_t kernel_qwen4exp_moe_up<2, false>;
template [[host_name("kernel_qwen4exp_moe_up_nr4")]]    kernel kernel_qwen4exp_moe_up_t kernel_qwen4exp_moe_up<4, false>;
template [[host_name("kernel_qwen4exp_moe_up_q8_nr1")]] kernel kernel_qwen4exp_moe_up_t kernel_qwen4exp_moe_up<1, true>;

// grid: n_embd/N_R0_Q6_K threadgroups of n_used simdgroups, one per selected expert, on N_R0_Q6_K output rows: each
// simdgroup computes its expert's down rows (and simdgroups 0, 1 the shared down partial sums), then simdgroup 0 forms
// the weighted sum in expert order, the gated shared output, and DSV4_HC_POST into the n_hc streams
template <short NR, bool EPRE, bool Q8 = false>
kernel void kernel_qwen4exp_moe_down(
        constant ggml_metal_kargs_qwen4exp_moe & args,
        device const char * ids,
        device const char * weights,
        device const char * down_exps,
        device const char * swiglu_exps,
        device const char * down_sh,
        device const char * swiglu_sh,
        device const char * sh_gate,
        device const char * residual,
        device const char * post,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NHC = 4;
    constexpr short NU  = 8;

    {
        const int it = tgpig.y;
        ids         += it*args.nb_ids1;
        weights     += it*args.nb_w2;
        swiglu_exps += it*args.nb_ge2;
        swiglu_sh   += it*args.nb_gs1;
        sh_gate     += it*args.nb_sig1;
        residual    += it*args.nb_res2;
        post        += it*args.nb_post1;
        dst         += it*args.nb_dst2;
    }

    threadgroup float * sh_d = (threadgroup float *) shmem;      // [NU][NR]
    threadgroup float * sh_s = sh_d + NU*NR;                     // [N_SG_Q8_0][NR]

    const int r0 = tgpig.x*NR;

    {
        const short e = sgitg;
        const int32_t id = ((device const int32_t *) ids)[e];
        float d[NR] = { 0.f };
        if (Q8) {
            qwen4exp_q8_0_rows_sg<NR, 512>(down_exps + id*args.nb_down_e2 + r0*args.nb_down_e1, args.nb_down_e1,
                    (device const float *) swiglu_exps + e*args.n_ff, tiisg, d);
        } else {
            qwen4exp_q6_K_rows<NR, 512>(down_exps + id*args.nb_down_e2 + r0*args.nb_down_e1, args.nb_down_e1,
                    (device const float *) swiglu_exps + e*args.n_ff, tiisg, d);
        }
        FOR_UNROLL (short row = 0; row < NR; ++row) {
            const float v = simd_sum(d[row]);
            if (tiisg == 0) {
                sh_d[e*NR + row] = v;
            }
        }
    }

    // the shared down rows: simdgroup k < N_SG_Q8_0 forms partial sum k of the unfused matvec
    if (sgitg < N_SG_Q8_0) {
        device const char * rows[NR];
        FOR_UNROLL (short row = 0; row < NR; ++row) {
            rows[row] = down_sh + (r0 + row)*args.nb_down_sh1;
        }
        float sp[NR] = { 0.f };
        qwen4exp_q8_0_rows<NR>(rows, (device const float *) swiglu_sh, args.n_ff, sgitg, tiisg, sp);
        FOR_UNROLL (short row = 0; row < NR; ++row) {
            const float v = simd_sum(sp[row]);
            if (tiisg == 0) {
                sh_s[sgitg*NR + row] = v;
            }
        }
    }

    // the epilogue's inputs are loaded before the barrier, so their latency overlaps the expert rows (EPRE)
    float sig = 0.0f, wts[NU], rvs[NR][NHC], post_lane = 0.0f;
    if (EPRE && sgitg == 0) {
        sig = *(device const float *) sh_gate;
        FOR_UNROLL (short e = 0; e < NU; ++e) {
            wts[e] = ((device const float *) weights)[e];
        }
        if (tiisg == 0) {
            FOR_UNROLL (short row = 0; row < NR; ++row) {
                FOR_UNROLL (short s = 0; s < NHC; ++s) {
                    rvs[row][s] = *(device const float *) (residual + (r0 + row)*sizeof(float) + s*args.nb_res1);
                }
            }
        }
        if (tiisg < NHC) {
            post_lane = ((device const float *) post)[tiisg];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg != 0) {
        return;
    }

    if (!EPRE) {
        sig = *(device const float *) sh_gate;
        if (tiisg < NHC) {
            post_lane = ((device const float *) post)[tiisg];
        }
    }
    float post_reg[NHC];
    FOR_UNROLL (short s = 0; s < NHC; ++s) {
        post_reg[s] = simd_shuffle(post_lane, s);
    }

    FOR_UNROLL (short row = 0; row < NR; ++row) {
        // kernel_moe_reduce_f32
        float moe = 0.0f;
        FOR_UNROLL (short e = 0; e < NU; ++e) {
            moe += sh_d[e*NR + row] * (EPRE ? wts[e] : ((device const float *) weights)[e]);
        }

        const float shexp = simd_sum(tiisg < N_SG_Q8_0 ? sh_s[tiisg*NR + row] : 0.0f);
        const float gated = shexp * sig;
        const float xv    = moe + gated;

        if (tiisg == 0) {
            FOR_UNROLL (short s = 0; s < NHC; ++s) {
                const float rv = EPRE ? rvs[row][s] : *(device const float *) (residual + (r0 + row)*sizeof(float) + s*args.nb_res1);
                float v = xv*post_reg[s] + rv;
                if (args.dbg == 1) v = moe;
                if (args.dbg == 2) v = shexp;
                if (args.dbg == 3) v = gated;
                if (args.dbg == 4) v = xv;
                *(device float *) (dst + (r0 + row)*sizeof(float) + s*args.nb_dst1) = v;
            }
        }
    }
}

typedef decltype(kernel_qwen4exp_moe_down<2, false>) kernel_qwen4exp_moe_down_t;

template [[host_name("kernel_qwen4exp_moe_down_nr1")]]   kernel kernel_qwen4exp_moe_down_t kernel_qwen4exp_moe_down<1, false>;
template [[host_name("kernel_qwen4exp_moe_down_nr2")]]   kernel kernel_qwen4exp_moe_down_t kernel_qwen4exp_moe_down<2, false>;
template [[host_name("kernel_qwen4exp_moe_down_nr4")]]   kernel kernel_qwen4exp_moe_down_t kernel_qwen4exp_moe_down<4, false>;
template [[host_name("kernel_qwen4exp_moe_down_nr2_e")]] kernel kernel_qwen4exp_moe_down_t kernel_qwen4exp_moe_down<2, true>;
template [[host_name("kernel_qwen4exp_moe_down_q8_nr2_e")]] kernel kernel_qwen4exp_moe_down_t kernel_qwen4exp_moe_down<2, true, true>;

// Qwen4 sublayer output: the Q8_0 output projection (kernel_mul_mv_q8_0_f32_impl, N_SG_Q8_0 simdgroups on N_R0_Q8_0
// rows), then DSV4_HC_POST with the 2*sigmoid(inject) weights computed as the unary sigmoid and scale kernels do
kernel void kernel_qwen4exp_out_post_q8_0(
        constant ggml_metal_kargs_qwen4exp_out_post & args,
        device const char * w,
        device const char * y,
        device const char * inject,
        device const char * residual,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = N_R0_Q8_0;
    constexpr short NHC = 4;

    const int r0 = tgpig.x*NR0;

    device const char * rows[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        rows[row] = w + (r0 + row)*args.nb01;
    }

    float sumf[NR0] = { 0.f };
    float tot[NR0];
    qwen4exp_q8_0_rows<NR0>(rows, (device const float *) y, args.ne00, sgitg, tiisg, sumf);
    qwen4exp_mv_reduce<NR0>(sumf, tot, (threadgroup float *) shmem, tiisg, sgitg);

    if (sgitg != 0 || tiisg != 0) {
        return;
    }

    // kernel_unary sigmoid and scale on float4
    const float4 iv = *(device const float4 *) inject;
    const float4 sg = 1 / (1 + exp(-iv));
    const float4 pw = args.scale*sg + args.bias;

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float xv = tot[row];
        FOR_UNROLL (short s = 0; s < NHC; ++s) {
            const float rv = *(device const float *) (residual + (r0 + row)*sizeof(float) + s*args.nb_res1);
            *(device float *) (dst + (r0 + row)*sizeof(float) + s*args.nb_dst1) = xv*pw[s] + rv;
        }
    }
}

// ggml_metal_log1p of unary.metal (the libraries are compiled separately)
static inline float qwen4exp_log1p(float x) {
    const float y = x / (2.0f + x);
    const float y2 = y * y;
    float p = 1.0f / 13.0f;
    p = p * y2 + 1.0f / 11.0f;
    p = p * y2 + 1.0f / 9.0f;
    p = p * y2 + 1.0f / 7.0f;
    p = p * y2 + 1.0f / 5.0f;
    p = p * y2 + 1.0f / 3.0f;
    p = p * y2 + 1.0f;
    const float s = 2.0f * y * p;
    const float l = precise::log(1.0f + x);
    const bool in_series = (x >= -0.5f) & (x <= 1.0f);
    const bool tiny = fabs(x) < 2.5e-38f;
    const float r = select(l, s, in_series);
    return select(r, x, tiny);
}

// Qwen4 gated delta net gates of one token: the beta|alpha Q8_0 matvec (kernel_mul_mv_q8_0_f32_impl), then
// beta = sigmoid(beta) and gate = softplus(alpha + dt_bias) * a, as the binary and unary kernels compute them
kernel void kernel_qwen4exp_gdn_gates_q8_0(
        constant ggml_metal_kargs_qwen4exp_gdn_gates & args,
        device const char * w,
        device const char * y,
        device const char * dt_bias,
        device const char * ssm_a,
        device       char * beta,
        device       char * gate,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = N_R0_Q8_0;

    y    += tgpig.y*args.nb_y1;
    beta += tgpig.y*args.nb_b1;
    gate += tgpig.y*args.nb_g1;

    const int r0 = tgpig.x*NR0;

    device const char * rows[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        rows[row] = w + (r0 + row)*args.nb01;
    }

    float sumf[NR0] = { 0.f };
    float tot[NR0];
    qwen4exp_q8_0_rows<NR0>(rows, (device const float *) y, args.ne00, sgitg, tiisg, sumf);
    qwen4exp_mv_reduce<NR0>(sumf, tot, (threadgroup float *) shmem, tiisg, sgitg);

    if (sgitg != 0 || tiisg != 0) {
        return;
    }

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = r0 + row;
        if (r < args.n_heads) {
            const float x = tot[row];
            ((device float *) beta)[r] = 1 / (1 + exp(-x));
        } else {
            const int h = r - args.n_heads;
            const float x = tot[row] + ((device const float *) dt_bias)[h];
            const float sp = select(qwen4exp_log1p(precise::exp(x)), x, x > 20.0f);
            ((device float *) gate)[h] = sp * ((device const float *) ssm_a)[h];
        }
    }
}

// Qwen4 gated delta net output gate of one token: rms_norm(core) * w (kernel_rms_norm_fuse_impl<float4, 2> with one
// simdgroup per head row), times sigmoid(z) (the unary and binary kernels on float4)
kernel void kernel_qwen4exp_gdn_out_gate(
        constant ggml_metal_kargs_qwen4exp_gdn_out_gate & args,
        device const char * x,
        device const char * w,
        device const char * z,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;

    x   += tgpig.y*args.nb_x2;
    z   += tgpig.y*args.nb_z2;
    dst += tgpig.y*args.nb_d2;

    device const float4 * x4 = (device const float4 *) (x + i01*args.nb_x1);
    device const float4 * w4 = (device const float4 *) w;
    device const float4 * z4 = (device const float4 *) (z + i01*args.nb_z1);
    device       float4 * d4 = (device       float4 *) (dst + i01*args.nb_d1);

    const int ne00_t = args.ne00/4;

    float sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < ne00_t; i00 += ntg.x) {
        sumf += dot(x4[i00], x4[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);

    for (int i00 = tpitg.x; i00 < ne00_t; i00 += ntg.x) {
        const float4 y  = (x4[i00]*scale)*w4[i00];
        const float4 zv = z4[i00];
        const float4 s  = 1 / (1 + exp(-zv));
        d4[i00] = y*s;
    }
}

// Qwen4 gated delta net of 1..4 tokens of one sequence with S_v = 128 and G = 1, the state written straight into the
// cache (kernel_gated_delta_net_impl<4> with K = 1, GGML_METAL_FUSION_GDN_CACHE), and its output gate
// (kernel_qwen4exp_gdn_out_gate): one threadgroup per head, simdgroup r of the generic kernel's 32 threadgroups runs
// its rows here, and simdgroup t gates token t from the outputs kept in threadgroup memory instead of the device
// S_v as the function constant of kernel_gated_delta_net_impl, so that its attention scale folds the same way
constant short FC_qwen4exp_gdn_gated_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];

template<bool REP>
kernel void kernel_qwen4exp_gdn_gated_impl(
        constant ggml_metal_kargs_gated_delta_net        & args,
        constant ggml_metal_kargs_qwen4exp_gdn_out_gate  & args_og,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * state_out,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        device const char * w,
        device const char * z,
        device       char * dst,
        constant ggml_metal_kargs_qwen4exp_gdn_store & args_st,
        device const char * st_k,
        device const char * st_v,
        device const char * st_g,
        device const char * st_b,
        device       char * pend_k,
        device       char * pend_v,
        device       char * pend_g,
        device       char * pend_b,
        device atomic_uint * cnt,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    constexpr short S_v = 128;
    constexpr short NSG = 4;
    constexpr short NR  = 4; // rows per simdgroup

    const uint tx  = tiisg;
    const uint i21 = tgpig.x; // head

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)FC_qwen4exp_gdn_gated_ne20);

    float ls[NR][NSG];

    FOR_UNROLL (short r = 0; r < NR; r++) {
        const uint i20 = sgitg*NR + r;
        device const float * s_ptr = (device const float *) (s) + i21*S_v*S_v + i20*S_v;
        FOR_UNROLL (short j = 0; j < NSG; j++) {
            ls[r][j] = s_ptr[tx*NSG + j];
        }
    }

    device const float * q_ptr = (device const float *) (q + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + i21;
    device const float * g_ptr = (device const float *) (g) + i21;

    if (REP) {
        const int n_r = ((device const int32_t *) n_rep)[0];

        device const char * pk_ptr  = pk  + i11*args.nb61;
        device const char * pv_ptr  = pv  + i21*args.nb71;
        device const char * pgb_ptr = pgb + i21*args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);
            const float g_exp  = exp(g_t[0]);

            FOR_UNROLL (short r = 0; r < NR; r++) {
                const float v_t = ((device const float *) (pv_ptr + t*args.nb72))[sgitg*NR + r];

                float s_k = 0.0f;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[r][j] *= g_exp;

                    s_k += ls[r][j]*k_t[is];
                }

                s_k = simd_sum(s_k);

                const float d = (v_t - s_k)*beta_t;

                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[r][j] += k_t[is]*d;
                }
            }
        }

        if (args.keep) {
            FOR_UNROLL (short r = 0; r < NR; r++) {
                device float * dst_state = (device float *) state_out + i21*S_v*S_v + (sgitg*NR + r)*S_v;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    dst_state[tx*NSG + j] = ls[r][j];
                }
            }
        }

        // the inputs of the new tokens become the pending rows, over the rows just replayed: the v, gate and beta rows
        // of this head once every thread here has read them, the k rows of the shared key head by the last of the
        // threadgroups that read them
        threadgroup_barrier(mem_flags::mem_device);

        const int tid = sgitg*32 + tiisg;
        for (int t = 0; t < args_st.n_st; t++) {
            for (int e = tid; e < args_st.ne0[1]; e += 1024) {
                ((device float *) (pend_v + i21*args_st.d_nb1[1] + t*args_st.d_nb2[1]))[e] =
                    ((device const float *) (st_v + i21*args_st.s_nb1[1] + t*args_st.s_nb2[1]))[e];
            }
            if (tid < args_st.ne0[2]) {
                ((device float *) (pend_g + i21*args_st.d_nb1[2] + t*args_st.d_nb2[2]))[tid] =
                    ((device const float *) (st_g + i21*args_st.s_nb1[2] + t*args_st.s_nb2[2]))[tid];
            }
            if (tid < args_st.ne0[3]) {
                ((device float *) (pend_b + i21*args_st.d_nb1[3] + t*args_st.d_nb2[3]))[tid] =
                    ((device const float *) (st_b + i21*args_st.s_nb1[3] + t*args_st.s_nb2[3]))[tid];
            }
        }

        threadgroup uint * is_last = (threadgroup uint *) (shmem_f32 + 4*S_v);
        if (tid == 0) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            const bool last = atomic_fetch_add_explicit(cnt + i11, 1u, memory_order_relaxed) == (uint) args_st.n_share - 1;
            if (last) {
                atomic_store_explicit(cnt + i11, 0u, memory_order_relaxed);
            }
            is_last[0] = last;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_last[0]) {
            for (int t = 0; t < args_st.n_st; t++) {
                for (int e = tid; e < args_st.ne0[0]; e += 1024) {
                    ((device float *) (pend_k + i11*args_st.d_nb1[0] + t*args_st.d_nb2[0]))[e] =
                        ((device const float *) (st_k + i11*args_st.s_nb1[0] + t*args_st.s_nb2[0]))[e];
                }
            }
        }
    }

    for (short t = 0; t < args.ne22; t++) {
        const float g_exp = exp(g_ptr[0]);

        FOR_UNROLL (short r = 0; r < NR; r++) {
            const uint i20 = sgitg*NR + r;

            float s_k = 0.0f;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[r][j] *= g_exp;

                s_k += ls[r][j]*k_ptr[is];
            }

            s_k = simd_sum(s_k);

            const float d = (v_ptr[i20] - s_k)*b_ptr[0];

            float y = 0.0f;

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[r][j] += k_ptr[is]*d;

                y += ls[r][j]*q_ptr[is];
            }

            y = simd_sum(y);

            if (tx == 0) {
                shmem_f32[t*S_v + i20] = y*scale;
            }
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21;
    }

    if (!(REP && args.keep)) {
        FOR_UNROLL (short r = 0; r < NR; r++) {
            device float * dst_state = (device float *) state_out + i21*S_v*S_v + (sgitg*NR + r)*S_v;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                dst_state[tx*NSG + j] = ls[r][j];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg >= args.ne22) {
        return;
    }

    // the output gate of token sgitg in the code of kernel_qwen4exp_gdn_out_gate (fast math rounds other forms
    // differently), with the x row in threadgroup memory and ntg.x = 32
    threadgroup const float4 * x4 = (threadgroup const float4 *) (shmem_f32 + sgitg*S_v);
    device const float4 * w4 = (device const float4 *) w;
    device const float4 * z4 = (device const float4 *) (z + i21*args_og.nb_z1 + sgitg*args_og.nb_z2);
    device       float4 * d4 = (device       float4 *) (dst + i21*args_og.nb_d1 + sgitg*args_og.nb_d2);

    const int ne00_t = args_og.ne00/4;

    float sumf = 0.0f;
    for (int i00 = tiisg; i00 < ne00_t; i00 += 32) {
        sumf += dot(x4[i00], x4[i00]);
    }
    sumf = simd_sum(sumf);

    const float mean  = sumf/args_og.ne00;
    const float scale_n = 1.0f/sqrt(mean + args_og.eps);

    for (int i00 = tiisg; i00 < ne00_t; i00 += 32) {
        const float4 y  = (x4[i00]*scale_n)*w4[i00];
        const float4 zv = z4[i00];
        const float4 sg = 1 / (1 + exp(-zv));
        d4[i00] = y*sg;
    }
}

typedef decltype(kernel_qwen4exp_gdn_gated_impl<false>) kernel_qwen4exp_gdn_gated_t;

template [[host_name("kernel_qwen4exp_gdn_gated")]]     kernel kernel_qwen4exp_gdn_gated_t kernel_qwen4exp_gdn_gated_impl<false>;
template [[host_name("kernel_qwen4exp_gdn_gated_rep")]] kernel kernel_qwen4exp_gdn_gated_t kernel_qwen4exp_gdn_gated_impl<true>;

template<short NT>
kernel void kernel_qwen4exp_gdn_conv_gated_impl(
        constant ggml_metal_kargs_gated_delta_net        & args,
        constant ggml_metal_kargs_qwen4exp_gdn_out_gate  & args_og,
        device const char * hist,
        device const int32_t * win,
        device const char * xnew,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * state_out,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        device const char * w,
        device const char * z,
        device       char * dst,
        constant ggml_metal_kargs_qwen4exp_gdn_store & args_st,
        device const char * conv_w,
        device       char * hist_out,
        device const char * st_g,
        device const char * st_b,
        device       char * pend_k,
        device       char * pend_v,
        device       char * pend_g,
        device       char * pend_b,
        device atomic_uint * cnt,
        constant ggml_metal_kargs_qwen4exp_gdn_conv_in & cargs,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    constexpr short S_v = 128;
    constexpr short NSG = 4;
    constexpr short NR  = 4; // rows per simdgroup

    const uint tx  = tiisg;
    const uint i21 = tgpig.x; // head

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)FC_qwen4exp_gdn_gated_ne20);

    // the short conv of the q, k and v heads this head reads, as kernel_qwen4exp_gdn_conv_hist computes them (one
    // simdgroup per 128 channels, 4 per lane), into threadgroup memory instead of the device
    threadgroup float * qs = shmem_f32 + 4*S_v + 8;
    threadgroup float * ks = qs + NT*S_v;
    threadgroup float * vs = ks + NT*S_v;
    threadgroup uint  * conv_last = (threadgroup uint *) (vs + NT*S_v);

    float keep[4][3 + NT];
    if (sgitg < 3) {
        const int h  = sgitg == 0 ? (int) i01 : sgitg == 1 ? cargs.n_qk + (int) i11 : 2*cargs.n_qk + (int) i21;
        const int c0 = h*128 + 4*tiisg;

        const int w0 = win[0], w1 = win[1], w2 = win[2];

        float4 vc[NT];
        FOR_UNROLL (short j = 0; j < 4; ++j) {
            const int c = c0 + j;
            thread float * tap = keep[j];
            tap[0] = *(device const float *) (hist + w0*cargs.nb_h1 + c*sizeof(float));
            tap[1] = *(device const float *) (hist + w1*cargs.nb_h1 + c*sizeof(float));
            tap[2] = *(device const float *) (hist + w2*cargs.nb_h1 + c*sizeof(float));
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                tap[3 + t] = *(device const float *) (xnew + t*cargs.nb_x1 + c*sizeof(float));
            }

            // the v channels are this head's only: their history is stored here, after its taps are read
            if (sgitg == 2) {
                for (int kk = 0; kk < cargs.n_dst; ++kk) {
                    *(device float *) (hist_out + kk*cargs.nb_hd1 + c*sizeof(float)) = tap[3 + NT - cargs.n_dst + kk];
                }
            }

            const float4 w = *(device const float4 *) (conv_w + c*cargs.nb_w1);
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                float sumf = 0.0f;
                sumf += dot(float4(tap[t], tap[t + 1], tap[t + 2], tap[t + 3]), w);
                vc[t][j] = sumf/(1.0f + exp(-sumf));
            }
        }

        if (sgitg == 2) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                ((threadgroup float4 *) (vs + t*S_v))[tiisg] = vc[t];
            }
        } else {
            const bool is_q = sgitg == 0;
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                float sumf = 0.0f;
                sumf += dot(vc[t], vc[t]);
                sumf = simd_sum(sumf);

                // the threadgroup reduction of the one-simdgroup kernel: lane 0's sum and zeros
                sumf = simd_sum(tiisg == 0 ? sumf : 0.0f);

                const float mean  = sumf/128;
                const float scale_n = 1.0f/sqrt(mean + cargs.eps);

                ((threadgroup float4 *) ((is_q ? qs : ks) + t*S_v))[tiisg] = (vc[t]*scale_n)*(is_q ? cargs.scale_q : cargs.scale_k);
            }
        }
    }

    // the q and k channels are shared with the other value heads of the key head: their history is stored by the last
    // of those threadgroups, once all have read their taps
    threadgroup_barrier(mem_flags::mem_device);
    if (sgitg == 0 && tiisg == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const bool last = atomic_fetch_add_explicit(cnt + 128 + i11, 1u, memory_order_relaxed) == (uint) args_st.n_share - 1;
        if (last) {
            atomic_store_explicit(cnt + 128 + i11, 0u, memory_order_relaxed);
        }
        conv_last[0] = last;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (conv_last[0] && sgitg < 2) {
        const int h  = sgitg == 0 ? (int) i01 : cargs.n_qk + (int) i11;
        const int c0 = h*128 + 4*tiisg;
        FOR_UNROLL (short j = 0; j < 4; ++j) {
            for (int kk = 0; kk < cargs.n_dst; ++kk) {
                *(device float *) (hist_out + kk*cargs.nb_hd1 + (c0 + j)*sizeof(float)) = keep[j][3 + NT - cargs.n_dst + kk];
            }
        }
    }

    float ls[NR][NSG];

    FOR_UNROLL (short r = 0; r < NR; r++) {
        const uint i20 = sgitg*NR + r;
        device const float * s_ptr = (device const float *) (s) + i21*S_v*S_v + i20*S_v;
        FOR_UNROLL (short j = 0; j < NSG; j++) {
            ls[r][j] = s_ptr[tx*NSG + j];
        }
    }

    threadgroup const float * q_ptr = qs;
    threadgroup const float * k_ptr = ks;
    threadgroup const float * v_ptr = vs;

    device const float * b_ptr = (device const float *) (b) + i21;
    device const float * g_ptr = (device const float *) (g) + i21;

    {
        const int n_r = ((device const int32_t *) n_rep)[0];

        device const char * pk_ptr  = pk  + i11*args.nb61;
        device const char * pv_ptr  = pv  + i21*args.nb71;
        device const char * pgb_ptr = pgb + i21*args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);
            const float g_exp  = exp(g_t[0]);

            FOR_UNROLL (short r = 0; r < NR; r++) {
                const float v_t = ((device const float *) (pv_ptr + t*args.nb72))[sgitg*NR + r];

                float s_k = 0.0f;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[r][j] *= g_exp;

                    s_k += ls[r][j]*k_t[is];
                }

                s_k = simd_sum(s_k);

                const float d = (v_t - s_k)*beta_t;

                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[r][j] += k_t[is]*d;
                }
            }
        }

        if (args.keep) {
            FOR_UNROLL (short r = 0; r < NR; r++) {
                device float * dst_state = (device float *) state_out + i21*S_v*S_v + (sgitg*NR + r)*S_v;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    dst_state[tx*NSG + j] = ls[r][j];
                }
            }
        }

        // the inputs of the new tokens become the pending rows, over the rows just replayed: the v, gate and beta rows
        // of this head once every thread here has read them, the k rows of the shared key head by the last of the
        // threadgroups that read them
        threadgroup_barrier(mem_flags::mem_device);

        const int tid = sgitg*32 + tiisg;
        for (int t = 0; t < args_st.n_st; t++) {
            for (int e = tid; e < args_st.ne0[1]; e += 1024) {
                ((device float *) (pend_v + i21*args_st.d_nb1[1] + t*args_st.d_nb2[1]))[e] =
                    vs[t*S_v + e];
            }
            if (tid < args_st.ne0[2]) {
                ((device float *) (pend_g + i21*args_st.d_nb1[2] + t*args_st.d_nb2[2]))[tid] =
                    ((device const float *) (st_g + i21*args_st.s_nb1[2] + t*args_st.s_nb2[2]))[tid];
            }
            if (tid < args_st.ne0[3]) {
                ((device float *) (pend_b + i21*args_st.d_nb1[3] + t*args_st.d_nb2[3]))[tid] =
                    ((device const float *) (st_b + i21*args_st.s_nb1[3] + t*args_st.s_nb2[3]))[tid];
            }
        }

        threadgroup uint * is_last = (threadgroup uint *) (shmem_f32 + 4*S_v);
        if (tid == 0) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            const bool last = atomic_fetch_add_explicit(cnt + i11, 1u, memory_order_relaxed) == (uint) args_st.n_share - 1;
            if (last) {
                atomic_store_explicit(cnt + i11, 0u, memory_order_relaxed);
            }
            is_last[0] = last;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_last[0]) {
            for (int t = 0; t < args_st.n_st; t++) {
                for (int e = tid; e < args_st.ne0[0]; e += 1024) {
                    ((device float *) (pend_k + i11*args_st.d_nb1[0] + t*args_st.d_nb2[0]))[e] =
                        ks[t*S_v + e];
                }
            }
        }
    }

    for (short t = 0; t < args.ne22; t++) {
        const float g_exp = exp(g_ptr[0]);

        FOR_UNROLL (short r = 0; r < NR; r++) {
            const uint i20 = sgitg*NR + r;

            float s_k = 0.0f;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[r][j] *= g_exp;

                s_k += ls[r][j]*k_ptr[is];
            }

            s_k = simd_sum(s_k);

            const float d = (v_ptr[i20] - s_k)*b_ptr[0];

            float y = 0.0f;

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[r][j] += k_ptr[is]*d;

                y += ls[r][j]*q_ptr[is];
            }

            y = simd_sum(y);

            if (tx == 0) {
                shmem_f32[t*S_v + i20] = y*scale;
            }
        }

        q_ptr += S_v;
        k_ptr += S_v;
        v_ptr += S_v;

        b_ptr += args.ne21;
        g_ptr += args.ne21;
    }

    if (!args.keep) {
        FOR_UNROLL (short r = 0; r < NR; r++) {
            device float * dst_state = (device float *) state_out + i21*S_v*S_v + (sgitg*NR + r)*S_v;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                dst_state[tx*NSG + j] = ls[r][j];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg >= args.ne22) {
        return;
    }

    // the output gate of token sgitg in the code of kernel_qwen4exp_gdn_out_gate (fast math rounds other forms
    // differently), with the x row in threadgroup memory and ntg.x = 32
    threadgroup const float4 * x4 = (threadgroup const float4 *) (shmem_f32 + sgitg*S_v);
    device const float4 * w4 = (device const float4 *) w;
    device const float4 * z4 = (device const float4 *) (z + i21*args_og.nb_z1 + sgitg*args_og.nb_z2);
    device       float4 * d4 = (device       float4 *) (dst + i21*args_og.nb_d1 + sgitg*args_og.nb_d2);

    const int ne00_t = args_og.ne00/4;

    float sumf = 0.0f;
    for (int i00 = tiisg; i00 < ne00_t; i00 += 32) {
        sumf += dot(x4[i00], x4[i00]);
    }
    sumf = simd_sum(sumf);

    const float mean  = sumf/args_og.ne00;
    const float scale_n = 1.0f/sqrt(mean + args_og.eps);

    for (int i00 = tiisg; i00 < ne00_t; i00 += 32) {
        const float4 y  = (x4[i00]*scale_n)*w4[i00];
        const float4 zv = z4[i00];
        const float4 sg = 1 / (1 + exp(-zv));
        d4[i00] = y*sg;
    }
}

typedef decltype(kernel_qwen4exp_gdn_conv_gated_impl<3>) kernel_qwen4exp_gdn_conv_gated_t;

template [[host_name("kernel_qwen4exp_gdn_conv_gated_nt2")]] kernel kernel_qwen4exp_gdn_conv_gated_t kernel_qwen4exp_gdn_conv_gated_impl<2>;
template [[host_name("kernel_qwen4exp_gdn_conv_gated_nt3")]] kernel kernel_qwen4exp_gdn_conv_gated_t kernel_qwen4exp_gdn_conv_gated_impl<3>;
template [[host_name("kernel_qwen4exp_gdn_conv_gated_nt4")]] kernel kernel_qwen4exp_gdn_conv_gated_t kernel_qwen4exp_gdn_conv_gated_impl<4>;

// Qwen4 gated delta net input of one token: the short conv over [state ; x] (kernel_ssm_conv_f32_f32_4 + silu), the
// conv state shift into the cache, and the RMS norm + scale of the q and k heads (kernel_rms_norm_fuse_impl<float4>
// with 32 threads per 128-wide head, FC_norm_use_scale). One simdgroup per 128 channels, 4 channels per thread.
kernel void kernel_qwen4exp_gdn_conv(
        constant ggml_metal_kargs_qwen4exp_gdn_conv & args,
        device const char * state,
        device const char * xnew,
        device const char * conv_w,
        device       char * state_out,
        device       char * conv_out,
        device       char * q_out,
        device       char * k_out,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int h  = tgpig.x;
    const int c0 = h*128 + 4*tiisg;

    float4 v;
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        const int c = c0 + j;
        device const float * s = (device const float *) (state + c*args.nb_s1);
        const float s0 = s[0], s1 = s[1], s2 = s[2];
        const float xv = *(device const float *) (xnew + c*args.nb_x0);

        device float * so = (device float *) (state_out + c*args.nb_so1);
        so[0] = s1;
        so[1] = s2;
        so[2] = xv;

        float sumf = 0.0f;
        sumf += dot(float4(s0, s1, s2, xv), *(device const float4 *) (conv_w + c*args.nb_w1));
        v[j] = sumf/(1.0f + exp(-sumf));
    }
    *(device float4 *) (conv_out + c0*sizeof(float)) = v;

    if (h >= 2*args.n_qk_heads) {
        return;
    }

    // the rms_norm kernel runs one simdgroup here too: its 32-wide cross-simdgroup sum adds zeros
    shmem_f32[tiisg] = 0.0f;

    float sumf = 0.0f;
    sumf += dot(v, v);
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem_f32[0] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/128;
    const float scale = 1.0f/sqrt(mean + args.eps);

    const bool is_q = h < args.n_qk_heads;
    device char * dst = is_q ? q_out + h*args.nb_q1 : k_out + (h - args.n_qk_heads)*args.nb_k1;
    ((device float4 *) dst)[tiisg] = (v*scale)*(is_q ? args.scale_q : args.scale_k);
}

// the HC mix kernels for NT = 2..4 tokens of a speculative verify: the weights of a row are loaded once for all
// tokens; each token accumulates as kernel_qwen4exp_hc_down_q8_0 / kernel_qwen4exp_hc_up_pre_q8_0 do for one token
template <short NT>
kernel void kernel_qwen4exp_hc_up_pre_nt_q8_0(
        constant ggml_metal_kargs_qwen4exp_hc_mix & args,
        device const char * lo,
        device const char * w_up,
        device const char * xn,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort   nsg[[simdgroups_per_threadgroup]]) {
    constexpr short NQ  = 8;
    constexpr short NHC = 4;

    const int e = tgpig.x*nsg + sgitg;
    if (e >= args.n_embd) {
        return;
    }

    const short ix = tiisg/(N_SIMDWIDTH/NQ);
    const short il = tiisg%(N_SIMDWIDTH/NQ);

    float yl[NT][NQ];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const float4 * ls = (device const float4 *) ((device const float *) (lo + t*args.nb_lo1) + ix*QK8_0 + il*NQ);
        for (short i = 0; i < NQ/4; ++i) {
            const float4 v = ls[i];
            const float4 r = v / (1 + exp(-v));
            for (short k = 0; k < 4; ++k) {
                yl[t][4*i + k] = r[k];
            }
        }
    }

    float gate[NT][NHC];
    FOR_UNROLL (short s = 0; s < NHC; ++s) {
        device const block_q8_0 * ax = (device const block_q8_0 *) (w_up + (uint64_t) (s*args.n_embd + e)*args.nb_up1);
        device const int8_t * qs = ax[ix].qs + il*NQ;
        const float d = ax[ix].d;
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            float sumf = 0.f;
            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[t][i];
            }
            sumf += sumq*d;
            gate[t][s] = simd_sum(sumf);
        }
    }

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const char * xb = xn + t*args.nb_xn2 + e*sizeof(float);
        float result = 0.0f;
        FOR_UNROLL (short ih = 0; ih < NHC; ++ih) {
            const float g  = 1.0f/(1.0f + exp(-gate[t][ih]));
            const float xv = *(device const float *) (xb + ih*args.nb_xn1);
            result = fma(xv, g, result);
        }
        if (tiisg == 0) {
            ((device float *) (dst + t*args.nb_pre1))[e] = args.scale_pre*result;
        }
    }
}

typedef decltype(kernel_qwen4exp_hc_up_pre_nt_q8_0<2>) kernel_qwen4exp_hc_up_pre_nt_q8_0_t;

template [[host_name("kernel_qwen4exp_hc_up_pre_nt2_q8_0")]] kernel kernel_qwen4exp_hc_up_pre_nt_q8_0_t kernel_qwen4exp_hc_up_pre_nt_q8_0<2>;
template [[host_name("kernel_qwen4exp_hc_up_pre_nt3_q8_0")]] kernel kernel_qwen4exp_hc_up_pre_nt_q8_0_t kernel_qwen4exp_hc_up_pre_nt_q8_0<3>;
template [[host_name("kernel_qwen4exp_hc_up_pre_nt4_q8_0")]] kernel kernel_qwen4exp_hc_up_pre_nt_q8_0_t kernel_qwen4exp_hc_up_pre_nt_q8_0<4>;

// kernel_qwen4exp_gdn_conv for NT = 2..4 tokens: the conv window of token t is taps t..t+3 of [state ; x_0 .. x_NT-1],
// the new state is the last 3 taps, and each token's q and k heads are normed as for one token
template <short NT>
kernel void kernel_qwen4exp_gdn_conv_nt(
        constant ggml_metal_kargs_qwen4exp_gdn_conv & args,
        device const char * state,
        device const char * xnew,
        device const char * conv_w,
        device       char * state_out,
        device       char * conv_out,
        device       char * q_out,
        device       char * k_out,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int h  = tgpig.x;
    const int c0 = h*128 + 4*tiisg;

    float4 v[NT];
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        const int c = c0 + j;
        device const float * s = (device const float *) (state + c*args.nb_s1);
        float tap[3 + NT];
        tap[0] = s[0]; tap[1] = s[1]; tap[2] = s[2];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            tap[3 + t] = *(device const float *) (xnew + c*args.nb_x0 + t*args.nb_xt);
        }

        device float * so = (device float *) (state_out + c*args.nb_so1);
        so[0] = tap[NT + 0];
        so[1] = tap[NT + 1];
        so[2] = tap[NT + 2];

        const float4 w = *(device const float4 *) (conv_w + c*args.nb_w1);
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            float sumf = 0.0f;
            sumf += dot(float4(tap[t], tap[t + 1], tap[t + 2], tap[t + 3]), w);
            v[t][j] = sumf/(1.0f + exp(-sumf));
        }
    }
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        *(device float4 *) (conv_out + t*args.nb_co1 + c0*sizeof(float)) = v[t];
    }

    if (h >= 2*args.n_qk_heads) {
        return;
    }

    const bool is_q = h < args.n_qk_heads;

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        shmem_f32[tiisg] = 0.0f;

        float sumf = 0.0f;
        sumf += dot(v[t], v[t]);
        sumf = simd_sum(sumf);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            shmem_f32[0] = sumf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        sumf = shmem_f32[tiisg];
        sumf = simd_sum(sumf);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float mean  = sumf/128;
        const float scale = 1.0f/sqrt(mean + args.eps);

        device char * dst = is_q ? q_out + h*args.nb_q1 + t*args.nb_q2 : k_out + (h - args.n_qk_heads)*args.nb_k1 + t*args.nb_k2;
        ((device float4 *) dst)[tiisg] = (v[t]*scale)*(is_q ? args.scale_q : args.scale_k);
    }
}

// kernel_qwen4exp_gdn_conv_nt with the taps of a replay history (rs_replay): the window is columns win[0..2] of the
// history (channels first), the new history is the last n_dst taps, stored channels first
template <short NT>
kernel void kernel_qwen4exp_gdn_conv_hist(
        constant ggml_metal_kargs_qwen4exp_gdn_conv_hist & args,
        device const char    * hist,
        device const int32_t * win,
        device const char    * xnew,
        device const char    * conv_w,
        device       char    * hist_out,
        device       char    * conv_out,
        device       char    * q_out,
        device       char    * k_out,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int h  = tgpig.x;
    const int c0 = h*128 + 4*tiisg;

    const int w0 = win[0], w1 = win[1], w2 = win[2];

    float4 v[NT];
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        const int c = c0 + j;
        float tap[3 + NT];
        tap[0] = *(device const float *) (hist + w0*args.nb_h1 + c*sizeof(float));
        tap[1] = *(device const float *) (hist + w1*args.nb_h1 + c*sizeof(float));
        tap[2] = *(device const float *) (hist + w2*args.nb_h1 + c*sizeof(float));
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            tap[3 + t] = *(device const float *) (xnew + t*args.nb_x1 + c*sizeof(float));
        }

        // every tap is read before any is stored: the store may overwrite the window of this channel
        for (int k = 0; k < args.n_dst; ++k) {
            *(device float *) (hist_out + k*args.nb_hd1 + c*sizeof(float)) = tap[3 + NT - args.n_dst + k];
        }

        const float4 w = *(device const float4 *) (conv_w + c*args.nb_w1);
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            float sumf = 0.0f;
            sumf += dot(float4(tap[t], tap[t + 1], tap[t + 2], tap[t + 3]), w);
            v[t][j] = sumf/(1.0f + exp(-sumf));
        }
    }
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        *(device float4 *) (conv_out + t*args.nb_co1 + c0*sizeof(float)) = v[t];
    }

    if (h >= 2*args.n_qk_heads) {
        return;
    }

    const bool is_q = h < args.n_qk_heads;

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        shmem_f32[tiisg] = 0.0f;

        float sumf = 0.0f;
        sumf += dot(v[t], v[t]);
        sumf = simd_sum(sumf);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            shmem_f32[0] = sumf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        sumf = shmem_f32[tiisg];
        sumf = simd_sum(sumf);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float mean  = sumf/128;
        const float scale = 1.0f/sqrt(mean + args.eps);

        device char * dst = is_q ? q_out + h*args.nb_q1 + t*args.nb_q2 : k_out + (h - args.n_qk_heads)*args.nb_k1 + t*args.nb_k2;
        ((device float4 *) dst)[tiisg] = (v[t]*scale)*(is_q ? args.scale_q : args.scale_k);
    }
}

typedef decltype(kernel_qwen4exp_gdn_conv_hist<1>) kernel_qwen4exp_gdn_conv_hist_t;

template [[host_name("kernel_qwen4exp_gdn_conv_hist_nt1")]] kernel kernel_qwen4exp_gdn_conv_hist_t kernel_qwen4exp_gdn_conv_hist<1>;
template [[host_name("kernel_qwen4exp_gdn_conv_hist_nt2")]] kernel kernel_qwen4exp_gdn_conv_hist_t kernel_qwen4exp_gdn_conv_hist<2>;
template [[host_name("kernel_qwen4exp_gdn_conv_hist_nt3")]] kernel kernel_qwen4exp_gdn_conv_hist_t kernel_qwen4exp_gdn_conv_hist<3>;
template [[host_name("kernel_qwen4exp_gdn_conv_hist_nt4")]] kernel kernel_qwen4exp_gdn_conv_hist_t kernel_qwen4exp_gdn_conv_hist<4>;

typedef decltype(kernel_qwen4exp_gdn_conv_nt<2>) kernel_qwen4exp_gdn_conv_nt_t;

template [[host_name("kernel_qwen4exp_gdn_conv_nt2")]] kernel kernel_qwen4exp_gdn_conv_nt_t kernel_qwen4exp_gdn_conv_nt<2>;
template [[host_name("kernel_qwen4exp_gdn_conv_nt3")]] kernel kernel_qwen4exp_gdn_conv_nt_t kernel_qwen4exp_gdn_conv_nt<3>;
template [[host_name("kernel_qwen4exp_gdn_conv_nt4")]] kernel kernel_qwen4exp_gdn_conv_nt_t kernel_qwen4exp_gdn_conv_nt<4>;

// qwen4exp_q6_K_rows for MT src1 vectors at once (the weights loaded once), each vector accumulated as for one
template <short NR, short NE00, short MT>
static inline void qwen4exp_q6_K_rows_multi(
        device const char  * src0_row0,
        uint64_t             nb01,
        device const float * const * yy,
        short                m_cnt,
        ushort               tiisg,
        thread float      (* sumf)[NR]) {
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    constexpr int ne00 = NE00;
    const int nb = ne00/QK_K;

    device const block_q6_K * x = (device const block_q6_K *) src0_row0;

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i0 = 0; i0 < nb; i0 += 2) {
        const int i = i0 + ix;

        for (short row = 0; row < NR; ++row) {
            device const uint8_t * q1 = x[i].ql + q_offset_l + row*nb01;
            device const uint8_t * q2 = q1 + 32;
            device const uint8_t * qh = x[i].qh + q_offset_h + row*nb01;
            device const int8_t  * sc = x[i].scales + is + row*nb01;
            device const half    * dh = (device const half *) ((device const char *) &x[i].d + row*nb01);

            uint8_t ql1[4], ql2[4], qhv[4];
            FOR_UNROLL (short l = 0; l < 4; ++l) { ql1[l] = q1[l]; ql2[l] = q2[l]; qhv[l] = qh[l]; }
            const float d  = dh[0];
            const int8_t s0 = sc[0], s2 = sc[2], s4 = sc[4], s6 = sc[6];

            FOR_UNROLL (short m = 0; m < MT; ++m) {
                if (m >= m_cnt) break;

                device const float * y = yy[m] + i * QK_K + y_offset;

                float yl[16];
                for (short l = 0; l < 4; ++l) {
                    yl[4*l + 0] = y[l +  0];
                    yl[4*l + 1] = y[l + 32];
                    yl[4*l + 2] = y[l + 64];
                    yl[4*l + 3] = y[l + 96];
                }

                float4 sums = {0.f, 0.f, 0.f, 0.f};

                FOR_UNROLL (short l = 0; l < 4; ++l) {
                    sums[0] += yl[4*l + 0] * ((int8_t)((ql1[l] & 0xF) | ((qhv[l] & kmask1) << 4)) - 32);
                    sums[1] += yl[4*l + 1] * ((int8_t)((ql2[l] & 0xF) | ((qhv[l] & kmask2) << 2)) - 32);
                    sums[2] += yl[4*l + 2] * ((int8_t)((ql1[l]  >> 4) | ((qhv[l] & kmask3) << 0)) - 32);
                    sums[3] += yl[4*l + 3] * ((int8_t)((ql2[l]  >> 4) | ((qhv[l] & kmask4) >> 2)) - 32);
                }

                sumf[m][row] += d * (sums[0] * s0 + sums[1] * s2 + sums[2] * s4 + sums[3] * s6);
            }
        }
    }
}

// the first (token, slot) that selected expert id in token-major order, and the (token, slot) pairs from token t0 on
// that selected it, at most one slot per token
static inline bool qwen4exp_expert_users(
        device const char * ids, uint64_t nb_ids1, int n_used, int nt, int t0, int e0,
        thread short * ut, thread short * ue, thread short & n_u) {
    const int32_t id = ((device const int32_t *) (ids + t0*nb_ids1))[e0];
    for (int t = 0; t <= t0; ++t) {
        device const int32_t * it = (device const int32_t *) (ids + t*nb_ids1);
        for (int e = 0; e < (t == t0 ? e0 : n_used); ++e) {
            if (it[e] == id) {
                return false;
            }
        }
    }
    n_u = 0;
    for (int t = t0; t < nt; ++t) {
        device const int32_t * it = (device const int32_t *) (ids + t*nb_ids1);
        for (int e = 0; e < n_used; ++e) {
            if (it[e] == id) {
                ut[n_u] = t; ue[n_u] = e; n_u++;
                break;
            }
        }
    }
    return true;
}

// kernel_qwen4exp_moe_up for 2..4 tokens: an expert selected by several tokens is read once (by its first user)
kernel void kernel_qwen4exp_moe_up_dd(
        constant ggml_metal_kargs_qwen4exp_moe & args,
        device const char * x,
        device const char * ids,
        device const char * gate_exps,
        device const char * up_exps,
        device const char * gate_sh,
        device const char * up_sh,
        device       char * swiglu_exps,
        device       char * swiglu_sh,
        device const char * w_sgate,
        device const char * inject,
        device       char * sig_out,
        device       char * post_out,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR = 1;
    constexpr short MT = 4;

    const int nt = args.nt;
    const int t0 = tgpig.y;
    const int n_tg_routed = args.n_used*args.n_ff/(NR*4);

    if ((int) tgpig.x >= n_tg_routed) {
        // the shared expert and the gates of token t0: as the one-token kernel
        const int it = t0;
        device const char * xt = x + it*args.nb_x1;
        device const float * y = (device const float *) xt;
        const int n_tg_shared = args.n_ff/N_R0_Q8_0;

        if ((int) tgpig.x == n_tg_routed + n_tg_shared) {
            constexpr short NF = 16;
            const short ix = tiisg/(N_SIMDWIDTH/NF);
            const short il = tiisg%(N_SIMDWIDTH/NF);
            const int ib0 = sgitg*NF + ix;

            device const float4 * y4 = (device const float4 *) xt;
            device const float4 * w4 = (device const float4 *) w_sgate;

            float sumf[1] = { 0.f };
            for (int ib = ib0; ib < args.n_embd/32; ib += 4*NF) {
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NF/4; ++i) {
                    sumq += dot(w4[(ib*32 + il*NF)/4 + i], y4[(ib*32 + il*NF)/4 + i]);
                }
                sumf[0] += sumq;
            }
            float tot[1];
            qwen4exp_mv_reduce<1>(sumf, tot, (threadgroup float *) shmem, tiisg, sgitg);

            if (sgitg == 0 && tiisg == 0) {
                const float g = tot[0];
                *(device float *) (sig_out + it*args.nb_sig1) = 1 / (1 + exp(-g));

                const float4 iv = *(device const float4 *) (inject + it*args.nb_inj1);
                const float4 sg = 1 / (1 + exp(-iv));
                *(device float4 *) (post_out + it*args.nb_post1) = args.post_scale*sg + args.post_bias;
            }
            return;
        }

        const int r0 = (tgpig.x - n_tg_routed)*N_R0_Q8_0;

        threadgroup float * shmem_f32 = (threadgroup float *) shmem;

        device const char * rows_g[N_R0_Q8_0];
        device const char * rows_u[N_R0_Q8_0];
        FOR_UNROLL (short row = 0; row < N_R0_Q8_0; ++row) {
            rows_g[row] = gate_sh + (r0 + row)*args.nb_gate_sh1;
            rows_u[row] = up_sh   + (r0 + row)*args.nb_up_sh1;
        }

        float sg[N_R0_Q8_0] = { 0.f };
        float su[N_R0_Q8_0] = { 0.f };
        float tg[N_R0_Q8_0];
        float tu[N_R0_Q8_0];

        qwen4exp_q8_0_rows<N_R0_Q8_0>(rows_g, y, args.n_embd, sgitg, tiisg, sg);
        qwen4exp_mv_reduce<N_R0_Q8_0>(sg, tg, shmem_f32, tiisg, sgitg);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        qwen4exp_q8_0_rows<N_R0_Q8_0>(rows_u, y, args.n_embd, sgitg, tiisg, su);
        qwen4exp_mv_reduce<N_R0_Q8_0>(su, tu, shmem_f32, tiisg, sgitg);

        if (tiisg == 0 && sgitg == 0) {
            FOR_UNROLL (short row = 0; row < N_R0_Q8_0; ++row) {
                const float x0 = tg[row];
                const float x1 = tu[row];
                const float silu = x0 / (1.0f + exp(-x0));
                ((device float *) (swiglu_sh + it*args.nb_gs1))[r0 + row] = silu*x1;
            }
        }
        return;
    }

    const int sg = tgpig.x*4 + sgitg;
    const int e0 = sg/(args.n_ff/NR);
    const int r0 = (sg%(args.n_ff/NR))*NR;

    short ut[MT], ue[MT], n_u;
    if (!qwen4exp_expert_users(ids, args.nb_ids1, args.n_used, nt, t0, e0, ut, ue, n_u)) {
        return;
    }

    const int32_t id = ((device const int32_t *) (ids + t0*args.nb_ids1))[e0];

    device const float * yv[MT];
    for (short m = 0; m < MT; ++m) {
        yv[m] = (device const float *) (x + (m < n_u ? ut[m] : t0)*args.nb_x1);
    }

    float g[MT][NR] = { { 0.f } };
    float u[MT][NR] = { { 0.f } };
    qwen4exp_q6_K_rows_multi<NR, 2048, MT>(gate_exps + id*args.nb_gate_e2 + r0*args.nb_gate_e1, args.nb_gate_e1, yv, n_u, tiisg, g);
    qwen4exp_q6_K_rows_multi<NR, 2048, MT>(up_exps   + id*args.nb_up_e2   + r0*args.nb_up_e1,   args.nb_up_e1,   yv, n_u, tiisg, u);

    for (short m = 0; m < MT; ++m) {
        if (m >= n_u) break;
        FOR_UNROLL (short row = 0; row < NR; ++row) {
            const float x0 = simd_sum(g[m][row]);
            const float x1 = simd_sum(u[m][row]);
            if (tiisg == 0) {
                const float silu = x0 / (1.0f + exp(-x0));
                ((device float *) (swiglu_exps + ut[m]*args.nb_ge2))[ue[m]*args.n_ff + r0 + row] = silu*x1;
            }
        }
    }
}

// kernel_qwen4exp_moe_down for 2..4 tokens: one threadgroup per output row with n_used*nt simdgroups, simdgroup
// (t, e) computes the down row of its expert for every token that selected it (if it is the first user), then
// simdgroup t forms token t's weighted sum, gated shared output and DSV4_HC_POST
kernel void kernel_qwen4exp_moe_down_dd(
        constant ggml_metal_kargs_qwen4exp_moe & args,
        device const char * ids,
        device const char * weights,
        device const char * down_exps,
        device const char * swiglu_exps,
        device const char * down_sh,
        device const char * swiglu_sh,
        device const char * sh_gate,
        device const char * residual,
        device const char * post,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR  = 1;
    constexpr short NHC = 4;
    constexpr short NU  = 8;
    constexpr short MT  = 4;

    const int nt = args.nt;

    threadgroup float * sh_d = (threadgroup float *) shmem;      // [MT][NU]
    threadgroup float * sh_s = sh_d + MT*NU;                     // [MT][N_SG_Q8_0]

    const int r0 = tgpig.x*NR;

    {
        const int t0 = sgitg/NU;
        const int e0 = sgitg%NU;

        short ut[MT], ue[MT], n_u;
        if (qwen4exp_expert_users(ids, args.nb_ids1, NU, nt, t0, e0, ut, ue, n_u)) {
            const int32_t id = ((device const int32_t *) (ids + t0*args.nb_ids1))[e0];

            device const float * yv[MT];
            for (short m = 0; m < MT; ++m) {
                const short mm = m < n_u ? m : 0;
                yv[m] = (device const float *) (swiglu_exps + ut[mm]*args.nb_ge2) + ue[mm]*args.n_ff;
            }

            float d[MT][NR] = { { 0.f } };
            qwen4exp_q6_K_rows_multi<NR, 512, MT>(down_exps + id*args.nb_down_e2 + r0*args.nb_down_e1, args.nb_down_e1, yv, n_u, tiisg, d);

            for (short m = 0; m < MT; ++m) {
                if (m >= n_u) break;
                const float v = simd_sum(d[m][0]);
                if (tiisg == 0) {
                    sh_d[ut[m]*NU + ue[m]] = v;
                }
            }
        }
    }

    // the shared down row of every token: simdgroup k < N_SG_Q8_0 forms partial sum k of the unfused matvec
    if (sgitg < N_SG_Q8_0) {
        device const char * rows[NR];
        rows[0] = down_sh + r0*args.nb_down_sh1;
        for (int t = 0; t < nt; ++t) {
            float sp[NR] = { 0.f };
            qwen4exp_q8_0_rows<NR>(rows, (device const float *) (swiglu_sh + t*args.nb_gs1), args.n_ff, sgitg, tiisg, sp);
            const float v = simd_sum(sp[0]);
            if (tiisg == 0) {
                sh_s[t*N_SG_Q8_0 + sgitg] = v;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int t = sgitg;
    if (t >= nt) {
        return;
    }

    const float sig = *(device const float *) (sh_gate + t*args.nb_sig1);

    float post_lane = 0.0f;
    if (tiisg < NHC) {
        post_lane = ((device const float *) (post + t*args.nb_post1))[tiisg];
    }
    float post_reg[NHC];
    FOR_UNROLL (short s = 0; s < NHC; ++s) {
        post_reg[s] = simd_shuffle(post_lane, s);
    }

    float moe = 0.0f;
    FOR_UNROLL (short e = 0; e < NU; ++e) {
        moe += sh_d[t*NU + e] * ((device const float *) (weights + t*args.nb_w2))[e];
    }

    const float shexp = simd_sum(tiisg < N_SG_Q8_0 ? sh_s[t*N_SG_Q8_0 + tiisg] : 0.0f);
    const float gated = shexp * sig;
    const float xv    = moe + gated;

    if (tiisg == 0) {
        FOR_UNROLL (short s = 0; s < NHC; ++s) {
            const float rv = *(device const float *) (residual + t*args.nb_res2 + r0*sizeof(float) + s*args.nb_res1);
            *(device float *) (dst + t*args.nb_dst2 + r0*sizeof(float) + s*args.nb_dst1) = xv*post_reg[s] + rv;
        }
    }
}

// kernel_qwen4exp_moe_up (one row per simdgroup) with the gate and up rows of a threadgroup's 4 simdgroups staged in
// threadgroup memory by 16-byte loads of all its threads first: the same arithmetic, more bytes in flight
kernel void kernel_qwen4exp_moe_up_tg(
        constant ggml_metal_kargs_qwen4exp_moe & args,
        device const char * x,
        device const char * ids,
        device const char * gate_exps,
        device const char * up_exps,
        device const char * gate_sh,
        device const char * up_sh,
        device       char * swiglu_exps,
        device       char * swiglu_sh,
        device const char * w_sgate,
        device const char * inject,
        device       char * sig_out,
        device       char * post_out,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR = 1;

    const int n_tg_routed = args.n_used*args.n_ff/(NR*4);

    if ((int) tgpig.x >= n_tg_routed) {
        qwen4exp_moe_up_impl<1>(args, x, (device char *) ids, gate_exps, up_exps, gate_sh, up_sh, swiglu_exps, swiglu_sh,
                w_sgate, inject, sig_out, post_out, nullptr, nullptr, shmem, tgpig, tiisg, sgitg);
        return;
    }

    {
        const int it = tgpig.y;
        x           += it*args.nb_x1;
        ids         += it*args.nb_ids1;
        swiglu_exps += it*args.nb_ge2;
    }

    // the 4 rows of this threadgroup are consecutive rows of one expert
    const int sg0 = tgpig.x*4;
    const int e   = sg0/args.n_ff;
    const int rb  = sg0%args.n_ff;

    const int32_t id = ((device const int32_t *) ids)[e];

    const int row_bytes = args.n_embd/QK_K*sizeof(block_q6_K);
    const int n16 = 4*row_bytes/16;

    threadgroup char * sg_ = shmem;
    threadgroup char * su_ = shmem + 4*row_bytes;

    device const uint4 * gsrc = (device const uint4 *) (gate_exps + id*args.nb_gate_e2 + rb*args.nb_gate_e1);
    device const uint4 * usrc = (device const uint4 *) (up_exps   + id*args.nb_up_e2   + rb*args.nb_up_e1);
    for (int k = tpitg; k < n16; k += 128) {
        ((threadgroup uint4 *) sg_)[k] = gsrc[k];
        ((threadgroup uint4 *) su_)[k] = usrc[k];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float * y = (device const float *) x;

    float g[NR] = { 0.f };
    float u[NR] = { 0.f };
    qwen4exp_q6_K_rows_tg<NR, 2048>(sg_ + sgitg*row_bytes, row_bytes, y, tiisg, g);
    qwen4exp_q6_K_rows_tg<NR, 2048>(su_ + sgitg*row_bytes, row_bytes, y, tiisg, u);

    const float x0 = simd_sum(g[0]);
    const float x1 = simd_sum(u[0]);
    if (tiisg == 0) {
        const float silu = x0 / (1.0f + exp(-x0));
        ((device float *) swiglu_exps)[e*args.n_ff + rb + sgitg] = silu*x1;
    }
}

// ---- several tokens (speculative verify): Q6_K expert rows, one 16-weight group per lane ----
// a Q6_K group of 16 consecutive weights: block half n (128 weights), quarter q (32), half h (16):
//   weights n*128 + q*32 + h*16 + i, low 4 bits in ql[64n + (q&1)*32 + h*16 + i] (q < 2: low nibble, else high),
//   high 2 bits in qh[32n + h*16 + i] at bit 2q, scale scales[8n + h + 2q]
// these kernels sum in a different order than the one-token kernels (not bitwise those of upstream; the multi-token
// upstream path is not either)
static inline float qwen4exp_q6_K_group_dot(device const block_q6_K * b, short g, thread const float * y) {
    const short n = g >> 3;
    const short q = (g >> 1) & 3;
    const short h = g & 1;

    device const uint8_t * ql = b->ql + 64*n + (q & 1)*32 + h*16;
    device const uint8_t * qh = b->qh + 32*n + h*16;

    // a block is 210 bytes, so its ql/qh are only 2-byte aligned: load as ushorts
    ushort lw[8], hw[8];
    FOR_UNROLL (short i = 0; i < 8; ++i) {
        lw[i] = ((device const ushort *) ql)[i];
        hw[i] = ((device const ushort *) qh)[i];
    }

    thread const uint8_t * lb = (thread const uint8_t *) lw;
    thread const uint8_t * hb = (thread const uint8_t *) hw;

    const short sl = (q >> 1)*4;
    const short sh = 2*q;

    float sum = 0.0f;
    FOR_UNROLL (short i = 0; i < 16; ++i) {
        const int v = (int) (((lb[i] >> sl) & 0xF) | (((hb[i] >> sh) & 3) << 4)) - 32;
        sum += (float) v * y[i];
    }

    return sum * (float) b->scales[8*n + h + 2*q] * (float) b->d;
}

// the 16 floats of group g of a Q6_K-ordered 256-block row from y
static inline void qwen4exp_q6_K_group_y(device const float * y, short g, thread float * yl) {
    const short n = g >> 3;
    const short q = (g >> 1) & 3;
    const short h = g & 1;
    device const float4 * y4 = (device const float4 *) (y + n*128 + q*32 + h*16);
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        const float4 v = y4[i];
        yl[4*i + 0] = v[0]; yl[4*i + 1] = v[1]; yl[4*i + 2] = v[2]; yl[4*i + 3] = v[3];
    }
}

// MoE down + weighted sum + shared expert + DSV4_HC_POST for token tgpig.y: a threadgroup of n_used simdgroups on RB
// output rows, simdgroup e computes the RB rows of slot e's expert (n_ff = 512: one 16-weight group per lane)
template <short RB>
kernel void kernel_qwen4exp_moe_down_v(
        constant ggml_metal_kargs_qwen4exp_moe & args,
        device const char * ids,
        device const char * weights,
        device const char * down_exps,
        device const char * swiglu_exps,
        device const char * down_sh,
        device const char * swiglu_sh,
        device const char * sh_gate,
        device const char * residual,
        device const char * post,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NHC = 4;
    constexpr short NU  = 8;

    {
        const int it = tgpig.y;
        ids         += it*args.nb_ids1;
        weights     += it*args.nb_w2;
        swiglu_exps += it*args.nb_ge2;
        swiglu_sh   += it*args.nb_gs1;
        sh_gate     += it*args.nb_sig1;
        residual    += it*args.nb_res2;
        post        += it*args.nb_post1;
        dst         += it*args.nb_dst2;
    }

    threadgroup float * sh_d = (threadgroup float *) shmem;      // [NU][RB]
    threadgroup float * sh_s = sh_d + NU*RB;                     // [N_SG_Q8_0][RB]

    const int r0 = tgpig.x*RB;

    {
        const short e = sgitg;
        const int32_t id = ((device const int32_t *) ids)[e];

        float yl[16];
        qwen4exp_q6_K_group_y((device const float *) swiglu_exps + e*args.n_ff + (tiisg >> 4)*256, tiisg & 15, yl);

        device const char * base = down_exps + id*args.nb_down_e2 + (tiisg >> 4)*sizeof(block_q6_K);
        float p[RB];
        FOR_UNROLL (short r = 0; r < RB; ++r) {
            p[r] = qwen4exp_q6_K_group_dot((device const block_q6_K *) (base + (r0 + r)*args.nb_down_e1), tiisg & 15, yl);
        }
        FOR_UNROLL (short r = 0; r < RB; ++r) {
            const float v = simd_sum(p[r]);
            if (tiisg == 0) {
                sh_d[e*RB + r] = v;
            }
        }
    }

    if (sgitg < N_SG_Q8_0) {
        FOR_UNROLL (short r = 0; r < RB; ++r) {
            device const char * rows[1] = { down_sh + (r0 + r)*args.nb_down_sh1 };
            float sp[1] = { 0.f };
            qwen4exp_q8_0_rows<1>(rows, (device const float *) swiglu_sh, args.n_ff, sgitg, tiisg, sp);
            const float v = simd_sum(sp[0]);
            if (tiisg == 0) {
                sh_s[sgitg*RB + r] = v;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg >= RB) {
        return;
    }

    const short r = sgitg;

    const float sig = *(device const float *) sh_gate;

    float post_lane = 0.0f;
    if (tiisg < NHC) {
        post_lane = ((device const float *) post)[tiisg];
    }
    float post_reg[NHC];
    FOR_UNROLL (short s = 0; s < NHC; ++s) {
        post_reg[s] = simd_shuffle(post_lane, s);
    }

    float moe = 0.0f;
    FOR_UNROLL (short e = 0; e < NU; ++e) {
        moe += sh_d[e*RB + r] * ((device const float *) weights)[e];
    }

    const float shexp = simd_sum(tiisg < N_SG_Q8_0 ? sh_s[tiisg*RB + r] : 0.0f);
    const float xv    = moe + shexp * sig;

    if (tiisg == 0) {
        FOR_UNROLL (short s = 0; s < NHC; ++s) {
            const float rv = *(device const float *) (residual + (r0 + r)*sizeof(float) + s*args.nb_res1);
            *(device float *) (dst + (r0 + r)*sizeof(float) + s*args.nb_dst1) = xv*post_reg[s] + rv;
        }
    }
}

typedef decltype(kernel_qwen4exp_moe_down_v<4>) kernel_qwen4exp_moe_down_v_t;

template [[host_name("kernel_qwen4exp_moe_down_v_rb2")]] kernel kernel_qwen4exp_moe_down_v_t kernel_qwen4exp_moe_down_v<2>;
template [[host_name("kernel_qwen4exp_moe_down_v_rb4")]] kernel kernel_qwen4exp_moe_down_v_t kernel_qwen4exp_moe_down_v<4>;
template [[host_name("kernel_qwen4exp_moe_down_v_rb8")]] kernel kernel_qwen4exp_moe_down_v_t kernel_qwen4exp_moe_down_v<8>;

// the rope of kernels/rope.metal (forward only)
static float qwen4exp_rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

static void qwen4exp_rope_yarn(
    float theta_extrap, float freq_scale, float corr_dims[2], int i0, float ext_factor, float mscale,
    thread float * cos_theta, thread float * sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = qwen4exp_rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        mscale *= 1.0f + 0.1f * log(1.0f / freq_scale);
    }
    *cos_theta = cos(theta) * mscale;
    *sin_theta = sin(theta) * mscale;
}

static float qwen4exp_rope_yarn_corr_factor(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * log(n_ctx_orig / (n_rot * 2 * M_PI_F)) / (2 * log(base));
}

static void qwen4exp_rope_yarn_corr_dims(
    int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow, float dims[2]
) {
    dims[0] = max(0.0f,         floor(qwen4exp_rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_fast, freq_base)));
    dims[1] = min(n_dims - 1.0f, ceil(qwen4exp_rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_slow, freq_base)));
}

// the new pooled keys of the QSA indexer, one threadgroup (32 threads) per pool: the mean of the 4 member keys
// (GET_ROWS + CONT + 3 ADD + SCALE), RMS_NORM + MUL, the imrope of kernel_rope_multi, SET_ROWS into the pooled slots;
// 128 values per key
kernel void kernel_qwen4exp_kpool_new(
        constant ggml_metal_kargs_qwen4exp_kpool_new & args,
        device const char    * keys,
        device const int32_t * cells,
        device const char    * w,
        device const int32_t * pos,
        device const int64_t * rep,
        device       char    * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int i = tgpig.x;

    float4 x = (float4) ((device const half4 *) (keys + cells[4*i + 0]*args.nb_k1))[tiisg];
    FOR_UNROLL (short j = 1; j < 4; ++j) {
        x += (float4) ((device const half4 *) (keys + cells[4*i + j]*args.nb_k1))[tiisg];
    }
    x = args.scale * x + args.bias;

    shmem_f32[tiisg] = 0.0f;

    float sumf = 0.0f;
    sumf += dot(x, x);
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem_f32[0] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/128;
    const float scale = 1.0f/sqrt(mean + args.eps);

    threadgroup float * y = shmem_f32 + 32;
    {
        // as kernel_rms_norm_mul_f32_4 rounds it: the product contracted rounds differently
#pragma METAL fp contract(off)
        ((threadgroup float4 *) y)[tiisg] = (x*scale)*((device const float4 *) w)[tiisg];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float corr_dims[2];
    qwen4exp_rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    const float inv_ndims = -1.f/args.n_dims;

    device half * d = (device half *) (dst + rep[i]*args.nb_d1);

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tiisg; i0 < 128; i0 += 2*32) {
        if (i0 >= args.n_offs && i0 < args.n_offs + args.n_dims) {
            const int iw = i0 - args.n_offs;
            const int ic = iw/2;

            const int sect_dims = args.sect[0] + args.sect[1] + args.sect[2] + args.sect[3];
            const int sector    = ic % sect_dims;

            float theta_base;
            if (sector % 3 == 1 && sector < 3 * args.sect[1]) {
                theta_base = (float) pos[i + args.n_new * 1];
            } else if (sector % 3 == 2 && sector < 3 * args.sect[2]) {
                theta_base = (float) pos[i + args.n_new * 2];
            } else if (sector % 3 == 0 && sector < 3 * args.sect[0]) {
                theta_base = (float) pos[i + args.n_new * 0];
            } else {
                theta_base = (float) pos[i + args.n_new * 3];
            }

            const float theta = theta_base * pow(args.freq_base, inv_ndims*iw);

            qwen4exp_rope_yarn(theta/1.0f, args.freq_scale, corr_dims, iw, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            const int k0 = args.n_offs + ic;
            const int k1 = k0 + args.n_dims/2;

            const float x0 = y[k0];
            const float x1 = y[k1];

            // the contractions kernel_rope_multi compiles to
            d[k0] = (half) fma(x0, cos_theta, -(x1*sin_theta));
            d[k1] = (half) fma(x1, cos_theta, x0*sin_theta);
        } else {
            d[i0 + 0] = (half) y[i0 + 0];
            d[i0 + 1] = (half) y[i0 + 1];
        }
    }
}

// the output gate of the attention: CONT of the gate half of the q projection, SIGMOID, MUL with the attention output
kernel void kernel_qwen4exp_attn_gate(
        constant ggml_metal_kargs_qwen4exp_attn_gate & args,
        device const char * gate,
        device const char * att,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int t = tgpig.y;
    const int i = tgpig.x*ntg.x + tpitg.x;
    if (i >= args.n) {
        return;
    }

    const int h = i / args.n_embd_head;
    const int d = i % args.n_embd_head;

    const float x = *(device const float *) (gate + t*args.nb_g2 + h*args.nb_g1 + d*sizeof(float));
    const float s = 1 / (1 + exp(-x));

    *(device float *) (dst + t*args.nb_d1 + i*sizeof(float)) = *(device const float *) (att + t*args.nb_p1 + i*sizeof(float)) * s;
}

// DSV4_HC_POST (without comb) of one stream of one token, then the RMS_NORM + MUL of the next HC mix as
// kernel_rms_norm_mul_f32_4 runs it (512 threads, a 2048 row each). Grid: n_hc x n_tokens threadgroups of 512 threads;
// a stream reads only its own residual, so the new residual may be in place
kernel void kernel_qwen4exp_post_rms(
        constant ggml_metal_kargs_qwen4exp_post_rms & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device const char * w_norm,
        device       char * dst,
        device       char * xn,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int s = tgpig.x;
    const int t = tgpig.y;
    const int i = tpitg;

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    float p;
    if (args.inj) {
        // the unary sigmoid and scale kernels on the float4 of the token's n_hc logits
        const float4 iv = *(device const float4 *) (post + t*args.nb_p1);
        const float4 sg = 1 / (1 + exp(-iv));
        const float4 w  = args.inj_scale * sg + args.inj_bias;
        p = w[s];
    } else {
        p = *(device const float *) (post + s*args.nb_p0 + t*args.nb_p1);
    }
    const float4 xv = ((device const float4 *) (x + t*args.nb_x1))[i];
    const float4 rv = ((device const float4 *) (residual + s*args.nb_r1 + t*args.nb_r2))[i];

    float4 r;
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        r[j] = fma(xv[j], p, rv[j]);
    }
    ((device float4 *) (dst + s*args.nb_d1 + t*args.nb_d2))[i] = r;

    float sumf = 0.0f;
    sumf += dot(r, r);
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    // rsqrt, as the compiler emits 1.0f/sqrt in kernel_rms_norm_fuse_impl (here it rounded differently)
    const float mean  = sumf/args.n_embd;
    const float scale = rsqrt(mean + args.eps);

    ((device float4 *) (xn + s*args.nb_xn1 + t*args.nb_xn2))[i] = (r*scale)*((device const float4 *) (w_norm + s*args.nb_wn1))[i];
}

// RMS_NORM + MUL of one head of one token (kernel_rms_norm_mul_f32_4 with 64 threads, a 256 row), then the imrope
// of kernel_rope_multi; STORE: the result goes to the f16 cache row of the token (SET_ROWS) instead of an f32 tensor.
// Grid: n_head x n_tokens threadgroups of 64 threads
template <bool STORE>
kernel void kernel_qwen4exp_norm_rope(
        constant ggml_metal_kargs_qwen4exp_norm_rope & args,
        device const char    * x,
        device const char    * w,
        device const int32_t * pos,
        device const int64_t * rows,
        device       char    * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int h = tgpig.x;
    const int t = tgpig.y;

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const float4 xv = ((device const float4 *) (x + h*args.nb_x1 + t*args.nb_x2))[tpitg];

    float sumf = 0.0f;
    sumf += dot(xv, xv);
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/256;
    const float scale = 1.0f/sqrt(mean + args.eps);

    threadgroup float * y = shmem_f32 + 32;
    {
        // as kernel_rms_norm_mul_f32_4 rounds it: the product contracted rounds differently
#pragma METAL fp contract(off)
        ((threadgroup float4 *) y)[tpitg] = (xv*scale)*((device const float4 *) w)[tpitg];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float corr_dims[2];
    qwen4exp_rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);

    const float inv_ndims = -1.f/args.n_dims;

    device char * d = STORE ? dst + rows[t]*args.nb_d2 + h*args.nb_d1 : dst + h*args.nb_d1 + t*args.nb_d2;

    float cos_theta;
    float sin_theta;

    for (int i0 = 2*tpitg; i0 < 256; i0 += 2*64) {
        float o0, o1;
        int   k0, k1;
        if (i0 >= args.n_offs && i0 < args.n_offs + args.n_dims) {
            const int iw = i0 - args.n_offs;
            const int ic = iw/2;

            const int sect_dims = args.sect[0] + args.sect[1] + args.sect[2] + args.sect[3];
            const int sector    = ic % sect_dims;

            float theta_base;
            if (sector % 3 == 1 && sector < 3 * args.sect[1]) {
                theta_base = (float) pos[t + args.n_tokens * 1];
            } else if (sector % 3 == 2 && sector < 3 * args.sect[2]) {
                theta_base = (float) pos[t + args.n_tokens * 2];
            } else if (sector % 3 == 0 && sector < 3 * args.sect[0]) {
                theta_base = (float) pos[t + args.n_tokens * 0];
            } else {
                theta_base = (float) pos[t + args.n_tokens * 3];
            }

            const float theta = theta_base * pow(args.freq_base, inv_ndims*iw);

            qwen4exp_rope_yarn(theta/1.0f, args.freq_scale, corr_dims, iw, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            k0 = args.n_offs + ic;
            k1 = k0 + args.n_dims/2;

            const float x0 = y[k0];
            const float x1 = y[k1];

            // the contractions kernel_rope_multi compiles to
            o0 = fma(x0, cos_theta, -(x1*sin_theta));
            o1 = fma(x1, cos_theta, x0*sin_theta);
        } else {
            k0 = i0;
            k1 = i0 + 1;
            o0 = y[k0];
            o1 = y[k1];
        }
        if (STORE) {
            ((device half *) d)[k0] = (half) o0;
            ((device half *) d)[k1] = (half) o1;
        } else {
            ((device float *) d)[k0] = o0;
            ((device float *) d)[k1] = o1;
        }
    }
}

typedef decltype(kernel_qwen4exp_norm_rope<false>) kernel_qwen4exp_norm_rope_t;

template [[host_name("kernel_qwen4exp_norm_rope")]]       kernel kernel_qwen4exp_norm_rope_t kernel_qwen4exp_norm_rope<false>;
template [[host_name("kernel_qwen4exp_norm_rope_store")]] kernel kernel_qwen4exp_norm_rope_t kernel_qwen4exp_norm_rope<true>;

// the MoE router of 1..4 tokens, kernel_mul_mv_f32_f32_4 (2 rows per threadgroup, 4 simdgroups, a 2048 row) to the
// logits, then the top-k routing of every token (qwen4exp_topk_moe, as the up kernel recomputed it) by the threadgroup
// that finishes last, so the up kernel reads the expert ids and weights. cnt: a zero counter, reset by that threadgroup
template <short NR0, bool TOKGRID>
kernel void kernel_qwen4exp_router(
        constant ggml_metal_kargs_qwen4exp_router & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device       char * ids,
        device       char * wts,
        device atomic_uint * cnt,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = args.nsg;
    constexpr short NW  = 32;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;
    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;

    // every token in this threadgroup, one after the other: the rows are read from memory once (or token tgpig.y)
    for (int r1 = TOKGRID ? tgpig.y : 0; r1 < (TOKGRID ? (int) tgpig.y + 1 : args.nt); ++r1) {

    device const float4 * y4 = (device const float4 *) (src1 + r1*args.nb11);

    device const float4 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        ax4[row] = (device const float4 *) (src0 + (r0 + row)*args.nb01);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    float4 yl4[NF4];

    device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const float4 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    device float * dst_f32 = (device float *) (dst + r1*args.nb1);

    // helper_mv_reduce_and_write<NR0>
    {
        threadgroup float * shmem_f32[NR0];

        for (short row = 0; row < NR0; ++row) {
            shmem_f32[row] = (threadgroup float *) shmem + NW*row;

            if (sgitg == 0) {
                shmem_f32[row][tiisg] = 0.0f;
            }

            sumf[row] = simd_sum(sumf[row]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short row = 0; row < NR0; ++row) {
            if (tiisg == 0) {
                shmem_f32[row][sgitg] = sumf[row];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short row = 0; row < NR0; ++row) {
            float tot = simd_sum(shmem_f32[row][tiisg]);

            if (tiisg == 0 && sgitg == 0) {
                dst_f32[r0 + row] = tot;
            }
        }
    }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // the last threadgroup to finish routes every token
    threadgroup uint * is_last = (threadgroup uint *) (shmem + NR0*NW*sizeof(float));

    threadgroup_barrier(mem_flags::mem_device);
    if (tiisg == 0 && sgitg == 0) {
        // the logits of this threadgroup (written by this thread) before the count, for the last threadgroup
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        is_last[0] = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed) == (uint) args.n_tg - 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!is_last[0]) {
        return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    threadgroup int32_t * ids_tg = (threadgroup int32_t *) (shmem + NR0*NW*sizeof(float) + 16) + 8*sgitg;
    threadgroup float   * wts_tg = (threadgroup float   *) (shmem + NR0*NW*sizeof(float) + 16 + 4*8*sizeof(int32_t)) + 8*sgitg;

    if (sgitg < args.nt) {
        qwen4exp_topk_moe<256, 8>((device const float *) (dst + sgitg*args.nb1), args.tk_clamp, 0.0f, 1.0f, ids_tg, wts_tg, tiisg);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg < 8) {
            ((device int32_t *) (ids + sgitg*args.nb_ids1))[tiisg] = ids_tg[tiisg];
            ((device float   *) (wts + sgitg*args.nb_w1  ))[tiisg] = wts_tg[tiisg];
        }
    }
    if (tiisg == 0 && sgitg == 0) {
        atomic_store_explicit(cnt, 0u, memory_order_relaxed);
    }
}

typedef decltype(kernel_qwen4exp_router<2, false>) kernel_qwen4exp_router_t;

template [[host_name("kernel_qwen4exp_router")]]         kernel kernel_qwen4exp_router_t kernel_qwen4exp_router<2, false>;
template [[host_name("kernel_qwen4exp_router_nr1")]]     kernel kernel_qwen4exp_router_t kernel_qwen4exp_router<1, false>;
template [[host_name("kernel_qwen4exp_router_tok")]]     kernel kernel_qwen4exp_router_t kernel_qwen4exp_router<2, true>;
template [[host_name("kernel_qwen4exp_router_nr1_tok")]] kernel kernel_qwen4exp_router_t kernel_qwen4exp_router<1, true>;

// the rescore of an MTP draft step: candidate c (a row of the vocabulary subset) maps to its token, whose Q8_0 output
// row is dotted with the hidden state by simdgroup c, and the best token is written (the GET_ROWS, GET_ROWS, MUL_MAT,
// ARGMAX, GET_ROWS of the graph; a draft only has to be deterministic). One threadgroup of k simdgroups
kernel void kernel_qwen4exp_rescore(
        constant ggml_metal_kargs_qwen4exp_rescore & args,
        device const int32_t * cand,
        device const char    * ids,
        device const char    * w,
        device const float   * x,
        device       int32_t * tok,
        threadgroup  float   * shmem [[threadgroup(0)]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup int32_t * vids = (threadgroup int32_t *) (shmem + 32);

    const int32_t vid = *(device const int32_t *) (ids + cand[sgitg]*args.nb_ids);

    device const block_q8_0 * xb = (device const block_q8_0 *) (w + (uint64_t) vid*args.nb_w1);

    constexpr short NQ = 8;
    const short ix = tiisg/(N_SIMDWIDTH/NQ);
    const short il = tiisg%(N_SIMDWIDTH/NQ);

    float sumf = 0.0f;
    for (int ib = ix; ib < args.ne00/QK8_0; ib += N_SIMDWIDTH/4) {
        device const int8_t * qs = xb[ib].qs + il*NQ;
        device const float  * y  = x + ib*QK8_0 + il*NQ;
        float sumq = 0.0f;
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            sumq += qs[i]*y[i];
        }
        sumf += sumq*xb[ib].d;
    }
    sumf = simd_sum(sumf);
    if (tiisg == 0) {
        shmem[sgitg] = sumf;
        vids[sgitg]  = vid;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg != 0) {
        return;
    }

    // the first of the largest, as the argmax kernel picks it
    float v  = (int) tiisg < args.k ? shmem[tiisg] : -INFINITY;
    int   ib = (int) tiisg < args.k ? (int) tiisg : 1 << 30;
    FOR_UNROLL (short m = 16; m > 0; m >>= 1) {
        const float vo = simd_shuffle_xor(v, m);
        const int   io = simd_shuffle_xor(ib, m);
        if (vo > v || (vo == v && io < ib)) {
            v = vo; ib = io;
        }
    }
    if (tiisg == 0) {
        tok[0] = vids[ib];
    }
}
