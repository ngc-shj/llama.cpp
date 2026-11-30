#include "common-context.cuh"
#include "out-prod.cuh"

#include <cstdint>

static __global__ void k_compute_out_prod_ptrs(
        const float * src0_d, const float * src1_d, float * dst_d,
        const float ** ptrs_a, const float ** ptrs_b, float ** ptrs_c,
        const int64_t ne2, const int64_t ne3,
        const int64_t dps2, const int64_t dps3,
        const size_t s02, const size_t s03,
        const size_t s12, const size_t s13,
        const size_t s2,  const size_t s3) {
    const int64_t i2 = blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t i3 = blockIdx.y*blockDim.y + threadIdx.y;

    if (i2 >= ne2 || i3 >= ne3) {
        return;
    }

    const int64_t idx = i3*ne2 + i2;

    ptrs_a[idx] = src0_d + (i3/dps3)*s03 + (i2/dps2)*s02;
    ptrs_b[idx] = src1_d +  i3      *s13 +  i2      *s12;
    ptrs_c[idx] = dst_d  +  i3      *s3  +  i2      *s2;
}

// a short inner dimension over many batches (a depth mix that no fused kernel takes): one kernel instead of a GEMM
// per batch; dst[i, j, b] = sum_l src0[i, l, b]*src1[j, l, b]
static __global__ void out_prod_short_f32(
        const char * __restrict__ a, const int64_t a_nb1, const int64_t a_nb2,
        const char * __restrict__ b, const int64_t b_nb0, const int64_t b_nb1, const int64_t b_nb2,
        char * __restrict__ d, const int64_t d_nb1, const int64_t d_nb2, const int64_t ne0, const int nl) {
    const int64_t i  = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const int     j  = blockIdx.y;
    const int64_t bz = blockIdx.z;
    if (i >= ne0) {
        return;
    }
    float sum = 0.0f;
    for (int l = 0; l < nl; ++l) {
        sum += ((const float *) (a + l*a_nb1 + bz*a_nb2))[i] * *(const float *) (b + j*b_nb0 + l*b_nb1 + bz*b_nb2);
    }
    ((float *) (d + j*d_nb1 + bz*d_nb2))[i] = sum;
}

void ggml_cuda_out_prod(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // an op that requires F32 accumulation (GGML_PREC_F32): no TF32, and short inner dimensions in one kernel
    const bool f32_acc = ggml_prec_get_acc(dst) == GGML_PREC_F32;
    if (f32_acc) {
        const ggml_tensor * a = dst->src[0], * b = dst->src[1];
        if (a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && a->ne[1] <= 32 &&
                dst->ne[2] > 16 && dst->ne[3] == 1 && a->ne[2] == dst->ne[2] && b->ne[2] == dst->ne[2] && a->ne[3] == 1 &&
                b->ne[3] == 1 && a->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) && dst->ne[1] <= 65535) {
            const dim3 blocks((dst->ne[0] + 255)/256, dst->ne[1], dst->ne[2]);
            out_prod_short_f32<<<blocks, 256, 0, ctx.stream()>>>(
                (const char *) a->data, a->nb[1], a->nb[2], (const char *) b->data, b->nb[0], b->nb[1], b->nb[2],
                (char *) dst->data, dst->nb[1], dst->nb[2], dst->ne[0], (int) a->ne[1]);
            return;
        }
    }

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ne01 == ne11);
    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);

    GGML_ASSERT(ne2 % src0->ne[2] == 0);
    GGML_ASSERT(ne3 % src0->ne[3] == 0);

    GGML_ASSERT(ne2 == src1->ne[2]);
    GGML_ASSERT(ne3 == src1->ne[3]);

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    cudaStream_t   stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();

    // F32 accumulation: no TF32 for the GEMM, the handle is restored to the TF32 default from common.cuh on return
    struct restore_math_mode {
        cublasHandle_t handle;
        bool           set;
        ~restore_math_mode() {
            if (set) {
                cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH);
            }
        }
    } restore { handle, f32_acc };
    if (f32_acc) {
        CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    const int64_t lda = nb01 / sizeof(float);
    const int64_t ldc = nb1  / sizeof(float);

    const bool src1_T = ggml_is_transposed(src1);
    const cublasOperation_t src1_cublas_op =  src1_T ? CUBLAS_OP_N : CUBLAS_OP_T;
    const int64_t           ldb            = (src1_T ?        nb10 :        nb11) /  sizeof(float);
    GGML_ASSERT(                             (src1_T ?        nb11 :        nb10) == sizeof(float));

    // data strides in dimensions 2/3
    const size_t s02 = nb02 / sizeof(float);
    const size_t s03 = nb03 / sizeof(float);
    const size_t s12 = nb12 / sizeof(float);
    const size_t s13 = nb13 / sizeof(float);
    const size_t s2  = nb2  / sizeof(float);
    const size_t s3  = nb3  / sizeof(float);

    // dps == dst per src0, used for group query attention
    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;

    if (dps2 == 1 && ne2 > 1) {
        // src0 has uniform stride s02 along dim 2; batch the inner loop with a strided GEMM
        GGML_ASSERT(ne2 <= std::numeric_limits<int>::max());
        const int batch_count = (int) ne2;
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            CUBLAS_CHECK(
                cublasSgemmStridedBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                        ne0, ne1, ne01,
                        &alpha, src0_d + (i3/dps3)*s03, lda, s02,
                                src1_d +  i3     *s13, ldb, s12,
                        &beta,  dst_d  +  i3     *s3,  ldc, s2,
                        batch_count));
        }
    } else if (ne2 > 1 || ne3 > 1) {
        // dps2 > 1 (src0 broadcast along dim 2 with non-uniform stride) or multiple GEMMs
        // along dim 3: compute per-GEMM pointers on the device and use a single batched GEMM.
        GGML_ASSERT(ne3 > 0);
        GGML_ASSERT(ne2 <= (int64_t) std::numeric_limits<int>::max() / ne3);
        const int batch_count = (int) (ne2 * ne3);

        ggml_cuda_pool_alloc<const float *> ptrs_a(ctx.pool(), batch_count);
        ggml_cuda_pool_alloc<const float *> ptrs_b(ctx.pool(), batch_count);
        ggml_cuda_pool_alloc<      float *> ptrs_c(ctx.pool(), batch_count);

        const dim3 block_dims(16, 16);
        const dim3 grid_dims((ne2 + block_dims.x - 1)/block_dims.x, (ne3 + block_dims.y - 1)/block_dims.y);
        k_compute_out_prod_ptrs<<<grid_dims, block_dims, 0, stream>>>(
            src0_d, src1_d, dst_d,
            ptrs_a.get(), ptrs_b.get(), ptrs_c.get(),
            ne2, ne3, dps2, dps3, s02, s03, s12, s13, s2, s3);
        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
            cublasSgemmBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                    ne0, ne1, ne01,
                    &alpha, ptrs_a.get(), lda,
                            ptrs_b.get(), ldb,
                    &beta,  ptrs_c.get(), ldc,
                    batch_count));
    } else {
        // ne2 == 1 && ne3 == 1: single GEMM
        CUBLAS_CHECK(
            cublasSgemm(handle, CUBLAS_OP_N, src1_cublas_op,
                    ne0, ne1, ne01,
                    &alpha, src0_d, lda,
                            src1_d, ldb,
                    &beta,  dst_d,  ldc));
    }
}
