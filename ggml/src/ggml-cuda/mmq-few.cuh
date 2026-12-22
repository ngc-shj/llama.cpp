#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// fusion: only the scalar weight scale of an NVFP4 or F8_E4M3 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// at most this many products of one src1 in one launch
#define MMQ_FEW_GROUP_MAX 4

// whether the MUL_MAT nodes dsts[0, n) can run as one group: the same src1, src0 weights of one type and row length, few-row MMQ for each
bool ggml_cuda_mul_mat_q_few_group_ok(const ggml_tensor * const * dsts, int n, int cc);

// the MUL_MAT nodes dsts[0, n) with one quantization of their src1 and a launch per kernel config
void ggml_cuda_mul_mat_q_few_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);

// The shared q8_1 copy of src1 for a following few-row MMQ with src0 of type: the buffer, now marked as holding src1 in this
// graph evaluation for the layout of type; the caller writes it before the product runs. nullptr if src1 does not fit.
int4 * ggml_cuda_mmq_few_q8_claim(ggml_backend_cuda_context & ctx, ggml_type type, const ggml_tensor * src1);
