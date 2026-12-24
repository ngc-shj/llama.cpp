#pragma once

#include "common-context.cuh"
#include "quantize-types.cuh"

struct ggml_cuda_mm_fusion_args_host {
    const ggml_tensor * x_bias = nullptr; // F32, or BF16 for a BF16 result in MMVQ and MMVF without ids (e.g. the residual)
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * gate_bias = nullptr;
    const ggml_tensor * x_scale = nullptr;
    const ggml_tensor * gate_scale = nullptr;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    float glu_param = 0.0f;
    ggml_prec prec_src1 = GGML_PREC_UNDEFINED; // src1 precision requested by the fused MUL_MATs (MMQ)
    const ggml_tensor * q8_reader = nullptr;   // MMQ: the product that reads the fused result, for its q8_1 copy
    bool q8_only = false;                      // MMQ: q8_reader is the only reader, so the result itself is not needed
    const ggml_tensor * shared_up = nullptr;
    const ggml_tensor * shared_gate = nullptr;
    ggml_tensor * shared_dst = nullptr;
};

struct ggml_cuda_mm_fusion_args_device {
    const void * x_bias = nullptr;
    const void * gate = nullptr;
    const void * gate_bias = nullptr;
    const void * x_scale = nullptr;
    const void * gate_scale = nullptr;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    float glu_param = 0.0f;
    const void * shared_up = nullptr;
    const void * shared_gate = nullptr;
    void * shared_dst = nullptr; // of the type of dst
    void * q8 = nullptr;         // MMQ: also the fused result as block_q8_1_mmq (DS4), see ggml_cuda_mmq_write_back_fused_q8
    uint32_t shared_stride_col_dst = 0;
    ggml_type x_bias_type = GGML_TYPE_F32;
};

void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

bool ggml_cuda_should_use_mmf(enum ggml_type type, int cc, int warp_size, const int64_t * scr0_ne, const size_t * src0_nb, const int src1_ncols, bool mul_mat_id);

static constexpr __host__ bool ggml_cuda_mmq_needs_fallback(const int64_t nrows_x) {
    return nrows_x % 128 != 0;
}

// Weight types with a fused gate/up/GLU path (see ggml_cuda_mmq_get_util_funcs).
static constexpr __host__ __device__ bool ggml_cuda_mmq_fusion_supported(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_XS ||
        type == GGML_TYPE_NVFP4;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts);

// For the producer of the src1 of the MUL_MAT node mm, whether a dense mul_mat_q of mm reads a q8_1 copy that the producer
// can write, and where to write it: in the layout *ds_layout (D4 or DS4) as quantize_mmq_q8_1 does, the rows of src1 are its
// columns, without padding. Claim only when the write is sure to follow.
bool ggml_cuda_mmq_q8_wanted(const ggml_backend_cuda_context & ctx, const ggml_tensor * mm);
block_q8_1_mmq * ggml_cuda_mmq_q8_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, mmq_q8_1_ds_layout * ds_layout);

// The node that reads the result of the product at node i, if the product (GGML_HINT_CONCURRENT) may run on a side stream
// until then: the first node that takes the result, which has no other source (it is then not a later node of a fused
// group). nullptr otherwise.
const ggml_tensor * ggml_cuda_mmq_side_reader(const ggml_cgraph * cgraph, int i);
// before node is computed (nullptr: before anything that the side product reads or the main stream must not pass):
// the main stream waits for the side product that node reads
void ggml_cuda_mmq_side_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// The src1 precision of MMQ: GGML_PREC_Q4 for MXFP4 and NVFP4 on Blackwell unless the precision is GGML_PREC_Q8, else GGML_PREC_Q8.
// GGML_CUDA_MMQ_PREC, if set, replaces prec_requested. prec_requested must pass ggml_cuda_mmq_prec_src1_supported (asserted).
ggml_prec ggml_cuda_mmq_get_prec_src1(ggml_type type, ggml_prec prec_requested, int cc);

// Whether MMQ takes this src1 precision request: UNDEFINED, Q8 or Q4 after the GGML_CUDA_MMQ_PREC override.
bool ggml_cuda_mmq_prec_src1_supported(ggml_prec prec_requested);

// prec_requested: the src1 precision requested by the fused MUL_MATs.
bool ggml_cuda_mmq_fusion_is_efficient(ggml_type type, ggml_prec prec_requested, int64_t nrows_x, int64_t ncols, int64_t nchannels, int device);
