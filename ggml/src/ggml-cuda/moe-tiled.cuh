#include "common-context.cuh"

// NVFP4 expert weights repacked into contiguous tiles at load (GGML_TENSOR_FLAG_NVFP4_TILED, see moe-tiled.cu)
bool ggml_cuda_mmid_tiled(const ggml_tensor * src0);

// mul_mat_id with tiled weights; escale: optional per-expert weight scale (F32 [n_expert]);
// situ: dst is situ(gate, up) with the parameters b, lb (the weight must be tiled as gate/up, GGML_TENSOR_FLAG_NVFP4_TILED_GLU)
// gate_up (tiled as gate/up) -> expert scale -> situ -> down (tiled) -> expert scale in one: the experts are sorted once,
// src1 is converted once per token, the situ output stays in F16 in the sorted order for the down projection
void ggml_cuda_moe_tiled_block(ggml_backend_cuda_context & ctx,
        const ggml_tensor * gu, const ggml_tensor * y, const ggml_tensor * ids, const ggml_tensor * gu_scale, float b, float lb,
        const ggml_tensor * dn, const ggml_tensor * dn_scale, ggml_tensor * dst,
        const ggml_tensor * red_s = nullptr, const ggml_tensor * red_w = nullptr, ggml_tensor * red_dst = nullptr);

void ggml_cuda_mul_mat_id_tiled(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_tensor * escale, bool situ, float b, float lb);
