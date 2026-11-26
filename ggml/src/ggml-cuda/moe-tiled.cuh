#include "common.cuh"

// NVFP4 expert weights repacked into contiguous tiles at load (GGML_TENSOR_FLAG_NVFP4_TILED, see moe-tiled.cu)
bool ggml_cuda_mmid_tiled(const ggml_tensor * src0);

// mul_mat_id with tiled weights; escale: optional per-expert weight scale (F32 [n_expert]);
// situ: dst is situ(gate, up) with the parameters b, lb (the weight must be tiled as gate/up, GGML_TENSOR_FLAG_NVFP4_TILED_GLU)
void ggml_cuda_mul_mat_id_tiled(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_tensor * escale, bool situ, float b, float lb);
