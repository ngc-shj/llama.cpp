#include "common-context.cuh"

void ggml_cuda_spec_tree(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_tree_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_kq_mask_pos(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
