#pragma once

#include "../../common.cuh"

// F32 weights of few rows (the MoE router, 128 x 2304) times 2..8 F32 columns; false if the node does not fit
bool ggml_cuda_router_mm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
