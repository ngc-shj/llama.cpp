#pragma once

#include "common-context.cuh"

// Small async copies between host and device, gathered per backend context and run as one kernel at the next
// operation on its stream. Return false when a copy is not taken; the caller flushes and copies it itself.
bool ggml_cuda_xfer_h2d(ggml_backend_cuda_context & ctx, void * dst, const void * src, size_t size);
bool ggml_cuda_xfer_d2h(ggml_backend_cuda_context & ctx, void * dst, const void * src, size_t size);
void ggml_cuda_xfer_flush(ggml_backend_cuda_context & ctx);
void ggml_cuda_xfer_free(ggml_cuda_xfer_batch * xfer);
