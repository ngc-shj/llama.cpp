#include "../../common.cuh"

// Decoding is one stream of kernels that alternate between reading weights (the GEMVs, bandwidth-bound) and chains of
// small dependent kernels (latency-bound, DRAM idle). The weights of the next layer pass fit in L2 (72 MiB on the
// 4090), so they are pulled in on a side stream while the chains run, and the GEMVs then read them from L2.

#define GGML_CUDA_L2_PREFETCH_MAX_RANGES 32

struct ggml_cuda_l2_ranges {
    const char * ptr[GGML_CUDA_L2_PREFETCH_MAX_RANGES];
    int64_t      size[GGML_CUDA_L2_PREFETCH_MAX_RANGES];
    int          n = 0;
};

// prefetch.global.L2::evict_last over every 128-byte line of the ranges, on stream, with blocks blocks
void ggml_cuda_l2_prefetch(const ggml_cuda_l2_ranges & r, cudaStream_t stream, int blocks);
