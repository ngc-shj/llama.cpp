#include "l2-prefetch.cuh"

static constexpr int L2_PREFETCH_BLOCKS  = 64;
static constexpr int L2_PREFETCH_THREADS = 256;

static __global__ void __launch_bounds__(L2_PREFETCH_THREADS) l2_prefetch(const ggml_cuda_l2_ranges r) {
    const int64_t stride = (int64_t) gridDim.x*blockDim.x*128;
    for (int k = 0; k < r.n; ++k) {
        const char * p = r.ptr[k];
        for (int64_t o = ((int64_t) blockIdx.x*blockDim.x + threadIdx.x)*128; o < r.size[k]; o += stride) {
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p + o));
        }
    }
}

void ggml_cuda_l2_prefetch(const ggml_cuda_l2_ranges & r, cudaStream_t stream) {
    if (r.n == 0) {
        return;
    }
    l2_prefetch<<<L2_PREFETCH_BLOCKS, L2_PREFETCH_THREADS, 0, stream>>>(r);
}
