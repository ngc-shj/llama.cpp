#include "xfer-batch.cuh"

// Behind a slow host link every cudaMemcpyAsync costs ~10 us of copy-engine latency, and a copy queued behind a
// kernel starts 60-90 us after it ends. A decode step moves ~40 such copies of a few bytes (inputs, sampled ids).
// Here they run as one kernel: host data is staged in pinned memory the kernel reads through UVA, and reads land in
// pinned destinations directly. Pageable destinations and large copies keep the copy engine; so do reads over a few
// hundred bytes, as GPU stores to host memory run at ~0.8 GB/s here (36 KB took 44 us, 0.9 ms into registered memory).

#define XFER_MAX_ENTRIES 64
#define XFER_MAX_SIZE    (64*1024)
#define XFER_MAX_D2H     256
#define XFER_CHUNK       4096 // bytes per block: 256 threads x 16
#define XFER_SLOTS       8
#define XFER_SLOT_SIZE   (256*1024)

struct ggml_cuda_xfer_entry {
    char       * dst;
    const char * src;
    uint32_t     size;
};

struct ggml_cuda_xfer_list {
    ggml_cuda_xfer_entry e[XFER_MAX_ENTRIES];
    int n;
};

struct ggml_cuda_xfer_batch {
    bool disabled = false;

    // staging slots for host data, each reused after the kernel that read it is done
    char *      stage = nullptr;
    cudaEvent_t ev[XFER_SLOTS] = {};
    bool        ev_recorded[XFER_SLOTS] = {};
    int         slot = 0;
    size_t      used = 0;

    ggml_cuda_xfer_list list = {};
    int max_chunks = 0;
};

static __global__ void xfer_kernel(const ggml_cuda_xfer_list list) {
    const ggml_cuda_xfer_entry & e = list.e[blockIdx.x];
    const uint32_t beg = blockIdx.y*XFER_CHUNK + threadIdx.x*16;
    if (beg >= e.size) {
        return;
    }
    const uint32_t n = min(16u, e.size - beg);
    if (n == 16 && (uintptr_t) (e.dst + beg) % 16 == 0 && (uintptr_t) (e.src + beg) % 16 == 0) {
        *(uint4 *) (e.dst + beg) = *(const uint4 *) (e.src + beg);
    } else {
        for (uint32_t i = 0; i < n; ++i) {
            e.dst[beg + i] = e.src[beg + i];
        }
    }
}

static ggml_cuda_xfer_batch * xfer_get(ggml_backend_cuda_context & ctx) {
    if (ctx.xfer != nullptr) {
        return ctx.xfer;
    }
    ggml_cuda_xfer_batch * x = new ggml_cuda_xfer_batch;
    ctx.xfer = x;
    x->disabled = getenv("GGML_CUDA_NO_XFER_BATCH") != nullptr;
    if (!x->disabled) {
        ggml_cuda_set_device(ctx.device);
        if (cudaHostAlloc((void **) &x->stage, XFER_SLOTS*XFER_SLOT_SIZE, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            x->stage    = nullptr;
            x->disabled = true;
            return x;
        }
        for (int i = 0; i < XFER_SLOTS; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&x->ev[i], cudaEventDisableTiming));
        }
    }
    return x;
}

static bool xfer_overlaps(const char * a, size_t an, const char * b, size_t bn) {
    return a < b + bn && b < a + an;
}

// a pending copy must not touch what this one reads or writes: the blocks of the kernel run in any order
static bool xfer_conflicts(const ggml_cuda_xfer_batch * x, const char * dst, const char * src, size_t size) {
    for (int i = 0; i < x->list.n; ++i) {
        const ggml_cuda_xfer_entry & e = x->list.e[i];
        if (xfer_overlaps(dst, size, e.dst, e.size) || xfer_overlaps(dst, size, e.src, e.size) ||
                (src && xfer_overlaps(src, size, e.dst, e.size))) {
            return true;
        }
    }
    return false;
}

static bool xfer_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    return status != cudaStreamCaptureStatusNone;
}

static void xfer_append(ggml_cuda_xfer_batch * x, char * dst, const char * src, size_t size) {
    x->list.e[x->list.n++] = { dst, src, (uint32_t) size };
    x->max_chunks = std::max(x->max_chunks, (int) ((size + XFER_CHUNK - 1) / XFER_CHUNK));
}

bool ggml_cuda_xfer_h2d(ggml_backend_cuda_context & ctx, void * dst, const void * src, size_t size) {
    if (size == 0 || size > XFER_MAX_SIZE) {
        return false;
    }
    ggml_cuda_xfer_batch * x = xfer_get(ctx);
    if (x->disabled || xfer_capturing(ctx.stream())) {
        return false;
    }
    const size_t size_staged = GGML_PAD(size, 16);
    if (x->list.n == XFER_MAX_ENTRIES || x->used + size_staged > XFER_SLOT_SIZE ||
            xfer_conflicts(x, (const char *) dst, nullptr, size)) {
        ggml_cuda_xfer_flush(ctx);
    }
    if (x->used == 0 && x->ev_recorded[x->slot]) {
        CUDA_CHECK(cudaEventSynchronize(x->ev[x->slot]));
        x->ev_recorded[x->slot] = false;
    }
    char * staged = x->stage + (size_t) x->slot*XFER_SLOT_SIZE + x->used;
    memcpy(staged, src, size);
    x->used += size_staged;
    xfer_append(x, (char *) dst, staged, size);
    return true;
}

bool ggml_cuda_xfer_d2h(ggml_backend_cuda_context & ctx, void * dst, const void * src, size_t size) {
    if (size == 0 || size > XFER_MAX_D2H) {
        return false;
    }
    ggml_cuda_xfer_batch * x = xfer_get(ctx);
    if (x->disabled || xfer_capturing(ctx.stream())) {
        return false;
    }
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, dst) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (attr.type != cudaMemoryTypeHost || attr.devicePointer == nullptr) {
        return false;
    }
    char * dst_dev = (char *) attr.devicePointer;
    if (x->list.n == XFER_MAX_ENTRIES || xfer_conflicts(x, dst_dev, (const char *) src, size)) {
        ggml_cuda_xfer_flush(ctx);
    }
    xfer_append(x, dst_dev, (const char *) src, size);
    return true;
}

void ggml_cuda_xfer_flush(ggml_backend_cuda_context & ctx) {
    ggml_cuda_xfer_batch * x = ctx.xfer;
    if (x == nullptr || x->list.n == 0) {
        return;
    }
    ggml_cuda_set_device(ctx.device);
    cudaStream_t stream = ctx.stream();
    xfer_kernel<<<dim3(x->list.n, x->max_chunks), XFER_CHUNK/16, 0, stream>>>(x->list);
    CUDA_CHECK(cudaGetLastError());
    if (x->used > 0) {
        CUDA_CHECK(cudaEventRecord(x->ev[x->slot], stream));
        x->ev_recorded[x->slot] = true;
        x->slot = (x->slot + 1) % XFER_SLOTS;
        x->used = 0;
    }
    x->list.n     = 0;
    x->max_chunks = 0;
}

void ggml_cuda_xfer_free(ggml_cuda_xfer_batch * x) {
    if (x == nullptr) {
        return;
    }
    for (int i = 0; i < XFER_SLOTS; ++i) {
        if (x->ev[i] != nullptr) {
            CUDA_CHECK(cudaEventDestroy(x->ev[i]));
        }
    }
    if (x->stage != nullptr) {
        CUDA_CHECK(cudaFreeHost(x->stage));
    }
    delete x;
}
