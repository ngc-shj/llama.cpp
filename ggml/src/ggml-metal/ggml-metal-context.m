#include <execinfo.h>
#include <mach/mach_time.h>

// EXPERIMENT (GGML_METAL_GPU_TIME): host times of the last wake-up and of the first commit of the current graph
static double g_host_wake = 0, g_host_first_commit = 0;

static double ggml_metal_host_now(void) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    return (double) mach_absolute_time()*tb.numer/tb.denom*1e-9;
}
#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"
#import "ggml-metal-fusion.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTLCommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8

struct ggml_metal_command_buffer {
    id<MTLCommandBuffer> obj;
};

struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    ggml_metal_event_t ev_cpy;  // for async copies
    ggml_metal_event_t ev_sync; // destination completion signal

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_concurrency;
    bool use_graph_optimize;

    int debug_graph;

    struct ggml_metal_fusion_info * finfo;

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers

    // first node of each extra command buffer, then the end of the graph
    int cb_start[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for things like getting, setting and copying tensors
    NSMutableArray * cmd_bufs_ext;

    // buffers to release after async Metal operations complete
    // if Metal released them, it would do so on a Metal-internal thread without an autorelease pool, which could cause leaks
    NSMutableArray * buf_refs;

    // the last command buffer queued into the Metal queue with operations relevant to the current Metal backend
    id<MTLCommandBuffer> cmd_buf_last;

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;
};

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

    @autoreleasepool {
#if TARGET_OS_OSX && !GGML_METAL_NDEBUG
        // Show all the Metal device instances in the system
        NSArray * devices = MTLCopyAllDevices();
        for (id<MTLDevice> device in devices) {
            GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
        }
        [devices release]; // since it was created by a *Copy* C method
#endif

        // init context
        ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

        id<MTLDevice> device = ggml_metal_device_get_obj(dev);

        GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

        // TODO: would it be better to have one queue for the backend and one queue for the device?
        //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
        //res->queue = [device newCommandQueue]; [TAG_QUEUE_PER_BACKEND]
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(dev);
        if (queue == nil) {
            GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
            free(res);
            return NULL;
        }

        res->dev = dev;
        res->lib = ggml_metal_device_get_library(dev);
        if (res->lib == NULL) {
            GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
            GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

            res->lib = ggml_metal_library_init(dev);
            if (res->lib == NULL) {
                GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

                free(res);

                return NULL;
            }
        }

        res->ev_cpy  = ggml_metal_device_event_init(dev);
        res->ev_sync = ggml_metal_device_event_init(dev);

        const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

        snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

        res->d_queue = dispatch_queue_create("ggml-metal", DISPATCH_QUEUE_CONCURRENT);

        res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;

        {
            const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
            res->debug_graph = val ? atoi(val) : 0;
        }

        res->use_graph_optimize = true;

        if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
            res->use_graph_optimize = false;
        }

        res->finfo = ggml_metal_device_get_fusion_info(dev);
        if (ggml_metal_fusion_info_stats(res->finfo)) {
            ggml_metal_fusion_info_labels_init(res->finfo);
            res->n_cb = 0;
        }

        GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, ggml_metal_fusion_info_enabled(res->finfo) ? "true" : "false");
        GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
        GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");

        res->capture_compute = 0;
        res->capture_started = false;
        res->capture_scope = nil;

        {
            const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
            if (val) {
                res->capture_compute = atoi(val);
            }
        }

        res->has_error = false;

        res->gf = nil;
        res->encode_async = nil;
        for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
            res->cmd_bufs[i].obj = nil;
        }

        res->cmd_bufs_ext = [[NSMutableArray alloc] init];
        res->buf_refs     = [[NSMutableArray alloc] init];

        res->cmd_buf_last = nil;

        res->pipelines_ext = ggml_metal_pipelines_init();

        return res;
    }
}

void ggml_metal_free(ggml_metal_t ctx) {
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            [ctx->cmd_bufs[i].obj release];
        }
    }

    for (int i = 0; i < (int) ctx->cmd_bufs_ext.count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            [ctx->cmd_bufs_ext[i] release];
        }
    }

    [ctx->cmd_bufs_ext removeAllObjects];
    [ctx->cmd_bufs_ext release];

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
        [ctx->buf_refs release];
    }

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);

        const int n_fusions = ggml_metal_fusion_info_n_fusions(ctx->finfo);
        for (int i = 0; i < n_fusions; i++) {
            const uint64_t count = ggml_metal_fusion_info_count(ctx->finfo, i);
            if (count == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_metal_fusion_info_label(ctx->finfo, i), count);
        }
    }

    Block_release(ctx->encode_async);

    //[ctx->queue release]; // [TAG_QUEUE_PER_BACKEND]

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);
    ggml_metal_device_event_free(ctx->dev, ctx->ev_sync);

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

// EXPERIMENT: GGML_METAL_TIMELINE=1 prints the GPU start and end of every released graph command buffer
// ("TL <label> <start> <end>", seconds), for the GPU idle between and inside the graphs of a whole run
static void ggml_metal_timeline_log(id<MTLCommandBuffer> cb) {
    static int on = -1;
    if (on < 0) on = getenv("GGML_METAL_TIMELINE") != NULL;
    if (!on || cb.label == nil || cb.status != MTLCommandBufferStatusCompleted) {
        return;
    }
    fprintf(stderr, "TL %s %.7f %.7f\n", [cb.label UTF8String], cb.GPUStartTime, cb.GPUEndTime);
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    // EXPERIMENT: GGML_METAL_SYNC_TRACE=<n> prints the caller stack of the first n synchronizes after 200
    {
        static int left = -1;
        static long cnt = 0;
        if (left < 0) {
            left = getenv("GGML_METAL_SYNC_TRACE") ? atoi(getenv("GGML_METAL_SYNC_TRACE")) : 0;
        }
        if (left > 0 && ++cnt > 200) {
            left--;
            void * fr[16];
            const int n = backtrace(fr, 16);
            fprintf(stderr, "SYNC_TRACE ----\n");
            backtrace_symbols_fd(fr, n, 2);
        }
    }
    // wait for any backend operations to finish
    if (ctx->cmd_buf_last) {
        // EXPERIMENT: GGML_METAL_SPIN=1 polls the status instead of sleeping in waitUntilCompleted (the wake-up after a
        // sleep is on the critical path of every decode step); GGML_METAL_GPU_TIME also prints the wake latency
        static int spin = -1;
        if (spin < 0) {
            spin = getenv("GGML_METAL_SPIN") ? atoi(getenv("GGML_METAL_SPIN")) : 0;
        }
        if (spin) {
            while ([ctx->cmd_buf_last status] < MTLCommandBufferStatusCompleted) {
                // busy wait
            }
        } else {
            // EXPERIMENT: GGML_METAL_WAIT_TRACE=<n> prints the caller of the first n waits that block
            static int wt = -2;
            if (wt == -2) wt = getenv("GGML_METAL_WAIT_TRACE") ? atoi(getenv("GGML_METAL_WAIT_TRACE")) : 0;
            if (wt > 0 && [ctx->cmd_buf_last status] < MTLCommandBufferStatusCompleted) {
                wt--;
                void * fr[16];
                const int n = backtrace(fr, 16);
                fprintf(stderr, "WAIT_TRACE ----\n");
                backtrace_symbols_fd(fr, n, 2);
            }
            [ctx->cmd_buf_last waitUntilCompleted];
        }
        {
            static int tl = -1;
            if (tl < 0) tl = getenv("GGML_METAL_TIMELINE") != NULL;
            if (tl) {
                fprintf(stderr, "TW %.7f\n", ggml_metal_host_now());
            }
        }
        static int timing = -1;
        if (timing < 0) {
            timing = getenv("GGML_METAL_GPU_TIME") != NULL;
        }
        if (timing && [ctx->cmd_buf_last status] == MTLCommandBufferStatusCompleted) {
            static mach_timebase_info_data_t tb;
            if (tb.denom == 0) {
                mach_timebase_info(&tb);
            }
            const double now = ggml_metal_host_now();
            g_host_wake = now;
            static double acc = 0;
            static long   n   = 0;
            acc += now - ctx->cmd_buf_last.GPUEndTime;
            if (++n % 256 == 0) {
                fprintf(stderr, "GPU_WAKE host return after GPU end: %.3f ms (n=%ld, spin=%d)\n", 1e3*acc/n, n, spin);
            }
        }
        ctx->cmd_buf_last = nil;
    }

    // check status of all command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, cb_idx, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }
                ctx->has_error = true;
                return;
            }
        }
    }

    // release any completed extra command buffers
    if (ctx->cmd_bufs_ext.count > 0) {
        // EXPERIMENT: GGML_METAL_GPU_TIME=1 sums the GPU time of the chunked command buffers per synchronize
        static int gpu_time = -1;
        if (gpu_time < 0) gpu_time = getenv("GGML_METAL_GPU_TIME") != NULL;
        static double t_busy = 0, t_span = 0, t_gap = 0; static long n_sync = 0, n_cbs = 0;
        static double t_par[2] = {0, 0}; static long n_par[2] = {0, 0};
        if (gpu_time) {
            double first = 0, last = 0, prev_end = 0;
            for (size_t i = 0; i < ctx->cmd_bufs_ext.count; ++i) {
                id<MTLCommandBuffer> cb = ctx->cmd_bufs_ext[i];
                if (i == 0) first = cb.GPUStartTime;
                if (i > 0 && cb.GPUStartTime > prev_end) t_gap += cb.GPUStartTime - prev_end;
                t_busy += cb.GPUEndTime - cb.GPUStartTime;
                prev_end = cb.GPUEndTime;
                last = cb.GPUEndTime;
            }
            t_span += last - first; n_sync++; n_cbs += ctx->cmd_bufs_ext.count;
            {
                // host turnaround (wake -> first commit) and launch latency (first commit -> GPU start)
                static double t_turn = 0, t_launch = 0; static long n_tl = 0;
                static double wake_prev = 0;
                if (wake_prev > 0 && g_host_first_commit > wake_prev) {
                    t_turn += g_host_first_commit - wake_prev; t_launch += first - g_host_first_commit; n_tl++;
                    if (n_tl % 256 == 0) {
                        fprintf(stderr, "GPU_HOST turnaround wake->commit %.3f ms, launch commit->GPU start %.3f ms (n=%ld)\n", 1e3*t_turn/n_tl, 1e3*t_launch/n_tl, n_tl);
                    }
                }
                wake_prev = g_host_wake;
            }
            {
                // GPU idle before this graph, by (previous graph size -> this graph size)
                static double graph_end_prev = 0; static int prev_nodes = 0;
                static int tk[64][2]; static double tt[64]; static long tc[64]; static int tn = 0;
                if (graph_end_prev > 0 && first > graph_end_prev) {
                    int k = 0;
                    for (; k < tn && !(tk[k][0] == prev_nodes && tk[k][1] == ggml_metal_experiment_last_nodes); ++k) {}
                    if (k == tn && tn < 64) { tk[tn][0] = prev_nodes; tk[tn][1] = ggml_metal_experiment_last_nodes; tt[tn] = 0; tc[tn] = 0; tn++; }
                    if (k < 64) { tt[k] += first - graph_end_prev; tc[k]++; }
                }
                graph_end_prev = last; prev_nodes = ggml_metal_experiment_last_nodes;
                if (n_sync % 256 == 0) {
                    for (int j = 0; j < tn; ++j) {
                        if (tc[j] > 8) fprintf(stderr, "GPU_IDLE %d -> %d n=%ld gap=%.3f ms\n", tk[j][0], tk[j][1], tc[j], 1e3*tt[j]/tc[j]);
                    }
                }
            }
            {
                // per graph size: [n_nodes] -> (count, span)
                static int    hk[64]; static double ht[64]; static long hc[64]; static int hn = 0;
                int k = 0;
                // keyed by graph size and parity (the in-process A/B switches act on odd graph computes)
                const int key = 2*ggml_metal_experiment_last_nodes + (ggml_metal_experiment_step & 1);
                for (; k < hn && hk[k] != key; ++k) {}
                if (k == hn && hn < 64) { hk[hn] = key; ht[hn] = 0; hc[hn] = 0; hn++; }
                if (k < 64) { ht[k] += last - first; hc[k]++; }
                if (n_sync % 256 == 0) {
                    for (int j = 0; j < hn; ++j) {
                        if (hc[j] > 8) fprintf(stderr, "GPU_TIME_G nodes=%d %s n=%ld span=%.3f ms\n", hk[j]/2, (hk[j] & 1) ? "odd" : "even", hc[j], 1e3*ht[j]/hc[j]);
                    }
                }
            }
            if (n_sync > 16) { t_par[ggml_metal_experiment_step & 1] += last - first; n_par[ggml_metal_experiment_step & 1]++; }
            if (n_sync % 64 == 0) {
                fprintf(stderr, "GPU_TIME syncs=%ld cbs/sync=%.1f span=%.3f ms busy=%.3f ms gaps=%.3f ms per sync\n",
                        n_sync, (double) n_cbs/n_sync, 1e3*t_span/n_sync, 1e3*t_busy/n_sync, 1e3*t_gap/n_sync);
                if (n_par[0] && n_par[1]) {
                    fprintf(stderr, "GPU_TIME even=%.4f ms odd=%.4f ms odd-even=%.4f ms (n=%ld/%ld)\n", 1e3*t_par[0]/n_par[0], 1e3*t_par[1]/n_par[1],
                            1e3*(t_par[1]/n_par[1] - t_par[0]/n_par[0]), n_par[0], n_par[1]);
                }
            }
        }
        for (size_t i = 0; i < ctx->cmd_bufs_ext.count; ++i) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, (int) i, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }

                // release this and all remaining command buffers before returning
                for (size_t j = i; j < ctx->cmd_bufs_ext.count; ++j) {
                    [ctx->cmd_bufs_ext[j] release];
                }
                [ctx->cmd_bufs_ext removeAllObjects];

                ctx->has_error = true;
                return;
            }

            ggml_metal_timeline_log(cmd_buf);
            [cmd_buf release];
        }

        [ctx->cmd_bufs_ext removeAllObjects];
    }

    ggml_metal_op_profile_collect();
    {
        static long n = 0;
        if (getenv("GGML_METAL_OP_PROFILE") && ++n % 64 == 0) {
            ggml_metal_op_profile_print();
        }
    }

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
    }
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    // nothing to copy (an empty input, or a kept input with no changed bytes): Metal makes no buffer of length 0
    if (size == 0) {
        return;
    }

    @autoreleasepool {
        // wrap the source data into a Metal buffer
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
        if (bid_dst.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_dst.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:buf_src
                   sourceOffset:0
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs addObject:buf_src];
        [buf_src release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (size == 0) {
        return;
    }

    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:data
                                                          length:size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
        if (bid_src.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_src.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:buf_dst
              destinationOffset:0
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs addObject:buf_dst];
        [buf_dst release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        id<MTLCommandQueue> dst_queue = ggml_metal_device_get_queue(ctx_dst->dev);
        id<MTLCommandBuffer> sync_cmd_buf = [dst_queue commandBuffer];

        ggml_metal_event_encode_signal(ctx_dst->ev_sync, sync_cmd_buf);

        [sync_cmd_buf commit];

        [ctx_dst->cmd_bufs_ext addObject:sync_cmd_buf];
        ctx_dst->cmd_buf_last = sync_cmd_buf;

        [sync_cmd_buf retain];

        // queue the copy operation into the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx_src->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        ggml_metal_event_encode_wait(ctx_dst->ev_sync, cmd_buf);
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:ggml_nbytes(src)];

        [encoder endEncoding];

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

        [cmd_buf commit];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx_src->cmd_bufs_ext addObject:cmd_buf];
        ctx_src->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    if (gf->n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

    // number of nodes encoded by the main thread (empirically determined)
    const int n_main = MAX(64, 0.1*gf->n_nodes);

    // number of threads in addition to the main thread
    const int n_cb = ctx->n_cb;

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_main nodes are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    {
        extern int ggml_metal_stat_dispatch[3];
        extern int ggml_metal_stat_barrier;
        static int stats = -1;
        if (stats < 0) stats = getenv("GGML_METAL_GRAPH_STATS") != NULL;
        if (stats && ggml_metal_experiment_step > 0) {
            fprintf(stderr, "GRAPH_STATS nodes=%d dispatches=%d (<8k thr %d, <32k %d, more %d) barriers=%d\n", ggml_metal_experiment_last_nodes,
                    ggml_metal_stat_dispatch[0] + ggml_metal_stat_dispatch[1] + ggml_metal_stat_dispatch[2],
                    ggml_metal_stat_dispatch[0], ggml_metal_stat_dispatch[1], ggml_metal_stat_dispatch[2], ggml_metal_stat_barrier);
        }
        ggml_metal_stat_dispatch[0] = ggml_metal_stat_dispatch[1] = ggml_metal_stat_dispatch[2] = 0;
        ggml_metal_stat_barrier = 0;
    }
    ggml_metal_experiment_step++;
    ggml_metal_experiment_last_nodes = gf->n_nodes;
    {
        // EXPERIMENT: GGML_METAL_GRAPH_TRACE=<n_nodes> prints the caller stack of a few computes of graphs of that size
        static int want = -2, left = 6;
        if (want == -2) {
            want = getenv("GGML_METAL_GRAPH_TRACE") ? atoi(getenv("GGML_METAL_GRAPH_TRACE")) : -1;
        }
        if (want == gf->n_nodes && left > 0) {
            left--;
            void * fr[14];
            const int n = backtrace(fr, 14);
            fprintf(stderr, "GRAPH_TRACE ----\n");
            backtrace_symbols_fd(fr, n, 2);
        }
    }

    // release the leading command buffers that already completed: without a synchronize between graphs (pipelined
    // decode queues the next step before waiting) they would otherwise pile up
    {
        size_t n_done = 0;
        while (n_done < ctx->cmd_bufs_ext.count && [(id<MTLCommandBuffer>) ctx->cmd_bufs_ext[n_done] status] == MTLCommandBufferStatusCompleted) {
            n_done++;
        }
        if (n_done > 0 && n_done < ctx->cmd_bufs_ext.count) {
            for (size_t i = 0; i < n_done; ++i) {
                ggml_metal_timeline_log(ctx->cmd_bufs_ext[i]);
                [ctx->cmd_bufs_ext[i] release];
            }
            [ctx->cmd_bufs_ext removeObjectsInRange:NSMakeRange(0, n_done)];
        }
    }
    {
        // EXPERIMENT: GGML_METAL_DUMP_NODES=<n> prints the nodes of the first graph with n nodes
        static int dump = -2;
        if (dump == -2) {
            dump = getenv("GGML_METAL_DUMP_NODES") ? atoi(getenv("GGML_METAL_DUMP_NODES")) : -1;
        }
        if (dump == gf->n_nodes) {
            for (int i = 0; i < gf->n_nodes; ++i) {
                const struct ggml_tensor * t = gf->nodes[i];
                fprintf(stderr, "DUMP %4d %-14s %-40s [%lld %lld %lld] src0 %s [%lld %lld]\n", i, ggml_op_desc(t), t->name,
                        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2],
                        t->src[0] ? ggml_type_name(t->src[0]->type) : "-", t->src[0] ? (long long) t->src[0]->ne[0] : 0LL, t->src[0] ? (long long) t->src[0]->ne[1] : 0LL);
            }
            dump = -1;
        }
    }

    @autoreleasepool {
        ctx->gf = gf;

        // the main thread encodes [0, cb_start[0]) and the extra command buffer i encodes [cb_start[i], cb_start[i + 1])
        // a fusion cannot span two command buffers, so each boundary moves to the end of the fusable group it falls
        // into and the encoders fuse the same nodes as with a single command buffer
        {
            const int n_rest   = gf->n_nodes - MIN(n_main, gf->n_nodes);
            const int n_per_cb = n_cb > 0 ? (n_rest + n_cb - 1) / n_cb : 0;

            int i = 0;
            for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
                const int target = MIN(n_main + cb_idx*n_per_cb, gf->n_nodes);
                while (i < target) {
                    i += ggml_metal_fusion_max(gf, i);
                }
                ctx->cb_start[cb_idx] = MIN(i, gf->n_nodes);
            }
            ctx->cb_start[n_cb] = gf->n_nodes;
        }

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                // create capture scope
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                const bool ok = [[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error];

                [descriptor release];

                if (!ok) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s' (did you set METAL_CAPTURE_ENABLED=1 ?)\n", __func__, [[error localizedDescription] UTF8String]);
                    [ctx->capture_scope release];
                    ctx->capture_scope = nil;
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // short-hand
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // with one command buffer thread (the default), encode the graph in chunks and commit each chunk as soon as it
        // is encoded, so the GPU runs a chunk while the next one is encoded. the path below lets the GPU wait while the
        // last 90% of the nodes are encoded. the abort callback and the capture keep the path below
        if (n_cb == 1 && ctx->abort_callback == NULL && !use_capture) {
            // EXPERIMENT: GGML_METAL_CHUNK=<n> nodes per command buffer, GGML_METAL_CHUNK0=<n> for the first one
            static int chunk_env = -1, chunk0_env = -1;
            if (chunk_env < 0) {
                chunk_env  = getenv("GGML_METAL_CHUNK")  ? atoi(getenv("GGML_METAL_CHUNK"))  : 256;
                // a small first command buffer: the GPU starts after 16 nodes are encoded instead of 256, which takes
                // ~0.08 ms off the idle gap between two decode steps
                chunk0_env = getenv("GGML_METAL_CHUNK0") ? atoi(getenv("GGML_METAL_CHUNK0")) : 16;
            }
            for (int i0 = 0; i0 < gf->n_nodes; ) {
                const int n_nodes_chunk = i0 == 0 ? chunk0_env : chunk_env;

                // a fusion cannot span two command buffers, so a chunk ends at the end of a fusable group
                int i1 = i0;
                while (i1 < MIN(i0 + n_nodes_chunk, gf->n_nodes)) {
                    i1 += ggml_metal_fusion_max(gf, i1);
                }
                i1 = MIN(i1, gf->n_nodes);

                id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];
                [cmd_buf enqueue];
                cmd_buf.label = [NSString stringWithFormat:@"g%d", gf->n_nodes];

                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,
                        ctx->use_concurrency, false, ctx->debug_graph);

                for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
                    const int res = ggml_metal_op_encode(ctx_op, idx);
                    if (res == 0) {
                        break;
                    }

                    idx += res - 1;
                }

                ggml_metal_op_free(ctx_op);

                if (i0 == 0) {
                    g_host_first_commit = ggml_metal_host_now();
                    static int tl = -1;
                    if (tl < 0) tl = getenv("GGML_METAL_TIMELINE") != NULL;
                    if (tl) {
                        fprintf(stderr, "TC g%d %.7f\n", gf->n_nodes, g_host_first_commit);
                    }
                }
                [cmd_buf commit];

                // checked and released by ggml_metal_synchronize
                [ctx->cmd_bufs_ext addObject:cmd_buf];

                ctx->cmd_buf_last = cmd_buf;

                i0 = i1;
            }

            return GGML_STATUS_SUCCESS;
        }

        // the main thread commits the first few commands immediately
        // cmd_buf[n_cb]
        {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[n_cb].obj) {
                [ctx->cmd_bufs[n_cb].obj release];
            }
            ctx->cmd_bufs[n_cb].obj = cmd_buf;

            [cmd_buf enqueue];

            ctx->encode_async(n_cb);
        }

        // remember the command buffer for the next iteration
        ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;

        // prepare the rest of the command buffers asynchronously (optional)
        // cmd_buf[0.. n_cb)
        for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[cb_idx].obj) {
                [ctx->cmd_bufs[cb_idx].obj release];
            }
            ctx->cmd_bufs[cb_idx].obj = cmd_buf;

            // always enqueue the first two command buffers
            // enqueue all of the command buffers if we don't need to abort
            if (cb_idx < 2 || ctx->abort_callback == NULL) {
                [cmd_buf enqueue];

                // update the pointer to the last queued command buffer
                // this is needed to implement synchronize()
                ctx->cmd_buf_last = cmd_buf;
            }
        }

        dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);

        // for debugging: block until graph is computed
        //[ctx->cmd_buf_last waitUntilCompleted];

        // enter here only when capturing in order to wait for all computation to finish
        // otherwise, we leave the graph to compute asynchronously
        if (use_capture && ctx->capture_started) {
            enum ggml_status res = GGML_STATUS_SUCCESS;

            // wait for completion and check status of each command buffer
            // needed to detect if the device ran out-of-memory for example (#1881)
            {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[n_cb].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, n_cb, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    res = GGML_STATUS_FAILED;
                }
            }

            for (int i = 0; i < n_cb && res == GGML_STATUS_SUCCESS; ++i) {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[i].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, i, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }
                    res = GGML_STATUS_FAILED;
                    break;
                }

                id<MTLCommandBuffer> next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : nil);
                if (!next_buffer) {
                    continue;
                }

                const bool next_queued = ([next_buffer status] != MTLCommandBufferStatusNotEnqueued);
                if (next_queued) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted", __func__, i);
                    res = GGML_STATUS_ABORTED;
                    break;
                }

                [next_buffer commit];
            }

            [ctx->capture_scope endScope];
            [[MTLCaptureManager sharedCaptureManager] stopCapture];

            [ctx->capture_scope release];
            ctx->capture_scope = nil;

            ctx->capture_started = false;

            if (res != GGML_STATUS_SUCCESS) {
                return res;
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    //const int64_t t_start = ggml_time_us();

    if (ctx->use_graph_optimize) {
        ggml_graph_optimize(gf);
    }

    //printf("%s: graph optimize took %.3f ms\n", __func__, (ggml_time_us() - t_start) / 1000.0);
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_signal(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    // a command buffer that only waits still costs a hand-off on the device
    if (ggml_metal_event_on_queue_of(ev, ctx->dev)) {
        return;
    }

    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_wait(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    // when fusion stats are collected the graph must be encoded by a single thread so the
    // counters are race-free; override whatever the caller requested
    if (ggml_metal_fusion_info_stats(ctx->finfo)) {
        n_cb = 0;
    }

    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    ctx->encode_async = Block_copy(^(size_t iter) {
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        int idx_start = 0;
        int idx_end   = ctx->cb_start[0];

        if (cb_idx < n_cb_l) {
            idx_start = ctx->cb_start[cb_idx];
            idx_end   = ctx->cb_start[cb_idx + 1];
        }

        id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;

        ggml_metal_op_t ctx_op = ggml_metal_op_init(
            ctx->dev,
            cmd_buf,
            ctx->gf,
            ctx->finfo,
            idx_start,
            idx_end,
            ctx->use_concurrency,
            ctx->capture_compute == 0,
            ctx->debug_graph);

        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) {
                break;
            }

            idx += res - 1;
        }

        ggml_metal_op_free(ctx_op);

        if (cb_idx < 2 || ctx->abort_callback == NULL) {
            [cmd_buf commit];
        }
    });
}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}
