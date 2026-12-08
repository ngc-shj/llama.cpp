//
// test-state-lifetime - a background state copy (LLAMA_STATE_SEQ_FLAGS_ASYNC) must not write into a buffer after it was
// handed back, nor read cells after they were cleared, nor move the tokens decoded while it runs to other cells. The
// copies are held at the hook of a LLAMA_STATE_TEST_HOOKS build, so every case is decided by order, not by timing:
//
//   test-state-lifetime -m model.gguf
//

#include "common.h"
#include "llama.h"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern "C" LLAMA_API void llama_test_set_state_copy_hook(void (*hook)());
extern "C" LLAMA_API void llama_test_set_state_stage_fail(bool fail);
extern "C" LLAMA_API int  llama_test_state_stage_large(const llama_context * ctx);
extern "C" LLAMA_API size_t llama_test_state_stage_large_used(const llama_context * ctx);

static std::mutex              g_mutex;
static std::condition_variable g_cv;
static bool                    g_released = true;

// called by every background state copy before it reads anything
static void hold_copy() {
    std::unique_lock<std::mutex> lock(g_mutex);
    g_cv.wait(lock, [] { return g_released; });
}

static void hold() {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_released = false;
}

static void release() {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_released = true;
    }
    g_cv.notify_all();
}

// the copies stay held until well after the caller's next steps: an implementation that waits for them proceeds once
// they are released, one that does not runs those steps first
static std::thread release_later() {
    return std::thread([] {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        release();
    });
}

static const uint8_t CANARY = 0xA5;

static bool is_canary(const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != CANARY) {
            return false;
        }
    }
    return true;
}

static const llama_state_seq_flags FLAGS_SYNC  = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
static const llama_state_seq_flags FLAGS_ASYNC = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ASYNC;

static bool decode_prompt(llama_context * ctx, const llama_vocab * vocab, int n_tokens) {
    std::string text;
    while ((int) text.size() < 8*n_tokens) {
        text += "The quick brown fox jumps over the lazy dog while the river runs past the old mill. ";
    }
    std::vector<llama_token> tokens = common_tokenize(vocab, text, true, false);
    tokens.resize(n_tokens);
    llama_memory_clear(llama_get_memory(ctx), true);
    return llama_decode(ctx, llama_batch_get_one(tokens.data(), (int32_t) tokens.size())) == 0;
}

// a save that fails after it collected KV reads must not write into the buffer it returned 0 for
static bool test_failed_save(llama_context * ctx) {
    const size_t need = llama_state_seq_get_size_ext(ctx, 0, FLAGS_ASYNC);
    std::vector<uint8_t> dst(need - 1);

    hold();
    std::thread rel = release_later();
    const size_t n = llama_state_seq_get_data_ext(ctx, dst.data(), dst.size(), 0, FLAGS_ASYNC);
    std::memset(dst.data(), CANARY, dst.size());
    rel.join();
    llama_state_seq_wait(ctx);

    const bool ok = n == 0 && is_canary(dst.data(), dst.size());
    printf("failed save (%zu of %zu bytes): returned %zu, buffer %s -> %s\n", dst.size(), need, n,
            is_canary(dst.data(), dst.size()) ? "untouched" : "WRITTEN AFTER RETURN", ok ? "PASS" : "FAIL");
    return ok;
}

// clearing the memory data while a save still reads it must not change what the save returns
static bool test_clear_during_save(llama_context * ctx) {
    const size_t need = llama_state_seq_get_size_ext(ctx, 0, FLAGS_SYNC);
    std::vector<uint8_t> ref(need), dst(need);
    const size_t n_ref = llama_state_seq_get_data_ext(ctx, ref.data(), ref.size(), 0, FLAGS_SYNC);

    hold();
    std::thread rel = release_later();
    const size_t n = llama_state_seq_get_data_ext(ctx, dst.data(), dst.size(), 0, FLAGS_ASYNC);
    llama_memory_clear(llama_get_memory(ctx), true);
    rel.join();
    llama_state_seq_wait(ctx);

    const bool same = n == n_ref && std::memcmp(ref.data(), dst.data(), n_ref) == 0;
    printf("clear during save (%zu bytes): %s -> %s\n", n_ref, same ? "same as a synchronous save" : "DIFFERS", same ? "PASS" : "FAIL");
    return same;
}

// a checkpoint buffer dropped while its copy runs (prompt clear, restore, context shift, LoRA change, ...) goes back to
// the state allocator of common, which may hand the same block to the next checkpoint
static bool test_dropped_checkpoint(llama_context * ctx) {
    const size_t need = llama_state_seq_get_size_ext(ctx, 0, FLAGS_ASYNC);

    hold();
    std::thread rel = release_later();
    const uint8_t * first = nullptr;
    {
        common_state_data dst(need);
        first = dst.data();
        llama_state_seq_get_data_ext(ctx, dst.data(), dst.size(), 0, FLAGS_ASYNC);
    }
    common_state_data next(need);
    std::memset(next.data(), CANARY, next.size());
    rel.join();
    llama_state_seq_wait(ctx);

    const bool ok = is_canary(next.data(), next.size());
    printf("dropped checkpoint (%zu bytes, block %s): next checkpoint %s -> %s\n", need,
            next.data() == first ? "reused" : "not reused", ok ? "untouched" : "OVERWRITTEN", ok ? "PASS" : "FAIL");
    return ok;
}

// a save whose device staging fails (an allocation that fails) reads at once: the same bytes as a synchronous save, and
// nothing left for the background
static bool test_stage_failure(llama_context * ctx) {
    const size_t need = llama_state_seq_get_size_ext(ctx, 0, FLAGS_SYNC);
    std::vector<uint8_t> ref(need), dst(need);
    const size_t n_ref = llama_state_seq_get_data_ext(ctx, ref.data(), ref.size(), 0, FLAGS_SYNC);

    llama_test_set_state_stage_fail(true);
    hold();
    const size_t n = llama_state_seq_get_data_ext(ctx, dst.data(), dst.size(), 0, FLAGS_ASYNC);
    // a copy still held would keep the buffer: compare before letting any go
    const bool same = n == n_ref && std::memcmp(ref.data(), dst.data(), n_ref) == 0;
    release();
    llama_state_seq_wait(ctx);
    llama_test_set_state_stage_fail(false);

    printf("staging fails (%zu bytes): %s -> %s\n", n_ref, same ? "same as a synchronous save" : "DIFFERS", same ? "PASS" : "FAIL");
    return same;
}

// saves back to back keep one device staging buffer over 64 MiB, also after smaller saves made more slots: small saves
// while copies are held, then two large ones while the first is still held
static bool test_one_large_slot(llama_context * ctx, const llama_vocab * vocab) {
    std::vector<std::vector<uint8_t>> dst;
    bool ok = decode_prompt(ctx, vocab, 64);
    hold();
    for (size_t i = 0; ok && i < 2; ++i) {
        dst.emplace_back(llama_state_seq_get_size_ext(ctx, 0, FLAGS_ASYNC));
        ok = llama_state_seq_get_data_ext(ctx, dst.back().data(), dst.back().size(), 0, FLAGS_ASYNC) > 0;
    }
    release();
    llama_state_seq_wait(ctx);

    int large_max = 0;
    ok = ok && decode_prompt(ctx, vocab, 1000);
    hold();
    std::thread rel = release_later();
    for (size_t i = 0; ok && i < 2; ++i) {
        dst.emplace_back(llama_state_seq_get_size_ext(ctx, 0, FLAGS_ASYNC));
        ok = llama_state_seq_get_data_ext(ctx, dst.back().data(), dst.back().size(), 0, FLAGS_ASYNC) > 0;
        large_max = std::max(large_max, llama_test_state_stage_large(ctx));
    }
    rel.join();
    llama_state_seq_wait(ctx);

    ok = ok && large_max == 1;
    printf("staging buffers over 64 MiB after small and large saves: at most %d -> %s\n", large_max, ok ? "PASS" : "FAIL");
    return ok;
}

// with every slot busy, a small save takes the slot of a copy on a small slot, not the large one: a large save of one
// sequence, then small saves of a short one, all held
static bool test_small_waits_small(llama_model * model, const llama_vocab * vocab) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 4096;
    cparams.n_batch   = 1024;
    cparams.n_ubatch  = 512;
    cparams.n_seq_max = 2;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to create the context\n");
        return false;
    }
    bool ok = decode_prompt(ctx, vocab, 1000);
    {
        std::vector<llama_token> tokens = common_tokenize(vocab, "The quick brown fox jumps over the lazy dog.", true, false);
        llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
        for (size_t i = 0; i < tokens.size(); ++i) {
            batch.token[i]     = tokens[i];
            batch.pos[i]       = (llama_pos) i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 1;
            batch.logits[i]    = i + 1 == tokens.size();
        }
        batch.n_tokens = (int32_t) tokens.size();
        ok = ok && llama_decode(ctx, batch) == 0;
        llama_batch_free(batch);
    }
    // the sizes first: asking for one waits for the copies in flight
    const size_t size_large = llama_state_seq_get_size_ext(ctx, 0, FLAGS_ASYNC);
    const size_t size_small = llama_state_seq_get_size_ext(ctx, 1, FLAGS_ASYNC);
    std::vector<std::vector<uint8_t>> dst;
    auto save = [&](llama_seq_id seq_id) {
        dst.emplace_back(seq_id == 0 ? size_large : size_small);
        return llama_state_seq_get_data_ext(ctx, dst.back().data(), dst.back().size(), seq_id, FLAGS_ASYNC) > 0;
    };
    hold();
    std::thread rel = release_later();
    ok = ok && save(0);
    const size_t size_large_staged = llama_test_state_stage_large_used(ctx);
    ok = ok && size_large_staged > (64u << 20);
    for (int i = 0; ok && i < 3; ++i) {
        ok = save(1);
    }
    // the large slot still holds the large copy, not the last small one
    const bool large_busy = llama_test_state_stage_large_used(ctx) == size_large_staged;
    rel.join();
    llama_state_seq_wait(ctx);
    llama_free(ctx);

    printf("small save with every slot busy: saves %s, large slot %s -> %s\n", ok ? "made" : "FAILED",
            large_busy ? "kept for the large copy" : "TAKEN BY A SMALL ONE", ok && large_busy ? "PASS" : "FAIL");
    return ok && large_busy;
}

// the tokens that follow a save land in the same cells whether or not the save still reads in the background, as other
// cells would change the order the attention sums in, and with it the logits. The sliding-window cache is a ring with
// room to spare (window + ubatch), so the cells the save read come up for reuse while other cells are still free; they
// are copied on the device when the save is made (a full-attention cell the copy pins would hold the batch instead).
static bool test_placement_during_save(llama_model * model, const llama_vocab * vocab) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx    = 8192;
    cparams.n_batch  = 2048;
    cparams.n_ubatch = 2048;
    cparams.swa_full = false;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to create the context\n");
        return false;
    }

    const int n_prompt = 4000;
    const int n_more   = 3072;
    const int n_step   = 256;
    const int n_vocab  = llama_vocab_n_tokens(vocab);

    std::string text;
    while ((int) text.size() < 8*(n_prompt + n_more)) {
        text += "A lamp on the desk lit the pages of the ledger as the clerk counted the coins twice before closing. ";
    }
    std::vector<llama_token> tokens = common_tokenize(vocab, text, true, false);
    tokens.resize(n_prompt + n_more);

    auto run = [&](bool async, std::vector<float> & logits) {
        llama_memory_clear(llama_get_memory(ctx), true);
        bool ok = true;
        for (int i = 0; ok && i < n_prompt; i += 2048) {
            ok = llama_decode(ctx, llama_batch_get_one(tokens.data() + i, std::min(2048, n_prompt - i))) == 0;
        }
        std::vector<uint8_t> dst(llama_state_seq_get_size_ext(ctx, 0, FLAGS_SYNC));
        std::thread rel;
        if (async) {
            // held for longer than the batches below take without waiting
            hold();
            rel = std::thread([] {
                std::this_thread::sleep_for(std::chrono::milliseconds(3000));
                release();
            });
        }
        ok = ok && llama_state_seq_get_data_ext(ctx, dst.data(), dst.size(), 0, async ? FLAGS_ASYNC : FLAGS_SYNC) > 0;
        for (int i = n_prompt; ok && i < n_prompt + n_more; i += n_step) {
            ok = llama_decode(ctx, llama_batch_get_one(tokens.data() + i, n_step)) == 0;
            if (ok) {
                const float * l = llama_get_logits_ith(ctx, -1);
                logits.insert(logits.end(), l, l + n_vocab);
            }
        }
        if (async) {
            rel.join();
            llama_state_seq_wait(ctx);
        }
        return ok;
    };

    std::vector<float> ref, got;
    const bool ran = run(false, ref) && run(true, got);
    const bool same = ran && ref.size() == got.size() && std::memcmp(ref.data(), got.data(), ref.size()*sizeof(float)) == 0;
    printf("placement during save (%d + %d tokens): logits %s -> %s\n", n_prompt, n_more,
            !ran ? "NOT COMPUTED" : same ? "same as after a synchronous save" : "DIFFER", same ? "PASS" : "FAIL");

    llama_free(ctx);
    return same;
}

int main(int argc, char ** argv) {
    std::string model_path;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "-m") == 0) {
            model_path = argv[i + 1];
        }
    }
    if (model_path.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf\n", argv[0]);
        return 2;
    }

    llama_backend_init();
    llama_test_set_state_copy_hook(hold_copy);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", model_path.c_str());
        return 2;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 4096;
    cparams.n_batch = 1024;
    cparams.n_ubatch = 512;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to create the context\n");
        return 2;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // enough cells that a checkpoint is a pooled block of the state allocator (16 MiB and up)
    const int n_tokens = 1000;
    bool ok = true;
    ok &= decode_prompt(ctx, vocab, n_tokens) && test_failed_save(ctx);
    ok &= decode_prompt(ctx, vocab, n_tokens) && test_clear_during_save(ctx);
    ok &= decode_prompt(ctx, vocab, n_tokens) && test_dropped_checkpoint(ctx);
    ok &= decode_prompt(ctx, vocab, n_tokens) && test_stage_failure(ctx);
    ok &= test_one_large_slot(ctx, vocab);

    llama_free(ctx);
    ok &= test_small_waits_small(model, vocab);
    ok &= test_placement_during_save(model, vocab);
    llama_model_free(model);
    llama_backend_free();

    printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
