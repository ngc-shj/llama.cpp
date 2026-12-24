// flash attention that takes its causal mask from positions (ggml_flash_attn_ext_set_mask_positions) against the same
// node with the mask of ggml_kq_mask_pos: a device that supports the node must give the same bits, the CPU must refuse it

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct mask_pos_case {
    int64_t n_kv;     // cells of the K/V cache
    int64_t n_q;      // tokens of the batch
    int64_t n_past;   // tokens in the cache before the batch
    int32_t win;      // attention window, 0 for none
    bool    shuffled; // the cells hold the positions in a random order, the empty ones among them
    int64_t n_head_kv = 2;
    int64_t gqa       = 16;
    int64_t hs        = 128;
};

enum test_result { TEST_OK, TEST_FAIL, TEST_SKIP };

static void set_f32(ggml_tensor * t, std::mt19937 & gen) {
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    std::vector<float> f(ggml_nelements(t));
    for (float & x : f) {
        x = dis(gen);
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
        return;
    }
    std::vector<ggml_fp16_t> h(f.size());
    ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
    ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
}

static test_result run_case(ggml_backend_dev_t dev, const mask_pos_case & c) {
    ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*32 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * q   = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, c.hs, c.n_q, c.n_head_kv*c.gqa, 1);
    ggml_tensor * k   = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, c.hs, c.n_kv, c.n_head_kv, 1);
    ggml_tensor * v   = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, c.hs, c.n_kv, c.n_head_kv, 1);
    ggml_tensor * pos = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, c.n_kv + c.n_q + 1, 1);
    for (ggml_tensor * t : { q, k, v, pos }) {
        ggml_set_input(t);
    }

    ggml_tensor * mask = ggml_kq_mask_pos(ctx.get(), pos, GGML_TYPE_F16, c.n_kv);

    const float scale = 1.0f/sqrtf(float(c.hs));
    ggml_tensor * out_mask = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_tensor * out_pos  = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_mask_positions(ctx.get(), out_pos, pos, nullptr);
    ggml_set_output(out_mask);
    ggml_set_output(out_pos);

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out_mask);
    ggml_build_forward_expand(gf, out_pos);

    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        // nothing but the positions tells the node from one with a mask, and the CPU does not read them
        return ggml_backend_dev_supports_op(dev, out_pos) ? TEST_FAIL : TEST_OK;
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (!ggml_backend_dev_supports_op(dev, ggml_graph_node(gf, i))) {
            return TEST_SKIP;
        }
    }

    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    GGML_ASSERT(backend);
    ggml_gallocr_ptr galloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), gf));

    std::mt19937 gen(0x5EED + c.n_kv + 31*c.n_q + 7*c.win);
    set_f32(q, gen);
    set_f32(k, gen);
    set_f32(v, gen);

    // the batch is in the cache already: positions 0 .. n_past + n_q - 1, the other cells are empty
    std::vector<int32_t> p(c.n_kv + c.n_q + 1, INT32_MAX);
    for (int64_t i = 0; i < c.n_past + c.n_q; ++i) {
        p[i] = int32_t(i);
    }
    if (c.shuffled) {
        std::shuffle(p.begin(), p.begin() + c.n_kv, gen);
    }
    for (int64_t j = 0; j < c.n_q; ++j) {
        p[c.n_kv + j] = int32_t(c.n_past + j);
    }
    p[c.n_kv + c.n_q] = c.win;
    ggml_backend_tensor_set(pos, p.data(), 0, ggml_nbytes(pos));

    if (ggml_backend_graph_compute(backend.get(), gf) != GGML_STATUS_SUCCESS) {
        return TEST_FAIL;
    }

    std::vector<uint8_t> res_mask(ggml_nbytes(out_mask));
    std::vector<uint8_t> res_pos(ggml_nbytes(out_pos));
    ggml_backend_tensor_get(out_mask, res_mask.data(), 0, res_mask.size());
    ggml_backend_tensor_get(out_pos,  res_pos.data(),  0, res_pos.size());

    // a result of zeros or NaN would compare equal for the wrong reason
    const float * f = (const float *) res_mask.data();
    bool finite = true, nonzero = false;
    for (size_t i = 0; i < res_mask.size()/sizeof(float); ++i) {
        finite  = finite && std::isfinite(f[i]);
        nonzero = nonzero || f[i] != 0.0f;
    }

    return finite && nonzero && res_mask == res_pos ? TEST_OK : TEST_FAIL;
}

int main() {
    ggml_backend_load_all();

    const std::vector<mask_pos_case> cases = {
        // n_kv, n_q, n_past, win, shuffled
        {   256,    1,     0,    0, false },
        {   256,    1,   200,    0, false },
        {   512,    7,   300,    0, false },
        {   512,    8,   300,   64, true  },
        {  1024,   65,   700,    0, true  },
        {  1024,  512,     0,    0, false },
        {  1024,  512,   512,    0, false },
        {  2304,  512,  1700,    0, true  },
        {  4096,  512,  3000, 2048, false },
        {  4096,  512,  3500, 2048, true  },
        {  4096,  512,  3500,  300, false },
        // enough tokens for the scan that bounds the cells a batch reads
        {  8192, 1024,  1000,    0, false },
        {  8192, 1024,  5000, 2048, false },
        {  8192, 2048,  3000, 2048, true  },
        // other head layouts
        {  1024,  512,   400,    0, false, 8, 1, 64  },
        {  1024,   32,   400,  128, true,  4, 3, 128 },
    };

    int n_fail = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);

        int n_ok = 0, n_skip = 0;
        for (const mask_pos_case & c : cases) {
            const test_result res = run_case(dev, c);
            n_ok   += res == TEST_OK;
            n_skip += res == TEST_SKIP;
            if (res == TEST_FAIL) {
                n_fail++;
                printf("%s: FAIL n_kv = %d, n_q = %d, n_past = %d, win = %d, shuffled = %d, heads = %dx%d, hs = %d\n",
                        ggml_backend_dev_name(dev), (int) c.n_kv, (int) c.n_q, (int) c.n_past, c.win, c.shuffled,
                        (int) c.n_head_kv, (int) c.gqa, (int) c.hs);
            }
        }
        printf("%s: %d ok, %d not supported, %zu cases\n", ggml_backend_dev_name(dev), n_ok, n_skip, cases.size());
    }

    return n_fail == 0 ? 0 : 1;
}
