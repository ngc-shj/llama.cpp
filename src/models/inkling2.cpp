#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

// the name of the chunked bias table; the CUDA backend skips the REPEAT that makes it (ggml-cuda/arch/inkling2/fusion.cu)
#define INKLING2_REL_BIAS_CHUNKED "inkling2_rel_bias_chunked"

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // a verify splits the visible K/V blocks by CUDA block (flash attention with the mask tile list), so its results do
    // not depend on the K/V padding past 2048 cells (where its stream-k grid stops growing): n_kv in steps of 2048 there,
    // a new graph every 2048 tokens instead of every 256
    hparams.n_kv_pad_coarse = 2048;

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab_padded}, 0);
    prec_policy.set_acc(output, GGML_PREC_F32);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, TENSOR_NO_SCALE);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        // q, the relative-position projection and the gate are read through one stacked copy (post_load_tensors()):
        // the parts stay in host memory, so the device does not hold them twice (~16 MB a layer)
        static const bool qrg_dev = getenv("LLAMA_INKLING_QRG_ON_DEVICE") != nullptr;
        auto create_qrg = [&](const LLM_TN_IMPL & name, const std::initializer_list<int64_t> & ne) {
            ggml_tensor * t = qrg_dev ? nullptr : create_tensor_host(name, ne, 0);
            return t ? t : create_tensor(name, ne, 0);
        };
        layer.wq        = create_qrg(tn(LLM_TENSOR_ATTN_Q,    "weight", i), {n_embd, n_embd_head*n_head});
        // k and v of a SWA layer are stacked too, and read as views of the stack (post_load_tensors())
        if (hparams.is_swa(i)) {
            layer.wk    = create_qrg(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_embd_head*n_head_kv});
            layer.wv    = create_qrg(tn(LLM_TENSOR_ATTN_V,    "weight", i), {n_embd, n_embd_head*n_head_kv});
        } else {
            layer.wk    = create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
            layer.wv    = create_tensor(tn(LLM_TENSOR_ATTN_V,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        }
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_head*n_head, n_embd}, 0);
        layer.wqkv_gate = create_qrg(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head*n_head});

        layer.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {n_embd_head, n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);

        // relative-position bias
        layer.attn_rel      = create_qrg(tn(LLM_TENSOR_ATTN_REL,      "weight", i), {n_embd, n_rel*n_head});
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent}, TENSOR_NO_SCALE);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, TENSOR_NO_SCALE);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, TENSOR_NO_SCALE);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

// NVFP4 experts [K, N, E] into the tiles of GGML_TENSOR_FLAG_NVFP4_TILED (blocks of 64 values: 4 scale bytes, 32 quant bytes)
static void inkling2_tile_nvfp4(const uint8_t * src, uint8_t * dst, const int64_t K, const int64_t N, const int64_t E, const bool glu) {
    const int64_t S = K/32, row_bytes = K/64*36;
    for (int64_t e = 0; e < E; ++e) {
        for (int64_t rt = 0; rt < N/256; ++rt) {
            for (int64_t s = 0; s < S; ++s) {
                uint8_t * tile = dst + ((e*(N/256) + rt)*S + s)*4608;
                for (int64_t r = 0; r < 256; ++r) {
                    const int64_t w   = r % 16;
                    const int64_t row = glu ? (w < 8 ? 0 : N/2) + rt*128 + (r/16)*8 + w % 8 : rt*256 + r;
                    const uint8_t * blk = src + (e*N + row)*row_bytes + (s/2)*36;
                    const int64_t sub = (s % 2)*2;
                    memcpy(tile + r*16, blk + 4 + sub*8, 16);
                    tile[4096 + r*2 + 0] = blk[sub + 0];
                    tile[4096 + r*2 + 1] = blk[sub + 1];
                }
            }
        }
    }
}

void llama_model_inkling2::post_load_tensors() {
    // the NVFP4 experts on a CUDA device in tiles for its MoE kernels; LLAMA_INKLING_NO_TILE keeps the ggml layout
    if (!getenv("LLAMA_INKLING_NO_TILE") && !no_alloc()) {
        std::vector<uint8_t> src, dst;
        for (int il = 0; il < n_layer_phys(); ++il) {
            for (ggml_tensor * t : { layers[il].ffn_gate_up_exps, layers[il].ffn_down_exps }) {
                if (!t || t->type != GGML_TYPE_NVFP4 || !t->buffer || ggml_backend_buffer_is_host(t->buffer) ||
                        strncmp(ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer)), "CUDA", 4) != 0 ||
                        t->ne[0] % 64 != 0 || t->ne[1] % 256 != 0 || t->ne[3] != 1 || !ggml_is_contiguous(t)) {
                    continue;
                }
                const bool glu = t == layers[il].ffn_gate_up_exps;
                src.resize(ggml_nbytes(t));
                dst.resize(ggml_nbytes(t));
                ggml_backend_tensor_get(t, src.data(), 0, src.size());
                inkling2_tile_nvfp4(src.data(), dst.data(), t->ne[0], t->ne[1], t->ne[2], glu);
                ggml_backend_tensor_set(t, dst.data(), 0, dst.size());
                t->flags |= GGML_TENSOR_FLAG_NVFP4_TILED | (glu ? GGML_TENSOR_FLAG_NVFP4_TILED_GLU : 0);
            }
        }
    }

    for (int il = 0; il < n_layer_phys(); ++il) {
        auto & layer = layers[il];
        // the device of the layer, from a weight that is never kept in host memory
        ggml_backend_buffer_type_t buft_dev = layer.wo && layer.wo->buffer && !ggml_backend_buffer_is_host(layer.wo->buffer) ?
            ggml_backend_buffer_get_type(layer.wo->buffer) : nullptr;
        auto on_host = [&](const ggml_tensor * t) {
            return buft_dev && t && t->buffer && ggml_backend_buffer_is_host(t->buffer);
        };
        const bool qrg_host = on_host(layer.wq);
        if (ggml_tensor * t = stack_rows({layer.wq, layer.attn_rel, layer.wqkv_gate}, format("blk.%d.attn_q_rel_gate.weight", il),
                    qrg_host ? buft_dev : nullptr)) {
            stacked[layer.wq] = t;
        } else if (qrg_host) {
            LLAMA_LOG_WARN("%s: layer %d: q, rel and gate could not be stacked and stay in host memory\n", __func__, il);
        }
        if (hparams.is_swa(il)) {
            const bool kv_host = on_host(layer.wk);
            if (ggml_tensor * t = stack_rows({layer.wk, layer.wv}, format("blk.%d.attn_kv.weight", il), kv_host ? buft_dev : nullptr)) {
                if (kv_host) {
                    // the layers that take k and v from different inputs read them as rows of the stack
                    ggml_tensor * k = view_rows(t, 0,            layer.wk->ne[1], format("blk.%d.attn_k.weight (stacked)", il), layer.wk);
                    ggml_tensor * v = view_rows(t, layer.wk->ne[1], layer.wv->ne[1], format("blk.%d.attn_v.weight (stacked)", il), layer.wv);
                    if (k && v) {
                        layer.wk = k;
                        layer.wv = v;
                    } else {
                        LLAMA_LOG_WARN("%s: layer %d: k and v stay in host memory for the unstacked products\n", __func__, il);
                    }
                }
                stacked[layer.wk] = t;
            } else if (kv_host) {
                LLAMA_LOG_WARN("%s: layer %d: k and v could not be stacked and stay in host memory\n", __func__, il);
            }
        }

        // clip(r) = t*l2_norm(r, t), the bias is linear in r: fold t into the table, next to the zero bin
        const ggml_tensor * rb = layer.attn_rel_bias;
        if (rb && rb->type == GGML_TYPE_F32 && ggml_is_contiguous(rb)) {
            const int64_t n_rel = rb->ne[0], n_bin = rb->ne[1];
            // zero bins past the extent up to a multiple of 8: the F16 table rows are 16-byte aligned for the flash attention,
            // and the extra bins equal the zero bin the distances past the extent clamp to
            const int64_t n_bin_pad = GGML_PAD(n_bin + 1, 8);
            std::vector<float> data(n_bin_pad*n_rel, 0.0f);
            if (!no_alloc()) {
                ggml_backend_tensor_get(rb, data.data(), 0, ggml_nbytes(rb));
            }
            for (int64_t k = 0; k < n_bin*n_rel; ++k) {
                data[k] *= hparams.f_relative_clip;
            }
            if (ggml_tensor * t = new_weight_f32(rb, n_rel, n_bin_pad, format("blk.%d.attn_rel_bias_folded.weight", il), data.data())) {
                rel_bias_folded[rb] = t;
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    // x*min(1, t/|x|) = t*x/max(|x|, t), and l2_norm(x, eps) = x/max(|x|, eps)
    return ggml_scale(ctx0, ggml_l2_norm(ctx0, cur, threshold), threshold);
}

// the normalized states of list, last first: [norm(l_n-1), ..., norm(l_0)]
// the stacks are kept per graph, so each block is normalized and copied once and not again for every later mix
ggml_tensor * llama_model_inkling2::graph::mix_stack(const std::vector<ggml_tensor *> & list) {
    const auto it = mix_stacks.find(list);
    if (it != mix_stacks.end()) {
        return it->second;
    }

    ggml_tensor * res = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, list.back(), n_embd, 1, n_tokens), 1e-6f);
    if (list.size() > 1) {
        res = ggml_concat(ctx0, res, mix_stack(std::vector<ggml_tensor *>(list.begin(), list.end() - 1)), 1);
    }

    return mix_stacks[list] = res;
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
    // [norm(b_n-1), ..., norm(b_0), norm(cur)]
    ggml_tensor * states = mix_stack({cur});
    if (!blocks.empty()) {
        states = ggml_concat(ctx0, mix_stack(blocks), states, 1);
    }

    // the queries broadcast over the tokens as the first operand, the scores then come out [n_queries, n_states, n_tokens]
    // and the softmax over the states needs them transposed; one token takes the states first and needs no copy
    ggml_tensor * scores = n_tokens == 1 ? ggml_mul_mat(ctx0, states, query) :
        ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul_mat(ctx0, query, states)));
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    // the weighted sum over the stack as an outer product reads the states and the scores in place, no transposed copy
    ggml_tensor * mixed = ggml_out_prod(ctx0, states, ggml_transpose(ctx0, scores)); // [n_embd, n_queries, n_tokens]
    ggml_prec_set_acc(mixed, GGML_PREC_F32);

    // several tokens: one copy to [n_embd, n_tokens, n_queries] makes every column a contiguous view (mix_column)
    // instead of a copy per column; a backend can write the product in that order directly
    if (n_tokens > 1 && mixed->ne[1] > 1) {
        mixed = ggml_cont(ctx0, ggml_permute(ctx0, mixed, 0, 2, 1, 3));
    }
    return mixed;
}

// column j of a mix() result, [n_embd, n_tokens]; one token is a contiguous view
ggml_tensor * llama_model_inkling2::graph::mix_column(ggml_tensor * mixed, int64_t j) {
    // [n_embd, n_queries, n_tokens], or the [n_embd, n_tokens, n_queries] copy mix() makes for several tokens
    const bool by_query = mixed->op == GGML_OP_CONT && mixed->src[0]->op == GGML_OP_PERMUTE;
    ggml_tensor * col = by_query
        ? ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[1], j*mixed->nb[2])
        : ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2], j*mixed->nb[1]);
    return ggml_is_contiguous(col) ? col : ggml_cont(ctx0, col);
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    if (dynamic) {
        // the taps first: the conv, its taps and the residual then follow each other, a backend can run them as one
        ggml_build_forward_expand(gf, dynamic);
    }

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    // cur may be a strided view of a stacked product: view it per sequence rather than reshape
    ggml_tensor * x = ggml_transpose(ctx0, ggml_view_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs, cur->nb[1], cur->nb[1]*n_seq_tokens, 0));
    x = ggml_concat(ctx0, past, x, 0);

    build_conv_state_store(inp, state, x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    out = ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
    // keep the state copy, the conv, the taps, the add and the scale adjacent, a backend can run them as one
    ggml_build_forward_expand(gf, out);

    return out;
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl) {
    // cur and message as two rows of one rms_norm, then side by side: [norm(cur); norm(message)]
    ggml_tensor * gate = ggml_concat(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), ggml_reshape_3d(ctx0, message, n_embd, 1, n_tokens), 1);
    gate = ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, gate, 1e-6f), 2*n_embd, n_tokens);
    gate = build_lora_mm(loop.ctrl_down[ctrl], gate);

    ggml_tensor * gain   = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_gain[ctrl],   gate));
    ggml_tensor * forget = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_forget[ctrl], gate));

    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa, /*allow_by_pos =*/ true);
    attn = inp->get_attn();
    recr = inp->get_recr();

    ggml_tensor * inp_pos = build_inp_pos();
    inp_out_ids = build_inp_out_ids();

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);

    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the message of controller ctrl, [n_embd, n_tokens]
    auto message = [&](int ctrl) {
        return mix_column(messages, msg_col0 + ctrl);
    };

    ggml_tensor * state   = recr->mctx->get_r_l(il);
    ggml_tensor * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
    history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);

    ggml_tensor * inpSA = cur;

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (layer.attn_res_query) {
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
        for (int j = 0; j < 3; ++j) {
            inputs[j] = mix_column(mixed, is_swa ? 0 : j);
        }
    }

    if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j);
        }
    }

    if (is_swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
    } else if (is_swa) {
        inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }

    // decoding a few tokens: the three controls, each with its norm, next to each other in the graph, before their
    // projections, so that the CUDA backend runs them as one launch each for the down projection and the mix with the
    // norms (a prefill batch gains nothing)
    if (messages && n_tokens <= 64) {
        for (int j = 0; j < 3; ++j) {
            ggml_build_forward_expand(gf, inputs[j]);
        }
    }

    // self-attention
    {
        const auto & m = static_cast<const llama_model_inkling2 &>(model);

        // rows [offs, offs + n) of a stacked product, [n, n_tokens]; one token is a contiguous view, otherwise the rows
        // stay a strided view where the consumers take one (q, r, k, v), the gate gets a copy
        auto rows = [&](ggml_tensor * prod, int64_t offs, int64_t n, bool keep_view = true) {
            ggml_tensor * v = ggml_view_2d(ctx0, prod, n, n_tokens, prod->nb[1], offs*ggml_element_size(prod));
            return keep_view || ggml_is_contiguous(v) ? v : ggml_cont(ctx0, v);
        };
        // [a, b, n_tokens] of a [a*b, n_tokens] view, without a copy
        auto heads = [&](ggml_tensor * t, int64_t a, int64_t b) {
            return ggml_view_3d(ctx0, t, a, b, n_tokens, a*ggml_element_size(t), t->nb[1], 0);
        };
        auto stacked = [&](const ggml_tensor * w) {
            const auto it = m.stacked.find(w);
            return loras->empty() && it != m.stacked.end() ? it->second : nullptr;
        };

        ggml_tensor * q_raw, * r_raw, * g_raw, * k_raw, * v_raw;
        if (ggml_tensor * w = stacked(layer.wq)) {
            ggml_tensor * prod = ggml_mul_mat(ctx0, w, inputs[0]);
            prec_policy.apply(prod, layer.wq);
            const int64_t n_q = layer.wq->ne[1], n_r = layer.attn_rel->ne[1];
            q_raw = rows(prod, 0,         n_q);
            r_raw = rows(prod, n_q,       n_r);
            g_raw = rows(prod, n_q + n_r, layer.wqkv_gate->ne[1]);
        } else {
            q_raw = build_lora_mm(layer.wq,        inputs[0]);
            r_raw = build_lora_mm(layer.attn_rel,  inputs[0]);
            g_raw = build_lora_mm(layer.wqkv_gate, inputs[0]);
        }
        ggml_tensor * w_kv = stacked(layer.wk);
        if (w_kv && inputs[1] == inputs[2]) {
            ggml_tensor * prod = ggml_mul_mat(ctx0, w_kv, inputs[1]);
            prec_policy.apply(prod, layer.wk);
            k_raw = rows(prod, 0,            n_embd_k_gqa);
            v_raw = rows(prod, n_embd_k_gqa, layer.wv->ne[1]);
        } else {
            k_raw = build_lora_mm(layer.wk, inputs[1]);
            v_raw = build_lora_mm(layer.wv, inputs[2]);
        }

        const float qk_clip = hparams.f_qk_clip;

        // the head norms of k and v right after their convolutions, a backend can run each pair as one; v first, so that
        // with a message per input the two convolutions of a SWA layer are next to each other and a backend can run them as one
        ggml_build_forward_expand(gf, v_raw);
        ggml_tensor * Qcur = q_raw;
        ggml_tensor * Kcur = convolve(k_raw, layer.attn_k_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]), state, history, recr, 0);
        Kcur = ggml_l2_norm(ctx0, ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), qk_clip);
        ggml_build_forward_expand(gf, Kcur);
        ggml_tensor * Vcur = convolve(v_raw, layer.attn_v_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]), state, history, recr, n_embd_k_gqa);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        ggml_build_forward_expand(gf, Vcur);
        ggml_tensor * Rcur = r_raw;

        // the q and k clips share the threshold t, folded into the attention scale: clip(q)·clip(k) = t²*l2_norm(q, t)·l2_norm(k, t)
        Qcur = ggml_l2_norm(ctx0, ggml_mul(ctx0, heads(Qcur, n_embd_head, n_head), layer.attn_q_clip), qk_clip);
        const auto it_rb = m.rel_bias_folded.find(layer.attn_rel_bias);
        ggml_tensor * rel_bias = it_rb != m.rel_bias_folded.end() ? it_rb->second : nullptr;
        Rcur = heads(Rcur, hparams.n_relative, n_head);
        Rcur = rel_bias ? ggml_l2_norm(ctx0, ggml_mul(ctx0, Rcur, layer.attn_rel_clip), hparams.f_relative_clip)
                        : clip(Rcur, layer.attn_rel_clip, hparams.f_relative_clip);

        if (!is_swa) {
            Qcur = ggml_mul(ctx0, Qcur, tau);
            Rcur = ggml_mul(ctx0, Rcur, tau);
        }

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        ggml_tensor * rel_pos = is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos;

        const int64_t n_stream = (is_swa ? attn->self_attn_mask_swa.raw : attn->self_attn_mask.raw)->ne[3];
        const int64_t n_kv     = inp->by_pos ? rel_pos->ne[0] - n_tokens/rel_pos->ne[1] - (inp->pos_mask ? 1 : 0) : rel_pos->ne[0];

        ggml_tensor * sinks = build_lora_mm(layer.attn_sink_proj, inputs[0]);
        ggml_build_forward_expand(gf, sinks); // before the table: its projection, sub and cast run as one kernel

        // project r on the bias table first, then gather by distance: only the gathered bias is n_kv x n_tokens x n_head
        const int64_t n_bin_pad = GGML_PAD(layer.attn_rel_bias->ne[1] + 1, 8);
        ggml_tensor * w_table = rel_bias ? rel_bias :
                ggml_pad(ctx0, layer.attn_rel_bias, 0, int(n_bin_pad - layer.attn_rel_bias->ne[1]), 0, 0);
        ggml_tensor * sinks_3d = ggml_reshape_3d(ctx0, sinks, 1, n_head, n_tokens);
        // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))), with a zero sink
        auto table_of = [&](int64_t t0, int64_t nt) {
            ggml_tensor * r = nt == n_tokens ? Rcur : ggml_view_3d(ctx0, Rcur, Rcur->ne[0], Rcur->ne[1], nt, Rcur->nb[1], Rcur->nb[2], t0*Rcur->nb[2]);
            ggml_tensor * s = nt == n_tokens ? sinks_3d : ggml_view_3d(ctx0, sinks_3d, 1, n_head, nt, sinks_3d->nb[1], sinks_3d->nb[2], t0*sinks_3d->nb[2]);
            return ggml_sub(ctx0, ggml_mul_mat(ctx0, w_table, r), s);
        };
        // prefill with flash attention: the kernel gathers the bias by distance itself, no [n_kv, n_tokens, n_head] mask;
        // a few tokens take the small mask and the vector kernels
        ggml_tensor * kq_b = nullptr;
        if (inp->by_pos) {
            // the last bin is the one past the extent
            GGML_ASSERT(n_bin_pad == GGML_PAD(int64_t(is_swa ? inp->extent_swa : inp->extent) + 1, 8));
            // F16: the kernel rounds mask + bias to F16 anyway, and the mask is 0 or -inf
            static const bool one_table = getenv("LLAMA_INKLING_TABLE_ONE") != nullptr;
            const int64_t n_chunk = 256; // 512: +18 MiB, 1024: +97 MiB of compute buffer
            if (one_table || n_tokens <= n_chunk) {
                fa_bias_table = ggml_cast(ctx0, table_of(0, n_tokens), GGML_TYPE_F16);
            } else {
                // in token chunks into one F16 table: the F32 projection of a whole ubatch (twice the table) is never
                // live, only that of a chunk. The table is a REPEAT the CUDA backend skips (the chunks cover it), and
                // each chunk writes a view of the previous one, so every view has a consumer and the table is freed
                // after the attention
                ggml_tensor * tbl = ggml_repeat_4d(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F16, 1), n_bin_pad, n_head, n_tokens, 1);
                ggml_set_name(tbl, INKLING2_REL_BIAS_CHUNKED);
                fa_bias_table = tbl;
                // expanded chunk by chunk (not every projection before the first copy), after the q, k and v of the
                // attention as with the table in one op
                fa_bias_build = [this, tbl, table_of, n_chunk, n_bin_pad, n_head, Rcur]() {
                    // r, then the table: neither between the k and v stores and r (one kernel) nor between the
                    // projection and the copy of the first chunk
                    ggml_build_forward_expand(gf, Rcur);
                    ggml_build_forward_expand(gf, tbl);
                    ggml_tensor * prev = tbl;
                    size_t prev_offs = 0;
                    for (int64_t t0 = 0; t0 < n_tokens; t0 += n_chunk) {
                        const int64_t nt = std::min(n_chunk, n_tokens - t0);
                        const size_t offs = t0*tbl->nb[2];
                        prev = ggml_cpy(ctx0, table_of(t0, nt),
                                ggml_view_3d(ctx0, prev, n_bin_pad, n_head, nt, tbl->nb[1], tbl->nb[2], offs - prev_offs));
                        prev_offs = offs;
                        ggml_build_forward_expand(gf, prev);
                    }
                    // the whole table again, as a view of the last chunk (offsets are relative to it, modulo 2^64)
                    fa_bias_table = ggml_view_3d(ctx0, prev, n_bin_pad, n_head, n_tokens, tbl->nb[1], tbl->nb[2], size_t(0) - prev_offs);
                    GGML_ASSERT(fa_bias_table->view_src == tbl && fa_bias_table->view_offs == 0);
                };
            }
            fa_bias_idx    = rel_pos;
            fa_bias_by_pos = true;
        } else if (cparams.flash_attn && cparams.fa_pos_bias && n_tokens > 1) {
            // a verify: the dense distances as an indexed bias of the flash attention, which gathers the bias and adds the
            // mask as the per-head mask held it (no n_kv x n_tokens x n_head mask of 20 MB per pass at 105k). The devices
            // that gather a positional bias take the indexed one too; one token stays on the materialized mask, where the
            // vector kernel runs (the indexed bias would move it to the MMA kernel and change its rounding)
            fa_bias_table  = table_of(0, n_tokens);
            fa_bias_idx    = rel_pos;
            fa_bias_by_pos = false;
        } else {
            ggml_tensor * table = table_of(0, n_tokens);
            table = ggml_cont(ctx0, ggml_permute(ctx0, table, 1, 0, 2, 3));

            kq_b = ggml_get_rows(ctx0, table, rel_pos);
            kq_b = ggml_reshape_4d(ctx0, kq_b, n_head, n_kv, n_tokens/n_stream, n_stream);
            kq_b = ggml_cont(ctx0, ggml_permute(ctx0, kq_b, 2, 0, 1, 3));
            cb(kq_b, "kq_b", il);
        }

        // one zero tensor per head count for the whole graph
        ggml_tensor *& zero = zero_sinks[n_head];
        if (!zero) {
            zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
        }
        sinks = zero;

        cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, sinks, qk_clip*qk_clip/sqrtf(n_embd_head), il, kq_b);
        fa_bias_table = fa_bias_idx = nullptr;
        fa_bias_by_pos = false;
        GGML_ASSERT(!fa_bias_build);

        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, g_raw));
        cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    } else {
        cur = ggml_add(ctx0, inpSA, cur);
        ggml_build_forward_expand(gf, cur); // next to the convolution before it
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);
    if (messages) {
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN);
    }
    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps);

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd);
    cb(cur, "ffn_out", il);

    cur = ggml_add(ctx0, ffn_inp, cur);
    ggml_build_forward_expand(gf, cur); // next to the convolution before it
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    // DSpark target features: the last one is the final norm output of every token
    res->t_layer_inp[n_layer] = cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary
    cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    // Q and K are L2-normalized and clipped: the dot products stay far inside FP16 range
    fa_prec_acc = GGML_PREC_F16;
    // the MoE block may add its slots into the token rows with atomics: faster prefill, not bitwise reproducible
    moe_sum_any_order = cparams.arch_option("inkling2.moe_sum_any_order", 0) != 0;

    ggml_tensor * cur = build_inputs();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        // DSpark target features: the partial block at the layer input
        res->t_layer_inp[il] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
