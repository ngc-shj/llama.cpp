#pragma once

#include "llama.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#define LLAMA_MAX_SEQ 256

// the last rows of a token device buffer: the ids its context read from another one (llama_set_tokens_dev)
#define LLAMA_TOK_DEV_IDS 8

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;
    int32_t  mtp_chain          = 0; // see llama_set_mtp_chain()
    bool     mtp_chain_accept   = false; // see llama_set_mtp_chain_accept()

    // a draft that builds its tree on the device (llama_set_tree_build): nodes (0: off) and score temperature
    int32_t  spec_tree_nodes    = 0;
    float    spec_tree_temp     = 1.0f;

    // pipelined decode (llama_set_decode_pipeline): one-token steps read their token from pipe_ring[parity] and write
    // the argmax of their logits to pipe_ring[1 - parity], so a step can be submitted before the previous one ends
    struct ggml_tensor * pipe_ring   = nullptr;

    int32_t              pipe_parity = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_input_dev;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_conv_2d_dw;   // use the direct depthwise conv instead of im2col + mul_mat
    bool auto_fcdw;
    bool fused_kv_rows;      // flash attention over K/V row lists (ggml_flash_attn_ext_rows): per-sequence cells of a unified cache, k-pool selections
    bool fa_pos_bias;        // the devices of the attention layers gather a positional bias in flash attention (prefill)
    bool fa_mask_pos;        // the devices of the attention layers make the mask of flash attention from positions (ggml_flash_attn_ext_set_mask_positions)
    bool auto_fkvr;
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    std::string kv_offload_dir; // K/V of the sparse attention layers in a mapped file in this dir, empty = off

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev;  // write enabled layer inputs to a device buffer instead of host
    bool embeddings_layer_inp_attn; // extract the input of the layer's attention instead of the layer input
    bool embeddings_nextn_dev;      // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()
    bool embeddings_nextn_dev_self; // only embedding batches write it, and the state rows read it, see llama_set_embeddings_nextn_dev_self()
    bool graph_per_outputs;         // graphs with and without outputs keep a scheduler each, see llama_set_graph_per_outputs()
    // options of one architecture, see llama_set_arch_option()
    std::map<std::string, int64_t> arch_options;

    int64_t arch_option(const char * key, int64_t def) const {
        const auto it = arch_options.find(key);
        return it == arch_options.end() ? def : it->second;
    }

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};
