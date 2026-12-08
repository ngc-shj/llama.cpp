// kernel arguments of the Qwen4 fusions, shared by qwen4exp-fusion.cpp and qwen4exp.metal

#pragma once

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

typedef struct {
    int32_t  n_embd;
    int32_t  n_hc;
    int32_t  n_rows;   // rows of hc_down|hc_inject
    int32_t  n_lo;     // hc_up input width
    int32_t  nth_norm; // threads per row of the unfused rms_norm kernel
    uint64_t nb_x1;
    uint64_t nb_wn1;
    uint64_t nb_xn1;
    uint64_t nb_down1;
    uint64_t nb_up1;
    float    eps;
    float    scale_lo;
    float    scale_pre;
    uint64_t nb_x2;   // token strides
    uint64_t nb_xn2;
    uint64_t nb_lo1;
    uint64_t nb_sc1;
    uint64_t nb_pre1;
} ggml_metal_kargs_qwen4exp_hc_mix;

typedef struct {
    int32_t  n_embd;
    int32_t  n_ff;
    int32_t  n_used;
    uint64_t nb_gate_e1;
    uint64_t nb_gate_e2;
    uint64_t nb_up_e1;
    uint64_t nb_up_e2;
    uint64_t nb_down_e1;
    uint64_t nb_down_e2;
    uint64_t nb_gate_sh1;
    uint64_t nb_up_sh1;
    uint64_t nb_down_sh1;
    uint64_t nb_res1;
    uint64_t nb_dst1;
    float    post_scale;
    float    post_bias;
    uint64_t nb_x1;
    uint64_t nb_ids1;
    uint64_t nb_ge2;
    uint64_t nb_gs1;
    uint64_t nb_inj1;
    uint64_t nb_sig1;
    uint64_t nb_post1;
    uint64_t nb_w2;
    uint64_t nb_res2;
    uint64_t nb_dst2;
    int32_t  nt;
    int32_t  has_topk;
    float    tk_clamp;
    float    tk_bias;
    float    tk_scale;
    uint64_t nb_lg1;
    int32_t  dbg;
    int32_t  dedup;
} ggml_metal_kargs_qwen4exp_moe;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    uint64_t nb01;
    uint64_t nb_res1;
    uint64_t nb_dst1;
    float    scale;
    float    bias;
} ggml_metal_kargs_qwen4exp_out_post;

typedef struct {
    int32_t  ne00;
    int32_t  n_heads;
    uint64_t nb01;
    uint64_t nb_y1;
    uint64_t nb_b1;
    uint64_t nb_g1;
} ggml_metal_kargs_qwen4exp_gdn_gates;

typedef struct {
    int32_t  ne00;
    uint64_t nb_x1;
    uint64_t nb_z1;
    uint64_t nb_d1;
    float    eps;
    uint64_t nb_x2;
    uint64_t nb_z2;
    uint64_t nb_d2;
} ggml_metal_kargs_qwen4exp_gdn_out_gate;

typedef struct {
    int32_t  n_st;     // tokens stored as pending
    int32_t  n_share;  // value heads per key head
    int32_t  ne0[4];   // row widths of k, v, gate, beta
    uint64_t s_nb1[4];
    uint64_t s_nb2[4];
    uint64_t d_nb1[4];
    uint64_t d_nb2[4];
} ggml_metal_kargs_qwen4exp_gdn_store;

typedef struct {
    int32_t  n_qk;     // q (and k) heads of the conv channels: q, then k, then v
    int32_t  n_dst;    // history taps stored
    uint64_t nb_h1;    // tap stride of the history
    uint64_t nb_hd1;   // tap stride of the new history
    uint64_t nb_x1;    // token stride of the new inputs
    uint64_t nb_w1;    // channel stride of the conv weights
    float    eps;
    float    scale_q;
    float    scale_k;
} ggml_metal_kargs_qwen4exp_gdn_conv_in;

typedef struct {
    int32_t  n_qk_heads;
    uint64_t nb_s1;
    uint64_t nb_x0;
    uint64_t nb_w1;
    uint64_t nb_so1;
    uint64_t nb_q1;
    uint64_t nb_k1;
    float    eps;
    float    scale_q;
    float    scale_k;
    uint64_t nb_xt;
    uint64_t nb_co1;
    uint64_t nb_q2;
    uint64_t nb_k2;
} ggml_metal_kargs_qwen4exp_gdn_conv;

typedef struct {
    int32_t  n_qk_heads;
    int32_t  n_dst;   // history columns stored
    uint64_t nb_h1;   // column stride of the history (window) and of the stored history
    uint64_t nb_hd1;
    uint64_t nb_x1;   // token stride of x
    uint64_t nb_w1;
    uint64_t nb_co1;
    uint64_t nb_q1;
    uint64_t nb_k1;
    uint64_t nb_q2;
    uint64_t nb_k2;
    float    eps;
    float    scale_q;
    float    scale_k;
} ggml_metal_kargs_qwen4exp_gdn_conv_hist;

typedef struct {
    uint64_t nb_k1;   // row stride of the raw keys
    uint64_t nb_d1;   // row stride of the pooled slots
    float    scale;   // the mean over the members
    float    bias;
    float    eps;
    int32_t  n_new;
    int32_t  sect[4]; // the imrope sections
    int32_t  n_dims;
    int32_t  n_offs;
    int32_t  n_ctx_orig;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
} ggml_metal_kargs_qwen4exp_kpool_new;

typedef struct {
    int32_t  n_embd_head;
    int32_t  n;       // values per token (n_head*n_embd_head)
    uint64_t nb_g1;   // head stride of the gate view
    uint64_t nb_g2;   // token stride of the gate view
    uint64_t nb_p1;   // token stride of the attention output
    uint64_t nb_d1;
} ggml_metal_kargs_qwen4exp_attn_gate;

typedef struct {
    int32_t  k;       // candidates
    int32_t  ne00;    // row width
    uint64_t nb_ids;  // element stride of the subset's token ids
    uint64_t nb_w1;   // row stride of the output weights
} ggml_metal_kargs_qwen4exp_rescore;

typedef struct {
    uint64_t nb_x1;   // token stride of the sublayer output
    uint64_t nb_r1;   // stream stride of the residual
    uint64_t nb_r2;   // token stride of the residual
    uint64_t nb_p0;
    uint64_t nb_p1;
    uint64_t nb_d1;   // stream stride of the new residual
    uint64_t nb_d2;
    uint64_t nb_wn1;  // stream stride of the norm weight
    uint64_t nb_xn1;
    uint64_t nb_xn2;
    float    eps;
    int32_t  n_embd;
    int32_t  inj;       // post holds the raw inject logits: the weights are inj_scale*sigmoid(post) + inj_bias
    float    inj_scale;
    float    inj_bias;
} ggml_metal_kargs_qwen4exp_post_rms;

typedef struct {
    int32_t  n_tokens;
    uint64_t nb_x1;   // head stride of the input
    uint64_t nb_x2;   // token stride of the input
    uint64_t nb_d1;   // head stride of the output (bytes of a head in a cache row for the store)
    uint64_t nb_d2;   // token stride of the output (row stride of the cache for the store)
    float    eps;
    int32_t  sect[4];
    int32_t  n_dims;
    int32_t  n_offs;
    int32_t  n_ctx_orig;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
} ggml_metal_kargs_qwen4exp_norm_rope;

typedef struct {
    uint64_t nb01;    // row stride of the router weight
    uint64_t nb11;    // token stride of the input
    uint64_t nb1;     // token stride of the logits
    uint64_t nb_ids1; // token stride of the expert ids
    uint64_t nb_w1;   // token stride of the expert weights
    int32_t  n_tg;    // threadgroups of the dispatch
    int32_t  nt;
    float    tk_clamp;
    int32_t  ne00;    // runtime, as the generic kernel has them: constants fold the sums in another order
    int32_t  nsg;
} ggml_metal_kargs_qwen4exp_router;
