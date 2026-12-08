// Qwen4 (src/models/qwen4exp.cpp) fusions of the Metal backend: the one-token decode of the hyper-connection mix, the
// MoE block, the sublayer output and the gated delta net gates, output gate and conv input, each in one or two kernels

#include "ggml-metal-arch.h"
#include "ggml-metal-impl.h"
#include "qwen4exp-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// ---- pipelines -------------------------------------------------------------

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_qwen4exp_hc_down(ggml_metal_library_t lib) {
    static const int nr0_def = getenv("QWEN4_HC_NR0") ? atoi(getenv("QWEN4_HC_NR0")) : 1;
    // EXPERIMENT: QWEN4_HC_NR0_ALT=<n> uses n rows per threadgroup on odd graph computes (in-process A/B)
    static const int nr0_alt = getenv("QWEN4_HC_NR0_ALT") ? atoi(getenv("QWEN4_HC_NR0_ALT")) : 0;
    const int nr0 = nr0_alt && (ggml_metal_experiment_step & 1) ? nr0_alt : nr0_def;

    char name[256];
    snprintf(name, 256, "kernel_qwen4exp_hc_down_q8_0_nr%d", nr0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    res.nsg  = N_SG_Q8_0;
    res.nr0  = nr0;
    // the rms partial sums of the 4 streams (4*16 floats) and the matvec reduction (32 floats per row) share it
    res.smem = std::max<size_t>(64, 32*nr0)*sizeof(float);

    return res;
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_qwen4exp_hc_rms(ggml_metal_library_t lib) {
    const char * name = "kernel_qwen4exp_hc_rms";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_qwen4exp_hc_up_pre(ggml_metal_library_t lib) {
    const char * name = "kernel_qwen4exp_hc_up_pre_q8_0";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

// EXPERIMENT: QWEN4_MOE_NR=<up>,<down> rows per simdgroup (default 1,2: two down rows per simdgroup, -0.2 ms per
// 3-token verify, the same sums); QWEN4_MOE_NR_ALT for odd graph computes
static void ggml_metal_qwen4exp_moe_nr(int & up, int & down) {
    static int u = -1, d = -1, ua = 0, da = 0;
    if (u < 0) {
        u = 1; d = 2;
        if (const char * e = getenv("QWEN4_MOE_NR"))     { sscanf(e, "%d,%d", &u, &d); }
        if (const char * e = getenv("QWEN4_MOE_NR_ALT")) { sscanf(e, "%d,%d", &ua, &da); }
    }
    const bool alt = ua > 0 && (ggml_metal_experiment_step & 1);
    up   = alt ? ua : u;
    down = alt ? da : d;
}

static int ggml_metal_qwen4exp_moe_nr_up(void)   { int u, d; ggml_metal_qwen4exp_moe_nr(u, d); return u; }
static int ggml_metal_qwen4exp_moe_nr_down(void) { int u, d; ggml_metal_qwen4exp_moe_nr(u, d); return d; }

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_qwen4exp_moe_up(ggml_metal_library_t lib) {
    char name[256];
    snprintf(name, 256, "kernel_qwen4exp_moe_up_nr%d", ggml_metal_qwen4exp_moe_nr_up());

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    res.smem = 32*sizeof(float)*N_R0_Q8_0;

    return res;
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_qwen4exp_moe_down(ggml_metal_library_t lib) {
    char name[256];
    // the epilogue inputs are loaded before the barrier (verify -0.017 ms); QWEN4_MOE_DOWN_EPRE=0 off, =2 odd graphs
    static const int epre = getenv("QWEN4_MOE_DOWN_EPRE") ? atoi(getenv("QWEN4_MOE_DOWN_EPRE")) : 1;
    const bool e = ggml_metal_qwen4exp_moe_nr_down() == 2 && (epre == 1 || (epre == 2 && (ggml_metal_experiment_step & 1)));
    snprintf(name, 256, "kernel_qwen4exp_moe_down_nr%d%s", ggml_metal_qwen4exp_moe_nr_down(), e ? "_e" : "");

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    res.smem = (8 + N_SG_Q8_0)*4*sizeof(float);

    return res;
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_qwen4exp_out_post(ggml_metal_library_t lib) {
    const char * name = "kernel_qwen4exp_out_post_q8_0";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    res.nsg  = N_SG_Q8_0;
    res.nr0  = N_R0_Q8_0;
    res.smem = 32*sizeof(float)*N_R0_Q8_0;

    return res;
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_qwen4exp_gdn_gates(ggml_metal_library_t lib) {
    const char * name = "kernel_qwen4exp_gdn_gates_q8_0";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    res.nsg  = N_SG_Q8_0;
    res.nr0  = N_R0_Q8_0;
    res.smem = 32*sizeof(float)*N_R0_Q8_0;

    return res;
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_qwen4exp_gdn_out_gate(ggml_metal_library_t lib) {
    const char * name = "kernel_qwen4exp_gdn_out_gate";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_qwen4exp_gdn_gated(ggml_metal_library_t lib, bool rep) {
    const char * base = rep ? "kernel_qwen4exp_gdn_gated_rep" : "kernel_qwen4exp_gdn_gated";

    char name[256];
    snprintf(name, 256, "%s_ne20=128", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int16(cv, 128, FC_GATED_DELTA_NET + 0);
        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }

    return res;
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_qwen4exp_gdn_conv(ggml_metal_library_t lib) {
    const char * name = "kernel_qwen4exp_gdn_conv";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_qwen4exp_moe_named(ggml_metal_library_t lib, const char * name) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    res.smem = 32*sizeof(float)*N_R0_Q8_0;

    return res;
}

// ---- checks ----------------------------------------------------------------

// Qwen4 hyper-connection mix of one token (build_hc_mix with hc_down|hc_inject in one matmul and the gated HC_PRE):
//   xn = rms_norm(x) * w_norm, lo = scale * (W_down_inject @ xn), mixed = hc_pre(xn, W_up @ silu(lo[:n_lo]))
// lo stays an output (its hc_inject rows feed the combine), xn is written for the second kernel
static bool ggml_metal_fusion_check_qwen4exp_hc_mix(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    // EXPERIMENT: GGML_QWEN4_HC_MIX_OFF=1 keeps the unfused chain
    static const bool off = getenv("GGML_QWEN4_HC_MIX_OFF") != nullptr;
    if (off) {
        return false;
    }
    // EXPERIMENT: GGML_QWEN4_HC_MIX_AB=1 fuses on odd graph computes only (in-process A/B with GGML_METAL_GPU_TIME)
    static const bool ab = getenv("GGML_QWEN4_HC_MIX_AB") != nullptr;
    if (ab && !(ggml_metal_experiment_step & 1)) {
        return false;
    }

    const ggml_tensor * norm = nodes[0];
    const ggml_tensor * mul  = nodes[1];
    const ggml_tensor * down = nodes[2];
    const ggml_tensor * sc   = nodes[3];
    const ggml_tensor * act  = nodes[4];
    const ggml_tensor * up   = nodes[5];
    const ggml_tensor * pre  = nodes[6];

    const ggml_tensor * x = norm->src[0];

    // up to 4 tokens, n_hc = 4 streams of n_embd, all F32 and contiguous
    const int64_t n_embd = x->ne[0];
    const int64_t n_hc   = x->ne[1];
    const int64_t nt     = x->ne[2];
    if (x->type != GGML_TYPE_F32 || n_hc != 4 || nt < 1 || nt > 4 || x->ne[3] != 1 || n_embd != 2048 ||
            !ggml_is_contiguous(x)) {
        return false;
    }

    // RMS_NORM + MUL by a [n_embd, n_hc] gamma
    const ggml_tensor * w_norm = mul->src[0] == norm ? mul->src[1] : (mul->src[1] == norm ? mul->src[0] : nullptr);
    if (!w_norm || w_norm->type != GGML_TYPE_F32 || w_norm->ne[0] != n_embd || w_norm->ne[1] != n_hc || ggml_nelements(w_norm) != n_embd*n_hc || !ggml_is_contiguous(w_norm) ||
            !ggml_is_contiguous(mul)) {
        return false;
    }

    // down: Q8_0 [n_embd*n_hc, n_rows] @ reshape(mul)
    const ggml_tensor * w_down = down->src[0];
    if (w_down->type != GGML_TYPE_Q8_0 || w_down->ne[0] != n_embd*n_hc || w_down->ne[2] != 1 || w_down->ne[3] != 1 ||
            down->src[1]->view_src != mul || down->src[1]->ne[0] != n_embd*n_hc || down->src[1]->ne[1] != nt ||
            ggml_get_src_scale(down, 0) != nullptr) {
        return false;
    }

    // SCALE of the matmul without bias
    if (sc->src[0] != down || ggml_get_op_params_f32(sc, 1) != 0.0f || !ggml_is_contiguous(sc)) {
        return false;
    }

    // silu of the leading n_lo values of lo (of all of it in a mix without inject rows, e.g. the output head's)
    const ggml_tensor * lo_view = act->src[0];
    if (ggml_get_unary_op(act) != GGML_UNARY_OP_SILU || (lo_view != sc && (lo_view->view_src != sc || lo_view->view_offs != 0)) ||
            lo_view->nb[0] != sizeof(float) || lo_view->ne[1] != nt || lo_view->ne[2] != 1) {
        return false;
    }
    const int64_t n_lo = lo_view->ne[0];

    // up: Q8_0 [n_lo, n_embd*n_hc] @ silu, its whole row in at most 8 blocks (one simdgroup of the matvec)
    const ggml_tensor * w_up = up->src[0];
    if (w_up->type != GGML_TYPE_Q8_0 || up->src[1] != act || w_up->ne[0] != n_lo || n_lo % ggml_blck_size(GGML_TYPE_Q8_0) != 0 ||
            n_lo/ggml_blck_size(GGML_TYPE_Q8_0) > 8 || w_up->ne[1] != n_embd*n_hc || w_up->ne[2] != 1 || ggml_get_src_scale(up, 0) != nullptr) {
        return false;
    }

    // the gated HC_PRE of reshape(mul) and reshape(up)
    if (ggml_get_op_params_i32(pre, 1) == 0 || pre->src[0]->view_src != mul || pre->src[1]->view_src != up ||
            pre->type != GGML_TYPE_F32 || pre->ne[0] != n_embd || ggml_nelements(pre) != n_embd*nt) {
        return false;
    }

    // norm, mul, down, act and up are used only inside the group (mul through views)
    const int hi = node_idxs[idx + 6];
    for (int j : {0, 1, 2, 4, 5}) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, 7)) {
            return false;
        }
    }

    return true;
}


// Qwen4 MoE block of one token (build_moe_ffn with 8 of 256 Q6_K experts, softmax weights normalized, and the
// sigmoid-gated Q8_0 shared expert of build_layer_ffn), followed by the DSV4_HC_POST of the ffn sublayer:
//   n0..n2   routed gate, up, swiglu      n3..n11  routed down, weights, the add chain of the expert slots
//   n12..n15 shared gate, up, swiglu, down  n16..n18 shared gate matvec, sigmoid, gated shared output
//   n19      ffn_out                      n20..n22 2*sigmoid(inject), DSV4_HC_POST
static bool ggml_metal_fusion_check_qwen4exp_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    static const bool off = getenv("GGML_QWEN4_MOE_OFF") != nullptr;
    if (off) {
        return false;
    }
    static const bool ab = getenv("GGML_QWEN4_MOE_AB") != nullptr;
    if (ab && !(ggml_metal_experiment_step & 1)) {
        return false;
    }

    const ggml_tensor * gate = nodes[0];
    const ggml_tensor * up   = nodes[1];
    const ggml_tensor * glu  = nodes[2];
    const ggml_tensor * down = nodes[3];
    const ggml_tensor * wmul = nodes[4];

    const ggml_tensor * x   = gate->src[1];
    const ggml_tensor * ids = gate->src[2];

    // up to 4 tokens (one decode step or a speculative verify), contiguous F32 input
    const ggml_tensor * x0 = x->view_src ? x->view_src : x;
    const int64_t nt = ids->ne[1];
    if (x0->type != GGML_TYPE_F32 || x0->ne[0] != 2048 || nt < 1 || nt > 4 || ggml_nelements(x0) != x0->ne[0]*nt ||
            !ggml_is_contiguous(x0)) {
        return false;
    }
    const int64_t n_embd = x0->ne[0];

    // routed experts: Q6_K gate/up [n_embd, n_ff, n_expert] and down [n_ff, n_embd, n_expert], one token's ids
    const int64_t n_ff   = gate->src[0]->ne[1];
    const int64_t n_used = ids->ne[0];
    // (Q8_0 experts: the MTP layer, one token, through the same kernels with Q8_0 rows; QWEN4_MOE_Q8_OFF=1 leaves it unfused)
    static const bool q8_off = getenv("QWEN4_MOE_Q8_OFF") != nullptr;
    const ggml_type te = gate->src[0]->type;
    const bool q8_ok = te == GGML_TYPE_Q8_0 && nt == 1 && !q8_off && ggml_metal_qwen4exp_moe_nr_up() == 1 && ggml_metal_qwen4exp_moe_nr_down() == 2;
    if (!(te == GGML_TYPE_Q6_K || q8_ok) || up->src[0]->type != te || down->src[0]->type != te ||
            gate->src[0]->ne[0] != n_embd || !ggml_are_same_shape(gate->src[0], up->src[0]) ||
            down->src[0]->ne[0] != n_ff || down->src[0]->ne[1] != n_embd || n_ff != 512 ||
            ids->type != GGML_TYPE_I32 || n_used != 8 ||
            up->src[1] != x || up->src[2] != ids || down->src[2] != ids || down->src[1] != glu ||
            gate->src[1]->ne[1] != 1 || gate->src[1]->ne[2] != nt) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 || glu->src[0] != gate || glu->src[1] != up) {
        return false;
    }

    // weights [1, n_used] times the down rows, then the add chain over the slot views in order
    const ggml_tensor * weights = wmul->src[1];
    if (wmul->src[0] != down || weights->type != GGML_TYPE_F32 || ggml_nelements(weights) != n_used*nt || !ggml_is_contiguous(weights)) {
        return false;
    }
    for (int j = 0; j < 7; ++j) {
        const ggml_tensor * add = nodes[5 + j];
        const ggml_tensor * a = add->src[0];
        const ggml_tensor * b = add->src[1];
        if (j == 0) {
            if (a->view_src != wmul || a->view_offs != 0 || b->view_src != wmul || b->view_offs != (size_t) wmul->nb[1]) {
                return false;
            }
        } else if (a != nodes[4 + j] || b->view_src != wmul || b->view_offs != (size_t) (j + 1)*wmul->nb[1]) {
            return false;
        }
    }
    const ggml_tensor * moe_out = nodes[11];

    // shared expert, Q8_0
    const ggml_tensor * sg = nodes[12], * su = nodes[13], * sglu = nodes[14], * sd = nodes[15];
    if (sg->src[0]->type != GGML_TYPE_Q8_0 || su->src[0]->type != GGML_TYPE_Q8_0 || sd->src[0]->type != GGML_TYPE_Q8_0 ||
            sg->src[1] != x0 || su->src[1] != x0 || sg->src[0]->ne[1] != n_ff || su->src[0]->ne[1] != n_ff ||
            sd->src[0]->ne[0] != n_ff || sd->src[0]->ne[1] != n_embd || sd->src[1] != sglu ||
            ggml_get_glu_op(sglu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(sglu, 1) != 0 ||
            sglu->src[0] != sg || sglu->src[1] != su ||
            ggml_get_src_scale(sg, 0) || ggml_get_src_scale(su, 0) || ggml_get_src_scale(sd, 0) ||
            ggml_get_src_scale(gate, 0) || ggml_get_src_scale(up, 0) || ggml_get_src_scale(down, 0)) {
        return false;
    }

    // sigmoid(w_sg . x), the gated shared output and ffn_out
    const ggml_tensor * sgate = nodes[16], * ssig = nodes[17], * gated = nodes[18], * ffn_out = nodes[19];
    if (sgate->src[1] != x0 || ggml_nelements(sgate) != nt || ggml_get_unary_op(ssig) != GGML_UNARY_OP_SIGMOID ||
            sgate->src[0]->type != GGML_TYPE_F32 || sgate->src[0]->ne[0] != n_embd || !ggml_is_contiguous(sgate->src[0]) ||
            ggml_get_src_scale(sgate, 0) || (nodes[20]->src[0]->view_offs % 16) != 0 ||
            ssig->src[0] != sgate || gated->src[0] != sd || gated->src[1] != ssig ||
            ffn_out->src[0] != moe_out || ffn_out->src[1] != gated) {
        return false;
    }

    // DSV4_HC_POST(ffn_out, residual, 2*sigmoid(inject)) without the comb matrix
    const ggml_tensor * isig = nodes[20], * iscale = nodes[21], * post = nodes[22];
    if (ggml_get_unary_op(isig) != GGML_UNARY_OP_SIGMOID || iscale->src[0] != isig ||
            ggml_get_op_params_f32(iscale, 1) != 0.0f || post->src[0] != ffn_out || post->src[2] != iscale || post->src[3] ||
            post->src[1]->type != GGML_TYPE_F32 || post->src[1]->ne[1] != 4 || post->src[1]->nb[0] != sizeof(float) ||
            ggml_nelements(iscale) != 4*nt || !ggml_is_contiguous(iscale) || post->nb[0] != sizeof(float) ||
            nodes[20]->src[0]->nb[0] != sizeof(float) || (nodes[20]->src[0]->nb[1] % 16) != 0) {
        return false;
    }

    // everything but the HC_POST output stays inside the group (the inject sigmoid reads a view of an earlier node)
    const int hi = node_idxs[idx + 22];
    for (int j = 0; j < 22; ++j) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, 23)) {
            return false;
        }
    }

    return true;
}


// Qwen4 sublayer output of one token: Q8_0 projection [n_in, n_embd], then DSV4_HC_POST(out, residual, 2*sigmoid(inject))
static bool ggml_metal_fusion_check_qwen4exp_out_post(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    static const bool off = getenv("GGML_QWEN4_OUT_POST_OFF") != nullptr;
    if (off) {
        return false;
    }

    const ggml_tensor * mm = nodes[0], * isig = nodes[1], * isc = nodes[2], * post = nodes[3];

    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * y = mm->src[1];
    if (w->type != GGML_TYPE_Q8_0 || w->ne[2] != 1 || w->ne[3] != 1 || w->ne[1] % 2 != 0 ||
            y->type != GGML_TYPE_F32 || ggml_nelements(y) != y->ne[0] || !ggml_is_contiguous(y) || y->ne[0] != w->ne[0] ||
            ggml_get_src_scale(mm, 0) || ggml_get_op_params_i32(mm, 1) != 0) {
        return false;
    }
    if (ggml_get_unary_op(isig) != GGML_UNARY_OP_SIGMOID || isc->src[0] != isig || ggml_get_op_params_f32(isc, 1) != 0.0f ||
            ggml_nelements(isig) != 4 || isig->src[0]->nb[0] != sizeof(float) ||
            (isig->src[0]->view_offs % 16) != 0 || !ggml_is_contiguous(isc)) {
        return false;
    }
    if (post->src[0] != mm || post->src[2] != isc || post->src[3] || post->src[1]->type != GGML_TYPE_F32 ||
            post->src[1]->ne[1] != 4 || post->src[1]->ne[0] != w->ne[1] || post->src[1]->nb[0] != sizeof(float) ||
            post->nb[0] != sizeof(float) || ggml_nelements(mm) != w->ne[1]) {
        return false;
    }

    const int hi = node_idxs[idx + 3];
    for (int j = 0; j < 3; ++j) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, 4)) {
            return false;
        }
    }

    return true;
}


// Qwen4 gated delta net gates of one token: ba = W_beta_alpha @ x (Q8_0, n_heads beta rows then n_heads alpha rows),
// gate = softplus(alpha + dt_bias) * a, beta = sigmoid(beta); gate (n3) and beta (n4) are both read by the GDN
static bool ggml_metal_fusion_check_qwen4exp_gdn_gates(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    static const bool off = getenv("GGML_QWEN4_GDN_GATES_OFF") != nullptr;
    if (off) {
        return false;
    }

    const ggml_tensor * mm = nodes[0], * add = nodes[1], * sp = nodes[2], * mul = nodes[3], * sig = nodes[4];

    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * y = mm->src[1];
    const int64_t n_heads = w->ne[1]/2;
    const int64_t nt      = y->ne[1];
    if (w->type != GGML_TYPE_Q8_0 || w->ne[1] % 2 != 0 || n_heads % 2 != 0 || w->ne[2] != 1 ||
            y->type != GGML_TYPE_F32 || nt < 1 || nt > 4 || ggml_nelements(y) != y->ne[0]*nt || !ggml_is_contiguous(y) ||
            ggml_get_src_scale(mm, 0) || ggml_get_op_params_i32(mm, 1) != 0 || ggml_nelements(mm) != w->ne[1]*nt) {
        return false;
    }
    // alpha view + dt_bias, softplus, * a; sigmoid of the beta view
    const ggml_tensor * alpha = add->src[0];
    const ggml_tensor * beta  = sig->src[0];
    const ggml_tensor * dt    = add->src[1];
    const ggml_tensor * a     = mul->src[1];
    if (alpha->view_src != mm || alpha->view_offs != (size_t) n_heads*sizeof(float) || ggml_nelements(alpha) != n_heads*nt ||
            beta->view_src != mm || beta->view_offs != 0 || ggml_nelements(beta) != n_heads*nt ||
            dt->type != GGML_TYPE_F32 || ggml_nelements(dt) != n_heads || !ggml_is_contiguous(dt) ||
            ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0] != add ||
            mul->src[0] != sp || a->type != GGML_TYPE_F32 || ggml_nelements(a) != n_heads || !ggml_is_contiguous(a) ||
            ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            !ggml_is_contiguous(mul) || !ggml_is_contiguous(sig) || ggml_nelements(mul) != n_heads*nt || ggml_nelements(sig) != n_heads*nt) {
        return false;
    }

    const int hi = node_idxs[idx + 4];
    for (int j = 0; j < 3; ++j) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, 5)) {
            return false;
        }
    }

    return true;
}


// Qwen4 gated delta net output gate of one token: rms_norm(core [d, n_heads]) * w [d], times sigmoid(z [d, n_heads])
static bool ggml_metal_fusion_check_qwen4exp_gdn_out_gate(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    static const bool off = getenv("GGML_QWEN4_GDN_OUT_GATE_OFF") != nullptr;
    if (off) {
        return false;
    }

    const ggml_tensor * norm = nodes[0], * mul = nodes[1], * act = nodes[2], * out = nodes[3];
    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = mul->src[0] == norm ? mul->src[1] : nullptr;
    const ggml_tensor * z = act->src[0];

    if (!w || x->type != GGML_TYPE_F32 || x->ne[0] != 128 || x->ne[2] < 1 || x->ne[2] > 4 || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
            w->type != GGML_TYPE_F32 || ggml_nelements(w) != x->ne[0] || !ggml_is_contiguous(w) ||
            ggml_get_unary_op(act) != GGML_UNARY_OP_SIGMOID || !ggml_are_same_shape(z, x) || z->nb[0] != sizeof(float) ||
            z->type != GGML_TYPE_F32 || out->src[0] != mul || out->src[1] != act || !ggml_is_contiguous_rows(out) || out->nb[1] % 16 != 0 ||
            (x->nb[1] % 16) != 0 || (z->nb[1] % 16) != 0 || (z->view_offs % 16) != 0) {
        return false;
    }

    const int hi = node_idxs[idx + 3];
    for (int j = 0; j < 3; ++j) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, 4)) {
            return false;
        }
    }

    return true;
}


// Qwen4 gated delta net of 1..4 tokens of one sequence (S_v = 128, G = 1, K = 1), the copy of its state into the
// cache (GGML_METAL_FUSION_GDN_CACHE) and the output gate of its output (ggml_metal_fusion_check_qwen4exp_gdn_out_gate)
static bool qwen4exp_gdn_gated_check(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode,
              int                       n_store) {
    static const bool off = getenv("GGML_QWEN4_GDN_GATED_OFF") != nullptr;
    if (off) {
        return false;
    }

    const ggml_tensor * gdn = nodes[0], * cpy = nodes[1], * norm = nodes[2 + n_store];
    const ggml_tensor * v = gdn->src[2];
    const ggml_tensor * x = norm->src[0];

    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_get_op_params_i32(gdn, 0) != 1 ||
            v->ne[0] != 128 || v->ne[2] < 1 || v->ne[2] > 4 || v->ne[3] != 1 || gdn->src[3]->ne[0] != 1 ||
            gdn->src[0]->type != GGML_TYPE_F32 || gdn->src[1]->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
            gdn->src[3]->type != GGML_TYPE_F32 || gdn->src[4]->type != GGML_TYPE_F32 || !ggml_is_contiguous(gdn->src[5]) ||
            ggml_nelements(gdn->src[5]) != 128*128*v->ne[1] ||
            !ggml_is_contiguous(gdn->src[3]) || !ggml_is_contiguous(gdn->src[4]) || (gdn->src[6] != nullptr) != (n_store > 0) ||
            v->ne[1] % gdn->src[1]->ne[1] != 0 || gdn->src[1]->ne[1] > 64) {
        return false;
    }

    // the stores of the inputs of the new tokens as pending, in the order k, v, gate, beta, f32 rows copied as they are
    for (int i = 0; i < n_store; ++i) {
        const ggml_tensor * c = nodes[2 + i], * src = c->src[0], * dst = c->src[1], * in = gdn->src[1 + i];
        if (c->op != GGML_OP_CPY || (c->flags & GGML_TENSOR_FLAG_OUTPUT) || src->type != GGML_TYPE_F32 ||
                dst->type != GGML_TYPE_F32 || src->data != in->data || src->nb[0] != sizeof(float) ||
                dst->nb[0] != sizeof(float) || src->nb[1] != in->nb[1] || src->nb[2] != in->nb[2] ||
                src->ne[0] != in->ne[0] || src->ne[1] != in->ne[1] || src->ne[2] < 1 || src->ne[2] > in->ne[2] ||
                src->ne[2] != nodes[2]->src[0]->ne[2] || src->ne[3] != 1 || !ggml_are_same_shape(src, dst) ||
                src->ne[0] > 1024) {
            return false;
        }
    }

    // the state copy of ggml_metal_fusion_check_gdn_cache with K = 1: the state tail into an allocated cache row
    const int64_t D = 128*128*v->ne[1];
    const ggml_tensor * st = cpy->src[0], * dst = cpy->src[1];
    if ((cpy->flags & GGML_TENSOR_FLAG_OUTPUT) || st->op != GGML_OP_VIEW || st->view_src != gdn ||
            st->view_offs != ggml_row_size(GGML_TYPE_F32, 128*v->ne[1]*v->ne[2]) || !ggml_is_contiguous(st) ||
            dst->type != GGML_TYPE_F32 || dst->ne[0] != D || dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            dst->nb[0] != sizeof(float) || (mode == GGML_METAL_FUSION_FULL && dst->data == nullptr)) {
        return false;
    }

    // the output gate reads the attention output [128, H, n_tokens] at the start of the gdn result
    if (x->view_src != gdn || x->view_offs != 0 || x->ne[1] != v->ne[1] || x->ne[2] != v->ne[2] ||
            x->nb[1] != 128*sizeof(float) || x->nb[2] != x->nb[1]*v->ne[1]) {
        return false;
    }

    if (!ggml_metal_fusion_check_qwen4exp_gdn_out_gate(fusion, nodes + 2 + n_store, gf, node_idxs, idx + 2 + n_store, mode)) {
        return false;
    }

    const int n  = 6 + n_store;
    const int hi = node_idxs[idx + n - 1];
    for (int i = 0; i < 2 + n_store; ++i) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + i], hi, nodes, n)) {
            return false;
        }
    }
    return true;
}

static bool ggml_metal_fusion_check_qwen4exp_gdn_gated(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    return qwen4exp_gdn_gated_check(fusion, nodes, gf, node_idxs, idx, mode, 0);
}

// the same with the replay of pending tokens, and the 4 stores of the inputs of the new tokens as pending in between
static bool ggml_metal_fusion_check_qwen4exp_gdn_gated_rep(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    return qwen4exp_gdn_gated_check(fusion, nodes, gf, node_idxs, idx, mode, 4);
}


// Qwen4 gated delta net input of one token: concat(state [3, C], x [1, C]) -> the shifted state copied into the cache,
// silu(ssm_conv(concat, w [4, C])) = conv [C], and rms_norm * scale of the q and k head views of conv ([128, n_qk] each,
// q at channel 0, k after it); the v channels are read from conv by the GDN
static bool ggml_metal_fusion_check_qwen4exp_gdn_conv(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    static const bool off = getenv("GGML_QWEN4_GDN_CONV_OFF") != nullptr;
    if (off) {
        return false;
    }

    // the state copy nodes of the multi-token variant (nodes 2..5) pass through the fused op unchanged
    const int o = nodes[2]->op == GGML_OP_FILL ? 4 : 0;
    const int n_nodes = 8 + o;

    const ggml_tensor * cat = nodes[0], * cpy = nodes[1], * conv = nodes[2 + o], * act = nodes[3 + o];
    const ggml_tensor * nq = nodes[4 + o], * sq = nodes[5 + o], * nk = nodes[6 + o], * sk = nodes[7 + o];

    const ggml_tensor * st = cat->src[0];
    const ggml_tensor * xn = cat->src[1];
    const int64_t C  = st->ne[1];
    const int64_t nt = xn->ne[0];
    if (ggml_get_op_params_i32(cat, 0) != 0 || st->type != GGML_TYPE_F32 || st->ne[0] != 3 || st->nb[0] != sizeof(float) ||
            st->ne[2] != 1 || xn->type != GGML_TYPE_F32 || nt < 1 || nt > 4 || xn->ne[1] != C || xn->ne[2] != 1 ||
            cat->ne[0] != 3 + nt || !ggml_is_contiguous(cat) || C % 128 != 0) {
        return false;
    }
    // the copy of taps 1..3 into the cache
    const ggml_tensor * cs = cpy->src[0], * cd = cpy->src[1];
    if (cs->view_src != cat || cs->view_offs != nt*sizeof(float) || cs->ne[0] != 3 || cs->ne[1] != C || cs->nb[1] != cat->nb[1] ||
            cd->type != GGML_TYPE_F32 || ggml_nelements(cd) != 3*C || !ggml_is_contiguous(cd)) {
        return false;
    }
    const ggml_tensor * w = conv->src[1];
    if (conv->src[0] != cat || w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != C || w->nb[0] != sizeof(float) ||
            ggml_nelements(conv) != C*nt || ggml_get_unary_op(act) != GGML_UNARY_OP_SILU || act->src[0] != conv ||
            !ggml_is_contiguous(act)) {
        return false;
    }
    // q and k head views of the conv output, normed and scaled
    const ggml_tensor * qv = nq->src[0], * kv = nk->src[0];
    const int64_t n_qk = qv->ne[1];
    if (qv->view_src != act || kv->view_src != act || qv->ne[0] != 128 || kv->ne[0] != 128 || kv->ne[1] != n_qk ||
            qv->view_offs != 0 || kv->view_offs != (size_t) 128*n_qk*sizeof(float) || qv->nb[1] != 512 || kv->nb[1] != 512 ||
            qv->ne[2] != nt || kv->ne[2] != nt || 2*128*n_qk > C ||
            sq->src[0] != nq || sk->src[0] != nk || ggml_get_op_params_f32(sq, 1) != 0.0f || ggml_get_op_params_f32(sk, 1) != 0.0f ||
            !ggml_is_contiguous(sq) || !ggml_is_contiguous(sk) || (act->nb[1] % 16) != 0) {
        return false;
    }
    float eq, ek;
    memcpy(&eq, nq->op_params, sizeof(float));
    memcpy(&ek, nk->op_params, sizeof(float));
    if (eq != ek) {
        return false;
    }

    const int hi = node_idxs[idx + n_nodes - 1];
    for (int j : {0, 2 + o, 4 + o, 6 + o}) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, n_nodes)) {
            return false;
        }
    }

    return true;
}


// ggml_metal_fusion_check_qwen4exp_moe after the top-k routing of its expert ids: softmax over n_expert = 256 logits,
// the top 8 by argsort, their probabilities normalized by their clamped sum
static bool ggml_metal_fusion_check_qwen4exp_moe_topk(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    static const bool off = getenv("GGML_QWEN4_MOE_TOPK_OFF") != nullptr;
    if (off) {
        return false;
    }

    const ggml_tensor * soft = nodes[0], * sort = nodes[1], * rows = nodes[2], * sum = nodes[3], * clamp = nodes[4], * div = nodes[5];
    const ggml_tensor * gate = nodes[6];
    const ggml_tensor * logits = soft->src[0];
    const ggml_tensor * ids = gate->src[2];

    float scale, max_bias;
    memcpy(&scale,    (const float *) soft->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) soft->op_params + 1, sizeof(float));
    if (logits->type != GGML_TYPE_F32 || logits->ne[0] != 256 || logits->nb[0] != sizeof(float) || soft->src[1] || soft->src[2] ||
            scale != 1.0f || max_bias != 0.0f ||
            sort->src[0] != soft || ggml_get_op_params_i32(sort, 0) != GGML_SORT_ORDER_DESC ||
            ids->view_src != sort || ids->view_offs != 0 || ids->ne[0] != 8 ||
            rows->src[1] != ids || rows->src[0]->view_src != soft ||
            sum->src[0]->view_src != rows || clamp->src[0] != sum || ggml_get_op_params_f32(clamp, 1) != INFINITY ||
            div->src[0]->view_src != rows || div->src[1] != clamp || !ggml_is_contiguous(div) ||
            nodes[10]->src[1]->view_src != div) {
        return false;
    }

    if (!ggml_metal_fusion_check_qwen4exp_moe(fusion, nodes + 6, gf, node_idxs, idx + 6, mode)) {
        return false;
    }

    const int hi = node_idxs[idx + 28];
    for (int j = 0; j < 6; ++j) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, 29)) {
            return false;
        }
    }

    return true;
}
// ---- encoders --------------------------------------------------------------

// the chain of ggml_metal_fusion_check_qwen4exp_hc_mix in two kernels: the norm and hc_down|hc_inject matvec, which
// also writes the normed streams, then the hc_up matvec with the gated mean
// with_norm false: the rms_norm + mul of several tokens is already written (ggml_metal_op_qwen4exp_post_hc_mix)
static void ggml_metal_op_qwen4exp_hc_mix_encode(ggml_metal_op_t ctx, int idx, bool with_norm) {

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * norm = ctx->node(idx + 0);
    const ggml_tensor * mul  = ctx->node(idx + 1);
    const ggml_tensor * down = ctx->node(idx + 2);
    const ggml_tensor * sc   = ctx->node(idx + 3);
    const ggml_tensor * act  = ctx->node(idx + 4);
    const ggml_tensor * up   = ctx->node(idx + 5);
    const ggml_tensor * pre  = ctx->node(idx + 6);

    const ggml_tensor * x      = norm->src[0];
    const ggml_tensor * w_norm = mul->src[0] == norm ? mul->src[1] : mul->src[0];

    // the rms_norm kernel this replaces runs nth threads per row; the fused reduction mirrors that split
    int nth_norm = 32;
    {
        auto pipeline = ggml_metal_library_get_pipeline_norm(lib, norm, 2);
        const int ne00_t = x->ne[0]/4;
        while (nth_norm < ne00_t && nth_norm < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
            nth_norm *= 2;
        }
        nth_norm = std::min(nth_norm, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        nth_norm = std::min(nth_norm, (ne00_t + 31)/32*32);
    }

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));

    ggml_metal_kargs_qwen4exp_hc_mix args = {
        /*.n_embd    =*/ (int32_t) x->ne[0],
        /*.n_hc      =*/ (int32_t) x->ne[1],
        /*.n_rows    =*/ (int32_t) down->src[0]->ne[1],
        /*.n_lo      =*/ (int32_t) act->ne[0],
        /*.nth_norm  =*/ nth_norm,
        /*.nb_x1     =*/ x->nb[1],
        /*.nb_wn1    =*/ w_norm->nb[1],
        /*.nb_xn1    =*/ mul->nb[1],
        /*.nb_down1  =*/ down->src[0]->nb[1],
        /*.nb_up1    =*/ up->src[0]->nb[1],
        /*.eps       =*/ eps,
        /*.scale_lo  =*/ ggml_get_op_params_f32(sc, 0),
        /*.scale_pre =*/ ggml_get_op_params_f32(pre, 0),
        /*.nb_x2     =*/ x->nb[2],
        /*.nb_xn2    =*/ mul->nb[2],
        /*.nb_lo1    =*/ sc->nb[1],
        /*.nb_sc1    =*/ up->nb[1],
        /*.nb_pre1   =*/ pre->nb[1],
    };

    const int nt = (int) x->ne[2];

    // EXPERIMENT: QWEN4_HC_SKIP=<bitmask> leaves out the rms (1), down (2) or up+pre (4) dispatch on odd graph computes
    static const int hc_skip_env = getenv("QWEN4_HC_SKIP") ? atoi(getenv("QWEN4_HC_SKIP")) : 0;
    const int hc_skip = (ggml_metal_experiment_step & 1) ? hc_skip_env : 0;

    // the kernel is specialized for the 512-thread split of an n_embd = 2048 row
    GGML_ASSERT(nth_norm == 512 && x->ne[0] == 2048);

    // EXPERIMENT: QWEN4_HC_XN=1 writes xn with the rms_norm_mul kernel itself and runs the matvec over it (bit-exact,
    // measured equal to the default once the machine was quiet); =2 on odd graph computes only (in-process A/B)
    // several tokens always take this path: the matvec reads the weights once for all of them
    static const int hc_xn = getenv("QWEN4_HC_XN") ? atoi(getenv("QWEN4_HC_XN")) : 0;

    // several tokens run the down matvec on a per-token grid with the one-token kernel (the same sums per token): more
    // threadgroups than one that loops over the tokens, verify -0.2 ms; the up+pre kernel keeps its token loop (per
    // token it was slower). QWEN4_HC_NT_SPLIT=<mask> (bit 1 down, bit 2 up+pre), QWEN4_HC_NT_SPLIT_AB=1 on odd graphs
    static const int hc_split_env = getenv("QWEN4_HC_NT_SPLIT") ? atoi(getenv("QWEN4_HC_NT_SPLIT")) : 1;
    static const bool hc_split_ab = getenv("QWEN4_HC_NT_SPLIT_AB") != nullptr;
    const int hc_split = nt > 1 && (!hc_split_ab || (ggml_metal_experiment_step & 1)) ? hc_split_env : 0;
    if (nt > 1 || hc_xn == 1 || (hc_xn == 2 && (ggml_metal_experiment_step & 1))) {
        GGML_ASSERT(with_norm || nt > 1);
        if (with_norm) {
            GGML_TENSOR_LOCALS( int32_t, ne0, norm->src[0], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb0, norm->src[0], nb);
            GGML_TENSOR_LOCALS(uint64_t, nb,  mul,          nb);

            ggml_metal_kargs_norm nargs = {
                /*.ne00   =*/ ne00,
                /*.ne00_t =*/ ne00 % 4 == 0 ? ne00/4 : ne00,
                /*.nb1    =*/ nb1,
                /*.nb2    =*/ nb2,
                /*.nb3    =*/ nb3,
                /*.eps    =*/ eps,
                /*.nef1   =*/ { ne01, (int32_t) w_norm->ne[1] },
                /*.nef2   =*/ { ne02, (int32_t) w_norm->ne[2] },
                /*.nef3   =*/ { ne03, (int32_t) w_norm->ne[3] },
                /*.nbf1   =*/ { nb01, w_norm->nb[1] },
                /*.nbf2   =*/ { nb02, w_norm->nb[2] },
                /*.nbf3   =*/ { nb03, w_norm->nb[3] },
                /*.scale =*/ 1.0f,
            };

            auto pipeline = ggml_metal_library_get_pipeline_norm(lib, norm, 2);

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &nargs, sizeof(nargs), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),      1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w_norm), 2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),      3);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul),    4);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth_norm, 1, 1);
        }

        ggml_metal_op_concurrency_reset(ctx);

        {
            static const int nr0_env = getenv("QWEN4_HC_XN_NR0") ? atoi(getenv("QWEN4_HC_XN_NR0")) : 1;
            const int nr0 = nt > 1 ? 2 : nr0_env;
            char name[256];
            if (nt > 1 && !(hc_split & 1)) {
                snprintf(name, 256, "kernel_qwen4exp_hc_down_xn_nt%d_q8_0", nt);
            } else {
                snprintf(name, 256, "kernel_qwen4exp_hc_down_xn_q8_0_nr%d", nr0);
            }
            ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, name);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
            }

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul),          1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(down->src[0]), 2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sc),           3);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float)*nr0, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, (args.n_rows + nr0 - 1)/nr0, nt > 1 && !(hc_split & 1) ? 1 : nt, 1, 32, N_SG_Q8_0, 1);
        }
    } else {

    // the per-stream scales go to the hc_up output: an intermediate that the group keeps allocated, that no fused
    // kernel writes, and that cannot share memory with another node of the group (a matmul is never in place)
    {
        auto pipeline = ggml_metal_library_get_pipeline_qwen4exp_hc_rms(lib);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),    1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(up),   2);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);

        if (!(hc_skip & 1)) {
        ggml_metal_encoder_dispatch_threadgroups(enc, args.n_hc, nt, 1, nth_norm, 1, 1);
        }
    }

    ggml_metal_op_concurrency_reset(ctx);

    {
        auto pipeline = ggml_metal_library_get_pipeline_qwen4exp_hc_down(lib);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),            1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w_norm),       2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(down->src[0]), 3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul),          4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sc),           5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(up),           6);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

        if (!(hc_skip & 2)) {
        ggml_metal_encoder_dispatch_threadgroups(enc, (args.n_rows + pipeline.nr0 - 1)/pipeline.nr0, nt, 1, 32, pipeline.nsg, 1);
        }
    }

    }

    ggml_metal_op_concurrency_reset(ctx);

    if (getenv("GGML_METAL_OP_PROFILE")) {
        ggml_metal_encoder_profile_next(enc, "QWEN4 hc_up_pre");
    }

    if (nt > 1 && !(hc_split & 2)) {
        char name[256];
        snprintf(name, 256, "kernel_qwen4exp_hc_up_pre_nt%d_q8_0", nt);
        ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, name);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        }

        const int nsg = 4;

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sc),         1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(up->src[0]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul),        3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pre),        4);

        ggml_metal_encoder_dispatch_threadgroups(enc, (args.n_embd + nsg - 1)/nsg, 1, 1, 32, nsg, 1);
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_qwen4exp_hc_up_pre(lib);

        const int nsg = 4;

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sc),         1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(up->src[0]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul),        3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pre),        4);

        if (!(hc_skip & 4)) {
        ggml_metal_encoder_dispatch_threadgroups(enc, (args.n_embd + nsg - 1)/nsg, nt, 1, 32, nsg, 1);
        }
    }

}

static int ggml_metal_op_qwen4exp_hc_mix(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 7);

    ggml_metal_op_qwen4exp_hc_mix_encode(ctx, idx, true);

    return n_fuse;
}

// DSV4_HC_POST (without comb) of several tokens followed by an HC mix: the post and the mix's rms_norm + mul in one kernel
static bool ggml_metal_fusion_check_qwen4exp_post_hc_mix(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    static const bool off = getenv("GGML_QWEN4_POST_HC_MIX_OFF") != nullptr;
    if (off) {
        return false;
    }

    const ggml_tensor * post = nodes[0], * norm = nodes[1];
    const ggml_tensor * x = post->src[0], * res = post->src[1], * pc = post->src[2];
    if (post->src[3] || norm->src[0] != post || post->type != GGML_TYPE_F32 || !ggml_is_contiguous(post) || post->ne[0] != 2048 ||
            post->ne[1] != 4 || post->ne[2] < 2 || post->ne[2] > 4 || post->ne[3] != 1 ||
            x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[0] != 2048 || x->ne[1] != post->ne[2] || (x->nb[1] % 16) != 0 ||
            res->type != GGML_TYPE_F32 || res->nb[0] != sizeof(float) || (res->nb[1] % 16) != 0 || (res->nb[2] % 16) != 0 ||
            pc->type != GGML_TYPE_F32) {
        return false;
    }
    // the mix's own checks, on its nodes
    if (!ggml_metal_fusion_check_qwen4exp_hc_mix(fusion, nodes + 1, gf, node_idxs, idx + 1, mode)) {
        return false;
    }
    const ggml_tensor * mul = nodes[2];
    const ggml_tensor * w_norm = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    return (w_norm->nb[1] % 16) == 0 && (mul->nb[1] % 16) == 0 && (mul->nb[2] % 16) == 0;
}

// the same with the 2*sigmoid(inject) of its weights in front (UNARY, SCALE): the kernel computes them
static bool ggml_metal_fusion_check_qwen4exp_post_hc_mix_inj(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    // GGML_QWEN4_POST_INJ_OFF=1 off, =2 on even graph computes only (in-process A/B: odd graphs run the fusion)
    static const int off = getenv("GGML_QWEN4_POST_INJ_OFF") ? atoi(getenv("GGML_QWEN4_POST_INJ_OFF")) : 0;
    if (off == 1 || (off == 2 && !(ggml_metal_experiment_step & 1))) {
        return false;
    }

    const ggml_tensor * sig = nodes[0], * sc = nodes[1], * post = nodes[2];
    const ggml_tensor * inj = sig->src[0];
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sc->src[0] != sig || post->src[2] != sc ||
            inj->type != GGML_TYPE_F32 || inj->ne[0] != 4 || inj->nb[0] != sizeof(float) || inj->ne[1] != post->ne[2] ||
            (inj->nb[1] % 16) != 0 || (inj->view_offs % 16) != 0 || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_metal_fusion_check_qwen4exp_post_hc_mix(fusion, nodes + 2, gf, node_idxs, idx + 2, mode)) {
        return false;
    }
    const int hi = node_idxs[idx + 9];
    return ggml_metal_fusion_uses_confined(gf, node_idxs[idx + 0], hi, nodes, 10) &&
           ggml_metal_fusion_uses_confined(gf, node_idxs[idx + 1], hi, nodes, 10);
}

static int ggml_metal_op_qwen4exp_post_hc_mix(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 8 || n_fuse == 10);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * sc = n_fuse == 10 ? ctx->node(idx + 1) : nullptr;
    const ggml_tensor * inj = n_fuse == 10 ? ctx->node(idx)->src[0] : nullptr;
    if (n_fuse == 10) {
        idx += 2;
    }

    const ggml_tensor * post = ctx->node(idx + 0);
    const ggml_tensor * norm = ctx->node(idx + 1);
    const ggml_tensor * mul  = ctx->node(idx + 2);
    const ggml_tensor * w_norm = mul->src[0] == norm ? mul->src[1] : mul->src[0];

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));

    ggml_metal_kargs_qwen4exp_post_rms args = {
        /*.nb_x1  =*/ post->src[0]->nb[1],
        /*.nb_r1  =*/ post->src[1]->nb[1],
        /*.nb_r2  =*/ post->src[1]->nb[2],
        /*.nb_p0  =*/ post->src[2]->nb[0],
        /*.nb_p1  =*/ post->src[2]->nb[1],
        /*.nb_d1  =*/ post->nb[1],
        /*.nb_d2  =*/ post->nb[2],
        /*.nb_wn1 =*/ w_norm->nb[1],
        /*.nb_xn1 =*/ mul->nb[1],
        /*.nb_xn2 =*/ mul->nb[2],
        /*.eps    =*/ eps,
        /*.n_embd =*/ (int32_t) post->ne[0],
        /*.inj       =*/ inj != nullptr,
        /*.inj_scale =*/ sc ? ggml_get_op_params_f32(sc, 0) : 0.0f,
        /*.inj_bias  =*/ sc ? ggml_get_op_params_f32(sc, 1) : 0.0f,
    };
    if (inj) {
        args.nb_p0 = inj->nb[0];
        args.nb_p1 = inj->nb[1];
    }

    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_qwen4exp_post_rms");

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(post->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(post->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(inj ? inj : post->src[2]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w_norm),       4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(post),         5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul),          6);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, post->ne[1], post->ne[2], 1, 512, 1, 1);

    ggml_metal_op_qwen4exp_hc_mix_encode(ctx, idx + 1, false);

    return n_fuse;
}


// the nodes of ggml_metal_fusion_check_qwen4exp_moe: the up kernel (with the shared gate and the inject weights in an
// extra threadgroup), then the down kernel with the weighted sum, the gated shared output and DSV4_HC_POST
static int ggml_metal_op_qwen4exp_moe(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 23 || n_fuse == 29);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    // the 29-node variant starts with the top-k routing (SOFT_MAX .. DIV), recomputed inside the up kernel
    const ggml_tensor * tk_soft = n_fuse == 29 ? ctx->node(idx) : nullptr;
    const ggml_tensor * tk_div  = n_fuse == 29 ? ctx->node(idx + 5) : nullptr;
    const ggml_tensor * tk_clamp_node = n_fuse == 29 ? ctx->node(idx + 4) : nullptr;
    if (n_fuse == 29) {
        idx += 6;
    }

    const ggml_tensor * gate = ctx->node(idx + 0);
    const ggml_tensor * up   = ctx->node(idx + 1);
    const ggml_tensor * glu  = ctx->node(idx + 2);
    const ggml_tensor * down = ctx->node(idx + 3);
    const ggml_tensor * wmul = ctx->node(idx + 4);
    const ggml_tensor * sg   = ctx->node(idx + 12);
    const ggml_tensor * su   = ctx->node(idx + 13);
    const ggml_tensor * sglu = ctx->node(idx + 14);
    const ggml_tensor * sd   = ctx->node(idx + 15);
    const ggml_tensor * sgate = ctx->node(idx + 16);
    const ggml_tensor * ssig = ctx->node(idx + 17);
    const ggml_tensor * isig = ctx->node(idx + 20);
    const ggml_tensor * isc  = ctx->node(idx + 21);
    const ggml_tensor * post = ctx->node(idx + 22);

    const ggml_tensor * residual = post->src[1];

    const int nt = (int) gate->src[2]->ne[1];

    ggml_metal_kargs_qwen4exp_moe args = {
        /*.n_embd      =*/ (int32_t) gate->src[0]->ne[0],
        /*.n_ff        =*/ (int32_t) gate->src[0]->ne[1],
        /*.n_used      =*/ (int32_t) gate->src[2]->ne[0],
        /*.nb_gate_e1  =*/ gate->src[0]->nb[1],
        /*.nb_gate_e2  =*/ gate->src[0]->nb[2],
        /*.nb_up_e1    =*/ up->src[0]->nb[1],
        /*.nb_up_e2    =*/ up->src[0]->nb[2],
        /*.nb_down_e1  =*/ down->src[0]->nb[1],
        /*.nb_down_e2  =*/ down->src[0]->nb[2],
        /*.nb_gate_sh1 =*/ sg->src[0]->nb[1],
        /*.nb_up_sh1   =*/ su->src[0]->nb[1],
        /*.nb_down_sh1 =*/ sd->src[0]->nb[1],
        /*.nb_res1     =*/ residual->nb[1],
        /*.nb_dst1     =*/ post->nb[1],
        /*.post_scale  =*/ ggml_get_op_params_f32(isc, 0),
        /*.post_bias   =*/ ggml_get_op_params_f32(isc, 1),
        /*.nb_x1       =*/ gate->src[1]->nb[2],
        /*.nb_ids1     =*/ gate->src[2]->nb[1],
        /*.nb_ge2      =*/ glu->nb[2],
        /*.nb_gs1      =*/ sglu->nb[1],
        /*.nb_inj1     =*/ isig->src[0]->nb[1],
        /*.nb_sig1     =*/ ssig->nb[1],
        /*.nb_post1    =*/ isc->nb[1],
        /*.nb_w2       =*/ wmul->src[1]->nb[2],
        /*.nb_res2     =*/ residual->nb[2],
        /*.nb_dst2     =*/ post->nb[2],
        /*.nt          =*/ (int32_t) gate->src[2]->ne[1],
        /*.has_topk    =*/ tk_soft != nullptr,
        /*.tk_clamp    =*/ tk_clamp_node ? ggml_get_op_params_f32(tk_clamp_node, 0) : 0.0f,
        /*.tk_bias     =*/ 0.0f,
        /*.tk_scale    =*/ 1.0f,
        /*.nb_lg1      =*/ tk_soft ? tk_soft->src[0]->nb[1] : 0,
        /*.dbg         =*/ getenv("QWEN4_MOE_DBG") ? atoi(getenv("QWEN4_MOE_DBG")) : 0,
        /*.dedup       =*/ 0,
    };

    // several tokens: the up kernel reads each unique expert once for all its tokens (verify -0.06 ms; QWEN4_MOE_UQ=0
    // off, =2 on odd graphs only)
    {
        static const int uq = getenv("QWEN4_MOE_UQ") ? atoi(getenv("QWEN4_MOE_UQ")) : 1;
        args.dedup = nt > 1 && !tk_soft && ggml_metal_qwen4exp_moe_nr_up() == 1 && args.n_used*nt <= 32 &&
                     (uq == 1 || (uq == 2 && (ggml_metal_experiment_step & 1)));
    }

    const bool q8 = gate->src[0]->type == GGML_TYPE_Q8_0;

    // EXPERIMENT: QWEN4_MOE_DD=1 reads an expert selected by several tokens once (measured slower: the second read
    // of an expert hits the system cache anyway, and the dedup costs parallelism)
    static const int moe_dd = getenv("QWEN4_MOE_DD") ? atoi(getenv("QWEN4_MOE_DD")) : 0;
    const bool dd = nt > 1 && moe_dd && !tk_soft && !q8;

    {
        // EXPERIMENT: QWEN4_MOE_UP_TG=1 stages the routed rows in threadgroup memory (=2 on odd graphs only)
        static const int up_tg = getenv("QWEN4_MOE_UP_TG") ? atoi(getenv("QWEN4_MOE_UP_TG")) : 0;
        const bool tg = !dd && !q8 && !tk_soft && ggml_metal_qwen4exp_moe_nr_up() == 1 && (up_tg == 1 || (up_tg == 2 && (ggml_metal_experiment_step & 1)));

        auto pipeline = dd ? ggml_metal_library_get_pipeline_qwen4exp_moe_named(lib, "kernel_qwen4exp_moe_up_dd")
                      : tg ? ggml_metal_library_get_pipeline_qwen4exp_moe_named(lib, "kernel_qwen4exp_moe_up_tg")
                      : q8 ? ggml_metal_library_get_pipeline_qwen4exp_moe_named(lib, "kernel_qwen4exp_moe_up_q8_nr1")
                           : ggml_metal_library_get_pipeline_qwen4exp_moe_up(lib);
        if (tg) {
            pipeline.smem = std::max<size_t>(2*4*(args.n_embd/256)*210, 32*sizeof(float)*N_R0_Q8_0);
        }

        const int n_tg = args.n_used*args.n_ff/((dd ? 1 : ggml_metal_qwen4exp_moe_nr_up())*4) + args.n_ff/N_R0_Q8_0 + 1;

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gate->src[1]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gate->src[2]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gate->src[0]), 3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(up->src[0]),   4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sg->src[0]),   5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(su->src[0]),   6);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(glu),          7);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sglu),         8);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sgate->src[0]), 9);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(isig->src[0]), 10);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ssig),         11);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(isc),          12);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(tk_soft ? tk_soft->src[0] : isc), 13);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(tk_div  ? tk_div : isc),          14);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

        // EXPERIMENT: QWEN4_MOE_SKIP=<bitmask> leaves out the up (1) or down (2) kernel on odd graph computes
        static const int moe_skip = getenv("QWEN4_MOE_SKIP") ? atoi(getenv("QWEN4_MOE_SKIP")) : 0;
        if (!((ggml_metal_experiment_step & 1) && (moe_skip & 1))) {
        ggml_metal_encoder_dispatch_threadgroups(enc, n_tg, nt, 1, 32, 4, 1);
        }
    }

    ggml_metal_op_concurrency_reset(ctx);

    if (getenv("GGML_METAL_OP_PROFILE")) {
        ggml_metal_encoder_profile_next(enc, "QWEN4 moe_down");
    }

    {
        // EXPERIMENT: QWEN4_MOE_DOWN_V=1 runs several tokens through the 16-byte-load down kernel, RB rows per threadgroup
        // (=2 on odd graphs only; QWEN4_MOE_DOWN_RB rows). Off: it sums in another order than the one-token kernel, so a
        // verify row was not the decode step of its token, and the one-token kernel over the tokens is as fast
        static const int down_v  = getenv("QWEN4_MOE_DOWN_V")  ? atoi(getenv("QWEN4_MOE_DOWN_V"))  : 0;
        static const int down_rb = getenv("QWEN4_MOE_DOWN_RB") ? atoi(getenv("QWEN4_MOE_DOWN_RB")) : 4;
        const bool v = !dd && nt > 1 && args.n_ff == 512 && (down_v == 1 || (down_v == 2 && (ggml_metal_experiment_step & 1)));

        char vname[64];
        snprintf(vname, sizeof(vname), "kernel_qwen4exp_moe_down_v_rb%d", down_rb);

        auto pipeline = dd ? ggml_metal_library_get_pipeline_qwen4exp_moe_named(lib, "kernel_qwen4exp_moe_down_dd")
                       : v ? ggml_metal_library_get_pipeline_qwen4exp_moe_named(lib, vname)
                      : q8 ? ggml_metal_library_get_pipeline_qwen4exp_moe_named(lib, "kernel_qwen4exp_moe_down_q8_nr2_e")
                           : ggml_metal_library_get_pipeline_qwen4exp_moe_down(lib);

        const int n_tg = dd ? args.n_embd : v ? args.n_embd/down_rb : args.n_embd/ggml_metal_qwen4exp_moe_nr_down();

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gate->src[2]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(wmul->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(down->src[0]), 3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(glu),          4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sd->src[0]),   5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sglu),         6);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ssig),         7);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(residual),     8);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(isc),          9);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(post),         10);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, dd ? (4*8 + 4*N_SG_Q8_0)*sizeof(float) :
                v ? (size_t) GGML_PAD((8 + N_SG_Q8_0)*down_rb*sizeof(float), 16) : pipeline.smem, 0);

        static const int moe_skip = getenv("QWEN4_MOE_SKIP") ? atoi(getenv("QWEN4_MOE_SKIP")) : 0;
        if ((ggml_metal_experiment_step & 1) && (moe_skip & 2)) {
        } else if (dd) {
            ggml_metal_encoder_dispatch_threadgroups(enc, n_tg, 1, 1, 32, args.n_used*nt, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, n_tg, nt, 1, 32, args.n_used, 1);
        }
    }

    return n_fuse;
}

// a zero counter for the last-threadgroup handoff of kernel_qwen4exp_router; the threadgroup that uses it resets it.
// Freed at exit, before the device checks that no buffer is left in its residency sets
static ggml_metal_buffer_t g_qwen4exp_counter = nullptr;

static void ggml_metal_qwen4exp_counter_free() {
    if (g_qwen4exp_counter) {
        ggml_metal_buffer_free(g_qwen4exp_counter);
        g_qwen4exp_counter = nullptr;
    }
}

static ggml_metal_buffer_id ggml_metal_qwen4exp_counter(ggml_metal_device_t dev) {
    ggml_metal_buffer_t & buf = g_qwen4exp_counter;
    static ggml_tensor t;
    if (!buf) {
        buf = ggml_metal_buffer_init(dev, 4096, true);
        atexit(ggml_metal_qwen4exp_counter_free);
        GGML_ASSERT(buf);
        ggml_metal_buffer_clear(buf, 0);
        memset(&t, 0, sizeof(t));
        t.type  = GGML_TYPE_I32;
        t.ne[0] = 16; t.ne[1] = t.ne[2] = t.ne[3] = 1;
        t.nb[0] = sizeof(int32_t); t.nb[1] = t.nb[2] = t.nb[3] = 16*sizeof(int32_t);
        t.data  = ggml_metal_buffer_get_base(buf);
        snprintf(t.name, sizeof(t.name), "qwen4exp_counter");
    }
    return ggml_metal_buffer_get_id(buf, &t);
}

// the router matmul and the top-k routing in front of the 23-node MoE: the router kernel also routes (its last
// threadgroup) into the ids and weights the MoE reads
static bool ggml_metal_fusion_check_qwen4exp_router_topk(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    static const bool off = getenv("GGML_QWEN4_ROUTER_OFF") != nullptr;
    if (off) {
        return false;
    }

    const ggml_tensor * mm = nodes[0], * soft = nodes[1], * sort = nodes[2], * rows = nodes[3], * sum = nodes[4], * clamp = nodes[5], * div = nodes[6];
    const ggml_tensor * w = mm->src[0], * x = mm->src[1];
    if (w->type != GGML_TYPE_F32 || w->ne[0] != 2048 || w->ne[1] != 256 || w->nb[0] != sizeof(float) || (w->nb[1] % 16) != 0 ||
            w->ne[2] != 1 || w->ne[3] != 1 || x->type != GGML_TYPE_F32 || x->ne[0] != 2048 || x->nb[0] != sizeof(float) ||
            (x->nb[1] % 16) != 0 || x->ne[1] < 1 || x->ne[1] > 4 || x->ne[2] != 1 || x->ne[3] != 1 ||
            !ggml_is_contiguous(mm) || ggml_get_src_scale(mm, 0) != nullptr || soft->src[0] != mm) {
        return false;
    }

    float scale, max_bias;
    memcpy(&scale,    (const float *) soft->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) soft->op_params + 1, sizeof(float));
    if (soft->src[1] || soft->src[2] || scale != 1.0f || max_bias != 0.0f ||
            sort->src[0] != soft || ggml_get_op_params_i32(sort, 0) != GGML_SORT_ORDER_DESC || !ggml_is_contiguous(sort) ||
            rows->src[1]->view_src != sort || rows->src[1]->view_offs != 0 || rows->src[1]->ne[0] != 8 || rows->src[0]->view_src != soft ||
            sum->src[0]->view_src != rows || clamp->src[0] != sum || ggml_get_op_params_f32(clamp, 1) != INFINITY ||
            div->src[0]->view_src != rows || div->src[1] != clamp || !ggml_is_contiguous(div) || div->ne[0] != 8 || div->ne[1] != x->ne[1]) {
        return false;
    }

    // the routing goes to the ids view of the argsort and to the normalized weights, nothing else may read the rest
    const int hi = node_idxs[idx + 6];
    for (int j = 0; j < 6; ++j) {
        if (j == 2) {
            continue;
        }
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, 7)) {
            return false;
        }
    }

    return true;
}

static int ggml_metal_op_qwen4exp_router_topk(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 7);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mm    = ctx->node(idx + 0);
    const ggml_tensor * sort  = ctx->node(idx + 2);
    const ggml_tensor * clamp = ctx->node(idx + 5);
    const ggml_tensor * div   = ctx->node(idx + 6);

    const int nt = (int) mm->src[1]->ne[1];

    ggml_metal_kargs_qwen4exp_router args = {
        /*.nb01     =*/ mm->src[0]->nb[1],
        /*.nb11     =*/ mm->src[1]->nb[1],
        /*.nb1      =*/ mm->nb[1],
        /*.nb_ids1  =*/ sort->nb[1],
        /*.nb_w1    =*/ div->nb[1],
        /*.n_tg     =*/ 128,
        /*.nt       =*/ nt,
        /*.tk_clamp =*/ ggml_get_op_params_f32(clamp, 0),
        /*.ne00     =*/ 2048,
        /*.nsg      =*/ 4,
    };

    // several tokens run on a grid over the tokens (verify -0.045 ms against a token loop in each threadgroup).
    // QWEN4_ROUTER=<v> (bit 1: one row per threadgroup, bit 2: a threadgroup per token), QWEN4_ROUTER_AB=1 odd graphs
    static const int rt_env = getenv("QWEN4_ROUTER") ? atoi(getenv("QWEN4_ROUTER")) : 2;
    static const bool rt_ab = getenv("QWEN4_ROUTER_AB") != nullptr;
    const int rt = !rt_ab || (ggml_metal_experiment_step & 1) ? rt_env : 0;
    const int rt_nr0 = (rt & 1) ? 1 : 2;
    const int rt_ntg = 256/rt_nr0;
    const int rt_ny  = (rt & 2) ? nt : 1;
    args.n_tg = rt_ntg*rt_ny;

    static const char * rt_names[4] = { "kernel_qwen4exp_router", "kernel_qwen4exp_router_nr1", "kernel_qwen4exp_router_tok", "kernel_qwen4exp_router_nr1_tok" };
    auto pipeline = ggml_metal_library_get_pipeline_named(lib, rt_names[rt & 3]);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm->src[0]),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm->src[1]),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm),          3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sort),        4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(div),         5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_qwen4exp_counter(ctx->dev), 6);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, 2*32*sizeof(float) + 16 + 4*8*(sizeof(int32_t) + sizeof(float)), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, rt_ntg, rt_ny, 1, 32, 4, 1);

    return n_fuse;
}

// ggml_metal_fusion_check_qwen4exp_out_post in one kernel
static int ggml_metal_op_qwen4exp_out_post(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 4);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mm   = ctx->node(idx + 0);
    const ggml_tensor * isig = ctx->node(idx + 1);
    const ggml_tensor * isc  = ctx->node(idx + 2);
    const ggml_tensor * post = ctx->node(idx + 3);

    ggml_metal_kargs_qwen4exp_out_post args = {
        /*.ne00    =*/ (int32_t) mm->src[0]->ne[0],
        /*.ne01    =*/ (int32_t) mm->src[0]->ne[1],
        /*.nb01    =*/ mm->src[0]->nb[1],
        /*.nb_res1 =*/ post->src[1]->nb[1],
        /*.nb_dst1 =*/ post->nb[1],
        /*.scale   =*/ ggml_get_op_params_f32(isc, 0),
        /*.bias    =*/ ggml_get_op_params_f32(isc, 1),
    };

    if (getenv("QWEN4_OUT_POST_LOG")) {
        GGML_LOG_INFO("out_post: %s w=%s [%lld,%lld] y=%s inj=%s res=%s post=%s\n", mm->name, mm->src[0]->name,
                (long long) mm->src[0]->ne[0], (long long) mm->src[0]->ne[1], mm->src[1]->name, isig->src[0]->name, post->src[1]->name, post->name);
    }

    // EXPERIMENT: QWEN4_OUT_POST_DBG=1 encodes the original nodes first, =2 only the original nodes
    static const int dbg = getenv("QWEN4_OUT_POST_DBG") ? atoi(getenv("QWEN4_OUT_POST_DBG")) : 0;
    if (dbg) {
        GGML_ASSERT(ggml_metal_op_mul_mat_impl(ctx, idx) == 1);
        for (int j = 1; j < 4; ++j) {
            ggml_metal_op_concurrency_reset(ctx);
            GGML_ASSERT(ggml_metal_op_encode_impl(ctx, idx + j) == 1);
        }
        ggml_metal_op_concurrency_reset(ctx);
        if (dbg == 2) {
            return n_fuse;
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_qwen4exp_out_post(lib);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm->src[0]),   1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm->src[1]),   2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(isig->src[0]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(post->src[1]), 4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(post),         5);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, args.ne01/pipeline.nr0, 1, 1, 32, pipeline.nsg, 1);

    return n_fuse;
}

// ggml_metal_fusion_check_qwen4exp_gdn_gates in one kernel
static int ggml_metal_op_qwen4exp_gdn_gates(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 5);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mm  = ctx->node(idx + 0);
    const ggml_tensor * add = ctx->node(idx + 1);
    const ggml_tensor * mul = ctx->node(idx + 3);
    const ggml_tensor * sig = ctx->node(idx + 4);

    ggml_metal_kargs_qwen4exp_gdn_gates args = {
        /*.ne00    =*/ (int32_t) mm->src[0]->ne[0],
        /*.n_heads =*/ (int32_t) (mm->src[0]->ne[1]/2),
        /*.nb01    =*/ mm->src[0]->nb[1],
        /*.nb_y1   =*/ mm->src[1]->nb[1],
        /*.nb_b1   =*/ sig->nb[2],
        /*.nb_g1   =*/ mul->nb[1],
    };

    const int nt = (int) mm->src[1]->ne[1];

    auto pipeline = ggml_metal_library_get_pipeline_qwen4exp_gdn_gates(lib);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm->src[0]),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm->src[1]),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add->src[1]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul->src[1]), 4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sig),         5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul),         6);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, mm->src[0]->ne[1]/pipeline.nr0, nt, 1, 32, pipeline.nsg, 1);

    return n_fuse;
}

// ggml_metal_fusion_check_qwen4exp_gdn_out_gate in one kernel
static int ggml_metal_op_qwen4exp_gdn_out_gate(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 4);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * norm = ctx->node(idx + 0);
    const ggml_tensor * mul  = ctx->node(idx + 1);
    const ggml_tensor * act  = ctx->node(idx + 2);
    const ggml_tensor * out  = ctx->node(idx + 3);

    const ggml_tensor * x = norm->src[0];

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));

    ggml_metal_kargs_qwen4exp_gdn_out_gate args = {
        /*.ne00  =*/ (int32_t) x->ne[0],
        /*.nb_x1 =*/ x->nb[1],
        /*.nb_z1 =*/ act->src[0]->nb[1],
        /*.nb_d1 =*/ out->nb[1],
        /*.eps   =*/ eps,
        /*.nb_x2 =*/ x->nb[2],
        /*.nb_z2 =*/ act->src[0]->nb[2],
        /*.nb_d2 =*/ out->nb[2],
    };

    // the thread count of the rms_norm kernel this replaces (ggml_metal_op_norm)
    auto pipeline_norm = ggml_metal_library_get_pipeline_norm(lib, norm, 2);
    const int ne00_t = x->ne[0]/4;
    int nth = 32;
    while (nth < ne00_t && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_norm)) {
        nth *= 2;
    }
    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_norm));
    nth = std::min(nth, (ne00_t + 31)/32*32);

    auto pipeline = ggml_metal_library_get_pipeline_qwen4exp_gdn_out_gate(lib);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),           1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(act->src[0]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out),         4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, x->ne[1], x->ne[2], 1, nth, 1, 1);

    return n_fuse;
}

// ggml_metal_fusion_check_qwen4exp_gdn_gated in one kernel
static bool ggml_metal_fusion_check_qwen4exp_gdn_conv_hist(
        const ggml_metal_fusion * fusion, const ggml_tensor * const * nodes, const ggml_cgraph * gf, const int * node_idxs,
        int idx, ggml_metal_fusion_mode mode);

// the replay conv of ggml_metal_fusion_check_qwen4exp_gdn_conv_hist, then ggml_metal_fusion_check_qwen4exp_gdn_gated_rep
// on its q, k and v: the conv runs in the gated delta net kernel, for the heads each threadgroup reads
static bool ggml_metal_fusion_check_qwen4exp_gdn_conv_gated(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    // GGML_QWEN4_GDN_CONV_GATED_OFF=1 off, =2 on odd graph computes only
    static const int off = getenv("GGML_QWEN4_GDN_CONV_GATED_OFF") ? atoi(getenv("GGML_QWEN4_GDN_CONV_GATED_OFF")) : 0;
    if (off == 1 || (off == 2 && !(ggml_metal_experiment_step & 1))) {
        return false;
    }
    if (!ggml_metal_fusion_check_qwen4exp_gdn_conv_hist(fusion, nodes, gf, node_idxs, idx, mode) ||
        !ggml_metal_fusion_check_qwen4exp_gdn_gated_rep(fusion, nodes + 10, gf, node_idxs, idx + 10, mode)) {
        return false;
    }

    const ggml_tensor * act = nodes[5], * sq = nodes[7], * sk = nodes[9], * gdn = nodes[10];
    const ggml_tensor * q = gdn->src[0], * k = gdn->src[1], * v = gdn->src[2];
    const int64_t n_qk = sq->ne[1], nt = sq->ne[2];
    // the kernel is instantiated for 2..4 tokens (a one-token replay keeps the separate conv)
    if (nt < 2 || nt > 4) {
        return false;
    }
    // q, k: the scaled normed heads [128, n_qk, nt]; v: the channels after them in the conv output
    if (q->data != sq->data || k->data != sk->data || q->ne[1] != n_qk || k->ne[1] != n_qk || q->ne[2] != nt ||
            q->nb[1] != 512 || q->nb[2] != 512*n_qk || k->nb[1] != 512 || k->nb[2] != 512*n_qk ||
            v->data != (char *) act->data + 2*128*n_qk*sizeof(float) || v->nb[1] != 512 || v->nb[2] != act->nb[1] ||
            v->ne[1] != gdn->src[3]->ne[1] || act->ne[0] != 2*128*n_qk + 128*v->ne[1] || n_qk > 64 ||
            nodes[12]->src[0]->data != sk->data || nodes[13]->src[0]->data != v->data) {
        return false;
    }

    const int hi = node_idxs[idx + 19];
    for (int j = 0; j < 10; ++j) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, 20)) {
            return false;
        }
    }
    return true;
}

static int ggml_metal_op_qwen4exp_gdn_gated(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 6 || n_fuse == 10 || n_fuse == 20);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    // 20: the conv of ggml_metal_fusion_check_qwen4exp_gdn_conv_hist in front, computed by the same kernel
    const ggml_tensor * cv_win = nullptr, * cv_cat = nullptr, * cv_cpy = nullptr, * cv_conv = nullptr, * cv_nq = nullptr,
                      * cv_sq = nullptr, * cv_sk = nullptr;
    const int n_total = n_fuse;
    if (n_fuse == 20) {
        cv_win  = ctx->node(idx + 0);
        cv_cat  = ctx->node(idx + 1);
        cv_cpy  = ctx->node(idx + 2);
        cv_conv = ctx->node(idx + 4);
        cv_nq   = ctx->node(idx + 6);
        cv_sq   = ctx->node(idx + 7);
        cv_sk   = ctx->node(idx + 9);
        idx    += 10;
        n_fuse -= 10;
    }

    const int n_store = n_fuse - 6;

    const ggml_tensor * op   = ctx->node(idx + 0);
    const ggml_tensor * norm = ctx->node(idx + 2 + n_store);
    const ggml_tensor * mul  = ctx->node(idx + 3 + n_store);
    const ggml_tensor * act  = ctx->node(idx + 4 + n_store);
    const ggml_tensor * out  = ctx->node(idx + 5 + n_store);

    const ggml_tensor * dst_cache = ctx->node(idx + 1)->src[1];

    const ggml_tensor * pk  = op->src[6];
    const ggml_tensor * pv  = op->src[7];
    const ggml_tensor * pgb = op->src[8];
    const ggml_tensor * rep = op->src[9];

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_gated_delta_net args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne20 =*/ ne20,
        /*.ne21 =*/ ne21,
        /*.ne22 =*/ ne22,
        /*.ne23 =*/ ne23,
        /*.nb20 =*/ nb20,
        /*.nb21 =*/ nb21,
        /*.nb22 =*/ nb22,
        /*.nb23 =*/ nb23,
        /*.ns02 =*/ (int32_t) (nb02/sizeof(float)),
        /*.ns12 =*/ (int32_t) (nb12/sizeof(float)),
        /*.ns22 =*/ (int32_t) (nb22/sizeof(float)),
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.nb_out =*/ dst_cache->nb[2]/sizeof(float),
        /*.n_pend =*/ pk  ? ggml_get_op_params_i32(op, 1) : 0,
        /*.keep   =*/ pk  ? ggml_get_op_params_i32(op, 2) : 0,
        /*.nb61   =*/ pk  ? pk->nb[1]  : 0,
        /*.nb62   =*/ pk  ? pk->nb[2]  : 0,
        /*.nb63   =*/ pk  ? pk->nb[3]  : 0,
        /*.nb71   =*/ pv  ? pv->nb[1]  : 0,
        /*.nb72   =*/ pv  ? pv->nb[2]  : 0,
        /*.nb73   =*/ pv  ? pv->nb[3]  : 0,
        /*.nb81   =*/ pgb ? pgb->nb[1] : 0,
        /*.nb82   =*/ pgb ? pgb->nb[2] : 0,
        /*.nb83   =*/ pgb ? pgb->nb[3] : 0,
    };

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));

    const ggml_tensor * x = norm->src[0];

    ggml_metal_kargs_qwen4exp_gdn_out_gate args_og = {
        /*.ne00  =*/ (int32_t) x->ne[0],
        /*.nb_x1 =*/ x->nb[1],
        /*.nb_z1 =*/ act->src[0]->nb[1],
        /*.nb_d1 =*/ out->nb[1],
        /*.eps   =*/ eps,
        /*.nb_x2 =*/ x->nb[2],
        /*.nb_z2 =*/ act->src[0]->nb[2],
        /*.nb_d2 =*/ out->nb[2],
    };

    auto pipeline = ggml_metal_library_get_pipeline_qwen4exp_gdn_gated(lib, pk != nullptr);
    if (cv_win) {
        char name[64];
        snprintf(name, sizeof(name), "kernel_qwen4exp_gdn_conv_gated_nt%d", (int) ne22);
        const char * base = name;
        char pname[96];
        snprintf(pname, sizeof(pname), "%s_ne20=128", base);
        pipeline = ggml_metal_library_get_pipeline(lib, pname);
        if (!pipeline.pipeline) {
            ggml_metal_cv_t cvv = ggml_metal_cv_init();
            ggml_metal_cv_set_int16(cvv, 128, FC_GATED_DELTA_NET + 0);
            pipeline = ggml_metal_library_compile_pipeline(lib, base, pname, cvv);
            ggml_metal_cv_free(cvv);
        }
    }
    GGML_ASSERT(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= 1024);

    int ida = 0;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args,    sizeof(args),               ida++);
    ggml_metal_encoder_set_bytes   (enc, &args_og, sizeof(args_og),            ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cv_win ? cv_win->src[0] : op->src[0]), ida++); // q | conv history
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cv_win ? cv_win->src[1] : op->src[1]), ida++); // k | its window
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cv_win ? cv_cat->src[1] : op->src[2]), ida++); // v | new inputs
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++); // gate
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++); // beta
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++); // state
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst_cache),  ida++); // state_out
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pk  ? pk  : op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pv  ? pv  : op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pgb ? pgb : op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rep ? rep : op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul->src[1]), ida++); // w
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(act->src[0]), ida++); // z
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out),         ida++);

    ggml_metal_kargs_qwen4exp_gdn_store args_st = {};
    args_st.n_share = op->src[2]->ne[1]/op->src[1]->ne[1];
    for (int i = 0; i < n_store; ++i) {
        const ggml_tensor * c = ctx->node(idx + 2 + i);
        args_st.n_st     = c->src[0]->ne[2];
        args_st.ne0[i]   = c->src[0]->ne[0];
        args_st.s_nb1[i] = c->src[0]->nb[1];
        args_st.s_nb2[i] = c->src[0]->nb[2];
        args_st.d_nb1[i] = c->src[1]->nb[1];
        args_st.d_nb2[i] = c->src[1]->nb[2];
    }
    ggml_metal_encoder_set_bytes(enc, &args_st, sizeof(args_st), ida++);
    for (int i = 0; i < 4; ++i) {
        // with the conv: the conv weights and the new history in place of the k and v sources (read from threadgroup memory)
        const ggml_tensor * t = cv_win && i == 0 ? cv_conv->src[1] : cv_win && i == 1 ? cv_cpy->src[1] :
                                n_store ? ctx->node(idx + 2 + i)->src[0] : op->src[0];
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(t), ida++);
    }
    for (int i = 0; i < 4; ++i) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(n_store ? ctx->node(idx + 2 + i)->src[1] : out), ida++);
    }
    // the key head counters after the one of kernel_qwen4exp_router
    ggml_metal_buffer_id cnt = ggml_metal_qwen4exp_counter(ctx->dev);
    cnt.offs += 64*sizeof(uint32_t);
    ggml_metal_encoder_set_buffer(enc, cnt, ida++);

    if (cv_win) {
        float eps;
        memcpy(&eps, cv_nq->op_params, sizeof(float));
        ggml_metal_kargs_qwen4exp_gdn_conv_in cargs = {
            /*.n_qk    =*/ (int32_t) cv_nq->src[0]->ne[1],
            /*.n_dst   =*/ (int32_t) cv_cpy->src[0]->ne[1],
            /*.nb_h1   =*/ cv_win->src[0]->nb[1],
            /*.nb_hd1  =*/ cv_cpy->src[1]->nb[1],
            /*.nb_x1   =*/ cv_cat->src[1]->nb[1],
            /*.nb_w1   =*/ cv_conv->src[1]->nb[1],
            /*.eps     =*/ eps,
            /*.scale_q =*/ ggml_get_op_params_f32(cv_sq, 0),
            /*.scale_k =*/ ggml_get_op_params_f32(cv_sk, 0),
        };
        ggml_metal_encoder_set_bytes(enc, &cargs, sizeof(cargs), ida++);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, (4*128 + 8 + 3*ne22*128 + 4)*sizeof(float), 0);
    } else {
        ggml_metal_encoder_set_threadgroup_memory_size(enc, (4*128 + 4)*sizeof(float), 0);
    }

    ggml_metal_encoder_dispatch_threadgroups(enc, ne21, 1, 1, 32, 32, 1);

    return n_total;
}

// ggml_metal_fusion_check_qwen4exp_gdn_conv in one kernel
static int ggml_metal_op_qwen4exp_gdn_conv(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 8 || n_fuse == 12);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int o = n_fuse - 8;

    const ggml_tensor * cat  = ctx->node(idx + 0);
    const ggml_tensor * cpy  = ctx->node(idx + 1);
    const ggml_tensor * conv = ctx->node(idx + 2 + o);
    const ggml_tensor * act  = ctx->node(idx + 3 + o);
    const ggml_tensor * nq   = ctx->node(idx + 4 + o);
    const ggml_tensor * sq   = ctx->node(idx + 5 + o);
    const ggml_tensor * sk   = ctx->node(idx + 7 + o);

    // the recurrent state copies of the multi-token variant, through their own encoders
    for (int j = 2; j < 2 + o; ++j) {
        GGML_ASSERT(ggml_metal_op_encode_impl(ctx, idx + j) == 1);
    }

    float eps;
    memcpy(&eps, nq->op_params, sizeof(float));

    ggml_metal_kargs_qwen4exp_gdn_conv args = {
        /*.n_qk_heads =*/ (int32_t) nq->src[0]->ne[1],
        /*.nb_s1      =*/ cat->src[0]->nb[1],
        /*.nb_x0      =*/ cat->src[1]->nb[1],
        /*.nb_w1      =*/ conv->src[1]->nb[1],
        /*.nb_so1     =*/ 3*sizeof(float),
        /*.nb_q1      =*/ sq->nb[1],
        /*.nb_k1      =*/ sk->nb[1],
        /*.eps        =*/ eps,
        /*.scale_q    =*/ ggml_get_op_params_f32(sq, 0),
        /*.scale_k    =*/ ggml_get_op_params_f32(sk, 0),
        /*.nb_xt      =*/ cat->src[1]->nb[0],
        /*.nb_co1     =*/ act->nb[1],
        /*.nb_q2      =*/ sq->nb[2],
        /*.nb_k2      =*/ sk->nb[2],
    };

    const int nt = (int) cat->src[1]->ne[0];

    ggml_metal_pipeline_with_params pipeline;
    if (nt == 1) {
        pipeline = ggml_metal_library_get_pipeline_qwen4exp_gdn_conv(lib);
    } else {
        char name[256];
        snprintf(name, 256, "kernel_qwen4exp_gdn_conv_nt%d", nt);
        pipeline = ggml_metal_library_get_pipeline(lib, name);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        }
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cat->src[0]),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cat->src[1]),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(conv->src[1]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cpy->src[1]),  4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(act),          5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sq),           6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sk),           7);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, conv->src[1]->ne[1]/128, 1, 1, 32, 1, 1);

    return n_fuse;
}

// the replay variant (rs_replay) of ggml_metal_fusion_check_qwen4exp_gdn_conv: GET_ROWS (the window columns of the
// history) -> CONCAT with the new tokens (channels first) -> CPY of the last taps into the history -> CONT of the
// transpose -> SSM_CONV -> silu -> the q and k norms. Several tokens of one sequence
static bool ggml_metal_fusion_check_qwen4exp_gdn_conv_hist(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    static const bool off = getenv("GGML_QWEN4_GDN_CONV_OFF") != nullptr;
    if (off) {
        return false;
    }

    const ggml_tensor * win = nodes[0], * cat = nodes[1], * cpy = nodes[2], * cin = nodes[3], * conv = nodes[4], * act = nodes[5];
    const ggml_tensor * nq = nodes[6], * sq = nodes[7], * nk = nodes[8], * sk = nodes[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * x    = cat->src[1];
    const int64_t C  = hist->ne[0];
    const int64_t nt = x->ne[1];
    if (hist->type != GGML_TYPE_F32 || hist->nb[0] != sizeof(float) || hist->ne[2] != 1 || win->src[1]->type != GGML_TYPE_I32 ||
            win->src[1]->ne[0] != 3 || win->ne[1] != 3 || win->ne[2] != 1 || !ggml_is_contiguous(win->src[1])) {
        return false;
    }
    if (ggml_get_op_params_i32(cat, 0) != 1 || cat->src[0] != win || x->type != GGML_TYPE_F32 || x->ne[0] != C || x->nb[0] != sizeof(float) ||
            nt < 1 || nt > 4 || x->ne[2] != 1 || cat->ne[1] != 3 + nt || !ggml_is_contiguous(cat) || C % 128 != 0) {
        return false;
    }
    // the store of the last n_dst taps
    const ggml_tensor * cs = cpy->src[0], * cd = cpy->src[1];
    const int64_t n_dst = cs->ne[1];
    if (cs->view_src != cat || cs->ne[0] != C || n_dst < 1 || n_dst > 3 + nt || cs->view_offs != (size_t) (3 + nt - n_dst)*cat->nb[1] ||
            cs->nb[1] != cat->nb[1] || cd->type != GGML_TYPE_F32 || cd->ne[0] != C || cd->ne[1] != n_dst || cd->nb[0] != sizeof(float) ||
            cd->ne[2] != 1) {
        return false;
    }
    const ggml_tensor * tr = cin->src[0];
    if (tr->op != GGML_OP_TRANSPOSE || tr->src[0] != cat || cin->ne[0] != 3 + nt || cin->ne[1] != C || !ggml_is_contiguous(cin)) {
        return false;
    }
    const ggml_tensor * w = conv->src[1];
    if (conv->src[0] != cin || w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != C || w->nb[0] != sizeof(float) ||
            ggml_nelements(conv) != C*nt || ggml_get_unary_op(act) != GGML_UNARY_OP_SILU || act->src[0] != conv ||
            !ggml_is_contiguous(act)) {
        return false;
    }
    const ggml_tensor * qv = nq->src[0], * kv = nk->src[0];
    const int64_t n_qk = qv->ne[1];
    if (qv->view_src != act || kv->view_src != act || qv->ne[0] != 128 || kv->ne[0] != 128 || kv->ne[1] != n_qk ||
            qv->view_offs != 0 || kv->view_offs != (size_t) 128*n_qk*sizeof(float) || qv->nb[1] != 512 || kv->nb[1] != 512 ||
            qv->ne[2] != nt || kv->ne[2] != nt || 2*128*n_qk > C ||
            sq->src[0] != nq || sk->src[0] != nk || ggml_get_op_params_f32(sq, 1) != 0.0f || ggml_get_op_params_f32(sk, 1) != 0.0f ||
            !ggml_is_contiguous(sq) || !ggml_is_contiguous(sk) || (act->nb[1] % 16) != 0) {
        return false;
    }
    float eq, ek;
    memcpy(&eq, nq->op_params, sizeof(float));
    memcpy(&ek, nk->op_params, sizeof(float));
    if (eq != ek) {
        return false;
    }

    const int hi = node_idxs[idx + 9];
    for (int j : {0, 1, 3, 4, 6, 8}) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, 10)) {
            return false;
        }
    }

    return true;
}

static int ggml_metal_op_qwen4exp_gdn_conv_hist(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 10);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * win  = ctx->node(idx + 0);
    const ggml_tensor * cat  = ctx->node(idx + 1);
    const ggml_tensor * cpy  = ctx->node(idx + 2);
    const ggml_tensor * conv = ctx->node(idx + 4);
    const ggml_tensor * act  = ctx->node(idx + 5);
    const ggml_tensor * nq   = ctx->node(idx + 6);
    const ggml_tensor * sq   = ctx->node(idx + 7);
    const ggml_tensor * sk   = ctx->node(idx + 9);

    float eps;
    memcpy(&eps, nq->op_params, sizeof(float));

    ggml_metal_kargs_qwen4exp_gdn_conv_hist args = {
        /*.n_qk_heads =*/ (int32_t) nq->src[0]->ne[1],
        /*.n_dst      =*/ (int32_t) cpy->src[0]->ne[1],
        /*.nb_h1      =*/ win->src[0]->nb[1],
        /*.nb_hd1     =*/ cpy->src[1]->nb[1],
        /*.nb_x1      =*/ cat->src[1]->nb[1],
        /*.nb_w1      =*/ conv->src[1]->nb[1],
        /*.nb_co1     =*/ act->nb[1],
        /*.nb_q1      =*/ sq->nb[1],
        /*.nb_k1      =*/ sk->nb[1],
        /*.nb_q2      =*/ sq->nb[2],
        /*.nb_k2      =*/ sk->nb[2],
        /*.eps        =*/ eps,
        /*.scale_q    =*/ ggml_get_op_params_f32(sq, 0),
        /*.scale_k    =*/ ggml_get_op_params_f32(sk, 0),
    };

    char name[64];
    snprintf(name, sizeof(name), "kernel_qwen4exp_gdn_conv_hist_nt%d", (int) cat->src[1]->ne[1]);
    auto pipeline = ggml_metal_library_get_pipeline_named(lib, name);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(win->src[0]),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(win->src[1]),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cat->src[1]),  3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(conv->src[1]), 4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cpy->src[1]),  5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(act),          6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sq),           7);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sk),           8);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, conv->src[1]->ne[1]/128, 1, 1, 32, 1, 1);

    return n_fuse;
}

// the new pooled keys of the QSA indexer: GET_ROWS of the member keys -> CONT of member 0 -> ADD of members 1..3 ->
// SCALE -> RMS_NORM -> MUL -> ROPE (imrope) -> SET_ROWS into the pooled slots
static bool ggml_metal_fusion_check_qwen4exp_kpool_new(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    static const bool off = getenv("GGML_QWEN4_KPOOL_OFF") != nullptr;
    if (off) {
        return false;
    }

    const ggml_tensor * g = nodes[0], * c = nodes[1], * sc = nodes[5], * n = nodes[6], * m = nodes[7], * r = nodes[8], * sr = nodes[9];

    const ggml_tensor * keys = g->src[0];
    const int64_t D     = 128;
    const int64_t n_new = c->ne[1];
    if (keys->type != GGML_TYPE_F16 || keys->ne[0] != D || keys->nb[0] != sizeof(ggml_fp16_t) || keys->ne[2] != 1 ||
            g->src[1]->type != GGML_TYPE_I32 || !ggml_is_contiguous(g->src[1]) || g->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(g) || g->ne[1] != 4*n_new || g->ne[2] != 1 || n_new < 1) { return false;
    }
    // member j of pool i is row 4*i + j of the gathered keys
    const ggml_tensor * cs = c->src[0];
    if (cs->view_src != g || cs->view_offs != 0 || cs->ne[0] != D || cs->nb[1] != 4*g->nb[1] || !ggml_is_contiguous(c) ||
            c->ne[0] != D || ggml_nelements(c) != D*n_new) { return false;
    }
    const ggml_tensor * prev = c;
    for (int j = 1; j < 4; ++j) {
        const ggml_tensor * a = nodes[1 + j], * s = a->src[1];
        if (a->src[0] != prev || s->view_src != g || s->view_offs != (size_t) j*g->nb[1] || s->nb[1] != 4*g->nb[1] ||
                s->ne[0] != D || s->ne[1] != n_new || !ggml_are_same_shape(a, c) || !ggml_is_contiguous(a)) { return false;
        }
        prev = a;
    }
    const ggml_tensor * w = m->src[1];
    if (sc->src[0] != prev || !ggml_is_contiguous(sc) || n->src[0] != sc || m->src[0] != n || w->type != GGML_TYPE_F32 ||
            w->ne[0] != D || ggml_nelements(w) != D || !ggml_is_contiguous(w) || !ggml_is_contiguous(m)) { return false;
    }
    const int rmode = ggml_get_op_params_i32(r, 2);
    if (r->src[0]->view_src != m || r->src[0]->view_offs != 0 || !ggml_is_contiguous(r->src[0]) || r->src[2] != nullptr ||
            rmode != GGML_ROPE_TYPE_IMROPE || r->type != GGML_TYPE_F32 || !ggml_is_contiguous(r) ||
            r->src[0]->ne[0] != D || r->src[0]->ne[1] != 1 || r->src[0]->ne[2] != n_new || r->src[1]->type != GGML_TYPE_I32 ||
            r->src[1]->ne[0] != 4*n_new) { return false;
    }
    const int n_dims = ggml_get_op_params_i32(r, 1);
    const int n_offs = ggml_get_op_params_i32(r, 15);
    if (n_dims < 2 || n_dims % 2 != 0 || n_offs < 0 || n_offs % 2 != 0 || n_offs + n_dims > D) { return false;
    }
    if (sr->src[0]->view_src != r || sr->src[0]->view_offs != 0 || sr->src[0]->ne[0] != D || sr->src[0]->ne[1] != n_new ||
            sr->src[1]->type != GGML_TYPE_I64 || !ggml_is_contiguous(sr->src[1]) || sr->src[1]->ne[0] != n_new ||
            sr->type != GGML_TYPE_F16 || sr->ne[0] != D || sr->nb[0] != sizeof(ggml_fp16_t)) { return false;
    }

    const int hi = node_idxs[idx + 9];
    for (int j = 0; j < 9; ++j) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, 10)) { return false;
        }
    }

    return true;
}

static int ggml_metal_op_qwen4exp_kpool_new(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 10);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * g  = ctx->node(idx + 0);
    const ggml_tensor * c  = ctx->node(idx + 1);
    const ggml_tensor * sc = ctx->node(idx + 5);
    const ggml_tensor * n  = ctx->node(idx + 6);
    const ggml_tensor * m  = ctx->node(idx + 7);
    const ggml_tensor * r  = ctx->node(idx + 8);
    const ggml_tensor * sr = ctx->node(idx + 9);

    float eps;
    memcpy(&eps, n->op_params, sizeof(float));

    float fp[6];
    memcpy(fp, (const int32_t *) r->op_params + 5, sizeof(fp));

    ggml_metal_kargs_qwen4exp_kpool_new args = {
        /*.nb_k1       =*/ g->src[0]->nb[1],
        /*.nb_d1       =*/ sr->nb[1],
        /*.scale       =*/ ggml_get_op_params_f32(sc, 0),
        /*.bias        =*/ ggml_get_op_params_f32(sc, 1),
        /*.eps         =*/ eps,
        /*.n_new       =*/ (int32_t) c->ne[1],
        /*.sect        =*/ { ggml_get_op_params_i32(r, 11), ggml_get_op_params_i32(r, 12), ggml_get_op_params_i32(r, 13), ggml_get_op_params_i32(r, 14) },
        /*.n_dims      =*/ ggml_get_op_params_i32(r, 1),
        /*.n_offs      =*/ ggml_get_op_params_i32(r, 15),
        /*.n_ctx_orig  =*/ ggml_get_op_params_i32(r, 4),
        /*.freq_base   =*/ fp[0],
        /*.freq_scale  =*/ fp[1],
        /*.ext_factor  =*/ fp[2],
        /*.attn_factor =*/ fp[3],
        /*.beta_fast   =*/ fp[4],
        /*.beta_slow   =*/ fp[5],
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_qwen4exp_kpool_new");

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(g->src[0]),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(g->src[1]),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(m->src[1]),  3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(r->src[1]),  4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sr->src[1]), 5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sr),         6);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, (32 + 128)*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, c->ne[1], 1, 1, 32, 1, 1);

    return n_fuse;
}

// the output gate of a gated attention: CONT of the gate view of the q projection -> SIGMOID -> MUL with the
// attention output
static bool ggml_metal_fusion_check_qwen4exp_attn_gate(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    static const bool off = getenv("GGML_QWEN4_ATTN_GATE_OFF") != nullptr;
    if (off) {
        return false;
    }

    const ggml_tensor * c = nodes[0], * act = nodes[1], * mul = nodes[2];
    const ggml_tensor * g = c->src[0];
    const ggml_tensor * p = mul->src[0];
    if (g->type != GGML_TYPE_F32 || g->nb[0] != sizeof(float) || g->ne[3] != 1 || c->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(c) || ggml_nelements(c) != ggml_nelements(g) || c->ne[0] != g->ne[0]*g->ne[1] ||
            c->ne[1] != g->ne[2] || c->ne[2] != 1 || ggml_get_unary_op(act) != GGML_UNARY_OP_SIGMOID || act->src[0] != c ||
            !ggml_is_contiguous(act) || mul->src[1] != act || p->type != GGML_TYPE_F32 || !ggml_are_same_shape(p, c) ||
            p->nb[0] != sizeof(float) || !ggml_is_contiguous_rows(p) || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul)) {
        return false;
    }

    const int hi = node_idxs[idx + 2];
    for (int j = 0; j < 2; ++j) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, 3)) {
            return false;
        }
    }

    return true;
}

// the MTP draft rescore: GET_ROWS (subset row -> token id) of the top-k candidates, GET_ROWS of their Q8_0 output
// rows, MUL_MAT with the hidden state, ARGMAX, GET_ROWS of the picked token id
static bool ggml_metal_fusion_check_qwen4exp_rescore(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    static const bool off = getenv("GGML_QWEN4_RESCORE_OFF") != nullptr;
    if (off) {
        return false;
    }

    const ggml_tensor * gid = nodes[0], * grow = nodes[1], * mm = nodes[2], * am = nodes[3], * pick = nodes[4];
    const ggml_tensor * cand = gid->src[1];
    const ggml_tensor * w = grow->src[0];
    const ggml_tensor * x = mm->src[1];
    const int64_t k = cand->ne[0];
    if (gid->type != GGML_TYPE_I32 || gid->src[0]->type != GGML_TYPE_I32 || cand->type != GGML_TYPE_I32 || k < 1 || k > 32 ||
            ggml_nelements(cand) != k || !ggml_is_contiguous(cand) || gid->src[0]->ne[0] != 1 ||
            grow->src[1]->type != GGML_TYPE_I32 || grow->src[1]->data != gid->data || ggml_nelements(grow->src[1]) != k ||
            w->type != GGML_TYPE_Q8_0 || w->ne[0] % 256 != 0 ||
            mm->src[0] != grow || x->type != GGML_TYPE_F32 || ggml_nelements(x) != w->ne[0] || !ggml_is_contiguous(x) ||
            am->src[0] != mm || pick->src[1] != am || pick->src[0]->data != gid->data || pick->type != GGML_TYPE_I32 ||
            ggml_nelements(pick) != 1) {
        return false;
    }

    const int hi = node_idxs[idx + 4];
    for (int j = 0; j < 4; ++j) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, 5)) {
            return false;
        }
    }
    return true;
}

static int ggml_metal_op_qwen4exp_rescore(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 5);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * gid  = ctx->node(idx + 0);
    const ggml_tensor * grow = ctx->node(idx + 1);
    const ggml_tensor * mm   = ctx->node(idx + 2);
    const ggml_tensor * pick = ctx->node(idx + 4);

    ggml_metal_kargs_qwen4exp_rescore args = {
        /*.k      =*/ (int32_t) gid->src[1]->ne[0],
        /*.ne00   =*/ (int32_t) grow->src[0]->ne[0],
        /*.nb_ids =*/ gid->src[0]->nb[1],
        /*.nb_w1  =*/ grow->src[0]->nb[1],
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_qwen4exp_rescore");

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gid->src[1]),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gid->src[0]),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(grow->src[0]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm->src[1]),   4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pick),         5);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, 64*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 32, args.k, 1);

    return n_fuse;
}

static int ggml_metal_op_qwen4exp_attn_gate(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 3);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * c   = ctx->node(idx + 0);
    const ggml_tensor * mul = ctx->node(idx + 2);
    const ggml_tensor * g   = c->src[0];
    const ggml_tensor * p   = mul->src[0];

    ggml_metal_kargs_qwen4exp_attn_gate args = {
        /*.n_embd_head =*/ (int32_t) g->ne[0],
        /*.n           =*/ (int32_t) c->ne[0],
        /*.nb_g1       =*/ g->nb[1],
        /*.nb_g2       =*/ g->nb[2],
        /*.nb_p1       =*/ p->nb[1],
        /*.nb_d1       =*/ mul->nb[1],
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_qwen4exp_attn_gate");

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(g),   1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(p),   2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul), 3);

    const int nth = 256;
    ggml_metal_encoder_dispatch_threadgroups(enc, (args.n + nth - 1)/nth, c->ne[1], 1, nth, 1, 1);

    return n_fuse;
}

// the q or k heads of an attention layer: RMS_NORM -> MUL -> ROPE (imrope), for k also the SET_ROWS into the cache
static bool ggml_metal_fusion_check_qwen4exp_norm_rope_impl(
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              bool                      store) {
    static const bool off = getenv("GGML_QWEN4_NORM_ROPE_OFF") != nullptr;
    if (off) {
        return false;
    }

    const ggml_tensor * n = nodes[0], * m = nodes[1], * r = nodes[2];
    const ggml_tensor * x = n->src[0];
    const ggml_tensor * w = m->src[0] == n ? m->src[1] : nullptr;
    const int64_t nt = x->ne[2];
    if (!w || x->type != GGML_TYPE_F32 || x->ne[0] != 256 || x->nb[0] != sizeof(float) || x->ne[3] != 1 ||
            (x->nb[1] % 16) != 0 || (x->nb[2] % 16) != 0 || w->type != GGML_TYPE_F32 || ggml_nelements(w) != 256 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(m) || r->src[0] != m || r->src[2] != nullptr ||
            ggml_get_op_params_i32(r, 2) != GGML_ROPE_TYPE_IMROPE || r->type != GGML_TYPE_F32 || !ggml_is_contiguous(r) ||
            r->src[1]->type != GGML_TYPE_I32 || r->src[1]->ne[0] != 4*nt) {
        return false;
    }
    const int n_dims = ggml_get_op_params_i32(r, 1);
    const int n_offs = ggml_get_op_params_i32(r, 15);
    if (n_dims < 2 || n_dims % 2 != 0 || n_offs < 0 || n_offs % 2 != 0 || n_offs + n_dims > 256) {
        return false;
    }
    if (store) {
        const ggml_tensor * sr = nodes[3];
        if (sr->src[0]->view_src != r || sr->src[0]->view_offs != 0 || sr->src[0]->ne[0] != 256*x->ne[1] ||
                sr->src[0]->ne[1] != nt || sr->src[1]->type != GGML_TYPE_I64 || !ggml_is_contiguous(sr->src[1]) ||
                sr->src[1]->ne[0] != nt || sr->type != GGML_TYPE_F16 || sr->ne[0] != 256*x->ne[1] ||
                sr->nb[0] != sizeof(ggml_fp16_t)) {
            return false;
        }
    }

    const int n_fused = store ? 4 : 3;
    const int hi = node_idxs[idx + n_fused - 1];
    for (int j = 0; j < n_fused - 1; ++j) {
        if (!ggml_metal_fusion_uses_confined(gf, node_idxs[idx + j], hi, nodes, n_fused)) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_check_qwen4exp_norm_rope(
        const ggml_metal_fusion * fusion, const ggml_tensor * const * nodes, const ggml_cgraph * gf, const int * node_idxs,
        int idx, ggml_metal_fusion_mode mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    return ggml_metal_fusion_check_qwen4exp_norm_rope_impl(nodes, gf, node_idxs, idx, false);
}

static bool ggml_metal_fusion_check_qwen4exp_norm_rope_store(
        const ggml_metal_fusion * fusion, const ggml_tensor * const * nodes, const ggml_cgraph * gf, const int * node_idxs,
        int idx, ggml_metal_fusion_mode mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    return ggml_metal_fusion_check_qwen4exp_norm_rope_impl(nodes, gf, node_idxs, idx, true);
}

static int ggml_metal_op_qwen4exp_norm_rope(ggml_metal_op_t ctx, int idx, int n_fuse) {
    GGML_ASSERT(n_fuse == 3 || n_fuse == 4);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool store = n_fuse == 4;

    const ggml_tensor * n  = ctx->node(idx + 0);
    const ggml_tensor * m  = ctx->node(idx + 1);
    const ggml_tensor * r  = ctx->node(idx + 2);
    const ggml_tensor * sr = store ? ctx->node(idx + 3) : nullptr;
    const ggml_tensor * x  = n->src[0];

    float eps;
    memcpy(&eps, n->op_params, sizeof(float));

    float fp[6];
    memcpy(fp, (const int32_t *) r->op_params + 5, sizeof(fp));

    ggml_metal_kargs_qwen4exp_norm_rope args = {
        /*.n_tokens    =*/ (int32_t) x->ne[2],
        /*.nb_x1       =*/ x->nb[1],
        /*.nb_x2       =*/ x->nb[2],
        /*.nb_d1       =*/ store ? 256*sizeof(ggml_fp16_t) : r->nb[1],
        /*.nb_d2       =*/ store ? sr->nb[1] : r->nb[2],
        /*.eps         =*/ eps,
        /*.sect        =*/ { ggml_get_op_params_i32(r, 11), ggml_get_op_params_i32(r, 12), ggml_get_op_params_i32(r, 13), ggml_get_op_params_i32(r, 14) },
        /*.n_dims      =*/ ggml_get_op_params_i32(r, 1),
        /*.n_offs      =*/ ggml_get_op_params_i32(r, 15),
        /*.n_ctx_orig  =*/ ggml_get_op_params_i32(r, 4),
        /*.freq_base   =*/ fp[0],
        /*.freq_scale  =*/ fp[1],
        /*.ext_factor  =*/ fp[2],
        /*.attn_factor =*/ fp[3],
        /*.beta_fast   =*/ fp[4],
        /*.beta_slow   =*/ fp[5],
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(lib, store ? "kernel_qwen4exp_norm_rope_store" : "kernel_qwen4exp_norm_rope");

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),         1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(m->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(r->src[1]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(store ? sr->src[1] : r->src[1]), 4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(store ? sr : r), 5);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, (32 + 256)*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, x->ne[1], x->ne[2], 1, 64, 1, 1);

    return n_fuse;
}

// ---- patterns --------------------------------------------------------------

static const std::vector<ggml_op> ops_qwen4exp_moe = {
    GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID, GGML_OP_MUL,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD,
    GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL,
    GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST
};

// with the top-k routing in front (SOFT_MAX + ARGSORT + GET_ROWS + SUM_ROWS + CLAMP + DIV), recomputed by the up kernel
static const std::vector<ggml_op> ops_qwen4exp_moe_topk = {
    GGML_OP_SOFT_MAX, GGML_OP_ARGSORT, GGML_OP_GET_ROWS, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV,
    GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID, GGML_OP_MUL,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD,
    GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL,
    GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST
};

static const std::vector<ggml_op> ops_qwen4exp_out_post = {
    GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST
};

static const std::vector<ggml_op> ops_qwen4exp_gdn_gates = {
    GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_UNARY
};

static const std::vector<ggml_op> ops_qwen4exp_gdn_out_gate = {
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL
};

static const std::vector<ggml_op> ops_qwen4exp_gdn_gated = {
    GGML_OP_GATED_DELTA_NET, GGML_OP_CPY, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL
};

static const std::vector<ggml_op> ops_qwen4exp_gdn_gated_rep = {
    GGML_OP_GATED_DELTA_NET, GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY,
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL
};

static const std::vector<ggml_op> ops_qwen4exp_gdn_conv = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE
};

// several tokens: the copy of the recurrent states of the ubatch sits between the conv state store and the conv
static const std::vector<ggml_op> ops_qwen4exp_gdn_conv_rs = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_FILL, GGML_OP_GET_ROWS, GGML_OP_CPY, GGML_OP_CPY,
    GGML_OP_SSM_CONV, GGML_OP_UNARY, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_qwen4exp_gdn_conv_hist = {
    GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_qwen4exp_kpool_new = {
    GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_MUL,
    GGML_OP_ROPE, GGML_OP_SET_ROWS
};

static const std::vector<ggml_op> ops_qwen4exp_attn_gate = {
    GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL
};

static const std::vector<ggml_op> ops_qwen4exp_gdn_conv_gated = {
    GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE,
    GGML_OP_GATED_DELTA_NET, GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY,
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL
};

static const std::vector<ggml_op> ops_qwen4exp_rescore = {
    GGML_OP_GET_ROWS, GGML_OP_GET_ROWS, GGML_OP_MUL_MAT, GGML_OP_ARGMAX, GGML_OP_GET_ROWS
};

static const std::vector<ggml_op> ops_qwen4exp_post_hc_mix_inj = {
    GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_SCALE,
    GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE
};

static const std::vector<ggml_op> ops_qwen4exp_post_hc_mix = {
    GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT,
    GGML_OP_DSV4_HC_PRE
};

static const std::vector<ggml_op> ops_qwen4exp_norm_rope = {
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE
};

static const std::vector<ggml_op> ops_qwen4exp_norm_rope_store = {
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_SET_ROWS
};

static const std::vector<ggml_op> ops_qwen4exp_router_topk = {
    GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_ARGSORT, GGML_OP_GET_ROWS, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV
};

static const std::vector<ggml_op> ops_qwen4exp_hc_mix = {
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE
};

// the decode of one token; the fused kernels read sources of early nodes after later nodes of the group would have run
void ggml_metal_arch_register_qwen4exp(); void ggml_metal_arch_register_qwen4exp() {
    ggml_metal_register_fusion({ ops_qwen4exp_gdn_conv_gated, {},     ggml_metal_fusion_check_qwen4exp_gdn_conv_gated, ggml_metal_op_qwen4exp_gdn_gated, true });
    ggml_metal_register_fusion({ ops_qwen4exp_rescore,     {},        ggml_metal_fusion_check_qwen4exp_rescore,     ggml_metal_op_qwen4exp_rescore,     true });
    ggml_metal_register_fusion({ ops_qwen4exp_post_hc_mix_inj, {2, 4, 6}, ggml_metal_fusion_check_qwen4exp_post_hc_mix_inj, ggml_metal_op_qwen4exp_post_hc_mix, true });
    ggml_metal_register_fusion({ ops_qwen4exp_post_hc_mix,  {0, 2, 4}, ggml_metal_fusion_check_qwen4exp_post_hc_mix,  ggml_metal_op_qwen4exp_post_hc_mix,  true });
    ggml_metal_register_fusion({ ops_qwen4exp_hc_mix,       {1, 3},    ggml_metal_fusion_check_qwen4exp_hc_mix,       ggml_metal_op_qwen4exp_hc_mix,       true });
    ggml_metal_register_fusion({ ops_qwen4exp_moe,          {},        ggml_metal_fusion_check_qwen4exp_moe,          ggml_metal_op_qwen4exp_moe,          true });
    ggml_metal_register_fusion({ ops_qwen4exp_router_topk,  {2, 6},    ggml_metal_fusion_check_qwen4exp_router_topk,  ggml_metal_op_qwen4exp_router_topk,  true });
    ggml_metal_register_fusion({ ops_qwen4exp_moe_topk,     {},        ggml_metal_fusion_check_qwen4exp_moe_topk,     ggml_metal_op_qwen4exp_moe,          true });
    ggml_metal_register_fusion({ ops_qwen4exp_out_post,     {},        ggml_metal_fusion_check_qwen4exp_out_post,     ggml_metal_op_qwen4exp_out_post,     true });
    ggml_metal_register_fusion({ ops_qwen4exp_gdn_gates,    {3},       ggml_metal_fusion_check_qwen4exp_gdn_gates,    ggml_metal_op_qwen4exp_gdn_gates,    true });
    ggml_metal_register_fusion({ ops_qwen4exp_gdn_gated_rep, {},       ggml_metal_fusion_check_qwen4exp_gdn_gated_rep, ggml_metal_op_qwen4exp_gdn_gated, true });
    ggml_metal_register_fusion({ ops_qwen4exp_gdn_gated,    {},        ggml_metal_fusion_check_qwen4exp_gdn_gated,    ggml_metal_op_qwen4exp_gdn_gated,    true });
    ggml_metal_register_fusion({ ops_qwen4exp_gdn_out_gate, {},        ggml_metal_fusion_check_qwen4exp_gdn_out_gate, ggml_metal_op_qwen4exp_gdn_out_gate, true });
    ggml_metal_register_fusion({ ops_qwen4exp_gdn_conv,     {1, 3, 5}, ggml_metal_fusion_check_qwen4exp_gdn_conv,     ggml_metal_op_qwen4exp_gdn_conv,     true });
    ggml_metal_register_fusion({ ops_qwen4exp_gdn_conv_rs,  {1, 2, 3, 4, 5, 7, 9}, ggml_metal_fusion_check_qwen4exp_gdn_conv, ggml_metal_op_qwen4exp_gdn_conv, true });
    ggml_metal_register_fusion({ ops_qwen4exp_gdn_conv_hist, {2, 5, 7}, ggml_metal_fusion_check_qwen4exp_gdn_conv_hist, ggml_metal_op_qwen4exp_gdn_conv_hist, true });
    ggml_metal_register_fusion({ ops_qwen4exp_kpool_new,    {},        ggml_metal_fusion_check_qwen4exp_kpool_new,    ggml_metal_op_qwen4exp_kpool_new,    true });
    ggml_metal_register_fusion({ ops_qwen4exp_attn_gate,    {},        ggml_metal_fusion_check_qwen4exp_attn_gate,    ggml_metal_op_qwen4exp_attn_gate,    true });
    ggml_metal_register_fusion({ ops_qwen4exp_norm_rope_store, {}, ggml_metal_fusion_check_qwen4exp_norm_rope_store, ggml_metal_op_qwen4exp_norm_rope, true });
    ggml_metal_register_fusion({ ops_qwen4exp_norm_rope,    {},        ggml_metal_fusion_check_qwen4exp_norm_rope,    ggml_metal_op_qwen4exp_norm_rope,    true });
}
