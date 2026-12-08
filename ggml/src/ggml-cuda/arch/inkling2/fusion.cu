#include <string>
// The fused kernels of Inkling 2 subgraphs (short convolutions with their state, depth mixes, gated controls, situ MoE
// activations, relative-position biases, q/k/v/r tails), matched in the graph and registered with ggml_cuda_try_fuse

#include "../../fusion.cuh"
#include "ssm-conv-update.cuh"
#include "depth-mix.cuh"
#include "gated-control.cuh"
#include "situ-fused.cuh"
#include "rel-bias-mask.cuh"
#include "mul-l2-norm.cuh"
#include "qkvr-tail.cuh"
#include "l2-prefetch.cuh"
#include "router-mm.cuh"

#include <map>
#include <atomic>
#include <mutex>
#include "../../moe-tiled.cuh"
#include "../../cpy.cuh"
#include "../../mmq.cuh"
#include "../../mmvq.cuh"
#include "../../unary.cuh"

// the state windows a chain writes: channels [ch0, ch0 + nr) of a slot layout, from its base pointer
static bool ggml_cuda_ssm_conv_states_disjoint(const ggml_tensor * sa, int64_t chan_nb_a, int64_t nr_a,
        const ggml_tensor * sb, int64_t chan_nb_b, int64_t nr_b) {
    if (!ggml_cuda_tensors_overlap(sa, sb)) {
        return true;
    }
    // views of one state at different channels: the same strides, the bases apart by whole channel ranges
    if (chan_nb_a != chan_nb_b || chan_nb_a <= 0 || sa->view_src == nullptr || sa->view_src != sb->view_src) {
        return false;
    }
    const int64_t d = (int64_t) ((const char *) sb->data - (const char *) sa->data);
    return d % chan_nb_a == 0 && (d/chan_nb_a >= nr_a || -d/chan_nb_a >= nr_b);
}

struct ggml_cuda_ssm_conv_update_res_match;
static bool ggml_cuda_ssm_conv_chains_independent(const ggml_tensor * ca, const ggml_cuda_ssm_conv_update_res_match & a,
        const ggml_tensor * cb, const ggml_cuda_ssm_conv_update_res_match & b);

// concat(past, cur^T) -> state copy -> ssm_conv -> add(res) -> scale, with only views in between
// (a short convolution with its state update and a scaled residual)
struct ggml_cuda_ssm_conv_update_res_match {
    const ggml_tensor * state = nullptr; // the destination of the state copy
    const ggml_tensor * conv  = nullptr;
    const ggml_tensor * res   = nullptr;
    ggml_tensor       * scale = nullptr;
    int                 last  = -1;      // the index of the scale, or of the norm after it
    ggml_tensor       * out   = nullptr; // the scale, or the norm after it
    int                 norm  = 0;       // 0 none, 1 l2_norm, 2 rms_norm, per head of 128 channels
    float               eps   = 0.0f;
    const ggml_tensor * res2  = nullptr; // a residual added after the scale, when no norm follows
    const ggml_tensor * dyn   = nullptr; // per-token taps [d_conv*n_heads, n_tokens] of the heads, or none
    int                 head_size = 0;
    // rollback snapshots (set_rows of the last Kw windows): window after token t goes to slot n_t - 1 - t,
    // slot k of channel c of sequence s at state + k*slot_nb + c*chan_nb + s*seq_nb; plain state: Kw = 1
    int                 kw      = 1;
    int64_t             slot_nb = 0;
    int64_t             chan_nb = 0;
    int64_t             seq_nb  = 0;
};

static bool ggml_cuda_match_ssm_conv_update_res(const ggml_cgraph * cgraph, int i, ggml_cuda_ssm_conv_update_res_match & m) {
    auto next = [cgraph](int j) {
        for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        return j;
    };
    const ggml_tensor * concat = cgraph->nodes[i];
    const int i_cpy = next(i), i_conv = next(i_cpy);
    if (i_conv >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * cpy   = cgraph->nodes[i_cpy];
    const ggml_tensor * conv  = cgraph->nodes[i_conv];
    if (concat->op != GGML_OP_CONCAT || (cpy->op != GGML_OP_CPY && cpy->op != GGML_OP_SET_ROWS) || conv->op != GGML_OP_SSM_CONV) {
        return false;
    }
    // dynamic taps: per lag cont(transposed window) -> mul(window, tap) -> add, then the residual add and the scale
    const ggml_tensor * dyn = nullptr;
    int head_size = 0;
    int i_add = next(i_conv), i_scale = next(i_add);
    const int d_conv_ = (int) conv->src[1]->ne[0];
    if (i_add < cgraph->n_nodes && cgraph->nodes[i_add]->op == GGML_OP_CONT) {
        int j = i_add;
        const ggml_tensor * prev = conv;
        for (int l = 0; l < d_conv_; ++l) {
            if (j >= cgraph->n_nodes) {
                return false;
            }
            const ggml_tensor * cw = cgraph->nodes[j];
            const int jm = next(j), ja = next(jm);
            if (ja >= cgraph->n_nodes) {
                return false;
            }
            const ggml_tensor * mul = cgraph->nodes[jm];
            const ggml_tensor * ad  = cgraph->nodes[ja];
            if (cw->op != GGML_OP_CONT || cw->src[0]->view_src != concat || mul->op != GGML_OP_MUL || ad->op != GGML_OP_ADD ||
                    !ggml_node_has_n_uses(cgraph, j, 1) || !ggml_node_has_n_uses(cgraph, jm, 1) || !ggml_node_has_n_uses(cgraph, ja, 1)) {
                return false;
            }
            const ggml_tensor * win = mul->src[0]->view_src == cw || mul->src[0] == cw ? mul->src[0] : mul->src[1];
            const ggml_tensor * tap = win == mul->src[0] ? mul->src[1] : mul->src[0];
            const ggml_tensor * d   = tap->view_src;
            // the tap of lag l: element l of each head's d_conv taps
            if (!d || d->type != GGML_TYPE_F32 || tap->ne[0] != 1 || tap->view_offs != (size_t) l*sizeof(float) ||
                    d->ne[0] % d_conv_ != 0 || (dyn && d != dyn) || !(ad->src[0] == prev || ad->src[0]->view_src == prev)) {
                return false;
            }
            dyn = d;
            prev = ad;
            j = next(ja);
        }
        const int n_heads = (int) (dyn->ne[0]/d_conv_);
        if (n_heads <= 0 || concat->src[1]->ne[1] % n_heads != 0 || dyn->nb[0] != sizeof(float)) {
            return false;
        }
        head_size = (int) (concat->src[1]->ne[1]/n_heads);
        i_add = j;
        i_scale = next(i_add);
        if (i_scale >= cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * a = cgraph->nodes[i_add];
        if (a->op != GGML_OP_ADD || (a->src[0] != prev && a->src[1] != prev)) {
            return false;
        }
    }
    const ggml_tensor * add   = cgraph->nodes[i_add];
    const ggml_tensor * scale = cgraph->nodes[i_scale];
    if (add->op != GGML_OP_ADD || scale->op != GGML_OP_SCALE) {
        return false;
    }
    const ggml_tensor * past = concat->src[0];
    const ggml_tensor * xt   = concat->src[1];
    const int64_t n_t = xt->ne[0];
    if (ggml_get_op_params_i32(concat, 0) != 0 || concat->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 ||
            xt->type != GGML_TYPE_F32 || n_t > 65535 || conv->src[0] != concat || conv->src[1]->ne[0] != past->ne[0] + 1) {
        return false;
    }
    // the state copy takes the last d_conv - 1 columns of the concat; or the rollback snapshots set the last Kw
    // windows into the slots {Kw-1, ..., 0} (llm_graph_context::build_conv_state_store)
    const ggml_tensor * state_dst = cpy->op == GGML_OP_CPY ? cpy->src[1] : cpy;
    int kw = 1;
    int64_t slot_nb = 0, chan_nb = (past->ne[0])*sizeof(float), seq_nb = 0;
    if (cpy->op == GGML_OP_CPY) {
        const ggml_tensor * last = cpy->src[0];
        if (last->view_src != concat || last->view_offs != n_t*sizeof(float) || !ggml_are_same_shape(last, past) ||
                cpy->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(cpy->src[1])) {
            return false;
        }
        seq_nb = cpy->src[1]->nb[1];
    } else {
        const ggml_tensor * win   = cpy->src[0];
        const ggml_tensor * order = cpy->src[1];
        const ggml_tensor * slots = cpy;
        const ggml_tensor * rev   = order->view_src ? order->view_src : order;
        kw = (int) win->ne[1];
        if (win->view_src != concat || win->ne[0] != past->ne[0] || win->ne[2] != past->ne[1] || win->ne[3] != past->ne[2] ||
                win->nb[1] != sizeof(float) || win->view_offs != (size_t) (n_t - (kw - 1))*sizeof(float) ||
                order->type != GGML_TYPE_I32 || order->ne[0] != kw || strncmp(rev->name, "s_slot_rev", 10) != 0 ||
                order->view_offs != (size_t) (rev->ne[0] - kw)*sizeof(int32_t) || slots->type != GGML_TYPE_F32 ||
                slots->nb[0] != sizeof(float) || kw > n_t || kw < 1) {
            return false;
        }
        slot_nb = slots->nb[1];
        chan_nb = slots->nb[2];
        seq_nb  = slots->nb[3];
    }
    // add(res, conv) with the conv output reshaped (or the last tap sum), then a pure scale
    const ggml_tensor * conv_v   = dyn ? cgraph->nodes[i_add]->src[0]->op == GGML_OP_ADD ? cgraph->nodes[i_add]->src[0] : cgraph->nodes[i_add]->src[1] : conv;
    const ggml_tensor * conv_out = add->src[1];
    const ggml_tensor * res      = add->src[0];
    if (conv_out != conv_v && conv_out->view_src != conv_v) {
        std::swap(conv_out, res);
    }
    if ((conv_out != conv_v && conv_out->view_src != conv_v) || res->type != GGML_TYPE_F32 || res->ne[0] != xt->ne[1] ||
            ggml_nrows(res) != n_t*xt->ne[2] || scale->src[0] != add || ggml_get_op_params_f32(scale, 1) != 0.0f) {
        return false;
    }
    // nothing else may read the concat, the conv or the sum
    if (ggml_node_get_use_count(cgraph, i) != (dyn ? 2 + d_conv_ : 2) || !ggml_node_has_n_uses(cgraph, i_conv, 1) ||
            !ggml_node_has_n_uses(cgraph, i_add, 1)) {
        return false;
    }
    // where the allocator put the inputs does not decide here: the dispatcher reads overlapped ones from copies
    // (ggml_inkling2_conv_needs_staging)
    m = { state_dst, conv, res, cgraph->nodes[i_scale], i_scale, cgraph->nodes[i_scale], 0, 0.0f, nullptr, dyn, head_size,
          kw, slot_nb, chan_nb, seq_nb };

    // a per-head l2_norm or rms_norm of the result runs in the same kernel, one block per head
    const int i_norm = next(i_scale);
    if (i_norm < cgraph->n_nodes && ggml_node_has_n_uses(cgraph, i_scale, 1)) {
        ggml_tensor * nn = cgraph->nodes[i_norm];
        if ((nn->op == GGML_OP_L2_NORM || nn->op == GGML_OP_RMS_NORM) && nn->type == GGML_TYPE_F32 &&
                nn->src[0]->view_src == m.scale && nn->src[0]->ne[0] == 128 && xt->ne[1] % 128 == 0 &&
                ggml_is_contiguous(nn) && ggml_is_contiguous(nn->src[0]) && ggml_nelements(nn) == ggml_nelements(m.scale)) {
            {
                m.out  = nn;
                m.last = i_norm;
                m.norm = nn->op == GGML_OP_L2_NORM ? 1 : 2;
                m.eps  = ggml_get_op_params_f32(nn, 0);
            }
        }
        // or add(r2, scaled) of the same shape: the residual stream after the block
        if (m.norm == 0 && nn->op == GGML_OP_ADD && nn->type == GGML_TYPE_F32 && ggml_are_same_shape(nn, m.scale) &&
                ggml_is_contiguous(nn) && (nn->src[0] == m.scale || nn->src[1] == m.scale)) {
            const ggml_tensor * r2 = nn->src[0] == m.scale ? nn->src[1] : nn->src[0];
            bool ok = r2->type == GGML_TYPE_F32 && ggml_are_same_shape(r2, nn) && r2->nb[0] == sizeof(float) &&
                      !(nn->flags & GGML_TENSOR_FLAG_OUTPUT);
            if (ok) {
                m.out  = nn;
                m.last = i_norm;
                m.res2 = r2;
            }
        }
    }
    return true;
}

// chain b reads nothing chain a writes and the other way around, and their outputs and states do not meet: the two
// can run in one launch
static bool ggml_cuda_ssm_conv_chains_independent(const ggml_tensor * ca, const ggml_cuda_ssm_conv_update_res_match & a,
        const ggml_tensor * cb, const ggml_cuda_ssm_conv_update_res_match & b) {
    const auto reads = [](const ggml_tensor * c, const ggml_cuda_ssm_conv_update_res_match & m) {
        return std::array<const ggml_tensor *, 6>{ c->src[0], c->src[1], m.conv->src[1], m.res, m.res2, m.dyn };
    };
    // the bytes from the first to the last element: rows of one stacked product share their buffer, not their bytes
    const auto spans_meet = [](const ggml_tensor * x, const ggml_tensor * y) {
        int64_t x1 = (int64_t) x->data + ggml_element_size(x), y1 = (int64_t) y->data + ggml_element_size(y);
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            x1 += (x->ne[d] - 1)*(int64_t) x->nb[d];
            y1 += (y->ne[d] - 1)*(int64_t) y->nb[d];
        }
        return (int64_t) x->data < y1 && (int64_t) y->data < x1;
    };
    const auto clobbers = [&](const ggml_tensor * out, const ggml_tensor * t) {
        return t && t->buffer && spans_meet(out, t);
    };
    // a read meeting a written state: only the past window of the other chain may, at other channels of the same state
    const auto meets_state = [](const ggml_tensor * c, const ggml_cuda_ssm_conv_update_res_match & m, const ggml_tensor * cr,
            const ggml_tensor * t) {
        if (!t || !t->buffer) {
            return false;
        }
        const bool past = t == cr->src[0];
        return !ggml_cuda_ssm_conv_states_disjoint(m.state, m.chan_nb, c->src[1]->ne[1], t, past ? (int64_t) t->nb[1] : -1,
                past ? cr->src[1]->ne[1] : 0);
    };
    for (const ggml_tensor * t : reads(cb, b)) {
        if (clobbers(a.out, t) || meets_state(ca, a, cb, t)) {
            return false;
        }
    }
    for (const ggml_tensor * t : reads(ca, a)) {
        if (clobbers(b.out, t) || meets_state(cb, b, ca, t)) {
            return false;
        }
    }
    return !spans_meet(a.out, b.out) &&
        ggml_cuda_ssm_conv_states_disjoint(a.state, a.chan_nb, ca->src[1]->ne[1], b.state, b.chan_nb, cb->src[1]->ne[1]);
}

// one token: rms_norm(x) -> concat(stack, xn) -> mul_mat(states, q) -> soft_max -> out_prod(states, p^T), views between
// (softmax attention of a few queries over a short stack of normalized states)
struct ggml_cuda_depth_mix_match {
    const ggml_tensor * stack   = nullptr;
    const ggml_tensor * q       = nullptr;
    const ggml_tensor * softmax = nullptr;
    ggml_tensor       * out     = nullptr;
    int                 last    = -1;
    ggml_tensor         out_view = {};      // out as [n, nq, n_t] when it is the [n, n_t, nq] copy after a permute
    const ggml_tensor * nw      = nullptr; // rms_norm -> mul(nw) of the result, run in the same kernel
    float               neps    = 0.0f;
    ggml_tensor       * nout    = nullptr;
};

// after a single-query depth mix ending at last: rms_norm(view of out) -> mul(w), out read by nothing else
static void ggml_cuda_depth_mix_take_norm(const ggml_cgraph * cgraph, ggml_cuda_depth_mix_match & m) {
    // one query; several tokens go through the one-pass kernel, whose block holds the row of its token
    if (m.q->ne[1] != 1 || !ggml_node_has_n_uses(cgraph, m.last, 1)) {
        return;
    }
    auto next = [cgraph](int j) {
        for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        return j;
    };
    const int i_n = next(m.last), i_w = next(i_n);
    if (i_w >= cgraph->n_nodes) {
        return;
    }
    const ggml_tensor * nn = cgraph->nodes[i_n];
    ggml_tensor       * mw = cgraph->nodes[i_w];
    const ggml_tensor * w  = mw->src[0] == nn ? mw->src[1] : mw->src[0];
    if (nn->op != GGML_OP_RMS_NORM || (nn->src[0] != m.out && nn->src[0]->view_src != m.out) || mw->op != GGML_OP_MUL ||
            (mw->src[0] != nn && mw->src[1] != nn) || !ggml_node_has_n_uses(cgraph, i_n, 1) || w->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(w) || ggml_nelements(w) != m.out->ne[0] || !ggml_are_same_shape(mw, nn) ||
            mw->type != GGML_TYPE_F32 || !ggml_is_contiguous(mw) || ggml_nelements(mw) != m.out->ne[0]*m.out->ne[2]) {
        return;
    }
    m.nw   = w;
    m.neps = ggml_get_op_params_f32(nn, 0);
    m.nout = mw;
    m.last = i_w;
}

// the end of a depth mix from the concat of the states at i_cat:
//   one token:  mul_mat(states, q) -> soft_max -> out_prod(states, p^T)
//   n_t tokens: mul_mat(q, states) -> cont(transpose) -> soft_max -> out_prod(states, p^T), q shared by the tokens
static bool ggml_cuda_match_depth_mix_tail(const ggml_cgraph * cgraph, int i_cat, int64_t n_t, const ggml_tensor *& q, int & i_op) {
    auto next = [cgraph](int j) {
        for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        return j;
    };
    const ggml_tensor * cat = cgraph->nodes[i_cat];
    const int i_mm = next(i_cat);
    const int i_ct = n_t == 1 ? i_mm : next(i_mm);
    const int i_sm = next(i_ct);
    i_op = next(i_sm);
    if (i_op >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * mm = cgraph->nodes[i_mm];
    const ggml_tensor * ct = cgraph->nodes[i_ct];
    const ggml_tensor * sm = cgraph->nodes[i_sm];
    const ggml_tensor * op = cgraph->nodes[i_op];
    if (mm->op != GGML_OP_MUL_MAT || sm->op != GGML_OP_SOFT_MAX || op->op != GGML_OP_OUT_PROD) {
        return false;
    }
    if (n_t == 1) {
        if (mm->src[0] != cat || sm->src[0] != mm) {
            return false;
        }
        q = mm->src[1];
    } else {
        if (ct->op != GGML_OP_CONT || mm->src[1] != cat || ct->src[0]->view_src != mm || sm->src[0] != ct ||
                ct->src[0]->ne[0] != mm->ne[1] || ct->src[0]->ne[1] != mm->ne[0] || !ggml_node_has_n_uses(cgraph, i_ct, 1)) {
            return false;
        }
        q = mm->src[0];
    }
    if (q->type != GGML_TYPE_F32 || q->ne[0] != cat->ne[0] || q->ne[2] != 1 || q->ne[3] != 1 ||
            q->ne[1] > GGML_CUDA_DEPTH_MIX_MAX_Q || q->nb[0] != sizeof(float) ||
            sm->src[1] != nullptr || ggml_get_op_params_f32(sm, 1) != 0.0f ||
            op->src[0] != cat || op->src[1]->view_src != sm || op->ne[2] != n_t || op->ne[3] != 1 ||
            !ggml_node_has_n_uses(cgraph, i_mm, 1) || !ggml_node_has_n_uses(cgraph, i_sm, 1)) {
        return false;
    }
    // several tokens: a copy to [n, n_t, nq] right after, written directly in that order
    if (n_t > 1) {
        const int i_cp = next(i_op);
        if (i_cp < cgraph->n_nodes && ggml_node_has_n_uses(cgraph, i_op, 1)) {
            const ggml_tensor * cp = cgraph->nodes[i_cp];
            if (cp->op == GGML_OP_CONT && cp->src[0]->view_src == op && cp->type == GGML_TYPE_F32 && ggml_is_contiguous(cp) &&
                    cp->ne[0] == op->ne[0] && cp->ne[1] == op->ne[2] && cp->ne[2] == op->ne[1] &&
                    cp->src[0]->nb[1] == op->nb[2] && cp->src[0]->nb[2] == op->nb[1]) {
                i_op = i_cp;
            }
        }
    }
    return true;
}

static bool ggml_cuda_match_depth_mix(const ggml_cgraph * cgraph, int i, ggml_cuda_depth_mix_match & m) {
    auto next = [cgraph](int j) {
        for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        return j;
    };
    const ggml_tensor * norm = cgraph->nodes[i];
    const int i_cat = next(i);
    if (i_cat >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * cat = cgraph->nodes[i_cat];
    if (norm->op != GGML_OP_RMS_NORM || cat->op != GGML_OP_CONCAT) {
        return false;
    }
    const ggml_tensor * stack = cat->src[0];
    const int64_t       n_t   = norm->ne[2];
    if (norm->type != GGML_TYPE_F32 || norm->ne[1] != 1 || norm->ne[3] != 1 || n_t > 65535 || !ggml_is_contiguous(norm) ||
            !ggml_is_contiguous_rows(norm->src[0]) || cat->src[1] != norm ||
            ggml_get_op_params_i32(cat, 0) != 1 || stack->type != GGML_TYPE_F32 || stack->ne[0] != norm->ne[0] ||
            stack->ne[2] != n_t || stack->ne[3] != 1 || stack->ne[1] > GGML_CUDA_DEPTH_MIX_MAX_STACK ||
            stack->nb[0] != sizeof(float)) {
        return false;
    }
    const ggml_tensor * q = nullptr;
    int i_op = -1;
    // the norm may feed later stacks (it is written), the states, scores and probabilities may not
    if (ggml_node_get_use_count(cgraph, i_cat) != 2 || !ggml_cuda_match_depth_mix_tail(cgraph, i_cat, n_t, q, i_op)) {
        return false;
    }
    {
        ggml_tensor * last = cgraph->nodes[i_op];
        ggml_tensor * prod = last->op == GGML_OP_CONT ? last->src[0]->view_src : last;
        m = { stack, q, prod->src[1]->view_src, last, i_op };
        m.out_view = *last;
        if (last != prod) {
            // the copy is [n, n_t, nq]: present it as [n, nq, n_t] with its own strides
            m.out_view.ne[1] = last->ne[2]; m.out_view.ne[2] = last->ne[1];
            m.out_view.nb[1] = last->nb[2]; m.out_view.nb[2] = last->nb[1];
        }
    }
    return true;
}

// a few tokens: concat(cur, msg) -> rms_norm -> h = mul_mat(down) ->
//   mul_mat(forget, h), tanh, mul(cur), sub(cur, .) -> mul_mat(gain, h), tanh, mul(msg) -> add, views between
// (a low-rank gated mix of a message into cur)
struct ggml_cuda_gated_control_match {
    const ggml_tensor * cur    = nullptr;
    const ggml_tensor * msg    = nullptr;
    float               eps    = 0.0f;
    const ggml_tensor * down   = nullptr;
    ggml_tensor       * h      = nullptr;
    const ggml_tensor * forget = nullptr;
    const ggml_tensor * gain   = nullptr;
    ggml_tensor       * out    = nullptr;
    int                 last   = -1;
    const ggml_tensor * nw     = nullptr; // the norm taken in, see ggml_cuda_gated_control_take_norm
    float               neps   = 0.0f;
    ggml_tensor       * nout   = nullptr;
};

static bool ggml_cuda_match_gated_control(const ggml_cgraph * cgraph, int i, ggml_cuda_gated_control_match & m) {
    auto next = [cgraph](int j) {
        for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        return j;
    };
    int idx[11] = { i };
    for (int k = 1; k < 11; ++k) {
        idx[k] = next(idx[k - 1]);
        if (idx[k] >= cgraph->n_nodes) {
            return false;
        }
    }
    ggml_tensor * n[11];
    for (int k = 0; k < 11; ++k) {
        n[k] = cgraph->nodes[idx[k]];
    }
    const ggml_tensor * cat = n[0], * norm = n[1], * h = n[2], * mf = n[3], * tf = n[4], * mulf = n[5], * sub = n[6],
                      * mg = n[7], * tg = n[8], * mulg = n[9], * add = n[10];
    const ggml_op ops[11] = { GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL,
                              GGML_OP_SUB, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    for (int k = 0; k < 11; ++k) {
        if (n[k]->op != ops[k] || n[k]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    if (ggml_get_unary_op(tf) != GGML_UNARY_OP_TANH || ggml_get_unary_op(tg) != GGML_UNARY_OP_TANH) {
        return false;
    }
    const ggml_tensor * cur = cat->src[0];
    const ggml_tensor * msg = cat->src[1];
    const int64_t ne0 = cur->ne[0];
    const int64_t n_t = ggml_nelements(cur)/ne0;
    auto same = [](const ggml_tensor * a, const ggml_tensor * b) {
        return a->data == b->data && ggml_nelements(a) == ggml_nelements(b) && ggml_is_contiguous(a) && ggml_is_contiguous(b);
    };
    auto other = [](const ggml_tensor * t, const ggml_tensor * x) {
        return t->src[0] == x ? t->src[1] : t->src[1] == x ? t->src[0] : nullptr;
    };
    if (ggml_get_op_params_i32(cat, 0) != 1 || n_t > 65535 || cur->ne[1] != 1 || ggml_nelements(cur) != ne0*n_t ||
            !ggml_are_same_shape(cur, msg) ||
            !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || norm->src[0] != cat ||
            (h->src[1] != norm && h->src[1]->view_src != norm) || h->src[0]->type != GGML_TYPE_F32 || h->src[0]->ne[0] != 2*ne0 ||
            mf->src[1] != h || tf->src[0] != mf || mg->src[1] != h || tg->src[0] != mg ||
            mf->src[0]->type != GGML_TYPE_F32 || mg->src[0]->type != GGML_TYPE_F32 || ggml_nelements(add) != ne0*n_t ||
            !ggml_is_contiguous(n[2]) || !ggml_is_contiguous(add)) {
        return false;
    }
    const ggml_tensor * fc = other(mulf, tf);
    const ggml_tensor * gm = other(mulg, tg);
    if (!fc || !gm || !same(fc, cur) || !same(gm, msg) || !same(sub->src[0], cur) || sub->src[1] != mulf ||
            other(add, sub) != mulg) {
        return false;
    }
    const int uses[11] = { 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, -1 };
    for (int k = 0; k < 10; ++k) {
        if (ggml_node_get_use_count(cgraph, idx[k]) != uses[k] || (n[k]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
    }
    m = { cur, msg, ggml_get_op_params_f32(norm, 0), h->src[0], n[2], mf->src[0], mg->src[0], n[10], idx[10] };
    return true;
}

// the rms_norm(out)*w right after a control (the norm before the attention projections or the MoE): taken into the
// control's mix kernel for a few tokens, m.last moves past it
static bool ggml_cuda_gated_control_take_norm(const ggml_cgraph * cgraph, ggml_cuda_gated_control_match & m) {
    auto next = [cgraph](int j) {
        for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        return j;
    };
    const int i_norm = next(m.last);
    const int i_mul  = i_norm < cgraph->n_nodes ? next(i_norm) : cgraph->n_nodes;
    if (i_mul >= cgraph->n_nodes || ggml_nelements(m.out)/m.out->ne[0] > 64) {
        return false;
    }
    const ggml_tensor * norm = cgraph->nodes[i_norm];
    ggml_tensor       * mul  = cgraph->nodes[i_mul];
    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] != m.out || mul->op != GGML_OP_MUL || mul->src[0] != norm ||
            norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(mul, m.out) ||
            !ggml_is_contiguous(mul)) {
        return false;
    }
    const ggml_tensor * w = mul->src[1];
    if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != m.out->ne[0] || ggml_nelements(w) != w->ne[0]) {
        return false;
    }
    // out becomes the scratch of the norm: a norm output on it shifted is written to a copy (see the dispatcher)
    m.nw   = w;
    m.neps = ggml_get_op_params_f32(norm, 0);
    m.nout = mul;
    m.last = i_mul;
    return true;
}

// mul(gate_up, s) -> scale, tanh, scale (gate) -> sigmoid(gate), mul -> scale, tanh, scale (up) -> mul, views between
// (the expert scale and the situ activation of a gated MoE)
struct ggml_cuda_situ_match {
    ggml_tensor   gate;               // the gate and up views, moved onto the unscaled product
    ggml_tensor   up;
    const ggml_tensor * s = nullptr;
    float         inv_b = 0, b = 0, inv_lb = 0, lb = 0;
    ggml_tensor * out  = nullptr;
    int           last = -1;
};

static bool ggml_cuda_match_situ(const ggml_cgraph * cgraph, int i, ggml_cuda_situ_match & m) {
    auto next = [cgraph](int j) {
        for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        return j;
    };
    int idx[10] = { i };
    for (int k = 1; k < 10; ++k) {
        idx[k] = next(idx[k - 1]);
        if (idx[k] >= cgraph->n_nodes) {
            return false;
        }
    }
    ggml_tensor * n[10];
    for (int k = 0; k < 10; ++k) {
        n[k] = cgraph->nodes[idx[k]];
        if (n[k]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    const ggml_op ops[10] = { GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
                              GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL };
    for (int k = 0; k < 10; ++k) {
        if (n[k]->op != ops[k]) {
            return false;
        }
    }
    ggml_tensor * mul = n[0], * sa = n[1], * ta = n[2], * sb = n[3], * sig = n[4], * act = n[5],
                * sc = n[6], * tu = n[7], * sd = n[8], * out = n[9];
    if (ggml_get_unary_op(ta) != GGML_UNARY_OP_TANH || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            ggml_get_unary_op(tu) != GGML_UNARY_OP_TANH) {
        return false;
    }
    // mul = prod*s, s broadcast over the rows
    const ggml_tensor * prod = mul->src[0];
    const ggml_tensor * scl  = mul->src[1];
    if (!ggml_is_contiguous(mul) || !ggml_is_contiguous(prod) || !ggml_are_same_shape(prod, mul) ||
            scl->ne[0] != 1 || scl->ne[1] != mul->ne[1] || scl->ne[2] != mul->ne[2] || scl->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * gate = sa->src[0];
    const ggml_tensor * up   = sc->src[0];
    auto on_mul = [mul](const ggml_tensor * v) { return v->view_src == mul || v->view_src == mul->view_src && mul->view_src; };
    if (!on_mul(gate) || !on_mul(up) || sig->src[0]->data != gate->data || !ggml_are_same_shape(sig->src[0], gate) ||
            ta->src[0] != sa || sb->src[0] != ta || tu->src[0] != sc || sd->src[0] != tu ||
            !((act->src[0] == sb && act->src[1] == sig) || (act->src[0] == sig && act->src[1] == sb)) ||
            !((out->src[0] == act && out->src[1] == sd) || (out->src[0] == sd && out->src[1] == act)) ||
            ggml_get_op_params_f32(sa, 1) != 0.0f || ggml_get_op_params_f32(sb, 1) != 0.0f ||
            ggml_get_op_params_f32(sc, 1) != 0.0f || ggml_get_op_params_f32(sd, 1) != 0.0f ||
            !ggml_is_contiguous(out) || !ggml_are_same_shape(gate, out) || !ggml_are_same_shape(up, out)) {
        return false;
    }
    for (int k = 1; k < 9; ++k) {
        if (!ggml_node_has_n_uses(cgraph, idx[k], 1)) {
            return false;
        }
    }
    if (mul->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    // the fused kernel scales on the fly, so the views read the unscaled product at the same offsets
    const size_t og = (const char *) gate->data - (const char *) mul->data;
    const size_t ou = (const char *) up->data   - (const char *) mul->data;
    m.gate = *gate; m.gate.data = (char *) prod->data + og;
    m.up   = *up;   m.up.data   = (char *) prod->data + ou;
    m.s      = scl;
    m.inv_b  = ggml_get_op_params_f32(sa, 0);
    m.b      = ggml_get_op_params_f32(sb, 0);
    m.inv_lb = ggml_get_op_params_f32(sc, 0);
    m.lb     = ggml_get_op_params_f32(sd, 0);
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, idx[9] - i + 1, &idx[9], 1)) {
        return false;
    }
    m.out    = out;
    m.last   = idx[9];
    return true;
}

// the situ activation alone, when the expert scale was fused into the MUL_MAT_ID before it (several tokens):
// scale, tanh, scale (gate) -> sigmoid(gate), mul -> scale, tanh, scale (up) -> mul, views between
static bool ggml_cuda_match_situ_noscale(const ggml_cgraph * cgraph, int i, ggml_cuda_situ_match & m) {
    auto next = [cgraph](int j) {
        for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        return j;
    };
    int idx[9] = { i };
    for (int k = 1; k < 9; ++k) {
        idx[k] = next(idx[k - 1]);
        if (idx[k] >= cgraph->n_nodes) {
            return false;
        }
    }
    ggml_tensor * n[9];
    for (int k = 0; k < 9; ++k) {
        n[k] = cgraph->nodes[idx[k]];
        if (n[k]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    const ggml_op ops[9] = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
                             GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL };
    for (int k = 0; k < 9; ++k) {
        if (n[k]->op != ops[k]) {
            return false;
        }
    }
    ggml_tensor * sa = n[0], * ta = n[1], * sb = n[2], * sig = n[3], * act = n[4], * sc = n[5], * tu = n[6], * sd = n[7], * out = n[8];
    if (ggml_get_unary_op(ta) != GGML_UNARY_OP_TANH || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            ggml_get_unary_op(tu) != GGML_UNARY_OP_TANH) {
        return false;
    }
    const ggml_tensor * gate = sa->src[0];
    const ggml_tensor * up   = sc->src[0];
    if (sig->src[0]->data != gate->data || !ggml_are_same_shape(sig->src[0], gate) ||
            ta->src[0] != sa || sb->src[0] != ta || tu->src[0] != sc || sd->src[0] != tu ||
            !((act->src[0] == sb && act->src[1] == sig) || (act->src[0] == sig && act->src[1] == sb)) ||
            !((out->src[0] == act && out->src[1] == sd) || (out->src[0] == sd && out->src[1] == act)) ||
            ggml_get_op_params_f32(sa, 1) != 0.0f || ggml_get_op_params_f32(sb, 1) != 0.0f ||
            ggml_get_op_params_f32(sc, 1) != 0.0f || ggml_get_op_params_f32(sd, 1) != 0.0f ||
            !ggml_is_contiguous(out) || !ggml_are_same_shape(gate, out) || !ggml_are_same_shape(up, out) ||
            gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) || (out->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    for (int k = 0; k < 8; ++k) {
        if (!ggml_node_has_n_uses(cgraph, idx[k], 1)) {
            return false;
        }
    }
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, idx[8] - i + 1, &idx[8], 1)) {
        return false;
    }
    m.gate   = *gate;
    m.up     = *up;
    m.s      = nullptr;
    m.inv_b  = ggml_get_op_params_f32(sa, 0);
    m.b      = ggml_get_op_params_f32(sb, 0);
    m.inv_lb = ggml_get_op_params_f32(sc, 0);
    m.lb     = ggml_get_op_params_f32(sd, 0);
    m.out    = out;
    m.last   = idx[8];
    return true;
}

// sub(table, sinks) -> cont(permute) -> get_rows(idx) -> cont(permute) -> add(mask) -> cpy(F16), views between
// (a per-head attention mask with a relative-position bias gathered from a per-query table)

// the gate_up MUL_MAT_ID of a situ MoE through its expert scale and the activation, one fused MMQ:
//   mul_mat_id(gate_up) -> reshape, repeat, get_rows, mul (expert scale) -> situ (ggml_cuda_match_situ_noscale), or a mul_mat_id
//   that carries the expert scale itself -> situ
// the gate and up halves of the stacked weight are the gate and up weights of the fused gate/up/GLU MMQ
static bool ggml_cuda_try_mmid_situ(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i, int & last) {
    const ggml_tensor * mm = cgraph->nodes[i];
    const ggml_tensor * x = mm->src[0], * y = mm->src[1], * ids = mm->src[2];
    if (mm->op != GGML_OP_MUL_MAT_ID || x->type != GGML_TYPE_NVFP4 || y->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            x->ne[1] % 2 != 0) {
        return false;
    }
    const ggml_tensor * scale = nullptr;
    const int i_mul = ggml_cuda_mmid_scale_mul(cgraph, i, scale);
    // a separate scale mul is the only reader of the product; a scale of the node itself leaves the gate and up views
    if (i_mul < 0 || (i_mul > i && !ggml_node_has_n_uses(cgraph, i, 1)) || (cgraph->nodes[i_mul]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const ggml_tensor * mul = cgraph->nodes[i_mul];
    int j = i_mul + 1;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    ggml_cuda_situ_match sm;
    if (j >= cgraph->n_nodes || !ggml_cuda_match_situ_noscale(cgraph, j, sm)) {
        return false;
    }
    const int64_t n_ff = x->ne[1]/2;
    const char *  base = (const char *) mul->data;
    if (sm.gate.data != base || (const char *) sm.up.data != base + n_ff*sizeof(float) || sm.out->ne[0] != n_ff ||
            sm.gate.nb[1] != mul->nb[1] || sm.gate.nb[2] != mul->nb[2] || sm.up.nb[1] != mul->nb[1] || sm.up.nb[2] != mul->nb[2] ||
            sm.out->ne[1] != mm->ne[1] || sm.out->ne[2] != mm->ne[2] || sm.lb <= 0.0f || sm.b <= 0.0f) {
        return false;
    }
    if (ggml_cuda_mmid_tiled(x)) {
        if (!(x->flags & GGML_TENSOR_FLAG_NVFP4_TILED_GLU)) {
            return false;
        }
        // the down projection right after, reading only the situ output: the whole block at once
        int k = sm.last + 1;
        while (k < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            ++k;
        }
        if (k < cgraph->n_nodes && ids->ne[1] > 16) {
            const ggml_tensor * dm = cgraph->nodes[k];
            const ggml_tensor * dscale = nullptr;
            if (dm->op == GGML_OP_MUL_MAT_ID && ggml_cuda_mmid_tiled(dm->src[0]) && !(dm->src[0]->flags & GGML_TENSOR_FLAG_NVFP4_TILED_GLU) &&
                    dm->src[1] == sm.out && dm->src[2] == ids && dm->src[0]->ne[0] == x->ne[1]/2 && dm->type == GGML_TYPE_F32 &&
                    ggml_node_has_n_uses(cgraph, sm.last, 1) && ggml_node_has_n_uses(cgraph, k, 1)) {
                const int k_mul = ggml_cuda_mmid_scale_mul(cgraph, k, dscale);
                if (k_mul >= 0 && !(cgraph->nodes[k_mul]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    // the weighted sum over the slots right after: the down tiles add into the token rows (no slot rows)
                    int j2 = k_mul + 1;
                    while (j2 < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j2])) {
                        ++j2;
                    }
                    ggml_cuda_moe_weighted_reduction_match rm;
                    // the slots go into the token rows in atomic order: only for a graph that allows any order
                    const bool any_order = ggml_get_op_params_i32(dm, 1) == GGML_HINT_SUM_ANY_ORDER;
                    if (any_order && j2 < cgraph->n_nodes && ggml_node_has_n_uses(cgraph, k_mul, 1) &&
                            ggml_cuda_match_moe_weighted_reduction(cgraph, j2, rm) && rm.experts == cgraph->nodes[k_mul]) {
                        const int out_idx = j2 + rm.node_count - 1;
                        if (ggml_cuda_check_fusion_memory_ranges(cgraph, j2, rm.node_count, &out_idx, 1) &&
                                ggml_cuda_fusion_range_ok(cgraph, i, out_idx, { rm.dst })) {
                            ggml_cuda_moe_tiled_block(*cuda_ctx, x, y, ids, scale, sm.b, sm.lb, dm->src[0], dscale, cgraph->nodes[k_mul],
                                rm.expert_scale, rm.weights, rm.dst);
                            last = out_idx;
                            return true;
                        }
                    }
                    if (ggml_cuda_fusion_range_ok(cgraph, i, k_mul, { cgraph->nodes[k_mul] })) {
                        ggml_cuda_moe_tiled_block(*cuda_ctx, x, y, ids, scale, sm.b, sm.lb, dm->src[0], dscale, cgraph->nodes[k_mul]);
                        last = k_mul;
                        return true;
                    }
                }
            }
        }
        if (!ggml_cuda_fusion_range_ok(cgraph, i, sm.last, { sm.out })) {
            return false;
        }
        // the inputs are gathered and the ids sorted before the tiles run, so the output may lie over them
        ggml_cuda_mul_mat_id_tiled(*cuda_ctx, x, y, ids, sm.out, scale, true, sm.b, sm.lb);
        last = sm.last;
        return true;
    }

    // the inputs are quantized and the ids sorted before the tiles run, so the output may lie over them
    const int     device = ggml_cuda_get_device();
    const int     cc     = ggml_cuda_info().devices[device].cc;
    const int64_t ncols  = y->ne[2];
    const ggml_prec prec = ggml_prec_get_src(mm, 1);
    if (!ggml_cuda_fusion_range_ok(cgraph, i, sm.last, { sm.out }) ||
            ncols <= get_mmvq_mmid_max_batch(x->type, cc) || !ggml_cuda_should_use_mmq(x->type, cc, ncols, x->ne[2]) ||
            !ggml_cuda_mmq_fusion_is_efficient(x->type, prec, n_ff, ncols, x->ne[2], device)) {
        return false;
    }

    ggml_tensor gate_w = *x;
    gate_w.ne[1] = n_ff;
    ggml_tensor up_w = gate_w;
    up_w.data = (char *) x->data + n_ff*x->nb[1];

    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.gate       = &gate_w;
    fusion.x_scale    = scale;
    fusion.gate_scale = scale;
    fusion.glu_op     = GGML_CUDA_GLU_OP_SITU;
    fusion.glu_limit  = sm.b;
    fusion.glu_param  = sm.lb;
    fusion.prec_src1  = prec;
    ggml_cuda_mul_mat_q(*cuda_ctx, &up_w, y, ids, sm.out, &fusion);
    last = sm.last;
    return true;
}

// mul_mat(w, r) -> sub(., sinks) [-> cpy(F16)], see ggml_cuda_op_rel_bias_table
static bool ggml_cuda_match_rel_bias_table(const ggml_cgraph * cgraph, int i, int & last) {
    auto next = [cgraph](int j) {
        for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        return j;
    };
    const int i_sub = next(i), i_cpy = i_sub < cgraph->n_nodes ? next(i_sub) : cgraph->n_nodes;
    if (i_sub >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * mm = cgraph->nodes[i], * sub = cgraph->nodes[i_sub];
    const ggml_tensor * w = mm->src[0], * r = mm->src[1];
    // the F16 table of a prefill ends in a cpy; the F32 table of a verify is the sub itself (a few columns: the dot of
    // mul_mat_f32_short_k, so the same values)
    const bool f16 = i_cpy < cgraph->n_nodes && cgraph->nodes[i_cpy]->op == GGML_OP_CPY && cgraph->nodes[i_cpy]->src[0] == sub &&
        ggml_node_has_n_uses(cgraph, i_sub, 1);
    const ggml_tensor * cpy = f16 ? cgraph->nodes[i_cpy] : sub;
    if (!f16 && (sub->type != GGML_TYPE_F32 || r->ne[1]*r->ne[2] > 256)) {
        return false;
    }
    if (mm->op != GGML_OP_MUL_MAT || sub->op != GGML_OP_SUB ||
            sub->src[0] != mm || (f16 && cpy->type != GGML_TYPE_F16) || !ggml_is_contiguous(cpy) ||
            !ggml_are_same_shape(cpy, mm) || w->type != GGML_TYPE_F32 || w->ne[0] != 16 || !ggml_is_contiguous(w) ||
            w->ne[2] != 1 || w->ne[3] != 1 || r->type != GGML_TYPE_F32 || r->nb[0] != sizeof(float) || r->ne[3] != 1 ||
            sub->src[1]->type != GGML_TYPE_F32 || sub->src[1]->ne[0] != 1 || sub->src[1]->ne[1] != r->ne[1] ||
            sub->src[1]->ne[2] != r->ne[2] || sub->src[1]->ne[3] != 1 ||
            !ggml_node_has_n_uses(cgraph, i, 1)) {
        return false;
    }
    // r and the sinks may share memory with the output (both are dead after the sub): the op reads copies then
    last = f16 ? i_cpy : i_sub;
    return true;
}

struct ggml_cuda_rel_bias_mask_match {
    const ggml_tensor * table = nullptr;
    const ggml_tensor * sinks = nullptr;
    const ggml_tensor * idx   = nullptr;
    const ggml_tensor * mask  = nullptr;
    ggml_tensor       * out   = nullptr;
    int                 last  = -1;
    ggml_tensor       * cast  = nullptr; // the F32 copy of the input mask, run first (see below)
};

static bool ggml_cuda_match_rel_bias_mask(const ggml_cgraph * cgraph, int i, ggml_cuda_rel_bias_mask_match & m) {
    auto next = [cgraph](int j) {
        for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        return j;
    };
    int idx[6] = { i };
    for (int k = 1; k < 6; ++k) {
        idx[k] = next(idx[k - 1]);
        if (idx[k] >= cgraph->n_nodes) {
            return false;
        }
    }
    // the first layer of each kind casts the shared input mask to F32 right before its add (the graph casts it once
    // and the later layers reuse it): the cast stays a node of its own, run before the fused kernel
    ggml_tensor * cast = nullptr;
    {
        ggml_tensor * n4 = cgraph->nodes[idx[4]];
        if (n4->op == GGML_OP_CPY && n4->type == GGML_TYPE_F32 && n4->src[0]->type == GGML_TYPE_F16 && idx[5] + 1 <= cgraph->n_nodes) {
            const int i6 = next(idx[5]);
            if (i6 >= cgraph->n_nodes) {
                return false;
            }
            cast   = n4;
            idx[4] = idx[5];
            idx[5] = i6;
        }
    }
    const ggml_tensor * sub  = cgraph->nodes[idx[0]];
    const ggml_tensor * c1   = cgraph->nodes[idx[1]];
    const ggml_tensor * gr   = cgraph->nodes[idx[2]];
    const ggml_tensor * c2   = cgraph->nodes[idx[3]];
    const ggml_tensor * add  = cgraph->nodes[idx[4]];
    ggml_tensor       * cpy  = cgraph->nodes[idx[5]];
    if (cast && add->src[0] != cast && add->src[1] != cast) {
        return false;
    }
    if (sub->op != GGML_OP_SUB || c1->op != GGML_OP_CONT || gr->op != GGML_OP_GET_ROWS || c2->op != GGML_OP_CONT ||
            add->op != GGML_OP_ADD || cpy->op != GGML_OP_CPY) {
        return false;
    }
    const ggml_tensor * table = sub->src[0];
    const ggml_tensor * sinks = sub->src[1]->view_src ? sub->src[1]->view_src : sub->src[1];
    const ggml_tensor * mask  = add->src[0] == c2 ? add->src[1] : add->src[0];
    if (table->type != GGML_TYPE_F32 || !ggml_is_contiguous(table) || sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks) ||
            ggml_nelements(sinks) != table->ne[1]*table->ne[2] || sub->src[1]->ne[0] != 1 ||
            c1->src[0]->view_src != sub || gr->src[0] != c1 || gr->src[1]->type != GGML_TYPE_I32 ||
            c2->src[0]->view_src != gr || (add->src[0] != c2 && add->src[1] != c2) ||
            mask->type != GGML_TYPE_F32 || mask->ne[2] != 1 || cpy->src[0] != add || cpy->type != GGML_TYPE_F16 ||
            !ggml_are_same_shape(cpy, add) || ggml_nelements(gr->src[1]) != add->ne[0]*add->ne[1]*add->ne[3]) {
        return false;
    }
    for (int k = 0; k < 5; ++k) {
        if (!ggml_node_has_n_uses(cgraph, idx[k], 1)) {
            return false;
        }
    }
    m = { table, sinks, gr->src[1], mask, cpy, idx[5], cast };
    return true;
}

// mul(x, w) -> l2_norm, w broadcast over rows; one warp reads and writes its own row, so out may alias x exactly
static bool ggml_cuda_match_mul_l2_norm(const ggml_cgraph * cgraph, int i, int & last) {
    const ggml_tensor * mul = cgraph->nodes[i];
    int j = i + 1;
    for (; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
    if (j >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * nn = cgraph->nodes[j];
    const ggml_tensor * x = mul->src[0];
    const ggml_tensor * w = mul->src[1];
    if (mul->op != GGML_OP_MUL || nn->op != GGML_OP_L2_NORM || nn->src[0] != mul || mul->type != GGML_TYPE_F32 ||
            x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || nn->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, mul) ||
            w->ne[0] != x->ne[0] || x->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) || !ggml_is_contiguous_rows(nn) ||
            !ggml_node_has_n_uses(cgraph, i, 1)) {
        return false;
    }
    const bool ip = nn->data == x->data && nn->nb[1] == x->nb[1] && nn->nb[2] == x->nb[2];
    if ((x->buffer && ggml_cuda_tensors_overlap(nn, x) && !ip) || (w->buffer && ggml_cuda_tensors_overlap(nn, w))) {
        return false;
    }
    last = j;
    return true;
}

// one token: concat(stack, xn) -> mul_mat(states, q) -> soft_max -> out_prod(states, p^T), xn normalized already
static bool ggml_cuda_match_depth_mix_normed(const ggml_cgraph * cgraph, int i, ggml_cuda_depth_mix_match & m) {
    auto next = [cgraph](int j) {
        for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        return j;
    };
    const ggml_tensor * cat = cgraph->nodes[i];
    if (cat->op != GGML_OP_CONCAT) {
        return false;
    }
    const ggml_tensor * stack = cat->src[0];
    const ggml_tensor * xn    = cat->src[1];
    const int64_t       n_t   = xn->ne[2];
    if (xn->type != GGML_TYPE_F32 || xn->ne[1] != 1 || xn->ne[3] != 1 || n_t > 65535 || !ggml_is_contiguous(xn) ||
            ggml_get_op_params_i32(cat, 0) != 1 || stack->type != GGML_TYPE_F32 || stack->ne[0] != xn->ne[0] ||
            stack->ne[2] != n_t || stack->ne[3] != 1 || stack->ne[1] > GGML_CUDA_DEPTH_MIX_MAX_STACK ||
            stack->nb[0] != sizeof(float)) {
        return false;
    }
    const ggml_tensor * q = nullptr;
    int i_op = -1;
    if (ggml_node_get_use_count(cgraph, i) != 2 || !ggml_cuda_match_depth_mix_tail(cgraph, i, n_t, q, i_op)) {
        return false;
    }
    {
        ggml_tensor * last = cgraph->nodes[i_op];
        ggml_tensor * prod = last->op == GGML_OP_CONT ? last->src[0]->view_src : last;
        m = { stack, q, prod->src[1]->view_src, last, i_op };
        m.out_view = *last;
        if (last != prod) {
            // the copy is [n, n_t, nq]: present it as [n, nq, n_t] with its own strides
            m.out_view.ne[1] = last->ne[2]; m.out_view.ne[2] = last->ne[1];
            m.out_view.nb[1] = last->nb[2]; m.out_view.nb[2] = last->nb[1];
        }
    }
    return true;
}

// one token: table = mul_mat(rb, r), sinks = mul_mat(ws, x), then the rel-bias mask pattern from the sub of both
static bool ggml_cuda_match_rel_bias_mask_direct(const ggml_cgraph * cgraph, int i, ggml_cuda_rel_bias_mask_match & m,
        const ggml_tensor *& rb, const ggml_tensor *& r, const ggml_tensor *& ws, const ggml_tensor *& x) {
    auto next = [cgraph](int j) {
        for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        return j;
    };
    const int i_s = next(i), i_sub = next(i_s);
    if (i_sub >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * tab = cgraph->nodes[i];
    const ggml_tensor * snk = cgraph->nodes[i_s];
    if (tab->op != GGML_OP_MUL_MAT || snk->op != GGML_OP_MUL_MAT || cgraph->nodes[i_sub]->op != GGML_OP_SUB) {
        return false;
    }
    if (!ggml_cuda_match_rel_bias_mask(cgraph, i_sub, m)) {
        return false;
    }
    rb = tab->src[0]; r = tab->src[1]; ws = snk->src[0]; x = snk->src[1];
    const ggml_tensor * sub = cgraph->nodes[i_sub];
    const int64_t n_q = m.out->ne[1]*m.out->ne[3];
    if (m.table != tab || m.sinks != snk || rb->type != GGML_TYPE_F32 || !ggml_is_contiguous(rb) || rb->ne[0] > 64 ||
            r->type != GGML_TYPE_F32 || r->ne[0] != rb->ne[0] || r->nb[0] != sizeof(float) || r->ne[2] != n_q || r->ne[3] != 1 ||
            ws->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || ws->ne[0] != x->ne[0] ||
            x->ne[1] != n_q || x->ne[2] != 1 || x->ne[3] != 1 || n_q > 16 || ws->ne[1] != m.out->ne[2] ||
            !ggml_node_has_n_uses(cgraph, i, 1) || !ggml_node_has_n_uses(cgraph, i_s, 1) || sub->src[0] != tab) {
        return false;
    }
    for (const ggml_tensor * t : { r, x, m.mask }) {
        if (t->buffer && ggml_cuda_tensors_overlap(m.out, t)) {
            return false;
        }
    }
    return true;
}

// mul -> l2_norm (q), set_rows (k), set_rows (v), mul -> l2_norm (r), views between: four independent tasks; each l2_norm
// may be followed by a per-token scale (the attention temperature of a full-attention layer), mul(y, s) with s [1, 1, n]
static bool ggml_cuda_match_qkvr_tail(const ggml_cgraph * cgraph, int i, int idx[4], int l2[2], const ggml_tensor * scale[2]) {
    auto next = [cgraph](int j) {
        for (++j; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        return j;
    };
    // a scale of the l2_norm at j: the next node when it multiplies the norm (its only use) by a [1, 1, n] F32 tensor
    auto scaled = [&](int j, int & last) -> const ggml_tensor * {
        const int m = next(j);
        if (m >= cgraph->n_nodes) {
            return nullptr;
        }
        const ggml_tensor * y   = cgraph->nodes[j];
        const ggml_tensor * mul = cgraph->nodes[m];
        const ggml_tensor * sc  = mul->src[1];
        if (mul->op != GGML_OP_MUL || mul->src[0] != y || !ggml_node_has_n_uses(cgraph, j, 1) || mul->type != GGML_TYPE_F32 ||
                sc->type != GGML_TYPE_F32 || sc->ne[0] != 1 || sc->ne[1] != 1 || sc->ne[2] != y->ne[2] || sc->ne[3] != 1 ||
                !ggml_is_contiguous(sc) || !ggml_are_same_shape(mul, y) || !ggml_is_contiguous_rows(mul) || y->ne[3] != 1) {
            return nullptr;
        }
        last = m;
        return sc;
    };
    int q_last = -1, r_last = -1;
    if (!ggml_cuda_match_mul_l2_norm(cgraph, i, q_last)) {
        return false;
    }
    l2[0] = q_last;
    scale[0] = scaled(q_last, q_last);
    const int i_k = next(q_last), i_v = next(i_k), i_r = next(i_v);
    if (i_r >= cgraph->n_nodes || !ggml_cuda_match_mul_l2_norm(cgraph, i_r, r_last)) {
        return false;
    }
    l2[1] = r_last;
    scale[1] = scaled(r_last, r_last);
    // both or neither: a pass scales q and r alike
    if ((scale[0] == nullptr) != (scale[1] == nullptr)) {
        return false;
    }
    const ggml_tensor * ks = cgraph->nodes[i_k];
    const ggml_tensor * vs = cgraph->nodes[i_v];
    for (const ggml_tensor * s : { ks, vs }) {
        if (s->op != GGML_OP_SET_ROWS || s->type != GGML_TYPE_F16 || s->src[0]->type != GGML_TYPE_F32 ||
                (s->src[1]->type != GGML_TYPE_I32 && s->src[1]->type != GGML_TYPE_I64) || !ggml_is_contiguous(s->src[1]) ||
                s->src[1]->ne[0] != s->src[0]->ne[1] || s->src[0]->ne[2] != 1 ||
                s->src[0]->ne[3] != 1 || s->src[0]->nb[0] != sizeof(float)) {
            return false;
        }
    }
    // the tasks run concurrently: no output may share memory with an input of another task
    const ggml_tensor * q_out = cgraph->nodes[q_last];
    const ggml_tensor * r_out = cgraph->nodes[r_last];
    const ggml_tensor * outs[2] = { q_out, r_out };
    const ggml_tensor * ins[6]  = { cgraph->nodes[i]->src[0], cgraph->nodes[i_r]->src[0], ks->src[0], vs->src[0], scale[0], scale[1] };
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 6; ++b) {
            if (b == a) {
                continue; // each l2 task may run in place on its own input, checked by its matcher
            }
            if (ins[b] && ins[b]->buffer && ggml_cuda_tensors_overlap(outs[a], ins[b])) {
                return false;
            }
        }
    }
    idx[0] = q_last; idx[1] = i_k; idx[2] = i_v; idx[3] = r_last;
    return true;
}


// listed in the generated table of ggml-cuda (arch-fusions.cu), see fusion.cuh
// A few tokens: at the attention of a layer pass, the dense weights of the next pass (from the end of this pass's MoE to
// the next pass's MoE: controls, projections, output, router) are prefetched into L2 on a side stream, which runs while
// this pass's attention, output and MoE chains do. The side stream forks from the main one there and joins it at the
// next pass's attention, so every fork has its join within the same graph.
struct ggml_cuda_l2_prefetch_state {
    cudaEvent_t fork    = nullptr;
    cudaEvent_t join    = nullptr;
    bool        pending = false;
    uint64_t    epoch   = 0;
    int         defer   = -1; // the attention whose prefetch forks at the next node, after a cut
    uint64_t    defer_epoch = 0;
};

static std::mutex l2_prefetch_mutex;
static std::atomic<int> l2_prefetch_n_deferred { 0 };

static ggml_cuda_l2_prefetch_state & ggml_cuda_l2_prefetch_get(const ggml_backend_cuda_context & ctx) {
    static std::map<const ggml_backend_cuda_context *, ggml_cuda_l2_prefetch_state> states;
    return states[&ctx];
}

static void ggml_cuda_l2_prefetch_next_pass(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, bool deferred = false) {
    std::unique_lock<std::mutex> lock(l2_prefetch_mutex);
    ggml_cuda_l2_prefetch_state & st = ggml_cuda_l2_prefetch_get(ctx);
    if (st.fork == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st.fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&st.join, cudaEventDisableTiming));
    }
    if (ctx.curr_stream_no != 0) {
        return;
    }
    cudaStream_t main_stream = ctx.stream();
    if (st.pending) {
        if (st.epoch == ctx.graph_epoch) {
            CUDA_CHECK(cudaStreamWaitEvent(main_stream, st.join, 0));
        }
        ctx.graph_forks_open--;
    }
    st.pending = false;
    // a CUDA graph chunk that starts with a fork starts ~100 us late here: fork at the next node then
    if (!deferred && ctx.graph_forks_open == 0 && ctx.graph_cut_point && ctx.graph_cut_point()) {
        st.defer       = i;
        st.defer_epoch = ctx.graph_epoch;
        l2_prefetch_n_deferred++;
        return;
    }

    int j = i + 1;
    for (; j < cgraph->n_nodes && cgraph->nodes[j]->op != GGML_OP_MUL_MAT_ID; ++j) {}
    // a graph without a MoE (the dense draft): the weights from this attention to the next one. Besides the bytes, the
    // side stream keeps the chain from stalling every 16 kernels on this platform (see ~/work/gapbench)
    // GGML_INKLING_NO_DENSE_L2_PREFETCH turns it off (A/B)
    static const bool dense_prefetch = getenv("GGML_INKLING_NO_DENSE_L2_PREFETCH") == nullptr;
    const bool no_moe = j >= cgraph->n_nodes;
    if (no_moe) {
        if (!dense_prefetch) {
            return;
        }
        j = i;
    }
    ggml_cuda_l2_ranges r;
    int64_t total = 0;
    bool next_attn = false;
    for (++j; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_FLASH_ATTN_EXT) {
            next_attn = true;
            if (no_moe) {
                break;
            }
        } else if (n->op == GGML_OP_MUL_MAT_ID && next_attn) {
            break;
        }
        if (n->op != GGML_OP_MUL_MAT) {
            continue;
        }
        const ggml_tensor * w = n->src[0];
        if (w->buffer == nullptr || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }
        const int64_t size = ggml_nbytes(w);
        bool seen = false;
        for (int k = 0; k < r.n && !seen; ++k) {
            seen = r.ptr[k] == (const char *) w->data;
        }
        // 48 MiB at most: the MoE of this pass streams through the rest of L2 meanwhile
        if (seen || r.n == GGML_CUDA_L2_PREFETCH_MAX_RANGES || total + size > (48 << 20)) {
            continue;
        }
        r.ptr[r.n]  = (const char *) w->data;
        r.size[r.n] = size;
        r.n++;
        total += size;
    }
    if (!next_attn || r.n == 0) {
        return;
    }
    cudaStream_t side = ctx.stream(ctx.device, GGML_CUDA_MAX_STREAMS - 1);
    CUDA_CHECK(cudaEventRecord(st.fork, main_stream));
    CUDA_CHECK(cudaStreamWaitEvent(side, st.fork, 0));
    // the prefetch shares DRAM with the attention it overlaps: one token gains from a slower trickle (16 blocks, tg128
    // 114.2 -> 117.5), a verify batch of a few tokens from the full rate (pp4 321 with 64 blocks, 313 with 16)
    ggml_cuda_l2_prefetch(r, side, cgraph->nodes[i]->src[0]->ne[1] == 1 ? 16 : 64);
    CUDA_CHECK(cudaEventRecord(st.join, side));
    st.pending = true;
    st.epoch   = ctx.graph_epoch;
    ctx.graph_forks_open++;
}


// the attention gate of a pass for a verify or decode batch: sigmoid(g)*x (the fused unary-mul, the same formula) read only
// by the output projection, a quantized GEMV of a few columns that would quantize it to q8_1 first. One kernel writes the
// product and its q8_1 rows into the GEMV's activation cache (ggml_cuda_mul_mat_vec_q finds them there)
static __global__ void inkling2_gate_quantize_q8_1(const float * __restrict__ g, const int64_t g_s1, const float * __restrict__ x,
        const int64_t x_s1, float * __restrict__ dst, const int64_t dst_s1, block_q8_1 * __restrict__ y, const int64_t ne00,
        const int64_t ne0) {
    const int64_t i0 = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i0 >= ne0) {
        return;
    }
    const int64_t i1 = blockIdx.y;
    const int64_t i_cont = i1*ne0 + i0;
    const int64_t ib  = i_cont / QK8_1;
    const int64_t iqs = i_cont % QK8_1;
    float xi = 0.0f;
    if (i0 < ne00) {
        const float s = 1.0f / (1.0f + expf(-g[i1*g_s1 + i0]));
        xi = s * x[i1*x_s1 + i0];
        dst[i1*dst_s1 + i0] = xi;
    }
    // as quantize_q8_1
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);
    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    const int sum = warp_reduce_sum<QK8_1>((int) q);
    y[ib].qs[iqs] = q;
    if (iqs > 0) {
        return;
    }
    y[ib].ds = make_half2(d, d * sum);
}

// UNARY(sigmoid) at i, MUL at i + 1, the GEMV after views: true when launched
static bool ggml_cuda_inkling2_gate_quantize(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool off = getenv("GGML_INKLING_NO_GATE_QUANT") != nullptr;
    const ggml_tensor * node = cgraph->nodes[i];
    ggml_tensor * mul = i + 1 < cgraph->n_nodes ? cgraph->nodes[i + 1] : nullptr;
    if (off || ctx.curr_stream_no != 0 || node->op != GGML_OP_UNARY || ggml_get_unary_op(node) != GGML_UNARY_OP_SIGMOID ||
            mul == nullptr || mul->op != GGML_OP_MUL || (mul->src[0] != node && mul->src[1] != node) ||
            !ggml_node_has_n_uses(cgraph, i, 1)) {
        return false;
    }
    const ggml_tensor * us = node->src[0];
    const ggml_tensor * os = mul->src[0] == node ? mul->src[1] : mul->src[0];
    int j = i + 2;
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    const ggml_tensor * mm = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
    constexpr size_t q8_buf_size = 4u << 20; // ggml_cuda_mul_mat_vec_q
    const int64_t ne0p = GGML_PAD(mul->ne[0], MATRIX_ROW_PADDING);
    if (mm == nullptr || mm->op != GGML_OP_MUL_MAT || mm->src[1] != mul || !ggml_is_quantized(mm->src[0]->type) ||
            !ggml_node_has_n_uses(cgraph, i + 1, 1) || mul->type != GGML_TYPE_F32 || us->type != GGML_TYPE_F32 ||
            os->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || !ggml_are_same_shape(us, os) || !ggml_are_same_shape(us, mul) ||
            us->nb[0] != sizeof(float) || os->nb[0] != sizeof(float) || !ggml_is_contiguous_1(us) || !ggml_is_contiguous_1(os) ||
            mul->ne[1] > 8 || mul->ne[2] != 1 || mul->ne[3] != 1 ||
            (size_t) (mul->ne[1]*ne0p*sizeof(block_q8_1)/QK8_1) > q8_buf_size) {
        return false;
    }
    if (ctx.mmvq_q8_buf == nullptr) {
        // under a capture: cudaMalloc is not a stream operation, allowed with the thread in relaxed capture mode
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
        const cudaError_t err = cudaMalloc(&ctx.mmvq_q8_buf, q8_buf_size);
        CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            ctx.mmvq_q8_buf = nullptr;
            return false;
        }
    }
    if (!ggml_cuda_fusion_range_ok(cgraph, i, i + 1, { mul })) {
        return false;
    }
    const dim3 blocks((ne0p + 255)/256, mul->ne[1], 1);
    inkling2_gate_quantize_q8_1<<<blocks, 256, 0, ctx.stream()>>>((const float *) us->data, us->nb[1]/sizeof(float),
        (const float *) os->data, os->nb[1]/sizeof(float), (float *) mul->data, mul->nb[1]/sizeof(float),
        (block_q8_1 *) ctx.mmvq_q8_buf, mul->ne[0], ne0p);
    auto & cached = ctx.mmvq_q8;
    cached.src1  = mul;
    cached.data  = mul->data;
    cached.epoch = ctx.graph_epoch;
    std::copy(mul->ne, mul->ne + GGML_MAX_DIMS, cached.ne);
    std::copy(mul->nb, mul->nb + GGML_MAX_DIMS, cached.nb);
    return true;
}


// GGML_INKLING_FUSION_OFF=name,... turns single fusions off, to find the ones that are not bit-identical to their chain
static bool ggml_inkling2_fusion_on(const char * name) {
    static const std::string off = getenv("GGML_INKLING_FUSION_OFF") ? "," + std::string(getenv("GGML_INKLING_FUSION_OFF")) + "," : "";
    return off.empty() || off.find("," + std::string(name) + ",") == std::string::npos;
}



// GGML_INKLING_FORCE_STAGING: take the staged paths everywhere (copies of every input, the norm through a copy), for
// the test that they give the same output as the direct ones
static bool ggml_inkling2_force_staging() {
    static const bool on = getenv("GGML_INKLING_FORCE_STAGING") != nullptr;
    return on;
}

// GGML_INKLING_FUSION_STATS: counts of the placement-independent fusions and of their staged copies, printed at exit
// (they run when a graph is captured or run without a CUDA graph)
struct ggml_inkling2_stats {
    std::map<std::string, std::pair<long, size_t>> n;
    ~ggml_inkling2_stats() {
        for (const auto & kv : n) {
            fprintf(stderr, "inkling2 fusion stats: %-24s %8ld  %12zu bytes\n", kv.first.c_str(), kv.second.first, kv.second.second);
        }
    }
};

static void ggml_inkling2_count(const char * name, size_t bytes = 0) {
    static const bool on = getenv("GGML_INKLING_FUSION_STATS") != nullptr;
    if (!on) {
        return;
    }
    static ggml_inkling2_stats stats;
    auto & e = stats.n[name];
    e.first++;
    e.second += bytes;
}

// a conv chain input placed over the chain's output or state (res and r2 may alias the output element for element)
static bool ggml_inkling2_conv_input_needs_copy(const ggml_cuda_ssm_conv_update_res_match & m, const ggml_tensor * t, bool may_alias) {
    if (t == nullptr || t->buffer == nullptr) {
        return false;
    }
    if (ggml_cuda_tensors_overlap(m.state, t)) {
        return true;
    }
    // the element-for-element aliases each kernel mode allows (as the matcher checked them before): the scale output and
    // the residual-add output on res (or r2) with the same row stride, the per-head norm output over the rows of res
    bool aliases_out = false;
    if (may_alias && t->data == m.out->data) {
        if (m.norm != 0) {
            aliases_out = t == m.res && m.out->nb[1]*m.out->ne[1] == t->nb[1];
        } else if (m.res2 != nullptr) {
            aliases_out = (t == m.res || t == m.res2) && m.out->nb[1] == t->nb[1];
        } else {
            aliases_out = t == m.res && m.out->nb[1] == t->nb[1];
        }
    }
    return ggml_cuda_tensors_overlap(m.out, t) && !aliases_out;
}

static bool ggml_inkling2_conv_needs_staging(const ggml_tensor * concat, const ggml_cuda_ssm_conv_update_res_match & m) {
    return ggml_inkling2_force_staging() || ggml_inkling2_conv_input_needs_copy(m, concat->src[0], false) || ggml_inkling2_conv_input_needs_copy(m, concat->src[1], false) ||
           ggml_inkling2_conv_input_needs_copy(m, m.conv->src[1], false) || ggml_inkling2_conv_input_needs_copy(m, m.res, true) ||
           ggml_inkling2_conv_input_needs_copy(m, m.dyn, false) || ggml_inkling2_conv_input_needs_copy(m, m.res2, true);
}

// a control whose inputs the allocator placed over its outputs, or whose norm output lies on out shifted (out is the
// scratch of the norm): it runs alone, from copies of those inputs and with the norm written to a copy first
static bool ggml_inkling2_gc_input_overlaps(const ggml_cuda_gated_control_match & m, const ggml_tensor * t) {
    return t && t->buffer && (ggml_cuda_tensors_overlap(m.h, t) || ggml_cuda_tensors_overlap(m.out, t) ||
                              (m.nout && ggml_cuda_tensors_overlap(m.nout, t)));
}

static bool ggml_inkling2_gc_nout_shifted(const ggml_cuda_gated_control_match & m) {
    return (m.nout && ggml_inkling2_force_staging()) || (m.nout && ggml_cuda_tensors_overlap(m.nout, m.out) && m.nout->data != m.out->data);
}

static bool ggml_inkling2_gc_needs_staging(const ggml_cuda_gated_control_match & m) {
    return ggml_inkling2_force_staging() || ggml_inkling2_gc_input_overlaps(m, m.cur) || ggml_inkling2_gc_input_overlaps(m, m.msg) ||
           ggml_inkling2_gc_input_overlaps(m, m.down) || ggml_inkling2_gc_input_overlaps(m, m.forget) ||
           ggml_inkling2_gc_input_overlaps(m, m.gain) || ggml_inkling2_gc_input_overlaps(m, m.nw) || ggml_inkling2_gc_nout_shifted(m);
}

// a fused kernel reads its inputs while it writes its outputs, so an input the allocator placed over an output (dead in
// the unfused order) is read from a copy: the fusion then never depends on where the allocator put the tensors, and the
// same nodes are fused whatever the rest of the graph looks like (several fusions are not bit-identical to the chain)
struct ggml_inkling2_staging {
    ggml_cuda_pool_alloc<char> buf[6];
    ggml_tensor                t[6];
    int                        n = 0;
    explicit ggml_inkling2_staging(ggml_cuda_pool & pool) :
        buf{ ggml_cuda_pool_alloc<char>(pool), ggml_cuda_pool_alloc<char>(pool), ggml_cuda_pool_alloc<char>(pool),
             ggml_cuda_pool_alloc<char>(pool), ggml_cuda_pool_alloc<char>(pool), ggml_cuda_pool_alloc<char>(pool) } {}
};

static const ggml_tensor * ggml_inkling2_stage(ggml_backend_cuda_context & ctx, ggml_inkling2_staging & st, const ggml_tensor * in,
        std::initializer_list<const ggml_tensor *> outs) {
    if (in == nullptr || in->buffer == nullptr) {
        return in;
    }
    bool overlap = ggml_inkling2_force_staging();
    for (const ggml_tensor * o : outs) {
        overlap = overlap || (o && o->buffer && ggml_cuda_tensors_overlap(o, in));
    }
    if (!overlap) {
        return in;
    }
    GGML_ASSERT(st.n < 6); // the bytes from the first to the last element, strides kept
    st.buf[st.n].alloc(ggml_nbytes(in));
    ggml_cuda_memcpy_2d_d2d(st.buf[st.n].get(), 0, in->data, 0, ggml_nbytes(in), 1, ctx.stream());
    ggml_inkling2_count("staged copy", ggml_nbytes(in));
    st.t[st.n] = *in;
    st.t[st.n].data = st.buf[st.n].get();
    return &st.t[st.n++];
}

int ggml_cuda_fusion_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cgraph->nodes[i]->op == GGML_OP_UNARY && ggml_inkling2_fusion_on("gate_quant") && ggml_cuda_inkling2_gate_quantize(*cuda_ctx, cgraph, i)) {
        return 1;
    }
    if (cgraph->nodes[i]->op == GGML_OP_FLASH_ATTN_EXT && cgraph->nodes[i]->src[0]->ne[1] <= 4) {
        static const bool off = getenv("GGML_INKLING_NO_L2_PREFETCH") != nullptr;
        if (!off) {
            ggml_cuda_l2_prefetch_next_pass(*cuda_ctx, cgraph, i);
        }
    } else if (l2_prefetch_n_deferred.load(std::memory_order_relaxed) > 0) {
        int defer = -1;
        {
            std::lock_guard<std::mutex> lock(l2_prefetch_mutex);
            ggml_cuda_l2_prefetch_state & st = ggml_cuda_l2_prefetch_get(*cuda_ctx);
            if (st.defer >= 0 && st.defer < i && st.defer_epoch == cuda_ctx->graph_epoch && cuda_ctx->curr_stream_no == 0) {
                defer = st.defer;
            }
            if (st.defer >= 0) {
                l2_prefetch_n_deferred--;
            }
            st.defer = -1;
        }
        if (defer >= 0) {
            ggml_cuda_l2_prefetch_next_pass(*cuda_ctx, cgraph, defer, true);
        }
    }
    ggml_tensor * node = cgraph->nodes[i];

    // the F16 bias table the graph writes in token chunks (src/models/inkling2.cpp): its REPEAT is only the allocation
    if (node->op == GGML_OP_REPEAT && node->type == GGML_TYPE_F16 && ggml_nelements(node->src[0]) == 1 &&
            strcmp(node->name, "inkling2_rel_bias_chunked") == 0) {
        return 0;
    }

    if (node->op == GGML_OP_MUL_MAT) {
        static const bool router_off = getenv("GGML_INKLING_NO_ROUTER_MM") != nullptr;
        if (!router_off && ggml_cuda_router_mm(*cuda_ctx, node)) {
            return 0;
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        ggml_cuda_rel_bias_mask_match m;
        const ggml_tensor * rb, * r, * ws, * x;
        if (ggml_inkling2_fusion_on("rel_direct") && ggml_cuda_match_rel_bias_mask_direct(cgraph, i, m, rb, r, ws, x) && ggml_cuda_fusion_range_ok(cgraph, i, m.last, { m.out })) {
            ggml_cuda_op_rel_bias_mask_direct(*cuda_ctx, rb, r, ws, x, m.idx, m.mask, m.out);
            return m.last - i;
        }
    }

    if (node->op == GGML_OP_SUB) {
        ggml_cuda_rel_bias_mask_match m;
        if (ggml_inkling2_fusion_on("rel_mask") && ggml_cuda_match_rel_bias_mask(cgraph, i, m) && ggml_cuda_fusion_range_ok(cgraph, i, m.last, { m.out, m.cast })) {
            // the allocator may have placed the output, or the mask cast that runs first here, over inputs that are dead
            // in the unfused order (the cast comes after the gather there): copy those first
            ggml_tensor ins[3] = { *m.table, *m.sinks, *m.mask };
            ggml_cuda_pool_alloc<char> moved[3] = { ggml_cuda_pool_alloc<char>(cuda_ctx->pool()), ggml_cuda_pool_alloc<char>(cuda_ctx->pool()),
                                                    ggml_cuda_pool_alloc<char>(cuda_ctx->pool()) };
            for (int k = 0; k < 3; ++k) {
                if (k == 2 && m.cast) {
                    ggml_cuda_cpy(*cuda_ctx, m.cast->src[0], m.cast);
                }
                if (ins[k].buffer && (ggml_cuda_tensors_overlap(m.out, &ins[k]) || (k < 2 && m.cast && ggml_cuda_tensors_overlap(m.cast, &ins[k])))) {
                    GGML_ASSERT(ggml_is_contiguous(&ins[k]));
                    moved[k].alloc(ggml_nbytes(&ins[k]));
                    ggml_cuda_memcpy_2d_d2d(moved[k].get(), 0, ins[k].data, 0, ggml_nbytes(&ins[k]), 1, cuda_ctx->stream());
                    ins[k].data = moved[k].get();
                }
            }
            ggml_cuda_op_rel_bias_mask(*cuda_ctx, &ins[0], &ins[1], m.idx, &ins[2], m.out);
            return m.last - i;
        }
    }

    if (node->op == GGML_OP_GET_ROWS && node->src[1]->type == GGML_TYPE_I32 && node->src[0]->type == GGML_TYPE_F32 &&
            node->src[0]->ne[0] == 1 && ggml_is_contiguous(node->src[0]) && node->src[1]->nb[0] == sizeof(int32_t) &&
            ggml_nrows(node->src[0]) == node->src[0]->ne[1] && ggml_node_has_n_uses(cgraph, i, 1)) {
        // the expert scales of the selected experts, read by the situ kernel through the ids
        int j = i + 1;
        for (; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {}
        ggml_cuda_situ_match m;
        if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_MUL && cgraph->nodes[j]->src[1] == node &&
                ggml_inkling2_fusion_on("situ_rows") && ggml_cuda_match_situ(cgraph, j, m) && ggml_cuda_fusion_range_ok(cgraph, i, m.last, { m.out })) {
            ggml_cuda_op_situ_fused(*cuda_ctx, &m.gate, &m.up, nullptr, m.inv_b, m.b, m.inv_lb, m.lb, m.out, node->src[0], node->src[1]);
            return m.last - i;
        }
    }

    if (node->op == GGML_OP_MUL) {
        int t[4], l2[2];
        const ggml_tensor * sc[2] = { nullptr, nullptr };
        if (ggml_inkling2_fusion_on("qkvr_tail") && ggml_cuda_match_qkvr_tail(cgraph, i, t, l2, sc) && ggml_cuda_fusion_range_ok(cgraph, i, t[3],
                    { cgraph->nodes[t[0]], cgraph->nodes[t[1]], cgraph->nodes[t[2]], cgraph->nodes[t[3]] })) {
            const ggml_tensor * ql = cgraph->nodes[l2[0]];
            const ggml_tensor * rl = cgraph->nodes[l2[1]];
            const ggml_tensor * rm = rl->src[0];
            ggml_cuda_op_qkvr_tail(*cuda_ctx, node->src[0], node->src[1], ggml_get_op_params_f32(ql, 0), sc[0], cgraph->nodes[t[0]],
                    cgraph->nodes[t[1]], cgraph->nodes[t[2]],
                    rm->src[0], rm->src[1], ggml_get_op_params_f32(rl, 0), sc[1], cgraph->nodes[t[3]]);
            return t[3] - i;
        }
    }

    if (node->op == GGML_OP_MUL) {
        int last = -1;
        if (ggml_inkling2_fusion_on("mul_l2_norm") && ggml_cuda_match_mul_l2_norm(cgraph, i, last) && ggml_cuda_fusion_range_ok(cgraph, i, last, { cgraph->nodes[last] })) {
            ggml_tensor * nn = cgraph->nodes[last];
            ggml_cuda_op_mul_l2_norm(*cuda_ctx, node->src[0], node->src[1], ggml_get_op_params_f32(nn, 0), nn);
            return last - i;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_situ_match m;
        if (ggml_inkling2_fusion_on("situ") && ggml_cuda_match_situ(cgraph, i, m) && ggml_cuda_fusion_range_ok(cgraph, i, m.last, { m.out })) {
            ggml_cuda_op_situ_fused(*cuda_ctx, &m.gate, &m.up, m.s, m.inv_b, m.b, m.inv_lb, m.lb, m.out);
            return m.last - i;
        }
    }

    if (node->op == GGML_OP_SCALE) {
        ggml_cuda_situ_match m;
        if (ggml_inkling2_fusion_on("situ_noscale") && ggml_cuda_match_situ_noscale(cgraph, i, m) && ggml_cuda_fusion_range_ok(cgraph, i, m.last, { m.out })) {
            ggml_cuda_op_situ_fused(*cuda_ctx, &m.gate, &m.up, nullptr, m.inv_b, m.b, m.inv_lb, m.lb, m.out);
            return m.last - i;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID) {
        int last;
        if (ggml_cuda_try_mmid_situ(cuda_ctx, cgraph, i, last)) {
            return last - i;
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        int last;
        if (ggml_inkling2_fusion_on("rel_table") && ggml_cuda_match_rel_bias_table(cgraph, i, last) && ggml_cuda_fusion_range_ok(cgraph, i, last, { cgraph->nodes[last] })) {
            const ggml_tensor * sub = cgraph->nodes[last]->op == GGML_OP_SUB ? cgraph->nodes[last] : cgraph->nodes[last]->src[0];
            ggml_cuda_op_rel_bias_table(*cuda_ctx, node->src[0], node->src[1], sub->src[1], cgraph->nodes[last]);
            return last - i;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        ggml_cuda_depth_mix_match m;
        if (ggml_inkling2_fusion_on("depth_mix") && ggml_cuda_match_depth_mix(cgraph, i, m)) {
            ggml_cuda_depth_mix_take_norm(cgraph, m);
            if (!ggml_cuda_fusion_range_ok(cgraph, i, m.last, { node, m.out, m.nout })) {
                return -1;
            }
            ggml_inkling2_staging st(cuda_ctx->pool());
            const std::initializer_list<const ggml_tensor *> outs = { node, m.out, m.nout, m.softmax };
            ggml_tensor norm = *node;
            norm.src[0] = const_cast<ggml_tensor *>(ggml_inkling2_stage(*cuda_ctx, st, node->src[0], outs));
            const ggml_tensor * stack = ggml_inkling2_stage(*cuda_ctx, st, m.stack, outs);
            const ggml_tensor * q     = ggml_inkling2_stage(*cuda_ctx, st, m.q, outs);
            const ggml_tensor * nw    = ggml_inkling2_stage(*cuda_ctx, st, m.nw, outs);
            ggml_cuda_op_depth_mix(*cuda_ctx, &norm, stack, q, m.softmax, &m.out_view, nw, m.neps, m.nout);
            ggml_inkling2_count(m.nout ? "depth_mix+norm" : "depth_mix");
            return m.last - i;
        }
    }

    if (node->op == GGML_OP_CONCAT) {
        ggml_cuda_depth_mix_match m;
        if (ggml_inkling2_fusion_on("depth_mix_normed") && ggml_cuda_match_depth_mix_normed(cgraph, i, m)) {
            ggml_cuda_depth_mix_take_norm(cgraph, m);
            if (!ggml_cuda_fusion_range_ok(cgraph, i, m.last, { m.out, m.nout })) {
                return -1;
            }
            ggml_inkling2_staging st(cuda_ctx->pool());
            const std::initializer_list<const ggml_tensor *> outs = { m.out, m.nout, m.softmax };
            const ggml_tensor * xn    = ggml_inkling2_stage(*cuda_ctx, st, node->src[1], outs);
            const ggml_tensor * stack = ggml_inkling2_stage(*cuda_ctx, st, m.stack, outs);
            const ggml_tensor * q     = ggml_inkling2_stage(*cuda_ctx, st, m.q, outs);
            const ggml_tensor * nw    = ggml_inkling2_stage(*cuda_ctx, st, m.nw, outs);
            ggml_cuda_op_depth_mix_normed(*cuda_ctx, xn, stack, q, m.softmax, &m.out_view, nw, m.neps, m.nout);
            ggml_inkling2_count(m.nout ? "depth_mix_normed+norm" : "depth_mix_normed");
            return m.last - i;
        }
    }

    if (node->op == GGML_OP_CONCAT) {
        ggml_cuda_gated_control_match m;
        if (ggml_inkling2_fusion_on("gated_control") && ggml_cuda_match_gated_control(cgraph, i, m) && ggml_cuda_fusion_range_ok(cgraph, i, m.last, { m.h, m.out })) {
            {
                ggml_cuda_gated_control_match mn = m;
                if (ggml_inkling2_fusion_on("gc_norm") && ggml_cuda_gated_control_take_norm(cgraph, mn) && ggml_cuda_fusion_range_ok(cgraph, i, mn.last, { mn.h, mn.nout })) {
                    m = mn;
                }
            }
            ggml_inkling2_count(m.nout ? "gated_control+norm" : "gated_control");
            if (ggml_inkling2_gc_needs_staging(m)) {
                ggml_inkling2_count("gated_control staged");
                ggml_inkling2_staging st(cuda_ctx->pool());
                const std::initializer_list<const ggml_tensor *> outs = { m.h, m.out, m.nout };
                ggml_cuda_gated_control_match ss = m;
                ss.cur    = ggml_inkling2_stage(*cuda_ctx, st, m.cur, outs);
                ss.msg    = ggml_inkling2_stage(*cuda_ctx, st, m.msg, outs);
                ss.down   = ggml_inkling2_stage(*cuda_ctx, st, m.down, outs);
                ss.forget = ggml_inkling2_stage(*cuda_ctx, st, m.forget, outs);
                ss.gain   = ggml_inkling2_stage(*cuda_ctx, st, m.gain, outs);
                ss.nw     = ggml_inkling2_stage(*cuda_ctx, st, m.nw, outs);
                if (!m.nout) {
                    ggml_cuda_op_gated_control(*cuda_ctx, ss.cur, ss.msg, ss.eps, ss.down, ss.h, ss.forget, ss.gain, ss.out);
                    return m.last - i;
                }
                ggml_cuda_pool_alloc<char> tmp(cuda_ctx->pool());
                ggml_tensor nout_tmp = *m.nout;
                const bool shifted = ggml_inkling2_gc_nout_shifted(m);
                if (shifted) {
                    GGML_ASSERT(ggml_is_contiguous(m.nout));
                    tmp.alloc(ggml_nbytes(m.nout));
                    nout_tmp.data = tmp.get();
                    ss.nout = &nout_tmp;
                }
                ggml_cuda_op_gated_control_n(*cuda_ctx, 1, &ss.cur, &ss.msg, ss.eps, &ss.down, &ss.h, &ss.forget, &ss.gain, &ss.out,
                    &ss.nw, &ss.neps, &ss.nout);
                if (shifted) {
                    ggml_cuda_memcpy_2d_d2d(m.nout->data, 0, tmp.get(), 0, ggml_nbytes(m.nout), 1, cuda_ctx->stream());
                }
                return m.last - i;
            }
            // the q, k and v controls of a looped layer follow one another, each reading nothing the others write: for a
            // few tokens they run as one launch each for the down projection and the mix
            ggml_cuda_gated_control_match ms[GATED_CONTROL_MAX_JOBS] = { m };
            int n_jobs = 1;
            const int n_t = (int) (ggml_nelements(m.cur)/m.cur->ne[0]);
            // batched, h is not written (see ggml_cuda_op_gated_control_n): each control's h must be read only inside it
            const bool can_batch = ggml_inkling2_fusion_on("gc_batch") && n_t <= 64 && ggml_cuda_fusion_range_ok(cgraph, i, m.last, { m.nout ? m.nout : m.out });
            while (can_batch && n_jobs < GATED_CONTROL_MAX_JOBS) {
                int j = ms[n_jobs - 1].last + 1;
                while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                    ++j;
                }
                ggml_cuda_gated_control_match mj;
                if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_CONCAT || !ggml_cuda_match_gated_control(cgraph, j, mj) ||
                        !ggml_are_same_shape(mj.cur, m.cur) || mj.down->ne[1] != m.down->ne[1]) {
                    break;
                }
                {
                    ggml_cuda_gated_control_match mn = mj;
                    if (ggml_inkling2_fusion_on("gc_norm") && ggml_cuda_gated_control_take_norm(cgraph, mn) && ggml_cuda_fusion_range_ok(cgraph, j, mn.last, { mn.nout })) {
                        mj = mn;
                    }
                }
                if (!ggml_cuda_fusion_range_ok(cgraph, j, mj.last, { mj.nout ? mj.nout : mj.out }) || ggml_inkling2_gc_needs_staging(mj)) {
                    break;
                }
                // run at once, no job may write where another reads or writes: in the unfused order the allocator may
                // give a later control the memory of an earlier one's dead scratch
                const auto clash = [](const ggml_cuda_gated_control_match & x, const ggml_cuda_gated_control_match & y) {
                    for (const ggml_tensor * w : { (const ggml_tensor *) x.out, (const ggml_tensor *) x.nout }) {
                        for (const ggml_tensor * t : { y.cur, y.msg, (const ggml_tensor *) y.out, (const ggml_tensor *) y.nout }) {
                            if (w && t && ggml_cuda_tensors_overlap(w, t)) {
                                return true;
                            }
                        }
                    }
                    return false;
                };
                bool independent = true;
                for (int k = 0; k < n_jobs && independent; ++k) {
                    independent = !clash(ms[k], mj) && !clash(mj, ms[k]);
                }
                if (!independent) {
                    break;
                }
                ms[n_jobs++] = mj;
            }
            if (n_jobs > 1) {
                const ggml_tensor * cur[GATED_CONTROL_MAX_JOBS], * msg[GATED_CONTROL_MAX_JOBS], * down[GATED_CONTROL_MAX_JOBS];
                const ggml_tensor * forget[GATED_CONTROL_MAX_JOBS], * gain[GATED_CONTROL_MAX_JOBS];
                ggml_tensor * h[GATED_CONTROL_MAX_JOBS], * out[GATED_CONTROL_MAX_JOBS];
                const ggml_tensor * nw[GATED_CONTROL_MAX_JOBS];
                ggml_tensor * nout[GATED_CONTROL_MAX_JOBS];
                float neps[GATED_CONTROL_MAX_JOBS];
                for (int k = 0; k < n_jobs; ++k) {
                    cur[k] = ms[k].cur; msg[k] = ms[k].msg; down[k] = ms[k].down; h[k] = ms[k].h;
                    forget[k] = ms[k].forget; gain[k] = ms[k].gain; out[k] = ms[k].out;
                    nw[k] = ms[k].nw; neps[k] = ms[k].neps; nout[k] = ms[k].nout;
                }
                ggml_cuda_op_gated_control_n(*cuda_ctx, n_jobs, cur, msg, m.eps, down, h, forget, gain, out, nw, neps, nout);
                return ms[n_jobs - 1].last - i;
            }
            if (m.nout) {
                ggml_cuda_op_gated_control_n(*cuda_ctx, 1, &m.cur, &m.msg, m.eps, &m.down, &m.h, &m.forget, &m.gain, &m.out,
                    &m.nw, &m.neps, &m.nout);
                return m.last - i;
            }
            ggml_cuda_op_gated_control(*cuda_ctx, m.cur, m.msg, m.eps, m.down, m.h, m.forget, m.gain, m.out);
            return m.last - i;
        }
    }

    if (node->op == GGML_OP_CONCAT) {
        ggml_cuda_ssm_conv_update_res_match m;
        if (ggml_inkling2_fusion_on("conv") && ggml_cuda_match_ssm_conv_update_res(cgraph, i, m)) {
            // inputs the allocator placed over an output or the state are read from copies (res and r2 may alias the
            // output element for element); a chain with copies runs alone
            const auto needs_copy = [&](const ggml_tensor * t, bool may_alias) {
                return (t && t->buffer && ggml_inkling2_force_staging()) || ggml_inkling2_conv_input_needs_copy(m, t, may_alias);
            };
            ggml_inkling2_count(m.norm ? "conv+norm" : m.res2 ? "conv+res2" : "conv");
            if (ggml_inkling2_conv_needs_staging(node, m)) {
                ggml_inkling2_count("conv staged");
                if (!ggml_cuda_fusion_range_ok(cgraph, i, m.last, { m.out })) {
                    return -1;
                }
                ggml_inkling2_staging st(cuda_ctx->pool());
                const auto stage = [&](const ggml_tensor * t, bool may_alias) {
                    return needs_copy(t, may_alias) ? ggml_inkling2_stage(*cuda_ctx, st, t, { t }) : t;
                };
                ggml_tensor concat = *node;
                ggml_tensor conv   = *m.conv;
                concat.src[0] = const_cast<ggml_tensor *>(stage(node->src[0], false));
                concat.src[1] = const_cast<ggml_tensor *>(stage(node->src[1], false));
                conv.src[1]   = const_cast<ggml_tensor *>(stage(m.conv->src[1], false));
                conv.src[0]   = &concat;
                const ggml_tensor * res  = stage(m.res, true);
                const ggml_tensor * dyn  = stage(m.dyn, false);
                const ggml_tensor * res2 = stage(m.res2, true);
                ggml_cuda_op_ssm_conv_update_res(*cuda_ctx, &concat, m.state, &conv, res, m.out, ggml_get_op_params_f32(m.scale, 0), m.norm, m.eps, res2, dyn,
                        m.head_size, m.kw, m.slot_nb, m.chan_nb, m.seq_nb);
                return m.last - i;
            }
            // the next chain right after it, reading nothing this one writes: both in one launch
            int j = m.last + 1;
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                ++j;
            }
            ggml_cuda_ssm_conv_update_res_match m2;
            if (ggml_inkling2_fusion_on("conv_pair") && j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_CONCAT && ggml_cuda_match_ssm_conv_update_res(cgraph, j, m2) &&
                    !ggml_inkling2_conv_needs_staging(cgraph->nodes[j], m2) &&
                    ggml_cuda_ssm_conv_chains_independent(cgraph->nodes[i], m, cgraph->nodes[j], m2) &&
                    ggml_cuda_fusion_range_ok(cgraph, i, m2.last, { m.out, m2.out })) {
                const auto chain = [](const ggml_tensor * concat, const ggml_cuda_ssm_conv_update_res_match & mm) {
                    return ggml_cuda_ssm_conv_chain{ concat, mm.state, mm.conv, mm.res, mm.out, ggml_get_op_params_f32(mm.scale, 0),
                        mm.norm, mm.eps, mm.res2, mm.dyn, mm.head_size, mm.kw, mm.slot_nb, mm.chan_nb, mm.seq_nb };
                };
                if (ggml_cuda_op_ssm_conv_update_res_pair(*cuda_ctx, chain(cgraph->nodes[i], m), chain(cgraph->nodes[j], m2))) {
                    return m2.last - i;
                }
            }
            if (!ggml_cuda_fusion_range_ok(cgraph, i, m.last, { m.out })) {
                return -1;
            }
            ggml_cuda_op_ssm_conv_update_res(*cuda_ctx, node, m.state, m.conv, m.res, m.out, ggml_get_op_params_f32(m.scale, 0), m.norm, m.eps, m.res2, m.dyn, m.head_size,
                    m.kw, m.slot_nb, m.chan_nb, m.seq_nb);
            return m.last - i;
        }
    }

    return -1;
}
