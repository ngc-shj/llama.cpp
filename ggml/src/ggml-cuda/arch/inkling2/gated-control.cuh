#include "../../common.cuh"

#define GATED_CONTROL_MAX_JOBS 3

// fused concat(cur, msg) -> rms_norm -> mul_mat(down) -> mul_mat(forget), tanh, mul, sub -> mul_mat(gain), tanh, mul -> add,
// per token, matched in ggml_cuda_try_fuse
void ggml_cuda_op_gated_control(ggml_backend_cuda_context & ctx,
        const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * down, ggml_tensor * h,
        const ggml_tensor * forget, const ggml_tensor * gain, ggml_tensor * out);

// n_jobs controls of the same shape (n, rank, tokens) in one launch each for the down projection and the mix, for a few
// tokens; each job computes exactly what a single control does. With more than one job, h goes to a pool buffer and the
// h tensors are left unwritten: the caller makes sure nothing outside the controls reads them.
// A job with nout[j] also applies the rms_norm(out)*nw[j] that follows the control, into nout[j]; out[j] is then only
// scratch and nout[j] may share its memory exactly, but not overlap it otherwise (nw, neps and nout may be null)
void ggml_cuda_op_gated_control_n(ggml_backend_cuda_context & ctx, int n_jobs,
        const ggml_tensor * const * cur, const ggml_tensor * const * msg, float eps,
        const ggml_tensor * const * down, ggml_tensor * const * h,
        const ggml_tensor * const * forget, const ggml_tensor * const * gain, ggml_tensor * const * out,
        const ggml_tensor * const * nw = nullptr, const float * neps = nullptr, ggml_tensor * const * nout = nullptr);
