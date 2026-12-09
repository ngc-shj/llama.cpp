# Tuning a model on this fork: read this first

This is the starting point for making another model as fast as Inkling 2 Mini became here, without losing what made
that work trustworthy: outputs that stay the same run after run and match a reference. Read it before writing code,
then `FORK.md` (the layer rules), then the Inkling log and write-up it points to.

## What you start from

Start from `common`, not from upstream. Most of what made Inkling fast is generic and already there; a new model adds
only its own branch `arch/<name>` (graph, fusions, options), as `FORK.md` describes.

| In `common` | What it fixes | Turn off to compare |
| --- | --- | --- |
| One CUDA stream for all contexts of a device | a kernel queued behind another context's event started 200-230 us late (WSL2) | `GGML_CUDA_NO_SHARED_STREAM` |
| Small host/device copies batched into one kernel | each copy costs ~10 us of copy-engine latency behind a slow link | `GGML_CUDA_NO_XFER_BATCH` |
| Deferred input uploads in the scheduler | the host waited for the GPU before every ubatch | (none; always on) |
| Kept graph inputs: only the 4 KiB chunks of a mask or index that changed are uploaded | 105k-token decode masks re-sent every step | `GGML_SCHED_NO_KEPT_INPUTS` |
| CUDA graphs captured always, keyed by node count and shapes, cut in chunks (8192 nodes; 512 for a graph captured again before a replay) | direct launches cost ~50 us of host time each under WSL2; long chunks make prefill wait for capture | `GGML_CUDA_DISABLE_GRAPHS`, `GGML_CUDA_GRAPH_CHUNK_SIZE`, `GGML_CUDA_GRAPH_CHUNK_SIZE_RECAPTURED` |
| Background state copies for checkpoints and the prompt cache; sliding-window cells copied on the device first | a 172 MB checkpoint over the eGPU link blocked prefill | flags `LLAMA_STATE_SEQ_FLAGS_ASYNC*`; tests in `tests/test-state-lifetime.cpp` |
| Tiled MoE GEMMs, batched copies, flash attention with an indexed bias and a K/V tile list | MoE and long-context attention kernels | per kernel, see the Inkling log |
| Backend sampling with draft tokens on the device; draft state on the device | host round trips between draft and verify | `LLAMA_SPEC_DEV_TOKENS=0`, `LLAMA_DSPARK_HOST_STATE` |
| Arch options, model hooks, graph opt-ins, the generated fusion table | a model's choices without model names in `common` | see `FORK.md` |
| Checkpoint policy (`--checkpoint-min-pos`, `--checkpoint-end-gap`), `--cache-ram-min-tokens` | checkpoint and prompt-cache copies a deployment did not need | default 0 = upstream policy |

Numerical shortcuts (FP16 KQ accumulation, exact OUT_PROD, any-order sums, the short-K and skinny F32 products) are in
`common` but off unless a graph opts in (`fa_prec_acc`, `ggml_prec_set_acc`, `GGML_HINT_SUM_ANY_ORDER`,
`graph_any_order()`).

Where the evidence is: `llama.cpp/INKLING-TUNING.md` in github.com/ngc-shj/inference-deploy (branch
`docs/inkling-tuning`) logs every change, adopted or dropped, with its measurement; the write-up (DOI
10.5281/zenodo.24693931, `paper/` of the same branch) explains the main results, sections 5-8 in particular.

## The first steps on a new model

1. Write down the model's structure against upstream: attention kinds (full, sliding window, linear/recurrent), MoE
   (experts, slots, router), draft or MTP heads, state kinds, what upstream implements and how fast. Check whether an
   `arch/<name>` branch already exists (`arch/qwen4` does) and what it has done.
2. Decide what must fit: the card's budget, ubatch, context, draft. Under WSL2 the VRAM budget is silent: past it the
   driver pages to system memory without an error.
3. Measure upstream at its best fitting ubatch: llama-bench pp2048, server prefill at 2k/8k/45k/120k, time to first
   token, generation with and without the draft, VRAM. This is the baseline every claim refers to.
4. Make the goldens before changing anything (below); `scripts/tuning/` has the checks.
5. Attribute the time before optimizing: kernel families from a CUPTI trace, GPU idle between graphs, host work per
   step, memory traffic against the card's rate. Pick work by size of the attributed time.
6. For each technique in the table above and in the Inkling log, say whether it applies to this model and what it
   should be worth. Port the arch-side ideas (fusions, graph shapes) only where the structure matches.

## Correctness: goldens and classes

- Goldens: three fixed prompts x 512 greedy tokens (md5), one long prompt (~100k tokens) sent cold and re-sent three
  times so that it reuses part of the cache, KL divergence and top-1 agreement against a CPU reference (32 chunks).
- Class E (bit-identical): common-layer changes, refactors, data movement, kernels that claim the same arithmetic. The
  goldens must not move.
- Class N (changes the numbers): taken only when deterministic, no worse in KLD and top-1, and worth its cost. It sets
  new goldens.
- Determinism is checked by repetition: at least 20 cold runs of the long prompt with identical text. A rate of 5-10%
  can give 0 hits in 20-30 runs; compute the probability before concluding. When outputs differ rarely, find the first
  differing token and step, then fix inputs, state (hash the KV and recurrent state), and timing (insert a delay or a
  sync) one at a time. Inkling's rare 105k difference was a background copy deciding which cells the next tokens took.
- `common` must keep upstream's results for models that do not opt in: four dense models (greedy md5 and KLD against
  upstream at ubatch 512 and 1) and the new model's upstream graph with and without its draft, plus
  `test-backend-ops -o FLASH_ATTN_EXT`. A KLD at the noise floor once hid a greedy difference; compare the bytes.
- Known exception (Metal): with a draft (MTP or a draft model), the output differs from upstream's, and the fork's is
  the one that matches greedy decoding without a draft. Upstream computes the 2..4-row matmuls of a speculative verify
  with the few-row MMA kernel (Q8_0) or the small-batch matvec kernels (F32/F16/BF16), which sum in another order than
  the single-row matvec of a decode step; the verify rows then round differently from the decode of the same tokens,
  and an accepted draft can change the text. Two commits give each verify row the single-row arithmetic, "ggml-metal:
  Q8_0 matvecs of 2..4 rows as single-row matvecs" and "ggml-metal: single-row kernel for F32/F16/BF16 matvecs of 2..4
  rows"; `GGML_METAL_MV_NT_FIRST=0` restores upstream's kernels and upstream's MTP output
  (Qwen4-35B-A3B, 4 server prompts: 2 differ from upstream with the fork's default, 0 with `=0`). Upstream has the
  same verify-vs-decode mismatch, which is worth reporting there.

## Measuring

`scripts/tuning/README.md` lists the scripts: goldens and the long prompt (`check.sh`), repeated cold runs (`cold.sh`),
one-session comparisons of builds or switches (`abba.sh`), and the comparison of `common` with upstream
(`upstream-check.sh`).

- Compare in one session, ABBA, a fresh server per arm, with free VRAM checked before each start and clocks and
  temperature noted. Numbers from different sessions are not compared.
- Compare against a clean build of the base commit, never against a build with work in progress: a runtime mode in a
  shared kernel once made every instance ~6% slower, and the kernel times compared against it were meaningless.
- Judge end to end: server prefill, time to first token, ms per step, VRAM. A kernel-time gain can come with a loss
  elsewhere (a stall, an allocation, a wait); measure the other metrics before calling it a gain.
- Repeat the measurement that decides, and report ranges, not single values.

## Pitfalls seen on Inkling

- A runtime branch in a templated kernel raises register use for all instances; make it a template parameter.
- Graph chunking, capture and replay interact with prefill and decode differently; measure both.
- Background work (state copies, uploads) can change which cache cells a batch takes, and with them the summation
  order: deterministic placement matters as much as deterministic kernels.
- Fusions that do not reproduce their chain, or whose matching depends on buffer placement, change greedy output.
- The scheduler and backend run ahead of the GPU; anything the host writes later must be ordered with what the GPU
  still reads.
- The machine matters as much as the code. On the WSL2 box Inkling was tuned on: no build beside a GPU test, builds at
  -j 4 at most, the host disk's free space checked (a full disk under the WSL disk image hung WSL during builds), the
  production server stopped before GPU tests, and the VRAM budget, which is exceeded silently, checked at every start.

## Decisions for a person

Stop and report at these points instead of deciding alone:

- the time attribution is ready (what to work on first);
- a class N change is proposed (new goldens);
- a trade-off appears between VRAM, latency and throughput;
- a fault is found in `common` (it affects every model).

## Records, review, commits

- Log every change, adopted or dropped, with the measurement that decided it, in a `<MODEL>-TUNING.md` like the
  Inkling one. A dropped idea with its numbers saves the next person the same attempt.
- After each milestone get an external review (a second model or a person) and answer every finding: fixed, or
  rejected with a reason.
- Commit messages say why the change was needed. Commits made by an assistant end with `Assisted-by: <assistant>`
  (`AGENTS.md`); pushing, tagging and installing are left to a person.
