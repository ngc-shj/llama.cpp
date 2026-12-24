# Fork layers

Write-up of the Inkling 2 Mini work: "Tuning a Hybrid MoE Model on a Single eGPU: Inkling 2 Mini in llama.cpp",
https://doi.org/10.5281/zenodo.24693931 (code at tag inkling2-paper-v1).

This fork keeps its changes in layers over upstream, so a new model can be added without touching the code of another:

```
upstream (ggml-org/llama.cpp)
└── common            generic changes: kernels, backend APIs, scheduler, KV/state handling, server
    └── arch/<name>   one model architecture: its graph, its kernels and fusions, its options
```

`common` must build and run every model on its own and give upstream's results for the models it does not opt in: on
LFM2-1.2B, Llama-3.2-1B and Qwen3 (1.7B Q8_0, 0.6B BF16) the logits match upstream within the storage noise of the
KLD check and greedy generation matches byte for byte, and so does Inkling 2 Mini on upstream's own graph, with and
without its DSpark draft (an MoE model: the dense ones never reach the MoE paths). An `arch/<name>` branch adds one
model and only that model's files: `src/models/`, `ggml/src/ggml-cuda/arch/<name>/`, `ggml/src/ggml-metal/arch/<name>/`, its section of this file and its
entries in the per-model tables of `src/llama-arch.cpp`. `scripts/check-common-layer.sh <upstream> common arch/<name>`
fails on a change to any other file.

`inkling-exp2` is the tuning history of Inkling 2 Mini, kept as it was (with its original commit trailers) because the
tuning log and the paper cite its hashes; it is not a base for upstream submissions.

To make another model fast on this fork, start with `TUNING.md`.

## What goes where

| Change | Layer | Place |
| --- | --- | --- |
| A kernel or op any model can use (e.g. tiled MoE, batched copies, a flash-attention feature) | common | `ggml/`, `ggml/src/ggml-cuda/*.cu` |
| A fusion of a subgraph only one model builds, and its kernels | arch | `ggml/src/ggml-cuda/arch/<name>/`, which defines `ggml_cuda_fusion_<name>()`; the build lists it in a generated table (see `ggml-cuda/fusion.cuh`). Each fusion calls `ggml_cuda_fusion_range_ok()` before it launches |
| The same on Metal: a fusion and its kernels | arch | `ggml/src/ggml-metal/arch/<name>/`: `*.cpp` registered with `ggml_metal_register_fusion()` from `ggml_metal_arch_register_<name>()`, kernels in `<name>.metal`, their arguments in `<name>-impl.h` (see `ggml-metal/ggml-metal-arch.h`) |
| The graph of a model | arch | `src/models/<name>.cpp`, `src/models/models.h` |
| A switch of one model | arch | an arch option: `llama_set_arch_option(ctx, "<name>.<key>", value)` or `--arch-option <name>.<key>=<value>`, read in the graph with `cparams.arch_option()` |
| A model-specific decision inside the context (e.g. what to reserve) | common declares, arch overrides | a virtual hook on `llama_model` (e.g. `reserve_as_embd()`) |
| A graph input layout only some graphs read | common, opt-in | a parameter of the input builder that the graph passes (e.g. `allow_by_pos` of `build_inp_mem_hybrid_iswa_rel()`) |
| A numerical shortcut (lower precision, any-order sums) | common implements, the graph opts in | `llm_graph_context::fa_prec_acc` (FP16 KQ accumulation), `ggml_prec_set_acc()` on OUT_PROD (exact F32), `llm_graph_context::moe_sum_any_order` (`GGML_HINT_SUM_ANY_ORDER`) |
| A policy tuned for one deployment | common, off by default | an option (e.g. `--checkpoint-min-pos`, `--checkpoint-end-gap`) |

No model-named API in `include/llama.h` and no model name in the code of the common layer: the
`scripts/check-common-layer.sh` check fails on one. Comments that only cite a model as an example are listed as notes;
a line that must name a model (inside code upstream keeps per model) carries `layer-check: allow` with the reason. Add
each new arch's names to its `MODEL_NAMES`.

## Inkling 2 Mini (arch/inkling2)

- `--arch-option inkling2.moe_sum_any_order=1`: the MoE block adds its slots into the token rows with atomics, about
  6% faster prefill, not bitwise reproducible. Off by default.
- The production server also sets `--checkpoint-min-pos 512 --checkpoint-end-gap 1024` (a 172 MB checkpoint over an
  eGPU link).

## Muse Glimmer (arch/glimmer)

- The graph lets the device make the KQ masks of a prompt batch from the positions (`allow_mask_pos` of
  `build_attn_inp_kv_iswa()`): the base mask and the window mask of a 512-token batch are 5-9 MB of F16 that the host
  no longer writes and uploads. Same values, about 2% faster prefill at 8,810 tokens on an eGPU link.
- The attention gate carries `GGML_HINT_CONCURRENT`: on CUDA the dense product of a prompt batch runs on a side stream
  beside RoPE, up to the gated product. Same values, about 0.5% faster prefill. `GGML_CUDA_MMQ_SIDE=0` turns it off.

## Switches kept for diagnosis

- `LLAMA_SPEC_DEV_TOKENS=0`: the draft tokens of a DSpark verify go through the host instead of a device buffer.
- `GGML_CUDA_NO_HOST_WEIGHT_READ`: GET_ROWS of weights in pinned host memory copies them first instead of reading in place.
- `GGML_CUDA_MMQ_SIDE`: `0` keeps the dense products with `GGML_HINT_CONCURRENT` on the main stream; `n` sends the n-th of
  consecutive products of one src1 to the side stream without the hint (`9`: any of them), to try it on another graph.

## Tests

- `tests/test-state-lifetime.cpp` (build with `-DLLAMA_STATE_TEST_HOOKS=ON`): a background state copy does not
  outlive the buffer it writes into, and the tokens decoded while it runs land in the cells they land in without it
  (same logits byte for byte); it holds the copies at a test hook, so each case is decided by order.

## Updating

```
git rebase --onto <new upstream> <old upstream> common
git rebase --onto common <old common> arch/<name>      # for each arch branch
scripts/check-common-layer.sh
```

Then check that each arch still takes its fused paths, not only that its outputs match: an upstream change can make a
fusion stop matching, or make it copy inputs the allocator now places under its output, and both stay exact while the
arch gets slower. Compare the fusion hit and staging counts of the arch (for Inkling 2, `GGML_INKLING_FUSION_STATS=1`)
before and after on the same requests, with the CUDA kernel counts per step. Two such cases on the rebase onto
de96f03cd: the expert scale moved into `ggml_mul_mat_id_ext`, and the allocator began to reuse view parents in place
(`llama_model::graph_keep_view_parents()`).
