# Fork layers

This fork keeps its changes in layers over upstream, so a new model can be added without touching the code of another:

```
upstream (ggml-org/llama.cpp)
└── common            generic changes: kernels, backend APIs, scheduler, KV/state handling, server
    └── arch/<name>   one model architecture: its graph, its kernels and fusions, its options
```

`common` must build and run every model on its own; an `arch/<name>` branch adds one model and only the files of that model.

## What goes where

| Change | Layer | Place |
| --- | --- | --- |
| A kernel or op any model can use (e.g. tiled MoE, batched copies, a flash-attention feature) | common | `ggml/`, `ggml/src/ggml-cuda/*.cu` |
| A fusion of a subgraph only one model builds, and its kernels | arch | `ggml/src/ggml-cuda/arch/<name>/`, registered with `ggml_cuda_register_fusion()` (see `ggml-cuda/fusion.cuh`) |
| The same on Metal: a fusion and its kernels | arch | `ggml/src/ggml-metal/arch/<name>/`: `*.cpp` registered with `ggml_metal_register_fusion()` from `ggml_metal_arch_register_<name>()`, kernels in `<name>.metal`, their arguments in `<name>-impl.h` (see `ggml-metal/ggml-metal-arch.h`) |
| The graph of a model | arch | `src/models/<name>.cpp`, `src/models/models.h` |
| A switch of one model | arch | an arch option: `llama_set_arch_option(ctx, "<name>.<key>", value)`, read in the graph with `cparams.arch_option()` |
| A model-specific decision inside the context (e.g. what to reserve) | common declares, arch overrides | a virtual hook on `llama_model` (e.g. `reserve_as_embd()`) |
| A graph input layout only some graphs read | common, opt-in | a parameter of the input builder that the graph passes (e.g. `allow_by_pos` of `build_inp_mem_hybrid_iswa_rel()`) |

No model-named API in `include/llama.h` and no model name in the code of the common layer: the
`scripts/check-common-layer.sh` check fails on one (comments that only cite a model as an example are listed as notes).
Add each new arch's names to its `MODEL_NAMES`.

## Updating

```
git rebase --onto <new upstream> <old upstream> common
git rebase --onto common <old common> arch/<name>      # for each arch branch
scripts/check-common-layer.sh
```

A static build must link the CUDA backend whole (`--whole-archive`), or the CUDA fusions of `arch/` are dropped: they
register from static initializers that nothing else references. The shared build (the default) needs nothing.
