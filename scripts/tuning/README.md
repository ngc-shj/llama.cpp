# Tuning checks

Scripts for the checks that `TUNING.md` asks for. Each starts a fresh `llama-server` (or uses one), so they compare
builds and settings end to end. Set the model and the server command line once:

```sh
export BIN=~/src/llama.cpp/build/bin MODEL=/models/model.gguf
export SERVER_ARGS="-ngl 999 -fa on -c 131072 -np 1 -ub 2048 --jinja"   # the production preset
export CUDA_VISIBLE_DEVICES=<GPU UUID> FREE_MIN=22900                     # wait for this much free memory before a start
```

`env.sh` lists the settings and their defaults (port, the free-memory probe, the text long prompts are cut from).

| Script | What it answers |
| --- | --- |
| `check.sh golden long` | one server: md5 of the greedy tokens of three prompts, and a long prompt (~105k tokens) sent cold then re-sent three times (partial cache reuse); run `long` first or alone when the cold result matters |
| `cold.sh 20` | 20 fresh servers, each sent the long prompt once, and the count of each output: rare differences show only here |
| `abba.sh "A B B A" "prefill ttft gen"` | a fresh server per arm in that order; arm X is `ARM_X_BIN`, `ARM_X_ENV`, `ARM_X_ARGS` |
| `upstream-check.sh` | whether the common layer gives upstream's results: KLD and top-1 against upstream's logits at ubatch 512 and 1, greedy md5 on both, `test-backend-ops -o FLASH_ATTN_EXT` (`UPSTREAM_BIN`, `COMMON_BIN`, `CHECK_MODELS`) |
| `client.py` | the requests behind them, against a running server: `golden`, `long`, `prefill`, `ttft`, `gen` |

Examples:

```sh
scripts/tuning/check.sh golden long                          # after every change: goldens must not move (class E)
scripts/tuning/cold.sh 20                                    # determinism of the long prompt, cold
ARM_A_BIN=/opt/llama/bin ARM_B_BIN=$BIN \
    scripts/tuning/abba.sh "A B B A A B" "ttft prefill gen"  # old build against new, one session
ARM_B_ENV="GGML_CUDA_NO_XFER_BATCH=1" scripts/tuning/abba.sh "A B B A" prefill   # a switch on and off
```

Notes:

- Compare numbers within one run of `abba.sh`; another session, clock or temperature moves them more than most changes.
- `client.py prefill` sends each measured prompt right after a warm-up of the same length, so it also measures what one
  request leaves for the next (background copies); `ttft` and `gen` leave generation between requests.
- A build with work in progress is not a baseline: compare against a clean build of the base commit.
