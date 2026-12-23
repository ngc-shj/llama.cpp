#!/usr/bin/env bash
# Flags model-specific code in the common layer of this fork: lines that the common branch adds over upstream and that
# name a model. Model code belongs to an arch/<name> branch on top of common (ggml/src/ggml-cuda/arch/<name>/, src/models/,
# arch options and model hooks); see FORK.md.
#
#   scripts/check-common-layer.sh [upstream-ref] [common-ref] [arch-ref...]
#
# Each arch-ref is also checked the other way: an arch branch may change only its own files (src/models/,
# ggml/src/ggml-cuda/arch/<name>/, ggml/src/ggml-metal/arch/<name>/), its section of FORK.md and its entries in the per-model tables of src/llama-arch.cpp;
# a change to any other file is generic and belongs in common.
#
# MODEL_NAMES (an extended regex, case-insensitive) lists the names to look for; add one with each arch branch.
# Code lines fail the check; comment lines that only use a model as an example are listed as notes. A line that must
# name a model (inside code that upstream itself keeps per model, e.g. a speculative decoder) carries the marker
# "layer-check: allow" with the reason, and is listed as a note.

set -euo pipefail

upstream=${1:-$(git merge-base origin/master "${2:-common}")}
common=${2:-common}
MODEL_NAMES=${MODEL_NAMES:-'inkling|dspark|qwen4|glimmer'}
ALLOW=(':!scripts/check-common-layer.sh' ':!FORK.md' ':!TUNING.md')  # the docs of the fork cite its models as examples

fail=0
file=
while IFS= read -r line; do
    case $line in
        '+++ b/'*) file=${line#+++ b/}; continue ;;
        '+++'*|'---'*) continue ;;
        +*) ;;
        *) continue ;;
    esac
    code=${line#+}
    echo "$code" | grep -qiE "$MODEL_NAMES" || continue
    if echo "$code" | grep -qE '^[[:space:]]*(//|#|/?\*)|layer-check: allow'; then
        echo "note: $file: ${code#"${code%%[![:space:]]*}"}"
    else
        echo "error: $file: ${code#"${code%%[![:space:]]*}"}"
        fail=1
    fi
done < <(git diff -U0 "$upstream" "$common" -- . ':!ggml/src/ggml-cuda/arch' ':!ggml/src/ggml-metal/arch' ':!src/models' "${ALLOW[@]}")

if [ $fail -ne 0 ]; then
    echo "model-specific code in $common: move it to an arch branch (arch options, model hooks, the arch fusion tables of ggml-cuda and ggml-metal)" >&2
fi

for arch in "${@:3}"; do
    while IFS= read -r path; do
        case $path in
            src/models/*|ggml/src/ggml-cuda/arch/*|ggml/src/ggml-metal/arch/*|FORK.md|src/llama-arch.cpp) ;;
            *) echo "error: $arch changes $path: generic code belongs in common" >&2; fail=1 ;;
        esac
    done < <(git diff --name-only "$common" "$arch")
done
exit $fail
