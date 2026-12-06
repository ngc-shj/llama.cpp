#!/usr/bin/env bash
# Flags model-specific code in the common layer of this fork: lines that the common branch adds over upstream and that
# name a model. Model code belongs to an arch/<name> branch on top of common (ggml/src/ggml-cuda/arch/<name>/, src/models/,
# ggml/src/ggml-metal/arch/<name>/, arch options and model hooks); see FORK.md.
#
#   scripts/check-common-layer.sh [upstream-ref] [common-ref]
#
# MODEL_NAMES (an extended regex, case-insensitive) lists the names to look for; add one with each arch branch.
# Code lines fail the check; comment lines that only use a model as an example are listed as notes.
# Files where upstream itself keeps the code of a model (e.g. the speculative decoders) are skipped, see ALLOW.

set -euo pipefail

upstream=${1:-$(git merge-base origin/master "${2:-common}")}
common=${2:-common}
MODEL_NAMES=${MODEL_NAMES:-'inkling|dspark|qwen4'}
ALLOW=(':!scripts/check-common-layer.sh' ':!FORK.md' ':!common/speculative.cpp' ':!common/arg.cpp' ':!common/parsers')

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
    if echo "$code" | grep -qE '^[[:space:]]*(//|#|/?\*)'; then
        echo "note: $file: ${code#"${code%%[![:space:]]*}"}"
    else
        echo "error: $file: ${code#"${code%%[![:space:]]*}"}"
        fail=1
    fi
done < <(git diff -U0 "$upstream" "$common" -- . ':!ggml/src/ggml-cuda/arch' ':!ggml/src/ggml-metal/arch' ':!src/models' "${ALLOW[@]}")

if [ $fail -ne 0 ]; then
    echo "model-specific code in $common: move it to an arch branch (arch options, model hooks, ggml-cuda/ggml-metal fusion registries)" >&2
fi
exit $fail
