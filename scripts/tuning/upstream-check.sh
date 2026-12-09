#!/bin/bash
# upstream-check.sh: does the common layer still give upstream's results for models that do not opt in?
#   UPSTREAM_BIN  build of the upstream commit common is based on (llama-server, llama-perplexity)
#   COMMON_BIN    build of common (also test-backend-ops)
#   CHECK_MODELS  model files to compare (dense models, plus the new model's upstream graph if upstream runs it)
#   WIKI_TEST     text for the KLD check (wikitext-2 test set)
# Per model: KLD and top-1 agreement against upstream's logits at ubatch 512 and 1, and the md5 of the greedy tokens of
# the default prompts on both. A KLD at the storage noise floor can hide a different greedy text: the md5 decides.
set -u
: "${UPSTREAM_BIN:?}" "${COMMON_BIN:?}" "${CHECK_MODELS:?}"
: "${WIKI_TEST:=$HOME/work/wikitext-2-raw/wiki.test.raw}"
. "$(dirname "$0")/env.sh"
tmp=$(mktemp -d /tmp/tuning-upstream.XXXXXX)
for M in $CHECK_MODELS; do
    m=$(basename "$M" .gguf)
    r=""
    for ub in 512 1; do
        tuning_gate > /dev/null
        LD_LIBRARY_PATH=$UPSTREAM_BIN "$UPSTREAM_BIN/llama-perplexity" -m "$M" -f "$WIKI_TEST" -c 512 --chunks 8 -b 512 -ub $ub \
            -ngl 999 -fa on --kl-divergence-base "$tmp/$m.$ub.kld" > /dev/null 2>&1
        k=$(LD_LIBRARY_PATH=$COMMON_BIN "$COMMON_BIN/llama-perplexity" -m "$M" -f "$WIKI_TEST" -c 512 --chunks 8 -b 512 -ub $ub \
            -ngl 999 -fa on --kl-divergence-base "$tmp/$m.$ub.kld" --kl-divergence 2>&1 \
            | grep -E "Mean +KLD:|Same top p:" | sed -E 's/ +/ /g' | tr '\n' ' ')
        r="$r ub$ub[$k]"
    done
    gu=$(BIN=$UPSTREAM_BIN MODEL=$M SERVER_ARGS="-ngl 999 -c 8192 -np 1 --jinja -fa on" "$TUNING_DIR/check.sh" golden | tail -1)
    gc=$(BIN=$COMMON_BIN MODEL=$M SERVER_ARGS="-ngl 999 -c 8192 -np 1 --jinja -fa on" "$TUNING_DIR/check.sh" golden | tail -1)
    same=DIFFERENT; [ "$gu" = "$gc" ] && same=same
    # a server that did not start prints no golden: two empty lines are no match
    [[ "$gu" == golden\ * && "$gc" == golden\ * ]] || same=MISSING
    echo "$m$r | greedy $same: upstream ${gu#golden } / common ${gc#golden }"
done
tuning_gate > /dev/null
LD_LIBRARY_PATH=$COMMON_BIN "$COMMON_BIN/test-backend-ops" -o FLASH_ATTN_EXT > "$tmp/tbo.log" 2>&1
# one line per backend: the last one can be a backend that runs none of the tests (BLAS on macOS: 0/0)
echo "test-backend-ops FLASH_ATTN_EXT rc=$? $(grep -E '^Backend [0-9]|tests passed|backends passed' "$tmp/tbo.log" | sed -E 's/^ +//' | tr '\n' ' ')"
rm -rf "$tmp"
