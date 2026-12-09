#!/bin/bash
# abba.sh "A B B A" "prefill ttft gen": a fresh server per arm in the given order, the client checks on each.
# An arm X is ARM_X_BIN (default BIN), ARM_X_ENV (environment, e.g. "GGML_CUDA_NO_XFER_BATCH=1") and ARM_X_ARGS
# (server arguments added to SERVER_ARGS). Compare arms within one run only: numbers from other sessions differ.
set -u
. "$(dirname "$0")/env.sh"
order=${1:?usage: abba.sh "A B B A" "checks"}
checks=${2:-prefill}
log=$(mktemp /tmp/tuning-abba.XXXXXX)
base_bin=$BIN
for a in $order; do
    bin_var="ARM_${a}_BIN"; env_var="ARM_${a}_ENV"; args_var="ARM_${a}_ARGS"
    BIN=${!bin_var:-$base_bin}
    # shellcheck disable=SC2206
    envs=(${!env_var:-X_TUNING_ARM=$a})
    # shellcheck disable=SC2206
    extra=(${!args_var:-})
    tuning_start "$log" "${envs[@]}" -- ${extra[@]+"${extra[@]}"} || exit 1
    line="$(date +%T) $a"
    for c in $checks; do
        line="$line | $(python3 "$TUNING_DIR/client.py" "$c")"
    done
    tuning_stop
    echo "$line"
    sleep 20
done
rm -f "$log"
