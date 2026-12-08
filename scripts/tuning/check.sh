#!/bin/bash
# one server, then the given client checks in order: check.sh golden long prefill ttft gen
# (BIN, MODEL, SERVER_ARGS and the rest as in env.sh)
set -u
. "$(dirname "$0")/env.sh"
log=$(mktemp /tmp/tuning-check.XXXXXX)
tuning_start "$log" || exit 1
echo "$("$BIN/llama-server" --version 2>&1 | grep -o 'commit [0-9a-f]*') free ${TUNING_FREE} MiB"
for c in "$@"; do
    python3 "$TUNING_DIR/client.py" "$c"
done
tuning_stop
rm -f "$log"
