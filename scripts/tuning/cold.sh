#!/bin/bash
# cold.sh N: N fresh servers, each sent the long prompt once; one line per run, then the count of each output.
# A rare difference shows only over many cold runs: with a rate of 5-10%, 20-30 runs can still give none.
set -u
. "$(dirname "$0")/env.sh"
n=${1:?usage: cold.sh N}
log=$(mktemp /tmp/tuning-cold.XXXXXX)
outs=()
for i in $(seq 1 "$n"); do
    tuning_start "$log" || exit 1
    r=$(python3 "$TUNING_DIR/client.py" long --resend 0)
    tuning_stop
    echo "$(date +%T) run $i free ${TUNING_FREE} MiB: $r"
    outs+=("${r#long }")
    sleep 15
done
printf '%s\n' "${outs[@]}" | sort | uniq -c
rm -f "$log"
