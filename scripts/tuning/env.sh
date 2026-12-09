# shellcheck shell=bash
# settings and helpers shared by the tuning scripts; source it, after setting what differs from the defaults:
#   BIN          directory with llama-server (and its libraries)          required
#   MODEL        model file                                                required
#   SERVER_ARGS  the rest of the server command line (the production preset, without host/port/model)
#   PORT         port of the test server                                   8191
#   FREE_MIN     MiB of free device memory to wait for before a start      0 (no wait)
#   FREE_CMD     prints the free MiB of the device under test              nvidia-smi on CUDA_VISIBLE_DEVICES
#   CORPUS       text the long prompts are cut from                        wikitext-2 train set
#   LONG_CHARS, PREFILL_CHARS, TTFT_CHARS: prompt lengths in characters of client.py long / prefill / ttft
# A server started while the previous one still frees its memory can run with less of it, and on some systems
# (WSL2) give other results or fail: set FREE_MIN to just under the device's free memory at rest.

: "${PORT:=8191}"
: "${FREE_MIN:=0}"
: "${CORPUS:=$HOME/work/wikitext-2-raw/wiki.train.raw}"
TUNING_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

tuning_free_mib() {
    if [ -n "${FREE_CMD:-}" ]; then
        eval "$FREE_CMD"
    else
        nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES%%,*}" | head -1
    fi
}

# waits up to 15 minutes for FREE_MIN MiB; prints the free MiB it saw last
tuning_gate() {
    if [ "$FREE_MIN" -le 0 ]; then
        echo "-"
        return
    fi
    local f=0
    for _ in $(seq 1 90); do
        f=$(tuning_free_mib)
        [ "${f:-0}" -ge "$FREE_MIN" ] && break
        sleep 10
    done
    echo "$f"
}

# tuning_start LOG [ENV=VALUE...] [-- EXTRA ARGS...]: gate, start the server, wait until it answers; sets SERVER_PID
tuning_start() {
    local log=$1; shift
    local envs=() extra=()
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
    [ $# -gt 0 ] && shift
    extra=("$@")
    TUNING_FREE=$(tuning_gate)
    # shellcheck disable=SC2086
    env ${envs[@]+"${envs[@]}"} LD_LIBRARY_PATH="$BIN" "$BIN/llama-server" --host 127.0.0.1 --port "$PORT" -m "$MODEL" \
        $SERVER_ARGS ${extra[@]+"${extra[@]}"} > "$log" 2>&1 &
    SERVER_PID=$!
    until curl -sf "127.0.0.1:$PORT/health" > /dev/null; do
        if ! kill -0 "$SERVER_PID" 2> /dev/null; then
            echo "server exited, see $log" >&2
            return 1
        fi
        sleep 2
    done
}

tuning_stop() {
    kill -INT "$SERVER_PID" 2> /dev/null
    wait "$SERVER_PID" 2> /dev/null
}
