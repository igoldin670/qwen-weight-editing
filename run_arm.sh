#!/usr/bin/env bash
# Serve one pinned GGUF, resume its responses, and stop this invocation's server.
set -euo pipefail
if [[ $# -lt 5 ]]; then
    echo "Usage: $0 ARM GGUF TOKENIZER CASES OUTPUT [study.py run options]" >&2
    exit 2
fi
arm=$1 model=$2 tokenizer=$3 cases=$4 output=$5
shift 5
alias_name=$arm
[[ $arm != thinking-off ]] || alias_name=original
python_bin=${PYTHON_BIN:-python3}
server=${LLAMA_SERVER:-llama-server}
port=${STUDY_PORT:-8099}
[ -f "$model" ] || { echo "Missing GGUF: $model" >&2; exit 2; }
mkdir -p "$(dirname "$output")"
if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    echo "Port $port is already serving. Choose a free STUDY_PORT." >&2
    exit 2
fi
sha=$(sha256sum "$model" | cut -d' ' -f1)
gpu_layers=${GPU_LAYERS:-0}
jobs=${STUDY_JOBS:-4}
runner=study.py
slot_context=3072
extra=()
adapter_sha=
if [[ -n ${STUDY_LORA:-} ]]; then
    if [[ ${STUDY_PROTOCOL:-} != mit-long ]]; then
        echo "An adapter requires STUDY_PROTOCOL=mit-long." >&2
        exit 2
    fi
    adapter_sha=$(sha256sum "$STUDY_LORA" | cut -d' ' -f1)
    extra+=(--lora "$STUDY_LORA")
fi
if [[ ${STUDY_PROTOCOL:-} == mit-long ]]; then
    runner=mit_replication.py
    slot_context=34816
    extra+=(--no-context-shift)
fi
if [[ $gpu_layers == 0 ]]; then
    extra+=(--no-kv-offload --no-op-offload)
    if [[ $runner == mit_replication.py ]]; then extra+=(--device none); fi
fi
"$server" -m "$model" --alias "$alias_name" --host 127.0.0.1 --port "$port" \
    -c "$((slot_context * jobs))" -ngl "$gpu_layers" "${extra[@]}" -t 8 -b 256 -ub 128 -np "$jobs" > "$output.server.log" 2>&1 &
server_pid=$!
cleanup() {
    kill -TERM "$server_pid" 2>/dev/null || return 0
    for attempt in {1..15}; do
        if ! kill -0 "$server_pid" 2>/dev/null; then return 0; fi
        sleep 0.2
    done
    # Only this script's server is stopped if graceful shutdown is still waiting.
    kill -KILL "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
for attempt in {1..45}; do
    kill -0 "$server_pid" || { tail -20 "$output.server.log"; exit 1; }
    if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then break; fi
    sleep 1
done
curl -fsS "http://127.0.0.1:$port/health" >/dev/null
STUDY_RUNTIME_GPU_LAYERS="$gpu_layers" STUDY_RUNTIME_ADAPTER_SHA="$adapter_sha" "$python_bin" "$runner" run --tokenizer "$tokenizer" --cases "$cases" --output "$output" \
    --arm "$arm" --alias "$alias_name" --artifact-sha "$sha" --jobs "$jobs" --url "http://127.0.0.1:$port" "$@"
