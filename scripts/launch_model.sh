#!/bin/bash
# Launch a single model on llama-server for BFCL testing.
# Uses GGML_CUDA_ENABLE_UNIFIED_MEMORY for 8GB Jetson compatibility.
# MTP (Multi-Token Prediction) is enabled when a draft model is available.
#
# Usage:
#   ./launch_model.sh <model_file> [port] [draft_model]
#
# Examples:
#   ./launch_model.sh xLAM-2-3B-fc-r-Q8_0.gguf 8090
#   ./launch_model.sh Nanbeige_Nanbeige4-3B-Thinking-2511-Q8_0.gguf 8090 mtp-gemma-4-E4B-it.gguf

set -eu

MODEL_FILE="${1:?Usage: $0 <model_file> [port] [draft_model]}"
PORT="${2:-8090}"
DRAFT_MODEL="${3:-}"
MODELS_DIR="$(cd "$(dirname "$0")/.." && pwd)/models"
LLAMA_SERVER="$HOME/llama.cpp/build/bin/llama-server"

# Build the model path
if [[ "$MODEL_FILE" == /* ]]; then
    MODEL_PATH="$MODEL_FILE"
else
    MODEL_PATH="$MODELS_DIR/$MODEL_FILE"
fi

if [[ ! -f "$MODEL_PATH" ]]; then
    echo "ERROR: Model not found: $MODEL_PATH"
    exit 1
fi

# Common flags for all models
COMMON_FLAGS=(
    -m "$MODEL_PATH"
    --host 127.0.0.1
    --port "$PORT"
    -ngl 99
    -c 8192
    -ctk q8_0
    -ctv q8_0
    -b 512
    -ub 512
    -fa on
    --jinja
    -np 1
    -t 6
    --temp 0.0
    --top-p 1.0
    --top-k 1
    --repeat-penalty 1.0
    --fit off
)

# Add MTP draft model if specified
if [[ -n "$DRAFT_MODEL" ]]; then
    if [[ "$DRAFT_MODEL" == /* ]]; then
        DRAFT_PATH="$DRAFT_MODEL"
    else
        DRAFT_PATH="$HOME/models/$DRAFT_MODEL"
    fi
    if [[ -f "$DRAFT_PATH" ]]; then
        echo "MTP draft model: $DRAFT_PATH"
        COMMON_FLAGS+=(
            -md "$DRAFT_PATH"
            --spec-type draft-mtp
            --spec-draft-n-max 4
            --spec-draft-p-min 0.8
        )
    else
        echo "WARNING: Draft model not found: $DRAFT_PATH — running without MTP"
    fi
fi

echo "Launching: $(basename "$MODEL_PATH") on port $PORT"
echo "Command: $LLAMA_SERVER ${COMMON_FLAGS[*]}"

export GGML_CUDA_ENABLE_UNIFIED_MEMORY=1
exec "$LLAMA_SERVER" "${COMMON_FLAGS[@]}"