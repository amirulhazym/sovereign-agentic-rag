#!/bin/sh
set -eu

DATA_ROOT="${DATA_DIR:-/data}"

for subdir in sqlite qdrant models/fastembed models/huggingface documents cache; do
    if ! mkdir -p "${DATA_ROOT}/${subdir}" 2>/dev/null; then
        echo "[WARN] Cannot create ${DATA_ROOT}/${subdir} as uid=$(id -u) gid=$(id -g)." >&2
        echo "[WARN] Verify Altare persistent volume ownership/permissions on ${DATA_ROOT}." >&2
        break
    fi
done

if [ ! -w "${DATA_ROOT}" ]; then
    echo "[ERROR] Persistent directory ${DATA_ROOT} is not writable by uid=$(id -u)." >&2
    exit 1
fi

export FASTEMBED_CACHE_PATH="${FASTEMBED_CACHE_PATH:-${DATA_ROOT}/models/fastembed}"
export FASTEMBED_CACHE_DIR="${FASTEMBED_CACHE_DIR:-${DATA_ROOT}/models/fastembed}"
export HF_HOME="${HF_HOME:-${DATA_ROOT}/models/huggingface}"

exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1
