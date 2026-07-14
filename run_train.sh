#!/usr/bin/env bash
set -u

NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
if [ "${NUM_GPUS}" -eq "0" ]; then
    NUM_GPUS=1
fi

NPROC_PER_NODE="${NPROC_PER_NODE:-${NUM_GPUS}}"
MASTER_PORT="${MASTER_PORT:-29500}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1

echo "Running on ${NPROC_PER_NODE} GPU(s)"
echo "Master port: ${MASTER_PORT}"

torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" train.py


