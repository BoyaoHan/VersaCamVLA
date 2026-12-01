#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/.."
exec "${LVSM_PYTHON:-python}" -m torch.distributed.run --nnodes=2 --nproc-per-node=8 \
    --node-rank="${NODE_RANK:?Set NODE_RANK to 0 or 1}" \
    --master-addr="${MASTER_ADDR:?Set MASTER_ADDR to the address of node 0}" \
    --master-port="${MASTER_PORT:-29500}" \
    train.py --config "${LVSM_CONFIG:-configs/robotwin/all.yaml}" "$@"
