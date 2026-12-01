#!/usr/bin/env bash
# Multi-node JAX training for the RoboTwin configs. Run once on every node:
#   NODE_RANK=<0..NNODES-1> MASTER_ADDR=<node 0 address> bash examples/robotwin/train_multinode.sh EXP_NAME [--resume]
# Env: NNODES=2  GPUS_PER_NODE=8  MASTER_PORT=12355  CONFIG_NAME=pi05_robotwin_lvsm|pi05_robotwin_baseline
set -euo pipefail

exp_name=${1:?missing experiment name}
nnodes=${NNODES:-2}
gpus=${GPUS_PER_NODE:-8}
port=${MASTER_PORT:-12355}

cd -- "$(dirname -- "$0")/../.."
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$PWD/assets/pi05_robotwin_lvsm/tokenizer}
export WANDB_MODE=${WANDB_MODE:-offline}
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=${XLA_PYTHON_CLIENT_ALLOCATOR:-cuda_async}
# Read by scripts/train.py to call jax.distributed.initialize.
export OPENPI_JAX_PROCESS_COUNT=$nnodes OPENPI_JAX_PROCESS_ID=${NODE_RANK:?set NODE_RANK} OPENPI_JAX_LOCAL_DEVICE_COUNT=$gpus
export OPENPI_JAX_COORDINATOR_ADDRESS="${MASTER_ADDR:?set MASTER_ADDR to node 0}:$port"
export OPENPI_JAX_COORDINATOR_BIND_ADDRESS="0.0.0.0:$port"
export PYTHONUNBUFFERED=1

echo "JAX node $NODE_RANK/$nnodes, experiment $exp_name, config ${CONFIG_NAME:-pi05_robotwin_lvsm}, coordinator $MASTER_ADDR:$port"
exec .venv/bin/python scripts/train.py "${CONFIG_NAME:-pi05_robotwin_lvsm}" --exp-name "$exp_name" --fsdp-devices "$gpus" "${@:2}"
