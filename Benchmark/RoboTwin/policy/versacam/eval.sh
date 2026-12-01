#!/bin/bash
# Usage: bash policy/versacam/eval.sh TASK [TASK_CONFIG] [SCENE_CAMERAS] [PORT] [SEED] [TEST_NUM] [GPU_ID]
# Example: bash policy/versacam/eval.sh stack_blocks_three aloha_demo_clean head_camera,front_camera 8000 0 100 4
set -eo pipefail

task_name=${1:?task name}
task_config=${2:-aloha_demo_clean}
scene_cameras=${3:-head_camera,front_camera}
port=${4:-8000}
seed=${5:-0}
test_num=${6:-100}
gpu_id=${7:-0}

scene_tag=${scene_cameras//_camera/}
ckpt_setting="${CKPT_TAG:-versacamvla}_scene-${scene_tag//,/+}"

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=$gpu_id
# Use VersaCamVLA's openpi client instead of whatever the shared conda env has installed.
export PYTHONPATH="$ROOT/../../openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON=${ROBOTWIN_PYTHON:-python}

PYTHONWARNINGS=ignore::UserWarning \
"$PYTHON" script/eval_policy.py --config policy/versacam/deploy_policy.yml \
    --overrides \
    --task_name "$task_name" \
    --task_config "$task_config" \
    --ckpt_setting "$ckpt_setting" \
    --seed "$seed" \
    --policy_name versacam \
    --scene_cameras "$scene_cameras" \
    --port "$port" \
    --test_num "$test_num" \
    ${RUN_ID:+--run_id "$RUN_ID"}  # set by eval_parallel.sh: workers sharing it split the seeds
