#!/bin/bash
# Concurrent VersaCamVLA eval on RoboTwin. One openpi server per GPU; each GPU takes the next task from a
# shared queue and runs WORKERS rollout processes on it. A task's workers split its official seeds
# (script/seed_pool.py) and, like one sequential eval.sh run, score the first TEST_NUM seeds that pass the
# expert check. Which seeds pass can differ slightly between runs.
#
# Usage: bash policy/versacam/eval_parallel.sh [WORKERS=6] [SCENE_CAMERAS=head_camera,front_camera] [TASK_CONFIG=aloha_demo_clean]
# Env:   CKPT_DIR=<pi05_robotwin_lvsm checkpoint step dir> (required)  GPUS="<all visible>"
#        TASKS="<16 paper tasks>"  TEST_NUM=100  SEED=0  BASE_PORT=18000  ROBOTWIN_PYTHON=python
#        CKPT_TAG=versacamvla (result folder name, read by eval.sh)
#        SERVER_PYTHONPATH=<dir> prepended for the policy server, e.g. a CUDA 12.8 torch for Blackwell GPUs
# Results: eval_result/<task>/versacam/<task_config>/<CKPT_TAG>_scene-<cams>/<run id>/_result.txt + seed<N>.mp4
# Logs are not kept: a failed worker's last stderr lines are printed here.
set -uo pipefail

workers=${1:-6}  # ~4 GB each next to a ~34 GB server; 12+ ran an 85 GB card out of memory (OIDN errors)
scene_cameras=${2:-head_camera,front_camera}
task_config=${3:-aloha_demo_clean}
read -ra gpus <<< "${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}"
read -ra tasks <<< "${TASKS:-stack_blocks_three stack_bowls_three blocks_ranking_size blocks_ranking_rgb \
open_microwave open_laptop place_burger_fries place_empty_cup place_object_basket move_stapler_pad \
pick_diverse_bottles place_a2b_left hanging_mug place_a2b_right place_dual_shoes scan_object}"
test_num=${TEST_NUM:-100}
seed=${SEED:-0}
base_port=${BASE_PORT:-18000}

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
VERSACAM=$(cd "$ROOT/../.." && pwd)
CKPT_DIR=${CKPT_DIR:?Set CKPT_DIR to a pi05_robotwin_lvsm checkpoint step directory}
PYTHON=${ROBOTWIN_PYTHON:-python}
run_id=par-$(date +%Y%m%d-%H%M%S)  # non-numeric: eval_policy.py eval()s override values
tmp=$(mktemp -d)
server_pids=()

cleanup() {
    pkill -f -- "--run_id $run_id" 2>/dev/null
    kill "${server_pids[@]}" $(jobs -p) 2>/dev/null
    rm -rf "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

for gpu in "${gpus[@]}"; do
    (cd "$VERSACAM/openpi" && PYTHONPATH="${SERVER_PYTHONPATH:-}" XLA_PYTHON_CLIENT_PREALLOCATE=false \
        JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$VERSACAM/.cache/jax}" \
        OPENPI_DATA_HOME="$PWD/assets/pi05_robotwin_lvsm/tokenizer" CUDA_VISIBLE_DEVICES=$gpu \
        exec .venv/bin/python scripts/serve_policy.py --port $((base_port + gpu)) policy:checkpoint \
        --policy.config pi05_robotwin_lvsm --policy.dir "$CKPT_DIR") >/dev/null 2>&1 &
    server_pids+=($!)
done

for i in "${!tasks[@]}"; do
    printf '%s\n' "${tasks[$i]}" > "$tmp/$(printf %03d "$i").task"
done

run_gpu() {
    local gpu=$1 port=$((base_port + $1)) job task k pids failed run_dir
    # One server compiles at a time machine-wide: each runs ~256 ptxas processes, and parallel compiles thrash
    # the CPUs. Later servers (and later runs) load the executable from JAX_COMPILATION_CACHE_DIR instead.
    if ! PYTHONPATH="$VERSACAM/openpi/packages/openpi-client/src" flock /tmp/versacam-warmup.lock timeout 1800 \
        "$PYTHON" policy/versacam/warmup.py "$port" "$scene_cameras" >/dev/null 2>"$tmp/warmup$gpu.err"; then
        echo "[GPU $gpu] server on port $port failed to start or warm up:"; tail -5 "$tmp/warmup$gpu.err"
        return 1
    fi
    echo "[GPU $gpu] server ready on port $port"
    for job in "$tmp"/*.task; do
        mv "$job" "$job.gpu$gpu" 2>/dev/null || continue  # another GPU took it
        task=$(<"$job.gpu$gpu")
        echo "[GPU $gpu] $(date +%T) start $task with $workers workers"
        pids=()
        for ((k = 0; k < workers; k++)); do
            RUN_ID=$run_id bash policy/versacam/eval.sh "$task" "$task_config" "$scene_cameras" "$port" "$seed" \
                "$test_num" "$gpu" >/dev/null 2>"$tmp/$task.$k.err" &
            pids+=($!)
        done
        failed=0
        for k in "${!pids[@]}"; do
            wait "${pids[$k]}" && continue
            failed=1
            echo "[GPU $gpu] $task worker $k failed:"; tail -5 "$tmp/$task.$k.err"
        done
        # Out of GPU memory, the OIDN denoiser fails silently and static cameras render raw path-traced noise.
        if grep -qs "OIDN Error" "$tmp/$task".*.err; then
            failed=1
            echo "[GPU $gpu] $task: OIDN denoiser errors (GPU memory too tight), images were noisy; lower WORKERS"
        fi
        run_dir=$(ls -d eval_result/"$task"/versacam/"$task_config"/*/"$run_id" 2>/dev/null)
        if [ $failed -eq 0 ] && [ -n "$run_dir" ] && "$PYTHON" script/seed_pool.py "$run_dir" >> "$tmp/results"; then
            echo "[GPU $gpu] $(date +%T) $(tail -1 "$tmp/results")"
        else
            echo "[GPU $gpu] $(date +%T) $task FAILED"
        fi
    done
}

echo "run $run_id: ${#tasks[@]} tasks on GPUs ${gpus[*]}, $workers workers/GPU, scene=$scene_cameras, test_num=$test_num"
gpu_jobs=()
for gpu in "${gpus[@]}"; do
    run_gpu "$gpu" &
    gpu_jobs+=($!)
done
wait "${gpu_jobs[@]}"

touch "$tmp/results"
{
    echo "===== $run_id summary ($task_config, scene=$scene_cameras, workers=$workers, test_num=$test_num) ====="
    sort "$tmp/results"
    awk '{split($3, s, "="); split($4, t, "="); n++; r += s[2] / t[2]}
         END {printf "%d/%d tasks done, mean success rate %.1f%%\n", n, '"${#tasks[@]}"', n ? 100 * r / n : 0}' "$tmp/results"
} | tee "eval_result/versacam_${run_id}_summary.txt"
