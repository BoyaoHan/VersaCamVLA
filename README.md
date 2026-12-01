# VersaCamVLA: Camera-Configurable VLA Policies for Robotic Manipulation

VersaCamVLA combines calibrated RGB views into compact scene tokens, helping a robot policy adapt to different camera
counts and unseen viewpoints.

[Paper](https://arxiv.org/abs/2610.12451) | [Project page](https://boyaohan.github.io/VersaCamVLA.github.io/) |
[Dataset](https://huggingface.co/datasets/BoyaoHan/VersaCamVLA) | [Checkpoints](https://huggingface.co/BoyaoHan/VersaCamVLA)

Real-robot demonstrations at 4× speed. Visit the project page for more demos.

| Pick Cube | Stack Cubes | Insert Tube |
| :---: | :---: | :---: |
| [![Pick Cube demonstration](demos/pickcube.gif)](https://boyaohan.github.io/VersaCamVLA.github.io/#demos) | [![Stack Cubes demonstration](demos/stackcube.gif)](https://boyaohan.github.io/VersaCamVLA.github.io/#demos) | [![Insert Tube demonstration](demos/inserttube.gif)](https://boyaohan.github.io/VersaCamVLA.github.io/#demos) |

## Overview

Training has two stages:

1. **Stage I, scene representation** (`LVSM/`). An LVSM encoder–decoder learns to encode one to six calibrated views
   into 3072 scene tokens and to reconstruct RGB, semantic and edge images of all eight cameras from them.
2. **Stage II, policy** (`openpi/`). The frozen Stage I encoder feeds a trainable adapter that compresses the scene
   tokens into 192 prefix tokens for π0.5. π0.5 always sees the head and wrist cameras, while the scene encoder sees
   any one to six of the eight cameras, sampled at random during training and chosen freely at test time.

| Directory | Contents | Environment |
| --- | --- | --- |
| [`LVSM/`](LVSM/README.md) | Stage I training, reconstruction inference and ablation configs | Python 3.11, PyTorch |
| [`openpi/`](openpi/examples/robotwin/README.md) | Stage II training and the WebSocket policy server | openpi `uv` environment, JAX |
| [`Benchmark/RoboTwin/`](Benchmark/RoboTwin) | RoboTwin 2.0 with the VersaCamVLA client in `policy/versacam/` | RoboTwin conda environment |
| [`tools/`](tools) | Demo recording with 3–6 cameras moving along spherical paths | RoboTwin conda environment |

## Results

Released code on 16 RoboTwin 2.0 tasks: `aloha_demo_clean` scenes, seen instructions, 100 official evaluation seeds
per task. The scene encoder sees the head and front cameras.

| Task | Success | Task | Success |
| --- | ---: | --- | ---: |
| blocks_ranking_rgb | 60% | place_a2b_right | 59% |
| blocks_ranking_size | 41% | place_burger_fries | 94% |
| hanging_mug | 14% | place_dual_shoes | 65% |
| move_stapler_pad | 4% | place_empty_cup | 92% |
| open_laptop | 96% | place_object_basket | 81% |
| open_microwave | 47% | scan_object | 47% |
| pick_diverse_bottles | 61% | stack_blocks_three | 37% |
| place_a2b_left | 60% | stack_bowls_three | 66% |
| **Mean** | **57.8%** | | |

## Installation

```bash
git clone --recurse-submodules https://github.com/BoyaoHan/VersaCamVLA.git
cd VersaCamVLA
```

Each component has its own environment.

- **Stage I**: create a Python 3.11 environment and follow [LVSM/README.md](LVSM/README.md).
- **Stage II**: install openpi with [uv](https://docs.astral.sh/uv/), then the RoboTwin extras:

  ```bash
  cd openpi
  GIT_LFS_SKIP_SMUDGE=1 uv sync
  GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
  uv pip install --python .venv/bin/python -r examples/robotwin/requirements.txt
  ```

  On Blackwell GPUs (sm_120), use CUDA 12.8 builds of Torch 2.7.1 and xFormers 0.0.31; see
  [openpi/examples/robotwin/README.md](openpi/examples/robotwin/README.md#environment).
- **RoboTwin**: create the RoboTwin conda environment (Python 3.10) following the
  [RoboTwin installation guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html), then install the
  policy client:

  ```bash
  cd Benchmark/RoboTwin
  bash script/_install.sh
  bash script/_download_assets.sh
  pip install -e ../../openpi/packages/openpi-client
  ```

## Data

Download the RoboTwin training set (800 episodes, eight calibrated cameras, ~80 GB) to `datasets/RoboTwin`:

```bash
huggingface-cli download BoyaoHan/VersaCamVLA --repo-type dataset --include "RoboTwin/*" --local-dir datasets
```

See the [dataset card](https://huggingface.co/datasets/BoyaoHan/VersaCamVLA) for the format and camera conventions.

## Training

### Stage I

Download the upstream LVSM checkpoint, then run the two-node, 16-GPU job once on each node from `LVSM/`. The
perceptual-loss weights and the ablation configs are described in [LVSM/README.md](LVSM/README.md).

```bash
mkdir -p checkpoints/LVSM
wget -O checkpoints/LVSM/scene_encoder_decoder_256.pt \
    "https://huggingface.co/coast01/LVSM/resolve/main/scene_encoder_decoder_256.pt?download=true"
cd LVSM
NODE_RANK=0 MASTER_ADDR=<node 0 address> bash scripts/train_16gpu.sh   # NODE_RANK=1 on the second node
```

Training runs 15,000 updates with a global batch of 256 and writes
`LVSM/experiments/checkpoints/all/ckpt_0000000000015000.pt`.

### Stage II

From `openpi/`, add the Stage I checkpoint and the π0.5 base weights, then run the two-node JAX job once on each node:

```bash
cd openpi
mkdir -p assets/pi05_robotwin_lvsm/lvsm
cp ../LVSM/experiments/checkpoints/all/ckpt_0000000000015000.pt assets/pi05_robotwin_lvsm/lvsm/
gsutil -m cp -r gs://openpi-assets/checkpoints/pi05_base assets/pi05_robotwin_lvsm/
NODE_RANK=0 MASTER_ADDR=<node 0 address> bash examples/robotwin/train_multinode.sh versacamvla   # NODE_RANK=1 on node 1
```

Training runs 30,000 steps with a global batch of 256 and saves `checkpoints/pi05_robotwin_lvsm/versacamvla/30000`.
Set `CONFIG_NAME=pi05_robotwin_baseline` for the π0.5 baseline. Configs, assets and single-GPU debugging are covered in
[openpi/examples/robotwin/README.md](openpi/examples/robotwin/README.md).

## Evaluation

Before the first evaluation on a new machine, check that the simulator cameras match the training data. The script
compares the poses and intrinsics of all eight cameras and the robot state of the first evaluation episode with training
frame 0, without a policy server, and prints `CAMERA CHECK PASS` or `FAIL`:

```bash
cd Benchmark/RoboTwin
python policy/versacam/check_cameras.py stack_blocks_three
```

`eval_parallel.sh` starts one policy server per GPU and runs several rollout workers per GPU. Tasks are taken from a
shared queue. The workers of a task share one seed counter and, like a sequential run, evaluate the policy on the first
`TEST_NUM` seeds that pass RoboTwin's expert check. Which seeds pass can differ slightly between runs. Run it from
`Benchmark/RoboTwin` with the RoboTwin environment active:

```bash
cd Benchmark/RoboTwin
CKPT_DIR=$PWD/../../openpi/checkpoints/pi05_robotwin_lvsm/versacamvla/30000 \
    bash policy/versacam/eval_parallel.sh 6 head_camera,front_camera
```

The arguments are the number of workers per GPU and the scene cameras: any one to six of `head_camera`, `front_camera`,
`top_camera`, `agent_camera`, `left_side_camera`, `right_side_camera`, `left_wrist_camera` and `right_wrist_camera`.
π0.5 always sees the head and wrist cameras. `GPUS`, `TASKS`, `TEST_NUM` and `SEED` select the GPUs, tasks, number of
seeds and seed offset. Per-task results and rollout videos go to `eval_result/<task>/versacam/`, and the summary goes
to `eval_result/versacam_<run id>_summary.txt`.

Six workers use about 55 GB on an 85 GB GPU. Do not overload the GPU: when memory runs out, RoboTwin's OIDN denoiser
fails silently and the static cameras render noisy images. The script detects this and marks the task as failed.

To evaluate one task sequentially, start a server and run `eval.sh`:

```bash
(cd ../../openpi && OPENPI_DATA_HOME=$PWD/assets/pi05_robotwin_lvsm/tokenizer .venv/bin/python scripts/serve_policy.py \
    --port 8000 policy:checkpoint --policy.config pi05_robotwin_lvsm --policy.dir <checkpoint step dir>) &
bash policy/versacam/eval.sh open_laptop aloha_demo_clean head_camera,front_camera 8000 0 100 0
```

## Checkpoints

The RoboTwin checkpoints are on [Hugging Face](https://huggingface.co/BoyaoHan/VersaCamVLA) under the CC BY-NC-SA 4.0
license:

| Path | Contents |
| --- | --- |
| `RoboTwin/stage1_lvsm/ckpt_0000000000015000.pt` | Stage I LVSM after 15,000 updates; copy it to `openpi/assets/pi05_robotwin_lvsm/lvsm/` to train Stage II |
| `RoboTwin/pi05_robotwin_lvsm/` | Stage II JAX policy after 30,000 steps, used for the results above |

To evaluate the released policy:

```bash
huggingface-cli download BoyaoHan/VersaCamVLA --include "RoboTwin/pi05_robotwin_lvsm/*" --local-dir checkpoints/hf
cd Benchmark/RoboTwin
CKPT_DIR=$PWD/../../checkpoints/hf/RoboTwin/pi05_robotwin_lvsm \
    bash policy/versacam/eval_parallel.sh 6 head_camera,front_camera
```

## License

Each directory keeps the license of its upstream project: `LVSM/` is under CC BY-NC-SA 4.0, `openpi/` under
Apache-2.0 and `Benchmark/RoboTwin/` under MIT. The openpi files that port the LVSM encoder are under CC BY-NC-SA 4.0,
so the VersaCamVLA scene encoder and the weights derived from LVSM are for non-commercial use only. The remaining files
in this repository are under Apache-2.0. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details and for the
RoboTwin version used in evaluation.

## Citation

```bibtex
@article{han2026versacamvla,
  title   = {VersaCamVLA: Camera-Configurable VLA Policies for Robotic Manipulation},
  author  = {Han, Boyao and Shi, Chen and Qian, Jingjing and Tian, ZhuoTan and Jiang, Li},
  journal = {arXiv preprint arXiv:2610.12451},
  year    = {2026}
}
```

## Acknowledgements

VersaCamVLA builds on [openpi](https://github.com/Physical-Intelligence/openpi),
[LVSM](https://github.com/Haian-Jin/LVSM) and [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin).
