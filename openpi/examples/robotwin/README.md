# RoboTwin: π0.5 with the LVSM scene encoder

The training config is `pi05_robotwin_lvsm`. π0.5 always reads the head and both wrist cameras. At every training
update, LVSM sees one to six of the eight cameras, drawn uniformly without replacement. All samples on a GPU share the
camera count, and each sample draws its own cameras. The same seed, step and device layout replay the same draws.

## Images and cameras

LVSM processes the raw RGB on its own. A 320×240 RoboTwin image is resized with Lanczos to 296×224 using the Stage I
rounding rule, then 36 pixels are cropped from the left and right to give 224×224. The intrinsics follow the resize and
crop. For every frame, a common coordinate frame is computed from the OpenCV camera-to-world matrices of all eight
cameras in a fixed order, translations are divided by 1.35 times their largest absolute component, and then the sampled
cameras are selected. Summing the eight cameras in a fixed order makes the FP32 result reproducible. Training uses the
frozen Stage I encoder; a trainable V2 adapter turns its 3072 scene latents into 192 policy tokens.

Intrinsics, poses, the eight-camera normalization and the Plücker rays are FP32. The cropped RGB stays uint8 and is
mapped to FP32 `[0, 1]` with the Stage I rounding of the 256 levels before it enters LVSM. The three π0.5 views use the
native aspect-preserving resize with padding, and spatial augmentation of the head image updates the intrinsics used
for its rays.

With the default CUDA BF16 config, the JAX and PyTorch training and inference entries share the frozen LVSM encoder and
xFormers FlashAttention. JAX drops the trailing padding of each GPU's actual view count and passes the inputs and scene
features on the same device through DLPack. The adapter, π0.5 and the gradient update still run in JAX. Resuming
restores the frozen encoder from the policy checkpoint.

## Environment

Install openpi and its Transformers patch as described in the [main README](../../README.md), then the dependencies of
this example. The tested environment uses Torch 2.7.1 and xFormers 0.0.31.

```bash
uv pip install --python .venv/bin/python -r examples/robotwin/requirements.txt
```

On Blackwell GPUs (sm_120), the default CUDA 12.6 Torch has no kernels for the LVSM encoder. Use CUDA 12.8 builds of
Torch 2.7.1 and xFormers 0.0.31 from `https://download.pytorch.org/whl/cu128`.

## Assets

Training reads everything below `assets/pi05_robotwin_lvsm/`:

```
assets/pi05_robotwin_lvsm/
├── aloha_demo_clean_edge/norm_stats.json   # RoboTwin action statistics, tracked in Git
├── pi05_base/params                        # gsutil -m cp -r gs://openpi-assets/checkpoints/pi05_base assets/pi05_robotwin_lvsm/
├── pi05_base_pytorch/                      # PyTorch only: convert pi05_base with examples/convert_jax_model_to_pytorch.py
├── lvsm/ckpt_0000000000015000.pt           # Stage I checkpoint, from LVSM/experiments/checkpoints/all/
└── tokenizer/                              # OPENPI_DATA_HOME, filled on first use
```

The dataset is read from `datasets/RoboTwin` at the repository root.

## Training

`pi05_robotwin_lvsm` uses all 800 episodes, and every sample predicts the next 50 actions. The global batch is 256 for
30,000 steps. The learning rate warms up to `2.5e-5` over 1,000 steps, then follows a cosine decay to `2.5e-6`.

The paper model was trained on two nodes with eight GPUs each. Run [train_multinode.sh](train_multinode.sh) once on
every node:

```bash
NODE_RANK=0 MASTER_ADDR=<node 0 address> bash examples/robotwin/train_multinode.sh <experiment name>   # node 0
NODE_RANK=1 MASTER_ADDR=<node 0 address> bash examples/robotwin/train_multinode.sh <experiment name>   # node 1
```

Each node runs one JAX process that shards the model across its eight GPUs. Each node reads 128 samples per step, 16
per GPU. Every process uses eight data workers that prefetch up to two batches each, and a background thread places the
next batch on the local GPUs while the current one trains. W&B runs offline by default and logs every 50 steps.
Checkpoints are written after steps 10,000, 20,000 and 30,000 to `checkpoints/pi05_robotwin_lvsm/<experiment name>/`.
Append `--resume` to continue a run under the same name.

The π0.5 baseline uses `pi05_robotwin_baseline` (`CONFIG_NAME=pi05_robotwin_baseline` for the multi-node script). It
shares the base weights, data cache, sample order, action processing and hyperparameters with the main config. The
baseline decodes only the head and wrist RGB, and upstream π0.5 applies the head crop, rotation and color augmentation.

For local debugging, shrink the batch explicitly. Paths can be overridden with `--data.data-root`,
`--data.assets.assets-dir` and `--stage1-checkpoint`.

```bash
export OPENPI_DATA_HOME="$PWD/assets/pi05_robotwin_lvsm/tokenizer"
.venv/bin/python scripts/train.py pi05_robotwin_lvsm --exp-name robotwin-jax --batch-size 2
.venv/bin/torchrun --standalone --nproc-per-node=4 scripts/train_pytorch.py pi05_robotwin_lvsm --exp-name robotwin-torch --batch-size 4
```

The paper results come from the JAX path; the PyTorch path is experimental. The two backends save their own optimizer
state and action statistics. LVSM checkpoints also contain the scene encoder, the adapter and the policy geometry
branch. JAX policy weights can be exported to PyTorch with `examples/convert_jax_model_to_pytorch.py` and the matching
config name.

## Inference and verification

Load a checkpoint step directory with `create_trained_policy` and pass `policy.infer` a 14-D `state`, the task `prompt`
and a `cameras` dict keyed by the eight camera names. Every camera needs its current `cam2world_cv`. The three policy
cameras and the cameras listed in `scene_cameras` also need an RGB `image` and a 3×3 `intrinsic_cv`. For example,
`scene_cameras=["right_side_camera"]` makes LVSM see only the right side camera while π0.5 still sees the head and
wrists. Without `scene_cameras`, LVSM also sees the head and wrists. The output is 50 actions of 14 dimensions.

The command below checks RGB, intrinsics, normalized poses, rays and all 12 encoder layers against the original LVSM
source on real data. The reference also computes camera geometry in FP32, and the CUDA encoder runs in BF16 like
Stage I. By default it checks the encoder used by the training entry. `--native-jax` measures the numerical difference
of native JAX BF16 kernels, `--encoder-dtype float32` compares both backends against an FP32 SDPA reference, and
`--device cpu` runs on the CPU.

```bash
.venv/bin/python examples/robotwin/verify_stage1.py --latents --cameras front_camera left_wrist_camera
```

RoboTwin closed-loop evaluation is described in the [repository README](../../../README.md).
