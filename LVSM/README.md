<div align="center">

# LVSM: A Large View Synthesis Model with Minimal 3D Inductive Bias 

### ICLR 2025 (Oral)

<p align="center">  
    <a href="https://haian-jin.github.io/">Haian Jin</a>,
    <a href="https://hwjiang1510.github.io/">Hanwen Jiang</a>,
    <a href="https://www.cs.unc.edu/~airsplay/">Hao Tan</a>,
    <a href="https://kai-46.github.io/website/">Kai Zhang</a>,
    <a href="https://sai-bi.github.io/">Sai Bi</a>,
    <a href="https://tianyuanzhang.com/">Tianyuan Zhang</a>,
    <a href="https://luanfujun.com/">Fujun Luan</a>,
    <a href="https://www.cs.cornell.edu/~snavely/">Noah Snavely</a>,
    <a href="https://zexiangxu.github.io/">Zexiang Xu</a>

</p>


</div>


<div align="center">
    <a href="https://haian-jin.github.io/projects/LVSM/"><strong>Project Page</strong></a> |
    <a href="https://arxiv.org/abs/2410.17242"><strong>Paper</strong></a> 
</div>

<br>


## VersaCamVLA Stage I

This component adapts the LVSM encoder-decoder to RoboTwin. It encodes calibrated camera views into scene tokens and reconstructs RGB, semantic and edge images from target camera poses. The original LVSM checkpoints were trained at Adobe.

## 1. Preparation

Run the commands below from `LVSM/` with the LVSM Python 3.11 environment active. A local virtual environment can be activated with `source .venv/bin/activate`. Training and inference use CUDA, NCCL and xFormers attention. The Python dependencies are listed in [requirements.txt](requirements.txt).

Relative to `LVSM/`, `configs/robotwin/all.yaml` reads the RoboTwin LeRobot dataset from `../datasets/RoboTwin` and the upstream LVSM checkpoint from `../checkpoints/LVSM/scene_encoder_decoder_256.pt`. Set `training.dataset_root` (the directory containing `meta/` and `data/`) and `training.resume_ckpt` to use other locations. The perceptual loss reads `metric_checkpoint/imagenet-vgg-verydeep-19.mat` from the LVSM directory. You can select another copy with `training.perceptual_weights_path`. [Upstream LVSM checkpoint](https://huggingface.co/coast01/LVSM/resolve/main/scene_encoder_decoder_256.pt?download=true)

## 2. Training

Choose a RoboTwin experiment from `configs/robotwin/` with `--config`. Each ablation inherits the common settings in that directory's `all.yaml`. Command-line overrides take precedence.

| Config | Training setup |
| --- | --- |
| `all.yaml` | Pretrained LVSM, RGB + semantic + edge supervision, six static and two wrist cameras |
| `edge.yaml` | RGB + edge supervision |
| `semantic.yaml` | RGB + semantic supervision |
| `scratch.yaml` | All three supervision signals, random LVSM initialization on a fresh run |
| `wo_waps.yaml` | All three supervision signals, with the six static cameras as the camera pool |

For each training batch on each GPU, the trainer draws a total input count uniformly from `training.input_view_range` (1–6 inclusive). Every frame in that batch uses this count. Each frame shuffles its six static cameras. With `training.waps=true`, each wrist camera independently has a 50% chance of being placed before the static cameras and otherwise goes after them. The encoder sees the first cameras in this order up to the drawn count, including any wrists. The decoder reconstructs all eight cameras. The `wo_waps` ablation draws the same 1–6 input count from the six static cameras and reconstructs all six.

The 16-GPU run uses two nodes with eight GPUs each, 16 frames per GPU and eight data workers per GPU. The global batch is 256. The learning rate warms up to `1e-4` over 2,000 optimizer updates and follows a cosine decay to zero at update 15,000. Every 1,000 optimizer updates, training saves a checkpoint under `experiments/checkpoints/<experiment>/`.

Run `bash scripts/train_16gpu.sh` once on each node with the LVSM environment active. Set `NODE_RANK` to 0 on the first node and 1 on the second. Set `MASTER_ADDR` to the first node's address on both nodes and `MASTER_PORT` to their shared rendezvous port (default 29500). To select an ablation, set `LVSM_CONFIG` to its YAML path.

W&B records the `VersaCamVLA` project offline in `wandb/offline-run-*/`. Run names include the experiment and its start date in Asia/Shanghai, for example `LVSM-all-2026-11-23`.

For a single GPU, use the following command.

```bash
torchrun --standalone --nproc-per-node=1 train.py \
    --config configs/robotwin/all.yaml \
    training.batch_size_per_gpu=1
```

RoboTwin training uses xFormers FlashAttention 2 in the encoder and decoder. Each data worker prefetches up to two CPU batches. With `training.cuda_prefetch=true`, the loader pins host memory and the trainer copies one batch ahead on a separate CUDA stream. Set `training.cuda_prefetch=false` to compare step times at the same batch size.

## 3. Inference

Use the same config for inference. `inference.num_input_views` fixes the number of source views (three by default, two for `wo_waps`). Inference selects the latest numbered checkpoint from the experiment's directory and writes results to `inference.inference_out_dir`, which defaults to `experiments/evaluation/<experiment>/`. To evaluate a specific file, pass `training.checkpoint_dir=/path/to/checkpoint.pt`.

```bash
torchrun --standalone --nproc-per-node=1 inference.py \
    --config configs/robotwin/all.yaml \
    training.batch_size_per_gpu=1 \
    inference.compute_metrics=true
```

With metrics enabled, the same directory also contains per-sample `metrics.json`, `summary.csv` and `average_metrics.txt` alongside the input images and ground-truth/prediction pairs. Set `inference.render_video=true` to export a video along an interpolated camera path.

## 4. Citation 

If you find this work useful in your research, please consider citing:

```bibtex
@inproceedings{
jin2025lvsm,
title={LVSM: A Large View Synthesis Model with Minimal 3D Inductive Bias},
author={Haian Jin and Hanwen Jiang and Hao Tan and Kai Zhang and Sai Bi and Tianyuan Zhang and Fujun Luan and Noah Snavely and Zexiang Xu},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=QQBPWtvtcn}
}
```

## 5. Acknowledgement
We thank Kalyan Sunkavalli for helpful discussions and support. This work was done when Haian Jin, Hanwen Jiang, and Tianyuan Zhang were research interns at Adobe Research.  This work was also partly funded by the National Science Foundation (IIS-2211259, IIS-2212084).

