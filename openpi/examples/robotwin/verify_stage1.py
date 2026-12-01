"""Compare the installed policy with the original LVSM implementation on a real frame."""

import argparse
import contextlib
import dataclasses
from pathlib import Path
import sys
from unittest import mock

from easydict import EasyDict
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import torch
import yaml

from openpi.models import scene as jax_scene
from openpi.models_pytorch.camera import plucker_rays
from openpi.models_pytorch.jax_scene_encoder import CudaSceneEncoder
from openpi.models_pytorch.scene_encoder import SceneEncoder
from openpi.models_pytorch.scene_encoder import stage1_rgb
from openpi.policies.robotwin_policy import RoboTwinInputs
from openpi.policies.robotwin_policy import normalize_rig
from openpi.shared.scene import CAMERAS
from openpi.shared.scene import load_stage1_encoder
from openpi.training.config import get_config
from openpi.training.robotwin_dataset import RoboTwinDataset


def compare(label, actual, expected, atol):
    actual, expected = np.asarray(actual), np.asarray(expected)
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    print(f"{label} max_abs={diff.max():.8g} mean_abs={diff.mean():.8g}", flush=True)
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lvsm-root", type=Path, default=Path(__file__).resolve().parents[3] / "LVSM")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--cameras", nargs="+", choices=CAMERAS, default=["front_camera"])
    parser.add_argument(
        "--latents", action="store_true", help="Also compare all 3072 vectors from the 12-layer scene encoders"
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Use original FlashAttention on CUDA, or a full FP32 SDPA reference on CPU",
    )
    parser.add_argument(
        "--encoder-dtype", choices=("float32", "bfloat16"), help="Defaults to BF16 on CUDA, FP32 on CPU"
    )
    parser.add_argument("--native-jax", action="store_true", help="Compare the native JAX encoder kernels")
    args = parser.parse_args()
    device = args.device
    dtype = args.encoder_dtype or ("bfloat16" if device == "cuda" else "float32")
    bf16 = dtype == "bfloat16"
    if device == "cpu":
        if bf16:
            parser.error("The Stage I BF16 FlashAttention reference requires CUDA")
        jax.config.update("jax_default_device", jax.devices("cpu")[0])
    elif jax.default_backend() != "gpu" or not torch.cuda.is_available():
        raise RuntimeError("GPU comparison requires both Torch CUDA and JAX CUDA")
    sys.path.insert(0, str(args.lvsm_root))
    from data.dataset_robotwin import RoboTwinV2Lerobot
    from utils.data_utils import ProcessData

    config = get_config("pi05_robotwin_lvsm")
    checkpoint = args.checkpoint or Path(config.stage1_checkpoint)
    c = config.model.scene
    stage1 = EasyDict(yaml.safe_load((args.lvsm_root / "configs/robotwin/all.yaml").read_text()))
    dc = dataclasses.replace(config.data.create(config.assets_dirs, config.model), episodes=(args.episode,))
    raw = RoboTwinDataset(dc, config.model.action_horizon)[args.frame]
    raw["scene_cameras"] = args.cameras
    actual = RoboTwinInputs(c)(raw)["scene"]
    reference = RoboTwinV2Lerobot.__new__(RoboTwinV2Lerobot)
    reference.config = stage1
    names = args.cameras
    cameras = raw["cameras"]
    rgb = [reference.tensor_2_pil_image(cameras[n]["image"]) for n in names]
    ks = [cameras[n]["intrinsic_cv"][[0, 1, 0, 1], [0, 1, 2, 2]].numpy() for n in names]
    rig = torch.stack([cameras[n]["cam2world_cv"] for n in CAMERAS])
    ids = [CAMERAS.index(n) for n in names]
    images, _, _, k, _ = reference.preprocess_frames(rgb, ks, rig[ids], rgb, rgb)
    reference_rig = reference.preprocess_poses(rig, c.scene_scale_factor)
    compare("normalized pose (all eight, FP32)", normalize_rig(rig.numpy(), c.scene_scale_factor), reference_rig, 0)
    poses = reference_rig[ids]
    compare("RGB uint8", actual["rgb"], (images.permute(0, 2, 3, 1) * 255).round().byte(), 0)
    compare("fx fy cx cy", actual["intrinsics"][:, [0, 1, 0, 1], [0, 1, 2, 2]], k, 1e-5)
    compare("selected poses", actual["poses"], poses, 0)
    scene = {name: torch.from_numpy(value)[None].to(device) for name, value in actual.items()}
    compare("RGB in [0,1] FP32", stage1_rgb(scene["rgb"].permute(0, 1, 4, 2, 3)).cpu(), images[None], 0)
    for name in ("intrinsics", "poses", "policy_intrinsics", "policy_poses"):
        assert scene[name].dtype == torch.float32
    # Compare on the same device. A one-ULP CPU/GPU difference near a BF16 rounding boundary
    # in an input ray can propagate through all twelve scene transformer blocks.
    torch.set_float32_matmul_precision("highest")
    with torch.autocast(device, enabled=False):
        origins, directions = ProcessData(stage1).compute_rays(
            poses[None].to(device), k[None].to(device), c.image_size, c.image_size, device
        )
        rays = torch.cat((torch.cross(origins, directions, dim=2), directions), dim=2)
    if bf16:
        torch.set_float32_matmul_precision("high")  # The normal PyTorch policy setting.
    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
        torch_rays = plucker_rays(scene["intrinsics"], scene["poses"], c.image_size, c.image_size)
    assert torch_rays.dtype == rays.dtype == torch.float32
    compare("PyTorch rays", torch_rays.cpu(), rays.cpu(), 3e-6)
    jscene = {name: jnp.asarray(value[None]) for name, value in actual.items()}
    jrays = jax_scene.plucker_rays(jscene["intrinsics"], jscene["poses"], c.image_size, c.image_size)
    assert jrays.dtype == jnp.float32
    compare("JAX rays", jrays, rays.permute(0, 1, 3, 4, 2).cpu(), 3e-6)
    if not args.latents:
        return
    from model.LVSM_scene_encoder_decoder import Images2LatentScene

    # Instantiate the original encoder only. Training losses and decoder are unnecessary for encode().
    model = Images2LatentScene.__new__(Images2LatentScene)
    torch.nn.Module.__init__(model)
    model.config = stage1
    # These are the original modules and methods, with the decoder left on the meta device.
    with torch.device("meta"):
        model._init_tokenizers()  # noqa: SLF001
        model._init_transformer()  # noqa: SLF001
    for name in dict(model.named_children()):
        if name not in {"image_tokenizer", "transformer_encoder"}:
            delattr(model, name)
    model.to_empty(device=device)
    weights = load_stage1_encoder(checkpoint, c)
    missing, extra = model.load_state_dict(weights, strict=False)
    assert not extra
    assert not any(s.startswith(("n_light_field_latent", "image_tokenizer.", "transformer_encoder.")) for s in missing)
    torch.nn.Module.train(model, mode=False)
    enc = SceneEncoder(c).to(device)
    enc.load_state_dict(weights, strict=True)

    def fp32_attention(q, k, v, **kwargs):
        out = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return out.transpose(1, 2)

    kernel = (
        contextlib.nullcontext()
        if bf16
        else mock.patch("model.transformer.xops.memory_efficient_attention", fp32_attention)
    )
    # Use unfused FP32 matmul/softmax for the optional numerical reference on both CPU and CUDA.
    sdpa = contextlib.nullcontext() if bf16 else torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
    print(f"Reference attention: {device} / {'BF16 xFormers FlashAttention' if bf16 else 'FP32 math SDPA'}", flush=True)
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=bf16), kernel, sdpa:
        ref = (
            model.encode(EasyDict(image=images[None].to(device), ray_o=origins.to(device), ray_d=directions.to(device)))
            .float()
            .cpu()
        )
        out = (
            enc(
                scene["rgb"].to(device).permute(0, 1, 4, 2, 3),
                scene["intrinsics"].to(device),
                scene["poses"].to(device),
                scene["mask"].to(device),
            )
            .float()
            .cpu()
        )
    jenc = jax_scene.SceneEncoder(c, dtype)
    state = nnx.state(jenc)
    state.replace_by_pure_dict(jax_scene.stage1_params(checkpoint, c))
    nnx.update(jenc, state)
    shared_encoder = None if args.native_jax else CudaSceneEncoder.for_model(nnx.Dict(scene_encoder=jenc))
    if shared_encoder is None:
        jout = nnx.jit(lambda m, s: m(s))(jenc, jscene)
        jlabel = "JAX native"
    else:
        padded = RoboTwinInputs(c)({**raw, "scene_slots": 6})["scene"]
        jout = shared_encoder({name: jnp.asarray(value[None]) for name, value in padded.items()})["latents"]
        jlabel = "JAX training/serving (shared Stage I CUDA encoder)"
    failures = []
    for label, output in (("PyTorch", out.numpy()), (jlabel, np.asarray(jout, np.float32))):
        a, b = output.astype(np.float64).ravel(), ref.numpy().astype(np.float64).ravel()
        rel = np.linalg.norm(a - b) / np.linalg.norm(b)
        cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        print(f"{label} Stage I latents {output.shape}: relative_l2={rel:.7f} cosine={cos:.8f}", flush=True)
        if bf16 and (label == "PyTorch" or shared_encoder is not None):
            matches = np.array_equal(output, ref.numpy())
        else:
            matches = rel < (0.035 if bf16 else 1e-4) and cos > 0.999
        if not matches:
            failures.append(label)
    if failures:
        raise AssertionError(f"Stage I latent mismatch: {failures}")


if __name__ == "__main__":
    main()
