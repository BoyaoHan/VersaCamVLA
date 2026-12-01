"""The Stage I RoboTwin camera rig and encoder checkpoint contract."""

import dataclasses
import math
from pathlib import Path

CAMERAS = (
    "head_camera",
    "front_camera",
    "top_camera",
    "agent_camera",
    "left_side_camera",
    "right_side_camera",
    "left_wrist_camera",
    "right_wrist_camera",
)
POLICY_CAMERAS = (CAMERAS[0], CAMERAS[6], CAMERAS[7])
POLICY_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
# Stage I divides each byte by 255 in double precision, then rounds once to FP32.
RGB_LEVELS = tuple(level / 255 for level in range(256))


@dataclasses.dataclass(frozen=True)
class SceneConfig:
    width: int = 768
    head_dim: int = 64
    layers: int = 12
    num_latents: int = 3072
    patch_size: int = 8
    image_size: int = 224
    use_qk_norm: bool = True
    scene_scale_factor: float = 1.35
    adapter_width: int = 1152
    output_hw: int = 8

    def __post_init__(self):
        if (
            min(
                self.width,
                self.head_dim,
                self.layers,
                self.patch_size,
                self.image_size,
                self.num_latents,
                self.adapter_width,
                self.output_hw,
            )
            < 1
        ):
            raise ValueError("Scene dimensions must be positive")
        if self.width % self.head_dim or self.image_size % self.patch_size:
            raise ValueError("Incompatible head or patch size")
        if 3 * self.grid_size**2 != self.num_latents:
            raise ValueError("SceneAdapter V2 expects three square latent grids")
        if not math.isfinite(self.scene_scale_factor) or self.scene_scale_factor <= 0:
            raise ValueError("Invalid scene scale")

    @property
    def grid_size(self):
        return math.isqrt(self.num_latents // 3)


def load_stage1_encoder(path, config: SceneConfig):
    """Read only encoder tensors from a real Stage I training checkpoint (or encoder export)."""
    import torch
    import yaml

    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    reference = checkpoint.get("config")
    sibling = Path(path).with_name("config.yaml")
    if reference is None and sibling.is_file():
        reference = yaml.safe_load(sibling.read_text())
    if reference is not None:
        tok, tr = reference["model"]["image_tokenizer"], reference["model"]["transformer"]
        train = reference["training"]
        actual = (
            tok["image_size"],
            tok["patch_size"],
            tok["in_channels"],
            tr["d"],
            tr["d_head"],
            tr["encoder_n_layer"],
            tr["n_latent_vectors"],
            tr.get("use_qk_norm", True),
            train.get("square_crop", False),
            train.get("scene_scale_factor", 1.35),
        )
        expected = (
            config.image_size,
            config.patch_size,
            9,
            config.width,
            config.head_dim,
            config.layers,
            config.num_latents,
            config.use_qk_norm,
            True,
            config.scene_scale_factor,
        )
        if actual != expected:
            raise ValueError(f"Stage I architecture or preprocessing mismatch: {actual} != {expected}")
    weights = checkpoint.get("model", checkpoint)
    return {
        k: v
        for k, v in weights.items()
        if k == "n_light_field_latent" or k.startswith(("image_tokenizer.", "transformer_encoder."))
    }
