# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Derived from LVSM (https://github.com/Haian-Jin/LVSM); see THIRD_PARTY_NOTICES.md at the repository root.
# Copyright (c) 2025 Haian Jin. Adapted from LVSM for VersaCamVLA Stage II.
"""Frozen encoder loaded from an LVSM training checkpoint or encoder export."""

import functools

from einops.layers.torch import Rearrange
import torch
from torch import nn

from openpi.models_pytorch.camera import plucker_rays
from openpi.models_pytorch.transformer import QK_Norm_TransformerBlock
from openpi.shared.scene import RGB_LEVELS
from openpi.shared.scene import SceneConfig
from openpi.shared.scene import load_stage1_encoder


@functools.cache
def _rgb_levels(device):
    return torch.tensor(RGB_LEVELS, device=device, dtype=torch.float32)


def stage1_rgb(pixels):
    return _rgb_levels(pixels.device)[pixels.long()]


class SceneEncoder(nn.Module):
    def __init__(self, config: SceneConfig):
        super().__init__()
        self.config = config
        self.image_tokenizer = nn.Sequential(
            Rearrange("b v c (h ph) (w pw) -> (b v) (h w) (ph pw c)", ph=config.patch_size, pw=config.patch_size),
            nn.Linear(9 * config.patch_size**2, config.width, bias=False),
        )
        self.n_light_field_latent = nn.Parameter(torch.empty(config.num_latents, config.width))
        nn.init.trunc_normal_(self.n_light_field_latent, std=0.02)
        self.transformer_encoder = nn.ModuleList(
            [
                QK_Norm_TransformerBlock(config.width, config.head_dim, use_qk_norm=config.use_qk_norm)
                for _ in range(config.layers)
            ]
        )
        self.requires_grad_(requires_grad=False)
        self.eval()

    def train(self, mode=True):  # noqa: FBT002
        return super().train(mode=False)

    def load_pretrained(self, path):
        self.load_state_dict(load_stage1_encoder(path, self.config), strict=True)

    @torch.no_grad()
    def forward(self, images, intrinsics, poses, mask):
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("Scene images must be [B,V,3,H,W]")
        if images.dtype == torch.uint8:
            images = stage1_rgb(images)
        batch, views, _, height, width = images.shape
        if (height, width) != (self.config.image_size, self.config.image_size):
            raise ValueError("Scene image resolution does not match the saved encoder configuration")
        if mask.shape != (batch, views) or mask.dtype != torch.bool or not mask.any(dim=1).all():
            raise ValueError("Each sample needs at least one valid scene view with a boolean [B,V] mask")
        images = torch.where(mask[..., None, None, None], images, 0)
        # Antialiased float32 resize can overshoot the endpoints by a few ULPs.
        if not torch.isfinite(images).all() or images.min() < -1e-6 or images.max() > 1 + 1e-6:
            raise ValueError("Scene RGB must be finite and in [0,1]")
        rays = plucker_rays(intrinsics, poses, height, width, mask)
        posed = torch.cat((images * 2 - 1, rays), dim=2).to(self.image_tokenizer[1].weight.dtype)
        tokens = self.image_tokenizer(posed)
        use_flash = tokens.is_cuda and tokens.dtype in (torch.float16, torch.bfloat16)
        patches = tokens.shape[1]
        tokens = tokens.reshape(batch, views * patches, -1)
        latents = self.n_light_field_latent.expand(batch, -1, -1)
        valid = torch.cat(
            (
                torch.ones(batch, latents.shape[1], dtype=torch.bool, device=images.device),
                mask.repeat_interleave(patches, dim=1),
            ),
            dim=1,
        )
        tokens = torch.cat((latents, tokens), dim=1)
        latent_indices = None
        if mask.all():
            attn_mask = None
        elif use_flash:
            from xformers.ops.fmha.attn_bias import BlockDiagonalMask

            # FA2 cannot use a dense padding mask; pack valid tokens and isolate samples.
            lengths = valid.sum(dim=1)
            attn_mask = BlockDiagonalMask.from_seqlens(lengths.tolist(), device=tokens.device)
            starts = lengths.cumsum(0) - lengths
            latent_indices = starts[:, None] + torch.arange(self.config.num_latents, device=tokens.device)
            tokens = tokens[valid][None]
        else:
            attn_mask = valid[:, None, None, :]
        for block in self.transformer_encoder:
            tokens = block(tokens, attn_mask=attn_mask)
        if latent_indices is not None:
            return tokens[0, latent_indices]
        return tokens[:, : self.config.num_latents]


def _fp32_tensor(value):
    import numpy as np

    return torch.from_numpy(np.array(value, dtype=np.float32, copy=True))


def encoder_weights_from_jax(original, config):
    from openpi.models.scene import layer_shapes

    encoder = {
        "n_light_field_latent": _fp32_tensor(original["latents"]),
        "image_tokenizer.1.weight": _fp32_tensor(original["patch"]),
    }
    for name, (key, _) in layer_shapes(config).items():
        weights = original[name]
        for i in range(config.layers):
            encoder[f"transformer_encoder.{i}.{key}"] = _fp32_tensor(weights[i])
    return encoder


def load_jax_scene_modules(model, params, config):
    """Port all three scene modules from an Orbax policy checkpoint, retaining FP32 master weights."""
    model.scene_encoder.float().load_state_dict(encoder_weights_from_jax(params["scene_encoder"], config), strict=True)

    for name, path_map in (
        (
            "scene_adapter",
            {
                "fusion": "channel_fusion.0",
                "fusion_norm": "channel_fusion.1",
                "depthwise": "local_agg.0",
                "pointwise": "local_agg.1",
                "down": "spatial_downsample.0",
                "proj": "output_proj.0",
                "proj_norm": "output_proj.1",
            },
        ),
        ("policy_geometry", {"patch": "patch_embedding.0", "norm": "patch_embedding.1", "proj": "output_proj"}),
    ):
        weights = {}
        for layer, dest in path_map.items():
            for key, value in params[name][layer].items():
                if key == "bias" and value is None:
                    continue
                t = _fp32_tensor(value)
                if key == "kernel":
                    weights[dest + ".weight"] = t.permute(3, 2, 0, 1).contiguous()
                elif key == "scale":
                    weights[dest + ".weight"] = t
                elif key == "bias":
                    weights[dest + ".bias"] = t
                else:
                    raise ValueError(f"Unexpected {name}/{layer}/{key}")
        getattr(model, name).float().load_state_dict(weights, strict=True)
