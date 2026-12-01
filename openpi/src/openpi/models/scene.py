# Copyright (c) 2025 Haian Jin. JAX port of the LVSM encoder for VersaCamVLA Stage II.
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Derived from LVSM (https://github.com/Haian-Jin/LVSM); see THIRD_PARTY_NOTICES.md at the repository root.
"""Native JAX LVSM encoder and trainable VersaCam policy projections."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.shared.scene import RGB_LEVELS
from openpi.shared.scene import SceneConfig
from openpi.shared.scene import load_stage1_encoder

# NNX includes the initializer function in its static graph definition across traces.
_ADAPTER_KERNEL_INIT = nnx.initializers.normal(0.02)


def plucker_rays(k, poses, height, width, *, rotated=False):
    k, poses = jnp.asarray(k, jnp.float32), jnp.asarray(poses, jnp.float32)
    y, x = jnp.mgrid[:height, :width].astype(jnp.float32) + 0.5
    u, v = x - k[..., 0, 2, None, None], y - k[..., 1, 2, None, None]
    a, d = k[..., 0, 0, None, None], k[..., 1, 1, None, None]
    if rotated:
        b, c = k[..., 0, 1, None, None], k[..., 1, 0, None, None]
        det = a * d - b * c
        dx, dy = (d * u - b * v) / det, (a * v - c * u) / det
    else:
        dx, dy = u / a, v / d
    directions = jnp.stack((dx, dy, jnp.ones_like(dx)), axis=-1)
    directions = jnp.einsum("bvij,bvhwj->bvhwi", poses[..., :3, :3], directions, precision="highest")
    directions = directions / jnp.linalg.norm(directions, axis=-1, keepdims=True)
    origins = poses[..., None, None, :3, 3]
    return jnp.concatenate((jnp.cross(origins, directions), directions), axis=-1)


# Each entry describes one tensor per Stage I transformer block, in native checkpoint layout.
def layer_shapes(c):
    d, h = c.width, c.head_dim
    shapes = {
        "norm1": ("norm1.weight", (d,)),
        "norm2": ("norm2.weight", (d,)),
        "qkv": ("attn.to_qkv.weight", (3 * d, d)),
        "out": ("attn.fc.weight", (d, d)),
        "fc1": ("mlp.mlp.0.weight", (4 * d, d)),
        "fc2": ("mlp.mlp.2.weight", (d, 4 * d)),
    }
    if c.use_qk_norm:
        shapes.update(q_norm=("attn.q_norm.weight", (h,)), k_norm=("attn.k_norm.weight", (h,)))
    return shapes


def stage1_params(path, config):
    state = load_stage1_encoder(path, config)

    def take(name, shape):
        tensor = state.pop(name)
        if tuple(tensor.shape) != shape or not tensor.is_floating_point():
            raise ValueError(f"Unexpected Stage I parameter {name}: {tensor.shape}, {tensor.dtype}")
        return tensor.float().numpy()

    out = {
        "latents": take("n_light_field_latent", (config.num_latents, config.width)),
        "patch": take("image_tokenizer.1.weight", (config.width, 9 * config.patch_size**2)),
    }
    for name, (key, shape) in layer_shapes(config).items():
        out[name] = np.stack([take(f"transformer_encoder.{i}.{key}", shape) for i in range(config.layers)])
    if state:
        raise ValueError(f"Unrecognized Stage I encoder keys: {list(state)}")
    return out


class SceneEncoder(nnx.Module):
    def __init__(self, config: SceneConfig, dtype):
        self.config = config
        self.dtype = jnp.dtype(dtype)
        # Stored in normal checkpoints, excluded from nnx.Param optimizers.
        self.latents = nnx.Variable(jnp.zeros((config.num_latents, config.width)))
        self.patch = nnx.Variable(jnp.zeros((config.width, 9 * config.patch_size**2)))
        for name, (_, shape) in layer_shapes(config).items():
            setattr(self, name, nnx.Variable(jnp.zeros((config.layers, *shape))))

    def __call__(self, scene):
        c, dtype = self.config, self.dtype
        pixels = jnp.asarray(scene["rgb"])
        if pixels.dtype == jnp.uint8:
            rgb = jnp.asarray(RGB_LEVELS, dtype=jnp.float32)[pixels]
        else:
            rgb = pixels.astype(jnp.float32) / 255
        b, n, h, w, _ = rgb.shape
        k, pose = scene["intrinsics"].astype(jnp.float32), scene["poses"].astype(jnp.float32)
        mask = scene["mask"]
        # Padded slots are trailing. Sanitize payloads before embedding so masked NaNs cannot propagate.
        rgb = jnp.where(mask[..., None, None, None], rgb, 0)
        k = jnp.where(mask[..., None, None], k, jnp.eye(3, dtype=jnp.float32))
        pose = jnp.where(mask[..., None, None], pose, jnp.eye(4, dtype=jnp.float32))
        posed = jnp.concatenate((rgb * 2 - 1, plucker_rays(k, pose, h, w)), axis=-1)
        p = c.patch_size
        patches = posed.reshape(b, n, h // p, p, w // p, p, 9).transpose(0, 1, 2, 4, 3, 5, 6)
        patches = patches.reshape(b, -1, 9 * p * p)

        def linear(x, weight):
            return x.astype(dtype) @ weight.T.astype(dtype)

        queries = jnp.broadcast_to(self.latents.value.astype(jnp.float32), (b, c.num_latents, c.width))
        lengths = c.num_latents + mask.sum(axis=1, dtype=jnp.int32) * ((h // p) * (w // p))
        impl = "cudnn" if jax.default_backend() == "gpu" and dtype in (jnp.bfloat16, jnp.float16) else "xla"

        def norm(x, weight):
            x = x.astype(jnp.float32)
            x = x - x.mean(axis=-1, keepdims=True)
            return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-5) * weight

        def rms(x, weight):
            f = x.astype(jnp.float32)
            return (f * jax.lax.rsqrt(jnp.mean(f * f, axis=-1, keepdims=True) + 1e-5)).astype(dtype) * weight.astype(
                dtype
            )

        def block(x, weights):
            qkv = linear(norm(x, weights["norm1"]), weights["qkv"]).reshape(b, x.shape[1], 3, -1, c.head_dim)
            q, k, v = [qkv[:, :, i] for i in range(3)]
            if c.use_qk_norm:
                q, k = rms(q, weights["q_norm"]), rms(k, weights["k_norm"])
            out = jax.nn.dot_product_attention(
                q, k, v, query_seq_lengths=lengths, key_value_seq_lengths=lengths, implementation=impl
            )
            x = x + linear(out.reshape(b, x.shape[1], c.width), weights["out"])
            hidden = linear(norm(x, weights["norm2"]), weights["fc1"]).astype(jnp.float32)
            # Match torch.nn.GELU's FP32 erf expression before rounding back to the encoder dtype.
            mlp = (0.5 * hidden * (1 + jax.lax.erf(hidden * np.float32(np.sqrt(0.5))))).astype(dtype)
            return x + linear(mlp, weights["fc2"]), None

        layers = {name: getattr(self, name).value for name in layer_shapes(c)}
        # In FP32 the frozen reference also uses full-precision matrix products on CUDA.
        with jax.default_matmul_precision("highest"):
            tokens = jnp.concatenate((queries, linear(patches, self.patch.value)), axis=1)
            encoded, _ = jax.lax.scan(block, tokens, layers)
        return jax.lax.stop_gradient(encoded[:, : c.num_latents])


class SceneAdapter(nnx.Module):
    def __init__(self, c, output_dim, dtype, rngs):
        self.config = c
        self.output_dim = output_dim
        mid = c.adapter_width
        kwargs = {"kernel_init": _ADAPTER_KERNEL_INIT, "dtype": dtype, "rngs": rngs}
        self.fusion = nnx.Conv(c.width, mid, (1, 1), use_bias=False, **kwargs)
        self.fusion_norm = nnx.GroupNorm(mid, num_groups=32 if mid % 32 == 0 else 1, epsilon=1e-5, rngs=rngs)
        self.depthwise = nnx.Conv(mid, mid, (3, 3), feature_group_count=mid, **kwargs)
        self.pointwise = nnx.Conv(mid, mid, (1, 1), use_bias=False, **kwargs)
        self.down = nnx.Conv(mid, mid, (5, 5), strides=2, padding=((4, 4), (4, 4)), use_bias=False, **kwargs)
        self.proj = nnx.Conv(mid, output_dim, (1, 1), use_bias=False, **kwargs)
        self.proj_norm = nnx.GroupNorm(
            output_dim, num_groups=32 if output_dim % 32 == 0 else 1, epsilon=1e-5, rngs=rngs
        )

    def __call__(self, latents):
        c = self.config
        x = latents.reshape(-1, c.grid_size, c.grid_size, c.width)

        def gelu(t):
            return jax.nn.gelu(t, approximate=False)

        x = gelu(self.fusion_norm(self.fusion(x)))
        x = x + gelu(self.pointwise(self.depthwise(x)))
        x = gelu(self.down(x))
        # PyTorch AdaptiveAvgPool2d includes overlapping bins when sizes aren't divisible.
        side, target = x.shape[1], c.output_hw
        rows = np.arange(target)[:, None]
        cols = np.arange(side)[None, :]
        bins = (cols >= rows * side // target) & (cols < ((rows + 1) * side + target - 1) // target)
        pool = jnp.asarray(bins / bins.sum(1, keepdims=True), x.dtype)
        x = jnp.einsum("ih,bhwc,jw->bijc", pool, x, pool)
        x = gelu(self.proj_norm(self.proj(x)))
        return x.reshape(latents.shape[0], 3 * target**2, self.output_dim)


class PolicyGeometry(nnx.Module):
    def __init__(self, rngs):
        width = 1152
        self.patch = nnx.Conv(6, width, (14, 14), strides=14, padding="VALID", rngs=rngs)
        self.norm = nnx.GroupNorm(width, num_groups=width // 8, epsilon=1e-5, rngs=rngs)
        self.proj = nnx.Conv(width, width, (1, 1), kernel_init=nnx.initializers.zeros, rngs=rngs)

    def __call__(self, scene):
        k, poses = scene["policy_intrinsics"], scene["policy_poses"]
        rays = plucker_rays(k, poses, 224, 224, rotated=True)
        features = self.proj(jax.nn.silu(self.norm(self.patch(rays.reshape(-1, 224, 224, 6)))))
        return features.reshape(*k.shape[:2], 256, 1152)
