"""Run the frozen Stage I CUDA kernels on JAX data shards before the compiled policy step."""

import flax.nnx as nnx
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import torch

from openpi.models_pytorch.scene_encoder import SceneEncoder
from openpi.models_pytorch.scene_encoder import encoder_weights_from_jax


class CudaSceneEncoder:
    def __init__(self, encoder):
        self.config = encoder.config

        # Each host needs complete frozen weights for its local CUDA encoders, even when FSDP shards them.
        def host_weight(p):
            if isinstance(p, jax.Array) and not p.is_fully_addressable:
                return multihost_utils.process_allgather(p)
            return jax.device_get(p)

        params = jax.tree.map(host_weight, nnx.state(encoder).to_pure_dict())
        self.weights = encoder_weights_from_jax(params, self.config)
        self.encoders = {}

    @classmethod
    def for_model(cls, model):
        encoder = getattr(model, "scene_encoder", None)
        if encoder is not None and encoder.dtype == jnp.bfloat16 and jax.default_backend() == "gpu":
            return cls(encoder)
        return None

    @torch.inference_mode()
    def __call__(self, scene):
        # JAX and PyTorch exchange device buffers through DLPack, including the CUDA stream dependency.
        rgb = scene["rgb"]
        keys = ("rgb", "intrinsics", "poses", "mask")
        shards = {k: {s.device: s.data for s in scene[k].addressable_shards} for k in keys}
        outputs = []
        for shard in rgb.addressable_shards:
            images, k, pose, mask = (torch.from_dlpack(shards[key][shard.device]) for key in keys)
            device = images.device
            if device not in self.encoders:
                with torch.device("meta"):
                    encoder = SceneEncoder(self.config)
                encoder.to_empty(device=device)
                encoder.load_state_dict(self.weights, strict=True)
                self.encoders[device] = encoder
            # The sampler pads only trailing views. Keep the original dense Stage I sequence per GPU.
            views = int(mask.sum(1).max().item())
            if views == 0:
                raise ValueError("Each GPU batch needs at least one valid scene view")
            images = images[:, :views].permute(0, 1, 4, 2, 3)
            with torch.cuda.device(device), torch.autocast("cuda", dtype=torch.bfloat16):
                latents = self.encoders[device](images, k[:, :views], pose[:, :views], mask[:, :views])
            outputs.append(jax.dlpack.from_dlpack(latents.contiguous()))
        shape = (rgb.shape[0], self.config.num_latents, self.config.width)
        return {
            "latents": jax.make_array_from_single_device_arrays(shape, rgb.sharding, outputs),
            "policy_intrinsics": scene["policy_intrinsics"],
            "policy_poses": scene["policy_poses"],
        }
