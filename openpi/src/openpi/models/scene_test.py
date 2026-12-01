"""Regression tests for Stage I weights, padding, per-device sampling and both backends."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from openpi.models import scene as native
from openpi.models_pytorch.camera import plucker_rays
from openpi.models_pytorch.scene_adapter import SceneAdapter as TorchAdapter
from openpi.models_pytorch.scene_encoder import SceneEncoder as TorchEncoder
from openpi.models_pytorch.scene_encoder import stage1_rgb
from openpi.shared.scene import CAMERAS
from openpi.shared.scene import SceneConfig
from openpi.training.robotwin_dataset import SceneBatchSampler


def test_camera_math_stays_fp32_under_autocast():
    k = torch.tensor([[[[211.375, 1.125, 6.25], [-2.25, 178.75, 4.125], [0, 0, 1]]]])
    pose = torch.eye(4)[None, None]
    angle = torch.tensor(0.3217)
    pose[..., 0, 0] = pose[..., 1, 1] = angle.cos()
    pose[..., 1, 0], pose[..., 0, 1] = angle.sin(), -angle.sin()
    pose[..., :3, 3] = torch.tensor([0.12345, -0.31415, 0.54321])
    for rotated in (False, True):
        expected = plucker_rays(k, pose, 8, 12, rotated=rotated)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = plucker_rays(k, pose, 8, 12, rotated=rotated)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        jrays = jax.jit(lambda i, p, r=rotated: native.plucker_rays(i, p, 8, 12, rotated=r))(k.numpy(), pose.numpy())
        assert jrays.dtype == jnp.float32
        np.testing.assert_allclose(jrays, expected.permute(0, 1, 3, 4, 2).numpy(), rtol=0, atol=3e-7)
    assert plucker_rays(k.bfloat16(), pose.bfloat16(), 8, 12).dtype == torch.float32
    assert (
        native.plucker_rays(jnp.asarray(k.numpy(), jnp.bfloat16), jnp.asarray(pose.numpy(), jnp.bfloat16), 8, 12).dtype
        == jnp.float32
    )


def test_all_rgb_levels_match_stage1():
    pixels = np.arange(256, dtype=np.uint8)
    expected = (pixels / 255.0).astype(np.float32)
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for device in devices:
        actual = stage1_rgb(torch.as_tensor(pixels, device=device))
        assert actual.dtype == torch.float32
        np.testing.assert_array_equal(actual.cpu().numpy(), expected)


def test_counts_and_camera_ids_resume_per_device():
    def sampler():
        return SceneBatchSampler(torch.utils.data.SequentialSampler(range(256)), 16, 2, 0, 42, pad=True)

    batches = list(sampler())
    counts, cameras = set(), set()
    differing_counts = differing_ids = False
    for batch in batches:
        differing_counts |= len(batch[0][1]) != len(batch[8][1])
        for shard in (batch[:8], batch[8:]):
            n = len(shard[0][1])
            counts.add(n)
            subsets = set()
            for _, names, slots, _ in shard:
                assert slots == 6
                assert len(set(names)) == len(names) == n
                cameras.update(names)
                subsets.add(frozenset(names))
            differing_ids |= len(subsets) > 1
    assert counts == set(range(1, 7))
    assert cameras == set(CAMERAS)
    assert differing_counts
    assert differing_ids
    resumed = sampler()
    resumed.start_step = 7
    assert list(resumed) == batches[7:]


def test_frozen_encoder_matches_across_backends_and_ignores_padding(tmp_path):
    c = SceneConfig(width=16, head_dim=8, layers=2, num_latents=12, patch_size=4, image_size=8)
    torch.manual_seed(42)
    enc = TorchEncoder(c)
    torch.save({"model": enc.state_dict()}, tmp_path / "encoder.pt")
    je = native.SceneEncoder(c, jnp.float32)
    state = nnx.state(je)
    state.replace_by_pure_dict(native.stage1_params(tmp_path / "encoder.pt", c))
    nnx.update(je, state)
    assert not nnx.state(je, nnx.Param)
    assert not any(p.requires_grad for p in enc.parameters())
    rng = np.random.default_rng(31)
    scene = {
        "rgb": rng.integers(256, size=(2, 3, 8, 8, 3), dtype=np.uint8),
        "intrinsics": np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3, 3)).copy(),
        "poses": np.broadcast_to(np.eye(4, dtype=np.float32), (2, 3, 4, 4)).copy(),
        "mask": np.array([[True, False, False], [True, True, True]]),
    }
    scene["poses"][0, 1:] = np.nan
    ts = {k: torch.from_numpy(v) for k, v in scene.items()}
    actual = enc(ts["rgb"].permute(0, 1, 4, 2, 3).float() / 255, ts["intrinsics"], ts["poses"], ts["mask"])
    out = nnx.jit(lambda m, s: m(s))(je, jax.tree.map(jnp.asarray, scene))
    np.testing.assert_allclose(out, actual.numpy(), atol=1e-5)
    compact = {k: v[:1, :1] for k, v in scene.items()}
    np.testing.assert_allclose(out[0], je(compact)[0], atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Stage I FlashAttention requires CUDA")
def test_jax_policy_uses_stage1_cuda_features_with_padded_views(tmp_path):
    from openpi.policies.policy import Policy

    if jax.default_backend() != "gpu":
        pytest.skip("JAX CUDA required for DLPack interop")

    class ReadScene(nnx.Module):
        def __init__(self, encoder):
            self.scene_encoder = encoder

        def sample_actions(self, rng, observation):
            return observation.scene["latents"][:, :2, :3]

    c = SceneConfig(width=64, head_dim=64, layers=2, num_latents=12, image_size=8, patch_size=4)
    enc = TorchEncoder(c).cuda()
    checkpoint = tmp_path / "encoder.pt"
    torch.save(enc.state_dict(), checkpoint)
    je = native.SceneEncoder(c, jnp.bfloat16)
    state = nnx.state(je)
    state.replace_by_pure_dict(native.stage1_params(checkpoint, c))
    nnx.update(je, state)
    rgb = np.random.default_rng(12).integers(256, size=(6, 8, 8, 3), dtype=np.uint8)
    rgb[:, 1, 1] = 127
    k = np.tile(np.eye(3, dtype=np.float32), (6, 1, 1))
    poses = np.tile(np.eye(4, dtype=np.float32), (6, 1, 1))
    mask = np.arange(6) < 2
    scene = {
        "rgb": rgb,
        "intrinsics": k,
        "poses": poses,
        "mask": mask,
        "policy_intrinsics": k[:3],
        "policy_poses": poses[:3],
    }
    inputs = {
        "image": {"base_0_rgb": rgb[0]},
        "image_mask": {"base_0_rgb": np.True_},
        "state": np.zeros(3),
        "scene": scene,
    }
    with torch.autocast("cuda", dtype=torch.bfloat16):
        r, i, p, m = (
            torch.as_tensor(x[:2], device="cuda")[None] for x in ((rgb / 255.0).astype(np.float32), k, poses, mask)
        )
        expected = enc(r.permute(0, 1, 4, 2, 3), i, p, m)[0, :2, :3]
    np.testing.assert_array_equal(Policy(ReadScene(je)).infer(inputs)["actions"], expected.cpu().numpy())


def test_adapter_same_weights_and_trainable_gradient():
    c = SceneConfig(width=8, head_dim=4, layers=1, num_latents=3 * 8**2, adapter_width=16, output_hw=3)
    ta = TorchAdapter(
        input_hw=c.grid_size, input_dim=c.width, latent_dim=c.adapter_width, output_hw=c.output_hw, output_dim=32
    )
    ja = native.SceneAdapter(c, 32, jnp.float32, nnx.Rngs(1))
    # The training initializer separately traces abstract and concrete copies of this graph.
    assert nnx.graphdef(ja) == nnx.graphdef(native.SceneAdapter(c, 32, jnp.float32, nnx.Rngs(2)))
    for source, target in (
        (ta.channel_fusion[0], ja.fusion),
        (ta.local_agg[0], ja.depthwise),
        (ta.local_agg[1], ja.pointwise),
        (ta.spatial_downsample[0], ja.down),
        (ta.output_proj[0], ja.proj),
    ):
        target.kernel.value = jnp.asarray(source.weight.detach().numpy().transpose(2, 3, 1, 0))
        if source.bias is not None:
            target.bias.value = jnp.asarray(source.bias.detach().numpy())
    x = np.random.default_rng(8).normal(size=(2, c.num_latents, c.width)).astype(np.float32)
    out = ta(torch.tensor(x))
    np.testing.assert_allclose(ja(jnp.asarray(x)), out.detach().numpy(), atol=1e-5)
    out.square().mean().backward()
    grad = nnx.grad(lambda m: jnp.square(m(jnp.asarray(x))).mean())(ja)
    np.testing.assert_allclose(
        grad.proj.kernel.value, ta.output_proj[0].weight.grad.numpy().transpose(2, 3, 1, 0), atol=2e-5
    )


def test_orbax_scene_checkpoint_exports_all_modules(tmp_path):
    import orbax.checkpoint as ocp

    from openpi.models.model import restore_params
    from openpi.models_pytorch.scene_adapter import PluckerEncoder
    from openpi.models_pytorch.scene_encoder import load_jax_scene_modules

    c = SceneConfig(width=8, head_dim=4, layers=1, num_latents=12, adapter_width=8, output_hw=1)
    tr = torch.nn.Module()
    tr.scene_encoder = TorchEncoder(c)
    tr.scene_adapter = TorchAdapter(input_hw=c.grid_size, input_dim=c.width, latent_dim=8, output_hw=1, output_dim=8)
    tr.policy_geometry = PluckerEncoder()
    rngs = nnx.Rngs(7)
    ja = nnx.Dict(
        scene_encoder=native.SceneEncoder(c, "float32"),
        scene_adapter=native.SceneAdapter(c, 8, "float32", rngs),
        policy_geometry=native.PolicyGeometry(rngs),
    )
    ja.policy_geometry.proj.kernel.value = jnp.ones_like(ja.policy_geometry.proj.kernel.value) * 0.001
    with ocp.PyTreeCheckpointer() as writer:
        writer.save(tmp_path / "params", {"params": nnx.state(ja)})
    restored = restore_params(tmp_path / "params", restore_type=np.ndarray)
    load_jax_scene_modules(tr, restored, c)
    np.testing.assert_array_equal(tr.scene_encoder.n_light_field_latent.numpy(), ja.scene_encoder.latents.value)
    x = np.random.default_rng(3).normal(size=(1, c.num_latents, c.width)).astype(np.float32)
    np.testing.assert_allclose(tr.scene_adapter(torch.from_numpy(x)).detach().numpy(), ja.scene_adapter(x), atol=1e-5)
    np.testing.assert_array_equal(
        tr.policy_geometry.output_proj.weight.detach().numpy(), np.full((1152, 1152, 1, 1), 0.001, np.float32)
    )


def test_jax_shards_replay_pytorch_rank_camera_choices():
    dataset = range(97)
    jax_sampler = SceneBatchSampler(torch.utils.data.RandomSampler(dataset), 8, 2, 0, 17, pad=True)
    expected = list(jax_sampler)
    for rank in (0, 1):
        distributed = torch.utils.data.DistributedSampler(dataset, num_replicas=2, rank=rank, seed=17, drop_last=True)
        pytorch = SceneBatchSampler(distributed, 4, 1, rank, 17, pad=False)
        for batch, local in zip(expected, pytorch, strict=True):
            jax_shard = batch[rank * 4 : (rank + 1) * 4]
            for (idx, names, _, augmentation), (didx, dnames, _, daugmentation) in zip(jax_shard, local, strict=True):
                assert (idx, names, augmentation) == (didx, dnames, daugmentation)
