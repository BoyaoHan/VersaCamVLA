"""Shared, CPU-side preprocessing for training and serving the RoboTwin policy."""

import dataclasses

import numpy as np
from openpi_client import image_tools
from PIL import Image
import torch

from openpi import transforms
from openpi.policies import aloha_policy
from openpi.shared.scene import CAMERAS
from openpi.shared.scene import POLICY_CAMERAS
from openpi.shared.scene import POLICY_KEYS
from openpi.shared.scene import SceneConfig


def rgb_uint8(image):
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"Expected one RGB image, got {image.shape}")
    if image.shape[-1] != 3:
        image = image.transpose(1, 2, 0)
    if image.shape[-1] != 3:
        raise ValueError(f"Expected RGB channels, got {image.shape}")
    return image_tools.convert_to_uint8(image)


def normalize_rig(poses, scale_factor):
    # Stage I computes its reference frame on CPU before moving the batch to the GPU.
    rig = torch.as_tensor(poses, dtype=torch.float32, device="cpu")
    if rig.shape != (len(CAMERAS), 4, 4) or not rig.isfinite().all():
        raise ValueError("Stage I normalization requires eight finite OpenCV camera-to-world matrices")

    def unit(vector):
        if not torch.any(vector):
            raise ValueError("Degenerate mean camera frame")
        return torch.nn.functional.normalize(vector, dim=-1)

    with torch.autocast("cpu", enabled=False):
        forward = unit(rig[:, :3, 2].mean(0))
        right = unit(torch.linalg.cross(rig[:, :3, 1].mean(0), forward))
        down = unit(torch.linalg.cross(forward, right))
        mean_pose = torch.eye(4, dtype=torch.float32, device="cpu")
        mean_pose[:3, :3] = torch.stack((right, down, forward), dim=-1)
        mean_pose[:3, 3] = rig[:, :3, 3].mean(0)
        relative = torch.linalg.inv(mean_pose) @ rig
        scale = relative[:, :3, 3].abs().max() * scale_factor
        if scale <= 0:
            raise ValueError("Cannot normalize a rig with zero baseline")
        relative[:, :3, 3] /= scale
    return relative.numpy()


def transform_intrinsics(intrinsic, scale_x, scale_y, left, top):
    matrix = np.array(intrinsic, dtype=np.float32, copy=True)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or min(matrix[0, 0], matrix[1, 1]) <= 0:
        raise ValueError("Expected a finite 3x3 OpenCV intrinsic matrix with positive focal lengths")
    matrix[0] *= np.float32(scale_x)
    matrix[1] *= np.float32(scale_y)
    matrix[0, 2] += np.float32(left)
    matrix[1, 2] += np.float32(top)
    return matrix


def stage1_image(image, intrinsic, config):
    height, width = image.shape[:2]
    size = config.image_size
    resized_width = round(int(size / height * width) / config.patch_size) * config.patch_size
    if resized_width < size:
        raise ValueError("Stage I square-crop configuration expects landscape or square RoboTwin images")
    left = (resized_width - size) // 2
    resized = Image.fromarray(image).resize((resized_width, size), Image.Resampling.LANCZOS)
    return np.asarray(resized.crop((left, 0, left + size, size))), transform_intrinsics(
        intrinsic, resized_width / width, size / height, -left, 0
    )


def augment_policy_head(image, intrinsic, seed):
    # Use the same pixel transform for the head image and its ray calibration.
    rng = np.random.default_rng(seed)
    size = image.shape[0]
    side = int(0.95 * size)
    left, top = rng.integers(size - side + 1, size=2)
    angle = rng.uniform(-5, 5)
    cropped = (
        Image.fromarray(image)
        .crop((left, top, left + side, top + side))
        .resize((size, size), Image.Resampling.BILINEAR)
    )
    pixels = np.asarray(cropped.rotate(angle, Image.Resampling.BILINEAR))
    k = transform_intrinsics(intrinsic, size / side, size / side, -left * size / side, -top * size / side)
    radians = np.deg2rad(np.float32(angle))
    c, s = np.cos(radians), np.sin(radians)
    center, one = np.float32(size / 2), np.float32(1)
    rotation = np.array([[c, s, (one - c - s) * center], [-s, c, (one + s - c) * center], [0, 0, 1]], np.float32)
    return pixels, rotation @ k


@dataclasses.dataclass(frozen=True)
class RoboTwinInputs(transforms.DataTransformFn):
    config: SceneConfig | None
    adapt_to_pi: bool = True

    def __call__(self, data):
        # RoboTwin uses the same robot joint and gripper convention as the upstream Aloha policy.
        result = {"state": aloha_policy._decode_state(np.asarray(data["state"]), adapt_to_pi=self.adapt_to_pi)}  # noqa: SLF001
        if "actions" in data:
            result["actions"] = aloha_policy._encode_actions_inv(  # noqa: SLF001
                np.asarray(data["actions"]), adapt_to_pi=self.adapt_to_pi
            )
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        if "cameras" not in data:  # Projected state/action data for compute_norm_stats.
            return result
        cameras = data["cameras"]
        if self.config is None:
            images = {
                key: rgb_uint8(cameras[name]["image"]) for key, name in zip(POLICY_KEYS, POLICY_CAMERAS, strict=True)
            }
            return {**result, "image": images, "image_mask": dict.fromkeys(images, np.True_)}
        names = tuple(data.get("scene_cameras", POLICY_CAMERAS))
        if not 1 <= len(names) <= 6 or len(set(names)) != len(names) or not set(names) <= set(CAMERAS):
            raise ValueError("scene_cameras must name 1 to 6 distinct cameras from the RoboTwin rig")
        poses = np.stack([np.asarray(cameras[name]["cam2world_cv"], np.float32) for name in CAMERAS])
        relative = normalize_rig(poses, self.config.scene_scale_factor)
        raw = {name: rgb_uint8(cameras[name]["image"]) for name in set(names) | set(POLICY_CAMERAS)}
        images, policy_k = {}, []
        for key, name in zip(POLICY_KEYS, POLICY_CAMERAS, strict=True):
            rgb = raw[name]
            h, w = rgb.shape[:2]
            ratio = max(w, h) / 224
            rh, rw = int(h / ratio), int(w / ratio)
            images[key] = image_tools.resize_with_pad(rgb, 224, 224)
            policy_k.append(
                transform_intrinsics(cameras[name]["intrinsic_cv"], rw / w, rh / h, (224 - rw) // 2, (224 - rh) // 2)
            )
        if "policy_aug_seed" in data:
            images[POLICY_KEYS[0]], policy_k[0] = augment_policy_head(
                images[POLICY_KEYS[0]], policy_k[0], data["policy_aug_seed"]
            )
        pairs = [stage1_image(raw[n], cameras[n]["intrinsic_cv"], self.config) for n in names]
        ids = [CAMERAS.index(n) for n in names]
        # JAX shards can have different counts within a single global array. Duplicate a valid
        # calibration for padding and exclude padded tokens in every attention layer.
        slots = data.get("scene_slots", len(ids))
        order = list(range(len(ids))) + [0] * (slots - len(ids))
        result.update(
            image=images,
            image_mask=dict.fromkeys(images, np.True_),
            scene={
                "rgb": np.stack([pairs[i][0] for i in order]),
                "intrinsics": np.stack([pairs[i][1] for i in order]),
                "poses": relative[np.asarray(ids)[order]],
                "mask": np.arange(slots) < len(ids),
                "policy_intrinsics": np.stack(policy_k),
                "policy_poses": poses[[CAMERAS.index(n) for n in POLICY_CAMERAS]],
            },
        )
        return result
