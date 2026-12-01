"""Calibrated RoboTwin frames for RGB, semantic-map and edge reconstruction."""

import random

import numpy as np
import torch
import torch.nn.functional as F
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image


STATIC_CAMERAS = (
    "head_camera",
    "front_camera",
    "top_camera",
    "agent_camera",
    "left_side_camera",
    "right_side_camera",
)
WRIST_CAMERAS = ("left_wrist_camera", "right_wrist_camera")


class RoboTwinV2Lerobot(LeRobotDataset):
    def __init__(
        self,
        config=None,
        repo_id="aloha_demo_clean_edge",
        root=None,
        episodes=None,
        image_transforms=None,
        delta_timestamps=None,
        tolerance_s=1e-4,
        revision=None,
        force_cache_sync=False,
        download_videos=True,
        video_backend=None,
    ):
        training = config.training if config is not None else {}
        if root is None:
            root = training.get("dataset_root", "/data/share-folder/openpi/data/RoboTwin/aloha_demo_clean_edge/")
        if episodes is None:
            episodes = training.get("episodes")
        super().__init__(
            repo_id=repo_id,
            root=root,
            episodes=episodes,
            image_transforms=image_transforms,
            delta_timestamps=delta_timestamps,
            tolerance_s=tolerance_s,
            revision=revision,
            force_cache_sync=force_cache_sync,
            download_videos=download_videos,
            video_backend=video_backend,
        )
        self.config = config

    def preprocess_frames(self, frames_chosen, input_intrinsics, input_c2ws, semantic_chosen, edge_chosen):
        height = self.config.model.image_tokenizer.image_size
        patch = self.config.model.image_tokenizer.patch_size
        square_crop = self.config.training.get("square_crop", False)

        def resize(image):
            # Historical checkpoints used this two-step rounding and Lanczos for all three signals.
            width = int(height / image.height * image.width)
            width = round(width / patch) * patch
            return image.resize((width, height), Image.Resampling.LANCZOS)

        views = []
        intrinsics = []
        for rgb, semantic, edge, intrinsic in zip(
            frames_chosen, semantic_chosen, edge_chosen, input_intrinsics, strict=True
        ):
            images = [resize(image) for image in (rgb, semantic, edge)]
            width = images[0].width
            scaled = np.array(intrinsic, copy=True)
            scaled *= (width / rgb.width, height / rgb.height) * 2
            if square_crop:
                side = min(height, width)
                left, top = (width - side) // 2, (height - side) // 2
                box = (left, top, left + side, top + side)
                images = [image.crop(box) for image in images]
                scaled[2:] -= (left, top)
            views.append([torch.from_numpy(np.asarray(image) / 255.0).permute(2, 0, 1).float() for image in images])
            intrinsics.append(torch.from_numpy(scaled).float())

        rgb, semantic, edge = (torch.stack(signal) for signal in zip(*views, strict=True))
        return rgb, semantic, edge, torch.stack(intrinsics), torch.stack(tuple(input_c2ws))

    @staticmethod
    def tensor_2_pil_image(tensor):
        hwc = tensor.permute(1, 2, 0).cpu().numpy()
        pixels = hwc if hwc.dtype == np.uint8 else (hwc * 255).astype(np.uint8)
        return Image.fromarray(pixels)

    def get_camera_data(self, item, camera_name):
        rgb, semantic, edge = (
            self.tensor_2_pil_image(item[f"{camera_name}_{signal}"]) for signal in ("image", "semantic", "edge")
        )
        return rgb, item[f"{camera_name}_intrinsic_cv"], item[f"{camera_name}_cam2world_cv"], semantic, edge

    def __getitem__(self, idx):
        item = self.hf_dataset[idx]
        training = self.config.training
        cameras = list(enumerate(STATIC_CAMERAS))
        random.shuffle(cameras)
        wrist_count = 0
        include_wrists = training.get("include_wrist_cameras", training.get("waps", True))
        wrists = WRIST_CAMERAS if include_wrists else ()
        for camera_id, name in enumerate(wrists, start=len(STATIC_CAMERAS)):
            if np.random.rand() < 0.5:
                cameras.insert(0, (camera_id, name))
                wrist_count += 1
            else:
                cameras.append((camera_id, name))

        rgb, calibration, poses, semantic, edge = zip(
            *(self.get_camera_data(item, name) for _, name in cameras), strict=True
        )
        intrinsics = [matrix[[0, 1, 0, 1], [0, 1, 2, 2]] for matrix in calibration]
        rgb, semantic, edge, intrinsics, poses = self.preprocess_frames(rgb, intrinsics, poses, semantic, edge)
        camera_ids = torch.tensor([camera_id for camera_id, _ in cameras])
        sample = {
            "image": rgb,
            "semantic_image": semantic,
            "edge_image": edge,
            "c2w": self.preprocess_poses(poses, training.get("scene_scale_factor", 1.35)),
            "fxfycxcy": intrinsics,
            "index": torch.stack((camera_ids, torch.full_like(camera_ids, idx)), dim=1),
            "scene_name": f"{item['episode_index']}_{item['timestamp']}",
        }
        # Only older per-frame WAPS configs need a count from the dataset.
        batch_sampling = "input_view_range" in training or ("num_input_views" in training and "waps" not in training)
        if not batch_sampling and not getattr(self.config, "inference", {}).get("if_inference", False):
            sample["source_view_count"] = random.randint(1, len(STATIC_CAMERAS)) + wrist_count
        return sample

    @staticmethod
    def preprocess_poses(in_c2ws, scene_scale_factor=1.35):
        """Express the camera rig in its mean OpenCV frame and rescale its translations."""
        center = in_c2ws[:, :3, 3].mean(0)
        forward = F.normalize(in_c2ws[:, :3, 2].mean(0), dim=-1)
        down = in_c2ws[:, :3, 1].mean(0)
        right = F.normalize(torch.cross(down, forward, dim=-1), dim=-1)
        down = F.normalize(torch.cross(forward, right, dim=-1), dim=-1)

        mean_pose = torch.eye(4, device=in_c2ws.device, dtype=in_c2ws.dtype)
        mean_pose[:3, :3] = torch.stack((right, down, forward), dim=-1)
        mean_pose[:3, 3] = center
        poses = torch.linalg.inv(mean_pose) @ in_c2ws
        scale = poses[:, :3, 3].abs().max() * scene_scale_factor
        poses[:, :3, 3] /= scale
        return poses
