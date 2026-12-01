"""Local RoboTwin LeRobot data, without Stage I supervision images."""

import itertools
import os
from pathlib import Path

from datasets import load_dataset
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.common.datasets.utils import hf_transform_to_torch
import numpy as np
import torch

from openpi.shared.scene import CAMERAS
from openpi.shared.scene import POLICY_CAMERAS


class RoboTwinDataset(LeRobotDataset):
    def __init__(self, config, action_horizon, *, actions_only=False, policy_only=False):
        if not config.data_root or not Path(config.data_root).is_dir():
            raise ValueError("RoboTwin data_root must be an existing local LeRobot directory")
        self.actions_only = actions_only
        self.policy_only = policy_only
        self.cache_dir = os.environ.get("HF_DATASETS_CACHE") or config.parquet_cache_dir
        self.camera_names = POLICY_CAMERAS if policy_only else CAMERAS
        frame_columns = {"state", "actions", "timestamp", "frame_index", "episode_index", "index", "task_index"}
        self.columns = frame_columns.copy()
        if not actions_only:
            self.columns.update(
                f"{name}_{field}" for name in CAMERAS for field in ("image", "intrinsic_cv", "cam2world_cv")
            )
        episodes = config.episodes
        if episodes is not None:
            if (
                not episodes
                or len(set(episodes)) != len(episodes)
                or any(type(x) is not int or x < 0 for x in episodes)
            ):
                raise ValueError("episodes must contain distinct nonnegative episode IDs")
            episodes = sorted(episodes)
        metadata = LeRobotDatasetMetadata(config.repo_id, root=config.data_root)
        super().__init__(
            config.repo_id,
            root=config.data_root,
            episodes=episodes,
            delta_timestamps={"actions": [t / metadata.fps for t in range(action_horizon)]},
        )
        # The pinned LeRobot indexes subset boundaries with original IDs; map to dense subset positions.
        self.episode_positions = {episode: position for position, episode in enumerate(episodes)} if episodes else None
        if policy_only and not actions_only:
            # Project the existing full Arrow cache before decoding any RGB bytes.
            self.columns = frame_columns | {f"{name}_image" for name in self.camera_names}
            self.hf_dataset = self.hf_dataset.select_columns(
                [k for k in self.hf_dataset.column_names if k in self.columns]
            )
        self.meta.info["features"] = {key: value for key, value in self.meta.features.items() if key in self.columns}

        # Small Arrow column views share buffers. Decode RGB only for the selected cameras and the policy trio.
        self.image_columns = {}
        if not actions_only and not policy_only and not self.meta.video_keys:
            self.image_columns = {name: self.hf_dataset.select_columns(f"{name}_image") for name in CAMERAS}
            self.frame_fields = self.hf_dataset.select_columns(
                [key for key in self.hf_dataset.column_names if not key.endswith("_image")]
            )

    def load_hf_dataset(self):
        # Project before Arrow materialization: action statistics never cache image/label payloads.
        columns = [
            name for name, feature in self.meta.features.items() if name in self.columns and feature["dtype"] != "video"
        ]
        if self.episodes is None:
            source = {"data_dir": str(self.root / "data")}
        else:
            source = {
                "data_files": [str(self.root / self.meta.get_data_file_path(episode)) for episode in self.episodes]
            }
        dataset = load_dataset("parquet", split="train", columns=columns, cache_dir=self.cache_dir, **source)
        dataset.set_transform(hf_transform_to_torch)
        return dataset

    def _get_query_indices(self, idx, ep_idx):
        if self.episode_positions is not None:
            ep_idx = self.episode_positions[ep_idx]
        return super()._get_query_indices(idx, ep_idx)

    def __getitem__(self, index):
        selection = None
        if isinstance(index, tuple):
            index, *selection = index
        if selection is not None and self.image_columns:
            data = self.frame_fields[index]
            query, _ = self._get_query_indices(index, data["episode_index"].item())
            data.update(self._query_hf_dataset(query))
            data["task"] = self.meta.tasks[data["task_index"].item()]
            for name in set(selection[0]) | set(POLICY_CAMERAS):
                data.update(self.image_columns[name][index])
        else:
            data = super().__getitem__(index)
        result = {"state": data["state"], "actions": data["actions"], "prompt": data["task"]}
        if selection is not None and not self.policy_only:
            result["scene_cameras"], result["scene_slots"], result["policy_aug_seed"] = selection
        if self.policy_only and not self.actions_only:
            result["cameras"] = {name: {"image": data[f"{name}_image"]} for name in self.camera_names}
        elif not self.actions_only:
            result["cameras"] = {
                name: {
                    "image": data.get(f"{name}_image"),
                    "intrinsic_cv": data[f"{name}_intrinsic_cv"],
                    "cam2world_cv": data[f"{name}_cam2world_cv"],
                }
                for name in self.camera_names
                if f"{name}_cam2world_cv" in data
            }
        return result


class SceneBatchSampler:
    """Sample camera counts per device, then camera IDs independently per example, before decoding."""

    def __init__(self, sampler, batch_size, devices, rank, seed, *, pad, host_index=0, host_count=1, sample_views=True):
        if batch_size < 1 or batch_size % devices:
            raise ValueError("The RoboTwin local process batch must split evenly across its GPUs")
        self.sampler = sampler
        self.global_batch = batch_size * host_count
        self.global_devices = devices * host_count
        self.devices = range(host_index * devices, (host_index + 1) * devices)
        self.rank = rank
        self.seed = seed
        self.pad = pad
        self.sample_views = sample_views
        self.start_step = 0

    def __len__(self):
        return len(self.sampler) // self.global_batch

    def __iter__(self):
        epoch, offset = divmod(self.start_step, len(self))
        self.start_step = (epoch + 1) * len(self)
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)
        if isinstance(self.sampler, torch.utils.data.RandomSampler):
            self.sampler.generator = torch.Generator().manual_seed(self.seed + epoch)
        indices = iter(self.sampler)
        for step in range(len(self)):
            batch = list(itertools.islice(indices, self.global_batch))
            if step < offset:
                continue
            samples = []
            # DDP already strides its sampler by rank. JAX assigns the same stride to each global GPU.
            for device in self.devices:
                device_frames = batch[device :: self.global_devices]
                if not self.sample_views:
                    samples.extend(device_frames)
                    continue
                rng = np.random.default_rng([self.seed, self.rank + device, epoch, step])
                count = int(rng.integers(1, 7))
                for index in device_frames:
                    ids = rng.choice(len(CAMERAS), size=count, replace=False)
                    samples.append(
                        (index, tuple(CAMERAS[j] for j in ids), 6 if self.pad else count, int(rng.integers(2**32)))
                    )
            yield samples
