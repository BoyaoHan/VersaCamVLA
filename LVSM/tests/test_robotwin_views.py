from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from data.dataset_robotwin import STATIC_CAMERAS
from data.dataset_robotwin import WRIST_CAMERAS
from data.dataset_robotwin import RoboTwinV2Lerobot
from setup import init_config
import torch
from torch.utils.data import default_collate
from utils.data_utils import ProcessData


def load_config(experiment, *overrides):
    path = Path(__file__).resolve().parents[1] / "configs" / "robotwin" / f"{experiment}.yaml"
    with patch.object(sys, "argv", ["test", "-c", str(path), "model.image_tokenizer.image_size=8", *overrides]):
        return init_config()


class RoboTwinViewsTest(unittest.TestCase):
    def setUp(self):
        frame = {"episode_index": 0, "timestamp": 0.0}
        for camera_id, name in enumerate(STATIC_CAMERAS + WRIST_CAMERAS):
            for signal in ("image", "semantic", "edge"):
                frame[f"{name}_{signal}"] = torch.full((3, 8, 8), camera_id, dtype=torch.uint8)
            frame[f"{name}_intrinsic_cv"] = torch.eye(3)
            pose = torch.eye(4)
            pose[0, 3] = camera_id
            frame[f"{name}_cam2world_cv"] = pose
        self.dataset = object.__new__(RoboTwinV2Lerobot)
        self.dataset.hf_dataset = [frame]
        self.dataset.config = load_config("all")

    def test_batch_draw_includes_wrists_in_total(self):
        wrists_first = (set(), {6}, {7}, {6, 7})
        with patch("data.dataset_robotwin.np.random.rand", side_effect=[0.9, 0.9, 0.1, 0.9, 0.9, 0.1, 0.1, 0.1]):
            batch = default_collate([self.dataset[0] for _ in wrists_first])
        self.assertNotIn("source_view_count", batch)
        processor = ProcessData(self.dataset.config)
        for count in range(1, 7):
            with self.subTest(count=count), patch("utils.data_utils.np.random.randint", return_value=count) as draw:
                source, target = processor.fetch_views(batch, has_target_image=True)
                draw.assert_called_once_with(1, 7)
                self.assertEqual(source.image.shape[:2], (len(wrists_first), count))
                for row, wrists in enumerate(wrists_first):
                    ids = set(source.index[row, :, 0].tolist())
                    self.assertEqual(len(ids), count)
                    self.assertEqual(len(ids & wrists), min(count, len(wrists)))
                    self.assertTrue(ids.isdisjoint({6, 7} - wrists))
                    target_ids = target.index[row, :, 0]
                    self.assertEqual(sorted(target_ids.tolist()), list(range(8)))
                    torch.testing.assert_close(target.image[row, :, 0, 0, 0] * 255, target_ids.float())
                    expected_x = (target_ids.float() - 3.5) / (3.5 * self.dataset.config.training.scene_scale_factor)
                    torch.testing.assert_close(target.c2w[row, :, 0, 3], expected_x)

    def test_static_only_ablation_and_fixed_inference(self):
        self.dataset.config = load_config("wo_waps")
        batch = default_collate([self.dataset[0], self.dataset[0]])
        for count in (1, 6):
            with patch("utils.data_utils.np.random.randint", return_value=count) as draw:
                source, target = ProcessData(self.dataset.config).fetch_views(batch)
            draw.assert_called_once_with(1, 7)
            self.assertEqual(source.image.shape[:2], (2, count))
            self.assertEqual(target.index[:, :, 0].sort().values.tolist(), [list(range(6))] * 2)

        for experiment, input_views, targets in (("all", 3, 8), ("wo_waps", 2, 6)):
            config = load_config(experiment)
            config.inference.if_inference = True
            self.dataset.config = config
            batch = default_collate([self.dataset[0]])
            self.assertNotIn("source_view_count", batch)
            with patch("utils.data_utils.np.random.randint") as draw:
                source, target = ProcessData(config).fetch_views(batch)
                draw.assert_not_called()
            self.assertEqual((source.image.shape[1], target.index.shape[1]), (input_views, targets))

    def test_configured_training_bounds(self):
        self.dataset.config = load_config("all", "training.input_view_range=[3,3]")
        batch = default_collate([self.dataset[0]])
        processor = ProcessData(self.dataset.config)
        source, _ = processor.fetch_views(batch)
        self.assertEqual(source.image.shape[1], 3)
        for bounds in ([0, 6], [6, 1], [1, 9], [1, 3.5]):
            self.dataset.config.training.input_view_range = bounds
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                processor.fetch_views(batch)

    def test_inference_directory_and_legacy_overrides(self):
        config = load_config("edge")
        self.assertNotIn("inference_out_dir", config)
        self.assertEqual(config.inference.inference_out_dir, "./experiments/evaluation/edge")
        self.assertNotIn("num_input_views", config.training)
        legacy = load_config("all", "inference_out_dir=old", "training.num_input_views=1")
        self.assertEqual((legacy.inference.inference_out_dir, legacy.inference.num_input_views), ("old", 1))
        config = load_config("all", "inference.inference_out_dir=new", "inference_out_dir=old")
        self.assertEqual(config.inference.inference_out_dir, "new")
