import numpy as np
import torch

from openpi.policies import aloha_policy
from openpi.policies.robotwin_policy import RoboTwinInputs
from openpi.shared.scene import CAMERAS
from openpi.shared.scene import POLICY_CAMERAS
from openpi.shared.scene import POLICY_KEYS
from openpi.shared.scene import SceneConfig


def test_baseline_inputs_match_official_aloha():
    rng = np.random.default_rng(4)
    common = {"state": rng.random(14), "actions": rng.random((50, 14)), "prompt": "pick up the cup"}
    images = [rng.random((3, 24, 32), dtype=np.float32) for _ in POLICY_CAMERAS]
    raw = {name: {"image": image} for name, image in zip(POLICY_CAMERAS, images, strict=True)}
    actual = RoboTwinInputs(None)({**common, "cameras": raw, "policy_aug_seed": 7})
    names = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    expected = aloha_policy.AlohaInputs()({**common, "images": dict(zip(names, images, strict=True))})
    assert actual.keys() == expected.keys()
    assert actual["prompt"] == expected["prompt"]
    assert actual["image_mask"] == expected["image_mask"]
    np.testing.assert_array_equal(actual["state"], expected["state"])
    np.testing.assert_array_equal(actual["actions"], expected["actions"])
    for name in POLICY_KEYS:
        np.testing.assert_array_equal(actual["image"][name], expected["image"][name])


def test_fixed_policy_and_full_rig_normalization():
    cameras = {}
    for index, name in enumerate(CAMERAS):
        pose = np.eye(4, dtype=np.float32)
        pose[0, 3] = index
        cameras[name] = {
            "image": np.full((240, 320, 3), 10 + index, dtype=np.uint8),
            "cam2world_cv": pose,
            "intrinsic_cv": np.array([[160, 0, 160], [0, 120, 120], [0, 0, 1]], dtype=np.float32),
        }
    raw = {"state": np.zeros(14), "cameras": cameras}
    transform = RoboTwinInputs(SceneConfig())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        one = transform({**raw, "scene_cameras": ["front_camera"]})
    two = transform({**raw, "scene_cameras": ["front_camera", "left_wrist_camera"]})
    augmented = transform({**raw, "scene_cameras": ["front_camera"], "policy_aug_seed": 17})
    for sample in (one, two, augmented):
        for key in ("intrinsics", "poses", "policy_intrinsics", "policy_poses"):
            assert sample["scene"][key].dtype == np.float32
    assert tuple(one["image"]) == POLICY_KEYS
    for key, camera_id in zip(POLICY_KEYS, (0, 6, 7), strict=True):
        np.testing.assert_array_equal(one["image"][key], two["image"][key])
        assert one["image"][key][112, 112, 0] == 10 + camera_id
    np.testing.assert_array_equal(one["scene"]["rgb"][0], two["scene"]["rgb"][0])
    np.testing.assert_array_equal(one["scene"]["poses"][0], two["scene"]["poses"][0])
    # Stage I inverts the 4x4 mean frame in FP32; the analytic value uses exact translation.
    np.testing.assert_allclose(
        one["scene"]["poses"][0, 0, 3], (1 - 3.5) / (3.5 * 1.35), rtol=0, atol=2 * np.finfo(np.float32).eps
    )
    np.testing.assert_array_equal(one["scene"]["intrinsics"][0], [[148, 0, 112], [0, 112, 112], [0, 0, 1]])
    np.testing.assert_array_equal(one["scene"]["policy_intrinsics"][0], [[112, 0, 112], [0, 84, 112], [0, 0, 1]])
    # Unselected cameras supply calibration even if their images are unavailable at inference.
    cameras["agent_camera"].pop("image")
    cameras["agent_camera"]["cam2world_cv"][0, 3] += 2
    updated = transform({**raw, "scene_cameras": ["front_camera"]})
    assert updated["scene"]["poses"][0, 0, 3] != one["scene"]["poses"][0, 0, 3]
