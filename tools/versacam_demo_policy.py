"""Three to six real RoboTwin cameras for the existing OpenPI WebSocket server."""

import numpy as np


CAMERA_FIELDS = (
    ("head_camera", "anchor_image"),
    ("left_camera", "left_wrist_camera_image"),
    ("right_camera", "right_wrist_camera_image"),
    ("agent_camera", "env_image"),
    ("left_side_camera", "env_image"),
    ("right_side_camera", "env_image"),
)
CAMERA_NAMES = tuple(name for name, _ in CAMERA_FIELDS)


def camera_names(camera_count=4):
    if type(camera_count) is not int or not 3 <= camera_count <= 6:
        raise ValueError("camera_count must be an integer from 3 to 6")
    return list(CAMERA_NAMES[:camera_count])


class FourCameraPolicy:
    CAMERA_FIELDS = CAMERA_FIELDS

    def __init__(self, host="127.0.0.1", port=8765, camera_count=4):
        camera_names(camera_count)
        self.camera_count = camera_count
        from openpi_client.websocket_client_policy import WebsocketClientPolicy

        self._client = WebsocketClientPolicy(host=host, port=port)
        self.server_metadata = self._client.get_server_metadata()
        self.last_timing = {}

    @staticmethod
    def encode(observation, instruction, camera_count=4):
        camera_names(camera_count)
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("A nonempty task instruction is required")
        payload = {"intrinsic_cv": {}, "cam2world_cv": {}, "prompt": instruction, "mask_image": None}
        env_images, env_intrinsics, env_poses = [], [], []
        for camera_name, field in CAMERA_FIELDS[:camera_count]:
            camera = observation["observation"][camera_name]
            rgb = np.asarray(camera["rgb"])
            intrinsic = np.asarray(camera["intrinsic_cv"], dtype=np.float32)
            cam2world = np.array(camera["cam2world_gl"], dtype=np.float32, copy=True)
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) == 0:
                raise ValueError(f"{camera_name}: RGB must be nonempty uint8 [H, W, 3]")
            if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
                raise ValueError(f"{camera_name}: intrinsic_cv must be finite [3, 3]")
            if cam2world.shape != (4, 4) or not np.isfinite(cam2world).all():
                raise ValueError(f"{camera_name}: cam2world_gl must be finite [4, 4]")
            if not np.allclose(cam2world[3], [0, 0, 0, 1]):
                raise ValueError(f"{camera_name}: cam2world_gl must be a homogeneous transform")
            cam2world[:, 1:3] *= -1  # OpenGL camera coordinates -> OpenCV camera coordinates.
            if field == "env_image":
                env_images.append(rgb)
                env_intrinsics.append(intrinsic)
                env_poses.append(cam2world)
            else:
                payload[field] = rgb
                payload["intrinsic_cv"][field] = intrinsic
                payload["cam2world_cv"][field] = cam2world

        # A zero-length batch contains no extra image, duplicate anchor or dummy camera.
        payload["env_image"] = (
            np.stack(env_images) if env_images else np.empty((0, *payload["anchor_image"].shape), dtype=np.uint8)
        )
        payload["intrinsic_cv"]["env_image"] = (
            np.stack(env_intrinsics) if env_intrinsics else np.empty((0, 3, 3), dtype=np.float32)
        )
        payload["cam2world_cv"]["env_image"] = (
            np.stack(env_poses) if env_poses else np.empty((0, 4, 4), dtype=np.float32)
        )

        state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError("joint_action.vector must be finite [14]")
        payload["state"] = state
        return payload

    def infer(self, observation, instruction):
        self.last_timing = {}
        response = self._client.infer(self.encode(observation, instruction, self.camera_count))
        actions = np.asarray(response["actions"])
        if actions.shape != (50, 14) or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite actions [50, 14], got {actions.shape}")
        self.last_timing = {key: response[key] for key in ("policy_timing", "server_timing") if key in response}
        # OpenPI's output transforms already return RoboTwin absolute joint/gripper actions.
        return actions


def _self_check():
    observation = {"observation": {}, "joint_action": {"vector": np.arange(14, dtype=np.float32)}}
    for index, (name, _) in enumerate(CAMERA_FIELDS):
        pose = np.eye(4, dtype=np.float32)
        pose[0, 3] = index
        observation["observation"][name] = {
            "rgb": np.full((8, 10, 3), index, dtype=np.uint8),
            "intrinsic_cv": np.diag([index + 1.0, index + 2.0, 1.0]),
            "cam2world_gl": pose,
        }
    assert len(set(CAMERA_NAMES)) == 6
    for count in range(3, 7):
        selected = camera_names(count)
        minimal_obs = {**observation, "observation": {name: observation["observation"][name] for name in selected}}
        payload = FourCameraPolicy.encode(minimal_obs, "stack the blocks", count)
        assert payload["env_image"].shape == (count - 3, 8, 10, 3)
        assert payload["intrinsic_cv"]["env_image"].shape == (count - 3, 3, 3)
        assert payload["cam2world_cv"]["env_image"].shape == (count - 3, 4, 4)
        assert payload["env_image"].dtype == np.uint8
        for index, (name, field) in enumerate(CAMERA_FIELDS[:count]):
            image = payload[field] if index < 3 else payload[field][index - 3]
            intrinsic = payload["intrinsic_cv"][field] if index < 3 else payload["intrinsic_cv"][field][index - 3]
            pose = payload["cam2world_cv"][field] if index < 3 else payload["cam2world_cv"][field][index - 3]
            assert np.all(image == index)
            assert np.allclose(intrinsic, observation["observation"][name]["intrinsic_cv"])
            assert np.allclose(pose, observation["observation"][name]["cam2world_gl"] @ np.diag([1, -1, -1, 1]))
            assert observation["observation"][name]["cam2world_gl"][1, 1] == 1
        assert np.array_equal(payload["state"], observation["joint_action"]["vector"])
    assert FourCameraPolicy.encode(observation, "stack the blocks")["env_image"].shape[0] == 1
    for count in (2, 7, 4.0, True):
        try:
            camera_names(count)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid camera count was accepted")

    class FakeClient:
        actions = np.zeros((50, 14), dtype=np.float32)
        env_count = 1

        def infer(self, message):
            assert message["env_image"].shape[0] == self.env_count
            return {"actions": self.actions, "policy_timing": {"infer_ms": 1.0}}

    policy = object.__new__(FourCameraPolicy)
    policy._client = FakeClient()
    for count in range(3, 7):
        policy.camera_count = count
        policy._client.env_count = count - 3
        assert policy.infer(observation, "stack the blocks") is policy._client.actions
    assert policy.last_timing == {"policy_timing": {"infer_ms": 1.0}}
    for invalid_actions in (np.zeros((50, 32)), np.full((50, 14), np.nan)):
        policy._client.actions = invalid_actions
        try:
            policy.infer(observation, "stack the blocks")
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid actions were accepted")
    observation["observation"]["agent_camera"]["cam2world_gl"][0, 0] = np.nan
    assert FourCameraPolicy.encode(observation, "stack the blocks", 3)["env_image"].size == 0
    try:
        FourCameraPolicy.encode(observation, "stack the blocks")
    except ValueError:
        pass
    else:
        raise AssertionError("Nonfinite camera pose was accepted")
    print("Three-to-six unique-camera packing and action checks passed (no server connection)")


if __name__ == "__main__":
    _self_check()
