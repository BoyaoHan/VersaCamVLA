"""RoboTwin client for the openpi `pi05_robotwin_lvsm` websocket server (scripts/serve_policy.py)."""

import time

import numpy as np
from openpi_client import msgpack_numpy
from openpi_client import websocket_client_policy
import websockets.sync.client

# RoboTwin observation key -> training camera name (openpi.shared.scene.CAMERAS).
CAMERA_NAMES = {
    "head_camera": "head_camera",
    "front_camera": "front_camera",
    "top_camera": "top_camera",
    "agent_camera": "agent_camera",
    "left_side_camera": "left_side_camera",
    "right_side_camera": "right_side_camera",
    "left_camera": "left_wrist_camera",
    "right_camera": "right_wrist_camera",
}
# SAPIEN model matrix is OpenGL (x right, y up, z back); training uses OpenCV (x right, y down, z forward).
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def encode_obs(observation, prompt, scene_cameras):
    obs = observation["observation"]
    # All eight poses are required: the server normalizes the rig with every camera.
    cameras = {
        name: {
            "image": obs[key]["rgb"],
            "intrinsic_cv": obs[key]["intrinsic_cv"],
            "cam2world_cv": obs[key]["cam2world_gl"] @ GL_TO_CV,
        }
        for key, name in CAMERA_NAMES.items()
    }
    return {
        "state": np.asarray(observation["joint_action"]["vector"], np.float32),
        "prompt": prompt,
        "cameras": cameras,
        "scene_cameras": list(scene_cameras),
    }


class NoKeepaliveClient(websocket_client_policy.WebsocketClientPolicy):
    """The openpi client without keepalive pings.

    Simulation steps can hold the GIL for 20+ s, so the websocket thread misses pings and the connection is
    dropped mid-episode. The server is local: if it dies, the socket closes and infer() still raises.
    """

    def _wait_for_server(self):
        while True:
            try:
                conn = websockets.sync.client.connect(self._uri, compression=None, max_size=None, ping_interval=None)
                return conn, msgpack_numpy.unpackb(conn.recv())
            except ConnectionRefusedError:
                time.sleep(5)


class VersaCamClient:
    def __init__(self, host, port, scene_cameras, pi0_step):
        self.policy = NoKeepaliveClient(host, port)
        self.scene_cameras = scene_cameras
        self.pi0_step = pi0_step
        self.prompt = None


def get_model(usr_args):
    scene_cameras = usr_args["scene_cameras"]
    if isinstance(scene_cameras, str):
        scene_cameras = scene_cameras.split(",")
    return VersaCamClient(usr_args["host"], int(usr_args["port"]), list(scene_cameras), int(usr_args["pi0_step"]))


def eval(TASK_ENV, model, observation):
    if model.prompt is None:
        model.prompt = TASK_ENV.get_instruction()
    actions = np.asarray(model.policy.infer(encode_obs(observation, model.prompt, model.scene_cameras))["actions"])
    if actions.shape != (50, 14) or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite [50, 14] absolute joint actions, got {actions.shape}")
    for action in actions[: model.pi0_step]:
        TASK_ENV.take_action(action)
        if TASK_ENV.eval_success:
            break
        # Eval video frames are composed from the cached TASK_ENV.now_obs; refresh it every action like policy/pi05.
        TASK_ENV.get_obs()


def reset_model(model):
    model.prompt = None
