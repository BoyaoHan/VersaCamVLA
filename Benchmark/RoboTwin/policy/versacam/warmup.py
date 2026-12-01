"""Run one inference so the server has compiled before eval workers connect.

The first inference JIT-compiles for 40+ s with the server's event loop blocked, long enough for connected
websocket clients to hit their 20 s keepalive timeout. This client turns keepalive off and waits it out.
Usage: python warmup.py PORT SCENE_CAMERAS
"""

import json
from pathlib import Path
import sys
import time

import numpy as np
import websockets.sync.client
from openpi_client import msgpack_numpy

FRAME0 = Path(__file__).with_name("frame0.json")  # state and calibration of training episode 0, frame 0
CAMERAS = [
    "head_camera",
    "front_camera",
    "top_camera",
    "agent_camera",
    "left_side_camera",
    "right_side_camera",
    "left_wrist_camera",
    "right_wrist_camera",
]

port, scene_cameras = int(sys.argv[1]), sys.argv[2].split(",")
frame = json.loads(FRAME0.read_text())
obs = {
    "state": np.asarray(frame["state"], np.float32),
    "prompt": "warm up",
    "scene_cameras": scene_cameras,
    "cameras": {
        name: {
            "image": np.zeros((240, 320, 3), np.uint8),
            "intrinsic_cv": np.asarray(frame[f"{name}_intrinsic_cv"], np.float32),
            "cam2world_cv": np.asarray(frame[f"{name}_cam2world_cv"], np.float32),
        }
        for name in CAMERAS
    },
}
while True:
    try:
        ws = websockets.sync.client.connect(
            f"ws://127.0.0.1:{port}", compression=None, max_size=None, ping_interval=None
        )
        break
    except ConnectionRefusedError:  # server still loading the checkpoint
        time.sleep(5)
ws.recv()  # server metadata
ws.send(msgpack_numpy.Packer().pack(obs))
response = ws.recv()
if isinstance(response, str):
    raise RuntimeError(f"Error in inference server:\n{response}")
actions = np.asarray(msgpack_numpy.unpackb(response)["actions"])
assert actions.shape == (50, 14) and np.isfinite(actions).all(), actions.shape
