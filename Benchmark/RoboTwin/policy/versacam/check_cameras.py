"""Check that the first eval observation, encoded exactly as the client sends it, matches training frame 0.

Runs the real eval path (expert seed check, setup_demo, get_obs) without a policy server.
Run from Benchmark/RoboTwin with the RoboTwin python:  python policy/versacam/check_cameras.py [TASK]
"""

import json
from pathlib import Path
import sys

sys.path[:0] = ["./script", "./policy", "./", "./description/utils"]
import eval_policy as ep  # noqa: E402
import numpy as np  # noqa: E402

from versacam.deploy_policy import encode_obs  # noqa: E402

FRAME0 = Path(__file__).with_name("frame0.json")  # state and calibration of training episode 0, frame 0


class Checked(Exception):
    pass


def as_array(value):
    return np.asarray(value, dtype=np.float64)


def check(TASK_ENV, model, observation):
    sent = encode_obs(observation, TASK_ENV.get_instruction(), [])
    ref = json.loads(FRAME0.read_text())
    print(f"\nprompt: {sent['prompt']!r}")
    print(f"{'camera':20s} {'max|dPose|':>10s} {'max|dK|':>9s}  sim xyz -> train xyz")
    ok = True
    for name, cam in sent["cameras"].items():
        pose, k = as_array(ref[f"{name}_cam2world_cv"]), as_array(ref[f"{name}_intrinsic_cv"])
        d_pose, d_k = np.abs(cam["cam2world_cv"] - pose).max(), np.abs(cam["intrinsic_cv"] - k).max()
        ok &= d_pose < 1e-3 and d_k < 1e-2 and cam["image"].shape == (240, 320, 3) and cam["image"].dtype == np.uint8
        print(
            f"{name:20s} {d_pose:10.2e} {d_k:9.2e}  {np.round(cam['cam2world_cv'][:3, 3], 4)} -> "
            f"{np.round(pose[:3, 3], 4)}  {cam['image'].shape} {cam['image'].dtype}"
        )
    d_state = np.abs(sent["state"] - as_array(ref["state"])).max()
    print(f"state max|d| = {d_state:.2e}")
    raise Checked(ok and d_state < 1e-2)


ep.eval_function_decorator = lambda policy_name, fn: {
    "get_model": lambda usr_args: None,
    "eval": check,
    "reset_model": lambda model: None,
}[fn]

if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "stack_blocks_three"
    try:
        ep.main(
            {
                "task_name": task,
                "task_config": "aloha_demo_clean",
                "ckpt_setting": "camera_check",
                "policy_name": "versacam",
                "instruction_type": "seen",
                "seed": 0,
                "test_num": 1,
            }
        )
    except Checked as result:
        print("CAMERA CHECK", "PASS" if result.args[0] else "FAIL")
        sys.exit(0 if result.args[0] else 1)
