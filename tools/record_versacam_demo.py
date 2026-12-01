"""Record one closed-loop RoboTwin trial with 3-6 input cameras and task-specific spherical paths."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1] / "Benchmark" / "RoboTwin"
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "description/utils"))

from generate_episode_instructions import generate_episode_descriptions  # noqa: E402
import numpy as np  # noqa: E402
from versacam_demo_policy import FourCameraPolicy  # noqa: E402
from versacam_demo_policy import camera_names  # noqa: E402
from versacam_demo_video import DemoRecorder  # noqa: E402
import yaml  # noqa: E402


def environment_config(task: str) -> dict:
    with (ROOT / "task_config/aloha_demo_clean.yml").open() as f:
        config = yaml.safe_load(f)
    with (ROOT / "assets/embodiments/aloha-agilex/config.yml").open() as f:
        embodiment = yaml.safe_load(f)
    config.update(
        task_name=task,
        task_config="aloha_demo_clean",
        policy_name="pi05_demo",
        ckpt_setting="pi-scene_token_all-0727-4x8/15000",
        eval_mode=True,
        eval_video_log=False,
        eval_video_save_dir=None,
        save_data=False,
        left_robot_file="./assets/embodiments/aloha-agilex/",
        right_robot_file="./assets/embodiments/aloha-agilex/",
        dual_arm_embodied=True,
        left_embodiment_config=embodiment,
        right_embodiment_config=embodiment,
        head_camera_h=240,
        head_camera_w=320,
    )
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="stack_blocks_three")
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--camera-count", type=int, choices=(3, 4, 5, 6), default=4)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--action-steps", type=int, default=10)
    parser.add_argument("--period", type=float, help="Override the task's camera-motion period")
    parser.add_argument("--max-sim-seconds", type=float, default=360.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview-only", action="store_true")
    opts = parser.parse_args()
    if not 1 <= opts.action_steps <= 50:
        parser.error("action-steps must be between 1 and 50")
    opts.output.mkdir(parents=True, exist_ok=True)
    config = environment_config(opts.task)
    task_class = getattr(importlib.import_module(f"envs.{opts.task}"), opts.task)
    env = task_class()
    recorder = None
    success = False
    summary = {
        "task": opts.task,
        "seed": opts.seed,
        "config": "pi05_robotwin_scene_token_all",
        "checkpoint": "pi-scene_token_all-0727-4x8/15000",
        "action_steps": opts.action_steps,
        "camera_count": opts.camera_count,
        "policy_cameras": camera_names(opts.camera_count),
        "scene_cameras": camera_names(opts.camera_count)[3:] + ["head_camera"],
        "preview_only": opts.preview_only,
    }
    started = time.monotonic()
    try:
        random.seed(opts.seed)
        env.setup_demo(now_ep_num=0, seed=opts.seed, is_test=True, **config)
        if not opts.preview_only:
            print(f"Checking expert feasibility for seed {opts.seed}", flush=True)
            episode = env.play_once()
            if not (env.plan_success and env.check_success()):
                raise RuntimeError(f"Expert cannot complete seed {opts.seed}; choose another seed")
            env.close_env()
            random.seed(opts.seed)
            env.setup_demo(now_ep_num=0, seed=opts.seed, is_test=True, **config)
            descriptions = generate_episode_descriptions(opts.task, [episode["info"]], 1)
            instruction = descriptions[0]["unseen"][0]
        else:
            instruction = f"Camera preview for {opts.task}."
        env.set_instruction(instruction)
        summary["instruction"] = instruction
        print(f"Instruction: {instruction}", flush=True)
        recorder = DemoRecorder(env, opts.output, period=opts.period, camera_count=opts.camera_count)
        recorder.start()
        summary["trajectory_profile"] = recorder.profile
        env._demo_step_callback = recorder.on_physics_step
        # Store exactly the selected camera images and calibration before encoding.
        observation = env.get_obs()
        first_input = {}
        for name in summary["policy_cameras"]:
            camera = observation["observation"][name]
            first_input[name] = camera["rgb"]
            first_input[name + "_intrinsic_cv"] = camera["intrinsic_cv"]
            first_input[name + "_cam2world_gl"] = camera["cam2world_gl"]
        first_input["state"] = observation["joint_action"]["vector"]
        np.savez_compressed(opts.output / "first_policy_input.npz", **first_input)
        if opts.preview_only:
            print("Preview written", flush=True)
            return

        policy = FourCameraPolicy(host=opts.host, port=opts.port, camera_count=opts.camera_count)
        infer_id = 0
        with (opts.output / "inferences.jsonl").open("w") as inference_log:
            while env.take_action_cnt < env.step_lim and recorder.sim_time < opts.max_sim_seconds:
                if infer_id:
                    observation = env.get_obs()
                actions = policy.infer(observation, instruction)
                infer_id += 1
                recorder.infer_id = infer_id
                recorder.infer_time = policy.last_timing.get("policy_timing", {}).get("infer_ms", 0.0) / 1000.0
                record = {
                    "infer_id": infer_id,
                    "sim_time": recorder.sim_time,
                    "action_start": env.take_action_cnt,
                    "timing": policy.last_timing,
                    "camera_count": opts.camera_count,
                    "camera_cam2world_gl": {
                        name: observation["observation"][name]["cam2world_gl"].tolist()
                        for name in summary["policy_cameras"]
                    },
                    "actions": actions[: opts.action_steps].tolist(),
                }
                inference_log.write(json.dumps(record) + "\n")
                inference_log.flush()
                print(
                    f"Inference {infer_id}: sim_time={recorder.sim_time:.3f}s actions={env.take_action_cnt}", flush=True
                )
                for action in actions[: opts.action_steps]:
                    env.take_action(action)
                    if (
                        env.eval_success
                        or env.take_action_cnt >= env.step_lim
                        or recorder.sim_time >= opts.max_sim_seconds
                    ):
                        break
                if env.eval_success:
                    success = True
                    break
        summary.update(success=success, inferences=infer_id, actions=env.take_action_cnt, sim_seconds=recorder.sim_time)
    except Exception as error:
        summary["error"] = str(error)
        traceback.print_exc()
        raise
    finally:
        env._demo_step_callback = None
        try:
            if recorder is not None:
                recorder.finish(success)
        finally:
            summary["wall_seconds"] = time.monotonic() - started
            (opts.output / "run.json").write_text(json.dumps(summary, indent=2))
            env.close_env()
            print("DEMO_RESULT " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
