"""Record 3--6 real policy cameras, with selected external cameras moving on spheres.

Call start() after policy-episode initialization, then on_physics_step() once
after each scene.step() in take_action. The callback updates rendering itself.
"""

import json
import math
from pathlib import Path
import subprocess

import numpy as np

from versacam_demo_policy import camera_names

CAMERA_COLOR = (139, 0, 0)  # RGB #8B0000; frames are encoded as rgb24.
DISPLAY_NAMES = {
    "head_camera": "head",
    "left_camera": "left_wrist",
    "right_camera": "right_wrist",
    "agent_camera": "agent",
    "left_side_camera": "left_side",
    "right_side_camera": "right_side",
}
CAMERA_COLORS = {
    "head_camera": (36, 75, 153),
    "left_camera": (21, 115, 70),
    "right_camera": (146, 72, 17),
    "agent_camera": CAMERA_COLOR,
    "left_side_camera": (108, 63, 153),
    "right_side_camera": (0, 120, 135),
}
CAMERA_LABELS = {
    "head": "Head",
    "left_wrist": "Left wrist",
    "right_wrist": "Right wrist",
    "agent": "Agent",
    "left_side": "Left side",
    "right_side": "Right side",
}

TRAJECTORIES = {
    "stack_blocks_three": {"azimuth": 65, "high": 65, "low": 31, "direction": 1, "period": 20, "tilt": 0, "bend": 0},
    "stack_bowls_three": {"azimuth": 48, "high": 65, "low": 45, "direction": -1, "period": 24, "tilt": -4, "bend": 18},
    "blocks_ranking_rgb": {"azimuth": 65, "high": 63, "low": 36, "direction": 1, "period": 20, "tilt": -3, "bend": -10},
    "blocks_ranking_size": {
        "azimuth": 52,
        "high": 62,
        "low": 44,
        "direction": -1,
        "period": 22,
        "tilt": 6,
        "bend": -18,
    },
    "open_microwave": {"azimuth": 62, "high": 64, "low": 38, "direction": 1, "period": 24, "tilt": -6, "bend": 10},
    "open_laptop": {"azimuth": 38, "high": 60, "low": 49, "direction": -1, "period": 18, "tilt": 3, "bend": 26},
    "place_burger_fries": {"azimuth": 56, "high": 62, "low": 43, "direction": 1, "period": 20, "tilt": 4, "bend": -24},
    "place_empty_cup": {"azimuth": 50, "high": 65, "low": 44, "direction": -1, "period": 22, "tilt": -5, "bend": 30},
    "place_object_basket": {"azimuth": 64, "high": 65, "low": 37, "direction": 1, "period": 26, "tilt": 3, "bend": -4},
    "move_stapler_pad": {"azimuth": 42, "high": 63, "low": 48, "direction": -1, "period": 20, "tilt": -3, "bend": -28},
    "pick_diverse_bottles": {
        "azimuth": 58,
        "high": 64,
        "low": 41,
        "direction": 1,
        "period": 24,
        "tilt": -5,
        "bend": 22,
    },
    "place_a2b_left": {"azimuth": 46, "high": 61, "low": 47, "direction": -1, "period": 18, "tilt": 4, "bend": -18},
    "place_a2b_right": {"azimuth": 54, "high": 63, "low": 43, "direction": 1, "period": 20, "tilt": -4, "bend": 22},
    "place_dual_shoes": {"azimuth": 61, "high": 65, "low": 39, "direction": -1, "period": 24, "tilt": 6, "bend": -12},
}
DEFAULT_TRAJECTORY = dict(azimuth=65, high=65, low=31, direction=1, period=20, tilt=0)


def external_camera_profiles(task_name, period=None):
    """Count-independent paths: adding a camera never changes an existing path."""
    agent = dict(TRAJECTORIES[task_name])
    if period is not None:
        agent["period"] = period
    left = dict(
        agent,
        azimuth=max(22, min(38, agent["azimuth"] * 0.5)),
        high=min(65, agent["high"] + 2),
        low=max(44, agent["low"] - 2),
        direction=-agent["direction"],
        tilt=agent.get("tilt", 0) * 0.4,
        bend=-8 + agent.get("bend", 0) * 0.25,
    )
    right = dict(
        agent,
        azimuth=max(20, min(34, agent["azimuth"] * 0.45)),
        high=min(67, agent["high"] + 4),
        low=max(46, agent["low"] + 1),
        direction=agent["direction"],
        tilt=-agent.get("tilt", 0) * 0.4,
        bend=8 - agent.get("bend", 0) * 0.25,
    )
    return {"agent_camera": agent, "left_side_camera": left, "right_side_camera": right}


def pane_layout(width, count):
    gap = 12
    tile_w = min(320, (width - (count + 1) * gap) // count)
    tile_h = tile_w * 3 // 4
    x0 = (width - (count * tile_w + (count - 1) * gap)) // 2
    return x0, tile_w, tile_h, 12 + 28 + tile_h + 2


def spherical_pose(initial_pose, center, sim_time, period=None, profile=None):
    """Preserve the initial pose and world-up while traversing an upper-sphere arc."""
    offset = initial_pose[:3, 3] - center
    radius = np.linalg.norm(offset)
    theta0 = math.atan2(offset[1], offset[0])
    phi0 = math.asin(offset[2] / radius)
    profile = DEFAULT_TRAJECTORY if profile is None else profile
    period = profile["period"] if period is None else period
    phase = 2 * math.pi * sim_time / period
    theta = theta0 - profile["direction"] * math.radians(profile["azimuth"]) * math.sin(phase) ** 3
    theta += math.radians(profile.get("bend", 0)) * (1 - math.cos(phase)) / 2
    phi_high, phi_low = math.radians(profile["high"]), math.radians(profile["low"])
    phi = (
        phi0
        + (phi_high - phi0) * (1 - math.cos(phase)) / 2
        - (phi0 + (phi_high - phi0) / 2 - phi_low) * math.sin(phase) ** 6
        + math.radians(profile["tilt"]) * math.sin(phase) ** 3
    )
    position = center + radius * np.array(
        [
            math.cos(phi) * math.cos(theta),
            math.cos(phi) * math.sin(theta),
            math.sin(phi),
        ]
    )

    # The nominal agent camera is slightly off-center. Preserve those yaw/pitch
    # offsets instead of snapping to an exact look-at direction on the first frame.
    forward0 = initial_pose[:3, 0]
    yaw = math.atan2(forward0[1], forward0[0]) + theta - theta0
    pitch = math.atan2(forward0[2], np.linalg.norm(forward0[:2])) - phi + phi0
    forward = np.array(
        [
            math.cos(pitch) * math.cos(yaw),
            math.cos(pitch) * math.sin(yaw),
            math.sin(pitch),
        ]
    )
    left = np.cross([0.0, 0.0, 1.0], forward)
    left /= np.linalg.norm(left)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
    pose[:3, 3] = position
    return pose


def project_points(points, intrinsic, extrinsic, near=0.1):
    """Project world points through SAPIEN's OpenCV world-to-camera matrix."""
    camera_points = np.asarray(points) @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    valid = camera_points[:, 2] > near
    pixels = np.full((len(camera_points), 2), np.nan)
    image_points = camera_points[valid] @ intrinsic.T
    pixels[valid] = image_points[:, :2] / image_points[:, 2:3]
    return pixels, valid


class DemoRecorder:
    def __init__(self, env, out_dir, fps=30, width=1920, height=1080, period=None, camera_count=4):
        self.input_camera_names = camera_names(camera_count)
        self.camera_count = camera_count
        profiles = external_camera_profiles(env.task_name, period)
        self.external_profiles = {name: profiles[name] for name in self.input_camera_names if name in profiles}
        self.profile = profiles["agent_camera"]  # Compatibility with existing four-view callers.
        period = self.profile["period"]
        if fps <= 0 or period <= 0 or width < 1280 or height < 720 or width % 2 or height % 2:
            raise ValueError("Use positive fps/period and even dimensions at least 1280x720")
        self.env = env
        self.out_dir = Path(out_dir)
        self.fps, self.width, self.height, self.period = fps, width, height, period
        self.sim_time = 0.0
        self.frame_count = 0
        self.infer_id = 0
        self.infer_time = 0.0
        self.steps = 0
        self.started = False
        self.finished = False
        self.processes = {}
        self.log_files = []
        self.metadata = None
        self.last_capture_time = None
        self.trail = []
        self.external_paths = {}
        self.paths = {}
        self.trails = {}

    def start(self):
        import cv2
        import sapien.core as sapien

        cv2.setNumThreads(1)
        if self.started:
            raise RuntimeError("Recorder has already started")
        self.cv2, self.sapien = cv2, sapien
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.dt = float(self.env.scene.get_timestep())
        if self.dt <= 0 or self.fps * self.dt > 1:
            raise ValueError("Recording fps must not exceed the simulation step rate")
        cameras = dict(zip(self.env.cameras.static_camera_name, self.env.cameras.static_camera_list))
        cameras.update(left_camera=self.env.cameras.left_camera, right_camera=self.env.cameras.right_camera)
        self.input_views = {DISPLAY_NAMES[name]: cameras[name] for name in self.input_camera_names}
        self.external_cameras = {name: cameras[name] for name in self.external_profiles}
        self.center = np.asarray(self.env.cameras.workspace, dtype=float)
        for name, camera in self.external_cameras.items():
            initial = camera.entity.get_pose().to_transformation_matrix().copy()
            profile = self.external_profiles[name]
            self.external_paths[name] = {
                "initial_entity_pose": initial.tolist(),
                "center": self.center.tolist(),
                "radius_m": float(np.linalg.norm(initial[:3, 3] - self.center)),
                "profile": profile,
                "color_rgb": list(CAMERA_COLORS[name]),
            }
            self.paths[name] = np.array(
                [
                    spherical_pose(initial, self.center, t, profile=profile)[:3, 3]
                    for t in np.linspace(0, profile["period"], 241)
                ]
            )
            self.trails[name] = []
        self.agent = self.external_cameras.get("agent_camera")
        self.initial_pose = (
            np.asarray(self.external_paths["agent_camera"]["initial_entity_pose"]) if self.agent is not None else None
        )
        self.radius = self.external_paths.get("agent_camera", {}).get("radius_m")
        self.path = self.paths.get("agent_camera", np.empty((0, 3)))
        self.trail = self.trails.get("agent_camera", [])
        self.wall_render = next(
            component
            for component in self.env.wall.actor.get_components()
            if isinstance(component, sapien.render.RenderBodyComponent)
        )
        self.observer = self.env.scene.add_camera(
            name="demo_observer",
            width=self.width,
            height=self.height,
            fovy=math.radians(55),
            near=0.1,
            far=100,
        )
        observer_position = np.array([0.0, 1.65, 2.15])
        observer_forward = np.array([0.0, -0.12, 1.30]) - observer_position
        observer_forward /= np.linalg.norm(observer_forward)
        observer_left = np.cross([0.0, 0.0, 1.0], observer_forward)
        observer_left /= np.linalg.norm(observer_left)
        observer_pose = np.eye(4)
        observer_pose[:3, :3] = np.column_stack(
            [
                observer_forward,
                observer_left,
                np.cross(observer_forward, observer_left),
            ]
        )
        observer_pose[:3, 3] = observer_position
        self.observer.entity.set_pose(sapien.Pose(observer_pose))
        self.views = dict(self.input_views, observer=self.observer)
        for name in ("composite", "observer"):
            log = (self.out_dir / f"{name}_ffmpeg.log").open("wb")
            self.log_files.append(log)
            self.processes[name] = subprocess.Popen(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    f"{self.width}x{self.height}",
                    "-framerate",
                    str(self.fps),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-threads",
                    "2",
                    "-filter_threads",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.out_dir / f"{name}.mp4"),
                ],
                stdin=subprocess.PIPE,
                stderr=log,
            )
        self.metadata = (self.out_dir / "frames.jsonl").open("w", encoding="utf-8")
        self.started = True
        self.env._update_render()
        self._capture()
        self.next_capture_time = 1.0 / self.fps

    def on_physics_step(self):
        if not self.started or self.finished:
            raise RuntimeError("Start an active recorder before the physics callback")
        self.steps += 1
        self.sim_time = self.steps * self.dt
        for name, camera in self.external_cameras.items():
            initial = np.asarray(self.external_paths[name]["initial_entity_pose"])
            pose = spherical_pose(initial, self.center, self.sim_time, profile=self.external_profiles[name])
            camera.entity.set_pose(self.sapien.Pose(pose))
        self.env._update_render()
        if self.sim_time + 1e-9 >= self.next_capture_time:
            self._capture()
            self.next_capture_time += 1.0 / self.fps

    def _draw_polyline(self, image, points, intrinsic, extrinsic, color, thickness):
        pixels, valid = project_points(points, intrinsic, extrinsic)
        if valid.all():
            points_cv = np.clip(np.rint(pixels), -100000, 100000).astype(np.int32)
            self.cv2.polylines(image, [points_cv], False, color, thickness, self.cv2.LINE_AA)
            return
        for a, b, ok_a, ok_b in zip(pixels[:-1], pixels[1:], valid[:-1], valid[1:]):
            if ok_a and ok_b:
                a = tuple(np.clip(np.rint(a), -100000, 100000).astype(int))
                b = tuple(np.clip(np.rint(b), -100000, 100000).astype(int))
                visible, a, b = self.cv2.clipLine((0, 0, self.width, self.height), a, b)
                if visible:
                    self.cv2.line(image, a, b, color, thickness, self.cv2.LINE_AA)

    def _annotate_observer(self, image, configs):
        intrinsic = np.asarray(configs["observer"]["intrinsic_cv"])
        extrinsic = np.asarray(configs["observer"]["extrinsic_cv"])
        label_offsets = {
            "head": (12, -12),
            "left_wrist": (-115, 24),
            "right_wrist": (12, 24),
            "agent": (12, 25),
            "left_side": (-100, -12),
            "right_side": (12, -12),
        }
        for native in self.external_profiles:
            name, color = DISPLAY_NAMES[native], CAMERA_COLORS[native]
            config = configs[name]
            cam2world = np.asarray(config["cam2world_cv"])
            position = cam2world[:3, 3]
            if native in self.external_profiles:
                trail = self.trails[native]
                if self.sim_time <= self.external_profiles[native]["period"] or len(trail) < 2:
                    trail.append(position.copy())
                elif not np.array_equal(trail[-1], trail[0]):
                    trail.append(trail[0].copy())
                self._draw_polyline(image, self.paths[native], intrinsic, extrinsic, color, 2)
                self._draw_polyline(image, trail, intrinsic, extrinsic, color, 3)
            # These glyphs are drawn only on the observer RGB copy, never in SAPIEN.
            w, h = config["image_size"]
            corners = np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]])
            length = 0.10 if native in self.external_profiles else 0.065
            rays = corners @ np.linalg.inv(np.asarray(config["intrinsic_cv"])).T * length
            corners_world = rays @ cam2world[:3, :3].T + position
            for corner in corners_world:
                self._draw_polyline(image, np.array([position, corner]), intrinsic, extrinsic, color, 2)
            self._draw_polyline(image, np.vstack([corners_world, corners_world[:1]]), intrinsic, extrinsic, color, 2)
            pixel, valid = project_points(position[None], intrinsic, extrinsic)
            if valid[0] and 0 <= pixel[0, 0] < self.width and 0 <= pixel[0, 1] < self.height:
                point = tuple(np.rint(pixel[0]).astype(int))
                self.cv2.circle(image, point, 6, color, -1, self.cv2.LINE_AA)
                dx, dy = label_offsets[name]
                label_point = (
                    int(np.clip(point[0] + dx, 4, self.width - 130)),
                    int(np.clip(point[1] + dy, 20, self.height - 8)),
                )
                self.cv2.putText(
                    image,
                    CAMERA_LABELS[name],
                    label_point,
                    self.cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    color,
                    2,
                    self.cv2.LINE_AA,
                )
        return image

    def _compose(self, observer, images):
        result = observer.copy()
        gap = 12
        x0, tile_w, tile_h, _ = pane_layout(self.width, self.camera_count)
        label_h = 28
        for index, native in enumerate(self.input_camera_names):
            name = DISPLAY_NAMES[native]
            label = CAMERA_LABELS[name] + (" | moving" if native in self.external_profiles else "")
            x, y = x0 + index * (tile_w + gap), 12
            header_color = CAMERA_COLORS[native]
            self.cv2.rectangle(result, (x - 2, y - 2), (x + tile_w + 2, y + label_h + tile_h + 2), header_color, -1)
            result[y + label_h : y + label_h + tile_h, x : x + tile_w] = self.cv2.resize(images[name], (tile_w, tile_h))
            font_scale = 0.6 if tile_w >= 260 else 0.45
            self.cv2.putText(
                result,
                label,
                (x + 8, y + 21),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (240, 245, 250),
                1,
                self.cv2.LINE_AA,
            )
        self.cv2.rectangle(
            result, (16, self.height - 60), (min(self.width - 16, 1240), self.height - 16), (20, 25, 34), -1
        )
        motion = (
            f"{len(self.external_profiles)} spherical external cameras"
            if self.external_profiles
            else "Head + wrist cameras"
        )
        text = f"{self.camera_count} input views | {motion} | t={self.sim_time:.2f}s | inference {self.infer_id}"
        self.cv2.putText(
            result,
            text,
            (30, self.height - 31),
            self.cv2.FONT_HERSHEY_SIMPLEX,
            0.64,
            (240, 245, 250),
            1,
            self.cv2.LINE_AA,
        )
        return result

    def _camera_metadata(self):
        return {
            "camera_count": self.camera_count,
            "input_camera_names": list(self.input_camera_names),
            "camera_order": [DISPLAY_NAMES[name] for name in self.input_camera_names],
            "camera_colors_rgb": {name: list(CAMERA_COLORS[name]) for name in self.input_camera_names},
            "observer_visualized_camera_names": list(self.external_profiles),
            "external_profiles": self.external_profiles,
            "external_paths": self.external_paths,
        }

    def _capture(self):
        # No physics step occurs between selected-input + observer captures.
        # Do not call get_obs() or capture unselected input cameras here.
        images, configs = {}, {}
        for name, camera in self.views.items():
            visibility = self.wall_render.visibility
            try:
                if name == "observer":
                    # The front observer sits behind the background wall. Hide
                    # only its visual body for this capture; keep policy views intact.
                    self.wall_render.visibility = 0
                    self.env.scene.update_render()
                camera.take_picture()
                rgb = (camera.get_picture("Color")[..., :3] * 255).clip(0, 255).astype(np.uint8)
            finally:
                if name == "observer":
                    self.wall_render.visibility = visibility
                    self.env.scene.update_render()
            cam2world = camera.get_model_matrix().copy()
            cam2world[:, 1:3] *= -1
            images[name] = rgb
            native = next((native for native in self.input_camera_names if DISPLAY_NAMES[native] == name), None)
            configs[name] = {
                "intrinsic_cv": camera.get_intrinsic_matrix().tolist(),
                "extrinsic_cv": camera.get_extrinsic_matrix().tolist(),
                "cam2world_cv": cam2world.tolist(),
                "image_size": [rgb.shape[1], rgb.shape[0]],
                "native_name": native or "demo_observer",
                "is_policy_input": name != "observer",
                "color_rgb": list(CAMERA_COLORS[native]) if native is not None else None,
            }
        observer = self._annotate_observer(images["observer"].copy(), configs)
        composite = self._compose(observer, images)
        for name, frame in (("observer", observer), ("composite", composite)):
            self.processes[name].stdin.write(np.ascontiguousarray(frame).tobytes())
        row = {
            "frame": self.frame_count,
            "video_time": self.frame_count / self.fps,
            "sim_time": self.sim_time,
            "physics_step": self.steps,
            "infer_id": self.infer_id,
            "infer_time": self.infer_time,
            "cameras": configs,
            **self._camera_metadata(),
        }
        self.metadata.write(json.dumps(row, allow_nan=False) + "\n")
        self.metadata.flush()
        if self.frame_count == 0:
            self.cv2.imwrite(str(self.out_dir / "preview.png"), self.cv2.cvtColor(composite, self.cv2.COLOR_RGB2BGR))
        self.frame_count += 1
        self.last_capture_time = self.sim_time
        return composite

    def finish(self, success):
        if self.finished:
            return
        error = None
        try:
            if self.started and self.last_capture_time != self.sim_time:
                self.env._update_render()
                self._capture()
        except Exception as exc:
            error = exc
        finally:
            for process in self.processes.values():
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
            statuses = {name: process.wait() for name, process in self.processes.items()}
            for log in self.log_files:
                log.close()
            if self.metadata is not None:
                self.metadata.close()
            self.finished = True
        summary = {
            "task": getattr(self.env, "task_name", None),
            "success": bool(success),
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "frames": self.frame_count,
            "sim_duration": self.sim_time,
            "encoded_duration": self.frame_count / self.fps,
            "period": self.period,
            "center": self.center.tolist() if self.started else None,
            "radius": self.radius if self.started else None,
            "camera_color_rgb": list(CAMERA_COLOR),
            "trajectory_profile": self.profile if "agent_camera" in self.external_profiles else None,
            "observer_position": [0.0, 1.65, 2.15],
            "observer_target": [0.0, -0.12, 1.30],
            **self._camera_metadata(),
            "ffmpeg_exit_codes": statuses,
            "capture_error": str(error) if error else None,
        }
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if error:
            raise error
        if any(statuses.values()):
            raise RuntimeError(f"Video encoding failed; see {self.out_dir}/*_ffmpeg.log")


def _self_check():
    center = np.array([-0.032, 0.0075, 0.74])
    initial = np.eye(4)
    initial[:3, 3] = [0.032, 0.45, 1.35]
    initial[:3, :3] = np.column_stack([[0, -0.6, -0.8], [1, 0, 0], [0, -0.8, 0.6]])
    radius = np.linalg.norm(initial[:3, 3] - center)
    positions = []
    for time in np.linspace(0, 20, 721):
        pose = spherical_pose(initial, center, time)
        positions.append(pose[:3, 3])
        assert np.isclose(np.linalg.norm(pose[:3, 3] - center), radius)
        assert np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3))
        assert np.isclose(np.linalg.det(pose[:3, :3]), 1)
        assert abs(pose[2, 1]) < 1e-10  # no roll
        assert pose[2, 3] > center[2] + 0.38
    assert np.allclose(spherical_pose(initial, center, 0), initial)
    assert np.allclose(spherical_pose(initial, center, 20), initial)
    offsets = np.array(positions) - center
    azimuths = np.rad2deg(np.arctan2(offsets[:, 1], offsets[:, 0]))
    elevations = np.rad2deg(np.arcsin(offsets[:, 2] / radius))
    assert np.isclose(np.ptp(azimuths), 130)
    assert 30 < elevations.min() < 31.1 and np.isclose(elevations.max(), 65)
    intrinsic = np.array([[100, 0, 50], [0, 100, 40], [0, 0, 1]])
    pixels, valid = project_points([[0, 0, 2], [1, 0, 2], [0, 0, -1]], intrinsic, np.eye(4))
    assert valid.tolist() == [True, True, False]
    assert np.allclose(pixels[:2], [[50, 40], [100, 40]])
    assert np.isnan(pixels[2]).all()
    paths = {}
    for task, profile in TRAJECTORIES.items():
        assert np.allclose(spherical_pose(initial, center, 0, profile=profile), initial)
        assert np.allclose(spherical_pose(initial, center, profile["period"], profile=profile), initial)
        poses = [spherical_pose(initial, center, t, profile=profile) for t in np.linspace(0, profile["period"], 241)]
        points = np.array([pose[:3, 3] for pose in poses])
        assert np.allclose(np.linalg.norm(points - center, axis=1), radius)
        elevations = np.rad2deg(np.arcsin((points[:, 2] - center[2]) / radius))
        assert elevations.min() > 30 and elevations.max() < 68
        for previous_task, previous in paths.items():
            distances = np.linalg.norm(points[:, None] - previous[None], axis=-1)
            hausdorff = max(distances.min(axis=0).max(), distances.min(axis=1).max())
            assert hausdorff > 0.02, (task, previous_task, hausdorff)
        paths[task] = points
    assert len(paths) == 14
    _multi_camera_self_check()
    print("All 14 task paths are spatially distinct, closed, and remain on the workspace sphere.")
    print("Spherical trajectory, pose continuity, world-up, and projection checks passed.")


def _multi_camera_self_check():
    from types import SimpleNamespace

    expected_names = [
        "head_camera",
        "left_camera",
        "right_camera",
        "agent_camera",
        "left_side_camera",
        "right_side_camera",
    ]
    assert camera_names(6) == expected_names
    assert set(CAMERA_COLORS) == set(expected_names)
    assert len(set(CAMERA_COLORS.values())) == 6 and CAMERA_COLORS["agent_camera"] == (139, 0, 0)
    center = np.array([-0.032, 0.0075, 0.74])
    nominal = {
        "agent_camera": ([0.032, 0.45, 1.35], [0, -0.6, -0.8], [1, 0, 0]),
        "left_side_camera": ([-0.5, -0.045, 1.35], [0.64, 0, -0.768], [0, 1, 0]),
        "right_side_camera": ([0.5, -0.045, 1.35], [-0.64, 0, -0.768], [0, -1, 0]),
        "head_camera": ([-0.032, -0.45, 1.35], [0, 0.6, -0.8], [-1, 0, 0]),
    }
    initials = {}
    for name, (position, forward, left) in nominal.items():
        forward = np.asarray(forward) / np.linalg.norm(forward)
        initial = np.eye(4)
        initial[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
        initial[:3, 3] = position
        initials[name] = initial
    eye = np.array([0, 1.65, 2.15])
    forward = np.array([0, -0.12, 1.3]) - eye
    forward /= np.linalg.norm(forward)
    left = np.cross([0, 0, 1], forward)
    left /= np.linalg.norm(left)
    cv_rotation = np.column_stack([-left, -np.cross(forward, left), forward])
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = cv_rotation.T
    extrinsic[:3, 3] = -cv_rotation.T @ eye
    focal = 540 / np.tan(np.deg2rad(55) / 2)
    intrinsic = np.array([[focal, 0, 960], [0, focal, 540], [0, 0, 1]])
    camera_focal = 120 / np.tan(np.deg2rad(37) / 2)
    camera_k = np.array([[camera_focal, 0, 160], [0, camera_focal, 120], [0, 0, 1]])
    rays = np.array([[0, 0, 1], [319, 0, 1], [319, 239, 1], [0, 239, 1]]) @ np.linalg.inv(camera_k).T
    bounds = []
    for task in ("open_laptop", "place_empty_cup", "place_burger_fries"):
        profiles = external_camera_profiles(task)
        for name, initial in initials.items():
            profile = profiles.get(name)
            poses = (
                [initial]
                if profile is None
                else [
                    spherical_pose(initial, center, t, profile=profile) for t in np.linspace(0, profile["period"], 361)
                ]
            )
            assert np.allclose(poses[0], initial) and np.allclose(poses[-1], initial)
            points = []
            for pose in poses:
                assert np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3))
                assert np.isclose(np.linalg.norm(pose[:3, 3] - center), np.linalg.norm(initial[:3, 3] - center))
                rotation = np.column_stack([-pose[:3, 1], -pose[:3, 2], pose[:3, 0]])
                frustum = rays * (0.1 if profile is not None else 0.065) @ rotation.T + pose[:3, 3]
                points.extend([pose[:3, 3], *frustum])
            pixels, valid = project_points(points, intrinsic, extrinsic)
            assert valid.all() and pixels[:, 0].min() > 0 and pixels[:, 0].max() < 1920
            assert pixels[:, 1].min() > 282 and pixels[:, 1].max() < 1080
            bounds.extend(pixels)
        for count in range(3, 7):
            events = {}
            env = SimpleNamespace(task_name=task, _update_render=lambda: None)
            recorder = DemoRecorder(env, "/unused-self-check", camera_count=count)
            assert recorder.input_camera_names == expected_names[:count]
            assert list(recorder.external_profiles) == expected_names[3:count]
            assert all(recorder.external_profiles[name] == profiles[name] for name in recorder.external_profiles)
            recorder.center, recorder.dt, recorder.started = center, 0.004, True
            recorder.sapien = SimpleNamespace(Pose=lambda pose: pose)
            recorder.next_capture_time = float("inf")
            recorder.external_cameras = {
                name: SimpleNamespace(entity=SimpleNamespace(set_pose=lambda pose, n=name: events.update({n: pose})))
                for name in recorder.external_profiles
            }
            recorder.external_paths = {
                name: {"initial_entity_pose": initials[name].tolist()} for name in recorder.external_profiles
            }
            recorder.on_physics_step()
            assert set(events) == set(expected_names[3:count])  # No head/wrist/unselected motion.
            assert recorder._camera_metadata()["observer_visualized_camera_names"] == expected_names[3:count]
            if count == 3:
                pixels = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
                unchanged = pixels.copy()
                annotated = recorder._annotate_observer(
                    pixels,
                    {
                        "observer": {
                            "intrinsic_cv": np.eye(3).tolist(),
                            "extrinsic_cv": np.eye(4).tolist(),
                        }
                    },
                )
                assert annotated is pixels and np.array_equal(annotated, unchanged)
            for name, pose in events.items():
                assert np.allclose(pose, spherical_pose(initials[name], center, 0.004, profile=profiles[name]))
            for width in (1280, 1920):
                x0, tile_w, tile_h, bottom = pane_layout(width, count)
                assert x0 >= 0 and x0 + count * tile_w + (count - 1) * 12 <= width
                assert tile_h > 0 and bottom <= 282
    bounds = np.asarray(bounds)
    print("3--6 camera mapping, colors, nested paths, selected-only motion, and frustum checks passed.")
    print("Head/external projected bounds:", bounds.min(0).round(2).tolist(), bounds.max(0).round(2).tolist())


if __name__ == "__main__":
    _self_check()
