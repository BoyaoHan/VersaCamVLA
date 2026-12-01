"""Camera-pose samplers used by pose-generalization evaluations."""

from __future__ import annotations

import numpy as np


AGENT_AZIMUTH_OFFSET_RANGES_DEG = {
    1: ((-30.0, 30.0),),
    2: ((-60.0, -30.0), (30.0, 60.0)),
    3: ((-90.0, -60.0), (60.0, 90.0)),
}


def _sample_truncated_normal(
    rng: np.random.Generator,
    mean: float,
    std: float,
    low: float,
    high: float,
    *,
    max_attempts: int = 10_000,
) -> float:
    """Sample a scalar Gaussian while strictly respecting closed bounds."""
    for _ in range(max_attempts):
        value = float(rng.normal(mean, std))
        if low <= value <= high:
            return value
    raise RuntimeError(
        f"Failed to sample N({mean}, {std}) in [{low}, {high}] "
        f"after {max_attempts} attempts"
    )


def sample_agent_camera_pose(
    nominal_position: np.ndarray,
    workspace: np.ndarray,
    level: int,
    rng: np.random.Generator,
    *,
    x_bounds: tuple[float, float] = (-0.6, 0.6),
    y_bounds: tuple[float, float] = (-0.45, 0.45),
    min_z: float = 0.8,
    max_pose_attempts: int = 10_000,
) -> tuple[np.ndarray, dict[str, float | int | list[float]]]:
    """Sample an agent-only unseen pose around the workspace center.

    Azimuth is sampled as an offset from the nominal agent azimuth. For levels
    with two disjoint ranges, a range is selected once with equal probability,
    then rejection sampling stays within that selected range. Elevation and
    radius scale use the fixed distributions specified by the evaluation.
    """
    if level not in AGENT_AZIMUTH_OFFSET_RANGES_DEG:
        raise ValueError(
            f"agent camera pose level must be one of "
            f"{sorted(AGENT_AZIMUTH_OFFSET_RANGES_DEG)}, got {level}"
        )

    nominal_position = np.asarray(nominal_position, dtype=np.float64)
    workspace = np.asarray(workspace, dtype=np.float64)
    nominal_offset = nominal_position - workspace
    nominal_radius = float(np.linalg.norm(nominal_offset))
    if nominal_radius <= 0.0:
        raise ValueError("nominal camera position must differ from the workspace center")

    nominal_azimuth_deg = float(np.rad2deg(np.arctan2(nominal_offset[1], nominal_offset[0])))
    azimuth_ranges = AGENT_AZIMUTH_OFFSET_RANGES_DEG[level]
    selected_range_index = int(rng.integers(len(azimuth_ranges))) if len(azimuth_ranges) > 1 else 0
    azimuth_low_deg, azimuth_high_deg = azimuth_ranges[selected_range_index]
    azimuth_mean_deg = (azimuth_low_deg + azimuth_high_deg) / 2.0
    azimuth_std_deg = (azimuth_high_deg - azimuth_low_deg) / 6.0

    for pose_attempt in range(1, max_pose_attempts + 1):
        azimuth_offset_deg = _sample_truncated_normal(
            rng,
            azimuth_mean_deg,
            azimuth_std_deg,
            azimuth_low_deg,
            azimuth_high_deg,
        )
        elevation_deg = _sample_truncated_normal(rng, 45.0, 5.0, 30.0, 60.0)
        radius_scale = _sample_truncated_normal(rng, 1.0, 0.0667, 0.8, 1.2)

        azimuth_deg = nominal_azimuth_deg + azimuth_offset_deg
        azimuth_rad = np.deg2rad(azimuth_deg)
        elevation_rad = np.deg2rad(elevation_deg)
        radius = radius_scale * nominal_radius
        camera_position = workspace + np.array(
            [
                radius * np.cos(elevation_rad) * np.cos(azimuth_rad),
                radius * np.cos(elevation_rad) * np.sin(azimuth_rad),
                radius * np.sin(elevation_rad),
            ],
            dtype=np.float64,
        )

        position_is_valid = (
            x_bounds[0] <= camera_position[0] <= x_bounds[1]
            and y_bounds[0] <= camera_position[1] <= y_bounds[1]
            and camera_position[2] >= min_z
        )
        if not position_is_valid:
            continue

        metadata: dict[str, float | int | list[float]] = {
            "level": level,
            "selected_range_index": selected_range_index,
            "azimuth_offset_deg": azimuth_offset_deg,
            "azimuth_deg": azimuth_deg,
            "elevation_deg": elevation_deg,
            "radius_scale": radius_scale,
            "nominal_radius": nominal_radius,
            "radius": radius,
            "pose_attempts": pose_attempt,
            "position": camera_position.tolist(),
        }
        return camera_position, metadata

    raise RuntimeError(
        "Failed to sample a valid agent camera pose after "
        f"{max_pose_attempts} attempts for level {level}; "
        f"constraints were x={x_bounds}, y={y_bounds}, z>={min_z}"
    )
