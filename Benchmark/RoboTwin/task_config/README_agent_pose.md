# Agent-only unseen camera-pose evaluation

Use one of these task configurations with the normal evaluation entry point:

- `aloha_demo_agent_pose_level1`: relative azimuth offset in `[-30, 30]` degrees.
- `aloha_demo_agent_pose_level2`: relative azimuth offset in `[-60, -30]` or `[30, 60]` degrees.
- `aloha_demo_agent_pose_level3`: relative azimuth offset in `[-90, -60]` or `[60, 90]` degrees.

All scalar distributions are truncated Gaussians:

- Azimuth mean is the selected interval midpoint and sigma is its width divided by six.
- Elevation is `N(45, 5)` degrees, truncated to `[30, 60]`.
- Radius scale is `N(1.0, 0.0667)`, truncated to `[0.8, 1.2]`.

Only `agent_camera` is perturbed. The head, wrist, and other static cameras
remain unchanged. Every accepted position obeys `x in [-0.6, 0.6]`,
`y in [-0.45, 0.45]`, and `z >= 0.8`. The camera is re-aimed at
`workspace = [-0.032, 0.0075, 0.74]`.

Sampling uses an episode-local RNG seeded by
`episode_seed + agent_camera_pose_seed_offset`, so it does not change object
or task randomization from the same episode seed.
