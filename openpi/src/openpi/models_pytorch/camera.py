import torch


def plucker_rays(intrinsics, poses, height, width, mask=None, *, rotated=False):
    """Return [B,V,6,H,W] rays in [origin cross direction, direction] order."""
    if intrinsics.shape != (*poses.shape[:2], 3, 3) or poses.shape[-2:] != (4, 4):
        raise ValueError("Expected matching [B,V,3,3] intrinsics and [B,V,4,4] poses")
    # AMP for the image encoder must never downcast the camera calculation.
    with torch.autocast(poses.device.type, enabled=False):
        intrinsics, poses = intrinsics.float(), poses.float()
        if mask is not None:
            intrinsics = torch.where(
                mask[..., None, None], intrinsics, torch.eye(3, dtype=torch.float32, device=poses.device)
            )
            poses = torch.where(mask[..., None, None], poses, torch.eye(4, dtype=torch.float32, device=poses.device))
        if not torch.isfinite(intrinsics).all() or not torch.isfinite(poses).all():
            raise ValueError("Valid camera calibration must be finite")
        if (intrinsics[..., (0, 1), (0, 1)] <= 0).any():
            raise ValueError("Valid camera focal lengths must be positive")
        y, x = torch.meshgrid(
            torch.arange(height, device=poses.device, dtype=torch.float32) + 0.5,
            torch.arange(width, device=poses.device, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        fx, fy = intrinsics[..., 0, 0, None, None], intrinsics[..., 1, 1, None, None]
        cx, cy = intrinsics[..., 0, 2, None, None], intrinsics[..., 1, 2, None, None]
        u, v = x - cx, y - cy
        if rotated:
            b, c = intrinsics[..., 0, 1, None, None], intrinsics[..., 1, 0, None, None]
            det = fx * fy - b * c
            dx, dy = (fy * u - b * v) / det, (fx * v - c * u) / det
        else:
            dx, dy = u / fx, v / fy
        directions = torch.stack((dx, dy, torch.ones_like(dx)), dim=-1)
        batch, views = intrinsics.shape[:2]
        directions = torch.bmm(
            directions.reshape(batch * views, height * width, 3),
            poses[..., :3, :3].reshape(batch * views, 3, 3).transpose(1, 2),
        )
        directions = directions / torch.linalg.vector_norm(directions, dim=-1, keepdim=True)
        directions = directions.reshape(batch, views, height, width, 3).permute(0, 1, 4, 2, 3)
        origins = poses[..., :3, 3, None, None].expand_as(directions)
        return torch.cat((torch.cross(origins, directions, dim=2), directions), dim=2)
