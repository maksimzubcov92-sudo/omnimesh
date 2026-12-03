from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def depth_rgb_to_camera_points(
    rgb_path: Path,
    depth_path: Path,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale_to_m: float = 0.001,
    stride: int = 4,
    min_depth_m: float = 0.1,
    max_depth_m: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert one registered RGB-D frame to a point cloud in that camera frame.

    This function does not estimate camera-to-world pose and never merges different
    frames. Points are expressed in the camera coordinate system of this frame.
    """
    if min(fx, fy, depth_scale_to_m) <= 0 or stride < 1:
        raise ValueError("fx, fy, depth scale and stride must be positive")
    with Image.open(depth_path) as image:
        depth = np.asarray(image)
        size = image.size
    if depth.dtype != np.uint16 or depth.ndim != 2:
        raise ValueError("Depth PNG must be a single-channel uint16 image")
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"))
        if image.size != size:
            raise ValueError("RGB and registered depth dimensions must match")
    height, width = depth.shape
    v, u = np.mgrid[0:height:stride, 0:width:stride]
    z = depth[::stride, ::stride].astype(np.float32) * float(depth_scale_to_m)
    valid = np.isfinite(z) & (z >= min_depth_m) & (z <= max_depth_m)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)
    z_valid = z[valid]
    x = (u[valid].astype(np.float32) - float(cx)) * z_valid / float(fx)
    y = (v[valid].astype(np.float32) - float(cy)) * z_valid / float(fy)
    points = np.stack((x, y, z_valid), axis=1).astype(np.float32)
    colors = rgb[::stride, ::stride][valid].astype(np.uint8)
    return points, colors


def save_camera_frame_pointcloud(
    rgb_path: Path,
    depth_path: Path,
    output_path: Path,
    *,
    intrinsics: dict[str, float],
    depth_scale_to_m: float = 0.001,
    stride: int = 4,
) -> dict[str, Any]:
    points, colors = depth_rgb_to_camera_points(
        rgb_path, depth_path,
        fx=float(intrinsics["fx"]), fy=float(intrinsics["fy"]),
        cx=float(intrinsics["cx"]), cy=float(intrinsics["cy"]),
        depth_scale_to_m=depth_scale_to_m, stride=stride,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        points_camera_m=points,
        colors_rgb_u8=colors,
        frame="camera",
        camera_pose_known=np.asarray(False),
        depth_scale_to_m=np.asarray(depth_scale_to_m, dtype=np.float32),
        intrinsics=np.asarray([intrinsics["fx"], intrinsics["fy"], intrinsics["cx"], intrinsics["cy"]], dtype=np.float32),
    )
    return {"point_count": int(points.shape[0]), "frame": "camera", "camera_pose_known": False}
