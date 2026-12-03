"""Perspective / depth geometry primitives (numpy only, no torch).

Pinhole camera convention: x right, y down, z forward (same as depth_geometry.py).
These are measurement tools: they let training/evaluation check that predicted
shape is consistent with real depth, instead of only comparing meshes.
"""
from __future__ import annotations

import numpy as np


def unproject(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Depth map [H,W] (metres, 0/NaN = invalid) -> points [H,W,3] in the camera frame (NaN where invalid)."""
    if min(fx, fy) <= 0:
        raise ValueError("fx and fy must be positive")
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    z = depth.astype(np.float32)
    z = np.where(np.isfinite(z) & (z > 0), z, np.nan)
    return np.stack(((u - cx) * z / fx, (v - cy) * z / fy, z), axis=-1)


def project(points: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> tuple[np.ndarray, np.ndarray]:
    """Points [N,3] -> pixel coords [N,2] and depth [N]; points behind the camera get NaN pixels."""
    pts = np.asarray(points, dtype=np.float32)
    z = pts[:, 2]
    ok = z > 1e-6
    safe = np.where(ok, z, 1.0)
    uv = np.stack((fx * pts[:, 0] / safe + cx, fy * pts[:, 1] / safe + cy), axis=1)
    uv[~ok] = np.nan
    return uv, z


def render_depth(points: np.ndarray, shape: tuple[int, int], fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Z-buffer splat of surface points into a depth map (nearest point wins; 0 = empty)."""
    h, w = shape
    uv, z = project(points, fx, fy, cx, cy)
    out = np.full((h, w), np.inf, dtype=np.float32)
    good = np.isfinite(uv).all(axis=1)
    px = np.rint(uv[good]).astype(int)
    zz = z[good]
    inside = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
    np.minimum.at(out, (px[inside, 1], px[inside, 0]), zz[inside])
    out[~np.isfinite(out)] = 0.0
    return out


def depth_consistency(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Standard depth metrics on pixels valid in both maps: AbsRel, RMSE (m), delta<1.25."""
    if pred.shape != truth.shape:
        raise ValueError("depth maps must have equal shape")
    valid = np.isfinite(pred) & np.isfinite(truth) & (pred > 0) & (truth > 0)
    n = int(valid.sum())
    if n == 0:
        return {"valid_pixels": 0, "abs_rel": float("nan"), "rmse": float("nan"), "delta_1_25": float("nan")}
    p, t = pred[valid].astype(np.float64), truth[valid].astype(np.float64)
    ratio = np.maximum(p / t, t / p)
    return {
        "valid_pixels": n,
        "abs_rel": float(np.mean(np.abs(p - t) / t)),
        "rmse": float(np.sqrt(np.mean((p - t) ** 2))),
        "delta_1_25": float(np.mean(ratio < 1.25)),
    }


def spatial_relation(box_a: np.ndarray, box_b: np.ndarray) -> dict[str, float | bool]:
    """Relation of two axis-aligned boxes [[xmin,ymin,zmin],[xmax,ymax,zmax]] (y down, z forward)."""
    a, b = np.asarray(box_a, dtype=np.float64), np.asarray(box_b, dtype=np.float64)
    if a.shape != (2, 3) or b.shape != (2, 3):
        raise ValueError("boxes must have shape (2,3)")
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    overlap = np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])
    gap = np.maximum(0.0, -overlap)
    return {
        "center_distance": float(np.linalg.norm(ca - cb)),
        "surface_gap": float(np.linalg.norm(gap)),
        "intersects": bool(np.all(overlap > 0)),
        "a_left_of_b": bool(ca[0] < cb[0]),
        "a_above_b": bool(ca[1] < cb[1]),
        "a_in_front_of_b": bool(ca[2] < cb[2]),
    }
