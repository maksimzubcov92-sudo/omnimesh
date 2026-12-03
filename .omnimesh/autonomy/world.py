"""Procedural 3D world for the autonomy sandbox (numpy only).

Objects are voxelised at 32^3 from analytic shapes, observed through two
orthographic "cameras" (front and side) as depth ("closeness") + shaded images,
and the ground truth is a 16^3 occupancy grid. The geometry intentionally
contains real ambiguities (hidden back surfaces, holes seen edge-on, thin legs)
so that the error analysis has something genuine to find.

Axes: occupancy arrays are indexed [i=x (right), j=y (up), k=z (towards the
front camera)]. The front camera looks along -z and the side camera along -x.
Front image F[j, i]; side image S[j, k]. Display code flips rows (y is up).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

G = 32          # generation / image resolution
R = 16          # model output resolution (voxels per axis)
CATEGORIES = ["sphere", "cube", "cylinder", "cone", "torus", "capsule", "pyramid", "table"]
HELDOUT = "ellipsoid"          # never labelled; used only for zero-shot transfer measurements
ALL_SHAPES = CATEGORIES + [HELDOUT]
CATEGORY_RU = {
    "sphere": "шар", "cube": "куб", "cylinder": "цилиндр", "cone": "конус", "torus": "тор",
    "capsule": "капсула", "pyramid": "пирамида", "table": "стол", "ellipsoid": "эллипсоид",
}
N_CLASSES = len(CATEGORIES)
IN_DIM = 4 * G * G

# Curriculum: what the agent is allowed to see at each level.
LEVELS = [
    {"id": 1, "name": "Простые формы", "cats": ["sphere", "cube"], "yaw": False, "noise": 0.0},
    {"id": 2, "name": "Тела вращения", "cats": ["sphere", "cube", "cylinder", "cone"], "yaw": False, "noise": 0.0},
    {"id": 3, "name": "Сложные формы", "cats": ["sphere", "cube", "cylinder", "cone", "torus", "capsule"], "yaw": False, "noise": 0.0},
    {"id": 4, "name": "Повороты", "cats": ["sphere", "cube", "cylinder", "cone", "torus", "capsule"], "yaw": True, "noise": 0.01},
    {"id": 5, "name": "Составные объекты", "cats": list(CATEGORIES), "yaw": True, "noise": 0.02},
]

_AX = (np.arange(G, dtype=np.float32) + 0.5) / G * 2.0 - 1.0   # voxel centres in [-1,1]


@dataclass
class Spec:
    cat: str
    size: float = 0.7          # overall scale (0.45 .. 0.95)
    aspect: float = 1.0        # elongation factor (0.7 .. 1.4)
    yaw: float = 0.0           # rotation about the vertical axis, radians
    arm: tuple = field(default_factory=tuple)


def _grid():
    x, y, z = np.meshgrid(_AX, _AX, _AX, indexing="ij")      # [i,j,k]
    return x, y, z


_X, _Y, _Z = _grid()


def occupancy32(spec: Spec) -> np.ndarray:
    """Boolean [32,32,32] occupancy of one object."""
    c, s = np.cos(spec.yaw), np.sin(spec.yaw)
    x = c * _X + s * _Z
    z = -s * _X + c * _Z
    y = _Y
    r = spec.size
    a = spec.aspect
    cat = spec.cat
    if cat == "sphere":
        return x * x + y * y + z * z <= (0.78 * r) ** 2
    if cat == "ellipsoid":
        return (x / (0.85 * r * a)) ** 2 + (y / (0.62 * r / a)) ** 2 + (z / (0.7 * r)) ** 2 <= 1.0
    if cat == "cube":
        return (np.abs(x) <= 0.62 * r) & (np.abs(y) <= 0.62 * r * a) & (np.abs(z) <= 0.62 * r)
    if cat == "cylinder":
        return (x * x + z * z <= (0.55 * r) ** 2) & (np.abs(y) <= 0.7 * r * a)
    if cat == "cone":
        h = 0.78 * r * a
        rad = 0.7 * r * np.clip((h - y) / (2 * h), 0, 1)
        return (np.abs(y) <= h) & (x * x + z * z <= rad * rad)
    if cat == "torus":                       # standing ring, hole axis = z
        major, minor = 0.55 * r, 0.2 * r * a
        q = np.sqrt(x * x + y * y) - major
        return q * q + z * z <= minor * minor
    if cat == "capsule":
        half = 0.42 * r * a
        yy = np.clip(y, -half, half)
        return x * x + (y - yy) ** 2 + z * z <= (0.36 * r) ** 2
    if cat == "pyramid":
        h = 0.72 * r * a
        half = 0.7 * r * np.clip((h - y) / (2 * h), 0, 1)
        return (np.abs(y) <= h) & (np.abs(x) <= half) & (np.abs(z) <= half)
    if cat == "table":
        top_y = 0.5 * r * a
        top = (np.abs(y - top_y) <= 0.09 * r) & (np.abs(x) <= 0.78 * r) & (np.abs(z) <= 0.78 * r)
        lx = 0.62 * r
        legs = (np.abs(np.abs(x) - lx) <= 0.1 * r) & (np.abs(np.abs(z) - lx) <= 0.1 * r) & (y >= -0.6 * r * a) & (y <= top_y)
        return top | legs
    raise ValueError(f"unknown shape {cat}")


def _closeness(occ: np.ndarray, axis: int) -> np.ndarray:
    """Depth-from-camera as 'closeness' in (0,1]; 0 = background.

    axis=2: front camera on +z side -> returns F[j, i]. axis=0: side camera on +x -> S[j, k].
    """
    any_hit = occ.any(axis=axis)
    idx = np.arange(1, G + 1, dtype=np.float32)
    if axis == 2:
        top = (occ * idx[None, None, :]).max(axis=2)          # [i,j]
        img = (top / G).T                                     # -> [j,i]
    else:
        top = (occ * idx[:, None, None]).max(axis=0)          # [j,k]
        img = top / G
        any_hit = any_hit
    out = np.where(any_hit.T if axis == 2 else any_hit, img, 0.0).astype(np.float32)
    return out


def _shade(close: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(close)
    nx, ny, nz = -gx * 6.0, -gy * 6.0, np.ones_like(close)
    n = np.sqrt(nx * nx + ny * ny + nz * nz)
    lam = (0.35 * nx + 0.55 * ny + 0.75 * nz) / n          # light from upper right-front
    shade = np.clip(0.25 + 0.75 * lam, 0, 1)
    return np.where(close > 0, shade, 0.0).astype(np.float32)


def render_views(occ32: np.ndarray) -> np.ndarray:
    f = _closeness(occ32, 2)
    s = _closeness(occ32, 0)
    return np.stack([f, s, _shade(f), _shade(s)]).astype(np.float32)   # [4,32,32]


def downsample_occ(occ32: np.ndarray) -> np.ndarray:
    v = occ32.reshape(R, 2, R, 2, R, 2).mean(axis=(1, 3, 5))
    return (v >= 0.5).astype(np.float32)


@dataclass
class Batch:
    x: np.ndarray            # [B, IN_DIM] model input
    occ: np.ndarray          # [B, R^3]    ground-truth occupancy (16^3, flattened [i,j,k])
    y: np.ndarray            # [B] class index, -1 for the held-out/unlabelled shape
    labeled: np.ndarray      # [B] 1 if labels may be used for supervised loss
    sil: np.ndarray          # [B, 2, R, R] observed silhouettes (front [i,j], side [j? see agent]) at 16^2
    specs: list
    views: np.ndarray        # [B,4,32,32] raw images (for display)

    def __len__(self):
        return self.x.shape[0]


def _silhouettes16(views: np.ndarray) -> np.ndarray:
    """Observed 16x16 silhouettes derived ONLY from the images (usable without labels).

    front[i,j] (transposed from F[j,i]); side[j,k] taken directly from S[j,k]."""
    front = (views[:, 0] > 0).reshape(-1, R, 2, R, 2).max(axis=(2, 4))      # [B, j, i]
    side = (views[:, 1] > 0).reshape(-1, R, 2, R, 2).max(axis=(2, 4))       # [B, j, k]
    return np.stack([front.transpose(0, 2, 1), side], axis=1).astype(np.float32)   # front->[i,j], side->[j,k]


def make_batch(specs: Iterable[Spec], rng: np.random.Generator | None = None, noise: float = 0.0,
               label_mask: Iterable[bool] | None = None) -> Batch:
    specs = list(specs)
    rng = rng or np.random.default_rng(0)
    views, occs, ys = [], [], []
    for sp in specs:
        o = occupancy32(sp)
        views.append(render_views(o))
        occs.append(downsample_occ(o).reshape(-1))
        ys.append(CATEGORIES.index(sp.cat) if sp.cat in CATEGORIES else -1)
    views = np.stack(views)
    occ = np.stack(occs)
    sil = _silhouettes16(views)
    inp = views.copy()
    if noise > 0:
        m = inp[:, :2] > 0
        inp[:, :2] = np.where(m, np.clip(inp[:, :2] + rng.normal(0, noise, inp[:, :2].shape), 0.02, 1), 0)
    y = np.array(ys, dtype=np.int64)
    labeled = (y >= 0).astype(np.float32)
    if label_mask is not None:
        labeled = labeled * np.array(list(label_mask), dtype=np.float32)
    return Batch(inp.reshape(len(specs), -1).astype(np.float32), occ.astype(np.float32), y, labeled, sil, specs, views)


def random_spec(rng: np.random.Generator, cat: str, size_bin: int | None = None, yaw_on: bool = False,
                arm: tuple = ()) -> Spec:
    """size_bin 0 = small, 1 = large, None = any."""
    if size_bin is None:
        size = rng.uniform(0.5, 0.95)
    elif size_bin == 0:
        size = rng.uniform(0.5, 0.72)
    else:
        size = rng.uniform(0.72, 0.95)
    yaw = rng.uniform(0, np.pi) if yaw_on else 0.0
    return Spec(cat=cat, size=float(size), aspect=float(rng.uniform(0.75, 1.3)), yaw=float(yaw), arm=arm)


def uniform_specs(rng, cats, n, yaw_on):
    return [random_spec(rng, cats[i % len(cats)], None, yaw_on) for i in range(n)]


# --------------------------------------------------------------------------- #
# ground-truth analysis helpers shared with the analyst
# --------------------------------------------------------------------------- #
def voxel_iou(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Row-wise IoU of boolean/0-1 arrays [B, N]."""
    p = pred > 0.5
    g = gt > 0.5
    inter = (p & g).sum(1)
    union = (p | g).sum(1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def to_u8(a: np.ndarray) -> bytes:
    return np.clip(np.rint(np.asarray(a) * 255), 0, 255).astype(np.uint8).tobytes()
