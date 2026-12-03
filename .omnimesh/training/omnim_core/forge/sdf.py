"""Signed-distance-field toolkit (numpy) used by the Forge recipes.

Conventions: right-handed, +Y is up (glTF convention), negative distance = inside.
All fields live on one cubic grid of ``res``^3 samples spanning [-extent, extent].
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


# --------------------------------------------------------------------------- grid
class Grid:
    def __init__(self, res: int = 112, extent: float = 1.0):
        self.res = int(res)
        self.extent = float(extent)
        axis = np.linspace(-extent, extent, self.res, dtype=np.float32)
        self.h = float(axis[1] - axis[0])
        self.X, self.Y, self.Z = np.meshgrid(axis, axis, axis, indexing="ij")

    def local(self, pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0), mirror: str = ""):
        """Return local-space coordinates for a primitive at ``pos`` rotated by ``rot`` (radians, XYZ)."""
        x, y, z = self.X, self.Y, self.Z
        if "x" in mirror:
            x = np.abs(x)
        if "z" in mirror:
            z = np.abs(z)
        x = x - np.float32(pos[0])
        y = y - np.float32(pos[1])
        z = z - np.float32(pos[2])
        if any(abs(a) > 1e-9 for a in rot):
            r = _euler_matrix(*rot)  # world = r @ local  ->  local = r.T @ world
            xl = r[0, 0] * x + r[1, 0] * y + r[2, 0] * z
            yl = r[0, 1] * x + r[1, 1] * y + r[2, 1] * z
            zl = r[0, 2] * x + r[1, 2] * y + r[2, 2] * z
            return xl.astype(np.float32), yl.astype(np.float32), zl.astype(np.float32)
        return x, y, z


def _euler_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return mz @ my @ mx


# ------------------------------------------------------------------ primitive SDFs
def sd_sphere(p, r):
    x, y, z = p
    return np.sqrt(x * x + y * y + z * z) - np.float32(r)


def sd_ellipsoid(p, radii):
    x, y, z = p
    rx, ry, rz = (np.float32(v) for v in radii)
    k0 = np.sqrt((x / rx) ** 2 + (y / ry) ** 2 + (z / rz) ** 2)
    k1 = np.sqrt((x / (rx * rx)) ** 2 + (y / (ry * ry)) ** 2 + (z / (rz * rz)) ** 2)
    return np.where(k1 > 1e-8, k0 * (k0 - 1.0) / np.maximum(k1, 1e-8), -min(radii)).astype(np.float32)


def sd_box(p, half, rnd=0.0):
    x, y, z = p
    qx = np.abs(x) - np.float32(half[0] - rnd)
    qy = np.abs(y) - np.float32(half[1] - rnd)
    qz = np.abs(z) - np.float32(half[2] - rnd)
    outside = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
    inside = np.minimum(np.maximum(np.maximum(qx, qy), qz), 0)
    return outside + inside - np.float32(rnd)


def sd_cyl(p, r, hh, rnd=0.0):
    """Cylinder around the Y axis, radius r, half-height hh."""
    x, y, z = p
    d0 = np.sqrt(x * x + z * z) - np.float32(r - rnd)
    d1 = np.abs(y) - np.float32(hh - rnd)
    return np.minimum(np.maximum(d0, d1), 0) + np.sqrt(np.maximum(d0, 0) ** 2 + np.maximum(d1, 0) ** 2) - np.float32(rnd)


def sd_capsule(p, a, b, r):
    x, y, z = p
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    ab = b - a
    denom = float(np.dot(ab, ab)) or 1e-9
    px, py, pz = x - a[0], y - a[1], z - a[2]
    t = np.clip((px * ab[0] + py * ab[1] + pz * ab[2]) / denom, 0.0, 1.0)
    dx, dy, dz = px - t * ab[0], py - t * ab[1], pz - t * ab[2]
    return np.sqrt(dx * dx + dy * dy + dz * dz) - np.float32(r)


def sd_torus(p, big_r, r):
    """Torus around the Y axis."""
    x, y, z = p
    q = np.sqrt(x * x + z * z) - np.float32(big_r)
    return np.sqrt(q * q + y * y) - np.float32(r)


def sd_cone(p, r, hh):
    """Cone around Y: base radius r at y=-hh, apex at y=+hh."""
    x, y, z = p
    rho = np.sqrt(x * x + z * z)
    rr = np.float32(r) * (np.float32(hh) - y) / np.float32(2 * hh)
    c = np.float32(2 * hh / math.hypot(2 * hh, r))
    return np.maximum((rho - rr) * c, np.abs(y) - np.float32(hh))


def sd_lathe(p, profile, rnd=0.0):
    """Solid of revolution around Y. ``profile`` = [(y, radius), ...] with ascending y."""
    x, y, z = p
    ys = np.array([q[0] for q in profile], dtype=np.float32)
    rs = np.array([q[1] for q in profile], dtype=np.float32)
    slope = np.gradient(rs, ys)
    rho = np.sqrt(x * x + z * z)
    r_at = np.interp(y, ys, rs)
    s_at = np.interp(y, ys, slope)
    side = (rho - r_at) / np.sqrt(1.0 + s_at * s_at)
    caps = np.maximum(ys[0] - y, y - ys[-1])
    d = np.maximum(side, caps)
    return (d - np.float32(rnd) * 0).astype(np.float32)


def sd_prism(p, w, h, half_len):
    """Triangular prism (roof): base on y=0 from -w..w, apex (0,h), extruded along Z."""
    x, y, z = p
    n = math.hypot(h, w)
    slab = (np.abs(x) * np.float32(h) + y * np.float32(w) - np.float32(w * h)) / np.float32(n)
    return np.maximum(np.maximum(slab, -y), np.abs(z) - np.float32(half_len))


# ----------------------------------------------------------------------- operators
def smin(a, b, k):
    if k <= 1e-6:
        return np.minimum(a, b)
    hh = np.clip(0.5 + 0.5 * (b - a) / np.float32(k), 0.0, 1.0)
    return (b * (1 - hh) + a * hh - np.float32(k) * hh * (1 - hh)).astype(np.float32)


def smax(a, b, k):
    return -smin(-a, -b, k)


def fbm(grid: Grid, rng: random.Random, cells: int = 4, octaves: int = 3, persistence: float = 0.5) -> np.ndarray:
    """Smooth 3-D noise on the grid, roughly in [-1, 1]."""
    nrng = np.random.default_rng(rng.getrandbits(32))
    total = np.zeros((grid.res,) * 3, dtype=np.float32)
    amp, norm = 1.0, 0.0
    for octave in range(octaves):
        n = max(2, cells * (2 ** octave))
        coarse = nrng.standard_normal((n, n, n)).astype(np.float32)
        total += amp * ndimage.zoom(coarse, grid.res / n, order=3, mode="nearest")[: grid.res, : grid.res, : grid.res]
        norm += amp
        amp *= persistence
    total /= max(norm, 1e-6)
    return np.clip(total / max(float(np.abs(total).max()), 1e-6), -1, 1).astype(np.float32)


# --------------------------------------------------------------------- materials
@dataclass
class Mat:
    name: str
    color: tuple
    pattern: str = "solid"
    scale: float = 1.0
    contrast: float = 0.0
    rough: float = 0.5
    metal: float = 0.0


def _hsv(h, s, v):
    import colorsys
    return colorsys.hsv_to_rgb(h % 1.0, min(max(s, 0), 1), min(max(v, 0), 1))


def random_material(rng: random.Random, kind: str) -> Mat:
    u = rng.uniform
    if kind == "wood":
        return Mat("wood", _hsv(u(0.05, 0.10), u(0.45, 0.75), u(0.25, 0.65)), "wood", u(6, 14), u(0.15, 0.35), u(0.45, 0.8), 0.0)
    if kind == "paint":
        return Mat("paint", _hsv(rng.random(), u(0.3, 0.9), u(0.35, 0.95)), "noise", u(1, 3), u(0.0, 0.08), u(0.3, 0.7), 0.0)
    if kind == "plastic":
        return Mat("plastic", _hsv(rng.random(), u(0.0, 0.85), u(0.15, 0.95)), "solid", 1, 0.0, u(0.2, 0.55), 0.0)
    if kind == "rubber":
        return Mat("rubber", _hsv(rng.random(), u(0.0, 0.2), u(0.05, 0.22)), "speckle", u(10, 20), u(0.05, 0.12), u(0.8, 0.95), 0.0)
    if kind == "metal":
        base = rng.choice([(0.78, 0.78, 0.8), (0.9, 0.62, 0.3), (0.95, 0.8, 0.4), (0.55, 0.57, 0.6), (0.7, 0.42, 0.33)])
        return Mat("metal", base, "noise", u(8, 18), u(0.02, 0.08), u(0.15, 0.5), u(0.85, 1.0))
    if kind == "ceramic":
        return Mat("ceramic", _hsv(rng.random(), u(0.0, 0.7), u(0.6, 1.0)), "noise", u(1, 2), u(0.0, 0.06), u(0.1, 0.35), 0.0)
    if kind == "fabric":
        return Mat("fabric", _hsv(rng.random(), u(0.15, 0.8), u(0.3, 0.9)), rng.choice(["stripes", "checker", "speckle"]), u(6, 16), u(0.08, 0.22), u(0.75, 0.95), 0.0)
    if kind == "leather":
        return Mat("leather", _hsv(u(0.04, 0.11), u(0.4, 0.8), u(0.15, 0.5)), "speckle", u(6, 12), u(0.1, 0.2), u(0.5, 0.75), 0.0)
    if kind == "stone":
        v = u(0.3, 0.65)
        return Mat("stone", _hsv(u(0.05, 0.15), u(0.0, 0.2), v), "noise", u(3, 9), u(0.2, 0.4), u(0.65, 0.95), 0.0)
    if kind == "concrete":
        v = u(0.45, 0.7)
        return Mat("concrete", (v, v, v * 0.97), "speckle", u(6, 14), u(0.12, 0.22), u(0.8, 0.95), 0.0)
    if kind == "brick":
        return Mat("brick", _hsv(u(0.0, 0.05), u(0.5, 0.75), u(0.4, 0.65)), "checker", u(6, 10), u(0.1, 0.2), u(0.8, 0.95), 0.0)
    if kind == "fruit":
        return Mat("fruit", _hsv(rng.choice([0.0, 0.03, 0.08, 0.14, 0.2, 0.28]), u(0.6, 0.95), u(0.55, 0.95)), "noise", u(2, 5), u(0.05, 0.18), u(0.25, 0.5), 0.0)
    if kind == "leaf":
        return Mat("leaf", _hsv(u(0.22, 0.38), u(0.5, 0.85), u(0.25, 0.6)), "noise", u(3, 7), u(0.1, 0.2), u(0.5, 0.8), 0.0)
    if kind == "fur":
        return Mat("fur", _hsv(u(0.04, 0.12), u(0.0, 0.7), u(0.2, 0.9)), "speckle", u(14, 26), u(0.12, 0.25), u(0.85, 1.0), 0.0)
    if kind == "dough":
        return Mat("dough", _hsv(u(0.07, 0.11), u(0.4, 0.7), u(0.6, 0.85)), "noise", u(3, 6), u(0.12, 0.22), u(0.7, 0.9), 0.0)
    if kind == "glossy":
        return Mat("glossy", _hsv(rng.random(), u(0.5, 1.0), u(0.5, 1.0)), "solid", 1, 0.0, u(0.05, 0.18), u(0.0, 0.2))
    raise KeyError(kind)


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ------------------------------------------------------------------------- shape
class Shape:
    """Accumulates primitives into one body field while remembering each part for materials."""

    def __init__(self, grid: Grid, rng: random.Random):
        self.g = grid
        self.rng = rng
        self.parts: list[tuple[np.ndarray, int]] = []
        self.mats: list[Mat] = []
        self.body: np.ndarray | None = None
        self.noise_low: np.ndarray | None = None
        self.noise_high: np.ndarray | None = None

    # materials -----------------------------------------------------------
    def mat(self, kind: str) -> int:
        self.mats.append(random_material(self.rng, kind))
        return len(self.mats) - 1

    # generic add / cut --------------------------------------------------------
    def _field(self, kind, params, pos, rot, mirror):
        p = self.g.local(pos, rot, mirror)
        return {
            "sphere": lambda: sd_sphere(p, *params),
            "ellipsoid": lambda: sd_ellipsoid(p, *params),
            "box": lambda: sd_box(p, params[:3], params[3] if len(params) > 3 else 0.0),
            "cyl": lambda: sd_cyl(p, *params),
            "torus": lambda: sd_torus(p, *params),
            "cone": lambda: sd_cone(p, *params),
            "lathe": lambda: sd_lathe(p, *params),
            "prism": lambda: sd_prism(p, *params),
        }[kind]().astype(np.float32)

    def add(self, kind, params, pos=(0, 0, 0), mat=0, k=0.0, rot=(0, 0, 0), mirror=""):
        f = self._field(kind, params, pos, rot, mirror)
        return self.add_field(f, mat, k)

    def add_field(self, f, mat=0, k=0.0):
        self.parts.append((f, mat))
        self.body = f.copy() if self.body is None else smin(self.body, f, k)
        return f

    def cut(self, kind, params, pos=(0, 0, 0), k=0.0, rot=(0, 0, 0), mirror=""):
        f = self._field(kind, params, pos, rot, mirror)
        self.body = smax(self.body, -f, k)

    def capsule(self, a, b, r, mat=0, k=0.0, mirror=""):
        """Capsule between world points a and b (mirror 'x' / 'z' / 'xz' reflects the segment)."""
        p = self.g.local((0, 0, 0), (0, 0, 0), mirror)
        return self.add_field(sd_capsule(p, a, b, r).astype(np.float32), mat, k)

    def cut_capsule(self, a, b, r, k=0.0, mirror=""):
        p = self.g.local((0, 0, 0), (0, 0, 0), mirror)
        self.body = smax(self.body, -sd_capsule(p, a, b, r).astype(np.float32), k)

    def intersect(self, kind, params, pos=(0, 0, 0), rot=(0, 0, 0)):
        self.body = np.maximum(self.body, self._field(kind, params, pos, rot, ""))

    def displace(self, noise, amp):
        self.body = self.body + np.float32(amp) * noise

    def noise(self, cells=3, octaves=3):
        return fbm(self.g, self.rng, cells, octaves)
