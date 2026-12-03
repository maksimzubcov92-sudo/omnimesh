"""SDF -> watertight triangle mesh with per-vertex PBR colour, plus mesh sanity checks."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage import measure

from .sdf import Shape, srgb_to_linear


@dataclass
class ForgeMesh:
    vertices: np.ndarray      # (N,3) float32, Y-up, max extent 1.8, centred
    faces: np.ndarray         # (M,3) int32, counter-clockwise (outward normals)
    normals: np.ndarray       # (N,3) float32
    colors: np.ndarray        # (N,4) uint8, linear-space base colour per glTF spec
    face_material: np.ndarray # (M,) int32
    materials: list           # list[Mat]


def _clean_volume(vol: np.ndarray, h: float) -> np.ndarray:
    """Close the border, drop floating islands, fill enclosed voids -> one solid component."""
    vol = vol.copy()
    border = np.float32(max(4 * h, 0.05))
    for axis in range(3):
        sl_lo = [slice(None)] * 3
        sl_hi = [slice(None)] * 3
        sl_lo[axis], sl_hi[axis] = 0, -1
        vol[tuple(sl_lo)] = np.maximum(vol[tuple(sl_lo)], border)
        vol[tuple(sl_hi)] = np.maximum(vol[tuple(sl_hi)], border)
    inside = vol < 0
    labels, count = ndimage.label(inside)
    if count == 0:
        raise ValueError("empty shape")
    if count > 1:
        sizes = np.bincount(labels.ravel())[1:]
        keep = int(np.argmax(sizes)) + 1
        vol[inside & (labels != keep)] = np.float32(h * 0.5)
    outside = vol >= 0
    labels, count = ndimage.label(outside)
    if count > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        main = int(np.argmax(sizes))
        vol[outside & (labels != main)] = np.float32(-h * 0.5)
    return vol


def _vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(vertices, dtype=np.float64)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], fn)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return (normals / np.maximum(length, 1e-12)).astype(np.float32)


def _pattern(shape: Shape, mat, pts: np.ndarray, n_low: np.ndarray, n_high: np.ndarray) -> np.ndarray:
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    s = mat.scale
    if mat.pattern == "wood":
        rings = np.sin((np.sqrt(x * x + z * z) * s * 2.2 + n_low * 2.0) * math.pi)
        return 0.6 * rings + 0.4 * n_high
    if mat.pattern == "stripes":
        return np.sign(np.sin(x * s * 2.5 + 0.3 * n_low)) * 0.5 + 0.3 * n_high
    if mat.pattern == "checker":
        return (np.sign(np.sin(x * s * 1.5)) * np.sign(np.sin(y * s * 1.5)) * np.sign(np.sin(z * s * 1.5))) * 0.5 + 0.3 * n_high
    if mat.pattern == "speckle":
        return n_high
    if mat.pattern == "noise":
        return 0.7 * n_low + 0.3 * n_high
    return np.zeros_like(x)


def extract(shape: Shape, material_index_for_unowned: int = 0, scale_jitter: bool = True) -> ForgeMesh:
    g = shape.g
    vol = _clean_volume(shape.body, g.h)
    verts, faces, _, _ = measure.marching_cubes(vol, 0.0, spacing=(g.h, g.h, g.h))
    verts = verts.astype(np.float32) - np.float32(g.extent)
    faces = faces.astype(np.int32)

    # Per-vertex material = nearest part; colour = material colour modulated by a procedural pattern.
    coords = ((verts + g.extent) / g.h).T
    part_d = np.stack([ndimage.map_coordinates(f, coords, order=1, mode="nearest") for f, _ in shape.parts])
    owner = np.argmin(part_d, axis=0)
    vert_mat = np.array([shape.parts[i][1] for i in owner], dtype=np.int32)

    if shape.noise_low is None:
        shape.noise_low = shape.noise(cells=3, octaves=3)
        shape.noise_high = shape.noise(cells=max(6, g.res // 5), octaves=1)
    n_low = ndimage.map_coordinates(shape.noise_low, coords, order=1, mode="nearest")
    n_high = ndimage.map_coordinates(shape.noise_high, coords, order=1, mode="nearest")

    rgb = np.zeros((len(verts), 3), dtype=np.float32)
    for index, mat in enumerate(shape.mats):
        mask = vert_mat == index
        if not mask.any():
            continue
        pat = _pattern(shape, mat, verts[mask], n_low[mask], n_high[mask])
        rgb[mask] = np.clip(np.asarray(mat.color, dtype=np.float32)[None, :] * (1.0 + mat.contrast * pat[:, None]), 0.01, 1.0)
    linear = srgb_to_linear(rgb)
    colors = np.concatenate([np.clip(linear * 255.0 + 0.5, 0, 255), np.full((len(verts), 1), 255.0)], axis=1).astype(np.uint8)

    m0, m1, m2 = vert_mat[faces[:, 0]], vert_mat[faces[:, 1]], vert_mat[faces[:, 2]]
    face_mat = np.where((m0 == m1) | (m0 == m2), m0, np.where(m1 == m2, m1, m0)).astype(np.int32)

    # Per-object proportion jitter, then centre and normalise to max extent 1.8.
    if scale_jitter:
        verts = verts * np.array([shape.rng.uniform(0.85, 1.18), shape.rng.uniform(0.85, 1.18), shape.rng.uniform(0.85, 1.18)], dtype=np.float32)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    verts = (verts - (lo + hi) / 2) * np.float32(1.8 / float((hi - lo).max()))
    normals = _vertex_normals(verts, faces)
    return ForgeMesh(verts.astype(np.float32), faces, normals, colors, face_mat, shape.mats)


# ------------------------------------------------------------------------ checks
def mesh_report(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Closed-manifold diagnostics without third-party mesh libraries."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = directed[:, 0].astype(np.int64) * (len(vertices) + 1) + directed[:, 1]
    rev = directed[:, 1].astype(np.int64) * (len(vertices) + 1) + directed[:, 0]
    consistent = bool(len(np.unique(key)) == len(key)) and bool(np.isin(rev, key).all())
    tri = vertices[faces].astype(np.float64)
    volume = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    # connected components via union-find over faces
    parent = np.arange(len(vertices))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b, c in faces:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    used = np.unique(faces)
    components = len({find(v) for v in used})
    return {
        "vertices": int(len(vertices)), "faces": int(len(faces)),
        "watertight": bool((counts == 2).all()), "winding_consistent": consistent,
        "volume": volume, "degenerate_faces": int((area2 < 1e-12).sum()), "components": int(components),
        "extent": [float(v) for v in (vertices.max(axis=0) - vertices.min(axis=0))],
    }


def mesh_ok(report: dict) -> tuple[bool, str]:
    if not report["watertight"] or not report["winding_consistent"]:
        return False, "not watertight / inconsistent winding"
    if report["volume"] <= 1e-3:
        return False, "non-positive volume"
    if report["components"] != 1:
        return False, f"{report['components']} components"
    if report["faces"] < 1500:
        return False, "too few faces"
    if report["faces"] > 400_000:
        return False, "too many faces"
    if report["degenerate_faces"] > 0.004 * report["faces"]:
        return False, "degenerate faces"
    return True, "ok"
