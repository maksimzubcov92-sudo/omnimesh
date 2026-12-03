"""OMNIMESH Relief Preview — training-free photo -> textured 3D mesh.

This is NOT the neural OMNIMESH Core. It is a classical geometric heuristic that
works without trained weights, a GPU or PyTorch (only numpy, scipy, OpenCV and
Pillow):

1. cut the object out of the photo (alpha channel if present, otherwise GrabCut),
2. inflate the silhouette into a closed "pillow" volume using the distance
   transform (thickness grows toward the silhouette centre),
3. texture the front with the photo; the back reuses the same projection.

It cannot see the hidden side of the object, so the result is a stylised
relief/bust, not a faithful reconstruction. The pipeline always labels the output
accordingly.
"""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

ENGINE_ID = "omnim-relief-preview"
ENGINE_NAME = "OMNIMESH Relief Preview"
MAX_SIDE = 512  # working resolution for segmentation / texture
GRID_COLUMNS = 128  # mesh resolution along the longer side


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
def _largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return mask
    sizes = ndimage.sum(mask, labels, index=np.arange(1, count + 1))
    return labels == (1 + int(np.argmax(sizes)))


def _fill_small_holes(mask: np.ndarray, max_fraction: float = 0.012) -> np.ndarray:
    """Fill segmentation noise holes but keep real through-holes (mug handle, ring...)."""
    holes = ndimage.binary_fill_holes(mask) & ~mask
    labels, count = ndimage.label(holes)
    if count == 0:
        return mask
    sizes = ndimage.sum(holes, labels, index=np.arange(1, count + 1))
    limit = max_fraction * max(int(mask.sum()), 1)
    small = np.isin(labels, 1 + np.nonzero(sizes <= limit)[0])
    return mask | small


def segment_foreground(rgb: np.ndarray, alpha: np.ndarray | None) -> tuple[np.ndarray, str]:
    """Return (bool mask, method). rgb is HxWx3 uint8."""
    h, w = rgb.shape[:2]
    if alpha is not None and alpha.min() < 250 and (alpha > 8).mean() > 0.01:
        mask = alpha > 127
        method = "alpha_channel"
    else:
        # Initial guess from colour distance to the border, then GrabCut refinement.
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(np.float32)
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(rgb.astype(np.float32) - bg[None, None, :], axis=2)
        thr = max(22.0, float(border.std(axis=0).mean()) * 2.5)
        guess = dist > thr
        guess = ndimage.binary_opening(guess, iterations=2)
        gm = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
        gm[guess] = cv2.GC_PR_FGD
        m = max(2, int(0.02 * min(h, w)))
        gm[:m, :], gm[-m:, :], gm[:, :m], gm[:, -m:] = (cv2.GC_BGD,) * 4
        core = ndimage.binary_erosion(guess, iterations=max(2, int(0.04 * min(h, w))))
        gm[core] = cv2.GC_FGD
        method = "color_distance"
        if guess.mean() > 0.005:
            try:
                bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
                cv2.grabCut(np.ascontiguousarray(rgb[..., ::-1]), gm, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
                mask = (gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)
                method = "grabcut"
            except cv2.error:
                mask = guess
        else:
            mask = guess
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_closing(mask, iterations=2)
    mask = _largest_component(mask)
    mask = _fill_small_holes(mask)
    if mask.mean() < 0.01:
        raise ValueError("Не удалось выделить объект на фото: попробуй снимок с однородным фоном или PNG с прозрачностью.")
    return mask, method


# --------------------------------------------------------------------------- #
# Mesh construction
# --------------------------------------------------------------------------- #
def _remove_pinch_cells(cells: np.ndarray) -> np.ndarray:
    """Drop cells until no corner is shared only diagonally (keeps the mesh 2-manifold)."""
    cells = np.pad(cells, 1).copy()
    for _ in range(50):
        a, b, c, d = cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]
        pinch = (a & d & ~b & ~c) | (b & c & ~a & ~d)
        if not pinch.any():
            break
        py, px = np.nonzero(pinch)
        # remove the lower-right cell of each pinched corner (a or b side deterministic)
        cells[py + 1, px + 1] = False
        cells[py + 1, px] = cells[py + 1, px] & ~(cells[py, px + 1] & ~cells[py, px])
    cells = _largest_component(cells)
    return cells[1:-1, 1:-1]


def build_relief_mesh(mask: np.ndarray, depth_ratio: float = 0.32) -> dict[str, np.ndarray]:
    """Closed (watertight) pillow mesh from a boolean silhouette.

    Returns vertices (N,3) in object units (longest side = 1, y up),
    uv (N,2), faces (M,3) int.
    """
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = mask[y0:y1, x0:x1]
    ch, cw = crop.shape
    scale = GRID_COLUMNS / max(ch, cw)
    gh, gw = max(4, int(round(ch * scale))), max(4, int(round(cw * scale)))
    cells = cv2.resize(crop.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_AREA) > 0
    cells = _largest_component(ndimage.binary_closing(np.pad(cells, 1), iterations=1))
    cells = _fill_small_holes(cells)
    for _ in range(20):  # prune slivers: cells with no interior corner would collapse front onto back
        cells = _remove_pinch_cells(cells)
        pc = np.pad(cells, 1)
        tc = pc[:-1, :-1].astype(int) + pc[:-1, 1:] + pc[1:, :-1] + pc[1:, 1:]
        interior_c = tc == 4
        has_interior = interior_c[:-1, :-1] | interior_c[:-1, 1:] | interior_c[1:, :-1] | interior_c[1:, 1:]
        sliver = cells & ~has_interior
        if not sliver.any():
            break
        cells = cells & ~sliver
    gh, gw = cells.shape

    # corner grid is (gh+1) x (gw+1); a corner touches up to 4 cells
    padded = np.pad(cells, 1)
    touch = (padded[:-1, :-1].astype(int) + padded[:-1, 1:] + padded[1:, :-1] + padded[1:, 1:])
    corner_used = touch > 0
    corner_interior = touch == 4

    dist = ndimage.distance_transform_edt(corner_interior)
    peak = max(float(dist.max()), 1.0)
    profile = np.sqrt(np.clip(1.0 - (1.0 - np.minimum(dist / peak, 1.0)) ** 2, 0.0, 1.0))
    profile = ndimage.gaussian_filter(profile, 1.0)
    profile[~corner_interior] = 0.0  # boundary corners are shared by front & back -> watertight

    longest = float(max(gh, gw))
    half_depth = depth_ratio * min(gh, gw) / longest * 0.5 + 1e-6
    z = profile * half_depth

    idx_front = -np.ones(corner_used.shape, int)
    idx_front[corner_used] = np.arange(int(corner_used.sum()))
    nf = int(corner_used.sum())
    idx_back = idx_front.copy()
    inner = corner_interior & (z > 1e-9)
    idx_back[inner] = nf + np.arange(int(inner.sum()))

    cy, cx = np.nonzero(corner_used)
    fx = (cx - (gw) / 2.0) / longest
    fy = -(cy - (gh) / 2.0) / longest
    front = np.stack([fx, fy, z[corner_used]], axis=1)
    by, bx = np.nonzero(inner)
    back = np.stack([(bx - gw / 2.0) / longest, -(by - gh / 2.0) / longest, -z[inner] * 0.9], axis=1)
    vertices = np.concatenate([front, back]).astype(np.float32)

    # UV: map the grid back onto the cropped photo region (normalised full image coords)
    H, W = mask.shape

    def to_uv(gx, gy):
        # grid padded by 1 cell: cell index c in [1..g-2] corresponds to crop pixel (c-1)/(g-2)*size
        px = x0 + np.clip((gx - 1) / max(gw - 2, 1), 0, 1) * cw
        py = y0 + np.clip((gy - 1) / max(gh - 2, 1), 0, 1) * ch
        return np.stack([px / W, 1.0 - py / H], axis=1)

    uv = np.concatenate([to_uv(cx, cy), to_uv(bx, by)]).astype(np.float32)

    cyc, cxc = np.nonzero(cells)  # cell (r, c) uses corners (r..r+1, c..c+1)
    a, b = (cyc, cxc), (cyc, cxc + 1)
    c_, d_ = (cyc + 1, cxc), (cyc + 1, cxc + 1)
    fa, fb, fc, fd = idx_front[a], idx_front[b], idx_front[c_], idx_front[d_]
    ba, bb, bc, bd = idx_back[a], idx_back[b], idx_back[c_], idx_back[d_]
    # Choose the diagonal so each triangle owns an interior corner (otherwise the front and
    # back triangle would collapse onto the same three boundary vertices).
    ad = (corner_interior[a] | corner_interior[d_])
    st = lambda *cols: np.stack(cols, 1)
    # image y grows downward; with fy = -y the front normal must face +z.
    faces = [
        st(fa, fc, fd)[ad], st(fa, fd, fb)[ad], st(fa, fc, fb)[~ad], st(fb, fc, fd)[~ad],
        st(ba, bd, bc)[ad], st(ba, bb, bd)[ad], st(ba, bb, bc)[~ad], st(bb, bd, bc)[~ad],
    ]
    f = np.concatenate(faces).astype(np.uint32)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return {"vertices": vertices, "uv": uv, "faces": f}


# --------------------------------------------------------------------------- #
# GLB writer (no trimesh dependency)
# --------------------------------------------------------------------------- #
def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.maximum(ln, 1e-12)).astype(np.float32)


def write_glb(path: Path, vertices: np.ndarray, uv: np.ndarray, faces: np.ndarray, texture_png: bytes) -> None:
    normals = _vertex_normals(vertices, faces.astype(np.int64))
    pos = vertices.astype("<f4").tobytes()
    nor = normals.astype("<f4").tobytes()
    tex = uv.astype("<f4").tobytes()
    idx = faces.astype("<u4").reshape(-1).tobytes()

    chunks: list[bytes] = []
    views: list[dict[str, Any]] = []
    offset = 0
    for data, target in ((pos, 34962), (nor, 34962), (tex, 34962), (idx, 34963), (texture_png, None)):
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), **({"target": target} if target else {})})
        pad = (-len(data)) % 4
        chunks.append(data + b"\0" * pad)
        offset += len(data) + pad
    binary = b"".join(chunks)
    vmin, vmax = vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()
    gltf = {
        "asset": {"version": "2.0", "generator": ENGINE_NAME},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "relief_preview"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0, "mode": 4}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.9}}],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": 4, "mimeType": "image/png"}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(vertices), "type": "VEC3", "min": vmin, "max": vmax},
            {"bufferView": 1, "componentType": 5126, "count": len(vertices), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(vertices), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": int(faces.size), "type": "SCALAR"},
        ],
        "bufferViews": views, "buffers": [{"byteLength": len(binary)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<I4s", len(js), b"JSON") + js
        + struct.pack("<I4s", len(binary), b"BIN\0") + binary
    )


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def run_relief(image_path: Path, output_dir: Path) -> tuple[Path, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as src:
        img = ImageOps.exif_transpose(src).convert("RGBA")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    arr = np.asarray(img)
    rgb, alpha = np.ascontiguousarray(arr[..., :3]), arr[..., 3]

    mask, method = segment_foreground(rgb, alpha)
    mesh = build_relief_mesh(mask)

    # Texture: fill background pixels with nearby object colour so edges do not bleed.
    inpaint_mask = (~ndimage.binary_dilation(mask, iterations=2)).astype(np.uint8) * 255
    bgr = cv2.inpaint(np.ascontiguousarray(rgb[..., ::-1]), inpaint_mask, 3, cv2.INPAINT_TELEA) if inpaint_mask.any() else rgb[..., ::-1]
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(bgr[..., ::-1])).save(buf, "PNG")
    out = output_dir / "relief_preview.glb"
    write_glb(out, mesh["vertices"], mesh["uv"], mesh["faces"], buf.getvalue())
    Image.fromarray((mask * 255).astype(np.uint8)).save(output_dir / "silhouette.png")
    info = {
        "engine": ENGINE_NAME,
        "engine_id": ENGINE_ID,
        "is_neural_network": False,
        "segmentation": method,
        "foreground_fraction": round(float(mask.mean()), 4),
        "vertices": int(len(mesh["vertices"])),
        "faces": int(len(mesh["faces"])),
        "limitations": [
            "Эвристический рельеф по силуэту, а не нейросетевая реконструкция.",
            "Скрытая сторона объекта не восстанавливается: тыл — зеркальная проекция фото.",
            "Используется только первое фото; остальные ракурсы игнорируются.",
        ],
    }
    return out, info
