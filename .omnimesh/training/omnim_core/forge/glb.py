"""Minimal dependency-free GLB (glTF 2.0 binary) writer with per-material primitives + COLOR_0."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np


def _pad(data: bytes, pad: bytes) -> bytes:
    return data + pad * ((4 - len(data) % 4) % 4)


def write_glb(path: Path, mesh, name: str = "forge") -> None:
    verts = np.ascontiguousarray(mesh.vertices, dtype="<f4")
    norms = np.ascontiguousarray(mesh.normals, dtype="<f4")
    cols = np.ascontiguousarray(mesh.colors, dtype=np.uint8)
    chunks: list[bytes] = []
    views: list[dict] = []
    accessors: list[dict] = []

    def add_view(blob: bytes, target: int | None) -> int:
        offset = sum(len(c) for c in chunks)
        chunks.append(_pad(blob, b"\x00"))
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(blob)}
        if target:
            view["target"] = target
        views.append(view)
        return len(views) - 1

    pos_acc = len(accessors)
    accessors.append({"bufferView": add_view(verts.tobytes(), 34962), "componentType": 5126, "count": len(verts), "type": "VEC3",
                      "min": [float(v) for v in verts.min(axis=0)], "max": [float(v) for v in verts.max(axis=0)]})
    nrm_acc = len(accessors)
    accessors.append({"bufferView": add_view(norms.tobytes(), 34962), "componentType": 5126, "count": len(norms), "type": "VEC3"})
    col_acc = len(accessors)
    accessors.append({"bufferView": add_view(cols.tobytes(), 34962), "componentType": 5121, "normalized": True, "count": len(cols), "type": "VEC4"})

    primitives, materials = [], []
    for index, mat in enumerate(mesh.materials):
        sel = mesh.face_material == index
        if not sel.any():
            continue
        idx = np.ascontiguousarray(mesh.faces[sel].reshape(-1), dtype="<u4")
        idx_acc = len(accessors)
        accessors.append({"bufferView": add_view(idx.tobytes(), 34963), "componentType": 5125, "count": int(len(idx)), "type": "SCALAR"})
        materials.append({
            "name": f"{mat.name}_{index}",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": float(mat.metal), "roughnessFactor": float(mat.rough)},
        })
        primitives.append({"attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "COLOR_0": col_acc}, "indices": idx_acc, "material": len(materials) - 1, "mode": 4})

    blob = b"".join(chunks)
    doc = {
        "asset": {"version": "2.0", "generator": "OMNIMESH Forge"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": primitives}], "materials": materials,
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
    }
    json_bytes = _pad(json.dumps(doc, separators=(",", ":")).encode("utf-8"), b" ")
    total = 12 + 8 + len(json_bytes) + 8 + len(blob)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes)
        fh.write(struct.pack("<I4s", len(blob), b"BIN\x00") + blob)
    tmp.replace(path)


def read_glb_json(path: Path) -> dict:
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or length != len(data):
        raise ValueError("not a valid GLB")
    size, kind = struct.unpack_from("<I4s", data, 12)
    if kind != b"JSON":
        raise ValueError("first chunk is not JSON")
    return json.loads(data[20:20 + size])
