from __future__ import annotations

import numpy as np
import trimesh
from PIL import Image


def _rasterize_uv(uv: np.ndarray, faces: np.ndarray, values: np.ndarray, size: int, channels: int) -> np.ndarray:
    texture = np.zeros((size, size, channels), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)
    for tri in faces:
        tri_uv = uv[tri]
        pts = np.column_stack((tri_uv[:, 0] * (size - 1), (1.0 - tri_uv[:, 1]) * (size - 1)))
        min_x = max(0, int(np.floor(pts[:, 0].min())))
        max_x = min(size - 1, int(np.ceil(pts[:, 0].max())))
        min_y = max(0, int(np.floor(pts[:, 1].min())))
        max_y = min(size - 1, int(np.ceil(pts[:, 1].max())))
        if min_x > max_x or min_y > max_y:
            continue
        x, y = np.meshgrid(np.arange(min_x, max_x + 1), np.arange(min_y, max_y + 1))
        p0, p1, p2 = pts
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-9:
            continue
        w0 = ((p1[1] - p2[1]) * (x - p2[0]) + (p2[0] - p1[0]) * (y - p2[1])) / denom
        w1 = ((p2[1] - p0[1]) * (x - p2[0]) + (p0[0] - p2[0]) * (y - p2[1])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        tri_values = values[tri]
        interpolated = (
            w0[..., None] * tri_values[0]
            + w1[..., None] * tri_values[1]
            + w2[..., None] * tri_values[2]
        )
        region = texture[min_y:max_y + 1, min_x:max_x + 1]
        region_mask = mask[min_y:max_y + 1, min_x:max_x + 1]
        region[inside] = interpolated[inside]
        region_mask[inside] = True
    if mask.any():
        # Fill small UV gutter pixels from nearest covered texel (no model hallucination).
        try:
            from scipy.ndimage import distance_transform_edt
            indices = distance_transform_edt(~mask, return_distances=False, return_indices=True)
            texture[~mask] = texture[indices[0][~mask], indices[1][~mask]]
        except Exception:
            pass
    return np.clip(texture, 0.0, 1.0)



def _geometric_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    points = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    normals = np.zeros_like(points)
    tri = points[triangles]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for corner in range(3):
        np.add.at(normals, triangles[:, corner], face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return (normals / np.maximum(lengths, 1e-12)).astype(np.float32)


def world_normals_to_tangent_space(
    vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray, predicted_normals: np.ndarray
) -> np.ndarray:
    """Convert predicted object/world-space vertex normals into tangent space.

    Tangents are accumulated from UV gradients and orthogonalized against
    geometric vertex normals. Degenerate UV triangles are ignored.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    uv = np.asarray(uv, dtype=np.float64)
    predicted = np.asarray(predicted_normals, dtype=np.float64)
    if len(vertices) != len(uv) or len(vertices) != len(predicted):
        raise ValueError("vertices, UV coordinates and predicted normals must have equal length")
    geometric = _geometric_vertex_normals(vertices, faces).astype(np.float64)
    tangent_sum = np.zeros_like(vertices)
    bitangent_sum = np.zeros_like(vertices)
    for face in faces:
        p = vertices[face]
        t = uv[face]
        edge1, edge2 = p[1] - p[0], p[2] - p[0]
        duv1, duv2 = t[1] - t[0], t[2] - t[0]
        determinant = duv1[0] * duv2[1] - duv1[1] * duv2[0]
        if abs(determinant) < 1e-12:
            continue
        reciprocal = 1.0 / determinant
        tangent = (edge1 * duv2[1] - edge2 * duv1[1]) * reciprocal
        bitangent = (edge2 * duv1[0] - edge1 * duv2[0]) * reciprocal
        area = np.linalg.norm(np.cross(edge1, edge2))
        for vertex_id in face:
            tangent_sum[vertex_id] += tangent * area
            bitangent_sum[vertex_id] += bitangent * area
    tangent = tangent_sum - geometric * np.sum(geometric * tangent_sum, axis=1, keepdims=True)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    handedness = np.where(np.sum(np.cross(geometric, tangent) * bitangent_sum, axis=1, keepdims=True) < 0, -1.0, 1.0)
    bitangent = np.cross(geometric, tangent) * handedness
    predicted /= np.maximum(np.linalg.norm(predicted, axis=1, keepdims=True), 1e-12)
    tangent_normals = np.column_stack((
        np.sum(predicted * tangent, axis=1),
        np.sum(predicted * bitangent, axis=1),
        np.sum(predicted * geometric, axis=1),
    ))
    tangent_normals /= np.maximum(np.linalg.norm(tangent_normals, axis=1, keepdims=True), 1e-12)
    return np.clip(tangent_normals * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)

def unwrap_and_bake_vertex_pbr(
    mesh: trimesh.Trimesh,
    roughness: np.ndarray | None = None,
    metallic: np.ndarray | None = None,
    predicted_normals: np.ndarray | None = None,
    texture_size: int = 1024,
) -> tuple[trimesh.Trimesh, str]:
    import xatlas  # optional, installed in texture-ready training environments

    colors = np.asarray(mesh.visual.vertex_colors, dtype=np.float32)
    if colors.shape[0] != len(mesh.vertices):
        colors = np.tile(np.array([[180, 180, 180, 255]], dtype=np.float32), (len(mesh.vertices), 1))
    rgba = colors[:, :4] / 255.0
    if roughness is None or len(roughness) != len(mesh.vertices):
        roughness = np.full((len(mesh.vertices),), 0.65, dtype=np.float32)
    if metallic is None or len(metallic) != len(mesh.vertices):
        metallic = np.zeros((len(mesh.vertices),), dtype=np.float32)

    vmapping, indices, uvs = xatlas.parametrize(
        np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.uint32)
    )
    vmapping = np.asarray(vmapping, dtype=np.int64)
    faces = np.asarray(indices, dtype=np.int64)
    uv = np.asarray(uvs, dtype=np.float32)
    base_map = _rasterize_uv(uv, faces, rgba[vmapping], texture_size, 4)
    rough_map = _rasterize_uv(uv, faces, np.asarray(roughness, dtype=np.float32)[vmapping, None], texture_size, 1)
    metal_map = _rasterize_uv(uv, faces, np.asarray(metallic, dtype=np.float32)[vmapping, None], texture_size, 1)
    mr = np.zeros((texture_size, texture_size, 3), dtype=np.uint8)
    mr[..., 1] = np.clip(rough_map[..., 0] * 255, 0, 255).astype(np.uint8)
    mr[..., 2] = np.clip(metal_map[..., 0] * 255, 0, 255).astype(np.uint8)

    base_image = Image.fromarray(np.clip(base_map * 255, 0, 255).astype(np.uint8), mode="RGBA")
    mr_image = Image.fromarray(mr, mode="RGB")
    normal_image = None
    if predicted_normals is not None and len(predicted_normals) == len(mesh.vertices):
        tangent_normals = world_normals_to_tangent_space(
            np.asarray(mesh.vertices)[vmapping], faces, uv, np.asarray(predicted_normals)[vmapping]
        )
        normal_map = _rasterize_uv(uv, faces, tangent_normals, texture_size, 3)
        normal_image = Image.fromarray(np.clip(normal_map * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    unwrapped = trimesh.Trimesh(vertices=np.asarray(mesh.vertices)[vmapping], faces=faces, process=False)
    material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[255, 255, 255, 255],
        baseColorTexture=base_image,
        metallicFactor=1.0,
        roughnessFactor=1.0,
        metallicRoughnessTexture=mr_image,
        normalTexture=normal_image,
        alphaMode="BLEND",
    )
    unwrapped.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    baked_maps = "baseColor + metallicRoughness" + (" + tangent-space normal" if normal_image is not None else "")
    return unwrapped, f"xatlas UV unwrap + {texture_size}x{texture_size} {baked_maps} textures baked"
