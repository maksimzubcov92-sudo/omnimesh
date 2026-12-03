from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="scene", process=True)
    mesh = loaded.to_geometry() if isinstance(loaded, trimesh.Scene) else loaded
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"Unsupported mesh object returned by trimesh: {type(mesh).__name__}")
    mesh.remove_unreferenced_vertices()
    mesh.process(validate=True)
    if len(mesh.vertices) < 4 or len(mesh.faces) < 4:
        raise ValueError("Mesh has too few vertices/faces")
    if not np.isfinite(mesh.vertices).all() or not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError("Mesh must be finite, watertight and winding-consistent")
    degenerate = np.asarray(mesh.nondegenerate_faces(), dtype=bool)
    if len(degenerate) and float((~degenerate).mean()) > 0.005:
        raise ValueError("More than 0.5% of faces are degenerate")
    if len(mesh.faces) > 2_000_000:
        raise ValueError("Mesh exceeds 2 million triangles; clean/decimate it before training")
    extents = np.asarray(mesh.bounds[1] - mesh.bounds[0], dtype=np.float64)
    if not np.isfinite(extents).all() or float(extents.max()) <= 1e-8:
        raise ValueError("Mesh has invalid or near-zero dimensions")
    return mesh


def _sample_texture(texture: Any, uv: np.ndarray, channels: int) -> np.ndarray | None:
    if texture is None or uv is None:
        return None
    try:
        image = np.asarray(texture.convert("RGBA"), dtype=np.float32) / 255.0
        if image.ndim != 3 or image.shape[-1] < channels or len(uv) == 0:
            return None
        coords = np.clip(np.asarray(uv, dtype=np.float32), 0.0, 1.0)
        x = np.rint(coords[:, 0] * (image.shape[1] - 1)).astype(np.int64)
        y = np.rint((1.0 - coords[:, 1]) * (image.shape[0] - 1)).astype(np.int64)
        return image[y, x, :channels]
    except Exception:
        return None


def _vertex_rgba(mesh: trimesh.Trimesh) -> tuple[np.ndarray, bool]:
    """Extract vertex colour from authored vertex colours, glTF base-color texture or factor."""
    visual = mesh.visual
    try:
        if getattr(visual, "kind", None) == "vertex":
            colors = np.asarray(visual.vertex_colors)
            if colors.shape[0] == len(mesh.vertices) and colors.shape[1] >= 3:
                if colors.shape[1] == 3:
                    colors = np.column_stack((colors, np.full(len(colors), 255, dtype=np.uint8)))
                return np.clip(colors[:, :4], 0, 255).astype(np.uint8), True
    except Exception:
        pass

    material = getattr(visual, "material", None)
    uv = getattr(visual, "uv", None)
    if uv is not None and len(uv) == len(mesh.vertices):
        texture = getattr(material, "baseColorTexture", None)
        sampled = _sample_texture(texture, np.asarray(uv), 4)
        if sampled is not None:
            factor = getattr(material, "baseColorFactor", None)
            if factor is not None:
                f = np.asarray(factor, dtype=np.float32).reshape(-1)[:4] / 255.0
                if len(f) == 4:
                    sampled *= f[None, :]
            return np.clip(sampled * 255.0, 0, 255).astype(np.uint8), True

    factor = getattr(material, "baseColorFactor", None)
    if factor is not None:
        values = np.asarray(factor, dtype=np.float32).reshape(-1)
        if len(values) >= 3:
            if np.nanmax(values[:3]) > 1.0:
                values = values / 255.0
            if len(values) < 4:
                values = np.append(values[:3], 1.0)
            rgba = np.tile(np.clip(values[:4] * 255.0, 0, 255).astype(np.uint8), (len(mesh.vertices), 1))
            return rgba, True

    # Some vertex visuals expose colours through a generic conversion API.
    try:
        if getattr(visual, "defined", False):
            converted = visual.to_color()
            colors = np.asarray(converted.vertex_colors)
            if colors.shape[0] == len(mesh.vertices) and colors.shape[1] >= 3:
                if colors.shape[1] == 3:
                    colors = np.column_stack((colors, np.full(len(colors), 255, dtype=np.uint8)))
                return np.clip(colors[:, :4], 0, 255).astype(np.uint8), True
    except Exception:
        pass
    return np.tile(np.array([[180, 180, 180, 255]], dtype=np.uint8), (len(mesh.vertices), 1)), False


def _vertex_material_channel(mesh: trimesh.Trimesh, name: str, default: float) -> tuple[np.ndarray, bool]:
    """Extract per-vertex roughness/metallic from glTF factors or MR texture."""
    material = getattr(mesh.visual, "material", None)
    factor_name = "roughnessFactor" if name == "roughness" else "metallicFactor"
    factor = getattr(material, factor_name, None)
    if factor is None:
        factor = getattr(material, name, None)
    factor_value = float(np.clip(float(factor), 0.0, 1.0)) if factor is not None and np.isscalar(factor) else float(default)
    uv = getattr(mesh.visual, "uv", None)
    texture = getattr(material, "metallicRoughnessTexture", None)
    if uv is not None and len(uv) == len(mesh.vertices) and texture is not None:
        sampled = _sample_texture(texture, np.asarray(uv), 3)
        if sampled is not None:
            channel = 1 if name == "roughness" else 2
            return np.clip(sampled[:, channel] * factor_value, 0.0, 1.0).astype(np.float32), True
    if factor is not None and np.isscalar(factor):
        return np.full((len(mesh.vertices),), factor_value, dtype=np.float32), True
    return np.full((len(mesh.vertices),), factor_value, dtype=np.float32), False


def _material_scalar(mesh: trimesh.Trimesh, name: str, default: float) -> tuple[float, bool]:
    values, valid = _vertex_material_channel(mesh, name, default)
    if not valid or not len(values):
        return float(default), False
    return float(np.mean(values)), True

def interpolate_vertex_values_on_surface(
    mesh: trimesh.Trimesh,
    query_points: np.ndarray,
    vertex_values: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Interpolate vertex attributes at nearest points on triangles.

    Trimesh's exact closest-triangle query uses the optional `rtree` package.
    If it is unavailable, fall back explicitly to nearest-vertex sampling and
    report that lower-fidelity method in the dataset metadata.
    """
    points = np.asarray(query_points, dtype=np.float64).reshape(-1, 3)
    values = np.asarray(vertex_values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    if len(points) == 0:
        return np.empty((0, values.shape[1]), dtype=np.float32), "empty_surface"
    if len(values) != len(mesh.vertices):
        raise ValueError("vertex_values must contain one value per mesh vertex")

    try:
        closest, _, triangle_ids = trimesh.proximity.closest_point(mesh, points)
        triangle_ids = np.asarray(triangle_ids, dtype=np.int64)
        triangles = np.asarray(mesh.vertices, dtype=np.float64)[np.asarray(mesh.faces, dtype=np.int64)[triangle_ids]]
        a = triangles[:, 0]
        v0 = triangles[:, 1] - a
        v1 = triangles[:, 2] - a
        v2 = np.asarray(closest, dtype=np.float64) - a
        d00 = np.einsum("ij,ij->i", v0, v0)
        d01 = np.einsum("ij,ij->i", v0, v1)
        d11 = np.einsum("ij,ij->i", v1, v1)
        d20 = np.einsum("ij,ij->i", v2, v0)
        d21 = np.einsum("ij,ij->i", v2, v1)
        denominator = d00 * d11 - d01 * d01
        safe_denominator = np.where(np.abs(denominator) > 1e-14, denominator, 1.0)
        weight_b = (d11 * d20 - d01 * d21) / safe_denominator
        weight_c = (d00 * d21 - d01 * d20) / safe_denominator
        weights = np.stack((1.0 - weight_b - weight_c, weight_b, weight_c), axis=1)
        # Closest points should lie inside the selected triangle. Clamp tiny
        # numerical excursions, then renormalize to keep attributes bounded.
        weights = np.clip(weights, 0.0, 1.0)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        face_vertices = np.asarray(mesh.faces, dtype=np.int64)[triangle_ids]
        sampled = (values[face_vertices] * weights[..., None]).sum(axis=1)
        return sampled.astype(np.float32), "nearest_triangle_barycentric"
    except (ImportError, ModuleNotFoundError):
        # This fallback is deterministic but lower fidelity around sharp colour
        # boundaries. Colab's research requirements install rtree for the
        # triangle-barycentric path.
        tree = cKDTree(np.asarray(mesh.vertices, dtype=np.float32))
        _, nearest = tree.query(points.astype(np.float32), k=1, workers=-1)
        return values[nearest].astype(np.float32), "nearest_vertex_fallback_rtree_missing"


def voxel_targets(mesh: trimesh.Trimesh, resolution: int) -> dict[str, np.ndarray]:
    if resolution < 8 or resolution > 256:
        raise ValueError("Voxel target resolution must be within 8..256")
    if not mesh.is_watertight:
        raise ValueError("Mesh is not watertight")
    pitch = 2.0 / resolution
    voxel_grid = mesh.voxelized(pitch=pitch, method="subdivide")
    surface_points = np.asarray(voxel_grid.points, dtype=np.float32).copy()
    voxel_grid.fill()
    points = np.asarray(voxel_grid.points, dtype=np.float32)
    if points.size == 0:
        raise ValueError("Voxelization returned an empty volume")
    xyz = np.floor((points + 1.0) * (resolution / 2.0)).astype(np.int32)
    valid = np.all((xyz >= 0) & (xyz < resolution), axis=1)
    xyz = xyz[valid]
    if xyz.size == 0:
        raise ValueError("All voxel centers fall outside the canonical [-1, 1] cube")

    surface_xyz_raw = np.floor((surface_points + 1.0) * (resolution / 2.0)).astype(np.int32)
    surface_valid = np.all((surface_xyz_raw >= 0) & (surface_xyz_raw < resolution), axis=1)
    # Keep one representative geometric point for every unique surface voxel.
    surface_xyz, first_indices = np.unique(surface_xyz_raw[surface_valid], axis=0, return_index=True)
    surface_query_points = surface_points[surface_valid][first_indices]

    occupancy = np.zeros((resolution, resolution, resolution), dtype=np.uint8)
    occupancy[xyz[:, 2], xyz[:, 1], xyz[:, 0]] = 1  # Z,Y,X

    # Appearance and normals are supervised only on the surface. Computing
    # nearest attributes for every filled interior voxel was both wasteful and
    # semantically wrong: a solid object's interior has no authored surface PBR.
    rgba_all, color_valid = _vertex_rgba(mesh)
    rough_vertices, rough_valid = _vertex_material_channel(mesh, "roughness", 0.65)
    metal_vertices, metal_valid = _vertex_material_channel(mesh, "metallic", 0.0)
    vertex_normals = np.asarray(mesh.vertex_normals, dtype=np.float32)

    rgba, sampling_method = interpolate_vertex_values_on_surface(
        mesh, surface_query_points, rgba_all.astype(np.float32) / 255.0,
    )
    roughness_values, rough_method = interpolate_vertex_values_on_surface(
        mesh, surface_query_points, rough_vertices,
    )
    metallic_values, metallic_method = interpolate_vertex_values_on_surface(
        mesh, surface_query_points, metal_vertices,
    )
    normals, normal_method = interpolate_vertex_values_on_surface(
        mesh, surface_query_points, vertex_normals,
    )
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)

    base_color = np.zeros((resolution, resolution, resolution, 3), dtype=np.float16)
    roughness = np.zeros((resolution, resolution, resolution, 1), dtype=np.float16)
    metallic = np.zeros((resolution, resolution, resolution, 1), dtype=np.float16)
    opacity = np.zeros((resolution, resolution, resolution, 1), dtype=np.float16)
    normal_volume = np.zeros((resolution, resolution, resolution, 3), dtype=np.float16)
    surface_mask = np.zeros((resolution, resolution, resolution), dtype=np.uint8)
    if len(surface_xyz):
        sz, sy, sx = surface_xyz[:, 2], surface_xyz[:, 1], surface_xyz[:, 0]
        base_color[sz, sy, sx] = rgba[:, :3]
        opacity[sz, sy, sx, 0] = rgba[:, 3]
        roughness[sz, sy, sx, 0] = roughness_values[:, 0]
        metallic[sz, sy, sx, 0] = metallic_values[:, 0]
        normal_volume[sz, sy, sx] = normals
        surface_mask[sz, sy, sx] = 1

    methods = {sampling_method, rough_method, metallic_method, normal_method}
    sampling_report = next(iter(methods)) if len(methods) == 1 else "mixed:" + ",".join(sorted(methods))
    return {
        "occupancy": occupancy,
        "base_color": base_color,
        "roughness": roughness,
        "metallic": metallic,
        "opacity": opacity,
        "normals": normal_volume,
        "surface_mask": surface_mask,
        "attribute_sampling_method": np.asarray(sampling_report),
        "confidence_base_color": np.asarray(float(color_valid), dtype=np.float16),
        "confidence_roughness": np.asarray(float(rough_valid), dtype=np.float16),
        "confidence_metallic": np.asarray(float(metal_valid), dtype=np.float16),
        "confidence_opacity": np.asarray(float(color_valid), dtype=np.float16),
        "confidence_normals": np.asarray(1.0, dtype=np.float16),
    }


def compact_sparse_target(target: dict[str, np.ndarray], resolution: int, record: dict[str, Any]) -> dict[str, np.ndarray]:
    """Store 128^3 targets as occupied/surface coordinate lists + values."""
    if resolution < 128:
        return target
    occupancy = target["occupancy"] > 0
    surface = target["surface_mask"] > 0
    occ_coords = np.argwhere(occupancy).astype(np.uint16)
    surface_coords = np.argwhere(surface).astype(np.uint16)
    def gather(key: str, coords: np.ndarray) -> np.ndarray:
        if not len(coords):
            channels = target[key].shape[-1]
            return np.empty((0, channels), dtype=np.float16)
        z, y, x = coords.T
        return np.asarray(target[key][z, y, x], dtype=np.float16)
    result = {
        "resolution": np.asarray(resolution, dtype=np.int16),
        "attribute_sampling_method": np.asarray(str(np.asarray(target.get("attribute_sampling_method", "unknown")).reshape(-1)[0])),
        "occupancy_coords": occ_coords,
        "surface_coords": surface_coords,
        "base_color_values": gather("base_color", surface_coords),
        "roughness_values": gather("roughness", surface_coords),
        "metallic_values": gather("metallic", surface_coords),
        "opacity_values": gather("opacity", surface_coords),
        "normal_values": gather("normals", surface_coords),
        "confidence_occupancy": np.asarray(float(record.get("confidence_occupancy", 1.0)), dtype=np.float16),
        "confidence_materials": np.asarray(float(record.get("confidence_materials", 1.0)), dtype=np.float16),
        "confidence_normals": np.asarray(float(record.get("confidence_normals", 1.0)), dtype=np.float16),
        "sample_weight": np.asarray(float(record.get("sample_weight", 1.0)), dtype=np.float32),
    }
    for key in ("confidence_base_color", "confidence_roughness", "confidence_metallic", "confidence_opacity"):
        # voxel_targets currently records these confidence values as scalars
        # (the current material validity is object-wide). Expand only over the
        # sparse surface coordinate list; never index a scalar as a 3D volume.
        scalar = float(np.asarray(target.get(key, 0.0), dtype=np.float32).reshape(-1)[0])
        result[f"{key}_values"] = np.full((len(surface_coords), 1), np.clip(scalar, 0.0, 1.0), dtype=np.float16)
    result["label_kind"] = np.asarray([str(record.get("label_kind", "ground_truth"))])
    return result


def assign_splits(
    asset_ids: list[str], seed: int, train_pct: int, val_pct: int,
    categories: dict[str, str] | None = None,
) -> dict[str, str]:
    """Deterministic object-level stratified split.

    Categories with >=3 assets are represented in every split. Rare categories
    with 1-2 assets are allocated by the global target proportions; the report
    records their unavoidable per-split absence.
    """
    if train_pct <= 0 or val_pct <= 0 or train_pct + val_pct >= 100:
        raise ValueError("train_pct and val_pct must be positive and leave at least 1% for test")
    if len(set(asset_ids)) != len(asset_ids):
        raise ValueError("Duplicate asset_id values in rendered manifest")
    if len(asset_ids) < 3:
        raise ValueError("At least 3 distinct 3D objects are required to create train/validation/test splits")

    if not categories:
        ranked = sorted(asset_ids, key=lambda x: hashlib.sha256(f"{seed}:{x}".encode()).hexdigest())
        count = len(ranked)
        train_count = max(1, int(round(count * train_pct / 100.0)))
        val_count = max(1, int(round(count * val_pct / 100.0)))
        if train_count + val_count >= count:
            train_count, val_count = max(1, count - 2), 1
        return {asset_id: ("train" if i < train_count else "validation" if i < train_count + val_count else "test") for i, asset_id in enumerate(ranked)}

    unknown = set(asset_ids) - set(categories)
    if unknown:
        raise ValueError(f"Missing categories for asset IDs: {sorted(unknown)[:10]}")
    grouped: dict[str, list[str]] = {}
    for asset_id in asset_ids:
        category = str(categories.get(asset_id) or "uncategorized").strip().lower() or "uncategorized"
        grouped.setdefault(category, []).append(asset_id)

    result: dict[str, str] = {}
    rare: list[str] = []
    for category, ids in sorted(grouped.items()):
        ranked = sorted(ids, key=lambda x: hashlib.sha256(f"{seed}:{category}:{x}".encode()).hexdigest())
        if len(ranked) < 3:
            rare.extend(ranked)
            continue
        count = len(ranked)
        train_count = max(1, int(round(count * train_pct / 100.0)))
        val_count = max(1, int(round(count * val_pct / 100.0)))
        if train_count + val_count >= count:
            train_count, val_count = max(1, count - 2), 1
        for index, asset_id in enumerate(ranked):
            result[asset_id] = (
                "train" if index < train_count
                else "validation" if index < train_count + val_count
                else "test"
            )

    # Allocate categories with too few objects to whichever global split is
    # currently furthest below its target fraction.
    total = len(asset_ids)
    targets = {
        "train": total * train_pct / 100.0,
        "validation": total * val_pct / 100.0,
        "test": total * (100 - train_pct - val_pct) / 100.0,
    }
    counts = {name: sum(value == name for value in result.values()) for name in targets}
    for asset_id in sorted(rare, key=lambda x: hashlib.sha256(f"{seed}:rare:{x}".encode()).hexdigest()):
        split = max(targets, key=lambda name: (targets[name] - counts[name]) / max(targets[name], 1.0))
        result[asset_id] = split
        counts[split] += 1
    return result


def category_weights(records: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, int]]:
    counts: dict[str, int] = {}
    for record in records:
        category = str(record.get("category") or "uncategorized").strip().lower() or "uncategorized"
        counts[category] = counts.get(category, 0) + 1
    if not counts:
        return {}, {}
    reference = float(np.median(list(counts.values())))
    weights = {name: float(np.clip((reference / max(1, count)) ** 0.5, 0.5, 2.0)) for name, count in counts.items()}
    return weights, counts


def load_confidence(record: dict[str, Any], resolution: int) -> dict[str, np.ndarray]:
    shape = (resolution, resolution, resolution, 1)
    base = {
        "confidence_occupancy": float(record.get("confidence_occupancy", 1.0)),
        "confidence_materials": float(record.get("confidence_materials", 0.0)),
        "confidence_normals": float(record.get("confidence_normals", 1.0)),
    }
    result = {key: np.full(shape, np.clip(value, 0.0, 1.0), dtype=np.float16) for key, value in base.items()}
    for key, default in (
        ("confidence_base_color", float(record.get("confidence_base_color", 0.0))),
        ("confidence_roughness", float(record.get("confidence_roughness", 0.0))),
        ("confidence_metallic", float(record.get("confidence_metallic", 0.0))),
        ("confidence_opacity", float(record.get("confidence_opacity", 0.0))),
    ):
        result[key] = np.full(shape, np.clip(default, 0.0, 1.0), dtype=np.float16)
    confidence_path = record.get("confidence_npz")
    if confidence_path:
        path = Path(confidence_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Confidence file not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            for key in result:
                if key not in data.files:
                    continue
                arr = np.asarray(data[key], dtype=np.float32)
                if arr.ndim == 0:
                    result[key] = np.full(shape, np.clip(float(arr), 0, 1), dtype=np.float16)
                    continue
                if arr.shape == shape[:-1]:
                    arr = arr[..., None]
                if arr.shape != shape:
                    raise ValueError(f"{path}: {key} must have shape {shape} or {shape[:-1]}")
                result[key] = np.clip(arr, 0.0, 1.0).astype(np.float16)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert cleaned licensed mesh assets to OMNIMESH data")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/omnim_core"))
    parser.add_argument("--resolution", type=int, choices=(64, 128), default=128)
    parser.add_argument("--train-percent", type=int, default=80)
    parser.add_argument("--validation-percent", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-assets", type=int, default=0)
    args = parser.parse_args()

    if args.train_percent <= 0 or args.validation_percent <= 0 or args.train_percent + args.validation_percent >= 100:
        raise ValueError("Split percentages must leave non-empty train, validation and test ranges")
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_assets > 0:
        records = records[:args.max_assets]
    if len(records) < 3:
        raise ValueError("At least 3 approved objects are required")
    weights, category_counts = category_weights(records)
    asset_ids = [str(record["asset_id"]) for record in records]
    categories_by_id = {
        str(record["asset_id"]): str(record.get("category") or "uncategorized").strip().lower() or "uncategorized"
        for record in records
    }
    asset_splits = assign_splits(asset_ids, args.seed, args.train_percent, args.validation_percent, categories=categories_by_id)
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifests = {name: output_root / name / "manifest.jsonl" for name in ("train", "validation", "test")}
    for path in manifests.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    handles = {name: path.open("w", encoding="utf-8") for name, path in manifests.items()}
    counts = {name: 0 for name in manifests}
    object_counts = {name: 0 for name in manifests}
    skipped: list[dict[str, str]] = []
    try:
        for index, record in enumerate(records, 1):
            asset_id = str(record["asset_id"])
            split = asset_splits[asset_id]
            category = str(record.get("category") or "uncategorized").strip().lower() or "uncategorized"
            category_weight = weights.get(category, 1.0)
            print(f"[{index}/{len(records)}] Voxelizing {asset_id} -> {split} ({args.resolution}^3)", flush=True)
            try:
                views = record.get("views") or []
                if not views:
                    raise ValueError("Asset has no rendered views")
                mesh_path = Path(record["mesh_path"]).resolve()
                if not mesh_path.is_file():
                    raise FileNotFoundError(mesh_path)
                mesh = load_mesh(mesh_path)
                target_dir = output_root / split / "objects" / asset_id
                target_dir.mkdir(parents=True, exist_ok=True)
                target_data = voxel_targets(mesh, args.resolution)
                attribute_sampling_method = str(np.asarray(target_data.get("attribute_sampling_method", "unknown")).reshape(-1)[0])
                surface_mask = target_data.pop("surface_mask").astype(np.float16)[..., None]
                confidence = load_confidence(record, args.resolution)
                # If no per-channel override exists, use the presence of that
                # channel in the source mesh. Unknown defaults are not treated as
                # ground truth. Every appearance mask is limited to the surface.
                inferred = {
                    "confidence_base_color": float(target_data["confidence_base_color"]),
                    "confidence_roughness": float(target_data["confidence_roughness"]),
                    "confidence_metallic": float(target_data["confidence_metallic"]),
                    "confidence_opacity": float(target_data["confidence_opacity"]),
                }
                for key, mask in confidence.items():
                    if key == "confidence_occupancy":
                        continue
                    if key in inferred and key not in record:
                        mask.fill(inferred[key])
                    mask *= surface_mask
                target_data.update(confidence)
                target_data["sample_weight"] = np.asarray(float(record.get("sample_weight", 1.0)) * category_weight, dtype=np.float32)
                target_data["label_kind"] = np.asarray([str(record.get("label_kind", "ground_truth"))])
                if args.resolution >= 128:
                    target_data = compact_sparse_target(target_data, args.resolution, {
                        **record,
                        "sample_weight": float(record.get("sample_weight", 1.0)) * category_weight,
                    })
                target_path = target_dir / "target.npz"
                np.savez_compressed(target_path, **target_data)

                sample_rows = []
                for view in views:
                    source_image = Path(view["image_path"]).resolve()
                    if not source_image.is_file():
                        raise FileNotFoundError(source_image)
                    view_id = int(view.get("view_id", len(sample_rows)))
                    relative_image = target_dir / f"view_{view_id:03d}.png"
                    if source_image != relative_image.resolve():
                        from shutil import copy2
                        copy2(source_image, relative_image)
                    sample_rows.append({
                        "sample_id": f"{asset_id}_view_{view_id:03d}",
                        "object_id": asset_id,
                        "category": category,
                        "image": str(relative_image.relative_to(output_root / split)),
                        "target": str(target_path.relative_to(output_root / split)),
                        "target_frame": "object_canonical",
                        "view_id": view_id,
                        "azimuth_degrees": float(view.get("azimuth_degrees", 0.0)),
                        "elevation_degrees": float(view.get("elevation_degrees", 0.0)),
                        "sample_weight": float(record.get("sample_weight", 1.0)) * category_weight,
                        "category_weight": category_weight,
                        "label_kind": str(record.get("label_kind", "ground_truth")),
                        "license": record.get("license", "unknown"),
                        "source_url": record.get("source_url", ""),
                        "author": record.get("author", ""),
                        "attribution": record.get("attribution", ""),
                        "domain": "synthetic_render",
                        "attribute_sampling_method": attribute_sampling_method,
                    })
                for row in sample_rows:
                    handles[split].write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[split] += len(sample_rows)
                object_counts[split] += 1
            except Exception as exc:
                skipped.append({"asset_id": asset_id, "reason": f"{type(exc).__name__}: {exc}"})
                print(f"  SKIPPED: {type(exc).__name__}: {exc}", flush=True)
    finally:
        for handle in handles.values():
            handle.close()

    split_category_counts: dict[str, dict[str, int]] = {name: {} for name in manifests}
    for asset_id, split_name in asset_splits.items():
        category = categories_by_id[asset_id]
        split_category_counts[split_name][category] = split_category_counts[split_name].get(category, 0) + 1
    report = {
        "resolution": args.resolution,
        "storage": "sparse_coords_and_surface_values" if args.resolution == 128 else "dense_npz",
        "seed": args.seed,
        "object_level_split": True,
        "split_strategy": "deterministic_category_stratified_object_level_with_rare_category_global_fallback",
        "category_counts_by_split": split_category_counts,
        "multi_view_canonical_targets": True,
        "requested_asset_count": len(records),
        "category_counts": category_counts,
        "category_weights": weights,
        "object_counts": object_counts,
        "sample_counts": counts,
        "skipped_assets": skipped,
        "synthetic_render_domain_note": "Synthetic Blender renders do not prove generalization to real photographs.",
    }
    (output_root / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not any(counts.values()):
        raise SystemExit("No valid samples were produced")


if __name__ == "__main__":
    main()
