from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageStat


def technical_mesh_report(asset_path: Path) -> dict[str, Any]:
    """Geometry QA. Self-intersections are reported as unverified unless a dedicated checker is installed."""
    loaded = trimesh.load(str(asset_path), force="scene", process=False)
    geometries = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
    if not geometries:
        raise ValueError("No triangle mesh geometry found in the generated asset")
    vertex_count = sum(len(mesh.vertices) for mesh in geometries)
    face_count = sum(len(mesh.faces) for mesh in geometries)
    finite_vertices = all(np.isfinite(mesh.vertices).all() for mesh in geometries)
    valid_faces = all(mesh.faces.ndim == 2 and mesh.faces.shape[1] == 3 for mesh in geometries)
    normal_coverage = sum(1 for mesh in geometries if len(mesh.vertex_normals) == len(mesh.vertices)) / len(geometries)
    watertight_meshes = sum(1 for mesh in geometries if mesh.is_watertight)
    winding_consistent = all(bool(mesh.is_winding_consistent) for mesh in geometries)
    volume_valid = all(bool(mesh.is_volume) for mesh in geometries)
    bounds = loaded.bounds
    extents = np.asarray(bounds[1] - bounds[0], dtype=float)
    bounds_valid = bool(np.isfinite(extents).all() and (extents > 0).all())
    component_count = len(geometries)
    textured_meshes = sum(1 for mesh in geometries if getattr(mesh.visual, "defined", False))
    degenerate_faces = 0
    for mesh in geometries:
        try:
            degenerate_faces += int((~np.asarray(mesh.nondegenerate_faces(), dtype=bool)).sum())
        except Exception:
            pass
    intersection_results: list[dict[str, Any]] = []
    try:
        import pymeshlab
        for mesh_index, mesh in enumerate(geometries):
            mesh_set = pymeshlab.MeshSet()
            mesh_set.add_mesh(pymeshlab.Mesh(
                vertex_matrix=np.asarray(mesh.vertices, dtype=np.float64),
                face_matrix=np.asarray(mesh.faces, dtype=np.int32),
            ), f"omnim_review_{mesh_index}")
            mesh_set.apply_filter("compute_selection_by_self_intersections_per_face")
            selected = np.asarray(mesh_set.current_mesh().face_selection_array(), dtype=bool).reshape(-1)
            intersection_results.append({"status": "checked", "intersecting_faces": int(selected.sum())})
    except ImportError:
        intersection_results = [{"status": "not_checked_pymeshlab_missing", "intersecting_faces": None}]
    except Exception as exc:
        intersection_results = [{"status": f"check_failed:{type(exc).__name__}", "intersecting_faces": None}]

    score = 0.0
    score += 15 if vertex_count > 0 else 0
    score += 15 if face_count > 0 and valid_faces else 0
    score += 10 if finite_vertices else 0
    score += 10 if bounds_valid else 0
    score += 10 * normal_coverage
    score += 15 * (watertight_meshes / component_count)
    score += 10 if winding_consistent else 0
    score += 5 if volume_valid else 0
    score += 5 * (textured_meshes / component_count)
    score += 5 if component_count <= 20 else 0
    return {
        "technical_health_score": round(score, 2),
        "score_interpretation": "Technical mesh health only; not a measure of resemblance to the source image.",
        "vertices": int(vertex_count),
        "faces": int(face_count),
        "components": int(component_count),
        "finite_vertices": bool(finite_vertices),
        "valid_triangle_faces": bool(valid_faces),
        "degenerate_faces": int(degenerate_faces),
        "normal_coverage": round(normal_coverage, 3),
        "watertight_components": int(watertight_meshes),
        "all_components_watertight": bool(watertight_meshes == component_count),
        "winding_consistent": winding_consistent,
        "valid_oriented_volume": volume_valid,
        "self_intersections": {
            "status": "checked" if intersection_results and all(x.get("status") == "checked" for x in intersection_results) else intersection_results[0].get("status", "not_checked"),
            "per_component": intersection_results,
            "intersecting_faces": sum(int(x.get("intersecting_faces") or 0) for x in intersection_results) if all(x.get("status") == "checked" for x in intersection_results) else None,
        },
        "textured_components": int(textured_meshes),
        "bounds_extents": [round(float(x), 6) for x in extents],
        "bounds_valid": bounds_valid,
        "3d_printing_ready": False,
        "3d_printing_note": "Printability requires independent manifold, self-intersection, wall-thickness and scale checks.",
    }


def postprocess_mesh(mesh: trimesh.Trimesh, remove_tiny_components: bool = True, max_faces: int = 500_000) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Conservative cleanup; no automatic watertight/printability claim."""
    mesh = mesh.copy()
    before = {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces))}
    mesh.remove_unreferenced_vertices()
    mesh.process(validate=True)
    try:
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.remove_unreferenced_vertices()
    except Exception:
        pass
    removed_components = 0
    if remove_tiny_components:
        parts = mesh.split(only_watertight=False)
        if len(parts) > 1:
            areas = np.asarray([max(0.0, float(part.area)) for part in parts])
            total = max(float(areas.sum()), 1e-12)
            keep = [part for part, area in zip(parts, areas) if area / total >= 0.002]
            removed_components = len(parts) - len(keep)
            if keep:
                mesh = trimesh.util.concatenate(keep)
                mesh.process(validate=True)
    simplification = "not_needed"
    if len(mesh.faces) > max_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
            simplification = "fast_simplification"
        except Exception:
            simplification = "skipped_dependency_or_backend_unavailable"
    mesh.fix_normals()
    mesh.remove_unreferenced_vertices()
    after = {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces))}
    return mesh, {
        "before": before,
        "after": after,
        "removed_tiny_components": int(removed_components),
        "simplification": simplification,
        "watertight_after": bool(mesh.is_watertight),
        "winding_consistent_after": bool(mesh.is_winding_consistent),
        "self_intersections": "not_checked",
    }


def to_glb(source: Path, destination: Path) -> Path:
    if source.suffix.lower() == ".glb":
        destination.write_bytes(source.read_bytes())
        return destination
    scene = trimesh.load(str(source), force="scene", process=False)
    payload = scene.export(file_type="glb")
    destination.write_bytes(payload)
    return destination


def analyze_input_image(image_path: Path) -> dict[str, Any]:
    """Conservative image-quality hints. These are heuristics, not segmentation."""
    with Image.open(image_path) as source:
        rgba = source.convert("RGBA")
        width, height = rgba.size
        rgb = rgba.convert("RGB")
        sample = rgb.resize((min(256, width), min(256, height)))
        mean = float(np.mean(ImageStat.Stat(sample).mean) / 255.0)
        contrast = float(np.mean(ImageStat.Stat(sample).stddev) / 255.0)
        arr = np.asarray(sample, dtype=np.float32)
        edge = np.concatenate((arr[0], arr[-1], arr[:, 0], arr[:, -1]), axis=0)
        border_color = np.median(edge, axis=0)
        distance = np.linalg.norm(arr - border_color[None, None, :], axis=2)
        rough_foreground = distance > max(18.0, float(np.std(edge)) * 1.8)
        foreground_fraction = float(rough_foreground.mean())
        ys, xs = np.where(rough_foreground)
        touches_edge = bool(
            len(xs) and (xs.min() <= 1 or ys.min() <= 1 or xs.max() >= arr.shape[1] - 2 or ys.max() >= arr.shape[0] - 2)
        )
        # A conservative connected-component hint can flag obviously separated
        # foreground blobs. It must not be interpreted as semantic object count:
        # one physical object may contain disconnected visible parts.
        try:
            from scipy.ndimage import label
            labels, component_total = label(rough_foreground, structure=np.ones((3, 3), dtype=np.uint8))
            component_areas = np.bincount(labels.reshape(-1))[1:]
            min_component_area = max(20, int(rough_foreground.size * 0.0015))
            foreground_component_count = int(np.count_nonzero(component_areas >= min_component_area))
        except Exception:
            foreground_component_count = 0
        possible_multiple_objects = foreground_component_count >= 2
    warnings: list[str] = []
    if min(width, height) < 512:
        warnings.append("Низкое разрешение: желательно фото не меньше 512 px по короткой стороне.")
    if mean < 0.18:
        warnings.append("Фото выглядит слишком тёмным; добавь равномерное освещение.")
    if mean > 0.88:
        warnings.append("Фото выглядит пересвеченным; детали могут потеряться.")
    if contrast < 0.08:
        warnings.append("Низкий контраст; объект может плохо отделяться от фона.")
    if foreground_fraction < 0.015:
        warnings.append("Объект не удалось уверенно выделить эвристикой; проверь, что он занимает заметную часть кадра.")
    if foreground_fraction > 0.92:
        warnings.append("Объект или фон заполняет почти весь кадр; оставь немного свободного пространства вокруг предмета.")
    if touches_edge:
        warnings.append("Похоже, объект касается края кадра или обрезан.")
    if possible_multiple_objects:
        warnings.append("В кадре могут быть несколько отдельных объектов; проверь состав изображения. Эвристика может разделять части одного предмета.")
    return {
        "width": width, "height": height, "mean_brightness": round(mean, 4),
        "contrast": round(contrast, 4), "rough_foreground_fraction": round(foreground_fraction, 4),
        "foreground_component_count": int(foreground_component_count),
        "possible_multiple_objects": bool(possible_multiple_objects),
        "heuristics_only": True, "warnings": warnings,
        "note": "Это простые эвристики по яркости/контрасту/краям/связным областям, а не AI-сегментация и не надёжное семантическое распознавание числа объектов. Загрузка не блокируется.",
    }
