from __future__ import annotations

import os
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def inspect_self_intersections(mesh: trimesh.Trimesh) -> dict:
    """Optional exact MeshLab-based check; never infer zero intersections from watertightness."""
    try:
        import pymeshlab
    except ImportError:
        return {"status": "not_checked_pymeshlab_missing", "intersecting_faces": None}
    try:
        mesh_set = pymeshlab.MeshSet()
        mesh_set.add_mesh(pymeshlab.Mesh(
            vertex_matrix=np.asarray(mesh.vertices, dtype=np.float64),
            face_matrix=np.asarray(mesh.faces, dtype=np.int32),
        ), "omnimesh_output")
        mesh_set.apply_filter("compute_selection_by_self_intersections_per_face")
        selected = np.asarray(mesh_set.current_mesh().face_selection_array(), dtype=bool).reshape(-1)
        count = int(selected.sum())
        return {"status": "checked", "intersecting_faces": count}
    except Exception as exc:
        return {"status": f"check_failed:{type(exc).__name__}", "intersecting_faces": None}

def postprocess_output_mesh(
    mesh: trimesh.Trimesh,
    vertex_roughness: np.ndarray | None = None,
    vertex_metallic: np.ndarray | None = None,
) -> tuple[trimesh.Trimesh, dict]:
    """Conservative cleanup and optional UV/PBR bake."""
    from trimesh.smoothing import filter_taubin

    original_vertices = np.asarray(mesh.vertices, dtype=np.float32).copy()
    rough_source = np.asarray(vertex_roughness, dtype=np.float32).reshape(-1) if vertex_roughness is not None else None
    metal_source = np.asarray(vertex_metallic, dtype=np.float32).reshape(-1) if vertex_metallic is not None else None
    normal_source = np.asarray(mesh.vertex_normals, dtype=np.float32).copy() if len(mesh.vertices) else None
    processed = mesh.copy()
    before = {"vertices": int(len(processed.vertices)), "faces": int(len(processed.faces))}
    processed.remove_unreferenced_vertices()
    processed.process(validate=True)
    try:
        processed.update_faces(processed.nondegenerate_faces())
        processed.remove_unreferenced_vertices()
    except Exception:
        pass
    parts = processed.split(only_watertight=False)
    removed_components = 0
    if len(parts) > 1:
        areas = np.asarray([max(0.0, float(part.area)) for part in parts])
        total_area = max(float(areas.sum()), 1e-12)
        kept = [part for part, area in zip(parts, areas) if area / total_area >= 0.002]
        removed_components = len(parts) - len(kept)
        if kept:
            processed = trimesh.util.concatenate(kept)
            processed.process(validate=True)

    simplification = "not_needed"
    if len(processed.faces) > 500_000:
        try:
            processed = processed.simplify_quadric_decimation(face_count=500_000)
            simplification = "fast_simplification"
        except Exception:
            simplification = "skipped_dependency_or_backend_unavailable"
    processed.fix_normals()
    processed.remove_unreferenced_vertices()

    # Preserve predicted PBR vertex values after conservative geometry cleanup by
    # nearest-neighbour transfer from the original mesh vertices.
    if rough_source is not None and len(rough_source) == len(original_vertices):
        _, nearest = cKDTree(original_vertices).query(np.asarray(processed.vertices), k=1)
        rough_source = rough_source[nearest]
    if metal_source is not None and len(metal_source) == len(original_vertices):
        _, nearest = cKDTree(original_vertices).query(np.asarray(processed.vertices), k=1)
        metal_source = metal_source[nearest]
    if normal_source is not None and len(normal_source) == len(original_vertices):
        _, nearest = cKDTree(original_vertices).query(np.asarray(processed.vertices), k=1)
        normal_source = normal_source[nearest]

    smoothing = "disabled_by_default"
    iterations = max(0, min(5, int(os.environ.get("OMNIMESH_SMOOTHING_ITERATIONS", "0"))))
    if iterations:
        try:
            filter_taubin(processed, lamb=0.45, nu=-0.48, iterations=iterations)
            smoothing = f"taubin_{iterations}_iterations"
        except Exception as exc:
            smoothing = f"skipped: {type(exc).__name__}"

    uv_status = "not_attempted"
    try:
        from texture_baker import unwrap_and_bake_vertex_pbr
        processed, texture_report = unwrap_and_bake_vertex_pbr(processed, rough_source, metal_source, normal_source)
        uv_status = texture_report
    except ImportError:
        uv_status = "xatlas_not_installed; vertex colours retained"
    except Exception as exc:
        uv_status = f"optional_bake_failed: {type(exc).__name__}: {exc}"

    self_intersection_report = inspect_self_intersections(processed)
    report = {
        "before": before,
        "after": {"vertices": int(len(processed.vertices)), "faces": int(len(processed.faces))},
        "removed_tiny_components": int(removed_components),
        "simplification": simplification,
        "smoothing": smoothing,
        "uv_pbr_bake": uv_status,
        "watertight_after": bool(processed.is_watertight),
        "winding_consistent_after": bool(processed.is_winding_consistent),
        "self_intersections": self_intersection_report,
        "print_ready": bool(processed.is_watertight and processed.is_winding_consistent and self_intersection_report.get("status") == "checked" and self_intersection_report.get("intersecting_faces") == 0),
        "print_ready_note": "Print readiness still requires dimensions, wall-thickness, material/printer constraints and a full geometry review; this flag only covers selected mesh checks.",
    }
    return processed, report
