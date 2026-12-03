"""Rational Blender post-processing planner (pure Python, no bpy).

Turns measured mesh statistics into an ORDERED list of Blender operations, each with
a reason, so the finishing stage never applies tools blindly. The Blender side
(`blender_finish.py`) only executes what this planner returns.

Why order matters (the core "Blender mechanics" this module encodes):
  1. Apply transforms first: modifiers/decimation depend on real scale.
  2. Topology repair (merge, loose parts, degenerates, holes, normals) BEFORE any
     modifier: Decimate/Quadriflow/Smooth assume a clean manifold-ish input.
  3. Smooth BEFORE decimate: marching-cubes output has voxel stair-steps; collapsing
     edges on a stair-stepped mesh freezes the artifacts into the low-poly result.
  4. Decimate BEFORE UV: UV islands must be built on the final topology.
  5. Shading (smooth by angle) is cheap and non-destructive: last before export.
"""
from __future__ import annotations

from typing import Any

PURPOSE_TARGET_FACES = {"preview": 20_000, "game": 30_000, "web": 60_000, "print": 400_000}
QUADRIFLOW_MAX_FACES = 250_000
SMALL_HOLE_BOUNDARY_EDGES = 200
STEP_ORDER = [
    "apply_transforms", "merge_by_distance", "remove_tiny_components",
    "dissolve_degenerate", "fill_small_holes", "recalc_normals",
    "smooth_voxel_stairs", "decimate", "quadriflow", "uv_unwrap",
    "shade_smooth_by_angle", "export_glb",
]


def plan_operations(stats: dict[str, Any], purpose: str = "web", want_quads: bool = False,
                    target_faces: int | None = None) -> dict[str, Any]:
    """stats keys: faces, boundary_edges, nonmanifold_edges, tiny_components,
    degenerate_faces, has_uv, source ('marching_cubes'|'asset'), extent."""
    if purpose not in PURPOSE_TARGET_FACES:
        raise ValueError(f"purpose must be one of {sorted(PURPOSE_TARGET_FACES)}")
    faces = int(stats.get("faces", 0))
    if faces <= 0:
        raise ValueError("mesh has no faces")
    extent = max(float(stats.get("extent", 1.0)), 1e-9)
    boundary = int(stats.get("boundary_edges", 0))
    nonmanifold = int(stats.get("nonmanifold_edges", 0))
    target = int(target_faces or PURPOSE_TARGET_FACES[purpose])
    steps: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    warnings: list[str] = []

    def add(step_id: str, tool: str, why: str, **params: Any) -> None:
        steps.append({"id": step_id, "tool": tool, "why": why, "params": params})

    def skip(step_id: str, why: str) -> None:
        skipped.append({"id": step_id, "why": why})

    add("apply_transforms", "bpy.ops.object.transform_apply",
        "Real scale/rotation must be baked in before modifiers and decimation.",
        location=True, rotation=True, scale=True)
    add("merge_by_distance", "bmesh.ops.remove_doubles",
        "Welds duplicate vertices left by marching cubes / GLB import; threshold is relative to model size.",
        dist=max(1e-5 * extent, 1e-7))

    if int(stats.get("tiny_components", 0)) > 0:
        add("remove_tiny_components", "bmesh (delete loose islands < 0.2% of total area)",
            "Floating specks are reconstruction noise and bloat the file.", min_area_fraction=0.002)
    else:
        skip("remove_tiny_components", "no tiny islands")

    if int(stats.get("degenerate_faces", 0)) > 0:
        add("dissolve_degenerate", "bmesh.ops.dissolve_degenerate",
            "Zero-area faces break normals, UVs and decimation.", dist=max(1e-6 * extent, 1e-8))
    else:
        skip("dissolve_degenerate", "no degenerate faces")

    if 0 < boundary <= SMALL_HOLE_BOUNDARY_EDGES:
        add("fill_small_holes", "bmesh.ops.holes_fill",
            "Few boundary edges = small accidental holes; filling is safe.", sides=32)
    elif boundary > SMALL_HOLE_BOUNDARY_EDGES:
        skip("fill_small_holes", "large open boundary: probably an intentional open shell or a failed reconstruction; not auto-filled")
        warnings.append("Mesh has a large open boundary; it was NOT auto-filled (could invent geometry).")
    else:
        skip("fill_small_holes", "mesh is closed")

    add("recalc_normals", "bmesh.ops.recalc_face_normals",
        "Consistent outward winding is required after welding/filling and before shading.")

    if stats.get("source", "marching_cubes") == "marching_cubes":
        add("smooth_voxel_stairs", "Laplacian Smooth modifier (volume preserving)",
            "Removes voxel stair-steps BEFORE decimation so they are not frozen into the low-poly mesh.",
            iterations=2, lambda_factor=0.4, use_volume_preserve=True)
    else:
        skip("smooth_voxel_stairs", "source is an authored asset, not voxel output; smoothing would blur designed detail")

    if faces > target:
        add("decimate", "Decimate modifier (Collapse)",
            "Reduces polygon count to the target for the chosen purpose while keeping the silhouette.",
            ratio=round(target / faces, 5), target_faces=target, triangulate=True)
    else:
        skip("decimate", f"{faces} faces already within the {purpose} budget ({target})")

    if want_quads:
        if nonmanifold > 0 and boundary == 0:
            skip("quadriflow", "non-manifold edges present: Quadriflow needs a clean manifold mesh")
        elif boundary > SMALL_HOLE_BOUNDARY_EDGES:
            skip("quadriflow", "open mesh: Quadriflow needs a closed manifold mesh")
        elif faces > QUADRIFLOW_MAX_FACES:
            skip("quadriflow", "too dense; decimate first (Quadriflow is slow on huge meshes)")
        else:
            add("quadriflow", "bpy.ops.object.quadriflow_remesh",
                "Clean quad topology, useful only for hand-editing/sculpting in Blender.",
                target_faces=min(target, 20_000))
            warnings.append("GLB stores triangles: quad topology only helps if the .blend is edited by hand.")
    else:
        skip("quadriflow", "quads not requested (GLB/web output is triangulated anyway)")

    if not stats.get("has_uv", False):
        add("uv_unwrap", "bpy.ops.uv.smart_project",
            "No UV layout: required for any texture. Built on the final topology.",
            angle_limit_degrees=66.0, island_margin=0.003)
    else:
        skip("uv_unwrap", "UVs already exist (do not overwrite a baked layout)")

    add("shade_smooth_by_angle", "Shade Smooth by Angle (4.1+) / Auto Smooth (<4.1)",
        "Smooth shading on curved parts, hard edges kept above the angle; non-destructive.",
        angle_degrees=30.0)
    add("export_glb", "bpy.ops.export_scene.gltf",
        "Apply modifiers on export, +Y up, selection only.", export_apply=True, export_yup=True)

    order = {name: i for i, name in enumerate(STEP_ORDER)}
    steps.sort(key=lambda s: order[s["id"]])
    return {"purpose": purpose, "target_faces": target, "steps": steps,
            "skipped": skipped, "warnings": warnings}
