"""Headless Blender finishing stage: measure -> plan -> execute -> verify -> export.

  blender -b --python blender_finish.py -- --input in.glb --output out.glb \
          --report report.json --purpose web [--want-quads]

The decisions come from blender_planner.plan_operations(); this file only executes them.
Rules it follows:
  * mesh surgery through bmesh (no edit-mode context errors in headless mode);
  * bpy.ops only where no data API exists (import/export, UV project, quadriflow);
  * every step is isolated: a failed step is logged and skipped, never fatal;
  * if the result is empty/broken the input is NOT overwritten.
Not run inside the authoring sandbox: needs a real Blender (3.6+; 4.x tested by design only).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bmesh  # type: ignore
import bpy  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_planner import plan_operations  # noqa: E402


def cli() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--purpose", default="web", choices=("preview", "game", "web", "print"))
    p.add_argument("--want-quads", action="store_true")
    p.add_argument("--target-faces", type=int, default=0)
    p.add_argument("--source", default="marching_cubes", choices=("marching_cubes", "asset"))
    return p.parse_args(argv)


def load_single_mesh(path: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise ValueError("no mesh in input")
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def components(bm):
    """Vertex-connected islands as (faces, area) using union-find."""
    parent = list(range(len(bm.verts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    bm.verts.ensure_lookup_table()
    for f in bm.faces:
        r = find(f.verts[0].index)
        for v in f.verts[1:]:
            parent[find(v.index)] = r
    groups: dict[int, list] = {}
    for f in bm.faces:
        groups.setdefault(find(f.verts[0].index), []).append(f)
    return [(fs, sum(f.calc_area() for f in fs)) for fs in groups.values()]


def measure(obj, source: str) -> dict:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.edges.ensure_lookup_table()
    dims = obj.dimensions
    comps = components(bm)
    total = max(sum(a for _, a in comps), 1e-18)
    stats = {
        "vertices": len(bm.verts), "faces": len(bm.faces),
        "boundary_edges": sum(1 for e in bm.edges if e.is_boundary),
        "nonmanifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
        "components": len(comps),
        "tiny_components": sum(1 for _, a in comps if len(comps) > 1 and a / total < 0.002),
        "degenerate_faces": sum(1 for f in bm.faces if f.calc_area() < 1e-12),
        "has_uv": len(obj.data.uv_layers) > 0,
        "source": source, "extent": max(dims.x, dims.y, dims.z, 1e-9),
    }
    bm.free()
    return stats


def bm_step(obj, fn):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    try:
        result = fn(bm)
        bm.to_mesh(obj.data)
        obj.data.update()
        return result
    finally:
        bm.free()


def apply_modifier(obj, name: str):
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=name)


def execute(obj, step: dict) -> str:
    sid, p = step["id"], step["params"]
    if sid == "apply_transforms":
        bpy.ops.object.transform_apply(**p)
        return "ok"
    if sid == "merge_by_distance":
        def run(bm):
            before_verts = len(bm.verts)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=p["dist"])
            return f"merged_vertices={before_verts - len(bm.verts)}"
        return bm_step(obj, run)
    if sid == "remove_tiny_components":
        def run(bm):
            comps = components(bm)
            total = max(sum(a for _, a in comps), 1e-18)
            doomed = [f for fs, a in comps if a / total < p["min_area_fraction"] for f in fs]
            if doomed and len(doomed) < len(bm.faces):
                bmesh.ops.delete(bm, geom=doomed, context="FACES")
            return f"removed_faces={len(doomed)}"
        return bm_step(obj, run)
    if sid == "dissolve_degenerate":
        return bm_step(obj, lambda bm: bmesh.ops.dissolve_degenerate(bm, dist=p["dist"], edges=bm.edges) and "ok")
    if sid == "fill_small_holes":
        def run(bm):
            edges = [e for e in bm.edges if e.is_boundary]
            bmesh.ops.holes_fill(bm, edges=edges, sides=p["sides"])
            return "ok"
        return bm_step(obj, run)
    if sid == "recalc_normals":
        return bm_step(obj, lambda bm: bmesh.ops.recalc_face_normals(bm, faces=bm.faces) and "ok")
    if sid == "smooth_voxel_stairs":
        m = obj.modifiers.new("OMNI_Smooth", "LAPLACIANSMOOTH")
        m.iterations, m.lambda_factor, m.use_volume_preserve = p["iterations"], p["lambda_factor"], p["use_volume_preserve"]
        apply_modifier(obj, m.name)
        return "ok"
    if sid == "decimate":
        m = obj.modifiers.new("OMNI_Decimate", "DECIMATE")
        m.decimate_type, m.ratio, m.use_collapse_triangulate = "COLLAPSE", p["ratio"], p["triangulate"]
        apply_modifier(obj, m.name)
        return "ok"
    if sid == "quadriflow":
        bpy.ops.object.quadriflow_remesh(target_faces=p["target_faces"], use_mesh_symmetry=False)
        return "ok"
    if sid == "uv_unwrap":
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(angle_limit=math.radians(p["angle_limit_degrees"]), island_margin=p["island_margin"])
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        return "ok"
    if sid == "shade_smooth_by_angle":
        angle = math.radians(p["angle_degrees"])
        if bpy.app.version >= (4, 1, 0):
            bpy.ops.object.shade_smooth_by_angle(angle=angle)
        else:  # <4.1 used Mesh.use_auto_smooth
            bpy.ops.object.shade_smooth()
            obj.data.use_auto_smooth = True
            obj.data.auto_smooth_angle = angle
        return "ok"
    if sid == "export_glb":
        return "deferred"
    raise ValueError(f"unknown step {sid}")


def main() -> None:
    args = cli()
    obj = load_single_mesh(args.input)
    before = measure(obj, args.source)
    plan = plan_operations(before, purpose=args.purpose, want_quads=args.want_quads,
                           target_faces=args.target_faces or None)
    log = []
    for step in plan["steps"]:
        if step["id"] == "export_glb":
            continue
        try:
            log.append({"id": step["id"], "status": execute(obj, step)})
        except Exception as exc:  # isolated: one failing tool must not kill the job
            log.append({"id": step["id"], "status": f"failed: {type(exc).__name__}: {exc}"})
    after = measure(obj, args.source)
    verdict = "ok"
    decimated = any(s["id"] == "decimate" for s in plan["steps"])
    if after["faces"] == 0 or (not decimated and after["faces"] < 0.5 * before["faces"]):
        verdict = "rejected_result_degenerate"
    elif after["faces"] > before["faces"] * 1.5:
        verdict = "rejected_result_grew"
    if verdict == "ok":
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        args.output.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(filepath=str(args.output), export_format="GLB", use_selection=True,
                                  export_apply=True, export_yup=True)
    args.report.write_text(json.dumps({
        "blender_version": ".".join(map(str, bpy.app.version)), "verdict": verdict,
        "plan": plan, "executed": log, "before": before, "after": after,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"blender_finish: {verdict} faces {before['faces']} -> {after['faces']}", flush=True)


if __name__ == "__main__":
    main()
