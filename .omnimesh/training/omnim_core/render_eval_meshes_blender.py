"""Render generated GLBs at held-out real-photo camera poses in Blender.

CSV columns: object_id, reference_image, mesh_path, azimuth_degrees, elevation_degrees.
Run: blender -b --python render_eval_meshes_blender.py -- --manifest reports/real_photo_predictions.csv --output reports/clip_renders
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import bpy  # type: ignore
from mathutils import Vector  # type: ignore


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Render OMNIMESH output meshes at the real-photo evaluation camera pose")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=224)
    return parser.parse_args(argv)


def reset_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)


def import_glb(path: Path) -> list:
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    return [obj for obj in bpy.context.scene.objects if obj not in before and obj.type == "MESH"]


def prepare_camera(scene: object, azimuth: float, elevation: float, resolution: int) -> None:
    camera_data = bpy.data.cameras.new("OMNIMESH_EvalCamera")
    camera = bpy.data.objects.new("OMNIMESH_EvalCamera", camera_data)
    scene.collection.objects.link(camera)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2.25
    az = math.radians(azimuth)
    el = math.radians(elevation)
    radius = 3.4
    camera.location = (radius * math.cos(el) * math.sin(az), -radius * math.cos(el) * math.cos(az), radius * math.sin(el))
    camera.rotation_euler = (Vector((0, 0, 0)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera
    light_data = bpy.data.lights.new("OMNIMESH_EvalLight", type="AREA")
    light = bpy.data.objects.new("OMNIMESH_EvalLight", light_data)
    scene.collection.objects.link(light)
    light.location = (3.5, -4.5, 5)
    light.data.energy = 1100
    light.data.size = 4
    light.rotation_euler = (Vector((0, 0, 0)) - light.location).to_track_quat("-Z", "Y").to_euler()
    try:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    except (TypeError, ValueError):
        scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("OMNIMESH_EvalWorld") if not bpy.data.worlds else bpy.data.worlds[0]
    scene.world = world
    world.color = (0.25, 0.25, 0.25)


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows_out = []
    failures = []
    with args.manifest.resolve().open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"object_id", "reference_image", "mesh_path", "azimuth_degrees", "elevation_degrees"}
    if not rows or required - set(rows[0]):
        raise ValueError(f"Manifest must contain: {', '.join(sorted(required))}")
    for index, row in enumerate(rows, 1):
        try:
            reference = Path(row["reference_image"]).resolve()
            mesh_path = Path(row["mesh_path"]).resolve()
            if not reference.is_file() or not mesh_path.is_file():
                raise FileNotFoundError("Reference image or predicted GLB is missing")
            reset_scene()
            objects = import_glb(mesh_path)
            if not objects:
                raise ValueError("GLB contains no mesh objects")
            bpy.ops.object.select_all(action="DESELECT")
            for obj in objects:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = objects[0]
            bpy.ops.object.join()
            obj = bpy.context.view_layer.objects.active
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
            corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
            min_v = Vector((min(v[i] for v in corners) for i in range(3)))
            max_v = Vector((max(v[i] for v in corners) for i in range(3)))
            center = (min_v + max_v) * 0.5
            extent = max(max_v[i] - min_v[i] for i in range(3))
            if extent <= 1e-8:
                raise ValueError("Generated object has zero size")
            for vertex in obj.data.vertices:
                vertex.co = (vertex.co - center) * (1.8 / extent)
            scene = bpy.context.scene
            prepare_camera(scene, float(row["azimuth_degrees"]), float(row["elevation_degrees"]), args.resolution)
            render_path = output / f"{row['object_id']}.png"
            scene.render.filepath = str(render_path)
            bpy.ops.render.render(write_still=True)
            rows_out.append({"object_id": row["object_id"], "reference_image": str(reference), "rendered_image": str(render_path)})
            print(f"[{index}/{len(rows)}] rendered {row['object_id']}", flush=True)
        except Exception as exc:
            failures.append({"object_id": row.get("object_id", f"row-{index}"), "reason": f"{type(exc).__name__}: {exc}"})
    with (output / "clip_pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["object_id", "reference_image", "rendered_image"])
        writer.writeheader(); writer.writerows(rows_out)
    (output / "render_failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Rendered={len(rows_out)} failed={len(failures)} pairs={output / 'clip_pairs.csv'}")


if __name__ == "__main__":
    main()
