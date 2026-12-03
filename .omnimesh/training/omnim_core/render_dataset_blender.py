"""Render licensed 3D assets into aligned multi-view RGB images using Blender.

Run with:
  blender -b --python render_dataset_blender.py -- \
    --manifest data/approved_assets.jsonl --output data/rendered_assets --views 8

The resulting images are synthetic renders, not real photographs. Each view records
its azimuth so the mesh target can be rotated into that view's canonical frame.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import bpy  # type: ignore
from mathutils import Vector  # type: ignore

ENGINE_CHOICE = "auto"
CYCLES_SAMPLES = 24
CYCLES_DEVICE = "auto"
SUPPORTED = {".glb", ".gltf", ".fbx", ".obj", ".stl", ".ply"}


def cli_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Render approved 3D assets in Blender")
    parser.add_argument("--manifest", type=Path, required=True, help="Approved JSONL from audit_asset_manifest.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--elevation", type=float, default=18.0, help="Legacy fixed elevation; overridden by --elevation-range when supplied")
    parser.add_argument("--elevation-range", type=float, nargs=2, default=[-10.0, 35.0], metavar=("MIN", "MAX"), help="Deterministic per-view elevation range in degrees")
    parser.add_argument("--max-assets", type=int, default=0, help="0 means all approved assets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--randomize-lighting", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--perspective-probability", type=float, default=0.20, help="Fraction of views rendered with perspective projection rather than orthographic")
    parser.add_argument("--hdri-manifest", type=Path, default=None, help="Optional rights-cleared HDRI manifest CSV with path, license, author, attribution, commercial_use_allowed, source_url")
    parser.add_argument("--engine", choices=("auto", "cycles", "eevee"), default="auto",
                        help="auto = Cycles (CPU) when there is no display (Colab/servers), EEVEE otherwise. "
                             "EEVEE needs an OpenGL context and crashes in headless environments.")
    parser.add_argument("--cycles-samples", type=int, default=24, help="Cycles samples per pixel")
    parser.add_argument("--cycles-device", choices=("auto", "cpu", "gpu"), default="auto",
                        help="auto = use NVIDIA OptiX/CUDA when available, otherwise CPU")
    parser.add_argument("--style", choices=("studio", "photo"), default="studio",
                        help="studio = isolated object on a neutral background (legacy). photo = photo-like scenes: procedural sky/indoor "
                             "lighting, ground with random materials and contact shadows, real lens (focal length, depth of field), "
                             "denoised filmic colour. Nothing external is needed (no HDRIs).")
    parser.add_argument("--ground-probability", type=float, default=0.6, help="photo style: fraction of views with a ground plane")
    return parser.parse_args(argv)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
    return rows



def load_hdri_manifest(path: Path | None) -> list[dict[str, str]]:
    """Load only explicitly licensed HDRIs; no collection-wide license inference."""
    if path is None:
        return []
    root = path.resolve().parent
    allowed = {"CC0-1.0", "CC-BY-4.0", "OWNED-CONSENT"}
    result: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "license", "author", "attribution", "commercial_use_allowed", "source_url"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"HDRI manifest missing columns: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, 2):
            license_name = row["license"].strip().upper()
            if license_name not in allowed:
                raise ValueError(f"HDRI line {line}: unsupported or non-commercial license {license_name!r}")
            if row["commercial_use_allowed"].strip().lower() not in {"1", "true", "yes"}:
                raise ValueError(f"HDRI line {line}: commercial_use_allowed must be true")
            if license_name in {"CC-BY-4.0", "OWNED-CONSENT"} and (not row["author"].strip() or not row["attribution"].strip()):
                raise ValueError(f"HDRI line {line}: author and attribution are required")
            candidate = (root / row["path"]).resolve()
            if root not in candidate.parents or not candidate.is_file():
                raise ValueError(f"HDRI line {line}: image path missing or outside manifest directory: {row['path']}")
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            result.append({
                "path": str(candidate), "license": license_name,
                "author": row["author"].strip(), "attribution": row["attribution"].strip(),
                "source_url": row["source_url"].strip(), "sha256": digest,
            })
    if not result:
        raise ValueError("HDRI manifest contains no approved assets")
    return result


def apply_hdri(scene: Any, record: dict[str, str]) -> None:
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("OMNIMESH_DatasetWorld")
        scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    background = nodes.get("Background")
    if background is None:
        raise RuntimeError("Blender world nodes do not contain a Background shader")
    environment = nodes.get("OMNIMESH_Environment")
    if environment is None:
        environment = nodes.new("ShaderNodeTexEnvironment")
        environment.name = "OMNIMESH_Environment"
        environment.label = "Rights-cleared OMNIMESH HDRI"
    environment.image = bpy.data.images.load(record["path"], check_existing=True)
    links = world.node_tree.links
    for link in list(links):
        if link.to_node == background and link.to_socket == background.inputs["Color"]:
            links.remove(link)
    links.new(environment.outputs["Color"], background.inputs["Color"])

def reset_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        # Do not remove linked datablocks that still have users.
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)


def import_asset(path: Path) -> list[Any]:
    ext = path.suffix.lower()
    before = set(bpy.context.scene.objects)
    if ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(path))
        else:
            bpy.ops.import_scene.obj(filepath=str(path))
    elif ext == ".stl":
        if hasattr(bpy.ops.wm, "stl_import"):
            bpy.ops.wm.stl_import(filepath=str(path))
        else:
            bpy.ops.import_mesh.stl(filepath=str(path))
    elif ext == ".ply":
        if hasattr(bpy.ops.wm, "ply_import"):
            bpy.ops.wm.ply_import(filepath=str(path))
        else:
            bpy.ops.import_mesh.ply(filepath=str(path))
    else:
        raise ValueError(f"Unsupported asset format: {ext}")
    created = [obj for obj in bpy.context.scene.objects if obj not in before and obj.type == "MESH"]
    if not created:
        raise ValueError("No mesh objects were imported")
    return created


def combine_and_normalize(objects: list[Any]) -> Any:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    active = objects[0]
    bpy.context.view_layer.objects.active = active
    bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    min_v = Vector((min(v[i] for v in corners) for i in range(3)))
    max_v = Vector((max(v[i] for v in corners) for i in range(3)))
    center = (min_v + max_v) * 0.5
    extent = max(max_v[i] - min_v[i] for i in range(3))
    if extent <= 1e-8:
        raise ValueError("Mesh has zero or near-zero size")
    scale = 1.8 / extent
    for vertex in obj.data.vertices:
        vertex.co = (vertex.co - center) * scale
    obj.location = (0.0, 0.0, 0.0)
    obj.data.update()
    return obj


def create_camera_and_lights(scene: Any, resolution: int) -> Any:
    camera_data = bpy.data.cameras.new("OMNIMESH_DatasetCamera")
    camera = bpy.data.objects.new("OMNIMESH_DatasetCamera", camera_data)
    scene.collection.objects.link(camera)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2.25
    camera.location = (0.0, -3.4, 0.7)
    camera.rotation_euler = (Vector((0.0, 0.0, 0.0)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera

    light_data = bpy.data.lights.new("OMNIMESH_Key", type="AREA")
    light = bpy.data.objects.new("OMNIMESH_Key", light_data)
    scene.collection.objects.link(light)
    light.location = (3.5, -4.5, 5.0)
    light.data.energy = 850.0
    light.data.shape = "DISK"
    light.data.size = 4.0
    light.rotation_euler = (Vector((0.0, 0.0, 0.0)) - light.location).to_track_quat("-Z", "Y").to_euler()

    fill_data = bpy.data.lights.new("OMNIMESH_Fill", type="AREA")
    fill = bpy.data.objects.new("OMNIMESH_Fill", fill_data)
    scene.collection.objects.link(fill)
    fill.location = (-4.0, -1.0, 2.0)
    fill.data.energy = 300.0
    fill.data.size = 5.0
    fill.rotation_euler = (Vector((0.0, 0.0, 0.0)) - fill.location).to_track_quat("-Z", "Y").to_euler()

    world = bpy.data.worlds.new("OMNIMESH_NeutralWorld") if not bpy.data.worlds else bpy.data.worlds[0]
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.24, 0.24, 0.24, 1.0)
        bg.inputs["Strength"].default_value = 0.8

    import os
    engine_choice = ENGINE_CHOICE
    if engine_choice == "auto":
        engine_choice = "eevee" if os.environ.get("DISPLAY") else "cycles"
    if engine_choice == "cycles":
        scene.render.engine = "CYCLES"
        scene.cycles.samples = int(CYCLES_SAMPLES)
        scene.cycles.use_denoising = False
        scene.cycles.max_bounces = 4
        scene.cycles.device = "CPU"
        if CYCLES_DEVICE in {"auto", "gpu"}:
            try:
                addon = bpy.context.preferences.addons.get("cycles")
                prefs = addon.preferences if addon else None
                selected = None
                if prefs is not None:
                    for backend in ("OPTIX", "CUDA"):
                        try:
                            prefs.compute_device_type = backend
                            prefs.get_devices()
                            devices = list(getattr(prefs, "devices", []))
                            gpu_devices = [d for d in devices if str(getattr(d, "type", "")).upper() in {"OPTIX", "CUDA"}]
                            if gpu_devices:
                                for device in devices:
                                    device.use = device in gpu_devices
                                selected = backend
                                break
                        except Exception:
                            continue
                if selected:
                    scene.cycles.device = "GPU"
                    print(f"OMNIMESH Blender rendering device: GPU ({selected})", flush=True)
                elif CYCLES_DEVICE == "gpu":
                    raise RuntimeError("Blender Cycles GPU requested, but no CUDA/OptiX device was found.")
                else:
                    print("OMNIMESH Blender rendering device: CPU fallback (no OptiX/CUDA device found)", flush=True)
            except Exception as exc:
                if CYCLES_DEVICE == "gpu":
                    raise
                print(f"OMNIMESH Blender GPU initialization failed; using CPU: {exc}", flush=True)
    else:
        try:
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        except TypeError:
            scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.compression = 15
    return camera


# --------------------------------------------------------------------------- photo style
def _set_enum(owner: Any, prop: str, candidates: tuple[str, ...]) -> str | None:
    for value in candidates:
        try:
            setattr(owner, prop, value)
            return value
        except (TypeError, ValueError, AttributeError):
            continue
    return None


def photo_world(scene: Any, rng: random.Random) -> dict:
    """Rebuild the world: physically based sky (daylight) or a flat/gradient indoor-like colour. No HDRI files."""
    world = scene.world or bpy.data.worlds.new("OMNIMESH_PhotoWorld")
    scene.world = world
    world.use_nodes = True
    tree = world.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputWorld")
    background = tree.nodes.new("ShaderNodeBackground")
    tree.links.new(background.outputs["Background"], output.inputs["Surface"])
    meta: dict = {}
    if rng.random() < 0.6:
        sky = tree.nodes.new("ShaderNodeTexSky")
        kind = _set_enum(sky, "sky_type", ("MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "NISHITA"))
        if kind:
            for prop, value in (("sun_elevation", math.radians(rng.uniform(8.0, 72.0))), ("sun_rotation", math.radians(rng.uniform(0.0, 360.0))),
                                ("air_density", rng.uniform(0.6, 1.6)), ("dust_density", rng.uniform(0.2, 3.0)), ("ozone_density", rng.uniform(0.8, 1.6))):
                try:
                    setattr(sky, prop, value)
                except (AttributeError, TypeError):
                    pass
            tree.links.new(sky.outputs["Color"], background.inputs["Color"])
            background.inputs["Strength"].default_value = rng.uniform(0.5, 1.4)
            meta = {"world": "sky", "sun_elevation_degrees": math.degrees(getattr(sky, "sun_elevation", 0.0))}
            return meta
    base = rng.uniform(0.08, 0.6)
    tint = [rng.uniform(0.75, 1.15) for _ in range(3)]
    background.inputs["Color"].default_value = (*[min(0.9, base * c) for c in tint], 1.0)
    background.inputs["Strength"].default_value = rng.uniform(0.5, 1.3)
    return {"world": "flat"}


def make_ground(scene: Any, z_min: float) -> Any:
    bpy.ops.mesh.primitive_plane_add(size=80.0, location=(0.0, 0.0, z_min))
    ground = bpy.context.active_object
    ground.name = "OMNIMESH_Ground"
    material = bpy.data.materials.new("OMNIMESH_GroundMaterial")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    coord = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    wave = nodes.new("ShaderNodeTexWave")
    checker = nodes.new("ShaderNodeTexChecker")
    ramp = nodes.new("ShaderNodeValToRGB")
    bump = nodes.new("ShaderNodeBump")
    for tex in (noise, wave, checker):
        links.new(coord.outputs["Object"], tex.inputs["Vector"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    ground.data.materials.append(material)
    ground["omnimesh_nodes"] = "noise,wave,checker,ramp,bsdf,bump"
    return ground


def randomize_ground(ground: Any, rng: random.Random) -> dict:
    nodes = ground.data.materials[0].node_tree.nodes
    links = ground.data.materials[0].node_tree.links
    noise = next(n for n in nodes if n.bl_idname == "ShaderNodeTexNoise")
    wave = next(n for n in nodes if n.bl_idname == "ShaderNodeTexWave")
    checker = next(n for n in nodes if n.bl_idname == "ShaderNodeTexChecker")
    ramp = next(n for n in nodes if n.bl_idname == "ShaderNodeValToRGB")
    bsdf = next(n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    bump = next(n for n in nodes if n.bl_idname == "ShaderNodeBump")
    kind = rng.choice(("noise", "noise", "wave", "checker", "flat"))
    for link in list(links):
        if link.to_node == ramp and link.to_socket.name == "Fac":
            links.remove(link)
    source = {"noise": noise.outputs["Fac"], "wave": wave.outputs["Fac"], "checker": checker.outputs["Fac"]}.get(kind)
    if source is not None:
        links.new(source, ramp.inputs["Fac"])
    noise.inputs["Scale"].default_value = rng.uniform(1.5, 40.0)
    noise.inputs["Detail"].default_value = rng.uniform(2.0, 12.0)
    wave.inputs["Scale"].default_value = rng.uniform(1.0, 12.0)
    wave.inputs["Distortion"].default_value = rng.uniform(0.0, 8.0)
    checker.inputs["Scale"].default_value = rng.uniform(1.0, 10.0)
    base = rng.uniform(0.04, 0.7)
    tint = [rng.uniform(0.7, 1.2) for _ in range(3)]
    ramp.color_ramp.elements[0].color = (*[min(0.95, base * c) for c in tint], 1.0)
    ramp.color_ramp.elements[1].color = (*[min(0.95, base * rng.uniform(0.35, 1.9) * c) for c in tint], 1.0)
    bsdf.inputs["Roughness"].default_value = rng.uniform(0.25, 0.95)
    bump.inputs["Strength"].default_value = rng.uniform(0.0, 0.6)
    return {"ground_texture": kind}


def photo_camera_and_render(scene: Any, camera: Any, mesh_obj: Any, rng: random.Random, use_perspective: bool) -> dict:
    """Real-lens behaviour: depth of field + filmic/AgX exposure and denoising."""
    meta: dict = {}
    if use_perspective:
        camera.data.dof.use_dof = True
        camera.data.dof.focus_object = mesh_obj
        camera.data.dof.aperture_fstop = rng.uniform(2.8, 16.0)
        meta["aperture_fstop"] = float(camera.data.dof.aperture_fstop)
    else:
        camera.data.dof.use_dof = False
    scene.view_settings.view_transform = "Standard"
    _set_enum(scene.view_settings, "view_transform", ("AgX", "Filmic", "Standard"))
    scene.view_settings.exposure = rng.uniform(-0.6, 0.6)
    meta["exposure"] = float(scene.view_settings.exposure)
    if scene.render.engine == "CYCLES":
        scene.cycles.use_denoising = True
        _set_enum(scene.cycles, "denoiser", ("OPENIMAGEDENOISE",))
    return meta


def main() -> None:
    args = cli_args()
    global ENGINE_CHOICE, CYCLES_SAMPLES, CYCLES_DEVICE
    ENGINE_CHOICE, CYCLES_SAMPLES, CYCLES_DEVICE = args.engine, args.cycles_samples, args.cycles_device
    if args.views < 1 or args.views > 64:
        raise ValueError("--views must be between 1 and 64")
    if args.elevation_range[0] >= args.elevation_range[1] or args.elevation_range[0] < -45 or args.elevation_range[1] > 75:
        raise ValueError("--elevation-range must be increasing and remain within -45..75 degrees")
    if not 0.0 <= args.perspective_probability <= 1.0:
        raise ValueError("--perspective-probability must be within [0,1]")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(args.manifest.resolve())
    hdri_records = load_hdri_manifest(args.hdri_manifest.resolve() if args.hdri_manifest else None)
    if args.max_assets > 0:
        rows = rows[:args.max_assets]

    manifest_out = output / "rendered_assets.jsonl"
    failures = []
    with manifest_out.open("w", encoding="utf-8") as manifest_handle:
        for index, row in enumerate(rows, 1):
            asset_id = str(row["asset_id"])
            asset_path = Path(row["asset_path"]).resolve()
            asset_dir = output / "objects" / asset_id
            asset_dir.mkdir(parents=True, exist_ok=True)
            print(f"[{index}/{len(rows)}] Rendering {asset_id}: {asset_path}", flush=True)
            try:
                if asset_path.suffix.lower() not in SUPPORTED or not asset_path.is_file():
                    raise ValueError("Asset file missing or unsupported")
                reset_scene()
                imported = import_asset(asset_path)
                mesh_obj = combine_and_normalize(imported)
                scene = bpy.context.scene
                camera = create_camera_and_lights(scene, args.resolution)

                mesh_path = asset_dir / "normalized.glb"
                bpy.ops.object.select_all(action="DESELECT")
                mesh_obj.select_set(True)
                bpy.context.view_layer.objects.active = mesh_obj
                bpy.ops.export_scene.gltf(
                    filepath=str(mesh_path), export_format="GLB", use_selection=True,
                    export_apply=True, export_materials="EXPORT",
                )

                radius = 3.4
                photo = args.style == "photo"
                ground = None
                if photo:
                    z_min = min(vertex.co.z for vertex in mesh_obj.data.vertices)
                    ground = make_ground(scene, z_min)
                view_rows = []
                for view_index in range(args.views):
                    # Deterministic per-object/per-view domain randomization.
                    rng = random.Random(f"{args.seed}:{asset_id}:{view_index}")
                    azimuth = (360.0 * view_index) / args.views
                    elevation_degrees = rng.uniform(args.elevation_range[0], args.elevation_range[1])
                    use_ground = photo and rng.random() < args.ground_probability
                    if use_ground:
                        elevation_degrees = max(elevation_degrees, rng.uniform(6.0, 14.0))
                    elevation = math.radians(elevation_degrees)
                    az = math.radians(azimuth)
                    selected_hdri = None
                    use_perspective = rng.random() < (0.9 if photo else args.perspective_probability)
                    view_radius = radius
                    if use_perspective:
                        camera.data.type = "PERSP"
                        camera.data.lens = rng.uniform(35.0, 85.0) if photo else rng.uniform(45.0, 70.0)
                        if photo:   # keep the whole object in frame for any focal length (sensor 36 mm)
                            view_radius = 1.25 * camera.data.lens / 18.0
                        camera.data.sensor_width = 36.0
                        camera.data.clip_start = 0.01
                        camera.data.clip_end = 100.0
                    else:
                        camera.data.type = "ORTHO"
                        camera.data.ortho_scale = rng.uniform(2.05, 2.45)
                    if args.randomize_lighting:
                        if hdri_records:
                            selected_hdri = rng.choice(hdri_records)
                            apply_hdri(scene, selected_hdri)
                        world_bg = scene.world.node_tree.nodes.get("Background") if scene.world and scene.world.use_nodes else None
                        if world_bg:
                            if selected_hdri is None:
                                base = rng.uniform(0.10, 0.38)
                                tint = [rng.uniform(0.82, 1.12) for _ in range(3)]
                                world_bg.inputs["Color"].default_value = (*[min(0.65, base * channel) for channel in tint], 1.0)
                            world_bg.inputs["Strength"].default_value = rng.uniform(0.45, 1.15)
                        key = bpy.data.objects.get("OMNIMESH_Key")
                        fill = bpy.data.objects.get("OMNIMESH_Fill")
                        if key:
                            key.data.energy = rng.uniform(450.0, 1500.0)
                            key.data.color = tuple(rng.uniform(0.82, 1.0) for _ in range(3))
                            key.location.x = rng.uniform(2.6, 4.4) * rng.choice((-1, 1))
                            key.location.y = rng.uniform(-5.0, -3.0)
                            key.location.z = rng.uniform(3.0, 6.0)
                            key.rotation_euler = (Vector((0.0, 0.0, 0.0)) - key.location).to_track_quat("-Z", "Y").to_euler()
                        if fill:
                            fill.data.energy = rng.uniform(120.0, 650.0)
                            fill.data.color = tuple(rng.uniform(0.82, 1.0) for _ in range(3))
                        if not use_perspective:
                            camera.data.ortho_scale = rng.uniform(2.05, 2.45)
                    photo_meta: dict = {}
                    if photo:
                        photo_meta.update(photo_world(scene, rng))
                        if ground is not None:
                            ground.hide_render = not use_ground
                            if use_ground:
                                photo_meta.update(randomize_ground(ground, rng))
                        photo_meta["ground"] = bool(use_ground)
                        photo_meta.update(photo_camera_and_render(scene, camera, mesh_obj, rng, use_perspective))
                        if args.randomize_lighting and photo_meta.get("world") == "sky":
                            for light_name in ("OMNIMESH_Key", "OMNIMESH_Fill"):   # the sun already lights the scene
                                light = bpy.data.objects.get(light_name)
                                if light:
                                    light.data.energy *= 0.35
                    camera.location = (
                        view_radius * math.cos(elevation) * math.sin(az),
                        -view_radius * math.cos(elevation) * math.cos(az),
                        view_radius * math.sin(elevation),
                    )
                    camera.rotation_euler = (Vector((0.0, 0.0, 0.0)) - camera.location).to_track_quat("-Z", "Y").to_euler()
                    camera.rotation_euler.rotate_axis("Z", math.radians(rng.uniform(-3.0, 3.0)))
                    image_path = asset_dir / f"view_{view_index:03d}.png"
                    scene.render.filepath = str(image_path)
                    bpy.ops.render.render(write_still=True)
                    view_rows.append({
                        "view_id": view_index,
                        "image_path": str(image_path),
                        "azimuth_degrees": azimuth,
                        "elevation_degrees": elevation_degrees,
                        "camera_projection": "perspective" if use_perspective else "orthographic",
                        "camera_focal_length_mm": float(camera.data.lens) if use_perspective else None,
                        "camera_roll_degrees": float(math.degrees(camera.rotation_euler.z)),
                        "hdri": selected_hdri,
                        "style": args.style,
                        **photo_meta,
                    })

                digest = hashlib.sha256()
                with asset_path.open("rb") as source_file:
                    for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                        digest.update(chunk)
                source_hash = digest.hexdigest()
                output_row = {
                    **row,
                    "mesh_path": str(mesh_path),
                    "views": view_rows,
                    "source_sha256": source_hash,
                    "render_resolution": args.resolution,
                    "normalization": "centered_unit_cube_max_extent_1.8",
                    "domain_randomization": bool(args.randomize_lighting),
                    "hdri_manifest": str(args.hdri_manifest.resolve()) if args.hdri_manifest else None,
                    "hdri_count": len(hdri_records),
                    "camera_elevation_range_degrees": list(args.elevation_range),
                    "render_seed": args.seed,
                    "render_style": args.style,
                }
                manifest_handle.write(json.dumps(output_row, ensure_ascii=False) + "\n")
                manifest_handle.flush()
            except Exception as exc:
                failures.append({"asset_id": asset_id, "asset_path": str(asset_path), "error": f"{type(exc).__name__}: {exc}"})
                print(f"  SKIPPED: {type(exc).__name__}: {exc}", flush=True)

    (output / "render_failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done. rendered={len(rows) - len(failures)} failed={len(failures)} manifest={manifest_out}", flush=True)


if __name__ == "__main__":
    main()
