"""Prepare object-isolated real-photo train/validation/test data for Core fine-tuning."""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from audit_asset_manifest import ALLOWED_LICENSES, truthy
from build_npz_dataset import assign_splits, compact_sparse_target, load_mesh, load_confidence, voxel_targets, _vertex_rgba, _vertex_material_channel

OWNED_LICENSES = {"OWNED-CONSENT", "USER-OWNED-CONSENT"}
REQUIRED = {
    "object_id", "image_path", "mesh_path", "source", "source_url",
    "commercial_use_allowed", "photo_rights_confirmed", "mesh_rights_confirmed",
    "real_photo_confirmed", "azimuth_degrees", "elevation_degrees", "category",
}


def _normalize_license(value: str) -> str:
    text = (value or "").strip()
    if text in OWNED_LICENSES:
        return "OWNED-CONSENT"
    return ALLOWED_LICENSES.get(text, "")


def prepare(
    manifest_path: Path,
    source_root: Path,
    output_root: Path,
    resolution: int,
    seed: int,
    train_percent: int,
    validation_percent: int,
    overlap_roots: list[Path],
    remove_background: bool = False,
) -> dict[str, Any]:
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    remove_fn = None
    if remove_background:
        try:
            from rembg import remove as remove_fn
        except ImportError as exc:
            raise RuntimeError("--remove-background requires rembg. Install training/requirements-research.txt first.") from exc
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED - fields
        if missing:
            raise ValueError(f"Real-photo CSV missing columns: {', '.join(sorted(missing))}")
        if "license" not in fields and not {"image_license", "mesh_license"}.issubset(fields):
            raise ValueError("Real-photo CSV must provide legacy `license` or both `image_license` and `mesh_license` columns")
        for line, raw in enumerate(reader, 2):
            row = dict(raw)
            object_id = str(row.get("object_id", "")).strip()
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}", object_id):
                raise ValueError(f"Line {line}: invalid object_id")
            # Keep rights for the photograph and the ground-truth mesh separate.
            # Older CSVs can still use the legacy `license` field for both.
            fallback_license = str(row.get("license", ""))
            photo_license = _normalize_license(str(row.get("image_license") or fallback_license))
            mesh_license = _normalize_license(str(row.get("mesh_license") or fallback_license))
            if not photo_license or not mesh_license:
                raise ValueError(f"Line {line}: image_license and mesh_license must each be CC0-1.0, CC-BY-4.0 or explicitly owned OWNED-CONSENT")
            if not truthy(str(row.get("commercial_use_allowed", ""))):
                raise ValueError(f"Line {line}: commercial_use_allowed must be explicitly true for both photo and mesh")
            if not truthy(str(row.get("photo_rights_confirmed", ""))) or not truthy(str(row.get("mesh_rights_confirmed", ""))):
                raise ValueError(f"Line {line}: photo_rights_confirmed and mesh_rights_confirmed must both be true")
            if not truthy(str(row.get("real_photo_confirmed", ""))):
                raise ValueError(f"Line {line}: real_photo_confirmed must be true")
            photo_author = (row.get("image_author") or row.get("author") or "").strip()
            mesh_author = (row.get("mesh_author") or row.get("author") or "").strip()
            photo_attribution = (row.get("image_attribution") or row.get("attribution") or "").strip()
            mesh_attribution = (row.get("mesh_attribution") or row.get("attribution") or "").strip()
            if photo_license in {"CC-BY-4.0", "OWNED-CONSENT"} and (not photo_author or not photo_attribution):
                raise ValueError(f"Line {line}: photo license {photo_license} requires image_author and image_attribution (or legacy author/attribution fallback)")
            if mesh_license in {"CC-BY-4.0", "OWNED-CONSENT"} and (not mesh_author or not mesh_attribution):
                raise ValueError(f"Line {line}: mesh license {mesh_license} requires mesh_author and mesh_attribution (or legacy author/attribution fallback)")
            if not row.get("source", "").strip() or not row.get("source_url", "").strip():
                raise ValueError(f"Line {line}: source and source_url/provenance are required")
            for key in ("image_path", "mesh_path"):
                resolved = (source_root / row[key]).resolve()
                if source_root not in resolved.parents or not resolved.is_file():
                    raise ValueError(f"Line {line}: {key} is missing or outside source root: {row[key]}")
                row[key + "_resolved"] = resolved
            row["photo_license_normalized"] = photo_license
            row["mesh_license_normalized"] = mesh_license
            azimuth_raw = str(row.get("azimuth_degrees", "") or "").strip()
            elevation_raw = str(row.get("elevation_degrees", "") or "").strip()
            if bool(azimuth_raw) != bool(elevation_raw):
                raise ValueError(f"Line {line}: azimuth and elevation must both be provided or both be empty")
            explicit_pose = str(row.get("camera_pose_known", "") or "").strip().lower()
            if explicit_pose in {"0", "false", "no", "n"}:
                # Never interpret supplied or missing angles as trusted when explicitly false.
                camera_pose_known = False
            elif explicit_pose in {"1", "true", "yes", "y"}:
                if not azimuth_raw:
                    raise ValueError(f"Line {line}: camera_pose_known=true requires numeric azimuth and elevation")
                camera_pose_known = True
            elif explicit_pose:
                raise ValueError(f"Line {line}: invalid camera_pose_known value {explicit_pose!r}")
            else:
                camera_pose_known = bool(azimuth_raw)
            if azimuth_raw:
                try:
                    azimuth = float(azimuth_raw)
                    elevation = float(elevation_raw)
                except ValueError as exc:
                    raise ValueError(f"Line {line}: camera angles must be numeric when provided") from exc
                if not np.isfinite(azimuth) or not np.isfinite(elevation):
                    raise ValueError(f"Line {line}: camera angles must be finite")
                row["azimuth_degrees"] = azimuth if camera_pose_known else None
                row["elevation_degrees"] = elevation if camera_pose_known else None
            else:
                row["azimuth_degrees"] = None
                row["elevation_degrees"] = None
            row["camera_pose_known_bool"] = camera_pose_known
            grouped[object_id].append(row)

    if len(grouped) < 10:
        raise ValueError("At least 10 distinct real-photo objects are required for an initial object-level split; production benchmark needs >=100 test objects")

    ids = sorted(grouped)
    overlap: set[str] = set()
    for root in overlap_roots:
        for split_name in ("train", "validation", "test"):
            manifest = root.resolve() / split_name / "manifest.jsonl"
            if manifest.is_file():
                overlap |= {
                    str(json.loads(line).get("object_id", ""))
                    for line in manifest.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                }
    leaked = overlap & set(ids)
    if leaked:
        raise ValueError(f"Real-photo objects overlap supplied training data: {sorted(leaked)[:10]}")

    split_map = assign_splits(ids, seed=seed, train_pct=train_percent, val_pct=validation_percent)
    for split in ("train", "validation", "test"):
        target = output_root / split
        if target.exists():
            shutil.rmtree(target)
        (target / "objects").mkdir(parents=True, exist_ok=True)

    counts = {split: {"objects": 0, "views": 0} for split in ("train", "validation", "test")}
    failures: list[dict[str, str]] = []
    for object_id, views in sorted(grouped.items()):
        split = split_map[object_id]
        try:
            mesh_paths = {row["mesh_path_resolved"] for row in views}
            if len(mesh_paths) != 1:
                raise ValueError("All photographs of one object must reference the same ground-truth mesh")
            mesh = load_mesh(next(iter(mesh_paths)))
            mesh.apply_translation(-mesh.bounding_box.centroid)
            max_extent = float(np.max(mesh.extents))
            if max_extent <= 1e-8:
                raise ValueError("Ground-truth mesh has zero extent")
            mesh.apply_scale(1.8 / max_extent)
            target = voxel_targets(mesh, resolution)
            attribute_sampling_method = str(np.asarray(target.get("attribute_sampling_method", "unknown")).reshape(-1)[0])
            surface_mask = target.pop("surface_mask").astype(np.float16)[..., None]
            _, color_valid = _vertex_rgba(mesh)
            _, rough_valid = _vertex_material_channel(mesh, "roughness", 0.65)
            _, metal_valid = _vertex_material_channel(mesh, "metallic", 0.0)
            confidence_record = {
                "confidence_occupancy": 1.0,
                "confidence_materials": 0.0,
                "confidence_normals": 1.0,
                "confidence_base_color": float(color_valid),
                "confidence_roughness": float(rough_valid),
                "confidence_metallic": float(metal_valid),
                "confidence_opacity": float(color_valid),
            }
            confidence = load_confidence(confidence_record, resolution)
            for key, mask in confidence.items():
                if key != "confidence_occupancy":
                    mask *= surface_mask
            target.update(confidence)
            target["surface_mask"] = surface_mask
            target["sample_weight"] = np.asarray(1.0, dtype=np.float32)
            target["label_kind"] = np.asarray(["real_photo_ground_truth"])
            if resolution >= 128:
                target = compact_sparse_target(target, resolution, {"sample_weight": 1.0, "label_kind": "real_photo_ground_truth"})

            object_dir = output_root / split / "objects" / object_id
            object_dir.mkdir(parents=True, exist_ok=True)
            target_path = object_dir / "target.npz"
            np.savez_compressed(target_path, **target)
            rows_to_write = []
            for view_index, row in enumerate(views):
                source_image = row["image_path_resolved"]
                if remove_fn is not None:
                    import io
                    from PIL import Image
                    with Image.open(source_image) as opened:
                        result = remove_fn(opened.convert("RGBA"))
                    if isinstance(result, Image.Image):
                        rgba = result.convert("RGBA")
                    elif isinstance(result, (bytes, bytearray, memoryview)):
                        with Image.open(io.BytesIO(bytes(result))) as decoded:
                            rgba = decoded.convert("RGBA")
                    elif isinstance(result, np.ndarray):
                        rgba = Image.fromarray(np.asarray(result).astype(np.uint8)).convert("RGBA")
                    else:
                        raise TypeError(f"Unsupported rembg output type: {type(result).__name__}")
                    image_dst = object_dir / f"view_{view_index:03d}.png"
                    rgba.save(image_dst, format="PNG", optimize=True)
                else:
                    suffix = source_image.suffix.lower() or ".png"
                    image_dst = object_dir / f"view_{view_index:03d}{suffix}"
                    shutil.copy2(source_image, image_dst)
                rows_to_write.append({
                    "sample_id": f"{object_id}_view_{view_index:03d}",
                    "object_id": object_id,
                    "category": row.get("category") or "uncategorized",
                    "image": str(image_dst.relative_to(output_root / split)),
                    "target": str(target_path.relative_to(output_root / split)),
                    "target_frame": "object_canonical",
                    "view_id": view_index,
                    "azimuth_degrees": row["azimuth_degrees"],
                    "elevation_degrees": row["elevation_degrees"],
                    "camera_pose_known": row["camera_pose_known_bool"],
                    "camera_angle_mask": 1.0 if row["camera_pose_known_bool"] else 0.0,
                    "domain": "real_photo",
                    "attribute_sampling_method": attribute_sampling_method,
                    "source": row["source"],
                    "source_url": row["source_url"],
                    "license": row["photo_license_normalized"],
                    "photo_license": row["photo_license_normalized"],
                    "mesh_license": row["mesh_license_normalized"],
                    "author": row.get("author", ""),
                    "attribution": row.get("attribution", ""),
                    "photo_author": (row.get("image_author") or row.get("author") or "").strip(),
                    "mesh_author": (row.get("mesh_author") or row.get("author") or "").strip(),
                    "photo_attribution": (row.get("image_attribution") or row.get("attribution") or "").strip(),
                    "mesh_attribution": (row.get("mesh_attribution") or row.get("attribution") or "").strip(),
                    "photo_rights_confirmed": True,
                    "mesh_rights_confirmed": True,
                    "background_preprocessing": "rembg_local" if remove_fn is not None else "preserved_source_background",
                })
            manifest_out = output_root / split / "manifest.jsonl"
            with manifest_out.open("a", encoding="utf-8") as handle:
                for record in rows_to_write:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[split]["objects"] += 1
            counts[split]["views"] += len(rows_to_write)
        except Exception as exc:
            failures.append({"object_id": object_id, "reason": f"{type(exc).__name__}: {exc}"})

    report = {
        "format": "omnim-real-photo-dataset-v1",
        "resolution": resolution,
        "seed": seed,
        "object_level_split": counts,
        "failed_objects": failures,
        "object_overlap_with_existing_dataset_roots": False,
        "existing_object_ids_checked": len(overlap),
        "licence_policy": "Photo and mesh rights checked separately; both confirmations, commercial-use permission and per-rights-holder attribution are required",
        "background_removal": "rembg_local" if remove_fn is not None else "not_requested",
        "note": "The test split must remain untouched. Hold back at least 100 distinct objects for a production benchmark; a small split is only a smoke test.",
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "real_photo_dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not any(counts[s]["objects"] for s in counts):
        raise RuntimeError("No valid real-photo objects were converted")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build real-photo train/validation/test data with object-level isolation")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, choices=(64, 128), default=128)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--train-percent", type=int, default=70)
    parser.add_argument("--validation-percent", type=int, default=15)
    parser.add_argument("--overlap-training-data", type=Path, nargs="*", default=[])
    parser.add_argument("--remove-background", action="store_true", help="Run local rembg and store transparent PNGs; optional, requires downloaded rembg weights")
    args = parser.parse_args()
    if args.train_percent <= 0 or args.validation_percent <= 0 or args.train_percent + args.validation_percent >= 100:
        parser.error("train-percent and validation-percent must leave a non-empty test split")
    report = prepare(args.manifest, args.root, args.output, args.resolution, args.seed, args.train_percent, args.validation_percent, args.overlap_training_data, args.remove_background)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
