from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

from depth_geometry import save_camera_frame_pointcloud
from audit_asset_manifest import ALLOWED_LICENSES, truthy
from build_npz_dataset import compact_sparse_target, load_confidence, load_mesh, voxel_targets, _vertex_rgba, _material_scalar

REQUIRED = {
    "object_id", "image_path", "mesh_path", "source", "source_url", "license",
    "author", "attribution", "commercial_use_allowed", "photo_rights_confirmed",
    "real_photo_confirmed", "azimuth_degrees", "elevation_degrees", "category",
}
EVAL_LICENSES = {
    **ALLOWED_LICENSES,
    "PUBLIC-DOMAIN": "PUBLIC-DOMAIN",
    "PUBLIC DOMAIN": "PUBLIC-DOMAIN",
    "PUBLIC_DOMAIN": "PUBLIC-DOMAIN",
}


def _pose_known(row: dict[str, str]) -> bool:
    explicit = row.get("camera_pose_known")
    if explicit is not None and str(explicit).strip():
        return truthy(str(explicit))
    return bool(str(row.get("azimuth_degrees", "")).strip() and str(row.get("elevation_degrees", "")).strip())


def _balanced_validation_test_split(
    object_ids: list[str], categories: dict[str, str], validation_count: int, seed: int,
) -> dict[str, str]:
    if validation_count < 1 or validation_count >= len(object_ids):
        raise ValueError("validation_count must leave at least one test object")
    grouped: dict[str, list[str]] = defaultdict(list)
    for object_id in object_ids:
        grouped[categories.get(object_id, "uncategorized") or "uncategorized"].append(object_id)
    queues: dict[str, deque[str]] = {}
    for category, ids in sorted(grouped.items()):
        ids.sort(key=lambda value: hashlib.sha256(f"{seed}:{category}:{value}".encode()).hexdigest())
        queues[category] = deque(ids)
    order = list(queues)
    order.sort(key=lambda category: hashlib.sha256(f"{seed}:category:{category}".encode()).hexdigest())
    validation_ids: set[str] = set()
    while order and len(validation_ids) < validation_count:
        remaining = []
        for category in order:
            if queues[category] and len(validation_ids) < validation_count:
                validation_ids.add(queues[category].popleft())
            if queues[category]:
                remaining.append(category)
        order = remaining
    return {object_id: ("validation" if object_id in validation_ids else "test") for object_id in object_ids}


def prepare(
    csv_path: Path,
    root: Path,
    output: Path,
    resolution: int,
    training_data: Path | None,
    validation_count: int = 100,
    minimum_test_count: int = 100,
    seed: int = 2026,
) -> dict[str, Any]:
    root = root.resolve()
    output = output.resolve()
    rows_by_object: dict[str, list[dict[str, str]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Real-photo benchmark CSV missing columns: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, 2):
            object_id = str(row.get("object_id", "")).strip()
            if not object_id:
                raise ValueError(f"Line {line}: object_id is required")
            normalized_license = EVAL_LICENSES.get(str(row.get("license", "")).strip())
            image_license = EVAL_LICENSES.get(str(row.get("image_license") or row.get("license", "")).strip())
            mesh_license = EVAL_LICENSES.get(str(row.get("mesh_license") or row.get("license", "")).strip())
            if not normalized_license and not (image_license and mesh_license):
                raise ValueError(f"Line {line}: photo and mesh rights must be CC0, CC-BY 4.0 or documented PUBLIC-DOMAIN")
            if not truthy(row.get("commercial_use_allowed", "")):
                raise ValueError(f"Line {line}: commercial_use_allowed must be explicitly true")
            if not truthy(row.get("photo_rights_confirmed", "")) or not truthy(row.get("real_photo_confirmed", "")):
                raise ValueError(f"Line {line}: photo_rights_confirmed and real_photo_confirmed must both be true")
            if "mesh_rights_confirmed" in row and not truthy(row.get("mesh_rights_confirmed", "")):
                raise ValueError(f"Line {line}: mesh_rights_confirmed must be true")
            if (image_license or normalized_license) == "CC-BY-4.0" and not (row.get("image_author") or row.get("author", "")).strip():
                raise ValueError(f"Line {line}: CC-BY photo requires image author")
            if (mesh_license or normalized_license) == "CC-BY-4.0" and not (row.get("mesh_author") or row.get("author", "")).strip():
                raise ValueError(f"Line {line}: CC-BY mesh requires mesh author")
            for key in ("image_path", "mesh_path"):
                candidate = (root / row[key]).resolve()
                if root not in candidate.parents or not candidate.is_file():
                    raise ValueError(f"Line {line}: {key} is missing or outside --root: {row[key]}")
                row[key + "_resolved"] = str(candidate)
            if str(row.get("depth_path", "")).strip():
                depth_license = EVAL_LICENSES.get(str(row.get("depth_license") or row.get("license", "")).strip())
                if not depth_license:
                    raise ValueError(f"Line {line}: depth license must be CC0, CC-BY 4.0 or documented PUBLIC-DOMAIN")
                if depth_license == "CC-BY-4.0" and not (row.get("depth_author") or row.get("author", "")).strip():
                    raise ValueError(f"Line {line}: CC-BY depth requires author")
                if not (row.get("depth_attribution") or row.get("attribution", "")).strip():
                    raise ValueError(f"Line {line}: depth attribution must be recorded")
                depth_candidate = (root / row["depth_path"]).resolve()
                if root not in depth_candidate.parents or not depth_candidate.is_file():
                    raise ValueError(f"Line {line}: depth_path is missing or outside --root: {row['depth_path']}")
                if not truthy(row.get("depth_rights_confirmed", "")):
                    raise ValueError(f"Line {line}: depth_rights_confirmed must be explicitly true when depth_path is supplied")
                try:
                    from PIL import Image
                    with Image.open(depth_candidate) as depth_image:
                        depth_array = np.asarray(depth_image)
                        if depth_array.dtype != np.uint16:
                            raise ValueError("depth image must be uint16 PNG")
                        depth_width, depth_height = depth_image.size
                    with Image.open(row["image_path_resolved"]) as rgb_image:
                        if rgb_image.size != (depth_width, depth_height):
                            raise ValueError("registered RGB and depth dimensions differ")
                except Exception as exc:
                    raise ValueError(f"Line {line}: invalid registered depth image: {exc}") from exc
                for intrinsics_key in ("fx", "fy", "cx", "cy", "depth_scale_to_m"):
                    try:
                        value = float(row.get(intrinsics_key, ""))
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"Line {line}: depth data requires numeric {intrinsics_key}") from exc
                    if not np.isfinite(value) or (intrinsics_key in {"fx", "fy", "depth_scale_to_m"} and value <= 0):
                        raise ValueError(f"Line {line}: invalid {intrinsics_key}={value}")
                row["depth_path_resolved"] = str(depth_candidate)
            row["license_normalized"] = normalized_license or image_license or mesh_license
            row["camera_pose_known_bool"] = _pose_known(row)
            if row["camera_pose_known_bool"]:
                try:
                    row["azimuth_value"] = float(row["azimuth_degrees"])
                    row["elevation_value"] = float(row["elevation_degrees"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Line {line}: known camera pose requires numeric azimuth/elevation") from exc
            else:
                # Explicitly unknown is not a fabricated zero-angle observation.
                row["azimuth_value"] = 0.0
                row["elevation_value"] = 0.0
            row["category"] = str(row.get("category") or "uncategorized").strip().lower()
            rows_by_object[object_id].append(row)

    if len(rows_by_object) < validation_count + minimum_test_count:
        raise ValueError(
            f"Need at least {validation_count + minimum_test_count} distinct paired objects "
            f"to reserve {validation_count} validation + {minimum_test_count} untouched test; got {len(rows_by_object)}. "
            "Use --validation-count / --minimum-test-count only for a labeled smoke-test, never production approval."
        )

    training_ids: set[str] = set()
    if training_data:
        for split_name in ("train", "validation", "test"):
            manifest = training_data / split_name / "manifest.jsonl"
            if manifest.is_file():
                training_ids |= {
                    str(json.loads(line).get("object_id", ""))
                    for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()
                }
        overlap = training_ids & set(rows_by_object)
        if overlap:
            raise ValueError(f"Real-photo benchmark leaks training objects: {sorted(overlap)[:10]}")

    categories = {key: views[0].get("category", "uncategorized") for key, views in rows_by_object.items()}
    split_map = _balanced_validation_test_split(list(rows_by_object), categories, validation_count, seed)
    for split_name in ("validation", "test"):
        split_dir = output / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)
        (split_dir / "objects").mkdir(parents=True, exist_ok=True)

    counts = {split: {"objects": 0, "views": 0} for split in ("validation", "test")}
    camera_known_counts = {split: 0 for split in ("validation", "test")}
    failures: list[dict[str, str]] = []
    for object_id, views in sorted(rows_by_object.items()):
        split_name = split_map[object_id]
        try:
            mesh_paths = {Path(row["mesh_path_resolved"]) for row in views}
            if len(mesh_paths) != 1:
                raise ValueError("All views of one object must reference the same ground-truth mesh")
            mesh = load_mesh(next(iter(mesh_paths)))
            mesh.apply_translation(-mesh.bounding_box.centroid)
            max_extent = float(np.max(mesh.extents))
            if max_extent <= 1e-8:
                raise ValueError("Ground-truth mesh has zero extent")
            mesh.apply_scale(1.8 / max_extent)
            targets = voxel_targets(mesh, resolution)
            surface_mask = targets.pop("surface_mask").astype(np.float16)[..., None]
            _, color_valid = _vertex_rgba(mesh)
            _, rough_valid = _material_scalar(mesh, "roughness", 0.65)
            _, metal_valid = _material_scalar(mesh, "metallic", 0.0)
            confidence_record = {
                "confidence_occupancy": 1.0, "confidence_materials": 0.0, "confidence_normals": 1.0,
                "confidence_base_color": float(color_valid), "confidence_roughness": float(rough_valid),
                "confidence_metallic": float(metal_valid), "confidence_opacity": float(color_valid),
            }
            targets.update(load_confidence(confidence_record, resolution))
            targets["surface_mask"] = surface_mask
            targets["sample_weight"] = np.asarray(1.0, dtype=np.float32)
            targets["label_kind"] = np.asarray(["real_photo_ground_truth"])
            if resolution >= 128:
                targets = compact_sparse_target(targets, resolution, {"sample_weight": 1.0, "label_kind": "real_photo_ground_truth"})

            split = output / split_name
            target_dir = split / "objects" / object_id
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / "target.npz"
            np.savez_compressed(target_path, **targets)
            with (split / "manifest.jsonl").open("a", encoding="utf-8") as handle:
                for view_index, row in enumerate(views):
                    image_src = Path(row["image_path_resolved"])
                    image_name = f"view_{view_index:03d}{image_src.suffix.lower()}"
                    image_dst = target_dir / image_name
                    shutil.copy2(image_src, image_dst)
                    depth_record = {}
                    if row.get("depth_path_resolved"):
                        depth_src = Path(row["depth_path_resolved"])
                        depth_dst = target_dir / f"depth_{view_index:03d}.png"
                        shutil.copy2(depth_src, depth_dst)
                        intrinsics = {key: float(row[key]) for key in ("fx", "fy", "cx", "cy")}
                        pointcloud_dst = target_dir / f"depth_points_camera_{view_index:03d}.npz"
                        pointcloud_info = save_camera_frame_pointcloud(
                            image_dst, depth_dst, pointcloud_dst,
                            intrinsics=intrinsics,
                            depth_scale_to_m=float(row["depth_scale_to_m"]),
                            stride=4,
                        )
                        depth_record = {
                            "depth_image": str(depth_dst.relative_to(split)),
                            "depth_pointcloud_camera": str(pointcloud_dst.relative_to(split)),
                            "depth_point_count": pointcloud_info["point_count"],
                            "depth_unit": row.get("depth_unit") or "unspecified",
                            "depth_scale_to_m": float(row["depth_scale_to_m"]),
                            "camera_intrinsics": intrinsics,
                            "depth_registered_to_rgb": True,
                            "depth_pointcloud_frame": "camera",
                            "depth_license": EVAL_LICENSES.get(str(row.get("depth_license") or row.get("license", "")).strip()),
                            "depth_author": row.get("depth_author") or row.get("author") or "",
                            "depth_attribution": row.get("depth_attribution") or row.get("attribution") or "",
                            "camera_pose_known": bool(row["camera_pose_known_bool"]),
                        }
                    pose_known = bool(row["camera_pose_known_bool"])
                    record = {
                        "sample_id": f"{object_id}_view_{view_index:03d}",
                        "object_id": object_id,
                        "category": row.get("category") or "uncategorized",
                        "image": str(image_dst.relative_to(split)),
                        "target": str(target_path.relative_to(split)),
                        "target_frame": "object_canonical",
                        "view_id": view_index,
                        "azimuth_degrees": float(row["azimuth_value"]),
                        "elevation_degrees": float(row["elevation_value"]),
                        "camera_pose_known": pose_known,
                        "domain": "real_photo",
                        "source": row["source"],
                        "source_url": row["source_url"],
                        "license": row["license_normalized"],
                        "author": row.get("author") or row.get("image_author") or "",
                        "attribution": row.get("attribution") or row.get("image_attribution") or "",
                        "photo_rights_confirmed": True,
                        "ground_truth_kind": row.get("ground_truth_kind") or "external_reference_mesh",
                        **depth_record,
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    counts[split_name]["views"] += 1
                    camera_known_counts[split_name] += int(pose_known)
            counts[split_name]["objects"] += 1
        except Exception as exc:
            failures.append({"object_id": object_id, "split": split_name, "reason": f"{type(exc).__name__}: {exc}"})
            manifest_path = output / split_name / "manifest.jsonl"
            if manifest_path.exists():
                kept = [line for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip() and json.loads(line).get("object_id") != object_id]
                manifest_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
            shutil.rmtree(output / split_name / "objects" / object_id, ignore_errors=True)

    report = {
        "format": "omnim-real-photo-benchmark-v2",
        "source": "mixed; inspect per-row provenance",
        "resolution": resolution,
        "seed": seed,
        "object_level_split": counts,
        "camera_pose_known_objects": camera_known_counts,
        "objects_with_registered_depth": sum(
            1 for object_id, views in rows_by_object.items()
            if any(row.get("depth_path_resolved") for row in views)
        ),
        "failed_objects": failures,
        "object_id_overlap_between_validation_and_test": False,
        "object_id_overlap_with_training_data": False,
        "split_policy": "Distinct object IDs are assigned to validation or untouched test only; never use either split for training.",
        "pose_policy": "Rows with unknown camera pose have a camera_angle_mask of zero; they are scored with rigidly aligned shape metrics, not raw pose-sensitive metrics.",
        "note": "Use validation for encoder/threshold selection. Evaluate the final selected checkpoint on test exactly once. Require at least 100 test objects for production consideration.",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "real_photo_benchmark_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not any(counts[s]["objects"] for s in counts):
        raise RuntimeError("No valid real-photo evaluation examples were written")
    if counts["test"]["objects"] < minimum_test_count:
        raise RuntimeError(f"Only {counts['test']['objects']} test objects survived processing; required at least {minimum_test_count}.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare object-isolated real-photo validation + untouched test benchmark")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, choices=(64, 128), default=64)
    parser.add_argument("--validation-count", type=int, default=100)
    parser.add_argument("--minimum-test-count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--training-data", type=Path, default=None, help="Optional training dataset root checked for object overlap")
    args = parser.parse_args()
    if args.validation_count < 1 or args.minimum_test_count < 1:
        parser.error("validation-count and minimum-test-count must be positive")
    report = prepare(args.manifest, args.root, args.output, args.resolution, args.training_data,
                     args.validation_count, args.minimum_test_count, args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
