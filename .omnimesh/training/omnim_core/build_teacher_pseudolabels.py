from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image

from build_npz_dataset import assign_splits, compact_sparse_target, load_confidence, voxel_targets
import teacher_registry

SOURCE_LICENSES = {"CC0 1.0", "CC0-1.0", "CC-BY 4.0", "CC-BY-4.0", "CC BY 4.0"}
TRUTHY = {"true", "yes", "1"}


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="scene", process=True)
    mesh = loaded.to_geometry() if isinstance(loaded, trimesh.Scene) else loaded
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"Unsupported teacher mesh: {type(mesh).__name__}")
    mesh.remove_unreferenced_vertices()
    mesh.process(validate=True)
    if len(mesh.vertices) < 4 or len(mesh.faces) < 4 or not mesh.is_watertight:
        raise ValueError("Teacher mesh must be a non-empty watertight surface for voxel supervision")
    if not mesh.is_winding_consistent or not np.isfinite(mesh.vertices).all():
        raise ValueError("Teacher mesh has inconsistent winding or non-finite vertices")
    extent = float(np.max(mesh.extents))
    if extent <= 1e-8:
        raise ValueError("Teacher mesh has zero size")
    mesh.apply_translation(-mesh.bounding_box.centroid)
    mesh.apply_scale(1.8 / extent)
    return mesh


def validate_record(row: dict[str, Any]) -> None:
    required = [
        "sample_id", "object_id", "image_path", "mesh_path", "source", "source_url",
        "source_license", "commercial_use_allowed",
        "teacher_model", "teacher_version", "teacher_code_license", "teacher_weights_license",
        "teacher_output_permission_confirmed", "orientation_verified",
    ]
    missing = [key for key in required if str(row.get(key, "")).strip() == ""]
    if missing:
        raise ValueError(f"Missing fields: {', '.join(missing)}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}", str(row["object_id"]).strip()):
        raise ValueError("object_id may contain only letters, digits, dot, underscore and hyphen")
    if str(row["source_license"]).strip() not in SOURCE_LICENSES:
        raise ValueError("source_license must be CC0-1.0 or CC-BY-4.0 in the initial pipeline")
    if str(row["source_license"]).strip() in {"CC-BY 4.0", "CC-BY-4.0", "CC BY 4.0"} and not (str(row.get("source_author", "")).strip() and str(row.get("source_attribution", "")).strip()):
        raise ValueError("CC-BY teacher input images require source_author and source_attribution")
    if str(row["commercial_use_allowed"]).strip().lower() not in TRUTHY:
        raise ValueError("commercial_use_allowed must be true")
    if str(row["teacher_output_permission_confirmed"]).strip().lower() not in TRUTHY:
        raise ValueError("Review the teacher's code, checkpoint and output terms, then confirm teacher_output_permission_confirmed=true")
    if str(row["orientation_verified"]).strip().lower() not in TRUTHY:
        raise ValueError("orientation_verified must be true; teacher mesh must be aligned to canonical object coordinates")
    weight = float(row.get("sample_weight", 0.25))
    if not 0.0 < weight <= 1.0:
        raise ValueError("sample_weight must be in (0,1]")
    for key in ("confidence_occupancy", "confidence_materials", "confidence_normals"):
        value = float(row.get(key, 0.0 if key == "confidence_materials" else 1.0))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{key} must be in [0,1]")


def image_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def occupancy_iou(left: np.ndarray, right: np.ndarray) -> float:
    a, b = left > 0, right > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / max(1, int(union)))


def resolve_manifest_path(value: str, manifest_parent: Path) -> Path:
    path = Path(value).expanduser()
    return (manifest_parent / path).resolve() if not path.is_absolute() else path.resolve()


def make_target(
    consensus_mesh: trimesh.Trimesh,
    representative: dict[str, Any],
    resolution: int,
    agreement: float,
    sample_weight: float,
    target_path: Path,
) -> None:
    target = voxel_targets(consensus_mesh, resolution)
    surface_mask = target.pop("surface_mask").astype(np.float16)[..., None]
    confidence_record = dict(representative)
    confidence_record.setdefault("confidence_occupancy", min(1.0, agreement))
    confidence_record.setdefault("confidence_materials", 0.0)
    confidence_record.setdefault("confidence_normals", min(1.0, agreement))
    confidence = load_confidence(confidence_record, resolution)
    # Teacher material supervision is opt-in per channel. If a teacher only
    # predicts shape, appearance confidence remains zero and contributes no loss.
    for key in confidence:
        if key != "confidence_occupancy":
            confidence[key] *= surface_mask
    target.update(confidence)
    target["sample_weight"] = np.asarray(sample_weight, dtype=np.float32)
    target["label_kind"] = np.asarray(["teacher_pseudo"])
    if resolution >= 128:
        target = compact_sparse_target(target, resolution, {
            **representative,
            "sample_weight": sample_weight,
            "label_kind": "teacher_pseudo",
        })
    target_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target_path, **target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build confidence-masked, consensus-filtered teacher pseudo-labels for the single OMNIMESH student")
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL: one row per teacher prediction; multiple teachers should predict each canonical object")
    parser.add_argument("--output", type=Path, default=Path("data/teacher_pseudo"))
    parser.add_argument("--resolution", type=int, choices=(64, 128), default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-percent", type=int, default=80)
    parser.add_argument("--validation-percent", type=int, default=10)
    parser.add_argument("--min-teachers", type=int, default=2)
    parser.add_argument("--consensus-iou", type=float, default=0.55)
    parser.add_argument("--max-sample-weight", type=float, default=0.35)
    parser.add_argument("--allow-single-teacher", action="store_true", help="Allow a single teacher only at a very low maximum weight")
    parser.add_argument("--region", default=None, help="Build region (e.g. EU, US). If set, only teachers allowed by teacher_registry.py for that region are accepted (unknown teachers are rejected)")
    parser.add_argument("--ack", nargs="*", default=[], help="Teacher ids whose license you have reviewed (used with --region)")
    args = parser.parse_args()

    if args.min_teachers < 2 and not args.allow_single_teacher:
        parser.error("--min-teachers must be at least 2 unless --allow-single-teacher is explicit")
    if not 0.0 < args.consensus_iou <= 1.0 or not 0.0 < args.max_sample_weight <= 0.35:
        parser.error("consensus IoU must be (0,1], max sample weight must be (0,0.35]")
    if args.ack and not args.region:
        parser.error("--ack requires --region")
    registry = teacher_registry.load_registry() if args.region else None
    manifest_path = args.manifest.resolve()
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("Teacher manifest is empty")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejected_rows: list[dict[str, str]] = []
    for index, row in enumerate(rows, 1):
        try:
            validate_record(row)
            if registry is not None:
                allowed, why = teacher_registry.gate_manifest_row(row, args.region, args.ack, registry)
                if not allowed:
                    raise ValueError(f"Teacher license/region gate: {why}")
            row["_image_path"] = str(resolve_manifest_path(str(row["image_path"]), manifest_path.parent))
            row["_mesh_path"] = str(resolve_manifest_path(str(row["mesh_path"]), manifest_path.parent))
            if row.get("confidence_npz"):
                row["confidence_npz"] = str(resolve_manifest_path(str(row["confidence_npz"]), manifest_path.parent))
            image_path, mesh_path = Path(row["_image_path"]), Path(row["_mesh_path"])
            if not image_path.is_file() or not mesh_path.is_file():
                raise FileNotFoundError("image_path or mesh_path does not exist")
            # One canonical target is created per object from all aligned
            # teacher predictions and views. The dataset later groups those
            # view rows under target_frame=object_canonical.
            row["_image_hash"] = image_fingerprint(image_path)
            grouped[str(row["object_id"])].append(row)
        except Exception as exc:
            rejected_rows.append({"row": str(index), "sample_id": str(row.get("sample_id", "")), "reason": f"{type(exc).__name__}: {exc}"})

    object_ids = sorted(grouped)
    splits = assign_splits(object_ids, args.seed, args.train_percent, args.validation_percent)
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    handles = {}
    counts = {name: 0 for name in ("train", "validation", "test")}
    accepted_objects: set[str] = set()
    rejected_groups: list[dict[str, Any]] = []
    teacher_use: dict[str, int] = defaultdict(int)
    try:
        for split in counts:
            (output_root / split / "objects").mkdir(parents=True, exist_ok=True)
            handles[split] = (output_root / split / "manifest.jsonl").open("w", encoding="utf-8")

        for group_index, (object_id, group) in enumerate(sorted(grouped.items()), 1):
            split = splits[object_id]
            print(f"[{group_index}/{len(grouped)}] Consensus {object_id} -> {split}", flush=True)
            try:
                # A teacher can predict several input views. Count unique
                # model/version/photo predictions, not duplicate manifest rows.
                unique_teachers: dict[tuple[str, str, str], dict[str, Any]] = {}
                for row in group:
                    key = (str(row["teacher_model"]), str(row["teacher_version"]), str(row["_image_hash"]))
                    if key in unique_teachers:
                        raise ValueError(f"Duplicate prediction from teacher {key[0]} {key[1]} for the same image")
                    unique_teachers[key] = row
                independent_models = {(key[0], key[1]) for key in unique_teachers}
                if len(independent_models) < args.min_teachers:
                    if not (args.allow_single_teacher and len(independent_models) == 1):
                        raise ValueError(f"Only {len(independent_models)} independent teacher models; need {args.min_teachers}")

                candidates = []
                occupancy = []
                for teacher_key, row in unique_teachers.items():
                    mesh = load_mesh(Path(row["_mesh_path"]))
                    target = voxel_targets(mesh, args.resolution)
                    candidates.append((teacher_key, row, mesh))
                    occupancy.append(target["occupancy"])
                matrix = np.eye(len(candidates), dtype=np.float32)
                for i in range(len(candidates)):
                    for j in range(i + 1, len(candidates)):
                        matrix[i, j] = matrix[j, i] = occupancy_iou(occupancy[i], occupancy[j])
                agreement_to_others = matrix.sum(axis=1) - 1.0
                mean_agreement = agreement_to_others / max(1, len(candidates) - 1)
                medoid_index = int(np.argmax(mean_agreement))
                consensus_score = float(mean_agreement[medoid_index]) if len(candidates) > 1 else 0.0
                if len(candidates) > 1 and consensus_score < args.consensus_iou:
                    raise ValueError(f"Teacher geometry disagreement: medoid mean IoU {consensus_score:.3f} < {args.consensus_iou:.3f}")
                if len(independent_models) == 1:
                    consensus_score = 0.25

                _, representative, chosen_mesh = candidates[medoid_index]
                base_weight = min(float(row.get("sample_weight", 0.25)) for _, row, _ in candidates)
                sample_weight = min(args.max_sample_weight, base_weight * max(0.1, consensus_score))
                sample_id = str(representative.get("sample_id") or f"teacher-{group_index:06d}")
                target_dir = output_root / split / "objects" / object_id
                target_dir.mkdir(parents=True, exist_ok=True)
                target_path = target_dir / "target.npz"
                make_target(chosen_mesh, representative, args.resolution, consensus_score, sample_weight, target_path)

                teacher_records = []
                for teacher_key, row, _ in candidates:
                    teacher_use[f"{teacher_key[0]}@{teacher_key[1]}"] += 1
                    teacher_records.append({
                        "model": teacher_key[0], "version": teacher_key[1],
                        "code_license": row["teacher_code_license"],
                        "weights_license": row["teacher_weights_license"],
                        "output_permission_confirmed": True,
                    })
                # Use one image per unique view, even if several teachers
                # produced that view. Angles must describe a shared canonical frame.
                view_rows: dict[str, dict[str, Any]] = {}
                for row in group:
                    view_rows.setdefault(str(row["_image_hash"]), row)
                for view_index, view_row in enumerate(sorted(view_rows.values(), key=lambda item: (float(item.get("azimuth_degrees", 0.0)), str(item.get("sample_id", ""))))):
                    image_path = Path(view_row["_image_path"])
                    image_out = target_dir / f"view_{view_index:03d}.png"
                    with Image.open(image_path) as image:
                        image.convert("RGB").save(image_out, format="PNG", optimize=True)
                    manifest_row = {
                        "sample_id": f"{object_id}_teacher_view_{view_index:03d}",
                        "object_id": object_id,
                        "category": view_row.get("category", "uncategorized"),
                        "image": str(image_out.relative_to(output_root / split)),
                        "target": str(target_path.relative_to(output_root / split)),
                        "target_frame": "object_canonical",
                        "view_id": int(view_row.get("view_id", view_index)),
                        "azimuth_degrees": float(view_row.get("azimuth_degrees", 0.0)),
                        "elevation_degrees": float(view_row.get("elevation_degrees", 0.0)),
                        "sample_weight": sample_weight,
                        "label_kind": "teacher_pseudo",
                        "domain": "teacher_pseudo",
                        "source": view_row["source"],
                        "source_url": view_row["source_url"],
                        "license": view_row["source_license"],
                        "author": view_row["source_author"],
                        "attribution": view_row["source_attribution"],
                        "teacher_consensus_iou": consensus_score,
                        "teacher_count": len(candidates),
                        "teacher_provenance": teacher_records,
                    }
                    handles[split].write(json.dumps(manifest_row, ensure_ascii=False) + "\n")
                    counts[split] += 1
                accepted_objects.add(object_id)
            except Exception as exc:
                rejected_groups.append({"object_id": object_id, "teacher_count": len(group), "reason": f"{type(exc).__name__}: {exc}"})
                print(f"  REJECTED: {type(exc).__name__}: {exc}", flush=True)
    finally:
        for handle in handles.values():
            handle.close()

    report = {
        "resolution": args.resolution,
        "objects_seen": len(object_ids),
        "accepted_objects": len(accepted_objects),
        "accepted_view_rows": int(sum(counts.values())),
        "sample_counts": counts,
        "teacher_use": dict(teacher_use),
        "consensus_iou_threshold": args.consensus_iou,
        "max_pseudo_sample_weight": args.max_sample_weight,
        "rejected_groups": rejected_groups,
        "rejected_rows": rejected_rows,
        "important": "Teacher pseudo-labels are lower-weight than ground truth. Geometry disagreement causes rejection; appearance losses stay disabled unless explicit per-channel confidence is supplied. This is not a geometry fusion operation.",
    }
    (output_root / "teacher_pseudo_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not sum(counts.values()):
        raise SystemExit("No teacher pseudo-labels passed rights, alignment and consensus checks")


if __name__ == "__main__":
    main()
