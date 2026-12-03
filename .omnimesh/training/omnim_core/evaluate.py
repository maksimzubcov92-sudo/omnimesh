from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader

from dataset import CanonicalVoxelDataset
from model import OmniMeshCore


def surface_points(volume: np.ndarray) -> np.ndarray:
    binary = volume.astype(bool)
    if not binary.any():
        return np.empty((0, 3), dtype=np.float32)
    surface = binary & ~binary_erosion(binary, structure=np.ones((3, 3, 3), dtype=bool), border_value=0)
    return np.argwhere(surface).astype(np.float32)


def chamfer_and_fscore(pred: np.ndarray, target: np.ndarray, voxel_size: float) -> tuple[float, dict[str, float]]:
    pred_points = surface_points(pred)
    target_points = surface_points(target)
    thresholds = (1, 2, 5)
    if not len(pred_points) or not len(target_points):
        return float("inf"), {f"fscore_{n}_voxel": 0.0 for n in thresholds}
    pred_tree = cKDTree(pred_points)
    target_tree = cKDTree(target_points)
    p_to_t = target_tree.query(pred_points, k=1, workers=-1)[0] * voxel_size
    t_to_p = pred_tree.query(target_points, k=1, workers=-1)[0] * voxel_size
    chamfer = float(0.5 * (p_to_t.mean() + t_to_p.mean()))
    fscores = {}
    for threshold in thresholds:
        distance = threshold * voxel_size
        precision = float(np.mean(p_to_t <= distance))
        recall = float(np.mean(t_to_p <= distance))
        fscores[f"fscore_{threshold}_voxel"] = float(2 * precision * recall / max(precision + recall, 1e-12))
    return chamfer, fscores


def _world_surface_points(volume: np.ndarray) -> np.ndarray:
    """Convert Z,Y,X surface voxel indices to normalized world X,Y,Z."""
    resolution = int(volume.shape[0])
    zyx = surface_points(volume)
    if not len(zyx):
        return np.empty((0, 3), dtype=np.float64)
    xyz = zyx[:, ::-1].astype(np.float64)
    return ((xyz + 0.5) / resolution) * 2.0 - 1.0


def _pca_basis(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    centered = points - center
    covariance = centered.T @ centered / max(1, len(points) - 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    return center, vectors[:, order]


def rigid_icp_align(
    source: np.ndarray,
    target: np.ndarray,
    *,
    max_points: int = 2048,
    iterations: int = 18,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """PCA-initialized, multi-start point-to-point rigid ICP.

    This is used only when a real-photo benchmark has no camera extrinsics.
    It removes global pose differences for shape comparison; it does not
    recover camera calibration or establish an absolute object orientation.
    """
    from itertools import permutations, product

    source = np.asarray(source, dtype=np.float64).reshape(-1, 3)
    target = np.asarray(target, dtype=np.float64).reshape(-1, 3)
    if len(source) < 8 or len(target) < 8:
        raise ValueError("Rigid ICP requires at least eight surface points in both clouds")
    if len(source) > max_points:
        source = source[np.linspace(0, len(source) - 1, max_points, dtype=np.int64)]
    if len(target) > max_points:
        target = target[np.linspace(0, len(target) - 1, max_points, dtype=np.int64)]

    source_center, source_basis = _pca_basis(source)
    target_center, target_basis = _pca_basis(target)
    target_tree = cKDTree(target)
    best: tuple[float, np.ndarray, np.ndarray, dict[str, float]] | None = None

    for permutation in permutations(range(3)):
        permuted_source_basis = source_basis[:, permutation]
        for signs in product((-1.0, 1.0), repeat=3):
            signed_basis = permuted_source_basis @ np.diag(signs)
            rotation = target_basis @ signed_basis.T
            if np.linalg.det(rotation) < 0.0:
                continue
            translation = target_center - rotation @ source_center

            for _ in range(iterations):
                transformed = source @ rotation.T + translation
                distances, nearest = target_tree.query(transformed, k=1, workers=-1)
                # Drop the most distant 15% to reduce influence of topology
                # differences, partial scans and background fragments.
                cutoff = float(np.quantile(distances, 0.85))
                keep = distances <= max(cutoff, 1e-8)
                src_match = source[keep]
                dst_match = target[nearest[keep]]
                if len(src_match) < 6:
                    break
                src_mean = src_match.mean(axis=0)
                dst_mean = dst_match.mean(axis=0)
                covariance = (src_match - src_mean).T @ (dst_match - dst_mean)
                u, _, vt = np.linalg.svd(covariance)
                correction = np.eye(3)
                correction[2, 2] = np.linalg.det(vt.T @ u.T)
                rotation = vt.T @ correction @ u.T
                translation = dst_mean - rotation @ src_mean

            transformed = source @ rotation.T + translation
            source_tree = cKDTree(transformed)
            src_to_tgt = target_tree.query(transformed, k=1, workers=-1)[0]
            tgt_to_src = source_tree.query(target, k=1, workers=-1)[0]
            chamfer = float(0.5 * (src_to_tgt.mean() + tgt_to_src.mean()))
            precision = float(np.mean(src_to_tgt <= (2.0 / 128.0)))
            recall = float(np.mean(tgt_to_src <= (2.0 / 128.0)))
            fscore = float(2.0 * precision * recall / max(precision + recall, 1e-12))
            metrics = {"symmetric_chamfer_world_units": chamfer, "fscore_2_voxel_world_scale": fscore}
            if best is None or chamfer < best[0]:
                best = (chamfer, rotation.copy(), translation.copy(), metrics)

    if best is None:
        raise RuntimeError("Rigid ICP could not find a proper rotation")
    return best[1], best[2], best[3]


def aligned_occupancy_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Align a prediction to a pose-unknown reference, then score shape."""
    pred_surface = _world_surface_points(pred)
    target_surface = _world_surface_points(target)
    rotation, translation, icp_metrics = rigid_icp_align(pred_surface, target_surface)

    pred_zyx = np.argwhere(pred.astype(bool))
    resolution = int(pred.shape[0])
    pred_xyz = pred_zyx[:, ::-1].astype(np.float64)
    world_xyz = ((pred_xyz + 0.5) / resolution) * 2.0 - 1.0
    aligned_world = world_xyz @ rotation.T + translation
    grid_xyz = np.rint(((aligned_world + 1.0) * 0.5 * resolution) - 0.5).astype(np.int64)
    inside = np.all((grid_xyz >= 0) & (grid_xyz < resolution), axis=1)
    grid_zyx = grid_xyz[inside][:, ::-1]
    aligned = np.zeros_like(pred, dtype=bool)
    if len(grid_zyx):
        aligned[grid_zyx[:, 0], grid_zyx[:, 1], grid_zyx[:, 2]] = True
    target_bool = target.astype(bool)
    intersection = int(np.logical_and(aligned, target_bool).sum())
    union = int(np.logical_or(aligned, target_bool).sum())
    aligned_iou = float(intersection / max(1, union))
    direct_chamfer, direct_fscores = chamfer_and_fscore(aligned, target_bool, 2.0 / resolution)
    return {
        "aligned_occupancy_iou": aligned_iou,
        "aligned_symmetric_chamfer_world_units": direct_chamfer,
        "aligned_fscore_1_voxel": direct_fscores["fscore_1_voxel"],
        "aligned_fscore_2_voxel": direct_fscores["fscore_2_voxel"],
        "aligned_fscore_5_voxel": direct_fscores["fscore_5_voxel"],
        "icp_surface_chamfer_world_units": icp_metrics["symmetric_chamfer_world_units"],
    }


def weighted_mae(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float | None:
    weights = np.broadcast_to(mask, pred.shape)
    denominator = float(weights.sum())
    if denominator <= 0:
        return None
    return float((np.abs(pred - truth) * weights).sum() / denominator)


def mean_or_none(values: list[float | None]) -> float | None:
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(finite)) if finite else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OMNIMESH on object-isolated test data, including real-photo domain when supplied")
    parser.add_argument("--data", type=Path, required=True, help="Dataset root containing validation/ and/or test/ manifests")
    parser.add_argument("--split", choices=("validation", "test"), default="test", help="Use validation for model selection; reserve test for one final comparison")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/omnim_core_test"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--require-domain", choices=("any", "real_photo", "synthetic_render"), default="any")
    parser.add_argument("--max-views", type=int, default=4)
    args = parser.parse_args()
    if not 0.0 < args.threshold < 1.0 or args.batch_size < 1 or args.workers < 0 or not 1 <= args.max_views <= 8:
        parser.error("Invalid threshold, batch-size, workers or max-views")

    eval_dir = args.data / args.split
    if not eval_dir.is_dir():
        raise FileNotFoundError(f"Missing evaluation split: {eval_dir}")
    dataset = CanonicalVoxelDataset(eval_dir, augment=False, max_views=args.max_views)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint.get("format") != "omnim-core-student-v1":
        raise ValueError("Unsupported checkpoint format")
    model = OmniMeshCore(**checkpoint.get("model_config", {})).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    rows: list[dict] = []
    domain_counts: Counter[str] = Counter()
    domain_object_ids: dict[str, set[str]] = {}
    voxel_size = 2.0 / float(dataset.resolution)
    sample_cursor = 0
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            camera_angles = batch.get("camera_angles")
            view_mask = batch.get("view_mask")
            camera_angle_mask = batch.get("camera_angle_mask")
            if camera_angles is not None:
                camera_angles = camera_angles.to(device)
            if view_mask is not None:
                view_mask = view_mask.to(device)
            if camera_angle_mask is not None:
                camera_angle_mask = camera_angle_mask.to(device)
            prediction = model(
                images, camera_angles=camera_angles, view_mask=view_mask,
                camera_angle_mask=camera_angle_mask,
            )
            pred_occ = (torch.sigmoid(prediction["occupancy_logits"]) >= args.threshold).cpu().numpy()[:, 0]
            true_occ = (batch["occupancy"].numpy() >= 0.5)[:, 0]

            pred_color = prediction["base_color"].float().cpu().numpy()
            true_color = batch["base_color"].numpy()
            pred_roughness = prediction["roughness"].float().cpu().numpy()
            true_roughness = batch["roughness"].numpy()
            pred_metallic = prediction["metallic"].float().cpu().numpy()
            true_metallic = batch["metallic"].numpy()
            pred_opacity = prediction["opacity"].float().cpu().numpy()
            true_opacity = batch["opacity"].numpy()
            pred_normals = prediction["normals"].float().cpu().numpy()
            true_normals = batch["normals"].numpy()
            masks = {key: batch[key].numpy() for key in (
                "confidence_base_color", "confidence_roughness", "confidence_metallic",
                "confidence_opacity", "confidence_normals",
            )}

            for index in range(len(pred_occ)):
                group = dataset.groups[sample_cursor] if dataset.groups else []
                metadata = group[0] if group else {}
                domain = str(metadata.get("domain", "unknown"))
                object_id = str(metadata.get("object_id", f"sample-{sample_cursor}"))
                domain_counts[domain] += 1
                domain_object_ids.setdefault(domain, set()).add(object_id)
                if args.require_domain != "any" and domain != args.require_domain:
                    raise ValueError(f"Expected domain={args.require_domain}, but sample {object_id} has domain={domain}")

                valid_view_mask = batch["view_mask"][index].bool() if "view_mask" in batch else torch.ones_like(batch["camera_angles"][index, :, 0], dtype=torch.bool)
                group_depth_views = sum(1 for item in group if item.get("depth_image"))
                group_depth_points = sum(int(item.get("depth_point_count") or 0) for item in group)
                valid_angle_mask = batch.get("camera_angle_mask")
                pose_known = bool(metadata.get("camera_pose_known", False))
                if valid_angle_mask is not None:
                    pose_known = bool((valid_angle_mask[index].bool() | ~valid_view_mask).all())
                intersection = np.logical_and(pred_occ[index], true_occ[index]).sum()
                union = np.logical_or(pred_occ[index], true_occ[index]).sum()
                iou = float(intersection / max(1, union))
                chamfer, fscores = chamfer_and_fscore(pred_occ[index], true_occ[index], voxel_size)
                aligned_metrics = {}
                if not pose_known:
                    try:
                        aligned_metrics = aligned_occupancy_metrics(pred_occ[index], true_occ[index])
                    except Exception as exc:
                        aligned_metrics = {
                            "aligned_occupancy_iou": None,
                            "aligned_symmetric_chamfer_world_units": None,
                            "aligned_fscore_1_voxel": None,
                            "aligned_fscore_2_voxel": None,
                            "aligned_fscore_5_voxel": None,
                            "alignment_error": f"{type(exc).__name__}: {exc}",
                        }
                # Camera-pose-unknown scans have arbitrary global orientation.
                # Use rigidly aligned shape metrics for model selection; do not
                # let raw pose-sensitive overlap masquerade as reconstruction error.
                production_iou = iou if pose_known else aligned_metrics.get("aligned_occupancy_iou")
                production_chamfer = chamfer if pose_known else aligned_metrics.get("aligned_symmetric_chamfer_world_units")
                production_fscore_2 = fscores.get("fscore_2_voxel") if pose_known else aligned_metrics.get("aligned_fscore_2_voxel")
                occupied = true_occ[index][None].astype(np.float32)
                color_mask = occupied * np.clip(masks["confidence_base_color"][index], 0.0, 1.0)
                rough_mask = occupied * np.clip(masks["confidence_roughness"][index], 0.0, 1.0)
                metal_mask = occupied * np.clip(masks["confidence_metallic"][index], 0.0, 1.0)
                opacity_mask = occupied * np.clip(masks["confidence_opacity"][index], 0.0, 1.0)
                normal_mask = occupied * np.clip(masks["confidence_normals"][index], 0.0, 1.0)
                if not pose_known:
                    color_mask *= 0.0
                    rough_mask *= 0.0
                    metal_mask *= 0.0
                    opacity_mask *= 0.0
                    normal_mask *= 0.0

                pred_n = pred_normals[index] / np.maximum(np.linalg.norm(pred_normals[index], axis=0, keepdims=True), 1e-8)
                true_n = true_normals[index] / np.maximum(np.linalg.norm(true_normals[index], axis=0, keepdims=True), 1e-8)
                cosine = np.clip((pred_n * true_n).sum(axis=0, keepdims=True), -1.0, 1.0)
                angular_error = np.arccos(cosine) * (180.0 / np.pi)
                normal_denominator = float(normal_mask.sum())
                normal_angle = float((angular_error * normal_mask).sum() / normal_denominator) if normal_denominator > 0 else None

                rows.append({
                    "sample_index": sample_cursor,
                    "object_id": object_id,
                    "domain": domain,
                    "category": metadata.get("category", "uncategorized"),
                    "view_count": int(batch["view_mask"][index].sum()) if "view_mask" in batch else 1,
                    "camera_pose_known": pose_known,
                    "alignment_method": "camera_pose" if pose_known else ("rigid_icp_unknown_camera" if aligned_metrics else "rigid_icp_failed"),
                    "occupancy_iou": iou if pose_known else None,
                    "symmetric_chamfer_world_units": chamfer if pose_known and np.isfinite(chamfer) else None,
                    "production_shape_iou": production_iou,
                    "production_shape_chamfer_world_units": production_chamfer if production_chamfer is None or np.isfinite(production_chamfer) else None,
                    "production_fscore_2_voxel": production_fscore_2,
                    "ground_truth_kind": metadata.get("ground_truth_kind", "unknown"),
                    "has_registered_depth": group_depth_views > 0,
                    "registered_depth_views": group_depth_views,
                    "depth_point_count": group_depth_points,
                    "depth_pointcloud_frame": metadata.get("depth_pointcloud_frame"),
                    **fscores,
                    **aligned_metrics,
                    "base_color_mae": weighted_mae(pred_color[index], true_color[index], color_mask),
                    "roughness_mae": weighted_mae(pred_roughness[index], true_roughness[index], rough_mask),
                    "metallic_mae": weighted_mae(pred_metallic[index], true_metallic[index], metal_mask),
                    "opacity_mae": weighted_mae(pred_opacity[index], true_opacity[index], opacity_mask),
                    "normal_angular_error_degrees": normal_angle,
                })
                sample_cursor += 1

    if not rows:
        raise ValueError("Test split contains no evaluable objects")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "per_sample_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    keys = [
        "occupancy_iou", "symmetric_chamfer_world_units", "fscore_1_voxel", "fscore_2_voxel", "fscore_5_voxel",
        "aligned_occupancy_iou", "aligned_symmetric_chamfer_world_units", "aligned_fscore_1_voxel",
        "aligned_fscore_2_voxel", "aligned_fscore_5_voxel", "production_shape_iou",
        "production_shape_chamfer_world_units", "production_fscore_2_voxel", "base_color_mae", "roughness_mae", "metallic_mae",
        "opacity_mae", "normal_angular_error_degrees",
    ]
    checkpoint_digest = hashlib.sha256()
    with args.checkpoint.open("rb") as checkpoint_handle:
        while chunk := checkpoint_handle.read(1024 * 1024):
            checkpoint_digest.update(chunk)
    summary = {
        "format": "omnim-evaluation-v4",
        "split": args.split,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_digest.hexdigest(),
        "test_samples": len(rows),
        "test_objects": len({row["object_id"] for row in rows}),
        "domain_counts": dict(domain_counts),
        "domain_object_counts": {domain: len(object_ids) for domain, object_ids in domain_object_ids.items()},
        "camera_pose_unknown_objects": len({row["object_id"] for row in rows if not row["camera_pose_known"]}),
        "camera_pose_known_objects": len({row["object_id"] for row in rows if row["camera_pose_known"]}),
        "objects_with_registered_depth": len({row["object_id"] for row in rows if row.get("has_registered_depth")}),
        "registered_depth_views": sum(int(row.get("registered_depth_views") or 0) for row in rows),
        "ground_truth_kind_counts": dict(Counter(str(row.get("ground_truth_kind", "unknown")) for row in rows)),
        "metrics_mean": {key: mean_or_none([row.get(key) for row in rows]) for key in keys},
        "threshold": args.threshold,
        "voxel_resolution": dataset.resolution,
        "voxel_size_world_units": voxel_size,
        "device": str(device),
        "clip_render_similarity": None,
        "clip_note": "Not computed by this evaluator. It requires a consistent renderer/camera calibration and an explicitly licensed image encoder; do not substitute a generic image embedding score.",
        "note": "Blender synthetic renders and real photographs are reported as separate domains. For pose-unknown RGB frames, production_shape_* uses rigid ICP alignment to the paired same-scan mesh; raw pose-sensitive metrics are null. Registered RGB-D depth point clouds are preserved in the benchmark and counted here, but this evaluator does not yet score a separate per-view depth-consistency metric. PBR and normal metrics are not scored without a known camera pose and aligned surface attributes. Redwood meshes are same-scan reconstructions, not perfect metrology ground truth.",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
