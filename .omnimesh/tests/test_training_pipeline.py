import json
import csv
import sys
import zipfile
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = ROOT / "training" / "omnim_core"
sys.path.insert(0, str(TRAINING_DIR))

from audit_asset_manifest import audit_manifest
from build_npz_dataset import assign_splits, voxel_targets, interpolate_vertex_values_on_surface, compact_sparse_target
from dataset import CanonicalVoxelDataset, collate_sparse_targets
from train import (
    loss_for_batch, occupancy_losses, limit_object_groups, build_sparse_refinement_mask,
    sparse_targets_loss_for_batch, batch_iou_sparse, move_batch_to_device,
    _atomic_json_write, _save_training_preview, active_loss_descriptions,
)
from model import Sparse128Refine3D, OmniMeshCore, Dense128Refine3D
import build_teacher_pseudolabels
import dedupe_render_embeddings
import clean_asset_manifest
import prepare_real_photo_dataset
import prepare_real_photo_eval
import download_redwood_real_eval
from depth_geometry import depth_rgb_to_camera_points
import select_encoder_default
import encoder_ablation
from evaluate import aligned_occupancy_metrics
from texture_baker import world_normals_to_tangent_space


class TrainingPipelineTests(unittest.TestCase):

    def test_encoder_ablation_requires_training_loss_to_fall(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root / "core.history.csv"
            history.write_text(
                "stage,epoch,train_loss,validation_loss,validation_iou,learning_rate,backbone_learning_rate\n"
                "geometry_pretrain,1,1.0,1.2,0.1,0.001,0.0001\n"
                "geometry_pretrain,2,0.9,1.1,0.12,0.0009,0.0001\n"
                "geometry_pretrain,3,0.7,1.4,0.14,0.0008,0.0001\n"
                "geometry_pretrain,4,0.6,1.5,0.15,0.0007,0.0001\n",
                encoding="utf-8",
            )
            report = encoder_ablation.summarize_loss_trend(history)
            self.assertTrue(report["train_loss_decreased"])
            self.assertFalse(report["validation_loss_decreased"])
            history.write_text(
                "stage,epoch,train_loss,validation_loss,validation_iou,learning_rate,backbone_learning_rate\n"
                "geometry_pretrain,1,0.5,0.8,0.1,0.001,0.0001\n"
                "geometry_pretrain,2,0.7,0.9,0.1,0.0009,0.0001\n"
                "geometry_pretrain,3,0.8,1.0,0.1,0.0008,0.0001\n"
                "geometry_pretrain,4,0.9,1.1,0.1,0.0007,0.0001\n",
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                encoder_ablation.summarize_loss_trend(history)

    def test_encoder_default_requires_paired_statistically_supported_validation_result(self):
        inconclusive = {
            "format": "omnim-encoder-ablation-v1", "validation_only": True,
            "recommendation": "inconclusive", "paired_objects": 120,
            "chamfer_delta_95_ci": [-0.01, 0.02], "fscore_delta_95_ci": [-0.01, 0.02],
        }
        with self.assertRaises(ValueError):
            select_encoder_default.choose_from_ablation(inconclusive)
        dino_wins = {
            "format": "omnim-encoder-ablation-v1", "validation_only": True,
            "recommendation": "dinov2_small_hf", "paired_objects": 120,
            "chamfer_delta_95_ci": [0.001, 0.02], "fscore_delta_95_ci": [0.01, 0.04],
        }
        self.assertEqual(select_encoder_default.choose_from_ablation(dino_wins), "dinov2_small_hf")
        bad_dino = dict(dino_wins, fscore_delta_95_ci=[-0.01, 0.04])
        with self.assertRaises(ValueError):
            select_encoder_default.choose_from_ablation(bad_dino)

    def test_encoder_default_applies_only_validation_choice_and_hashes_report(self):
        report = {
            "format": "omnim-encoder-ablation-v1", "validation_only": True,
            "recommendation": "native", "paired_objects": 100,
            "chamfer_delta_95_ci": [-0.02, -0.001], "fscore_delta_95_ci": [-0.03, -0.001],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path = root / "ablation.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            default_path = root / "encoder_defaults.json"
            result = select_encoder_default.apply_encoder_default(report_path, default_path)
            self.assertEqual(result["default_backbone"], "native")
            self.assertEqual(result["selection_status"], "selected_on_real_photo_validation")
            self.assertEqual(len(result["source_ablation_sha256"]), 64)

    def test_real_photo_split_uses_generic_license_when_specific_columns_are_empty(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_root = root / "source"
            source_root.mkdir()
            rows = []
            for index in range(10):
                Image.new("RGB", (40, 40), (120, 80, 20)).save(source_root / f"photo-{index}.png")
                trimesh.creation.box(extents=(1.0, 0.8, 0.6)).export(source_root / f"mesh-{index}.glb")
                rows.append({
                    "object_id": f"generic-{index}", "image_path": f"photo-{index}.png",
                    "mesh_path": f"mesh-{index}.glb", "source": "owned test fixture",
                    "source_url": "https://example.invalid/fixture", "license": "CC0-1.0",
                    "image_license": "", "mesh_license": "", "author": "fixture owner",
                    "attribution": "explicit test consent", "commercial_use_allowed": "true",
                    "photo_rights_confirmed": "true", "mesh_rights_confirmed": "true",
                    "real_photo_confirmed": "true", "azimuth_degrees": "", "elevation_degrees": "",
                    "camera_pose_known": "false", "category": "fixture",
                })
            manifest = root / "real.csv"
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            prepare_real_photo_dataset.prepare(manifest, source_root, root / "out", 64, 43, 70, 15, [])
            produced = [
                json.loads(line)
                for split in ("train", "validation", "test")
                for line in (root / "out" / split / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertTrue(produced)
            self.assertTrue(all(row["camera_pose_known"] is False for row in produced))
            self.assertTrue(all(row["azimuth_degrees"] is None and row["elevation_degrees"] is None for row in produced))
            records = []
            for split in ("train", "validation", "test"):
                split_manifest = root / "out" / split / "manifest.jsonl"
                if split_manifest.is_file():
                    records += [json.loads(line) for line in split_manifest.read_text().splitlines() if line.strip()]
            self.assertTrue(records)
            self.assertTrue(all(row["photo_license"] == "CC0-1.0" for row in records))
            self.assertTrue(all(row["mesh_license"] == "CC0-1.0" for row in records))

    def test_redwood_aggregate_ground_truth_kind_is_honest_for_mixed_fallback(self):
        all_depth = {"a": [{"depth_path": "a/depth_0.png"}, {"depth_path": "a/depth_1.png"}]}
        mixed = {"a": [{"depth_path": "a/depth_0.png"}, {"depth_path": ""}]}
        rgb_only = {"a": [{"depth_path": ""}, {"depth_path": ""}]}
        self.assertEqual(download_redwood_real_eval.aggregate_ground_truth_kind(all_depth),
                         "same_scan_reconstruction_with_registered_rgbd")
        self.assertEqual(download_redwood_real_eval.aggregate_ground_truth_kind(mixed),
                         "mixed_same_scan_rgbd_and_rgb_only")
        self.assertEqual(download_redwood_real_eval.aggregate_ground_truth_kind(rgb_only),
                         "same_scan_reconstruction_rgb_only")

    def test_redwood_manifest_schema_matches_real_photo_preparer(self):
        missing = prepare_real_photo_eval.REQUIRED - set(download_redwood_real_eval.FIELDS)
        self.assertEqual(missing, set())
        legacy = {
            "object_id": "00001",
            "image_license": "PUBLIC-DOMAIN",
            "mesh_license": "PUBLIC-DOMAIN",
            "image_author": "Dataset authors",
            "mesh_author": "Dataset authors",
            "image_attribution": "Paper citation",
            "mesh_attribution": "Paper citation",
        }
        migrated = download_redwood_real_eval.normalize_existing_manifest_row(legacy)
        self.assertEqual(migrated["license"], "PUBLIC-DOMAIN")
        self.assertEqual(migrated["author"], "Dataset authors")
        self.assertEqual(migrated["attribution"], "Paper citation")

    def test_redwood_resume_requires_all_view_files_and_scan_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "frames").mkdir()
            (root / "mesh").mkdir()
            (root / "rgbd_zip").mkdir()
            image = root / "frames" / "view_00.jpg"
            depth = root / "frames" / "depth_00.png"
            mesh = root / "mesh" / "00001.ply"
            rgbd = root / "rgbd_zip" / "00001.zip"
            image.write_bytes(b"jpg")
            depth.write_bytes(b"depth")
            mesh.write_bytes(b"ply")
            rgbd.write_bytes(b"zip")
            rows = [{"image_path": "frames/view_00.jpg", "depth_path": "frames/depth_00.png"}]
            self.assertTrue(download_redwood_real_eval.object_is_complete(
                "00001", rows, root, mesh, rgbd, 1,
            ))
            self.assertFalse(download_redwood_real_eval.object_is_complete(
                "00001", rows, root, mesh, rgbd, 2,
            ))
            depth.unlink()
            self.assertFalse(download_redwood_real_eval.object_is_complete(
                "00001", rows, root, mesh, rgbd, 1,
            ))
            # The explicit MP4 fallback is still a valid real-photo + same-scan-mesh pair,
            # but has no depth path and must never be treated as RGB-D.
            (root / "frames" / "view_00.jpg").write_bytes(b"jpg")
            fallback_rows = [{"image_path": "frames/view_00.jpg", "depth_path": "", "depth_available": "false"}]
            self.assertTrue(download_redwood_real_eval.object_is_complete(
                "00001", fallback_rows, root, mesh, rgbd, 1,
            ))

    def test_redwood_extracts_synchronized_rgbd_pairs_and_preserves_depth_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_path = root / "scan.zip"
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for frame in range(8):
                    image = Image.new("RGB", (640, 480), color=(30 + frame * 15, 80, 120))
                    image_path = root / f"{frame:06d}.jpg"
                    image.save(image_path, format="JPEG", quality=95)
                    import io
                    from PIL import Image as PILImage
                    depth_buffer = io.BytesIO()
                    depth_array = np.full((480, 640), 1200 + frame, dtype=np.uint16)
                    PILImage.fromarray(depth_array).save(depth_buffer, format="PNG")
                    archive.writestr(f"color/{frame:06d}-123456.jpg", image_path.read_bytes())
                    archive.writestr(f"depth/{frame:06d}-123456.png", depth_buffer.getvalue())
            extracted = download_redwood_real_eval.extract_rgbd_views(archive_path, root / "frames", 3)
            self.assertEqual(len(extracted), 3)
            for view in extracted:
                self.assertTrue(view["image_path"].is_file())
                self.assertTrue(view["depth_path"].is_file())
                with Image.open(view["image_path"]) as rgb:
                    self.assertEqual(rgb.size, (640, 480))
                with Image.open(view["depth_path"]) as depth:
                    self.assertEqual(np.asarray(depth).dtype, np.uint16)
                    self.assertEqual(depth.size, (640, 480))

    def test_redwood_manifest_can_be_prepared_as_separate_real_photo_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mesh = trimesh.creation.box(extents=(1.0, 0.8, 0.6))
            mesh_path = root / "object.ply"
            mesh.export(mesh_path)
            image_path = root / "photo.jpg"
            Image.new("RGB", (64, 64), color=(170, 150, 130)).save(image_path)
            depth_path = root / "depth.png"
            from PIL import Image as PILImage
            PILImage.fromarray(np.full((64, 64), 1000, dtype=np.uint16)).save(depth_path)
            manifest = root / "real_photo_manifest.csv"
            fieldnames = download_redwood_real_eval.FIELDS
            rows = []
            for object_id in ("00001", "00002"):
                rows.append({
                    "object_id": object_id,
                    "image_path": "photo.jpg",
                    "depth_path": "depth.png",
                    "depth_rights_confirmed": "true",
                    "depth_unit": "millimeter",
                    "depth_scale_to_m": "0.001",
                    "fx": "525", "fy": "525", "cx": "31.5", "cy": "31.5",
                    "mesh_path": "object.ply",
                    "source": "Redwood 3D Scan",
                    "source_url": "https://github.com/isl-org/redwood-3dscan",
                    "source_version": "test fixture",
                    "license": "PUBLIC-DOMAIN",
                    "author": "Dataset authors",
                    "attribution": "Dataset citation",
                    "image_license": "PUBLIC-DOMAIN",
                    "mesh_license": "PUBLIC-DOMAIN",
                    "image_author": "Dataset authors",
                    "mesh_author": "Dataset authors",
                    "image_attribution": "Dataset citation",
                    "mesh_attribution": "Dataset citation",
                    "commercial_use_allowed": "true",
                    "photo_rights_confirmed": "true",
                    "mesh_rights_confirmed": "true",
                    "real_photo_confirmed": "true",
                    "azimuth_degrees": "",
                    "elevation_degrees": "",
                    "camera_pose_known": "false",
                    "category": "test object",
                    "ground_truth_kind": "same_scan_reconstruction",
                })
            with manifest.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            output = root / "prepared_eval"
            report = prepare_real_photo_eval.prepare(
                manifest, root, output, 16, None, validation_count=1,
                minimum_test_count=1, seed=3,
            )
            self.assertEqual(report["format"], "omnim-real-photo-benchmark-v2")
            self.assertEqual(report["camera_pose_known_objects"], {"validation": 0, "test": 0})
            self.assertTrue((output / "validation" / "manifest.jsonl").is_file())
            self.assertTrue((output / "test" / "manifest.jsonl").is_file())
            records = [
                json.loads(line)
                for split in ("validation", "test")
                for line in (output / split / "manifest.jsonl").read_text().splitlines()
            ]
            self.assertTrue(all(record["camera_pose_known"] is False for record in records))
            self.assertTrue(all(record["ground_truth_kind"] == "same_scan_reconstruction" for record in records))
            self.assertTrue(all(record["depth_image"] for record in records))
            self.assertTrue(all(record["depth_pointcloud_camera"] for record in records))
            self.assertTrue(all(record["depth_point_count"] > 0 for record in records))
            self.assertTrue(all(record["depth_registered_to_rgb"] for record in records))
            self.assertTrue(all(record["depth_pointcloud_frame"] == "camera" for record in records))
            self.assertTrue(all(record["camera_pose_known"] is False for record in records))


    def test_redwood_depth_converts_to_camera_frame_pointcloud_without_fake_world_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgb_path = root / "rgb.jpg"
            depth_path = root / "depth.png"
            Image.new("RGB", (8, 8), color=(200, 100, 50)).save(rgb_path)
            Image.fromarray(np.full((8, 8), 2000, dtype=np.uint16)).save(depth_path)
            points, colors = depth_rgb_to_camera_points(
                rgb_path, depth_path, fx=4.0, fy=4.0, cx=3.5, cy=3.5,
                depth_scale_to_m=0.001, stride=1,
            )
            self.assertEqual(points.shape, (64, 3))
            self.assertEqual(colors.shape, (64, 3))
            self.assertTrue(np.allclose(points[:, 2], 2.0))
            self.assertTrue(np.all(colors == np.array([200, 100, 50], dtype=np.uint8)))

    def test_pose_unknown_shape_metrics_use_rigid_alignment(self):
        target = np.zeros((32, 32, 32), dtype=np.uint8)
        target[4:8, 5:23, 8:12] = 1
        target[4:8, 19:23, 8:25] = 1
        target[15:25, 5:9, 8:25] = 1
        prediction = np.rot90(target, k=1, axes=(1, 2)).copy()
        direct_iou = np.logical_and(prediction, target).sum() / np.logical_or(prediction, target).sum()
        aligned = aligned_occupancy_metrics(prediction, target)
        self.assertLess(float(direct_iou), 0.35)
        self.assertGreater(aligned["aligned_occupancy_iou"], 0.85)
        self.assertLess(aligned["aligned_symmetric_chamfer_world_units"], 0.03)
        self.assertGreater(aligned["aligned_fscore_2_voxel"], 0.85)

    def test_sparse_128_model_config_round_trips_as_one_checkpoint_architecture(self):
        model = OmniMeshCore(latent_dim=32, image_layers=1, image_heads=4,
                             voxel_resolution=128, decoder_type="sparse_surface128_v1",
                             sparse_refine_max_cells=256)
        restored = OmniMeshCore(**model.config)
        restored.load_state_dict(model.state_dict(), strict=True)
        self.assertEqual(restored.config["decoder_type"], "sparse_surface128_v1")
        self.assertEqual(restored.refine_128.max_cells_per_sample, 256)

    def test_legacy_128_checkpoint_config_keeps_legacy_decoder(self):
        # v0.4.2 checkpoints had no decoder_type field and used dense refinement.
        model = OmniMeshCore(latent_dim=32, image_layers=1, image_heads=4, voxel_resolution=128)
        self.assertEqual(model.config["decoder_type"], "dense128_legacy")
        self.assertIsInstance(model.refine_128, Dense128Refine3D)
        restored = OmniMeshCore(**model.config)
        restored.load_state_dict(model.state_dict(), strict=True)

    def test_sparse_128_refiner_only_refines_active_cells_and_backpropagates(self):
        torch.manual_seed(7)
        module = Sparse128Refine3D(in_channels=4, hidden=16, max_cells_per_sample=8)
        features = torch.randn(1, 4, 64, 64, 64, requires_grad=True)
        coarse = torch.full((1, 10, 64, 64, 64), -1.0, requires_grad=True)
        mask = torch.zeros((1, 1, 64, 64, 64), dtype=torch.bool)
        mask[0, 0, 20:22, 30:32, 40:42] = True
        refined, counts = module(features, coarse, refinement_mask=mask)
        self.assertEqual(tuple(refined.shape), (1, 10, 128, 128, 128))
        self.assertEqual(counts.tolist(), [8])
        self.assertTrue(torch.isfinite(refined).all())
        refined[:, 0, 40:44, 60:64, 80:84].mean().backward()
        self.assertIsNotNone(features.grad)
        self.assertIsNotNone(coarse.grad)
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_sparse_128_refiner_caps_active_cells(self):
        module = Sparse128Refine3D(in_channels=2, hidden=8, max_cells_per_sample=5)
        features = torch.zeros((1, 2, 64, 64, 64))
        coarse = torch.zeros((1, 10, 64, 64, 64))
        mask = torch.ones((1, 1, 64, 64, 64), dtype=torch.bool)
        _, counts = module(features, coarse, refinement_mask=mask)
        self.assertEqual(counts.tolist(), [5])

    def test_build_sparse_refinement_mask_downsamples_and_dilates_surface(self):
        surface = torch.zeros((1, 1, 128, 128, 128))
        surface[0, 0, 20, 40, 60] = 1.0
        mask = build_sparse_refinement_mask({"surface_mask": surface})
        self.assertEqual(tuple(mask.shape), (1, 1, 64, 64, 64))
        self.assertGreaterEqual(int(mask.sum()), 1)
        self.assertLess(int(mask.sum()), 64)

    def test_confidence_masks_can_exclude_untrusted_voxels(self):
        shape = (1, 1, 2, 2, 2)
        prediction = {
            "occupancy_logits": torch.ones(shape),
            "base_color": torch.ones((1, 3, 2, 2, 2)),
            "roughness": torch.ones(shape),
            "metallic": torch.ones(shape),
            "opacity": torch.ones(shape),
            "normals": torch.ones((1, 3, 2, 2, 2)),
        }
        target = {
            "occupancy": torch.zeros(shape),
            "base_color": torch.zeros((1, 3, 2, 2, 2)),
            "roughness": torch.zeros(shape),
            "metallic": torch.zeros(shape),
            "opacity": torch.zeros(shape),
            "normals": torch.zeros((1, 3, 2, 2, 2)),
            "confidence_occupancy": torch.zeros(shape),
            "confidence_materials": torch.zeros(shape),
            "confidence_normals": torch.zeros(shape),
            "sample_weight": torch.ones(1),
        }
        loss, metrics = loss_for_batch(prediction, target)
        self.assertAlmostEqual(float(loss), 0.0, places=6)
        self.assertAlmostEqual(metrics["total"], 0.0, places=6)

    def test_loss_can_skip_per_batch_metrics_for_faster_gpu_training(self):
        shape = (1, 1, 4, 4, 4)
        prediction = {
            "occupancy_logits": torch.zeros(shape, requires_grad=True),
            "base_color": torch.zeros((1, 3, 4, 4, 4), requires_grad=True),
            "roughness": torch.zeros(shape, requires_grad=True),
            "metallic": torch.zeros(shape, requires_grad=True),
            "opacity": torch.zeros(shape, requires_grad=True),
            "normals": torch.ones((1, 3, 4, 4, 4), requires_grad=True),
        }
        target = {
            "occupancy": torch.ones(shape),
            "base_color": torch.zeros((1, 3, 4, 4, 4)),
            "roughness": torch.zeros(shape),
            "metallic": torch.zeros(shape),
            "opacity": torch.zeros(shape),
            "normals": torch.ones((1, 3, 4, 4, 4)),
            "confidence_occupancy": torch.ones(shape),
            "confidence_materials": torch.ones(shape),
            "confidence_normals": torch.ones(shape),
            "sample_weight": torch.ones(1),
        }
        loss, metrics = loss_for_batch(prediction, target, collect_metrics=False)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(metrics, {})
        loss.backward()
        self.assertIsNotNone(prediction["occupancy_logits"].grad)

    def test_occupancy_loss_uses_dice_signal_for_sparse_volumes(self):
        logits = torch.full((1, 1, 8, 8, 8), -2.0, requires_grad=True)
        target = torch.zeros_like(logits)
        target[..., 2:6, 2:6, 2:6] = 1.0
        confidence = torch.ones_like(logits)
        sample_weight = torch.ones(1)
        loss, bce, dice = occupancy_losses(logits, target, confidence, sample_weight)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(dice.detach()), 0.0)
        self.assertGreater(float(bce.detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_split_is_deterministic_and_has_three_partitions(self):
        ids = [f"asset-{i:03d}" for i in range(20)]
        first = assign_splits(ids, seed=7, train_pct=80, val_pct=10)
        second = assign_splits(ids, seed=7, train_pct=80, val_pct=10)
        self.assertEqual(first, second)
        self.assertEqual(set(first.values()), {"train", "validation", "test"})

    def test_category_stratified_split_keeps_large_categories_in_all_splits(self):
        ids = [f"chair-{i:03d}" for i in range(12)] + [f"shoe-{i:03d}" for i in range(9)] + ["rare-a", "rare-b"]
        categories = {asset_id: ("chair" if asset_id.startswith("chair") else "shoe" if asset_id.startswith("shoe") else "rare") for asset_id in ids}
        first = assign_splits(ids, seed=9, train_pct=80, val_pct=10, categories=categories)
        second = assign_splits(ids, seed=9, train_pct=80, val_pct=10, categories=categories)
        self.assertEqual(first, second)
        for category in ("chair", "shoe"):
            split_set = {first[asset_id] for asset_id in ids if categories[asset_id] == category}
            self.assertEqual(split_set, {"train", "validation", "test"})
        self.assertEqual(set(first), set(ids))

    def test_voxel_target_conversion_for_watertight_mesh(self):
        mesh = trimesh.creation.box(extents=(1.2, 0.8, 0.6))
        targets = voxel_targets(mesh, resolution=16)
        self.assertEqual(targets["occupancy"].shape, (16, 16, 16))
        self.assertGreater(int(targets["occupancy"].sum()), 0)
        self.assertEqual(targets["base_color"].shape, (16, 16, 16, 3))

    def test_manifest_dataset_loads_image_and_referenced_target(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            object_dir = root / "objects" / "asset-a"
            object_dir.mkdir(parents=True)
            image_path = object_dir / "view.png"
            Image.new("RGB", (40, 40), (120, 80, 20)).save(image_path)
            target_path = object_dir / "target.npz"
            volume = np.zeros((64, 64, 64), dtype=np.uint8)
            volume[20:40, 20:40, 20:40] = 1
            scalar = np.zeros((64, 64, 64, 1), dtype=np.float16)
            color = np.zeros((64, 64, 64, 3), dtype=np.float16)
            np.savez_compressed(
                target_path,
                occupancy=volume,
                base_color=color,
                roughness=scalar,
                metallic=scalar,
                opacity=scalar,
                normals=np.zeros((64, 64, 64, 3), dtype=np.float16),
            )
            row = {"sample_id": "a-0", "object_id": "asset-a", "image": "objects/asset-a/view.png", "target": "objects/asset-a/target.npz"}
            (root / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            dataset = CanonicalVoxelDataset(root)
            sample = dataset[0]
            self.assertEqual(sample["sample_id"], "asset-a")
            self.assertEqual(tuple(sample["image"].shape), (1, 3, 224, 224))
            self.assertEqual(tuple(sample["view_mask"].shape), (1,))
            self.assertEqual(float(sample["view_mask"].sum()), 1.0)
            self.assertEqual(float(sample["camera_angle_mask"].sum()), 0.0)
            self.assertEqual(tuple(sample["camera_angle_mask"].shape), (1,))
            self.assertEqual(tuple(sample["occupancy"].shape), (1, 64, 64, 64))
            self.assertIn("confidence_materials", sample)

    def test_dashboard_loss_description_matches_training_recipe(self):
        geometry = active_loss_descriptions("geometry_pretrain", 0.5, 64)
        self.assertEqual([item["key"] for item in geometry], ["occupancy", "normals", "surface"])
        self.assertEqual(geometry[0]["weight"], 1.0)
        self.assertIn("0.5 × Dice", geometry[0]["detail"])
        pbr = active_loss_descriptions("pbr_refine", 0.5, 128)
        self.assertIn("base_color", [item["key"] for item in pbr])
        self.assertIn("coarse_aux", [item["key"] for item in pbr])

    def test_training_preview_saves_actual_batch_images_and_live_json(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "stage_a.pt"
            batch = {
                "image": torch.rand(1, 2, 3, 24, 24),
                "view_mask": torch.tensor([[1.0, 0.0]]),
                "sample_id": ["asset-preview"],
            }
            preview, sample_id, view_count = _save_training_preview(batch, output)
            self.assertEqual(sample_id, "asset-preview")
            self.assertEqual(view_count, 1)
            self.assertTrue(preview.is_file())
            with Image.open(preview) as image:
                self.assertEqual(image.size, (448, 448))
            status_path = root / "stage_a.live.json"
            _atomic_json_write(status_path, {"status": "training", "sample_id": sample_id, "preview_file": str(preview)})
            status = json.loads(status_path.read_text(encoding="utf-8"))
            self.assertEqual(status["status"], "training")
            self.assertEqual(status["sample_id"], "asset-preview")

    def test_dataset_marks_only_explicit_camera_poses_as_known(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            object_dir = root / "objects" / "asset-poses"
            object_dir.mkdir(parents=True)
            Image.new("RGB", (40, 40), (120, 80, 20)).save(object_dir / "known.png")
            Image.new("RGB", (40, 40), (20, 80, 120)).save(object_dir / "unknown.png")
            volume = np.zeros((64, 64, 64), dtype=np.uint8)
            volume[20:40, 20:40, 20:40] = 1
            scalar = np.zeros((64, 64, 64, 1), dtype=np.float16)
            color = np.zeros((64, 64, 64, 3), dtype=np.float16)
            np.savez_compressed(
                object_dir / "target.npz", occupancy=volume, base_color=color,
                roughness=scalar, metallic=scalar, opacity=scalar,
                normals=np.zeros((64, 64, 64, 3), dtype=np.float16),
            )
            rows = [
                {"sample_id": "pose-known", "object_id": "asset-poses", "image": "objects/asset-poses/known.png",
                 "target": "objects/asset-poses/target.npz", "target_frame": "object_canonical", "camera_pose_known": True,
                 "azimuth_degrees": 90, "elevation_degrees": 15, "view_id": 0},
                {"sample_id": "pose-unknown", "object_id": "asset-poses", "image": "objects/asset-poses/unknown.png",
                 "target": "objects/asset-poses/target.npz", "target_frame": "object_canonical", "camera_pose_known": False,
                 "azimuth_degrees": "", "elevation_degrees": "", "view_id": 1},
            ]
            (root / "manifest.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            sample = CanonicalVoxelDataset(root, max_views=4)[0]
            self.assertEqual(sample["camera_angle_mask"].tolist(), [1.0, 0.0])
            self.assertAlmostEqual(float(sample["camera_angles"][0, 0]), np.pi / 2, places=5)
            self.assertEqual(sample["camera_angles"][1:].abs().sum().item(), 0.0)
            self.assertEqual(float(sample["view_mask"].sum()), 2.0)

    def test_stage_geometry_pretrain_ignores_untrusted_pbr_targets(self):
        shape = (1, 1, 4, 4, 4)
        prediction = {
            "occupancy_logits": torch.zeros(shape),
            "base_color": torch.full((1, 3, 4, 4, 4), 0.2),
            "roughness": torch.full(shape, 0.2),
            "metallic": torch.full(shape, 0.2),
            "opacity": torch.full(shape, 0.2),
            "normals": torch.ones((1, 3, 4, 4, 4)),
        }
        target = {
            "occupancy": torch.ones(shape),
            "base_color": torch.zeros((1, 3, 4, 4, 4)),
            "roughness": torch.zeros(shape),
            "metallic": torch.zeros(shape),
            "opacity": torch.zeros(shape),
            "normals": torch.ones((1, 3, 4, 4, 4)),
            "confidence_occupancy": torch.ones(shape),
            "confidence_materials": torch.ones(shape),
            "confidence_normals": torch.ones(shape),
            "confidence_base_color": torch.ones(shape),
            "confidence_roughness": torch.ones(shape),
            "confidence_metallic": torch.ones(shape),
            "confidence_opacity": torch.ones(shape),
            "sample_weight": torch.ones(1),
        }
        first, _ = loss_for_batch(prediction, target, stage="geometry_pretrain")
        target["base_color"] = torch.ones_like(target["base_color"])
        target["roughness"] = torch.ones_like(target["roughness"])
        second, _ = loss_for_batch(prediction, target, stage="geometry_pretrain")
        self.assertAlmostEqual(float(first), float(second), places=6)
        pbr_first, _ = loss_for_batch(prediction, target, stage="pbr_refine")
        target["base_color"] = torch.zeros_like(target["base_color"])
        pbr_second, _ = loss_for_batch(prediction, target, stage="pbr_refine")
        self.assertNotAlmostEqual(float(pbr_first), float(pbr_second), places=5)

    def test_sparse_128_material_confidence_is_restored_per_surface_voxel(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            object_dir = root / "objects" / "asset-128"
            object_dir.mkdir(parents=True)
            Image.new("RGB", (32, 32), (40, 100, 160)).save(object_dir / "view.png")
            xyz = np.asarray([[10, 20, 30], [11, 20, 30]], dtype=np.uint16)
            target = object_dir / "target.npz"
            np.savez_compressed(
                target,
                resolution=np.asarray(128, dtype=np.int16),
                occupancy_coords=xyz,
                surface_coords=xyz,
                base_color_values=np.asarray([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float16),
                roughness_values=np.asarray([[0.2], [0.3]], dtype=np.float16),
                metallic_values=np.asarray([[0.0], [0.8]], dtype=np.float16),
                opacity_values=np.ones((2, 1), dtype=np.float16),
                normal_values=np.tile(np.asarray([[0, 0, 1]], dtype=np.float16), (2, 1)),
                confidence_occupancy=np.asarray(1.0, dtype=np.float16),
                confidence_materials=np.asarray(0.7, dtype=np.float16),
                confidence_normals=np.asarray(0.9, dtype=np.float16),
                confidence_base_color_values=np.asarray([0.25, 0.85], dtype=np.float16),
                confidence_roughness_values=np.asarray([0.35, 0.75], dtype=np.float16),
                confidence_metallic_values=np.asarray([0.0, 1.0], dtype=np.float16),
                confidence_opacity_values=np.asarray([0.5, 0.6], dtype=np.float16),
                sample_weight=np.asarray(1.0, dtype=np.float32),
            )
            row = {"sample_id": "asset-view", "object_id": "asset-128", "image": "objects/asset-128/view.png", "target": "objects/asset-128/target.npz"}
            (root / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            sample = CanonicalVoxelDataset(root, max_views=1)[0]
            self.assertAlmostEqual(float(sample["confidence_base_color"][0, 10, 20, 30]), 0.25, places=4)
            self.assertAlmostEqual(float(sample["confidence_base_color"][0, 11, 20, 30]), 0.85, places=3)
            self.assertAlmostEqual(float(sample["confidence_roughness"][0, 11, 20, 30]), 0.75, places=4)



    def test_compact_sparse_target_expands_scalar_confidence_only_over_surface_coordinates(self):
        resolution = 128
        occupancy = np.zeros((resolution, resolution, resolution), dtype=np.uint8)
        surface_mask = np.zeros_like(occupancy)
        occupancy[12, 24, 36] = 1
        surface_mask[12, 24, 36] = 1

        def broadcast_channels(values):
            base = np.asarray(values, dtype=np.float16).reshape((1, 1, 1, -1))
            return np.broadcast_to(base, (resolution, resolution, resolution, len(values)))

        def broadcast_scalar(value):
            base = np.asarray([[[[value]]]], dtype=np.float16)
            return np.broadcast_to(base, (resolution, resolution, resolution, 1))

        target = {
            "occupancy": occupancy,
            "surface_mask": surface_mask,
            "base_color": broadcast_channels([0.2, 0.4, 0.6]),
            "roughness": broadcast_scalar(0.35),
            "metallic": broadcast_scalar(0.8),
            "opacity": broadcast_scalar(1.0),
            "normals": broadcast_channels([0.0, 0.0, 1.0]),
            "confidence_base_color": np.asarray(1.0, dtype=np.float16),
            "confidence_roughness": np.asarray(0.75, dtype=np.float16),
            "confidence_metallic": np.asarray(0.0, dtype=np.float16),
            "confidence_opacity": np.asarray(1.0, dtype=np.float16),
            "confidence_occupancy": np.asarray(1.0, dtype=np.float16),
            "confidence_materials": np.asarray(1.0, dtype=np.float16),
            "confidence_normals": np.asarray(1.0, dtype=np.float16),
        }
        compact = compact_sparse_target(target, resolution, {"sample_weight": 1.0})
        self.assertEqual(tuple(compact["occupancy_coords"].shape), (1, 3))
        self.assertEqual(tuple(compact["surface_coords"].shape), (1, 3))
        self.assertEqual(tuple(compact["confidence_roughness_values"].shape), (1, 1))
        self.assertAlmostEqual(float(compact["confidence_roughness_values"][0, 0]), 0.75, places=3)
        self.assertAlmostEqual(float(compact["base_color_values"][0, 1]), 0.4, places=3)

    def test_sparse_128_dataset_keeps_targets_as_coordinate_lists_and_collates_variable_lengths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            object_dir = root / "objects" / "asset-sparse"
            object_dir.mkdir(parents=True)
            Image.new("RGB", (32, 32), (40, 100, 160)).save(object_dir / "view.png")
            target_path = object_dir / "target.npz"
            occupancy = np.asarray([[10, 20, 30], [11, 20, 30], [12, 20, 30]], dtype=np.uint16)
            surface = np.asarray([[10, 20, 30], [11, 20, 30]], dtype=np.uint16)
            np.savez_compressed(
                target_path,
                resolution=np.asarray(128, dtype=np.int16),
                occupancy_coords=occupancy,
                surface_coords=surface,
                base_color_values=np.asarray([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float16),
                roughness_values=np.asarray([[0.2], [0.3]], dtype=np.float16),
                metallic_values=np.asarray([[0.0], [0.8]], dtype=np.float16),
                opacity_values=np.ones((2, 1), dtype=np.float16),
                normal_values=np.tile(np.asarray([[0, 0, 1]], dtype=np.float16), (2, 1)),
                confidence_occupancy=np.asarray(1.0, dtype=np.float16),
                confidence_materials=np.asarray(0.7, dtype=np.float16),
                confidence_normals=np.asarray(0.9, dtype=np.float16),
                confidence_base_color_values=np.asarray([0.25, 0.85], dtype=np.float16),
                confidence_roughness_values=np.asarray([0.35, 0.75], dtype=np.float16),
                confidence_metallic_values=np.asarray([0.0, 1.0], dtype=np.float16),
                confidence_opacity_values=np.asarray([0.5, 0.6], dtype=np.float16),
                sample_weight=np.asarray(1.0, dtype=np.float32),
            )
            row = {"sample_id": "sparse-view", "object_id": "asset-sparse", "image": "objects/asset-sparse/view.png", "target": "objects/asset-sparse/target.npz"}
            (root / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            dataset = CanonicalVoxelDataset(root, max_views=1, sparse_targets=True)
            sample = dataset[0]
            self.assertNotIn("occupancy", sample)
            self.assertNotIn("base_color", sample)
            self.assertEqual(tuple(sample["sparse_occupancy_coords"].shape), (3, 3))
            self.assertEqual(tuple(sample["sparse_surface_coords"].shape), (2, 3))
            self.assertAlmostEqual(float(sample["sparse_confidence_base_color"][1]), 0.85, places=3)
            batched = collate_sparse_targets([sample, sample])
            self.assertIsInstance(batched["sparse_occupancy_coords"], list)
            self.assertEqual(len(batched["sparse_occupancy_coords"]), 2)
            moved = move_batch_to_device(batched, torch.device("cpu"))
            self.assertEqual(moved["sparse_surface_coords"][0].device.type, "cpu")

    def test_sparse_target_loss_backpropagates_without_dense_target_volumes(self):
        torch.manual_seed(11)
        spatial = (1, 1, 8, 8, 8)
        prediction = {
            "occupancy_logits": torch.randn(spatial, requires_grad=True),
            "base_color": torch.sigmoid(torch.randn((1, 3, 8, 8, 8), requires_grad=True)),
            "roughness": torch.sigmoid(torch.randn(spatial, requires_grad=True)),
            "metallic": torch.sigmoid(torch.randn(spatial, requires_grad=True)),
            "opacity": torch.sigmoid(torch.randn(spatial, requires_grad=True)),
            "normals": torch.randn((1, 3, 8, 8, 8), requires_grad=True),
        }
        occupied = torch.tensor([[2, 2, 2], [2, 2, 3], [3, 2, 2]], dtype=torch.long)
        surface = torch.tensor([[2, 2, 2], [2, 2, 3]], dtype=torch.long)
        target = {
            "sparse_occupancy_coords": [occupied],
            "sparse_surface_coords": [surface],
            "sparse_base_color_values": [torch.tensor([[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]])],
            "sparse_roughness_values": [torch.tensor([[0.3], [0.7]])],
            "sparse_metallic_values": [torch.tensor([[0.0], [0.8]])],
            "sparse_opacity_values": [torch.ones((2, 1))],
            "sparse_normal_values": [torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])],
            "sparse_confidence_base_color": [torch.tensor([1.0, 0.5])],
            "sparse_confidence_roughness": [torch.tensor([1.0, 1.0])],
            "sparse_confidence_metallic": [torch.tensor([0.0, 1.0])],
            "sparse_confidence_opacity": [torch.tensor([1.0, 1.0])],
            "sparse_confidence_normals": [torch.tensor([1.0, 1.0])],
            "sparse_confidence_occupancy": torch.ones(1),
            "sample_weight": torch.ones(1),
        }
        loss, metrics = sparse_targets_loss_for_batch(
            prediction, target, stage="mixed", max_points_per_object=64, negative_ratio=1,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(metrics["occupancy"], 0.0)
        self.assertGreater(metrics["base_color"], 0.0)
        self.assertGreater(metrics["surface"], 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(list(metrics.values()))).all())
        loss.backward()
        self.assertIsNotNone(prediction["occupancy_logits"].grad)
        self.assertTrue(torch.isfinite(prediction["occupancy_logits"].grad).all())

    def test_sparse_iou_is_exact_for_coordinate_targets(self):
        logits = torch.full((1, 1, 4, 4, 4), -10.0)
        target_coords = torch.tensor([[1, 1, 1], [2, 2, 2]], dtype=torch.long)
        logits[0, 0, 1, 1, 1] = 10.0
        logits[0, 0, 2, 2, 2] = 10.0
        logits[0, 0, 3, 3, 3] = 10.0  # one false positive
        score = batch_iou_sparse(logits, {"sparse_occupancy_coords": [target_coords]})
        self.assertAlmostEqual(float(score), 2.0 / 3.0, places=6)

    def test_sparse_refinement_mask_uses_sparse_surface_coordinates(self):
        coords = torch.tensor([[20, 40, 60], [21, 40, 60]], dtype=torch.long)
        mask = build_sparse_refinement_mask({"sparse_surface_coords": [coords]})
        self.assertEqual(tuple(mask.shape), (1, 1, 64, 64, 64))
        self.assertGreater(int(mask.sum()), 1)
        self.assertLess(int(mask.sum()), 100)

    def test_teacher_pseudo_builder_rejects_disagreement_and_accepts_consensus(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "photo.png"
            Image.new("RGB", (128, 128), (130, 120, 110)).save(image)
            rows = []
            for object_index in range(3):
                object_id = f"obj-{object_index}"
                mesh_a = root / f"{object_id}-a.glb"
                mesh_b = root / f"{object_id}-b.glb"
                trimesh.creation.box(extents=(1.0 + object_index * 0.1, 0.8, 0.6)).export(mesh_a)
                trimesh.creation.box(extents=(1.0 + object_index * 0.1, 0.8, 0.6)).export(mesh_b)
                for teacher_name, mesh_path in (("teacher-A", mesh_a), ("teacher-B", mesh_b)):
                    rows.append({
                        "sample_id": f"{object_id}-{teacher_name}",
                        "object_id": object_id,
                        "image_path": str(image),
                        "mesh_path": str(mesh_path),
                        "view_id": 0,
                        "azimuth_degrees": 0,
                        "elevation_degrees": 10,
                        "source": "Test source",
                        "source_url": "https://example.com/object",
                        "source_license": "CC0-1.0",
                        "source_author": "",
                        "source_attribution": "",
                        "commercial_use_allowed": "true",
                        "teacher_model": teacher_name,
                        "teacher_version": "test-1",
                        "teacher_code_license": "MIT",
                        "teacher_weights_license": "CC0",
                        "teacher_output_permission_confirmed": "true",
                        "orientation_verified": "true",
                        "sample_weight": 1.0,
                        "confidence_occupancy": 1.0,
                        "confidence_materials": 0.0,
                        "confidence_normals": 1.0,
                    })
            manifest = root / "teacher_manifest.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            output = root / "teacher_dataset"
            with mock.patch("sys.argv", ["build_teacher_pseudolabels", "--manifest", str(manifest), "--output", str(output), "--resolution", "64"]):
                build_teacher_pseudolabels.main()
            report = json.loads((output / "teacher_pseudo_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["accepted_objects"], 3)
            self.assertEqual(report["accepted_view_rows"], 3)
            self.assertEqual(sum(report["sample_counts"].values()), 3)
            all_rows = []
            for split in ("train", "validation", "test"):
                path = output / split / "manifest.jsonl"
                all_rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
            self.assertEqual(len(all_rows), 3)
            self.assertTrue(all(row["teacher_count"] == 2 for row in all_rows))
            self.assertTrue(all(row["sample_weight"] <= 0.35 for row in all_rows))

    def test_license_audit_blocks_non_commercial_and_unknown_assets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "good.glb").write_bytes(b"not parsed by manifest auditor")
            (root / "bad.glb").write_bytes(b"not parsed by manifest auditor")
            csv_path = root / "assets.csv"
            csv_path.write_text(
                "asset_id,asset_path,source,source_url,license,author,attribution,commercial_use_allowed\n"
                "good,good.glb,Test,https://example.com/good,CC0-1.0,,,true\n"
                "bad,bad.glb,Test,https://example.com/bad,CC-BY-NC-4.0,Author,Attribution,false\n",
                encoding="utf-8",
            )
            approved, rejected = audit_manifest(csv_path, root)
            self.assertEqual(len(approved), 1)
            self.assertEqual(len(rejected), 1)
            self.assertEqual(approved[0]["asset_id"], "good")


    def test_object_cap_selects_whole_groups_deterministically(self):
        class FakeDataset:
            groups = [[{"object_id": f"obj-{index}"}, {"object_id": f"obj-{index}"}] for index in range(10)]
            legacy_files = []
            def __len__(self):
                return len(self.groups)
        first = FakeDataset()
        second = FakeDataset()
        self.assertEqual(limit_object_groups(first, 4, 17, "cap"), 4)
        self.assertEqual(limit_object_groups(second, 4, 17, "cap"), 4)
        self.assertEqual([g[0]["object_id"] for g in first.groups], [g[0]["object_id"] for g in second.groups])
        self.assertEqual(len(first.groups), 4)
        self.assertTrue(all(len(group) == 2 for group in first.groups))

    def test_visual_duplicate_search_returns_review_candidates(self):
        features = np.asarray([[1.0, 0.0], [0.999, 0.01], [0.0, 1.0]], dtype=np.float32)
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        candidates = dedupe_render_embeddings.find_candidates(features, ["a", "b", "c"], 0.99, 2)
        self.assertTrue(any({row["object_id_a"], row["object_id_b"]} == {"a", "b"} for row in candidates))
        self.assertTrue(all("review" in row for row in candidates))

    def test_real_photo_split_rejects_overlap_in_any_existing_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_root = root / "source"
            source_root.mkdir()
            rows = []
            for index in range(10):
                Image.new("RGB", (40, 40), (120, 80, 20)).save(source_root / f"photo-{index}.png")
                trimesh.creation.box(extents=(1.0, 0.8, 0.6)).export(source_root / f"mesh-{index}.glb")
                rows.append({
                    "object_id": f"real-{index}", "image_path": f"photo-{index}.png",
                    "mesh_path": f"mesh-{index}.glb", "source": "owned test fixture",
                    "source_url": "https://example.invalid/fixture", "license": "OWNED-CONSENT",
                    "author": "fixture owner", "attribution": "explicit test consent",
                    "commercial_use_allowed": "true", "photo_rights_confirmed": "true",
                    "mesh_rights_confirmed": "true", "real_photo_confirmed": "true", "azimuth_degrees": "0",
                    "elevation_degrees": "0", "category": "fixture",
                })
            manifest = root / "real.csv"
            import csv
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            prior = root / "prior"
            (prior / "validation").mkdir(parents=True)
            (prior / "validation" / "manifest.jsonl").write_text(json.dumps({"object_id": "real-3"}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlap supplied"):
                prepare_real_photo_dataset.prepare(
                    manifest, source_root, root / "out", 64, 43, 70, 15, [prior]
                )

    def test_real_photo_split_records_photo_and_mesh_licenses_separately(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_root = root / "source"
            source_root.mkdir()
            rows = []
            for index in range(10):
                Image.new("RGB", (40, 40), (120, 80, 20)).save(source_root / f"photo-{index}.png")
                trimesh.creation.box(extents=(1.0, 0.8, 0.6)).export(source_root / f"mesh-{index}.glb")
                rows.append({
                    "object_id": f"owned-{index}", "image_path": f"photo-{index}.png",
                    "mesh_path": f"mesh-{index}.glb", "source": "owned test fixture",
                    "source_url": "https://example.invalid/fixture", "license": "OWNED-CONSENT",
                    "image_license": "OWNED-CONSENT", "mesh_license": "CC0-1.0",
                    "author": "fixture owner", "attribution": "explicit test consent",
                    "commercial_use_allowed": "true", "photo_rights_confirmed": "true",
                    "mesh_rights_confirmed": "true", "real_photo_confirmed": "true", "azimuth_degrees": "0",
                    "elevation_degrees": "0", "category": "fixture",
                })
            manifest = root / "real.csv"
            import csv
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            report = prepare_real_photo_dataset.prepare(
                manifest, source_root, root / "out", 64, 43, 70, 15, []
            )
            self.assertEqual(sum(v["objects"] for v in report["object_level_split"].values()), 10)
            all_records = []
            for split in ("train", "validation", "test"):
                split_manifest = root / "out" / split / "manifest.jsonl"
                if split_manifest.is_file():
                    all_records += [json.loads(line) for line in split_manifest.read_text().splitlines() if line.strip()]
            self.assertTrue(all_records)
            self.assertTrue(all(row["photo_license"] == "OWNED-CONSENT" for row in all_records))
            self.assertTrue(all(row["mesh_license"] == "CC0-1.0" for row in all_records))

    def test_surface_loss_contributes_gradients(self):
        shape = (1, 1, 5, 5, 5)
        logits = torch.zeros(shape, requires_grad=True)
        with torch.no_grad():
            logits[0, 0, 2, 2, 2] = 4.0
            logits[0, 0, 2, 2, 3] = -3.0
        prediction = {
            "occupancy_logits": logits,
            "base_color": torch.zeros((1, 3, 5, 5, 5)),
            "roughness": torch.zeros(shape),
            "metallic": torch.zeros(shape),
            "opacity": torch.ones(shape),
            "normals": torch.ones((1, 3, 5, 5, 5)),
        }
        target = {
            "occupancy": torch.zeros(shape),
            "surface_mask": torch.zeros(shape),
            "base_color": torch.zeros((1, 3, 5, 5, 5)),
            "roughness": torch.zeros(shape),
            "metallic": torch.zeros(shape),
            "opacity": torch.ones(shape),
            "normals": torch.ones((1, 3, 5, 5, 5)),
            "confidence_occupancy": torch.ones(shape),
            "confidence_materials": torch.zeros(shape),
            "confidence_normals": torch.zeros(shape),
            "sample_weight": torch.ones(1),
        }
        loss, metrics = loss_for_batch(prediction, target, stage="geometry_pretrain")
        loss.backward()
        self.assertIn("surface", metrics)
        self.assertIsNotNone(logits.grad)
        self.assertGreater(float(logits.grad.abs().sum()), 0.0)

    def test_transparent_image_is_cropped_and_letterboxed_without_stretch(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cutout.png"
            image = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
            for x in range(80, 120):
                for y in range(25, 75):
                    image.putpixel((x, y), (230, 20, 10, 255))
            image.save(path)
            with Image.open(path) as source:
                result = CanonicalVoxelDataset._fit_rgba_to_square(source, augment=False)
            self.assertEqual(result.size, (224, 224))
            pixels = np.asarray(result)
            center = pixels[112, 112]
            corner = pixels[0, 0]
            self.assertGreater(int(center[0]), 200)
            self.assertLess(int(center[1]), 60)
            self.assertTrue(np.all(np.abs(corner.astype(int) - 127) <= 1))

    def test_official_huggingface_dinov2_backbone_uses_apache_model_and_patch_tokens(self):
        from types import SimpleNamespace
        from model import OmniMeshCore

        class FakeDinov2(torch.nn.Module):
            def __init__(self, config=None):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.ones(()))
                self.config = config
                self.seen_shape = None

            @classmethod
            def from_pretrained(cls, name, config=None, revision=None, use_safetensors=False):
                instance = cls(config)
                instance.pretrained_name = name
                instance.pretrained_revision = revision
                instance.use_safetensors = use_safetensors
                return instance

            def forward(self, pixel_values):
                self.seen_shape = tuple(pixel_values.shape)
                b = pixel_values.shape[0]
                # Hugging Face DINOv2 returns CLS + 16x16 patch tokens.
                tokens = torch.ones((b, 257, 384), dtype=pixel_values.dtype, device=pixel_values.device)
                return SimpleNamespace(last_hidden_state=tokens * self.anchor)

        fake_module = SimpleNamespace(
            Dinov2Config=lambda **kwargs: SimpleNamespace(**kwargs),
            Dinov2Model=FakeDinov2,
        )
        with mock.patch.dict(sys.modules, {"transformers": fake_module}):
            model = OmniMeshCore(latent_dim=32, image_layers=1, image_heads=4,
                                 voxel_resolution=64, image_backbone="dinov2_small_hf",
                                 pretrained_backbone=True)
            images = torch.rand((1, 2, 3, 224, 224))
            tokens = model._encode_views(images)
        self.assertEqual(model.dinov2.pretrained_name, "facebook/dinov2-small")
        self.assertEqual(model.dinov2.pretrained_revision, "ed25f3a31f01632728cabb09d1542f84ab7b0056")
        self.assertTrue(model.dinov2.use_safetensors)
        self.assertEqual(model.dinov2.seen_shape, (2, 3, 224, 224))
        self.assertEqual(tokens.shape, (1, 2, 256, 32))
        self.assertEqual(model.image_backbone_name, "dinov2_small_hf")

    def test_checkpoint_image_backbone_provenance_pins_official_dino_revision(self):
        from model import image_backbone_provenance

        provenance = image_backbone_provenance("dinov2_small_hf", pretrained_backbone=True)
        self.assertEqual(provenance["source"], "facebook/dinov2-small")
        self.assertEqual(provenance["revision"], "ed25f3a31f01632728cabb09d1542f84ab7b0056")
        self.assertTrue(str(provenance["license"]).startswith("Apache-2.0"))
        self.assertTrue(provenance["pretrained"])

    def test_legacy_timm_dinov2_backbone_remains_available_for_old_experiments(self):
        from types import SimpleNamespace
        from model import OmniMeshCore
        fake_module = SimpleNamespace(create_model=mock.Mock(return_value=torch.nn.Identity()))
        with mock.patch.dict(sys.modules, {"timm": fake_module}):
            model = OmniMeshCore(latent_dim=32, image_layers=1, image_heads=4,
                                 voxel_resolution=64, image_backbone="dinov2_vits14",
                                 pretrained_backbone=False)
        fake_module.create_model.assert_called_once()
        args, kwargs = fake_module.create_model.call_args
        self.assertEqual(args[0], "vit_small_patch14_dinov2.lvd142m")
        self.assertFalse(kwargs["pretrained"])
        self.assertEqual(kwargs["img_size"], 224)
        self.assertTrue(kwargs["dynamic_img_size"])
        self.assertEqual(model.image_backbone_name, "dinov2_vits14")

    def test_world_normals_are_encoded_as_tangent_space_normal_map(self):
        vertices = np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        uv = np.asarray([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        normals = np.tile(np.asarray([[0, 0, 1]], dtype=np.float32), (4, 1))
        encoded = world_normals_to_tangent_space(vertices, faces, uv, normals)
        self.assertEqual(encoded.shape, (4, 3))
        self.assertTrue(np.allclose(encoded[:, 0], 0.5, atol=1e-4))
        self.assertTrue(np.allclose(encoded[:, 1], 0.5, atol=1e-4))
        self.assertTrue(np.allclose(encoded[:, 2], 1.0, atol=1e-4))

    def test_multi_index_hamming_finds_all_candidates_within_threshold(self):
        from pathlib import Path
        import tempfile
        base = bytes(512)
        changed = bytearray(base)
        # Put one flipped bit into each of the first 20 partitions. With 21
        # partitions and radius 20, at least one chunk must remain identical.
        ranges = clean_asset_manifest.MultiIndexHammingIndex._partition_ranges(512, 21)
        for start, _ in ranges[:20]:
            changed[start] ^= 1
        with tempfile.TemporaryDirectory() as temp:
            index = clean_asset_manifest.MultiIndexHammingIndex(Path(temp) / "index.sqlite3", 0.005)
            try:
                index.add(7, base)
                self.assertIn(7, index.candidates(bytes(changed)))
                self.assertLessEqual(clean_asset_manifest.hamming_bytes(base, bytes(changed)), 0.005)
            finally:
                index.close()

    def test_surface_attributes_are_not_smeared_into_interior_voxels(self):
        mesh = trimesh.creation.box(extents=(1.2, 0.8, 0.6))
        colors = np.tile(np.asarray([[220, 40, 30, 255]], dtype=np.uint8), (len(mesh.vertices), 1))
        mesh.visual.vertex_colors = colors
        targets = voxel_targets(mesh, resolution=16)
        interior = (targets["occupancy"] > 0) & (targets["surface_mask"] == 0)
        self.assertGreater(int(interior.sum()), 0)
        self.assertTrue(np.all(targets["base_color"][interior] == 0))
        self.assertTrue(np.all(targets["roughness"][interior] == 0))
        self.assertIn(str(np.asarray(targets["attribute_sampling_method"]).item()), {
            "nearest_triangle_barycentric", "nearest_vertex_fallback_rtree_missing"
        })

    def test_triangle_barycentric_sampling_interpolates_vertex_attributes(self):
        mesh = trimesh.Trimesh(
            vertices=np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64),
            faces=np.asarray([[0, 1, 2]], dtype=np.int64), process=False,
        )
        query = np.asarray([[0.25, 0.25, 0.0]], dtype=np.float64)
        vertex_values = np.asarray([[0.0], [1.0], [0.0]], dtype=np.float32)
        with mock.patch("trimesh.proximity.closest_point", return_value=(query.copy(), np.asarray([0.0]), np.asarray([0]))):
            sampled, method = interpolate_vertex_values_on_surface(mesh, query, vertex_values)
        self.assertEqual(method, "nearest_triangle_barycentric")
        self.assertAlmostEqual(float(sampled[0, 0]), 0.25, places=5)

    def test_dino_embedding_streams_batches_without_preloading_all_images(self):
        from types import SimpleNamespace

        fake_models = []

        class FakeDino(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.batch_sizes = []
            def forward(self, pixel_values):
                self.batch_sizes.append(int(pixel_values.shape[0]))
                pooled = pixel_values.mean(dim=(2, 3))
                cls = torch.cat([pooled, torch.zeros((len(pooled), 381), device=pooled.device)], dim=1)
                patches = cls[:, None, :].expand(-1, 256, -1)
                return SimpleNamespace(last_hidden_state=torch.cat([cls[:, None, :], patches], dim=1))
            @classmethod
            def from_pretrained(cls, name, revision=None, use_safetensors=False):
                instance = cls()
                instance.pretrained_name = name
                instance.pretrained_revision = revision
                instance.use_safetensors = use_safetensors
                fake_models.append(instance)
                return instance

        fake_transformers = SimpleNamespace(Dinov2Model=FakeDino)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            records = []
            grouped = {}
            for object_index in range(5):
                object_id = f"obj-{object_index}"
                records.append({"asset_id": object_id})
                grouped[object_id] = []
                for view_index in range(2):
                    image_path = root / f"{object_id}-{view_index}.png"
                    Image.new("RGB", (32, 32), (20 + object_index * 20, 70, 120)).save(image_path)
                    grouped[object_id].append(str(image_path))
            with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
                features = dedupe_render_embeddings.embed_objects(records, grouped, batch_size=3, max_views=2)
        self.assertEqual(features.shape, (5, 384))
        self.assertTrue(np.allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-5))
        self.assertEqual(len(fake_models), 1)
        self.assertEqual(fake_models[0].pretrained_name, "facebook/dinov2-small")
        self.assertEqual(fake_models[0].pretrained_revision, "ed25f3a31f01632728cabb09d1542f84ab7b0056")
        self.assertTrue(fake_models[0].use_safetensors)
        self.assertTrue(fake_models[0].batch_sizes)
        self.assertLessEqual(max(fake_models[0].batch_sizes), 3)
        self.assertEqual(sum(fake_models[0].batch_sizes), 10)

    def test_clean_manifest_streams_output_and_writes_complete_rejection_sidecar(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            asset_root = root / "assets"
            asset_root.mkdir()
            mesh = trimesh.creation.box(extents=(1.0, 0.8, 0.6)).subdivide()
            mesh.visual.vertex_colors = np.tile(
                np.asarray([[120, 150, 200, 255]], dtype=np.uint8), (len(mesh.vertices), 1)
            )
            asset_path = asset_root / "mesh.glb"
            mesh.export(asset_path)
            duplicate_path = asset_root / "mesh-copy.glb"
            duplicate_path.write_bytes(asset_path.read_bytes())
            manifest = root / "approved.jsonl"
            rows = [
                {"asset_id": "first", "asset_path": str(asset_path), "category": "fixture"},
                {"asset_id": "duplicate", "asset_path": str(duplicate_path), "category": "fixture"},
            ]
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            output = root / "clean.jsonl"
            report_path = root / "report.json"
            report = clean_asset_manifest.clean_manifest(
                manifest, asset_root, output, report_path, 0.005,
                require_materials=True, require_self_intersection_check=False,
            )
            approved_rows = [line for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
            rejected_rows = [line for line in Path(report["rejection_log_jsonl"]).read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(approved_rows), 1)
            self.assertEqual(len(rejected_rows), 1)
            self.assertEqual(report["approved_assets"], 1)
            self.assertEqual(report["rejected_assets"], 1)
            self.assertEqual(report["dedupe_method"], "disk-backed multi-index Hamming search with exact candidate verification")


    def test_train_cli_exposes_official_huggingface_dinov2_backbone(self):
        import subprocess
        result = subprocess.run(
            [sys.executable, str(TRAINING_DIR / "train.py"), "--help"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("dinov2_small_hf", result.stdout)

    def test_pretrained_dinov2_requires_explicit_license_review_acknowledgement(self):
        import subprocess
        result = subprocess.run(
            [sys.executable, str(TRAINING_DIR / "train.py"), "--data", "/does/not/exist",
             "--image-backbone", "dinov2_vits14", "--output", "/tmp/omni-should-not-train.pt"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("conflicting license metadata", result.stderr)
        self.assertIn("--acknowledge-dinov2-weight-license-review", result.stderr)

    def test_official_huggingface_dinov2_visual_dedupe_has_no_legacy_license_ack_flag(self):
        import subprocess
        result = subprocess.run(
            [sys.executable, str(TRAINING_DIR / "dedupe_render_embeddings.py"), "--help"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--manifest", result.stdout)
        self.assertNotIn("--acknowledge-dinov2-weight-license-review", result.stdout)


    def test_asset_cleaner_rejects_extremely_flat_sheet_geometry(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "flat.glb"
            mesh = trimesh.creation.box(extents=(1.0, 1.0, 0.0001))
            for _ in range(2):
                mesh = mesh.subdivide()
            mesh.visual.vertex_colors = np.tile(
                np.asarray([[120, 150, 200, 255]], dtype=np.uint8), (len(mesh.vertices), 1)
            )
            mesh.export(path)
            with self.assertRaisesRegex(ValueError, "flat sheet-like geometry"):
                clean_asset_manifest.load_asset(path)


    def test_collator_pads_views_only_to_longest_sample_in_batch(self):
        def make_sample(views: int):
            return {
                "image": torch.ones((views, 3, 224, 224)),
                "camera_angles": torch.ones((views, 2)),
                "camera_angle_mask": torch.ones((views,)),
                "view_mask": torch.ones((views,)),
                "sample_weight": torch.tensor(1.0),
                "sparse_occupancy_coords": torch.tensor([[1, 2, 3]], dtype=torch.long),
            }
        single = collate_sparse_targets([make_sample(1)])
        self.assertEqual(tuple(single["image"].shape), (1, 1, 3, 224, 224))
        mixed = collate_sparse_targets([make_sample(1), make_sample(3)])
        self.assertEqual(tuple(mixed["image"].shape), (2, 3, 3, 224, 224))
        self.assertEqual(mixed["view_mask"].tolist(), [[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        self.assertEqual(len(mixed["sparse_occupancy_coords"]), 2)

    def test_ema_foreach_update_matches_scalar_formula(self):
        from train import update_ema
        model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.BatchNorm1d(3))
        ema = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.BatchNorm1d(3))
        ema.load_state_dict(model.state_dict())
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(2.0)
        expected = [value.clone() for value in ema.parameters()]
        source = [value.clone() for value in model.parameters()]
        decay = 0.9
        expected = [old * decay + new * (1.0 - decay) for old, new in zip(expected, source)]
        update_ema(ema, model, decay)
        for actual, wanted in zip(ema.parameters(), expected):
            self.assertTrue(torch.allclose(actual, wanted, atol=1e-6))

    def test_optimizer_auto_uses_portable_cpu_backend(self):
        from train import build_adamw
        model = torch.nn.Linear(2, 1)
        optimizer, backend = build_adamw([{"params": list(model.parameters()), "lr": 1e-3}], torch.device("cpu"), "auto")
        self.assertEqual(backend, "standard")
        self.assertIsInstance(optimizer, torch.optim.AdamW)

    def test_channels_last_converter_changes_only_3d_convolution_weights(self):
        from train import convert_conv3d_weights_to_channels_last
        model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.Conv3d(2, 4, 3))
        convert_conv3d_weights_to_channels_last(model)
        self.assertTrue(model[1].weight.is_contiguous(memory_format=torch.channels_last_3d))
        self.assertTrue(model[0].weight.is_contiguous())


if __name__ == "__main__":
    unittest.main()
