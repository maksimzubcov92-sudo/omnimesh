"""Regression tests for the v0.6.2+ quality/robustness fixes (require torch)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "omnim_core"))

from dataset import CanonicalVoxelDataset  # noqa: E402
from model import OmniMeshCore  # noqa: E402
from train import _near_surface_negative_indices, sparse_targets_loss_for_batch  # noqa: E402


def _small_model() -> OmniMeshCore:
    torch.manual_seed(0)
    return OmniMeshCore(latent_dim=32, image_layers=1, image_heads=4, voxel_resolution=64).eval()


class MultiViewTests(unittest.TestCase):
    def test_padding_views_do_not_change_the_output(self):
        model = _small_model()
        image = torch.rand(1, 1, 3, 224, 224)
        padded = torch.cat([image, torch.rand(1, 2, 3, 224, 224)], dim=1)
        mask = torch.tensor([[1.0, 0.0, 0.0]])
        with torch.no_grad():
            single = model(image)["occupancy_logits"]
            masked = model(padded, view_mask=mask)["occupancy_logits"]
        self.assertTrue(torch.allclose(single, masked, atol=1e-4), "masked views must be ignored exactly")

    def test_a_second_real_view_changes_the_output(self):
        model = _small_model()
        first = torch.rand(1, 1, 3, 224, 224)
        both = torch.cat([first, torch.rand(1, 1, 3, 224, 224)], dim=1)
        with torch.no_grad():
            one = model(first)["occupancy_logits"]
            two = model(both)["occupancy_logits"]
        self.assertFalse(torch.allclose(one, two, atol=1e-6))


class HardNegativeTests(unittest.TestCase):
    def test_near_surface_negatives_are_empty_voxels_close_to_the_surface(self):
        resolution = 32
        coords = torch.stack(torch.meshgrid(*[torch.arange(10, 20)] * 3, indexing="ij"), -1).reshape(-1, 3)
        positive = coords[:, 0] * resolution ** 2 + coords[:, 1] * resolution + coords[:, 2]
        sample = _near_surface_negative_indices(positive, positive, resolution, 500)
        self.assertGreater(sample.numel(), 0)
        self.assertEqual(sample.numel(), torch.unique(sample).numel())
        self.assertFalse(bool(torch.isin(sample, positive).any()), "negatives must not be occupied voxels")
        self.assertTrue(bool((sample >= 0).all() and (sample < resolution ** 3).all()))

    def test_sparse_loss_is_finite_with_fp16_logits(self):
        resolution = 16
        coords = torch.stack(torch.meshgrid(*[torch.arange(4, 12)] * 3, indexing="ij"), -1).reshape(-1, 3)
        target = {
            "sparse_occupancy_coords": [coords], "sparse_surface_coords": [coords[:50]],
            "sparse_confidence_occupancy": torch.tensor([1.0]), "sample_weight": torch.tensor([1.0]),
            "sparse_base_color_values": [torch.zeros(50, 3)], "sparse_roughness_values": [torch.zeros(50, 1)],
            "sparse_metallic_values": [torch.zeros(50, 1)], "sparse_opacity_values": [torch.ones(50, 1)],
            "sparse_normal_values": [torch.ones(50, 3)],
            "sparse_confidence_base_color": [torch.ones(50)], "sparse_confidence_roughness": [torch.ones(50)],
            "sparse_confidence_metallic": [torch.ones(50)], "sparse_confidence_opacity": [torch.ones(50)],
            "sparse_confidence_normals": [torch.ones(50)],
        }
        shape = (1, 1, resolution, resolution, resolution)
        prediction = {
            "occupancy_logits": torch.zeros(shape, dtype=torch.float16),
            "base_color": torch.full((1, 3, *shape[2:]), 0.5), "roughness": torch.full(shape, 0.5),
            "metallic": torch.full(shape, 0.5), "opacity": torch.full(shape, 0.5),
            "normals": torch.ones((1, 3, *shape[2:])),
        }
        loss, _ = sparse_targets_loss_for_batch(prediction, target, collect_metrics=False)
        self.assertTrue(bool(torch.isfinite(loss)))


class DatasetDeterminismTests(unittest.TestCase):
    def _make(self, root: Path, views: int = 6) -> None:
        obj = root / "objects" / "a"
        obj.mkdir(parents=True)
        vol = np.zeros((64, 64, 64), np.uint8)
        vol[20:40, 20:40, 20:40] = 1
        np.savez_compressed(obj / "target.npz", occupancy=vol, base_color=np.zeros((64, 64, 64, 3), np.float16),
                            roughness=np.zeros((64, 64, 64, 1), np.float16), metallic=np.zeros((64, 64, 64, 1), np.float16),
                            opacity=np.ones((64, 64, 64, 1), np.float16), normals=np.zeros((64, 64, 64, 3), np.float16))
        rows = []
        for i in range(views):
            Image.new("RGB", (64, 64), (i * 30, 10, 10)).save(obj / f"v{i}.png")
            rows.append({"sample_id": f"s{i}", "object_id": "a", "image": f"objects/a/v{i}.png",
                         "target": "objects/a/target.npz", "target_frame": "object_canonical",
                         "camera_pose_known": True, "azimuth_degrees": 60 * i, "elevation_degrees": 10, "view_id": i})
        (root / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def test_validation_view_selection_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make(root)
            dataset = CanonicalVoxelDataset(root, augment=False, max_views=4)
            first, second = dataset[0], dataset[0]
            self.assertTrue(torch.equal(first["image"], second["image"]))
            self.assertEqual(float(first["view_mask"].sum()), 4.0)

    def test_training_can_hide_all_camera_poses_and_use_fewer_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make(root)
            dataset = CanonicalVoxelDataset(root, augment=True, max_views=4, camera_pose_dropout=1.0)
            counts = set()
            for _ in range(60):
                sample = dataset[0]
                self.assertEqual(float(sample["camera_angle_mask"].sum()), 0.0)
                counts.add(int(sample["view_mask"].sum()))
            self.assertIn(1, counts, "single-photo examples must appear during training")


if __name__ == "__main__":
    unittest.main()
