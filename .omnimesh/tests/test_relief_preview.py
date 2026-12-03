"""Tests for the training-free Relief Preview engine (no torch/GPU needed)."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.models import relief  # noqa: E402


def _photo(path: Path, with_alpha: bool = False) -> None:
    rng = np.random.default_rng(1)
    bg = (np.array([200, 190, 170]) + rng.normal(0, 5, (360, 480, 3))).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(bg).convert("RGBA")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([150, 80, 330, 290], 35, fill=(180, 40, 40, 255))
    d.ellipse([310, 130, 400, 240], outline=(180, 40, 40, 255), width=16)
    if with_alpha:
        a = Image.new("L", im.size, 0)
        ImageDraw.Draw(a).rounded_rectangle([150, 80, 330, 290], 35, fill=255)
        im.putalpha(a)
    im.save(path)


def _edge_counts(faces: np.ndarray) -> np.ndarray:
    f = faces.astype(np.int64)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0, return_counts=True)[1]


class ReliefPreviewTests(unittest.TestCase):
    def test_mesh_is_watertight_positive_volume_and_keeps_holes(self):
        mask = np.zeros((200, 300), bool)
        mask[30:170, 40:200] = True
        mask[80:120, 90:140] = False  # through-hole must survive
        mesh = relief.build_relief_mesh(mask)
        counts = _edge_counts(mesh["faces"])
        self.assertTrue((counts == 2).all(), "every edge must be shared by exactly two faces")
        v, f = mesh["vertices"].astype(float), mesh["faces"].astype(int)
        tri = v[f]
        volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
        self.assertGreater(volume, 0)
        self.assertTrue(np.isfinite(v).all())
        self.assertGreater(np.ptp(v[:, 2]), 0.05)

    def test_run_relief_writes_valid_glb(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _photo(tmp / "in.png")
            out, info = relief.run_relief(tmp / "in.png", tmp / "out")
            data = out.read_bytes()
            magic, version, length = struct.unpack("<4sII", data[:12])
            self.assertEqual((magic, version, length), (b"glTF", 2, len(data)))
            json_len = struct.unpack("<I", data[12:16])[0]
            gltf = json.loads(data[20:20 + json_len])
            self.assertEqual(gltf["images"][0]["mimeType"], "image/png")
            self.assertFalse(info["is_neural_network"])
            self.assertGreater(info["faces"], 1000)

    def test_alpha_channel_is_used_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _photo(tmp / "a.png", with_alpha=True)
            _, info = relief.run_relief(tmp / "a.png", tmp / "out")
            self.assertEqual(info["segmentation"], "alpha_channel")

    def test_blank_image_is_rejected_with_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.new("RGB", (200, 200), (120, 120, 120)).save(tmp / "blank.png")
            with self.assertRaises(ValueError):
                relief.run_relief(tmp / "blank.png", tmp / "out")


if __name__ == "__main__":
    unittest.main()
