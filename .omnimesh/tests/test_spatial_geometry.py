"""Perspective/depth geometry (numpy only)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "omnim_core"))
import spatial_geometry as sg  # noqa: E402

K = dict(fx=525.0, fy=525.0, cx=319.5, cy=239.5)


class SpatialGeometryTests(unittest.TestCase):
    def test_unproject_project_roundtrip(self):
        depth = np.full((480, 640), 2.0, dtype=np.float32)
        pts = sg.unproject(depth, **K).reshape(-1, 3)
        uv, z = sg.project(pts, **K)
        v, u = np.mgrid[0:480, 0:640]
        self.assertTrue(np.allclose(uv[:, 0], u.ravel(), atol=1e-2))
        self.assertTrue(np.allclose(uv[:, 1], v.ravel(), atol=1e-2))
        self.assertTrue(np.allclose(z, 2.0))

    def test_perspective_farther_is_smaller(self):
        near, _ = sg.project(np.array([[0.5, 0, 1.0]]), **K)
        far, _ = sg.project(np.array([[0.5, 0, 2.0]]), **K)
        self.assertGreater(near[0, 0] - K["cx"], far[0, 0] - K["cx"])

    def test_behind_camera_is_nan(self):
        uv, _ = sg.project(np.array([[0, 0, -1.0]]), **K)
        self.assertTrue(np.isnan(uv).all())

    def test_zbuffer_nearest_wins(self):
        pts = np.array([[0, 0, 3.0], [0, 0, 1.5]])
        d = sg.render_depth(pts, (480, 640), **K)
        self.assertAlmostEqual(float(d[240, 320]) if d[240, 320] else float(d[d > 0].min()), 1.5, places=4)

    def test_depth_metrics(self):
        t = np.full((4, 4), 2.0, dtype=np.float32)
        self.assertEqual(sg.depth_consistency(t, t)["abs_rel"], 0.0)
        m = sg.depth_consistency(t * 1.5, t)
        self.assertAlmostEqual(m["abs_rel"], 0.5)
        self.assertEqual(m["delta_1_25"], 0.0)
        self.assertEqual(sg.depth_consistency(np.zeros((2, 2)), t[:2, :2])["valid_pixels"], 0)

    def test_spatial_relation(self):
        a = np.array([[0, 0, 0], [1, 1, 1]])
        b = np.array([[3, 0, 2], [4, 1, 3]])
        r = sg.spatial_relation(a, b)
        self.assertTrue(r["a_left_of_b"] and r["a_in_front_of_b"] and not r["intersects"])
        self.assertAlmostEqual(r["surface_gap"], float(np.hypot(2, 1)))
        self.assertTrue(sg.spatial_relation(a, a)["intersects"])


if __name__ == "__main__":
    unittest.main()
