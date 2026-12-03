import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "omnim_core"))
from blender_planner import plan_operations  # noqa: E402

BASE = {"faces": 300_000, "boundary_edges": 0, "nonmanifold_edges": 0, "tiny_components": 3,
        "degenerate_faces": 5, "has_uv": False, "source": "marching_cubes", "extent": 1.8}


def ids(plan):
    return [s["id"] for s in plan["steps"]]


class PlannerTests(unittest.TestCase):
    def test_order_invariants(self):
        order = ids(plan_operations(BASE, want_quads=True))
        pos = {name: i for i, name in enumerate(order)}
        self.assertEqual(order[0], "apply_transforms")
        self.assertEqual(order[-1], "export_glb")
        self.assertLess(pos["merge_by_distance"], pos["decimate"])
        self.assertLess(pos["recalc_normals"], pos["smooth_voxel_stairs"])
        self.assertLess(pos["smooth_voxel_stairs"], pos["decimate"])
        self.assertLess(pos["decimate"], pos["uv_unwrap"])
        self.assertLess(pos["uv_unwrap"], pos["shade_smooth_by_angle"])

    def test_small_mesh_is_not_decimated(self):
        plan = plan_operations({**BASE, "faces": 10_000})
        self.assertNotIn("decimate", ids(plan))

    def test_decimate_ratio_hits_target(self):
        step = next(s for s in plan_operations(BASE)["steps"] if s["id"] == "decimate")
        self.assertAlmostEqual(step["params"]["ratio"], 0.2, places=3)

    def test_large_open_boundary_is_never_filled(self):
        plan = plan_operations({**BASE, "boundary_edges": 5000})
        self.assertNotIn("fill_small_holes", ids(plan))
        self.assertTrue(plan["warnings"])

    def test_small_hole_is_filled(self):
        self.assertIn("fill_small_holes", ids(plan_operations({**BASE, "boundary_edges": 12})))

    def test_existing_uv_is_preserved(self):
        self.assertNotIn("uv_unwrap", ids(plan_operations({**BASE, "has_uv": True})))

    def test_authored_asset_is_not_smoothed(self):
        self.assertNotIn("smooth_voxel_stairs", ids(plan_operations({**BASE, "source": "asset"})))

    def test_quadriflow_needs_clean_closed_mesh(self):
        self.assertNotIn("quadriflow", ids(plan_operations({**BASE, "nonmanifold_edges": 4}, want_quads=True)))
        self.assertIn("quadriflow", ids(plan_operations({**BASE, "faces": 100_000}, want_quads=True)))
        self.assertNotIn("quadriflow", ids(plan_operations(BASE, want_quads=False)))

    def test_bad_input_rejected(self):
        with self.assertRaises(ValueError):
            plan_operations({**BASE, "faces": 0})
        with self.assertRaises(ValueError):
            plan_operations(BASE, purpose="nonsense")


if __name__ == "__main__":
    unittest.main()
