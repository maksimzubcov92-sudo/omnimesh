"""Teacher register gate (stdlib only)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "omnim_core"))
import teacher_registry as tr  # noqa: E402


class TeacherRegistryTests(unittest.TestCase):
    def ids(self, region, ack=()):
        return {t["id"] for t in tr.usable_teachers(region, ack)}

    def test_registry_is_valid(self):
        self.assertGreaterEqual(len(tr.load_registry()), 10)

    def test_hunyuan_blocked_in_eu_member_states_and_uk(self):
        for region in ("EU", "DE", "fr", "UK", "KR"):
            self.assertNotIn("hunyuan3d_2_1", self.ids(region, ["hunyuan3d_2_1"]))

    def test_hunyuan_not_blocked_by_region_elsewhere_but_still_gated(self):
        # outside blocked territories the status gate still keeps it out by default
        self.assertNotIn("hunyuan3d_2_1", self.ids("US"))

    def test_license_ack_gate(self):
        self.assertNotIn("sf3d", self.ids("EU"))
        self.assertIn("sf3d", self.ids("EU", ["sf3d"]))

    def test_hold_stays_held_even_if_acknowledged(self):
        self.assertNotIn("triposg", self.ids("EU", ["triposg"]))

    def test_permissive_teachers_are_candidates(self):
        self.assertTrue({"trellis2", "triposr", "instantmesh"} <= self.ids("EU"))

    def test_manifest_row_gate(self):
        row = {"teacher_model": "Microsoft TRELLIS.2"}
        self.assertTrue(tr.gate_manifest_row(row, "EU")[0])
        self.assertTrue(tr.gate_manifest_row({"teacher_id": "triposr"}, "EU")[0])

    def test_manifest_row_gate_fails_closed(self):
        self.assertFalse(tr.gate_manifest_row({"teacher_model": "Some Random Model"}, "EU")[0])
        self.assertFalse(tr.gate_manifest_row({}, "EU")[0])
        self.assertFalse(tr.gate_manifest_row({"teacher_model": "Hunyuan3D 2.1"}, "DE", ["hunyuan3d_2_1"])[0])
        self.assertFalse(tr.gate_manifest_row({"teacher_model": "sf3d"}, "EU")[0])
        self.assertTrue(tr.gate_manifest_row({"teacher_model": "sf3d"}, "EU", ["sf3d"])[0])


if __name__ == "__main__":
    unittest.main()
