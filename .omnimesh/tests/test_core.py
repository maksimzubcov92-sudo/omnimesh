import os
import re
import tempfile
import unittest
import json
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from app.models.core import core_status
from app.main import app, normalize_view_angles
from app.quality import technical_mesh_report, analyze_input_image
import trimesh


class SingleCoreTests(unittest.TestCase):
    def test_runtime_launcher_and_frontend_versions_are_synchronized(self):
        root = Path(__file__).resolve().parents[1]
        main_source = (root / "backend" / "app" / "main.py").read_text(encoding="utf-8")
        launcher_source = (root / "scripts" / "start_local.ps1").read_text(encoding="utf-8")
        frontend_source = (root / "frontend" / "index.html").read_text(encoding="utf-8")
        package_source = (root / "pyproject.toml").read_text(encoding="utf-8")

        api_match = re.search(r'FastAPI\([^\n]*version="([0-9.]+)"', main_source)
        health_match = re.search(r'"version": "([0-9.]+)"', main_source)
        launcher_match = re.search(r"version -eq '([0-9.]+)'", launcher_source)
        frontend_match = re.search(r"CORE / ([0-9.]+)", frontend_source)
        package_match = re.search(r'^version = "([0-9.]+)"', package_source, re.MULTILINE)

        self.assertIsNotNone(api_match)
        self.assertIsNotNone(health_match)
        self.assertIsNotNone(launcher_match)
        self.assertIsNotNone(frontend_match)
        self.assertIsNotNone(package_match)
        versions = {
            api_match.group(1),
            health_match.group(1),
            launcher_match.group(1),
            frontend_match.group(1),
            package_match.group(1),
        }
        self.assertEqual(versions, {"0.6.2"})


    def test_unknown_view_angles_are_never_fabricated(self):
        self.assertEqual(normalize_view_angles(None, 1), [None])
        self.assertEqual(normalize_view_angles(None, 4), [None, None, None, None])
        self.assertEqual(normalize_view_angles('[null,[90,0],null,[270,12]]', 4), [None, [90.0, 0.0], None, [270.0, 12.0]])

    def test_view_angles_validate_count_and_ranges(self):
        self.assertEqual(normalize_view_angles('[[45,10],[180,0]]', 2), [[45.0, 10.0], [180.0, 0.0]])
        self.assertEqual(normalize_view_angles('[null,[180,0]]', 2), [None, [180.0, 0.0]])
        with self.assertRaises(ValueError):
            normalize_view_angles('[[0,0]]', 2)
        with self.assertRaises(ValueError):
            normalize_view_angles('[[400,0]]', 1)
        with self.assertRaises(ValueError):
            normalize_view_angles('[[NaN,0]]', 1)

    def test_frontend_exposes_per_image_camera_angle_selectors(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / 'frontend' / 'app.js').read_text(encoding='utf-8')
        self.assertIn("className = 'view-angle'", source)
        self.assertIn("form.append('view_angles'", source)


    def test_jobs_api_accepts_and_persists_per_image_camera_angles(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            image_buffer = BytesIO()
            Image.new("RGB", (64, 64), (120, 80, 40)).save(image_buffer, format="PNG")
            image_bytes = image_buffer.getvalue()
            ready_status = {"ready": True, "state": "ready", "message": "test ready"}
            with patch("app.main.DATA_DIR", data_dir), \
                    patch("app.main.init_db"), \
                    patch("app.main.create_job"), \
                    patch("app.main.core_status", return_value=ready_status), \
                    patch("app.main._run_job_safely"):
                with TestClient(app) as client:
                    response = client.post(
                        "/api/jobs",
                        files=[("files", ("view.png", image_bytes, "image/png"))],
                        data={"view_angles": json.dumps([[45, 12]])},
                    )
            self.assertEqual(response.status_code, 200, response.text)
            payload = response.json()
            self.assertEqual(payload["camera_angles_degrees"], [[45.0, 12.0]])
            metadata = json.loads((data_dir / "jobs" / payload["job_id"] / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["camera_angles_degrees"], [[45.0, 12.0]])

    def test_jobs_api_persists_unknown_camera_pose_as_null(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            image_buffer = BytesIO()
            Image.new("RGB", (64, 64), (120, 80, 40)).save(image_buffer, format="PNG")
            ready_status = {"ready": True, "state": "ready", "message": "test ready"}
            with patch("app.main.DATA_DIR", data_dir), patch("app.main.init_db"), \
                    patch("app.main.create_job"), patch("app.main.core_status", return_value=ready_status), \
                    patch("app.main._run_job_safely"):
                with TestClient(app) as client:
                    response = client.post(
                        "/api/jobs",
                        files=[("files", ("view.png", image_buffer.getvalue(), "image/png"))],
                        data={"view_angles": json.dumps([None])},
                    )
            self.assertEqual(response.status_code, 200, response.text)
            payload = response.json()
            self.assertEqual(payload["camera_angles_degrees"], [None])
            self.assertEqual(payload["camera_pose_known_count"], 0)

    def test_missing_checkpoint_is_reported_as_not_trained(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_checkpoint = Path(temp_dir) / "not-trained.pt"
            with patch.dict(os.environ, {"OMNIMESH_CORE_WEIGHTS": str(missing_checkpoint)}):
                status = core_status()
        self.assertEqual(status["id"], "omnim-core")
        self.assertFalse(status["ready"])
        self.assertEqual(status["state"], "not_trained")
        self.assertIn("не обучена", status["message"])

    def test_frontend_api_exposes_one_core_not_a_model_registry(self):
        paths = {getattr(route, "path", None) for route in app.routes}
        self.assertIn("/api/core", paths)
        self.assertNotIn("/api/models", paths)

    def test_corrupt_checkpoint_does_not_mark_core_ready(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            invalid_checkpoint = Path(temp_dir) / "broken.pt"
            invalid_checkpoint.write_bytes(b"not a pytorch checkpoint" * 100)
            with patch.dict(os.environ, {"OMNIMESH_CORE_WEIGHTS": str(invalid_checkpoint)}):
                status = core_status()
        self.assertFalse(status["ready"])
        self.assertEqual(status["state"], "checkpoint_invalid")

    def test_image_quality_reports_possible_multiple_foreground_objects_as_heuristic(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "two_objects.png"
            image = Image.new("RGB", (640, 480), (245, 245, 245))
            for x0, y0, x1, y1 in ((90, 150, 210, 300), (400, 140, 540, 310)):
                for y in range(y0, y1):
                    for x in range(x0, x1):
                        image.putpixel((x, y), (180, 40, 35))
            image.save(path)
            report = analyze_input_image(path)
        self.assertTrue(report["heuristics_only"])
        self.assertTrue(report["possible_multiple_objects"])
        self.assertGreaterEqual(report["foreground_component_count"], 2)
        self.assertTrue(any("несколько отдельных объектов" in warning for warning in report["warnings"]))
        self.assertIn("не блокируется", report["note"])

    def test_quality_report_never_claims_printability_without_full_checks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "box.glb"
            trimesh.creation.box().export(path)
            report = technical_mesh_report(path)
        self.assertIn("status", report["self_intersections"])
        self.assertFalse(report["3d_printing_ready"])
        self.assertIn("not a measure of resemblance", report["score_interpretation"])


if __name__ == "__main__":
    unittest.main()
