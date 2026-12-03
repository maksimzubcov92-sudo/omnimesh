"""DB layer: connections are closed and behaviour is unchanged (no torch needed)."""
from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app import db  # noqa: E402


class DbSessionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig = db.DB_PATH
        db.DB_PATH = Path(self._tmp.name) / "t.sqlite3"
        db.init_db()

    def tearDown(self):
        db.DB_PATH = self._orig
        self._tmp.cleanup()

    def test_session_closes_connection(self):
        with db._session() as con:
            con.execute("SELECT 1")
        with self.assertRaises(sqlite3.ProgrammingError):
            con.execute("SELECT 1")

    def test_session_rolls_back_on_error(self):
        db.create_job("j1", "omnim_core", Path("a.png"))
        with self.assertRaises(RuntimeError):
            with db._session() as con:
                con.execute("UPDATE jobs SET status='x' WHERE id='j1'")
                raise RuntimeError("boom")
        self.assertEqual(db.get_job("j1")["status"], "queued")

    def test_job_roundtrip_and_feedback(self):
        db.create_job("j2", "omnim_core", Path("a.png"))
        db.update_job("j2", status="completed", progress=100)
        db.add_model_result("j2", "omnim-core", "success", "o.glb", 90.0, {"k": 1})
        job = db.get_job("j2")
        self.assertEqual((job["status"], job["progress"]), ("completed", 100))
        self.assertEqual(job["results"][0]["metrics"], {"k": 1})
        db.add_feedback("j2", 4, "ok", False)
        db.add_feedback("j2", 5, "better", True)  # upsert, no UNIQUE error
        with self.assertRaises(ValueError):
            db.add_feedback("missing", 3, "", False)
        self.assertIsNone(db.get_job("missing"))


if __name__ == "__main__":
    unittest.main()
