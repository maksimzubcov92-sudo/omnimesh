from __future__ import annotations

import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

from approve_checkpoint import checkpoint_matches_evaluation, score_human_review


class ApprovalGateTests(unittest.TestCase):
    def _write_csv(self, path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_blind_review_requires_exact_ids_and_valid_completed_votes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            review = root / "review.csv"
            key = root / "key.csv"
            ids = ["obj-1", "obj-2", "obj-3"]
            self._write_csv(review, ["object_id", "vote"], [
                {"object_id": "obj-1", "vote": "A"},
                {"object_id": "obj-2", "vote": "B"},
                {"object_id": "obj-3", "vote": "TIE"},
            ])
            self._write_csv(key, ["object_id", "model_a", "model_b"], [
                {"object_id": "obj-1", "model_a": "student", "model_b": "baseline"},
                {"object_id": "obj-2", "model_a": "baseline", "model_b": "student"},
                {"object_id": "obj-3", "model_a": "student", "model_b": "baseline"},
            ])
            result = score_human_review(review, key)
            self.assertTrue(result["coverage_complete"])
            self.assertEqual(result["completed_pairs"], 3)
            self.assertEqual(result["student_wins"], 2)
            self.assertEqual(result["baseline_wins"], 0)
            self.assertEqual(result["ties"], 1)

    def test_blind_review_does_not_count_unknown_or_missing_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            review = root / "review.csv"
            key = root / "key.csv"
            self._write_csv(review, ["object_id", "vote"], [
                {"object_id": "obj-1", "vote": "A"},
                {"object_id": "not-in-key", "vote": "B"},
                {"object_id": "obj-2", "vote": ""},
            ])
            self._write_csv(key, ["object_id", "model_a", "model_b"], [
                {"object_id": "obj-1", "model_a": "student", "model_b": "baseline"},
                {"object_id": "obj-2", "model_a": "baseline", "model_b": "student"},
                {"object_id": "obj-3", "model_a": "student", "model_b": "baseline"},
            ])
            result = score_human_review(review, key)
            self.assertFalse(result["coverage_complete"])
            self.assertEqual(result["completed_pairs"], 1)
            self.assertEqual(result["invalid_vote_count"], 1)
            self.assertEqual(result["missing_review_id_count"], 1)
            self.assertEqual(result["unexpected_review_id_count"], 1)

    def test_blind_review_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            review = root / "review.csv"
            key = root / "key.csv"
            self._write_csv(review, ["object_id", "vote"], [
                {"object_id": "obj-1", "vote": "A"},
                {"object_id": "obj-1", "vote": "B"},
            ])
            self._write_csv(key, ["object_id", "model_a", "model_b"], [
                {"object_id": "obj-1", "model_a": "student", "model_b": "baseline"},
            ])
            with self.assertRaisesRegex(ValueError, "duplicate object_id"):
                score_human_review(review, key)

    def test_answer_key_must_map_exactly_one_student_and_one_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            review = root / "review.csv"
            key = root / "key.csv"
            self._write_csv(review, ["object_id", "vote"], [{"object_id": "obj-1", "vote": "A"}])
            self._write_csv(key, ["object_id", "model_a", "model_b"], [{"object_id": "obj-1", "model_a": "student", "model_b": "student"}])
            with self.assertRaisesRegex(ValueError, "map A/B"):
                score_human_review(review, key)

    def test_evaluation_report_is_bound_to_exact_checkpoint_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "core.pt"
            checkpoint.write_bytes(b"checkpoint-bytes")
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            summary = {"format": "omnim-evaluation-v3", "checkpoint_sha256": digest}
            self.assertTrue(checkpoint_matches_evaluation(digest, summary))
            checkpoint.write_bytes(b"different-checkpoint")
            changed_digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            self.assertFalse(checkpoint_matches_evaluation(changed_digest, summary))
            self.assertFalse(checkpoint_matches_evaluation(digest, {"format": "omnim-evaluation-v2", "checkpoint_sha256": digest}))


if __name__ == "__main__":
    unittest.main()
