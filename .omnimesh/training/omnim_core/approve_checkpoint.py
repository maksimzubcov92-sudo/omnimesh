from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_matches_evaluation(checkpoint_sha256: str, summary: dict) -> bool:
    """Require the real-photo report to describe these exact checkpoint bytes."""
    return (
        summary.get("format") in {"omnim-evaluation-v3", "omnim-evaluation-v4"}
        and bool(summary.get("checkpoint_sha256"))
        and str(summary["checkpoint_sha256"]) == checkpoint_sha256
    )


def wilson_lower_bound(wins: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    p = wins / total
    denominator = 1.0 + z * z / total
    center = p + z * z / (2 * total)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total)
    return (center - margin) / denominator


def _read_unique_csv(path: Path, required: set[str]) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        rows: dict[str, dict[str, str]] = {}
        for line_number, row in enumerate(reader, start=2):
            object_id = str(row.get("object_id", "")).strip()
            if not object_id:
                raise ValueError(f"{path}:{line_number}: object_id is empty")
            if object_id in rows:
                raise ValueError(f"{path}:{line_number}: duplicate object_id {object_id!r}")
            rows[object_id] = {key: str(value or "").strip() for key, value in row.items() if key}
    return rows


def score_human_review(review_csv: Path, key_csv: Path) -> dict:
    reviews = _read_unique_csv(review_csv, {"object_id", "vote"})
    key = _read_unique_csv(key_csv, {"object_id", "model_a", "model_b"})
    review_ids, key_ids = set(reviews), set(key)
    missing_reviews = sorted(key_ids - review_ids)
    unexpected_reviews = sorted(review_ids - key_ids)

    wins = losses = ties = invalid_votes = 0
    for object_id in sorted(review_ids & key_ids):
        row = reviews[object_id]
        answer = key[object_id]
        model_a = answer["model_a"].lower()
        model_b = answer["model_b"].lower()
        if {model_a, model_b} != {"student", "baseline"}:
            raise ValueError(f"Answer key for {object_id!r} must map A/B to student and baseline exactly once")
        vote = row.get("vote", "").strip().upper()
        if vote == "TIE":
            ties += 1
        elif vote in {"A", "B"}:
            winner = answer[f"model_{vote.lower()}"]
            if winner == "student":
                wins += 1
            else:
                losses += 1
        else:
            invalid_votes += 1

    decisive = wins + losses
    completed = decisive + ties
    return {
        "answer_key_pairs": len(key),
        "submitted_pairs": len(reviews),
        "matched_pairs": len(review_ids & key_ids),
        "reviewed_pairs": completed,
        "completed_pairs": completed,
        "missing_review_ids": missing_reviews[:100],
        "missing_review_id_count": len(missing_reviews),
        "unexpected_review_ids": unexpected_reviews[:100],
        "unexpected_review_id_count": len(unexpected_reviews),
        "invalid_vote_count": invalid_votes,
        "coverage_complete": not missing_reviews and not unexpected_reviews and len(reviews) == len(key),
        "student_wins": wins,
        "baseline_wins": losses,
        "ties": ties,
        "decisive_votes": decisive,
        "student_win_rate_decisive": wins / decisive if decisive else None,
        "student_win_rate_wilson_95_lower": wilson_lower_bound(wins, decisive),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict gate: prevent unvalidated checkpoints from activating the website")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--real-photo-summary", type=Path, required=True)
    parser.add_argument("--blind-review", type=Path, required=True)
    parser.add_argument("--answer-key-private", type=Path, required=True)
    parser.add_argument("--min-real-objects", type=int, default=100)
    parser.add_argument("--min-human-pairs", type=int, default=50)
    parser.add_argument("--min-iou", type=float, default=0.55)
    parser.add_argument("--max-chamfer", type=float, default=0.03)
    parser.add_argument("--output-report", type=Path, default=Path("reports/production_gate.json"))
    args = parser.parse_args()
    if args.min_real_objects < 1 or args.min_human_pairs < 1 or not 0 <= args.min_iou <= 1 or args.max_chamfer <= 0:
        parser.error("Invalid production gate thresholds")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    summary = json.loads(args.real_photo_summary.read_text(encoding="utf-8"))
    checkpoint_sha256 = sha256_file(args.checkpoint)
    if summary.get("format") not in {"omnim-evaluation-v3", "omnim-evaluation-v4"}:
        raise ValueError("Unsupported evaluation summary. Re-run evaluate.py to create a supported summary with checkpoint SHA-256.")
    if summary.get("format") == "omnim-evaluation-v4" and summary.get("split") != "test":
        raise ValueError("Production approval requires the untouched split=test report. Validation is for model selection only.")

    checkpoint_matches = checkpoint_matches_evaluation(checkpoint_sha256, summary)
    metrics = summary.get("metrics_mean", {})
    domain_object_counts = summary.get("domain_object_counts", {})
    real_photo_objects = int(domain_object_counts.get("real_photo", 0))
    # v4 writes pose-aware production metrics: raw pose-sensitive scores when
    # extrinsics are known, rigid-ICP-aligned shape scores when they are not.
    if summary.get("format") == "omnim-evaluation-v4":
        iou = metrics.get("production_shape_iou")
        chamfer = metrics.get("production_shape_chamfer_world_units")
    else:
        iou = metrics.get("occupancy_iou")
        chamfer = metrics.get("symmetric_chamfer_world_units")
    human = score_human_review(args.blind_review, args.answer_key_private)

    checkpoint_payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint_structure_valid = (
        isinstance(checkpoint_payload, dict)
        and checkpoint_payload.get("format") == "omnim-core-student-v1"
        and isinstance(checkpoint_payload.get("model_state_dict"), dict)
        and isinstance(checkpoint_payload.get("model_config"), dict)
        and int(checkpoint_payload.get("epoch", 0)) >= 1
        and math.isfinite(float(checkpoint_payload.get("validation_loss", float("nan"))))
    )

    checks = {
        "checkpoint_structure": checkpoint_structure_valid,
        "checkpoint_matches_evaluation_sha256": checkpoint_matches,
        "independent_real_photo_objects": real_photo_objects >= args.min_real_objects,
        "occupancy_iou": iou is not None and math.isfinite(float(iou)) and float(iou) >= args.min_iou,
        "chamfer": chamfer is not None and math.isfinite(float(chamfer)) and 0 <= float(chamfer) <= args.max_chamfer,
        "human_review_coverage": bool(human["coverage_complete"]) and int(human["invalid_vote_count"]) == 0,
        "human_review_count": int(human["completed_pairs"]) >= args.min_human_pairs,
        "human_preference": int(human["decisive_votes"]) >= args.min_human_pairs and float(human["student_win_rate_wilson_95_lower"]) > 0.5,
    }
    approved = all(checks.values())
    report = {
        "approved": approved,
        "checks": checks,
        "checkpoint_sha256": checkpoint_sha256,
        "thresholds": {"min_real_objects": args.min_real_objects, "min_human_pairs": args.min_human_pairs, "min_iou": args.min_iou, "max_chamfer": args.max_chamfer, "human_win_wilson_lower_min": 0.5},
        "real_photo_summary": str(args.real_photo_summary.resolve()),
        "evaluation_split": summary.get("split", "legacy_unspecified"),
        "real_photo_object_count": real_photo_objects,
        "shape_metrics_used": {"occupancy_iou": iou, "symmetric_chamfer_world_units": chamfer},
        "human_review": human,
        "note": "Thresholds are project release gates, not universal scientific standards. Calibrate them on a representative, rights-cleared benchmark and freeze the test set before use.",
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not approved:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit("Production gate NOT PASSED. Checkpoint remains unapproved and website inference stays disabled.")

    checkpoint_payload["production_approved"] = True
    checkpoint_payload["production_gate_report"] = str(args.output_report.resolve())
    checkpoint_payload["production_gate_metrics"] = report
    fd, temp_name = tempfile.mkstemp(prefix=".approved_core_", suffix=".pt", dir=args.checkpoint.parent)
    os.close(fd)
    try:
        torch.save(checkpoint_payload, temp_name)
        os.replace(temp_name, args.checkpoint)
    finally:
        Path(temp_name).unlink(missing_ok=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"APPROVED checkpoint: {args.checkpoint.resolve()}")


if __name__ == "__main__":
    main()
