from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create blind A/B mesh-comparison sheets for human evaluation")
    parser.add_argument("--manifest", type=Path, required=True, help="CSV with object_id, reference_image, student_glb, baseline_glb")
    parser.add_argument("--output", type=Path, default=Path("reports/blind_review"))
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    required = {"object_id", "reference_image", "student_glb", "baseline_glb"}
    with args.manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            parser.error(f"Input CSV missing: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise SystemExit("No review rows provided")
    if len({r["object_id"] for r in rows}) != len(rows):
        raise SystemExit("Each object_id must appear exactly once in the blind-comparison manifest")

    args.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    review_rows, key_rows = [], []
    for row in rows:
        if not all(Path(row[key]).is_file() for key in ("reference_image", "student_glb", "baseline_glb")):
            raise FileNotFoundError(f"Missing input asset for object {row['object_id']}")
        student_is_a = bool(rng.getrandbits(1))
        a, b = (row["student_glb"], row["baseline_glb"]) if student_is_a else (row["baseline_glb"], row["student_glb"])
        review_rows.append({
            "object_id": row["object_id"],
            "reference_image": str(Path(row["reference_image"]).resolve()),
            "model_a_glb": str(Path(a).resolve()),
            "model_b_glb": str(Path(b).resolve()),
            "vote": "",
            "rating_a_1_to_5": "",
            "rating_b_1_to_5": "",
            "notes": "",
        })
        key_rows.append({"object_id": row["object_id"], "model_a": "student" if student_is_a else "baseline", "model_b": "baseline" if student_is_a else "student"})
    fields = list(review_rows[0].keys())
    with (args.output / "blind_review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(review_rows)
    with (args.output / "blind_answer_key_private.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(key_rows[0].keys()))
        writer.writeheader(); writer.writerows(key_rows)
    print(f"Created {len(review_rows)} blind comparisons in {args.output.resolve()}")
    print("Do not give blind_answer_key_private.csv to reviewers. Reviewers should vote A, B or tie.")


if __name__ == "__main__":
    main()
