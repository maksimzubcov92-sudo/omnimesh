from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from build_npz_dataset import assign_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge ground-truth and teacher datasets, then create one global object-level split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", type=Path, nargs="+", required=True, help="Prepared dataset roots to merge")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-percent", type=int, default=80)
    parser.add_argument("--validation-percent", type=int, default=10)
    args = parser.parse_args()

    records = []
    object_ids = set()
    for dataset_index, dataset_root in enumerate(args.datasets):
        dataset_root = dataset_root.resolve()
        for source_split in ("train", "validation", "test"):
            manifest = dataset_root / source_split / "manifest.jsonl"
            if not manifest.is_file():
                raise FileNotFoundError(manifest)
            for line in manifest.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                row["_source_dataset"] = dataset_index
                row["_source_split"] = source_split
                row["_source_root"] = str(dataset_root)
                row["_object_id"] = str(row["object_id"])
                records.append(row)
                object_ids.add(str(row["object_id"]))

    split_map = assign_splits(sorted(object_ids), args.seed, args.train_percent, args.validation_percent)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    handles = {}
    counts = {split: 0 for split in ("train", "validation", "test")}
    object_counts = {split: set() for split in counts}
    seen_sample_ids: set[tuple[str, str]] = set()
    try:
        for split in counts:
            split_root = output / split
            split_root.mkdir(parents=True, exist_ok=True)
            handles[split] = (split_root / "manifest.jsonl").open("w", encoding="utf-8")

        for index, row in enumerate(records):
            source_root = Path(row.pop("_source_root"))
            source_split = row.pop("_source_split")
            dataset_index = row.pop("_source_dataset")
            object_id = str(row.pop("_object_id"))
            split = split_map[object_id]
            original_sample_id = str(row["sample_id"])
            sample_id = original_sample_id
            key = (split, sample_id)
            if key in seen_sample_ids:
                sample_id = f"src{dataset_index}_{sample_id}"
                row["sample_id"] = sample_id
                key = (split, sample_id)
            seen_sample_ids.add(key)

            source_image = (source_root / source_split / row["image"]).resolve()
            source_target = (source_root / source_split / row["target"]).resolve()
            source_split_root = (source_root / source_split).resolve()
            if source_split_root not in source_image.parents or source_split_root not in source_target.parents:
                raise ValueError("A source manifest path escapes its dataset split")
            if not source_image.is_file() or not source_target.is_file():
                raise FileNotFoundError(f"Missing sample data for {sample_id}")

            target_dir = output / split / "objects" / f"src{dataset_index}_{sample_id}"
            target_dir.mkdir(parents=True, exist_ok=True)
            image_out = target_dir / source_image.name
            target_out = target_dir / source_target.name
            shutil.copy2(source_image, image_out)
            shutil.copy2(source_target, target_out)
            row["sample_id"] = sample_id
            row["object_id"] = object_id
            row["image"] = str(image_out.relative_to(output / split))
            row["target"] = str(target_out.relative_to(output / split))
            row["source_dataset_index"] = dataset_index
            row["source_split_before_global_reassignment"] = source_split
            handles[split].write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[split] += 1
            object_counts[split].add(object_id)
    finally:
        for handle in handles.values():
            handle.close()

    report = {
        "merged_dataset_roots": [str(path.resolve()) for path in args.datasets],
        "global_object_level_split": {split: len(values) for split, values in object_counts.items()},
        "sample_counts": counts,
        "seed": args.seed,
        "note": "All input samples for the same object_id are assigned to one common split. Run validate_dataset.py after merging.",
    }
    (output / "merge_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
