from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def inspect_split(split_dir: Path) -> tuple[int, set[str], Counter[str]]:
    manifest = split_dir / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    object_ids: set[str] = set()
    category_counts: Counter[str] = Counter()
    checked_targets: set[Path] = set()
    for row in rows:
        object_id = str(row.get("object_id", "")).strip()
        if not object_id:
            raise ValueError(f"{manifest}: object_id is required")
        object_ids.add(object_id)
        category_counts[str(row.get("category") or "uncategorized")] += 1
        image = (split_dir / row["image"]).resolve()
        target = (split_dir / row["target"]).resolve()
        if split_dir.resolve() not in image.parents or split_dir.resolve() not in target.parents:
            raise ValueError("Manifest path escapes split folder")
        if not image.is_file() or not target.is_file():
            raise FileNotFoundError(f"Missing image or target for sample {row.get('sample_id')}")
        if target in checked_targets:
            continue
        checked_targets.add(target)
        with np.load(target, allow_pickle=False) as data:
            if "resolution" in data.files:
                resolution = int(np.asarray(data["resolution"]).reshape(-1)[0])
            elif "occupancy" in data.files:
                resolution = int(data["occupancy"].shape[0])
            else:
                raise ValueError(f"{target}: cannot determine target resolution")
            if resolution not in (64, 128):
                raise ValueError(f"{target}: supported resolutions are 64 and 128, got {resolution}")
            if "occupancy_coords" in data.files:
                required = {"occupancy_coords", "surface_coords", "base_color_values", "roughness_values", "metallic_values", "opacity_values", "normal_values"}
                missing = required - set(data.files)
                if missing:
                    raise ValueError(f"{target}: sparse target missing {sorted(missing)}")
                coords = np.asarray(data["occupancy_coords"])
                surface = np.asarray(data["surface_coords"])
                for name, points in (("occupancy_coords", coords), ("surface_coords", surface)):
                    if points.ndim != 2 or points.shape[1] != 3:
                        raise ValueError(f"{target}: {name} must be Nx3 ZYX coordinates")
                    if points.size and (points.min() < 0 or points.max() >= resolution):
                        raise ValueError(f"{target}: {name} contain out-of-range indices")
                expected = {
                    "base_color_values": (len(surface), 3),
                    "roughness_values": (len(surface), 1),
                    "metallic_values": (len(surface), 1),
                    "opacity_values": (len(surface), 1),
                    "normal_values": (len(surface), 3),
                }
                for key, shape in expected.items():
                    if data[key].shape != shape:
                        raise ValueError(f"{target}: {key} has shape {data[key].shape}, expected {shape}")
                storage = "sparse"
            else:
                required = {"occupancy", "base_color", "roughness", "metallic", "opacity", "normals"}
                missing = required - set(data.files)
                if missing:
                    raise ValueError(f"{target}: dense target missing {sorted(missing)}")
                expected = {
                    "occupancy": (resolution, resolution, resolution),
                    "base_color": (resolution, resolution, resolution, 3),
                    "roughness": (resolution, resolution, resolution, 1),
                    "metallic": (resolution, resolution, resolution, 1),
                    "opacity": (resolution, resolution, resolution, 1),
                    "normals": (resolution, resolution, resolution, 3),
                }
                for key, shape in expected.items():
                    if data[key].shape != shape:
                        raise ValueError(f"{target}: {key} has shape {data[key].shape}, expected {shape}")
                storage = "dense"
            if not any(float(np.asarray(data["confidence_occupancy"]).reshape(-1)[0]) > 0 for _ in [0]):
                raise ValueError(f"{target}: occupancy has no supervised confidence")
    if not rows:
        raise ValueError(f"Split {split_dir.name} contains no samples")
    return len(rows), object_ids, category_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate OMNIMESH 64/128 dataset and object isolation")
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    stats = {}
    ids = {}
    all_categories = Counter()
    for split in ("train", "validation", "test"):
        count, object_ids, categories = inspect_split(args.data / split)
        stats[split] = {"samples": count, "objects": len(object_ids), "categories": dict(categories)}
        ids[split] = object_ids
        all_categories.update(categories)
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = ids[left] & ids[right]
        if overlap:
            raise ValueError(f"Object leakage between {left} and {right}: {sorted(overlap)[:10]}")
    print(json.dumps({
        "valid": True,
        "splits": stats,
        "category_sample_counts": dict(all_categories),
        "object_level_isolation": True,
        "supported_resolutions": [64, 128],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
