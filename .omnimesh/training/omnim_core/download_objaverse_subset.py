from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

LICENSE_MAP = {
    "cc0": ("CC0-1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
    "by": ("CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/"),
}
MANIFEST_FIELDS = [
    "asset_id", "asset_path", "source", "source_url", "object_page_url", "source_version",
    "license", "license_url", "author", "attribution", "commercial_use_allowed", "category", "label_kind",
]


def _author(annotation: dict[str, Any]) -> str:
    for key in ("author", "creator"):
        value = annotation.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            for nested_key in ("displayName", "name", "username"):
                nested = value.get(nested_key)
                if nested and str(nested).strip():
                    return str(nested).strip()
    user = annotation.get("user")
    if isinstance(user, dict):
        for key in ("displayName", "username"):
            if user.get(key):
                return str(user[key]).strip()
    return ""


def _category(annotation: dict[str, Any], lvis_category: str | None = None) -> str:
    if lvis_category:
        return lvis_category
    categories = annotation.get("categories") or []
    for entry in categories:
        if isinstance(entry, dict):
            value = entry.get("name") or entry.get("slug")
        else:
            value = entry
        if value:
            return str(value).strip().lower().replace("_", " ")
    tags = annotation.get("tags") or []
    for entry in tags:
        value = entry.get("name") if isinstance(entry, dict) else entry
        if value:
            return str(value).strip().lower().replace("_", " ")
    return "uncategorized"


def category_map(objaverse: Any, annotations: dict[str, dict[str, Any]]) -> dict[str, str]:
    result: dict[str, str] = {}
    try:
        lvis = objaverse.load_lvis_annotations()
        for category, uids in lvis.items():
            for uid in uids:
                result.setdefault(str(uid), str(category).strip().lower().replace("_", " "))
    except Exception as exc:
        print(f"WARNING: LVIS category map unavailable ({type(exc).__name__}: {exc}); use annotation tags.", flush=True)
    for uid, annotation in annotations.items():
        result.setdefault(str(uid), _category(annotation))
    return result


def stratified_round_robin(
    eligible: list[str], categories: dict[str, str], *, maximum: int, category_cap: int, seed: int
) -> list[str]:
    rng = random.Random(seed)
    buckets: dict[str, list[str]] = defaultdict(list)
    for uid in eligible:
        buckets[categories.get(uid, "uncategorized") or "uncategorized"].append(uid)
    queues: dict[str, deque[str]] = {}
    for category, ids in sorted(buckets.items()):
        rng.shuffle(ids)
        if category_cap > 0:
            ids = ids[:category_cap]
        queues[category] = deque(ids)
    selected: list[str] = []
    category_order = list(queues)
    rng.shuffle(category_order)
    while category_order and (maximum == 0 or len(selected) < maximum):
        next_round = []
        for category in category_order:
            queue = queues[category]
            if queue and (maximum == 0 or len(selected) < maximum):
                selected.append(queue.popleft())
            if queue:
                next_round.append(category)
        category_order = next_round
    return selected


def write_manifest(path: Path, rows_by_id: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [rows_by_id[key] for key in sorted(rows_by_id)]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def load_existing_manifest(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {str(row.get("asset_id", "")).strip(): row for row in csv.DictReader(handle) if row.get("asset_id")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download category-balanced Objaverse 1.0 assets individually licensed CC0/CC-BY")
    parser.add_argument("--output-assets", type=Path, default=Path("data/source_assets"))
    parser.add_argument("--output-csv", type=Path, default=Path("data/assets_manifest.csv"))
    parser.add_argument("--max-assets", type=int, default=5000, help="Start with 2k-5k; 0 means every eligible object")
    parser.add_argument("--category-cap", type=int, default=250, help="Maximum number from one LVIS/tag category; 0 disables cap")
    parser.add_argument("--batch-size", type=int, default=100, help="Download incrementally so a runtime interruption is resumable")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download-processes", type=int, default=4)
    parser.add_argument("--accept-objaverse-odc-by-terms", action="store_true", help="Confirm you reviewed dataset-level ODC-By 1.0 terms in addition to each object's license")
    args = parser.parse_args()
    if not args.accept_objaverse_odc_by_terms:
        parser.error("Review Objaverse ODC-By 1.0 terms, then pass --accept-objaverse-odc-by-terms. Individual object licenses do not replace dataset terms.")
    if args.max_assets < 0 or args.category_cap < 0 or args.batch_size < 1 or args.download_processes < 1:
        parser.error("max-assets/category-cap cannot be negative; batch-size and download-processes must be positive")
    try:
        import objaverse
    except ImportError as exc:
        raise SystemExit("Install the official Objaverse client first: pip install objaverse") from exc

    print("Loading Objaverse 1.0 metadata. First run may take several minutes.", flush=True)
    uids = objaverse.load_uids()
    annotations = objaverse.load_annotations(uids)
    categories = category_map(objaverse, annotations)
    eligible: list[str] = []
    rejected_missing_author = 0
    for uid in uids:
        annotation = annotations.get(uid, {})
        license_code = str(annotation.get("license", "")).strip().lower()
        if license_code not in LICENSE_MAP:
            continue
        # Attribution is a condition for CC-BY. Do not select rows that cannot
        # produce a legally complete record from official API metadata.
        if license_code == "by" and not _author(annotation):
            rejected_missing_author += 1
            continue
        eligible.append(str(uid))

    selected = stratified_round_robin(
        eligible, categories, maximum=args.max_assets, category_cap=args.category_cap, seed=args.seed,
    )
    if not selected:
        raise SystemExit("No objects with usable individual CC0 or CC-BY metadata were found.")

    args.output_assets.mkdir(parents=True, exist_ok=True)
    rows_by_id = load_existing_manifest(args.output_csv)
    print(
        f"Eligible CC0/CC-BY with required attribution: {len(eligible):,}; "
        f"selected: {len(selected):,}; missing CC-BY author excluded: {rejected_missing_author:,}",
        flush=True,
    )

    for start in range(0, len(selected), args.batch_size):
        batch = selected[start:start + args.batch_size]
        to_download = [uid for uid in batch if not (args.output_assets / f"{uid}.glb").is_file()]
        downloaded: dict[str, str] = {}
        if to_download:
            downloaded = objaverse.load_objects(uids=to_download, download_processes=args.download_processes)
        for uid in batch:
            annotation = annotations.get(uid, {})
            normalized, license_url = LICENSE_MAP[str(annotation.get("license", "")).lower()]
            dest = args.output_assets / f"{uid}.glb"
            source_path = downloaded.get(uid)
            if not dest.is_file() and source_path and Path(source_path).is_file():
                if Path(source_path).resolve() != dest.resolve():
                    shutil.copy2(source_path, dest)
            if not dest.is_file():
                continue
            author = _author(annotation)
            name = str(annotation.get("name") or uid).strip()
            source_url = str(annotation.get("viewerUrl") or f"https://sketchfab.com/3d-models/{uid}")
            attribution = f"{name} by {author}, licensed under {normalized}" if author else ""
            rows_by_id[uid] = {
                "asset_id": uid,
                "asset_path": dest.name,
                "source": "Objaverse 1.0",
                "source_url": source_url,
                "object_page_url": source_url,
                "source_version": "Objaverse 1.0 API; metadata retrieved at download time",
                "license": normalized,
                "license_url": license_url,
                "author": author,
                "attribution": attribution,
                "commercial_use_allowed": "true",
                "category": categories.get(uid, "uncategorized"),
                "label_kind": "ground_truth",
            }
        write_manifest(args.output_csv, rows_by_id)
        print(f"Batch {start // args.batch_size + 1}: files with manifest rows {len(rows_by_id):,}/{len(selected):,}", flush=True)

    print(f"Downloaded/available files: {len(rows_by_id):,}")
    print(f"Manifest: {args.output_csv.resolve()}")
    print("Next: run audit_asset_manifest.py, then clean_asset_manifest.py. The audit remains the final allow/deny authority.")


if __name__ == "__main__":
    main()
