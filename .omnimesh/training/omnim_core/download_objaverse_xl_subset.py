"""Download a category-balanced, resumable CC0 / CC-BY Objaverse-XL subset."""
from __future__ import annotations

import argparse
import csv
import inspect
import random
import shutil
from collections import defaultdict, deque
from pathlib import Path
from typing import Any
from urllib.parse import unquote

LICENSE_MAP = {
    "cc0": ("CC0-1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
    "cc0-1.0": ("CC0-1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
    "cc0 1.0": ("CC0-1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
    "cc-by": ("CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "cc-by-4.0": ("CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "cc by 4.0": ("CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "cc by 4.0 international": ("CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/"),
}
MANIFEST_FIELDS = [
    "asset_id", "asset_path", "source", "source_url", "object_page_url", "source_version",
    "license", "license_url", "author", "attribution", "commercial_use_allowed", "category", "label_kind",
]
UID_COLUMNS = ("uid", "UID", "fileIdentifier", "file_identifier", "identifier", "id")
LICENSE_COLUMNS = ("license", "licenseType", "license_type", "license_url")
AUTHOR_COLUMNS = ("author", "creator", "username", "artist", "displayName")
NAME_COLUMNS = ("name", "title", "fileName", "filename")
URL_COLUMNS = ("uri", "url", "source_url", "viewerUrl", "fileIdentifier")
SOURCE_COLUMNS = ("source", "sourcePlatform", "source_platform", "platform")
CATEGORY_COLUMNS = ("category", "categories", "category_name", "product_type", "class", "tags")


def first_value(record: dict[str, Any], names: tuple[str, ...]) -> str:
    for name in names:
        value = record.get(name)
        if isinstance(value, dict):
            for nested_key in ("displayName", "name", "username", "label"):
                if value.get(nested_key):
                    return str(value[nested_key]).strip()
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, dict):
                    item = item.get("name") or item.get("slug") or item.get("label")
                if item and str(item).strip():
                    return str(item).strip().lower().replace("_", " ")
        elif value is not None and str(value).strip():
            return str(value).strip()
    return ""


def normalize_license(value: str) -> tuple[str, str] | None:
    text = unquote((value or "").strip().lower()).replace("_", "-")
    if "by-nc" in text or "by-sa" in text or "by-nd" in text or "noncommercial" in text or "sharealike" in text:
        return None
    if "creativecommons.org/publicdomain/zero/1.0" in text or text in {"cc0", "cc0-1.0", "cc0 1.0"}:
        return LICENSE_MAP["cc0-1.0"]
    if "creativecommons.org/licenses/by/4.0" in text or text in {"cc-by", "cc-by-4.0", "cc by 4.0", "cc by 4.0 international"}:
        return LICENSE_MAP["cc-by-4.0"]
    return None


def _category(record: dict[str, Any]) -> str:
    return first_value(record, CATEGORY_COLUMNS).strip().lower().replace("_", " ") or "uncategorized"


def rows_from_annotations(annotations: Any) -> list[dict[str, Any]]:
    if hasattr(annotations, "to_dict") and hasattr(annotations, "columns"):
        try:
            records = annotations.reset_index().to_dict(orient="records")
        except Exception:
            records = annotations.to_dict(orient="records")
    elif isinstance(annotations, dict):
        records = []
        for uid, value in annotations.items():
            record = dict(value) if isinstance(value, dict) else {"metadata": value}
            record.setdefault("uid", uid)
            records.append(record)
    else:
        records = list(annotations)

    result: list[dict[str, Any]] = []
    for raw in records:
        if not isinstance(raw, dict):
            continue
        record = dict(raw)
        for nested_key in ("metadata", "metadata_json", "user", "creator", "owner"):
            nested = record.get(nested_key)
            if isinstance(nested, dict):
                if nested_key in {"user", "creator", "owner"}:
                    author = first_value(nested, ("displayName", "name", "username", "author"))
                    if author and not first_value(record, AUTHOR_COLUMNS):
                        record["author"] = author
                else:
                    record = {**nested, **record}
        uid = first_value(record, UID_COLUMNS)
        license_info = normalize_license(first_value(record, LICENSE_COLUMNS))
        if not uid or not license_info:
            continue
        author = first_value(record, AUTHOR_COLUMNS)
        if license_info[0] == "CC-BY-4.0" and not author:
            continue
        source_url = first_value(record, URL_COLUMNS)
        if source_url and not source_url.startswith(("http://", "https://")):
            source_url = f"https://objaverse.allenai.org/objaverse-xl/{uid}"
        result.append({
            "uid": uid,
            "license": license_info[0],
            "license_url": license_info[1],
            "author": author,
            "name": first_value(record, NAME_COLUMNS) or uid,
            "source_url": source_url or f"https://objaverse.allenai.org/objaverse-xl/{uid}",
            "source": first_value(record, SOURCE_COLUMNS) or "Objaverse-XL",
            "category": _category(record),
            "raw": record,
        })
    return result


def stratified_round_robin(rows: list[dict[str, Any]], maximum: int, category_cap: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["category"] or "uncategorized"].append(row)
    queues: dict[str, deque[dict[str, Any]]] = {}
    for category, values in sorted(groups.items()):
        rng.shuffle(values)
        if category_cap > 0:
            values = values[:category_cap]
        queues[category] = deque(values)
    order = list(queues)
    rng.shuffle(order)
    selected: list[dict[str, Any]] = []
    while order and (maximum == 0 or len(selected) < maximum):
        keep = []
        for category in order:
            queue = queues[category]
            if queue and (maximum == 0 or len(selected) < maximum):
                selected.append(queue.popleft())
            if queue:
                keep.append(category)
        order = keep
    return selected


def call_download(download_fn: Any, uids: list[str], workers: int) -> dict[str, Any]:
    signature = inspect.signature(download_fn)
    parameters = signature.parameters
    kwargs: dict[str, Any] = {}
    if "uids" not in parameters:
        raise RuntimeError(f"Unsupported Objaverse-XL download_objects signature: {signature}; expected a uids parameter")
    kwargs["uids"] = uids
    if "download_processes" in parameters:
        kwargs["download_processes"] = workers
    elif "processes" in parameters:
        kwargs["processes"] = workers
    result = download_fn(**kwargs)
    if not isinstance(result, dict):
        raise RuntimeError("Objaverse-XL download_objects did not return a UID-to-path mapping")
    return result


def load_existing_manifest(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["asset_id"]: row for row in csv.DictReader(handle) if row.get("asset_id")}


def write_manifest(path: Path, rows_by_id: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows_by_id[key] for key in sorted(rows_by_id))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download category-balanced individual CC0 / CC-BY Objaverse-XL objects")
    parser.add_argument("--output-assets", type=Path, default=Path("data/source_assets_xl"))
    parser.add_argument("--output-csv", type=Path, default=Path("data/assets_xl_manifest.csv"))
    parser.add_argument("--max-assets", type=int, default=5000)
    parser.add_argument("--category-cap", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download-processes", type=int, default=4)
    parser.add_argument("--accept-objaverse-xl-odc-by-terms", action="store_true", help="Confirm you reviewed dataset-level ODC-By 1.0 terms")
    args = parser.parse_args()
    if not args.accept_objaverse_xl_odc_by_terms:
        parser.error("Review Objaverse-XL dataset-level ODC-By 1.0 terms, then pass --accept-objaverse-xl-odc-by-terms. Individual licenses remain separate.")
    if args.max_assets < 0 or args.category_cap < 0 or args.batch_size < 1 or args.download_processes < 1:
        parser.error("max-assets/category-cap cannot be negative; batch-size and download-processes must be positive")
    try:
        import objaverse.xl as oxl
    except ImportError as exc:
        raise SystemExit("Install the official Objaverse client first: pip install objaverse") from exc

    print("Loading Objaverse-XL metadata using oxl.get_annotations()...", flush=True)
    eligible = rows_from_annotations(oxl.get_annotations())
    selected = stratified_round_robin(eligible, args.max_assets, args.category_cap, args.seed)
    if not selected:
        raise SystemExit("No individually CC0 or CC-BY 4.0 rows with required attribution were found.")
    print(f"Eligible CC0/CC-BY rows with attribution: {len(eligible):,}; selected: {len(selected):,}", flush=True)

    args.output_assets.mkdir(parents=True, exist_ok=True)
    rows_by_id = load_existing_manifest(args.output_csv)
    for start in range(0, len(selected), args.batch_size):
        batch = selected[start:start + args.batch_size]
        download_uids = [
            row["uid"] for row in batch
            if not (args.output_assets / row["uid"]).is_dir() or not any((args.output_assets / row["uid"]).iterdir())
        ]
        downloaded = call_download(oxl.download_objects, download_uids, args.download_processes) if download_uids else {}
        for record in batch:
            uid = record["uid"]
            dest_dir = args.output_assets / uid
            dest_dir.mkdir(parents=True, exist_ok=True)
            source_path_raw = downloaded.get(uid)
            if source_path_raw:
                source_path = Path(source_path_raw).expanduser().resolve()
                if source_path.is_file() and not any(dest_dir.iterdir()):
                    if source_path.suffix.lower() == ".gltf":
                        for sibling in source_path.parent.iterdir():
                            if sibling.is_file():
                                shutil.copy2(sibling, dest_dir / sibling.name)
                    else:
                        shutil.copy2(source_path, dest_dir / f"asset{source_path.suffix.lower()}")
            if not any(dest_dir.iterdir()):
                continue
            files = sorted(path for path in dest_dir.iterdir() if path.is_file())
            main_asset = next((path for path in files if path.suffix.lower() in {".glb", ".gltf"}), files[0])
            author = record["author"]
            attribution = f"{record['name']} by {author}, licensed under {record['license']}" if author else ""
            rows_by_id[uid] = {
                "asset_id": uid,
                "asset_path": f"{uid}/{main_asset.name}",
                "source": record["source"],
                "source_url": record["source_url"],
                "object_page_url": record["source_url"],
                "source_version": "Objaverse-XL API; metadata retrieved at download time",
                "license": record["license"],
                "license_url": record["license_url"],
                "author": author,
                "attribution": attribution,
                "commercial_use_allowed": "true",
                "category": record["category"],
                "label_kind": "ground_truth",
            }
        write_manifest(args.output_csv, rows_by_id)
        print(f"Batch {start // args.batch_size + 1}: manifest rows {len(rows_by_id):,}/{len(selected):,}", flush=True)

    print(f"Downloaded/available assets: {len(rows_by_id):,}")
    print(f"Manifest: {args.output_csv.resolve()}")
    print("Run audit_asset_manifest.py before geometry cleaning. Audit remains the final allow/deny authority.")


if __name__ == "__main__":
    main()
