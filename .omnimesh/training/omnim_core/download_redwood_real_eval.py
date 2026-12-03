from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
import zipfile
from collections import defaultdict, deque
from pathlib import Path, PurePosixPath
from typing import Any

import requests

REPO_RAW = "https://raw.githubusercontent.com/isl-org/redwood-3dscan/master"
CDN_BASE = "https://redwood-3dscan.b-cdn.net"
PAPER_AUTHORS = "Sungjoon Choi; Qian-Yi Zhou; Stephen Miller; Vladlen Koltun"
ATTRIBUTION = (
    "A Large Dataset of Object Scans (Redwood), Choi et al. 2016; "
    "public-domain dataset; cite arXiv:1602.02481"
)
# Redwood RGB-D sequences contain registered 640x480 color/depth frames.
# Depth is unsigned 16-bit millimeters; the public scan index does not publish
# camera-to-world extrinsics, so pose remains explicitly unknown.
REDWOOD_INTRINSICS = {"fx": 525.0, "fy": 525.0, "cx": 319.5, "cy": 239.5, "width": 640, "height": 480}
DEPTH_SCALE_TO_M = 0.001
FIELDS = [
    "object_id", "image_path", "depth_path", "mesh_path", "source", "source_url", "source_version",
    "license", "author", "attribution",
    "image_license", "depth_license", "mesh_license", "image_author", "depth_author", "mesh_author",
    "image_attribution", "depth_attribution", "mesh_attribution", "commercial_use_allowed",
    "photo_rights_confirmed", "depth_rights_confirmed", "mesh_rights_confirmed", "real_photo_confirmed",
    "azimuth_degrees", "elevation_degrees", "camera_pose_known", "category", "ground_truth_kind",
    "frame_key", "depth_unit", "depth_scale_to_m", "fx", "fy", "cx", "cy", "image_width", "image_height",
    "rgbd_archive_path", "rgbd_archive_bytes", "rgbd_archive_sha256", "video_path", "video_bytes", "video_sha256",
    "depth_available", "depth_fallback_reason",
]


def normalize_existing_manifest_row(row: dict[str, str]) -> dict[str, str]:
    """Normalize legacy per-asset rights columns without inventing provenance."""
    normalized = dict(row)
    normalized["license"] = normalized.get("license") or normalized.get("image_license") or normalized.get("mesh_license") or ""
    normalized["author"] = normalized.get("author") or normalized.get("image_author") or normalized.get("mesh_author") or ""
    normalized["attribution"] = normalized.get("attribution") or normalized.get("image_attribution") or normalized.get("mesh_attribution") or ""
    for key in FIELDS:
        normalized.setdefault(key, "")
    return normalized


def object_is_complete(
    object_id: str,
    rows: list[dict[str, str]],
    root: Path,
    mesh_path: Path,
    rgbd_archive_path: Path | None,
    views_per_object: int,
) -> bool:
    """A cache entry is complete when its image/depth frames and same-scan mesh exist.

    The large source ZIP/MP4 may be removed after extracting selected views; hashes
    and downloaded byte counts remain in the manifest for provenance/resume budget.
    """
    if len(rows) < views_per_object or not mesh_path.is_file():
        return False
    for row in rows[:views_per_object]:
        image = root / row.get("image_path", "")
        if not image.is_file():
            return False
        depth_rel = str(row.get("depth_path", "")).strip()
        if depth_rel and not (root / depth_rel).is_file():
            return False
        if str(row.get("depth_available", "")).lower() in {"true", "1", "yes"} and not depth_rel:
            return False
    return True


def fetch_json(session: requests.Session, name: str) -> Any:
    response = session.get(f"{REPO_RAW}/{name}", timeout=(20, 120))
    response.raise_for_status()
    return response.json()


def invert_categories(categories: dict[str, list[str]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for category, ids in sorted(categories.items()):
        for scan_id in ids:
            result.setdefault(str(scan_id).zfill(5), str(category).strip().lower().replace("_", " "))
    return result


def stratified_scan_ids(mesh_ids: list[str], rgbd_ids: list[str], categories: dict[str, list[str]], limit: int, seed: int) -> list[str]:
    common = set(str(x).zfill(5) for x in mesh_ids) & set(str(x).zfill(5) for x in rgbd_ids)
    category_by_id = invert_categories(categories)
    groups: dict[str, list[str]] = defaultdict(list)
    for scan_id in sorted(common):
        groups[category_by_id.get(scan_id, "uncategorized")].append(scan_id)
    rng = random.Random(seed)
    queues: dict[str, deque[str]] = {}
    for category, ids in sorted(groups.items()):
        rng.shuffle(ids)
        queues[category] = deque(ids)
    order = list(queues)
    rng.shuffle(order)
    selected: list[str] = []
    while order and len(selected) < limit:
        keep = []
        for category in order:
            if queues[category] and len(selected) < limit:
                selected.append(queues[category].popleft())
            if queues[category]:
                keep.append(category)
        order = keep
    return selected


def download_file(
    session: requests.Session, url: str, destination: Path, *, max_bytes: int = 0, retries: int = 3,
) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 0:
        cached_valid = destination.suffix.lower() != ".zip" or zipfile.is_zipfile(destination)
        if (max_bytes and destination.stat().st_size > max_bytes) or not cached_valid:
            destination.unlink()
        else:
            return destination.stat().st_size
    last_error: Exception | None = None
    for attempt in range(retries):
        part = destination.with_suffix(destination.suffix + ".part")
        try:
            total = 0
            with session.get(url, stream=True, timeout=(30, 180)) as response:
                if response.status_code == 404:
                    raise FileNotFoundError(f"Not found: {url}")
                response.raise_for_status()
                content_length = int(response.headers.get("Content-Length") or 0)
                if max_bytes and content_length > max_bytes:
                    raise ValueError(f"File is {content_length / (1024**2):.1f} MB, exceeding limit {max_bytes / (1024**2):.1f} MB")
                with part.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if max_bytes and total > max_bytes:
                            raise ValueError(f"Download exceeded limit {max_bytes / (1024**2):.1f} MB")
                        handle.write(chunk)
            if total <= 0:
                raise IOError("Downloaded file is empty")
            # Catch truncated/non-ZIP response bodies before caching them.
            if destination.suffix.lower() == ".zip" and not zipfile.is_zipfile(part):
                raise IOError("Downloaded RGB-D archive is not a valid ZIP file")
            part.replace(destination)
            return total
        except Exception as exc:
            last_error = exc
            part.unlink(missing_ok=True)
            if isinstance(exc, (FileNotFoundError, ValueError)):
                break
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    assert last_error is not None
    raise last_error


def _frame_key(name: str) -> str | None:
    stem = PurePosixPath(name.replace("\\", "/")).stem
    match = re.search(r"(\d+)", stem)
    if not match:
        return None
    return str(int(match.group(1)))


def _zip_rgbd_pairs(archive: zipfile.ZipFile) -> list[tuple[str, str, str]]:
    rgb_by_key: dict[str, list[str]] = defaultdict(list)
    depth_by_key: dict[str, list[str]] = defaultdict(list)
    for info in archive.infolist():
        if info.is_dir():
            continue
        suffix = PurePosixPath(info.filename).suffix.lower()
        key = _frame_key(info.filename)
        if not key:
            continue
        # Redwood frame members are small 640x480 RGB/depth files. Ignore
        # suspiciously large ZIP members instead of risking huge decompression.
        if info.file_size > 16 * 1024 * 1024:
            continue
        if suffix in {".jpg", ".jpeg"}:
            rgb_by_key[key].append(info.filename)
        elif suffix == ".png":
            depth_by_key[key].append(info.filename)
    pairs: list[tuple[str, str, str]] = []
    for key in sorted(set(rgb_by_key) & set(depth_by_key), key=lambda v: int(v)):
        rgbs = sorted(rgb_by_key[key])
        depths = sorted(depth_by_key[key])
        if len(rgbs) != 1 or len(depths) != 1:
            # Ambiguous frame naming is safer to reject than to pair arbitrary files.
            continue
        pairs.append((key, rgbs[0], depths[0]))
    return pairs


def _frame_sharpness(rgb_bytes: bytes) -> float:
    from io import BytesIO
    import numpy as np
    from PIL import Image, ImageFilter
    image = Image.open(BytesIO(rgb_bytes)).convert("L")
    edge = image.filter(ImageFilter.FIND_EDGES)
    values = np.asarray(edge, dtype=np.float32)
    return float(values.var())


def extract_rgbd_views(rgbd_archive: Path, output_dir: Path, views_per_object: int) -> list[dict[str, Any]]:
    """Extract synchronized RGB JPG + 16-bit depth PNG frames from Redwood RGB-D ZIP."""
    from io import BytesIO
    import numpy as np
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    existing_images = sorted(output_dir.glob("view_*.jpg"))
    existing_depths = sorted(output_dir.glob("depth_*.png"))
    if len(existing_images) >= views_per_object and len(existing_depths) >= views_per_object:
        results = []
        for i in range(views_per_object):
            image_path = output_dir / f"view_{i:02d}.jpg"
            depth_path = output_dir / f"depth_{i:02d}.png"
            if image_path.is_file() and depth_path.is_file():
                results.append({"image_path": image_path, "depth_path": depth_path, "frame_key": "cached"})
        if len(results) == views_per_object:
            return results

    with zipfile.ZipFile(rgbd_archive) as archive:
        pairs = _zip_rgbd_pairs(archive)
        if len(pairs) < views_per_object:
            raise RuntimeError(
                f"RGB-D ZIP has only {len(pairs)} unambiguous synchronized RGB/depth pairs; "
                f"need {views_per_object}. Archive layout may have changed."
            )
        positions = [round((i + 0.5) * (len(pairs) - 1) / views_per_object) for i in range(views_per_object)]
        selected_indices: list[int] = []
        for center in positions:
            candidates = sorted({max(0, min(len(pairs) - 1, center + offset)) for offset in (-1, 0, 1)})
            best_index, best_score = center, float("-inf")
            for index in candidates:
                _, rgb_name, depth_name = pairs[index]
                rgb_data = archive.read(rgb_name)
                depth_data = archive.read(depth_name)
                with Image.open(BytesIO(rgb_data)) as rgb_image:
                    rgb_size = rgb_image.size
                    if rgb_image.format not in {"JPEG", "JPG"}:
                        continue
                with Image.open(BytesIO(depth_data)) as depth_image:
                    depth_array = np.asarray(depth_image)
                    depth_size = depth_image.size
                    if depth_array.dtype != np.uint16 or depth_size != rgb_size:
                        continue
                    valid_ratio = float(np.count_nonzero(depth_array)) / max(1, depth_array.size)
                    if valid_ratio < 0.02:
                        continue
                score = _frame_sharpness(rgb_data)
                if score > best_score:
                    best_index, best_score = index, score
            if best_index in selected_indices:
                remaining = [i for i in range(len(pairs)) if i not in selected_indices]
                if not remaining:
                    continue
                best_index = min(remaining, key=lambda i: abs(i - center))
            selected_indices.append(best_index)

        results: list[dict[str, Any]] = []
        for view_index, pair_index in enumerate(selected_indices[:views_per_object]):
            frame_key, rgb_name, depth_name = pairs[pair_index]
            rgb_data = archive.read(rgb_name)
            depth_data = archive.read(depth_name)
            with Image.open(BytesIO(rgb_data)) as rgb_image:
                width, height = rgb_image.size
                if (width, height) != (640, 480):
                    raise RuntimeError(f"Unexpected Redwood RGB size {(width, height)}; expected (640, 480)")
            with Image.open(BytesIO(depth_data)) as depth_image:
                depth_array = np.asarray(depth_image)
                if depth_array.dtype != np.uint16 or depth_image.size != (width, height):
                    raise RuntimeError("Redwood depth must be registered uint16 PNG with the RGB image dimensions")
            image_path = output_dir / f"view_{view_index:02d}.jpg"
            depth_path = output_dir / f"depth_{view_index:02d}.png"
            image_path.write_bytes(rgb_data)
            depth_path.write_bytes(depth_data)
            results.append({"image_path": image_path, "depth_path": depth_path, "frame_key": frame_key,
                            "width": width, "height": height})
    if len(results) != views_per_object:
        raise RuntimeError(f"Extracted {len(results)} synchronized RGB-D views; required {views_per_object}")
    return results



def _video_frame_score(frame: Any, cv2: Any) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    return sharpness * max(0.15, 1.0 - abs(brightness - 125.0) / 180.0)


def extract_video_frames(video_path: Path, output_dir: Path, views_per_object: int) -> list[dict[str, Any]]:
    """Lower-storage fallback: real RGB frames paired with same-scan PLY, without depth."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Video fallback requires opencv-python-headless") from exc
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open Redwood video: {video_path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count < 1:
        capture.release()
        raise RuntimeError(f"Redwood video contains no frames: {video_path}")
    positions = [0.12 + (0.76 * i / max(1, views_per_object - 1)) for i in range(views_per_object)]
    results: list[dict[str, Any]] = []
    try:
        for view_index, fraction in enumerate(positions):
            center = int(round(fraction * (frame_count - 1)))
            radius = max(1, int(frame_count * 0.01))
            candidates = sorted({max(0, min(frame_count - 1, center + offset)) for offset in (-radius, 0, radius)})
            best_frame, best_index, best_score = None, center, float("-inf")
            for frame_index in candidates:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = capture.read()
                if ok and frame is not None:
                    score = _video_frame_score(frame, cv2)
                    if score > best_score:
                        best_frame, best_index, best_score = frame, frame_index, score
            if best_frame is None:
                continue
            image_path = output_dir / f"view_{view_index:02d}.jpg"
            if not cv2.imwrite(str(image_path), best_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                raise IOError(f"Could not write video frame: {image_path}")
            results.append({"image_path": image_path, "depth_path": None, "frame_key": str(best_index),
                            "width": int(best_frame.shape[1]), "height": int(best_frame.shape[0])})
    finally:
        capture.release()
    if len(results) != views_per_object:
        raise RuntimeError(f"Video fallback produced {len(results)} frames, required {views_per_object}")
    return results


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_ground_truth_kind(rows_by_object: dict[str, list[dict[str, str]]]) -> str:
    """Report the actual mixture of RGB-D and RGB-only same-scan pairs."""
    rows = [row for views in rows_by_object.values() for row in views]
    depth_views = sum(bool(str(row.get("depth_path", "")).strip()) for row in rows)
    if rows and depth_views == len(rows):
        return "same_scan_reconstruction_with_registered_rgbd"
    if depth_views:
        return "mixed_same_scan_rgbd_and_rgb_only"
    return "same_scan_reconstruction_rgb_only"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Redwood synchronized RGB-D frames paired with their same-scan reconstructed mesh for held-out evaluation")
    parser.add_argument("--output-root", type=Path, default=Path("data/redwood_real_eval"))
    parser.add_argument("--max-objects", type=int, default=220, help="Aim for 100 validation + 100 untouched test objects")
    parser.add_argument("--min-successful", type=int, default=200, help="Fail if fewer than this many paired objects are obtained")
    parser.add_argument("--views-per-object", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-rgbd-mb", type=float, default=60.0, help="Prefer RGB-D archives below this size; larger archives use the RGB-video fallback")
    parser.add_argument("--max-video-mb", type=float, default=120.0, help="Maximum per-scan MP4 fallback size; 0 disables the per-video limit")
    parser.add_argument("--max-total-gb", type=float, default=18.0, help="Cumulative source download budget; selected frames are stored separately")
    parser.add_argument("--keep-source-archives", action="store_true", help="Keep large downloaded RGB-D ZIP/MP4 source archives after extracting selected frames")
    parser.add_argument("--timeout-retries", type=int, default=3)
    args = parser.parse_args()
    if args.max_objects < 2 or args.min_successful < 2 or args.min_successful > args.max_objects:
        parser.error("Require 2 <= min-successful <= max-objects")
    if args.max_rgbd_mb < 0 or args.max_video_mb < 0 or args.max_total_gb < 0 or args.timeout_retries < 1:
        parser.error("Download limits cannot be negative and retries must be positive")

    output = args.output_root.resolve()
    mesh_dir = output / "mesh"
    rgbd_dir = output / "rgbd_zip"
    video_dir = output / "video"
    frame_root = output / "frames"
    for folder in (mesh_dir, rgbd_dir, video_dir, frame_root):
        folder.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "OMNIMESH dataset-preparation/0.6.2 (research; attribution retained)"})
    print("Fetching official Redwood scan indexes...", flush=True)
    meshes = fetch_json(session, "meshes.json")
    rgbds = fetch_json(session, "rgbds.json")
    categories = fetch_json(session, "categories.json")
    selected = stratified_scan_ids(meshes, rgbds, categories, args.max_objects, args.seed)
    category_by_id = invert_categories(categories)
    if len(selected) < args.min_successful:
        raise RuntimeError(f"Only {len(selected)} mesh/RGB-D IDs are available, below required {args.min_successful}.")
    print(f"Candidate paired scans: {len(selected)}. Redwood has 441 reconstructed mesh IDs; requesting {args.max_objects}.", flush=True)

    manifest_path = output / "real_photo_manifest.csv"
    rows_by_object: dict[str, list[dict[str, str]]] = defaultdict(list)
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                migrated = normalize_existing_manifest_row(row)
                rows_by_object[migrated["object_id"]].append(migrated)
        write_manifest(manifest_path, [row for object_id in sorted(rows_by_object) for row in rows_by_object[object_id]])

    max_total_bytes = int(args.max_total_gb * 1024**3) if args.max_total_gb else 0
    max_rgbd_bytes = int(args.max_rgbd_mb * 1024**2) if args.max_rgbd_mb else 0
    max_video_bytes = int(args.max_video_mb * 1024**2) if args.max_video_mb else 0
    total_downloaded = sum(path.stat().st_size for path in mesh_dir.glob("*.ply") if path.is_file())
    # Account for source archives removed after extraction. If an archive is retained,
    # count its on-disk size only once instead of also counting the manifest byte field.
    for scan_id, cached_rows in rows_by_object.items():
        if not cached_rows:
            continue
        archive_path = rgbd_dir / f"{scan_id}.zip"
        video_cached_path = video_dir / f"{scan_id}.mp4"
        if not archive_path.is_file():
            total_downloaded += int(float(cached_rows[0].get("rgbd_archive_bytes") or 0))
        if not video_cached_path.is_file():
            total_downloaded += int(float(cached_rows[0].get("video_bytes") or 0))
    total_downloaded += sum(path.stat().st_size for path in rgbd_dir.glob("*.zip") if path.is_file())
    total_downloaded += sum(path.stat().st_size for path in video_dir.glob("*.mp4") if path.is_file())
    failures: list[dict[str, str]] = []
    downloaded_this_run = 0

    for scan_id in selected:
        mesh_path = mesh_dir / f"{scan_id}.ply"
        rgbd_archive_path = rgbd_dir / f"{scan_id}.zip"
        video_path = video_dir / f"{scan_id}.mp4"
        existing_rows = rows_by_object.get(scan_id, [])
        if object_is_complete(scan_id, existing_rows, output, mesh_path, rgbd_archive_path, args.views_per_object):
            continue

        newly_downloaded: list[tuple[Path, int]] = []
        source_views: list[dict[str, Any]] | None = None
        depth_available = False
        rgbd_error = ""
        archive_bytes = 0
        archive_hash = ""
        video_bytes = 0
        video_hash = ""
        try:
            if not mesh_path.is_file():
                size = download_file(session, f"{CDN_BASE}/mesh/{scan_id}.ply", mesh_path, retries=args.timeout_retries)
                total_downloaded += size
                downloaded_this_run += size
                newly_downloaded.append((mesh_path, size))
                if max_total_bytes and total_downloaded > max_total_bytes:
                    raise RuntimeError("Total download budget exceeded while fetching mesh")

            # Prefer the original synchronized RGB-D data, but do not let one large
            # ZIP consume the whole pilot budget. Fall back explicitly to the
            # published MP4 only when RGB-D is unavailable/too large.
            rgbd_remaining = max_total_bytes - total_downloaded if max_total_bytes else 0
            rgbd_cap = max_rgbd_bytes
            if max_total_bytes:
                rgbd_cap = min(rgbd_cap, rgbd_remaining) if rgbd_cap else rgbd_remaining
            try:
                if max_total_bytes and rgbd_remaining <= 0 and not rgbd_archive_path.is_file():
                    raise ValueError("No download budget remains for RGB-D archive")
                if not rgbd_archive_path.is_file():
                    size = download_file(session, f"{CDN_BASE}/rgbd/{scan_id}.zip", rgbd_archive_path,
                                         max_bytes=rgbd_cap, retries=args.timeout_retries)
                    total_downloaded += size
                    downloaded_this_run += size
                    newly_downloaded.append((rgbd_archive_path, size))
                    if max_total_bytes and total_downloaded > max_total_bytes:
                        raise ValueError("RGB-D archive would exceed cumulative download budget")
                archive_bytes = rgbd_archive_path.stat().st_size
                archive_hash = sha256_file(rgbd_archive_path)
                source_views = extract_rgbd_views(rgbd_archive_path, frame_root / scan_id, args.views_per_object)
                depth_available = True
            except Exception as exc:
                rgbd_error = f"{type(exc).__name__}: {exc}"
                # Remove only a newly fetched/invalid oversized archive so the MP4
                # fallback can use the remaining budget and the next run can retry.
                for path, size in reversed(newly_downloaded[:]):
                    if path == rgbd_archive_path:
                        path.unlink(missing_ok=True)
                        total_downloaded = max(0, total_downloaded - size)
                        downloaded_this_run = max(0, downloaded_this_run - size)
                        newly_downloaded.remove((path, size))
                if not args.keep_source_archives:
                    rgbd_archive_path.unlink(missing_ok=True)
                import shutil
                shutil.rmtree(frame_root / scan_id, ignore_errors=True)

            if source_views is None:
                video_remaining = max_total_bytes - total_downloaded if max_total_bytes else 0
                video_cap = max_video_bytes
                if max_total_bytes:
                    video_cap = min(video_cap, video_remaining) if video_cap else video_remaining
                if max_total_bytes and video_remaining <= 0 and not video_path.is_file():
                    raise RuntimeError(f"RGB-D unavailable ({rgbd_error}); no budget remains for video fallback")
                if not video_path.is_file():
                    size = download_file(session, f"{CDN_BASE}/video/{scan_id}.mp4", video_path,
                                         max_bytes=video_cap, retries=args.timeout_retries)
                    total_downloaded += size
                    downloaded_this_run += size
                    newly_downloaded.append((video_path, size))
                    if max_total_bytes and total_downloaded > max_total_bytes:
                        raise RuntimeError("Video fallback would exceed cumulative download budget")
                video_bytes = video_path.stat().st_size
                video_hash = sha256_file(video_path)
                source_views = extract_video_frames(video_path, frame_root / scan_id, args.views_per_object)
                depth_available = False

            category = category_by_id.get(scan_id, "uncategorized")
            rows: list[dict[str, str]] = []
            for view in source_views:
                has_depth = bool(view.get("depth_path"))
                row = {
                    "object_id": scan_id,
                    "image_path": str(view["image_path"].relative_to(output)),
                    "depth_path": str(view["depth_path"].relative_to(output)) if has_depth else "",
                    "mesh_path": str(mesh_path.relative_to(output)),
                    "source": "Redwood 3D Scan",
                    "source_url": "https://github.com/isl-org/redwood-3dscan",
                    "source_version": "Redwood 3D Scan release (2016; official archived index)",
                    "license": "PUBLIC-DOMAIN", "author": PAPER_AUTHORS, "attribution": ATTRIBUTION,
                    "image_license": "PUBLIC-DOMAIN", "depth_license": "PUBLIC-DOMAIN" if has_depth else "",
                    "mesh_license": "PUBLIC-DOMAIN", "image_author": PAPER_AUTHORS,
                    "depth_author": PAPER_AUTHORS if has_depth else "", "mesh_author": PAPER_AUTHORS,
                    "image_attribution": ATTRIBUTION, "depth_attribution": ATTRIBUTION if has_depth else "",
                    "mesh_attribution": ATTRIBUTION, "commercial_use_allowed": "true",
                    "photo_rights_confirmed": "true", "depth_rights_confirmed": "true" if has_depth else "false",
                    "mesh_rights_confirmed": "true", "real_photo_confirmed": "true",
                    "azimuth_degrees": "", "elevation_degrees": "", "camera_pose_known": "false",
                    "category": category,
                    "ground_truth_kind": "same_scan_reconstruction_with_registered_rgbd" if has_depth else "same_scan_reconstruction_rgb_only",
                    "frame_key": str(view["frame_key"]), "depth_unit": "millimeter" if has_depth else "",
                    "depth_scale_to_m": str(DEPTH_SCALE_TO_M) if has_depth else "",
                    **({key: str(value) for key, value in REDWOOD_INTRINSICS.items()} if has_depth else {}),
                    "rgbd_archive_path": str(rgbd_archive_path.relative_to(output)) if has_depth and args.keep_source_archives else "",
                    "rgbd_archive_bytes": str(archive_bytes), "rgbd_archive_sha256": archive_hash,
                    "video_path": str(video_path.relative_to(output)) if not has_depth and args.keep_source_archives else "",
                    "video_bytes": str(video_bytes), "video_sha256": video_hash,
                    "depth_available": str(has_depth).lower(), "depth_fallback_reason": "" if has_depth else rgbd_error,
                }
                rows.append(row)

            # Source archives are large. Keep only selected synchronized views by
            # default; hashes/byte counts in the manifest preserve provenance.
            if not args.keep_source_archives:
                rgbd_archive_path.unlink(missing_ok=True)
                video_path.unlink(missing_ok=True)
            rows_by_object[scan_id] = rows
            write_manifest(manifest_path, [row for object_id in sorted(rows_by_object) for row in rows_by_object[object_id]])
            source_label = "RGB-D" if depth_available else "RGB video fallback"
            print(f"Paired scan {scan_id}: {len(source_views)} {source_label} views + PLY ({category})", flush=True)
        except Exception as exc:
            for path, size in reversed(newly_downloaded):
                path.unlink(missing_ok=True)
                total_downloaded = max(0, total_downloaded - size)
                downloaded_this_run = max(0, downloaded_this_run - size)
            import shutil
            shutil.rmtree(frame_root / scan_id, ignore_errors=True)
            failures.append({"scan_id": scan_id, "reason": f"{type(exc).__name__}: {exc}", "rgbd_error": rgbd_error})
            print(f"SKIP {scan_id}: {type(exc).__name__}: {exc}", flush=True)

    successful = sum(
        1 for scan_id, rows in rows_by_object.items()
        if object_is_complete(scan_id, rows, output, mesh_dir / f"{scan_id}.ply", rgbd_dir / f"{scan_id}.zip", args.views_per_object)
    )
    total_rgb_views = sum(len(rows) for rows in rows_by_object.values())
    total_depth_views = sum(bool(row.get("depth_path")) for rows in rows_by_object.values() for row in rows)
    aggregate_kind = aggregate_ground_truth_kind(rows_by_object)

    report = {
        "format": "omnim-redwood-real-eval-download-v2",
        "source": "Redwood 3D Scan", "source_url": "https://github.com/isl-org/redwood-3dscan",
        "license": "Public domain; proper attribution required by dataset documentation",
        "paper_citation": "Choi et al., A Large Dataset of Object Scans, arXiv:1602.02481 (2016)",
        "paired_objects": successful, "rgb_views": total_rgb_views,
        "synchronized_depth_views": total_depth_views,
        "rgb_only_fallback_views": sum(not bool(row.get("depth_path")) for rows in rows_by_object.values() for row in rows),
        "objects_with_registered_depth": sum(1 for rows in rows_by_object.values() if rows and rows[0].get("depth_available") == "true"),
        "objects_using_rgb_fallback": sum(1 for rows in rows_by_object.values() if rows and rows[0].get("depth_available") != "true"),
        "camera_pose_known": False, "intrinsics": REDWOOD_INTRINSICS if total_depth_views else None,
        "depth_unit": "millimeter" if total_depth_views else None,
        "depth_scale_to_m": DEPTH_SCALE_TO_M if total_depth_views else None,
        "ground_truth_kind": aggregate_kind,
        "failures": failures, "cached_and_downloaded_bytes": total_downloaded,
        "downloaded_bytes_this_run": downloaded_this_run, "download_budget_bytes": max_total_bytes,
        "manifest": str(manifest_path),
        "note": "The downloader prefers synchronized RGB JPG + registered uint16 depth PNG from RGB-D ZIPs. If a ZIP is unavailable, exceeds the per-object/cumulative download budget, or has an invalid layout, it explicitly falls back to sampled real MP4 RGB frames paired with the same-scan PLY. RGB-D depth is in millimeters with fx=fy=525 and cx=319.5, cy=239.5 for 640x480. Public index does not provide camera extrinsics; camera_pose_known remains false. RGB-only fallback views have no depth. Source archive hashes and byte counts remain in the manifest; large archives are removed after extraction unless --keep-source-archives is specified.",
    }
    (output / "redwood_download_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if successful < args.min_successful:
        raise SystemExit(f"Only {successful} paired real-photo objects were downloaded; minimum is {args.min_successful}. Check failures and rerun to resume.")


if __name__ == "__main__":
    main()
