"""Find visual near-duplicate candidates in rendered object views using DINOv2.

This produces a review list; it never silently deletes visually similar but distinct assets.
Optional decisions CSV columns: object_id,action where action is keep/remove.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

DINOV2_MODEL_ID = "facebook/dinov2-small"
DINOV2_MODEL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


def load_object_records(manifest: Path) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    grouped: dict[str, list[str]] = defaultdict(list)
    objects: dict[str, dict[str, Any]] = {}
    for row in rows:
        object_id = str(row["asset_id"])
        objects.setdefault(object_id, row)
        for view in row.get("views", []):
            path = Path(view["image_path"]).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            grouped[object_id].append(str(path))
    ids = sorted(objects)
    if not ids:
        raise ValueError("Rendered manifest has no objects")
    return [objects[k] for k in ids], grouped


def image_tensor(path: str) -> torch.Tensor:
    with Image.open(path) as source:
        image = source.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (tensor - mean) / std


def extract_dino_embedding(features: Any, expected_batch: int) -> torch.Tensor:
    """Normalize Hugging Face DINOv2 output to one [B,C] CLS embedding tensor."""
    if not isinstance(features, (dict, torch.Tensor)) and hasattr(features, "last_hidden_state"):
        features = features.last_hidden_state
    if isinstance(features, dict):
        # Prefer the trained CLS representation. Patch tokens are a safe fallback
        # only when the model wrapper does not expose a CLS token.
        selected = features.get("x_norm_clstoken")
        if selected is None:
            selected = features.get("x_norm")
        if selected is None:
            selected = features.get("x")
        if selected is None:
            selected = features.get("last_hidden_state")
        if selected is None:
            selected = features.get("x_norm_patchtokens")
            if selected is None:
                raise RuntimeError(f"DINOv2 returned no recognized feature tensor; keys={sorted(features)}")
            if selected.ndim == 3:
                selected = selected.mean(dim=1)
        features = selected
    if not torch.is_tensor(features):
        raise RuntimeError(f"DINOv2 feature output is not a tensor: {type(features).__name__}")
    if features.ndim == 3:
        # Generic ViT output [B, CLS+patches, C] uses CLS. If the sequence has
        # only patch tokens, mean-pool them rather than taking an arbitrary patch.
        features = features[:, 0] if features.shape[1] > 1 else features.mean(dim=1)
    if features.ndim != 2 or features.shape[0] != expected_batch:
        raise RuntimeError(f"Expected DINOv2 embeddings [B,C] with B={expected_batch}, got {tuple(features.shape)}")
    return torch.nn.functional.normalize(features.float(), dim=-1)


def embed_objects(
    records: list[dict[str, Any]],
    grouped: dict[str, list[str]],
    batch_size: int,
    max_views: int,
) -> np.ndarray:
    """Stream images through DINOv2; RAM usage is bounded by batch_size.

    Previous code accumulated every resized image tensor before inference. At
    100k objects x 4 views, float32 image tensors alone could exceed 240 GB.
    Only the final compact per-object embedding matrix is retained now.
    """
    if batch_size < 1 or max_views < 1:
        raise ValueError("batch_size and max_views must be positive")
    try:
        from transformers import Dinov2Model
    except ImportError as exc:
        raise SystemExit("DINOv2 visual duplicate review requires transformers. Install training/requirements-research.txt") from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Dinov2Model.from_pretrained(
        DINOV2_MODEL_ID, revision=DINOV2_MODEL_REVISION, use_safetensors=True
    ).to(device).eval()

    ids = [str(row["asset_id"]) for row in records]
    pending_images: list[torch.Tensor] = []
    pending_object_indices: list[int] = []
    feature_sums: np.ndarray | None = None
    view_counts = np.zeros(len(ids), dtype=np.int32)

    def flush_batch() -> None:
        nonlocal feature_sums
        if not pending_images:
            return
        batch = torch.stack(pending_images, dim=0).to(device, non_blocking=(device == "cuda"))
        with torch.inference_mode():
            raw_features = model(pixel_values=batch)
            embeddings = extract_dino_embedding(raw_features, len(pending_images)).cpu().numpy()
        if feature_sums is None:
            feature_sums = np.zeros((len(ids), embeddings.shape[1]), dtype=np.float32)
        elif feature_sums.shape[1] != embeddings.shape[1]:
            raise RuntimeError("DINOv2 embedding width changed between batches")
        object_indices = np.asarray(pending_object_indices, dtype=np.int64)
        np.add.at(feature_sums, object_indices, embeddings)
        np.add.at(view_counts, object_indices, 1)
        pending_images.clear()
        pending_object_indices.clear()

    for object_index, object_id in enumerate(ids):
        paths = grouped.get(object_id, [])[:max_views]
        if not paths:
            raise ValueError(f"Object {object_id} has no rendered views")
        for path in paths:
            pending_images.append(image_tensor(path))
            pending_object_indices.append(object_index)
            if len(pending_images) >= batch_size:
                flush_batch()
    flush_batch()

    if feature_sums is None or np.any(view_counts == 0):
        missing = [ids[index] for index, count in enumerate(view_counts) if count == 0][:10]
        raise RuntimeError(f"No DINOv2 embeddings produced for objects: {missing}")
    averaged = feature_sums / view_counts[:, None].astype(np.float32)
    norms = np.linalg.norm(averaged, axis=1, keepdims=True)
    averaged = averaged / np.maximum(norms, 1e-12)
    return np.asarray(averaged, dtype=np.float32)


def find_candidates(features: np.ndarray, ids: list[str], threshold: float, neighbors: int) -> list[dict[str, Any]]:
    count = len(ids)
    if count < 2:
        return []
    try:
        import faiss
        index = faiss.IndexHNSWFlat(features.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 80
        index.hnsw.efSearch = max(64, neighbors * 4)
        index.add(features)
        scores, indices = index.search(features, min(neighbors + 1, count))
    except ImportError:
        if count > 10000:
            raise SystemExit("For >10k assets install faiss-cpu (pip install faiss-cpu); exact cosine search is intentionally capped.")
        # Chunked exact search keeps memory bounded for small pilot datasets.
        scores = np.empty((count, min(neighbors + 1, count)), dtype=np.float32)
        indices = np.empty((count, min(neighbors + 1, count)), dtype=np.int64)
        block = 128
        for start in range(0, count, block):
            similarities = features[start:start + block] @ features.T
            top = np.argpartition(-similarities, kth=min(neighbors, count - 1), axis=1)[:, :min(neighbors + 1, count)]
            row_idx = np.arange(start, min(start + block, count))
            for local, global_index in enumerate(row_idx):
                order = top[local][np.argsort(-similarities[local, top[local]])]
                indices[global_index, :len(order)] = order
                scores[global_index, :len(order)] = similarities[local, order]
    pairs: dict[tuple[int, int], float] = {}
    for i in range(count):
        for score, j in zip(scores[i], indices[i]):
            j = int(j)
            value = float(score)
            if j == i or j < 0 or value < threshold:
                continue
            pair = (min(i, j), max(i, j))
            pairs[pair] = max(pairs.get(pair, -1.0), value)
    return [
        {"object_id_a": ids[i], "object_id_b": ids[j], "dino_cosine_similarity": round(value, 6), "review": "possible visual near-duplicate; verify geometry before removing"}
        for (i, j), value in sorted(pairs.items(), key=lambda item: -item[1])
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="DINOv2 visual near-duplicate review for rendered assets")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path, default=Path("reports/visual_duplicate_candidates.csv"))
    parser.add_argument("--decisions", type=Path, default=None, help="Optional reviewed CSV: object_id,action=keep/remove")
    parser.add_argument("--threshold", type=float, default=0.995)
    parser.add_argument("--neighbors", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-views", type=int, default=4)
    args = parser.parse_args()
    if not -1.0 <= args.threshold <= 1.0 or args.neighbors < 1 or args.batch_size < 1 or args.max_views < 1:
        parser.error("threshold must be [-1,1], neighbors/batch-size/max-views must be positive")
    records, grouped = load_object_records(args.manifest.resolve())
    ids = [str(row["asset_id"]) for row in records]
    features = embed_objects(records, grouped, args.batch_size, args.max_views)
    candidates = find_candidates(features, ids, args.threshold, args.neighbors)
    args.candidate_report.parent.mkdir(parents=True, exist_ok=True)
    with args.candidate_report.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["object_id_a", "object_id_b", "dino_cosine_similarity", "review"])
        writer.writeheader(); writer.writerows(candidates)

    remove_ids: set[str] = set()
    if args.decisions:
        with args.decisions.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"object_id", "action"}
            if required - set(reader.fieldnames or []):
                raise ValueError("Decisions CSV must contain object_id,action")
            for row in reader:
                action = row["action"].strip().lower()
                if action not in {"keep", "remove"}:
                    raise ValueError("Decision action must be keep or remove")
                if action == "remove":
                    remove_ids.add(row["object_id"].strip())
    output_rows = [row for row in records if str(row["asset_id"]) not in remove_ids]
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output_rows), encoding="utf-8")
    print(json.dumps({
        "objects_before": len(records), "objects_after": len(output_rows),
        "visual_duplicate_candidate_pairs": len(candidates), "manually_removed": len(remove_ids),
        "candidate_report": str(args.candidate_report.resolve()),
        "output_manifest": str(args.output_manifest.resolve()),
        "backbone": DINOV2_MODEL_ID,
        "backbone_revision": DINOV2_MODEL_REVISION,
        "license": "Apache-2.0 (per pinned upstream model card and DINOv2 repository; recheck current terms before redistribution)",
        "warning": "DINO visual similarity is a review signal only; it is not proof of duplicate geometry. No objects are removed unless decisions CSV explicitly says remove.",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
