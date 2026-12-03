from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional CLIP embedding similarity between reference photographs and renders of the generated 3D meshes")
    parser.add_argument("--pairs", type=Path, required=True, help="CSV produced by render_eval_meshes_blender.py")
    parser.add_argument("--output", type=Path, default=Path("reports/clip_similarity.json"))
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="laion2b_s34b_b79k")
    args = parser.parse_args()
    try:
        import open_clip
    except ImportError as exc:
        raise SystemExit("Optional metric dependency missing. Install: pip install open_clip_torch") from exc

    with args.pairs.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("CLIP pair manifest is empty")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained, device=device)
    model.eval()
    results = []
    with torch.inference_mode():
        for row in rows:
            reference = Path(row["reference_image"])
            rendered = Path(row["rendered_image"])
            if not reference.is_file() or not rendered.is_file():
                raise FileNotFoundError(f"Missing image pair for object {row['object_id']}")
            images = []
            for path in (reference, rendered):
                with Image.open(path) as image:
                    images.append(preprocess(image.convert("RGB")))
            batch = torch.stack(images).to(device)
            features = model.encode_image(batch).float()
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            similarity = float((features[0] * features[1]).sum().cpu())
            results.append({"object_id": row["object_id"], "clip_cosine_similarity": similarity})

    values = np.asarray([row["clip_cosine_similarity"] for row in results], dtype=np.float64)
    report = {
        "metric": "CLIP image embedding cosine similarity",
        "model": args.model,
        "pretrained_weights": args.pretrained,
        "pairs": len(results),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "per_object": results,
        "limitations": "Supplementary appearance metric only. Similarity is sensitive to camera pose, lighting, background and CLIP's learned semantics; it is not a geometry metric and must not replace Chamfer, IoU or blind human review. Verify both code and selected pretrained-weight terms before commercial distribution.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_object"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
