from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def run_command(command: list[str], cwd: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        result = process.wait()
    if result != 0:
        raise subprocess.CalledProcessError(result, command)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible dataset-size scaling experiments for one OMNIMESH Core architecture")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--object-counts", type=int, nargs="+", default=[1000, 5000, 20000])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--image-backbone", choices=("native", "dinov2_small_hf", "dinov2_vits14"), default="native")
    parser.add_argument("--acknowledge-dinov2-weight-license-review", action="store_true")
    parser.add_argument("--stage", choices=("geometry_pretrain", "pbr_refine", "teacher_distill", "real_photo_finetune", "mixed"), default="geometry_pretrain")
    parser.add_argument("--output", type=Path, default=Path("reports/scaling_experiment"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nproc-per-node", type=int, default=1, help="Use torchrun with this many local GPU processes")
    args = parser.parse_args()

    data = args.data.resolve()
    train_manifest = data / "train" / "manifest.jsonl"
    val_manifest = data / "validation" / "manifest.jsonl"
    if not train_manifest.is_file() or not val_manifest.is_file():
        raise FileNotFoundError("Expected train/manifest.jsonl and validation/manifest.jsonl")
    if any(n <= 0 for n in args.object_counts) or args.epochs < 1 or args.nproc_per_node < 1:
        parser.error("object-counts, epochs and nproc-per-node must be positive")
    if args.image_backbone == "dinov2_vits14" and not args.acknowledge_dinov2_weight_license_review:
        parser.error("Legacy timm DINOv2 checkpoint needs explicit license review acknowledgement; review the checkpoint and config license metadata. Prefer --image-backbone dinov2_small_hf.")

    root = Path(__file__).resolve().parents[2]
    train_script = root / "training" / "omnim_core" / "train.py"
    evaluate_script = root / "training" / "omnim_core" / "evaluate.py"
    experiment_dir = args.output.resolve()
    experiment_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for count in args.object_counts:
        run_dir = experiment_dir / f"objects_{count:07d}"
        checkpoint = run_dir / "core.pt"
        eval_dir = run_dir / "evaluation"
        print(f"\n=== Scaling run: at most {count:,} training objects ===", flush=True)
        train_args = [
            str(train_script), "--data", str(data),
            "--output", str(checkpoint), "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size), "--workers", str(args.workers),
            "--lr", str(args.lr), "--seed", str(args.seed),
            "--image-backbone", args.image_backbone, "--stage", args.stage,
            "--max-train-objects", str(count),
        ]
        if args.image_backbone == "native":
            train_args.extend(["--no-pretrained-backbone", "--no-freeze-backbone"])
        elif args.acknowledge_dinov2_weight_license_review:
            train_args.append("--acknowledge-dinov2-weight-license-review")
        if args.nproc_per_node > 1:
            train_command = [
                sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                f"--nproc_per_node={args.nproc_per_node}", *train_args,
            ]
        else:
            train_command = [sys.executable, *train_args]
        training_started = time.monotonic()
        run_command(train_command, root, run_dir / "train.log")
        training_seconds = time.monotonic() - training_started
        evaluate_command = [
            sys.executable, str(evaluate_script), "--data", str(data),
            "--checkpoint", str(checkpoint), "--output", str(eval_dir),
        ]
        run_command(evaluate_command, root, run_dir / "evaluate.log")
        summary_path = eval_dir / "evaluation_summary.json"
        if not summary_path.is_file():
            candidates = list(eval_dir.glob("*summary*.json"))
            if not candidates:
                raise FileNotFoundError(f"Evaluation summary is missing in {eval_dir}")
            summary_path = candidates[0]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        checkpoint_meta = __import__("torch").load(checkpoint, map_location="cpu", weights_only=True)
        results.append({
            "train_object_cap": count,
            "actual_training_objects": int(checkpoint_meta.get("training_objects", checkpoint_meta.get("training_samples", 0))),
            "checkpoint": str(checkpoint),
            "evaluation_summary": str(summary_path),
            "metrics_mean": summary.get("metrics_mean", {}),
            "stage": args.stage,
            "nproc_per_node": args.nproc_per_node,
            "training_seconds": round(training_seconds, 3),
        })
        (experiment_dir / "scaling_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = ["train_object_cap", "actual_training_objects", "stage", "nproc_per_node", "training_seconds", "checkpoint", "evaluation_summary", "occupancy_iou", "symmetric_chamfer_world_units", "fscore_1_voxel", "fscore_2_voxel", "fscore_5_voxel"]
    with (experiment_dir / "scaling_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in results:
            metrics = row["metrics_mean"]
            writer.writerow({**{k: row.get(k) for k in fields[:7]}, **{k: metrics.get(k) for k in fields[7:]}})
    print(f"Scaling report: {experiment_dir / 'scaling_results.json'}")


if __name__ == "__main__":
    main()
