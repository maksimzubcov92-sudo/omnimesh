from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dataset import CanonicalVoxelDataset


SCRIPT_DIR = Path(__file__).resolve().parent


def run_command(command: list[str], log_path: Path, cwd: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND: " + " ".join(command) + "\n\n")
        log.flush()
        process = subprocess.Popen(
            command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        code = process.wait()
        log.write(f"\nEXIT_CODE={code}\nELAPSED_SECONDS={time.monotonic() - started:.2f}\n")
    if code != 0:
        raise RuntimeError(f"Command failed with exit code {code}. See {log_path}")


def read_metrics(path: Path) -> dict[str, dict[str, float | None]]:
    required = {"object_id", "production_shape_chamfer_world_units", "production_fscore_2_voxel"}
    result: dict[str, dict[str, float | None]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} lacks required paired metric columns: {sorted(missing)}")
        for row in reader:
            object_id = str(row["object_id"]).strip()
            if not object_id or object_id in result:
                raise ValueError(f"{path} contains empty or duplicate object_id {object_id!r}")
            values: dict[str, float | None] = {}
            for key in ("production_shape_chamfer_world_units", "production_fscore_2_voxel"):
                try:
                    value = float(row[key])
                    values[key] = value if np.isfinite(value) else None
                except (TypeError, ValueError):
                    values[key] = None
            result[object_id] = values
    return result


def summarize_loss_trend(history_path: Path, window: int = 3) -> dict[str, Any]:
    """Require a real downward train-loss trend before treating a GPU run as a pilot."""
    with history_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < 4:
        raise RuntimeError(f"Only {len(rows)} epochs in {history_path}; at least 4 are required to assess whether loss falls.")
    train_values: list[float] = []
    validation_values: list[float] = []
    epochs: list[int] = []
    for row in rows:
        try:
            epoch = int(row["epoch"])
            train_loss = float(row["train_loss"])
            val_loss = float(row["validation_loss"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Malformed loss history row in {history_path}: {row}") from exc
        if not np.isfinite(train_loss) or not np.isfinite(val_loss):
            raise RuntimeError(f"Non-finite train/validation loss in {history_path} at epoch {epoch}")
        epochs.append(epoch)
        train_values.append(train_loss)
        validation_values.append(val_loss)
    if epochs != sorted(set(epochs)):
        raise RuntimeError(f"Epoch column in {history_path} must be unique and strictly increasing")
    span = min(max(2, int(window)), len(rows) // 2)
    train_start = float(np.mean(train_values[:span]))
    train_end = float(np.mean(train_values[-span:]))
    val_start = float(np.mean(validation_values[:span]))
    val_end = float(np.mean(validation_values[-span:]))
    train_improvement_pct = 100.0 * (train_start - train_end) / max(abs(train_start), 1e-8)
    val_improvement_pct = 100.0 * (val_start - val_end) / max(abs(val_start), 1e-8)
    report = {
        "history_path": str(history_path.resolve()),
        "epochs_logged": len(rows),
        "comparison_window_epochs": span,
        "train_loss_initial_window_mean": train_start,
        "train_loss_final_window_mean": train_end,
        "train_loss_improvement_percent": train_improvement_pct,
        "train_loss_decreased": bool(train_end < train_start),
        "validation_loss_initial_window_mean": val_start,
        "validation_loss_final_window_mean": val_end,
        "validation_loss_improvement_percent": val_improvement_pct,
        "validation_loss_decreased": bool(val_end < val_start),
    }
    if train_end >= train_start:
        raise RuntimeError(
            f"Training loss did not fall in {history_path}: first-window mean={train_start:.6f}, "
            f"last-window mean={train_end:.6f}. Do not compare/select this encoder as a successful pilot."
        )
    return report


def paired_bootstrap(
    native: dict[str, dict[str, float | None]],
    dino: dict[str, dict[str, float | None]],
    *,
    draws: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    common = sorted(set(native) & set(dino))
    chamfer_pairs = [
        (native[key]["production_shape_chamfer_world_units"], dino[key]["production_shape_chamfer_world_units"])
        for key in common
    ]
    fscore_pairs = [
        (native[key]["production_fscore_2_voxel"], dino[key]["production_fscore_2_voxel"])
        for key in common
    ]
    chamfer_pairs = [(float(a), float(b)) for a, b in chamfer_pairs if a is not None and b is not None]
    fscore_pairs = [(float(a), float(b)) for a, b in fscore_pairs if a is not None and b is not None]
    paired_count = min(len(chamfer_pairs), len(fscore_pairs))
    # Align to the exact same object IDs for both metrics, preserving paired design.
    valid_ids = sorted(
        key for key in common
        if native[key]["production_shape_chamfer_world_units"] is not None
        and dino[key]["production_shape_chamfer_world_units"] is not None
        and native[key]["production_fscore_2_voxel"] is not None
        and dino[key]["production_fscore_2_voxel"] is not None
    )
    paired_count = len(valid_ids)
    if paired_count:
        # Positive differences always favor DINO: native - DINO for Chamfer,
        # DINO - native for F-score.
        chamfer_delta = np.asarray([
            float(native[key]["production_shape_chamfer_world_units"]) - float(dino[key]["production_shape_chamfer_world_units"])
            for key in valid_ids
        ], dtype=np.float64)
        fscore_delta = np.asarray([
            float(dino[key]["production_fscore_2_voxel"]) - float(native[key]["production_fscore_2_voxel"])
            for key in valid_ids
        ], dtype=np.float64)
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, paired_count, size=(draws, paired_count))
        chamfer_boot = chamfer_delta[indices].mean(axis=1)
        fscore_boot = fscore_delta[indices].mean(axis=1)
        result = {
            "paired_objects": paired_count,
            "chamfer_delta_native_minus_dino_mean": float(chamfer_delta.mean()),
            "chamfer_delta_95_ci": [float(v) for v in np.quantile(chamfer_boot, [0.025, 0.975])],
            "fscore_delta_dino_minus_native_mean": float(fscore_delta.mean()),
            "fscore_delta_95_ci": [float(v) for v in np.quantile(fscore_boot, [0.025, 0.975])],
            "bootstrap_draws": draws,
            "bootstrap_seed": seed,
        }
        ch_ci = result["chamfer_delta_95_ci"]
        fs_ci = result["fscore_delta_95_ci"]
        if paired_count >= 30 and ch_ci[0] > 0 and fs_ci[0] > 0:
            recommendation = "dinov2_small_hf"
        elif paired_count >= 30 and ch_ci[1] < 0 and fs_ci[1] < 0:
            recommendation = "native"
        else:
            recommendation = "inconclusive"
    else:
        result = {"paired_objects": 0, "chamfer_delta_native_minus_dino_mean": None,
                  "chamfer_delta_95_ci": None, "fscore_delta_dino_minus_native_mean": None,
                  "fscore_delta_95_ci": None, "bootstrap_draws": draws, "bootstrap_seed": seed}
        recommendation = "inconclusive"
    result["recommendation"] = recommendation
    result["interpretation"] = (
        "DINO is recommended only if it improves both aligned shape Chamfer and F-score with paired 95% bootstrap intervals above zero and at least 30 paired objects. "
        "Otherwise retain native or treat the result as inconclusive. This validation comparison does not authorize production release; evaluate the untouched test split once afterward."
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired native-vs-DINOv2 real-photo encoder ablation for one OMNIMESH Core")
    parser.add_argument("--training-data", type=Path, required=True, help="Synthetic/3D-ground-truth dataset root with train/ and validation/")
    parser.add_argument("--real-eval-data", type=Path, required=True, help="Prepared real-photo benchmark root with validation/ and untouched test/")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/encoder_ablation"))
    parser.add_argument("--duration-minutes-per-backbone", type=float, default=90.0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--max-train-objects", type=int, default=2000)
    parser.add_argument("--max-validation-objects", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resolution", type=int, choices=(64, 128), default=64)
    parser.add_argument("--require-cuda", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    args = parser.parse_args()

    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("The controlled pilot requires one CUDA GPU. Enable GPU in Colab or use a CUDA machine.")
    if args.duration_minutes_per_backbone <= 0 or args.epochs < 1 or args.max_train_objects < 1 or args.max_validation_objects < 1:
        parser.error("Duration, epochs and object caps must be positive")
    if not (args.training_data / "train" / "manifest.jsonl").is_file():
        raise FileNotFoundError("training-data/train/manifest.jsonl is required")
    if not (args.training_data / "validation" / "manifest.jsonl").is_file():
        raise FileNotFoundError("training-data/validation/manifest.jsonl is required")
    if not (args.real_eval_data / "validation" / "manifest.jsonl").is_file() or not (args.real_eval_data / "test" / "manifest.jsonl").is_file():
        raise FileNotFoundError("real-eval-data must contain validation/ and untouched test/ manifests")

    train_dataset = CanonicalVoxelDataset(args.training_data / "train", augment=False, max_views=4)
    real_validation = CanonicalVoxelDataset(args.real_eval_data / "validation", augment=False, max_views=4)
    real_test = CanonicalVoxelDataset(args.real_eval_data / "test", augment=False, max_views=4)
    if train_dataset.resolution != args.resolution:
        raise ValueError(f"Requested pilot resolution {args.resolution}, but training data is {train_dataset.resolution}^3")
    if len(real_validation) < 100 or len(real_test) < 100:
        raise ValueError(
            f"Encoder ablation requires at least 100 real-photo objects in validation and 100 untouched test; "
            f"got validation={len(real_validation)}, test={len(real_test)}. Do not lower this for model selection."
        )

    def object_ids(dataset_root: Path, splits: tuple[str, ...]) -> set[str]:
        ids: set[str] = set()
        for split in splits:
            manifest = dataset_root / split / "manifest.jsonl"
            if manifest.exists():
                for line in manifest.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        ids.add(str(json.loads(line).get("object_id", "")))
        return ids

    train_ids = object_ids(args.training_data, ("train", "validation", "test"))
    real_ids = object_ids(args.real_eval_data, ("validation", "test"))
    overlap = train_ids & real_ids
    if overlap:
        raise ValueError(f"Leakage: {len(overlap)} real evaluation objects also appear in training data; examples={sorted(overlap)[:10]}")
    validation_ids = object_ids(args.real_eval_data, ("validation",))
    test_ids = object_ids(args.real_eval_data, ("test",))
    if validation_ids & test_ids:
        raise ValueError("Real-photo validation and untouched test splits overlap by object_id")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Pilot device: {device}; {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Download and forward-check the exact pinned DINOv2 snapshot before any training.
    preflight_path = args.output_dir / "dinov2_preflight.json"
    preflight_command = [sys.executable, str(SCRIPT_DIR / "preflight_dinov2.py"),
                         "--device", "cuda" if device.type == "cuda" else "cpu",
                         "--output", str(preflight_path)]
    if device.type == "cpu":
        preflight_command.append("--allow-cpu")
    run_command(preflight_command, args.output_dir / "dinov2_preflight.log", SCRIPT_DIR.parent.parent.parent)

    outputs: dict[str, Path] = {}
    loss_trends: dict[str, dict[str, Any]] = {}
    backbones = ("native", "dinov2_small_hf")
    for backbone in backbones:
        run_dir = args.output_dir / backbone
        run_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = run_dir / "core.pt"
        command = [
            sys.executable, str(SCRIPT_DIR / "train.py"),
            "--data", str(args.training_data.resolve()),
            "--output", str(checkpoint_path.resolve()),
            "--stage", "geometry_pretrain",
            "--image-backbone", backbone,
            "--epochs", str(args.epochs),
            "--max-duration-minutes", str(args.duration_minutes_per_backbone),
            "--max-train-objects", str(args.max_train_objects),
            "--max-validation-objects", str(args.max_validation_objects),
            "--batch-size", str(args.batch_size),
            "--workers", str(args.workers),
            "--seed", str(args.seed),
            "--amp", "auto",
            "--freeze-backbone",
        ]
        if args.resolution == 64:
            pass
        run_command(command, run_dir / "train.log", SCRIPT_DIR.parent.parent.parent)
        if not checkpoint_path.is_file():
            raise RuntimeError(f"Training did not produce checkpoint for {backbone}: {checkpoint_path}")
        history_path = checkpoint_path.with_suffix(".history.csv")
        loss_trends[backbone] = summarize_loss_trend(history_path)
        outputs[backbone] = checkpoint_path

        evaluation_dir = run_dir / "real_photo_validation"
        eval_command = [
            sys.executable, str(SCRIPT_DIR / "evaluate.py"),
            "--data", str(args.real_eval_data.resolve()),
            "--split", "validation",
            "--checkpoint", str(checkpoint_path.resolve()),
            "--output", str(evaluation_dir.resolve()),
            "--require-domain", "real_photo",
            "--max-views", "4",
            "--workers", "2",
        ]
        run_command(eval_command, run_dir / "evaluate.log", SCRIPT_DIR.parent.parent.parent)

    native_metrics = read_metrics(args.output_dir / "native" / "real_photo_validation" / "per_sample_metrics.csv")
    dino_metrics = read_metrics(args.output_dir / "dinov2_small_hf" / "real_photo_validation" / "per_sample_metrics.csv")
    comparison = paired_bootstrap(native_metrics, dino_metrics, draws=args.bootstrap_draws, seed=args.seed)
    comparison.update({
        "format": "omnim-encoder-ablation-v1",
        "training_data": str(args.training_data.resolve()),
        "real_eval_data": str(args.real_eval_data.resolve()),
        "validation_only": True,
        "native_checkpoint": str(outputs["native"].resolve()),
        "dinov2_checkpoint": str(outputs["dinov2_small_hf"].resolve()),
        "duration_minutes_per_backbone": args.duration_minutes_per_backbone,
        "pilot_resolution": args.resolution,
        "training_dataset_objects_available": len(train_dataset),
        "real_photo_validation_objects": len(real_validation),
        "real_photo_untouched_test_objects": len(real_test),
        "max_train_objects": args.max_train_objects,
        "max_validation_objects": args.max_validation_objects,
        "seed": args.seed,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "loss_trends": loss_trends,
        "loss_gate": "passed: train loss decreased for both backbones; validation trend is reported separately and may indicate overfitting",
    })
    output_json = args.output_dir / "encoder_ablation.json"
    output_json.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    # Matched per-object report for plotting/debugging.
    common = sorted(set(native_metrics) & set(dino_metrics))
    with (args.output_dir / "encoder_ablation_per_object.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "object_id", "native_chamfer", "dino_chamfer", "native_fscore_2", "dino_fscore_2",
        ])
        writer.writeheader()
        for object_id in common:
            writer.writerow({
                "object_id": object_id,
                "native_chamfer": native_metrics[object_id]["production_shape_chamfer_world_units"],
                "dino_chamfer": dino_metrics[object_id]["production_shape_chamfer_world_units"],
                "native_fscore_2": native_metrics[object_id]["production_fscore_2_voxel"],
                "dino_fscore_2": dino_metrics[object_id]["production_fscore_2_voxel"],
            })

    print(json.dumps(comparison, ensure_ascii=False, indent=2))
    candidate_backbone = comparison["recommendation"] if comparison["recommendation"] in outputs else "native"
    candidate_path = args.output_dir / "selected_candidate.pt"
    candidate_path.write_bytes(outputs[candidate_backbone].read_bytes())
    comparison["candidate_checkpoint"] = str(candidate_path.resolve())
    comparison["candidate_backbone"] = candidate_backbone
    comparison["candidate_is_final"] = False
    comparison["note_candidate"] = "A validation-only candidate copy for the one-time untouched test. It is not production approved. If the ablation is inconclusive, native remains the default."
    output_json.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    if comparison["recommendation"] == "inconclusive":
        print("Encoder choice is inconclusive; native is retained as the default candidate. Do not select DINO based on expectation alone.")
    else:
        print(f"Validation recommendation: {comparison['recommendation']}. Run evaluate.py --split test exactly once on selected_candidate.pt after freezing the choice.")


if __name__ == "__main__":
    main()
