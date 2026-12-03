from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ALLOWED = {"native", "dinov2_small_hf"}


def choose_from_ablation(report: dict[str, Any]) -> str:
    if report.get("format") != "omnim-encoder-ablation-v1" or report.get("validation_only") is not True:
        raise ValueError("Expected a validation-only omnim-encoder-ablation-v1 report")
    recommendation = str(report.get("recommendation", "inconclusive"))
    paired = int(report.get("paired_objects", 0))
    if recommendation not in ALLOWED or paired < 30:
        raise ValueError("A statistically supported encoder recommendation with at least 30 paired validation objects is required")
    chamfer_ci = report.get("chamfer_delta_95_ci")
    fscore_ci = report.get("fscore_delta_95_ci")
    if not (isinstance(chamfer_ci, list) and len(chamfer_ci) == 2 and isinstance(fscore_ci, list) and len(fscore_ci) == 2):
        raise ValueError("Ablation is missing paired 95% confidence intervals")
    try:
        chamfer_low, chamfer_high = map(float, chamfer_ci)
        fscore_low, fscore_high = map(float, fscore_ci)
    except (TypeError, ValueError) as exc:
        raise ValueError("Ablation confidence intervals are not numeric") from exc
    if recommendation == "dinov2_small_hf" and not (chamfer_low > 0 and fscore_low > 0):
        raise ValueError("DINO recommendation does not have positive 95% CIs for both production metrics")
    if recommendation == "native" and not (chamfer_high < 0 and fscore_high < 0):
        raise ValueError("Native recommendation does not have negative 95% CIs for both DINO-oriented deltas")
    return recommendation


def apply_encoder_default(report_path: Path, default_path: Path) -> dict[str, Any]:
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    selected = choose_from_ablation(report)
    payload = {
        "format": "omnim-encoder-default-v1",
        "default_backbone": selected,
        "selection_status": "selected_on_real_photo_validation",
        "source_ablation_report": str(report_path.resolve()),
        "source_ablation_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "paired_validation_objects": int(report["paired_objects"]),
        "chamfer_delta_native_minus_dino_mean": report.get("chamfer_delta_native_minus_dino_mean"),
        "chamfer_delta_95_ci": report.get("chamfer_delta_95_ci"),
        "fscore_delta_dino_minus_native_mean": report.get("fscore_delta_dino_minus_native_mean"),
        "fscore_delta_95_ci": report.get("fscore_delta_95_ci"),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Encoder selection uses the real-photo validation split only. The untouched test split must still be evaluated once after selection; this does not approve production release.",
    }
    default_path.parent.mkdir(parents=True, exist_ok=True)
    default_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Set the training default from a statistically supported real-photo validation ablation")
    parser.add_argument("--ablation", type=Path, required=True)
    parser.add_argument("--default-file", type=Path, default=Path(__file__).with_name("encoder_defaults.json"))
    parser.add_argument("--apply", action="store_true", help="Write the selected backbone to encoder_defaults.json")
    args = parser.parse_args()
    report = json.loads(args.ablation.read_text(encoding="utf-8"))
    selected = choose_from_ablation(report)
    if not args.apply:
        print(json.dumps({"recommended_backbone": selected, "applied": False}, ensure_ascii=False, indent=2))
        return
    result = apply_encoder_default(args.ablation, args.default_file)
    print(json.dumps({**result, "applied": True}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
