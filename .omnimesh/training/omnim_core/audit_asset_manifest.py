from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

ALLOWED_LICENSES = {
    "CC0 1.0": "CC0-1.0",
    "CC0-1.0": "CC0-1.0",
    "CC-BY 4.0": "CC-BY-4.0",
    "CC-BY-4.0": "CC-BY-4.0",
    "CC BY 4.0": "CC-BY-4.0",
    "CC BY 4.0 International": "CC-BY-4.0",
}
REQUIRED_COLUMNS = {
    "asset_id", "asset_path", "source", "source_url", "license", "author", "attribution",
    "commercial_use_allowed",
}


def truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y", "да"}


def safe_asset_id(value: str) -> str:
    value = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}", value):
        raise ValueError("asset_id may contain only letters, digits, dot, underscore and hyphen")
    return value


def audit_manifest(csv_path: Path, assets_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    approved: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    seen: set[str] = set()
    assets_root = assets_root.resolve()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Manifest is missing required columns: {', '.join(sorted(missing))}")

        for line_number, row in enumerate(reader, start=2):
            asset_id = (row.get("asset_id") or "").strip() or f"row-{line_number}"
            try:
                asset_id = safe_asset_id(asset_id)
                if asset_id in seen:
                    raise ValueError("duplicate asset_id")
                seen.add(asset_id)

                relative_path = Path((row.get("asset_path") or "").strip())
                if not str(relative_path):
                    raise ValueError("asset_path is empty")
                candidate = (assets_root / relative_path).resolve()
                if assets_root not in candidate.parents and candidate != assets_root:
                    raise ValueError("asset_path escapes the assets folder")
                if not candidate.is_file():
                    raise ValueError(f"asset file not found: {relative_path}")
                if candidate.suffix.lower() not in {".glb", ".gltf", ".fbx", ".obj", ".stl", ".ply"}:
                    raise ValueError("supported formats: GLB, GLTF, FBX, OBJ, STL, PLY")

                raw_license = (row.get("license") or "").strip()
                normalized_license = ALLOWED_LICENSES.get(raw_license)
                ownership_confirmed = truthy(row.get("rights_confirmation") or "")
                if raw_license.upper() in {"USER-OWNED", "OWNED"}:
                    if not ownership_confirmed:
                        raise ValueError("USER-OWNED requires explicit rights_confirmation=true")
                    normalized_license = "USER-OWNED"
                if not normalized_license:
                    raise ValueError(
                        f"license '{raw_license or 'missing'}' is not accepted; "
                        "use CC0-1.0, CC-BY-4.0, or USER-OWNED with explicit rights confirmation"
                    )
                if not truthy(row.get("commercial_use_allowed") or ""):
                    raise ValueError("commercial_use_allowed must be true for this training manifest")

                source_url = (row.get("source_url") or "").strip()
                source = (row.get("source") or "").strip()
                author = (row.get("author") or "").strip()
                attribution = (row.get("attribution") or "").strip()
                if normalized_license == "USER-OWNED":
                    source = source or "User-owned upload"
                    source_url = source_url or "local://user-owned-upload"
                    author = author or "User attestation"
                    attribution = attribution or "Uploader confirms ownership or commercial training rights."
                elif not source or not source_url:
                    raise ValueError("source and source_url are required for provenance")
                if normalized_license == "CC-BY-4.0" and (not author or not attribution):
                    raise ValueError("CC-BY-4.0 requires author and attribution text")
                label_kind = (row.get("label_kind") or "ground_truth").strip()
                if label_kind not in {"ground_truth", "teacher_pseudo"}:
                    raise ValueError("label_kind must be ground_truth or teacher_pseudo")
                teacher_fields = {
                    "teacher_model": (row.get("teacher_model") or "").strip(),
                    "teacher_version": (row.get("teacher_version") or "").strip(),
                    "teacher_code_license": (row.get("teacher_code_license") or "").strip(),
                    "teacher_weights_license": (row.get("teacher_weights_license") or "").strip(),
                }
                if label_kind == "teacher_pseudo":
                    if not all(teacher_fields.values()):
                        raise ValueError("teacher_pseudo requires teacher_model, version, code license and weights license")
                    if not truthy(row.get("teacher_output_permission_confirmed") or ""):
                        raise ValueError("teacher_pseudo requires teacher_output_permission_confirmed=true after manual license review")
                sample_weight = float(row.get("sample_weight") or 1.0)
                confidence_values = [
                    float(row.get("confidence_occupancy") or 1.0),
                    float(row.get("confidence_materials") or 1.0),
                    float(row.get("confidence_normals") or 1.0),
                ]
                if not 0.0 < sample_weight <= 1.0:
                    raise ValueError("sample_weight must be in the range (0, 1]")
                if any(not 0.0 <= value <= 1.0 for value in confidence_values):
                    raise ValueError("confidence values must be in the range [0, 1]")

                approved.append({
                    "asset_id": asset_id,
                    "asset_path": str(candidate),
                    "source": source,
                    "source_url": source_url,
                    "license": normalized_license,
                    "author": author,
                    "attribution": attribution,
                    "category": (row.get("category") or "uncategorized").strip().lower() or "uncategorized",
                    "source_version": (row.get("source_version") or "").strip(),
                    "license_url": (row.get("license_url") or "").strip(),
                    "object_page_url": (row.get("object_page_url") or source_url).strip(),
                    "commercial_use_allowed": True,
                    "rights_confirmation": ownership_confirmed,
                    "label_kind": label_kind,
                    "sample_weight": sample_weight,
                    **teacher_fields,
                    "confidence_occupancy": confidence_values[0],
                    "confidence_materials": confidence_values[1],
                    "confidence_normals": confidence_values[2],
                    "confidence_npz": (row.get("confidence_npz") or "").strip() or None,
                })
            except Exception as exc:
                rejected.append({"line": str(line_number), "asset_id": asset_id, "reason": str(exc)})

    return approved, rejected


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit per-asset provenance and licenses before rendering training data")
    parser.add_argument("--manifest", type=Path, required=True, help="CSV source manifest")
    parser.add_argument("--assets", type=Path, required=True, help="Root folder containing source assets")
    parser.add_argument("--output", type=Path, default=Path("data/approved_assets.jsonl"))
    parser.add_argument("--rejected", type=Path, default=Path("data/rejected_assets.csv"))
    args = parser.parse_args()

    approved, rejected = audit_manifest(args.manifest, args.assets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for item in approved:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    args.rejected.parent.mkdir(parents=True, exist_ok=True)
    with args.rejected.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["line", "asset_id", "reason"])
        writer.writeheader()
        writer.writerows(rejected)

    print(f"Approved: {len(approved)} | Rejected: {len(rejected)}")
    print(f"Approved manifest: {args.output}")
    print(f"Rejection report: {args.rejected}")
    if not approved:
        raise SystemExit("No assets passed the license/provenance audit.")


if __name__ == "__main__":
    main()
