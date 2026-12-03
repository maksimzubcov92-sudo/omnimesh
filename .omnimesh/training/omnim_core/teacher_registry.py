"""Machine-readable teacher register with a conservative license gate.

Answers one question before any distillation run: *which open models may we
even consider as offline teachers for this build region?*  Stdlib only.

    python teacher_registry.py --region EU
    python teacher_registry.py --region US --ack sf3d spar3d

The result is a gate, not a legal clearance. Every pseudo-label row must still
carry ``teacher_output_permission_confirmed`` (see build_teacher_pseudolabels.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

REGISTRY_PATH = Path(__file__).with_name("teacher_registry.json")
VALID_STATUS = {"eligible_after_audit", "requires_license_ack", "hold_legal_audit", "blocked_region"}
# Regions are normalised so "EU"/"EEA" restrictions also cover EU member states.
_EU_ALIASES = {"EU", "EEA", "DE", "FR", "IT", "ES", "NL", "PL", "SE", "FI", "IE", "PT", "AT", "BE", "CZ", "DK", "GR", "HU", "RO", "BG", "HR", "SK", "SI", "LT", "LV", "EE", "LU", "MT", "CY"}


def load_registry(path: Path = REGISTRY_PATH) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    teachers = data["teachers"]
    seen: set[str] = set()
    for teacher in teachers:
        if teacher["id"] in seen:
            raise ValueError(f"Duplicate teacher id: {teacher['id']}")
        seen.add(teacher["id"])
        if teacher["status"] not in VALID_STATUS:
            raise ValueError(f"{teacher['id']}: invalid status {teacher['status']!r}")
        if teacher["status"] == "blocked_region" and not teacher.get("blocked_regions"):
            raise ValueError(f"{teacher['id']}: blocked_region requires blocked_regions")
    return teachers


def _region_codes(region: str) -> set[str]:
    code = region.strip().upper()
    return {code} | ({"EU", "EEA"} if code in _EU_ALIASES else set())


def classify(teacher: dict, region: str, acknowledged: Iterable[str] = ()) -> tuple[bool, str]:
    """Return (usable_candidate, reason). Unknown/ambiguous states fail closed."""
    if set(teacher.get("blocked_regions", [])) & _region_codes(region):
        return False, f"blocked in region {region.upper()}"
    status = teacher["status"]
    if status == "hold_legal_audit":
        return False, "on hold: legal/dependency audit required"
    if status == "requires_license_ack":
        if teacher["id"] in set(acknowledged):
            return True, "candidate: license reviewed and explicitly acknowledged"
        return False, "needs explicit license acknowledgement (--ack)"
    if status == "blocked_region":
        return False, "blocked by regional license terms"
    return True, "candidate: complete code/weights/dependency audit before use"


def _norm(text: str) -> str:
    return "".join(ch for ch in str(text).lower() if ch.isalnum())


def find_teacher(model: str, teachers: list[dict]) -> dict | None:
    """Exact match (ignoring case/punctuation) on registry id or name; else None."""
    key = _norm(model)
    if not key:
        return None
    for teacher in teachers:
        if key in {_norm(teacher["id"]), _norm(teacher["name"])}:
            return teacher
    return None


def gate_manifest_row(row: dict, region: str, acknowledged: Iterable[str] = (),
                      teachers: list[dict] | None = None) -> tuple[bool, str]:
    """Fail-closed gate for one teacher-prediction row (``teacher_id`` wins over ``teacher_model``)."""
    teachers = load_registry() if teachers is None else teachers
    label = row.get("teacher_id") or row.get("teacher_model") or ""
    teacher = find_teacher(label, teachers)
    if teacher is None:
        return False, f"teacher {str(label)!r} is not in the teacher registry"
    return classify(teacher, region, acknowledged)


def usable_teachers(region: str, acknowledged: Iterable[str] = (), path: Path = REGISTRY_PATH) -> list[dict]:
    ack = list(acknowledged)
    return [t for t in load_registry(path) if classify(t, region, ack)[0]]


def main() -> None:
    parser = argparse.ArgumentParser(description="List offline teacher candidates allowed for a build region")
    parser.add_argument("--region", default="EU")
    parser.add_argument("--ack", nargs="*", default=[], help="Teacher ids whose license you have reviewed")
    args = parser.parse_args()
    teachers = load_registry()
    unknown = set(args.ack) - {t["id"] for t in teachers}
    if unknown:
        parser.error(f"Unknown teacher ids in --ack: {sorted(unknown)}")
    for teacher in teachers:
        ok, reason = classify(teacher, args.region, args.ack)
        print(f"[{'OK ' if ok else 'NO '}] {teacher['id']:<14} {reason}")


if __name__ == "__main__":
    main()
