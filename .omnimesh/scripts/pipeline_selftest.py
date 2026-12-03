#!/usr/bin/env python3
"""End-to-end smoke test of the data chain on THIS machine (a few minutes at most):

  Forge (procedural objects) -> licence audit -> geometry clean -> Blender photo-style render -> NPZ dataset

Writes a preview sheet to auto_run/selftest/preview.png so you can judge the render quality by eye.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OMNI = ROOT / "training" / "omnim_core"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from omnimesh_tools import find_blender  # noqa: E402

WORK = ROOT / "auto_run" / "selftest"


def step(title: str, command: list) -> None:
    print(f"\n=== {title} ===", flush=True)
    result = subprocess.run([str(c) for c in command], cwd=ROOT, check=False)
    if result.returncode:
        print(f"\nSELFTEST FAILED at: {title}", flush=True)
        raise SystemExit(result.returncode)


def main() -> int:
    blender = find_blender()
    if not blender:
        print("Blender 4.x не найден. Выполни Auto Train.bat (или `omnimesh setup`).")
        return 1
    if WORK.exists():
        shutil.rmtree(WORK)
    assets = WORK / "assets"
    assets.mkdir(parents=True)
    step("1/5 Forge: 12 процедурных объектов", [sys.executable, OMNI / "forge" / "generate.py", "--assets-root", assets, "--count", 12, "--seed", 11, "--resolution", 96])
    step("2/5 Лицензионный аудит", [sys.executable, OMNI / "audit_asset_manifest.py", "--manifest", assets / "manifest.csv", "--assets", assets,
                                    "--output", WORK / "approved.jsonl", "--rejected", WORK / "rejected.csv"])
    step("3/5 Проверка геометрии", [sys.executable, OMNI / "clean_asset_manifest.py", "--manifest", WORK / "approved.jsonl", "--assets", assets,
                                    "--output", WORK / "clean.jsonl", "--report", WORK / "clean_report.json", "--near-duplicate-threshold", "0.005", "--allow-no-materials"])
    step("4/5 Blender: фото-рендер (Cycles)", [blender, "-b", "--python", OMNI / "render_dataset_blender.py", "--", "--manifest", WORK / "clean.jsonl",
                                               "--output", WORK / "render", "--views", 4, "--resolution", 192, "--seed", 5, "--engine", "cycles",
                                               "--cycles-device", "auto", "--cycles-samples", 12, "--style", "photo"])
    step("5/5 Датасет NPZ", [sys.executable, OMNI / "build_npz_dataset.py", "--manifest", WORK / "render" / "rendered_assets.jsonl", "--output", WORK / "dataset",
                             "--resolution", 64, "--train-percent", "70", "--validation-percent", "15", "--seed", 5])
    step("Проверка датасета", [sys.executable, OMNI / "validate_dataset.py", "--data", WORK / "dataset"])

    try:
        from PIL import Image
        rows = [json.loads(x) for x in (WORK / "render" / "rendered_assets.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        tiles = [Image.open(v["image_path"]).convert("RGB") for r in rows[:8] for v in r["views"][:2]]
        if tiles:
            w, h = tiles[0].size
            cols = 4
            sheet = Image.new("RGB", (cols * w, ((len(tiles) + cols - 1) // cols) * h))
            for i, tile in enumerate(tiles):
                sheet.paste(tile, ((i % cols) * w, (i // cols) * h))
            sheet.save(WORK / "preview.png")
            print(f"\nПревью рендеров: {WORK / 'preview.png'}")
    except Exception as exc:  # noqa: BLE001
        print(f"(превью не создано: {exc})")
    print("\nSELFTEST OK: цепочка Forge -> Blender -> датасет работает.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
