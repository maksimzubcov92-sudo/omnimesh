#!/usr/bin/env python3
"""OMNIMESH Forge CLI: generate N licence-free procedural 3D assets into data/user_assets.

    python generate.py --assets-root ../../../data/user_assets --count 300 --seed 7

Every asset gets a manifest row (CC0-1.0, source = local procedural generator), so it flows
through audit_asset_manifest -> clean -> Blender render -> NPZ dataset like any user model.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import random
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge import FORGE_VERSION  # noqa: E402
from forge.glb import write_glb  # noqa: E402
from forge.meshing import extract, mesh_ok, mesh_report  # noqa: E402
from forge.recipes import CATALOG  # noqa: E402
from forge.sdf import Grid, Shape  # noqa: E402

MANIFEST_FIELDS = [
    "asset_id", "asset_path", "source", "source_url", "license", "author", "attribution",
    "commercial_use_allowed", "rights_confirmation", "category", "original_filename",
]
SOURCE = "OMNIMESH Forge procedural generator"
SOURCE_URL = f"local://omnimesh-forge/{FORGE_VERSION}"


def build_one(category: str, recipe: str, seed: int, resolution: int = 112, attempts: int = 4):
    """Return (ForgeMesh, report). Retries with derived seeds until the mesh passes the sanity checks."""
    last = "unknown"
    for attempt in range(attempts):
        rng = random.Random(f"{category}:{recipe}:{seed}:{attempt}")
        shape = Shape(Grid(resolution), rng)
        try:
            CATALOG[category][recipe](shape, rng)
            mesh = extract(shape)
            report = mesh_report(mesh.vertices, mesh.faces)
            ok, why = mesh_ok(report)
            if ok:
                report["attempt"] = attempt
                return mesh, report
            last = why
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
    raise RuntimeError(f"{category}/{recipe} seed={seed}: {last}")


def asset_id(category: str, recipe: str, seed: int) -> str:
    return f"forge-{recipe}-{seed:08x}"


def _worker(job):
    category, recipe, seed, out_dir, resolution = job
    aid = asset_id(category, recipe, seed)
    try:
        mesh, report = build_one(category, recipe, seed, resolution)
        write_glb(Path(out_dir) / f"{aid}.glb", mesh, aid)
        return {"ok": True, "asset_id": aid, "category": category, "recipe": recipe, "seed": seed, "faces": report["faces"]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "asset_id": aid, "category": category, "recipe": recipe, "seed": seed, "error": str(exc),
                "trace": traceback.format_exc(limit=3)}


def plan_jobs(count: int, base_seed: int, categories: list[str], existing: set[str]) -> list[tuple[str, str, int]]:
    """Round-robin over categories, then recipes within each category, so the set stays balanced."""
    pairs = {c: sorted(CATALOG[c]) for c in categories}
    jobs, index, counters = [], 0, {c: 0 for c in categories}
    while len(jobs) < count and index < count * 50:
        category = categories[index % len(categories)]
        recipes = pairs[category]
        recipe = recipes[counters[category] % len(recipes)]
        counters[category] += 1
        seed = (base_seed * 1_000_003 + index * 7919) & 0xFFFFFFFF
        index += 1
        if asset_id(category, recipe, seed) in existing:
            continue
        jobs.append((category, recipe, seed))
    return jobs


def read_existing(manifest: Path) -> set[str]:
    if not manifest.is_file():
        return set()
    with manifest.open("r", encoding="utf-8-sig", newline="") as fh:
        return {row.get("asset_id", "") for row in csv.DictReader(fh)}


def append_rows(manifest: Path, rows: list[dict]) -> None:
    new = not manifest.exists() or manifest.stat().st_size == 0
    with manifest.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def manifest_row(result: dict) -> dict:
    aid = result["asset_id"]
    return {
        "asset_id": aid, "asset_path": f"files/forge/{aid}.glb", "source": SOURCE, "source_url": SOURCE_URL,
        "license": "CC0-1.0", "author": "OMNIMESH Forge", "attribution": "",
        "commercial_use_allowed": "true", "rights_confirmation": "", "category": result["category"],
        "original_filename": f"{aid}.glb",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate licence-free procedural 3D training assets")
    parser.add_argument("--assets-root", type=Path, required=True, help="data/user_assets folder (manifest.csv lives here)")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resolution", type=int, default=112, help="SDF grid size; 96 is faster, 128 is finer")
    parser.add_argument("--categories", nargs="*", default=None, help=f"subset of: {', '.join(CATALOG)}")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if not 1 <= args.count <= 100_000:
        parser.error("--count must be 1..100000")
    if not 64 <= args.resolution <= 192:
        parser.error("--resolution must be 64..192")
    categories = args.categories or list(CATALOG)
    unknown = [c for c in categories if c not in CATALOG]
    if unknown:
        parser.error(f"unknown categories: {unknown}")

    root = args.assets_root.resolve()
    out_dir = root / "files" / "forge"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.csv"
    existing = read_existing(manifest)
    jobs = [(c, r, s, str(out_dir), args.resolution) for c, r, s in plan_jobs(args.count, args.seed, categories, existing)]
    print(f"Forge {FORGE_VERSION}: generating {len(jobs)} assets with {args.workers} worker(s) -> {out_dir}", flush=True)

    started, done, failed, stats = time.time(), 0, [], {}
    if args.workers > 1 and len(jobs) > 1:
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(args.workers)
        iterator = pool.imap_unordered(_worker, jobs, chunksize=1)
    else:
        pool, iterator = None, map(_worker, jobs)
    try:
        batch = []
        for result in iterator:
            if result["ok"]:
                batch.append(manifest_row(result))
                stats[result["category"]] = stats.get(result["category"], 0) + 1
            else:
                failed.append(result)
            done += 1
            if len(batch) >= 25:
                append_rows(manifest, batch)
                batch = []
            if done % 10 == 0 or done == len(jobs):
                print(f"  [{done}/{len(jobs)}] ok={sum(stats.values())} failed={len(failed)} · {time.time() - started:.0f}s", flush=True)
        if batch:
            append_rows(manifest, batch)
    finally:
        if pool:
            pool.close()
            pool.join()

    report = {"forge_version": FORGE_VERSION, "requested": len(jobs), "generated": sum(stats.values()),
              "failed": len(failed), "per_category": stats, "seconds": round(time.time() - started, 1), "failures": failed[:50]}
    (root / "forge_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Forge done: generated={report['generated']} failed={report['failed']} in {report['seconds']}s")
    if not report["generated"]:
        print("Forge produced no assets; see forge_report.json", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
