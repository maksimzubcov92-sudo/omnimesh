from __future__ import annotations

import json
from pathlib import Path

import trimesh

from clean_asset_manifest import clean_manifest


def test_low_poly_closed_meshes_are_accepted_and_split_as_distinct_assets(tmp_path: Path):
    assets = tmp_path / "user_assets"
    assets.mkdir()
    shapes = [
        ("box", trimesh.creation.box(extents=(1.0, 1.0, 1.0))),
        ("sphere", trimesh.creation.icosphere(subdivisions=2, radius=0.7)),
        ("cylinder", trimesh.creation.cylinder(radius=0.5, height=1.8, sections=24)),
    ]
    records = []
    for name, mesh in shapes:
        path = assets / f"{name}.glb"
        mesh.export(path)
        records.append({"asset_id": name, "asset_path": str(path.resolve()), "category": "object"})
    source = tmp_path / "approved.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    report = clean_manifest(source, assets, tmp_path / "clean.jsonl", tmp_path / "report.json", 0.005, require_materials=False)
    assert report["approved_assets"] == 3
    assert report["rejected_assets"] == 0
