from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "training" / "omnim_core"))

from audit_asset_manifest import audit_manifest  # noqa: E402
from forge.generate import MANIFEST_FIELDS, build_one, plan_jobs  # noqa: E402
from forge.glb import read_glb_json, write_glb  # noqa: E402
from forge.recipes import CATALOG  # noqa: E402


def test_forge_manifest_fields_match_autotrain_manager():
    from autonomy.autotrain_manager import MANIFEST_FIELDS as MANAGER_FIELDS
    assert MANIFEST_FIELDS == MANAGER_FIELDS


@pytest.mark.parametrize("category,recipe", [(c, r) for c, rs in CATALOG.items() for r in rs])
def test_every_recipe_builds_a_closed_single_component_mesh(category, recipe):
    mesh, report = build_one(category, recipe, seed=4, resolution=64, attempts=4)
    assert report["watertight"] and report["winding_consistent"]
    assert report["components"] == 1 and report["volume"] > 0
    assert max(report["extent"]) == pytest.approx(1.8, abs=1e-3)
    assert mesh.colors.shape == (len(mesh.vertices), 4) and mesh.colors.dtype == np.uint8


def test_generation_is_deterministic():
    a, _ = build_one("furniture", "chair", 7, 64)
    b, _ = build_one("furniture", "chair", 7, 64)
    assert np.array_equal(a.vertices, b.vertices) and np.array_equal(a.faces, b.faces)
    c, _ = build_one("furniture", "chair", 8, 64)
    assert c.vertices.shape != a.vertices.shape or not np.allclose(c.vertices, a.vertices)


def test_glb_roundtrip_has_pbr_materials_and_vertex_colour(tmp_path):
    mesh, _ = build_one("containers", "mug", 3, 64)
    path = tmp_path / "mug.glb"
    write_glb(path, mesh, "mug")
    doc = read_glb_json(path)
    prim = doc["meshes"][0]["primitives"][0]
    assert {"POSITION", "NORMAL", "COLOR_0"} <= set(prim["attributes"])
    assert doc["materials"] and "metallicFactor" in doc["materials"][0]["pbrMetallicRoughness"]
    assert sum(doc["accessors"][p["indices"]]["count"] for p in doc["meshes"][0]["primitives"]) == mesh.faces.size


def test_plan_jobs_balances_categories_and_skips_existing():
    cats = list(CATALOG)
    jobs = plan_jobs(len(cats) * 2, 5, cats, set())
    assert {c for c, _, _ in jobs} == set(cats)
    from forge.generate import asset_id
    first = jobs[0]
    again = plan_jobs(3, 5, cats, {asset_id(*first)})
    assert first not in again


def test_forge_assets_pass_the_licence_audit(tmp_path):
    import subprocess
    out = subprocess.run([sys.executable, str(ROOT / "training/omnim_core/forge/generate.py"), "--assets-root", str(tmp_path),
                          "--count", "5", "--seed", "2", "--resolution", "64", "--workers", "1"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    approved, rejected = audit_manifest(tmp_path / "manifest.csv", tmp_path)
    assert len(approved) == 5 and rejected == []
    assert {a["license"] for a in approved} == {"CC0-1.0"}
    report = json.loads((tmp_path / "forge_report.json").read_text(encoding="utf-8"))
    assert report["generated"] == 5
    # second run is idempotent: it only tops up
    again = subprocess.run([sys.executable, str(ROOT / "training/omnim_core/forge/generate.py"), "--assets-root", str(tmp_path),
                            "--count", "5", "--seed", "2", "--resolution", "64", "--workers", "1"], capture_output=True, text=True)
    assert again.returncode == 0
    with (tmp_path / "manifest.csv").open(encoding="utf-8-sig") as fh:
        ids = [r["asset_id"] for r in csv.DictReader(fh)]
    assert len(ids) == len(set(ids))


def test_cuda_wheel_selection_follows_driver_and_gpu_generation():
    import ensure_torch as et
    assert et.candidate_tags({"cuda": (12, 8), "compute_cap": 8.9})[:2] == ["cu128", "cu126"]
    assert et.candidate_tags({"cuda": (12, 4), "compute_cap": 8.6})[0] == "cu124"
    assert et.candidate_tags({"cuda": (13, 0), "compute_cap": 12.0}) == ["cu130", "cu128"]   # Blackwell: never < 12.8
    assert et.candidate_tags({"cuda": (12, 6), "compute_cap": 12.0}) == []                    # driver too old for RTX 50xx
    assert et.candidate_tags({"cuda": None, "compute_cap": None}) == []
    # regression: GPU found but the "CUDA Version" header unreadable (RTX 4070 SUPER, driver 621.47)
    assert et.cuda_from_driver("621.47") == (13, 0) and et.cuda_from_driver("555.1") == (12, 4) and et.cuda_from_driver("400") is None
    assert et.candidate_tags({"gpu": "RTX 4070 SUPER", "cuda": None, "compute_cap": 8.9})[0] == "cu130"


def test_blender_lookup_prefers_env_then_project_portable(tmp_path, monkeypatch):
    import omnimesh_tools as tools
    fake = tmp_path / "blender"
    fake.write_text("x")
    monkeypatch.setenv("OMNIMESH_BLENDER", str(fake))
    assert tools.find_blender() == str(fake)
    monkeypatch.delenv("OMNIMESH_BLENDER")
    monkeypatch.setattr(tools, "BLENDER_HOME", tmp_path / "bl")
    (tmp_path / "bl").mkdir()
    exe = tmp_path / "bl" / "4.5.0" / "blender"
    exe.parent.mkdir()
    exe.write_text("x")
    (tmp_path / "bl" / "current.json").write_text(json.dumps({"version": "4.5.0", "exe": "4.5.0/blender"}))
    assert tools.portable_blender() == str(exe)
    assert tools.find_blender() == str(exe)


def test_blender_installer_verifies_checksums_before_extracting():
    source = (ROOT / "scripts/ensure_blender.py").read_text(encoding="utf-8")
    assert "download.blender.org" in source and "sha256" in source.lower()
    assert source.index("expected_sha256(version, filename)") < source.index("extract(archive, target)")


def test_start_allowed_with_forge_and_only_a_driver(tmp_path, monkeypatch):
    from autonomy.autotrain_manager import AutoTrainError, AutoTrainManager
    manager = AutoTrainManager(tmp_path, tmp_path / "auto_run")
    monkeypatch.setattr(manager, "machine_info", lambda: {"cuda_available": False, "nvidia_smi": None})
    with pytest.raises(AutoTrainError, match="NVIDIA"):
        manager.start(1, "draft", None)
    monkeypatch.setattr(manager, "machine_info", lambda: {"cuda_available": False, "nvidia_smi": "nvidia-smi"})
    with pytest.raises(AutoTrainError, match="минимум 3"):
        manager.start(1, "draft", 0)          # Forge off and no own models -> refuse
    launched = {}

    class FakeProcess:
        pid = 1
        def poll(self):
            return None
    monkeypatch.setattr("autonomy.autotrain_manager.subprocess.Popen", lambda cmd, **kw: launched.setdefault("cmd", cmd) and FakeProcess())
    result = manager.start(2, "standard", None)   # Forge on, zero uploaded models -> allowed
    assert result["synthetic"] == 1200 and "--quality" in launched["cmd"] and "standard" in launched["cmd"]
