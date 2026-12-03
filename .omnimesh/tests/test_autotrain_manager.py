from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pytest

from autonomy.autotrain_manager import AutoTrainError, AutoTrainManager
from audit_asset_manifest import audit_manifest


def metadata(**extra):
    base = {
        "license": "USER-OWNED",
        "rights_confirmation": "true",
        "commercial_use_allowed": "true",
    }
    base.update(extra)
    return base


def test_upload_local_owned_asset_creates_manifest_and_lists_file(tmp_path):
    manager = AutoTrainManager(tmp_path, tmp_path / "auto_run")
    content = b"test-mesh-bytes"
    result = manager.upload_stream("my-object.glb", io.BytesIO(content), len(content), metadata())
    assert result["ok"] is True
    listed = manager.assets()
    assert listed["count"] == 1
    assert listed["assets"][0]["filename"] == "my-object.glb"
    manifest = manager.manifest_path
    approved, rejected = audit_manifest(manifest, manager.assets_root)
    assert len(approved) == 1
    assert rejected == []
    assert approved[0]["license"] == "USER-OWNED"
    assert approved[0]["rights_confirmation"] is True


def test_upload_requires_explicit_rights_confirmation(tmp_path):
    manager = AutoTrainManager(tmp_path, tmp_path / "auto_run")
    content = b"x"
    with pytest.raises(AutoTrainError, match="права"):
        manager.upload_stream("object.glb", io.BytesIO(content), len(content), {
            "license": "USER-OWNED", "rights_confirmation": "false", "commercial_use_allowed": "true",
        })


def test_cc_by_requires_attribution_fields(tmp_path):
    manager = AutoTrainManager(tmp_path, tmp_path / "auto_run")
    content = b"x"
    with pytest.raises(AutoTrainError, match="автор"):
        manager.upload_stream("object.glb", io.BytesIO(content), len(content), {
            "license": "CC-BY-4.0", "rights_confirmation": "true", "commercial_use_allowed": "true",
            "source": "Example", "source_url": "https://example.com/object",
        })


def test_upload_rejects_unsupported_or_oversized_files(tmp_path):
    manager = AutoTrainManager(tmp_path, tmp_path / "auto_run")
    content = b"x"
    with pytest.raises(AutoTrainError, match="Поддерживаются"):
        manager.upload_stream("object.exe", io.BytesIO(content), len(content), metadata())
    with pytest.raises(AutoTrainError, match="512 МБ"):
        manager.upload_stream("object.glb", io.BytesIO(content), 512 * 1024 * 1024 + 1, metadata())


def test_remove_asset_updates_manifest_and_deletes_file(tmp_path):
    manager = AutoTrainManager(tmp_path, tmp_path / "auto_run")
    content = b"mesh"
    result = manager.upload_stream("object.glb", io.BytesIO(content), len(content), metadata())
    asset = manager.assets()["assets"][0]
    path = manager.assets_root / "files" / f"{result['asset_id']}.glb"
    assert path.is_file()
    manager.remove_asset(result["asset_id"])
    assert not path.exists()
    assert manager.assets()["count"] == 0


def test_dataset_minimum_is_three_distinct_uploads(tmp_path):
    manager = AutoTrainManager(tmp_path, tmp_path / "auto_run")
    with pytest.raises(AutoTrainError, match="минимум 3"):
        manager.start(synthetic=0)   # Forge disabled and no uploads


def test_gpu_profiles_scale_conservatively_with_vram():
    from user_auto_train import choose_gpu_profile
    assert choose_gpu_profile(8)["batch_size"] == 1
    assert choose_gpu_profile(8)["latent_dim"] == 128
    assert choose_gpu_profile(16)["latent_dim"] == 192
    assert choose_gpu_profile(24)["batch_size"] == 2
    assert choose_gpu_profile(48)["batch_size"] == 4


def test_manager_refuses_cpu_only_training(tmp_path, monkeypatch):
    manager = AutoTrainManager(tmp_path, tmp_path / "auto_run")
    for i in range(3):
        content = f"asset-{i}".encode()
        manager.upload_stream(f"asset-{i}.glb", io.BytesIO(content), len(content), metadata())
    monkeypatch.setattr(manager, "machine_info", lambda: {"cuda_available": False, "torch_error": "CPU-only PyTorch", "blender": "blender", "nvidia_smi": None})
    with pytest.raises(AutoTrainError, match="NVIDIA"):
        manager.start()


def test_multiple_uploads_write_one_clean_utf8_manifest(tmp_path):
    manager = AutoTrainManager(tmp_path, tmp_path / "auto_run")
    uploaded = []
    for index in range(4):
        content = f"mesh-{index}".encode()
        uploaded.append(manager.upload_stream(f"object-{index}.glb", io.BytesIO(content), len(content), metadata()))
    rows = manager._read_rows()
    assert len(rows) == 4
    assert all(row["asset_id"].startswith("user-") for row in rows)
    assert len({row["asset_id"] for row in rows}) == 4
    assert manager.assets()["count"] == 4
    raw = manager.manifest_path.read_bytes()
    assert raw.count(b"\xef\xbb\xbf") == 1
