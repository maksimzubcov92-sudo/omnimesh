from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent


def test_only_two_windows_entrypoints_are_exposed():
    visible = sorted(path.name for path in PROJECT.glob("*.bat"))
    assert visible == ["Auto Train.bat", "Start.bat"]
    assert (PROJECT / ".omnimesh").is_dir()
    for relative in (
        "Start.bat", "Auto Train.bat", "scripts/ensure_env.bat",
        "scripts/launch_auto_train.py", "scripts/user_auto_train.py",
    ):
        target = PROJECT / relative if relative in {"Start.bat", "Auto Train.bat"} else ROOT / relative
        assert target.is_file(), relative


def test_windows_batch_files_use_ascii_and_crlf():
    for path in (PROJECT / "Start.bat", PROJECT / "Auto Train.bat", ROOT / "scripts/ensure_env.bat"):
        raw = path.read_bytes()
        assert raw.isascii(), str(path)
        assert b"\r\n" in raw, str(path)
        assert raw.replace(b"\r\n", b"").find(b"\n") == -1, str(path)
        assert raw.replace(b"\r\n", b"").find(b"\r") == -1, str(path)


def test_auto_train_is_a_local_upload_workflow_not_objaverse_download():
    launcher = (ROOT / "scripts/launch_auto_train.py").read_text(encoding="utf-8")
    manager = (ROOT / "autonomy/autotrain_manager.py").read_text(encoding="utf-8")
    trainer = (ROOT / "scripts/user_auto_train.py").read_text(encoding="utf-8")
    assert "AutoTrainManager" in launcher
    assert "webbrowser.open(url" in launcher
    assert "/api/autotrain/upload" in (ROOT / "autonomy/server.py").read_text(encoding="utf-8")
    assert "USER-OWNED" in manager
    assert "audit_asset_manifest.py" in trainer
    assert "build_npz_dataset.py" in trainer
    assert "--amp" in trainer and "--gradient-accumulation-steps" in trainer
    assert "download_objaverse_subset.py" not in launcher
    assert "--accept-objaverse-terms" not in launcher


def test_start_launcher_installs_only_cached_runtime_requirements():
    source = (PROJECT / "Start.bat").read_text(encoding="ascii")
    assert "ensure_deps.py" in source
    assert "pip install --upgrade pip" not in source
    assert "start_local.ps1" in source


def test_autonomy_cli_defaults_to_real_core_not_demo_sandbox():
    source = (ROOT / "autonomy/cli.py").read_text(encoding="utf-8")
    assert 'choices=("sandbox", "core", "both"), default="core"' in source


def test_user_training_pipeline_uses_eight_views_and_gpu_aware_blender_cycles():
    source = (ROOT / "scripts/user_auto_train.py").read_text(encoding="utf-8")
    blender = (ROOT / "training/omnim_core/render_dataset_blender.py").read_text(encoding="utf-8")
    assert '"draft":    {"objects": 150,  "views": 8,' in source
    assert '"--views", str(preset["views"])' in source
    assert '"--style", "photo"' in source
    assert '"--cycles-device", "auto"' in source
    assert 'choices=("auto", "cpu", "gpu")' in blender
    assert 'prefs.compute_device_type = backend' in blender


def test_training_dependencies_do_not_pull_optional_timm_backend():
    requirements = (ROOT / "training/requirements.txt").read_text(encoding="utf-8")
    research = (ROOT / "training/requirements-research.txt").read_text(encoding="utf-8")
    assert "timm>=" not in requirements
    assert "timm>=" in research
