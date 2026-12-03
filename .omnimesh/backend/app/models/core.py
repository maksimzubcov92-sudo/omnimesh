from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from ..settings import ROOT

DEFAULT_CHECKPOINT = ROOT / "models" / "omnim_core" / "core.pt"
INFERENCE_SCRIPT = ROOT / "training" / "omnim_core" / "infer.py"
TRAINING_MODEL_PATH = ROOT / "training" / "omnim_core" / "model.py"


@lru_cache(maxsize=8)
def _inspect_checkpoint_cached(path_text: str, file_size: int, modified_ns: int) -> dict:
    """Load and strictly validate one checkpoint, cached by file signature.

    File metadata alone is not enough to mark the neural network READY: a corrupt,
    unrelated or truncated .pt file must not enable the Generate button.
    """
    import torch

    path = Path(path_text)
    if file_size < 1024:
        raise ValueError("Checkpoint is unexpectedly small")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # Old PyTorch fallback; only load checkpoints produced by this project.
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint root must be a dictionary")
    if checkpoint.get("format") != "omnim-core-student-v1":
        raise ValueError("Checkpoint format is not omnim-core-student-v1")
    if not isinstance(checkpoint.get("model_state_dict"), dict):
        raise ValueError("Checkpoint has no model_state_dict")

    spec = importlib.util.spec_from_file_location("_omnim_core_runtime_model", TRAINING_MODEL_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load the OMNIMESH Core model definition")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model_config = checkpoint.get("model_config") or {}
    model = module.OmniMeshCore(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    epoch = int(checkpoint.get("epoch", 0))
    validation_loss = float(checkpoint.get("validation_loss", float("nan")))
    if epoch < 1 or not torch.isfinite(torch.tensor(validation_loss)):
        raise ValueError("Checkpoint has no valid completed training epoch/validation loss")
    return {
        "epoch": epoch,
        "validation_loss": validation_loss,
        "validation_iou": checkpoint.get("validation_iou"),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "production_approved": bool(checkpoint.get("production_approved", False)),
    }


def inspect_checkpoint(path: Path) -> dict:
    stat = path.stat()
    return _inspect_checkpoint_cached(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def checkpoint_path() -> Path:
    raw = os.getenv("OMNIMESH_CORE_WEIGHTS", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    # Auto Train writes a candidate first. Surface its real status in Start,
    # but keep generation locked until the independent production gate approves it.
    candidate = ROOT / "models" / "omnim_core" / "core_candidate.pt"
    return DEFAULT_CHECKPOINT if DEFAULT_CHECKPOINT.is_file() else candidate


def _core_status_impl() -> dict:
    """Return the state of the ONE user-facing OMNIMESH neural model."""
    weights = checkpoint_path()
    if not weights.is_file():
        return {
            "name": "OMNIMESH Core",
            "id": "omnim-core",
            "ready": False,
            "state": "not_trained",
            "message": (
                "Сайт запущен. Собственная нейросеть OMNIMESH Core ещё не обучена: "
                "файл весов core.pt отсутствует. Поэтому генерация пока отключена — "
                "система не подменяет её случайной или чужой моделью."
            ),
            "architecture": "Single student network · shared image encoder · 3D geometry and PBR heads",
            "device": "Будет определено при запуске модели",
        }

    if not INFERENCE_SCRIPT.is_file() or not TRAINING_MODEL_PATH.is_file():
        return {
            "name": "OMNIMESH Core",
            "id": "omnim-core",
            "ready": False,
            "state": "runtime_missing",
            "message": "Найдены веса OMNIMESH Core, но отсутствует код единой нейросети или inference runtime.",
            "architecture": "Single student network",
            "device": "Unknown",
        }

    try:
        import torch  # noqa: F401
    except Exception:
        return {
            "name": "OMNIMESH Core",
            "id": "omnim-core",
            "ready": False,
            "state": "runtime_dependencies_missing",
            "message": "Веса найдены, но PyTorch не установлен в AI-окружении OMNIMESH.",
            "architecture": "Single student network",
            "device": "Unknown",
        }

    try:
        import skimage  # noqa: F401
        import trimesh  # noqa: F401
    except Exception:
        return {
            "name": "OMNIMESH Core",
            "id": "omnim-core",
            "ready": False,
            "state": "runtime_dependencies_missing",
            "message": "Для извлечения и экспорта Mesh установи training/requirements.txt.",
            "architecture": "Single student network",
            "device": "Unknown",
        }

    import torch

    try:
        checkpoint_info = inspect_checkpoint(weights)
    except Exception as exc:
        return {
            "name": "OMNIMESH Core",
            "id": "omnim-core",
            "ready": False,
            "state": "checkpoint_invalid",
            "message": f"Файл core.pt найден, но не прошёл проверку нейросети: {type(exc).__name__}: {exc}",
            "architecture": "Single student network",
            "device": "Unknown",
        }

    if not checkpoint_info["production_approved"]:
        return {
            "name": "OMNIMESH Core",
            "id": "omnim-core",
            "ready": False,
            "state": "not_approved",
            "message": "Checkpoint обучен и структурно корректен, но не прошёл обязательный независимый real-photo и blind human benchmark. Включение публичной генерации заблокировано.",
            "architecture": "Single student network · shared image encoder · 3D geometry and PBR heads",
            "device": "CUDA" if torch.cuda.is_available() else "CPU (медленно)",
            "checkpoint": checkpoint_info,
        }

    return {
        "name": "OMNIMESH Core",
        "id": "omnim-core",
        "ready": True,
        "state": "ready",
        "message": "Проверенный checkpoint OMNIMESH Core готов к генерации.",
        "architecture": "Single student network · shared image encoder · 3D geometry and PBR heads",
        "device": "CUDA" if torch.cuda.is_available() else "CPU (медленно)",
        "checkpoint": checkpoint_info,
    }


def preview_status() -> dict:
    """State of the optional training-free Relief Preview engine (NOT a neural network)."""
    if os.getenv("OMNIMESH_PREVIEW_ENGINE", "1").strip().lower() in {"0", "false", "no", "off"}:
        return {"available": False, "id": "omnim-relief-preview", "name": "OMNIMESH Relief Preview",
                "message": "Preview-движок отключён (OMNIMESH_PREVIEW_ENGINE=0)."}
    missing = [m for m in ("cv2", "scipy", "PIL", "numpy") if importlib.util.find_spec(m) is None]
    if missing:
        return {"available": False, "id": "omnim-relief-preview", "name": "OMNIMESH Relief Preview",
                "message": "Для preview-движка не хватает пакетов: " + ", ".join(missing)
                + ". Установи requirements.txt."}
    return {"available": True, "id": "omnim-relief-preview", "name": "OMNIMESH Relief Preview",
            "message": "Доступен preview-режим: эвристический рельеф по силуэту фото (не нейросеть, "
                       "скрытая сторона не восстанавливается)."}


def core_status() -> dict:
    """Core status plus the independent preview-engine status under the `preview` key."""
    status = _core_status_impl()
    status["preview"] = preview_status()
    return status


def run_core(
    image_paths: list[Path] | Path,
    output_dir: Path,
    camera_angles_degrees: list[list[float] | None] | None = None,
) -> Path:
    """Run only the approved OMNIMESH Core checkpoint with up to four ordered views."""
    status = core_status()
    if not status["ready"]:
        raise RuntimeError(status["message"])

    weights = checkpoint_path()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "omnim_core.glb"
    paths = [image_paths] if isinstance(image_paths, Path) else list(image_paths)
    if not 1 <= len(paths) <= 4 or any(not path.is_file() for path in paths):
        raise ValueError("OMNIMESH Core requires 1-4 existing image paths")
    command = [
        sys.executable, str(INFERENCE_SCRIPT),
        "--checkpoint", str(weights),
        "--input", *[str(path) for path in paths],
        "--output", str(output_path),
    ]
    if camera_angles_degrees is not None:
        if len(camera_angles_degrees) != len(paths):
            raise ValueError("camera_angles_degrees count must match input image count")
        command.extend(["--azimuths", *[str(float(pair[0])) if pair is not None else "nan" for pair in camera_angles_degrees]])
        command.extend(["--elevations", *[str(float(pair[1])) if pair is not None else "nan" for pair in camera_angles_degrees]])
    completed = subprocess.run(
        command,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"},
        timeout=int(os.getenv("OMNIMESH_CORE_TIMEOUT_SECONDS", "1800")),
        check=False,
    )
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout or "No runtime output")[-5000:]
        raise RuntimeError(f"OMNIMESH Core inference failed (exit {completed.returncode}):\n{tail}")
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("OMNIMESH Core завершила работу, но не создала GLB-файл.")
    return output_path
