#!/usr/bin/env python3
"""Read-only OMNIMESH environment and project readiness report."""
from __future__ import annotations

import importlib.metadata
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from omnimesh_tools import blender_version, detect_machine, find_blender  # noqa: E402


def line(label: str, ok: bool | None, detail: str) -> None:
    mark = "OK" if ok is True else "НЕ ГОТОВО" if ok is False else "INFO"
    print(f"[{mark:9}] {label}: {detail}")


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> int:
    print("OMNIMESH — диагностика окружения")
    print("Корень:      ", ROOT)
    print("Интерпретатор:", sys.executable)
    print("Python:      ", sys.version.split()[0])
    line("Версия Python >= 3.11", sys.version_info >= (3, 11), "требуется 3.11 или новее")

    for name in ("fastapi", "uvicorn", "Pillow", "numpy", "scipy", "trimesh", "torch", "pytest"):
        version = package_version(name)
        line(f"Пакет {name}", version is not None, version or "не установлен")

    for label, reqs in (
        ("Зависимости сайта", ["requirements.txt"]),
        ("Зависимости обучения", ["training/requirements.txt"]),
        ("Зависимости тестов", ["requirements.txt", "training/requirements.txt"]),
    ):
        check = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "ensure_deps.py"), *reqs, "--check-only"],
            cwd=ROOT, capture_output=True, text=True, timeout=30, check=False,
        )
        detail = (check.stdout or check.stderr).strip().replace("\n", "; ")
        line(label, check.returncode == 0, detail or ("все требования выполнены" if check.returncode == 0 else "есть недостающие пакеты"))

    nvidia_smi = shutil.which("nvidia-smi")
    gpu_name = None
    if nvidia_smi:
        probe = subprocess.run(
            [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=8, check=False,
        )
        if probe.returncode == 0:
            gpu_name = probe.stdout.strip().replace("\n", "; ")
    line("NVIDIA driver / nvidia-smi", gpu_name is not None, gpu_name or ("не обнаружен" if not nvidia_smi else "GPU не отвечает"))

    torch_cuda = False
    if package_version("torch"):
        try:
            import torch
            torch_cuda = bool(torch.cuda.is_available())
            torch_detail = (
                f"{torch.cuda.get_device_name(0)} · {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB"
                if torch_cuda else f"PyTorch {torch.__version__}, CUDA недоступна (CPU build или нет рабочего драйвера)"
            )
        except Exception as exc:  # noqa: BLE001
            torch_detail = f"ошибка импорта/инициализации: {type(exc).__name__}: {exc}"
    else:
        torch_detail = "PyTorch не установлен"
    line("PyTorch CUDA", torch_cuda, torch_detail)

    # The same detector feeds Auto Train and the local dashboard. Printing its
    # recommended profile here makes "doctor" explain what training will do.
    machine = detect_machine()
    if machine.get("ram_gib"):
        line("Оперативная память", True, f"{machine['ram_gib']:.1f} GiB · CPU {machine.get('cpu_threads', '?')} потоков")
    profile = machine.get("recommended_profile")
    batch_plan = machine.get("recommended_batch_plan") or {}
    if profile:
        line(
            "Рекомендуемый GPU-профиль",
            True,
            f"micro-batch={batch_plan.get('batch_size', profile['batch_size'])} x "
            f"accumulation={batch_plan.get('accumulation', profile['accumulation'])} "
            f"(эффективный {batch_plan.get('effective_batch', profile['batch_size'] * profile['accumulation'])}) · "
            f"latent={profile['latent_dim']} · workers={machine.get('recommended_workers', '?')} · "
            f"prefetch={machine.get('recommended_prefetch', '?')} · AMP=auto",
        )
    if machine.get("vram_free_gib") is not None:
        line("Свободная VRAM сейчас", None, f"{machine['vram_free_gib']:.1f} из {machine.get('vram_gib') or 0:.1f} GiB")

    blender = find_blender()
    version = blender_version(blender) if blender else None
    line("Blender 4.x", bool(version and version[0] == 4),
         f"{'.'.join(map(str, version))} · {blender}" if version else (blender or "не найден — запустите Auto Train.bat или `omnimesh setup`"))
    forge_dir = ROOT / "data" / "user_assets" / "files" / "forge"
    forge_count = len(list(forge_dir.glob("*.glb"))) if forge_dir.is_dir() else 0
    line("Forge (процедурные 3D-объекты)", None, f"{forge_count} шт. сгенерировано; `omnimesh forge --count 500` добавит ещё")

    checkpoint = ROOT / "models" / "omnim_core" / "core.pt"
    candidate = ROOT / "models" / "omnim_core" / "core_candidate.pt"
    line("Production checkpoint", checkpoint.is_file(), str(checkpoint.relative_to(ROOT)) if checkpoint.is_file() else "отсутствует; Core ещё не готов к inference")
    line("Candidate checkpoint", candidate.is_file(), str(candidate.relative_to(ROOT)) if candidate.is_file() else "пока отсутствует")

    workdir = ROOT / "auto_run"
    state = workdir / "state.json"
    history_count = len(list((workdir / "runs").rglob("*.history.csv"))) if (workdir / "runs").is_dir() else 0
    line("Автообучение запускалось", state.is_file(), str(state.relative_to(ROOT)) if state.is_file() else "нет auto_run/state.json")
    line("Истории обучения", history_count > 0, f"найдено CSV: {history_count}")

    free_gib = shutil.disk_usage(ROOT).free / 2**30
    line("Свободное место", free_gib >= 60, f"{free_gib:.1f} GiB (для полного auto-train желательно 100+ GiB)")

    print("\nЗАПУСК WINDOWS")
    print("  Start.bat — пользовательский сайт")
    print("  Auto Train.bat — Forge-данные / свои 3D-модели, локальное обучение и live dashboard")
    print("  `omnimesh setup` — CUDA-PyTorch, Blender 4.x, команда omnimesh (то же делает Auto Train.bat)")

    if not torch_cuda:
        print("\nGPU-БЛОКЕР: для обучения на NVIDIA нужен PyTorch CUDA build, подходящий драйверу.")
        print("Запустите Auto Train.bat (или `omnimesh setup`): он подберёт и установит CUDA-сборку PyTorch под ваш драйвер.")
    if not blender:
        print("BLENDER-БЛОКЕР: запустите Auto Train.bat — Blender 4.x ставится в папку проекта без прав администратора.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
