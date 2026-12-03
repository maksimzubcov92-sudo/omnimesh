#!/usr/bin/env python3
"""Prepare uploaded 3D assets and train OMNIMESH Core on the local NVIDIA GPU."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OMNI = ROOT / "training" / "omnim_core"
ASSETS = ROOT / "data" / "user_assets"
WORK = ROOT / "auto_run"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from omnimesh_protocol import PIPELINE_STEPS, QUALITY_OBJECTS, STATE_FORMAT  # noqa: E402
from omnimesh_tools import (  # noqa: E402
    choose_gpu_profile as shared_choose_gpu_profile,
    find_blender,
    plan_training_batch,
    training_loader_settings,
    training_subprocess_env,
)

PIPELINE = list(PIPELINE_STEPS)

# Quality presets. "objects" is the target number of licence-free Forge objects in the training set
# (your own uploaded models are always kept and come on top of it).
QUALITY = {
    "draft":    {"objects": 150,  "views": 8,  "resolution": 160, "samples": 8},
    "standard": {"objects": 1200, "views": 12, "resolution": 192, "samples": 16},
    "high":     {"objects": 4000, "views": 16, "resolution": 224, "samples": 32},
}
# The API/upload manager uses QUALITY_OBJECTS for the same presets. Fail loudly
# during development rather than silently generating a different dataset size.
assert all(QUALITY[name]["objects"] == QUALITY_OBJECTS[name] for name in QUALITY)



def choose_gpu_profile(vram_gib: float, free_vram_gib: float | None = None) -> dict[str, int]:
    """Thin, stable entry point; the canonical tiers live in omnimesh_tools."""
    return shared_choose_gpu_profile(vram_gib, free_vram_gib)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def save_state(state: dict) -> None:
    target = WORK / "state.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, target)


def run(command: list[str | Path], *, cwd: Path = ROOT) -> None:
    command = [str(part) for part in command]
    log("$ " + subprocess.list2cmdline(command))
    process = subprocess.Popen(
        command, cwd=cwd, env=training_subprocess_env(),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    assert process.stdout is not None
    tail: deque[str] = deque(maxlen=80)
    for line in process.stdout:
        clean_line = line.rstrip("\r\n")
        tail.append(clean_line)
        print(clean_line, flush=True)
    code = process.wait()
    if code:
        tail_text = "\n".join(tail)
        raise RuntimeError(
            f"Команда завершилась с кодом {code}: {Path(command[0]).name} "
            f"{command[1] if len(command)>1 else ''}\n{tail_text}"
        )


def get_gpu() -> tuple[str, float, float]:
    """Return (name, total GiB, currently free GiB) after a real CUDA context exists."""
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(f"PyTorch не установлен или не загружается: {type(exc).__name__}: {exc}") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Auto Train требует NVIDIA GPU и CUDA-сборку PyTorch в папке .venv. CPU вместо GPU не используется.")
    props = torch.cuda.get_device_properties(0)
    total_gib = props.total_memory / (1024 ** 3)
    try:
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_gib = free_bytes / (1024 ** 3)
    except Exception:  # noqa: BLE001 - free VRAM is an optimization hint, not a requirement
        free_gib = total_gib
    return torch.cuda.get_device_name(0), total_gib, free_gib


def run_step(state: dict, name: str, action) -> None:
    log(f"===== {name.upper()} =====")
    started = time.monotonic()
    state[name] = {"done": False, "started_at": time.time()}
    save_state(state)
    action()
    state[name] = {"done": True, "minutes": round((time.monotonic() - started) / 60, 2), "finished_at": time.time()}
    save_state(state)


def file_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--quality", choices=tuple(QUALITY), default="draft", help="draft | standard | high (data volume and render detail)")
    parser.add_argument("--synthetic", type=int, default=None,
                        help="target number of licence-free Forge objects (default from --quality; 0 = use only your uploaded models)")
    args = parser.parse_args()
    preset = QUALITY[args.quality]
    synthetic_target = preset["objects"] if args.synthetic is None else max(0, int(args.synthetic))
    if args.epochs < 1 or args.epochs > 500:
        parser.error("--epochs must be from 1 to 500")

    WORK.mkdir(parents=True, exist_ok=True)
    state = {"_pipeline": STATE_FORMAT}
    save_state(state)
    logs = WORK / "auto_train.log"
    try:
        blender = None
        gpu_name = None
        vram_gib = 0.0
        free_vram_gib = 0.0

        def environment():
            nonlocal blender, gpu_name, vram_gib, free_vram_gib
            if sys.version_info < (3, 11):
                raise RuntimeError("Нужен Python 3.11 или новее.")
            run([sys.executable, ROOT / "scripts" / "ensure_torch.py"])
            import importlib
            importlib.invalidate_caches()
            gpu_name, vram_gib, free_vram_gib = get_gpu()
            blender = find_blender()
            if not blender:
                run([sys.executable, ROOT / "scripts" / "ensure_blender.py"])
                blender = find_blender()
            if not blender:
                raise RuntimeError("Blender 4.x не найден и не удалось установить автоматически. Запусти Auto Train.bat или задай OMNIMESH_BLENDER.")
            run([blender, "--version"])
            log(f"NVIDIA GPU: {gpu_name} · VRAM {vram_gib:.1f} GiB (свободно {free_vram_gib:.1f} GiB)")
            log(f"Blender: {blender}")

        run_step(state, "environment", environment)
        state["gpu"] = {"name": gpu_name, "memory_gib": vram_gib, "free_memory_gib": free_vram_gib}
        state["hardware"] = {
            "cpu_threads": os.cpu_count() or 1,
            "download_workers": os.getenv("OMNIMESH_DOWNLOAD_WORKERS", "6"),
        }
        save_state(state)

        def forge():
            ASSETS.mkdir(parents=True, exist_ok=True)
            existing = 0
            manifest_file = ASSETS / "manifest.csv"
            if manifest_file.is_file():
                with manifest_file.open("r", encoding="utf-8-sig", newline="") as handle:
                    existing = sum(1 for row in csv.DictReader(handle) if (row.get("asset_id") or "").startswith("forge-"))
            missing = synthetic_target - existing
            if synthetic_target == 0:
                log("Forge отключён: обучение только на твоих моделях.")
                return
            if missing <= 0:
                log(f"Forge: уже есть {existing} процедурных объектов (цель {synthetic_target}).")
                return
            log(f"Forge: создаю {missing} объектов без внешних моделей и лицензионных рисков (CC0, свой генератор).")
            run([sys.executable, OMNI / "forge" / "generate.py", "--assets-root", ASSETS, "--count", missing, "--seed", "2026"])

        run_step(state, "forge", forge)

        approved_dir = WORK / "asset_audit"
        approved_dir.mkdir(parents=True, exist_ok=True)
        approved = approved_dir / "approved.jsonl"
        rejected = approved_dir / "rejected.csv"
        clean = approved_dir / "clean.jsonl"
        clean_report = approved_dir / "clean_report.json"

        def audit():
            if not (ASSETS / "manifest.csv").is_file():
                raise RuntimeError("Manifest пользовательских моделей отсутствует. Добавь модели через Auto Train.")
            run([sys.executable, OMNI / "audit_asset_manifest.py", "--manifest", ASSETS / "manifest.csv",
                 "--assets", ASSETS, "--output", approved, "--rejected", rejected])
            rows = [json.loads(line) for line in approved.read_text(encoding="utf-8").splitlines() if line.strip()]
            log(f"Лицензионный аудит прошли: {len(rows)} моделей. Отклонённые: {sum(1 for _ in rejected.open(encoding='utf-8')) - 1 if rejected.exists() else 0}.")

        run_step(state, "audit", audit)

        def clean_assets():
            run([sys.executable, OMNI / "clean_asset_manifest.py", "--manifest", approved,
                 "--assets", ASSETS, "--output", clean, "--report", clean_report,
                 "--near-duplicate-threshold", "0.005", "--allow-no-materials"])
            report = json.loads(clean_report.read_text(encoding="utf-8"))
            count = int(report.get("approved_assets", 0))
            if count < 3:
                raise RuntimeError(f"После проверки геометрии осталось {count} пригодных моделей. Нужно минимум 3 разных водонепроницаемых объекта; смотри clean_report.json.")
            log(f"Геометрию прошли: {count} моделей.")

        run_step(state, "clean", clean_assets)

        render_dir = WORK / "rendered_user_assets"
        dataset_dir = WORK / "data" / "user_training_64"
        if render_dir.exists():
            shutil.rmtree(render_dir)
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)

        def render_assets():
            run([blender, "-b", "--python", OMNI / "render_dataset_blender.py", "--",
                 "--manifest", clean, "--output", render_dir, "--views", str(preset["views"]), "--resolution", str(preset["resolution"]),
                 "--seed", "2026", "--elevation-range", "-10", "35", "--engine", "cycles", "--cycles-device", "auto",
                 "--cycles-samples", str(preset["samples"]), "--style", "photo"])
            manifest = render_dir / "rendered_assets.jsonl"
            if not manifest.is_file() or not manifest.read_text(encoding="utf-8").strip():
                raise RuntimeError("Blender не создал ни одного обучающего объекта; смотри журнал.")

        run_step(state, "render", render_assets)

        def build_dataset():
            run([sys.executable, OMNI / "build_npz_dataset.py", "--manifest", render_dir / "rendered_assets.jsonl",
                 "--output", dataset_dir, "--resolution", "64", "--train-percent", "80",
                 "--validation-percent", "10", "--seed", "2026"])
            run([sys.executable, OMNI / "validate_dataset.py", "--data", dataset_dir])
            (dataset_dir / "source_manifest_sha256.txt").write_text(file_fingerprint(ASSETS / "manifest.csv"), encoding="ascii")

        run_step(state, "dataset", build_dataset)

        output = WORK / "runs" / "user" / "core.pt"
        output.parent.mkdir(parents=True, exist_ok=True)
        resume = output.with_name(output.stem + ".resume" + output.suffix)
        previous_fingerprint_path = output.parent / "trained_manifest_sha256.txt"
        current_fingerprint = file_fingerprint(ASSETS / "manifest.csv")
        # Conservative GPU profiles: prefer a stable full run over an oversized
        # batch that immediately runs out of memory. A failed CUDA allocation is
        # retried with a smaller batch and more gradient accumulation. Free VRAM
        # (not just the marketing size) selects the tier, so a busy desktop does
        # not cause an avoidable OOM.
        profile = choose_gpu_profile(vram_gib, free_vram_gib)
        # The profile is a safe minimum. At runtime, use the VRAM that is really
        # free to increase the micro-batch while keeping the effective batch
        # (batch * accumulation) constant. Bigger micro-batches keep CUDA kernels
        # busy and raise GPU utilization without changing optimizer dynamics.
        batch_plan = plan_training_batch(profile, vram_gib, free_vram_gib)
        batch_size = batch_plan["batch_size"]
        accumulation = batch_plan["accumulation"]
        effective_batch = batch_plan["effective_batch"]
        latent_dim = profile["latent_dim"]
        image_layers = profile["image_layers"]
        image_heads = profile["image_heads"]
        loader = training_loader_settings(os.cpu_count() or 1)
        workers = loader["workers"]
        prefetch_factor = loader["prefetch_factor"]

        base_command: list[str | Path] = [
            sys.executable, OMNI / "train.py", "--data", dataset_dir, "--output", output,
            "--epochs", str(args.epochs), "--batch-size", str(batch_size),
            "--workers", str(workers), "--prefetch-factor", str(prefetch_factor),
            "--gradient-accumulation-steps", str(accumulation),
            "--optimizer-backend", "auto", "--amp", "auto", "--tf32", "--cudnn-benchmark",
            "--channels-last-3d", "--scheduler", "cosine", "--stage", "mixed", "--seed", "2026",
            "--latent-dim", str(latent_dim), "--image-layers", str(image_layers), "--image-heads", str(image_heads),
        ]

        def checkpoint_architecture_matches(path: Path, latent: int, layers: int, heads: int) -> bool:
            if not path.is_file():
                return False
            try:
                import torch
                payload = torch.load(path, map_location="cpu", weights_only=True)
                config = payload.get("model_config", {}) if isinstance(payload, dict) else {}
                return (
                    int(config.get("latent_dim", 256)) == latent
                    and int(config.get("image_layers", 6)) == layers
                    and int(config.get("image_heads", 8)) == heads
                    and int(config.get("voxel_resolution", 64)) == 64
                )
            except Exception:
                return False

        if (resume.is_file() and checkpoint_architecture_matches(resume, latent_dim, image_layers, image_heads)
                and previous_fingerprint_path.is_file()
                and previous_fingerprint_path.read_text(encoding="ascii").strip() == current_fingerprint):
            log("Возобновляю предыдущую сессию: датасет и архитектура не изменились.")
        elif output.is_file() and checkpoint_architecture_matches(output, latent_dim, image_layers, image_heads):
            log("Использую совместимые прежние веса как стартовые; оптимизатор начнёт новую сессию.")
        else:
            if output.is_file():
                log("Прежний checkpoint имеет другую конфигурацию — начинаю новую архитектуру без несовместимой загрузки весов.")

        state["train_profile"] = {
            **profile, **batch_plan, "workers": workers, "prefetch_factor": prefetch_factor,
            "vram_gib": round(vram_gib, 2), "vram_free_gib": round(free_vram_gib, 2),
            "amp": "auto", "tf32": True, "channels_last_3d": True,
        }
        save_state(state)
        log(f"GPU-профиль: VRAM={vram_gib:.1f} GiB (свободно {free_vram_gib:.1f}) · "
            f"micro-batch={batch_size} x accumulation={accumulation} "
            f"(эффективный batch={effective_batch}) · latent={latent_dim} · "
            f"workers={workers} · prefetch={prefetch_factor} · AMP=auto.")

        def train():
            current_batch = batch_size
            current_accumulation = accumulation
            current_latent = latent_dim
            current_layers = image_layers
            current_heads = image_heads
            for attempt in range(4):
                command = list(base_command)
                command[command.index("--batch-size") + 1] = str(current_batch)
                command[command.index("--gradient-accumulation-steps") + 1] = str(current_accumulation)
                command[command.index("--latent-dim") + 1] = str(current_latent)
                command[command.index("--image-layers") + 1] = str(current_layers)
                command[command.index("--image-heads") + 1] = str(current_heads)
                if attempt == 0:
                    if (resume.is_file() and checkpoint_architecture_matches(resume, current_latent, current_layers, current_heads)
                            and previous_fingerprint_path.is_file()
                            and previous_fingerprint_path.read_text(encoding="ascii").strip() == current_fingerprint):
                        command.extend(["--resume", resume])
                    elif output.is_file() and checkpoint_architecture_matches(output, latent_dim, image_layers, image_heads):
                        command.extend(["--resume-weights-only", output])
                elif resume.is_file() and checkpoint_architecture_matches(resume, current_latent, current_layers, current_heads):
                    command.extend(["--resume", resume])
                log(f"Запуск обучения: попытка {attempt + 1}/4 · batch={current_batch} · accumulation={current_accumulation} · latent={current_latent}.")
                try:
                    run(command)
                    previous_fingerprint_path.write_text(current_fingerprint, encoding="ascii")
                    return
                except RuntimeError as exc:
                    error_text = str(exc).lower()
                    is_oom = "out of memory" in error_text or "cuda error: memory allocation" in error_text
                    if not is_oom or attempt >= 3:
                        raise
                    log("CUDA OOM: уменьшаю batch/размер модели и повторяю обучение с последнего сохранённого состояния.")
                    if current_batch > 1:
                        current_batch = max(1, current_batch // 2)
                        # Keep the effective batch constant so a memory fallback
                        # does not silently change the optimization dynamics.
                        current_accumulation = max(1, (effective_batch + current_batch - 1) // current_batch)
                    elif current_latent > 96 or current_layers > 2:
                        current_latent = max(96, current_latent // 2)
                        current_heads = min(current_heads, max(2, current_latent // 32))
                        while current_latent % current_heads:
                            current_heads -= 1
                        current_layers = max(2, current_layers - 1)
                        log("Архитектура уменьшается; несовместимый checkpoint не загружается, новый запуск начнётся с нуля.")
                    else:
                        raise RuntimeError("Даже минимальный профиль OMNIMESH не помещается в доступную VRAM. Закрой GPU-приложения или используй видеокарту с большим объёмом памяти.")

        run_step(state, "train", train)

        candidate = ROOT / "models" / "omnim_core" / "core_candidate.pt"
        candidate.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output, candidate)
        run_step(state, "package", lambda: log(f"Checkpoint-кандидат сохранён: {candidate}"))
        log("ГОТОВО. Модель-кандидат создана. Перед подключением к публичному Start требуется проверка и approval checkpoint.")
        return 0
    except KeyboardInterrupt:
        log("Остановлено пользователем. Resume checkpoint сохранён последней завершённой эпохой.")
        return 130
    except Exception as exc:
        log(f"ОШИБКА: {type(exc).__name__}: {exc}")
        state["error"] = {"type": type(exc).__name__, "message": str(exc), "time": time.time()}
        save_state(state)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
