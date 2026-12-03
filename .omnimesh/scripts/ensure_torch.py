#!/usr/bin/env python3
"""Install a CUDA build of PyTorch into the OMNIMESH environment and prove it works on the GPU.

    python scripts/ensure_torch.py            # detect GPU/driver, install if needed, verify
    python scripts/ensure_torch.py --check    # report only, never installs
    python scripts/ensure_torch.py --tag cu128 --force
    python scripts/ensure_torch.py --cpu      # explicit CPU build (no GPU training)

The CUDA wheel index is chosen from the NVIDIA driver (`nvidia-smi`) and the GPU's compute
capability (RTX 50xx / Blackwell needs CUDA >= 12.8). The multi-GB wheel is downloaded first via
parallel, resumable HTTP ranges and verified against the SHA-256 from the official PyTorch index.
If a wheel does not run on the GPU the next older index is tried automatically. Auto Train never
silently falls back to the CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omnimesh_tools import CACHE_DIR, ROOT, gpu_snapshot, python_env_key  # noqa: E402
from resumable_download import DownloadError, download_file, resolve_torch_wheel  # noqa: E402

INDEX_BASE = os.getenv("OMNIMESH_TORCH_INDEX_BASE", "https://download.pytorch.org/whl")
# (index tag, CUDA version it needs from the driver), newest first.
CUDA_TAGS = [("cu130", (13, 0)), ("cu128", (12, 8)), ("cu126", (12, 6)), ("cu124", (12, 4)), ("cu121", (12, 1)), ("cu118", (11, 8))]
MARKER = CACHE_DIR / f"torch-{python_env_key()}.json"


def log(message: str) -> None:
    print(f"[torch] {message}", flush=True)


# Minimum Windows/Linux driver branch for each CUDA release (from NVIDIA's compatibility tables), newest first.
DRIVER_TO_CUDA = [(580.0, (13, 0)), (570.65, (12, 8)), (560.76, (12, 6)), (551.61, (12, 4)), (531.14, (12, 1)), (522.06, (11, 8))]


def cuda_from_driver(driver: str | None) -> tuple[int, int] | None:
    try:
        number = float(str(driver).split()[0])
    except (TypeError, ValueError, IndexError):
        return None
    for minimum, cuda in DRIVER_TO_CUDA:
        if number >= minimum:
            return cuda
    return None


def probe_gpu() -> dict:
    """Read driver CUDA version, GPU name and compute capability via the shared detector."""
    snap = gpu_snapshot()
    info = {
        "nvidia_smi": snap["nvidia_smi"], "gpu": snap["name"], "driver": snap["driver"],
        "cuda": None, "compute_cap": None,
    }
    if snap["cuda_version"]:
        try:
            info["cuda"] = tuple(int(part) for part in snap["cuda_version"].split(".")[:2])
        except ValueError:
            pass
    if snap["compute_capability"]:
        try:
            info["compute_cap"] = float(snap["compute_capability"])
        except ValueError:
            pass
    if not info["cuda"]:      # header line unreadable (new driver layout, locale, encoding): fall back to the driver number
        info["cuda"] = cuda_from_driver(info["driver"])
    return info


def candidate_tags(info: dict) -> list[str]:
    """Wheel indexes to try, best first, given the driver's CUDA ceiling and the GPU generation."""
    ceiling = info.get("cuda")
    if not ceiling and not info.get("gpu"):
        return []
    # Unknown ceiling but a GPU exists: try every build, newest first; each is verified on the GPU before it is accepted.
    tags = [tag for tag, need in CUDA_TAGS if not ceiling or need <= tuple(ceiling)]
    cap = info.get("compute_cap")
    if cap and cap >= 12.0:      # Blackwell (RTX 50xx) kernels exist only in CUDA >= 12.8 wheels
        tags = [t for t in tags if t in ("cu128", "cu130")]
    return tags


def inspect_torch() -> dict:
    """Ask the environment's own interpreter what torch it has and whether a CUDA kernel really runs."""
    code = (
        "import json,sys\n"
        "try:\n"
        " import torch\n"
        " ok=bool(torch.cuda.is_available()); r={'version':torch.__version__,'cuda_build':torch.version.cuda,'cuda_available':ok}\n"
        " if ok:\n"
        "  x=torch.ones(64,64,device='cuda'); r['kernel_ok']=bool(((x@x).sum().item())==64*64*64)\n"
        "  p=torch.cuda.get_device_properties(0); r['gpu']=p.name; r['vram_gib']=round(p.total_memory/2**30,1)\n"
        "except Exception as e:\n"
        " r={'error':type(e).__name__+': '+str(e)[:300]}\n"
        "print(json.dumps(r))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=False)
    try:
        return json.loads(out.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": (out.stderr or out.stdout or "no output").strip()[-300:]}


def pip_supports_resume() -> bool:
    """pip >= 25.1 can resume interrupted downloads (--resume-retries)."""
    try:
        out = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True, text=True, timeout=60, check=False).stdout
        major, minor = (int(x) for x in re.search(r"pip (\d+)\.(\d+)", out).groups())
        return (major, minor) >= (25, 1)
    except Exception:  # noqa: BLE001
        return False


def pip(*args: str) -> tuple[int, str]:
    """Run pip, stream its output live and return (exit code, last output) so failures can be classified."""
    command = [sys.executable, "-m", "pip", *args, "--disable-pip-version-check", "--retries", "10", "--timeout", "60", "--progress-bar", "on"]
    if pip_supports_resume():
        command += ["--resume-retries", "10"]
    log("$ " + " ".join(command[2:]))
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    tail: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        tail.append(line)
        del tail[:-60]
    return process.wait(), "".join(tail)


def install(tag: str) -> bool:
    """Download a verified wheel first, then let pip install it and its dependencies."""
    index_url = f"{INDEX_BASE}/{tag}"
    log(f"Ищу совместимый PyTorch wheel в индексе {tag}…")
    try:
        wheel_url, version, digest, filename = resolve_torch_wheel(index_url)
    except LookupError as exc:
        log(str(exc))
        return False
    except DownloadError as exc:
        raise DownloadError(f"Не удалось получить индекс PyTorch {tag}: {exc}") from exc

    wheel_path = ROOT / "tools" / "downloads" / filename
    log(f"Выбрана сборка torch {version} · {filename}")
    try:
        download_file(
            wheel_url,
            wheel_path,
            digest,
            label="PyTorch",
            logger=log,
        )
    except DownloadError as exc:
        raise DownloadError(f"Ошибка загрузки PyTorch wheel: {exc}") from exc

    # Do not remove the currently installed torch until the multi-GB wheel is fully downloaded
    # and its SHA-256 has been verified. This protects a working environment from network errors.
    log("Загрузка завершена и SHA-256 проверена. Устанавливаю PyTorch и зависимости…")
    code, output = pip("install", str(wheel_path), "--index-url", index_url, "--force-reinstall")
    if code and "DO NOT MATCH THE HASHES" in output:
        log("pip сообщил о несовпадении контрольной суммы. Очищаю его кэш зависимостей и повторяю установку…")
        subprocess.run([sys.executable, "-m", "pip", "cache", "purge"], capture_output=True, check=False)
        code, output = pip("install", str(wheel_path), "--index-url", index_url, "--force-reinstall", "--no-cache-dir")
    if code == 0:
        wheel_path.unlink(missing_ok=True)  # free the extra ~2 GB after a successful install
        log("Временный wheel удалён — место на диске освобождено.")
    return code == 0


def write_marker(data: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MARKER.write_text(json.dumps({**data, "time": time.time()}, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="CUDA PyTorch installer for OMNIMESH")
    parser.add_argument("--check", action="store_true", help="only report, do not install")
    parser.add_argument("--force", action="store_true", help="reinstall even if CUDA already works")
    parser.add_argument("--tag", help="force a wheel index tag, e.g. cu128")
    parser.add_argument("--cpu", action="store_true", help="install the CPU build (inference/tests only)")
    args = parser.parse_args()

    info = probe_gpu()
    state = inspect_torch()
    if info["gpu"]:
        ceiling = "{}.{}".format(*info["cuda"]) if info["cuda"] else "?"
        log(f"GPU: {info['gpu']} · драйвер {info['driver']} · максимум CUDA {ceiling}")
    else:
        log("NVIDIA GPU/драйвер не обнаружен (nvidia-smi недоступен).")

    healthy = state.get("cuda_available") and state.get("kernel_ok")
    if healthy and not args.force and not args.cpu:
        log(f"Готово: torch {state['version']} (CUDA {state['cuda_build']}) · {state.get('gpu')} · {state.get('vram_gib')} ГиБ.")
        write_marker({"status": "ok", **state})
        return 0
    if args.check:
        log("CUDA-PyTorch не готов: " + (state.get("error") or f"torch {state.get('version')} (CUDA build: {state.get('cuda_build')}), CUDA недоступна"))
        return 1

    if args.cpu:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torch"], capture_output=True, check=False)
        return 0 if pip("install", "torch", "--index-url", f"{INDEX_BASE}/cpu")[0] == 0 else 1

    tags = [args.tag] if args.tag else candidate_tags(info)
    if not tags:
        log("ОШИБКА: nvidia-smi не нашёл видеокарту NVIDIA. Установи актуальный драйвер NVIDIA (https://www.nvidia.com/drivers) и запусти снова.")
        log("Auto Train не обучается на CPU намеренно.")
        return 2
    for tag in tags:
        try:
            installed = install(tag)
        except DownloadError as exc:
            log(f"ОШИБКА ЗАГРУЗКИ: {exc}")
            log("Загрузка остановлена. Запусти Auto Train повторно: сохранённые части будут использованы для докачки.")
            return 1
        if not installed:
            log(f"В индексе {tag} нет совместимого wheel — пробую предыдущую сборку.")
            continue
        state = inspect_torch()
        if state.get("cuda_available") and state.get("kernel_ok"):
            log(f"Готово: torch {state['version']} (CUDA {state['cuda_build']}) · {state.get('gpu')} · {state.get('vram_gib')} ГиБ.")
            write_marker({"status": "ok", "tag": tag, **state})
            return 0
        log(f"Сборка {tag} установлена, но не работает на этой видеокарте: {state.get('error') or 'CUDA недоступна'}. Пробую следующую.")
    log("ОШИБКА: ни одна CUDA-сборка PyTorch не заработала. Обнови драйвер NVIDIA и запусти Auto Train.bat снова.")
    write_marker({"status": "failed", "tried": tags})
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
