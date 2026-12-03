"""Shared helpers: tool discovery, hardware detection and training profiles.

Every launcher, the Auto Train dashboard and the doctor read the SAME hardware
facts from this module. That keeps scripts, subprocesses and the UI in sync:
one GPU profile is computed once and reused instead of each file guessing.
"""
from __future__ import annotations

import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
BLENDER_HOME = TOOLS_DIR / "blender"
CACHE_DIR = ROOT / ".omnimesh_cache"
IS_WINDOWS = os.name == "nt"
GIB = 1024 ** 3


def portable_blender() -> str | None:
    """Blender installed by ensure_blender.py into the project (preferred, version-pinned to 4.x)."""
    record = BLENDER_HOME / "current.json"
    try:
        exe = Path(json.loads(record.read_text(encoding="utf-8"))["exe"])
        exe = exe if exe.is_absolute() else BLENDER_HOME / exe
        return str(exe) if exe.is_file() else None
    except (OSError, ValueError, KeyError):
        return None


def find_blender(root: Path | None = None) -> str | None:
    """Order: OMNIMESH_BLENDER env -> project-local portable Blender -> PATH -> standard install dirs."""
    explicit = os.getenv("OMNIMESH_BLENDER", "").strip().strip('"')
    if explicit and Path(explicit).is_file():
        return explicit
    local = portable_blender()
    if local:
        return local
    found = shutil.which("blender")
    if found:
        return found
    patterns = [
        r"C:\Program Files\Blender Foundation\Blender*\blender.exe",
        r"C:\Program Files (x86)\Blender Foundation\Blender*\blender.exe",
        "/Applications/Blender.app/Contents/MacOS/Blender", "/usr/bin/blender", "/snap/bin/blender", "/usr/local/bin/blender",
    ]
    for pattern in patterns:
        matches = sorted(glob.glob(pattern), reverse=True)
        if matches:
            return matches[0]
    return None


def blender_version(exe: str) -> tuple[int, int, int] | None:
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"Blender\s+(\d+)\.(\d+)(?:\.(\d+))?", out)
    return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)) if match else None


def python_env_key() -> str:
    import hashlib
    return hashlib.sha256(str(Path(sys.executable).resolve()).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Hardware detection
# ---------------------------------------------------------------------------

def _nvidia_smi_rows(fields: str, timeout: float = 8.0) -> list[list[str]]:
    """Query nvidia-smi without importing torch or creating a CUDA context."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        result = subprocess.run(
            [exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    rows = []
    for line in result.stdout.splitlines():
        if line.strip():
            rows.append([part.strip() for part in line.split(",")])
    return rows


def gpu_snapshot() -> dict:
    """Driver-level GPU facts. Safe to call from the dashboard: no VRAM is reserved."""
    info: dict = {
        "nvidia_smi": shutil.which("nvidia-smi"),
        "name": None, "vram_gib": None, "vram_free_gib": None,
        "driver": None, "cuda_version": None, "compute_capability": None, "count": 0,
    }
    # ``compute_cap`` needs a recent nvidia-smi. Fall back to the fields every
    # driver supports instead of losing the whole GPU report on older systems.
    rows = _nvidia_smi_rows("name,memory.total,memory.free,driver_version,compute_cap")
    if not rows:
        rows = _nvidia_smi_rows("name,memory.total,memory.free,driver_version")
    if rows:
        info["count"] = len(rows)
        name, total_mib, free_mib, driver = (rows[0] + ["", "", "", ""])[:4]
        compute_cap = rows[0][4] if len(rows[0]) > 4 else None
        info["name"] = name or None
        info["driver"] = driver or None
        info["compute_capability"] = compute_cap or None
        try:
            info["vram_gib"] = round(float(total_mib) / 1024.0, 2)
        except (TypeError, ValueError):
            pass
        try:
            info["vram_free_gib"] = round(float(free_mib) / 1024.0, 2)
        except (TypeError, ValueError):
            pass
    # Full nvidia-smi output contains the maximum CUDA version supported by the driver.
    if info["nvidia_smi"]:
        try:
            head = subprocess.run(
                [info["nvidia_smi"]], capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=8, check=False,
            ).stdout
            # Newer drivers print "CUDA UMD Version: 13.5"; older ones print
            # "CUDA Version: 12.4". Accept both formats.
            match = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+\.\d+)", head)
            if match:
                info["cuda_version"] = match.group(1)
        except (OSError, subprocess.SubprocessError):
            pass
    return info


def system_memory_gib() -> float | None:
    """Total physical RAM in GiB (stdlib only)."""
    if IS_WINDOWS:
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullTotalPhys / GIB, 2)
        except Exception:  # noqa: BLE001 - diagnostics must never crash a launcher
            return None
        return None
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return round(float(line.split()[1]) / (1024 ** 2), 2)
    except (OSError, ValueError, IndexError):
        pass
    return None


def cpu_name() -> str:
    """Human-readable CPU model, with a safe fallback."""
    if IS_WINDOWS:
        return os.getenv("PROCESSOR_IDENTIFIER") or platform.processor() or "CPU"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "CPU"


def choose_gpu_profile(vram_gib: float, free_vram_gib: float | None = None) -> dict[str, int]:
    """Return the training shape for the detected VRAM.

    The tiers are intentionally conservative: a stable full run is better than
    an oversized batch that OOMs. When the desktop already occupies a large
    part of the card, the effective size steps down one tier so the run starts
    with headroom instead of failing halfway through an epoch.
    """
    total = max(0.0, float(vram_gib or 0.0))
    effective = total
    if free_vram_gib is not None:
        free = max(0.0, float(free_vram_gib))
        # Leave ~1.5 GiB for Windows Desktop / other CUDA applications.
        usable = max(0.0, free - 1.5)
        if usable < total * 0.75:
            effective = usable
    if effective < 11.5:
        values = (1, 8, 128, 4, 4)
    elif effective < 16:
        values = (1, 6, 160, 4, 4)
    elif effective < 24:
        values = (1, 4, 192, 4, 6)
    elif effective < 40:
        values = (2, 2, 224, 6, 8)
    elif effective < 80:
        values = (4, 1, 256, 6, 8)
    else:
        values = (8, 1, 320, 6, 10)
    return dict(zip(("batch_size", "accumulation", "latent_dim", "image_layers", "image_heads"), values))


def plan_training_batch(
    profile: dict[str, int],
    vram_gib: float,
    free_vram_gib: float | None = None,
    *,
    resolution: int = 64,
    max_views: int = 4,
) -> dict[str, int]:
    """Use a bigger micro-batch when VRAM allows, preserving the effective batch.

    ``choose_gpu_profile`` is deliberately conservative because it must work on
    every driver/card combination. At runtime we know the actually free VRAM and
    can feed the GPU more samples per step. The product
    ``batch_size * accumulation`` stays constant, so optimizer-update count and
    training dynamics do not change, but each CUDA kernel has more work to hide
    Python/data-loading overhead and the GPU is utilized much better.

    The per-sample estimate is calibrated on a 12 GiB RTX 4070 SUPER with 64^3
    targets, 4 views, BF16 and channels_last_3d (~0.9 GiB measured, 1.2 GiB used
    here as a safety margin). OOM retry in the launcher still halves the batch.
    """
    base_batch = max(1, int(profile.get("batch_size", 1)))
    base_accumulation = max(1, int(profile.get("accumulation", 1)))
    effective = base_batch * base_accumulation
    total = max(0.0, float(vram_gib or 0.0))
    free = max(0.0, float(free_vram_gib)) if free_vram_gib is not None else max(0.0, total - 1.5)
    # Reserve for the desktop, EMA copy, fused AdamW state, cuDNN workspace and
    # allocator fragmentation. Free VRAM already excludes other applications.
    budget = max(0.0, free - 2.5)
    per_sample = 1.2
    if resolution >= 96:
        # Dense 128^3 activations are ~8x 64^3; sparse refinement is cheaper, so
        # use a conservative middle ground. Auto Train itself uses 64^3.
        per_sample *= 4.0
    per_sample *= 1.0 + max(0, int(max_views) - 4) * 0.06
    max_batch = max(1, int(budget / per_sample))
    candidates = [value for value in range(1, min(effective, max_batch) + 1) if effective % value == 0]
    batch_size = max(candidates) if candidates else 1
    return {
        "batch_size": batch_size,
        "accumulation": max(1, effective // batch_size),
        "effective_batch": effective,
        "estimated_max_batch": max_batch,
        "vram_budget_gib": round(budget, 2),
    }


def training_loader_settings(cpu_threads: int | None = None, ram_gib: float | None = None) -> dict[str, int]:
    """Pick DataLoader workers from CPU/RAM, never from guesses at call sites.

    ``OMNIMESH_TRAIN_WORKERS`` and ``OMNIMESH_TRAIN_PREFETCH`` override the
    automatic choice without editing any script.
    """
    cpu = max(1, int(cpu_threads if cpu_threads is not None else (os.cpu_count() or 4)))
    ram = float(ram_gib if ram_gib is not None else (system_memory_gib() or 16.0))
    automatic = min(8, max(2, cpu // 2), max(1, int(ram // 6)))
    try:
        workers = int(os.getenv("OMNIMESH_TRAIN_WORKERS", "").strip() or automatic)
    except ValueError:
        workers = automatic
    workers = max(0, min(16, workers))
    automatic_prefetch = 4 if workers >= 6 else 3 if workers >= 4 else 2
    try:
        prefetch = int(os.getenv("OMNIMESH_TRAIN_PREFETCH", "").strip() or automatic_prefetch)
    except ValueError:
        prefetch = automatic_prefetch
    prefetch = max(1, min(8, prefetch))
    return {"workers": workers, "prefetch_factor": prefetch}


def training_subprocess_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment shared by every training/rendering subprocess."""
    env = dict(os.environ if base is None else base)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONUTF8", "1")
    # Expandable segments reduce fragmentation on Linux. PyTorch does not
    # support this allocator mode on Windows, so never enable it there.
    if not IS_WINDOWS:
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def detect_machine(import_torch: bool = True) -> dict:
    """One normalized hardware report for doctor, launcher and dashboard."""
    gpu = gpu_snapshot()
    ram = system_memory_gib()
    workers = training_loader_settings(os.cpu_count() or 1, ram)
    info: dict = {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "python": sys.version.split()[0],
        "cpu": cpu_name(),
        "cpu_threads": os.cpu_count() or 1,
        "ram_gib": ram,
        "gpu_count": gpu["count"],
        "gpu_name": gpu["name"],
        "vram_gib": gpu["vram_gib"],
        "vram_free_gib": gpu["vram_free_gib"],
        "driver": gpu["driver"],
        "driver_cuda": gpu["cuda_version"],
        "nvidia_smi": gpu["nvidia_smi"],
        "torch_version": None,
        "cuda_runtime": None,
        "cuda_available": False,
        "compute_capability": gpu["compute_capability"],
        "recommended_profile": None,
        "recommended_batch_plan": None,
        "recommended_workers": workers["workers"],
        "recommended_prefetch": workers["prefetch_factor"],
    }
    if import_torch:
        try:
            import torch

            info["torch_version"] = str(torch.__version__)
            info["cuda_runtime"] = getattr(torch.version, "cuda", None)
            info["cuda_available"] = bool(torch.cuda.is_available())
            # Do not call get_device_properties/get_device_name here: in a
            # long-lived dashboard process that creates a CUDA context and takes
            # VRAM away from the training run. nvidia-smi above is enough.
        except Exception as exc:  # noqa: BLE001 - report instead of crashing
            info["torch_error"] = f"{type(exc).__name__}: {exc}"
    if info["vram_gib"] is not None:
        profile = choose_gpu_profile(info["vram_gib"], info["vram_free_gib"])
        info["recommended_profile"] = profile
        info["recommended_batch_plan"] = plan_training_batch(profile, info["vram_gib"], info["vram_free_gib"])
    try:
        info["disk_free_gib"] = round(shutil.disk_usage(ROOT).free / GIB, 1)
    except OSError:
        info["disk_free_gib"] = None
    return info
