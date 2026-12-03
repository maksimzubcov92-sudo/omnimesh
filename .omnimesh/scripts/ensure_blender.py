#!/usr/bin/env python3
"""Install a portable Blender 4.x (LTS) inside the OMNIMESH project and verify it.

    python scripts/ensure_blender.py            # install 4.5 LTS into .omnimesh/tools/blender if missing
    python scripts/ensure_blender.py --check

Downloads come only from download.blender.org. The archive uses the shared parallel/resumable
HTTP downloader and is checked against Blender's official SHA-256 file before extraction.
Nothing is installed system-wide and no admin rights are needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omnimesh_tools import BLENDER_HOME, IS_WINDOWS, TOOLS_DIR, blender_version, find_blender, portable_blender  # noqa: E402
from resumable_download import download_file  # noqa: E402

SERIES = "4.5"                      # LTS: supported until mid-2027, Python API compatible with the project scripts
FALLBACK_VERSIONS = ["4.5.5", "4.5.3", "4.5.1", "4.5.0"]
BASE = f"https://download.blender.org/release/Blender{SERIES}/"


def log(message: str) -> None:
    print(f"[blender] {message}", flush=True)


def fetch(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "OMNIMESH-setup/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https host
        return response.read()


def platform_suffix() -> tuple[str, str]:
    if IS_WINDOWS:
        return "windows-x64", "zip"
    if sys.platform.startswith("linux"):
        return "linux-x64", "tar.xz"
    raise RuntimeError("На macOS установи Blender 4.x командой: brew install --cask blender (или с blender.org) и задай OMNIMESH_BLENDER.")


def newest_versions() -> list[str]:
    try:
        listing = fetch(BASE).decode("utf-8", "replace")
        found = sorted({tuple(int(x) for x in m.split(".")) for m in re.findall(r"blender-(%s\.\d+)-" % re.escape(SERIES), listing)}, reverse=True)
        versions = [".".join(map(str, v)) for v in found]
        if versions:
            return versions
    except Exception as exc:  # noqa: BLE001
        log(f"Не удалось получить список релизов ({type(exc).__name__}); использую встроенный список версий.")
    return FALLBACK_VERSIONS


def expected_sha256(version: str, filename: str) -> str:
    text = fetch(f"{BASE}blender-{version}.sha256").decode("utf-8", "replace")
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-1].lstrip("*") == filename:
            return parts[0].lower()
    raise RuntimeError(f"В blender-{version}.sha256 нет записи для {filename}")


def download(url: str, target: Path, expected_sha256: str) -> None:
    """Use the same parallel/resumable/verified downloader as the PyTorch installer."""
    download_file(
        url,
        target,
        expected_sha256,
        label="Blender",
        logger=log,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if root not in (destination / member).resolve().parents and (destination / member).resolve() != root:
                    raise RuntimeError(f"Небезопасный путь в архиве: {member}")
            zf.extractall(destination)
    else:
        with tarfile.open(archive) as tf:
            tf.extractall(destination, filter="data")


def locate_exe(folder: Path) -> Path | None:
    name = "blender.exe" if IS_WINDOWS else "blender"
    for candidate in sorted(folder.rglob(name)):
        if candidate.is_file():
            return candidate
    return None


def install() -> Path:
    suffix, ext = platform_suffix()
    last_error: Exception | None = None
    for version in newest_versions():
        filename = f"blender-{version}-{suffix}.{ext}"
        try:
            digest = expected_sha256(version, filename)
            archive = TOOLS_DIR / "downloads" / filename
            if not archive.is_file() or sha256_file(archive) != digest:
                log(f"Скачиваю Blender {version} ({filename})…")
                download(BASE + filename, archive, digest)
            if sha256_file(archive) != digest:
                archive.unlink(missing_ok=True)
                raise RuntimeError("контрольная сумма SHA-256 не совпала — файл удалён")
            log("SHA-256 совпала. Распаковываю…")
            target = BLENDER_HOME / version
            if target.exists():
                shutil.rmtree(target)
            extract(archive, target)
            exe = locate_exe(target)
            if not exe:
                raise RuntimeError("blender не найден после распаковки")
            if not IS_WINDOWS:
                exe.chmod(exe.stat().st_mode | 0o111)
            (BLENDER_HOME / "current.json").write_text(
                json.dumps({"version": version, "exe": str(exe.relative_to(BLENDER_HOME))}, indent=2), encoding="utf-8")
            archive.unlink(missing_ok=True)   # keep the disk clean; re-download is cheap if ever needed
            return exe
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            log(f"Blender {version}: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"Не удалось установить Blender {SERIES}: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Portable Blender 4.x installer for OMNIMESH")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--force", action="store_true", help="reinstall the project-local copy")
    args = parser.parse_args()

    existing = portable_blender() or find_blender()
    if existing and not args.force:
        version = blender_version(existing)
        if version and version[0] == 4:
            log(f"Готово: Blender {'.'.join(map(str, version))} · {existing}")
            return 0
        log(f"Найден Blender {version or '?'} ({existing}), но нужна ветка 4.x — ставлю свою копию {SERIES} LTS в проект.")
    if args.check:
        log("Blender 4.x не найден.")
        return 1
    try:
        exe = install()
    except Exception as exc:  # noqa: BLE001
        log(f"ОШИБКА: {exc}")
        log("Можно поставить Blender 4.x вручную с blender.org и указать путь в OMNIMESH_BLENDER.")
        return 1
    version = blender_version(str(exe))
    if not version or version[0] != 4:
        log(f"ОШИБКА: установленный файл не запускается как Blender 4.x ({exe}).")
        return 1
    log(f"Готово: Blender {'.'.join(map(str, version))} · {exe}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
