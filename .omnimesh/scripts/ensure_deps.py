#!/usr/bin/env python3
"""Install requirements only when the environment or requirement files changed.

This intentionally does not upgrade pip on every launch. A per-interpreter marker
is tied to the exact requirements-file bytes and Python minor version.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_KEY = hashlib.sha256(str(Path(sys.executable).resolve()).encode()).hexdigest()[:12]
MARKER = ROOT / ".omnimesh_cache" / f"dependencies-{ENV_KEY}.json"


def requirement_files(paths: list[str]) -> list[Path]:
    result = []
    for value in paths:
        path = (ROOT / value).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Файл зависимостей не найден: {path}")
        result.append(path)
    return result


def fingerprint(files: list[Path]) -> str:
    digest = hashlib.sha256()
    digest.update(f"{sys.version_info.major}.{sys.version_info.minor}".encode())
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def parse_requirements(files: list[Path]):
    # pip vendors packaging, so the helper works in a clean venv without adding
    # another bootstrap dependency.
    try:
        from pip._vendor.packaging.requirements import Requirement
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("В этом Python отсутствует pip/packaging. Создайте venv заново.") from exc

    for path in files:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.split(" #", 1)[0].strip()
            if not line or line.startswith("#") or line.startswith(('-', '--')):
                continue
            req = Requirement(line)
            if req.marker and not req.marker.evaluate():
                continue
            yield req


def missing_requirements(files: list[Path]) -> list[str]:
    missing = []
    for req in parse_requirements(files):
        try:
            installed = importlib.metadata.version(req.name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(str(req))
            continue
        if req.specifier and not req.specifier.contains(installed, prereleases=True):
            missing.append(str(req))
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description="Быстрая проверка и установка зависимостей OMNIMESH")
    parser.add_argument("requirements", nargs="+", help="Пути относительно корня проекта")
    parser.add_argument("--quiet", action="store_true", help="Меньше служебного вывода")
    parser.add_argument("--check-only", action="store_true", help="Только проверить, ничего не устанавливать")
    args = parser.parse_args()

    files = requirement_files(args.requirements)
    current_fingerprint = fingerprint(files)
    try:
        marker = json.loads(MARKER.read_text(encoding="utf-8")) if MARKER.is_file() else {}
    except (OSError, ValueError):
        marker = {}

    missing = missing_requirements(files)
    marker_matches = marker.get("fingerprint") == current_fingerprint
    if args.check_only:
        print("OK: requirements satisfied" if not missing else "MISSING: " + ", ".join(missing))
        return 0 if not missing else 1

    # Do not gate the cache on `pip check`: unrelated packages in a user's
    # shared interpreter can have conflicts outside OMNIMESH's dependency set.
    if marker_matches and not missing:
        if not args.quiet:
            print("Зависимости уже актуальны — повторная установка пропущена.")
        return 0

    if not missing:
        if not args.quiet:
            print("Все нужные пакеты уже установлены; обновляю только маркер окружения.")
    else:
        if not args.quiet:
            print("Устанавливаю/исправляю зависимости: " + (", ".join(missing) if missing else "pip check"))
        command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
        for path in files:
            command.extend(["-r", str(path)])
        result = subprocess.run(command, cwd=ROOT, check=False)
        if result.returncode:
            return result.returncode
        missing_after = missing_requirements(files)
        if missing_after:
            print("Не удалось установить: " + ", ".join(missing_after), file=sys.stderr)
            return 1
    MARKER.parent.mkdir(parents=True, exist_ok=True)
    MARKER.write_text(json.dumps({
        "fingerprint": current_fingerprint,
        "python": sys.version.split()[0],
        "requirements": [p.relative_to(ROOT).as_posix() for p in files],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.quiet:
        print("Окружение OMNIMESH готово.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
