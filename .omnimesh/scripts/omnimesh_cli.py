#!/usr/bin/env python3
"""`omnimesh` command: one entry point for setup, data generation and training.

    omnimesh setup                 CUDA PyTorch + Blender 4.x + dependencies (idempotent)
    omnimesh doctor                environment report
    omnimesh forge --count 500     generate licence-free procedural 3D assets
    omnimesh selftest              generate + render + build a tiny dataset to prove the whole chain
    omnimesh train --quality standard --epochs 80
    omnimesh install-shim          create the `omnimesh` command inside this virtual environment
"""
from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
OMNI = ROOT / "training" / "omnim_core"


def run(*command) -> int:
    return subprocess.run([str(c) for c in command], cwd=ROOT, check=False).returncode


def install_shim() -> int:
    scripts_dir = Path(sys.executable).resolve().parent
    target = SCRIPTS / "omnimesh_cli.py"
    if os.name == "nt":
        shim = scripts_dir / "omnimesh.cmd"
        shim.write_text(f'@echo off\r\n"{sys.executable}" "{target}" %*\r\n', encoding="utf-8")
    else:
        shim = scripts_dir / "omnimesh"
        shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{target}" "$@"\n', encoding="utf-8")
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Команда установлена: {shim}  (в активированном .venv: omnimesh --help)")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    parser = argparse.ArgumentParser(prog="omnimesh", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("setup", help="install CUDA PyTorch, Blender 4.x and Python dependencies")
    p.add_argument("--no-blender", action="store_true")
    p.add_argument("--no-torch", action="store_true")
    sub.add_parser("doctor", help="environment report")
    sub.add_parser("install-shim", help="create the `omnimesh` command in this environment")
    f = sub.add_parser("forge", help="generate procedural assets (no downloads, no licences)")
    f.add_argument("--count", type=int, default=200)
    f.add_argument("--seed", type=int, default=1)
    f.add_argument("--resolution", type=int, default=112)
    f.add_argument("--categories", nargs="*")
    sub.add_parser("selftest", help="end-to-end smoke test: Forge -> Blender photo render -> NPZ dataset")
    t = sub.add_parser("train", help="run the full Auto Train pipeline headless")
    t.add_argument("--quality", choices=("draft", "standard", "high"), default="standard")
    t.add_argument("--epochs", type=int, default=80)
    t.add_argument("--synthetic", type=int, default=None, help="override the Forge object count of the preset")
    args, extra = parser.parse_known_args(argv)

    if args.cmd == "install-shim":
        return install_shim()
    if args.cmd == "doctor":
        return run(sys.executable, SCRIPTS / "doctor.py")
    if args.cmd == "setup":
        code = run(sys.executable, SCRIPTS / "ensure_deps.py", "requirements.txt", "training/requirements.txt")
        if code:
            return code
        if not args.no_torch:
            code = run(sys.executable, SCRIPTS / "ensure_torch.py")
            if code:
                return code
        if not args.no_blender:
            code = run(sys.executable, SCRIPTS / "ensure_blender.py")
            if code:
                return code
        install_shim()
        return run(sys.executable, SCRIPTS / "doctor.py")
    if args.cmd == "forge":
        command = [sys.executable, OMNI / "forge" / "generate.py", "--assets-root", ROOT / "data" / "user_assets",
                   "--count", args.count, "--seed", args.seed, "--resolution", args.resolution]
        if args.categories:
            command += ["--categories", *args.categories]
        return run(*command)
    if args.cmd == "selftest":
        return run(sys.executable, SCRIPTS / "pipeline_selftest.py", *extra)
    if args.cmd == "train":
        command = [sys.executable, SCRIPTS / "user_auto_train.py", "--epochs", args.epochs, "--quality", args.quality]
        if args.synthetic is not None:
            command += ["--synthetic", args.synthetic]
        return run(*command)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
