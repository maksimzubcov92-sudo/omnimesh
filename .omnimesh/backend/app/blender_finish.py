"""Optional Blender finishing stage. Disabled unless OMNIMESH_BLENDER_FINISH=1.

Never fatal: any problem returns (original_path, report_with_reason) so the website keeps working.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "training" / "omnim_core" / "blender_finish.py"


def find_blender() -> str | None:
    explicit = os.getenv("OMNIMESH_BLENDER", "").strip()
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("blender")
    if found:
        return found
    if sys.platform == "win32":
        matches = sorted(Path("C:/Program Files/Blender Foundation").glob("Blender*/blender.exe"))
        if matches:
            return str(matches[-1])
    for mac in ("/Applications/Blender.app/Contents/MacOS/Blender", "/usr/bin/blender", "/snap/bin/blender"):
        if Path(mac).is_file():
            return mac
    return None


def enabled() -> bool:
    return os.getenv("OMNIMESH_BLENDER_FINISH", "0").strip() == "1"


def finish_glb(source: Path, work_dir: Path, purpose: str | None = None) -> tuple[Path, dict]:
    if not enabled():
        return source, {"status": "disabled"}
    blender = find_blender()
    if not blender:
        return source, {"status": "skipped_blender_not_found"}
    work_dir.mkdir(parents=True, exist_ok=True)
    out, rep = work_dir / "blender_finished.glb", work_dir / "blender_finish_report.json"
    cmd = [blender, "-b", "--python", str(SCRIPT), "--", "--input", str(source), "--output", str(out),
           "--report", str(rep), "--purpose", purpose or os.getenv("OMNIMESH_BLENDER_PURPOSE", "web")]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=int(os.getenv("OMNIMESH_BLENDER_TIMEOUT_SECONDS", "300")))
    except Exception as exc:
        return source, {"status": f"skipped_{type(exc).__name__}"}
    if done.returncode != 0 or not rep.is_file():
        return source, {"status": f"failed_exit_{done.returncode}", "stderr_tail": done.stderr[-400:]}
    report = json.loads(rep.read_text(encoding="utf-8"))
    if report.get("verdict") != "ok" or not out.is_file():
        return source, {"status": f"rejected_{report.get('verdict')}", "report": report}
    return out, {"status": "applied", "report": report}
