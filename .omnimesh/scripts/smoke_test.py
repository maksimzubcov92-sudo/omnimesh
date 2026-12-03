#!/usr/bin/env python3
"""Fast, offline integration checks for the OMNIMESH application wiring.

This does not train a model, download datasets, require Blender, or claim GPU
validation. It verifies the local API, dashboard event bridge, and entrypoints.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))


def run_command(args: list[str], *, expected=0, timeout=30) -> None:
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    if result.returncode != expected:
        raise RuntimeError(
            f"Команда завершилась с кодом {result.returncode}: {' '.join(args)}\n"
            f"STDOUT:\n{result.stdout[-3000:]}\nSTDERR:\n{result.stderr[-3000:]}"
        )
    print(f"PASS command: {' '.join(args[1:])}")


def check_api(temp_root: Path) -> None:
    os.environ["OMNIMESH_DATA_DIR"] = str(temp_root / "api-data")
    os.environ["OMNIMESH_DATABASE"] = str(temp_root / "api-data" / "smoke.sqlite3")
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200, health.text
        assert health.json().get("status") == "ok", health.text
        home = client.get("/")
        assert home.status_code == 200 and "OMNIMESH" in home.text
        core = client.get("/api/core")
        assert core.status_code == 200, core.text
        assert core.json().get("id") == "omnim-core"
    print("PASS FastAPI health, frontend root, Core status")


def check_dashboard(temp_root: Path) -> None:
    from autonomy.core_bridge import CoreBridge
    from autonomy.events import EventBus
    from autonomy.server import Hub, serve

    work = temp_root / "auto_run"
    runs = work / "runs" / "smoke"
    runs.mkdir(parents=True)
    (work / "state.json").write_text(json.dumps({"_pipeline": "user-assets-v1", "environment": {"done": True}}), encoding="utf-8")
    (work / "auto_train.log").write_text("[smoke] pipeline connected\n", encoding="utf-8")
    history = runs / "smoke.history.csv"
    with history.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["stage", "epoch", "train_loss", "validation_loss", "validation_iou", "learning_rate"])
        writer.writeheader()
        writer.writerow({"stage": "geometry_pretrain", "epoch": 1, "train_loss": 0.9, "validation_loss": 1.0, "validation_iou": 0.2, "learning_rate": 0.0002})

    bus = EventBus(temp_root / "events.jsonl")
    bridge = CoreBridge(work, bus)
    bridge.poll_once()
    kinds = {event["type"] for event in bus.backlog()}
    assert {"phase", "log", "core_metrics"}.issubset(kinds), kinds

    hub = Hub()
    hub.add("core", "Real Core", bus, None)
    server = serve(hub, "127.0.0.1", 0)
    port = server.server_address[1]
    try:
        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("GET", "/api/channels")
        response = connection.getresponse()
        payload = json.loads(response.read())
        assert response.status == 200 and payload[0]["name"] == "core", payload
        connection.close()

        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("GET", "/api/backlog?ch=core")
        response = connection.getresponse()
        backlog = json.loads(response.read())
        assert response.status == 200 and any(event["type"] == "core_metrics" for event in backlog)
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        bus.close()
    print("PASS CoreBridge -> EventBus -> dashboard HTTP")


def main() -> int:
    print("OMNIMESH offline smoke test (без GPU/Blender/downloads)")
    run_command([sys.executable, "scripts/user_auto_train.py", "--help"])
    run_command([sys.executable, "training/omnim_core/train.py", "--help"])
    run_command([sys.executable, "training/omnim_core/infer.py", "--help"])
    run_command([sys.executable, "-m", "autonomy", "--help"])
    run_command([sys.executable, "-m", "compileall", "-q", "autonomy", "backend", "scripts", "training/omnim_core"])
    with tempfile.TemporaryDirectory(prefix="omnimesh-smoke-") as temp:
        temp_root = Path(temp)
        check_api(temp_root)
        check_dashboard(temp_root)
    print("\nSMOKE TESTS PASSED. Это проверка проводки приложения, а не GPU-тренировка.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
