#!/usr/bin/env python3
"""Open the local Auto Train workspace; uploads and training are controlled in the browser."""
from __future__ import annotations

import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autonomy.autotrain_manager import AutoTrainManager  # noqa: E402
from autonomy.core_bridge import CoreBridge  # noqa: E402
from autonomy.events import EventBus  # noqa: E402
from autonomy.server import Hub, serve  # noqa: E402


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    workdir = ROOT / "auto_run"
    workdir.mkdir(parents=True, exist_ok=True)
    manager = AutoTrainManager(ROOT, workdir)
    bus = EventBus(workdir / "autonomy_events.jsonl")
    bus.core_live_ignore_before = time.time()
    hub = Hub()
    hub.add("core", "OMNIMESH Auto Train", bus, None, autotrain=manager)
    bridge = CoreBridge(workdir, bus, poll=1.0)
    bridge.poll_once()
    bridge.start()
    server = None
    last_error = None
    try:
        for port in range(8765, 8785):
            try:
                server = serve(hub, "127.0.0.1", port)
                break
            except OSError as exc:
                last_error = exc
        if server is None:
            raise RuntimeError(f"Не удалось открыть локальный порт Auto Train: {last_error}")
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        (workdir / "dashboard_url.txt").write_text(url + "\n", encoding="utf-8")
        try:
            webbrowser.open(url, new=2)
        except Exception as exc:  # noqa: BLE001
            print(f"Браузер не открылся автоматически: {exc}")
        print("OMNIMESH Auto Train открыт.")
        print("Добавь минимум 3 3D-модели на странице и нажми «Начать Auto Train».")
        print(f"Адрес: {url}")
        print("Это локальная страница на твоём компьютере. Окно можно закрыть Ctrl+C после завершения работы.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nAuto Train закрывается. Уже запущенный процесс обучения не отменяется автоматически.")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось открыть Auto Train: {type(exc).__name__}: {exc}")
        input("Нажми Enter, чтобы закрыть окно...")
        return 1
    finally:
        bridge.stop()
        if server:
            server.shutdown()
            server.server_close()
        bus.close()


if __name__ == "__main__":
    raise SystemExit(main())
