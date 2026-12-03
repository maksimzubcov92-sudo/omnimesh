"""Start the live dashboard; real Core is the default, sandbox is opt-in."""
from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
import webbrowser
from pathlib import Path

from .core_bridge import CoreBridge
from .events import EventBus
from .server import Hub, serve

ROOT = Path(__file__).resolve().parents[1]
SPEEDS = {"max": 0.0, "fast": 0.01, "watch": 0.04, "slow": 0.12}


def build_hub(args):
    hub = Hub()
    agent = bridge = None
    if args.mode in ("sandbox", "both"):
        # Import the demo learner only when it is explicitly requested. The
        # real-Core dashboard should not initialize sandbox/ML code at startup.
        from .agent import Agent

        wd = Path(args.workdir)
        bus = EventBus(wd / "events.jsonl")
        agent = Agent(wd, bus, seed=args.seed, steps_per_cycle=args.steps_per_cycle, step_sleep=SPEEDS[args.speed],
                      max_cycles=args.max_cycles, fresh=args.fresh)
        hub.add("sandbox", "Лаборатория ИИ (самообучение)", bus, agent)
    if args.mode in ("core", "both"):
        cwd = Path(args.core_workdir)
        cbus = EventBus(cwd / "autonomy_events.jsonl" if cwd.exists() else None)
        bridge = CoreBridge(cwd, cbus)
        hub.add("core", "Реальная модель Core", cbus, None)
    return hub, agent, bridge


def main(argv=None):
    ap = argparse.ArgumentParser(description="OMNIMESH Autonomy: watch the AI learn in real time")
    ap.add_argument("--mode", choices=("sandbox", "core", "both"), default="core",
                    help="core = real training logs (default); sandbox/both = optional demo learner")
    ap.add_argument("--workdir", default=str(ROOT / "autonomy_runs" / "sandbox"), help="sandbox state, weights and event history")
    ap.add_argument("--core-workdir", default=str(ROOT / "auto_run"), help="auto_train.py work directory to watch")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps-per-cycle", type=int, default=150)
    ap.add_argument("--speed", choices=sorted(SPEEDS), default="watch", help="pacing so you can follow it: max/fast/watch/slow")
    ap.add_argument("--max-cycles", type=int, default=0, help="0 = run until stopped")
    ap.add_argument("--fresh", action="store_true", help="ignore saved state and start from scratch")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--headless", action="store_true", help="train without the web server (events still logged)")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    hub, agent, bridge = build_hub(args)
    srv = None
    if not args.headless:
        srv = serve(hub, args.host, args.port)
        url = f"http://{args.host}:{args.port}/"
        print(f"Дашборд: {url}   (Ctrl+C — остановить; состояние сохраняется, повторный запуск продолжит обучение)", flush=True)
        if not args.no_browser:
            threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    if bridge:
        bridge.start()
    if agent:
        agent.start()
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
    except Exception:  # noqa: BLE001
        pass
    while not stop.is_set():
        if agent and agent.thread and not agent.thread.is_alive() and not bridge:
            break
        time.sleep(0.5)
    if agent:
        agent.stop()
        agent.thread and agent.thread.join(timeout=20)
    if bridge:
        bridge.stop()
    if srv:
        srv.shutdown()
    print("Остановлено, состояние сохранено.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
