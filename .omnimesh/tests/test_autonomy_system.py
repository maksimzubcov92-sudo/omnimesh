import csv
import json
import threading
import time
import urllib.request

import numpy as np

from autonomy.agent import Agent
from autonomy.core_autopilot import CoreAutopilot, decide, diagnose, propose, read_history
from autonomy.core_bridge import CoreBridge
from autonomy.events import EventBus
from autonomy.server import Hub, serve


def _run_agent(tmp_path, cycles, fresh=True):
    bus = EventBus(tmp_path / "events.jsonl")
    ag = Agent(tmp_path, bus, steps_per_cycle=25, max_cycles=cycles, fresh=fresh)
    ag.loop()
    return ag, bus


def test_agent_full_cycle_emits_everything_and_resumes(tmp_path):
    ag, bus = _run_agent(tmp_path, 3)
    types = {e["type"] for e in bus.recent}
    for t in ("phase", "metrics", "eval", "probe", "probe_static", "explore", "finding", "knowledge", "narration", "hypothesis",
              "imagination", "goal", "sample"):
        assert t in types, t
    phases = [e["data"]["phase"] for e in bus.recent if e["type"] == "phase"]
    assert phases[:3] == ["explore", "train", "evaluate"] and "experiment" in phases and "reflect" in phases
    # every hypothesis that reached a verdict carries a CI computed from data
    done = [e["data"] for e in bus.recent if e["type"] == "hypothesis" and e["data"]["status"] in ("accepted", "rejected", "inconclusive")]
    assert done and all(len(d["ci"]) == 2 and "mean_gain" in d for d in done)
    step, cycle = ag.net.step, ag.cycle
    bus.close()
    # resume continues, it does not restart
    bus2 = EventBus(tmp_path / "events.jsonl")
    ag2 = Agent(tmp_path, bus2, steps_per_cycle=25, max_cycles=cycle + 1, fresh=False)
    assert ag2.net.step == step and ag2.cycle == cycle and len(ag2.ledger) == len(ag.ledger)
    assert bus2.next_id > max(e["id"] for e in bus.recent)
    ag2.loop()
    assert ag2.cycle == cycle + 1 and ag2.net.step > step
    bus2.close()


def test_events_persist_but_live_only_do_not(tmp_path):
    ag, bus = _run_agent(tmp_path, 1)
    bus.close()
    saved = [json.loads(l)["type"] for l in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "sample" not in saved and "status" not in saved and "eval" in saved
    b2 = EventBus(tmp_path / "events.jsonl")
    back = b2.backlog(max_metrics=5)
    assert sum(e["type"] == "metrics" for e in back) <= 5


def test_rollback_guard_restores_previous_state(tmp_path):
    bus = EventBus()
    ag = Agent(tmp_path, bus, steps_per_cycle=10, fresh=True)
    ag.eval_hist.append({"macro": 0.9, "step": 1})
    h = {"id": "H1", "kind": "lr", "statement": "x", "variant": {"lr_mult": 0.01}}
    old_lr = ag.net.hp.lr
    ag.integrate([h])
    assert ag.net.hp.lr < old_lr and ag.pending
    ag.guard(0.5)                       # self-assessment collapsed -> must roll back
    assert ag.net.hp.lr == old_lr
    assert any(e["data"].get("status") == "rolled_back" for e in bus.recent if e["type"] == "hypothesis")


def test_server_sse_and_control(tmp_path):
    bus = EventBus()
    ag = Agent(tmp_path, bus, steps_per_cycle=10, fresh=True)
    hub = Hub()
    hub.add("sandbox", "t", bus, ag)
    srv = serve(hub, "127.0.0.1", 0)
    port = srv.server_address[1]
    try:
        base = f"http://127.0.0.1:{port}"
        assert b"OMNIMESH" in urllib.request.urlopen(base + "/").read()
        assert json.load(urllib.request.urlopen(base + "/api/channels"))[0]["controllable"] is True
        req = urllib.request.Request(base + "/api/control?ch=sandbox", data=b'{"cmd":"pause"}', method="POST")
        assert json.load(urllib.request.urlopen(req))["ok"] and not ag.run.is_set()
        bus.emit("narration", {"kind": "info", "text": "hello"}, 1)
        resp = urllib.request.urlopen(base + "/events?ch=sandbox&last=0", timeout=5)
        line = b""
        while b"data:" not in line:
            line = resp.readline()
        assert json.loads(line.split(b"data:", 1)[1])["type"] in ("status", "narration")
        resp.close()
    finally:
        srv.shutdown()


def test_core_bridge_reads_real_file_formats(tmp_path):
    (tmp_path / "runs" / "final").mkdir(parents=True)
    (tmp_path / "state.json").write_text(json.dumps({"environment": {"done": True, "minutes": 1.0}, "gpu": {"name": "X", "memory_gib": 24}}))
    (tmp_path / "auto_train.log").write_text("[10:00:00] ===== dino_preflight =====\n[10:00:01] ОШИБКА на шаге 'x': boom\n", encoding="utf-8")
    with (tmp_path / "runs" / "final" / "stage_a.history.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["stage", "epoch", "train_loss", "validation_loss", "validation_iou", "learning_rate", "backbone_learning_rate"])
        w.writeheader()
        w.writerow({"stage": "geometry_pretrain", "epoch": 1, "train_loss": 0.9, "validation_loss": 1.0, "validation_iou": 0.31, "learning_rate": 2e-4, "backbone_learning_rate": 0})
    (tmp_path / "runs" / "untouched_test_once").mkdir()
    (tmp_path / "runs" / "untouched_test_once" / "summary.json").write_text(json.dumps({"split": "test", "test_objects": 120, "metrics_mean": {"occupancy_iou": 0.5, "x": None}}))
    bus = EventBus()
    br = CoreBridge(tmp_path, bus)
    br.poll_once()
    br.poll_once()                      # idempotent: nothing is emitted twice
    ev = list(bus.recent)
    assert sum(e["type"] == "core_metrics" for e in ev) == 1
    m = next(e for e in ev if e["type"] == "core_metrics")["data"]
    assert m["val_iou"] == 0.31 and m["stage"] == "geometry_pretrain"
    ph = next(e for e in ev if e["type"] == "phase")["data"]
    assert ph["core"] and ph["phase"] == "dino_preflight" and ph["steps"][0]["done"]
    assert next(e for e in ev if e["type"] == "core_eval")["data"]["metrics"] == {"occupancy_iou": 0.5}
    assert any(e["type"] == "narration" and e["data"]["kind"] == "warning" for e in ev)
    # appended rows and log lines arrive incrementally
    with (tmp_path / "runs" / "final" / "stage_a.history.csv").open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(["geometry_pretrain", 2, 0.8, 0.9, 0.4, 2e-4, 0])
    br.poll_once()
    assert sum(e["type"] == "core_metrics" for e in bus.recent) == 2


def test_autopilot_diagnosis_and_decision_rules():
    rows = [{"epoch": i, "train_loss": 1 - i * .01, "val_loss": 1.0 + i * .02, "val_iou": 0.5, "lr": 2e-4} for i in range(8)]
    d = diagnose(rows)
    assert d["plateau"] and d["overfit"]
    assert {c["key"] for c in propose(d, set())} >= {"ema_hi", "lr_down"}
    assert diagnose([{"epoch": 1, "train_loss": float("nan"), "val_loss": 1, "val_iou": 0.1, "lr": 1e-4}])["diverged"]
    assert decide(0.50, 0.51) == "accepted" and decide(0.50, 0.49) == "rejected" and decide(0.50, 0.501) == "inconclusive"
    assert decide(None, 0.5) == "inconclusive"


def test_autopilot_round_with_fake_trainer(tmp_path):
    start = tmp_path / "start.pt"
    start.write_bytes(b"ckpt")
    seen = []

    def fake_train(cmd):
        cmd = [str(c) for c in cmd]
        out = cmd[cmd.index("--output") + 1]
        seen.append(cmd)
        gain = 0.03 if "--occupancy-dice-weight" in cmd else 0.0     # only the dice variant truly helps
        from pathlib import Path
        Path(out).write_bytes(b"x")
        with Path(out).with_suffix(".history.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["stage", "epoch", "train_loss", "validation_loss", "validation_iou", "learning_rate", "backbone_learning_rate"])
            w.writerow(["pbr_refine", 1, .5, .5, 0.60 + gain, 1e-4, 0])

    rows = [{"epoch": i, "train_loss": .5, "val_loss": .5, "val_iou": 0.6, "lr": 2e-4} for i in range(8)]   # plateau
    ap = CoreAutopilot("train.py", tmp_path / "data", tmp_path, start, "pbr_refine", "native", ["--batch-size", 2], fake_train, lambda *_: None)
    assert ap.round(rows, epochs=2, minutes=1, max_trials=3) is True
    assert "--resume-weights-only" in seen[0] and str(start) in seen[0]       # every run starts from the same checkpoint
    assert not any("test" in c for c in seen[0] if isinstance(c, str) and c.startswith("--split"))
    led = [json.loads(l) for l in (tmp_path / "autopilot" / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    verdicts = {r["id"]: r["status"] for r in led if r["status"] != "testing"}
    assert verdicts["C1.0"] == "accepted" and "accepted" in verdicts.values() and "inconclusive" in verdicts.values()
    assert ap.state["applied"].get("--occupancy-dice-weight") == "1.0"
    assert ap.state["current_iou"] == 0.63
    # tried hypotheses are never re-tested after a restart
    ap2 = CoreAutopilot("train.py", tmp_path / "data", tmp_path, start, "pbr_refine", "native", [], fake_train, lambda *_: None)
    assert {c["key"] for c in propose(diagnose(rows), set(ap2.state["tried"]))}.isdisjoint(ap2.state["tried"])
    assert ap2.finish(tmp_path / "best.pt").read_bytes() == b"x"


def test_core_bridge_ignores_stale_live_status_until_new_run_updates_it(tmp_path):
    runs = tmp_path / "runs" / "final"
    runs.mkdir(parents=True)
    live = runs / "stage_a.live.json"
    preview = runs / "stage_a_live_view.jpg"
    preview.write_bytes(b"not-a-real-jpeg-but-a-file-fixture")
    live.write_text(json.dumps({
        "status": "training", "stage": "geometry_pretrain", "epoch": 2,
        "sample_id": "fixture-object", "view_count": 1, "preview_file": str(preview),
    }), encoding="utf-8")
    bus = EventBus()
    bus.core_live_ignore_before = time.time() + 0.15
    bridge = CoreBridge(tmp_path, bus)
    bridge.poll_once()
    assert not any(event["type"] == "core_training" for event in bus.recent)
    time.sleep(0.2)
    live.touch()
    bridge.poll_once()
    assert any(event["type"] == "core_training" for event in bus.recent)
    assert any(event["type"] == "core_sample" for event in bus.recent)
    assert bus.core_live_state["sample_id"] == "fixture-object"
    assert bus.core_preview_path == preview
    # When a new stage has not generated its first preview yet, do not keep
    # showing the previous stage's image as if it were the current input.
    live.write_text(json.dumps({"status": "training", "stage": "pbr_refine", "epoch": 1, "preview_file": None}), encoding="utf-8")
    time.sleep(0.01)
    bridge.poll_once()
    assert bus.core_preview_path is None
    clear_events = [event for event in bus.recent if event["type"] == "core_sample" and event["data"].get("clear_preview")]
    assert clear_events


def test_core_live_and_preview_http_endpoints(tmp_path):
    bus = EventBus()
    preview = tmp_path / "sample.jpg"
    preview.write_bytes(b"preview-bytes")
    bus.core_live_state = {"status": "training", "epoch": 3}
    bus.core_gpu_state = {"available": True, "utilization_pct": 92}
    bus.core_preview_path = preview
    hub = Hub()
    hub.add("core", "Real Core", bus, None)
    srv = serve(hub, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        state = json.load(urllib.request.urlopen(base + "/api/core/live?ch=core", timeout=3))
        assert state["training"]["epoch"] == 3
        assert state["gpu"]["utilization_pct"] == 92
        assert state["preview_available"] is True
        assert urllib.request.urlopen(base + "/api/core/preview?ch=core", timeout=3).read() == b"preview-bytes"
    finally:
        srv.shutdown()
        srv.server_close()
        bus.close()
