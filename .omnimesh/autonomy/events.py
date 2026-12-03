"""Event bus + persistent history shared by every data source and the dashboard.

Event = {"id", "t", "step", "type", "data"}. Types used by the dashboard:
  status, phase, metrics, eval, probe, sample, explore, finding, discovery,
  hypothesis, knowledge, narration, imagination, level, goal, checkpoint, log
"""
from __future__ import annotations

import base64
import json
import threading
import time
from collections import deque
from pathlib import Path

HEAVY = {"probe", "imagination"}
LIVE_ONLY = {"sample", "status", "core_gpu", "core_sample"}          # not written to disk


def b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


class EventBus:
    def __init__(self, path: Path | None = None, keep: int = 4000):
        self.path = Path(path) if path else None
        self.recent: deque = deque(maxlen=keep)
        self.cv = threading.Condition()
        # ids are monotonic across restarts (live-only events are not persisted, so file order alone is not enough);
        # a browser reconnecting with its old Last-Event-ID must never be ahead of the new server.
        self.next_id = int(time.time() * 1000)
        self.lock = threading.Lock()
        self.fh = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.is_file():
                self._load()
            self.fh = self.path.open("a", encoding="utf-8")

    def _load(self):
        last = 0
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                last = max(last, ev["id"])
        self.next_id = max(self.next_id, last + 1)

    def emit(self, type_: str, data: dict, step: int = 0) -> dict:
        with self.lock:
            ev = {"id": self.next_id, "t": round(time.time(), 3), "step": step, "type": type_, "data": data}
            self.next_id += 1
            if self.fh and type_ not in LIVE_ONLY:
                self.fh.write(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n")
                self.fh.flush()
        with self.cv:
            self.recent.append(ev)
            self.cv.notify_all()
        return ev

    def since(self, last_id: int, timeout: float = 15.0) -> list:
        with self.cv:
            if not any(e["id"] > last_id for e in self.recent):
                self.cv.wait(timeout)
            return [e for e in self.recent if e["id"] > last_id]

    def backlog(self, max_metrics: int = 1500, max_log: int = 5000, max_heavy: int = 70) -> list:
        """Compacted persisted history for a freshly opened dashboard."""
        if not self.path or not self.path.is_file():
            return list(self.recent)
        metrics, logs, heavy = [], [], []
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                t = ev["type"]
                (metrics if t == "metrics" else heavy if t in HEAVY else logs).append(ev)
        if len(metrics) > max_metrics:
            stride = len(metrics) / max_metrics
            metrics = [metrics[int(i * stride)] for i in range(max_metrics - 1)] + [metrics[-1]]
        out = metrics + logs[-max_log:]
        for kind in HEAVY:
            out += [e for e in heavy if e["type"] == kind][-max_heavy:]
        st = [e for e in self.recent if e["type"] == "status"]
        if st:
            out.append(st[-1])
        out.sort(key=lambda e: e["id"])
        return out

    def close(self):
        if self.fh:
            self.fh.close()
