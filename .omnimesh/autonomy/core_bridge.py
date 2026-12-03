"""Live bridge from local uploaded-model training to the dashboard.

Pure file tailing - no PyTorch needed. It watches the work directory for:
  state.json                    pipeline steps -> 'phase'
  auto_train.log                log lines     -> 'log' (+ narration for step banners/errors)
  runs/**/*.history.csv         epoch metrics -> 'core_metrics'
  runs/**/summary.json          evaluation    -> 'core_eval'
  runs/encoder_ablation/encoder_ablation.json -> 'finding'
  autopilot/ledger.jsonl        self-improvement hypotheses (core_autopilot.py) -> 'hypothesis'
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from .events import EventBus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from omnimesh_protocol import PIPELINE_LABELS_RU, PIPELINE_STEPS, STATE_FORMAT  # noqa: E402

# The launcher and the dashboard must describe the same steps in the same
# order. Both read omnimesh_protocol, so a new step can never be silently
# skipped here (the previous hardcoded list missed "forge").
PIPELINE = list(PIPELINE_STEPS)
PIPELINE_RU = dict(PIPELINE_LABELS_RU)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class CoreBridge:
    def __init__(self, workdir: Path, bus: EventBus, poll=1.5):
        self.work = Path(workdir)
        self.bus = bus
        self.poll = poll
        self.stop_flag = threading.Event()
        self.seen_steps: dict = {}
        self.log_pos = 0
        self.hist_rows: dict = {}
        self.sent_files: set = set()
        self.ledger_n = 0
        self.thread = None
        self.epoch_counter = 0
        self.live_signature = None
        self.preview_signature = None
        self.last_gpu_poll = 0.0
        self.last_gpu_payload = None
        self.bus.core_live_state = {}
        self.bus.core_preview_path = None
        self.initial_phase_sent = False
        # Older state.json files had no format marker. We still show their log
        # banners so an in-progress legacy run is not invisible in the UI, while
        # never mixing those steps into the new user-assets pipeline payload.
        self.legacy_state: dict | None = None
        self.last_banner: str | None = None

    # --- one polling pass (also used directly by tests) -------------------------
    def poll_once(self):
        self._state()
        self._log()
        self._histories()
        self._summaries()
        self._ablation()
        self._ledger()
        self._training_live()
        self._gpu()

    def _state(self):
        p = self.work / "state.json"
        if p.is_file():
            try:
                st = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return
        else:
            st = {}
        # Do not mistake an older Objaverse pipeline state for the current
        # user-upload training session. The format marker is written by the
        # new one-click Auto Train controller before any work begins.
        if st.get("_pipeline") != STATE_FORMAT:
            self.legacy_state = st if any(step in st for step in PIPELINE) else None
            return
        self.legacy_state = None
        done = [s for s in PIPELINE if st.get(s, {}).get("done")]
        current = next((s for s in PIPELINE if not st.get(s, {}).get("done")), None)
        key = (tuple(done), current)
        if self.seen_steps.get("k") != key:
            self.seen_steps["k"] = key
            self.initial_phase_sent = True
            self.bus.emit("phase", {"core": True, "steps": [{"id": s, "label": PIPELINE_RU[s], "done": s in done,
                                                             "minutes": st.get(s, {}).get("minutes"), "current": s == current} for s in PIPELINE],
                                    "phase": current or "finished", "label": PIPELINE_RU.get(current, "Готово"), "gpu": st.get("gpu")})
            if current:
                self.bus.emit("narration", {"kind": "info", "text": f"Пайплайн Core: выполняется шаг «{PIPELINE_RU[current]}» (готово {len(done)} из {len(PIPELINE)})."})
            else:
                self.bus.emit("narration", {"kind": "surprise", "text": "Пайплайн Core завершён. Кандидат лежит в models/omnim_core/core_candidate.pt (до production — слепая оценка людьми)."})

    def _log(self):
        p = self.work / "auto_train.log"
        if not p.is_file():
            return
        size = p.stat().st_size
        if size < self.log_pos:
            self.log_pos = 0
            self.last_banner = None
        with p.open("rb") as fh:
            fh.seek(self.log_pos)
            chunk = fh.read()
            self.log_pos = fh.tell()
        for line in chunk.decode("utf-8", "replace").splitlines()[-200:]:
            line = line.rstrip()
            if not line:
                continue
            self.bus.emit("log", {"line": line[:400]})
            if "ОШИБКА" in line:
                self.bus.emit("narration", {"kind": "warning", "text": line[:300]})
            banner = re.search(r"=====\s*([A-Za-z0-9_.:-]+)\s*=====", line)
            if banner and self.legacy_state is not None:
                name = banner.group(1)
                if name != self.last_banner:
                    self.last_banner = name
                    self._emit_legacy_phase(name)

    def _emit_legacy_phase(self, name: str) -> None:
        state = self.legacy_state or {}
        steps = [{
            "id": step,
            "label": PIPELINE_RU[step],
            "done": bool(state.get(step, {}).get("done")),
            "minutes": state.get(step, {}).get("minutes"),
            "current": step == name,
        } for step in PIPELINE]
        self.bus.emit("phase", {
            "core": True,
            "steps": steps,
            "phase": name,
            "label": PIPELINE_RU.get(name, name),
            "gpu": state.get("gpu"),
        })

    def _histories(self):
        runs = self.work / "runs"
        if not runs.is_dir():
            return
        for f in sorted(runs.rglob("*.history.csv")):
            try:
                with f.open(encoding="utf-8-sig", newline="") as fh:
                    rows = list(csv.DictReader(fh))
            except OSError:
                continue
            key = str(f)
            done = self.hist_rows.get(key, 0)
            if len(rows) < done:
                done = 0
            for r in rows[done:]:
                self.epoch_counter += 1
                d = {"run": f.stem.replace(".history", ""), "stage": r.get("stage"), "epoch": int(float(r.get("epoch") or 0)),
                     "train_loss": _num(r.get("train_loss")), "val_loss": _num(r.get("validation_loss")),
                     "val_iou": _num(r.get("validation_iou")), "lr": _num(r.get("learning_rate"))}
                self.bus.emit("core_metrics", d, self.epoch_counter)
                if d["val_iou"] is not None:
                    self.bus.emit("narration", {"kind": "info", "text": f"{d['run']} · эпоха {d['epoch']}: val IoU {d['val_iou']:.3f}, loss {d['train_loss']:.4f} → {d['val_loss']:.4f}" if d["train_loss"] is not None and d["val_loss"] is not None else f"{d['run']} · эпоха {d['epoch']}: val IoU {d['val_iou']:.3f}"})
            self.hist_rows[key] = len(rows)

    def _summaries(self):
        runs = self.work / "runs"
        if not runs.is_dir():
            return
        for f in runs.rglob("summary.json"):
            key = (str(f), f.stat().st_mtime_ns)
            if key in self.sent_files:
                continue
            try:
                s = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                continue
            self.sent_files.add(key)
            self.bus.emit("core_eval", {"name": f.parent.name, "split": s.get("split"), "samples": s.get("test_samples"),
                                        "objects": s.get("test_objects"), "metrics": {k: v for k, v in (s.get("metrics_mean") or {}).items() if v is not None},
                                        "domains": s.get("domain_counts")})
            self.bus.emit("narration", {"kind": "insight", "text": f"Оценка «{f.parent.name}» ({s.get('split')}): объектов {s.get('test_objects')}."})

    def _ablation(self):
        f = self.work / "runs" / "encoder_ablation" / "encoder_ablation.json"
        if not f.is_file():
            return
        key = (str(f), f.stat().st_mtime_ns)
        if key in self.sent_files:
            return
        self.sent_files.add(key)
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            return
        self.bus.emit("finding", {"id": "ablation", "text": f"Сравнение энкодеров native vs DINOv2: рекомендация — {r.get('recommendation')}.", "evidence": {}})

    def _ledger(self):
        f = self.work / "autopilot" / "ledger.jsonl"
        if not f.is_file():
            return
        lines = f.read_text(encoding="utf-8").splitlines()
        for line in lines[self.ledger_n:]:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            self.bus.emit("hypothesis", rec, rec.get("step", 0))
            if rec.get("status") in ("accepted", "rejected", "inconclusive"):
                self.bus.emit("narration", {"kind": "insight" if rec["status"] == "accepted" else "info",
                                            "text": f"Autopilot {rec.get('id')}: {rec.get('statement', '')} → {rec['status']} (val IoU {rec.get('baseline')} → {rec.get('variant')})."})
        self.ledger_n = len(lines)

    def _training_live(self):
        runs = self.work / "runs"
        if not runs.is_dir():
            return
        candidates = list(runs.rglob("*.live.json"))
        ignore_before = float(getattr(self.bus, "core_live_ignore_before", 0.0) or 0.0)
        if ignore_before:
            fresh_candidates = []
            for path in candidates:
                try:
                    if path.stat().st_mtime >= ignore_before:
                        fresh_candidates.append(path)
                except OSError:
                    continue
            candidates = fresh_candidates
        if not candidates:
            return
        try:
            latest = max(candidates, key=lambda path: path.stat().st_mtime_ns)
            stat = latest.stat()
            signature = (str(latest), stat.st_mtime_ns, stat.st_size)
            if signature == self.live_signature:
                return
            payload = json.loads(latest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.live_signature = signature
        payload["run"] = latest.stem.replace(".live", "")
        self.bus.core_live_state = payload
        self.bus.emit("core_training", payload)

        raw_preview = payload.get("preview_file")
        if not raw_preview:
            had_preview = self.bus.core_preview_path is not None
            self.bus.core_preview_path = None
            self.preview_signature = None
            if had_preview:
                self.bus.emit("core_sample", {
                    "clear_preview": True, "sample_id": payload.get("sample_id"),
                    "stage": payload.get("stage"), "epoch": payload.get("epoch"),
                })
            return
        try:
            preview = Path(raw_preview).resolve()
            preview.relative_to(self.work.resolve())
            if preview.is_file():
                preview_stat = preview.stat()
                preview_sig = (str(preview), preview_stat.st_mtime_ns, preview_stat.st_size)
                self.bus.core_preview_path = preview
                if preview_sig != self.preview_signature:
                    self.preview_signature = preview_sig
                    self.bus.emit("core_sample", {
                        "sample_id": payload.get("sample_id"),
                        "view_count": payload.get("view_count"),
                        "stage": payload.get("stage"),
                        "epoch": payload.get("epoch"),
                        "preview_url": f"/api/core/preview?ch=core&v={preview_stat.st_mtime_ns}",
                    })
            else:
                self.bus.core_preview_path = None
                self.preview_signature = None
        except (OSError, ValueError):
            self.bus.core_preview_path = None
            self.preview_signature = None

    def _gpu(self):
        now = time.monotonic()
        if now - self.last_gpu_poll < 2.0:
            return
        self.last_gpu_poll = now
        if shutil.which("nvidia-smi") is None:
            payload = {"available": False, "reason": "nvidia-smi не найден"}
        else:
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=1.5, check=True,
                )
                row = next((line for line in result.stdout.splitlines() if line.strip()), "")
                parts = [part.strip() for part in row.split(",")]
                if len(parts) < 7:
                    raise ValueError("unexpected nvidia-smi output")
                def value(index):
                    try:
                        return float(parts[index])
                    except (TypeError, ValueError):
                        return None
                payload = {
                    "available": True, "name": parts[0], "utilization_pct": value(1),
                    "memory_used_mib": value(2), "memory_total_mib": value(3),
                    "temperature_c": value(4), "power_w": value(5), "power_limit_w": value(6),
                }
            except (OSError, subprocess.SubprocessError, ValueError, StopIteration) as exc:
                payload = {"available": False, "reason": f"не удалось прочитать nvidia-smi: {type(exc).__name__}"}
        if payload != self.last_gpu_payload:
            self.last_gpu_payload = payload
            self.bus.core_gpu_state = payload
            self.bus.emit("core_gpu", payload)

    # --- thread control ------------------------------------------------------------
    def start(self):
        def loop():
            while not self.stop_flag.is_set():
                try:
                    self.poll_once()
                except Exception as exc:  # noqa: BLE001
                    self.bus.emit("log", {"line": f"[bridge] {type(exc).__name__}: {exc}"})
                self.stop_flag.wait(self.poll)
        self.thread = threading.Thread(target=loop, daemon=True, name="core-bridge")
        self.thread.start()

    def stop(self):
        self.stop_flag.set()
