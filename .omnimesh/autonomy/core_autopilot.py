"""Self-improvement rounds for the REAL OMNIMESH Core (used by scripts/auto_train.py, step `self_improve`).

Pure python - it only launches training/omnim_core/train.py as a subprocess and reads its
`*.history.csv`, so it needs no PyTorch itself.

Loop per round:
  1. read the history of the last training stage -> diagnose (plateau / overfit / underfit / diverged)
  2. propose hypotheses (changes of train.py flags) for that diagnosis, skipping ones already tried
  3. run a CONTROL (same budget, no change) and one trial per hypothesis, all starting from the same checkpoint
  4. compare best *validation* IoU. A trial is accepted only if it beats the control by `min_delta`
  5. the winner (control or trial) becomes the new starting point; everything is written to
     <workdir>/autopilot/ledger.jsonl (shown live in the dashboard) and state.json (resumable)

Safety rules inherited from the project: the untouched test split is NEVER used here; decisions use
validation only. Result: <final>/self_improved.pt. Production approval stays a human step.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import time
from pathlib import Path
from typing import Callable


def read_history(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        rows = []
        for r in csv.DictReader(fh):
            def f(k):
                try:
                    return float(r.get(k))
                except (TypeError, ValueError):
                    return None
            rows.append({"epoch": int(f("epoch") or 0), "train_loss": f("train_loss"), "val_loss": f("validation_loss"),
                         "val_iou": f("validation_iou"), "lr": f("learning_rate")})
    return rows


def diagnose(rows: list[dict], window: int = 3, min_gain: float = 0.003) -> dict:
    ious = [r["val_iou"] for r in rows if r["val_iou"] is not None]
    out = {"epochs": len(rows), "best_iou": max(ious) if ious else None, "last_iou": ious[-1] if ious else None,
           "lr": rows[-1]["lr"] if rows else None, "plateau": False, "overfit": False, "underfit": False, "diverged": False}
    if not rows:
        return out
    if any(r[k] is not None and not math.isfinite(r[k]) for r in rows for k in ("train_loss", "val_loss", "val_iou")):
        out["diverged"] = True
        return out
    if len(ious) > window:
        out["plateau"] = (max(ious[-window:]) - max(ious[:-window])) < min_gain
    tl = [r["train_loss"] for r in rows if r["train_loss"] is not None]
    vl = [r["val_loss"] for r in rows if r["val_loss"] is not None]
    if len(tl) > window and len(vl) > window:
        out["overfit"] = tl[-1] < tl[-window - 1] and vl[-1] > vl[-window - 1] * 1.02
    out["underfit"] = bool(ious) and ious[-1] < 0.5 and not out["overfit"]
    return out


def propose(diag: dict, tried: set[str]) -> list[dict]:
    lr = diag.get("lr") or 2e-4
    c: list[dict] = []

    def add(key, kind, statement, why, args):
        if key not in tried:
            c.append({"key": key, "kind": kind, "statement": statement, "why": why, "args": args})

    if diag.get("diverged"):
        add("lr_div", "lr", "Обучение разошлось: снижение learning rate в 4 раза вернёт стабильность.", "NaN/inf в истории.", {"--lr": f"{lr / 4:.3g}"})
        return c
    if diag.get("overfit"):
        add("ema_hi", "ema", "Переобучение: более медленное EMA (0.9995) сгладит веса и поднимет val.", "val_loss растёт при падении train_loss.", {"--ema-decay": "0.9995"})
        add("lr_down", "lr", "Переобучение: уменьшение learning rate вдвое.", "val_loss растёт при падении train_loss.", {"--lr": f"{lr / 2:.3g}"})
    if diag.get("plateau"):
        add("lr_down", "lr", "Плато: уменьшение learning rate вдвое даст точную доводку.", "val IoU не растёт последние эпохи.", {"--lr": f"{lr / 2:.3g}"})
        add("dice_up", "loss", "Плато по IoU: больший вес Dice-потери напрямую оптимизирует пересечение.", "val IoU не растёт последние эпохи.", {"--occupancy-dice-weight": "1.0"})
        add("unfreeze", "backbone", "Плато: разморозка энкодера с малым LR позволит донастроить признаки.", "val IoU не растёт последние эпохи.", {"--no-freeze-backbone": None, "--backbone-lr-multiplier": "0.05"})
    if diag.get("underfit"):
        add("lr_up", "lr", "Недообучение: learning rate ×1.5 ускорит обучение.", "val IoU низкий и нет переобучения.", {"--lr": f"{lr * 1.5:.3g}"})
        add("unfreeze", "backbone", "Недообучение: разморозка энкодера увеличит ёмкость.", "val IoU низкий.", {"--no-freeze-backbone": None, "--backbone-lr-multiplier": "0.1"})
    if not c:
        add("dice_up", "loss", "Усиление Dice-потери (1.0) — прямой выигрыш по IoU.", "общая проверка.", {"--occupancy-dice-weight": "1.0"})
        add("lr_down", "lr", "Дополнительная доводка с learning rate ×0.5.", "общая проверка.", {"--lr": f"{lr / 2:.3g}"})
    return c


def decide(control_iou: float | None, trial_iou: float | None, min_delta: float = 0.003) -> str:
    if trial_iou is None or control_iou is None:
        return "inconclusive"
    gain = trial_iou - control_iou
    if gain >= min_delta:
        return "accepted"
    if gain <= -min_delta:
        return "rejected"
    return "inconclusive"


class CoreAutopilot:
    def __init__(self, train_script: Path, data: Path, workdir: Path, start_ckpt: Path, stage: str, backbone: str,
                 base_args: list, runner: Callable[[list], None], log: Callable[[str], None] = print):
        self.train_script, self.data = Path(train_script), Path(data)
        self.dir = Path(workdir) / "autopilot"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.stage, self.backbone, self.base_args = stage, backbone, list(base_args)
        self.run, self.log = runner, log
        self.state_path = self.dir / "state.json"
        self.ledger_path = self.dir / "ledger.jsonl"
        self.state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.is_file() else {}
        self.state.setdefault("tried", [])
        self.state.setdefault("n", 0)
        self.state.setdefault("current", str(start_ckpt))
        self.state.setdefault("current_iou", None)
        self.state.setdefault("applied", {})

    def _save(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.state_path)

    def _ledger(self, rec: dict):
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({**rec, "t": time.time()}, ensure_ascii=False) + "\n")

    def _train(self, name: str, init: Path, extra: dict, epochs: int, minutes: float, seed: int) -> tuple[Path, float | None]:
        out = self.dir / f"{name}.pt"
        for stale in (out, out.with_suffix(".history.csv"), out.with_name(out.stem + ".resume.pt")):
            if stale.exists():
                stale.unlink()
        cmd = ["python", str(self.train_script), "--data", self.data, "--output", out, "--epochs", epochs, "--stage", self.stage,
               "--seed", seed, "--image-backbone", self.backbone, "--amp", "auto", "--scheduler", "cosine",
               "--max-duration-minutes", minutes, "--resume-weights-only", init, *self.base_args]
        merged = dict(self.state["applied"])
        merged.update(extra)
        for k, v in merged.items():
            cmd.append(k)
            if v is not None:
                cmd.append(v)
        self.run(cmd)
        rows = read_history(out.with_suffix(".history.csv"))
        ious = [r["val_iou"] for r in rows if r["val_iou"] is not None]
        return out, (max(ious) if ious else None)

    def round(self, rows: list[dict], epochs: int = 4, minutes: float = 25.0, max_trials: int = 2) -> bool:
        """One self-improvement round. Returns True if the current checkpoint improved."""
        diag = diagnose(rows)
        self.log(f"[autopilot] диагноз: {diag}")
        cands = propose(diag, set(self.state["tried"]))[:max_trials]
        self.state["n"] += 1
        seed = 3000 + self.state["n"]
        cur = Path(self.state["current"])
        self._ledger({"id": f"C{self.state['n']}.0", "status": "testing", "kind": "control", "statement": "Контроль: тот же бюджет без изменений",
                      "why": json.dumps(diag, ensure_ascii=False), "step": self.state["n"]})
        ctl_ckpt, ctl_iou = self._train(f"control_r{self.state['n']}", cur, {}, epochs, minutes, seed)
        best_ckpt, best_iou, improved = ctl_ckpt, ctl_iou, False
        if ctl_iou is not None and (self.state["current_iou"] is None or ctl_iou > self.state["current_iou"]):
            improved = True
        self._ledger({"id": f"C{self.state['n']}.0", "status": "accepted" if improved else "inconclusive", "kind": "control",
                      "statement": "Контроль: тот же бюджет без изменений", "baseline": self.state["current_iou"], "variant": ctl_iou, "step": self.state["n"]})
        for i, cand in enumerate(cands, 1):
            hid = f"C{self.state['n']}.{i}"
            self.state["tried"].append(cand["key"])
            self._ledger({"id": hid, "status": "testing", "kind": cand["kind"], "statement": cand["statement"], "why": cand["why"], "args": cand["args"], "step": self.state["n"]})
            ckpt, iou = self._train(f"trial_{cand['key']}_r{self.state['n']}", cur, cand["args"], epochs, minutes, seed)
            verdict = decide(ctl_iou, iou)
            self._ledger({"id": hid, "status": verdict, "kind": cand["kind"], "statement": cand["statement"], "why": cand["why"], "args": cand["args"],
                          "baseline": ctl_iou, "variant": iou, "step": self.state["n"]})
            self.log(f"[autopilot] {hid} {cand['key']}: control {ctl_iou} vs trial {iou} -> {verdict}")
            if verdict == "accepted" and iou is not None and (best_iou is None or iou > best_iou):
                best_ckpt, best_iou, improved = ckpt, iou, True
                self.state["applied"].update(cand["args"])
        if improved:
            self.state["current"], self.state["current_iou"] = str(best_ckpt), best_iou
        self._save()
        return improved

    def finish(self, target: Path) -> Path:
        target = Path(target)
        shutil.copy2(self.state["current"], target)
        return target
