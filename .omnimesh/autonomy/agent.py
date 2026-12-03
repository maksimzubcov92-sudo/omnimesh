"""The autonomous learning loop.

Cycle:  EXPLORE -> TRAIN -> EVALUATE -> ANALYZE -> HYPOTHESIZE -> EXPERIMENT -> INTEGRATE -> REFLECT
No human input is needed: the agent chooses its data (curiosity), trains, measures itself, finds its
own failure modes, forms and tests hypotheses, keeps what helps, rolls back what hurts, sets
itself harder goals (curriculum) and checkpoints so it can resume after a crash.
Everything it says in the narration is generated from numbers it actually measured.
"""
from __future__ import annotations

import copy
import json
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import analysis as A
from . import hypotheses as H
from . import world as W
from .events import EventBus, b64
from .explorer import Explorer
from .learner import HParams, Learner

PHASES = ["explore", "train", "evaluate", "analyze", "hypothesize", "experiment", "integrate", "reflect"]
PHASE_RU = {"explore": "Исследование данных", "train": "Обучение", "evaluate": "Самооценка", "analyze": "Анализ ошибок",
            "hypothesize": "Формирование гипотез", "experiment": "Проверка гипотез", "integrate": "Внедрение", "reflect": "Рефлексия"}
GOAL_IOU = {1: 0.93, 2: 0.91, 3: 0.88, 4: 0.84, 5: 0.82}
MODE_RU = {"misclassified": "путает класс", "bloat": "раздувает объём", "shrink": "занижает объём",
           "thin_parts": "теряет тонкие части", "hidden_back": "ошибается на скрытой стороне", "diffuse": "размытая ошибка"}


class Agent:
    def __init__(self, workdir, bus: EventBus, seed=0, steps_per_cycle=150, step_sleep=0.0, max_cycles=0, fresh=False):
        self.dir = Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.bus = bus
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.steps_per_cycle = steps_per_cycle
        self.step_sleep = step_sleep
        self.max_cycles = max_cycles
        self.net = Learner(seed=seed)
        self.explorer = Explorer(seed)
        self.meta = H.MetaBandit()
        self.level_idx = 0
        self.cycle = 0
        self.ledger: list = []
        self.tried: set = set()
        self.discoveries: dict = {}
        self.findings_seen: set = set()
        self._last_find: dict = {}
        self.eval_hist: list = []          # {step, macro, acc, unseen, competence}
        self.cat_hist: dict = {}
        self.goal_streak = 0
        self.pending = None                # rollback guard
        self.best = {"macro": 0.0}
        self.knowledge_prev = None
        self.knowledge_old: list = []
        self.counters = {"hyp": 0, "find": 0, "exp": 0}
        self.run = threading.Event()
        self.run.set()
        self.stop_flag = threading.Event()
        self.once = threading.Event()
        self.user_probe = None
        self.phase = "idle"
        self.sps = 0.0
        self._last_sample = 0.0
        self._last_status = 0.0
        self.test_last = None
        self.thread = None
        if not fresh and (self.dir / "agent_state.json").is_file():
            self._load()
        self.explorer.sync(self.level["cats"], self.level["yaw"])
        self._build_sets()

    # ------------------------------------------------------------------ helpers
    @property
    def level(self):
        return W.LEVELS[self.level_idx]

    def say(self, kind, text, **refs):
        self.bus.emit("narration", {"kind": kind, "text": text, **refs}, self.net.step)

    def set_phase(self, p, detail=""):
        self.phase = p
        self.bus.emit("phase", {"phase": p, "label": PHASE_RU.get(p, p), "detail": detail, "cycle": self.cycle,
                                "level": self.level["id"]}, self.net.step)

    def wait_ok(self):
        while not self.run.is_set() and not self.stop_flag.is_set():
            self.run.wait(0.2)
        return not self.stop_flag.is_set()

    def _build_sets(self):
        lv = self.level
        self.cats_unlocked = list(lv["cats"])
        self.cats_locked = [c for c in W.CATEGORIES if c not in lv["cats"]]
        self.unseen = self.cats_locked + [W.HELDOUT]
        rng = np.random.default_rng(1000 + self.level_idx)
        specs = []
        for c in W.ALL_SHAPES:
            for i in range(20):
                specs.append(W.random_spec(rng, c, i % 2, lv["yaw"] and i % 4 < 3))
        self.val = W.make_batch(specs, rng)
        rng = np.random.default_rng(3000 + self.level_idx)
        self.probe_data = W.make_batch([W.random_spec(rng, W.ALL_SHAPES[i % len(W.ALL_SHAPES)], None, lv["yaw"]) for i in range(1800)], rng)
        rng = np.random.default_rng(5000)
        self.test = W.make_batch([W.random_spec(rng, c, None, True) for c in W.ALL_SHAPES for _ in range(24)], rng)
        rng = np.random.default_rng(777)
        pspecs = []
        for i, c in enumerate(W.ALL_SHAPES):
            sp = W.random_spec(rng, c, 1, False)
            sp.yaw = 0.55 if i % 2 else 0.0
            pspecs.append(sp)
        self.probe_batch = W.make_batch(pspecs, rng)
        self.probe_specs = pspecs

    # ------------------------------------------------------------------ persistence
    def save(self):
        self.net.save(self.dir / "weights.npz")
        st = {"cycle": self.cycle, "level_idx": self.level_idx, "hidden": list(self.net.hidden), "hp": self.net.hp.to_dict(),
              "explorer": self.explorer.state(), "meta": self.meta.state(), "ledger": self.ledger, "tried": sorted(self.tried),
              "discoveries": self.discoveries, "eval_hist": self.eval_hist[-400:], "goal_streak": self.goal_streak,
              "best": self.best, "counters": self.counters, "findings_seen": sorted(self.findings_seen),
              "knowledge_old": self.knowledge_old[-12:], "cat_hist": {k: v[-400:] for k, v in self.cat_hist.items()}}
        tmp = self.dir / "agent_state.tmp"
        tmp.write_text(json.dumps(st), encoding="utf-8")
        tmp.replace(self.dir / "agent_state.json")

    def _load(self):
        st = json.loads((self.dir / "agent_state.json").read_text(encoding="utf-8"))
        self.net = Learner(hidden=tuple(st["hidden"]), seed=self.seed)
        self.net.load(self.dir / "weights.npz")
        self.net.hp = HParams(**st["hp"])
        self.cycle, self.level_idx = st["cycle"], st["level_idx"]
        self.explorer.load(st["explorer"])
        self.meta.load(st["meta"])
        self.ledger, self.tried = st["ledger"], set(st["tried"])
        self.discoveries, self.eval_hist = st["discoveries"], st["eval_hist"]
        self.goal_streak, self.best, self.counters = st["goal_streak"], st["best"], st["counters"]
        self.findings_seen = set(st.get("findings_seen", []))
        self.knowledge_old = st.get("knowledge_old", [])
        self.cat_hist = st.get("cat_hist", {})
        self.resumed = True

    # ------------------------------------------------------------------ training
    def _noise(self):
        return self.level["noise"]

    def train_steps(self, n, emit=True, net=None, explorer=None, seed=None, observe=True):
        net = net or self.net
        ex = explorer or self.explorer
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        if seed is not None:
            ex = copy.deepcopy(ex)
            ex.rng = np.random.default_rng(seed + 1)
        acc_s = {"loss": 0, "bce": 0, "dice": 0, "cls": 0, "sil": 0, "acc": 0, "iou": 0, "gn": 0}
        cnt = 0
        t0 = time.time()
        for _ in range(n):
            if emit and not self.wait_ok():
                break
            specs, mask = ex.sample(net.hp.batch, self.level["yaw"], tuple(self.cats_locked))
            batch = W.make_batch(specs, rng, self._noise(), mask)
            st = net.train_step(batch, rng)
            lab = st["labeled"] > 0
            iou = st["iou_each"]
            if observe:
                for sp, io, lb in zip(specs, iou, lab):
                    if lb:
                        ex.observe(sp.arm, io, net.step)
            for k, v in (("loss", st["loss"]), ("bce", st["bce"]), ("dice", st["dice"]), ("cls", st["cls"]), ("sil", st["sil"]),
                         ("acc", st["acc"]), ("iou", float(iou[lab].mean()) if lab.any() else 0.0), ("gn", st["grad_norm"])):
                acc_s[k] += v
            cnt += 1
            if emit:
                if cnt % 5 == 0:
                    self.sps = cnt / max(time.time() - t0, 1e-6)
                    self.bus.emit("metrics", {k: round(v / cnt, 5) for k, v in acc_s.items()} | {
                        "lr": net.hp.lr * net.lr_mult, "sps": round(self.sps, 1), "level": self.level["id"]}, net.step)
                    acc_s = {k: 0 for k in acc_s}
                    cnt, t0 = 0, time.time()
                now = time.time()
                if now - self._last_sample > 0.45:
                    self._last_sample = now
                    self.emit_live(batch, 0)
                    if now - self._last_status > 2.0:
                        self._last_status = now
                        self.bus.emit("status", self.status(), net.step)
                if self.step_sleep:
                    time.sleep(self.step_sleep)
        return

    def _grid_payload(self, net, batch, i):
        p, prob, _ = net.predict(batch.x[i:i + 1])
        return p[0], prob[0]

    def emit_live(self, batch, i, kind="sample", extra=None):
        net = self.net
        p, prob = self._grid_payload(net, batch, i)
        sal_c, sal_g = net.saliency(batch.x[i])
        sp = batch.specs[i]
        order = np.argsort(-prob)[:3]
        data = {"cat": sp.cat, "cat_ru": W.CATEGORY_RU[sp.cat], "size": round(sp.size, 2), "yaw": round(sp.yaw, 2),
                "views": b64(W.to_u8(batch.views[i].clip(0, 1))), "gt": b64(W.to_u8(batch.occ[i])), "pred": b64(W.to_u8(p)),
                "sal": b64(W.to_u8(np.concatenate([sal_c, sal_g]))), "top": [[W.CATEGORIES[j], round(float(prob[j]), 3)] for j in order],
                "probs": [round(float(x), 3) for x in prob], "iou": round(float(W.voxel_iou(p[None], batch.occ[i:i + 1])[0]), 3),
                "labeled": bool(batch.labeled[i]), "arm": list(map(str, sp.arm))}
        if extra:
            data.update(extra)
        self.bus.emit(kind, data, net.step)

    # ------------------------------------------------------------------ evaluation & knowledge
    def evaluate(self):
        res = A.evaluate(self.net, self.val)
        pc = A.per_category(res, W.ALL_SHAPES)
        unl = [c for c in self.cats_unlocked]
        macro = float(np.mean([pc[c]["iou"] for c in unl]))
        acc = float(np.mean([pc[c]["acc"] for c in unl]))
        un_iou = float(np.mean([pc[c]["iou"] for c in self.unseen]))
        m = np.isin(res["cats"], unl)
        e = A.ece(res["prob"][m], res["y"][m])
        comp = 0.55 * macro + 0.25 * acc + 0.10 * (1 - e) + 0.10 * un_iou
        dev = (self.level_idx + comp) / len(W.LEVELS)
        return res, pc, {"macro": macro, "acc": acc, "unseen": un_iou, "ece": e, "competence": comp, "development": dev}

    def emit_eval(self, res, pc, s):
        conf = A.confusion(res, W.ALL_SHAPES)
        self.bus.emit("eval", {
            "macro_iou": round(s["macro"], 4), "acc": round(s["acc"], 4), "unseen_iou": round(s["unseen"], 4), "ece": round(s["ece"], 4),
            "competence": round(s["competence"], 4), "development": round(s["development"], 4), "level": self.level["id"],
            "per_cat": {c: {"iou": round(v["iou"], 4), "acc": None if v["acc"] is None else round(v["acc"], 4),
                            "locked": c in self.unseen} for c, v in pc.items()},
            "confusion": conf.tolist(), "conf_labels": W.ALL_SHAPES, "cycle": self.cycle}, self.net.step)
        self.eval_hist.append({"step": self.net.step, **{k: round(v, 4) for k, v in s.items()}, "level": self.level["id"]})
        for c, v in pc.items():
            self.cat_hist.setdefault(c, []).append([self.net.step, round(v["iou"], 4)])

    def emit_probe_static(self):
        self.bus.emit("probe_static", {"items": [{"cat": sp.cat, "yaw": sp.yaw, "gt": b64(W.to_u8(self.probe_batch.occ[i])),
                                                  "views": b64(W.to_u8(self.probe_batch.views[i].clip(0, 1)))}
                                                 for i, sp in enumerate(self.probe_specs)]}, self.net.step)

    def emit_probes(self):
        p, prob, _ = self.net.predict(self.probe_batch.x)
        iou = W.voxel_iou(p, self.probe_batch.occ)
        items = []
        for i, sp in enumerate(self.probe_specs):
            items.append({"cat": sp.cat, "pred": b64(W.to_u8(p[i])), "iou": round(float(iou[i]), 3),
                          "top": [W.CATEGORIES[j] for j in np.argsort(-prob[i])[:2]], "conf": round(float(prob[i].max()), 3)})
        self.bus.emit("probe", {"items": items}, self.net.step)

    def emit_imagination(self, res):
        protos, grids = {}, {}
        for c in self.cats_unlocked:
            m = res["cats"] == c
            if m.any():
                protos[c] = res["h2"][m].mean(0)
        P = self.net.P
        for c, h in protos.items():
            grids[c] = b64(W.to_u8(1 / (1 + np.exp(-(h @ P["Wo"] + P["bo"])))))
        dream = []
        names = list(protos)
        if len(names) >= 2:
            a, b = self.rng.choice(len(names), 2, replace=False)
            for t in np.linspace(0, 1, 7):
                h = (1 - t) * protos[names[a]] + t * protos[names[b]]
                dream.append(b64(W.to_u8(1 / (1 + np.exp(-(h @ P["Wo"] + P["bo"]))))))
            self.bus.emit("imagination", {"protos": grids, "dream": dream, "from": names[a], "to": names[b]}, self.net.step)
        else:
            self.bus.emit("imagination", {"protos": grids, "dream": [], "from": None, "to": None}, self.net.step)

    def update_knowledge(self, res, pc, s):
        def state(v):
            if v["acc"] is None:
                return "unseen"
            return "mastered" if v["iou"] > 0.85 and v["acc"] > 0.92 else "proficient" if v["iou"] > 0.7 else "learning"
        cur = {c: {"iou": v["iou"], "acc": v["acc"], "state": state(v) if c in self.cats_unlocked else "unseen"} for c, v in pc.items()}
        # linear probes on held-out half of validation embeddings
        Aat, names = A.attributes(self.probe_data)
        h = A.evaluate(self.net, self.probe_data)["h2"]          # 1800 objects, 2/3 fit the probe, 1/3 held out
        cats_arr = np.array([sp.cat for sp in self.probe_data.specs])
        probes = A.probe_attributes(h, Aat, cats_arr, self.cats_unlocked, names)
        probes = {k: v for k, v in probes.items() if v is not None}
        prev = self.knowledge_prev
        deltas = []
        if prev:
            for c, v in cur.items():
                d = v["iou"] - prev["cats"].get(c, {"iou": v["iou"]})["iou"]
                if abs(d) >= 0.02:
                    deltas.append({"what": f"IoU «{W.CATEGORY_RU[c]}»", "d": round(d, 3)})
            for n, v in probes.items():
                d = v - prev["probes"].get(n, v)
                if abs(d) >= 0.05:
                    deltas.append({"what": f"кодирует «{n}»", "d": round(d, 3)})
        old = self.knowledge_old[0] if len(self.knowledge_old) >= 10 else None
        far = []
        if old:
            for c, v in cur.items():
                far.append({"what": f"IoU «{W.CATEGORY_RU[c]}»", "d": round(v["iou"] - old["cats"].get(c, {"iou": v["iou"]})["iou"], 3)})
        know = {"cats": {c: {"iou": round(v["iou"], 4), "acc": v["acc"], "state": v["state"]} for c, v in cur.items()},
                "probes": {k: round(v, 3) for k, v in probes.items()}, "level": self.level["id"], "deltas": deltas, "deltas_far": far,
                "laws": len(self.discoveries), "competence": round(s["competence"], 4), "development": round(s["development"], 4),
                "params": self.net.n_params(), "hidden": list(self.net.hidden)}
        self.bus.emit("knowledge", know, self.net.step)
        self.knowledge_prev = {"cats": cur, "probes": probes}
        self.knowledge_old.append({"cats": {c: {"iou": v["iou"]} for c, v in cur.items()}})
        return know, deltas

    # ------------------------------------------------------------------ analysis
    def analyze(self, res, pc, s):
        fm = A.failure_modes(res, self.val)
        modes = Counter(m for r in fm if r["cat"] in self.cats_unlocked for m in r["modes"])
        factors = A.factor_dependence(res, self.val)
        conf = A.confusion(res, self.cats_unlocked)
        pairs = []
        for r, c in enumerate(self.cats_unlocked):
            for k in range(W.N_CLASSES):
                if W.CATEGORIES[k] != c and k < W.N_CLASSES and conf[r, k] >= 2:
                    pairs.append((c, W.CATEGORIES[k], int(conf[r, k])))
        pairs.sort(key=lambda t: -t[2])
        weakest = min(((c, pc[c]["iou"]) for c in self.cats_unlocked), key=lambda t: t[1])
        worst = A.worst_examples(res, self.val, 6, self.cats_unlocked)
        wd = []
        for i in worst:
            wd.append({"cat": self.val.specs[i].cat, "iou": round(float(res["iou"][i]), 3), "pred": b64(W.to_u8(res["p"][i])),
                       "gt": b64(W.to_u8(self.val.occ[i])), "views": b64(W.to_u8(self.val.views[i].clip(0, 1))),
                       "modes": next((r["modes"] for r in fm if r["i"] == i), ["diffuse"])})
        findings = []

        def finding(key, text, evidence, sig=None):
            # emit only when something changed materially (new key, or its signature moved)
            sig = text if sig is None else sig
            if self._last_find.get(key) == sig:
                return
            self._last_find[key] = sig
            self.findings_seen.add(key)
            self.counters["find"] += 1
            findings.append({"id": f"F{self.counters['find']}", "text": text, "evidence": evidence})

        finding("weak", f"Слабее всего — «{W.CATEGORY_RU[weakest[0]]}» (IoU {weakest[1]:.2f}); сильнее всего — «{W.CATEGORY_RU[max(((c, pc[c]['iou']) for c in self.cats_unlocked), key=lambda t: t[1])[0]]}».",
                {"weakest": weakest[0], "iou": round(weakest[1], 3)}, sig=(weakest[0], round(weakest[1] / 0.05)))
        if modes:
            top = ", ".join(f"{MODE_RU[m]} ×{n}" for m, n in modes.most_common(3))
            finding("modes", f"Типы ошибок на плохих примерах (IoU<0.6): {top}.", dict(modes), sig=tuple(m for m, _ in modes.most_common(2)))
        for f in factors:
            if f["p"] < 0.01 and abs(f["r"]) > 0.2:
                nm = {"size": "размера", "aspect": "вытянутости", "yaw": "поворота"}[f["factor"]]
                finding(f"factor:{f['factor']}:{'+' if f['r'] > 0 else '-'}",
                        f"Качество {'растёт' if f['r'] > 0 else 'падает'} с ростом {nm} (ρ={f['r']:+.2f}, p={f['p']:.3f}).", f)
        if pairs:
            a, b, n = pairs[0]
            finding("conf", f"Чаще всего «{W.CATEGORY_RU[a]}» принимается за «{W.CATEGORY_RU[b]}» ({n} из {int(conf[self.cats_unlocked.index(a)].sum())} случаев).", {"pair": [a, b], "n": n}, sig=(a, b, n // 3))
        if s["unseen"] > 0.3:
            finding(f"once:transfer:{self.level_idx}", f"Ещё не изученные формы реконструируются с IoU {s['unseen']:.2f} — модель переносит знания о геометрии.", {"unseen": s["unseen"]})
        for f in findings:
            self.bus.emit("finding", f, self.net.step)
        self.bus.emit("finding", {"id": "worst", "text": "Худшие примеры для разбора", "evidence": {}, "worst": wd}, self.net.step)
        ctx = {"weakest": weakest, "modes": dict(modes), "confusions": pairs, "factors": factors, "level": self.level["id"],
               "unseen_iou": s["unseen"], "hidden": self.net.hidden, "frontier_on": self.explorer.frontier_share > 0}
        return ctx, findings

    def run_discovery(self, res):
        out = A.discover(self.val, res, self.cats_unlocked)
        for d in out:
            old = self.discoveries.get(d["key"])
            new = old is None
            if old is not None and abs(old["confidence"] - d["confidence"]) < 0.03 and old["text"][:30] == d["text"][:30]:
                continue
            self.discoveries[d["key"]] = {"text": d["text"], "confidence": d["confidence"], "step": self.net.step}
            self.bus.emit("discovery", {"key": d["key"], "text": d["text"], "confidence": round(d["confidence"], 3), "new": new,
                                        "value": d["value"] if not isinstance(d["value"], dict) else d["value"]}, self.net.step)
            self.say("insight", ("Обнаружена закономерность: " if new else "Уточнил закономерность: ") + d["text"])

    # ------------------------------------------------------------------ hypotheses
    def hypothesize(self, ctx):
        s = self.eval_hist
        plateau = len(s) >= 4 and (max(e["macro"] for e in s[-3:]) - s[-4]["macro"]) < 0.004
        tr = float(np.mean([e["iou"] for e in self._recent_train(3)])) if self._recent_train(3) else 0
        gap = max(0.0, tr - s[-1]["macro"]) if s else 0
        ctx.update({"plateau": plateau, "gap": gap, "underfit": s[-1]["macro"] < 0.75 and gap < 0.05 if s else False})
        cands = H.propose(ctx, self.net.hp, self.tried)
        for c in cands:
            c["score"] = c["prior"] * self.meta.sample(c["kind"])
        cands.sort(key=lambda c: -c["score"])
        return cands[:2], len(cands)

    def _recent_train(self, k):
        return getattr(self, "_train_iou", [])[-k:] and [{"iou": v} for v in self._train_iou[-k:]]

    def experiment(self, h):
        self.counters["hyp"] += 1
        hid = f"H{self.counters['hyp']}"
        h = {**h, "id": hid}
        self.tried.add(h["key"])
        self.bus.emit("hypothesis", {"id": hid, "status": "testing", "kind": h["kind"], "statement": h["statement"], "why": h["why"],
                                     "variant": h["variant"], "rule": "принять, если 90% ДИ прироста > 0 и ни один класс не просел > 0.05"}, self.net.step)
        self.say("decision", f"Гипотеза {hid}: {h['statement']} Проверяю A/B-экспериментом на свежих данных.", hyp=hid)
        K = 90
        self.counters["exp"] += 1
        seed = 90000 + self.counters["exp"] * 17
        base, var = self.net.clone(), self.net.clone()
        ex_b = copy.deepcopy(self.explorer)
        ex_v = copy.deepcopy(self.explorer)
        H.apply_variant(var, ex_v, h["variant"], np.random.default_rng(seed))
        self.train_steps(K, emit=False, net=base, explorer=ex_b, seed=seed, observe=False)
        self.train_steps(K, emit=False, net=var, explorer=ex_v, seed=seed, observe=False)
        rng = np.random.default_rng(seed + 5)
        lv = self.level
        specs = [W.random_spec(rng, c, i % 2, lv["yaw"]) for c in W.ALL_SHAPES for i in range(22)]
        fresh = W.make_batch(specs, rng)
        rb, rv = A.evaluate(base, fresh), A.evaluate(var, fresh)
        res = H.verdict(h, rb, rv, self.cats_unlocked, np.random.default_rng(seed))
        self.meta.update(h["kind"], res["verdict"] == "accepted")
        rec = {"id": hid, "kind": h["kind"], "statement": h["statement"], "why": h["why"], "variant": h["variant"], "step": self.net.step,
               "cycle": self.cycle, **res}
        self.ledger.append(rec)
        self.bus.emit("hypothesis", {**rec, "status": res["verdict"]}, self.net.step)
        txt = {"accepted": "подтверждена", "rejected": "опровергнута", "inconclusive": "не подтверждена (недостаточно данных)"}[res["verdict"]]
        self.say("insight" if res["verdict"] == "accepted" else "info",
                 f"{hid} {txt}: прирост IoU {res['mean_gain']:+.3f}, 90% ДИ [{res['ci'][0]:+.3f}; {res['ci'][1]:+.3f}] "
                 f"({res['baseline']:.3f} → {res['variant']:.3f}).", hyp=hid)
        return h, res

    def integrate(self, accepted):
        if not accepted:
            return
        snap = {"net": self.net.clone(), "explorer": copy.deepcopy(self.explorer), "macro": self.eval_hist[-1]["macro"] if self.eval_hist else 0,
                "ids": [h["id"] for h in accepted]}
        for h in accepted:
            H.apply_variant(self.net, self.explorer, h["variant"], self.rng)
            self.bus.emit("hypothesis", {"id": h["id"], "status": "applied", "kind": h["kind"], "statement": h["statement"]}, self.net.step)
            self.say("decision", f"Внедряю {h['id']} в свою конфигурацию. Страховка: если следующая самооценка просядет больше чем на 0.03 — откачусь.", hyp=h["id"])
        self.pending = snap

    def guard(self, macro):
        p = self.pending
        self.pending = None
        if not p:
            return
        if macro < p["macro"] - 0.03:
            self.net, self.explorer = p["net"], p["explorer"]
            for hid in p["ids"]:
                self.bus.emit("hypothesis", {"id": hid, "status": "rolled_back"}, self.net.step)
                for r in self.ledger:
                    if r["id"] == hid:
                        r["verdict"] = "rolled_back"
            self.say("warning", f"Самооценка просела ({p['macro']:.3f} → {macro:.3f}). Откатываю {', '.join(p['ids'])} — вред на практике перевесил польза из эксперимента.")
        else:
            self.say("info", f"Внедрение {', '.join(p['ids'])} безопасно: самооценка {p['macro']:.3f} → {macro:.3f}.")

    # ------------------------------------------------------------------ reflect / curriculum
    def reflect(self, s):
        goal = GOAL_IOU[self.level["id"]]
        ok = s["macro"] >= goal and s["acc"] >= 0.9
        self.goal_streak = self.goal_streak + 1 if ok else 0
        steps = [e["step"] for e in self.eval_hist]
        gaps = [1 - e["macro"] for e in self.eval_hist if e["level"] == self.level["id"]]
        fc = A.power_law_forecast(steps[-len(gaps):], gaps, 1 - goal) if len(gaps) >= 6 else None
        self.bus.emit("goal", {"level": self.level["id"], "level_name": self.level["name"], "target_iou": goal, "macro": round(s["macro"], 4),
                               "acc": round(s["acc"], 4), "streak": self.goal_streak, "need_streak": 2, "forecast": fc,
                               "levels": [{"id": l["id"], "name": l["name"]} for l in W.LEVELS]}, self.net.step)
        if self.goal_streak >= 2:
            self.save()
            if self.level_idx + 1 < len(W.LEVELS):
                old = self.level["name"]
                self.level_idx += 1
                self.goal_streak = 0
                self.pending = None
                self.explorer.sync(self.level["cats"], self.level["yaw"])
                self._build_sets()
                new = [c for c in self.level["cats"] if c not in W.LEVELS[self.level_idx - 1]["cats"]]
                self.bus.emit("level", {"level": self.level["id"], "name": self.level["name"], "new_cats": new, "yaw": self.level["yaw"],
                                        "reason": f"цель {goal:.2f} IoU достигнута дважды подряд"}, self.net.step)
                self.bus.emit("goal", {"level": self.level["id"], "level_name": self.level["name"], "target_iou": GOAL_IOU[self.level["id"]], "macro": 0.0,
                                       "acc": 0.0, "streak": 0, "need_streak": 2, "forecast": None,
                                       "levels": [{"id": l["id"], "name": l["name"]} for l in W.LEVELS]}, self.net.step)
                self.say("surprise", f"Уровень «{old}» освоен. Сам повышаю сложность → «{self.level['name']}»" +
                         (f": новые формы — {', '.join(W.CATEGORY_RU[c] for c in new)}." if new else
                          ": теперь объекты повёрнуты и снимки зашумлены." if self.level["yaw"] else "."))
            else:
                GOAL_IOU[self.level["id"]] = min(goal + 0.03, 0.97)
                self.goal_streak = 0
                self.say("surprise", f"Последний уровень освоен. Ставлю себе более высокую цель: IoU ≥ {GOAL_IOU[self.level['id']]:.2f}.")
        elif fc and fc["eta"]:
            self.say("info", f"Кривая обучения ~ шаг^(−{fc['exponent']:.2f}); при текущем темпе цель {goal:.2f} будет достигнута около шага {int(fc['eta']):,}.".replace(",", " "))

    def eval_test(self):
        res = A.evaluate(self.net, self.test)
        pc = A.per_category(res, W.ALL_SHAPES)
        seen = [c for c in self.cats_unlocked]
        t = {"macro_iou": round(float(np.mean([pc[c]["iou"] for c in seen])), 4), "acc": round(float(np.mean([pc[c]["acc"] for c in seen])), 4)}
        self.test_last = t
        self.bus.emit("checkpoint", {"kind": "test", "test": t, "note": "тестовый набор не используется для принятия решений"}, self.net.step)

    # ------------------------------------------------------------------ main loop
    def cycle_once(self):
        self.cycle += 1
        first = self.cycle == 1 and not getattr(self, "resumed", False)
        self.explorer.sync(self.level["cats"], self.level["yaw"])
        # 1 explore
        self.set_phase("explore", "выбор данных по ошибке и любопытству")
        top = self.explorer.top(3)
        desc = ", ".join(f"«{W.CATEGORY_RU[a[0]]}» ({'крупн.' if a[1] else 'мелк.'}{', повёрн.' if a[2] else ''})" for a, _ in top)
        self.bus.emit("explore", {"table": self.explorer.table(), "top": [list(map(str, a)) for a, _ in top],
                                  "frontier": self.explorer.frontier_share, "level": self.level["id"]}, self.net.step)
        if first:
            self.say("info", f"Запуск. Мир: {len(W.CATEGORIES)} типов объектов, 2 камеры. Уровень 1 «{self.level['name']}». Метки есть только у изученных классов.")
            self.emit_probes()
        else:
            self.say("info", f"Цикл {self.cycle}: больше всего внимания уделю {desc} — там высокая ошибка или быстрый прогресс.")
        # 2 train
        self.set_phase("train", f"{self.steps_per_cycle} шагов")
        n0 = self.net.step
        self._train_iou = getattr(self, "_train_iou", [])
        self.train_steps(self.steps_per_cycle)
        if self.stop_flag.is_set():
            return
        # 3 evaluate
        self.set_phase("evaluate", "проверка на отложенных данных")
        res, pc, s = self.evaluate()
        self._train_iou.append(float(self.explorer_mean_err()))
        self.emit_eval(res, pc, s)
        self.emit_probes()
        self.emit_imagination(res)
        self.guard(s["macro"])
        know, deltas = self.update_knowledge(res, pc, s)
        if s["macro"] > self.best["macro"]:
            self.best = {"macro": s["macro"], "step": self.net.step}
            self.net.save(self.dir / "best.npz")
            self.bus.emit("checkpoint", {"kind": "best", "macro": round(s["macro"], 4), "path": str(self.dir / "best.npz")}, self.net.step)
        if deltas:
            up = [d for d in deltas if d["d"] > 0][:2]
            dn = [d for d in deltas if d["d"] < 0][:1]
            parts = [f"{d['what']} {d['d']:+.2f}" for d in up + dn]
            self.say("info", f"Что изменилось в знаниях за цикл: {'; '.join(parts)}.")
        # 4 analyze
        self.set_phase("analyze", "типы ошибок, зависимости, закономерности")
        ctx, findings = self.analyze(res, pc, s)
        for f in findings[:2]:
            self.say("info", f"Вижу: {f['text']}")
        if self.cycle % 2 == 1:
            self.run_discovery(res)
        # 5-6 hypotheses
        if self.cycle >= 2 and self.cycle % 1 == 0:
            self.set_phase("hypothesize", "кандидаты ранжируются мета-обучением")
            cands, total = self.hypothesize(ctx)
            if cands:
                self.say("decision", f"Сформулировано гипотез: {total}. Проверю {len(cands)} самых перспективных (приоритет — по опыту прошлых проверок: "
                         f"{', '.join(c['kind'] for c in cands)}).")
                self.set_phase("experiment", ", ".join(c["kind"] for c in cands))
                accepted = []
                for c in cands:
                    if not self.wait_ok():
                        return
                    h, r = self.experiment(c)
                    if r["verdict"] == "accepted":
                        accepted.append(h)
                self.set_phase("integrate", f"принято: {len(accepted)}")
                self.integrate(accepted)
            else:
                self.say("info", "Новых содержательных гипотез нет — продолжаю обучение.")
        # 8 reflect
        self.set_phase("reflect", "цели и уровень")
        self.reflect(s)
        if self.cycle % 3 == 0:
            self.eval_test()
        self.save()
        self.bus.emit("status", self.status(), self.net.step)

    def explorer_mean_err(self):
        v = [1 - s["err"] for s in self.explorer.arms.values() if s["n"] > 0]
        return float(np.mean(v)) if v else 0.0

    def status(self):
        return {"phase": self.phase, "cycle": self.cycle, "level": self.level["id"], "level_name": self.level["name"], "step": self.net.step,
                "running": self.run.is_set(), "sps": round(self.sps, 1), "params": self.net.n_params(), "hidden": list(self.net.hidden),
                "hp": self.net.hp.to_dict(), "steps_per_cycle": self.steps_per_cycle, "step_sleep": self.step_sleep,
                "best": self.best, "test": self.test_last, "meta": self.meta.table(), "boost": self.explorer.boost,
                "frontier": self.explorer.frontier_share}

    def loop(self):
        self.emit_probe_static()
        self.bus.emit("status", self.status(), self.net.step)
        while not self.stop_flag.is_set():
            if not self.run.is_set() and not self.once.is_set():
                self.run.wait(0.3)
                continue
            self.once.clear()
            self.cycle_once()
            if self.max_cycles and self.cycle >= self.max_cycles:
                break
            while self.user_probe:
                self.handle_probe()
        self.save()
        self.phase = "stopped"
        self.bus.emit("status", self.status() | {"phase": "stopped"}, self.net.step)

    def start(self):
        self.thread = threading.Thread(target=self.loop, daemon=True, name="agent")
        self.thread.start()

    def stop(self):
        self.stop_flag.set()
        self.run.set()

    # -- interactive requests from the dashboard
    def request_probe(self, cat, size=0.75, yaw=0.0, aspect=1.0):
        if cat not in W.ALL_SHAPES:
            return False
        self.user_probe = W.Spec(cat=cat, size=float(np.clip(size, 0.45, 0.95)), aspect=float(np.clip(aspect, 0.7, 1.4)), yaw=float(yaw))
        threading.Thread(target=self.handle_probe, daemon=True).start()
        return True

    def handle_probe(self):
        sp, self.user_probe = self.user_probe, None
        if sp is None:
            return
        b = W.make_batch([sp], np.random.default_rng(1))
        self.emit_live(b, 0, kind="probe_user", extra={"requested": True})

    def control(self, cmd, value=None):
        if cmd == "pause":
            self.run.clear()
        elif cmd == "resume":
            self.run.set()
        elif cmd == "step":
            self.once.set()
        elif cmd == "speed":
            self.step_sleep = float(np.clip(value, 0, 0.2))
        elif cmd == "cycle_steps":
            self.steps_per_cycle = int(np.clip(value, 20, 1000))
        self.bus.emit("status", self.status(), self.net.step)
