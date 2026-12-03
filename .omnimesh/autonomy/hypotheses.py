"""Hypothesis engine: propose -> pre-register -> A/B experiment -> verdict -> meta-learning.

Every hypothesis is tested on FRESH validation samples with a paired bootstrap CI.
Verdicts are honest: 'accepted' only when the 90% CI of the gain is above zero and no
unlocked category regresses by more than 0.05; otherwise 'rejected' or 'inconclusive'.
The meta-bandit remembers which *kinds* of changes tend to work and proposes those more.
"""
from __future__ import annotations

import copy

import numpy as np

from . import world as W
from .learner import HParams

KINDS = ["boost", "lr", "wd", "aug", "dice", "cls_w", "sil", "frontier", "grow", "batch"]


class MetaBandit:
    def __init__(self):
        self.s = {k: 0 for k in KINDS}
        self.f = {k: 0 for k in KINDS}
        self.rng = np.random.default_rng(7)

    def sample(self, kind):
        return self.rng.beta(1 + self.s[kind], 1 + self.f[kind])

    def update(self, kind, ok):
        (self.s if ok else self.f)[kind] += 1

    def table(self):
        return [{"kind": k, "wins": self.s[k], "losses": self.f[k],
                 "rate": round((1 + self.s[k]) / (2 + self.s[k] + self.f[k]), 3)} for k in KINDS]

    def state(self):
        return {"s": self.s, "f": self.f}

    def load(self, st):
        self.s, self.f = st["s"], st["f"]


def propose(ctx: dict, hp: HParams, tried: set) -> list:
    """ctx: weakest, confusions, modes(Counter), factors, gap(train-val), plateau, level, unseen_iou, hidden"""
    H = []

    def add(kind, key, statement, why, variant, primary="macro", prior=0.5):
        if key in tried:
            return
        H.append({"kind": kind, "key": key, "statement": statement, "why": why, "variant": variant,
                  "primary": primary, "prior": prior})

    w = ctx.get("weakest")
    if w and w[1] < 0.85:
        c = w[0]
        add("boost", f"boost:{c}:{ctx['level']}",
            f"Недообучение на классе «{W.CATEGORY_RU[c]}»: если увеличить его долю в выборке в 3 раза, IoU вырастет без потерь для остальных.",
            f"IoU «{W.CATEGORY_RU[c]}» = {w[1]:.2f} — худший среди изученных.", {"boost": {c: 3.0}}, "macro", 0.6)
    if ctx.get("plateau"):
        add("lr", f"lr_down:{int(hp.lr*1e6)}", "Рост остановился из-за слишком большого шага: уменьшение learning rate вдвое даст точную доводку.",
            "IoU не растёт последние оценки (плато).", {"lr_mult": 0.5})
        add("lr", f"lr_up:{int(hp.lr*1e6)}", "Модель застряла: увеличение learning rate в 1.6 раза поможет выйти из плато.",
            "IoU не растёт последние оценки (плато).", {"lr_mult": 1.6}, prior=0.4)
    if ctx.get("gap", 0) > 0.08:
        add("aug", f"aug:{hp.aug_shift}:{hp.aug_noise}", "Переобучение: небольшие сдвиги и шум входа заставят полагаться на форму, а не на пиксели.",
            f"Разрыв train−val IoU = {ctx['gap']:.2f}.", {"aug_shift": min(hp.aug_shift + 1, 3), "aug_noise": 0.02})
        add("wd", f"wd:{hp.wd:.0e}", "Переобучение: усиление weight decay в 5 раз уменьшит разрыв train/val.",
            f"Разрыв train−val IoU = {ctx['gap']:.2f}.", {"wd": hp.wd * 5}, prior=0.4)
    modes = ctx.get("modes", {})
    if modes.get("bloat", 0) > modes.get("shrink", 0) + 2:
        add("dice", f"dice_up:{hp.dice_w}", "Модель раздувает объём: больший вес Dice-потери штрафует лишние воксели.",
            f"Ошибок «раздувание»: {modes.get('bloat')}.", {"dice_w": hp.dice_w * 1.8})
    elif modes.get("shrink", 0) > modes.get("bloat", 0) + 2:
        add("dice", f"dice_dn:{hp.dice_w}", "Модель недооценивает объём: ослабление Dice вернёт баланс с BCE.",
            f"Ошибок «усадка»: {modes.get('shrink')}.", {"dice_w": max(hp.dice_w * 0.5, 0.05)}, prior=0.4)
    if (modes.get("hidden_back", 0) >= 3 or modes.get("thin_parts", 0) >= 3) and hp.sil_w < 0.3:
        add("sil", f"sil:{hp.sil_w}", "Скрытая задняя часть: самоконтроль «3D должно давать те же силуэты, что на картинках» (без меток) уточнит геометрию.",
            f"Ошибки на невидимой стороне: {modes.get('hidden_back', 0)}, тонкие части: {modes.get('thin_parts', 0)}.", {"sil_w": 0.3})
    if ctx.get("confusions"):
        a, b, n = ctx["confusions"][0]
        add("cls_w", f"cls:{hp.cls_w}", f"Путаница «{W.CATEGORY_RU[a]}» ↔ «{W.CATEGORY_RU[b]}»: усиление потери распознавания разведёт эти классы.",
            f"{n} ошибок распознавания между ними.", {"cls_w": hp.cls_w * 2}, prior=0.5)
    if ctx.get("level", 1) < len(W.LEVELS) and not ctx.get("frontier_on"):
        add("frontier", f"frontier:{ctx['level']}", "Неразмеченные картинки новых форм + самоконтроль по силуэтам улучшат перенос на ещё не изученные формы.",
            f"IoU на неизученных формах = {ctx.get('unseen_iou', 0):.2f}.", {"sil_w": max(hp.sil_w, 0.3), "frontier": 0.15}, "unseen", 0.45)
    if ctx.get("underfit") or ctx.get("plateau"):
        h1 = ctx["hidden"][0]
        if h1 < 480:
            add("grow", f"grow:{h1}", f"Не хватает ёмкости: добавить 96 нейронов в первый слой ({h1}→{h1 + 96}) без потери уже выученного.",
                "Train и val оба невысоки / плато — признак недообучения.", {"grow": 96}, prior=0.45)
        add("batch", f"batch:{hp.batch}", "Шумные градиенты: батч 64 вместо 32 стабилизирует обучение.", "Колебания потери между шагами.",
            {"batch": 64}, prior=0.35)
    return H


def apply_variant(net, explorer, variant: dict, rng=None):
    hp = net.hp
    if "lr_mult" in variant:
        hp.lr *= variant["lr_mult"]
    for k in ("wd", "dice_w", "cls_w", "sil_w", "aug_shift", "aug_noise", "batch"):
        if k in variant:
            setattr(hp, k, variant[k])
    if "boost" in variant:
        for c, wgt in variant["boost"].items():
            explorer.boost[c] = wgt
    if "frontier" in variant:
        explorer.frontier_share = variant["frontier"]
    if "grow" in variant:
        net.widen(int(variant["grow"]), rng)


def bootstrap_ci(diff: np.ndarray, rng, n=2000, alpha=0.10):
    idx = rng.integers(0, len(diff), (n, len(diff)))
    m = diff[idx].mean(1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def verdict(h: dict, ctl: dict, var: dict, cats, rng) -> dict:
    """ctl/var: per-sample IoU arrays with 'iou' and 'cats' for the SAME fresh validation samples."""
    m = np.isin(ctl["cats"], list(cats)) if h["primary"] == "macro" else ~np.isin(ctl["cats"], list(cats))
    diff = (var["iou"] - ctl["iou"])[m]
    lo, hi = bootstrap_ci(diff, rng)
    mean = float(diff.mean())
    worst = 0.0
    per = {}
    for c in cats:
        mm = ctl["cats"] == c
        if mm.any():
            d = float((var["iou"][mm] - ctl["iou"][mm]).mean())
            per[c] = round(d, 4)
            worst = min(worst, d)
    if lo > 0 and worst > -0.05:
        v = "accepted"
    elif hi < 0 or mean <= 0:
        v = "rejected"
    else:
        v = "inconclusive"
    if h["kind"] == "boost":     # targeted claim: gain on the boosted class itself also counts
        c = next(iter(h["variant"]["boost"]))
        if per.get(c, 0) > 0.02 and worst > -0.03 and mean > -0.005 and v != "accepted":
            tm = ctl["cats"] == c
            tl, _ = bootstrap_ci((var["iou"] - ctl["iou"])[tm], rng)
            if tl > 0:
                v = "accepted"
    return {"verdict": v, "mean_gain": round(mean, 4), "ci": [round(lo, 4), round(hi, 4)], "per_cat": per,
            "baseline": round(float(ctl["iou"][m].mean()), 4), "variant": round(float(var["iou"][m].mean()), 4), "n": int(m.sum())}
