"""Curiosity-driven data explorer: chooses WHAT to look at next.

Each arm = (category, size_bin, rotated). Score = current error + learning progress
(curiosity) + UCB novelty bonus. Locked categories can be sampled as *unlabelled*
frontier data (only the self-supervised silhouette loss may use them).
"""
from __future__ import annotations

import math

import numpy as np

from . import world as W


class Explorer:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.arms: dict[tuple, dict] = {}
        self.boost: dict[str, float] = {}
        self.frontier_share = 0.0
        self.total = 0

    def sync(self, cats, yaw_on):
        keep = set()
        for c in cats:
            for sb in (0, 1):
                for yw in ((0, 1) if yaw_on else (0,)):
                    a = (c, sb, yw)
                    keep.add(a)
                    self.arms.setdefault(a, {"n": 0, "err": 0.5, "prev": 0.5, "lp": 0.0, "last": 0})
        for a in list(self.arms):
            if a not in keep:
                del self.arms[a]

    def observe(self, arm, iou, step):
        s = self.arms.get(arm)
        if not s:
            return
        err = 1 - float(iou)
        s["n"] += 1
        s["prev"] = s["err"]
        s["err"] = 0.9 * s["err"] + 0.1 * err
        s["lp"] = 0.9 * s["lp"] + 0.1 * (s["prev"] - s["err"])
        s["last"] = step
        self.total += 1

    def scores(self):
        out = {}
        N = max(self.total, 2)
        for a, s in self.arms.items():
            ucb = math.sqrt(math.log(N) / (s["n"] + 1))
            sc = 1.6 * s["err"] + 8.0 * max(s["lp"], 0) + 0.25 * ucb
            out[a] = sc * self.boost.get(a[0], 1.0)
        return out

    def distribution(self):
        sc = self.scores()
        keys = list(sc)
        v = np.array([sc[k] for k in keys])
        p = np.exp((v - v.max()) / 0.25)
        p /= p.sum()
        p = 0.8 * p + 0.2 / len(keys)
        return keys, p

    def sample(self, n, yaw_on, locked=()):
        keys, p = self.distribution()
        specs, mask = [], []
        for _ in range(n):
            if locked and self.frontier_share > 0 and self.rng.random() < self.frontier_share:
                cat = locked[self.rng.integers(len(locked))]
                specs.append(W.random_spec(self.rng, cat, None, yaw_on, arm=("frontier", cat)))
                mask.append(False)
            else:
                a = keys[self.rng.choice(len(keys), p=p)]
                specs.append(W.random_spec(self.rng, a[0], a[1], bool(a[2]), arm=a))
                mask.append(True)
        return specs, mask

    def top(self, k=3):
        sc = self.scores()
        return sorted(sc.items(), key=lambda kv: -kv[1])[:k]

    def table(self):
        keys, p = self.distribution()
        return [{"cat": a[0], "size": a[1], "rot": a[2], "n": self.arms[a]["n"], "err": round(self.arms[a]["err"], 3),
                 "lp": round(self.arms[a]["lp"], 4), "p": round(float(pi), 3)} for a, pi in zip(keys, p)]

    def state(self):
        return {"arms": [[list(a), s] for a, s in self.arms.items()], "boost": self.boost,
                "frontier": self.frontier_share, "total": self.total}

    def load(self, st):
        self.arms = {tuple(a): s for a, s in st["arms"]}
        self.boost = st["boost"]
        self.frontier_share = st["frontier"]
        self.total = st["total"]
