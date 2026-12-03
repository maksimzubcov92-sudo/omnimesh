"""Small multi-task network in pure numpy with hand-written backprop.

image(4x32x32) -> h1 -> h2 (embedding) -> { occupancy logits 16^3 , class logits }

Losses: BCE + soft-Dice (geometry), cross-entropy (recognition, labelled samples only),
silhouette consistency (self-supervised, usable on UNLABELLED images).
Everything is differentiable analytically; tests/test_autonomy_learner.py checks the
gradients numerically.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, asdict, field

import numpy as np

from . import world as W

NV = W.R ** 3


@dataclass
class HParams:
    lr: float = 2e-3
    wd: float = 1e-4
    dice_w: float = 0.5
    cls_w: float = 0.5
    sil_w: float = 0.0
    aug_shift: int = 0           # max random pixel shift of the input images
    aug_noise: float = 0.0
    batch: int = 32
    clip: float = 5.0

    def to_dict(self):
        return asdict(self)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class Learner:
    def __init__(self, hidden=(192, 96), seed=0, dtype=np.float32):
        self.dtype = dtype
        self.rng = np.random.default_rng(seed)
        h1, h2 = hidden
        d = dtype
        r = self.rng
        self.P = {
            "W1": (r.normal(0, np.sqrt(2 / W.IN_DIM), (W.IN_DIM, h1))).astype(d), "b1": np.zeros(h1, d),
            "W2": (r.normal(0, np.sqrt(2 / h1), (h1, h2))).astype(d), "b2": np.zeros(h2, d),
            "Wo": (r.normal(0, 0.5 * np.sqrt(1 / h2), (h2, NV))).astype(d), "bo": np.full(NV, -2.0, d),
            "Wc": (r.normal(0, np.sqrt(1 / h2), (h2, W.N_CLASSES))).astype(d), "bc": np.zeros(W.N_CLASSES, d),
        }
        self.hp = HParams()
        self.step = 0
        self.m = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.lr_mult = 1.0

    # ------------------------------------------------------------------ #
    @property
    def hidden(self):
        return self.P["W1"].shape[1], self.P["W2"].shape[1]

    def n_params(self):
        return int(sum(v.size for v in self.P.values()))

    def forward(self, x, cache=False):
        P = self.P
        a1 = x @ P["W1"] + P["b1"]
        h1 = np.maximum(a1, 0)
        a2 = h1 @ P["W2"] + P["b2"]
        h2 = np.maximum(a2, 0)
        occ = h2 @ P["Wo"] + P["bo"]
        cls = h2 @ P["Wc"] + P["bc"]
        if cache:
            return occ, cls, h2, (x, a1, h1, a2, h2)
        return occ, cls, h2

    def predict(self, x):
        occ, cls, h2 = self.forward(x)
        z = cls - cls.max(1, keepdims=True)
        e = np.exp(z)
        return _sigmoid(occ), e / e.sum(1, keepdims=True), h2

    # ------------------------------------------------------------------ #
    def loss_and_grads(self, batch: "W.Batch | dict", hp: HParams | None = None, x_override=None):
        hp = hp or self.hp
        x = x_override if x_override is not None else batch.x
        B = x.shape[0]
        occ_t, y, lab, sil = batch.occ, batch.y, batch.labeled, batch.sil
        occ_l, cls_l, h2, (x_, a1, h1, a2, _) = self.forward(x, cache=True)
        p = _sigmoid(occ_l)
        nl = max(float(lab.sum()), 1.0)
        # --- geometry: BCE (labelled only)
        bce = -(occ_t * np.log(p + 1e-7) + (1 - occ_t) * np.log(1 - p + 1e-7)).mean(1)
        l_bce = float((bce * lab).sum() / nl)
        d_occ = (p - occ_t) / NV * lab[:, None] / nl
        # --- soft dice
        l_dice = 0.0
        if hp.dice_w > 0:
            inter = (p * occ_t).sum(1)
            den = p.sum(1) + occ_t.sum(1) + 1.0
            dice = 1 - (2 * inter + 1.0) / den
            l_dice = float((dice * lab).sum() / nl)
            dp = -(2 * occ_t * den[:, None] - (2 * inter + 1.0)[:, None]) / (den[:, None] ** 2)
            d_occ = d_occ + hp.dice_w * dp * (p * (1 - p)) * lab[:, None] / nl
        # --- recognition
        z = cls_l - cls_l.max(1, keepdims=True)
        e = np.exp(z)
        prob = e / e.sum(1, keepdims=True)
        valid = (y >= 0) * lab
        idx = np.clip(y, 0, None)
        ce = -np.log(prob[np.arange(B), idx] + 1e-9)
        nv = max(float(valid.sum()), 1.0)
        l_cls = float((ce * valid).sum() / nv)
        d_cls = prob.copy()
        d_cls[np.arange(B), idx] -= 1
        d_cls *= (valid / nv)[:, None] * hp.cls_w
        # --- self-supervised silhouette consistency (all samples)
        l_sil = 0.0
        if hp.sil_w > 0:
            pv = p.reshape(B, W.R, W.R, W.R)                     # [i,j,k]
            q = np.clip(1 - pv, 1e-4, 1.0)
            # front camera looks along k -> silhouette over k gives [i,j]; side along i -> [j,k]
            sf = 1 - q.prod(axis=3)
            ss = 1 - q.prod(axis=1)                              # [j,k]
            tf, ts = sil[:, 0], sil[:, 1]
            eps = 1e-6
            l_sil = float((-(tf * np.log(sf + eps) + (1 - tf) * np.log(1 - sf + eps)).mean((1, 2))
                           - (ts * np.log(ss + eps) + (1 - ts) * np.log(1 - ss + eps)).mean((1, 2))).mean() / 2)
            # d/ds of BCE
            dsf = (-(tf / (sf + eps)) + (1 - tf) / (1 - sf + eps)) / (W.R * W.R) / 2 / B
            dss = (-(ts / (ss + eps)) + (1 - ts) / (1 - ss + eps)) / (W.R * W.R) / 2 / B
            # ds/dp = prod_{others}(1-p) = (1-s)/(1-p)  -> using q = clip(1-p)
            dpf = dsf[:, :, :, None] * ((1 - sf)[:, :, :, None] / q)
            dps = dss[:, None, :, :] * ((1 - ss)[:, None, :, :] / q)
            dp_sil = (dpf + dps).reshape(B, NV) * hp.sil_w
            d_occ = d_occ + dp_sil * p * (1 - p)
        loss = l_bce + hp.dice_w * l_dice + hp.cls_w * l_cls + hp.sil_w * l_sil
        # ------- backward
        P = self.P
        G_ = {}
        G_["Wo"] = h2.T @ d_occ
        G_["bo"] = d_occ.sum(0)
        G_["Wc"] = h2.T @ d_cls
        G_["bc"] = d_cls.sum(0)
        dh2 = d_occ @ P["Wo"].T + d_cls @ P["Wc"].T
        da2 = dh2 * (a2 > 0)
        G_["W2"] = h1.T @ da2
        G_["b2"] = da2.sum(0)
        dh1 = da2 @ P["W2"].T
        da1 = dh1 * (a1 > 0)
        G_["W1"] = x_.T @ da1
        G_["b1"] = da1.sum(0)
        stats = {"loss": float(loss), "bce": l_bce, "dice": l_dice, "cls": l_cls, "sil": l_sil}
        stats["acc"] = float(((prob.argmax(1) == y) * valid).sum() / nv)
        stats["iou_each"] = W.voxel_iou(p, occ_t)
        stats["labeled"] = lab
        return stats, G_

    def apply(self, grads, hp: HParams | None = None):
        hp = hp or self.hp
        gn = float(np.sqrt(sum(float((g.astype(np.float64) ** 2).sum()) for g in grads.values())))
        scale = min(1.0, hp.clip / (gn + 1e-9))
        self.step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        lr = hp.lr * self.lr_mult * min(1.0, self.step / 30.0)
        c1, c2 = 1 - b1 ** self.step, 1 - b2 ** self.step
        for k, g in grads.items():
            g = g * scale
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            upd = (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + eps)
            if k.startswith("W"):
                self.P[k] -= (lr * hp.wd) * self.P[k]
            self.P[k] -= (lr * upd).astype(self.dtype)
        return gn

    def train_step(self, batch, rng: np.random.Generator | None = None):
        hp = self.hp
        x = batch.x
        if hp.aug_shift > 0 or hp.aug_noise > 0:
            x = self.augment(x, rng or self.rng)
        stats, grads = self.loss_and_grads(batch, hp, x_override=x)
        stats["grad_norm"] = self.apply(grads, hp)
        return stats

    def augment(self, x, rng):
        B = x.shape[0]
        img = x.reshape(B, 4, W.G, W.G)
        if self.hp.aug_shift > 0:
            s = self.hp.aug_shift
            out = np.empty_like(img)
            # the same shift for all channels of one view keeps depth/shading aligned
            for b in range(B):
                dy, dx = rng.integers(-s, s + 1, 2)
                out[b] = np.roll(np.roll(img[b], int(dy), axis=1), int(dx), axis=2)
            img = out
        if self.hp.aug_noise > 0:
            m = img[:, :2] > 0
            img = img.copy()
            img[:, :2] = np.where(m, np.clip(img[:, :2] + rng.normal(0, self.hp.aug_noise, img[:, :2].shape), 0.02, 1), 0)
        return img.reshape(B, -1).astype(self.dtype)

    # ------------------------------------------------------------------ #
    def saliency(self, x1: np.ndarray):
        """Input-gradient saliency for one sample [IN_DIM]: (recognition map, geometry map) each [2,32,32]."""
        x = x1[None]
        occ_l, cls_l, h2, (x_, a1, h1, a2, _) = self.forward(x, cache=True)
        P = self.P
        c = int(cls_l.argmax())
        out = []
        for head in ("cls", "occ"):
            if head == "cls":
                dh2 = P["Wc"][:, c][None, :]
            else:
                mask = (occ_l[0] > 0).astype(self.dtype)
                dh2 = (P["Wo"] @ mask)[None, :] / max(mask.sum(), 1.0)
            da2 = dh2 * (a2 > 0)
            da1 = (da2 @ P["W2"].T) * (a1 > 0)
            g = (da1 @ P["W1"].T)[0].reshape(4, W.G, W.G)
            g = np.abs(g * x1.reshape(4, W.G, W.G))                  # gradient x input: only where there is signal
            m = np.stack([g[0] + g[2], g[1] + g[3]])
            m = m / (m.max() + 1e-9)
            out.append(m)
        return out[0], out[1]

    # ------------------------------------------------------------------ #
    def widen(self, extra1: int, rng=None):
        """Net2Net-style growth of hidden layer 1: function-preserving at the moment of growth."""
        rng = rng or self.rng
        P = self.P
        d = self.dtype
        h1 = P["W1"].shape[1]
        new_in = rng.normal(0, np.sqrt(2 / W.IN_DIM) * 0.5, (W.IN_DIM, extra1)).astype(d)
        P["W1"] = np.concatenate([P["W1"], new_in], axis=1)
        P["b1"] = np.concatenate([P["b1"], np.zeros(extra1, d)])
        P["W2"] = np.concatenate([P["W2"], np.zeros((extra1, P["W2"].shape[1]), d)], axis=0)
        for st in (self.m, self.v):
            st["W1"] = np.concatenate([st["W1"], np.zeros((W.IN_DIM, extra1), d)], axis=1)
            st["b1"] = np.concatenate([st["b1"], np.zeros(extra1, d)])
            st["W2"] = np.concatenate([st["W2"], np.zeros((extra1, P["W2"].shape[1]), d)], axis=0)
        return h1 + extra1

    def clone(self) -> "Learner":
        return copy.deepcopy(self)

    def state(self) -> dict:
        s = {f"P_{k}": v for k, v in self.P.items()}
        s.update({f"m_{k}": v for k, v in self.m.items()})
        s.update({f"v_{k}": v for k, v in self.v.items()})
        s["step"] = np.array(self.step)
        return s

    def load_state(self, s):
        for k in list(self.P):
            self.P[k] = np.array(s[f"P_{k}"], dtype=self.dtype)
            self.m[k] = np.array(s[f"m_{k}"], dtype=self.dtype)
            self.v[k] = np.array(s[f"v_{k}"], dtype=self.dtype)
        self.step = int(s["step"])

    def save(self, path):
        np.savez_compressed(path, **self.state())

    def load(self, path):
        with np.load(path) as s:
            self.load_state(s)
