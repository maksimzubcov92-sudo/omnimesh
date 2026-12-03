"""Evaluation, error analysis, pattern discovery and interpretability probes."""
from __future__ import annotations

import numpy as np
from scipy import ndimage, stats as sst

from . import world as W
from .learner import Learner

R = W.R


def evaluate(net: Learner, batch: "W.Batch") -> dict:
    p, prob, h2 = net.predict(batch.x)
    iou = W.voxel_iou(p, batch.occ)
    pred_cls = prob.argmax(1)
    return {"p": p, "prob": prob, "h2": h2, "iou": iou, "pred": pred_cls,
            "cats": np.array([s.cat for s in batch.specs]), "y": batch.y}


def per_category(res: dict, cats) -> dict:
    out = {}
    for c in cats:
        m = res["cats"] == c
        if not m.any():
            continue
        lab = c in W.CATEGORIES
        out[c] = {"iou": float(res["iou"][m].mean()), "n": int(m.sum()),
                  "acc": float((res["pred"][m] == res["y"][m]).mean()) if lab else None}
    return out


def confusion(res: dict, cats):
    M = np.zeros((len(cats), W.N_CLASSES), dtype=int)
    for r, c in enumerate(cats):
        m = res["cats"] == c
        for k in res["pred"][m]:
            M[r, k] += 1
    return M


def ece(prob, y, bins=8):
    conf = prob.max(1)
    ok = (prob.argmax(1) == y).astype(float)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def failure_modes(res: dict, batch: "W.Batch", thr=0.6) -> list:
    """Classify WHY bad samples failed, from the actual voxel errors."""
    P = (res["p"] > 0.5).reshape(-1, R, R, R)
    T = (batch.occ > 0.5).reshape(-1, R, R, R)
    rows = []
    for n in np.where(res["iou"] < thr)[0]:
        p, t = P[n], T[n]
        fn, fp = t & ~p, p & ~t
        pv, tv = p.sum(), max(t.sum(), 1)
        modes = []
        if res["y"][n] >= 0 and res["pred"][n] != res["y"][n]:
            modes.append("misclassified")
        if pv > 1.35 * tv:
            modes.append("bloat")
        elif pv < 0.65 * tv:
            modes.append("shrink")
        if fn.sum() > 0:
            thin = fn & ~ndimage.binary_erosion(t, iterations=1)
            if thin.sum() / fn.sum() > 0.8 and tv < 260:
                modes.append("thin_parts")
        err = fn | fp
        if err.sum() > 0:
            kk = np.where(err)[2]                      # depth axis k (camera on +k side)
            if kk.mean() < (R - 1) / 2 - 1.0:
                modes.append("hidden_back")
            if fn.sum() > 0 and not (fn & ndimage.binary_dilation(~t)).any() and (fn.sum() / fn.size) > 0:
                pass
        if not modes:
            modes.append("diffuse")
        rows.append({"i": int(n), "cat": str(res["cats"][n]), "iou": float(res["iou"][n]), "modes": modes})
    return rows


def factor_dependence(res: dict, batch: "W.Batch") -> list:
    """Does IoU depend (significantly) on size / aspect / yaw?"""
    out = []
    iou = res["iou"]
    for name, vals in (("size", [s.size for s in batch.specs]), ("aspect", [s.aspect for s in batch.specs]),
                       ("yaw", [abs(np.sin(s.yaw)) for s in batch.specs])):
        v = np.array(vals)
        if v.std() < 1e-6:
            continue
        r, p = sst.spearmanr(v, iou)
        out.append({"factor": name, "r": float(r), "p": float(p)})
    return out


def worst_examples(res, batch, k=6, cats=None):
    iou = res["iou"].copy()
    if cats is not None:
        iou[~np.isin(res["cats"], list(cats))] = 9.0
    order = np.argsort(iou)[:k]
    return [int(i) for i in order if iou[i] < 9]


# --------------------------------------------------------------------------- #
# pattern discovery on data + embeddings
# --------------------------------------------------------------------------- #
def discover(batch: "W.Batch", res: dict, cats) -> list:
    """Return list of dicts {key, text, value, confidence} - each computed from data right now."""
    found = []
    # 1. volume law from silhouettes
    af = batch.sil[:, 0].reshape(len(batch), -1).sum(1)
    as_ = batch.sil[:, 1].reshape(len(batch), -1).sum(1)
    vol = batch.occ.sum(1)
    ok = (af > 0) & (as_ > 0) & (vol > 0)
    if ok.sum() > 30:
        X = np.column_stack([np.log(af[ok]), np.log(as_[ok]), np.ones(ok.sum())])
        y = np.log(vol[ok])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        r2 = 1 - ((y - X @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        found.append({"key": "volume_law", "value": [float(c) for c in coef], "confidence": float(r2),
                      "text": f"Объём ≈ A_фронт^{coef[0]:.2f} · A_бок^{coef[1]:.2f} · {np.exp(coef[2]):.2f} — объём предсказывается по площадям силуэтов (R²={r2:.2f})"})
    # 2. mirror symmetry of the world
    T = (batch.occ > 0.5).reshape(-1, R, R, R)
    sym = {}
    for c in cats:
        m = np.array([s.cat == c and abs(s.yaw) < 1e-6 for s in batch.specs])
        if m.sum() < 3:
            continue
        a = T[m]
        mx = (a & a[:, ::-1]).sum((1, 2, 3)) / np.maximum((a | a[:, ::-1]).sum((1, 2, 3)), 1)
        sym[c] = float(mx.mean())
    if sym:
        top = [W.CATEGORY_RU[c] for c, v in sym.items() if v > 0.9]
        if top:
            found.append({"key": "mirror_symmetry", "value": sym, "confidence": float(np.mean(list(sym.values()))),
                          "text": f"Зеркальная симметрия слева-справа (>90%) у: {', '.join(top)}. Достаточно угадать половину — вторая достраивается."})
    # 3. unsupervised clusters of the embedding (no labels used for clustering)
    ycat = np.array([sp.cat for sp in batch.specs])
    keep = np.isin(ycat, list(cats))
    h = res["h2"][keep]
    y = ycat[keep]
    if len(h) > 40:
        best = None
        rng = np.random.default_rng(0)
        for k in range(max(2, len(cats) - 1), len(cats) + 3):
            lab, _ = _kmeans(h, k, rng)
            sil = _silhouette(h, lab)
            if best is None or sil > best[0]:
                best = (sil, k, lab)
        sil, k, lab = best
        pur = sum(np.unique(y[lab == j], return_counts=True)[1].max() for j in range(k) if (lab == j).any()) / len(y)
        mixes = []
        for j in range(k):
            u, c = np.unique(y[lab == j], return_counts=True)
            u = u[c >= 3]
            if len(u) > 1:
                mixes.append("+".join(W.CATEGORY_RU[x] for x in u[:3]))
        txt = f"Без меток внутренние представления сами разделились на {k} кластеров (силуэт {sil:.2f}); совпадение с настоящими классами {pur:.0%}."
        if mixes:
            txt += f" Смешаны: {'; '.join(mixes[:3])} — модель считает их похожими."
        found.append({"key": "clusters", "value": {"k": k, "purity": float(pur), "silhouette": float(sil)},
                      "confidence": float(pur), "text": txt})
    return found


def _kmeans(x, k, rng, iters=15):
    cen = x[rng.choice(len(x), k, replace=False)]
    for _ in range(iters):
        d = ((x[:, None] - cen[None]) ** 2).sum(2)
        lab = d.argmin(1)
        for j in range(k):
            if (lab == j).any():
                cen[j] = x[lab == j].mean(0)
    return lab, cen


def _silhouette(x, lab):
    n = len(x)
    if len(np.unique(lab)) < 2:
        return -1.0
    D = np.sqrt(((x[:, None] - x[None]) ** 2).sum(2))
    s = np.zeros(n)
    for i in range(n):
        same = lab == lab[i]
        a = D[i, same].sum() / max(same.sum() - 1, 1)
        b = min(D[i, lab == j].mean() for j in np.unique(lab) if j != lab[i])
        s[i] = (b - a) / max(a, b, 1e-9)
    return float(s.mean())


def _ridge_r2(h_tr, y_tr, h_te, y_te, lam):
    mu = h_tr.mean(0)
    sd = np.maximum(h_tr.std(0), 0.05 * h_tr.std(0).mean() + 1e-3)      # dead / near-constant ReLU units must not explode
    a = np.column_stack([(h_tr - mu) / sd, np.ones(len(h_tr))])
    b = np.column_stack([(h_te - mu) / sd, np.ones(len(h_te))])
    reg = lam * np.eye(a.shape[1])
    reg[-1, -1] = 0
    w = np.linalg.solve(a.T @ a + reg, a.T @ y_tr)
    ss = ((y_te - y_te.mean()) ** 2).sum()
    return float(max(0.0, 1 - ((y_te - b @ w) ** 2).sum() / max(ss, 1e-9)))


def probe_attributes(h, attrs, cat_labels, classes, names, lam=10.0, test_fraction=1 / 3) -> dict:
    """Linear probes fitted PER CLASS on held-out data: how well can size / elongation / rotation / volume be read
    from the hidden embedding *within* a class? Returns the mean R^2 over classes (None if the attribute is constant)."""
    out = {}
    te_all = np.random.default_rng(0).random(len(h)) < test_fraction     # random split: class order in the data is periodic
    for j, n in enumerate(names):
        if attrs[:, j].std() < 1e-3:
            out[n] = None             # attribute does not vary yet (e.g. no rotation at low levels): nothing to probe
            continue
        vals = []
        for c in classes:
            m = cat_labels == c
            tr, te = m & ~te_all, m & te_all
            if tr.sum() < 20 or te.sum() < 8 or attrs[m, j].std() < 1e-3:
                continue
            vals.append(_ridge_r2(h[tr], attrs[tr, j], h[te], attrs[te, j], lam))
        out[n] = float(np.mean(vals)) if vals else None
    return out


def attributes(batch: "W.Batch"):
    A = np.array([[s.size, s.aspect, np.sin(2 * s.yaw), np.cos(2 * s.yaw), batch.occ[i].mean() * 10]
                  for i, s in enumerate(batch.specs)])
    return A, ["размер", "вытянутость", "поворот (sin)", "поворот (cos)", "объём"]


def power_law_forecast(steps, gaps, target_gap):
    """Fit gap = a * step^-b on (steps, 1-IoU); forecast the step where gap reaches target."""
    s = np.asarray(steps, float)
    g = np.asarray(gaps, float)
    m = (s > 0) & (g > 1e-4)
    if m.sum() < 5:
        return None
    X = np.column_stack([np.log(s[m]), np.ones(m.sum())])
    (k, c), *_ = np.linalg.lstsq(X, np.log(g[m]), rcond=None)
    if k >= -0.02:
        return {"exponent": float(-k), "eta": None}
    eta = float(np.exp((np.log(target_gap) - c) / k))
    return {"exponent": float(-k), "eta": eta}
