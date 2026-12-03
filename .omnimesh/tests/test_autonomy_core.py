import numpy as np

from autonomy import analysis as A
from autonomy import hypotheses as H
from autonomy import world as W
from autonomy.learner import HParams, Learner


def test_world_shapes_have_sane_volume_and_views():
    rng = np.random.default_rng(0)
    specs = [W.random_spec(rng, c, None, True) for c in W.ALL_SHAPES for _ in range(4)]
    b = W.make_batch(specs, rng)
    assert b.x.shape == (36, W.IN_DIM) and b.occ.shape == (36, W.R ** 3)
    for i, sp in enumerate(specs):
        assert 0.002 < b.occ[i].mean() < 0.35, sp.cat
        assert b.views[i, 0].max() <= 1.0 and (b.views[i, 0] > 0).any()
    assert (b.y[[i for i, s in enumerate(specs) if s.cat == W.HELDOUT]] == -1).all()
    assert (b.labeled[b.y == -1] == 0).all()


def test_world_is_deterministic():
    a = W.make_batch([W.Spec("torus", 0.8, 1.0, 0.4)])
    b = W.make_batch([W.Spec("torus", 0.8, 1.0, 0.4)])
    assert np.array_equal(a.x, b.x) and np.array_equal(a.occ, b.occ)


def test_silhouettes_match_geometry():
    b = W.make_batch([W.Spec("cube", 0.8)])
    occ = b.occ[0].reshape(W.R, W.R, W.R) > 0.5
    # front silhouette [i,j] is what the camera sees along k
    assert np.array_equal(b.sil[0, 0] > 0.5, occ.any(axis=2))
    assert np.array_equal(b.sil[0, 1] > 0.5, occ.any(axis=0))


def test_gradients_match_numerical():
    rng = np.random.default_rng(1)
    net = Learner(hidden=(8, 6), seed=3, dtype=np.float64)
    net.hp = HParams(dice_w=0.7, cls_w=0.6, sil_w=0.4)
    b = W.make_batch([W.random_spec(rng, c, None, True) for c in ["sphere", "torus", "table", "ellipsoid"]], rng)
    b.x, b.occ = b.x.astype(np.float64), b.occ.astype(np.float64)
    _, g = net.loss_and_grads(b)
    worst = 0.0
    for k in net.P:
        flat = net.P[k].reshape(-1)
        for ix in rng.choice(flat.size, 4, replace=False):
            old, h = flat[ix], 1e-5
            flat[ix] = old + h
            lp = net.loss_and_grads(b)[0]["loss"]
            flat[ix] = old - h
            lm = net.loss_and_grads(b)[0]["loss"]
            flat[ix] = old
            num, ana = (lp - lm) / (2 * h), g[k].reshape(-1)[ix]
            if abs(num) + abs(ana) > 1e-9:
                worst = max(worst, abs(num - ana) / (abs(num) + abs(ana)))
    assert worst < 1e-4


def test_learner_actually_learns():
    rng = np.random.default_rng(2)
    net = Learner(seed=1)
    cats = ["sphere", "cube", "cylinder"]
    val = W.make_batch([W.random_spec(np.random.default_rng(50 + i), cats[i % 3]) for i in range(45)])
    before = W.voxel_iou(net.predict(val.x)[0], val.occ).mean()
    for _ in range(120):
        net.train_step(W.make_batch([W.random_spec(rng, cats[rng.integers(3)]) for _ in range(32)], rng), rng)
    p, prob, _ = net.predict(val.x)
    assert W.voxel_iou(p, val.occ).mean() > before + 0.3
    assert (prob.argmax(1) == val.y).mean() > 0.8


def test_widen_preserves_function_and_keeps_training():
    rng = np.random.default_rng(3)
    net = Learner(hidden=(32, 16), seed=0)
    b = W.make_batch([W.random_spec(rng, "sphere") for _ in range(8)], rng)
    before = net.forward(b.x)[0]
    assert net.widen(16) == 48
    assert np.allclose(before, net.forward(b.x)[0], atol=1e-4)
    net.train_step(b, rng)           # optimizer state must have been extended consistently


def test_state_roundtrip(tmp_path):
    net = Learner(hidden=(16, 8), seed=0)
    rng = np.random.default_rng(0)
    net.train_step(W.make_batch([W.random_spec(rng, "cube") for _ in range(4)], rng), rng)
    net.save(tmp_path / "w.npz")
    other = Learner(hidden=(16, 8), seed=9)
    other.load(tmp_path / "w.npz")
    x = W.make_batch([W.Spec("cube")]).x
    assert np.allclose(net.forward(x)[0], other.forward(x)[0]) and other.step == net.step


def test_probe_is_per_class_ignores_dead_units_and_skips_constants():
    rng = np.random.default_rng(0)
    n = 600
    cats = np.array(["a", "b", "c"] * (n // 3))
    h = rng.normal(size=(n, 12))
    h[:, 5] = 0.0
    h[:, 6] = 1e-7 * rng.normal(size=n)               # near-dead unit: must not blow the probe up
    attrs = np.column_stack([h[:, 0] * 2 + 0.1 * rng.normal(size=n), np.ones(n), rng.normal(size=n)])
    out = A.probe_attributes(h, attrs, cats, ["a", "b", "c"], ["decodable", "const", "noise"])
    assert out["decodable"] > 0.9 and out["const"] is None and out["noise"] < 0.1
    h[0, 6] = 5.0                                     # one outlier on the near-dead unit
    assert A.probe_attributes(h, attrs, cats, ["a", "b", "c"], ["decodable", "const", "noise"])["decodable"] > 0.8


def test_power_law_forecast():
    steps = np.arange(100, 2000, 100)
    gap = 5 * steps ** -0.5
    fc = A.power_law_forecast(steps, gap, 0.05)
    assert abs(fc["exponent"] - 0.5) < 0.02 and abs(fc["eta"] - (5 / 0.05) ** 2) / 10000 < 0.05


def test_verdict_is_conservative():
    rng = np.random.default_rng(0)
    cats = np.array(["sphere", "cube"] * 50)
    ctl = {"iou": rng.uniform(0.6, 0.9, 100), "cats": cats}
    h = {"kind": "lr", "primary": "macro", "variant": {}}
    noise = {"iou": ctl["iou"] + rng.normal(0, 0.05, 100), "cats": cats}
    assert H.verdict(h, ctl, noise, ["sphere", "cube"], rng)["verdict"] != "accepted"
    better = {"iou": ctl["iou"] + 0.05 + rng.normal(0, 0.01, 100), "cats": cats}
    assert H.verdict(h, ctl, better, ["sphere", "cube"], rng)["verdict"] == "accepted"
    worse = {"iou": ctl["iou"] - 0.05, "cats": cats}
    assert H.verdict(h, ctl, worse, ["sphere", "cube"], rng)["verdict"] == "rejected"
    # a big gain overall but one class collapses must NOT be accepted
    mixed = {"iou": np.where(cats == "sphere", ctl["iou"] + 0.2, ctl["iou"] - 0.1), "cats": cats}
    assert H.verdict(h, ctl, mixed, ["sphere", "cube"], rng)["verdict"] != "accepted"


def test_propose_skips_tried_and_apply_variant():
    hp = HParams()
    ctx = {"weakest": ("torus", 0.4), "level": 3, "plateau": True, "gap": 0.2, "modes": {"bloat": 6}, "hidden": (192, 96), "underfit": True}
    c = H.propose(ctx, hp, set())
    assert {x["kind"] for x in c} >= {"boost", "lr", "aug", "dice", "grow"}
    keys = {x["key"] for x in c}
    assert not (keys & {x["key"] for x in H.propose(ctx, hp, keys)})
    net, ex = Learner(hidden=(16, 8)), __import__("autonomy.explorer", fromlist=["Explorer"]).Explorer()
    H.apply_variant(net, ex, {"lr_mult": 0.5, "boost": {"torus": 3.0}, "grow": 8, "sil_w": 0.3})
    assert net.hp.lr == 1e-3 and ex.boost["torus"] == 3.0 and net.hidden[0] == 24 and net.hp.sil_w == 0.3
