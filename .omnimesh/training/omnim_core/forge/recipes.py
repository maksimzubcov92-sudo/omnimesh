"""Parametric object recipes. Each recipe builds a Shape in Y-up space within about [-0.9, 0.9].

Minimum feature thickness is kept >= ~0.05 so it survives marching cubes at the default resolution.
"""
from __future__ import annotations

import math
import random

from .sdf import Shape

U = random.Random.uniform


def _legs(sh, rng, mat, x, z, y0, y1, r, style=None, k=0.0):
    style = style or rng.choice(["round", "square", "taper"])
    ymid, hh = (y0 + y1) / 2, abs(y1 - y0) / 2
    for sx in (1, -1):
        for sz in (1, -1):
            pos = (sx * x, ymid, sz * z)
            if style == "round":
                sh.add("cyl", (r, hh), pos, mat, k)
            elif style == "square":
                sh.add("box", (r, hh, r), pos, mat, k)
            else:
                sh.add("cone", (r * 1.3, hh), pos, mat, k, rot=(math.pi, 0, 0))


# ------------------------------------------------------------------ furniture
def chair(sh, rng):
    wood, fab = sh.mat(rng.choice(["wood", "paint", "metal"])), sh.mat(rng.choice(["fabric", "leather", "plastic"]))
    w, d = rng.uniform(0.3, 0.42), rng.uniform(0.3, 0.42)
    seat_y = rng.uniform(-0.2, 0.0)
    if rng.random() < 0.3:
        sh.add("cyl", (w, 0.045, ), (0, seat_y, 0), fab, 0.0)
    else:
        sh.add("box", (w, 0.05, d), (0, seat_y, 0), fab, 0.0)
    _legs(sh, rng, wood, w - 0.06, d - 0.06, -0.88, seat_y, rng.uniform(0.04, 0.06))
    if rng.random() < 0.85:
        bh = rng.uniform(0.3, 0.5)
        sh.add("box", (w, bh, 0.045), (0, seat_y + bh, -d + 0.04), wood if rng.random() < 0.5 else fab, 0.01)
        if rng.random() < 0.4:
            for i in (-1, 0, 1):
                sh.cut("box", (0.05, bh * 0.55, 0.2), (i * w * 0.5, seat_y + bh + 0.05, -d + 0.04))
    if rng.random() < 0.4:
        for sx in (1, -1):
            sh.add("box", (0.04, 0.04, d), (sx * (w + 0.0), seat_y + 0.22, 0), wood)
            sh.add("box", (0.04, 0.12, 0.04), (sx * w, seat_y + 0.1, d - 0.05), wood)


def table(sh, rng):
    wood, leg = sh.mat(rng.choice(["wood", "paint", "stone"])), sh.mat(rng.choice(["wood", "metal", "paint"]))
    w, d, top_y = rng.uniform(0.55, 0.85), rng.uniform(0.4, 0.8), rng.uniform(0.15, 0.45)
    if rng.random() < 0.4:
        sh.add("cyl", (w * 0.85, 0.05, ), (0, top_y, 0), wood, 0.0)
        if rng.random() < 0.5:
            sh.add("cyl", (0.09, (top_y + 0.85) / 2), (0, (top_y - 0.85) / 2, 0), leg, 0.04)
            sh.add("cyl", (0.4, 0.04), (0, -0.84, 0), leg, 0.06)
        else:
            _legs(sh, rng, leg, w * 0.55, w * 0.55, -0.85, top_y, 0.055)
    else:
        sh.add("box", (w, 0.05, d), (0, top_y, 0), wood, 0.0)
        _legs(sh, rng, leg, w - 0.1, d - 0.1, -0.85, top_y, rng.uniform(0.045, 0.07))
        if rng.random() < 0.5:
            sh.add("box", (w - 0.1, 0.05, 0.04), (0, top_y - 0.12, d - 0.1), leg)
            sh.add("box", (w - 0.1, 0.05, 0.04), (0, top_y - 0.12, -d + 0.1), leg)


def bookshelf(sh, rng):
    wood = sh.mat(rng.choice(["wood", "paint"]))
    w, h, d = rng.uniform(0.5, 0.75), rng.uniform(0.7, 0.88), rng.uniform(0.22, 0.32)
    sh.add("box", (w, h, d), (0, 0, 0), wood)
    rows = rng.randint(2, 4)
    t = 0.055
    inner_h = (2 * h - t * (rows + 1)) / rows
    for r in range(rows):
        y = -h + t + inner_h / 2 + r * (inner_h + t)
        cols = rng.randint(1, 2)
        cw = (2 * w - t * (cols + 1)) / cols
        for c in range(cols):
            x = -w + t + cw / 2 + c * (cw + t)
            sh.cut("box", (cw / 2, inner_h / 2, d), (x, y, d * 0.35))
            if rng.random() < 0.7:
                book = sh.mat(rng.choice(["paint", "fabric", "leather"]))
                n = rng.randint(2, 5)
                bw = cw / n
                for b in range(n):
                    bh = inner_h * rng.uniform(0.65, 0.95)
                    sh.add("box", (bw * 0.45, bh / 2, d * 0.6), (x - cw / 2 + bw * (b + 0.5), y - inner_h / 2 + bh / 2, d * 0.1), book if rng.random() < 0.5 else sh.mat("paint"))


def sofa(sh, rng):
    fab, leg = sh.mat(rng.choice(["fabric", "leather"])), sh.mat(rng.choice(["wood", "metal", "plastic"]))
    w, d = rng.uniform(0.7, 0.9), rng.uniform(0.3, 0.4)
    sh.add("box", (w, 0.13, d), (0, -0.55, 0), fab, 0.05, )
    sh.add("box", (w, 0.3, 0.1), (0, -0.2, -d + 0.05), fab, 0.05)
    for sx in (1, -1):
        sh.add("box", (0.1, 0.22, d), (sx * (w - 0.08), -0.35, 0), fab, 0.05)
    n_c = rng.randint(2, 3)
    for i in range(n_c):
        cw = (w - 0.2) / n_c
        sh.add("box", (cw - 0.01, 0.07, d - 0.1), (-(w - 0.2) + cw + i * 2 * cw, -0.38, 0.05), fab, 0.03)
    _legs(sh, rng, leg, w - 0.08, d - 0.08, -0.88, -0.65, 0.05, "round")


def lamp(sh, rng):
    base, shade = sh.mat(rng.choice(["metal", "wood", "ceramic"])), sh.mat(rng.choice(["fabric", "paint", "plastic"]))
    sh.add("cyl", (rng.uniform(0.22, 0.32), 0.05), (0, -0.85, 0), base, 0.04)
    sh.add("cyl", (0.055, 0.5), (0, -0.35, 0), base, 0.03)
    top = rng.uniform(0.9, 0.95)
    r0, r1 = rng.uniform(0.4, 0.55), rng.uniform(0.2, 0.35)
    sh.add("lathe", ([(0.1, r0), (top, r1)],), (0, 0, 0), shade, 0.0)
    sh.cut("lathe", ([(0.04, r0 - 0.05), (top + 0.1, r1 - 0.05)],), (0, 0, 0))


# ----------------------------------------------------------------- containers
def mug(sh, rng):
    c = sh.mat(rng.choice(["ceramic", "glossy", "metal"]))
    r, h = rng.uniform(0.4, 0.55), rng.uniform(0.4, 0.6)
    taper = rng.uniform(0.85, 1.1)
    sh.add("lathe", ([(-h, r * taper * 0.95), (0, r * (1 + taper) / 2), (h, r)],), (0, 0, 0), c, 0.0)
    sh.add("torus", (h * 0.55, 0.06), (r + 0.1, 0, 0), c, 0.03, rot=(math.pi / 2, 0, 0))
    sh.cut("cyl", (r - 0.07, h), (0, 0.07, 0))


def vase(sh, rng):
    c = sh.mat(rng.choice(["ceramic", "glossy", "stone"]))
    pts = [(-0.9, rng.uniform(0.2, 0.35))]
    n = rng.randint(3, 5)
    for i in range(n):
        pts.append((-0.9 + 1.8 * (i + 1) / (n + 1), rng.uniform(0.15, 0.55)))
    pts.append((0.9, rng.uniform(0.15, 0.3)))
    sh.add("lathe", (pts,), (0, 0, 0), c, 0.0)
    sh.cut("cyl", (max(0.07, pts[-1][1] - 0.07), 0.4), (0, 0.9, 0))


def bottle(sh, rng):
    c, cap = sh.mat(rng.choice(["glossy", "ceramic", "plastic"])), sh.mat(rng.choice(["metal", "plastic"]))
    r = rng.uniform(0.28, 0.4)
    sh.add("lathe", ([(-0.9, r * 0.9), (-0.8, r), (0.1, r), (0.35, r * 0.4), (0.7, r * 0.3), (0.78, r * 0.34)],), (0, 0, 0), c, 0.0)
    sh.add("cyl", (r * 0.4, 0.09), (0, 0.82, 0), cap, 0.01)


def bowl(sh, rng):
    c = sh.mat(rng.choice(["ceramic", "wood", "metal", "glossy"]))
    r = rng.uniform(0.6, 0.85)
    sh.add("ellipsoid", ((r, r * rng.uniform(0.5, 0.8), r),), (0, 0, 0), c)
    sh.cut("ellipsoid", ((r - 0.07, r * 0.65 - 0.05, r - 0.07),), (0, 0.06, 0))
    sh.cut("box", (2, 1, 2), (0, 1.0 + 0.05, 0))
    sh.add("cyl", (r * 0.4, 0.05), (0, -r * 0.55, 0), c, 0.03)


def teapot(sh, rng):
    c = sh.mat(rng.choice(["ceramic", "metal", "glossy"]))
    r = rng.uniform(0.5, 0.6)
    sh.add("ellipsoid", ((r, r * 0.8, r),), (0, -0.15, 0), c)
    sh.add("cyl", (r * 0.45, 0.05), (0, -0.15 - r * 0.8, 0), c, 0.03)
    sh.add("sphere", (r * 0.4,), (0, -0.15 + r * 0.78, 0), c, 0.04)
    sh.add("sphere", (0.09,), (0, -0.15 + r * 0.78 + r * 0.38, 0), c, 0.03)
    sh.capsule((r * 0.8, -0.35, 0), (r * 1.4, 0.15, 0), 0.075, c, 0.05)
    sh.add("torus", (r * 0.55, 0.06), (-r - 0.08, -0.1, 0), c, 0.04, rot=(math.pi / 2, 0, 0))


def bucket(sh, rng):
    c, h = sh.mat(rng.choice(["metal", "plastic", "paint"])), rng.uniform(0.5, 0.7)
    r0, r1 = rng.uniform(0.4, 0.55), rng.uniform(0.55, 0.75)
    sh.add("lathe", ([(-h, r0), (h, r1)],), (0, 0, 0), c, 0.0)
    sh.cut("lathe", ([(-h + 0.06, r0 - 0.06), (h + 0.2, r1 - 0.06 + 0.02)],), (0, 0, 0))
    sh.add("torus", (r1 * 0.95, 0.04), (0, h, 0), c, 0.02, rot=(math.pi * 0.0, 0, 0))


def jar(sh, rng):
    c, lid = sh.mat(rng.choice(["glossy", "ceramic"])), sh.mat(rng.choice(["metal", "wood", "plastic"]))
    r, h = rng.uniform(0.4, 0.55), rng.uniform(0.4, 0.55)
    sh.add("lathe", ([(-h, r * 0.92), (-h + 0.1, r), (h * 0.7, r), (h, r * 0.7)],), (0, -0.1, 0), c, 0.0)
    sh.cut("lathe", ([(-h + 0.07, r - 0.07), (h * 0.7, r - 0.07), (h + 0.1, r * 0.7 - 0.07)],), (0, -0.07, 0))
    sh.add("cyl", (r * 0.75, 0.07), (0, h - 0.1 + 0.07, 0), lid, 0.02)
    sh.add("sphere", (0.09,), (0, h + 0.1, 0), lid, 0.03)


# ---------------------------------------------------------------------- tools
def hammer(sh, rng):
    wood, steel = sh.mat("wood"), sh.mat("metal")
    sh.add("cyl", (0.06, 0.65), (0, -0.2, 0), wood, 0.0)
    sh.add("box", (0.28, 0.12, 0.12), (0.12, 0.55, 0), steel, 0.02)
    sh.add("cone", (0.1, 0.15), (-0.3, 0.55, 0), steel, 0.03, rot=(0, 0, math.pi / 2))
    sh.add("cyl", (0.065, 0.12), (0, -0.78, 0), sh.mat("rubber"), 0.02)


def screwdriver(sh, rng):
    grip, steel = sh.mat(rng.choice(["plastic", "rubber", "wood"])), sh.mat("metal")
    sh.add("lathe", ([(-0.9, 0.12), (-0.8, 0.2), (-0.4, 0.2), (-0.15, 0.12)],), (0, 0, 0), grip, 0.0)
    sh.add("cyl", (0.055, 0.5), (0, 0.3, 0), steel, 0.01)
    sh.add("cone", (0.09, 0.08), (0, 0.85, 0), steel, 0.0, rot=(math.pi, 0, 0))


def wrench(sh, rng):
    m = sh.mat("metal")
    L = rng.uniform(0.55, 0.75)
    sh.add("box", (0.1, L, 0.05), (0, 0, 0), m, 0.04)
    sh.add("cyl", (0.2, 0.05), (0, L, 0), m, 0.05, rot=(math.pi / 2, 0, 0))
    sh.add("cyl", (0.17, 0.05), (0, -L, 0), m, 0.05, rot=(math.pi / 2, 0, 0))
    sh.cut("cyl", (0.11, 0.2), (0, L + 0.05, 0), rot=(math.pi / 2, 0, 0))
    sh.cut("box", (0.09, 0.14, 0.2), (0, L + 0.22, 0))
    sh.cut("cyl", (0.09, 0.2), (0, -L, 0), rot=(math.pi / 2, 0, 0))


def axe(sh, rng):
    wood, steel = sh.mat("wood"), sh.mat("metal")
    sh.add("cyl", (0.055, 0.8), (0, -0.05, 0), wood, 0.0)
    sh.add("prism", (0.3, 0.45, 0.07), (0.0, 0.0, 0), steel, 0.03, rot=(0, 0, -math.pi / 2), mirror="")
    sh.cut("sphere", (0.14,), (0.08, 0.55, 0))
    sh.add("box", (0.12, 0.2, 0.09), (0, 0.45, 0), steel, 0.02)


# ----------------------------------------------------------------- electronics
def laptop(sh, rng):
    body, screen = sh.mat(rng.choice(["metal", "plastic", "paint"])), sh.mat("rubber")
    w, d = rng.uniform(0.6, 0.8), rng.uniform(0.42, 0.52)
    tilt = rng.uniform(0.15, 0.55)  # lid leaning back from vertical (radians)
    sh.add("box", (w, 0.035, d), (0, -0.4, 0), body)
    sh.cut("box", (w - 0.12, 0.02, d * 0.4), (0, -0.37, d * 0.2))
    hinge_y, hinge_z, lid = -0.365, -d, d * 0.95
    centre = (0, hinge_y + lid * math.cos(tilt), hinge_z - lid * math.sin(tilt))
    sh.add("box", (w, lid, 0.03), centre, body, 0.0, rot=(-tilt, 0, 0))
    inner = (centre[0], centre[1] + 0.02 * math.sin(tilt), centre[2] + 0.025 * math.cos(tilt))
    sh.add("box", (w - 0.07, lid - 0.07, 0.012), inner, screen, 0.0, rot=(-tilt, 0, 0))


def phone(sh, rng):
    body, glass = sh.mat(rng.choice(["metal", "paint", "plastic"])), sh.mat("rubber")
    w, h = rng.uniform(0.24, 0.3), rng.uniform(0.5, 0.62)
    sh.add("box", (w, h, 0.05), (0, 0, 0), body)
    sh.add("box", (w - 0.03, h - 0.03, 0.02), (0, 0, 0.045), glass)
    sh.add("cyl", (0.1, 0.03), (-w * 0.4, h * 0.75, -0.06), sh.mat("rubber"), 0.0, rot=(math.pi / 2, 0, 0))


def monitor(sh, rng):
    body, screen = sh.mat(rng.choice(["plastic", "metal"])), sh.mat("rubber")
    w = rng.uniform(0.6, 0.85)
    h = w * rng.uniform(0.5, 0.62)
    sh.add("box", (w, h, 0.045), (0, 0.2, 0), body, 0.02)
    sh.add("box", (w - 0.05, h - 0.05, 0.02), (0, 0.2, 0.04), screen)
    sh.add("box", (0.07, 0.25, 0.05), (0, -0.2, -0.04), body, 0.02)
    sh.add("cyl", (0.26, 0.03), (0, -0.55, 0), body, 0.02)


def speaker(sh, rng):
    body, cone = sh.mat(rng.choice(["wood", "paint", "plastic"])), sh.mat("rubber")
    w, h, d = rng.uniform(0.3, 0.42), rng.uniform(0.55, 0.8), rng.uniform(0.25, 0.35)
    sh.add("box", (w, h, d), (0, 0, 0), body, 0.0)
    for y, r in ((h * 0.45, w * 0.45), (-h * 0.3, w * 0.7)):
        sh.cut("cyl", (r, 0.04), (0, y, d), rot=(math.pi / 2, 0, 0))
        sh.add("cyl", (r - 0.04, 0.03), (0, y, d - 0.035), cone, 0.0, rot=(math.pi / 2, 0, 0))


def camera(sh, rng):
    body, lens = sh.mat(rng.choice(["plastic", "metal"])), sh.mat("metal")
    sh.add("box", (0.55, 0.3, 0.2), (0, -0.05, 0), body, 0.04)
    sh.add("box", (0.13, 0.08, 0.1), (0.0, 0.3, -0.02), body, 0.02)
    sh.add("cyl", (0.24, 0.22), (0.03, -0.04, 0.3), lens, 0.02, rot=(math.pi / 2, 0, 0))
    sh.add("box", (0.14, 0.26, 0.17), (-0.5, -0.05, 0.02), sh.mat("rubber"), 0.04)


def robot(sh, rng):
    body, accent = sh.mat(rng.choice(["metal", "paint", "plastic"])), sh.mat(rng.choice(["paint", "glossy"]))
    sh.add("box", (0.3, 0.33, 0.22), (0, -0.1, 0), body, 0.05)
    sh.add("box", (0.22, 0.2, 0.2), (0, 0.45, 0), body, 0.06)
    sh.add("sphere", (0.055,), (0.09, 0.5, 0.18), accent, 0.0, mirror="x")
    sh.capsule((0.0, 0.62, 0), (0.0, 0.85, 0), 0.03, accent)
    sh.add("sphere", (0.06,), (0, 0.88, 0), accent)
    for sx in (1, -1):
        sh.capsule((sx * 0.36, 0.1, 0), (sx * 0.5, -0.35, 0.05), 0.07, accent, 0.03)
        sh.capsule((sx * 0.15, -0.4, 0), (sx * 0.17, -0.8, 0), 0.08, accent, 0.03)
        sh.add("box", (0.12, 0.05, 0.17), (sx * 0.17, -0.85, 0.05), body, 0.02)


def remote(sh, rng):
    body, btn = sh.mat(rng.choice(["plastic", "rubber"])), sh.mat(rng.choice(["rubber", "paint"]))
    sh.add("box", (0.14, 0.85, 0.05), (0, 0, 0), body, 0.0)
    for i in range(rng.randint(3, 6)):
        y = 0.6 - i * 0.2
        sh.add("sphere", (0.065,), (rng.choice([-0.05, 0.05]), y, 0.045), btn, 0.01)


# ------------------------------------------------------------------- vehicles
def _wheels(sh, rng, xs, zs, y, r, w, tire, rim):
    for x in xs:
        for z in zs:
            sh.add("cyl", (r, w), (x, y, z), tire, 0.02, rot=(math.pi / 2, 0, 0))
            sh.add("cyl", (r * 0.55, w + 0.02), (x, y, z), rim, 0.0, rot=(math.pi / 2, 0, 0))


def car(sh, rng):
    paint, glass, tire, rim = sh.mat("paint"), sh.mat("glossy"), sh.mat("rubber"), sh.mat("metal")
    L, W = rng.uniform(0.75, 0.9), rng.uniform(0.33, 0.4)
    sh.add("box", (L, 0.16, W), (0, -0.28, 0), paint, 0.05)
    sh.add("box", (L * rng.uniform(0.4, 0.55), 0.15, W - 0.04), (rng.uniform(-0.2, 0.05), -0.05, 0), glass, 0.08)
    r = rng.uniform(0.17, 0.22)
    for sx in (1, -1):
        for sz in (1, -1):
            sh.cut("cyl", (r + 0.04, 0.1), (sx * L * 0.58, -0.45, sz * (W - 0.02)), rot=(math.pi / 2, 0, 0))
    _wheels(sh, rng, (L * 0.58, -L * 0.58), (W - 0.02, -(W - 0.02)), -0.45, r, 0.07, tire, rim)


def truck(sh, rng):
    cab, cargo, tire, rim = sh.mat("paint"), sh.mat(rng.choice(["paint", "metal"])), sh.mat("rubber"), sh.mat("metal")
    sh.add("box", (0.95, 0.07, 0.33), (0, -0.4, 0), cab, 0.0)
    sh.add("box", (0.28, 0.25, 0.32), (0.65, -0.1, 0), cab, 0.05)
    sh.add("box", (0.55, 0.3, 0.32), (-0.3, -0.05, 0), cargo, 0.03)
    _wheels(sh, rng, (0.6, -0.5, -0.2), (0.34, -0.34), -0.5, 0.17, 0.07, tire, rim)


def boat(sh, rng):
    hull, cabin = sh.mat("paint"), sh.mat(rng.choice(["paint", "wood", "plastic"]))
    sh.add("ellipsoid", ((0.9, 0.4, 0.38),), (0, -0.2, 0), hull)
    sh.cut("box", (2, 0.5, 2), (0, 0.3, 0))
    sh.cut("ellipsoid", ((0.78, 0.3, 0.28),), (0, 0.0, 0))
    sh.add("box", (0.22, 0.17, 0.2), (0.15, 0.0, 0), cabin, 0.03)
    sh.add("cyl", (0.04, 0.4), (-0.25, 0.25, 0), cabin) if rng.random() < 0.6 else None


def airplane(sh, rng):
    body, wing = sh.mat("paint"), sh.mat(rng.choice(["paint", "metal"]))
    sh.capsule((-0.65, 0, 0), (0.65, 0, 0), 0.14, body)
    sh.add("box", (0.17, 0.03, 0.85), (0.05, -0.03, 0), wing, 0.01)
    sh.add("box", (0.1, 0.03, 0.3), (-0.6, 0.0, 0), wing, 0.01)
    sh.add("box", (0.1, 0.22, 0.03), (-0.6, 0.18, 0), wing, 0.01)
    sh.add("cyl", (0.17, 0.02), (0.74, 0, 0), sh.mat("metal"), 0.0, rot=(0, 0, math.pi / 2))


# --------------------------------------------------------------------- nature
def rock(sh, rng):
    st = sh.mat(rng.choice(["stone", "concrete"]))
    r = rng.uniform(0.5, 0.85)
    sh.add("ellipsoid", ((r, r * rng.uniform(0.5, 0.9), r * rng.uniform(0.6, 1.0)),), (0, 0, 0), st)
    sh.displace(sh.noise(rng.randint(2, 4), 4), rng.uniform(0.12, 0.25))
    sh.cut("box", (2, 1, 2), (0, -0.65 * r - 0.5 + 0.0, 0)) if rng.random() < 0.7 else None


def fruit(sh, rng):
    skin, stem, leaf = sh.mat("fruit"), sh.mat("wood"), sh.mat("leaf")
    kind = rng.choice(["apple", "pear", "lemon", "round"])
    r = rng.uniform(0.5, 0.65)
    if kind == "pear":
        sh.add("lathe", ([(-0.6, 0.0), (-0.55, 0.3), (-0.2, 0.5), (0.1, 0.38), (0.4, 0.2), (0.62, 0.0)],), (0, 0, 0), skin, 0.0)
    elif kind == "lemon":
        sh.add("ellipsoid", ((r * 0.75, r, r * 0.75),), (0, 0, 0), skin)
        sh.add("sphere", (0.08,), (0, r, 0), skin, 0.08)
    else:
        sh.add("ellipsoid", ((r, r * rng.uniform(0.85, 1.0), r),), (0, 0, 0), skin)
        if kind == "apple":
            sh.cut("sphere", (0.22,), (0, r * 0.95 + 0.06, 0), 0.1)
    top = 0.6 if kind == "pear" else r * 0.9
    sh.capsule((0, top - 0.1, 0), (0.03, top + 0.2, 0), 0.04, stem, 0.04)
    if rng.random() < 0.7:
        sh.add("ellipsoid", ((0.2, 0.04, 0.1),), (0.2, top + 0.1, 0), leaf, 0.03, rot=(0, 0, 0.4))
    sh.displace(sh.noise(3, 2), 0.02)


def mushroom(sh, rng):
    cap, stalk = sh.mat(rng.choice(["fruit", "paint", "leather"])), sh.mat("dough")
    r = rng.uniform(0.6, 0.85)
    sh.add("ellipsoid", ((r, r * 0.55, r),), (0, 0.15, 0), cap)
    sh.cut("box", (2, 1, 2), (0, 0.15 - 1.0, 0))
    sh.add("lathe", ([(-0.85, 0.2), (-0.4, 0.14), (0.1, 0.16)],), (0, 0, 0), stalk, 0.05)
    sh.displace(sh.noise(3, 2), 0.02)


def plant_pot(sh, rng):
    pot, leaf = sh.mat(rng.choice(["ceramic", "brick", "plastic"])), sh.mat("leaf")
    sh.add("lathe", ([(-0.9, 0.3), (-0.15, 0.42), (-0.1, 0.45)],), (0, 0, 0), pot, 0.0)
    sh.cut("cyl", (0.37, 0.1), (0, -0.05, 0))
    if rng.random() < 0.5:
        sh.add("cyl", (0.17, 0.5), (0, 0.4, 0), leaf, 0.0, )
        for sx, y in ((1, 0.35), (-1, 0.5)):
            sh.capsule((sx * 0.1, y, 0), (sx * 0.4, y, 0), 0.09, leaf, 0.05)
            sh.capsule((sx * 0.4, y, 0), (sx * 0.4, y + 0.3, 0), 0.09, leaf, 0.05)
    else:
        for i in range(rng.randint(4, 7)):
            a = rng.uniform(0, 2 * math.pi)
            ln = rng.uniform(0.45, 0.65)
            sh.add("ellipsoid", ((ln, 0.04, 0.15),), (math.cos(a) * ln * 0.7, 0.1 + rng.uniform(0, 0.15), math.sin(a) * ln * 0.7), leaf, 0.05, rot=(0, -a, rng.uniform(0.2, 0.6)))
        sh.add("cyl", (0.06, 0.15), (0, -0.0, 0), leaf, 0.04)


def tree_toy(sh, rng):
    wood, foliage = sh.mat("wood"), sh.mat("leaf")
    sh.add("cyl", (0.1, 0.45), (0, -0.4, 0), wood, 0.0)
    sh.add("cyl", (0.35, 0.04), (0, -0.88, 0), wood, 0.02)
    for i in range(rng.randint(3, 5)):
        sh.add("sphere", (rng.uniform(0.25, 0.4),), (rng.uniform(-0.25, 0.25), 0.1 + 0.18 * i, rng.uniform(-0.25, 0.25)), foliage, 0.1)
    sh.displace(sh.noise(5, 3), 0.04)


def pumpkin(sh, rng):
    skin, stem = sh.mat("fruit"), sh.mat("wood")
    r = rng.uniform(0.6, 0.8)
    ribs = rng.randint(8, 14)
    theta = _theta(sh)
    from .sdf import sd_ellipsoid
    p = sh.g.local()
    f = sd_ellipsoid(p, (r, r * 0.8, r)) - 0.05 * (1 + __import__("numpy").cos(theta * ribs)) * 0.5
    sh.add_field(f.astype("float32"), skin)
    sh.add("cyl", (0.07, 0.12), (0, r * 0.8 + 0.05, 0), stem, 0.05)


def _theta(sh):
    import numpy as np
    return np.arctan2(sh.g.Z, sh.g.X)


# ------------------------------------------------------------------ creatures
def quadruped(sh, rng):
    fur, dark = sh.mat("fur"), sh.mat("fur")
    L = rng.uniform(0.4, 0.55)
    th = rng.uniform(0.2, 0.3)
    leg_r = rng.uniform(0.07, 0.1)
    sh.add("ellipsoid", ((L, th, th * 0.9),), (0, 0.0, 0), fur, 0.0)
    ny = rng.uniform(0.15, 0.4)
    sh.capsule((L * 0.7, 0.05, 0), (L * 0.95, 0.05 + ny, 0), th * 0.45, fur, 0.1)
    hx = L * 0.95 + 0.12
    sh.add("ellipsoid", ((0.2, 0.15, 0.14),), (hx, 0.05 + ny, 0), fur, 0.08)
    sh.add("ellipsoid", ((0.13, 0.08, 0.08),), (hx + 0.18, 0.02 + ny, 0), dark, 0.05)
    sh.add("cone", (0.07, 0.1), (hx - 0.03, 0.05 + ny + 0.2, 0.09), dark, 0.03, mirror="")
    sh.add("cone", (0.07, 0.1), (hx - 0.03, 0.05 + ny + 0.2, -0.09), dark, 0.03)
    for sx in (1, -1):
        for sz in (1, -1):
            sh.capsule((sx * L * 0.6, -0.05, sz * th * 0.6), (sx * L * 0.62, -0.88, sz * th * 0.65), leg_r, fur, 0.05)
    sh.capsule((-L * 0.9, 0.0, 0), (-L - 0.15, 0.2 + rng.uniform(-0.1, 0.25), 0), 0.055, dark, 0.05)


def bird(sh, rng):
    b, beak, leg = sh.mat("fur"), sh.mat("plastic"), sh.mat("metal")
    sh.add("ellipsoid", ((0.5, 0.38, 0.35),), (0, -0.1, 0), b)
    sh.add("sphere", (0.2,), (0.4, 0.28, 0), b, 0.1)
    sh.add("cone", (0.09, 0.14), (0.7, 0.26, 0), beak, 0.02, rot=(0, 0, -math.pi / 2))
    for sz in (1, -1):
        sh.add("ellipsoid", ((0.32, 0.07, 0.17),), (-0.05, -0.05, sz * 0.38), b, 0.06)
        sh.capsule((0.0, -0.4, sz * 0.12), (0.02, -0.86, sz * 0.12), 0.045, leg, 0.02)
    sh.add("ellipsoid", ((0.28, 0.06, 0.16),), (-0.65, -0.05, 0), b, 0.05, rot=(0, 0, 0.35))


def fish(sh, rng):
    b, fin = sh.mat("glossy"), sh.mat("glossy")
    sh.add("ellipsoid", ((0.65, 0.33, 0.17),), (0, 0, 0), b)
    sh.add("prism", (0.3, 0.38, 0.04), (-0.55, 0.0, 0), fin, 0.05, rot=(0, 0, math.pi / 2))
    sh.add("prism", (0.22, 0.22, 0.03), (0.0, 0.28, 0), fin, 0.04)
    sh.add("sphere", (0.05,), (0.45, 0.07, 0.14), sh.mat("rubber"), 0.0, mirror="z")


def snowman(sh, rng):
    snow, coat, hat = sh.mat("plastic"), sh.mat("rubber"), sh.mat("fabric")
    snow = sh.mat("concrete")
    sh.add("sphere", (0.5,), (0, -0.4, 0), snow, 0.05)
    sh.add("sphere", (0.38,), (0, 0.25, 0), snow, 0.05)
    sh.add("sphere", (0.27,), (0, 0.78, 0), snow, 0.05)
    sh.add("cone", (0.06, 0.15), (0.26, 0.78, 0), sh.mat("paint"), 0.02, rot=(0, 0, -math.pi / 2))
    sh.add("cyl", (0.2, 0.02), (0, 0.98, 0), hat, 0.0)
    sh.add("sphere", (0.05,), (0.2, 0.86, 0.1), coat, 0.0, mirror="")
    for sz in (1, -1):
        sh.capsule((0, 0.35, sz * 0.3), (0, 0.55, sz * 0.7), 0.045, sh.mat("wood"), 0.03)


def humanoid(sh, rng):
    skin, cloth, pants = sh.mat("leather"), sh.mat("fabric"), sh.mat("fabric")
    sh.capsule((0, 0.0, 0), (0, 0.3, 0), 0.2, cloth, 0.05)
    sh.add("sphere", (0.17,), (0, 0.78, 0), skin, 0.05)
    sh.capsule((0, 0.45, 0), (0, 0.6, 0), 0.07, skin, 0.05)
    for sz in (1, -1):
        sh.capsule((0, 0.35, sz * 0.25), (0.05, -0.1, sz * 0.38), 0.065, cloth, 0.05)
        sh.capsule((0, -0.1, sz * 0.11), (0, -0.85, sz * 0.12), 0.08, pants, 0.04)
    sh.add("box", (0.14, 0.04, 0.07), (0.07, -0.88, 0.12), sh.mat("leather"), 0.02, mirror="z")


# ---------------------------------------------------------------- architecture
def house(sh, rng):
    wall, roof, door = sh.mat(rng.choice(["brick", "concrete", "paint"])), sh.mat(rng.choice(["brick", "wood", "stone"])), sh.mat("wood")
    w, d, h = rng.uniform(0.5, 0.7), rng.uniform(0.4, 0.55), rng.uniform(0.3, 0.45)
    sh.add("box", (w, h, d), (0, -0.9 + h, 0), wall, 0.0)
    rh = rng.uniform(0.35, 0.5)
    sh.add("prism", (d + 0.06, rh, w + 0.06), (0, -0.9 + 2 * h, 0), roof, 0.0, rot=(0, math.pi / 2, 0))
    sh.cut("box", (0.12, 0.2, 0.06), (rng.uniform(-w * 0.4, w * 0.4), -0.9 + 0.2, d))
    for sx in (-1, 1):
        sh.cut("box", (0.09, 0.09, 0.05), (sx * w * 0.55, -0.9 + h + 0.05, d))
    if rng.random() < 0.6:
        sh.add("box", (0.07, 0.2, 0.07), (w * 0.45, -0.9 + 2 * h + rh * 0.5, -d * 0.3), wall, 0.0)


def castle(sh, rng):
    st, roof = sh.mat(rng.choice(["stone", "brick", "concrete"])), sh.mat(rng.choice(["paint", "brick"]))
    s = rng.uniform(0.5, 0.65)
    th = rng.uniform(0.4, 0.55)
    for sx in (1, -1):
        for sz in (1, -1):
            sh.add("cyl", (0.17, th + 0.1), (sx * s, -0.9 + th + 0.1, sz * s), st, 0.0)
            sh.add("cone", (0.24, 0.17), (sx * s, -0.9 + 2 * th + 0.27, sz * s), roof, 0.0)
    wh = th * 0.75
    for x, z, hx, hz in ((0, s, s, 0.06), (0, -s, s, 0.06), (s, 0, 0.06, s), (-s, 0, 0.06, s)):
        sh.add("box", (hx, wh, hz), (x, -0.9 + wh, z), st, 0.0)
    sh.add("box", (0.22, th * 1.05, 0.22), (0, -0.9 + th * 1.05, 0), st, 0.0)
    sh.add("cone", (0.3, 0.2), (0, -0.9 + 2.1 * th + 0.18, 0), roof, 0.0)
    sh.cut("box", (0.1, 0.18, 0.1), (0, -0.9 + 0.18, s))


def arch(sh, rng):
    st = sh.mat(rng.choice(["stone", "brick", "concrete"]))
    w, h = rng.uniform(0.6, 0.85), rng.uniform(0.5, 0.75)
    d = rng.uniform(0.2, 0.3)
    sh.add("box", (w, h, d), (0, -0.9 + h, 0), st, 0.0)
    r = rng.uniform(0.28, 0.4)
    sh.cut("cyl", (r, d + 0.1), (0, -0.9 + h * 0.8, 0), rot=(math.pi / 2, 0, 0))
    sh.cut("box", (r, h * 0.4, d + 0.1), (0, -0.9 + h * 0.4 - 0.02, 0))
    sh.displace(sh.noise(5, 2), 0.01)


def lighthouse(sh, rng):
    tower, top, lamp = sh.mat("paint"), sh.mat("paint"), sh.mat("glossy")
    sh.add("lathe", ([(-0.9, 0.42), (0.35, 0.22)],), (0, 0, 0), tower, 0.0)
    sh.add("cyl", (0.3, 0.04), (0, 0.38, 0), top, 0.01)
    sh.add("cyl", (0.17, 0.12), (0, 0.5, 0), lamp, 0.0)
    sh.add("cone", (0.27, 0.15), (0, 0.76, 0), top, 0.0)


# ------------------------------------------------------------------------ food
def donut(sh, rng):
    dough, icing = sh.mat("dough"), sh.mat(rng.choice(["glossy", "paint"]))
    R = rng.uniform(0.5, 0.6)
    sh.add("torus", (R, 0.27), (0, -0.3, 0), dough, 0.0)
    sh.add("torus", (R, 0.285), (0, -0.25, 0), icing, 0.0)
    sh.displace(sh.noise(4, 2), 0.02)


def cake(sh, rng):
    sponge, frosting, cherry = sh.mat("dough"), sh.mat(rng.choice(["glossy", "paint"])), sh.mat("fruit")
    y = -0.85
    r = rng.uniform(0.55, 0.7)
    for i in range(rng.randint(1, 3)):
        h = rng.uniform(0.17, 0.25)
        sh.add("cyl", (r, h), (0, y + h, 0), sponge if i % 2 == 0 else frosting, 0.02)
        y += 2 * h
        r *= rng.uniform(0.7, 0.9)
    sh.add("sphere", (0.09,), (0, y + 0.07, 0), cherry, 0.02)


def bread(sh, rng):
    crust = sh.mat("dough")
    sh.add("ellipsoid", ((0.78, 0.4, 0.38),), (0, -0.3, 0), crust)
    sh.displace(sh.noise(4, 3), 0.04)
    for i in range(3):
        sh.cut("box", (0.02, 0.1, 0.5), (-0.4 + i * 0.4, 0.1, 0), rot=(0.0, 0.0, 0.5))


def burger(sh, rng):
    bun, patty, green, cheese = sh.mat("dough"), sh.mat("leather"), sh.mat("leaf"), sh.mat("paint")
    sh.add("cyl", (0.62, 0.1), (0, -0.7, 0), bun, 0.06)
    sh.add("cyl", (0.64, 0.1), (0, -0.48, 0), patty, 0.03)
    sh.add("box", (0.6, 0.03, 0.6), (0, -0.33, 0), cheese, 0.0, rot=(0, 0.78, 0))
    sh.add("cyl", (0.66, 0.04), (0, -0.25, 0), green, 0.02)
    sh.add("ellipsoid", ((0.65, 0.4, 0.65),), (0, -0.15, 0), bun, 0.05)
    sh.cut("box", (2, 0.5, 2), (0, -0.2 - 0.5, 0))
    sh.displace(sh.noise(4, 2), 0.015)


# --------------------------------------------------------------- toys / misc
def chess_piece(sh, rng):
    m = sh.mat(rng.choice(["wood", "glossy", "stone", "plastic"]))
    kind = rng.choice(["pawn", "rook", "bishop"])
    base = [(-0.9, 0.38), (-0.8, 0.42), (-0.7, 0.34), (-0.55, 0.2)]
    if kind == "pawn":
        sh.add("lathe", (base + [(-0.1, 0.14), (0.0, 0.26)],), (0, 0, 0), m, 0.0)
        sh.add("sphere", (0.28,), (0, 0.3, 0), m, 0.05)
    elif kind == "rook":
        sh.add("lathe", (base + [(0.1, 0.22), (0.4, 0.3), (0.65, 0.34), (0.8, 0.34)],), (0, 0, 0), m, 0.0)
        for i in range(4):
            a = i * math.pi / 2
            sh.cut("box", (0.1, 0.12, 0.1), (math.cos(a) * 0.3, 0.8, math.sin(a) * 0.3))
    else:
        sh.add("lathe", (base + [(0.0, 0.14), (0.3, 0.22), (0.55, 0.2), (0.7, 0.05)],), (0, 0, 0), m, 0.0)
        sh.add("sphere", (0.1,), (0, 0.8, 0), m, 0.04)


def dumbbell(sh, rng):
    m, g = sh.mat("metal"), sh.mat("rubber")
    sh.add("cyl", (0.07, 0.6), (0, 0, 0), m, 0.0, rot=(0, 0, math.pi / 2))
    for sx in (1, -1):
        for i, r in enumerate((0.35, 0.28)):
            sh.add("cyl", (r, 0.07), (sx * (0.4 + i * 0.16), 0, 0), g, 0.03, rot=(0, 0, math.pi / 2))


def trophy(sh, rng):
    gold, base = sh.mat("metal"), sh.mat(rng.choice(["wood", "stone"]))
    sh.add("box", (0.4, 0.1, 0.4), (0, -0.8, 0), base, 0.02)
    sh.add("cyl", (0.09, 0.3), (0, -0.4, 0), gold, 0.05)
    sh.add("lathe", ([(0.0, 0.1), (0.15, 0.45), (0.6, 0.5), (0.85, 0.52)],), (0, 0, 0), gold, 0.0)
    sh.cut("lathe", ([(0.2, 0.2), (0.6, 0.42), (0.95, 0.46)],), (0, 0.0, 0))
    for sz in (1, -1):
        sh.add("torus", (0.2, 0.05), (0.0, 0.5, sz * 0.62), gold, 0.04, rot=(math.pi / 2, 0, 0))


def blocks(sh, rng):
    n = rng.randint(3, 5)
    y = -0.85
    for i in range(n):
        m = sh.mat(rng.choice(["paint", "plastic", "wood"]))
        s = rng.uniform(0.28, 0.42)
        x, z = rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12)
        kind = rng.choice(["box", "cyl", "box"])
        if kind == "box":
            sh.add("box", (s, s * rng.uniform(0.6, 1), s), (x, y + s * 0.8, z), m, 0.0, rot=(0, rng.uniform(0, 1.5), 0))
        else:
            sh.add("cyl", (s, s * 0.8), (x, y + s * 0.8, z), m, 0.0)
        y += s * 1.6 - 0.02


def gear(sh, rng):
    m = sh.mat("metal")
    import numpy as np
    n = rng.randint(8, 16)
    R, depth = rng.uniform(0.6, 0.75), 0.09
    theta = _theta(sh)
    rho = np.sqrt(sh.g.X ** 2 + sh.g.Z ** 2)
    wave = np.tanh(6.0 * np.sin(n * theta))
    f = np.maximum(rho - (R + depth * 0.5 * wave), np.abs(sh.g.Y) - 0.11)
    sh.add_field(f.astype(np.float32), m)
    sh.cut("cyl", (R * 0.25, 0.3), (0, 0, 0))
    for i in range(rng.randint(0, 6)):
        a = i * 2 * math.pi / 6
        sh.cut("cyl", (0.09, 0.3), (math.cos(a) * R * 0.6, 0, math.sin(a) * R * 0.6)) if rng.random() < 0.8 else None


def sculpture(sh, rng):
    """Abstract CSG blob: randomised union/subtraction of primitives (shape-diversity regulariser)."""
    mats = [sh.mat(rng.choice(["paint", "metal", "ceramic", "wood", "stone", "plastic", "glossy"])) for _ in range(3)]
    n = rng.randint(3, 6)
    for i in range(n):
        pos = (rng.uniform(-0.45, 0.45), rng.uniform(-0.45, 0.45), rng.uniform(-0.45, 0.45))
        rot = (rng.uniform(0, 3), rng.uniform(0, 3), rng.uniform(0, 3))
        kind = rng.choice(["sphere", "box", "cyl", "torus", "ellipsoid", "cone"])
        s = rng.uniform(0.22, 0.45)
        params = {"sphere": (s,), "box": (s, s * rng.uniform(0.5, 1), s * rng.uniform(0.5, 1)), "cyl": (s * 0.7, s),
                  "torus": (s, s * 0.35), "ellipsoid": ((s, s * rng.uniform(0.5, 1), s * rng.uniform(0.5, 1)),), "cone": (s, s)}[kind]
        sh.add(kind, params, pos, rng.choice(mats), rng.uniform(0.0, 0.15), rot)
    if rng.random() < 0.7:
        sh.cut("sphere", (rng.uniform(0.15, 0.28),), (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)), 0.05)
    if rng.random() < 0.5:
        sh.displace(sh.noise(4, 2), 0.02)


CATALOG: dict[str, dict] = {
    "furniture": {"chair": chair, "table": table, "bookshelf": bookshelf, "sofa": sofa, "lamp": lamp},
    "containers": {"mug": mug, "vase": vase, "bottle": bottle, "bowl": bowl, "teapot": teapot, "bucket": bucket, "jar": jar},
    "tools": {"hammer": hammer, "screwdriver": screwdriver, "wrench": wrench, "axe": axe},
    "electronics": {"laptop": laptop, "phone": phone, "monitor": monitor, "speaker": speaker, "camera": camera, "robot": robot, "remote": remote},
    "vehicles": {"car": car, "truck": truck, "boat": boat, "airplane": airplane},
    "nature": {"rock": rock, "fruit": fruit, "mushroom": mushroom, "plant_pot": plant_pot, "tree_toy": tree_toy, "pumpkin": pumpkin},
    "creatures": {"quadruped": quadruped, "bird": bird, "fish": fish, "snowman": snowman, "humanoid": humanoid},
    "architecture": {"house": house, "castle": castle, "arch": arch, "lighthouse": lighthouse},
    "food": {"donut": donut, "cake": cake, "bread": bread, "burger": burger},
    "toys": {"chess_piece": chess_piece, "dumbbell": dumbbell, "trophy": trophy, "blocks": blocks, "gear": gear},
    "abstract": {"sculpture": sculpture},
}
