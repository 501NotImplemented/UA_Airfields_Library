"""Опори вогнів наближення (masts/approach_*): поодинокий ліхтар, світловий горизонт 30 м, трубчаста щогла 3 м, ґратчасті щогли 6 і 12 м з перекладиною на п'ять ліхтарів.

Вигляд - за фото й схемами типових щогл підходу (лише перегляд). Припущення: переріз ґратки 0,5 м, крок ліхтарів 1 м на щоглі й 3 м у горизонті, розміри ліхтаря.
Світла немає: вогні підходу X-Plane малює сам із даних смуги в WED, ці об'єкти дають лише опори. Ліхтарі дивляться на південь, тож курс об'єкта = посадковий курс.
Осі: x праворуч, y вперед, z вгору. Запуск: python make_approach_lights.py [тека виводу]
Варіанти, що світяться (_lit), робить make_lit_variants.py."""
import math

import numpy as np

import make_skp11 as Z
from asset_kit import Kit, face, sheet, turn
from make_stand_equipment import box, pipe

REG = {'orange': (0, 0, 1024, 60), 'red': (0, 64, 1024, 60), 'white': (0, 128, 1024, 60), 'zinc': (0, 192, 1024, 60), 'conc': (0, 256, 400, 400), 'lens': (404, 256, 200, 200), 'cab': (608, 256, 200, 260), 'black': (404, 460, 64, 64), 'can': (812, 256, 200, 200)}
K = Kit('approach_lights', REG, 1024, 660, ('orange', 'red', 'white', 'zinc'), 23)


def textures():
    for k, c in (('orange', (214, 124, 22)), ('red', (176, 42, 32)), ('white', (214, 212, 204))): K.paint(k, c, 1.9, .08, 90, 0, .15)
    K.paint('zinc', (150, 154, 154), 2.3, .06, 100, 110); K.concrete('conc', (150, 147, 138), .4); K.paint('can', (214, 124, 22), 2.2, .06, 100, 0, .1); K.fill('black', (26, 26, 26), 45)
    K.paint('cab', (150, 152, 146), 2.0, .08, 80, 0, .2); K.lines('cab', (.08, .92), (.06, .94), 2, .6, 1.8); K.draw('cab', lambda d, w, h: (d.rectangle([w * .78, h * .46, w * .84, h * .56], fill=(40, 40, 40)), d.polygon([(w * .42, h * .40), (w * .56, h * .16), (w * .70, h * .40)], fill=(222, 190, 30), outline=(20, 20, 20)), d.line([(w * .57, h * .22), (w * .53, h * .30), (w * .59, h * .30), (w * .55, h * .37)], fill=(20, 20, 20), width=3)))
    K.fill('lens', (196, 206, 212), 235, 40); _, _, w, h = REG['lens']; x, y = np.meshgrid(np.arange(w), np.arange(h)); g = np.clip(1.6 - np.minimum(np.minimum(x % 16, 16 - x % 16), np.minimum(y % 16, 16 - y % 16)), 0, 1); K.blend('lens', g * .45, (110, 120, 126)); K.cut(K.rel, 'lens')[:] -= g * 1.4
    K.save(1, alpha=False)


def lamp(m, x, y, z):
    """ліхтар на трубці: муфта, шия з шарніром, корпус, козирок-обід і рифлене скло; нахилений угору на 5 градусів"""
    lo = Z.LOW; a = math.radians(5); q = np.array([0, -math.cos(a), math.sin(a)]); c = np.array([x, y, z + .20]); flat = lambda p, n, cc: Z.uv('lens', (p[0] - x) / .24 + .5, (p[2] - c[2]) / .24 + .5)
    turn(m, [(.032, 0), (.034, .05), (.026, .055), (.022, .095), (0, .096)], 'zinc', (x, y, z), n=14); box(m, x - .022, x + .022, y - .010, y + .022, z + .085, z + .135, 'zinc', .004)
    turn(m, [(0, -.10), (.045, -.098), (.085, -.07), (.104, -.02), (.106, .05), (.118, .055), (.122, .075), (.114, .082), (.100, .084)], 'can', tuple(c), tuple(q), 30, 34)
    Z.revolve(m, [(0, .080), (.101, .080)], c, q, flat, 10 if lo else 30, caps=False, face=1)
    if not lo: pipe(m, [(x + .02, y + .09, z + .20), (x + .02, y + .12, z + .14), (x + .015, y + .05, z + .05), (x + .015, y + .03, z + .0)], .007, 'black', 6, bend=.03)


def footing(m, x, y, a, h): box(m, x - a, x + a, y - a, y + a, -.25, h, 'conc', .015)


def single(m, x=0., h=.60):
    footing(m, x, 0, .22, .05); turn(m, [(.075, .05), (.075, .062), (.030, .064)], 'zinc', (x, 0, 0), n=18); pipe(m, [(x, 0, .06), (x, 0, h)], .025, 'orange', 12)
    if not Z.LOW: [pipe(m, [(x + .055 * math.cos(t), .055 * math.sin(t), .058), (x + .055 * math.cos(t), .055 * math.sin(t), .080)], .007, 'zinc', 6) for t in np.arange(4) * math.pi / 2 + .8]
    lamp(m, x, 0, h - .02)


def horizon(m):
    for k in range(-5, 6): single(m, 3. * k, 1.0)


def arm(m, z, W=2.0, paint='orange', brace=(.25, 1.25)):
    """перекладина з п'ятьма ліхтарями й двома підкосами від опори; brace - (відступ від осі, наскільки нижче)"""
    pipe(m, [(-W - .05, 0, z), (W + .05, 0, z)], .030, paint, 12)
    for k in range(-2, 3): pipe(m, [(k * W / 2, 0, z), (k * W / 2, 0, z + .28)], .020, paint, 10); lamp(m, k * W / 2, 0, z + .26)
    for s in (-1, 1): pipe(m, [(s * brace[0], 0, z - brace[1]), (s * W * .55, 0, z - .01)], .018, paint, 8)
    if not Z.LOW: [box(m, x - .045, x + .045, -.045, .045, z - .05, z + .05, 'zinc', .006) for x in (-W / 2, 0, W / 2)]; pipe(m, [(-W, .035, z - .03), (W, .035, z - .03)], .010, 'black', 6)


def cabinet(m, x0, x1, y0, y1, z0, z1):
    """щиток живлення: корпус, козирок і дверцята зі знаком напруги з боку +y"""
    box(m, x0, x1, y0, y1, z0, z1, 'zinc', .008); box(m, x0 - .015, x1 + .015, y0, y1 + .03, z1 - .002, z1 + .012, 'zinc', .003)
    sheet(m, [(x1 - .012, y1 + .004, z0 + .015), (x0 + .012, y1 + .004, z0 + .015), (x0 + .012, y1 + .004, z1 - .02), (x1 - .012, y1 + .004, z1 - .02)], (0, 1, 0), 'cab', .006)


def tube_mast(m, H=3.0):
    footing(m, 0, 0, .40, .08); box(m, -.16, .16, -.16, .16, .08, .10, 'zinc', .004); pipe(m, [(0, 0, .10), (0, 0, H)], .055, 'orange', 18); arm(m, H, brace=(.05, .75))
    for t in np.arange(4) * math.pi / 2:                                                     # косинки й анкери
        d, e = np.array([math.cos(t), math.sin(t), 0]), np.array([-math.sin(t), math.cos(t), 0])
        for s in (-1, 1): P = [d * .05 + e * s * .005 + (0, 0, .10), d * .15 + e * s * .005 + (0, 0, .10), d * .05 + e * s * .005 + (0, 0, .28)]; face(m, P if s < 0 else P[::-1], tuple(e * s), [Z.uv('orange', u, v) for u, v in ((0, 0), (.05, 0), (0, .9))])
        c = (d + e) * .12; pipe(m, [(*c[:2], .09), (*c[:2], .13)], .011, 'zinc', 6)
    cabinet(m, -.10, .10, .050, .145, .85, 1.13); pipe(m, [(0, .10, .86), (0, .10, .06)], .014, 'black', 8)


def lattice(m, H, banded=False, A=.25, step=.5):
    lo = Z.LOW; n = round((H - .3) / step); step = (H - .3) / n; zs = [.15 + step * k for k in range(n + 1)]; C = [(-A, -A), (A, -A), (A, A), (-A, A)]
    paint = lambda z: ('red', 'white')[int(z / H * 7) % 2] if banded else 'orange'
    footing(m, 0, 0, .55, .10)
    for x, y in C:
        box(m, x - .07, x + .07, y - .07, y + .07, .10, .115, 'zinc', .004)
        if not lo: [pipe(m, [(x + s * .045, y + s * .045, .11), (x + s * .045, y + s * .045, .15)], .010, 'zinc', 6) for s in (-1, 1)]
        if banded:
            for k in range(7): pipe(m, [(x, y, max(H * k / 7, .11)), (x, y, H * (k + 1) / 7)], .024, ('red', 'white')[k % 2], 10, caps=False)
            face(m, [(x + .024 * a, y + .024 * b, H) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], (0, 0, 1), [Z.uv('red', .5, .5)] * 4)
        else: pipe(m, [(x, y, .11), (x, y, H)], .024, 'orange', 10)
    for k, (a, b) in enumerate(zip(zs, zs[1:])):
        if lo and k % 2: continue
        a2, b2 = (a, zs[min(k + 2, n)]) if lo else (a, b); pt = paint((a + b) / 2)
        for i in range(4):
            p, q = C[i], C[(i + 1) % 4]; p, q = (p, q) if (k // (2 if lo else 1) + i) % 2 else (q, p)
            pipe(m, [(*p, a2), (*q, b2)], .011, pt, 6, caps=False); pipe(m, [(*p, a2), (*q, a2)], .011, pt, 6, caps=False)
    top = paint(H - .05)
    for i in range(4): pipe(m, [(*C[i], zs[-1]), (*C[(i + 1) % 4], zs[-1])], .014, top, 8, caps=False)
    for s in (-1, 1): pipe(m, [(-A if s < 0 else A, -A, H - .05), (-A if s < 0 else A, A, H - .05)], .020, top, 8)
    z = H - .02; arm(m, z, paint=top, brace=(A, 1.15))
    for s in (-1, 1): box(m, s * A - .03, s * A + .03, -.06, .06, z - 1.19, z - 1.11, 'zinc', .006); pipe(m, [(s * A, -A, z - 1.15), (s * A, A, z - 1.15)], .014, top, 8, caps=False)
    cabinet(m, -.17, .17, A + .03, A + .17, 1.00, 1.45); [box(m, -A, A, A + .018, A + .036, h - .02, h + .02, 'zinc', .004) for h in (1.08, 1.37)]                       # щиток на двох планках
    pipe(m, [(.06, A + .10, 1.01), (.06, A + .10, .06)], .018, 'black', 8); pipe(m, [(-.06, A + .06, 1.44), (-.06, A - .03, 1.75), (-.06, A - .03, H - .30), (-.06, .035, z - .03)], .012, 'black', 6, bend=.05)


def main():
    K.bind(); textures(); L = lambda a, b: ((False, 0, a), (True, a, b))
    K.export('masts/approach_light_single', single, L(80, 600)); K.export('masts/approach_light_horizon_30m', horizon, L(80, 1200))
    K.export('masts/approach_mast_3m', tube_mast, L(120, 1500)); K.export('masts/approach_mast_6m', lambda m: lattice(m, 6.), L(150, 2500)); K.export('masts/approach_mast_12m', lambda m: lattice(m, 12., True), L(200, 3500))


if __name__ == '__main__': main()
