"""Дротяні короткохвильові антени вузла зв'язку: masts/wire_antenna_dipole_40m (горизонтальний диполь між двома стовпами) і masts/wire_antenna_inverted_v (похилий диполь на одній щоглі).

Узагальнені, не за фото конкретного вузла. Припущення: стовпи 12 м, плечі по 18 м, двопровідний фідер до ввідної шафи; дроти товщі за справжні, інакше їх не видно.
Осі: x праворуч (уздовж полотна), y вперед, z вгору; нуль посередині під живленням. Запуск: python make_wire_antennas.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
from asset_kit import Kit, put
from make_stand_equipment import bolt, box, pipe

K = Kit('wire_antennas', {'wood': (0, 0, 1024, 96), 'steel': (0, 96, 1024, 48), 'wire': (0, 144, 1024, 24), 'cab': (0, 176, 256, 256), 'conc': (256, 176, 256, 192), 'white': (512, 176, 64, 64), 'black': (576, 176, 64, 64), 'red': (640, 176, 128, 64)}, 1024, 512, ('wood', 'steel', 'wire'), 83)
H, X, ARM = 12.0, 21.0, 18.0      # висота стовпа, відстань стовпа від середини, плече


def textures():
    K.wood('wood', (112, 96, 78), 1); K.paint('steel', (104, 108, 106), 2.0, .1, 80, 80); K.fill('wire', (66, 60, 54), 70, 60); K.paint('cab', (104, 116, 106), 2.2, .1, 90, 0, .25); K.concrete('conc', (146, 143, 134), .4)
    K.fill('white', (206, 202, 192), 170); K.fill('black', (36, 36, 37), 60); K.paint('red', (164, 44, 36), 2.4, .06, 100)
    def cab(d, w, h):
        d.rectangle([14, 14, w - 15, h - 15], outline=(60, 68, 62), width=3)
        for i in range(6): d.line([80, 40 + i * 9, w - 80, 40 + i * 9], fill=(52, 58, 54), width=4)
        d.rectangle([w - 44, h // 2 - 12, w - 34, h // 2 + 12], fill=(40, 42, 40)); d.polygon([(w / 2, 118), (w / 2 - 26, 162), (w / 2 + 26, 162)], fill=(214, 178, 40), outline=(30, 30, 30)); d.line([(w / 2 + 4, 128), (w / 2 - 5, 144), (w / 2 + 5, 144), (w / 2 - 3, 156)], fill=(30, 30, 30), width=3)
    K.draw('cab', cab); K.save()


def wire(m, a, b, r=.011, sag=0., n=1):
    """дріт із провисанням: ламана з n відрізків"""
    a, b = np.asarray(a, float), np.asarray(b, float); n = max(2, n // 2) if Z.LOW and n > 1 else n; T = np.linspace(0, 1, n + 1)
    pipe(m, [a + (b - a) * t - np.array((0, 0, 4 * sag * t * (1 - t))) for t in T], r, 'wire', 5, .001, caps=False)


def insulator(m, p, d, size=.05, k=3):
    """гірлянда тарілчастих ізоляторів уздовж d"""
    d = np.asarray(d, float) / np.linalg.norm(d); p = np.asarray(p, float); g = [(.35 * size, -.5 * k * size * 1.4)]
    for i in range(k): c = (i - (k - 1) / 2) * size * 1.4; g += [(.35 * size, c - .5 * size), (size, c - .15 * size), (size, c + .1 * size), (.35 * size, c + .4 * size)]
    g += [(.35 * size, .5 * k * size * 1.4)]; Z.revolve(m, g, p, d, lambda q, n, c: Z.uv('white', .5, .5), 5 if Z.LOW else 12, face='out')


def guy(m, top, foot):
    """відтяжка з ізолятором, натяжною муфтою і кілком"""
    top, foot = np.asarray(top, float), np.asarray(foot, float); d = foot - top; wire(m, top, foot, .008)
    if Z.LOW: return
    insulator(m, top + d * .30, d, .035, 2); u = d / np.linalg.norm(d); pipe(m, [foot - u * .62, foot - u * .34], .018, 'steel', 8)
    pipe(m, [foot + (0, 0, .16), foot - (0, 0, .35)], .022, 'steel', 8)


def pole(m, x, s):
    """дерев'яний стовп на залізобетонному пасинку; s - бік відтяжок назовні"""
    n = 6 if Z.LOW else 16; f = lambda p, q, c: Z.uv('wood', p[2] / H, (math.atan2(p[1], p[0] - x) / math.pi) * .5 + .5); Z.revolve(m, [(.125, .35), (.085, H), (.02, H + .05)], (x, 0, 0), (0, 0, 1), f, n, False, 'out')
    box(m, x - .09, x + .09, .10, .28, -.4, 2.5, 'conc', .012)
    for z in (.8, 2.1):
        for dz in (0, .05): box(m, x - .135, x + .135, -.135, .30, z + dz, z + dz + .022, 'steel', .003)
    for z in (H - .42, H - .18): pipe(m, [(x - .15, 0, z), (x + .15, 0, z)], .014, 'steel', 8)
    box(m, x - .11, x + .11, -.11, .11, H - .50, H - .45, 'steel', .004)
    for a in (0, 125, -125): c, t = math.cos(math.radians(a)) * s, math.sin(math.radians(a)); guy(m, (x + .1 * c, .1 * t, H - .47), (x + 6.2 * c, 6.2 * t, 0))


def cabinet(m, y=.9):
    """ввідна шафа на стійці з двома прохідними ізоляторами"""
    for s in (-1, 1): pipe(m, [(s * .20, y, -.3), (s * .20, y, 1.0)], .024, 'steel', 8)
    box(m, -.30, .30, y - .18, y + .18, .62, 1.30, 'steel', .008); Z.cap(m, [np.array(p) for p in ((-.29, y - .183, .63), (.29, y - .183, .63), (.29, y - .183, 1.29), (-.29, y - .183, 1.29))], (0, -1, 0), lambda p, n, c: Z.uv('cab', (p[0] + .29) / .58, (p[2] - .63) / .66))
    box(m, -.35, .35, y - .23, y + .23, 1.30, 1.33, 'steel', .006); box(m, -.36, .36, y - .24, y + .24, -.1, .05, 'conc', .012)
    for s in (-1, 1): insulator(m, (s * .12, y, 1.43), (0, 0, 1), .045, 3)
    pipe(m, [(0, y + .1, .64), (0, y + .1, -.1)], .028, 'black', 8)


def feeder(m, top, y):
    """двопровідний фідер з розпірками"""
    A = [(np.array((s * .12, 0, top)), np.array((s * .12, y, 1.53))) for s in (-1, 1)]
    for a, b in A: wire(m, a, b, .009, .0, 1)
    if not Z.LOW:
        for t in np.linspace(.08, .92, 8): p = A[0][0] + (A[0][1] - A[0][0]) * t; pipe(m, [p - (.02, 0, 0), p + (.26, 0, 0)], .010, 'white', 6)


def dipole(m):
    zt, zm = H - .30, H - .95
    for s in (-1, 1):
        pole(m, s * X, s); end, mid, hook = np.array((s * ARM, 0, zm + .48)), np.array((s * .16, 0, zm)), np.array((s * (X - .10), 0, zt)); d = hook - end
        for y in (-.35, .35): wire(m, (end[0] - s * .25, y, end[2] - .02), (mid[0] + s * .55, y, mid[2] + .02), .011, .10, 8); wire(m, (end[0] - s * .25, y, end[2] - .02), end, .009); wire(m, (mid[0] + s * .55, y, mid[2] + .02), mid, .009)
        for t in (0, .33, .66, 1): x = end[0] - s * .25 + (mid[0] + s * .8 - end[0]) * t; z = end[2] - .02 + (mid[2] - end[2] + .04) * t - 4 * .10 * t * (1 - t); pipe(m, [(x, -.40, z), (x, .40, z)], .014, 'white', 6)
        wire(m, end, hook, .009); insulator(m, end + d * .16, d, .05, 3); insulator(m, end + d * .42, d, .05, 3)
        pipe(m, [(s * (X - .14), 0, H - .34), (s * (X - .14), 0, 1.3)], .008, 'wire', 5); pipe(m, [(s * (X - .19), 0, 1.3), (s * (X - .10), 0, 1.3)], .016, 'steel', 8)      # фал і качка
    insulator(m, (0, 0, zm), (1, 0, 0), .055, 4); feeder(m, zm - .01, .9); cabinet(m)


def inverted(m):
    """щогла з дюралевих колін 12 м, плечі вниз до низьких кілків"""
    n = 6 if Z.LOW else 14
    for k in range(6): Z.revolve(m, [(.05, 2 * k), (.05, 2 * k + 2)], (0, 0, 0), (0, 0, 1), lambda p, q, c: Z.uv('steel', p[2] / H, .5), n, False); Z.revolve(m, [(.05, 2 * k + 1.90), (.062, 2 * k + 1.90), (.062, 2 * k + 2.04), (.05, 2 * k + 2.04)], (0, 0, 0), (0, 0, 1), lambda p, q, c: Z.uv('black', .5, .5), n, False, 'out')
    pipe(m, [(0, 0, H - .14), (0, 0, H + .10)], .068, 'red', 12); box(m, -.30, .30, -.30, .30, -.1, .06, 'conc', .012); box(m, -.11, .11, -.11, .11, .06, .085, 'steel', .004)
    for z in (H - .25, H / 2):
        box(m, -.10, .10, -.10, .10, z - .012, z + .012, 'steel', .003)
        for a in (45, 135, 225, 315): c, t = math.cos(math.radians(a)), math.sin(math.radians(a)); guy(m, (.08 * c, .08 * t, z), (5.4 * c, 5.4 * t, 0))
    for s in (-1, 1):
        a, e = np.array((s * .14, -.20, H - .55)), np.array((s * 16.2, -.20, 2.35)); d = e - a; wire(m, a, e, .011, .12, 8); f = np.array((s * 17.6, -.20, 1.45)); wire(m, e, f, .009); insulator(m, e + (f - e) * .25, f - e, .05, 3)
        pipe(m, [(f[0], -.20, -.4), (f[0], -.20, 1.55)], .035, 'steel', 10); guy(m, (f[0], -.20, 1.5), (f[0] + s * 1.3, -.20, 0))
    insulator(m, (0, -.20, H - .55), (1, 0, 0), .055, 4); box(m, -.03, .03, -.20, 0, H - .57, H - .53, 'steel', .004)
    for s in (-1, 1): wire(m, (s * .12, -.20, H - .56), (s * .12, -.9, 1.53), .009)
    if not Z.LOW:
        for t in np.linspace(.08, .92, 8): y, z = -.20 - .70 * t, H - .56 + (1.53 - H + .56) * t; pipe(m, [(-.14, y, z), (.14, y, z)], .010, 'white', 6)
    cabinet(m, -.9)


if __name__ == '__main__': textures(); L = ((False, 0, 250), (True, 250, 1200)); K.export('masts/wire_antenna_dipole_40m', dipole, L); K.export('masts/wire_antenna_inverted_v', inverted, L)
