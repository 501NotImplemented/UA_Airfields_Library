"""Кабіна КамАЗ-5320/43118 (передок до 2003 року) і п'ятипроменеві колеса для make_kamaz5320 та make_aa8.

Джерела - фото Wikimedia Commons: 2014.05.13 kamaz-5410.JPG і 2014.06.18 kamaz-53212.JPG (вид збоку: 223 і 457 пікселів на метр, висота даху 2,54 м),
Балхаш, КамАЗ-5320 на Алимжанова.jpg (спереду), Auto KamAZ-5320 Arzamas...jpg, KamAZ-5320 truck in Kraków 2.jpg (крило, диск), Kamaz 43118 Nora 02.jpg,
Kyrgyz KamAZ-5410 truck...2.JPG, Kamaz 5511 dump truck.jpg (задня стінка з двома вікнами).
Приблизні: глибина рельєфу (1-2 см), салон, розмір задніх вікон, друга половина пожежної кабіни. Заводський напис на передку не відтворено.
Осі локально: x праворуч, Y уперед від передньої осі, z від землі для 5320; вищі шасі зсувають кабіну вгору на dz."""
import math

import numpy as np

import make_skp11 as Z
import zil130_cab as K
from zil130_cab import box_sd, ip, smooth, spline, surf

F = Z.flat
CU = [None]; CR = [-.30]; CREW = [False]                                                   # фарба кабіни, задня стінка, другий ряд
cu = lambda p, n, c: CU[0](p, n, c)
w = lambda z: 1.17 - .085 * max(0, (z - 1.83) / .63)                                        # півширина: вище пояса звужується
df = lambda z: .965 - .345 * max(0, z - 1.80)                                               # передній шов дверей
bow = lambda x: .045 * abs(x) ** 1.4
FZ = ((.92, 1.195), (.96, 1.206), (1.10, 1.220), (1.35, 1.222), (1.55, 1.206), (1.69, 1.182), (1.76, 1.162), (1.81, 1.126), (1.835, 1.095))
fy = lambda x, z: float(ip(z, *zip(*FZ))) - bow(x) if z < 1.835 else ws(x, z)
ws = lambda x, z: 1.095 - .37 * (z - 1.835) - bow(x)
FP = [(.565, .70), (.545, .84), (.51, .97), (.41, 1.115), (.25, 1.225), (.09, 1.268), (-.10, 1.275), (-.30, 1.268), (-.375, 1.245), (-.425, 1.17), (-.53, .92), (-.60, .70), (-.625, .56)]   # крило збоку


def run(m, R, r, key, n=5):
    for a, b in zip(R, R[1:]): Z.tube(m, np.asarray(a, float), np.asarray(b, float), r, key, n, caps=False)


def screw(m, p, n, r=.011, key='red'): Z.revolve(m, [(r, -.002), (r * .8, .004), (0, .005)], p, n, F(key), 8, caps=False, face='out')


# ---------------------------------------------------------------- передок
CELL = [(-.690, -.250), (-.222, .222), (.250, .690)]
ROW = [(1.143, 1.196), (1.066, 1.104), (.984, 1.024)]


def nose(m, hi, low):
    """верхня відкидна панель і нижня з фарами та решіткою"""
    c = lambda r: sum([[a - .008, a, a + .008] for a in r], []); xs = sorted({0., .10, .35, .45, .57, .78, .84, .90, .96, 1.02, 1.055, 1.07, *c((.222, .250, .690))}) if hi else [0, .24, .70, 1.07]; xs = [-x for x in xs[:0:-1]] + xs
    zs = sorted({.92, .94, .96, 1.004, 1.045, 1.085, 1.1235, 1.17, 1.215, 1.232, 1.245, 1.27, 1.308, *c([a for r in ROW for a in r])}) if hi else [.92, 1.02, 1.12, 1.20, 1.317]
    G, D = [], []
    for z in zs:
        r, d = [], []
        for x in xs:
            y = fy(x, z)
            if hi: y -= .009 * smooth((1.242 - z) / .010) * smooth((1.03 - abs(x)) / .02) + .008 * sum(math.exp(-((z - q) / .012) ** 2) for q in (1.1235, 1.045)) * smooth((.72 - abs(x)) / .03)
            r.append((x, y, z)); d.append(min(float(box_sd(x, z, *a, *b, .013)) for a in CELL for b in ROW))
        G.append(r); D.append(d)
    surf(m, G, low, lambda p: (0, 1, 0), np.array(D))
    for a in CELL if hi else ():                                                            # стінки прорізів
        for b in ROW: q = Z.rounded([(a[0], b[0]), (a[1], b[0]), (a[1], b[1]), (a[0], b[1])], .013, 4); q = q + q[:1]; cx, cz = sum(a) / 2, sum(b) / 2; surf(m, [[(x, fy(x, z) + .004 - d, z) for x, z in q] for d in (0, .030)], low, lambda p: ((cx - p[0]) * .1, 0, cz - p[2]) if abs(p[0] - cx) < a[1] - cx - .014 else (cx - p[0], 0, 0))
    zs = [1.317, 1.325, 1.40, 1.50, 1.60, 1.66, 1.682] if hi else [1.317, 1.69]; xs = [-1.07, -.8, -.5, -.25, 0, .25, .5, .8, 1.07]
    surf(m, [[(x, fy(x, z) + .004 * smooth(min(z - 1.317, 1.682 - z) / .008), z) for x in xs] for z in zs], cu, lambda p: (0, 1, 0))
    surf(m, [[(x, fy(x, z), z) for x in xs] for z in ((1.695, 1.72, 1.75, 1.775, 1.795, 1.81, 1.824, 1.835) if hi else (1.69, 1.76, 1.835))], cu, lambda p: (0, 1, .4))
    b = [[(x, 1.06, z) for x in (-1.07, 1.07)] for z in (.92, 1.30)]; surf(m, b, F('dark'), lambda p: (0, 1, 0))
    for z in (.92,): surf(m, [[(x, fy(x, z), z) for x in xs], [(x, 1.06, z) for x in xs]], low, lambda p: (0, 0, -1))
    if hi:
        for z in np.arange(.96, 1.24, .022): Z.boxr(m, -.62, .62, 1.062, 1.075, z - .003, z + .003, 'steelk', .001)                                       # соти радіатора
        for x in (-.40, .05, .46): Z.tube(m, np.array((x, 1.085, .93)), np.array((x + .03, 1.085, 1.25)), .014, 'black', 8)
        for z in (1.313, 1.6885): run(m, [(x, fy(x, z) + .0005, z) for x in xs], .0048, 'dark', 4)
        for x in [.452 + .041 * k for k in range(14)] if VENT[0] else (): surf(m, [[(x + d, fy(x, z) + .0052, z) for d in (-.008, .008)] for z in (1.500, 1.605)], F('dark'), lambda p: (0, 1, 0)); run(m, [(x + .010, fy(x, z) + .003, z) for z in (1.500, 1.605)], .0035, 'red', 4)
    for s in (-1, 1):                                                                       # фара в заглибленому кільці
        n = 36 if hi else 10; y = fy(.887, 1.056) - .006; L = lambda p, q, c, s=s: Z.uv('lamp', (p[0] - s * .887) / .20 + .5, (p[2] - 1.056) / .20 + .5)
        Z.revolve(m, [(.118, -.004), (.116, .010), (.106, .016), (.099, .010), (.098, -.01)], (s * .887, y, 1.056), (0, 1, -.02), low, n, caps=False); Z.revolve(m, [(.099, .002), (.096, .014), (.089, .015)], (s * .887, y, 1.056), (0, 1, 0), F('steelk'), n, caps=False)
        Z.revolve(m, [(.090, .012), (.072, .026), (.040, .036), (0, .040)], (s * .887, y, 1.056), (0, 1, 0), L, n, caps=False)


VENT = [True]


def corner(m, s, hi, low):
    """кутова накладка від лобової панелі до дверей: край виступає на 1,5 см, кріплення гвинтами"""
    A = np.linspace(0, math.pi / 2, 12 if hi else 4); P = lambda a, z, d=0.: (s * (1.076 + (w(z) + .004 - 1.076 - d) * math.sin(a)), .967 + (fy(1.07, min(z, 1.77)) + .016 - .967 - d) * math.cos(a) ** .82, z)
    zs = [.92, .94, 1.1, 1.3, 1.5, 1.7, 1.76, 1.785, 1.80] if hi else [.92, 1.4, 1.80]; o = lambda p: (p[0] - s * .95, p[1] - .90, 0)
    surf(m, [[P(a, z) for a in A] for z in zs], low, o); q = np.array(ring(1.845, hi)[-(6 if hi else 2):]); u = np.linspace(0, 1, len(q)); E = [(s * np.interp(a / (math.pi / 2), u, q[:, 0]), np.interp(a / (math.pi / 2), u, q[:, 1]) + .001, 1.845) for a in A]; B = [np.array(P(a, 1.80)) for a in A]
    surf(m, [B] + [[b * (1 - t) + np.array(e) * t + (0, 0, h) for b, e in zip(B, E)] for t, h in ((.08, .006), (.5, .004), (1, 0))], low, lambda p: (s * .3, .3, 1))
    surf(m, [[P(a, .92) for a in A], [P(a, .92, .05) for a in A]], low, lambda p: (0, 0, -1)); surf(m, [[P(0, z), (s * 1.070, fy(1.07, z) - .02, z)] for z in zs], low, lambda p: (-s, 0, 0)); surf(m, [[P(a, z, .02) for a in A] for z in zs], F('black'), lambda p: -np.array(o(p)))
    if not hi: return
    for a, z in ((1.30, 1.74), (1.30, 1.02), (.45, 1.70), (.45, 1.0)): p = np.array(P(a, z)); screw(m, p, (s * math.sin(a), math.cos(a), 0), .012, 'steelk')
    p = np.array(P(1.18, 1.42)); n = np.array((s * .93, .36, 0)); Z.revolve(m, [(.040, -.004), (.040, .012), (.034, .018)], p, n, F('rubber'), 24, caps=False); Z.revolve(m, [(.035, .014), (.033, .030), (.020, .040), (0, .043)], p, n, F('amber'), 24, caps=False)


def bumper(m, hi, key='black', y1=1.275, z0=.51, z1=.735):
    """сталевий швелер: вікна з круглими ліхтарями по краях, буксирні вилки, рифлена площадка"""
    f = lambda x: y1 - .10 * smooth((abs(x) - 1.02) / .30); xs = [0, .20, .40, .55, .690, .705, .72, .80, .90, 1.0, 1.085, 1.10, 1.115, 1.16, 1.20, 1.235, 1.25] if hi else [0, .70, 1.1, 1.25]; xs = [-x for x in xs[:0:-1]] + xs; cz = (z0 + z1) / 2
    zs = [z0, z0 + .010, z0 + .025, cz - .072, cz - .062, cz - .052, cz, cz + .052, cz + .062, cz + .072, z1 - .025, z1 - .010, z1] if hi else [z0, z1]; u = lambda p, n, c: Z.uv(key, (p[0] + 1.3) / 2.6, (p[2] - z0) / (z1 - z0))
    e = lambda z: .012 * (1 - smooth(min(z - z0, z1 - z) / .012)); G = [[(x, f(x) - e(z), z) for x in xs] for z in zs]; D = [[float(box_sd(abs(x), z, .72, 1.10, cz - .062, cz + .062, .02)) for x in xs] for z in zs]
    surf(m, G, u, lambda p: (p[0] * .1, 1, 0), np.array(D) if hi else None, (.02, u) if hi else None)
    if hi: surf(m, np.array(G) - (0, .010, 0), F('under'), lambda p: (0, -1, 0), np.array(D))
    for z, v in ((z0, -1), (z1, 1)): surf(m, [[(x, f(x) - .012 - d, z) for x in xs] for d in (0, .10)], u, lambda p, v=v: (0, 0, v)); surf(m, [[(x, f(x) - .012 - d, z - v * .008) for x in xs] for d in (0, .10)], F('under'), lambda p, v=v: (0, 0, -v))
    for s in (-1, 1): surf(m, [[(s * 1.25, y1 - .10 - .012 - d, z) for d in (-.012, .10)] for z in (z0, z1)], u, lambda p: (s, 0, 0))
    b = [[(x, 1.02, z1 + .012) for x in (-.98, .98)], [(x, y1 - .03, z1 + .012) for x in (-.98, .98)]]; surf(m, b, F('under'), lambda p: (0, 0, 1)); surf(m, np.array(b) - (0, 0, .006), F('under'), lambda p: (0, 0, -1))
    n = 28 if hi else 8
    for s in (-1, 1):
        surf(m, [[(s * x, y1 - .085, z) for x in (.70, 1.12)] for z in (cz - .075, cz + .075)], F('under'), lambda p: (0, 1, 0)); c = (s * 1.005, f(1.0) - .050, cz); Z.revolve(m, [(.060, -.03), (.066, .010), (.062, .018), (.055, .014)], c, (0, 1, 0), F('rubber'), n, caps=False); Z.revolve(m, [(.056, .012), (.050, .028), (.028, .040), (0, .043)], c, (0, 1, 0), F('amber'), n, caps=False)
        for z in (cz + .055, cz - .070):                                                    # буксирна вилка
            a = np.linspace(0, math.pi, 13 if hi else 5); R = [(s * .37 + .075 * math.cos(t), y1 - .005 + .070 * math.sin(t)) for t in a]; Z.cap(m, [np.array((x, y, z + .010)) for x, y in R], (0, 0, 1), F('under')); Z.cap(m, [np.array((x, y, z - .010)) for x, y in R], (0, 0, -1), F('under')); surf(m, [[(x, y, z + d) for x, y in R] for d in (-.010, .010)], F('under'), lambda p: (p[0] - s * .37, p[1] - y1 + .01, 0))
        if hi: Z.tube(m, np.array((s * .37, y1 + .035, cz - .10)), np.array((s * .37, y1 + .035, cz + .095)), .013, 'steelk', 10); Z.revolve(m, [(.022, 0), (.022, .008), (0, .010)], (s * .37, y1 + .035, cz + .09), (0, 0, 1), F('steelk'), 12, caps=False, face='out')
        Z.boxr(m, s * .39 - .045, s * .39 + .045, .95, y1 - .11, z0 + .03, z1 - .02, 'under', .008)


# ---------------------------------------------------------------- кабіна
def ring(z, hi, d=0.):
    """переріз верху кабіни від середини скла до задньої стінки"""
    xs = [0, .012, .022, .032, .045, .12, .35, .65, .90, .965, .985, 1.0, 1.012, 1.03] if hi else [0, .03, .5, 1.02]; x1 = 1.0 + .03 * (2.45 - z) / .6; y0 = float(ws(x1, z)); W, f = w(z), df(z)
    Q = spline([(x1, y0), (x1 + (W - x1) * .55, y0 - .022), (W - .006, y0 + (f - y0) * .62), (W, f)], 5 if hi else 1); P = [(x * x1 / xs[-1], float(ws(x, z))) for x in xs] + [tuple(q) for q in Q[1:]]
    return P if not d else [(x - d * smooth((x - .85) / .2), y - d * (1 - smooth((x - 1.03) / .08))) for x, y in P]


def sides(z, hi, d=0.):
    """борт від шва дверей назад і половина задньої стінки"""
    W, f, r = w(z) - d, df(z), CR[0] + d; t = [.0, .012, .03, .06, .09, .12, .15, .17, .19, .21, .23, .25, .27, .29, .31, .33, .35, .37, .39, .405, .414, .423, .433, .443, .452, .462, .471, .480, .489, .50, .55, .62, .70, .76, .80, .835, .86, .878, .89, .899, .908, .92, .945, .97, 1.] if hi else [0, .2, .405, .45, .47, .7, .9, 1.]
    e = f + (0 - f); Y = [f + (-.055 - f) * q for q in t]; yb = r + .10; n = [-.075, -.12, *([-.255 - .0, -.27, -.285, -.30, -.315, -.45, -.65, -.80, -.815, -.83, -.845, -.86, -1.0, -1.10] if CREW[0] else []), yb]; Y += [y for y in (n if hi or CREW[0] else [yb])]
    a = np.linspace(0, math.pi / 2, 7 if hi else 3)[1:]; P = [(W, y) for y in Y] + [(W - .10 * (1 - math.cos(q)), yb - .10 * math.sin(q)) for q in a]; X = [1.0, .90, .855, .84, .825, .81, .60, .40, .25, .235, .22, .205, .10, 0] if hi else [.84, .22, 0]; return P + [(x, r) for x in X]


zp = lambda Y: float(ip(-Y, *zip(*[(-a, b) for a, b in FP[1:-1]])))                        # верх крила


def cut_sd(p):
    x, Y, z = p; o = [9.]
    if x > 1.0:
        o.append(float(box_sd(Y, z, .013, .488, 1.885, 2.350, .022))); o.append(max(float(box_sd(Y, z, .527, .95, 1.885, 2.350, .018)), (Y - .815 + .2215 * (z - 1.885)) * .976)); o.append(z - (zp(Y) - .035 if Y < .535 else .92))
        if CREW[0]: o.append(float(box_sd(Y, z, -.830, -.285, 1.80, 2.30, .04)))
    elif Y < CR[0] + .02: o.append(float(box_sd(x, z, .220, .840, 1.94, 2.27, .05)))
    return min(o)


def shell(m, hi):
    c0 = CR[0]; ro = lambda p: (p[0], (p[1] - (c0 + .5)) * .8 if p[1] < c0 + .10 else 0, 0)
    up = [1.835, 1.848, 1.858, 1.866, 1.874, 1.882, 1.89, 1.91, 2.0, 2.15, 2.30, 2.345, 2.360, 2.375, 2.384, 2.392, 2.400, 2.41, 2.425, 2.45] if hi else [1.835, 1.87, 2.1, 2.385, 2.45]
    lo = [.92, .945, .97, 1.0, 1.04, 1.08, 1.12, 1.16, 1.19, 1.215, 1.235, 1.25, 1.265, 1.30, 1.36, 1.5, 1.65, 1.78, 1.79, 1.80, 1.81, 1.825, 1.85, 1.865, 1.875, 1.885, 1.895, 1.905, 1.925, 1.94, 1.955, 2.0, 2.1, 2.2, 2.255, 2.27, 2.285, 2.30, 2.31, 2.328, 2.34, 2.35, 2.36, 2.375, 2.40, 2.45] if hi else [.92, 1.24, 1.30, 1.80, 1.885, 1.94, 2.27, 2.35, 2.45]
    g_ = lambda p: max(float(box_sd(p[0], p[2], .030, 1.02 - .06 * (p[2] - 1.87) / .5, 1.870, 2.392, .055)), -9) if p[0] >= 0 else 9.
    for s in (-1, 1):
        f = np.array((s, 1, 1.)); fo = lambda p: (p[0] * max(0, abs(p[0]) - .95) * 5, p[1] - .3, .2)
        G = np.array([[(*q, z) for q in ring(z, hi)] for z in up]); D = np.array([[g_(p) for p in r] for r in G]); surf(m, G * f, cu, fo, D, (.018, F('rubber')) if hi else None)
        S = np.array([[(*q, z) for q in sides(z, hi)] for z in lo]); E = np.array([[cut_sd(p) for p in r] for r in S]); surf(m, S * f, cu, ro, E, (.022, cu) if hi else None)
        if hi:
            surf(m, np.array([[(*q, z) for q in ring(z, hi, .022)] for z in up]) * f, F('interior'), lambda p: -np.array(fo(p)), D); k = [i for i, z in enumerate(lo)]; surf(m, np.array([[(*q, z) for q in sides(z, hi, .024)] for z in lo]) * f, F('interior'), lambda p: -np.array(ro(p)), E)
        zz = [1.86, 2.05, 2.25, 2.40] if hi else [1.86, 2.40]; q = np.array([[(x, ws(x, z) - .010, z) for x in (0, .3, .6, .9, 1.02)] for z in zz]) * f; surf(m.glass, q, F('glass'), fo)
        a = [(-.02, 1.87), (.84, 1.87), (.84, 2.36), (-.02, 2.36)]; pn = lambda y0, y1, z0, z1: surf(m.glass, [[(s * (w(z) - .012), y, z) for y in (y0, y1)] for z in (z0, z1)], F('glass'), lambda p: (s, 0, 0)); pn(-.02, .505, 1.87, 2.365); pn(.51, .84, 1.87, 2.365); CREW[0] and pn(-.85, -.27, 1.78, 2.32)
        surf(m.glass, [[(s * x, c0 + .012, z) for x in (.20, .86)] for z in (1.92, 2.29)], F('glass'), lambda p: (0, -1, 0))
        if not hi: continue
        sx = lambda Y, z, e=.001: np.array((s * (w(z) + e), Y, z)); P = lambda x, z, e=.003: np.array((s * x, ws(x, z) + e, z)); e1 = lambda z: 1.02 - .06 * (z - 1.87) / .5
        run(m, [P(*q) for q in ((.026, 1.90), (.026, 2.36), (.05, 2.393), (e1(2.39) - .05, 2.393), (e1(2.36), 2.36), (e1(2.2), 2.2), (e1(2.0), 2.0), (e1(1.9), 1.91), (e1(1.87) - .05, 1.869), (.05, 1.869), (.026, 1.90))], .010, 'rubber', 6)
        run(m, [sx(df(z), z) for z in (.93, 1.3, 1.6, 1.80, 2.0, 2.2, 2.395)], .005, 'dark', 4); run(m, [sx(y, 2.398) for y in (.758, .4, -.055)], .005, 'dark', 4); run(m, [sx(-.060, z) for z in (1.262, 1.6, 1.83, 2.1, 2.395)], .005, 'dark', 4)
        run(m, [sx(y, 1.352, .0) for y in (.955, .4, -.055)], .0045, 'red', 4); run(m, [sx(y, 1.346, .0) for y in (.955, .4, -.055)], .003, 'dark', 4)                             # видавлений пояс дверей
        run(m, [sx(*q, .001) for q in ((.008, 1.885), (.008, 2.352), (.708, 2.352), (.818, 1.885), (.008, 1.885))], .009, 'rubber', 6); run(m, [sx(*q, .001) for q in ((-.035, 1.85), (-.035, 2.378), (.735, 2.378), (.862, 1.85))], .006, 'red', 5); run(m, [sx(.507, z, -.006) for z in (1.885, 2.1, 2.352)], .013, 'rubber', 6)
        a = sx(.105, 1.520, 0); Z.boxr(m, a[0] - .004, a[0] + .003, -.045, .125, 1.488, 1.552, 'dark', .002); Z.tube(m, a + (s * .024, -.005, 0), a + (s * .020, -.135, .004), .012, 'chrome', 10); Z.revolve(m, [(.019, 0), (.018, .024), (.010, .030), (0, .031)], a - (0, .135, 0), (s, 0, 0), F('chrome'), 14, caps=False, face='out')
        run(m, spline([sx(-.175, 2.03, 0), sx(-.175, 2.02, .042), sx(-.175, 1.98, .048), sx(-.175, 1.87, .048), sx(-.175, 1.83, .042), sx(-.175, 1.82, 0)], 3), .011, 'red', 8)                                                                                  # поручень на стояку
        q = sx(.64, 1.665, 0); Z.boxr(m, q[0] - .003, q[0] + .006, .535, .755, 1.645, 1.685, 'black', .002); run(m, [sx(y, z, .006) for y, z in ((.54, 1.648), (.75, 1.648), (.75, 1.682), (.54, 1.682), (.54, 1.648))], .0025, 'chrome', 4)
        for z in (1.22, 1.72): Z.tube(m, sx(df(z) + .004, z - .05, .004), sx(df(z) + .004, z + .05, .004), .012, 'red', 8)
        run(m, [(s * x, c0 - .002, z) for x, z in ((.25, 1.934), (.81, 1.934), (.846, 1.97), (.846, 2.24), (.81, 2.276), (.25, 2.276), (.214, 2.24), (.214, 1.97), (.25, 1.934))], .010, 'rubber', 6); [run(m, [(s * x, c0 - .001, z) for x in (.05, .5, .95)], .008, 'red', 5) for z in (1.42, 1.58, 1.74)]
        if CREW[0]:
            run(m, [sx(*q) for q in ((-.215, 1.09), (-.215, 2.38), (-1.05, 2.38), (-1.05, .95))], .005, 'dark', 4); run(m, [sx(*q, .001) for q in ((-.30, 1.795), (-.815, 1.795), (-.835, 1.82), (-.835, 2.28), (-.815, 2.305), (-.30, 2.305), (-.280, 2.28), (-.280, 1.82), (-.30, 1.795))], .009, 'rubber', 6); run(m, [sx(-.47, z, -.005) for z in (1.80, 2.30)], .010, 'rubber', 6)
            a = sx(-.88, 1.50, 0); Z.tube(m, a + (s * .022, .01, 0), a + (s * .022, -.12, 0), .011, 'black', 10); Z.boxr(m, a[0] - .004, a[0] + .004, -1.02, -.86, 1.465, 1.535, 'dark', .002)
            for z in (1.25, 2.20): Z.tube(m, sx(-.213, z - .05, .005), sx(-.213, z + .05, .005), .013, 'red', 8)
        x0 = .30 if s > 0 else .62; x1 = .45 if s > 0 else -.30                              # двірник: важіль від пояса, щітка вздовж низу скла
        k = -1; b = np.array((s * .86 if s < 0 else .12, 0, 0)); b = np.array((b[0], fy(abs(b[0]), 1.80) + .006, 1.80)); t = np.array((b[0] + .30, 0, 1.955)); t[1] = ws(t[0], t[2]) + .030; h = np.array((b[0] + .02, 0, 1.900)); h[1] = ws(h[0], h[2]) + .016; e = np.array((b[0] + .62, 0, 1.925)); e[1] = ws(e[0], e[2]) + .016
        Z.revolve(m, [(.022, -.01), (.020, .018), (.012, .026), (0, .028)], b, (0, 1, .4), F('black'), 14, caps=False, face='out'); Z.tube(m, b + (0, .022, .006), t, .006, 'steelk', 6); Z.tube(m, h, e, .008, 'black', 6); Z.tube(m, h + (.12, .010, .006), e + (-.12, .010, .006), .005, 'black', 5)
    Z.tube(m, np.array((0, ws(0, 1.86) + .002, 1.86)), np.array((0, ws(0, 2.40) + .002, 2.40)), .014, 'rubber', 8, caps=False)
    y0 = zp(.5); q = [(1.15, 1.08, .935), (1.15, .55, .935), (1.15, .42, 1.09), (1.15, .25, 1.20), (1.15, .09, 1.235), (1.15, c0 + .02, 1.235)]                              # днище над аркою
    surf(m, [[(x, y, z) for x in (-a, a)] for a, y, z in q], F('under'), lambda p: (0, 0, -1)); surf(m, [[(x, y, z + .012) for x in (-a, a)] for a, y, z in q], F('black'), lambda p: (0, 0, 1))
    surf(m, [[(s_ * w(2.44) * .985, y, 2.442) for s_ in (-1, 1)] for y in (.84, c0 + .03)], F('interior'), lambda p: (0, 0, -1))


def roof(m, hi):
    c0 = CR[0]
    def r(e, z, k=1.):
        a = np.linspace(0, math.pi / 2, 7 if hi else 3); W = w(2.45) + e; f = lambda x: .872 + e - bow(x); P = [(x, f(x)) for x in ((0, .25, .5, .75, .97) if hi else (0, .97))]; X = P[-1][0]; Y = P[-1][1]; P += [(X + (W - X) * math.sin(t), Y - .11 + .11 * math.cos(t)) for t in a[1:]]
        P += [(W, y) for y in (.5, .2, 0)] + [(W - .09 * (1 - math.cos(t)), c0 + .09 - e - (.09) * math.sin(t)) for t in a] + [(x, c0 - e) for x in ((.7, .4, 0) if hi else (0,))]; m0 = (c0 + .87) / 2; return [(x * k, m0 + (y - m0) * k, z) for x, y in P]
    R = [r(-.012, 2.446), r(.014, 2.444), r(.020, 2.450), r(.018, 2.462), r(.012, 2.482), r(-.002, 2.504), r(-.028, 2.522), r(-.070, 2.533), r(-.070, 2.545, .85), r(-.070, 2.552, .55), r(-.070, 2.555, .001)]; R = R if hi else [R[i] for i in (0, 2, 5, 7, 10)]; q = 2 if hi else 1
    for s in (-1, 1):
        surf(m, np.array(R[:q + 1]) * (s, 1, 1), cu, lambda p: (p[0], p[1] - .3, -3)); surf(m, np.array(R[q:]) * (s, 1, 1), cu, lambda p: (p[0], p[1] - (c0 + .87) / 2, 9 * (p[2] - 2.44)))
        if hi: run(m, [(s * x, -.17, z) for x, z in ((0, 2.557), (.6, 2.553), (.98, 2.540), (1.06, 2.520), (1.094, 2.49), (1.103, 2.452))], .006, 'red', 5)
    for x in (-.19, 0, .19):                                                                # три габаритні ліхтарі в ковпаках кольору кабіни
        n = 20 if hi else 6; c = np.array((x, .700, 2.535)); Z.revolve(m, [(.052, 0), (.046, .030), (.034, .044), (0, .048)], c, (0, -.05, 1), F('red'), n, caps=False, face='out'); Z.revolve(m, [(.034, .030), (.030, .050), (.016, .058), (0, .060)], c + (0, .0, .022), (0, 1, .25), F('amber'), n, caps=False, face='out')


def fender(m, s, hi):
    P = spline(FP, 3 if hi else 1); T = np.gradient(P, axis=0); N = np.c_[T[:, 1], -T[:, 0]]; N /= np.linalg.norm(N, axis=1)[:, None]; N *= np.sign((N * (P - (-.05, .6))).sum(1))[:, None]
    S = [(.62, 0), (.95, 0), (1.17, 0), (1.205, -.001), (1.225, -.008), (1.240, -.022), (1.248, -.040), (1.248, -.075), (1.240, -.080)] if hi else [(.62, 0), (1.21, 0), (1.248, -.075)]; tu = lambda p, n, c: Z.uv('black', (p[1] + .65) / 1.3, .5 + n[0] * .3); G = np.array([[(s * x, y + n[0] * d, z + n[1] * d) for x, d in S] for (y, z), n in zip(P, N)])
    o = lambda p: (s * max(0, abs(p[0]) - 1.16) * 8, p[1] + .05, p[2] - .60); surf(m, G, tu, o); h = G.copy(); h[..., 1:] -= N[:, None] * .016; h[:, 4:, 0] -= s * .018; surf(m, h[:, :-3] if hi else h[:, :-1], F('rubber'), lambda p: -np.array(o(p)))
    surf(m, [[(s * .62, y, z), (s * .62, y * .6, max(.72, z - .5))] for y, z in P], F('under'), lambda p: (s, 0, 0)); e = P[-1]; Z.boxr(m, s * .93 - .30, s * .93 + .30, e[0] - .012, e[0] - .002, .27, .62, 'rubber', .002)                          # бризковик
    # чорна опора під дверима з підніжкою
    x = 1.135; q = [(.555, .93), (1.10, .93), (1.06, .66), (.575, .62)]; Z.cap(m, [np.array((s * x, y, z)) for y, z in q], (s, 0, 0), F('black')); Z.cap(m, [np.array((s * (x - .012), y, z)) for y, z in q], (-s, 0, 0), F('under')); surf(m, [[(s * a, y, z) for a in (x, .62)] for y, z in q[1:3]], F('black'), lambda p: (0, 1, 0)); surf(m, [[(s * a, y, z) for a in (x, .62)] for y, z in q[2:]], F('under'), lambda p: (0, 0, -1))
    Z.boxr(m, s * 1.10 - .13, s * 1.10 + .13, .60, 1.00, .618, .642, 'steel', .006)
    for y in (.63, .97) if hi else (): Z.tube(m, np.array((s * 1.0, y, .62)), np.array((s * 1.13, y, .78)), .010, 'black', 6)
    for i in range(1, len(P) - 1, 6) if hi else (): screw(m, (s * 1.246, P[i][0] - N[i][0] * .05, P[i][1] - N[i][1] * .05), (s, 0, 0), .010, 'steelk')


def mirror(m, s, hi):
    b = np.array((s * 1.172, .800, 1.665)); Z.boxr(m, b[0] - .012, b[0] + .014, .745, .855, 1.605, 1.725, 'black', .004); C = np.array((s * 1.400, .905, 2.10)); R = spline([b + (s * .015, 0, .02), (s * 1.27, .86, 1.70), (s * 1.40, .93, 1.80), (s * 1.425, .94, 1.92), (s * 1.425, .94, 2.28), (s * 1.40, .92, 2.395), (s * 1.25, .85, 2.420), (s * 1.085, .78, 2.425)], 4 if hi else 1); run(m, R, .0095, 'black', 8)
    a = Z.rounded([(C[0] - .095, 1.915), (C[0] + .095, 1.915), (C[0] + .095, 2.285), (C[0] - .095, 2.285)], .045, 5 if hi else 1); Z.rext(m, a, .880, .925, .012 if hi else 0, F('black'), 'y', 2 if hi else 0); g = Z.rounded([(C[0] - .083, 1.927), (C[0] + .083, 1.927), (C[0] + .083, 2.273), (C[0] - .083, 2.273)], .036, 5 if hi else 1); Z.cap(m, [np.array((x, .8785, z)) for x, z in g], (0, -1, 0), F('chrome'))
    for z in (1.98, 2.22) if hi else (): Z.boxr(m, s * 1.415 - .02, s * 1.415 + .02, .922, .950, z - .018, z + .018, 'steelk', .003)


def interior(m, hi):
    k = len(m.tris); K.interior(m, hi); T = lambda p: np.array((p[0] * 1.12, p[1] + 1.28 if p[1] > -.95 else .33 + (p[1] + .95) * .95, 1.262 + (p[2] - .84) * .80)); m.tris[k:] = [tuple((T(p), n, u) for p, n, u in q) for q in m.tris[k:]]
    Z.boxr(m, -.34, .34, .02, .80, 1.262, 1.46, 'interior', .04)                             # кожух двигуна між сидіннями
    if CREW[0]: Z.boxr(m, -1.0, 1.0, -1.12, -.68, 1.262, 1.62, 'seat', .04); Z.boxr(m, -1.0, 1.0, -1.20, -1.08, 1.60, 2.10, 'seat', .04)


def build(m, glass, hi, axf, uvf, dz=0., crew=False, low=None, vents=True, back=None, front=True):
    """кабіна в осях машини: uvf(p, n, c) - фарба за світовими координатами, low - фарба нижньої панелі й кутів, dz - висота шасі над 5320"""
    t = Z.Mesh(); t.glass = Z.Mesh(); o = np.array((0, axf, dz)); old = Z.LOW, Z.AXF, K.EXT; Z.LOW, Z.AXF, K.EXT = not hi, 0., 0.; CU[0] = lambda p, n, c: uvf(np.asarray(p) + o, n, np.asarray(c) + o); lo = low or CU[0]; CR[0] = back if back is not None else -.30; CREW[0] = crew; VENT[0] = vents
    try:
        nose(t, hi, lo); shell(t, hi); roof(t, hi); interior(t, hi)
        for s in (-1, 1): corner(t, s, hi, lo); fender(t, s, hi); mirror(t, s, hi)
        if front: bumper(t, hi)
    finally: Z.LOW, Z.AXF, K.EXT = old; CR[0], CREW[0], VENT[0] = -.30, False, True
    for a, b in ((t, m), (t.glass, glass)):
        if b is not None: b.tris += [tuple((np.asarray(p) + o, n, u) for p, n, u in q) for q in a.tris]


# ---------------------------------------------------------------- колеса: безсередковий обід на п'ятипроменевій литій маточині
def spokes(m, c, s, x0, x1, hi, r0=.095, r1=.232):
    """промені: ребро посередині, розширення до притискача; x0, x1 - виліт біля маточини й біля обода"""
    for k in range(5):
        t = 2 * math.pi * (k + .25) / 5; d, e, ax = np.array((0, math.cos(t), math.sin(t))), np.array((0, -math.sin(t), math.cos(t))), np.array((s, 0, 0.))
        prof = lambda q: [(-1.25, -.055), (-1.0, -.012), (-.55, 0), (-.28, .012), (0, .016), (.28, .012), (.55, 0), (1.0, -.012), (1.25, -.055)] if hi else [(-1.2, -.05), (-.5, 0), (.5, 0), (1.2, -.05)]
        L = [(0, .050), (.25, .040), (.5, .034), (.75, .033), (.9, .037), (1, .037)] if hi else [(0, .05), (1, .036)]; G = [[c + d * (r0 + (r1 - r0) * q) + e * a * b + ax * (x0 + (x1 - x0) * q + h) for a, h in prof(q)] for q, b in L]
        surf(m, G, F('rim'), lambda p: ax); E = G[-1]; surf(m, [E, [p - ax * .06 for p in E]], F('rim'), lambda p: d)
        if hi: b = c + d * (r1 - .020) + ax * (x1 + .008); Z.tube(m, b, b + ax * .042, .0085, 'steelk', 8); Z.tube(m, b + ax * .010, b + ax * .026, .016, 'steelk', 6); g = c + d * (r1 + .002) + ax * (x1 + .004); W = [g + d * u + e * v + ax * h for u, v, h in ((-.045, -.030, .010), (-.045, .030, .010), (.022, .034, -.006), (.022, -.034, -.006))]; Z.cap(m, W, ax, F('rim')); surf(m, [W + W[:1], [p - ax * .02 for p in W + W[:1]]], F('rim'), lambda p: p - g)


def hub_front(m, x, y, z, s, hi):
    c = np.array((x, y, z)); a = (s, 0, 0); n = 36 if hi else 12; ax = np.array(a, float)
    Z.revolve(m, [(.284, .104), (.281, .118), (.272, .126), (.258, .122), (.246, .108)], c, a, F('rim'), n, caps=False, face=1); Z.revolve(m, [(.246, .108), (.244, .07), (.244, -.10)], c, a, F('rim'), n, caps=False, face='in'); Z.revolve(m, [(.175, .000), (.160, .030), (.135, .048), (.112, .056)], c, a, F('rim'), n, caps=False, face='out'); Z.revolve(m, [(0, -.05), (.245, -.05)], c, a, F('under'), n, caps=False, face=1)
    Z.revolve(m, [(.112, .055), (.098, .066), (.082, .074), (.074, .088), (.070, .122), (.060, .136), (.034, .146), (0, .149)], c, a, F('rim'), n, caps=False, face='out'); spokes(m, c, s, .052, .094, hi)
    for k in range(5) if hi else (): t = 2 * math.pi * (k + .75) / 5; q = c + np.array((0, math.cos(t), math.sin(t))) * .145 + ax * .040; Z.tube(m, q, q + ax * .014, .013, 'rim', 6)
    for k in range(5) if hi else (): t = 2 * math.pi * k / 5; q = c + np.array((0, math.cos(t), math.sin(t))) * .058 + ax * .134; Z.tube(m, q, q + ax * .008, .006, 'steelk', 6)


def hub_rear(m, x, y, z, s, hi):
    c = np.array((x, y, z)); a = (s, 0, 0); n = 36 if hi else 12; ax = np.array(a, float)
    Z.revolve(m, [(.284, .104), (.281, .118), (.272, .126), (.258, .122), (.246, .108)], c, a, F('rim'), n, caps=False, face=1); Z.revolve(m, [(.246, .108), (.244, .07), (.244, -.17)], c, a, F('rim'), n, caps=False, face='in'); Z.revolve(m, [(0, -.168), (.245, -.168)], c, a, F('under'), n, caps=False, face=1)
    Z.revolve(m, [(.175, -.165), (.160, -.135), (.138, -.115), (.130, -.03), (.126, -.012), (.112, -.006), (.106, .004), (.100, .030), (.080, .042), (0, .044)], c, a, F('rim'), n, caps=False, face='out'); spokes(m, c, s, -.120, -.080, hi, .12)
    for k in range(10) if hi else (): t = 2 * math.pi * k / 10; q = c + np.array((0, math.cos(t), math.sin(t))) * .117 + ax * -.012; Z.tube(m, q, q + ax * .018, .0085, 'steelk', 6)
