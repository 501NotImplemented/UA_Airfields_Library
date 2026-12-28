"""Спорядження військової стоянки: драбини до кабіни, буксирувальне водило, майданчик обслуговування,
цегляна комірка й бетонний блок стоянки з номером.

Джерело - кадри відео каналу youtube.com/@khmel71, розміри зняті відносно зросту людей (1.75-1.78 м), точність 5-10 см:
драбина МіГ-29 - Васильків (0ELbgSiTmuE, 7:05, майже точно збоку) і Мукачево (kJZKO7bnNf0, 1:12);
драбина Су-24 і майданчик - Луцьк (98_fmzAq-Qs, 0:10 і 0:03); водило - UfujwjaErOw, 1:07 і kJZKO7bnNf0, 1:41;
комірка - Озерне (kUWZirnGIMg, 0:30); блок зі щоглою - Васильків (0ELbgSiTmuE, 1:55).
Припущення: глибина комірки й блока, їх задні стінки, вилка водила, дальній від глядача бік майданчика.
Осі: x праворуч, y уперед, z вгору. Запуск: python make_stand_equipment.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import make_skp11 as Z
from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

W, H = 2048, 1024
PX = 1024 / 6                                                                               # роздільність стін, px/м
REG = {'wall': (0, 0, 1024, 376), 'brick': (1024, 0, 512, 376), 'gate': (1540, 0, 344, 376), 'hatch': (1892, 0, 128, 136), 'lamp': (1892, 140, 64, 64),
       'orange': (0, 400, 1024, 96), 'yellow': (1024, 400, 1024, 96), 'red': (0, 500, 1024, 96), 'grey': (1024, 500, 1024, 96),
       'slab': (0, 600, 1024, 64), 'white': (1024, 600, 512, 96), 'pink': (1536, 600, 512, 96), 'circle': (0, 700, 1536, 128), 'plate': (1536, 700, 256, 128), 'roof': (1792, 700, 256, 128),
       'number': (0, 832, 1536, 128), 'rubber': (1536, 832, 128, 128), 'dark': (1664, 832, 128, 128), 'stripes': (1792, 832, 128, 128), 'wood': (0, 968, 1024, 48), 'steel': (1024, 968, 256, 48), 'brown': (1290, 968, 256, 48), 'mast': (1550, 968, 490, 48)}
Z.REG, Z.W, Z.H = REG, W, H
uv, grid, cap, rext, revolve, rounded, flat = Z.uv, Z.grid, Z.cap, Z.rext, Z.revolve, Z.rounded, Z.flat
LONG = ('orange', 'yellow', 'red', 'grey', 'wood')                                          # смуги фарби 4 м завдовжки
_k = [0]


def start(L):
    """зсув уздовж смуги фарби, щоб сусідні труби мали різні потертості"""
    _k[0] = (_k[0] * 16807 + 11) % 2147483647; return (_k[0] % 997) / 997 * max(0, 1 - L / 4)


def fillet(pts, r, k):
    P = [np.asarray(p, float) for p in pts]
    if r <= 0 or len(P) < 3 or k < 1: return P
    out = [P[0]]
    for a, b, c in zip(P, P[1:], P[2:]):
        la, lc = np.linalg.norm(a - b), np.linalg.norm(c - b); q = min(r, la * .45, lc * .45); p1, p2 = b + (a - b) / la * q, b + (c - b) / lc * q
        out += [(1 - t) ** 2 * p1 + 2 * (1 - t) * t * b + t * t * p2 for t in np.linspace(0, 1, k + 1)]
    return out + [P[-1]]


def pipe(m, pts, r, paint, seg=10, bend=.08, caps=True, flat_=None):
    """труба вздовж ламаної із заокругленими згинами; flat_=(півширина x, півтовщина) - прямокутна шина замість круглої труби"""
    lo = Z.LOW; seg = 4 if lo else seg; P = fillet(pts, bend, 1 if lo else 4); L = sum(np.linalg.norm(b - a) for a, b in zip(P, P[1:])); s = start(L) * 4; rows = []; e1 = None
    for i, p in enumerate(P):
        t = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]; t /= np.linalg.norm(t)
        if flat_: e1 = np.array([1., 0, 0])
        elif e1 is None: e1 = np.cross(t, (0, 0, 1.) if abs(t[2]) < .9 else (1., 0, 0))
        e1 = e1 - t * np.dot(e1, t); e1 /= np.linalg.norm(e1); e2 = np.cross(t, e1)
        if i: s += np.linalg.norm(p - P[i - 1])
        if flat_:
            a, b = flat_; c = min(a, b) * .35
            ring = [(-a, -b), (a, -b), (a, b), (-a, b)] if lo else [(-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c)]
            n = len(ring); pr = [p + e1 * x + e2 * y for x, y in ring]; nr = [e1 * x / a + e2 * y / b for x, y in ring]
        else:
            n = seg; an = [2 * math.pi * (j + .5 * lo) / n for j in range(n)]; nr = [e1 * math.cos(q) + e2 * math.sin(q) for q in an]; pr = [p + q * r for q in nr]
        rows.append((s, pr, nr, t))
    U = lambda s, j: uv(paint, s / 4, j / n) if paint in LONG else uv(paint, (s * .9) % 1 if len(P) == 2 else .5, j / n)
    for (s0, a, na, _), (s1, b, nb, _) in zip(rows, rows[1:]):
        for j in range(n):
            q = (j + 1) % n
            Z.add_facet(m, (b[q], b[j], a[j]), (nb[q], nb[j], na[j]), (U(s1, j + 1), U(s1, j), U(s0, j))); Z.add_facet(m, (a[q], b[q], a[j]), (na[q], nb[q], na[j]), (U(s0, j + 1), U(s1, j + 1), U(s0, j)))   # лице за обходом кільця
    if caps:
        for (s, p, _, t), g in ((rows[0], -1), (rows[-1], 1)): cap(m, p, t * g, lambda q, n_, c: U(s, .5))


def box(m, x0, x1, y0, y1, z0, z1, paint, r=.006):
    """брусок з фаскою; фарба лягає вздовж найдовшого боку"""
    lo, hi = np.minimum((x0, y0, z0), (x1, y1, z1)), np.maximum((x0, y0, z0), (x1, y1, z1)); d = hi - lo; st = start(max(d))
    def f(p, n, c):
        k = int(np.argmax(np.abs(n))); a, b = [i for i in range(3) if i != k]
        if d[b] > d[a]: a, b = b, a
        return uv(paint, st + (p[a] - lo[a]) / 4, (p[b] - lo[b]) / max(d[b], .375)) if paint in LONG else uv(paint, (p[a] - lo[a]) / max(d[a], .5), (p[b] - lo[b]) / max(d[b], .25))
    x0, y0, z0 = lo; x1, y1, z1 = hi
    if Z.LOW: rext(m, [(y0, z0), (y1, z0), (y1, z1), (y0, z1)], x0, x1, 0, f, 'x', 0)
    else: rext(m, rounded([(y0, z0), (y1, z0), (y1, z1), (y0, z1)], r, 1), x0, x1, min(r, (x1 - x0) * .3), f, 'x', 1)


def wheel(m, x, y, z, r, w, s=1):
    """гумове коліщатко з диском, вісь уздовж x"""
    sg = 8 if Z.LOW else 24; b = flat('rubber')
    revolve(m, [(r * .62, -w / 2), (r * .86, -w / 2), (r * .97, -w * .36), (r, -w * .15), (r, w * .15), (r * .97, w * .36), (r * .86, w / 2), (r * .62, w / 2)], (x, y, z), (1, 0, 0), b, sg, caps=False)
    for q in (-1, 1): revolve(m, [(0, q * w * .42), (r * .18, q * w * .42), (r * .24, q * w * .28), (r * .55, q * w * .25), (r * .62, q * w * .5)], (x, y, z), (1, 0, 0), flat('steel'), sg, caps=False, face=q)
    if not Z.LOW: pipe(m, [(x - w * .75, y, z), (x + w * .75, y, z)], r * .1, 'steel', 8)


def bolt(m, p, ax, r=.014):
    if not Z.LOW: p = np.asarray(p, float); pipe(m, [p, p + np.asarray(ax, float) * r * .9], r, 'steel', 6)


# ---------------------------------------------------------------- драбини
def rungs(m, rail, half, step, paint, r=.014):
    """щаблі між боковинами через рівні відстані вздовж ламаної rail [(y, z)]"""
    P = [np.asarray(p, float) for p in rail]; s = step * .9
    for a, b in zip(P, P[1:]):
        L = np.linalg.norm(b - a)
        while s < L - .03: q = a + (b - a) * s / L; pipe(m, [(-half, *q), (half, *q)], r, paint, 8, caps=False); s += step
        s -= L


def ladder_mig(m):
    """боковини - шини 60 x 26 мм зі зламом, зверху жовті гаки на борт, посередині упори"""
    rail = [(0, .03), (.55, 1.73), (.95, 2.23)]; h = .20
    for s in (-1, 1):
        pipe(m, [(s * h, y, z) for y, z in rail], 0, 'orange', bend=.12, flat_=(.013, .032))
        pipe(m, [(s * h, .93, 2.20), (s * h, 1.01, 2.37), (s * h, 1.09, 2.42), (s * h, 1.17, 2.36), (s * h, 1.19, 2.27)], .015, 'yellow', 10, bend=.05)
        box(m, s * h - .022, s * h + .022, .90, .97, 2.17, 2.25, 'yellow'); box(m, s * h - .022, s * h + .022, -.035, .045, 0, .055, 'rubber', .008)
        pipe(m, [(s * h, .50, 1.58), (s * h, .64, 1.62)], .013, 'orange', 8); revolve(m, [(0, .03), (.035, .03), (.042, .015), (.038, 0), (0, 0)], (s * h, .635, 1.62), (0, 1, 0), flat('rubber'), 6 if Z.LOW else 14, caps=False, face='out')
        pipe(m, [(s * h, .30, .95), (s * h, .64, 1.60)], .010, 'orange', 8)
        for y, z in ((.545, 1.70), (.93, 2.19)): bolt(m, (s * (h + .013), y, z), (s, 0, 0))
    rungs(m, rail, h, .285, 'orange', .015); pipe(m, [(-h, 1.09, 2.42), (h, 1.09, 2.42)], .012, 'yellow', 8); pipe(m, [(-h, .62, 1.62), (h, .62, 1.62)], .012, 'orange', 8)


def ladder_su(m):
    """боковини з двох паралельних труб зі зв'язками, верх загнутий у кабіну, знизу підкіс з упорами"""
    main = [(0, .02), (.33, 2.86), (.45, 3.0), (.67, 3.01)]; hand = [(-.075, .30), (.235, 2.88), (.38, 3.13), (.52, 3.17), (.69, 3.12), (.71, 3.02)]; h = .19
    for s in (-1, 1):
        x = s * h
        pipe(m, [(x, *p) for p in main], .019, 'red', 12, bend=.12); pipe(m, [(x, *p) for p in hand], .014, 'red', 10, bend=.09)
        pipe(m, [(x, -.075, .30), (x, .018, .22)], .014, 'red', 8)
        for k in range(9): z = .45 + k * .30; y = .33 * (z - .02) / 2.84; pipe(m, [(x, y, z), (x, float(np.interp(z + .012, [q[1] for q in hand[:2]], [q[0] for q in hand[:2]])), z + .012)], .010, 'red', 8, caps=False)
        box(m, x - .028, x + .028, -.04, .04, 0, .045, 'rubber', .008)
        pipe(m, [(x, .225, 1.95), (x, .655, 1.73), (x, .145, 1.23)], .014, 'red', 10, bend=.03)
        revolve(m, [(0, .05), (.036, .05), (.045, .03), (.040, 0), (0, 0)], (x, .65, 1.73), (0, 1, 0), flat('rubber'), 6 if Z.LOW else 14, caps=False, face='out')
    pipe(m, [(-h, .655, 1.73), (h, .655, 1.73)], .012, 'red', 8); pipe(m, [(-h, .67, 3.01), (h, .67, 3.01)], .014, 'red', 8)
    rungs(m, main[:2], h, .30, 'red', .014)


def turned(src, fn_p, fn_n):
    """копія сітки після жорсткого перетворення"""
    out = Mesh(); out.tris = [tuple((fn_p(p), fn_n(n), u) for p, n, u in t) for t in src.tris]; return out


def laid(src, dy, dz_):
    """драбина лежить на бетоні: пряма ділянка з нахилом (dy, dz_) стає горизонтальною, гаки й упори вгору, початок координат посередині"""
    a = math.atan2(dz_, dy); c, s = math.cos(a), math.sin(a); R = np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) @ np.diag([1., 1, 1])
    F = np.diag([1., 1, -1]); q = [F @ (R @ p) for t in src.tris for p, _, _ in t]; dz = -min(v[2] for v in q); ym = (min(v[1] for v in q) + max(v[1] for v in q)) / 2
    out = Mesh(); out.tris = [tuple((F @ (R @ p) + (0, -ym, dz), F @ (R @ n), u) for p, n, u in t[::-1]) for t in src.tris]; return out


# ---------------------------------------------------------------- водило
def towbar(m, paint):
    """труба з гаком, скринька зверху, демпфер біля вилки, два коліщатка на рамі; стоїть відчеплене, гаком на бетоні"""
    b = Mesh(); z = .46
    pipe(b, [(0, 1.02, z), (0, 4.25, z)], .057, paint, 18); pipe(b, [(0, 4.25, z), (0, 4.40, z)], .042, paint, 14)
    for y in (1.45, 2.95, 4.18): revolve(b, [(.057, -.03), (.068, -.026), (.068, .026), (.057, .03)], (0, y, z), (0, 1, 0), flat('dark'), 6 if Z.LOW else 18, caps=False)
    n = 8 if Z.LOW else 22; R_, r_ = .062, .020                                             # петля гака
    grid(b, [[np.array([(R_ + r_ * math.cos(q)) * math.cos(a), 4.46 + (R_ + r_ * math.cos(q)) * math.sin(a), z + r_ * math.sin(q)]) for q in np.linspace(0, 2 * math.pi, 4 if Z.LOW else 8, endpoint=False)] for a in np.linspace(0, 2 * math.pi, n + 1)],
         flat('steel'), close_j=True, nfix=lambda p, nn: nn if np.dot(nn, p - np.array([p[0] / (math.hypot(p[0], p[1] - 4.46) + 1e-9) * R_, 4.46 + (p[1] - 4.46) / (math.hypot(p[0], p[1] - 4.46) + 1e-9) * R_, z])) >= 0 else -nn)
    box(b, -.085, .085, 2.35, 2.50, z + .05, z + .33, paint, .012)                          # скринька з пальцями
    if not Z.LOW:
        box(b, -.092, .092, 2.343, 2.507, z + .315, z + .34, paint, .006); box(b, -.03, .03, 2.498, 2.515, z + .22, z + .27, 'steel', .004)
        for s in (-1, 1): pipe(b, [(s * .05, 3.35, z), (s * .20, 3.35, z + .02), (s * .20, 3.62, z + .02), (s * .05, 3.62, z)], .011, paint, 8, bend=.05)   # ручки
    box(b, -.17, .17, .66, 1.02, z - .12, z + .10, 'brown', .018)                           # демпфер
    for s in (-1, 1):
        box(b, s * .185 - .015, s * .185 + .015, .60, 1.08, z - .10, z + .08, paint)
        pipe(b, [(s * .06, 1.0, z + .03), (s * .06, .70, z + .13)], .022, 'steel', 10)
        pipe(b, [(s * .185, .66, z - .02), (s * .21, .40, z - .06), (s * .21, 0, z - .10)], 0, paint, bend=.10, flat_=(.018, .055))   # щоки вилки
        revolve(b, [(0, -.026), (.030, -.026), (.034, -.020), (.034, .020), (.030, .026), (0, .026)], (s * .21, 0, z - .10), (1, 0, 0), flat('dark'), 8 if Z.LOW else 18, caps=False, face='out')
        pipe(b, [(s * .19, 0, z - .10), (s * .10, 0, z - .10)], .020, 'steel', 10)
        # рама коліщаток: від труби донизу й назовні, амортизатор-пружина
        pipe(b, [(s * .05, 1.55, z - .02), (s * .30, 1.42, .27), (s * .42, 1.30, .24)], .022, paint, 12, bend=.10); pipe(b, [(s * .185, 1.02, z - .06), (s * .36, 1.22, .25), (s * .42, 1.30, .24)], .018, paint, 10, bend=.06)
        box(b, s * .42 - .05, s * .42 + .05, 1.26, 1.34, .22, .27, paint)
        for q in (-1, 1): box(b, s * .42 + q * .052 - .006, s * .42 + q * .052 + .006, 1.265, 1.335, .10, .25, paint, .004)
        wheel(b, s * .42, 1.30, .13, .13, .075)
        if not Z.LOW:
            p0, p1 = np.array([s * .07, 1.30, z - .02]), np.array([s * .33, 1.30, .28]); ax = (p1 - p0) / np.linalg.norm(p1 - p0); e1 = np.array([0, 1., 0]); e2 = np.cross(ax, e1)
            pipe(b, [p0, p1], .012, 'steel', 8); pipe(b, [p0 + (p1 - p0) * (.15 + .7 * k / 56) + (e1 * math.cos(2 * math.pi * k / 8) + e2 * math.sin(2 * math.pi * k / 8)) * .028 for k in range(57)], .005, 'dark', 5, bend=0)
    pipe(b, [(-.40, 1.30, .245), (.40, 1.30, .245)], .018, paint, 10)
    if not Z.LOW: pipe(b, [(.03, 1.10, z - .06), (.10, 1.6, z - .13), (.08, 2.1, z - .12), (.04, 2.34, z - .03)], .010, 'rubber', 6, bend=.2)   # шланг
    ang = math.asin((z - .02 - .022) / math.hypot(3.22, z - .13)) ; c0 = np.array([0, 1.30, .13]); best = None
    for a in np.linspace(0, .2, 401):                                                       # нахил, за якого петля лягає на бетон
        zz = c0[2] - 3.22 * math.sin(a) + (z - .02 - c0[2]) * math.cos(a)
        if best is None or abs(zz) < best[0]: best = (abs(zz), a)
    a = best[1]; R = np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])
    m.tris += turned(b, lambda p: R @ (p - c0) + c0 - (0, 2.2, 0), lambda n: R @ n).tris


# ---------------------------------------------------------------- майданчик
def platform(m):
    """пересувний майданчик: настил 2.3 x 1.1 м на висоті 1.5 м, ферма, коліщатка, трап праворуч, поручень з боку -y"""
    p = 'orange'; X, Y = 1.0, .50
    box(m, -1.17, 1.17, -.58, .58, 1.455, 1.50, 'wood', .006); U = lambda q, n, c: uv('plate', ((q[0] + 1.2) * 1.2) % 1 if 0 else (q[0] + 1.17) / 2.34, (q[1] + .58) / 1.16)
    cap(m, [np.array(q) for q in ((-1.15, -.56, 1.5015), (1.15, -.56, 1.5015), (1.15, .56, 1.5015), (-1.15, .56, 1.5015))], (0, 0, 1), U)
    for s in (-1, 1):
        box(m, -1.10, 1.10, s * .52 - .025, s * .52 + .025, 1.37, 1.455, p); box(m, s * 1.07 - .025, s * 1.07 + .025, -.52, .52, 1.37, 1.455, p)
        box(m, -1.02, 1.02, s * .48 - .02, s * .48 + .02, 1.31, 1.365, p)
        # борт ферми: верхній і нижній пояси зі згинами, розкоси
        pipe(m, [(-X, s * Y, .36), (-X, s * Y, 1.24), (X, s * Y, 1.24), (X, s * Y, .36)], .030, p, 14, bend=.13); pipe(m, [(-X, s * Y, .36), (X, s * Y, .36)], .026, p, 12)
        xs = np.linspace(-X + .05, X - .05, 7)
        for k in range(6): pipe(m, [(xs[k], s * Y, .36 if k % 2 == 0 else 1.24), (xs[k + 1], s * Y, 1.24 if k % 2 == 0 else .36)], .016, p, 10, caps=False)
        pipe(m, [(-.35, s * Y, .37), (-.35, s * Y, 1.23)], .014, p, 8, caps=False)
        for x in (-X + .16, -.35, .35, X - .16): box(m, x - .035, x + .035, s * Y - .022, s * Y + .022, 1.255, 1.375, p, .004)   # опори настилу на фермі
        for x in (-X, X):                                                                   # гільзи, опори, коліщатка
            revolve(m, [(.030, -.06), (.048, -.055), (.048, .055), (.030, .06)], (x, s * Y, .70), (0, 0, 1), flat('orange'), 6 if Z.LOW else 16, caps=False)
            pipe(m, [(x, s * Y, .36), (x, s * Y, .27)], .034, p, 14); box(m, x - .06, x + .06, s * Y - .06, s * Y + .06, .255, .275, p)
            for q in (-1, 1): box(m, x + q * .042 - .005, x + q * .042 + .005, s * Y - .035, s * Y + .035, .10, .26, p, .003)
            wheel(m, x, s * Y, .125, .125, .06)
            if not Z.LOW: pipe(m, [(x + .048, s * Y, .70), (x + .09, s * Y, .70), (x + .09, s * Y, .65)], .008, 'steel', 6, bend=.02)   # стопор гільзи
    for x in (-X, X):
        pipe(m, [(x, -Y, .36), (x, Y, .36)], .024, p, 12); pipe(m, [(x, -Y, .78), (x, Y, .78)], .018, p, 10); pipe(m, [(x, -Y, 1.22), (x, Y, 1.22)], .022, p, 12)
        pipe(m, [(x, -Y, .37), (x, Y, .77)], .014, p, 8)
    for x in (-.5, 0, .5): pipe(m, [(x, -Y, .36), (x, Y, .36)], .014, p, 8)
    # поручень: спереду й ліворуч, праворуч спускається до трапа
    z = 2.50
    pipe(m, [(-1.10, .50, 1.50), (-1.10, .50, z), (-1.10, -.52, z), (.55, -.52, z), (1.00, -.52, 2.10), (1.10, -.52, 2.02), (1.10, -.52, 1.50)], .019, p, 12, bend=.07)
    for x in (-1.10, -.30, .52): pipe(m, [(x, -.52, 1.46), (x, -.52, z - .01)], .019, p, 12)
    pipe(m, [(-1.10, .50, 1.94), (-1.10, -.52, 1.94), (1.10, -.52, 1.94)], .012, p, 8, bend=.05)
    box(m, .86, 1.20, -.70, -.532, 1.50, 1.80, p, .012)                                      # коробка керування
    if not Z.LOW: box(m, .90, 1.16, -.708, -.70, 1.56, 1.76, 'grey', .003); box(m, 1.10, 1.13, -.716, -.706, 1.64, 1.68, 'dark', .003)
    # трап: дві боковини, щаблі-сходинки, дугові поручні
    for y in (-.46, .08):
        pipe(m, [(1.12, y, 1.46), (1.52, y, .12)], 0, p, flat_=(.022, .034)); pipe(m, [(1.13, y, 1.50), (1.13, y, 2.10), (1.33, y, 2.10), (1.62, y, 1.20), (1.62, y, .62), (1.40, y, .52)], .017, p, 12, bend=.14)
        pipe(m, [(1.24, y, 1.06), (1.62, y, 1.06)], .012, p, 8); box(m, 1.48, 1.57, y - .03, y + .03, .06, .13, 'rubber')
    for k in range(5): t = (k + 1) / 5.6; x, zz = 1.12 + .40 * t, 1.46 - 1.34 * t; box(m, x - .07, x + .09, -.45, .07, zz - .012, zz + .012, p, .004)
    pipe(m, [(1.36, -.46, .64), (1.0, -.46, .40)], .014, p, 8); pipe(m, [(1.36, .08, .64), (1.0, .08, .40)], .014, p, 8)
    # дишло ліворуч
    for s in (-1, 1): pipe(m, [(-1.0, s * .42, .34), (-1.62, s * .05, .16)], .020, p, 10)
    pipe(m, [(-1.60, 0, .165), (-2.05, 0, .045)], .024, p, 12)
    revolve(m, [(.030, -.012), (.055, -.012), (.055, .012), (.030, .012), (.030, -.012)], (-2.10, 0, .035), (0, 0, 1), flat('steel'), 8 if Z.LOW else 16, caps=False)


# ---------------------------------------------------------------- комірка й блок стоянки
SW, SD, SH = 3.0, 3.0, 2.2                                                                  # півширина, глибина, висота стін


def panel(m, P, nrm, name, r=(0, 0, 1, 1)):
    """чотирикутник P (нижній лівий, нижній правий, верхній правий, верхній лівий) на частині r ділянки"""
    u0, v0, u1, v1 = r; U = [uv(name, a, b) for a, b in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
    for k in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [np.asarray(P[i], float) for i in k], [nrm] * 3, [U[i] for i in k])


def shed(m, num):
    """фасад дивиться на -y, початок координат посередині фасаду"""
    lo = Z.LOW; g = 1.0
    for x0, x1 in ((-SW, -g), (g, SW)): panel(m, [(x0, 0, 0), (x1, 0, 0), (x1, 0, SH), (x0, 0, SH)], (0, -1, 0), 'wall', ((x0 + SW) / 6, 0, (x1 + SW) / 6, 1))
    panel(m, [(-g, 0, 2.10), (g, 0, 2.10), (g, 0, SH), (-g, 0, SH)], (0, -1, 0), 'wall', (.34, .95, .66, 1))
    for s in (-1, 1): panel(m, [(s * g, 0, 0), (s * g, .10, 0), (s * g, .10, 2.10), (s * g, 0, 2.10)], (-s, 0, 0), 'wall', (.34, 0, .36, .95))
    panel(m, [(-g, 0, 2.10), (g, 0, 2.10), (g, .10, 2.10), (-g, .10, 2.10)], (0, 0, -1), 'dark'); panel(m, [(-g, .06, 0), (g, .06, 0), (g, .06, 2.10), (-g, .06, 2.10)], (0, -1, 0), 'gate')
    panel(m, [(SW, 0, 0), (SW, SD, 0), (SW, SD, SH), (SW, 0, SH)], (1, 0, 0), 'brick'); panel(m, [(-SW, SD, 0), (-SW, 0, 0), (-SW, 0, SH), (-SW, SD, SH)], (-1, 0, 0), 'brick', (1, 0, 0, 1))
    panel(m, [(SW, SD, 0), (0, SD, 0), (0, SD, SH), (SW, SD, SH)], (0, 1, 0), 'brick'); panel(m, [(0, SD, 0), (-SW, SD, 0), (-SW, SD, SH), (0, SD, SH)], (0, 1, 0), 'brick', (1, 0, 0, 1))
    def suv(p, n, c):                                                                       # плита покриття
        a = np.abs(n)
        if a[2] > .7: return uv('roof', (p[0] + 3.2) / 6.4, (p[1] + .2) / 3.4)
        return uv('slab', ((p[0] if a[1] > a[0] else p[1]) + 3.2) / 6.4, (p[2] - SH) / .17)
    e = .13; rext(m, rounded([(-e, SH), (SD + e, SH), (SD + e, SH + .15), (-e, SH + .15)], .02, 2 if not lo else 1), -SW - e, SW + e, .015 if not lo else 0, suv, 'x', 2 if not lo else 0)
    box(m, -1.1, 1.1, -.16, 0, 0, .05, 'pink', .01)                                         # поріг
    for s in (-1, 1):
        x = s * 2.14
        if lo: panel(m, [(x - .24, -.012, .80), (x + .24, -.012, .80), (x + .24, -.012, 1.32), (x - .24, -.012, 1.32)], (0, -1, 0), 'hatch')
        else:                                                                               # лючок
            rext(m, rounded([(x - .24, .80), (x + .24, .80), (x + .24, 1.32), (x - .24, 1.32)], .012, 2), -.022, .01, .004, lambda p, n, c, x=x: uv('hatch', (p[0] - x + .24) / .48, (p[2] - .80) / .52), 'y', 1)
            for z in (.90, 1.22): pipe(m, [(x - s * .235, -.026, z - .035), (x - s * .235, -.026, z + .035)], .010, 'brown', 8)
            box(m, x - .02, x + .02, -.04, -.02, .80, .87, 'steel', .004)
        if num is not None:                                                                 # щит з номером
            c = np.array([s * 1.46, -.030, 1.52]); n = 14 if lo else 36; ring = [c + .365 * np.array([math.cos(q), 0, math.sin(q)]) for q in np.linspace(0, 2 * math.pi, n, endpoint=False)]
            cap(m, ring, (0, -1, 0), lambda p, n_, c_: uv('circle', (num + .5 + (p[0] - c[0]) / .365 * .49) / 12, .5 + (p[2] - c[2]) / .365 * .49))
            revolve(m, [(.365, -.028), (.365, 0)], c, (0, -1, 0), flat('white'), n, caps=False)
    if lo: return
    for x in (-.97, 0, .97):                                                                # рама й стулок воріт
        for d in ((-.028, .028) if x == 0 else (0,)): box(m, x + d - .024, x + d + .024, .025, .062, .04, 2.08, 'brown', .004)
    for s in (-1, 1):
        for z in (.08, 1.05, 2.04): box(m, s * .05, s * .95, .030, .062, z - .022, z + .022, 'brown', .004)
        for z in (.35, 1.75): pipe(m, [(s * .995, .020, z - .07), (s * .995, .020, z + .07)], .016, 'brown', 10)
        pipe(m, [(s * .12, .03, 1.15), (s * .12, -.03, 1.15), (s * .12, -.03, 1.33), (s * .12, .03, 1.33)], .009, 'steel', 8, bend=.025)
    box(m, -.09, .09, .012, .032, 1.10, 1.14, 'steel', .003); box(m, -.032, .032, -.014, .014, 1.01, 1.08, 'steel', .008); pipe(m, [(-.02, 0, 1.07), (-.02, 0, 1.12), (.02, 0, 1.12), (.02, 0, 1.07)], .006, 'steel', 8, bend=.02)
    pipe(m, [(SW - .10, -.02, SH), (SW - .10, -.02, .0)], .016, 'grey', 10)                 # ввід кабелю
    for z in (.4, 1.2, 2.0): box(m, SW - .13, SW - .07, -.03, 0, z - .012, z + .012, 'steel', .003)


def block(m, num):
    """бетонний блок 6 x 1.6 x 1 м зі скошеними кутами, отвори кабелів, щогла 4.4 м з прожектором"""
    lo = Z.LOW; hx, hy, c, HH = 3.0, .80, .55, .96
    P = [(-hx + c, -hy), (hx - c, -hy), (hx, -hy + c), (hx, hy - c), (hx - c, hy), (-hx + c, hy), (-hx, hy - c), (-hx, -hy + c)]
    cuts = [-hx + c, -1.65, .35, 1.75, hx - c]
    faces = [((cuts[k], -hy), (cuts[k + 1], -hy), ('white', 'pink', 'white', 'pink')[k]) for k in range(4)] + [(P[1], P[2], 'pink'), (P[2], P[3], 'white'), (P[3], P[4], 'pink')]
    faces += [((-cuts[k], hy), (-cuts[k + 1], hy), ('white', 'pink', 'white', 'pink')[k]) for k in range(4)] + [(P[5], P[6], 'pink'), (P[6], P[7], 'white'), (P[7], P[0], 'pink')]
    for a, b, nm in faces:
        a, b = np.array(a), np.array(b); t = b - a; L = np.linalg.norm(t); n = (t[1] / L, -t[0] / L, 0); s = start(L * 1.2)
        panel(m, [(*a, 0), (*b, 0), (*b, HH), (*a, HH)], n, nm, (s, 0, s + L / 3.4, 1))
    def tuv(p, n, c_): return uv('roof', (p[0] + 3.1) / 6.2, (p[1] + .9) / 1.8) if abs(n[2]) > .7 else uv('slab', ((p[0] if abs(n[1]) > abs(n[0]) else p[1]) + 3.1) / 6.2, (p[2] - HH) / .07)
    top = [np.array([q[0] * 1.014, q[1] * 1.05]) for q in P]; rows = [(HH, 0), (HH + .055, 0), (HH + .07, .015)]
    grid(m, [[np.array([*(q * (1 - d / 2)), z]) for q in top] for z, d in rows], tuv, close_j=True, nfix=lambda p, n: n if np.dot(n, (p[0], p[1], .01)) >= 0 else -n)
    cap(m, [np.array([*(q * (1 - .0075)), HH + .07]) for q in top], (0, 0, 1), tuv); cap(m, [np.array([*q, HH]) for q in top], (0, 0, -1), flat('dark'))
    for f in (-1, 1):
        for x, r, z in ((.95, .10, .50), (2.1, .055, .45)):
            revolve(m, [(r * 1.35, 0), (r * 1.35, .02), (r, .024), (r * .94, .004)], (f * -x if f > 0 else x, f * hy, z), (0, f, 0), flat('grey'), 8 if lo else 24, caps=False, face=f)
            revolve(m, [(0, .005), (r * .96, .005)], (f * -x if f > 0 else x, f * hy, z), (0, f, 0), flat('dark'), 8 if lo else 24, caps=False, face=f)
        if num is not None: x = f * 2.05; s = 1 if f < 0 else -1; panel(m, [(x - s * .33, f * (hy + .006), .10), (x + s * .33, f * (hy + .006), .10), (x + s * .33, f * (hy + .006), .80), (x - s * .33, f * (hy + .006), .80)], (0, f, 0), 'number', (num / 12 + .004, 0, (num + 1) / 12 - .004, 1))
    # щогла
    x = 1.75; z1 = HH + 4.45
    G = [[np.array([x + a * w, b * w, z]) for a, b in ((-1, -.8), (-.8, -1), (.8, -1), (1, -.8), (1, .8), (.8, 1), (-.8, 1), (-1, .8))] for z, w in ((HH, .12), (z1, .085))]
    grid(m, G, lambda p, n, c_: uv('mast', (p[2] - HH) / 4.5, ((p[0] - x) + p[1] + .25) * 2), close_j=True, nfix=lambda p, n: n if np.dot(n, p - np.array([x, 0, p[2]])) >= 0 else -n); cap(m, G[1], (0, 0, 1), flat('roof'))
    for z in (HH + .9, HH + 2.0, HH + 3.6): q = .12 - .035 * (z - HH) / 4.45; box(m, x - .055, x - .005, q - .004, q + .022, z - .012, z + .012, 'steel', .003)   # скоби кабелю
    box(m, x - .32, x + .32, -.05, .05, z1, z1 + .04, 'grey'); box(m, x - .20, x + .20, -.10, -.075, HH + 3.0, HH + 3.05, 'grey'); box(m, x - .20, x + .20, .10, .125, HH + 3.0, HH + 3.05, 'grey')
    ax = np.array([0, -math.cos(.35), -math.sin(.35)]); c0 = np.array([x - .18, -.02, z1 + .24])
    revolve(m, [(0, -.17), (.07, -.16), (.13, -.08), (.155, .02), (.165, .05), (.155, .055)], c0, ax, flat('grey'), 8 if lo else 24, caps=False); revolve(m, [(0, .04), (.157, .04)], c0, ax, lambda p, n, c_: uv('lamp', .5 + (p[0] - c0[0]) / .33, .5 + (p[2] - c0[2]) / .33), 8 if lo else 24, caps=False, face=1)
    for s in (-1, 1): pipe(m, [(c0[0] + s * .17, -.02, z1 + .24), (c0[0] + s * .17, -.02, z1 + .05), (c0[0], -.02, z1 + .035)], .012, 'grey', 8, bend=.04)
    if not lo: pipe(m, [(x - .18, .05, z1 + .12), (x - .05, .094, z1 - .1), (x - .03, .112, HH + 2.0), (x - .03, .127, HH + .06)], .010, 'rubber', 6, bend=.12)


# ---------------------------------------------------------------- текстура
def textures():
    rng = np.random.default_rng(29); n = lambda h, w, *s: noise(rng, h, w, *s)
    im = Image.new('RGB', (W, H), (120, 120, 118)); d = ImageDraw.Draw(im); rel = np.zeros((H, W)); gloss = np.full((H, W), 45.); font = lambda s: ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf', s)
    def fill(name, col): x, y, w, h = REG[name]; d.rectangle([x, y, x + w - 1, y + h - 1], fill=col)
    for name, col in (('wall', (104, 82, 58)), ('brick', (104, 82, 58)), ('gate', (44, 38, 33)), ('hatch', (100, 80, 57)), ('orange', (222, 92, 34)), ('yellow', (222, 160, 34)), ('red', (184, 44, 30)), ('grey', (128, 132, 130)),
                      ('slab', (176, 172, 162)), ('white', (216, 214, 206)), ('pink', (176, 156, 158)), ('plate', (138, 108, 84)), ('roof', (112, 110, 104)), ('rubber', (36, 36, 35)), ('dark', (26, 26, 25)),
                      ('stripes', (226, 224, 214)), ('wood', (98, 66, 46)), ('steel', (158, 160, 160)), ('brown', (54, 44, 36)), ('mast', (128, 118, 104)), ('circle', (228, 226, 216)), ('number', (226, 224, 216)), ('lamp', (206, 212, 212))): fill(name, col)
    A_ = lambda a, name: a[REG[name][1]:REG[name][1] + REG[name][3], REG[name][0]:REG[name][0] + REG[name][2]]
    # цегла: ряд 75 мм, цеглина 260 мм
    course = .075 * PX; bl = .26 * PX; tone = {}
    for name in ('wall', 'brick'):
        x, y, w, h = REG[name]; yy, xx = np.mgrid[0:h, 0:w]; row = ((h - yy) // course).astype(int); sh = (row % 2) * bl / 2; col = ((xx + sh) // bl).astype(int)
        joint = (((h - yy) % course) < 1.8) | (((xx + sh) % bl) < 1.8); r_ = np.random.default_rng(7).normal(0, 1, (64, 128)); tone[name] = (joint, r_[row % 64, col % 128]); A_(rel, name)[:] -= joint * 1.5
    # смугасті кути фасаду; на боках - лише передній кут
    def stripes(x, y, w, h, dr):
        t = Image.new('RGB', (w * 4, h * 4), (226, 224, 214)); q = ImageDraw.Draw(t); st = w * 4 / 5
        for k in range(-6, 12): a = k * st; q.line([(a, -20), (a + dr * (h * 4 + 40), h * 4 + 20)] if dr > 0 else [(a, h * 4 + 20), (a + h * 4 + 40, -20)], fill=(66, 52, 40), width=int(st * .33))
        im.paste(t.resize((w, h), Image.LANCZOS), (x, y))
    s_ = int(.68 * PX); yt = int(.10 * PX)
    stripes(0, yt, s_, s_, 1); stripes(1024 - s_, yt, s_, s_, -1); stripes(1024, yt, s_, s_, -1)
    for k in range(12):                                                                     # номери 1-12: щит-коло й прямокутник
        for name in ('circle', 'number'):
            x, y, w, h = REG[name]; t = Image.new('RGB', (512, 512), (228, 226, 216)); q = ImageDraw.Draw(t); s = str(k + 1); f = font(380 if name == 'circle' else 470)
            if name == 'circle' and len(s) > 1: f = font(310)
            b = q.textbbox((0, 0), s, font=f); g = Image.new('L', (b[2] - b[0], b[3] - b[1]), 0); ImageDraw.Draw(g).text((-b[0], -b[1]), s, font=f, fill=255)
            if name == 'number': g = g.resize((min(g.width, 400), 400))
            t.paste((34, 32, 30), ((512 - g.width) // 2, (512 - g.height) // 2), g); im.paste(t.resize((128, 128), Image.LANCZOS), (x + k * 128, y))
    x, y, w, h = REG['lamp']; d.ellipse([x + 4, y + 4, x + w - 5, y + h - 5], fill=(236, 240, 238)); d.ellipse([x + 24, y + 24, x + 39, y + 39], fill=(250, 248, 230))
    x, y, w, h = REG['wood']
    for k in range(0, w, 256): d.line([(x + k, y), (x + k, y + h)], fill=(50, 36, 28), width=3)
    x, y, w, h = REG['plate']                                                               # дощаний настил
    for k in range(0, h, 16): d.line([(x, y + k), (x + w, y + k)], fill=(84, 64, 50), width=1); rel[y + k, x:x + w] -= 1.5
    x, y, w, h = REG['hatch']; d.rectangle([x + 5, y + 5, x + w - 6, y + h - 6], outline=(80, 62, 44), width=2)
    x, y, w, h = REG['gate']
    for k in range(0, w, 43): d.line([(x + k, y), (x + k, y + h)], fill=(50, 42, 35), width=1); rel[y:y + h, x + k] -= 1
    rgb = np.asarray(im).astype(float).copy(); DUST, RUST, PRIM = np.array([122, 108, 88.]), np.array([108, 62, 38.]), np.array([126, 120, 110.])
    def blend(name, k, c): s = A_(rgb, name); s[:] = s * (1 - k[..., None]) + c * k[..., None]
    rgb *= 1 + n(H, W, 2.5)[..., None] * .025
    for name in ('wall', 'brick'):
        x, y, w, h = REG[name]; joint, tn = tone[name]; s = A_(rgb, name); s *= (1 + tn * .045 - joint * .16)[..., None]; vy = np.linspace(0, 1, h)[:, None]; zz = SH * (1 - vy)
        blend(name, np.clip((zz < .50) * .62 + 0 * n(h, w, 9), 0, .62), np.array([52, 44, 38.]))                       # темний цоколь
        blend(name, np.clip(n(h, w, 70, 2.5) * .5 + .1, 0, 1) * np.clip(1 - vy * 1.6, 0, 1) * .35, np.array([58, 50, 42.])); blend(name, np.clip((n(h, w, 3) * .6 + n(h, w, 16) * .6 - 1.35) * 1.6, 0, .85), np.array([150, 112, 88.]))   # патьоки, облуплена фарба
        blend(name, np.clip((.28 - zz) / .28, 0, 1) * np.clip(n(h, w, 6) * .3 + .55, 0, 1) * .6, DUST)
    for name, chip, dust in (('orange', 1.75, .16), ('yellow', 1.7, .18), ('red', 1.8, .14), ('grey', 1.7, .2), ('gate', 1.9, .25), ('hatch', 1.8, .2), ('brown', 1.8, .2)):
        x, y, w, h = REG[name]; c = np.clip((n(h, w, 1.6, 2.6) * .55 + n(h, w, 12, 20) * .75 - chip) * 2.2, 0, 1); blend(name, np.clip(c * 1.5, 0, .55), PRIM); blend(name, np.clip(c - .25, 0, 1), RUST)
        blend(name, np.clip(n(h, w, 8, 40) * .16 + dust, 0, .45), DUST); A_(rel, name)[:] -= c * .5; A_(gloss, name)[:] = 95 - c * 70
    for name, col in (('slab', (92, 88, 80)), ('mast', (84, 76, 66)), ('white', (128, 122, 112)), ('pink', (128, 118, 112)), ('roof', (78, 78, 72)), ('circle', (150, 140, 122)), ('number', (150, 142, 128)), ('plate', (90, 72, 58)), ('wood', (70, 54, 42))):
        x, y, w, h = REG[name]; k = np.clip((n(h, w, 2.5) * .5 + n(h, w, 12) * .6 - (.75 if name in ('slab', 'roof') else 1.25)) * .9, 0, .75); blend(name, k, np.array(col, float)); A_(rel, name)[:] -= k * .8
        if name in ('white', 'pink'): vy = np.linspace(0, 1, h)[:, None]; blend(name, np.clip((vy - .68) / .32, 0, 1) * np.clip(n(h, w, 5) * .3 + .6, 0, 1) * .6, np.array([96, 88, 74.])); blend(name, np.clip(n(h, w, 40, 1.5) * .4, 0, .3) * (1 - vy), np.array([110, 104, 94.]))
    A_(gloss, 'steel')[:] = 150; A_(gloss, 'lamp')[:] = 235; A_(gloss, 'rubber')[:] = 30
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(texture_path('stand_equipment.png'), optimize=True)
    nm = np.asarray(normal_map(rel, gloss, 0)).copy(); x, y, w, h = REG['steel']; nm[y:y + h, x:x + w, 2] = 190
    Image.fromarray(nm, 'RGBA').save(texture_path('stand_equipment_NML.png'), optimize=True)


def main():
    textures()
    items = [('ground_equipment/cockpit_ladder_mig29', lambda m: m.tris.extend(laid(made(ladder_mig), .55, 1.70).tris), 120, 900), ('ground_equipment/cockpit_ladder_su24', lambda m: m.tris.extend(laid(made(ladder_su), .31, 2.58).tris), 120, 900),
             ('ground_equipment/towbar_fighter_red', lambda m: towbar(m, 'red'), 120, 900), ('ground_equipment/towbar_fighter_yellow', lambda m: towbar(m, 'yellow'), 120, 900), ('ground_equipment/service_platform_orange', platform, 200, 1500)]
    for k in [None] + list(range(12)):
        t = 'blank' if k is None else '%02d' % (k + 1); items += [('buildings/stand_shed_%s' % t, lambda m, k=k: shed(m, k), 300, 3000), ('apron/stand_block_%s' % t, lambda m, k=k: block(m, k), 300, 3000)]
    for name, fn, near, far in items:
        L = []
        for low in (False, True): Z.LOW = low; _k[0] = 5; L.append(made(fn))
        Z.LOW = False; write_obj8(object_path(name + '.obj'), [(L[0], 0, near), (L[1], near, far)], '../../textures/stand_equipment.png', '../../textures/stand_equipment_NML.png'); p = np.array([q[0] for t in L[0].tris for q in t])
        if '_0' not in name or name.endswith('_07'): print(name, len(L[0].tris), len(L[1].tris), p.min(0).round(2), p.max(0).round(2))


def made(fn): m = Mesh(); fn(m); return m


if __name__ == '__main__':
    main()
