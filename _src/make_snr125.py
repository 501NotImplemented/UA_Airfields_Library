"""Антенний пост СНР-125 (vehicles/snr125_{khaki,green}): причіп, вежа, поворотна балка з площадками, головка з антенами УВ-10, УВ-11 і УВ-12.

Вигляд - за фото музейних станцій спереду, збоку і ззаду (fahrzeugbilder.de, ausairpower.net, pvo.guns.ru, alamy; лише перегляд). Історичний експонат, без прив'язки до чинних позицій.
Припущення: креслень немає, розміри знято з фото за колесом 1,05 м (похибка до 10 %); ходова спільна з П-37 (make_p37). Написів і номерів немає.
Осі: x праворуч, y вперед (куди дивиться антена), z вгору. Запуск: python make_snr125.py [тека виводу]; спершу має відпрацювати make_p37.py (текстури radar_*)"""
import math

import numpy as np

import make_p37 as P
import make_skp11 as Z
from asset_kit import Mesh, face, moved, sheet, turn
from library_paths import object_path
from make_prv13 import beam
from make_stand_equipment import box, pipe
from xpobj import write_obj8

V = np.array
ZB0, ZB1, OY, OZ, EL = 2.92, 3.60, .10, 4.92, math.radians(20)                                # поворотна балка: низ і верх; вісь кута місця
L11, D11, A11 = 3.10, 1.40, math.radians(41)                                                  # крило УВ-11: довжина, глибина, нахил
unit = lambda v: V(v, float) / np.linalg.norm(v)
zz = lambda i: i % 2                                                                          # дзеркальний повтор смуги фарби без швів


def surf(m, G, side, reg='camo'):
    """сітка точок G[i][j]: i - ряди (v дзеркально), j - уздовж; side - приблизний напрям лиця (вектор або функція точки)"""
    G = np.asarray(G, float); I, J = G.shape[:2]; N = np.zeros_like(G); f = side if callable(side) else (lambda p: side)
    for i in range(I):
        for j in range(J): n = np.cross(G[min(i + 1, I - 1), j] - G[max(i - 1, 0), j], G[i, min(j + 1, J - 1)] - G[i, max(j - 1, 0)]); n = n / (np.linalg.norm(n) + 1e-12); N[i, j] = n if n @ f(G[i, j]) >= 0 else -n
    S = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(G[I // 2], axis=0), axis=1))]) * .15; S0 = (abs(G[0, 0]).sum() * .37) % max(.01, .98 - S[-1])      # 300 px/м
    for i in range(I - 1):
        for j in range(J - 1):
            q = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]; U = [Z.uv(reg, S0 + S[b], zz(a)) for a, b in q]
            for t in ((0, 1, 2), (0, 2, 3)):
                A = [G[q[k]] for k in t]; c = np.cross(A[1] - A[0], A[2] - A[0])
                if np.linalg.norm(c) < 1e-8: continue
                t = t if c @ N[q[t[0]]] > 0 else t[::-1]; Z.add_tri(m, [G[q[k]] for k in t], [N[q[k]] for k in t], [U[k] for k in t])


def rivet(m, p, n, r=.013, h=.008):
    if Z.LOW: return
    n = unit(n); a = unit(np.cross(n, (0, 1, 0) if abs(n[1]) < .9 else (1, 0, 0))); b = np.cross(n, a); p = V(p, float); q = [p + (a * math.cos(t) + b * math.sin(t)) * r for t in np.linspace(0, 2 * math.pi, 7)]
    for c, d in zip(q, q[1:]): Z.add_tri(m, [p + n * h, c, d], [n, unit(n * .4 + (c - p) / r), unit(n * .4 + (d - p) / r)], [Z.uv('camo', .5, .5)] * 3)


def tube(m, pts, r, reg='camo', n=10, bend=.05, **k): pipe(m, [tuple(map(float, p)) for p in pts], r, reg, 5 if Z.LOW else n, bend=0 if Z.LOW else bend, **k)


def cyl(m, p, ax, r, h, reg='camo', n=24, e=.015): turn(m, [(0, -h / 2), (r - e, -h / 2), (r, -h / 2 + e), (r, h / 2 - e), (r - e, h / 2), (0, h / 2)], reg, tuple(p), tuple(unit(ax)), n, 50)


class Plate:
    """параболічний відбивач прямокутного контуру, повернутий у своїй площині на rot"""
    def __init__(self, o, f, a, b, rot=0., tilt=0.): self.o, self.f, self.a, self.b, self.rot, self.tilt = V(o, float), f, a, b, rot, tilt

    def w(self, q): c, s = math.cos(self.tilt), math.sin(self.tilt); return self.o + V([q[0], q[1] * c - q[2] * s, q[1] * s + q[2] * c])

    def q(self, u, v, d=0.):
        c, s = math.cos(self.rot), math.sin(self.rot); x, z = u * c - v * s, u * s + v * c; n = unit([-x / (2 * self.f), 1, -z / (2 * self.f)]); return V([x, (x * x + z * z) / (4 * self.f), z]) - n * d

    def P(self, u, v, d=0.): return self.w(self.q(u, v, d))

    def make(self, m, n=8, t=.035, rim=.12, ribs=3):
        n = 4 if Z.LOW else n; U, W = np.linspace(-self.a, self.a, n + 1), np.linspace(-self.b, self.b, n + 1); f = self.w((0, 1, 0)) - self.o
        surf(m, [[self.P(u, v) for u in U] for v in W], f); surf(m, [[self.P(u, v, t) for u in U] for v in W], -f)
        for E, o in (([(u, -self.b) for u in U], (0, -1)), ([(u, self.b) for u in U], (0, 1)), ([(-self.a, v) for v in W], (-1, 0)), ([(self.a, v) for v in W], (1, 0))):                # відбортовка краю
            g = self.P(o[0] * self.a, o[1] * self.b) - self.o; k = .03; inn = lambda e, d: self.P(e[0] - o[0] * k, e[1] - o[1] * k, d)
            surf(m, [[self.P(*e, 0) for e in E], [self.P(*e, rim) for e in E]], g); surf(m, [[self.P(*e, rim) for e in E], [inn(e, rim) for e in E]], -f); surf(m, [[inn(e, rim) for e in E], [inn(e, t) for e in E]], -g)
        if Z.LOW: return
        for k in np.linspace(-1, 1, ribs + 2)[1:-1]:                                          # ребра зі зворотного боку
            for E in ([(k * self.a, v) for v in W], [(u, k * self.b) for u in U]):
                s = unit(self.P(*E[-1]) - self.P(*E[0])); g = np.cross(s, f); r = .016
                for q in (-1, 1): surf(m, [[self.P(*e, t) + g * r * q for e in E], [self.P(*e, rim * .8) + g * r * q for e in E]], g * q)
                surf(m, [[self.P(*e, rim * .8) - g * r for e in E], [self.P(*e, rim * .8) + g * r for e in E]], -f)
        for E, o in (([(u, -self.b) for u in np.linspace(-self.a, self.a, 11)[1:-1]], (0, -1)), ([(u, self.b) for u in np.linspace(-self.a, self.a, 11)[1:-1]], (0, 1)), ([(-self.a, v) for v in np.linspace(-self.b, self.b, 11)[1:-1]], (-1, 0)), ([(self.a, v) for v in np.linspace(-self.b, self.b, 11)[1:-1]], (1, 0))):
            g = self.P(o[0] * self.a, o[1] * self.b) - self.o; [rivet(m, self.P(*e, rim * .6), g - f * (g @ f)) for e in E]


UV10, UV12 = Plate((0, .98, .02), 1.75, .80, .82), Plate((0, .10, 1.80), 1.25, .78, .74, math.radians(38), math.radians(10))


def uv11(m, s):
    """крило УВ-11: плоский хвилевідний короб з параболічною спинкою і розкривом з двох відігнутих полиць"""
    u, t = V([s * math.cos(A11), 0, -math.sin(A11)]), V([s * math.sin(A11), 0, math.cos(A11)]); o = V([s * .46, .30, .98]) - t * .10; y = V([0, 1., 0]); h = .085
    n = 6 if Z.LOW else 18; X = np.linspace(0, L11, n + 1); dep = lambda x: .28 + (D11 - .28) * (1 - (2 * x / L11 - 1) ** 2) ** .75; pt = lambda x, d, k: o + u * x - y * d + t * k
    rows = 3 if Z.LOW else 6
    for k in (-1, 1): surf(m, [[pt(x, dep(x) * r / rows, k * h) for x in X] for r in range(rows + 1)], t * k)
    for k in (-1, 1):                                                                         # фланець спинки
        surf(m, [[pt(x, dep(x) + .03, k * (h + .022)) for x in X], [pt(x, dep(x) - .05, k * (h + .022)) for x in X]], t * k); surf(m, [[pt(x, dep(x) - .05, k * (h + .022)) for x in X], [pt(x, dep(x) - .05, k * h) for x in X]], y)
    surf(m, [[pt(x, dep(x) + .03, -h - .022) for x in X], [pt(x, dep(x) + .03, h + .022) for x in X]], lambda p: -y + u * ((p - o) @ u - L11 / 2) * .4)
    for x, e in ((0, -1), (L11, 1)): surf(m, [[pt(x, d, -h) for d in (0, .28)], [pt(x, d, h) for d in (0, .28)]], u * e)
    if not Z.LOW:
        for x in np.linspace(.08, L11 - .08, 26): [rivet(m, pt(x, dep(x) - .012, k * (h + .022)), t * k) for k in (-1, 1)]
        for k in (-1, 1):
            for x in np.linspace(.35, L11 - .35, 5): q = [pt(x, d, k * h) for d in (.03, dep(x) - .06)]; beam(m, q[0] + t * k * .018, q[1] + t * k * .018, .045, .036, t)      # ребра жорсткості
            for d in (.22, .42):
                for x in np.arange(.15, L11 - .1, .115):
                    if dep(x) > d + .12: rivet(m, pt(x, d, k * h), t * k, .011)
    prof = [(.0, h), (.17, .30), (.40, .37), (.46, .34)]                                      # полиця розкриву: (уперед, убік)
    for k in (-1, 1):
        f = lambda x, a, b: o + u * x + y * a + t * k * b; w = .022; gs = [unit(t * k * (c - a) - y * (d - b)) for (a, b), (c, d) in zip(prof, prof[1:])]; vn = [gs[0], *[unit(p + q) / max(.5, unit(p + q) @ p) for p, q in zip(gs, gs[1:])], gs[-1]]; E = (-.04, L11 * .5, L11 + .04)
        for e_, ((a, b), (c, d)) in enumerate(zip(prof, prof[1:])):
            g = gs[e_]; ga, gb = vn[e_], vn[e_ + 1]; Q = np.linspace(0, 1, 2 if Z.LOW else 3)
            surf(m, [[f(x, a + (c - a) * q, b + (d - b) * q) for x in E] for q in Q], -g); surf(m, [[f(x, a + (c - a) * q, b + (d - b) * q) + (ga + (gb - ga) * q) * w for x in E] for q in Q], g)
            for x, e in ((E[0], -1), (E[-1], 1)): A, B = f(x, a, b), f(x, c, d); surf(m, [[A, B], [A + ga * w, B + gb * w]], u * e)
        a, b = prof[-1]; g = gs[-1]; surf(m, [[f(x, a, b) for x in E], [f(x, a, b) + g * w for x in E]], y)
        if not Z.LOW:
            for x in np.linspace(.10, L11 - .10, 9): beam(m, f(x, .02, h + .03), f(x, .30, .365), .03, .05, u); beam(m, f(x, -.06, h + .015), f(x, .02, h + .03), .03, .04, u)
            for x in np.linspace(.12, L11 - .12, 14): g_ = unit(t * k * .23 - y * .07); rivet(m, f(x, .33, .37 - .02) + g_ * .022, g_, .016)
    for x, e in ((0, -1), (L11, 1)):                                                          # торці розкриву
        for q, g in ((.012, e), (0, -e)): Q = [o + u * (x + e * q) + y * a + t * b for a, b in ((0, -h), (.17, -.30), (.40, -.37), (.46, -.34), (.46, .34), (.40, .37), (.17, .30), (0, h))]; face(m, Q if np.cross(Q[1] - Q[0], Q[4] - Q[0]) @ u * g > 0 else Q[::-1], u * g, [Z.uv('camo', k / 60, .5 + .4 * (k % 2)) for k in range(8)])
    surf(m, [[o + u * x + y * .12 + t * k for x in (.0, L11 / 2, L11)] for k in (-.24, 0, .24)], y, 'radome')                # тканинне вікно
    c = o + u * 1.62 - t * .34 - y * .10; cyl(m, c, u, .17, .62); cyl(m, c + u * .38, u, .11, .16); cyl(m, c - u * .36, u, .13, .12, 'black')                       # блок сканування під крилом
    for q in (-.18, .18): beam(m, c + u * q + t * .12, c + u * q + t * .27, .06, .10, u)
    w = c - t * .27 + u * .12; cyl(m, c - t * .20 + u * .12, t, .035, .16, 'steel', 12)
    if not Z.LOW: tube(m, [w + (u * math.cos(a) + y * math.sin(a)) * .12 for a in np.linspace(0, 2 * math.pi, 25)], .012, 'black', 8, 0); [tube(m, [w, w + (u * math.cos(a) + y * math.sin(a)) * .12], .009, 'black', 6) for a in (0, 2.1, 4.2)]


def head(m):
    """хитна частина, початок координат на осі кута місця"""
    lo = Z.LOW; y = V([0, 1., 0])
    box(m, -.44, .44, -.42, .52, -.62, .98, 'camo', .03); box(m, -.36, .36, -.92, -.42, -.50, .55, 'camo', .03); cyl(m, (0, 0, 0), (1, 0, 0), .13, 1.64, 'steel', 20)
    if not lo:
        for z in (-.40, -.10, .20, .45): beam(m, (-.36, -.925, z), (.36, -.925, z), .03, .03)
        for x in (-.20, .20): box(m, x - .15, x + .15, -.955, -.915, -.42, .42, 'camo', .012); box(m, x + .09, x + .12, -.985, -.95, -.04, .06, 'steel', .006)
        for s in (-1, 1): box(m, s * .40 + (-.14 if s < 0 else 0), s * .40 + (0 if s < 0 else .14), -.34, .10, -.55, -.20, 'camo', .02); tube(m, [(s * .30, -.88, .50), (s * .34, -.70, .86), (s * .40, -.20, 1.02), (s * .46, .15, .80)], .022, 'black', 8, .10)
    UV10.make(m)                                                                              # УВ-10: відбивач, кронштейни, промінь з барабаном опромінювача
    for x in (-.40, .40):
        for z in (-.52, .56): tube(m, [(x * .9, .50, z), UV10.P(x, z - .02, .04)], .035, 'camo', 10)
    a, b = V([.12, .40, -.87]), V([.12, 2.62, -1.04]); beam(m, a, b, .17, .20, (0, 0, 1)); box(m, -.06, .30, .20, .62, -.98, -.56, 'camo', .02)
    if not lo: [beam(m, a + (b - a) * q + (0, 0, .10), a + (b - a) * q + (0, 0, .125), .19, .05, (0, 1, 0)) for q in (.25, .5, .75)]; tube(m, [(.215, .5, -.84), (.215, 1.4, -.90), (.215, 2.3, -.97), (.20, 2.5, -.86)], .016, 'black', 8)
    c = V([.02, 2.70, -.80]); cyl(m, c, (1, 0, 0), .36, .26, 'camo', 36, .025); cyl(m, c + (.17, 0, 0), (1, 0, 0), .26, .10, 'camo', 30); cyl(m, c + (-.28, .02, .05), (1, 0, 0), .15, .34); cyl(m, c + (-.46, .02, .05), (1, 0, 0), .10, .06, 'black')
    box(m, -.12, .16, 2.22, 2.50, -.66, -.34, 'camo', .02); face(m, [(-.09, 2.215, -.63), (.13, 2.215, -.63), (.13, 2.215, -.37), (-.09, 2.215, -.37)], (0, -1, 0), [Z.uv('dark', .5, .5)] * 4)
    if not lo:
        for t in np.linspace(0, 2 * math.pi, 17)[:-1]: rivet(m, c + (.131, .315 * math.cos(t), .315 * math.sin(t)), (1, 0, 0), .016); rivet(m, c + (-.131, .315 * math.cos(t), .315 * math.sin(t)), (-1, 0, 0), .016)
    for s in (-1, 1):                                                                         # УВ-11 на кронштейнах головки
        uv11(m, s); u, t = V([s * math.cos(A11), 0, -math.sin(A11)]), V([s * math.sin(A11), 0, math.cos(A11)]); o = V([s * .46, .30, .98]) - t * .20
        for yy in (-.10, -.62): tube(m, [(s * .40, yy + .16, .56), o + u * 1.45 + y * (yy - .20)], .034, 'camo', 10); beam(m, (s * .40, yy + .10, .62), o + u * .42 + y * (yy - .20), .10, .08)
    UV12.make(m)                                                                              # УВ-12: відбивач, стояк, ґратчаста щогла з рупором
    cyl(m, (0, -.16, 1.16), (0, 0, 1), .17, .42); beam(m, (0, -.14, 1.30), UV12.P(0, -.02, .05), .20, .22); beam(m, (0, -.12, 1.25), UV12.P(0, -.45, .05), .10, .10); box(m, -.26, .26, -.34, .04, .96, 1.06, 'camo', .02)
    R = [UV12.P(*q, .0) for q in ((-.70, -.30), (-.70, .10), (-.40, -.10))]; h = UV12.w((-.16, 1.38, .02)); T = [h + d for d in ((-.07, 0, -.05), (-.07, 0, .06), (.07, 0, 0))]
    for p, q in zip(R, T): tube(m, [p, q], .020, 'camo', 8)
    k = 3 if lo else 7; W = [[p + (q - p) * i / k for p, q in zip(R, T)] for i in range(k + 1)]
    for i in range(1, k + 1):
        for j in range(3): tube(m, [W[i][j], W[i][(j + 1) % 3]], .010, 'camo', 6); tube(m, [W[i - 1][j], W[i][(j + 1) % 3]], .010, 'camo', 6)
    g = unit(UV12.o - h); a = unit(np.cross(g, (0, 0, 1))); b = np.cross(a, g); beam(m, h - g * .16, h + g * .06, .20, .15, b)
    A, B = ([h + g * d + a * x * w + b * z_ * e for x, z_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for d, w, e in ((.06, .08, .06), (.26, .19, .12)))
    for j, n_ in enumerate((-b, a, b, -a)): sheet(m, [A[j], A[(j + 1) % 4], B[(j + 1) % 4], B[j]], n_, 'camo', .012, ((0, 0), (.1, 0), (.1, 1), (0, 1)))
    Q = [p + g * .03 for p in A]; Q = Q if np.cross(Q[1] - Q[0], Q[2] - Q[0]) @ g > 0 else Q[::-1]; face(m, Q, g, [Z.uv('dark', .5, .5)] * 4)


def rail(m, pts, z0, z1=1.0, posts=None):
    """поручень уздовж ламаної: верх, середина, стояки"""
    for h in (z1, z1 * .52): tube(m, [(x, y, z0 + h) for x, y in pts], .017, 'camo', 8, .08)
    for x, y in posts or pts: tube(m, [(x, y, z0 - .03), (x, y, z0 + z1)], .015, 'camo', 8)


def holed(m, s, x, prof, holes):
    """стінка балки у площині x з круглими отворами-обичайками"""
    Q = [V([x, *p]) for p in prof]; Q = Q if np.cross(Q[1] - Q[0], Q[2] - Q[0])[0] * s > 0 else Q[::-1]; y0, y1, z0, z1 = min(p[0] for p in prof), max(p[0] for p in prof), min(p[1] for p in prof), max(p[1] for p in prof)
    face(m, Q, (s, 0, 0), [Z.uv('roof', .03 + .25 * (p[1] - y0) / (y1 - y0) * 3, .02 + .28 * (p[2] - z0) / (z1 - z0)) for p in Q])
    for y, z, r in holes:
        turn(m, [(r + .035, 0), (r + .03, .014), (r, .018), (r, .004)], 'camo', (x, y, z), (s, 0, 0), 28); q = np.linspace(0, 2 * math.pi, 9 if Z.LOW else 25)[:-1]; face(m, [(x + s * .006, y + s * math.cos(t) * r, z + math.sin(t) * r) for t in q], (s, 0, 0), [Z.uv('dark', .5, .5)] * len(q))


def slew(m):
    """поворотна балка з площадками, стояки осі кута місця"""
    lo = Z.LOW; W, Y0, Y1 = .62, -1.75, 1.22; prof = [(Y0, ZB0 + .30), (Y0 + .55, ZB0), (Y1 - .45, ZB0), (Y1, ZB0 + .22), (Y1, ZB1), (Y0, ZB1)]
    for s in (-1, 1): holed(m, s, s * W, prof, [(-1.28, 3.31, .13), (-.82, 3.27, .17), (-.28, 3.27, .17), (.28, 3.27, .17), (.80, 3.31, .13)])
    for (a, b), (c, d) in zip(prof, prof[1:] + prof[:1]): n = unit([0, d - b, a - c]); face(m, [(-W, a, b), (W, a, b), (W, c, d), (-W, c, d)] if np.cross((2 * W, 0, 0), (0, c - a, d - b)) @ n > 0 else [(W, a, b), (-W, a, b), (-W, c, d), (W, c, d)], n, [Z.uv('camo', *q) for q in ((0, 0), (.14, 0), (.14, 1), (0, 1))])
    for s in (-1, 1):
        for z in (ZB1 - .02,): box(m, *sorted((s * (W - .05), s * (W + .04))), Y0, Y1, z - .02, z + .03, 'camo', .008)
        box(m, *sorted((s * W, s * 1.12)), -1.55, 1.10, ZB1 - .02, ZB1 + .02, 'camo', .006)                       # бічний настил на трикутних кронштейнах
        for y in (-1.40, -.45, .50, 1.02): n = V([0, 1., 0]); Q = [(s * W, y, ZB0 + .26), (s * W, y, ZB1 - .02), (s * 1.10, y, ZB1 - .02)]; [face(m, [V(p) + n * k * .008 for p in (Q if s * k > 0 else Q[::-1])], n * k, [Z.uv('camo', *q) for q in (((0, 0), (0, 1), (.06, 1)) if s * k > 0 else ((.06, 1), (0, 1), (0, 0)))]) for k in (-1, 1)]; beam(m, Q[0], Q[2], .03, .03, (0, 1, 0))
        X = s * 1.10
        if s > 0: rail(m, [(s * .66, 1.08), (X, 1.08), (X, -1.53), (s * .66, -1.53)], ZB1, 1.0, [(X, y) for y in (1.08, .22, -.65, -1.53)] + [(s * .66, -1.53)])
        else: rail(m, [(s * .66, 1.08), (X, 1.08), (X, -.28)], ZB1, 1.0, [(X, 1.08), (X, .40), (X, -.28)]); rail(m, [(X, -.82), (X, -1.53), (s * .66, -1.53)], ZB1, 1.0)      # прохід з трапа
        x = s * .80; box(m, x - .11, x + .11, OY - .30, OY + .30, ZB1 - .02, OZ - .52, 'camo', .02); cyl(m, (x, OY, OZ), (1, 0, 0), .30, .24, 'camo', 32); cyl(m, (s * .95, OY, OZ), (1, 0, 0), .19, .10, 'camo', 24)           # стояки й підшипники
        face(m, [(x + s * .109, OY - .30, OZ - .53), (x + s * .109, OY + .30, OZ - .53), (x + s * .109, OY + .28, OZ), (x + s * .109, OY - .28, OZ)][::s], (s, 0, 0), [Z.uv('camo', *q) for q in ((0, 0), (.07, 0), (.07, 1), (0, 1))][::s])
        face(m, [(x - s * .109, OY - .30, OZ - .53), (x - s * .109, OY + .30, OZ - .53), (x - s * .109, OY + .28, OZ), (x - s * .109, OY - .28, OZ)][::-s], (-s, 0, 0), [Z.uv('camo', *q) for q in ((0, 0), (.07, 0), (.07, 1), (0, 1))][::-s])
        for k in (-1, 1): Q = [(x - .109, OY + k * .30, OZ - .53), (x + .109, OY + k * .30, OZ - .53), (x + .109, OY + k * .28, OZ), (x - .109, OY + k * .28, OZ)]; face(m, Q if k < 0 else Q[::-1], (0, k, 0), [Z.uv('camo', *q) for q in ((0, 0), (.03, 0), (.03, 1), (0, 1))])
        tube(m, [(x, OY - .28, ZB1 + .55), (x, OY - 1.05, ZB1)], .04, 'camo', 10)
        if not lo:
            box(m, *sorted((s * .92, s * 1.06)), -1.47, -.87, ZB1 + .10, ZB1 + .62, 'camo', .02); [box(m, s * .99 - .05, s * .99 + .05, y - .02, y + .02, ZB1, ZB1 + .12, 'camo', .006) for y in (-1.39, -.95)]
            tube(m, [(x + s * .05, OY + .31, ZB1 + .02), (x + s * .03, OY + .34, OZ - .45), (s * .62, OY + .30, OZ - .24), (s * .45, OY + .05, OZ - .30)], .022, 'black', 8, .10)
    y0, y1, w = Y1, Y1 + .78, .95                                                            # передня площадка: рама з розкосами, настил
    box(m, -w, w, y0, y1, ZB1 - .02, ZB1 + .015, 'camo', .006); box(m, -w, w, y1 - .04, y1, ZB1 - .16, ZB1, 'camo', .008)
    for s in (-1, 1): box(m, *sorted((s * w, s * (w - .04))), y0 - .12, y1, ZB1 - .16, ZB1, 'camo', .008); beam(m, (s * .55, y0, ZB0 + .34), (s * .55, y1 - .06, ZB1 - .10), .05, .07, (1, 0, 0))
    if not lo:
        for k in range(6): a, b = -w + .04 + k * (2 * w - .08) / 6, -w + .04 + (k + 1) * (2 * w - .08) / 6; beam(m, (a, y1 - .02 if k % 2 else y0 + .05, ZB1 - .07), (b, y0 + .05 if k % 2 else y1 - .02, ZB1 - .07), .04, .06)
        box(m, .10, .40, y1 - .03, y1 + .02, ZB1 + .40, ZB1 + .82, 'camo', .015)
    rail(m, [(-w + .02, y0 + .02), (-w + .02, y1 - .02), (w - .02, y1 - .02), (w - .02, y0 + .02)], ZB1, .80, [(-w + .02, y1 - .02), (0, y1 - .02), (w - .02, y1 - .02), (-w + .02, y0 + .02), (w - .02, y0 + .02)])
    box(m, -.55, .55, Y0 - .02, -1.10, ZB1, ZB1 + .62, 'camo', .03)                           # противага - шафа приводів
    if not lo:
        for x in (-.27, .27): box(m, x - .23, x + .23, Y0 - .045, Y0 - .015, ZB1 + .08, ZB1 + .54, 'camo', .012); [box(m, x - .17, x + .17, Y0 - .065, Y0 - .04, ZB1 + .18 + k * .06, ZB1 + .205 + k * .06, 'black', .004) for k in range(5)]
    turn(m, [(.48, 2.77), (.54, 2.77), (.56, 2.80), (.56, 2.93)], 'black', n=40); turn(m, [(.40, 2.50), (.40, 2.66), (.50, 2.70), (.50, 2.80)], 'camo', n=40)


def tower(m):
    """нерухома вежа: колона з кабельним джгутом, чотири пари труб, пояси, шафа, трап"""
    lo = Z.LOW; turn(m, [(.36, .93), (.36, 1.00), (.21, 1.06), (.21, 2.52)], 'black', n=28); turn(m, [(.42, 2.46), (.46, 2.49), (.46, 2.58), (.42, 2.60), (0, 2.60)], 'camo', n=32); turn(m, [(.20, 2.44), (.42, 2.47)], 'camo', n=32)
    ft = lambda sx, sy: V([sx * .74, sy * .86, .95]); tp = lambda sx, sy: V([sx * .27, sy * .27, 2.50]); at = lambda sx, sy, z: ft(sx, sy) + (tp(sx, sy) - ft(sx, sy)) * (z - .95) / 1.55
    for sx in (-1, 1):
        box(m, *sorted((sx * .42, sx * .84)), -.96, .96, .86, .96, 'camo', .012)
        for sy in (-1, 1): tube(m, [ft(sx, sy), tp(sx, sy)], .050, 'camo', 14); cyl(m, ft(sx, sy) + (0, 0, .02), (0, 0, 1), .10, .05, 'camo', 16)
    for z in (1.42, 2.00):
        q = [at(*c, z) for c in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for i in range(4): tube(m, [q[i], q[(i + 1) % 4]], .034, 'camo', 12)
    if not lo:
        C = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        for i in range(4): a, b = C[i], C[(i + 1) % 4]; tube(m, [ft(*a), (at(*a, 1.42) + at(*b, 1.42)) / 2], .026, 'camo', 10); tube(m, [ft(*b), (at(*a, 1.42) + at(*b, 1.42)) / 2], .026, 'camo', 10); tube(m, [at(*a, 1.42), at(*b, 2.00)], .024, 'camo', 10)
        for k in range(7): t = k * .9; tube(m, [(.24 * math.cos(t), .24 * math.sin(t), 1.02), (.235 * math.cos(t + .12), .235 * math.sin(t + .12), 1.7), (.24 * math.cos(t), .24 * math.sin(t), 2.48)], .018, 'black', 6, .2)
    y = 1.36; [box(m, -.50, .50, q - .04, q + .04, .88, .955, 'camo', .008) for q in (y + .08, y + .42)]; box(m, -.46, .30, y, y + .50, .94, 2.06, 'camo', .025)                          # шафа живлення
    if not lo:
        box(m, -.40, .24, y + .49, y + .525, 1.00, 2.00, 'camo', .012); box(m, .14, .18, y + .52, y + .545, 1.42, 1.56, 'steel', .006); [box(m, -.36, -.02, y + .52, y + .54, 1.10 + k * .06, 1.125 + k * .06, 'black', .004) for k in range(5)]
        for z in (1.15, 1.80): box(m, -.425, -.395, y + .50, y + .54, z - .05, z + .05, 'camo', .006)
    P0, P1 = V([-1.98, -.55, .03]), V([-1.10, -.55, 3.60])                                    # трап до бічної площадки
    for q in (-.24, .24): beam(m, P0 + (0, q, 0), P1 + (0, q, 0), .035, .10, (0, 1, 0)); tube(m, [P0 + (P1 - P0) * .16 + (0, q, 0), P0 + (P1 - P0) * .20 + (-.22, q, .10), P1 + (-.16, q, .62), P1 + (0, q * 1.125, .98)], .015, 'camo', 8, .08)
    for q in (-.24, .24):
        for j in (.35, .62, .88): p = P0 + (P1 - P0) * j + (0, q, 0); tube(m, [p, p + V([-.22, 0, .10]) * (1 - (j - .2) / .8) + V([-.16, 0, .62]) * (j - .2) / .8], .012, 'camo', 6)          # кронштейни поручнів
    k = 6 if lo else 13
    for i in range(1, k + 1): c = P0 + (P1 - P0) * i / (k + 1); box(m, c[0] - .09, c[0] + .09, c[1] - .24, c[1] + .24, c[2] - .012, c[2] + .012, 'camo', .004)


def build():
    m = Mesh(); b = Mesh(); P.chassis(b, 1.75, 2.35, 1.75); box(b, -1.02, 1.02, 2.26, 2.345, .79, .85, 'camo', .008); box(b, -.34, .34, -2.69, -2.61, .50, .58, 'camo', .008); m.tris += moved(b, yaw=math.pi).tris; tower(m); slew(m); h = Mesh(); head(h); m.tris += moved(h, y=OY, z=OZ, pitch=EL).tris; return m


def main():
    P.K.bind(); lods = []
    for low, a, e in ((False, 0, 300), (True, 300, 4000)): Z.LOW = low; P.K.bind(); lods.append((a, e, [(build(), ['ATTR_no_blend\t0.5'])]))
    Z.LOW = False; Q = V([p[0] for t in lods[0][2][0][0].tris for p in t]); print([len(l[2][0][0].tris) for l in lods], Q.min(0).round(2), Q.max(0).round(2))
    for v in P.PAL: write_obj8(object_path('vehicles/snr125_%s.obj' % v), lods, '../../textures/radar_%s.png' % v, '../../textures/radar_NML.png')


if __name__ == '__main__': main()
