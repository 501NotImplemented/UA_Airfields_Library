"""Радіовисотомір ПРВ-13 (vehicles/prv13_*, prv13_nod_* - антена хитається за кутом місця).

Вигляд і пропорції - за фото робочого й складеного стану (лише перегляд); масштаб знято за колесом 1,05-1,2 м.
Припущення: креслень немає, дзеркало 9,4 x 3,1 м і фокус 3,2 м виведено з фото (похибка до 10 %), бічна антена - праворуч. Причіп і текстури - спільні з П-37 (make_p37). Написів і номерів немає.
Осі: x праворуч, y вперед (куди дивиться антена), z вгору. Запуск: python make_prv13.py [тека виводу]; спершу має відпрацювати make_p37.py (текстури radar_*)"""
import math

import numpy as np

import make_p37 as P
import make_skp11 as Z
from asset_kit import Mesh, face, moved, sheet, turn, wall
from library_paths import object_path
from make_stand_equipment import box, pipe
from xpobj import write_obj8

V = np.array
L, W, H, CZ = 2.73, 2.3, 1.95, 1.10                                                          # кабіна: довжина, ширина, висота, низ
YP, ZP, XL = 1.78, 6.30, 1.22                                                                # вісь хитання і площина стояків
F, RX, RZ, YV = 3.2, 1.55, 4.70, .62                                                         # дзеркало: фокус, півосі, винос вершини від осі
NOD = ['ANIM_begin', 'ANIM_trans\t0\t%.3f\t%.3f\t0\t%.3f\t%.3f\t0\t0\tnone' % (ZP, -YP, ZP, -YP), 'ANIM_rotate_begin\t1\t0\t0\tsim/time/total_running_time_sec', 'ANIM_rotate_key\t0\t0'] + \
      ['ANIM_rotate_key\t%.2f\t%.2f' % (t / 4, 10.5 * (1 - math.cos(t / 12 * 2 * math.pi))) for t in range(1, 13)] + ['ANIM_keyframe_loop\t3', 'ANIM_rotate_end']


def beam(m, p, q, w, h, up=(0, 0, 1), reg='camo'):
    """брус прямокутного перерізу w x h від p до q"""
    p, q = V(p, float), V(q, float); d = q - p; d /= np.linalg.norm(d); a = np.cross(d, V(up, float)); a /= np.linalg.norm(a); b = np.cross(a, d); ln = np.linalg.norm(q - p) / 3
    for n, t, u, v in ((a, b, w, h), (-a, b, w, h), (b, a, h, w), (-b, a, h, w)):
        c = n * u / 2; e = t * v / 2; Q = [p + c - e, q + c - e, q + c + e, p + c + e]; Q = Q if np.cross(Q[1] - Q[0], Q[2] - Q[0]) @ n > 0 else Q[::-1]
        face(m, Q, n, [Z.uv(reg, *k) for k in ((0, 0), (ln, 0), (ln, .5), (0, .5))])
    for o, n in ((p, -d), (q, d)):
        Q = [o + a * x * w / 2 + b * y * h / 2 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; Q = Q if np.cross(Q[1] - Q[0], Q[2] - Q[0]) @ n > 0 else Q[::-1]; face(m, Q, n, [Z.uv(reg, *k) for k in ((0, 0), (.05, 0), (.05, .5), (0, .5))])


def lattice(m, A, B, r, n, cross=False):
    """решітка між двома ламаними-поясами (функції параметра 0..1)"""
    if Z.LOW: n = max(2, n // 2); cross = False
    T = np.linspace(0, 1, n + 1)
    for i, (a, b) in enumerate(zip(T, T[1:])):
        pipe(m, [tuple(A(a)), tuple(B(b))] if i % 2 else [tuple(B(a)), tuple(A(b))], r, 'camo', 6, caps=False)
        if cross: pipe(m, [tuple(B(a)), tuple(A(b))] if i % 2 else [tuple(A(a)), tuple(B(b))], r, 'camo', 6, caps=False)
        if 0 < i: pipe(m, [tuple(A(a)), tuple(B(a))], r, 'camo', 6, caps=False)


class Dish:
    def __init__(self, o, f, a, b): self.o, self.f, self.a, self.b = V(o, float), f, a, b

    def P(self, x, z, back=0.): n = self.N(x, z); return self.o + (x, (x * x + z * z) / (4 * self.f), z) - n * back

    def N(self, x, z): n = V([-x / (2 * self.f), 1, -z / (2 * self.f)]); return n / np.linalg.norm(n)

    def xm(self, z): return self.a * math.sqrt(max(0, 1 - (z / self.b) ** 2))

    def frame(self, m, ribs, rods, d, r):
        lo = Z.LOW; n = 16 if lo else 56; q = [(self.a * math.cos(t), self.b * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n + 1)]; pipe(m, [tuple(self.P(*e)) for e in q], r * 1.6, 'camo', 5 if lo else 8, bend=0)
        for z in ribs:                                                                        # поперечні таврові ребра
            x = self.xm(z); X = np.linspace(-x, x, 5 if lo else 11)
            for a, b in zip(X, X[1:]):
                U = ((0, 0), (.1, 0), (.1, 1), (0, 1)); sheet(m, [self.P(a, z, d), self.P(b, z, d), self.P(b, z, .004), self.P(a, z, .004)], (0, 0, 1), 'camo', .010, U)
                if not lo: e = V([0, 0, d * .28]); sheet(m, [self.P(a, z, d) - e, self.P(a, z, d) + e, self.P(b, z, d) + e, self.P(b, z, d) - e], -self.N((a + b) / 2, z), 'camo', .008, U)
        for x in (() if lo else rods):                                                        # поздовжні прутки
            z = self.b * math.sqrt(1 - (x / self.a) ** 2); pipe(m, [tuple(self.P(x, e, .010)) for e in np.linspace(-z, z, 25)], r * .6, 'camo', 5, bend=0, caps=False)

    def net(self, g, nx, nz, s=1.):
        A, T = np.linspace(-1, 1, (5 if Z.LOW else nx) + 1), np.linspace(-math.pi / 2, math.pi / 2, (8 if Z.LOW else nz) + 1)
        for c, d in zip(T, T[1:]):
            for a, b in zip(A, A[1:]):
                q = [(a * self.a * math.cos(c), self.b * math.sin(c)), (b * self.a * math.cos(c), self.b * math.sin(c)), (b * self.a * math.cos(d), self.b * math.sin(d)), (a * self.a * math.cos(d), self.b * math.sin(d))]; R = [self.P(*e) for e in q]; n = [self.N(*e) for e in q]; U = [Z.uv('net', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]
                for i in ((0, 1, 2), (0, 2, 3)):
                    if np.linalg.norm(np.cross(R[i[1]] - R[i[0]], R[i[2]] - R[i[0]])) < 1e-6: continue
                    Z.add_tri(g, [R[j] for j in i], [n[j] for j in i], [U[j] for j in i]); Z.add_tri(g, [R[j] for j in i[::-1]], [-n[j] for j in i[::-1]], [U[j] for j in i[::-1]])


MAIN, AUX = Dish((0, YV, 0), F, RX, RZ), Dish((2.25, .50, -1.75), .95, .58, 1.12)


def head(m):
    """хитна частина, початок координат на осі хитання"""
    lo = Z.LOW; n = 10 if lo else 24; MAIN.frame(m, np.linspace(-3.95, 3.95, 5 if lo else 9), np.linspace(-1.2, 1.2, 7), .12, .014); AUX.frame(m, np.linspace(-.8, .8, 3 if lo else 5), np.linspace(-.4, .4, 5), .05, .009)
    pipe(m, [(-XL - .10, 0, 0), (XL + .10, 0, 0)], .085, 'camo', n)
    back = lambda z: V([0, -.02 + .50 * (abs(z) / 4.1) ** 1.6 + z * z / (4 * F) * .55, z])
    for s in (-1, 1):                                                                         # дві вертикальні ферми за дзеркалом
        x = s * .58; fr = lambda t, x=x: MAIN.P(x, -4.1 + 8.2 * t, .13); bk = lambda t, x=x: back(-4.1 + 8.2 * t) + (x, 0, 0); T = np.linspace(0, 1, 5 if lo else 13)
        pipe(m, [tuple(fr(t)) for t in T], .030, 'camo', 5 if lo else 8, bend=0); pipe(m, [tuple(bk(t)) for t in T], .036, 'camo', 5 if lo else 8, bend=0); lattice(m, fr, bk, .016, 12)
        turn(m, [(0, -.07), (.24, -.07), (.26, -.05), (.26, .05), (.24, .07), (0, .07)], 'camo', (s * .58, 0, 0), (1, 0, 0), n, 50)
        # консоль опромінювача
        a0, a1, b = V([s * 1.02, YV + .12, .72]), V([s * 1.02, YV + .12, -.72]), V([s * .12, YV + F + .02, 0]); up, dn = (lambda t, a0=a0, b=b: a0 + (b + (0, 0, .10) - a0) * t), (lambda t, a1=a1, b=b: a1 + (b - (0, 0, .10) - a1) * t)
        pipe(m, [tuple(up(0)), tuple(up(1))], .032, 'camo', 10); pipe(m, [tuple(dn(0)), tuple(dn(1))], .032, 'camo', 10); lattice(m, up, dn, .014, 8)
        for z, q in ((.72, a0), (-.72, a1)): pipe(m, [tuple(q), (s * .58, float(back(z)[1]), z)], .030, 'camo', 8); pipe(m, [tuple(q), (s * .58, .05, z * 2.2)], .020, 'camo', 8)
    for z in (-3.6, -2.2, -1.0, 1.0, 2.2, 3.6): pipe(m, [(-.58, float(back(z)[1]), z), (.58, float(back(z)[1]), z)], .020, 'camo', 8)
    if not lo:
        for a, b in ((-3.6, -2.2), (-2.2, -1.0), (1.0, 2.2), (2.2, 3.6)): [pipe(m, [(-s * .58, float(back(a)[1]), a), (s * .58, float(back(b)[1]), b)], .012, 'camo', 6, caps=False) for s in (-1, 1)]
        for t in np.linspace(.2, .8, 4): q = V([1.02 - .90 * t, YV + .12 + (F - .1) * t, 0]); z = .72 - .62 * t; [pipe(m, [(-q[0], q[1], k * z), (q[0], q[1], k * z)], .014, 'camo', 6, caps=False) for k in (-1, 1)]
    y = YV + F; box(m, -.17, .17, y - .10, y + .16, -.17, .17, 'camo', .02)                   # рупор у фокусі, розкривом до дзеркала
    A, B = [(-.12, y - .10, -.12), (.12, y - .10, -.12), (.12, y - .10, .12), (-.12, y - .10, .12)], [(-.20, y - .36, -.13), (.20, y - .36, -.13), (.20, y - .36, .13), (-.20, y - .36, .13)]
    for j in range(4):
        e = (j + 1) % 4; Q = [V(A[j]), V(A[e]), V(B[e]), V(B[j])]; o = V(((0, 0, -1), (1, 0, 0), (0, 0, 1), (-1, 0, 0))[j], float); sheet(m, Q, o, 'camo', .01, ((0, 0), (.1, 0), (.1, 1), (0, 1)))
    face(m, [(p[0] * .98, y - .13, p[2] * .98) for p in A][::-1], (0, -1, 0), [Z.uv('dark', .5, .5)] * 4)
    if not lo: pipe(m, [(.10, y + .05, -.16), (.34, YV + F * .7, -.34), (.92, YV + .3, -.60), (.50, .02, -.30), (.30, 0, -.07)], .026, 'steel', 8, bend=.2)             # хвилевід уздовж консолі
    for z in (-1.15, -2.35): pipe(m, [(.58, float(back(z)[1]), z), (2.25, .30, z)], .034, 'camo', 10); pipe(m, [tuple(AUX.P(0, z + 1.75, .05)), (2.25, .30, z)], .026, 'camo', 8)           # бічна антена
    pipe(m, [(2.25, .30, -1.15), (2.25, .30, -2.35)], .030, 'camo', 10); pipe(m, [(.58, float(back(-1.15)[1]), -1.15), (2.25, .30, -2.35)], .018, 'camo', 8)
    f = AUX.P(0, 0) + (0, .95, 0); box(m, f[0] - .13, f[0] + .13, f[1] - .02, f[1] + .10, f[2] - .24, f[2] + .24, 'camo', .015); box(m, f[0] - .07, f[0] + .07, f[1] - .10, f[1] - .015, f[2] - .16, f[2] + .16, 'black', .01)
    for x, z in ((-.40, .55), (.40, .55), (-.40, -.55), (.40, -.55)): pipe(m, [tuple(AUX.P(x, z, .01)), (f[0] + x * .28, f[1] + .04, f[2] + z * .40)], .012, 'camo', 8)
    beam(m, (-.58, -.02, .62), (-.58, -.40, .10), .07, .05); turn(m, [(.05, -.05), (.05, .05)], 'steel', (-.58, -.40, .10), (1, 0, 0), 12)                                 # кривошип приводу


def cabin(m):
    lo = Z.LOW; x, y, t = W / 2, L / 2, CZ + H; T = (P.CL, P.CH)
    wall(m, (-x, y, CZ), (0, -1, 0), L, H, 'cabL', T); wall(m, (x, -y, CZ), (0, 1, 0), L, H, 'cabR', T); wall(m, (-x, -y, CZ), (1, 0, 0), W, H, 'cabE', (W, H)); wall(m, (x, y, CZ), (-1, 0, 0), W, H, 'cabF', (W, H))
    wall(m, (x + .03, -y - .03, t + .05), (0, 1, 0), L + .06, W + .06, 'roof', (P.CL, W + .06), dv=(-1, 0, 0), n=(0, 0, 1)); wall(m, (-x, -y, CZ - .04), (0, 1, 0), L, W, 'camo', (4, .6), dv=(1, 0, 0), n=(0, 0, -1))
    for s in (-1, 1):
        box(m, s * x - .03, s * x + .03, -y - .03, y + .03, t - .05, t + .05, 'camo', .012); box(m, s * x - .025, s * x + .025, -y - .025, y + .025, CZ - .05, CZ + .03, 'camo', .01); [box(m, s * x - .028, s * x + .028, q - .028, q + .028, CZ, t - .04, 'camo', .012) for q in (-y, y)]
    for q in (-y, y): box(m, -x, x, q - .03, q + .03, t - .05, t + .05, 'camo', .012); box(m, -x, x, q - .025, q + .025, CZ - .05, CZ + .03, 'camo', .01)
    turn(m, [(.62, .955), (.70, .98), (.70, 1.05), (.62, 1.07)], 'black', n=14 if lo else 40)
    box(m, -.95, .95, -y - .44, -y, 1.98, 2.78, 'camo', .02); box(m, -.80, .80, -y - .56, -y, 1.32, 1.92, 'camo', .02); box(m, -.85, .85, y, y + .34, 1.20, 1.92, 'camo', .02)                   # шафи на торцях
    if not lo:
        for a, b in ((-.90, -.03), (.03, .90)): box(m, a, b, -y - .452, -y - .435, 2.03, 2.73, 'camo', .006); box(m, (a + b) / 2 - .04, (a + b) / 2 + .04, -y - .475, -y - .45, 2.08, 2.12, 'steel', .005)
        for k in range(8): box(m, -.66, .66, -y - .585, -y - .555, 1.40 + k * .055, 1.425 + k * .055, 'black', .004)
        for s in (-1, 1): pipe(m, [(s * .6, -y + .4, t + .05), (s * .6, -y + .4, t + .17), (s * .6, -y + 1.0, t + .17), (s * .6, -y + 1.0, t + .05)], .012, 'steel', 8, bend=.04)
        turn(m, [(.16, 0), (.16, .07), (.24, .10), (.24, .16), (0, .20)], 'camo', (0, -.72, t + .05), n=22); turn(m, [(.07, 0), (.07, .05), (.05, .07), (.05, .30), (0, .31)], 'camo', (.2, -y + .25, t + .05), n=14)
        pipe(m, [(-x - .01, y - 1.18, CZ + .85), (-x - .07, y - 1.18, CZ + .85), (-x - .07, y - 1.18, CZ + 1.15), (-x - .01, y - 1.18, CZ + 1.15)], .009, 'steel', 8, bend=.02)
    P.steps(m, -x, -y + .28, CZ + .10, t + .02, half=.17, n=(-1, 0))
    for s in (-1, 1):                                                                         # трикутні стояки з розкосами
        X = s * XL; a, b, c = V([X, -.45, t - .35]), V([X, y - .02, CZ + .95]), V([X, YP, ZP]); ra, fb = (lambda q, a=a, c=c: a + (c + (0, -.10, -.06) - a) * q), (lambda q, b=b, c=c: b + (c + (0, .02, -.10) - b) * q)
        beam(m, a, ra(1), .09, .13, (1, 0, 0)); beam(m, b, fb(1), .09, .13, (1, 0, 0)); lattice(m, lambda q: ra(q * .92), lambda q: fb(.22 + q * .70), .024, 7)
        turn(m, [(0, -.06), (.26, -.06), (.28, -.04), (.28, .04), (.26, .06), (0, .06)], 'camo', (X, YP, ZP), (1, 0, 0), 12 if lo else 28, 50)                                             # підшипник
        box(m, min(s * x, X + s * .045), max(s * x, X + s * .045), -.62, -.28, t - .62, t - .22, 'camo', .012); box(m, min(s * x, X + s * .045), max(s * x, X + s * .045), y - .24, y + .10, CZ + .70, CZ + 1.12, 'camo', .012); beam(m, (X, y - .10, CZ + .75), (X, .95, CZ + .06), .06, .09, (1, 0, 0)); box(m, min(s * x, X + s * .03), max(s * x, X + s * .03), .84, 1.06, CZ - .02, CZ + .16, 'camo', .01)
    for z, k in ((3.95, .055), (5.35, .045)): f = (z - (CZ + .95)) / (ZP - CZ - .95); yy = y - .02 + (YP - y + .02) * f; pipe(m, [(-XL, yy, z), (XL, yy, z)], k, 'camo', 12)
    if not lo: [pipe(m, [(-s * XL, y - .02 + (YP - y + .02) * .452, 3.95 + .02), (s * XL, y - .02 + (YP - y + .02) * .78, 5.33)], .018, 'camo', 8) for s in (-1, 1)]
    box(m, -.80, -.36, -.05, .55, t + .05, t + .42, 'camo', .02); turn(m, [(0, -.06), (.20, -.06), (.20, .06), (0, .06)], 'black', (-.58, .25, t + .46), (1, 0, 0), 20, 50)              # привід хитання


def base(m):
    b = Mesh(); P.chassis(b, 2.3, 3.05); turn(b, [(.60, .80), (.60, .965)], 'camo', n=32); m.tris += moved(b, yaw=math.pi).tris


RB = V([-.58, .38, CZ + H + .46])                                                            # низ шатуна


def crank(el): c, s = math.cos(el), math.sin(el); return V([-.58, YP - .40 * c - .10 * s, ZP - .40 * s + .10 * c])


def rod(m):
    """шатун від приводу до кривошипа, початок координат унизу, кут місця 9°"""
    pipe(m, [(0, 0, 0), tuple(crank(math.radians(9)) - RB)], .034, 'steel', 12); turn(m, [(0, -.06), (.07, -.06), (.07, .06), (0, .06)], 'steel', tuple(crank(math.radians(9)) - RB), (1, 0, 0), 16, 50)


def shift(el): q = RB + crank(math.radians(el)) - crank(math.radians(9)); return q[0], q[2], -q[1]


# шатун іде за кривошипом, його низ ходить у межах диска приводу
ROD = ['ANIM_begin', 'ANIM_trans_begin\tsim/time/total_running_time_sec'] + ['ANIM_trans_key\t%.2f\t%.4f\t%.4f\t%.4f' % (t / 4, *shift(10.5 * (1 - math.cos(t / 12 * 2 * math.pi)))) for t in range(13)] + ['ANIM_keyframe_loop\t3', 'ANIM_trans_end']


def main():
    P.K.bind(); R = {}
    for low in (False, True):
        Z.LOW = low; P.K.bind(); b, c, h, g, r = Mesh(), Mesh(), Mesh(), Mesh(), Mesh(); base(b); cabin(c); head(h); MAIN.net(g, 10, 26); AUX.net(g, 4, 8); rod(r); R[low] = b, c, h, g, r
    Z.LOW = False; pin = Mesh(); face(pin, [(-.02, 0, .9), (.02, 0, .9), (0, .02, .9)], (0, 0, -1), [Z.uv('dark', .5, .5)] * 3)
    for v in P.PAL:
        tex = ['../../textures/radar_%s.png' % v, '../../textures/radar_NML.png']
        for name, nod in (('prv13', False), ('prv13_nod', True)):
            lods = []
            for low, a, e in ((False, 0, 250), (True, 250, 4000)):
                b, c, h, g, r = R[low]; s = Mesh(); s.tris = b.tris + c.tris + ([] if nod else moved(r, *RB).tris)
                if not nod: h, g = (moved(q, y=YP, z=ZP, pitch=math.radians(9)) for q in (h, g))
                lods.append((a, e, [(s, ['ATTR_no_blend\t0.5'])] + ([(r, ROD)] if nod else []) + [(h, ['ANIM_end'] + NOD if nod else []), (g, ['ATTR_blend'])] + ([(pin, ['ANIM_end', 'ATTR_no_blend\t0.5'])] if nod else [])))
            write_obj8(object_path('vehicles/%s_%s.obj' % (name, v)), lods, *tex); print(name, v, [sum(len(q[0].tris) for q in l[2]) for l in lods])


if __name__ == '__main__': main()
