"""Посадковий радіолокатор РСП-10 (РСП-7Т) на ЗІЛ-131: vehicles/rsp10_{khaki,green}.

Вигляд - за фото музейних машин (megavtogal.com, museum.radioscanner.ru; лише перегляд). Кузов і шасі - make_r140.kung, текстури ті самі (zil131_kung_*).
Припущення: креслень немає, антени 2,5 x 0,95 м і 2,6 x 0,58 м виведено з фото за шириною кабіни (похибка до 10 %); дах справжнього кузова округліший; курсова антена ліворуч згори, глісадна праворуч.
Осі: x праворуч, y вперед, z вгору. Запуск: python make_rsp10.py [тека виводу]"""
import math

import numpy as np

import make_r140 as R
from asset_kit import face, turn
from library_paths import object_path
from xpobj import write_obj8

A, Z, U, E, P, V = R.A, R.Z, R.U, R.E, R.P, np.array
pipe, boxr, flat = E.pipe, Z.boxr, Z.flat; Y0, Y1, W, ZS, ZT = R.Y0, R.Y1, R.W, R.ZS, R.ZT
YC, ZA = 3.42, 3.98                                                                          # вісь повороту антен, висота поперечної балки
unit = lambda v: V(v, float) / np.linalg.norm(v)


class Dish:
    """відбивач зі скошеними кінцями: a - півдовжина, b - піввисота, e - піввисота кінця, k - де починається скіс; vert - довгою віссю вгору"""
    def __init__(self, o, f, a, b, e, k, vert=False, tilt=0., yaw=0.): self.o, self.f, self.a, self.b, self.e, self.k, self.vert, self.tilt, self.yaw = V(o, float), f, a, b, e, k, vert, tilt, yaw

    def hb(self, u): q = max(0, (abs(u) / self.a - self.k) / (1 - self.k)); return self.b + (self.e - self.b) * q

    def D(self, v):
        x, y, z = v; c, s = math.cos(self.tilt), math.sin(self.tilt); y, z = y * c - z * s, y * s + z * c; c, s = math.cos(self.yaw), math.sin(self.yaw); return V([x * c - y * s, x * s + y * c, z])

    def P(self, u, t, d=0.):
        """u - уздовж, t від -1 до 1 упоперек, d - назад по нормалі"""
        v = t * self.hb(u); x, z = (v, u) if self.vert else (u, v); n = unit([-x / (2 * self.f), 1, -z / (2 * self.f)]); return self.o + self.D(V([x, (x * x + z * z) / (4 * self.f), z]) - n * d)

    def surf(self, m, G, side):
        G = np.asarray(G, float); I, J = G.shape[:2]; N = np.zeros_like(G)
        for i in range(I):
            for j in range(J): n = np.cross(G[min(i + 1, I - 1), j] - G[max(i - 1, 0), j], G[i, min(j + 1, J - 1)] - G[i, max(j - 1, 0)]); n = n / (np.linalg.norm(n) + 1e-12); N[i, j] = n if n @ side >= 0 else -n
        uv = lambda p: Z.uv(P, .1 + .8 * ((p[0] * .31 + p[2] * .17) % 1), .1 + .8 * ((p[2] * .23 + p[1] * .11) % 1))
        for i in range(I - 1):
            for j in range(J - 1):
                q = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]; c0 = uv(G[q[0]])
                for t in ((0, 1, 2), (0, 2, 3)):
                    X = [G[q[k]] for k in t]; c = np.cross(X[1] - X[0], X[2] - X[0])
                    if np.linalg.norm(c) < 1e-9: continue
                    t = t if c @ N[q[t[0]]] > 0 else t[::-1]; Z.add_tri(m, [G[q[k]] for k in t], [N[q[k]] for k in t], [c0] * 3)

    def make(self, m):
        lo = Z.LOW; S = sorted({*np.linspace(-self.a, self.a, 7 if lo else 21), -self.k * self.a, self.k * self.a}); T = np.linspace(-1, 1, 3 if lo else 7); f = self.D((0, 1, 0)); t, rim = .012, .055
        self.surf(m, [[self.P(u, q) for u in S] for q in T], f); self.surf(m, [[self.P(u, q, t) for u in S] for q in T], -f)
        for q in (-1, 1): g = self.P(0, q) - self.o; self.surf(m, [[self.P(u, q) for u in S], [self.P(u, q, rim) for u in S]], g); self.surf(m, [[self.P(u, q * .965, rim) for u in S], [self.P(u, q * .965, t) for u in S]], -g); self.surf(m, [[self.P(u, q, rim) for u in S], [self.P(u, q * .965, rim) for u in S]], -f)
        for u in (-self.a, self.a): g = self.P(u, 0) - self.o; self.surf(m, [[self.P(u, q) for q in T], [self.P(u, q, rim) for q in T]], g); self.surf(m, [[self.P(u * .99, q, rim) for q in T], [self.P(u * .99, q, t) for q in T]], -g); self.surf(m, [[self.P(u, q, rim) for q in T], [self.P(u * .99, q, rim) for q in T]], -f)
        pipe(m, [tuple(self.P(u, 0, .027)) for u in S], .018, P, 4 if lo else 8, bend=0)         # хребтина і поперечні ребра зі звороту
        for u in (-self.k * self.a, self.k * self.a) if lo else (*(np.linspace(-1, 1, 5) * self.k * self.a), -.86 * self.a, .86 * self.a): pipe(m, [tuple(self.P(u, q, .026)) for q in np.linspace(-.98, .98, 5)], .016, P, 4 if lo else 8, bend=0)
        F = self.o + self.D((0, self.f, 0)); w = self.k * self.a                               # опромінювач на чотирьох тягах
        for u in (-w, w):
            for q in (-.97, .97): pipe(m, [tuple(self.P(u, q, .02)), tuple(F - f * .03 + (self.P(u, q) - self.o) * .03)], .010, P, 4 if lo else 6)
        if not lo:
            for q in (-1, 1): pipe(m, [tuple(self.P(-w, q * .97, .02)), tuple(self.P(w, q * .97, .02))], .007, P, 6)
        turn(m, [(0, -.07), (.045, -.07), (.045, .02), (.03, .04), (.03, .09), (0, .09)], 'chassis', tuple(F), tuple(f), n=6 if lo else 16); turn(m, [(.075, -.075), (.085, -.05), (.05, -.03)], P, tuple(F), tuple(f), n=6 if lo else 20, hard=60)
        pipe(m, [tuple(self.o - f * .02), tuple(F - f * .06)], .016, 'chassis', 4 if lo else 10)
        return F


def radar(m, seg, f):
    R.kung(m, seg, f, (0, .55)); hi = seg > 12; n = 32 if hi else 8; T = lambda Q, r, k=10, reg=P, **q: pipe(m, [tuple(map(float, p)) for p in Q], r, reg, k if hi else 4, **q)
    boxr(m, -.74, .74, YC - .62, YC + .62, ZT - .02, ZT + .09, P, .02); turn(m, [(.58, ZT + .08), (.60, ZT + .10), (.48, ZT + .26), (.48, ZT + .30), (0, ZT + .30)], P, (0, YC, 0), n=n)      # основа на даху
    turn(m, [(.40, ZT + .29), (.40, ZT + .36), (.30, ZT + .38), (.30, ZA - .18), (.22, ZA - .14), (.22, ZA + .16), (0, ZA + .18)], 'chassis', (0, YC, 0), n=n)
    if hi:
        for k in range(16): a = k * math.pi / 8; turn(m, [(.016, 0), (.016, .014), (0, .016)], 'steel', (.535 * math.cos(a), YC + .535 * math.sin(a), ZT + .178), tuple(unit([math.cos(a), math.sin(a), .75])), n=6)
        for x in (-.66, .66): [turn(m, [(.02, 0), (.02, .018), (0, .02)], 'steel', (x, YC + y, ZT + .09), n=6) for y in (-.5, 0, .5)]
        for s in (-1, 1): boxr(m, s * .40 - .10, s * .40 + .10, YC - .16, YC + .16, ZT + .30, ZT + .52, P, .02)
    # поперечна балка з приводами на кінцях
    turn(m, [(0, -.50), (.15, -.50), (.15, -.30), (.12, -.28), (.12, .92), (.16, .94), (.16, 1.12), (0, 1.12)], P, (0, YC, ZA), (1, 0, 0), n=n)
    if hi:
        for x in (-.30, .32, .60, .93): turn(m, [(.165, -.02), (.165, .02)], 'chassis', (x, YC, ZA), (1, 0, 0), n=n); [turn(m, [(.165, s * .02), (.10, s * .02)][::s], 'chassis', (x, YC, ZA), (1, 0, 0), n=n) for s in (-1, 1)]
        boxr(m, .36, .66, YC - .10, YC + .10, ZA - .26, ZA - .09, 'chassis', .02); T([(.30, YC - .15, ZT + .36), (.42, YC - .24, ZA - .22), (.70, YC - .18, ZA - .10), (1.02, YC - .16, ZA)], .022, 8, 'black', bend=.10)
    # курсова антена: вертикальний привід ліворуч, відбивач над ним
    xc = -.50; turn(m, [(0, ZA - .34), (.13, ZA - .34), (.15, ZA - .30), (.15, ZA + .22), (.20, ZA + .25), (.20, ZA + .33), (.11, ZA + .35), (.11, ZA + .44), (0, ZA + .44)], P, (xc, YC, 0), n=n)
    d = Dish((xc, YC - .02, ZA + .95), 1.05, 1.25, .475, .26, .60, False, math.radians(4)); d.make(m); q = d.P(0, -.55, .04)
    for s in (-1, 1): T([(xc + s * .12, YC, ZA + .38), d.P(s * .32, -.96, .03)], .026); T([(xc + s * .12, YC - .04, ZA + .38), d.P(s * .30, 0, .035)], .020)
    boxr(m, xc - .16, xc + .16, YC - .07, YC + .07, ZA + .32, ZA + .40, 'chassis', .012); T([(xc + .115, YC - .08, ZA - .20), (xc + .25, YC - .16, ZA + .10), (xc + .20, YC - .12, ZA + .50), d.P(0, -.2, .05)], .015, 8, 'black', bend=.08)
    # глісадна антена: фланець праворуч, відбивач довгою віссю вгору
    g = Dish((1.48, YC + .22, ZA + .28), 1.05, 1.30, .29, .17, .56, True, 0.); g.make(m)
    turn(m, [(.17, 1.10), (.24, 1.12), (.24, 1.16), (.10, 1.18), (.10, 1.60), (0, 1.60)], 'chassis', (0, YC, ZA), (1, 0, 0), n=n)
    boxr(m, 1.37, 1.59, YC + .06, YC + .17, ZA - .20, ZA + .62, P, .02)
    for z in (-.14, .56):
        for s in (-1, 1): T([(1.48 + s * .07, YC + .12, ZA + z), g.P(z - .28, s * .55, .026)], .024); T([(1.48 + s * .07, YC + .08, ZA + z), g.P(z - .28 + (.50 if z > 0 else -.50), s * .40, .026)], .016)
    if hi: T([(1.10, YC - .14, ZA - .05), (1.26, YC - .18, ZA - .02), (1.44, YC - .10, ZA + .20), g.P(0, -.1, .05)], .015, 8, 'black', bend=.08)
    # чотири домкрати на кутах кузова, труба з антеною зв'язку, драбина на борті
    for s in (-1, 1):
        for y in (Y0 + .055, Y1 - .12):
            x = s * (W + .15); boxr(m, *sorted((s * (W - .02), s * (W + .13))), y - .05, y + .05, 1.22, 1.32, P, .008); boxr(m, *sorted((s * (W - .02), s * (W + .13))), y - .05, y + .05, 1.62, 1.70, P, .008)
            turn(m, [(.034, .03), (.034, .62)], 'steel', (x, y, 0), n=14 if hi else 6); turn(m, [(.052, .56), (.055, .58), (.055, 1.78), (.03, 1.80), (0, 1.80)], P, (x, y, 0), n=18 if hi else 6); turn(m, [(0, 0), (.15, 0), (.15, .022), (.05, .05), (.04, .08), (0, .08)], 'chassis', (x, y, 0), n=20 if hi else 8)
            if hi: boxr(m, x - .07, x + .07, y - .07, y + .07, 1.24, 1.36, 'chassis', .012); T([(x + s * .06, y, 1.30), (x + s * .14, y, 1.30), (x + s * .14, y, 1.16), (x + s * .20, y, 1.16)], .010, 8, 'steel', bend=.02)
    x = -(W + .14); turn(m, [(0, 2.30), (.055, 2.30), (.055, 3.72), (.07, 3.73), (.07, 4.16), (.02, 4.20), (.012, 4.22), (.006 if hi else .012, 5.60), (0, 5.60)], P, (x, 1.80, 0), n=18 if hi else 6)
    for z in (2.40, 2.76): boxr(m, x - .06, -W + .02, 1.80 - .05, 1.80 + .05, z - .025, z + .025, 'chassis', .006)
    if hi:
        for k in (1.72, 1.10): turn(m, [(.10, 0), (.10, .05), (.16, .06), (.16, .10), (.10, .15), (0, .16)], P, (.52, k, ZT + .01), n=22)
        [T([(-.62, y, ZT), (-.62, y, ZT + .12)], .010, 6) for y in (.75, 1.62)]; T([(-.62, Y0 + .5, ZT), (-.62, Y0 + .5, ZT + .12), (-.62, 2.5, ZT + .12), (-.62, 2.5, ZT)], .012, 8, bend=.03)


def main():
    Z.REG, Z.W, Z.H = A.REG, A.W, A.H; E.REG, E.W, E.H, E.LONG = A.REG, A.W, A.H, ()
    near, far = U.build(radar, R.YR, R.ZZ, 24), U.build(radar, R.YR, R.ZZ, 6); Q = V([p[0] for t in near[0].tris for p in t]); print([sum(len(q.tris) for q in x) for x in (near, far)], Q.min(0).round(2), Q.max(0).round(2))
    for v in R.PAL: write_obj8(object_path('vehicles/rsp10_%s.obj' % v), [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 300, near), (300, 3000, far))], '../../textures/zil131_kung_%s.png' % v, '../../textures/zil131_kung_NML.png')


if __name__ == '__main__': main()
