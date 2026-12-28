"""Подвір'я аероклубу: recreation/football_goal, recreation/trampoline, masts/flagpole_tsou_7m (імена, розмір і точка прив'язки старі).

Ворота - за рисунком правил міні-футболу: просвіт 3 x 2 м, профіль 8 x 8 см, смуги по 20 см на стійках і поперечці, глибина 88 см угорі й 1 м унизу; каркас із труби й сітка 100 мм - за фото.
Батут 374 см - за фото каркаса й готового (girominsk.by, beri.by): кільце на висоті 0,86 м, чотири П-подібні ноги, вісім стояків у поролоні, 72 пружини під обкладкою, зовнішня сітка. Синьо-зелені стояки - з моделі 1.0.0.
Прапор ТСОУ - власне полотнище бібліотеки (flag_tsou_cloth.png); сам флагшток типовий: труба 80 мм на фланці, куля, блок, фал, качка.
Приблизне: діаметри труб каркаса, вантажі воріт, складки полотнища й сітки. Осі: x схід, y північ, z вгору. Запуск: python make_yard_sport.py [тека виводу]"""
import math
import os

import numpy as np
from PIL import Image

from asset_kit import Kit, Z, face, turn
from make_small_outdoor import ball, cloth_grid, two_sided
from make_stand_equipment import box, pipe
from xpobj import Mesh

V = np.array; HERE = os.path.dirname(os.path.abspath(__file__))
LONG = ('white', 'black', 'tube', 'steel', 'dark', 'blue', 'green', 'rope')
REG = {**{k: (0, 72 * i, 1024, 64) for i, k in enumerate(LONG)}, 'net': (1024, 0, 512, 512), 'mesh': (1536, 0, 512, 512), 'mat': (0, 576, 448, 448), 'pad': (448, 576, 1024, 128)}
FLONG = ('white', 'steel', 'dark', 'rope'); FREG = {'flag': (0, 0, 768, 512), 'conc': (768, 0, 256, 256), 'ball': (768, 256, 64, 64), **{k: (0, 512 + 72 * i, 1024, 64) for i, k in enumerate(FLONG)}}


def textures(K):
    K.paint('white', (222, 222, 216), 1.35, .10, 95); K.paint('black', (36, 36, 37), 1.35, .10, 95); K.paint('tube', (204, 206, 202), 1.3, .12, 95); K.paint('steel', (150, 154, 156), 2.0, .10, 120, 170); K.fill('dark', (32, 33, 33), 40, 0, .04, .06)
    for k, c in (('blue', (34, 70, 170)), ('green', (40, 128, 62))): K.fill(k, c, 60, 0, .03, .05); K.blend(k, np.clip(K.n(k, 40, 12) * .22 + .08, 0, .35), (150, 150, 140))      # вигорілий чохол поролону
    K.fill('rope', (206, 200, 184), 20, 0, .08, .05); K.fill('mat', (30, 31, 32), 30, 0, .05, .06); K.blend('mat', np.clip(K.n('mat', 50, 16) * .25 + .10, 0, .4), (112, 104, 88)); y, x = np.mgrid[0:448, 0:448]; K.cut(K.rel, 'mat')[:] += ((x // 2 + y // 2) % 2) * .5
    K.fill('pad', (32, 66, 160), 95, 0, .02, .05); K.blend('pad', np.clip(K.n('pad', 50, 14) * .25 + .10, 0, .4), (140, 142, 138)); K.lines('pad', vs=(.06, .94), w=2, dark=.75, depth=1.2)
    K.fill('net', (214, 214, 206), 20); y, x = np.mgrid[0:512, 0:512]; K.cut(K.alpha, 'net')[:] = np.where((x % 51.2 < 4) | (y % 51.2 < 4), 255, 0)                          # далека сітка воріт: 10 клітинок по 100 мм
    K.fill('mesh', (24, 26, 27), 20); w = ((x + y) % 8 < 3) | ((x - y) % 8 < 3); K.cut(K.alpha, 'mesh')[:] = np.where(w, 165, 60)                                        # трикотажна сітка: здаля напівпрозора


def bar(m, a, b, k, u, v, w=.04, c=.005):
    """профіль 80 x 80 мм зі знятими ребрами між a і b; u, v - осі перерізу"""
    a, b, u, v = (V(q, float) for q in (a, b, u, v)); O = [(w, -w + c), (w, w - c), (w - c, w), (-w + c, w), (-w, w - c), (-w, -w + c), (-w + c, -w), (w - c, -w)]; L = np.linalg.norm(b - a); s = (a.sum() * .37) % .6
    for i in range(8):
        p, q = O[i], O[(i + 1) % 8]; n = u * (p[0] + q[0]) + v * (p[1] + q[1]); n /= np.linalg.norm(n); P = [a + u * p[0] + v * p[1], a + u * q[0] + v * q[1], b + u * q[0] + v * q[1], b + u * p[0] + v * p[1]]; face(m, P, n, [Z.uv(k, s, .3 * (i % 3)), Z.uv(k, s, .3 * (i % 3) + .3), Z.uv(k, s + L / 3, .3 * (i % 3) + .3), Z.uv(k, s + L / 3, .3 * (i % 3))])


def goal(m):
    lo = Z.LOW; H, Y = 2.04, 1.54; X, U, N = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    for s in (-1, 1):                                                                       # стійка: кутова чорна смуга, далі по 20 см
        z = [H + .04, H - .24] + [H - .24 - .2 * i for i in range(1, 10)] + [0]; z = sorted({round(max(q, 0), 3) for q in z}, reverse=True)
        for i, (a, b) in enumerate(zip(z, z[1:])): bar(m, (0, s * Y, b), (0, s * Y, a), 'white' if i % 2 else 'black', X, U)
        face(m, [(-.04, s * Y - .04, H + .04), (.04, s * Y - .04, H + .04), (.04, s * Y + .04, H + .04), (-.04, s * Y + .04, H + .04)], N, [Z.uv('black', .5, q) for q in (.2, .4, .6, .8)])
    y = [-1.5, -1.3] + [round(-1.3 + .2 * i, 3) for i in range(1, 13)] + [1.3, 1.5]
    for i, (a, b) in enumerate(zip(y, y[1:])): bar(m, (0, a, H), (0, b, H), 'white' if i % 2 else 'black', X, N)
    r = .014; A, B, C = V([-.88, 0, H]), V([-1.0, 0, .016]), V([-.03, 0, .016])
    for s in (-1, 1): o = V([0, s * Y, 0]); pipe(m, [V([-.03, 0, H]) + o, A + o, B + o, C + o], r, 'tube', 12, bend=.10); box(m, -.72, -.42, s * Y - .07, s * Y + .07, .03, .105, 'dark', .008)
    pipe(m, [A + (0, -Y, 0), A + (0, Y, 0)], r, 'tube', 12); pipe(m, [B + (0, -Y, 0), B + (0, Y, 0)], r, 'tube', 12)
    # сітка: зад, верх, боки; провисає й відтягнута вітром
    def back(u, v): p = A + (B - A) * (1 - v); return p + V([-.0 + .07 * math.sin(math.pi * u) * math.sin(math.pi * v) * (1 + .3 * math.sin(9 * u)), (2 * u - 1) * Y, 0])
    def top(u, v): return V([-.04 - .84 * v, (2 * u - 1) * Y, H - .06 * math.sin(math.pi * u) * math.sin(math.pi * v) - .012 * math.sin(math.pi * v)])
    def side(s): return lambda u, v: V([-.03 - (.97 - .12 * v) * u, s * (Y - .05 * math.sin(math.pi * u) * math.sin(math.pi * v)), .016 + (H - .016) * v])
    for f, nu, nv in ((back, 31, 20), (top, 31, 9), (side(-1), 10, 20), (side(1), 10, 20)):
        if lo:
            q = Mesh()
            for i in range(3):
                for j in range(3): P = [V(f((i + a) / 3, (j + b) / 3)) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]; n = np.cross(P[1] - P[0], P[2] - P[0]); face(q, P, n / np.linalg.norm(n), [Z.uv('net', *t) for t in ((0, 0), (1, 0), (1, 1), (0, 1))])
            two_sided(m, q); continue
        for a, b, g in ((nu, nv, lambda t, w: f(t, w)), (nv, nu, lambda t, w: f(w, t))):
            for i in range(a + 1): P = [g(i / a, k / 9) for k in range(10)]; [Z.tube(m, p, q, .0022, 'rope', 3, caps=False) for p, q in zip(P, P[1:])]
    if not lo:
        for y in np.arange(-1.45, 1.5, .29): box(m, -.050, -.036, y - .010, y + .010, H - .012, H + .012, 'dark', .002)                                                     # гачки сітки
        for s in (-1, 1): [box(m, -.050, -.036, s * Y - .010, s * Y + .010, z - .012, z + .012, 'dark', .002) for z in np.arange(.25, 1.9, .27)]


PH = [math.radians(22.5 + 45 * k) for k in range(8)]; RR, ZR_, RP, ZT = 1.83, .86, 1.897, 2.60
at = lambda r, a, z: V([r * math.cos(a), r * math.sin(a), z])


def ringz(m, r, z, t, k, n): P = [at(r, 2 * math.pi * i / n, z) for i in range(n + 1)]; [Z.tube(m, a, b, t, k, 10 if not Z.LOW else 4, caps=False) for a, b in zip(P, P[1:])]


def trampoline(m):
    lo = Z.LOW; n = 24 if lo else 72; ringz(m, RR, ZR_, .021, 'steel', 24 if lo else 64)
    zm = lambda r: .855 - .03 * (1 - (r / 1.56) ** 2); R = [0, .5, 1.0, 1.56]                                                                                    # полотно з легким прогином
    for s, d in ((1, 0), (-1, -.006)):
        G = [[at(max(r, 1e-4), s * 2 * math.pi * j / 32, zm(r) + d) for j in range(33)] for r in R]; f = Mesh(); Z.grid(f, G, lambda p, *_: Z.uv('mat', p[0] / 3.2 + .5, p[1] / 3.2 + .5), nfix=lambda p, q, s=s: q if q[2] * s > 0 else -q); m.tris += f.tris
    for i in range(0 if lo else 72): a = 2 * math.pi * (i + .5) / 72; Z.tube(m, at(1.565, a, .853), at(1.70, a, .857), .007, 'steel', 6, caps=False); Z.tube(m, at(1.70, a, .857), at(1.812, a, .860), .007, 'steel', 6, caps=False)
    prof = [(1.50, .872), (1.56, .892), (1.68, .902), (1.80, .902), (1.862, .893), (1.872, .876), (1.868, .815)]; f = Mesh(); Z.grid(f, [[at(r, 2 * math.pi * j / n, z) for j in range(n + 1)] for r, z in prof], lambda p, *_: Z.uv('pad', (math.atan2(p[1], p[0]) / (2 * math.pi) * 8) % 1, (math.hypot(p[0], p[1]) - 1.5) / .40), nfix=lambda p, q: q if q[2] + .3 * (q[0] * p[0] + q[1] * p[1]) > 0 else -q); two_sided(m, f)
    for k in range(0 if lo else 8): a = 2 * math.pi * k / 8; P = [at(r, a, z + .002) for r, z in prof]; [Z.tube(m, p, q, .003, 'dark', 4, caps=False) for p, q in zip(P, P[1:])]                       # шви обкладки
    for k in range(0, 8, 2):                                                                 # П-подібна нога на два стояки
        a, b = PH[k], PH[k + 1]; pipe(m, [at(RR, a, ZR_ - .01), at(RR, a, .021), at(RR, b, .021), at(RR, b, ZR_ - .01)], .019, 'steel', 14, bend=.12)
    for k, a in enumerate(PH):
        c = 'green' if k % 2 else 'blue'; Z.tube(m, at(RP, a, .12), at(RP, a, ZT), .0125, 'steel', 10); Z.tube(m, at(RP, a, .93), at(RP, a, ZT - .02), .034, c, 6 if lo else 18)
        turn(m, [(.036, ZT - .03), (.037, ZT + .02), (.030, ZT + .045), (0, ZT + .055)], 'dark', at(RP, a, 0), n=6 if lo else 18)
        if lo: continue
        for z in (.30, .66): pipe(m, [at(RR - .024, a, z), at(RP + .018, a, z)], .006, 'steel', 6); e = V([-math.sin(a), math.cos(a), 0]); [Z.tube(m, at(RR - .02, a, z) + e * s * .022, at(RP + .010, a, z) + e * s * .017, .004, 'steel', 6) for s in (-1, 1)]
        for z in (1.35, 1.95): turn(m, [(.0355, z - .012), (.0355, z + .012)], 'dark', at(RP, a, 0), n=18)
        Z.tube(m, at(RP, a, ZT - .04), at(1.855, a, ZT - .10), .004, 'dark', 5)
    if not lo:
        for k in range(8): P = [mesh_at(PH[k] + math.pi / 4 * i / 8, 1.) for i in range(9)]; [Z.tube(m, p, q, .006, 'dark', 6, caps=False) for p, q in zip(P, P[1:])]
        P = [mesh_at(math.radians(45), v) for v in np.linspace(0, .86, 10)]; [Z.tube(m, p, q, .006, 'dark', 6, caps=False) for p, q in zip(P, P[1:])]                                       # блискавка входу


def mesh_at(a, v): t = ((a - PH[0]) / (math.pi / 4)) % 1; b = math.sin(math.pi * t); return at(1.855 - .11 * b * (.25 + .75 * v), a, .895 + (ZT - .10 - .895) * v - .09 * b * v ** 6)


def mesh(m):
    n = 3 if Z.LOW else 8; f = Mesh()
    for k in range(8): Z.grid(f, [[mesh_at(PH[k] + math.pi / 4 * min(max(i / n, 1e-6), 1 - 1e-6), v) for i in range(n + 1)] for v in np.linspace(0, 1, 7)], lambda p, *_: Z.uv('mesh', (math.atan2(p[1], p[0]) / (math.pi / 4) * 2) % 1 if 0 else ((math.atan2(p[1], p[0]) - PH[0]) / (math.pi / 4) - k) % 1, (p[2] - .85) / 1.7), nfix=lambda p, q: q if q[0] * p[0] + q[1] * p[1] > 0 else -q)
    two_sided(m, f)


def flagpole(m):
    lo = Z.LOW; n = 8 if lo else 24; turn(m, [(.040, .212), (.040, 2.4), (.036, 4.8), (.029, 6.99), (.029, 7.0), (0, 7.005)], 'white', n=n, rep=1); ball(m, (0, 0, 7.048), .050, 'ball'); box(m, -.20, .20, -.20, .20, 0, .20, 'conc', .02); box(m, -.11, .11, -.11, .11, .20, .212, 'steel', .003)
    nu, nv = (6, 2) if lo else (22, 10)
    def P(u, v): w = .05 * u ** .7 * math.sin(2 * math.pi * (1.25 * u + .12 * v) + .5) + .025 * u * math.sin(2 * math.pi * (2.7 * u - .35 * v)); return V([.050 + 1.76 * u - .02 * math.sin(math.pi * u), .19 * u + w, 6.90 - 1.26 * (1 - v) - .05 * u ** 2 - .02 * u * math.sin(5 * u + 2 * v)])
    G = [[P(i / nu, j / nv) for j in range(nv + 1)] for i in range(nu + 1)]; T = {tuple(np.round(G[i][j], 5)): (i / nu, j / nv) for i in range(nu + 1) for j in range(nv + 1)}; cloth_grid(m, G, lambda p: Z.uv('flag', *T[tuple(np.round(p, 5))]), lambda p: (0, -1, 0))
    if lo: return
    for s in (-1, 1):
        for t in (-1, 1): turn(m, [(.016, .212), (.016, .216), (.011, .216), (.011, .226), (.006, .226), (.006, .240), (0, .240)], 'steel', (s * .080, t * .080, 0), n=6)
        box(m, *sorted((s * .038, s * .095)), -.003, .003, .212, .30, 'steel', .001); box(m, -.003, .003, *sorted((s * .038, s * .095)), .212, .30, 'steel', .001)
    box(m, .026, .062, -.004, .004, 6.955, 6.985, 'steel', .001); pipe(m, [(.052, -.012, 6.952), (.052, .012, 6.952)], .015, 'steel', 14)                                                    # блок
    pipe(m, [(.050, -.006, 6.95), (.050, -.004, 1.20)], .003, 'rope', 5); pipe(m, [(.066, .006, 6.95), (.058, .004, 1.20)], .003, 'rope', 5)
    for z in (6.885, 6.27, 5.655): pipe(m, [(.036, 0, z), (.066, 0, z)], .005, 'dark', 6)
    pipe(m, [(.036, 0, 1.15), (.066, 0, 1.15)], .008, 'steel', 8); pipe(m, [(.066, 0, 1.06), (.066, 0, 1.24)], .007, 'steel', 8)
    for k in range(4): pipe(m, [(.058, -.012, 1.10 + .012 * k), (.076, .010, 1.15), (.058, .012, 1.20 - .012 * k)], .003, 'rope', 5, bend=.006)


def main():
    K = Kit('yard_sport', REG, 2048, 1024, LONG, 63); textures(K); K.save()
    K.export('recreation/football_goal', goal, ((False, 0, 45), (True, 45, 700))); K.export('recreation/trampoline', trampoline, ((False, 0, 90), (True, 90, 900)), glass=mesh)
    F = Kit('flag_tsou', FREG, 1024, 1024, FLONG, 64); F.fill('flag', (200, 200, 200), 18, 0, 0, 0); im = np.asarray(Image.open(os.path.join(HERE, 'flag_tsou_cloth.png')).convert('RGB').resize((768, 512), Image.LANCZOS), float); y, x = np.mgrid[0:512, 0:768]; s = np.sin(x * 2.1) * np.sin(y * 2.1)
    F.cut(F.rgb, 'flag')[:] = im * (1 + .02 * s)[..., None]; F.cut(F.rel, 'flag')[:] += s * .25 + F.n('flag', 40, 10) * .8; F.lines('flag', us=(.012, .985), vs=(.015, .985), w=2, dark=.82, depth=1.); F.concrete('conc'); F.paint('white', (218, 220, 216), 1.7, .08, 100, 0, .2); F.paint('steel', (142, 146, 148), 1.6, .10, 110, 170); F.fill('dark', (34, 34, 34), 40); F.fill('rope', (204, 198, 180), 20, 0, .08, .05); F.fill('ball', (196, 160, 72), 170, 200)
    F.save(); F.export('masts/flagpole_tsou_7m', flagpole, ((False, 0, 120), (True, 120, 2000)))


if __name__ == '__main__': main()
