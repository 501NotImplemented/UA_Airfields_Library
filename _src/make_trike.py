"""Двомісний мотодельтаплан на стоянці: aircraft/trike_blue (синьо-біле крило, синій візок) і aircraft/trike_red (червоно-жовте крило, червоний візок).

Узагальнена модель за фото Wikimedia Commons (лише огляд), без написів та емблем; розміри типові для двомісних апаратів: розмах 10 м, коренева хорда 2,65 м, колія 1,75 м, база 1,9 м.
Припущення: точні обводи обтічника, кількість лат, двигун повітряного охолодження без прив'язки до моделі.
Осі: x праворуч, y ніс, z вгору від землі. Запуск: python make_trike.py [тека виводу [blue|red]]"""
import math
import sys

import numpy as np

import make_skp11 as Z
from airframe import Body, Skin, Wing, blade, soft, stand
from asset_kit import Kit, Mesh, made, moved, sheet, turn
from make_aeroclub import common, two, tyre
from make_stand_equipment import box, pipe

TR = Kit('trike_blue', {'wtop': (0, 0, 2048, 640), 'wbot': (0, 640, 2048, 640), 'fus': (0, 1280, 1024, 360), 'spat': (1024, 1280, 360, 200), 'prop': (1384, 1280, 400, 80), 'seat': (1384, 1360, 100, 100), 'panel': (1484, 1360, 160, 80), 'rubber': (1644, 1360, 48, 48), 'glass': (1692, 1360, 48, 48), 'dark': (1740, 1360, 48, 48), 'lred': (1788, 1360, 48, 48), 'cloth': (1484, 1440, 160, 120), 'cyl': (1644, 1408, 96, 96), 'inner': (1840, 1280, 200, 100),
                        'steel': (0, 1664, 2048, 48), 'black': (0, 1712, 2048, 48), 'main': (0, 1760, 2048, 48), 'alu': (0, 1808, 2048, 48), 'tube': (0, 1856, 2048, 48)}, 2048, 2048, ('steel', 'black', 'main', 'alu', 'tube'), 23)
NOSE, HZ = 1.45, 2.93                                                                          # носок крила й висота кіля крила
SW = math.tan(math.radians(29.5))
ROOT = [(.0, 0, 2.55, .030, 0), (.10, .01, 2.62, .052, 0), (.45, .02, 2.36, .070, 0), (1.0, .03, 2.10, .075, -.01), (1.9, .05, 1.80, .075, -.025), (2.9, .06, 1.48, .070, -.045), (3.9, .06, 1.16, .065, -.07), (4.55, .05, .93, .058, -.095), (4.85, .045, .74, .050, -.105)]
WG = Wing([(s, (s, NOSE - s * SW, dz), c, t, tw) for s, dz, c, t, tw in ROOT], 'wtop', 'wbot', (0, 0, 1), .045, .16, .55)
BAT = (.33, .72, 1.12, 1.54, 1.97, 2.42, 2.88, 3.34, 3.80, 4.24, 4.62)                         # лати
FU = Body([(y, *q) for y, *q in ((1.862, .526, .534, .53, .004, 2, 2), (1.857, .495, .565, .53, .035, 2, 2), (1.84, .44, .62, .53, .085, 2, 2), (1.76, .37, .70, .53, .15, 2, 2), (1.58, .30, .80, .54, .215, 2.1, 2.2), (1.30, .26, .885, .54, .265, 2.3, 2.5), (.95, .245, .93, .54, .295, 2.6, 2.8), (.50, .24, .93, .54, .305, 2.8, 3), (.0, .24, .93, .54, .30, 2.8, 3), (-.35, .26, .92, .54, .27, 2.6, 2.7), (-.62, .31, .88, .55, .19, 2.3, 2.3), (-.78, .38, .80, .56, .09, 2, 2), (-.815, .47, .68, .57, .035, 2, 2), (-.82, .565, .575, .57, .003, 2, 2))])
SP = Body([(.342, -.003, .003, 0, .003, 2, 2), (.336, -.03, .03, 0, .025, 2, 2), (.31, -.075, .075, 0, .062, 2, 2), (.18, -.12, .15, 0, .098, 2, 2.2), (0, -.115, .185, .01, .108, 2, 2.3), (-.2, -.09, .165, .02, .09, 2, 2), (-.42, -.04, .10, .025, .045, 2, 2), (-.535, .0, .05, .025, .012, 2, 2), (-.54, .023, .027, .025, .002, 2, 2)], 'spat')


def tex(v):
    K = TR; K.name = 'trike_' + v; K.nml = 'trike'; K.alpha[:] = 255; K.rel[:] = 0; K.gloss[:] = 60; K.metal[:] = 0; bl = v == 'blue'; main = (20, 78, 158) if bl else (184, 30, 26); acc = (112, 186, 44) if bl else (240, 176, 20); sail = (228, 230, 228); common(K)
    K.fill('fus', main, 195, 0, .005, .012); K.fill('spat', main, 195, 0, .005, .012); K.fill('cloth', (36, 38, 44), 20, 0, .03, .05); K.fill('inner', (46, 47, 48), 30); K.fill('cyl', (92, 92, 90), 70, 80); S = Skin(K, 'cyl'); S.line((np.arange(96)[None] * np.ones((96, 1)) % 8 - 4) * .001, .0016, .6, 2.5)
    for k, c, r, q in (('steel', (120, 120, 116), 1.6, 110), ('black', (28, 28, 28), 2.4, 0), ('main', main, 2.4, 0), ('alu', (182, 184, 184), 2.4, 140), ('tube', (178, 180, 180) if bl else (196, 40, 32), 2.4, 60 if bl else 0)): K.paint(k, c, r, .04, 110, q)
    K.fill('prop', (24, 24, 25), 150); S = Skin(K, 'prop'); w = K.reg['prop'][2]; u = np.arange(w)[None] / w * np.ones((K.reg['prop'][3], 1)); S.area(u > .95, (220, 220, 214))
    for k in ('wtop', 'wbot'):
        K.fill(k, sail, 62, 0, .006, .012); S = Skin(K, k); s, c, y = WG.grid(K, k); ch = WG.ch(s); q = c * ch
        if k == 'wbot':
            t = (s - .02) / 4.8; S.area(soft(q - .30) * soft((.70 - .42 * t) * ch - q), main); S.area(soft(q - (.70 - .42 * t) * ch) * soft((.80 - .36 * t) * ch - q), acc)
        else: S.area(soft(.62 - .10 * s / 4.8 - q), main); S.area(soft(q - .62 + .10 * s / 4.8) * soft(.74 - .10 * s / 4.8 - q), acc)
        S.area(soft(s - 4.70), acc)
        for r in BAT:                                                                            # кишені лат, шви полотнищ
            e = np.abs(s - r - .04 * c); S.rel[:] += 1.6 * np.exp(-(e / .012) ** 2) * (q > .20); S.line(s - r - .04 * c - .020, .003, .25, .6, q > .20); S.line(s - r - .04 * c + .020, .003, .25, .6, q > .20); S.rgb[:] *= (1 - .05 * np.exp(-(e / .05) ** 2))[..., None]
        S.line(q - .20, .004, .35, 1); S.line(ch - q - .035, .003, .30, .8); S.line(s - .10, .005, .35, 1); wr = np.sin(s * 31 + q * 9) * np.exp(-((q - ch * .9) / .3) ** 2); S.rel[:] += .35 * wr; S.dirt(np.clip(K.n(k, 10, 26) * .06 - .02, 0, .07))
    S = Skin(K, 'fus'); Y, T, P, L = FU.grid(K); z = P[..., 2]; a = np.interp(Y, [-.8, .4, 1.3, 1.86], [.66, .52, .58, .60]); S.area(soft(np.interp(Y, [-.8, .5, 1.86], [.01, .055, .015]) - np.abs(z - a)), sail); S.area(soft(.010 - np.abs(z - a - np.interp(Y, [-.8, .5, 1.86], [.03, .085, .035]))), acc)
    S.area(soft(.300 - z), (38, 39, 40), 40); S.line(Y - 1.22, .004, .5, 1.5); S.rivets(z - .33, Y, .09, .005, .2); S.dirt(np.clip((.42 - z) * 1.2 + K.n('fus', 20, 8) * .08, 0, .3))
    S = Skin(K, 'spat'); Y, T, P, L = SP.grid(K, 'spat'); S.area(soft(.020 - np.abs(P[..., 2] - .03 + .10 * Y)) * (np.abs(Y + .05) < .26), sail); K.save(nml=bl)


def tube(m, a, b, r, reg='tube', n=12): pipe(m, [tuple(a), tuple(b)], r, reg, n)


def wing():
    """крило окремо: початок координат у точці підвісу на кілі"""
    m = Mesh(); WG.mesh(m, 18); W = lambda s, f: np.array([s, NOSE - s * SW - f * WG.ch(s), 0])
    tube(m, (0, NOSE - .03, -.045), (0, -1.30, -.045), .028, 'alu', 14); turn(m, [(.03, 0), (.028, .02), (0, .03)], 'black', (0, -1.32, -.045), (0, -1, 0), 12); box(m, -.09, .09, NOSE - .16, NOSE - .02, -.055, .02, 'steel', .008); KP = np.array([0, .10, 1.18]); tube(m, (0, .10, .03), KP, .020, 'tube', 14); turn(m, [(.022, 0), (.026, .02), (0, .035)], 'black', KP, (0, 0, 1), 12)
    CB = [np.array([s * .78, .34, -1.60]) for s in (1, -1)]                                     # трапеція керування
    for s, c in zip((1, -1), CB): tube(m, (s * .045, .12, -.07), c, .0165, 'tube', 12)
    pipe(m, [tuple(CB[0]), tuple(CB[1])], .016, 'black', 12)
    for c in CB: turn(m, [(0, -.03), (.024, -.025), (.024, .025), (0, .03)], 'black', c, (1, 0, 0), 12)
    for s in (1, -1):
        A = (s * 2.72, NOSE - 2.72 * SW - .13, .07); tube(m, (s * .06, .02, -.04), (A[0], A[1], .04), .022, 'alu', 10) if not Z.LOW else None      # поперечина під обшивкою
        E = (s * 2.72, A[1], -.015); T = (s * 4.55, NOSE - 4.55 * SW - .12, .06)
        for a, b in ((CB[0] if s > 0 else CB[1], E), (CB[0] if s > 0 else CB[1], (0, NOSE - .10, -.055)), (CB[0] if s > 0 else CB[1], (0, -1.24, -.05)), (KP, (s * 2.72, A[1], .14)), (KP, T)): pipe(m, [tuple(a), tuple(b)], .0042 if not Z.LOW else .006, 'steel', 5, caps=False)
        if not Z.LOW:
            for r in BAT[:-1]: q = W(r + .04, 1); z = np.interp(r, [a[0] for a in ROOT], [a[1] for a in ROOT]) + WG.ch(r) * np.interp(r, [a[0] for a in ROOT], [a[4] for a in ROOT]) * -1; pipe(m, [tuple(KP * (1, 1, .97)), (s * q[0], q[1] + .02, z + .01)], .0022, 'steel', 4, caps=False) if r in BAT[1:7:2] else None; box(m, s * q[0] - .008, s * q[0] + .008, q[1] - .045, q[1] + .03, z - .006, z + .010, 'black', .003)
    for b in ((0, NOSE - .10, .02), (0, -1.24, -.03)): pipe(m, [tuple(KP), b], .0042 if not Z.LOW else .006, 'steel', 5, caps=False)
    return m


def spat(m): SP.mesh(m, np.linspace(SP.y0, SP.y1, 6 if Z.LOW else 18), np.linspace(0, 1, 6 if Z.LOW else 14))


def build():
    lo = Z.LOW; m, g = Mesh(), Mesh(); H = np.array([0, .10, HZ - .10])
    # кокпіт: закритий ніс, далі ванна з відкритим верхом і підкладкою
    ys = np.linspace(1.86, 1.22, 5 if lo else 16)[::-1]; ts = np.linspace(0, 1, 9 if lo else 27); FU.mesh(m, ys, ts); yb = np.linspace(-.82, 1.22, 6 if lo else 26); T = lambda y: float(np.interp(y, [-.82, -.55, .1, .9, 1.22], [.78, .74, .52, .55, .80]))
    for a, b in zip(yb, yb[1:]):                                                                 # край борту йде хвилею: різна верхня межа на кожному кроці
        for q0, q1 in zip(np.linspace(0, 1, 5 if lo else 13), np.linspace(0, 1, 5 if lo else 13)[1:]):
            Y = np.array([a, b, b, a]); t = np.array([q0 * T(a), q0 * T(b), q1 * T(b), q1 * T(a)]); P = FU.pos(Y, t); N = FU.nrm(Y, t)
            for s in (1, -1):
                f = np.array([s, 1, 1]); U = [Z.uv('fus', (y - FU.y0) / (FU.y1 - FU.y0), k) for y, k in zip(Y, t)]; I = [Z.uv('inner', .5, .5)] * 4
                for tri in ((0, 1, 2), (0, 2, 3)):
                    if np.linalg.norm(np.cross(P[tri[1]] - P[0], P[tri[2]] - P[0])) > 1e-9: Z.add_tri(m, [P[i] * f for i in tri], [N[i] * f for i in tri], [U[i] for i in tri]); Z.add_tri(m, [(P[i] - N[i] * .012) * f for i in tri], [-N[i] * f for i in tri], [I[i] for i in tri])
    for s in (1, -1): R = [FU.pos(np.array([y]), np.array([T(y)]))[0] * (s, 1, 1) + np.array([-s * .006, 0, 0]) for y in yb]; pipe(m, [tuple(p) for p in R], .013, 'black', 6 if lo else 8, bend=0)
    # лобове скло: увігнутий щиток над носом
    n, k = (4, 5) if lo else (12, 18); G = []
    for i in range(n + 1):
        h = i / n; w = .235 * (1 - .32 * h ** 1.6); y0 = 1.50 - .62 * h ** 1.15; z0 = .80 + .50 * h; G.append([np.array([w * math.sin(a), y0 - .26 * (1 - math.cos(a)) * (1 - .15 * h), z0 - .035 * (1 - math.cos(a)) * (1 - h)]) for a in np.linspace(-1.62, 1.62, k + 1)])
    for off, fl in ((0, 1), (.004, -1)):
        for i in range(n):
            for j in range(k):
                P = [G[i][j], G[i + 1][j], G[i + 1][j + 1], G[i][j + 1]]; c = np.cross(P[1] - P[0], P[3] - P[0]); c /= np.linalg.norm(c); mid = sum(P) / 4; o = mid - np.array([0, .9, mid[2] - .1]); c = c if c @ o > 0 else -c
                nn = c * fl; Q = [p - c * off for p in P]
                for tri in ((0, 1, 2), (0, 2, 3)): Z.add_tri(g, [Q[i_] for i_ in tri], [nn] * 3, [Z.uv('glass', .5, .5)] * 3)
    if not lo: pipe(m, [tuple(r[0]) for r in G] + [tuple(p) for p in G[-1][1:-1]] + [tuple(r[-1]) for r in G[::-1]], .006, 'black', 6, bend=0); pipe(m, [tuple(p) for p in G[0]], .006, 'black', 6, bend=0)
    box(m, -.17, .17, 1.20, 1.27, .76, .93, 'black', .02); sheet(m, [(-.15, 1.198, .78), (.15, 1.198, .78), (.15, 1.205, .92), (-.15, 1.205, .92)], (0, -1, 0), 'panel', .004)
    # рама: кіль візка, щогла, передній підкіс, вісь
    B = np.array([0, -.62, .42]); tube(m, (0, 1.45, .30), (0, -.75, .36), .035, 'tube', 14); tube(m, B, H + (0, -.02, 0), .032, 'tube', 16); tube(m, (0, 1.55, .78), H + (0, .03, 0), .022, 'tube', 14); box(m, -.045, .045, .02, .18, HZ - .20, HZ - .05, 'steel', .01); turn(m, [(0, -.07), (.018, -.07), (.018, .07), (0, .07)], 'steel', (0, .10, HZ - .07), (1, 0, 0), 12)
    for s in (1, -1):
        X = np.array([s * .82, -.62, .23]); tube(m, (0, -.60, .37), X, .026, 'tube', 14); tube(m, (s * .02, -.50, 1.02), X + (0, .02, .02), .018, 'tube', 12); tube(m, (s * .10, .35, .29), X + (0, .04, .0), .018, 'tube', 12)
        pipe(m, [tuple(X), tuple(X + (s * .14, 0, 0))], .016, 'steel', 10); tyre(m, s * .90, -.62, .20, .20, .12, 'alu', 28); m.tris += moved(made(spat), s * .90, -.60, .27).tris
        for a in (.16,): pipe(m, [(s * .05, -.45, .95), (s * a, -.20, .62), (s * a, .55, .47)], .012, 'steel', 8, bend=.06)
    # переднє колесо з вилкою й підніжками
    yn = 1.36; tyre(m, 0, yn, .18, .18, .10, 'alu', 26); pipe(m, [(-.09, yn, .18), (.09, yn, .18)], .012, 'steel', 8)
    for s in (1, -1): pipe(m, [(s * .075, yn, .18), (s * .075, yn - .03, .40)], .014, 'steel', 8); pipe(m, [(s * .07, yn - .02, .355), (s * .33, yn - .02, .355)], .013, 'black', 8)
    # крісла: пілот нижче спереду, пасажир вище за спиною
    for y, z, w in ((.62, .44, .19), (.06, .58, .20)):
        sheet(m, [(-w, y + .22, z + .05), (w, y + .22, z + .05), (w, y - .20, z), (-w, y - .20, z)], (0, 0, 1), 'cloth', .09); sheet(m, [(-w, y - .20, z), (w, y - .20, z), (w * .86, y - .42, z + (.36 if y > .3 else .62)), (-w * .86, y - .42, z + (.36 if y > .3 else .62))], (0, 1, .3), 'cloth', .08)
        if not lo:
            for q in (-.09, .09): sheet(m, [(q - .02, y - .16, z + .06), (q + .02, y - .16, z + .06), (q + .02, y - .345, z + .36), (q - .02, y - .345, z + .36)], (0, 1, .4), 'black', .006)
    # двигун, редуктор, штовхальний гвинт
    yE, zE = -.66, 1.13; tube(m, (0, -.44, .92), (0, -.95, .92), .024, 'tube', 10); box(m, -.13, .13, -.90, -.52, .935, 1.20, 'steel', .03); box(m, -.085, .085, -1.00, -.89, 1.02, 1.42, 'steel', .025)
    if not lo:
        for y in (-.80, -.62): turn(m, [(.075, 0), (.085, .01), (.085, .20), (.065, .23), (.02, .25), (.012, .30), (0, .305)], 'cyl', (0, y, 1.18), (0, 0, 1), 16)
        for y in (-.80, -.62): turn(m, [(.045, 0), (.052, .03), (.052, .10), (0, .12)], 'black', (.12, y, 1.12), (1, 0, .1), 14); pipe(m, [(-.10, y, 1.24), (-.20, y, 1.20), (-.24, -.71, 1.05)], .022, 'steel', 10, bend=.05)
        turn(m, [(0, 0), (.055, .01), (.075, .04), (.075, .42), (.04, .47), (.018, .48), (.018, .60)], 'steel', (-.27, -.48, 1.0), (0, -1, 0), 16); box(m, -.16, .16, -.525, -.48, 1.16, 1.46, 'black', .01)          # глушник і радіатор
    turn(m, [(0, 0), (.055, 0), (.055, .13), (.04, .15)], 'steel', (0, -1.0, 1.34), (0, -1, 0), 16); yp = -1.17; turn(m, [(.05, -.04), (.075, -.035), (.075, .035), (.06, .055), (.03, .075), (0, .08)], 'main', (0, yp, 1.34), (0, -1, 0), 20, 50)
    P = [(.08, .045, .045, 50), (.18, .085, .034, 42), (.36, .125, .022, 30), (.6, .115, .014, 22), (.85, .085, .009, 16), (.97, .05, .006, 14), (1.0, .014, .004, 14)]
    for i in range(3): blade(m, .84, 'prop', P if not lo else P[::2], (0, yp, 1.34), .5 + i * 2 * math.pi / 3, 8, -1)
    # бак і багажник під двигуном, дзеркальні дрібниці
    turn(m, [(0, 0), (.12, .02), (.14, .06), (.14, .30), (.12, .34), (0, .36)], 'cloth', (-.18, -.36, .60), (1, 0, 0), 20)
    if not lo: pipe(m, [(.12, 1.20, .93), (.12, 1.12, 1.02)], .008, 'black', 6); pipe(m, [(0, -.62, .50), (.06, -.66, .8), (.05, -.62, 1.0)], .010, 'black', 8, bend=.05)
    m.tris += moved(made(lambda q: q.tris.extend(wing().tris)), 0, 0, HZ, pitch=PITCH).tris
    return stand([m, g], .4)


PITCH = 0

if __name__ == '__main__':
    for v in sys.argv[2:] or ('blue', 'red'): tex(v); two(TR, 'trike_' + v, build, ((False, 0, 140), (True, 140, 2500)))
