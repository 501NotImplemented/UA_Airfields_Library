"""Львівський автонавантажувач на 5 т із гранчастою кабіною, наступник 4045 (vehicles/forklift_lviv_*), і дерев'яні піддони (ground_equipment/pallet_*).

Бокові пропорції зняті з бокового фото, решта з трьох кадрів спереду й ззаду (лише перегляд); масштаб за переднім колесом 8.25-20 діаметром 0,98 м.
Припущення: ширина 2,2 м, задня стінка кабіни, салон і низ рами; похибка розмірів до 10 %. Написів і номерів немає.
Осі: x праворуч, y вперед (до вил), z вгору; початок координат посередині бази. Запуск: python make_forklift.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
from airframe import Skin, sdf, soft
from asset_kit import Kit, Mesh, face, sheet, turn
from make_field_camp import tyre
from make_stand_equipment import box, pipe

REG = {'cabS': (0, 0, 560, 500), 'cabF': (564, 0, 520, 500), 'cabB': (1088, 0, 520, 500), 'roof': (1612, 0, 400, 500), 'hoodT': (0, 504, 620, 430), 'hood': (624, 504, 620, 180), 'grill': (1248, 504, 440, 180), 'chs': (624, 688, 1240, 300), 'cw': (0, 1112, 800, 340),
       'body': (0, 992, 1400, 56), 'low': (0, 1052, 1400, 56), 'mast': (804, 1112, 1240, 64), 'wood': (804, 1180, 1240, 100), 'steel': (804, 1284, 600, 40), 'white': (804, 1328, 600, 60), 'chain': (804, 1392, 600, 24), 'hub': (1408, 1284, 200, 60),
       'rubber': (1612, 1284, 64, 64), 'glass': (1680, 1284, 64, 64), 'dark': (1748, 1284, 64, 64), 'lamp': (1816, 1284, 64, 64), 'lred': (1884, 1284, 64, 64), 'orange': (1952, 1284, 64, 64), 'seat': (1612, 1352, 128, 100), 'iron': (1408, 1348, 200, 104)}
K = Kit('forklift', REG, 2048, 1456, ('body', 'low', 'mast', 'wood', 'white'), 45)
PAL = {'orange': ((206, 92, 28), (200, 200, 194)), 'yellow': ((166, 168, 164), (214, 160, 24)), 'blue': ((38, 92, 150), (206, 96, 26))}
Y0 = 1.20                                                                                     # передня вісь відносно середини бази
CAB = [(-.21, 1.10), (-.56, 2.36), (-1.54, 2.36), (-1.50, 1.10)]; CW, HW, XW = .68, .56, 1.0   # обвід кабіни збоку; півширини кабіни, капота, шасі
B0, B1, BZ, BH = -1.60, -.15, 1.10, 1.28                                                       # рамка текстури борту кабіни
WS = [[(-.575, 2.25), (-.69, 2.25), (-.69, 1.62), (-.425, 1.62)], [(-.78, 2.25), (-1.35, 2.25), (-1.35, 1.60), (-.78, 1.60)]]           # кватирка й вікно дверей


def grid(k, L, H): w, h = REG[k][2:]; return np.meshgrid((np.arange(w) + .5) / w * L, H - (np.arange(h) + .5) / h * H)


def rc(a, b, c, d, u, v, r=.03): return sdf([(a, c), (b, c), (b, d), (a, d)], u, v, r)


def textures(v):
    c, l = (np.array(q, float) for q in PAL[v]); K.name, K.nml = 'forklift_' + v, 'forklift'; K.alpha[:] = 255; K.rel[:] = 0
    def skin(k, col, L, H, dust=.06): K.paint(k, col, 2.2, dust, 95, 0, .22); u, t = grid(k, L, H); S = Skin(K, k); S.dirt(np.clip((.28 - t) * .6 + K.n(k, 26, 10) * .05, 0, .3), (112, 104, 88)); return S, u, t
    def hole(S, k, q): S.area(soft(.020 - q, .003), (34, 34, 33), 40); S.rel[:] += soft(.018 - np.abs(q), .006) * 2; K.cut(K.alpha, k)[q < 0] = 0
    def louvres(S, u, t, a, b, e, d, st=.062): q = rc(a, b, e, d, u, t, .01); p = (t - e) / st % 1; S.area(soft(-q, .004) * np.clip(1.3 - 2.2 * np.abs(p - .25), 0, 1), (26, 26, 25), 25); S.rel[:] += soft(-q, .005) * (p - .5) * 3
    S, u, t = skin('cabS', c, B1 - B0, BH); y = B0 + u; z = BZ + t
    for p in WS: hole(S, 'cabS', sdf(p, y, z, .05))
    q = sdf([(-.735, 2.31), (-1.40, 2.31), (-1.40, 1.13), (-.735, 1.13)], y, z, .05); S.line(q, .006, .75, 2.6)
    for a in (1.35, 2.12): S.area(soft(-rc(-1.43, -1.38, a, a + .09, y, z, .01), .004) * .9, c * .6); S.rel[:] += soft(-rc(-1.43, -1.38, a, a + .09, y, z, .01), .006) * 2
    S.area(soft(-rc(-.89, -.76, 1.50, 1.53, y, z, .008), .004), (150, 150, 146), 130); S.rel[:] += soft(-rc(-.89, -.76, 1.50, 1.53, y, z, .008), .006) * 3
    for a in (1.24, 1.40): S.line(z - a, .010, .12, -1.2, mask=(y < -1.43) | (y > -.70))
    S, u, t = skin('cabF', c, 2 * CW, 1.31); hole(S, 'cabF', rc(.10, 2 * CW - .10, .50, 1.21, u, t, .07)); [S.line(t - a, .010, .12, -1.2) for a in (.12, .28)]; S.rivets(t - .40, u, .12, .006, .2)
    S, u, t = skin('cabB', c, 2 * CW, 1.26); hole(S, 'cabB', rc(.22, 2 * CW - .22, .62, 1.12, u, t, .06)); S.line(t - .52, .006, .3, 1.4)
    S, u, t = skin('roof', c, 1.10, 2 * CW + .1, .14); [S.line(u - a, .012, .12, -1.4) for a in (.25, .50, .75)]
    S, u, t = skin('hoodT', c, 1.52, 2 * HW, .14); S.line(u - .46, .006, .6, 2.2); S.line(t - HW, .008, .14, -1.2)
    S, u, t = skin('hood', c, 1.52, .46); S.line(u - .46, .006, .7, 2.4); S.line(rc(.50, 1.48, .03, .43, u, t), .005, .5, 1.8); louvres(S, u, t, .56, .88, .10, .34); louvres(S, u, t, .93, 1.25, .10, .34); S.area(soft(-rc(1.0, 1.08, .045, .07, u, t, .005), .003), (30, 30, 28))
    S, u, t = skin('grill', c, 2 * HW, .46); louvres(S, u, t, .14, .98, .07, .38, .045)
    S, u, t = skin('chs', l, 3.20, .78); S.line(u - 1.20, .005, .35, 1.5); S.area(soft(-rc(1.62, 1.67, .64, .69, u, t, .02), .004), (40, 40, 38)); S.dirt(np.clip((.5 - t) * .55 + K.n('chs', 18) * .10, 0, .45), (96, 88, 74))
    K.paint('cw', (38, 38, 37), 2.0, .10, 60, 0, .2); S = Skin(K, 'cw'); u, t = grid('cw', 2 * XW, .86); S.area(soft(-rc(.12, 2 * XW - .12, .22, .52, u, t, .01), .004) * ((u + t) / .17 % 2 < 1) * .95, (214, 150, 30) if v != 'orange' else (206, 206, 200)); S.dirt(np.clip(K.n('cw', 16) * .08 + .06, 0, .3))
    K.paint('body', c, 2.2, .07, 95, 0, .15); K.paint('low', l, 2.1, .10, 95, 0, .2); K.paint('mast', (40, 41, 42), 2.0, .07, 75, 0, .12); K.paint('iron', (38, 38, 37), 2.2, .10, 60, 0, .2); K.paint('steel', (136, 136, 132), 2.1, .04, 130, 120); K.paint('white', (196, 194, 186), 1.9, .05, 80, 0, .3); K.paint('hub', (58, 58, 56), 2.0, .16, 55)
    K.wood('wood', (158, 130, 92), 4, 'x'); K.fill('chain', (64, 60, 54), 90, 60); K.cut(K.rgb, 'chain')[:] *= (.6 + .6 * (np.arange(600) // 6 % 2))[None, :, None]
    for k, q, g in (('rubber', (34, 34, 33), 22), ('glass', (186, 198, 206), 235), ('dark', (22, 22, 21), 15), ('lamp', (226, 226, 214), 220), ('lred', (164, 24, 18), 200), ('orange', (222, 116, 20), 200), ('seat', (46, 44, 42), 40)): K.fill(k, q, g)
    K.cut(K.alpha, 'glass')[:] = 48; K.save(alpha=True)


# ---------------------------------------------------------------- геометрія
def prism(m, rim, parts, x0, x1, ks, uv, kr, skip=()):
    """тіло з плоским обводом rim [(y, z)] проти годинникової (якщо дивитися з +x) від x0 до x1; parts - опуклі частини боків, uv(y, z) - текстура боків, kr - фарба обводу"""
    for p in parts: face(m, [(x1, *q) for q in p], (1, 0, 0), [Z.uv(ks, *uv(*q)) for q in p]); face(m, [(x0, *q) for q in p][::-1], (-1, 0, 0), [Z.uv(ks, *uv(*q)) for q in p][::-1])
    for i, (a, b) in enumerate(zip(rim, rim[1:] + rim[:1])):
        if i in skip: continue
        d = np.array(b, float) - a; L = np.linalg.norm(d); w = min((x1 - x0) / 4, 1); face(m, [(x0, *a), (x1, *a), (x1, *b), (x0, *b)][::1], (0, d[1] / L, -d[0] / L), [Z.uv(kr, 0, 0), Z.uv(kr, w, 0), Z.uv(kr, w, min(1, L)), Z.uv(kr, 0, min(1, L))])


def frame(m, P, n, r=.016): P = [np.asarray(p, float) + np.asarray(n, float) * .004 for p in P]; pipe(m, [tuple(p) for p in P + [P[0]]], r, 'rubber', 8, bend=0)


def lerp(a, b, t): return tuple(np.asarray(a, float) + (np.asarray(b, float) - a) * t)


NF = np.array([0, 1.26, .35]) / math.hypot(1.26, .35)                                         # нормаль похилого переду кабіни


def front(x, s): return (x, *lerp(CAB[0], CAB[1], s))                                          # точка лобової площини: s - частка висоти


def cab(m):
    lo = Z.LOW; uv = lambda y, z: ((y - B0) / (B1 - B0), (z - BZ) / BH)
    for s in (-1, 1):
        for n, e in ((s, 0), (-s, .025)):
            P = [(s * (CW - e), *q) for q in CAB]; U = [Z.uv('cabS', *uv(*q)) for q in CAB]; o = 1 if n > 0 else -1; face(m, P[::o], (n, 0, 0), U[::o])
        if not lo: [frame(m, [(s * CW, *q) for q in w], (s, 0, 0)) for w in WS]
        for a, b in ((CAB[0], CAB[1]), (CAB[3], CAB[2])): pipe(m, [(s * CW, *a), (s * CW, *b)], .022, 'body', 10)
    for n, e in ((1, 0), (-1, .025)):
        P = [np.array(front(x, t)) - NF * e for x, t in ((CW, 0), (-CW, 0), (-CW, 1), (CW, 1))]; U = [Z.uv('cabF', *q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))]; o = 1 if n > 0 else -1; face(m, P[::o], NF * n, U[::o])
        P = [(-CW, CAB[3][0] + e, 1.10), (CW, CAB[3][0] + e, 1.10), (CW, CAB[2][0] + e, 2.36), (-CW, CAB[2][0] + e, 2.36)]; U = [Z.uv('cabB', *q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))]; face(m, P[::o], (0, -n, 0), U[::o])
    box(m, -CW - .05, CW + .05, -1.60, -.50, 2.36, 2.42, 'body', .025); face(m, [(-CW - .03, -1.58, 2.427), (CW + .03, -1.58, 2.427), (CW + .03, -.52, 2.427), (-CW - .03, -.52, 2.427)], (0, 0, 1), [Z.uv('roof', *q) for q in ((0, 0), (0, 1), (1, 1), (1, 0))])
    face(m, [(-CW, -1.5, 1.112), (CW, -1.5, 1.112), (CW, -.24, 1.112), (-CW, -.24, 1.112)], (0, 0, 1), [Z.uv('dark', .5, .5)] * 4)
    box(m, -.26, .26, -1.40, -.92, 1.11, 1.42, 'dark', .02); box(m, -.25, .25, -1.36, -.88, 1.42, 1.54, 'seat', .04); box(m, -.24, .24, -1.46, -1.34, 1.50, 2.02, 'seat', .04)   # сидіння
    box(m, -.52, .52, -.46, -.34, 1.11, 1.52, 'dark', .02)
    if lo: return
    frame(m, [front(x, t) for x, t in ((CW - .10, .38), (-CW + .10, .38), (-CW + .10, .925), (CW - .10, .925))], NF); yb = lambda z: -1.50 - .04 * (z - 1.10) / 1.26; frame(m, [(x, yb(z), z) for x, z in ((-.46, 1.72), (.46, 1.72), (.46, 2.22), (-.46, 2.22))], (0, -1, 0))
    pipe(m, [(0, -.50, 1.20), (0, -.66, 1.62)], .022, 'dark', 10); a = np.array([0, -.36, .93]); e = np.array([0, .93, .36]); c = np.array([0, -.665, 1.64]); pipe(m, [tuple(c + .20 * (math.cos(q) * np.array([1, 0, 0]) + math.sin(q) * e)) for q in np.linspace(0, 2 * math.pi, 25)], .012, 'dark', 8, bend=0)
    for q in (.5, 2.6, 4.7): pipe(m, [tuple(c), tuple(c + .20 * (math.cos(q) * np.array([1, 0, 0]) + math.sin(q) * e))], .009, 'dark', 6)
    [box(m, x - .05, x + .05, -.50, -.47, 1.17, 1.29, 'steel', .006) for x in (-.18, .06, .22)]
    for x in (.34, .42, .50): pipe(m, [(x, -.55, 1.11), (x, -.62, 1.58)], .009, 'steel', 6); turn(m, [(0, -.022), (.018, -.012), (.022, 0), (.018, .012), (0, .022)], 'dark', (x, -.625, 1.60), n=12)
    for s in (-1, 1):                                                                         # фари, дзеркала, поручні
        b = np.array(front(s * CW, .50)); h = b + (s * .10, .06, .02); pipe(m, [tuple(b - (s * .01, .02, .02)), tuple(h - (0, .03, .02))], .014, 'mast', 8); turn(m, [(0, -.09), (.05, -.08), (.085, -.02), (.09, .02), (.085, .03)], 'mast', h, (0, 1, 0), 24); turn(m, [(.083, .022), (.05, .036), (0, .042)], 'lamp', h, (0, 1, 0), 24)
        b = np.array(front(s * CW, .74)); q = b + (s * .20, .02, .02); pipe(m, [tuple(b), tuple(q + (0, 0, .13)), tuple(q)], .010, 'mast', 8, bend=.03); box(m, q[0] - .07, q[0] + .07, q[1] - .02, q[1] + .01, q[2] - .16, q[2] + .08, 'mast', .015); face(m, [(q[0] - .06, q[1] - .0215, q[2] - .15), (q[0] + .06, q[1] - .0215, q[2] - .15), (q[0] + .06, q[1] - .0215, q[2] + .07), (q[0] - .06, q[1] - .0215, q[2] + .07)], (0, -1, 0), [Z.uv('steel', .5, .5)] * 4)
        pipe(m, [(s * (CW + .005), -.62, 1.28), (s * (CW + .05), -.62, 1.30), (s * (CW + .05), -.64, 1.54), (s * (CW + .005), -.64, 1.56)], .011, 'steel', 8, bend=.03)
    pipe(m, [front(-.30, .385), front(-.02, .62)], .006, 'dark', 6); pipe(m, [front(.10, .385), front(.38, .62)], .006, 'dark', 6)
    sheet(m, [(-.5, -.95, 2.43), (.5, -.95, 2.43), (.5, -.52, 2.49), (-.5, -.52, 2.49)], (0, -.14, 1), 'body', .012, ((0, 0), (.25, 0), (.25, 1), (0, 1)))                  # піднятий люк
    h = np.array([.40, -1.64, 2.46]); pipe(m, [(.40, -1.56, 2.36), tuple(h - (0, 0, .08))], .012, 'mast', 8); turn(m, [(0, -.07), (.05, -.06), (.08, 0), (.08, .02)], 'mast', h, (0, -1, 0), 22); turn(m, [(.078, .016), (.04, .03), (0, .034)], 'lamp', h, (0, -1, 0), 22)


def glass(m, pallet=False):
    P = [([(CW - .012, *q) for q in w], (1, 0, 0)) for w in WS] + [([(-CW + .012, *q) for q in w], (-1, 0, 0)) for w in WS]
    P.append(([tuple(np.array(front(x, t)) - NF * .012) for x, t in ((CW - .10, .38), (-CW + .10, .38), (-CW + .10, .925), (CW - .10, .925))], tuple(NF))); P.append(([(x, -1.50 - .04 * (z - 1.10) / 1.26 + .012, z) for x, z in ((-.46, 1.72), (.46, 1.72), (.46, 2.22), (-.46, 2.22))], (0, -1, 0)))
    for p, n in P:
        p = [np.asarray(q, float) for q in p]; n = np.asarray(n, float); g = np.cross(p[1] - p[0], p[2] - p[0]); p = p if g @ n > 0 else p[::-1]; U = [Z.uv('glass', *q) for q in ((.1, .1), (.9, .1), (.9, .9), (.1, .9))]; face(m, p, n, U); face(m, p[::-1], -n, U)
    for i, t in enumerate(m.tris): m.tris[i] = tuple((np.asarray(p) + (0, Y0, 0), n, u) for p, n, u in t)


def hood(m):
    lo = Z.LOW; a, b = -3.02, -1.49; S = [(HW, 1.10), (HW, 1.49)] + [(HW - .07 + .07 * math.cos(q), 1.49 + .07 * math.sin(q)) for q in np.linspace(0, math.pi / 2, 2 if lo else 6)[1:]]; u = lambda y: (b - y) / (b - a)
    for s in (-1, 1):
        for i, ((x0, z0), (x1, z1)) in enumerate(zip(S, S[1:])):
            k = 'hood' if not i else 'hoodT'; n0, n1 = ((1, 0), (1, 0)) if not i else ((x0 - HW + .07, z0 - 1.49), (x1 - HW + .07, z1 - 1.49)); f = lambda n: np.array([s * n[0], 0, n[1]]) / math.hypot(*n); w = lambda x, z: (z - 1.10) / .46 if not i else (s * x + HW) / (2 * HW)
            q = [((s * x, y, z), f(n), Z.uv(k, u(y), w(x, z))) for x, z, n, y in ((x0, z0, n0, a), (x0, z0, n0, b), (x1, z1, n1, b), (x1, z1, n1, a))]; q = q if s > 0 else q[::-1]
            for j in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, *zip(*[q[e] for e in j]))
    h = HW - .07; face(m, [(-h, a, 1.56), (h, a, 1.56), (h, b, 1.56), (-h, b, 1.56)], (0, 0, 1), [Z.uv('hoodT', u(y), (x + HW) / (2 * HW)) for x, y in ((-h, a), (h, a), (h, b), (-h, b))])
    P = [(x, z) for x, z in S] + [(-x, z) for x, z in S[::-1]]; face(m, [(x, a, z) for x, z in P], (0, -1, 0), [Z.uv('grill', (x + HW) / (2 * HW), (z - 1.10) / .46) for x, z in P])
    turn(m, [(.052, 1.55), (.055, 1.57), (.085, 1.58), (.085, 2.08), (.045, 2.12), (.040, 2.14)], 'white', (.30, -1.80, 0), n=22); pipe(m, [(.30, -1.80, 2.10), (.30, -1.80, 2.24), (.30, -1.90, 2.38)], .038, 'white', 14, bend=.08)
    if not lo: turn(m, [(.05, 0), (.05, .02), (.035, .03), (0, .03)], 'steel', (-.2, -2.75, 1.56), n=18); pipe(m, [(-.10, -3.03, 1.50), (-.10, -3.06, 1.50), (.10, -3.06, 1.50), (.10, -3.03, 1.50)], .009, 'steel', 8, bend=.01)


def dished(m, s, x, r=.49, w=.235):
    """зовнішнє колесо здвоєної пари: диск утоплений углиб, маточина з болтами"""
    a = Mesh(); tyre(a, s * x, 0, r, r, w, 'hub'); X, Y, W, H = K.reg['rubber']; u0, v0 = Z.uv('rubber', 0, 0); u1, v1 = Z.uv('rubber', 1, 1); lo, hi = np.minimum((u0, v0), (u1, v1)) - 1e-6, np.maximum((u0, v0), (u1, v1)) + 1e-6
    m.tris += [t for t in a.tris if all((lo <= np.asarray(q[2])).all() and (np.asarray(q[2]) <= hi).all() for q in t)]; q = r * .56; c = (s * x, 0, r); ax = (s, 0, 0)
    turn(m, [(0, w * .20), (.055, w * .19), (.075, w * .10), (.085, -w * .10), (.15, -w * .14), (q * .80, -w * .22), (q * .90, -w * .10), (q * .94, w * .30), (q + .004, w * .41)][::-1], 'hub', c, ax, 36, 30)
    if not Z.LOW: [pipe(m, [(s * (x - w * .16), .115 * math.cos(e), r + .115 * math.sin(e)), (s * (x - w * .02), .115 * math.cos(e), r + .115 * math.sin(e))], .012, 'steel', 6) for e in np.linspace(0, 2 * math.pi, 10, endpoint=False)]


def chassis(m):
    lo = Z.LOW; uv = lambda y, z: ((.30 - y) / 3.20, (z - .34) / .78); mid = [(-.61, .36), (-.48, 1.00), (-.48, 1.10), (-2.02, 1.10), (-2.02, .90), (-1.92, .36)]; tail = [(-2.02, .90), (-2.02, 1.10), (-2.90, 1.10), (-2.90, .90)]
    prism(m, [(-.61, .36), (-.48, 1.00), (-.48, 1.10), (-2.90, 1.10), (-2.90, .90), (-2.02, .90), (-1.92, .36)], [mid, tail], -XW, XW, 'chs', uv, 'low')
    for s in (-1, 1): a, b = sorted((s * .52, s * (XW + .06))); prism(m, [(-.48, 1.00), (.20, .985), (.27, 1.02), (.27, 1.06), (.20, 1.10), (-.48, 1.10)], [[(-.48, 1.00), (.20, .985), (.27, 1.02), (.27, 1.06), (.20, 1.10), (-.48, 1.10)]], a, b, 'low', lambda y, z: (y / 4 + .5, (z - .98) / .12), 'low')
    prism(m, [(-.48, .60), (-.04, .60), (-.04, 1.10), (-.48, 1.10)], [[(-.48, .60), (-.04, .60), (-.04, 1.10), (-.48, 1.10)]], -.52, .52, 'mast', lambda y, z: (y / 4 + .5, z - .6), 'mast')
    cw = [(-2.90, .62), (-2.90, 1.18), (-3.20, 1.18), (-3.27, 1.10), (-3.27, .40), (-3.22, .32), (-3.02, .32)]; prism(m, cw, [cw], -XW, XW, 'iron', lambda y, z: ((y + 3.3) / .9, (z - .3) / .9), 'iron', skip=(3,))
    face(m, [(-XW, -3.27, .40), (XW, -3.27, .40), (XW, -3.27, 1.10), (-XW, -3.27, 1.10)], (0, -1, 0), [Z.uv('cw', *q) for q in ((0, .08), (1, .08), (1, .92), (0, .92))])
    pipe(m, [(-1.02, 0, .49), (1.02, 0, .49)], .09, 'mast', 16); turn(m, [(.12, -.16), (.19, -.06), (.19, .06), (.12, .16)], 'mast', (0, -.02, .49), (1, 0, 0), 24); box(m, -.80, .80, -2.48, -2.36, .34, .50, 'mast', .02)
    for s in (-1, 1):
        tyre(m, s * .70, 0, .49, .49, .235, 'hub'); dished(m, s, .97)
        tyre(m, s * .84, -2.42, .43, .43, .23, 'hub')
        for y, z, w in ((-.62, .70, .28), (-.64, .41, .50)): box(m, s * (XW - .02) if s > 0 else -(XW + .13), s * (XW + .13) if s > 0 else -(XW - .02), y - w, y, z, z + .022, 'low', .006); pipe(m, [(s * XW, y - w * .5, z - .10), (s * (XW + .10), y - w * .5, z)], .010, 'low', 6)
        box(m, s * .88 - .07, s * .88 + .07, .10, .18, 1.10, 1.20, 'mast', .01); box(m, s * .88 - .06, s * .88 + .06, .178, .195, 1.115, 1.185, 'orange', .008); box(m, s * .80 - .07, s * .80 + .07, -3.285, -3.268, .98, 1.05, 'lred', .006)
    if lo: return
    turn(m, [(.05, 0), (.05, .08), (.03, .12), (0, .12)], 'steel', (0, -3.27, .62), (0, -1, 0), 18)
    for x in (-.5, .5): pipe(m, [(x, -3.19, 1.17), (x, -3.19, 1.24), (x + .12, -3.19, 1.24), (x + .12, -3.19, 1.17)], .013, 'steel', 8, bend=.03)


def mast(m):
    """вантажопідіймач: рами, гідроциліндр, ланцюги, каретка, вила"""
    lo = Z.LOW
    for s in (-1, 1):
        for a, b, y0, y1, z0, z1 in ((.40, .425, .08, .31, .20, 2.70), (.31, .40, .08, .115, .20, 2.70), (.31, .40, .275, .31, .20, 2.70), (.285, .305, .10, .29, .24, 2.66), (.20, .285, .10, .135, .24, 2.66), (.20, .285, .255, .29, .24, 2.66)): box(m, *sorted((s * a, s * b)), y0, y1, z0, z1, 'mast', .006)
        box(m, *sorted((s * .06, s * .10)), .262, .277, .58, 2.46, 'chain', .003); box(m, *sorted((s * .05, s * .11)), .255, .335, .50, .60, 'mast', .006); box(m, *sorted((s * .40, s * .50)), .06, .12, .80, 1.02, 'mast', .015); pipe(m, [(s * .46, .08, .90), (s * .46, -.30, .86)], .032, 'steel', 12); pipe(m, [(s * .46, -.18, .873), (s * .46, -.55, .835)], .050, 'mast', 14)
    for z, y0, y1 in ((2.56, .02, .08), (1.42, .02, .08), (.24, .06, .31)): box(m, -.425, .425, y0, y1, z - .05, z + .07, 'mast', .012)
    box(m, -.30, .30, .12, .27, 2.50, 2.60, 'mast', .02); turn(m, [(.060, .24), (.060, 1.60), (.066, 1.61), (.066, 1.68), (.040, 1.70), (.040, 2.50)], 'steel', (0, .195, 0), n=22)
    for s in (-1, 1): turn(m, [(.05, -.02), (.075, -.02), (.06, -.008), (.06, .008), (.075, .02), (.05, .02)], 'steel', (s * .08, .195, 2.46), (1, 0, 0), 22)
    for z in (.40, .98): box(m, -.56, .56, .325, .375, z, z + .12, 'mast', .012)
    for s in (-1, 1):
        box(m, *sorted((s * .14, s * .20)), .30, .335, .32, 1.18, 'mast', .008); box(m, *sorted((s * .515, s * .56)), .33, .37, .40, 1.10, 'mast', .008); x = s * .36; box(m, x - .065, x + .065, .375, .425, .07, 1.16, 'mast', .010)
        p = [(.375, .06), (1.56, .075), (1.58, .085), (1.56, .095), (.425, .115), (.375, .115)]; prism(m, p, [p], x - .065, x + .065, 'steel', lambda y, z: (y / 2, (z - .06) / .06), 'steel')
        if not lo: box(m, x - .045, x + .045, .37, .40, 1.08, 1.20, 'mast', .01)
    if lo: return
    for k in range(2): pipe(m, [(.16 + .04 * k, .06, .55), (.16 + .04 * k, .03, 1.2), (.16 + .04 * k, .05, 2.30), (.14 + .03 * k, .12, 2.42)], .012, 'dark', 8, bend=.08)
    pipe(m, [(0, .25, .30), (.10, .05, .34), (.16, .06, .55)], .014, 'dark', 8, bend=.05)


def forklift(m):
    a = Mesh(); cab(a); hood(a); chassis(a); mast(a); m.tris += [tuple((np.asarray(p) + (0, Y0, 0), n, u) for p, n, u in t) for t in a.tris]


def pallet(m, at=(0, 0, 0), yaw=0.):
    """піддон 1,2 x 0,8 x 0,145 м: настил, поперечини, колодки, полоззя"""
    a = Mesh(); r = np.random.default_rng(int(abs(at[2]) * 1000) + 3); d = lambda: r.uniform(-.006, .006)
    for x, w in ((-.350, .10), (-.185, .10), (0, .145), (.185, .10), (.350, .10)): e = d(); box(a, x - w / 2, x + w / 2, -.60 + e, .60 + e, .123, .145, 'wood', .003)
    for y in (-.5275, 0, .5275):
        box(a, -.40, .40, y - .0725, y + .0725, .101, .123, 'wood', .003)
        if not Z.LOW: [box(a, x - w / 2, x + w / 2, y - .0725, y + .0725, .022, .101, 'wood', .003) for x, w in ((-.35, .10), (0, .145), (.35, .10))]
    for x, w in ((-.35, .10), (0, .145), (.35, .10)): box(a, x - w / 2, x + w / 2, -.60, .60, 0, .022 if not Z.LOW else .101, 'wood', .003)
    c, s = math.cos(yaw), math.sin(yaw); R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); m.tris += [tuple((R @ np.asarray(p) + at, R @ np.asarray(n), u) for p, n, u in t) for t in a.tris]


def stack(m, n=8):
    r = np.random.default_rng(8)
    for k in range(n): pallet(m, (r.uniform(-.025, .025), r.uniform(-.03, .03), k * .146), r.uniform(-.035, .035))


def main():
    K.bind()
    for v in PAL: textures(v); K.export('vehicles/forklift_lviv_' + v, forklift, ((False, 0, 120), (True, 120, 1200)), glass=glass)
    K.name = 'forklift_yellow'; K.export('ground_equipment/pallet_wood', pallet, ((False, 0, 60), (True, 60, 400))); K.export('ground_equipment/pallet_stack', stack, ((False, 0, 60), (True, 60, 600)))


if __name__ == '__main__': main()
