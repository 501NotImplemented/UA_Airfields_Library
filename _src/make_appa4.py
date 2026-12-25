"""Перонний автопоїзд АППА-4 (vehicles/appa4_*) і аеропортові багажні візки (ground_equipment/baggage_trolley_*).

АППА-4: сідловий тягач ЗІЛ-130В1 (база 3,3 м; кабіна з make_skp11.py) і пасажирський напівпричіп. Форма, вікна, двері й колеса - за фото
Wikimedia Commons, категорія APPA-4: BusonOdessaAirport, KrasAir FuelTruck And Bus, Passenger bus at Khudjand Airport, Vorfeldbus "Appa 4".
Візки - за KrasAir FuelTruck And Bus. Масштаб знято за колісною базою тягача й висотою кабіни.
Припущення: креслень немає, похибка до 10 %; лівий борт на фото не видно, він зроблений з вікнами без дверей. Написів і номерів немає.
Осі: x праворуч, y вперед, z вгору. Запуск: python make_appa4.py [тека виводу]"""
import math
import os
import tempfile

import numpy as np
from PIL import Image

import make_skp11 as Z

BASE = (dict(Z.REG), Z.W, Z.H)                                                                # атлас ЗІЛ-130 до того, як інші модулі підставлять свій
from airframe import Skin, sdf, soft
from asset_kit import Kit, Mesh, face, moved, sheet, turn, wall
from library_paths import SRC, texture_path
from make_stand_equipment import box, pipe

KEEP = {k: v for k, v in BASE[0].items() if k not in ('kside', 'krear', 'kfront', 'roof', 'turret')}
REG = {**KEEP, 'rear': (0, 0, 500, 396), 'front': (500, 0, 500, 396), 'inside': (1000, 0, 1048, 396), 'plate': (0, 404, 250, 300), 'deck': (0, 710, 250, 300), 'broof': (1288, 660, 760, 176),
       **{'bag%d' % i: (1288 + i % 3 * 252, 842 + i // 3 * 90, 248, 86) for i in range(6)}, 'side': (0, 1028, 2048, 474), 'sideL': (0, 1506, 2048, 474), 'camo': (0, 1984, 2048, 60)}
K = Kit('appa4', REG, 2048, 2048, ('camo',), 4)
PAL = {'yellow': dict(body=(224, 148, 14), cab=(228, 152, 16), door=(214, 212, 200), wave=None, roof=(198, 140, 40), rim=(196, 196, 188)),
       'white': dict(body=(214, 216, 212), cab=(40, 112, 176), door=(206, 208, 204), wave=(30, 66, 132), roof=(186, 188, 184), rim=(188, 188, 182))}
DY = -1.45                                                                                    # центр автопоїзда
AXF, AXR = Z.AXF, Z.AXF - 3.30
Y0, L, LOWL, X = -5.20, 9.15, 7.40, 1.25                                                      # напівпричіп: зад, довжина, довжина низької частини, півширина
ZB, ZT, ZU, ZF = .32, 2.72, 1.34, .42                                                         # низ, карниз, низ верхньої частини, підлога
WIN = [(1.50, 2.85), (2.97, 4.32), (4.44, 5.79)]; UP = [(7.64, 8.28), (8.40, 9.04)]; DOORS = [(.10, 1.36), (5.92, 7.18)]; WZ = (1.54, 2.49); WX = 2.15


def rr(a, b, c, d, u, v, r): return sdf([(a, c), (b, c), (b, d), (a, d)], u, v, r)


# ---------------------------------------------------------------- текстура
def panel(k, w_m, h_m, c, flip=False, strips=()):
    K.paint(k, c, 2.7, .015, 105, 0, .10); K.cut(K.alpha, k)[:] = 255; K.cut(K.rel, k)[:] = 0; S = Skin(K, k); w, h = REG[k][2:]
    u, v = np.meshgrid((np.arange(w) + .5) / w * w_m, ZB + h_m - (np.arange(h) + .5) / h * h_m); return S, (w_m - u if flip else u), v


def cutout(S, q, rim=(34, 34, 33)):
    """проріз із гумовим ущільненням: q - відстань до краю отвору"""
    S.area(soft(.028 - q, .006), rim, 35); S.rel[:] += soft(.028 - q, .006) * 1.4; S.al[q < 0] = 0


def skin_side(k, P, doors):
    S, u, v = panel(k, L, ZT - ZB, P['body'], k == 'sideL')
    if P['wave']:                                                                             # синя хвиля знизу, як у Худжанді, без напису
        e = np.interp(u, [0, 1.2, 2.6, 4.2, 5.8, 7.4], [1.42, 1.12, .82, .64, .54, .50]); S.area(soft(e - v, .01) * (u < LOWL), P['wave'], 110)
        S.area(soft(.035 - np.abs(v - 1.46), .006) * (u > 1.3), P['wave'], 110)
    for q in (1.43, 2.91, 4.38, 5.86): S.line((u - q) + 10 * (v > 1.5), .005, .3, 1.4); S.rivets((u - q - .03) + 10 * (v > 1.5), v, .10, .007, .18); S.rivets((u - q + .03) + 10 * (v > 1.5), v, .10, .007, .18)
    S.line(v - 1.50, .006, .35, 1.8); S.rivets(v - 1.475, u, .10, .007, .18); S.rivets(v - 2.64, u, .10, .007, .18); S.line(v - 2.60, .006, .3, 1.5); S.rivets(v - .36, u, .10, .007, .18); S.line(u - 7.40, .006, .35, 1.6); S.rivets(v - 1.38, u, .10, .007, .18, u > LOWL)
    for a, b in DOORS:
        if not doors: continue
        q = rr(a, b, .35, 2.56, u, v, .04); S.area(soft(-q, .006), P['door'], 100); S.line(q, .012, .8, 3); m = (a + b) / 2
        for s in (a + (b - a) * .25, m, a + (b - a) * .75): S.line(np.where(q < 0, u - s, 9), .011 if s == m else .007, .85, 2.6)
        for i in range(4): c0 = a + (b - a) * (i + .5) / 4; cutout(S, rr(c0 - .105, c0 + .105, 1.30, 2.44, u, v, .05))
        S.area(soft(.02 - np.abs(v - .40), .006) * (q < 0), (70, 70, 68), 60)
    for a, b in (WIN + UP + ([] if doors else [(.14, 1.36), (5.92, 7.18)])): cutout(S, rr(a, b, *WZ, u, v, .11))
    arch = sdf([(WX - .62, ZB - .3), (WX + .62, ZB - .3), (WX + .62, .70), (WX + .38, 1.05), (WX - .38, 1.05), (WX - .62, .70)], u, v); S.area(soft(.035 - arch, .006), (46, 46, 44), 50); S.rel[:] += soft(.035 - arch, .006) * 1.4; S.al[arch < 0] = 0
    S.al[(u > LOWL) & (v < ZU)] = 0
    for a, b in WIN + UP: S.area(np.clip(soft(.015 - np.abs(np.minimum(abs(u - a), abs(u - b)) - .05), .05) * np.clip(1 - (WZ[0] - v) * 1.6, 0, 1) * (v < WZ[0]) * .30, 0, .3), (112, 92, 62))   # патьоки під кутами вікон
    S.dirt(np.clip((.85 - v) * .75 + K.n(k, 40, 12) * .05, 0, .42), (122, 110, 90)); S.dirt(np.clip(.55 - np.abs(arch), 0, 1) * .5 * np.clip(K.n(k, 5) * .4 + .8, 0, 1), (112, 100, 82))


def skin_end(k, P):
    S, u, v = panel(k, 2 * X, ZT - ZB, P['body']); cut = [(.20, 1.17), (1.33, 2.30)]
    if P['wave']: S.area(soft((1.42 if k == 'rear' else .5) - v, .01), P['wave'], 110)
    S.line(v - 1.50, .006, .35, 1.8); S.rivets(v - 1.475, u, .10, .007, .18); S.line(u - X, .006, .35, 1.6); S.rivets(u - X - .03, v, .10, .007, .18); S.rivets(v - 2.64, u, .10, .007, .18)
    for a, b in cut: cutout(S, rr(a, b, *WZ, u, v, .11))
    if k == 'front': S.al[v < ZU] = 0
    S.dirt(np.clip((1.1 - v) * .55 + K.n(k, 40, 12) * .05, 0, .45), (122, 110, 90))


def skin_inside():
    S, u, v = panel('inside', L, ZT - ZB, (176, 178, 168))
    for q in (1.43, 2.91, 4.38, 5.86, 7.4): S.line(u - q, .012, .35, 1.6)
    S.line(v - 1.45, .012, .4, 1.8); S.dirt(np.clip((.8 - v) * .5, 0, .3))


def plaid(k, a, b):
    _, _, w, h = REG[k]; x, y = np.meshgrid(np.arange(w), np.arange(h)); K.fill(k, (206, 206, 200), 60)
    for p, c, t in ((20, a, 8), (20, b, 2)): K.blend(k, ((x % p < t) * .45 + (y % p < t) * .45), c)


def textures(name):
    P = PAL[name]; K.name, K.nml = 'appa4_' + name, 'appa4'; K.rel[:] = 0; K.alpha[:] = 255
    Z.PAL['tmp'] = {'cab': P['cab'], 'ends': P['cab'], 'roof': P['cab'], 'b': P['cab'], 'rim': P['rim']}; real, reg = Z.texture_path, (Z.REG, Z.W, Z.H); tmp = os.path.join(tempfile.gettempdir(), 'appa4_cab.png')
    Z.texture_path, (Z.REG, Z.W, Z.H) = (lambda n: tmp), BASE
    try: Z.textures('tmp')
    finally: Z.texture_path, (Z.REG, Z.W, Z.H) = real, reg
    src = np.asarray(Image.open(tmp).convert('RGBA')).astype(float); os.remove(tmp)
    for k in KEEP: x, y, w, h = REG[k]; K.cut(K.rgb, k)[:] = src[y:y + h, x:x + w, :3]; K.cut(K.alpha, k)[:] = src[y:y + h, x:x + w, 3]
    skin_side('side', P, True); skin_side('sideL', P, False); skin_end('rear', P); skin_end('front', P); skin_inside()
    K.paint('broof', P['roof'], 2.2, .16, 60, 0, .1); K.lines('broof', np.arange(1, 8) / 8, (.5,), 2, .75, 1.5, 12)
    K.paint('plate', (70, 72, 70), 1.9, .2, 70, 60); K.paint('deck', (128, 132, 130), 1.5, .2, 60, 30); K.lines('deck', (.25, .5, .75), (), 2, .7, 1.5)
    K.paint('camo', (148, 152, 152), 2.0, .10, 90, 30, .1)
    plaid('bag0', (44, 70, 150), (190, 40, 40)); plaid('bag1', (170, 40, 46), (40, 50, 120)); K.fill('bag2', (34, 34, 36), 45); K.fill('bag3', (104, 66, 40), 90); K.fill('bag4', (62, 82, 96), 50); K.fill('bag5', (196, 192, 178), 30)
    for k in ('bag2', 'bag3', 'bag4'):
        K.lines(k, (.08, .92), (.12, .88), 2, .6, 1.5); x, y, w, h = REG[k]; K.lines(k, (.35, .65), (), 4, .75, 1.2)
    for i in range(6): K.cut(K.rel, 'bag%d' % i)[:] += K.n('bag%d' % i, 12, 6) * .9
    K.save(1, alpha=True)
    if name == 'yellow':                                                                      # рельєф кабіни, шин і фар спільний зі СКП-11
        p = texture_path('appa4_NML.png'); a = np.asarray(Image.open(p)).copy(); n = np.asarray(Image.open(os.path.join(SRC, '..', 'textures', 'skp11_NML.png')).convert('RGBA'))
        for k in KEEP: x, y, w, h = REG[k]; a[y:y + h, x:x + w] = n[y:y + h, x:x + w]
        Image.fromarray(a, 'RGBA').resize((1024, 1024), Image.BOX).save(p, optimize=True)


# ---------------------------------------------------------------- тягач
def tractor(m):
    lo = Z.LOW; seg = 6 if lo else 24
    for s in (-1, 1): Z.wheel(m, s * Z.TF, AXF, False, seg); Z.wheel(m, s * Z.TR, AXR, True, seg)
    for s in (-1, 1): Z.boxr(m, s * .43 - .04, s * .43 + .04, 2.40, 7.55, .78, 1.0, 'chassis', .008)
    for y in (2.5, 4.4, 5.6, 7.4): Z.boxr(m, -.43, .43, y - .04, y + .04, .82, .96, 'chassis', .006)
    for y in (AXF, AXR):
        Z.tube(m, (-.80, y, Z.WR), (.80, y, Z.WR), .07 if y == AXR else .05, 'chassis', 10)
        if y == AXR: Z.revolve(m, [(0, -.18), (.2, -.14), (.24, 0), (.2, .14), (0, .18)], (0, y, Z.WR), (0, 1, 0), Z.flat('chassis'), 12, caps=False)
        for s in (-1, 1):
            for k in range(1 if lo else 4): Z.boxr(m, s * .43 - .04, s * .43 + .04, y - .65 + k * .08, y + .65 - k * .08, Z.WR + .20 - k * .03, Z.WR + .225 - k * .03, 'chassis', .004)
    Z.tube(m, (0, AXR + .2, .52), (0, 5.2, .72), .045, 'chassis', 10)                          # кардан
    Z.revolve(m, [(0, 0), (.22, .02), (.24, .1), (.24, .74), (.22, .82), (0, .84)], (-.78, 4.02, .78), (0, 1, 0), Z.flat('tank'), 16, caps=False)
    Z.boxr(m, .55, 1.0, 4.05, 4.65, .58, .98, 'chassis', .02)
    Z.revolve(m, [(0, 0), (.13, .02), (.15, .06), (.15, .60), (.13, .64), (0, .66)], (.62, 3.98, .55), (0, 1, 0), Z.flat('chassis'), 14, caps=False)     # ресивер
    a = np.linspace(-.15, math.pi + .15, 5 if lo else 15); R = .60                             # крила задніх коліс
    for s in (-1, 1):
        for p, q in zip(a, a[1:]):
            f = lambda t, x: (s * x, AXR + R * math.cos(t), Z.WR + .03 + R * math.sin(t)); sheet(m, [f(p, .58), f(p, 1.20), f(q, 1.20), f(q, .58)], (0, math.cos((p + q) / 2), math.sin((p + q) / 2)), 'black', .012)
            if not lo: sheet(m, [f(p, 1.20), tuple(np.array(f(p, 1.20)) - (0, .05 * math.cos(p), .05 * math.sin(p))), tuple(np.array(f(q, 1.20)) - (0, .05 * math.cos(q), .05 * math.sin(q))), f(q, 1.20)], (s, 0, 0), 'black', .01)
        for d in (-.4, .4): Z.tube(m, (s * .45, AXR + d, .92), (s * .95, AXR + d, .96), .02, 'chassis', 6)
    turn(m, [(0, 1.02), (.46, 1.02), (.50, 1.05), (.50, 1.16), (.46, 1.19), (0, 1.19)], 'plate', (0, AXR, 0), n=32)      # сідло
    for s in (-1, 1): Z.boxr(m, s * .34 - .05, s * .34 + .05, AXR - .35, AXR + .35, .98, 1.08, 'chassis', .01)
    sheet(m, [(-.42, 3.95, 1.005), (.42, 3.95, 1.005), (.42, 4.62, 1.005), (-.42, 4.62, 1.005)], (0, 0, 1), 'plate', .01)
    Z.cab(m, seg, 'cab')
    turn(m, [(.10, 0), (.10, .04), (.075, .05), (.07, .16), (.05, .19), (0, .20)], 'amber', (0, 5.35, 2.32 if not lo else 2.30), n=20)               # маячок


# ---------------------------------------------------------------- напівпричіп
def roof_prof(n):
    a = np.linspace(0, math.pi / 2, n); R = .13; e = [(X - R + R * math.cos(t), ZT - R + R * math.sin(t)) for t in a]; c = [(x, ZT + .05 * (1 - (x / (X - R)) ** 2)) for x in np.linspace(X - R, -(X - R), 2 * n + 1)[1:-1]]
    return e + c + [(-x, z) for x, z in e[::-1]]


def shell(m, g):
    lo = Z.LOW; y1 = Y0 + L; H = ZT - ZB; hs = H - .13; inn = X - .045
    for s, k in ((1, 'side'), (-1, 'sideL')):                                                 # борти: вікна, двері й арки вирізано прозорістю текстури
        x = s * X; U = [Z.uv(k, a, b) for a, b in ((0, 0), (1, 0), (1, hs / H), (0, hs / H))]; P = [(x, Y0, ZB), (x, y1, ZB), (x, y1, ZB + hs), (x, Y0, ZB + hs)]
        if s < 0: U = [Z.uv(k, 1 - a, b) for a, b in ((0, 0), (1, 0), (1, hs / H), (0, hs / H))]
        face(m, P, (s, 0, 0), U)
        x = s * inn; U = [Z.uv(k, a if s > 0 else 1 - a, b) for a, b in ((0, 0), (1, 0), (1, hs / H), (0, hs / H))]
        if lo: face(m, [(x, *p[1:]) for p in P], (-s, 0, 0), U)
        else:
            W = WIN + UP + ([] if s > 0 else [(.14, 1.36), (5.92, 7.18)]); ho = [(a, b, *(q - ZB for q in WZ)) for a, b in W]
            if s > 0: ho += [(a + .02, b - .02, 1.30 - ZB, 2.44 - ZB) for a, b in DOORS]
            ho += [(LOWL, L, 0, ZU - ZB), (WX - .62, WX + .62, 0, .78)]
            wall(m, (x, Y0, ZB), (0, 1, 0), L, hs, 'inside', (L, H), ho, n=(-s, 0, 0))
            for a, b in W:                                                                    # відкоси вікон по заокругленому контуру, рама зі стійкою й поперечиною
                c0, c1, r = (a + b) / 2, sum(WZ) / 2, .11; w, h = (b - a) / 2, (WZ[1] - WZ[0]) / 2; ring = []
                for q, (i, j) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))): ring += [(c0 + i * (w - r) + r * math.cos(q * math.pi / 2 + t), c1 + j * (h - r) + r * math.sin(q * math.pi / 2 + t)) for t in np.linspace(0, math.pi / 2, 5)]
                for (p, q), (u, v) in zip(ring, ring[1:] + ring[:1]):
                    n = np.array([0, c0 - (p + u) / 2, c1 - (q + v) / 2]); face(m, [(s * X, Y0 + p, q), (x - s * .006, Y0 + p, q), (x - s * .006, Y0 + u, v), (s * X, Y0 + u, v)], n / np.linalg.norm(n), [Z.uv('black', .5, .5)] * 4)
                pipe(m, [(s * (X - .022), Y0 + a, 2.02), (s * (X - .022), Y0 + b, 2.02)], .014, 'camo', 6)
                if w > .5: pipe(m, [(s * (X - .022), Y0 + c0, 2.02), (s * (X - .022), Y0 + c0, WZ[1])], .012, 'camo', 6)
                pipe(m, [(s * (inn - .05), Y0 + a - .03, 1.72), (s * (inn - .05), Y0 + b + .03, 1.72)], .014, 'camo', 6)
        G = [(a, b, *WZ) for a, b in WIN + UP + ([] if s > 0 else [(.14, 1.36), (5.92, 7.18)])] + ([(a, b, 1.28, 2.46) for a, b in DOORS] if s > 0 else [])
        for a, b, c, d in G:
            for e, t in ((s, .020), (-s, .024)): face(g, [(s * (X - t), Y0 + a, c), (s * (X - t), Y0 + b, c), (s * (X - t), Y0 + b, d), (s * (X - t), Y0 + a, d)], (e, 0, 0), [Z.uv('glass', *q) for q in ((.1, .1), (.9, .1), (.9, .9), (.1, .9))])
    for s, y, k in ((-1, Y0, 'rear'), (1, y1, 'front')):                                      # торці
        U = [Z.uv(k, a, b) for a, b in ((0, 0), (1, 0), (1, hs / H), (0, hs / H))]; face(m, [(s * X, y, ZB), (-s * X, y, ZB), (-s * X, y, ZB + hs), (s * X, y, ZB + hs)], (0, s, 0), U)
        yi = y - s * .045; face(m, [(s * X, yi, ZB), (-s * X, yi, ZB), (-s * X, yi, ZB + hs), (s * X, yi, ZB + hs)], (0, -s, 0), U)
        for a in (.20, 1.33):
            for e, t in ((s, .020), (-s, .024)): face(g, [(-X + a, y - s * t, WZ[0]), (-X + a + .97, y - s * t, WZ[0]), (-X + a + .97, y - s * t, WZ[1]), (-X + a, y - s * t, WZ[1])], (0, e, 0), [Z.uv('glass', *q) for q in ((.1, .1), (.9, .1), (.9, .9), (.1, .9))])
            if not lo: pipe(m, [(-X + a, y - s * .022, 2.02), (-X + a + .97, y - s * .022, 2.02)], .014, 'camo', 6)
    pr = roof_prof(2 if lo else 6); pr = np.array(pr); t = np.gradient(pr, axis=0); N = np.stack([-t[:, 1] * -1, -t[:, 0]], 1); N /= np.linalg.norm(N, axis=1)[:, None]; cs = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]); cs /= cs[-1]
    for i in range(len(pr) - 1):
        (xa, za), (xb, zb) = pr[i], pr[i + 1]; n = [(N[i][0], 0, N[i][1]), (N[i + 1][0], 0, N[i + 1][1])]; q = [(xa, Y0, za), (xa, y1, za), (xb, y1, zb), (xb, Y0, zb)]; U = [Z.uv('broof', *e) for e in ((0, cs[i]), (1, cs[i]), (1, cs[i + 1]), (0, cs[i + 1]))]
        for j in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [q[e] for e in j], [n[(0, 0, 1, 1)[e]] for e in j], [U[e] for e in j])
    zc = ZT - .13
    for s, y, k in ((-1, Y0, 'rear'), (1, y1, 'front')): face(m, [(x, y, z) for x, z in (pr if s > 0 else pr[::-1])][::1], (0, s, 0), [Z.uv(k, min(max(.5 + (x if s < 0 else -x) / (2 * X), 0), 1), min((z - ZB) / H, 1)) for x, z in (pr if s > 0 else pr[::-1])])
    face(m, [(-X + .02, Y0 + .02, zc), (-X + .02, y1 - .02, zc), (X - .02, y1 - .02, zc), (X - .02, Y0 + .02, zc)], (0, 0, -1), [Z.uv('inside', .6 + .1 * a, .70 + .02 * b) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))])
    ys = Y0 + LOWL; I = lambda q: [Z.uv('plate', *e) for e in q]; sq = ((0, 0), (1, 0), (1, 1), (0, 1))
    for z, n in ((ZF, 1), (ZB, -1)):                                                          # підлога й днище з вирізами під колеса
        for w, p, q in ((X, 0, WX - .64), (.72, WX - .64, WX + .64), (X, WX + .64, LOWL)): face(m, [(-w, Y0 + p, z), (w, Y0 + p, z), (w, Y0 + q, z), (-w, Y0 + q, z)], (0, 0, n), [Z.uv('plate', .5 + i * w / X / 2, j / LOWL) for i, j in ((-1, p), (1, p), (1, q), (-1, q))])
    face(m, [(-X, ys, ZU + .08), (X, ys, ZU + .08), (X, y1, ZU + .08), (-X, y1, ZU + .08)], (0, 0, 1), I(sq)); face(m, [(-X, ys, ZU), (X, ys, ZU), (X, y1, ZU), (-X, y1, ZU)], (0, 0, -1), I(sq))
    face(m, [(-X, ys, ZB), (X, ys, ZB), (X, ys, ZU), (-X, ys, ZU)], (0, 1, 0), I(sq)); face(m, [(-X, ys - .03, ZB), (X, ys - .03, ZB), (X, ys - .03, ZU + .08), (-X, ys - .03, ZU + .08)], (0, -1, 0), [Z.uv('inside', .5 + a * .2, .05 + .35 * b) for a, b in sq])
    for s in (-1, 1):                                                                         # арки коліс
        a, b, i = Y0 + WX - .64, Y0 + WX + .64, s * .72
        for P, n in (([(i, a, ZB), (i, b, ZB), (i, b, 1.12), (i, a, 1.12)], (s, 0, 0)), ([(i, a, 1.11), (i, b, 1.11), (s * X, b, 1.11), (s * X, a, 1.11)], (0, 0, -1)), ([(i, a, ZB), (s * X, a, ZB), (s * X, a, 1.12), (i, a, 1.12)], (0, 1, 0)), ([(i, b, ZB), (s * X, b, ZB), (s * X, b, 1.12), (i, b, 1.12)], (0, -1, 0))): face(m, P, n, [Z.uv('black', *e) for e in sq])
        box(m, min(i - s * .02, s * (X - .05)), max(i - s * .02, s * (X - .05)), a - .02, b + .02, 1.13, 1.16, 'camo', .004); box(m, min(i, i - s * .03), max(i, i - s * .03), a - .02, b + .02, ZF, 1.16, 'camo', .004)


def trailer(m, g):
    lo = Z.LOW; shell(m, g); y1 = Y0 + L; yw = Y0 + WX
    for s in (-1, 1): Z.wheel(m, s * (X - .16), yw, False, 6 if lo else 24)
    Z.tube(m, (-1, yw, Z.WR), (1, yw, Z.WR), .06, 'chassis', 10)
    for s in (-1, 1):
        pipe(m, [(s * (X + .006), Y0, ZT - .13), (s * (X + .006), y1, ZT - .13)], .014, 'camo', 6); box(m, s * X - .012, s * X + .012, Y0, Y0 + WX - .62, ZB - .03, ZB + .02, 'black', .004); box(m, s * X - .012, s * X + .012, Y0 + WX + .62, Y0 + LOWL, ZB - .03, ZB + .02, 'black', .004); box(m, s * X - .012, s * X + .012, Y0 + LOWL, y1, ZU - .02, ZU + .03, 'black', .004)
        Z.boxr(m, s * .45 - .05, s * .45 + .05, Y0 + LOWL, y1 - .1, ZU - .13, ZU, 'chassis', .01)                         # балки над сідлом
        x = s * .95; box(m, x - .05, x + .05, Y0 + LOWL + .06, Y0 + LOWL + .16, .45, ZU, 'black', .008); box(m, x - .12, x + .12, Y0 + LOWL + .0, Y0 + LOWL + .22, .42, .45, 'black', .006)            # опорні стійки
    Z.tube(m, (0, AXR, 1.17), (0, AXR, ZU), .20, 'chassis', 16); box(m, -.55, .55, AXR - .4, AXR + .4, ZU - .12, ZU - .01, 'black', .01)
    box(m, -X + .02, X - .02, Y0 - .07, Y0, .36, .50, 'black', .02)
    for s in (-1, 1):
        for q, c in ((1.10, 'red'), (.93, 'amber')): turn(m, [(.062, 0), (.062, .012), (.05, .022), (0, .026)], c, (s * q, Y0, .66), (0, -1, 0), 16)
        box(m, s * 1.08 - .04, s * 1.08 + .04, Y0 - .025, Y0, 2.60, 2.64, 'red', .006); box(m, s * 1.08 - .04, s * 1.08 + .04, y1, y1 + .02, 2.60, 2.64, 'amber', .006)
        if not lo:
            for y in (Y0 + 3.6, Y0 + 5.4): box(m, s * X, s * (X + .015), y - .045, y + .045, .56, .60, 'amber', .004)
    for y in (Y0 + 2.2, Y0 + 5.2): box(m, -.38, .38, y - .30, y + .30, ZT + .03, ZT + .10, 'broof', .03)                 # люки в даху
    if lo: return
    for s in (-1, 1):                                                                         # поручні й стійки в салоні
        pipe(m, [(s * .62, Y0 + .35, 2.28), (s * .62, y1 - .35, 2.28)], .016, 'camo', 8)
        for y in (.75, 2.2, 3.65, 5.1, 6.5): pipe(m, [(s * .62, Y0 + y, ZF), (s * .62, Y0 + y, ZT - .13)], .017, 'camo', 8)
        for y in (7.7, 8.8): pipe(m, [(s * .62, Y0 + y, ZU + .08), (s * .62, Y0 + y, ZT - .13)], .017, 'camo', 8)
    pipe(m, [(-.62, Y0 + LOWL - .10, ZF), (-.62, Y0 + LOWL - .10, 1.95), (.62, Y0 + LOWL - .10, 1.95), (.62, Y0 + LOWL - .10, ZF)], .018, 'camo', 8)
    for i, c in enumerate(('black', 'red', 'steel')): pipe(m, [(-.25 + i * .25, 5.00, 1.38), (-.25 + i * .25, 4.45, 1.08), (-.25 + i * .25, 3.96, 1.28)], .014, c, 8, bend=.16)                          # шланги гальм


def appa(m, g): m.glass = Mesh(); tractor(m); trailer(m, g); g.tris += m.glass.tris


# ---------------------------------------------------------------- багажні візки
def bag(m, size, at, yaw, tile, seed=0, soft_=4.):
    """м'яка валіза чи сумка: суперʼеліпсоїд із вм'ятинами"""
    rng = np.random.default_rng(seed); nu, nv = (6, 3) if Z.LOW else (20, 10); e = 2 / soft_; a, b, c = (np.array(size) / 2).tolist(); p = lambda q, k: math.copysign(abs(q) ** k, q); ph = rng.uniform(0, 6, 3); out = Mesh()
    def V(i, j):
        t, f = 2 * math.pi * (i % nu + (.5 if Z.LOW else 0)) / nu, -math.pi / 2 + math.pi * j / nv; ct, st, cf, sf = math.cos(t), math.sin(t), math.cos(f), math.sin(f); d = np.array([p(cf, e) * p(ct, e), p(cf, e) * p(st, e), p(sf, e)])
        w = 1 + .035 * math.sin(3 * d[0] + ph[0]) * math.sin(4 * d[1] + ph[1]); n = np.array([p(cf, 2 - e) * p(ct, 2 - e) / a, p(cf, 2 - e) * p(st, 2 - e) / b, p(sf, 2 - e) / c]); return d * (a, b, c) * w, n / max(np.linalg.norm(n), 1e-9)
    for i in range(nu):
        for j in range(nv):
            Q = [V(i, j), V(i + 1, j), V(i + 1, j + 1), V(i, j + 1)]; M = sum(q[1] for q in Q); k = int(np.argmax(np.abs(M))); ax = [x for x in (0, 1, 2) if x != k]; s = (a, b, c)
            U = [Z.uv('bag%d' % tile, *(min(max(.5 + q[0][x] / (2.2 * s[x]), .01), .99) for x in ax)) for q in Q]
            for t in ((0, 1, 2), (0, 2, 3)):
                A = [Q[x][0] for x in t]
                if np.linalg.norm(np.cross(A[1] - A[0], A[2] - A[0])) > 1e-8: Z.add_tri(out, A, [Q[x][1] for x in t], [U[x] for x in t])
    if not Z.LOW and tile != 5:
        for s in (-1, 1): pipe(out, [(-.13, s * b * .35, c * .93), (-.10, s * b * .30, c + .07), (.10, s * b * .30, c + .07), (.13, s * b * .35, c * .93)], .010, 'black', 6, bend=.05)
    m.tris += moved(out, *at, yaw).tris


def trolley(m, g=None, load=0):
    lo = Z.LOW; W, Lh, z = .72, 1.35, .46
    box(m, -W, W, -Lh, Lh, z - .05, z, 'deck', .008)
    for s in (-1, 1):
        box(m, s * W - .025, s * W + .025, -Lh, Lh, z - .10, z + .012, 'camo', .008); box(m, s * .38 - .03, s * .38 + .03, -Lh + .05, Lh - .05, z - .13, z - .05, 'camo', .006)
        for y in (-.95, .95):
            turn(m, [(.10, -.045), (.165, -.052), (.185, -.035), (.185, .035), (.165, .052), (.10, .045)], 'rubber', (s * .58, y, .185), (1, 0, 0), 24)
            for e in (-1, 1): turn(m, [(.102, .036), (.088, .026), (.045, .020), (.035, .046), (0, .048)], 'steel', (s * .58, y, .185), (e, 0, 0), 18, 30)
        for y in (-Lh, Lh): box(m, -W, W, y - .025, y + .025, z - .10, z + .012, 'camo', .008)
    for y in (-.95, .95): pipe(m, [(-.60, y, .185), (.60, y, .185)], .022, 'steel', 8); box(m, -.42, .42, y - .04, y + .04, .20, z - .12, 'black', .008)
    for y in (-Lh, Lh):                                                                       # торцеві огорожі з прутків
        h = z + 1.02 if y < 0 else z + .80; pipe(m, [(-W, y, z - .05), (-W, y, h), (W, y, h), (W, y, z - .05)], .020, 'camo', 10, bend=.08); pipe(m, [(-W, y, z + .40), (W, y, z + .40)], .012, 'camo', 8)
        for x in np.linspace(-W, W, 4 if lo else 9)[1:-1]: pipe(m, [(x, y, z), (x, y, h)], .009, 'camo', 6)
    for s in (-1, 1):                                                                         # низькі бічні поручні біля заднього торця
        pipe(m, [(s * W, -Lh, z + .62), (s * W, -Lh + 1.05, z + .62), (s * W, -Lh + 1.05, z - .02)], .016, 'camo', 10, bend=.07)
        for y in (-Lh + .35, -Lh + .70): pipe(m, [(s * W, y, z), (s * W, y, z + .62)], .009, 'camo', 6)
    for s in (-1, 1): pipe(m, [(s * .20, .95, .27), (s * .05, 1.78, .25)], .020, 'camo', 8)     # дишло
    pipe(m, [(0, 1.74, .25), (0, 2.02, .25)], .020, 'steel', 8); turn(m, [(.05, -.012), (.05, .012)], 'steel', (0, 2.05, .25), n=14); turn(m, [(0, .012), (.05, .0121)], 'steel', (0, 2.05, .25), n=14)
    box(m, -.06, .06, -Lh - .16, -Lh, .24, .27, 'steel', .004); box(m, -.04, .04, -Lh - .04, -Lh, .24, z - .05, 'black', .004)
    if load:
        rng = np.random.default_rng(load); zz = z
        for lay in range(3):
            n = (3, 3, 2)[lay]; hs = []
            for i in range(2 if lay < 2 else 1):
                for j in range(n):
                    t = int(rng.choice(6, p=(.28, .22, .16, .12, .14, .08))); sz = (rng.uniform(.44, .64), rng.uniform(.56, .78) if lay < 2 else .55, rng.uniform(.25, .34)); x = (i - .5) * .66 if lay < 2 else rng.uniform(-.2, .2); y = (j - (n - 1) / 2) * (.82 if lay < 2 else .75) + rng.uniform(-.02, .02)
                    bag(m, sz, (x, y, zz + sz[2] / 2 - .012 * lay), rng.uniform(-.12, .12) * (1 + 2 * lay), t, int(rng.integers(999)), (4.2, 4.2, 7., 8., 6., 3.4)[t]); hs.append(sz[2])
            zz += min(hs) - .015


def centred(fn):
    def a(m, **k): g = Mesh(); fn(m, g, **k); m.tris = moved(m, y=DY).tris
    def b(g, **k): m = Mesh(); fn(m, g, **k); g.tris = moved(g, y=DY).tris
    return a, b


def main():
    body, glass = centred(appa)
    for v in ('yellow', 'white'): textures(v); K.export('vehicles/appa4_' + v, body, ((False, 0, 350), (True, 350, 4000)), glass=glass)
    K.name = 'appa4_yellow'
    for n, l in (('empty', 0), ('loaded', 5), ('loaded_2', 12)): K.export('ground_equipment/baggage_trolley_' + n, lambda m, l=l: trolley(m, load=l), ((False, 0, 120), (True, 120, 1500)))


if __name__ == '__main__':
    main()
