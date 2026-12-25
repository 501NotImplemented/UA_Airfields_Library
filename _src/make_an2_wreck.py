"""Покинутий Ан-2 у вигорілій жовтій фарбі агроавіації, без реєстрації, написів і емблем:
aircraft/wreck_an2_hull (фюзеляж без крил і оперення на шасі, кабіна під брезентом, двигун без гвинта й передніх стулок),
aircraft/wreck_an2_torn (повний літак: полотно крил, стабілізатора й керма місцями обірване, видно нервюри й лонжерони, клапті звисають).

Обводи фюзеляжу, оперення й місця коліс виміряно за кресленням «Antonov An-2 3view.svg» (Kaboldy, Wikimedia Commons, CC BY-SA 3.0, лише обміри;
масштаб - довжина 12,4 м). План крила на кресленні не узгоджується з виглядом спереду, тому розмах (18,18 і 14,24 м), хорди (2,45 і 2,0 м) і колію 3,45 м
взято з довідкових даних. Вигляд покинутих бортів - фото користувача (два угорські Ан-2) і фото Wikimedia Commons (Черноє, Жиганськ, Ніредьгаза).
Припущення: розташування дір у полотні, профіль крила, крок нервюр 0,24 м, внутрішність салону (темна).
Осі: x праворуч, y ніс, z вгору; літак стоїть на трьох колесах зі стоянковим кутом 12°. На кресленні xd - метри від осі основних коліс назад, z - від неї вгору.
Запуск: python make_an2_wreck.py [тека виводу] [hull] [torn]"""
import math
import sys

import numpy as np

import make_skp11 as Z
import make_su15 as S5
from airframe import Body, Skin, Wing, naca
from asset_kit import Kit, Mesh, face, moved, turn
from make_aeroclub import common, tyre
from make_il62 import aa
from make_stand_equipment import box, pipe

SW = ('rubber', 'glass', 'dark', 'lred', 'hub', 'cab', 'cover', 'yoke', 'pan', 'ared', 'green', 'burn', 'yel', 'inner', 'seat', 'sred', 'sgrn', 'duct', 'cloth', 'wht', 'cone', 'well',
      'rib', 'fabin', 'shred', 'rope', 'cyl', 'case', 'prim')
ST = ('steel', 'black', 'main', 'leg', 'rail', 'chrome', 'white')
REG = {'fus': (0, 0, 4096, 600),
       **{k: (1024 * i, 600, 1024, 280) for i, k in enumerate(('uwtR', 'uwtL', 'uwbR', 'uwbL'))},
       **{k: (760 * i, 880, 760, 220) for i, k in enumerate(('lwtR', 'lwtL', 'lwbR', 'lwbL'))}, 'stt': (3040, 880, 500, 220), 'stb': (3540, 880, 500, 220),
       'fin': (0, 1100, 700, 420), 'rud': (700, 1100, 200, 160), 'tarp': (900, 1100, 800, 300), 'cin': (1700, 1100, 400, 200), 'eng': (2100, 1100, 300, 150), 'panel': (2100, 1260, 300, 160),
       **{k: (64 * (i % 16), 1540 + 64 * (i // 16), 64, 64) for i, k in enumerate(SW)}, **{k: (2500, 1100 + 40 * i, 512, 40) for i, k in enumerate(ST)}}
K = Kit('wreck_an2_hull', REG, 4096, 2048, ST, 7); K.nml = 'wreck_an2_hull'
Y = lambda xd: -xd
D = lambda y: -y
TILT = math.radians(12.0)
# фюзеляж: (xd, низ, верх, рівень найбільшої ширини, півширина, опуклість верху й низу)
FUS = Body([(Y(xd), zb, zt, zc, w, nu, nl) for xd, zb, zt, zc, w, nu, nl in (
    (-2.27, 1.33, 2.77, 2.05, .70, 2, 2), (-2.1, 1.29, 2.81, 2.05, .74, 2, 2), (-1.7, 1.24, 2.83, 2.05, .78, 2.1, 2.1), (-1.25, 1.18, 2.83, 2.05, .82, 2.5, 2.5), (-1.0, 1.12, 2.86, 2.07, .85, 3.6, 3.4),
    (-0.85, 1.10, 3.12, 2.1, .86, 3.6, 3.4), (-0.6, 1.08, 3.26, 2.15, .87, 3.6, 3.4), (-0.3, 1.08, 3.28, 2.17, .88, 3.6, 3.4), (0.5, 1.09, 3.30, 2.2, .90, 4, 3.6), (1.6, 1.14, 3.31, 2.22, .90, 4, 3.6),
    (2.6, 1.22, 3.31, 2.26, .90, 4, 3.6), (4.0, 1.32, 3.30, 2.31, .88, 4, 3.6), (5.0, 1.39, 3.28, 2.33, .85, 3, 2.8), (6.0, 1.49, 3.25, 2.37, .78, 2.8, 2.6), (7.0, 1.75, 3.18, 2.47, .60, 2.6, 2.4),
    (8.0, 2.05, 3.10, 2.58, .40, 2.4, 2.2), (8.6, 2.30, 3.05, 2.68, .25, 2.2, 2.2))], 'fus')
# брезент на кабіні: трохи більший за фюзеляж
TARP = Body([(Y(xd), 2.45, zt + .045, 2.6, w + .04, 3, 2) for xd, zt, w in ((-1.12, 2.86, .84), (-1.0, 2.90, .86), (-0.85, 3.15, .87), (-0.6, 3.29, .88), (-0.3, 3.32, .89), (0.2, 3.34, .90), (0.75, 3.35, .91))], 'tarp')
DH_U, DH_L = math.radians(2.2), math.radians(3.5)


def wing(keys, s0, s1, xle, z0, ch, dh, tip):
    st = [(s, (s, Y(xle), z0 + (s - s0) * math.tan(dh)), ch, .14, 0) for s in np.linspace(s0, s1, 9)]
    return Wing(st, *keys, (-math.sin(dh), 0, math.cos(dh)), .03, tip, .6)


UW = {1: wing(('uwtR', 'uwbR'), 0, 8.55, -0.10, 3.56, 2.45, DH_U, .55), -1: wing(('uwtL', 'uwbL'), 0, 8.55, -0.10, 3.56, 2.45, DH_U, .55)}
LW = {1: wing(('lwtR', 'lwbR'), .45, 6.65, 0.45, 1.25, 2.0, DH_L, .48), -1: wing(('lwtL', 'lwbL'), .45, 6.65, 0.45, 1.25, 2.0, DH_L, .48)}
STAB = Wing([(s, (s, Y(6.9), 3.56), 2.0, .09, 0) for s in np.linspace(0, 3.15, 6)], 'stt', 'stb', (0, 0, 1), 0, .45, .7)
FLx = lambda z: float(np.interp(z, [3.0, 3.25, 3.4, 3.8, 4.2, 4.6, 4.9, 5.2, 5.4, 5.47], [5.6, 6.1, 6.35, 6.6, 6.85, 7.05, 7.25, 7.55, 7.85, 8.05]))
FTx = lambda z: float(np.interp(z, [3.0, 3.2, 3.8, 4.6, 5.0, 5.3, 5.47], [9.45, 9.45, 9.38, 9.05, 8.75, 8.45, 8.12]))
ZS = [3.0, 3.25, 3.4, 3.6, 3.8, 4.0, 4.2, 4.4, 4.6, 4.75, 4.9, 5.05, 5.2, 5.3, 5.4, 5.47]
FIN = Wing([(z - 3.0, (0, Y(FLx(z)), z), FTx(z) - FLx(z), .085, 0) for z in ZS], 'fin', 'fin', (1, 0, 0), 0, 0)
RUD = Wing([(z - 2.33, (0, Y(8.62), z), float(np.interp(z, [2.33, 2.5, 2.75, 3.06], [8.78, 9.0, 9.3, 9.44])) - 8.62, .07, 0) for z in (2.33, 2.5, 2.75, 3.06)], 'rud', 'rud', (1, 0, 0), 0, 0)
MX, MR, MW, TR = 1.725, .40, .26, .235
PAL = dict(c=(198, 124, 32), wing=(194, 126, 38), stripe=(130, 40, 30), prim=(150, 152, 140), alu=(150, 152, 150))
# дірки в полотні: (s0, s1, c0, c1) у метрах по розмаху й частках хорди
TEARS = {'uwtR': [(3.1, 4.5, .25, .85), (6.5, 7.3, .30, .75)], 'uwtL': [(5.2, 6.3, .20, .70)], 'uwbR': [(4.9, 6.1, .22, .90), (7.7, 8.3, .35, .80)], 'uwbL': [(2.2, 3.4, .30, .90), (6.8, 7.9, .25, .85)],
         'lwtR': [(2.3, 3.3, .30, .80)], 'lwtL': [], 'lwbR': [(4.2, 5.4, .25, .85)], 'lwbL': [(3.0, 4.6, .20, .90)], 'stt': [(1.6, 2.5, .30, .80)], 'stb': [], 'fin': [(1.45, 2.05, .62, .97)]}
CACHE = {}
LODS = ((False, 0, 300), (True, 300, 3500))


# ================================================================ фарба
def base(S, k, c, seed):
    S.rgb[:] = np.array(c, float); S.me[:] = 0; S.gl[:] = 28
    S.rgb[:] *= (1 + np.clip(K.n(k, 40, 40) * .04 + K.n(k, 6, 6) * .05 + K.n(k, 90, 90) * .012, -.14, .12))[..., None]
    fade = np.clip(K.n(k, 9, 9) * .5 + .2, 0, 1); S.area(fade * .12, (214, 158, 82))                                                    # вигоряння


def peel(S, k, amt=.18, seed=1):
    e = K.n(k, 11, 7) * .45 + K.n(k, 37, 23) * .25 + K.n(k, 3, 5) * .2 - (1.47 - amt); S.area(aa(e * 1.0, .02), PAL['prim']); S.area(aa(e - .12, .02), PAL['alu'], 60, 90)


def wear(S, k, g=1.):
    S.dirt(np.clip((K.n(k, 4, 30) * .04 + K.n(k, 7, 5) * .06 + K.n(k, 40, 8) * .025 - .02) * g, 0, .35), (90, 70, 40))


def tears(S, k, s, c, chord):
    for s0, s1, c0, c1 in TEARS.get(k, []):
        e = np.maximum(np.maximum(s0 - s, s - s1), np.maximum(c0 - c, c - c1) * chord) + K.n(k, 26, 10) * .15 + K.n(k, 110, 40) * .04
        S.area(aa(.05 - e, .01) * (e > 0), (196, 186, 158), 20, 0); S.dirt(np.clip(.08 - e, 0, .08) * 3 * (e > 0), (90, 80, 62)); S.al[:] = np.minimum(S.al, aa(e, .006) * 255)


def paint_fus(v):
    S = Skin(K, 'fus'); Y_, T, P, L = FUS.grid(K); x, z = P[..., 0], P[..., 2]; xd = D(Y_); base(S, 'fus', PAL['c'], 3)
    S.area(aa(z - 2.55, .01) * (xd < -1.15), (34, 34, 32), 30, 0)                                                                      # чорний верх капота
    zs = np.interp(xd, [-1.2, 8.6], [2.94, 2.86]); S.area(aa(.05 - np.abs(z - zs), .006) * (xd > -1.2), PAL['stripe'])                  # смуга
    for q in (-1.25, -0.2, 0.6, 1.3, 2.05, 2.65, 4.35, 5.05, 5.75, 6.5, 7.2, 7.9): S.line(xd - q, .004, .3, 1.0, xd > -1.3); S.rivets(xd - q - .025, z, .04, .0035, .14, xd > -1.3)
    for f in (1.55, 2.62, 3.05): S.line(np.where(xd > -1.0, z - f, 1), .003, .2, .7); S.rivets(np.where(xd > -1.0, z - f - .025, 1), xd, .045, .0035, .1)
    for xa, xb in ((-2.25, -1.85), (-1.85, -1.3)): S.line(np.where(xd < -1.2, xd - xa, 1), .006, .6, 1.8); S.line(np.where(xd < -1.2, xd - xb, 1), .006, .6, 1.8)
    side = np.abs(x) > .45
    for wx in (1.0, 1.5, 2.0, 2.5): d = np.hypot(xd - wx, z - 2.35) - .14; S.window(np.where(side, d, 1), .03, (120, 104, 60))
    d = np.where((x < -.4), np.maximum(np.maximum(2.72 - xd, xd - 4.22), np.maximum(1.42 - z, z - 2.98)), 1); S.line(d, .008, .8, 2.6); S.rivets(d + .03, xd + z, .045, .0035, .2, d < .1)
    S.window(np.where(x < -.4, np.hypot(xd - 3.45, z - 2.55) - .11, 1), .025, (120, 104, 60))
    for b in ((-0.9, -0.5, 1.5, 1.8), (5.6, 5.95, 2.4, 2.7), (6.9, 7.2, 2.3, 2.55)): S5.hatch(S, xd, z, b, .04)
    peel(S, 'fus', .22 if v == 'torn' else .18); wear(S, 'fus', 1.3); S.dirt(np.clip(np.interp(z, [1.1, 1.8], [.45, 0]), 0, 1) * (.6 + K.n('fus', 30, 4) * .4), (70, 62, 46))
    S.dirt(np.clip(K.n('fus', 60, 3) * .12 - .02, 0, .2) * (z < 2.9), (96, 70, 40))                                                     # іржаві потьоки
    S.area(aa(-1.25 - xd, .01) * aa(z - 2.4, .01) * .5, (60, 54, 44), 20, 0)
    K.fill('cin', (40, 40, 36), 15, 0, .04, .08)


def paint_wings(v):
    for W, keys in ((UW, ('uwtR', 'uwbR', 'uwtL', 'uwbL')), (LW, ('lwtR', 'lwbR', 'lwtL', 'lwbL'))):
        for k in keys:
            S = Skin(K, k); w = W[1 if k.endswith('R') else -1]; s, c, y = w.grid(K, k); ch = w.ch(s); top = 't' in k[1:3]; base(S, k, PAL['wing'] if top else PAL['c'], 7)
            for q in np.arange(w.s0 + .12, w.L, .24): S.line(s - q, .010, .35, 1.0, c > .14); S.rivets(s - q, c * ch, .03, .004, .12, c > .14)       # стрічки на нервюрах
            S.line(c - .14, .004, .5, 1.6); S.rivets(c * ch - .14 * ch - .02, s, .04, .0035, .14)
            if k.startswith('uw'): S.line(np.where(s > 2.6, c - .16, 1), .005, .6, 2.0)                                                 # передкрилок
            h = np.where(s > (5.2 if k.startswith('uw') else 4.3), .74, .76); S.line(np.where(s > 1.0, c - h, 1), .006, .7, 2.2)
            for q in ((5.2, 8.2) if k.startswith('uw') else (1.0, 4.3, 6.2)): S.line(np.where(c > h, s - q, 1), .006, .6, 2.0)
            wear(S, k, 1.4 if top else 1.0); S.dirt(np.clip(K.n(k, 14, 6) * .2 - .05, 0, .25), (110, 90, 60))
            if v == 'torn': tears(S, k, s, c, ch)
    for k in ('stt', 'stb'):
        S = Skin(K, k); s, c, y = STAB.grid(K, k); base(S, k, PAL['wing'], 9)
        for q in np.arange(.2, 3.5, .22): S.line(s - q, .009, .3, 1, c > .12)
        S.line(c - .66, .006, .7, 2.2); wear(S, k)
        if v == 'torn': tears(S, k, s, c, STAB.ch(s))
    for k, W in (('fin', FIN), ('rud', RUD)):
        S = Skin(K, k); s, c, y = W.grid(K, k); z = s + (3.0 if k == 'fin' else 2.33); xd = D(y); base(S, k, PAL['c'], 11)
        if k == 'fin':
            S.line(np.where(z > 3.05, xd - 8.55, 1), .008, .8, 2.6)
            for q in np.arange(3.2, 5.4, .2): S.line(np.where(xd > 8.55, z - q, 1), .008, .3, 1)
        peel(S, k, .14); wear(S, k)
        if v == 'torn' and k == 'fin': tears(S, k, s, c, W.ch(s))


def paint_tarp():
    S = Skin(K, 'tarp'); Y_, T, P, L = TARP.grid(K, 'tarp'); S.rgb[:] = (84, 90, 76); S.gl[:] = 12; S.me[:] = 0
    S.rgb[:] *= (1 + np.clip(K.n('tarp', 30, 20) * .08 + K.n('tarp', 4, 4) * .06, -.15, .15))[..., None]
    f = np.sin(L * 22 + K.n('tarp', 8, 3) * 3) * .5 + np.sin(Y_ * 9 + K.n('tarp', 5, 5) * 2) * .5; S.rel[:] += f * 1.2; S.rgb[:] *= (1 + f * .05)[..., None]
    for q in (.25, .6): S.line(np.abs(L) - q, .01, .4, 1.4)
    for q in (-.55, .05, .6): S.area(aa(.025 - np.abs(Y_ - Y(q)), .005), (52, 50, 44)); S.rel[np.abs(Y_ - Y(q)) < .025] += 1
    wear(S, 'tarp', .8)


def tex(v):
    K.name = 'wreck_an2_' + v; K.nml = K.name; K.rng = np.random.default_rng(7); K.alpha[:] = 255; K.rel[:] = 0; common(K); _, _, _, h = K.reg['glass']
    K.cut(K.rgb, 'glass')[:] = np.linspace((150, 160, 156), (110, 120, 118), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 110; K.cut(K.gloss, 'glass')[:] = 160
    K.fill('rib', (190, 176, 140), 30, 0, .04, .08); K.fill('fabin', (150, 128, 86), 15, 0, .05, .10); K.fill('shred', (196, 160, 92), 20, 0, .05, .10); K.fill('rope', (60, 58, 50), 10)
    K.fill('cyl', (70, 64, 56), 50, 60, .06, .12); K.fill('case', (58, 54, 48), 40, 40, .06, .10); K.fill('prim', PAL['prim'], 30); K.fill('dark', (18, 18, 16), 8); K.fill('hub', (66, 70, 66), 40, 40, .04, .08)
    K.fill('eng', (60, 60, 56), 40, 60, .06, .12)
    for k, c, r, q in (('steel', (120, 122, 118), 3.0, 80), ('black', (44, 40, 35), 2.6, 0), ('main', PAL['c'], 3.2, 0), ('leg', (60, 64, 60), 3.4, 30), ('rail', (110, 112, 108), 2.8, 40), ('chrome', (170, 172, 168), 3.4, 150), ('white', (190, 188, 176), 3, 0)): K.paint(k, c, r, .06, 70, q)
    paint_fus(v); paint_tarp()
    if v == 'torn': paint_wings(v)
    K.save()


# ================================================================ геометрія
def P(xd, x, z): return np.array((x, Y(xd), z), float)


def slab(m, A, B, cdir, w, t, key):
    """плоска обтічна стійка від A до B: ширина w уздовж cdir, товщина t"""
    A, B, c = np.array(A, float), np.array(B, float), np.array(cdir, float); c /= np.linalg.norm(c); a = B - A; n = np.cross(a, c); n /= np.linalg.norm(n)
    C = [c * w / 2, n * t / 2, -c * w / 2, -n * t / 2]
    for i in range(4):
        p, q = C[i], C[(i + 1) % 4]; nn = (p + q); nn /= np.linalg.norm(nn); face(m, [A + p, A + q, B + q, B + p], nn, [Z.uv(key, .1 + .8 * (i % 2), .1), Z.uv(key, .9 - .8 * (i % 2), .1), Z.uv(key, .9 - .8 * (i % 2), .9), Z.uv(key, .1 + .8 * (i % 2), .9)])


def station(W, s):
    S_ = np.array([q[0] for q in W.st]); p = np.array([np.interp(s, S_, [q[1][i] for q in W.st]) for i in range(3)]); return p, float(np.interp(s, S_, [q[2] for q in W.st])), float(np.interp(s, S_, [q[3] for q in W.st]))


def rib(m, W, s, side, n=10, key='rib'):
    """нервюра: плоский профіль поперек крила, видно з обох боків"""
    p, c, t = station(W, s); q, hi, lo = naca(t, W.camber, n); f = np.array([side, 1, 1]); sd = np.array(W.st[-1][1], float) - W.st[0][1]; sd /= np.linalg.norm(sd); sd *= f
    pt = lambda a, b: (p + np.array([0, -1, 0]) * a * c + W.up * b * c) * f
    for j in range(n):
        R = [pt(q[j], hi[j] * .93), pt(q[j], lo[j] * .93), pt(q[j + 1], lo[j + 1] * .93), pt(q[j + 1], hi[j + 1] * .93)]
        for g in (1, -1): face(m, [r + sd * g * .002 for r in R], sd * g, [Z.uv(key, q[j], .2), Z.uv(key, q[j], .8), Z.uv(key, q[j + 1], .8), Z.uv(key, q[j + 1], .2)][::g])


def spar(m, W, s0, s1, cf, side, key='rib'):
    f = np.array([side, 1, 1]); N = 4
    for a, b in zip(np.linspace(s0, s1, N)[:-1], np.linspace(s0, s1, N)[1:]):
        R = []
        for s in (a, b):
            p, c, t = station(W, s); q, hi, lo = naca(t, W.camber, 20); h, l = np.interp(cf, q, hi) * .93, np.interp(cf, q, lo) * .93; R += [(p + np.array([0, -cf * c, 0]) + W.up * h * c) * f, (p + np.array([0, -cf * c, 0]) + W.up * l * c) * f]
        Q = [R[0], R[1], R[3], R[2]]; nn = np.array([0, 1, 0])
        for g in (1, -1): face(m, [r + nn * g * .002 for r in Q], nn * g, [Z.uv(key, .5, .5)] * 4)


def inner(m, W, s0, s1, c0, c1, side, top_hole):
    """полотно протилежного боку зсередини: видно крізь дірку"""
    f = np.array([side, 1, 1]); S_ = np.linspace(s0, s1, 4); C_ = np.linspace(c0, c1, 5)
    def pt(s, cf):
        p, c, t = station(W, s); q, hi, lo = naca(t, W.camber, 20); b = (np.interp(cf, q, lo) * .9 + .004) if top_hole else (np.interp(cf, q, hi) * .9 - .004); return (p + np.array([0, -cf * c, 0]) + W.up * b * c) * f
    nn = W.up * f * (1 if top_hole else -1)
    for a, b in zip(S_, S_[1:]):
        for u, w in zip(C_, C_[1:]): face(m, [pt(a, u), pt(b, u), pt(b, w), pt(a, w)], nn, [Z.uv('fabin', .5, .5)] * 4)


def shred(m, W, s, cf, side, L, up):
    """клапоть полотна, що звисає з краю дірки: вузька хвиляста смужка"""
    p, c, t = station(W, s); f = np.array([side, 1, 1]); q, hi, lo = naca(t, W.camber, 20); b = np.interp(cf, q, hi if up else lo); A = (p + np.array([0, -cf * c, 0]) + W.up * b * c) * f
    w = .09; E = np.array([side, 0, 0]) * w; N = 5; R = [A + np.array([side * .03 * math.sin(k * 1.7), -.04 * k + .05 * math.sin(k * 2.3), -L * k / (N - 1)]) for k in range(N)]
    for k in range(N - 1):
        Q = [R[k], R[k] + E * (1 - .15 * k), R[k + 1] + E * (1 - .15 * (k + 1)), R[k + 1]]; nn = np.cross(Q[1] - Q[0], Q[3] - Q[0]); nn /= np.linalg.norm(nn) + 1e-9
        for g in (1, -1): face(m, [r + nn * g * .002 for r in Q], nn * g, [Z.uv('shred', .2, k / N), Z.uv('shred', .8, k / N), Z.uv('shred', .8, (k + 1) / N), Z.uv('shred', .2, (k + 1) / N)])


def torn_inside(m, W, keys, side):
    """нервюри, лонжерони, полотно зсередини й клапті на місцях дір"""
    top, bot = keys; done = set()
    for k, th in ((top, True), (bot, False)):
        for s0, s1, c0, c1 in TEARS.get(k, []):
            for s in np.arange(math.floor((s0 - .3) / .24) * .24 + .12, s1 + .3, .24):
                if round(s, 2) not in done: done.add(round(s, 2)); rib(m, W, s, side)
            for cf in (.18, .62): spar(m, W, s0 - .3, s1 + .3, cf, side)
            inner(m, W, s0 - .1, s1 + .1, max(c0 - .08, .1), min(c1 + .08, .97), side, th)
            if not th:
                for s, L in ((s0 + .2, .45), ((s0 + s1) / 2 + .1, .3)): shred(m, W, s, c1, side, L, False)


def engine(m):
    """АШ-62ІР без гвинта: кільце капота, дев'ять циліндрів, картер, вал; капот спереду відкритий"""
    lo = Z.LOW; c = P(-2.27, 0, 2.05); n = 18 if lo else 40
    turn(m, [(.652, -.03), (.645, -.1), (.645, -.6)], 'dark', c, (0, 1, 0), n, 60)
    turn(m, [(.728, -.06), (.728, -.01), (.715, .012), (.67, .012), (.652, -.01), (.648, -.06)], 'main', c, (0, 1, 0), n, 60)
    turn(m, [(.65, -.6), (0, -.6)], 'dark', c, (0, 1, 0), n, 60)
    turn(m, [(0, -.33), (.2, -.32), (.27, -.25), (.27, -.10), (.22, .02), (.09, .05), (.07, .15), (.0, .16)], 'case', c, (0, 1, 0), 24 if lo else 36, 40)
    if lo: return
    for i in range(9):
        a = i * 2 * math.pi / 9 + .17; u = np.array((math.cos(a), 0, math.sin(a))); pipe(m, [c + u * .22 + (0, -.18, 0), c + u * .52 + (0, -.18, 0)], .055, 'cyl', 12)
        for f in np.linspace(.26, .44, 6): pipe(m, [c + u * f + (0, -.18, 0), c + u * (f + .012) + (0, -.18, 0)], .078, 'cyl', 10)
        pipe(m, [c + u * .52 + (0, -.18, 0), c + u * .57 + (0, -.18, 0)], .045, 'case', 10); pipe(m, [c + u * .30 + (0, -.08, 0), c + u * .50 + (0, -.10, 0)], .012, 'steel', 6)
    turn(m, [(0, .22), (.05, .21), (.06, .14), (.06, .12)], 'steel', c, (0, 1, 0), 16, 40)
    pipe(m, [P(-1.45, .78, 1.62), P(-1.85, .86, 1.56), P(-2.12, .86, 1.54)], .07, 'burn', 12, bend=.08)                                     # вихлопна труба праворуч
    box(m, -.24, .24, Y(-1.35), Y(-2.22), 1.04, 1.42, 'main', .03); box(m, -.20, .20, Y(-2.2), Y(-2.23), 1.08, 1.38, 'dark', .005)       # маслорадіатор


def wheel(m, x, y, z, r, w):
    tyre(m, x, y, z, r, w, 'hub', 28 if not Z.LOW else 16)


def stub(m, s):
    """обрубок нижнього крила: оболонка профілю (хорда 2 м, 12 %) від борту до рваного зламу; верх і низ рвуться по різних лініях, усередині темно, видно нервюри й лонжерони"""
    lo = Z.LOW; ch, le, z0, t = 2.0, .45, 1.25, .12; q, hi, lo_ = naca(t, .02, 10 if lo else 18)
    rnd = np.random.RandomState(7 + s)
    def P3(sp, c, side): return np.array((s * sp, Y(le + c * ch), z0 + np.interp(c, q, hi if side > 0 else lo_) * ch))
    for side, base, amp in ((1, 1.36, .26), (-1, 1.50, .30)):
        E = base + amp * np.clip(np.sin(q * 9 + side) * .5 + rnd.rand(len(q)) * .8 - .2, 0, 1)        # рваний край по хорді
        E[0] = min(E[0], 1.32)
        for k in range(len(q) - 1):
            Q = [P3(.38, q[k], side), P3(E[k], q[k], side), P3(E[k + 1], q[k + 1], side), P3(.38, q[k + 1], side)]
            if side > 0 and 3 <= k <= 5: Q[1][2] += .06; Q[2][2] += .06                              # відгорнутий клапоть
            if side < 0 and 8 <= k <= 10: Q[1][2] -= .08; Q[2][2] -= .08
            nn = np.cross(Q[1] - Q[0], Q[3] - Q[0]); nn /= np.linalg.norm(nn) + 1e-9
            U = [Z.uv('main', .1 + .02 * k, .1), Z.uv('main', .2 + .02 * k, .1), Z.uv('main', .2 + .02 * k, .4), Z.uv('main', .1 + .02 * k, .4)]
            if nn[2] * side < 0: nn = -nn; Q = Q[::-1]; U = U[::-1]
            face(m, [p + nn * .002 for p in Q], nn, U)
            face(m, [p - nn * .002 for p in Q[::-1]], -nn, [Z.uv('dark', .5, .5)] * 4)
    for sp in ((1.42, 1.62) if not lo else (1.42,)):                                                 # нервюри: профіль, обламаний ззаду
        cc = q[q < (.7 if sp < 1.5 else .45)]
        R = [P3(sp, c, 1) for c in cc] + [P3(sp, c, -1) for c in cc[::-1]]; ctr = np.mean(R, 0)
        for g in (1, -1):
            nrm = np.array((g * s * 1., 0, 0)); off = nrm * .006
            for a, b in zip(R, R[1:] + R[:1]):
                ai = a + (ctr - a) / (np.linalg.norm(ctr - a) + 1e-9) * .06; bi = b + (ctr - b) / (np.linalg.norm(ctr - b) + 1e-9) * .06
                face(m, [a + off, b + off, bi + off, ai + off], nrm, [Z.uv('dark', .5, .5)] * 4)
    if lo: return
    pipe(m, [(s * 1.2, Y(le + .25 * ch), z0 + .03), (s * 1.62, Y(le + .25 * ch), z0 + .03)], .03, 'steel', 8, caps=False)             # передній лонжерон
    pipe(m, [(s * 1.2, Y(le + .62 * ch), z0 + .02), (s * 1.74, Y(le + .62 * ch), z0 - .01)], .026, 'steel', 8, caps=False)            # задній лонжерон


def gear(m, v):
    lo = Z.LOW
    for s in (-1, 1):
        x = s * MX; wheel(m, x, 0, 0, MR, MW); xi = x - s * (MW / 2 + .06)
        pipe(m, [(xi, 0, 0), (x, 0, 0)], .05, 'leg', 10); pipe(m, [(xi, 0, .05), (s * 1.62, Y(.45), 1.26)], .075, 'leg', 14); pipe(m, [(xi, .02, .1), (s * 1.66, Y(.2), .75)], .06, 'chrome' if not lo else 'leg', 12)
        pipe(m, [(xi, 0, .05), (s * .25, Y(-.45), 1.08)], .045, 'leg', 10); pipe(m, [(xi, 0, .05), (s * .25, Y(.65), 1.12)], .045, 'leg', 10)
        if v == 'hull': stub(m, s)                                                                                                           # обрубок нижнього крила
    y, z = Y(7.75), 1.48; wheel(m, 0, y, z, TR, .15)
    for g in (-1, 1): pipe(m, [(g * .1, y, z), (g * .1, y + .12, z + .32)], .025, 'leg', 8)
    pipe(m, [(-.1, y + .12, z + .32), (.1, y + .12, z + .32)], .03, 'leg', 8); pipe(m, [(0, y + .12, z + .3), (0, Y(7.45), 1.98)], .05, 'leg', 12)


def struts(m):
    lo = Z.LOW
    for s in (-1, 1):
        A = (s * 5.25, Y(.95), station(LW[s], 5.25)[0][2] + .08); B = (s * 5.45, Y(.45), station(UW[s], 5.45)[0][2] - .12); slab(m, A, B, (0, 1, 0), .24, .075, 'black'); slab(m, np.add(A, (0, -.5, 0)), np.add(B, (0, -.5, 0)), (0, 1, 0), .24, .075, 'black')
        if lo: continue
        for xd in (.5, 1.4):
            pipe(m, [(s * .9, Y(xd), 3.42), (s * 5.25, Y(xd + .3), station(LW[s], 5.25)[0][2] + .1)], .006, 'steel', 4, caps=False)
            pipe(m, [(s * .9, Y(xd + .3), 1.3), (s * 5.45, Y(xd - .1), station(UW[s], 5.45)[0][2] - .1)], .006, 'steel', 4, caps=False)
        pipe(m, [(s * .45, Y(7.95), 2.62), (s * 1.45, Y(7.6), 3.52)], .035, 'main', 8)                                                     # підкіс стабілізатора


def cabin(m):
    """темна внутрішність салону за ілюмінаторами"""
    lo = Z.LOW; ys = [Y(xd) for xd in ((0.1, 1.6, 2.6, 4.0, 5.0) if not lo else (0.1, 5.0))]
    FUS.mesh(m, ys, np.linspace(.02, .98, 6 if lo else 10), inset=.03, flip=True, uvf=lambda y, t: Z.uv('cin', .5, .5))
    FUS.cut(m, Y(0.1), -1, 'cin', 8, lambda p: Z.uv('cin', .5, .5), .96); FUS.cut(m, Y(5.0), 1, 'cin', 8, lambda p: Z.uv('cin', .5, .5), .96)


def glass(g):
    for s in (-1, 1):
        for wx in (1.0, 1.5, 2.0, 2.5) + ((3.45,) if s < 0 else ()):
            z = 2.35 if wx < 3 else 2.55; r = .14 if wx < 3 else .11; x = s * (FUS_half(Y(wx), z) - .012)
            q = [(math.cos(a) * r, math.sin(a) * r) for a in np.linspace(0, 2 * math.pi, 13 if Z.LOW else 21)]
            for (a, b), (c, d) in zip(q, q[1:]): Z.add_tri(g, [(x, Y(wx), z), (x, Y(wx) + a, z + b), (x, Y(wx) + c, z + d)], [(s, 0, 0)] * 3, [Z.uv('glass', .5, .5)] * 3)


def FUS_half(y, z):
    T = np.linspace(0, 1, 200); Pp = FUS.pos(np.full(200, float(y)), T); return float(np.interp(z, Pp[:, 2], np.abs(Pp[:, 0])))


def build(v):
    lo = Z.LOW; m, g = Mesh(), Mesh(); ts = np.linspace(0, 1, 13 if lo else 33); S = sorted(FUS.S[:, 0])
    ys = S if lo else sorted({*S, *[Y(xd) for xd in (-2.2, -1.9, -1.45, 0.0, 1.0, 2.0, 3.0, 3.5, 4.5, 5.5, 6.5, 7.5, 8.3)]})
    FUS.mesh(m, [float(y) for y in ys], ts); FUS.cut(m, FUS.y0, -1, 'fus', 8, lambda p: Z.uv('fus', .99, .5))
    yt = S5.mid(TARP); TARP.mesh(m, yt, np.linspace(TARP.tz(Y(0), 2.6), 1, 7 if lo else 17))
    for y, n in ((TARP.y0, -1), (TARP.y1, 1)): TARP.cut(m, y, n, 'tarp', 8, lambda p: Z.uv('tarp', .5, .9))
    engine(m); gear(m, v); cabin(m); glass(g)
    if v == 'torn':
        for s in (-1, 1):
            UW[s].mesh(m, 16, sides=(s,)); LW[s].mesh(m, 14, sides=(s,))
            if not lo: torn_inside(m, UW[s], (UW[s].top, UW[s].bot), s); torn_inside(m, LW[s], (LW[s].top, LW[s].bot), s)
        box(m, -.32, .32, Y(1.9), Y(0.15), 3.26, 3.46, 'main', .05)                                                                       # стояк центроплана
        STAB.mesh(m, 10); FIN.mesh(m, 12, sides=(1,)); RUD.mesh(m, 8, sides=(1,)); struts(m)
        if not lo:
            for s in (-1, 1): torn_inside(m, STAB, ('stt', 'stb'), s)
            torn_inside(m, FIN, ('fin', 'none'), 1)
    else:
        for s in (-1, 1): box(m, min(s * .25, s * .45), max(s * .25, s * .45), Y(1.4), Y(0.2), 3.29, 3.40, 'steel', .02)                  # вузли кріплення верхнього крила
        B = Body([(Y(xd), 3.0, zt, 3.0, w, 2, 2) for xd, zt, w in ((5.7, 3.27, .02), (6.2, 3.36, .05), (7.0, 3.38, .07), (8.0, 3.32, .06), (8.5, 3.2, .04))], 'main'); m.tris += S5.body(B, 9, (1, 1)).tris
    return moved(m, z=MR, pitch=TILT), moved(g, z=MR, pitch=TILT)


def export(v, lods):
    def get(i):
        if Z.LOW not in CACHE: CACHE[Z.LOW] = build(v)
        return CACHE[Z.LOW][i].tris
    CACHE.clear(); K.name = 'wreck_an2_' + v; K.nml = K.name; K.export('aircraft/' + K.name, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


if __name__ == '__main__':
    for v in sys.argv[2:] or ('hull', 'torn'): tex(v); export(v, LODS)
