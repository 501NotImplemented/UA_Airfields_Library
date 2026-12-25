"""Су-9 (перехоплювач ППО) без бортових номерів, написів і знаків: aircraft/su9_metal (непофарбований метал, підфюзеляжні баки, порожні пілони),
aircraft/su9_k5 (те саме з чотирма ракетами К-5М на пілонах). Обидва беруть одну текстуру su9_metal.

Обводи, ліхтар, дельта-крило, оперення й місця коліс виміряно за кресленням «Sukhoi Su-9.svg» (Kaboldy, Wikimedia Commons, CC BY-SA 3.0, лише обміри);
масштаб - розмах 8,536 м. Сопло, кіль і кабіна - від генератора Су-7Б (make_su7.py), ніс до крила подовжено за кресленням.
Деталі й кольори - фото музейних Су-9 у Моніно, на Ходинці, в «Патріоті», Пензі й Торопці з Wikimedia Commons (лише огляд).
Припущення: інтер'єр кабіни (як у Су-7), профіль крила, поперечне V, колія шасі (за фото спереду), форма К-5М спрощена.
Осі: x праворуч, y ніс (нуль - вісь основних коліс), z вгору, колеса на z = 0. На кресленні d - метри від вістря конуса: y = 9,14 - d.
Запуск: python make_su9.py [тека виводу] [metal] [k5] (без назв - обидва)"""
import math
import sys

import numpy as np

import make_mig29 as M
import make_skp11 as Z
import make_su15 as S5
from airframe import Body, Skin, Wing, sdf
from asset_kit import Kit, Mesh, face, moved, turn
from make_aeroclub import common, tyre
from make_il28 import bump, gun, halfw, seat, warp
from make_il62 import aa, disc
from make_stand_equipment import box, pipe
from make_yak28 import dials, hub, switches

SW = ('rubber', 'glass', 'dark', 'lred', 'hub', 'cab', 'cover', 'yoke', 'pan', 'ared', 'green', 'burn', 'yel', 'inner', 'seat', 'sred', 'sgrn', 'duct', 'cloth', 'wht', 'cone', 'well')
ST = ('steel', 'black', 'main', 'leg', 'rail', 'chrome', 'white')
REG = {'fus': (0, 0, 4096, 560), 'wtop': (0, 560, 1400, 700), 'wbot': (1400, 560, 1400, 700), 'fin': (2800, 560, 800, 700), 'stt': (3600, 560, 496, 400), 'stb': (3600, 960, 496, 400),
       'can': (0, 1260, 520, 300), 'cani': (520, 1260, 520, 300), 'panel': (1040, 1260, 520, 300), 'cons': (1560, 1260, 300, 300), 'hubd': (1860, 1260, 200, 200), 'door': (2060, 1260, 400, 240), 'tank': (2460, 1260, 1000, 200),
       'cin': (3460, 1360, 600, 300), 'pyl': (2460, 1460, 600, 120),
       **{k: (0 + 64 * (i % 16), 1600 + 64 * (i // 16), 64, 64) for i, k in enumerate(SW)}, **{k: (1100 + 0 * i, 1600 + 40 * i, 512, 40) for i, k in enumerate(ST)}}
K = Kit('su9_metal', REG, 4096, 2048, ST, 7); K.nml = 'su9'
Y = lambda d: 9.14 - d
D = lambda y: 9.14 - y
F = lambda d: d if d < .6 else .6 + (d - .6) * 1.194                                                   # ніс Су-7 -> ніс Су-9: кабіна й передня опора далі від конуса
FI = lambda d: np.where(d < .6, d, .6 + (d - .6) / 1.194)
YF = lambda d: Y(F(d))
CC = lambda d, r, c: (Y(d), c - r, c + r, c, r, 2, 2)
# фюзеляж: (d від вістря конуса, низ, верх, рівень найбільшої ширини, півширина, опуклість верху й низу)
FUS = Body([CC(.40, .47, 2.0), CC(.43, .49, 2.0)] + [(Y(d), zb, zt, zc, w, nu, nl) for d, zb, zt, zc, w, nu, nl in (
    (.6, 1.48, 2.52, 2.0, .51, 2, 2), (1.0, 1.43, 2.58, 2.0, .56, 2, 2), (1.5, 1.40, 2.65, 2.01, .62, 2, 2), (2.0, 1.38, 2.71, 2.03, .66, 2.05, 2), (2.5, 1.37, 2.77, 2.05, .70, 2.1, 2), (3.0, 1.36, 2.83, 2.07, .72, 2.1, 2),
    (3.5, 1.36, 2.87, 2.08, .74, 2.1, 2), (4.0, 1.36, 2.90, 2.10, .75, 2.1, 2), (4.5, 1.36, 2.91, 2.12, .76, 2.15, 2), (5.3, 1.36, 2.91, 2.14, .78, 2.2, 2), (6.0, 1.36, 2.91, 2.14, .80, 2.2, 2), (9.5, 1.35, 2.95, 2.14, .80, 2.2, 2),
    (10.5, 1.35, 3.0, 2.15, .80, 2.2, 2), (12.0, 1.36, 3.02, 2.16, .80, 2.2, 2.05), (13.0, 1.40, 3.0, 2.17, .79, 2.15, 2.05), (14.0, 1.45, 2.98, 2.19, .76, 2.1, 2.05), (14.6, 1.51, 2.95, 2.21, .73, 2.05, 2.05), (15.0, 1.545, 2.93, 2.225, .71, 2, 2), (15.38, 1.56, 2.91, 2.235, .70, 2, 2))], 'fus')
# ліхтар: (d, верх, рівень найбільшої ширини, півширина); низ усередині фюзеляжу
CAN = Body([(YF(d), 2.62, 2.62 + (zt - 2.62) * 1.15, zc, w, 2.3, 2) for d, zt, zc, w in ((2.05, 2.78, 2.75, .10), (2.15, 2.86, 2.76, .27), (2.3, 2.96, 2.78, .34), (2.55, 3.12, 2.80, .385), (2.8, 3.20, 2.82, .40), (3.2, 3.225, 2.84, .40),
                                                              (3.6, 3.21, 2.86, .385), (3.95, 3.15, 2.89, .34), (4.2, 3.08, 2.93, .24), (4.45, 3.02, 2.97, .08))], 'can')
# підфюзеляжний бак
TANK = Body([(Y(6.3 + d), zb, zt, (zb + zt) / 2, w, 2, 2) for d, zb, zt, w in ((0, .99, 1.01, .02), (.25, .85, 1.11, .16), (.7, .76, 1.17, .22), (1.5, .73, 1.19, .24), (3.0, .74, 1.19, .235), (3.7, .83, 1.13, .15), (4.1, .95, 1.06, .04))], 'tank')
LEd = lambda x: 5.53 + (x - .78) * 1.724                                                                 # передня кромка, стрілоподібність 60 град
TEd = lambda x: float(np.interp(x, [.5, 4.15, 4.26], [11.75, 11.75, 11.72]))
WZ = lambda x: 2.02 - .03 * max(x - .78, 0)
TC = lambda x: float(np.interp(x, [.5, 1.0, 4.26], [.05, .048, .035]))
XS = [.5, .78, 1.2, 1.8, 2.4, 3.0, 3.5, 3.85, 4.05, 4.18, 4.26]
WING = Wing([(x, (x, Y(LEd(x)), WZ(x)), TEd(x) - LEd(x), TC(x), 0) for x in XS], 'wtop', 'wbot', (0, 0, 1), .006, 0)
SLd = lambda x: float(np.interp(x, [.4, .81, 2.10, 2.20, 2.27], [13.35, 13.62, 15.40, 15.50, 15.70]))
STd = lambda x: float(np.interp(x, [.4, .7, 2.1, 2.2, 2.27], [15.45, 15.55, 16.38, 16.33, 16.15]))
STAB = Wing([(x, (x, Y(SLd(x)), 2.15), STd(x) - SLd(x), float(np.interp(x, [.4, 2.1, 2.27], [.06, .05, .025])), 0) for x in (.4, .81, 1.1, 1.5, 1.9, 2.10, 2.20, 2.24, 2.27)], 'stt', 'stb', (0, 0, 1), 0, 0)
FLd = lambda z: float(np.interp(z, [2.95, 3.04, 3.12, 3.25, 3.4, 3.55, 4.0, 4.5, 5.0, 5.10, 5.15, 5.17], [10.0, 10.7, 11.25, 11.85, 12.3, 12.62, 13.25, 13.97, 14.72, 14.92, 15.08, 15.30]))
FTd = lambda z: float(np.interp(z, [2.95, 3.05, 5.10, 5.15, 5.17], [15.33, 15.35, 16.45, 16.40, 16.30]))
ZS = [2.95, 3.04, 3.12, 3.25, 3.4, 3.55, 3.8, 4.0, 4.3, 4.6, 4.9, 5.0, 5.10, 5.15, 5.17]
FIN = Wing([(z - 2.95, (0, Y(FLd(z)), z), FTd(z) - FLd(z), float(np.interp(z, [2.95, 3.3, 3.6, 5.0, 5.17], [.012, .03, .05, .05, .03])), 0) for z in ZS], 'fin', 'fin', (1, 0, 0), 0, 0)
MX, MR, MW, NR_, NWY = 1.85, .44, .23, .285, YF(3.64)
PAL = {'metal': dict(c=(116, 120, 124), met=215, gl=175, camo=0)}
CACHE = {}
LODS = ((False, 0, 300), (True, 300, 4500))
COCK = (YF(4.05), YF(2.05))
# плями камуфляжу: (центр d, центр q, піввісь d, піввісь q, поворот, колір); q - висота для фюзеляжу, розмах для площин
BF = [(1.0, 2.4, 1.3, .6, .25, 'b'), (2.6, 1.8, 1.1, .45, -.3, 'cc'), (4.6, 2.7, 1.9, .5, .08, 'b'), (5.6, 1.9, 1.0, .35, -.4, 'cc'), (7.6, 2.2, 1.6, .55, -.2, 'cc'), (9.4, 2.9, 1.5, .4, .15, 'cc'), (10.6, 1.9, 1.2, .5, .35, 'b'), (12.3, 2.6, 1.3, .55, -.25, 'cc'), (13.9, 2.0, 1.0, .5, .3, 'b'), (15.0, 2.7, .8, .4, 0, 'cc')]
BW = [(7.0, 1.3, 1.4, .6, .9, 'b'), (8.8, 2.5, 1.5, .55, .7, 'cc'), (10.4, 3.7, 1.3, .55, .9, 'b'), (11.0, 1.4, 1.1, .5, .4, 'cc'), (12.5, 4.4, .9, .4, .8, 'cc'), (9.5, .9, .8, .4, .2, 'b')]
BT = [(12.6, 3.5, 1.0, .4, .5, 'b'), (14.2, 4.3, .9, .4, .6, 'cc'), (15.6, 3.6, .6, .4, .3, 'b')]
BS = [(13.9, 1.0, .6, .3, .6, 'b'), (15.4, 1.8, .5, .3, .4, 'cc')]


# ================================================================ скло
def can_glass(y, x, z):
    """ліхтар: козирок з пласкою лобовою шибкою й двома боковими, рама, зсувна частина; позаду - металевий гаргрот"""
    d = FI(D(y)); ax = np.abs(x); g = np.maximum(np.maximum(2.10 - d, d - 3.92), 2.88 - z)
    g = np.maximum(g, .028 - np.abs(d - 2.585)); g = np.maximum(g, .02 - np.abs(d - 3.62))
    return np.where(d < 2.585, np.maximum(g, .016 - np.abs(ax - .17)), g)


def can_in(y, x, z):
    """де обшивка фюзеляжу лежить під заскленим ліхтарем: там її вирізано"""
    zb, zt, zc, w, nu, nl = CAN.sec(np.clip(y, CAN.y0, CAN.y1)); d = FI(D(y)); return np.where((d > 2.12) & (d < 3.90), np.minimum(w - .035 - np.abs(x), z - 2.70), -1)


# ================================================================ фарба
def panel(d, w, h):
    """чорна приладова дошка: прилади рядами, авіагоризонт посередині, ліхтарики й перемикачі знизу"""
    d.rectangle([0, 0, w, h], fill=(26, 28, 29)); m = w / 1.0
    L = [(.18, .12, .045, 1), (.30, .11, .05, 3), (.50, .14, .075, 0), (.70, .11, .05, 2), (.82, .12, .045, 4), (.16, .28, .045, 2), (.30, .30, .05, 5), (.70, .30, .05, 1), (.84, .28, .045, 3), (.40, .40, .04, 4), (.60, .40, .04, 2)]
    dials(d, m, L); X, Y_, r = .50 * m, .14 * m, .062 * m; d.pieslice([X - r, Y_ - r, X + r, Y_ + r], 180, 360, fill=(108, 150, 176)); d.pieslice([X - r, Y_ - r, X + r, Y_ + r], 0, 180, fill=(120, 88, 54)); d.line([X - r, Y_, X + r, Y_], fill=(236, 232, 216), width=2)
    switches(d, m, .10, .48, 24, 2, .033, .04)
    for x, c in ((.08, (176, 44, 36)), (.92, (40, 140, 70)), (.08, (210, 170, 50))): d.ellipse([x * m - 6, .20 * m - 6, x * m + 6, .20 * m + 6], fill=c)


def camo(S, k, p, blobs, d, q):
    S.rgb[:] = S.rgb * 0 + np.array(p['a'], float); d0 = K.n(k, 60, 60) * .05 + K.n(k, 14, 14) * .035
    for cy, cq, ry, rq, a, c in blobs:
        u, v = d - cy, q - cq; c_, s_ = math.cos(a), math.sin(a); r = np.hypot((u * c_ + v * s_) / ry, (v * c_ - u * s_) / rq); S.area(aa((1 - r) * min(ry, rq) + d0, .035), p[c])
    S.rgb[:] *= (1 + np.clip(K.n(k, 60, 30) * .025 + K.n(k, 2, 2) * .010, -.07, .07))[..., None]


def base(S, k, p, a, b, seed=3, blobs=None, d=None, q=None):
    """метал окремими листами або камуфляж"""
    S.rgb[:] = np.array(p['c'], float); S.me[:] = p['met']; S.gl[:] = p['gl']
    if p['camo']: camo(S, k, p, blobs or [], d, q)
    else: S5.tones(S, k, a, b, (.9, .5), .018, seed); S.rgb[:] *= (1 + np.clip(K.n(k, 50, 50) * .014 + K.n(k, 2, 2) * .006, -.05, .05))[..., None]


def wear(S, k, p, down=(3, 40), g=1.):
    S.dirt(np.clip((K.n(k, *down) * .05 + K.n(k, 30, 6) * .035 - .03) * g, 0, .2), (92, 88, 78))


def seams(S, a, b, qs, ok=True):
    for q in qs: S.line(a - q, .006, .62, 1.8, ok); S.rivets(a - q + .03, b, .045, .0035, .14, ok); S.rivets(a - q - .03, b, .045, .0035, .12, ok)


def paint_fus(p):
    S = Skin(K, 'fus'); Y_, T, P, L = FUS.grid(K); x, z = P[..., 0], P[..., 2]; d = D(Y_); base(S, 'fus', p, Y_, L, 3, BF, d, z)
    if p['camo']:
        zb = np.interp(Y_, FUS.S[:, 0], FUS.S[:, 1]); zc = np.interp(Y_, FUS.S[:, 0], FUS.S[:, 3]); S.area(aa(zc - .12 + K.n('fus', 40, 40) * .03 - z, .06), p['under'])
    S.al[:] = np.where(z > 2.6, np.minimum(S.al, (1 - aa(can_in(Y_, x, z))) * 255), S.al)
    S.area(aa(.47 - d, .01) * 0 + aa(.50 - d, .01), (176, 180, 182) if not p['camo'] else (150, 152, 150), 150, 140)                            # полірована губа
    seams(S, d, L, (.50, 1.12, 1.95, 2.10, 4.05, 4.95, 5.95, 7.05, 8.1, 9.25, 10.35, 11.5, 12.75, 13.9, 14.75, 15.3))
    for q in np.arange(.8, 15.2, .27): S.rivets(d - q, L, .06, .0035, .06, d > .55)
    for f in (2.5, 1.75): S.line(np.where((d > 4.1) & (d < 14.6), z - f, 1), .004, .30, 1.2); S.rivets(np.where((d > 4.1) & (d < 14.6), z - f - .03, 1), d, .055, .0035, .10)
    for b in ((2.25, 2.7, 1.95, 2.35), (2.25, 2.7, 1.55, 1.85), (4.4, 4.8, 2.45, 2.70), (5.3, 5.75, 2.30, 2.55), (6.6, 7.0, 2.55, 2.75), (8.3, 8.9, 2.6, 2.8), (10.1, 10.5, 2.35, 2.6), (13.3, 13.7, 2.5, 2.75), (14.2, 14.5, 1.8, 2.05)): S5.hatch(S, d, z, b, .04)
    for d0, d1, z0, z1 in ((11.45, 12.15, 2.45, 2.85), (11.45, 12.15, 1.55, 1.9)):                                                             # тормозні щитки
        e = np.where(np.abs(x) > .3, sdf(((d0, z0), (d1, z0 + .05), (d1, z1 - .05), (d0, z1)), d, z, .03), 1); S.line(e, .009, .7, 2.4); S.rivets(e + .03, d + z, .045, .0035, .2, e < .05)
    for c in (9.15,): e = np.hypot((d - c) / .18, (z - 2.55) / .10) - 1; S.area(aa(-e * .1), (30, 31, 32), 30, 0)                                # жалюзі охолодження
    S.area(aa(.012 - np.abs(z - 2.98)) * (d > 4.5) * (d < 10) * (np.abs(x) < .1), (84, 88, 90), 90, 40)
    S.area(np.clip((d - 14.2) * 1.4, 0, 1), (54, 48, 44), 110, 200); S.area(np.clip((d - 14.9) * 2, 0, .5) * (.5 + K.n('fus', 30, 8) * .5), (78, 64, 70), 100, 200)                                                                         # кіптява біля сопла
    wear(S, 'fus', p); S.dirt(np.clip(np.interp(z, [1.37, 1.7], [.14, 0]), 0, 1), (96, 90, 80))
    K.fill('cin', (52, 58, 58), 40, 0, .02, .05)


def paint_wing(p):
    for k in ('wtop', 'wbot'):
        S = Skin(K, k); s, c, y = WING.grid(K, k); d = D(y); top = k == 'wtop'; base(S, k, p, s, y, 7 if top else 8, BW, d, s)
        if p['camo'] and not top: S.rgb[:] = np.array(p['under'], float) * (1 + K.n(k, 40, 20)[..., None] * .02)
        te = np.vectorize(TEd)(s[0])[None, :]
        for x0, x1, f in ((.8, 2.53, .9), (2.53, 4.05, .7)):                                                                                   # закрилок, елерон
            m = (s > x0) & (s < x1); h = te - f * np.where(s > 2.53, np.interp(s, [2.53, 4.05], [1, .65]), 1); S.line(np.where(m, d - h, 1), .010, .78, 3)
            for q in (x0, x1): S.line(np.where(d > h - .01, s - q, 1), .009, .7, 2.6)
        for f in (.12, .40, .68): S.line(np.where(s < 4.1, c - f, 1), .002, .3, 1.2); S.rivets(np.where(s < 4.1, (c - f) * 4 - .03, 1), s, .05, .0035, .12)
        for q in np.arange(1.0, 4.1, .45): S.line(np.where((c < .70) & (s < 4.1), s - q, 1), .003, .2, .9); S.rivets(np.where((c < .70) & (s < 4.1), s - q - .025, 1), y, .05, .0035, .11)
        S.area(aa(.022 - c), (176, 180, 182) if not p['camo'] else tuple(int(v * .92) for v in p['a'] if True), 140 if not p['camo'] else 60, p['met'])
        if not top:
            for x0, d0, d1, w in ((1.85, 8.5, 9.9, .26),): e = sdf(((d0, x0 - w), (d1, x0 - w), (d1, x0 + w), (d0, x0 + w)), d, s, .05); S.line(e, .008, .65, 2.4)
        wear(S, k, p, (26, 7), .8 if top else 1.2)


def paint_tail(p):
    for k in ('stt', 'stb'):
        S = Skin(K, k); s, c, y = STAB.grid(K, k); d = D(y); base(S, k, p, s, y, 9, BS, d, s)
        if p['camo'] and k == 'stb': S.rgb[:] = np.array(p['under'], float)
        for f in (.2, .55): S.line(c - f, .002, .3, 1.2); S.rivets((c - f) * 2.5 - .02, s, .05, .0035, .12)
        for q in np.arange(.8, 2.1, .4): S.line(s - q, .003, .22, 1); S.rivets(s - q + .025, y, .05, .0035, .12)
        S.area(aa(.022 - c), (176, 180, 182) if not p['camo'] else p['a'], 120, p['met']); wear(S, k, p, (24, 6))
    S = Skin(K, 'fin'); s, c, y = FIN.grid(K, 'fin'); z = s + 2.95; d = D(y); base(S, 'fin', p, s, y, 11, BT, d, z)
    h = np.interp(z, [3.3, 4.95], [15.42, 16.12]); rd = (z > 3.3) & (z < 4.95); S.line(np.where(rd, d - h, 1), .010, .9, 3)
    for q in (3.3, 4.95): S.line(np.where(d > h, z - q, 1), .009, .8, 2.6)
    fr = np.array([FLd(q) for q in z[0]])[None, :]; ok = (d < h) & (z > 3.2)
    for q in np.arange(3.4, 5.0, .35): S.line(np.where(ok, z - q, 1), .003, .24, 1); S.rivets(np.where(ok, z - q - .025, 1), y, .05, .0035, .12)
    S.line(np.where(ok, d - fr - .30, 1), .004, .3, 1.2); S.line(np.where(z > 3.4, d - (14.5 + .0 * z), 1), .003, .2, 1, (z > 3.5) & (z < 4.3) & (d < h))
    S.area(aa(.018 - c) * (z > 3.3), (176, 180, 182) if not p['camo'] else p['a'], 120, p['met']); wear(S, 'fin', p, (24, 7))
    S.area(aa(z - 4.70, .01), (60, 100, 66), 80, 0)                                                                       # діелектричний верх кіля


def tex(v):
    p = PAL[v]; K.name = 'su9_' + v; K.rng = np.random.default_rng(7); K.alpha[:] = 255; K.rel[:] = 0; common(K); _, _, _, h = K.reg['glass']
    K.cut(K.rgb, 'glass')[:] = np.linspace((190, 214, 210), (150, 176, 172), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 60; K.cut(K.gloss, 'glass')[:] = 235
    K.fill('cab', (78, 92, 92), 55, 0, .02, .04); K.fill('cover', (40, 42, 42), 12, 0, .03, .06); K.fill('yoke', (24, 25, 27), 110); K.fill('pan', (92, 92, 70), 30, 0, .03, .06); K.fill('ared', (176, 44, 34), 110); K.fill('green', (40, 110, 60), 110); K.fill('yel', (226, 190, 30), 100)
    K.fill('burn', (34, 31, 29), 60, 50, .05, .10); K.fill('sred', (170, 34, 30), 220); K.fill('sgrn', (30, 128, 72), 220); K.fill('seat', (38, 39, 40), 60, 0, .03, .05); K.fill('duct', (96, 98, 98), 60, 60); K.fill('cloth', (96, 84, 58), 20, 0, .03, .06); K.fill('wht', (214, 214, 206), 60)
    K.fill('cone', (52, 100, 58), 90, 0, .02, .04)
    K.draw('panel', panel); K.draw('cons', S5.cons); K.cut(K.rgb, 'cons')[:] *= (.52, .56, .56); K.draw('hubd', hub)
    for k, c, r, q in (('steel', (146, 149, 149), 2.2, 110), ('black', (34, 34, 34), 2.6, 0), ('main', p['c'] if not p['camo'] else p['under'], 3.0, p['met']), ('leg', (100, 112, 108), 3.0, 0), ('rail', (150, 154, 156), 2.4, 60), ('chrome', (206, 208, 206), 3.4, 220), ('white', (206, 210, 208), 3, 0)): K.paint(k, c, r, .04, 200 if k == 'chrome' else 110, q)
    paint_fus(p); paint_wing(p); paint_tail(p)
    for k in ('can', 'cani'):
        S = Skin(K, k); Y_, T, P, L = CAN.grid(K, k); x, z = P[..., 0], P[..., 2]; g = can_glass(Y_, x, z)
        if k == 'can': base(S, k, p, Y_, L, 12, BF, D(Y_), z); S.area(aa(.045 - g, .006) * (g > 0), (150, 154, 158), 120, 120); S.line(g - .045, .004, .45, 1.4, g > .02); S.rivets(g - .02, Y_ + z, .045, .0035, .35, g > 0); wear(S, k, p)
        S.al[:] = np.minimum(S.al, aa(g) * 255)
    for k, c in (('door', p['under'] if p['camo'] else p['c']), ('tank', p['under'] if p['camo'] else p['c']), ('pyl', p['under'] if p['camo'] else p['c'])):
        K.fill(k, c, p['gl'], p['met'], .008, .012); S = Skin(K, k); _, _, w, h = K.reg[k]; a, b = np.meshgrid((np.arange(w) + .5) / w, (np.arange(h) + .5) / h)
        S.rivets(np.minimum(np.minimum(a, 1 - a), np.minimum(b, 1 - b)) - .04, a + b, .03, .004, .25); S.dirt(np.clip(b * .10 + K.n(k, 22, 5) * .05 - .04, 0, .25))
        if k == 'tank': [S.line(a - q, .003, .5, 1.6) for q in (.07, .34, .76, .92)]
    K.save(nml=v == 'metal')


# ================================================================ геометрія
def intake(m):
    """губа, канал, конус ударної хвилі з двома положеннями щілин, вихід у темряву каналу"""
    lo = Z.LOW; n = 24 if lo else 56; c = np.array((0, Y(.40), 2.0)); r = .47
    turn(m, [(r, 0), (r - .012, .026), (r - .036, .036), (r - .058, .022), (r - .07, -.02), (r - .072, -.5), (r - .08, -1.6)], 'duct', c, (0, 1, 0), n, 60); disc(m, 0, Y(2.0), 2.0, r - .072, 1, 'dark', n)
    turn(m, [(.32, -1.4), (.32, -.55), (.30, -.28), (.26, -.12), (.19, .05), (.08, .30), (0, .46)], 'cone', c, (0, 1, 0), n, 40)
    if lo: return
    for i in range(3): t = i * 2 * math.pi / 3 + .5; u = np.array((math.cos(t), 0, math.sin(t))); pipe(m, [c + u * .28 + (0, -.55, 0), c + u * (r - .05) + (0, -.70, 0)], .012, 'duct', 6)


def nozzle(m):
    lo = Z.LOW; b = np.array((0, Y(15.38), 2.235)); n = 24 if lo else 56
    turn(m, [(.60, 0), (.60, -.04), (.58, -.05), (.55, -.04), (.52, -.3), (.48, -.9)], 'burn', b, (0, -1, 0), n, 60); disc(m, 0, Y(14.5), 2.235, .48, -1, 'dark', n)
    if lo: return
    turn(m, [(.20, -.95), (.16, -.75), (.07, -.6), (0, -.55)], 'burn', b, (0, -1, 0), 20, 40)
    for i in range(16): t = i * math.pi / 8; u = np.array((math.cos(t), 0, math.sin(t))); pipe(m, [b + u * .585 + (0, .01, 0), b + u * .585 + (0, .30, 0)], .006, 'burn', 4)


def fence(m, s, x=2.65):
    a, b = Y(LEd(x)) + .05, Y(TEd(x)) + .3; Y_ = np.linspace(a, b, 5 if Z.LOW else 12); z = lambda y: WZ(x) + .045 * math.sin(math.pi * min(max((a - y) / (a - b), 0), 1))
    for o in (.003, -.003): face(m, [(s * (x + o), Y_[0], z(Y_[0])), (s * (x + o), Y_[-1], z(Y_[-1])), (s * (x + o), Y_[-1], z(Y_[-1]) + .10), (s * (x + o), Y_[0], z(Y_[0]) + .14)], (s * (1 if o > 0 else -1), 0, 0), [Z.uv('main', .2, .5)] * 4)


def wheel(m, x, y, r, w):
    tyre(m, x, y, r, r, w, 'hub', 28)
    if Z.LOW: return
    for g in (1, -1): q = Mesh(); disc(q, 0, 0, 0, r * .58, 1, 'hubd', 24); m.tris += moved(q, x + g * w * .46, y, r, -g * math.pi / 2).tris


def main_gear(m, s):
    """основна опора в крилі: колесо на важелі, стійка з підкосом, щиток на стійці"""
    lo = Z.LOW; x = s * MX; wheel(m, x, 0, MR, MW); xi = x - s * (MW / 2 + .05); zt = WZ(MX) - .05
    pipe(m, [(xi, 0, MR), (x, 0, MR)], .045, 'leg', 12); pipe(m, [(xi, -.15, MR + .02), (xi, .10, 1.05)], .05, 'leg', 12); pipe(m, [(xi, .08, 1.0), (xi, .12, 1.25)], .045, 'chrome' if not lo else 'leg', 14); pipe(m, [(xi, .10, 1.22), (xi - s * .02, .15, zt)], .07, 'leg', 16)
    S5.plate(m, [(zt - .02, -.35, .55, 0), (1.15, -.30, .52, 0), (.62, -.28, .30, -.03 * s)], abs(xi) + .09, .015, 'door', 'leg', s)
    if lo: return
    pipe(m, [(xi, .12, 1.15), (xi + s * .18, .95, zt)], .03, 'leg', 10); pipe(m, [(xi, .05, 1.05), (xi, -.15, .85), (xi, -.10, .62)], .02, 'leg', 8, bend=.03)
    S5.plate(m, [(zt - .03, .02, .95, 0), (zt - .20, .05, .90, .02 * s)], abs(x) - .45, .012, 'door', 'well', s)                                     # стулка ніші в крилі
    pipe(m, [(xi + s * .02, .08, 1.30), (xi + s * .02, .02, .70), (x - s * .08, .05, .62)], .009, 'black', 6, bend=.05)


def nose_gear(m):
    """передня опора: колесо на вилці, стійка з підкосом, дві бокові стулки"""
    lo = Z.LOW; y = NWY; wheel(m, 0, y, NR_, .15); S = y + .12; zt = 1.40
    for g in (-1, 1): pipe(m, [(g * .11, y, NR_), (g * .11, S, NR_ + .30)], .028, 'leg', 10)
    pipe(m, [(-.12, S, NR_ + .30), (.12, S, NR_ + .30)], .032, 'leg', 10); pipe(m, [(0, S, NR_ + .28), (0, S, .85)], .04, 'chrome' if not lo else 'leg', 14); pipe(m, [(0, S, .82), (0, S + .05, zt)], .06, 'leg', 16)
    for g in (-1, 1): S5.plate(m, [(zt, YF(4.30), YF(2.85), 0), (1.20, YF(4.28), YF(2.88), g * .04), (1.08, YF(4.22), YF(2.95), g * .06)], .24, .012, 'door', 'well', g)
    if lo: return
    pipe(m, [(0, S - .02, 1.0), (0, S + .60, zt)], .03, 'leg', 10); pipe(m, [(0, S + .02, .80), (0, S + .20, .66), (0, S + .03, .52)], .022, 'leg', 8, bend=.03); turn(m, [(0, -.04), (.05, -.03), (.055, .02), (.055, .03)], 'leg', (0, S - .10, 1.0), (0, -1, 0), 14, 40); disc(m, 0, S - .131, 1.0, .05, -1, 'glass', 14)


def pylon(m, x, d0, d1, zt, h, s=1):
    S5.plate(m, [(zt, Y(d1), Y(d0), 0), (zt - h * .5, Y(d1) + .1, Y(d0) - .15, 0), (zt - h, Y(d1) + .25, Y(d0) - .35, 0)], s * x, .06, 'pyl', 'pyl', 1)


def cockpit(m):
    """кабіна: обшивка, підлога, чорна дошка під козирком, ручка, бокові пульти, катапультне крісло"""
    lo = Z.LOW; Q = lambda P, n, k, u=((0, 0), (1, 0), (1, 1), (0, 1)): face(m, P, n, [Z.uv(k, *q) for q in u]); z0 = 1.98; ya, yb = COCK; ys = [YF(d) for d in ((4.05, 3.6, 3.1, 2.6, 2.05) if not lo else (4.05, 2.05))]
    FUS.mesh(m, ys, np.linspace(FUS.tz(YF(3.2), z0 - .1), FUS.tz(YF(3.2), 2.80), 4 if lo else 7), inset=.04, flip=True, uvf=lambda y, t: Z.uv('cab', .5, .2 + .6 * float(t)))
    for y, n in ((ya, 1), (yb, -1)):
        zs = [z0 - .05, 2.4, 2.65, 2.80]; H = [max(halfw(FUS, y, z) - .04, 0) for z in zs]
        for (a, za), (b, zb) in zip(zip(H, zs), list(zip(H, zs))[1:]): Q([(-a, y, za), (a, y, za), (b, y, zb), (-b, y, zb)], (0, n, 0), 'cab')
        if n > 0: Q([(-.38, y, 2.80), (.38, y, 2.80), (.22, y, 3.12), (-.22, y, 3.12)], (0, 1, 0), 'cab')
    p, r = halfw(FUS, ya, z0) - .04, halfw(FUS, yb, z0) - .04; Q([(-p, ya, z0), (p, ya, z0), (r, yb, z0), (-r, yb, z0)], (0, 0, 1), 'cover')
    Y0 = YF(2.42); W = .36; X = np.linspace(-W, W, 5 if lo else 13); top = lambda x: 2.82 - .05 * abs(x / W) ** 3
    for a, b in zip(X, X[1:]):
        face(m, [(a, Y0 + .04, 2.34), (b, Y0 + .04, 2.34), (b, Y0 - .02, top(b)), (a, Y0 - .02, top(a))], (0, -.99, .12), [Z.uv('panel', .5 + x / 2 / W, (z - 2.34) / .50) for x, z in ((a, 2.34), (b, 2.34), (b, top(b)), (a, top(a)))])
        for e, g in ((.004, 1), (-.012, -1)): face(m, [(a, Y0 + .10, top(a) + e), (b, Y0 + .10, top(b) + e), (b, YF(2.12), top(b) + e - .03), (a, YF(2.12), top(a) + e - .03)], np.array((0, 0, g), float), [Z.uv('cover' if g > 0 else 'yoke', .5, .5)] * 4)
    seat(m, 0, YF(3.55), 2.22, lo)
    if lo: return
    box(m, -.05, .05, YF(2.42), YF(2.32), 2.80, 2.92, 'yoke', .01); turn(m, [(.04, 0), (.042, .03), (.03, .05), (0, .055)], 'yoke', (0, YF(2.42), 2.86), (0, 1, 0), 16, 40)                                # приціл
    pipe(m, [(0, YF(3.0), z0), (0, YF(2.95), 2.35), (0, YF(2.92), 2.56)], .022, 'yoke', 10, bend=.05); box(m, -.02, .035, YF(2.95), YF(2.88), 2.54, 2.62, 'yoke', .012)
    for s in (-1, 1):
        h = halfw(FUS, YF(3.3), 2.5) - .05; box(m, s * (h - .14), s * h, YF(3.95), YF(2.7), z0, 2.48, 'cab', .02); Q([(s * (h - .13), YF(3.93), 2.484), (s * (h - .01), YF(3.93), 2.484), (s * (h - .01), YF(2.72), 2.484), (s * (h - .13), YF(2.72), 2.484)], (0, 0, 1), 'cons')
        pipe(m, [(s * .14, YF(2.6), z0 + .02), (s * .14, YF(2.68), z0 + .10)], .026, 'black', 8)
    x = -(halfw(FUS, YF(3.2), 2.5) - .10); pipe(m, [(x, YF(3.25), 2.49), (x, YF(3.15), 2.62)], .012, 'steel', 8); box(m, x - .03, x + .03, YF(3.16), YF(3.1), 2.60, 2.68, 'yoke', .01)


def k5(m, s, x):
    """К-5М на пілоні: тіло з гострим носом, хрестоподібні рулі спереду й крила ззаду (у площинах під 45 град)"""
    lo = Z.LOW; le = LEd(x); zc = WZ(x) - .06 - .16 - .10; c = np.array((s * x, Y(le + .55), zc)); n = 10 if lo else 20
    turn(m, [(0, 0), (.085, 0), (.10, .06), (.10, 2.0), (.075, 2.22), (.03, 2.40), (0, 2.45)], 'main', c, (0, 1, 0), n, 40)
    for a0, a1, h, k in ((.04, .46, .20, 0), (1.80, 1.98, .08, 1)):
        for i in range(4):
            t = math.pi / 4 + i * math.pi / 2; u = np.array((math.cos(t), 0, math.sin(t))); nn = np.array((-math.sin(t), 0, math.cos(t)))
            P = [c + u * .095 + (0, a0, 0), c + u * .095 + (0, a1, 0), c + u * (.095 + h) + (0, a1 - h * (.3 if k else .6), 0), c + u * (.095 + h) + (0, a0 + h * .2, 0)]
            for g in (1, -1): face(m, [p + nn * g * .004 for p in P], nn * g, [Z.uv('main', .5, .5)] * 4)


def tank(m, s):
    """підфюзеляжний бак на пілоні"""
    m.tris += moved(S5.body(TANK, 15, (1, 1)), s * .42).tris


def fittings(m, v):
    """ПВД, гармати в корені крила, антени, вогні, контейнер гальмівного парашута, пілони"""
    lo = Z.LOW
    pipe(m, [(0, Y(.62), 2.52), (0, Y(-.9), 2.55)], .035, 'main', 10); pipe(m, [(0, Y(-.9), 2.55), (0, Y(-1.40), 2.56)], .014, 'steel', 8)
    for s in (-1, 1):
        turn(m, [(0, -.06), (.014, -.05), (.02, 0), (.012, .045), (0, .06)], 'sred' if s < 0 else 'sgrn', (s * 4.20, Y(11.62), WZ(4.20)), (0, 1, 0), 10, 60)
        for x in (2.29, 3.03):
            pylon(m, x, LEd(x) - .1, LEd(x) + .9, WZ(x) - .06, .16, s)
            if v == 'k5': k5(m, s, x)
        pylon(m, .40, 6.8, 10.0, 1.40, .16, s); tank(m, s)
        if lo: continue
        bump(m, Y(13.4), s * (halfw(FUS, Y(13.4), 2.55) - .005), 2.55, .55, .05, .09, 'main', (s, 0, .1))
    if lo: return
    B = Body([(Y(d), zb, zt, (zb + zt) / 2, w, 2, 2) for d, zb, zt, w in ((14.3, 2.96, 2.99, .03), (14.6, 2.94, 3.07, .08), (14.95, 2.93, 3.10, .09), (15.2, 2.93, 3.12, .10), (15.45, 2.95, 3.08, .08))], 'main'); m.tris += S5.body(B, 11, (1, 1)).tris
    turn(m, [(.05, 0), (.045, .04), (0, .06)], 'sred', (0, Y(6.5), 3.0), (0, 0, 1), 12, 50); turn(m, [(.05, 0), (.045, .04), (0, .06)], 'sred', (0, Y(10.5), 1.37), (0, 0, -1), 12, 50)
    pipe(m, [(0, Y(5.2), 3.0), (0, Y(5.45), 3.22)], .012, 'main', 6); pipe(m, [(0, Y(12.8), 1.385), (0, Y(13.0), 1.18)], .010, 'main', 6)
    turn(m, [(.03, 0), (.025, .03), (0, .04)], 'glass', (0, Y(16.4), 5.15), (0, 0, 1), 10, 40)
    for s in (-1, 1):                                                                                                                  # протифлатерні вантажі
        x = s * 2.27; turn(m, [(0, -.46), (.05, -.42), (.062, -.3), (.062, .1), (.055, .32), (.03, .52), (0, .62)], 'main', (x, Y(15.45), 2.15), (0, 1, 0), 14, 40)


def build(v):
    lo = Z.LOW; m, g = Mesh(), Mesh(); ts = np.linspace(0, 1, 13 if lo else 37); S = sorted(FUS.S[:, 0])
    ys = S if lo else sorted({*S, *[Y(d) for d in (.75, 1.25, 1.75, 2.12, 2.3, 2.6, 3.3, 3.95, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 11.5, 12.5, 13.5, 14.3, 14.8, 15.2)]})
    FUS.mesh(m, [float(y) for y in ys], ts); yk = S5.mid(CAN); tk = np.linspace(CAN.tz(Y(3.2), 2.70), 1, 9 if lo else 31); f = lambda y, t: Z.uv('glass', .5, min(max(float(t), .05), .95))
    CAN.mesh(m, yk, tk); CAN.mesh(m, yk, tk, inset=.02, flip=True, uvf=lambda y, t: Z.uv('cani', (y - CAN.y0) / (CAN.y1 - CAN.y0), t))
    for i, fl in ((.012, True), (.006, False)): CAN.mesh(g, yk, tk, inset=i, flip=fl, uvf=f)
    WING.mesh(m, 14); STAB.mesh(m, 10); FIN.mesh(m, 14, sides=(1,)); intake(m); nozzle(m); cockpit(m); nose_gear(m); fittings(m, v)
    for s in (-1, 1): main_gear(m, s)
    return m, g


def export(v, lods):
    def get(i):
        if Z.LOW not in CACHE: CACHE[Z.LOW] = build(v)
        return CACHE[Z.LOW][i].tris
    CACHE.clear(); K.name = 'su9_metal'; K.export('aircraft/su9_' + v, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


if __name__ == '__main__':
    tex('metal')
    for v in sys.argv[2:] or ('metal', 'k5'): export(v, LODS)
