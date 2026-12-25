"""Іл-28, фронтовий бомбардувальник, без бортових номерів, написів і емблем частин: aircraft/il28_silver (непофарбований метал, знаки Повітряних сил України, заглушки повітрозабірників),
aircraft/il28_grey (пам'ятник: сріблясто-сіра фарба, вицвіла й облізла, без знаків, відкриті повітрозабірники).

Обводи, рами скла й місця коліс виміряно за кресленням «Iljusin Il-28.svg» (Wikimedia Commons); масштаб - розмах 21,45 м (ширина й висота), довжина - середня з двох незалежних тривидів (~18,4 м з турелю).
Деталі й кольори - фото бортів у Чайкиному (Крим), Колобжегу, Ризі, Ходинці, Кбелах, Кріваннях (Il-28R NH-4, Фінляндія), Будаörsi й Гатові з Wikimedia Commons.
Припущення: інтер'єр кабін (фото дошок не знайдено, зроблено за типовими радянськими кабінами 1950-х), колія 6,5 м (вісь коліс під віссю гондол на кресленні), товщина крила.
Осі: x праворуч, y ніс (нуль - вісь основних коліс), z вгору, колеса на z = 0. На кресленні d - метри від носа: y = 9,65 - d.
Запуск: python make_il28.py [тека виводу] [silver] [grey] (без назв - обидва; варіанти можна робити паралельно)"""
import math
import sys

import numpy as np

import make_mig29 as M
import make_skp11 as Z
import make_su15 as S5
from airframe import Body, Skin, Wing, sdf
from asset_kit import Kit, Mesh, face, moved, turn
from make_aeroclub import common, tyre
from make_il62 import aa, disc
from make_stand_equipment import box, pipe
from make_yak28 import dials, hub, switches

SW = ('rubber', 'glass', 'dark', 'lred', 'hub', 'cab', 'cover', 'yoke', 'pan', 'ared', 'green', 'burn', 'yel', 'inner', 'seat', 'sred', 'sgrn', 'under', 'nglass', 'duct', 'dome', 'bglass', 'cloth', 'wht', 'tglass')
ST = ('steel', 'black', 'main', 'leg', 'rail', 'chrome', 'white')
REG = {'fus': (0, 0, 4096, 480), 'wtop': (0, 480, 1500, 460), 'wbot': (1500, 480, 1500, 460), 'nac': (3000, 480, 1096, 460), 'fin': (0, 940, 600, 1000), 'stt': (600, 940, 600, 480), 'stb': (600, 1420, 600, 480),
       'can': (1200, 940, 420, 330), 'cani': (1620, 940, 420, 330), 'panel': (2040, 940, 640, 330), 'cons': (2680, 940, 300, 330), 'tur': (2980, 940, 300, 330), 'tcin': (3280, 940, 400, 330),
       'npan': (1200, 1270, 340, 220), 'plug': (1540, 1270, 256, 256), 'hubd': (1800, 1270, 200, 200), 'door': (2000, 1270, 420, 220), 'inn': (3040, 1270, 600, 480), 'rad': (3640, 1270, 420, 200), 'tcab': (3640, 1470, 400, 330),
       **{k: (1200 + 64 * (i % 13), 1530 + 64 * (i // 13), 64, 64) for i, k in enumerate(SW)}, **{k: (2100 + 0 * i, 1560 + 40 * i, 512, 40) for i, k in enumerate(ST)}}
K = Kit('il28_silver', REG, 4096, 2048, ST, 28); K.nml = 'il28'
Y = lambda d: 9.65 - d
D = lambda y: 9.65 - y
# фюзеляж: (d від носа, низ, верх, рівень найбільшої ширини, півширина, опуклість верху й низу)
FUS = Body([(Y(d), zb, zt, zc, w, nu, nl) for d, zb, zt, zc, w, nu, nl in (
    (0, 2.43, 2.51, 2.47, .05, 2, 2), (.05, 2.30, 2.56, 2.44, .17, 2, 2), (.15, 2.18, 2.62, 2.42, .26, 2, 2), (.30, 2.10, 2.71, 2.40, .36, 2, 2), (.50, 2.01, 2.80, 2.40, .45, 2, 2), (.80, 1.86, 2.90, 2.38, .545, 2, 2),
    (1.0, 1.79, 2.95, 2.38, .595, 2, 2), (1.5, 1.68, 3.08, 2.38, .695, 2, 2), (2.0, 1.61, 3.17, 2.38, .76, 2, 2), (2.5, 1.56, 3.24, 2.39, .81, 2, 2), (3.0, 1.53, 3.28, 2.40, .84, 2, 2), (3.5, 1.51, 3.30, 2.40, .865, 2, 2),
    (4.0, 1.50, 3.30, 2.40, .875, 2, 2), (8.0, 1.50, 3.30, 2.40, .875, 2, 2), (12.0, 1.52, 3.29, 2.40, .875, 2, 2), (13.0, 1.56, 3.30, 2.42, .87, 2, 2), (14.0, 1.60, 3.33, 2.45, .845, 2, 2), (15.0, 1.62, 3.38, 2.50, .81, 2.1, 2),
    (16.0, 1.65, 3.45, 2.55, .78, 2.3, 2), (16.4, 1.66, 3.50, 2.58, .765, 2.4, 2), (17.0, 1.65, 3.36, 2.60, .72, 2.4, 2), (17.5, 1.64, 3.20, 2.58, .65, 2.3, 2), (17.92, 1.66, 3.02, 2.50, .58, 2.2, 2))], 'fus')
# ліхтар льотчика: (d, низ усередині фюзеляжу, верх, рівень найбільшої ширини, півширина)
CAN = Body([(Y(d), 3.05, zt, zc, w, 2.2, 2) for d, zt, zc, w in ((2.62, 3.29, 3.22, .06), (2.70, 3.34, 3.24, .14), (2.80, 3.40, 3.25, .24), (3.0, 3.53, 3.26, .38), (3.2, 3.64, 3.27, .45), (3.5, 3.73, 3.27, .51), (3.8, 3.765, 3.27, .53), (4.1, 3.775, 3.27, .53),
                                                                (4.4, 3.76, 3.27, .51), (4.7, 3.70, 3.27, .49), (5.0, 3.62, 3.26, .44), (5.3, 3.53, 3.25, .39), (5.6, 3.42, 3.24, .30), (5.95, 3.31, 3.22, .13))], 'can')
# кабіна кормового стрільця: вузька коробка з пласкими шибками над кулею установки, під стабілізатором
CAB = Body([(Y(d), zb, zt, zc, w, nu, 2) for d, zb, zt, zc, w, nu in ((16.55, 3.0, 3.50, 3.20, .30, 5), (16.70, 2.9, 3.64, 3.15, .38, 6), (17.85, 2.85, 3.64, 3.10, .36, 6), (17.97, 2.85, 3.56, 3.05, .34, 6), (18.04, 2.85, 3.40, 3.0, .30, 5), (18.08, 2.9, 3.22, 3.0, .20, 4))], 'tcab')
# кормова установка Іл-К6: куля під кабіною стрільця
TUR = Body([(Y(d), zb, zt, 2.33, w, 2, 2) for d, zb, zt, w in ((17.85, 1.70, 2.96, .60), (18.05, 1.71, 2.95, .59), (18.25, 1.77, 2.89, .54), (18.42, 1.88, 2.78, .44), (18.55, 2.02, 2.64, .30), (18.62, 2.16, 2.50, .16), (18.65, 2.28, 2.38, .03))], 'tur')
# обтічник антени радіоприцілу ПСБН під фюзеляжем за носовою опорою
RAD = Body([(Y(d), zb, zt, zc, w, 2, 2) for d, zb, zt, zc, w in ((4.42, 1.48, 1.56, 1.52, .05), (4.6, 1.33, 1.62, 1.47, .30), (4.85, 1.22, 1.65, 1.44, .40), (5.15, 1.18, 1.66, 1.42, .45), (5.5, 1.20, 1.66, 1.42, .45), (5.85, 1.28, 1.65, 1.45, .40), (6.1, 1.38, 1.62, 1.48, .28), (6.32, 1.48, 1.56, 1.52, .05))], 'rad')
# мотогондола ВК-1: перерізи в місцевій площині, вісь у плані CX(y)
NAC = Body([(Y(d), zb, zt, zc, w, nu, nl) for d, zb, zt, zc, w, nu, nl in ((4.95, 1.81, 3.05, 2.43, .60, 2, 2), (5.0, 1.68, 3.12, 2.41, .65, 2.3, 2.1), (5.15, 1.57, 3.18, 2.38, .69, 2.7, 2.3), (5.5, 1.50, 3.22, 2.36, .70, 2.9, 2.4), (6.3, 1.44, 3.26, 2.34, .70, 3, 2.4),
                                                                (7.2, 1.33, 3.28, 2.31, .70, 3, 2.6), (8.3, 1.30, 3.30, 2.30, .69, 3, 2.7), (9.2, 1.31, 3.28, 2.30, .57, 2.8, 2.6), (10.1, 1.36, 3.18, 2.30, .53, 2.5, 2.4), (11.0, 1.52, 3.00, 2.32, .47, 2.3, 2.2),
                                                                (11.7, 1.66, 2.87, 2.33, .44, 2.2, 2.1), (12.45, 1.96, 2.68, 2.33, .345, 2, 2), (12.9, 2.04, 2.62, 2.33, .29, 2, 2))], 'nac')
CX = lambda y: float(np.interp(D(y), [4.95, 8.3, 9.2, 11.6, 12.5, 12.9], [3.29, 3.27, 3.20, 3.20, 3.215, 3.225]))
DUCT = Body([(Y(d), 2.43 - r, 2.43 + r, 2.43, r, 2, 2) for d, r in ((4.95, .62), (5.0, .585), (5.12, .54), (5.4, .51), (6.2, .50), (6.8, .48))], 'duct')
LEd = lambda x: float(np.interp(x, [.5, 10.45, 10.6, 10.68, 10.72, 10.74], [8.45, 8.45, 8.47, 8.55, 8.75, 9.2]))
TEd = lambda x: float(np.interp(x, [.5, 2.0, 2.62, 3.95, 4.1, 10.3, 10.5, 10.6, 10.68, 10.72, 10.74], [12.26, 12.02, 11.90, 11.56, 11.53, 10.10, 10.05, 10.0, 9.88, 9.65, 9.2]))
WZ = lambda x: 2.95 + .0225 * x
TC = lambda x: float(np.interp(x, [.5, 4, 10.4, 10.6, 10.74], [.105, .10, .09, .07, .03]))
XS = [.5, 1.0, 2.0, 2.62, 3.2, 3.95, 4.1, 5.0, 6.2, 7.4, 8.6, 9.6, 10.3, 10.45, 10.55, 10.62, 10.68, 10.72, 10.74]
WING = Wing([(x, (x, Y(LEd(x)), WZ(x)), TEd(x) - LEd(x), TC(x), .010 - .0012 * x) for x in XS], 'wtop', 'wbot', (-.0225, 0, 1), .010, 0)
SLd = lambda x: float(np.interp(x, [0, 3.45, 3.52, 3.56, 3.58], [15.07, 17.31, 17.40, 17.55, 17.85]))
STd = lambda x: float(np.interp(x, [0, 3.45, 3.52, 3.56, 3.58], [17.36, 17.92, 17.98, 17.98, 17.85]))
SZ = lambda x: 3.72 + .123 * x
STAB = Wing([(x, (x, Y(SLd(x)), SZ(x)), STd(x) - SLd(x), float(np.interp(x, [0, 3.4, 3.58], [.09, .085, .03])), 0) for x in (0, .3, .8, 1.5, 2.2, 2.9, 3.45, 3.52, 3.56, 3.58)], 'stt', 'stb', (-.123, 0, 1), 0, 0)
FLd = lambda z: float(np.interp(z, [3.28, 3.35, 3.45, 3.6, 3.8, 4.1, 4.6, 6.4, 6.55, 6.65, 6.70, 6.72], [12.85, 13.25, 13.6, 13.95, 14.25, 14.65, 15.39, 17.40, 17.62, 17.88, 18.12, 18.40]))
FTd = lambda z: float(np.interp(z, [3.28, 3.9, 4.6, 6.3, 6.5, 6.6, 6.66, 6.70, 6.72], [17.70, 17.70, 18.04, 18.87, 18.96, 18.95, 18.88, 18.72, 18.40]))
ZS = [3.28, 3.35, 3.45, 3.6, 3.8, 3.9, 4.1, 4.6, 5.2, 5.8, 6.3, 6.4, 6.5, 6.55, 6.6, 6.65, 6.70, 6.72]
FIN = Wing([(z - 3.28, (0, Y(FLd(z)), z), FTd(z) - FLd(z), float(np.interp(z, [3.28, 3.6, 4.6, 6.5, 6.72], [.045, .060, .085, .08, .03])), 0) for z in ZS], 'fin', 'fin', (1, 0, 0), 0, 0)
MR, MW, NR_, NWY = .56, .36, .34, Y(2.30)
PAL = {'silver': dict(c=(120, 124, 128), met=160, gl=150, worn=0), 'grey': dict(c=(122, 126, 125), met=20, gl=50, worn=1)}
CACHE = {}
LODS = ((False, 0, 300), (True, 300, 5000))
NAV = (Y(2.55), Y(.03))


# ================================================================ скло
def nose_glass(y, x, z):
    """відстань до скла кабіни штурмана (усередині від'ємна): купол носа, два великі вікна на борт, нижнє трикутне, чотири малі позаду; угорі вздовж осі металева смуга"""
    d = D(y); ax = np.abs(x); g = np.maximum(d - .40, 2.08 - z)
    for a, b, za, zb in ((.49, 1.0, 2.61, 3.3), (.49, 1.0, 2.24, 2.55), (1.07, 1.31, 2.64, 3.3), (1.36, 1.60, 2.64, 3.3), (1.07, 1.31, 2.30, 2.57), (1.36, 1.60, 2.30, 2.57)):
        w = sdf(((a, za), (b, za), (b, zb), (a, zb)), d, z, .035)
        if zb > 3: w = np.maximum(w, np.maximum(.11 - ax, z - (np.interp(d, [.4, 1.0, 1.6], [2.76, 2.90, 3.03]))))
        g = np.minimum(g, w)
    return np.minimum(g, sdf(((.52, 2.17), (.97, 2.17), (.97, 1.93)), d, z, .025))


def can_glass(y, x, z):
    """ліхтар льотчика: козирок з пласкою лобовою шибкою, рама, зсувна частина; позаду - металевий обтічник"""
    d = D(y); ax = np.abs(x); g = np.maximum(np.maximum(2.68 - d, d - 4.42), 3.34 - z)
    for c in (3.04, 3.86): g = np.maximum(g, .024 - np.abs(d - c))
    return np.where(d < 3.04, np.maximum(g, .018 - np.abs(ax - .20)), g)


def can_in(y, x, z):
    """де обшивка фюзеляжу лежить під заскленою частиною ліхтаря: там її вирізано"""
    zb, zt, zc, w, nu, nl = CAN.sec(np.clip(y, CAN.y0, CAN.y1)); d = D(y); return np.where((d > 2.70) & (d < 4.40), np.minimum(w - .03 - np.abs(x), z - 3.12), -1)


def tail_glass(y, x, z):
    """кабіна стрільця: дві пласкі шибки на борт і похила задня"""
    d = D(y); g = np.where(np.abs(x) > .27, np.minimum(sdf(((16.80, 3.02), (17.30, 3.02), (17.30, 3.56), (16.80, 3.56)), d, z, .03), sdf(((17.36, 3.02), (17.86, 3.02), (17.86, 3.56), (17.36, 3.56)), d, z, .03)), 1)
    return np.minimum(g, np.maximum(np.maximum(17.93 - d, 3.03 - z), np.maximum(np.abs(x) - .24, z - 3.50)))


# ================================================================ фарба
def panel(d, w, h):
    """чорна приладова дошка льотчика: шість рядів приладів, авіагоризонт, ліхтарики й перемикачі знизу"""
    d.rectangle([0, 0, w, h], fill=(28, 30, 31)); m = w / 1.0
    d.polygon([(m * x, m * y) for x, y in ((.08, .04), (.92, .04), (.98, .30), (.92, .50), (.08, .50), (.02, .30))], fill=(18, 19, 20))
    L = [(.20, .10, .042, 1), (.31, .10, .042, 3), (.42, .11, .05, 5), (.58, .11, .05, 2), (.69, .10, .042, 4), (.80, .10, .042, 0), (.16, .22, .040, 2), (.28, .23, .046, 1), (.50, .24, .065, 0), (.72, .23, .046, 4), (.84, .22, .040, 3),
         (.20, .35, .040, 5), (.31, .36, .040, 2), (.42, .37, .036, 4), (.58, .37, .036, 1), (.69, .36, .040, 3), (.80, .35, .040, .5)]
    dials(d, m, L); X, Y_, r = .50 * m, .24 * m, .052 * m; d.pieslice([X - r, Y_ - r, X + r, Y_ + r], 180, 360, fill=(108, 150, 176)); d.pieslice([X - r, Y_ - r, X + r, Y_ + r], 0, 180, fill=(120, 88, 54)); d.line([X - r, Y_, X + r, Y_], fill=(236, 232, 216), width=2)
    switches(d, m, .12, .44, 30, 2, .025, .03)
    for x, c in ((.12, (176, 44, 36)), (.88, (40, 140, 70))): d.ellipse([x * m - 7, .30 * m - 7, x * m + 7, .30 * m + 7], fill=c)


def npanel(d, w, h):
    """прилади штурмана: чорні блоки, індикатор, щитки"""
    d.rectangle([0, 0, w, h], fill=(26, 28, 29)); m = w / .90; d.ellipse([.08 * m, .10 * m, .34 * m, .36 * m], fill=(52, 56, 58)); d.ellipse([.11 * m, .13 * m, .31 * m, .33 * m], fill=(24, 40, 34))
    dials(d, m, ((.45, .10, .042, 1), (.56, .10, .042, 4), (.67, .10, .042, 2), (.78, .10, .036, 5), (.45, .22, .038, 3), (.56, .22, .038, .5), (.68, .23, .05, 2)))
    for x0 in (.42, .64): d.rectangle([x0 * m, .32 * m, (x0 + .20) * m, .52 * m], fill=(46, 48, 50)); switches(d, m, x0 + .015, .345, 7, 4, .026, .042)
    switches(d, m, .06, .42, 13, 3, .025, .045)


def plug(d, w, h):
    """червона заглушка повітрозабірника з ребрами й ручкою"""
    d.rectangle([0, 0, w, h], fill=(150, 26, 30))
    for r in (.22, .36): d.ellipse([(.5 - r) * w, (.5 - r) * h, (.5 + r) * w, (.5 + r) * h], outline=(118, 20, 24), width=5)
    d.rectangle([.40 * w, .46 * h, .60 * w, .54 * h], fill=(176, 50, 50)); d.ellipse([.47 * w, .47 * h, .53 * w, .53 * h], fill=(96, 16, 20))


def base(S, k, p, a, b, seed=3):
    """грунт: метал окремими листами (у срібного) або фарба з плямами й облізлими місцями (у пам'ятника)"""
    n = K.n(k, 50, 50); S.rgb[:] = np.array(p['c'], float); S.me[:] = p['met']; S.gl[:] = p['gl']; S5.tones(S, k, a, b, (1.25, .52), .016 if not p['worn'] else .014, seed)
    if p['worn']:
        c = np.clip(K.n(k, 7, 9) * .6 + K.n(k, 2, 2) * .3 - .72, 0, 1) ** .5; S.area(c, (90, 94, 96), 120, 140); S.area(np.clip(K.n(k, 18, 22) * .5 - .9, 0, .5), (158, 160, 156), 60, 0)
    S.rgb[:] *= (1 + np.clip(n * .014 + K.n(k, 2, 2) * .006, -.05, .05))[..., None]


def wear(S, k, p, down=(3, 40), g=1.):
    w = p['worn']; S.dirt(np.clip((K.n(k, *down) * .05 + K.n(k, 30, 6) * .035 - .035 + w * .05) * g, 0, .24), (92, 88, 78))


def seams(S, a, b, qs, k=.42, ok=True, riv=True):
    """шви на a = q з двома рядами заклепок уздовж b"""
    for q in qs:
        S.line(a - q, .006, k, 1.7, ok)
        if riv: S.rivets(a - q + .035, b, .05, .0045, .15, ok); S.rivets(a - q - .035, b, .05, .0045, .12, ok)


def oval(S, a, b, x, y, r, L, c=(20, 21, 22)): e = np.hypot(np.maximum(np.abs(a - x) - L, 0), b - y) - r; S.area(aa(-e), c, 40, 0); S.line(e - .015, .007, .5, 1.6)


def liner(S, key, Y_, ya, yb):
    """внутрішня обшивка кабіни з тими самими вирізами вікон, що й зовнішня: альфа з відповідних стовпців фюзеляжу"""
    i = np.nonzero((Y_[0] >= ya) & (Y_[0] <= yb))[0]; _, _, w, h = K.reg[key]; c = i[np.clip(np.round(np.linspace(0, len(i) - 1, w)).astype(int), 0, len(i) - 1)]; r = np.round(np.linspace(0, S.al.shape[0] - 1, h)).astype(int); A = S.al[r][:, c]
    K.cut(K.alpha, key)[:] = A; K.cut(K.rgb, key)[:] *= (.75 + .25 * (A > 128))[..., None]


def paint_fus(p):
    S = Skin(K, 'fus'); Y_, T, P, L = FUS.grid(K); x, z = P[..., 0], P[..., 2]; d = D(Y_); base(S, 'fus', p, Y_, L)
    fl = np.maximum(np.maximum(16.62 - D(Y_), D(Y_) - 17.98), np.maximum(np.abs(x) - .33, 2.9 - z)); S.area(aa(-fl), (22, 25, 24), 20, 0)  # підлога кабіни стрільця, видна крізь шибки
    gl = nose_glass(Y_, x, z); S.window(gl, .026, (150, 154, 156) if not p['worn'] else (176, 178, 174)); S.rivets(gl - .045, Y_ + z, .045, .005, .40, (gl > .01) & (gl < .08)); ok = gl > .06
    S.al[:] = np.where(z > 3.0, np.minimum(S.al, (1 - aa(can_in(Y_, x, z))) * 255), S.al)
    seams(S, d, L, (.45, 1.03, 1.64, 2.58, 3.45, 4.55, 5.65, 6.6, 7.6, 8.45, 9.3, 10.25, 11.3, 12.2, 13.15, 14.1, 15.15, 16.3, 17.92), .42, ok)
    for q in np.arange(1.8, 17.9, .33): S.rivets(d - q, L, .06, .004, .065, ok & (d > 1.65))
    for f, a, b in ((2.95, 1.65, 17), (2.05, 1.65, 16.3), (3.18, 4.6, 13.0)): S.line(np.where((d > a) & (d < b), z - f, 1), .005, .36, 1.4, ok); S.rivets(np.where((d > a) & (d < b), z - f - .03, 1), d, .06, .0045, .12, ok)
    for b in ((2.9, 3.4, 2.65, 2.95), (5.9, 6.4, 2.55, 2.85), (7.8, 8.25, 2.15, 2.45), (11.6, 12.1, 2.55, 2.85), (13.3, 13.8, 2.1, 2.4), (14.6, 15.1, 2.75, 3.05), (15.6, 16.0, 2.2, 2.45)): S5.hatch(S, d, z, b, .05)
    for a, b in ((7.3, 2.10), (13.0, 2.62)): oval(S, d, z, a, b, .05, .07)
    for d0, d1, w, dk in ((6.1, 11.4, .48, 1), (1.72, 2.42, .30, 0), (16.45, 17.25, .30, 0)):                           # бомболюк, люки штурмана й стрільця
        e = np.where(z < 1.75, sdf(((d0, -w), (d1, -w), (d1, w), (d0, w)), d, x, .04), 1); S.line(e, .010, .65, 2.4)
        if dk: S.line(np.where(np.abs(e + .2) < .25, x, 1), .006, .55, 2); [S.line(np.where(z < 1.75, d - q, 1), .004, .3, 1.2, e < 0) for q in np.arange(d0 + .5, d1, .5)]
    for s in (-1, 1): e = np.hypot(np.maximum(np.abs(d - 1.55) - .30, 0), (z - 1.95) / .8) - .045; S.area(aa(-e) * (s * x > .3), (24, 25, 26), 30, 0)    # прорізи носових гармат
    if not p['worn']: S.area(aa(.012 - np.abs(z - 3.32)) * (d > 6) * (d < 12.5) * (np.abs(x) < .1), (84, 88, 90), 90, 40)
    wear(S, 'fus', p); S.dirt(np.clip(np.interp(z, [1.5, 1.9], [.14, 0]), 0, 1), (96, 90, 80)); S.dirt(np.clip((d - 12) * .02, 0, .08) * (z < 2.4), (84, 80, 74))
    K.fill('inn', (84, 96, 92), 40, 0, .02, .05); liner(S, 'inn', Y_, *NAV)


def paint_nac(p):
    S = Skin(K, 'nac'); Y_, T, P, L = NAC.grid(K); x, z = P[..., 0], P[..., 2]; d = D(Y_); base(S, 'nac', p, Y_, L, 5)
    S.area(aa(5.10 - d), (186, 189, 190) if not p['worn'] else (150, 152, 150), 160, 150 if not p['worn'] else 40)
    seams(S, d, L, (5.15, 6.05, 7.25, 8.45, 9.3, 10.4, 11.5, 12.4))
    for q in np.arange(5.4, 12.3, .33): S.rivets(d - q, L, .06, .004, .07)
    e = np.where(z < 1.55, sdf(((8.25, -.38), (9.35, -.38), (9.35, .38), (8.25, .38)), d, x, .05), 1); S.line(e, .011, .7, 2.6); S.line(np.where(e < 0, x, 1), .006, .6, 2)     # стулки ніші колеса
    for b in ((5.6, 6.1, 2.6, 2.95), (6.9, 7.5, 2.0, 2.3), (10.5, 11.0, 2.35, 2.65), (7.6, 8.1, 2.8, 3.05)): S5.hatch(S, d, z, b, .05)
    S.area(np.clip((d - 11.8) * 1.1, 0, .55), (62, 54, 48), 80, 100); wear(S, 'nac', p); S.dirt(np.clip(np.interp(z, [1.4, 1.8], [.16, 0]), 0, 1), (92, 86, 76))


def paint_wing(p):
    for k in ('wtop', 'wbot'):
        S = Skin(K, k); s, c, y = WING.grid(K, k); d = D(y); top = k == 'wtop'; base(S, k, p, s, y, 7 if top else 8); te = np.vectorize(TEd)(s[0])[None, :]
        for x0, x1, f in ((.9, 2.62, .24), (3.95, 6.3, .25), (6.3, 10.25, .22)):
            m = (s > x0) & (s < x1); h = te - (te - 8.45) * f; S.line(np.where(m, d - h, 1), .012, .78, 3)
            for q in (x0, x1): S.line(np.where(d > h - .01, s - q, 1), .010, .7, 2.6)
            if x0 > 6: S.line(np.where((s > 9.3) & (s < 9.9), d - (te - .14), 1), .006, .6, 2); [S.line(np.where(d > te - .14, s - q, 1), .006, .6, 2) for q in (9.3, 9.9)]
        S.line(s - 10.45, .006, .5, 1.8)
        for f in (.14, .43, .70): S.line(np.where(s < 10.4, c - f, 1), .0022, .34, 1.3); S.rivets(np.where(s < 10.4, (c - f) * 4 - .03, 1), s, .05, .0045, .13)
        for q in np.arange(1.2, 10.3, .78): S.line(np.where((c < .72) & (s < 10.4), s - q, 1), .004, .20, .9); S.rivets(np.where((c < .72) & (s < 10.4), s - q - .03, 1), y, .055, .0045, .12)
        S.area(aa(.028 - c), (190, 193, 194) if not p['worn'] else (160, 162, 160), 150, 150 if not p['worn'] else 30); S.line(c - .028, .0018, .3, 1.2)
        for a, b in ((5.2, 9.4), (7.8, 9.0), (2.2, 9.2)): oval(S, s, d, a, b, .05, .07, (96, 100, 102))
        if not p['worn']: r = 1.25; M.decal(S.rgb, None, np.ones(s.shape, bool), (s - 7.9) / r + .5, (d - 9.5) / r + .5, M.roundel(), True)
        wear(S, k, p, (26, 7), .8 if top else 1.2); S.dirt(np.clip((s < 2.5) * .05 + K.n(k, 60, 4) * .03, 0, .12))


def paint_tail(p):
    for k in ('stt', 'stb'):
        S = Skin(K, k); s, c, y = STAB.grid(K, k); d = D(y); base(S, k, p, s, y, 9); h = np.interp(s, [.3, 3.45], [17.03, 17.79]); S.line(np.where(s > .3, d - h, 1), .012, .85, 3); S.line(np.where(d > h, s - .3, 1), .010, .8, 2.4); S.line(s - 3.45, .006, .5, 1.8)
        t = np.interp(s, [.4, 1.4], [17.25, 17.62]); S.line(np.where((s > .4) & (s < 1.4), d - t, 1), .008, .7, 2.4); S.line(np.where((d > t) & (s < 1.6), s - 1.4, 1), .008, .7, 2.4)
        for f in (.14, .45): S.line(np.where(d < h, c - f, 1), .002, .30, 1.2); S.rivets(np.where(d < h, (c - f) * 3.2 - .03, 1), s, .05, .0045, .13)
        for q in np.arange(.7, 3.4, .55): S.line(np.where(d < h, s - q, 1), .004, .22, 1); S.rivets(np.where(d < h, s - q + .03, 1), y, .05, .0045, .12)
        S.area(aa(.030 - c), (190, 193, 194) if not p['worn'] else (160, 162, 160), 150, 120); wear(S, k, p, (24, 6))
    S = Skin(K, 'fin'); s, c, y = FIN.grid(K, 'fin'); z = s + 3.28; d = D(y); base(S, 'fin', p, s, y, 11); h = 17.64 + .63 * (z - 5.0); rd = (z > 3.9) & (z < 6.55); S.line(np.where(rd, d - h, 1), .012, .9, 3)
    for q in (3.9, 6.55): S.line(np.where(d > h, z - q, 1), .010, .8, 2.6)
    t = 17.95 + .5 * (z - 4.0); S.line(np.where((z > 4.0) & (z < 5.1), d - t, 1), .008, .7, 2.4); S.line(np.where(d > t, z - 5.1, 1), .008, .7, 2.2)
    fr = np.array([FLd(q) for q in z[0]])[None, :]; ok = (d < h) & (z > 3.7); S.line(np.where(ok, d - fr - .45, 1), .005, .34, 1.3)
    dd = z * .75 - (d - fr) * .55
    for q in np.arange(3.0, 6.0, .55): S.line(np.where(ok, dd - q, 1), .004, .24, 1); S.rivets(np.where(ok, dd - q - .03, 1), y, .05, .0045, .13)
    S.line(z - 3.62, .006, .5, 1.8, d < 16)
    for a, b in ((16.6, 5.9), (16.0, 4.6)): oval(S, z, d, b, a, .05, .08, (90, 94, 96))
    if not p['worn']: M.decal(S.rgb, None, np.ones(z.shape, bool), (d - 16.45) / (1.0 * .716) + .5, (5.05 - z) / 1.0 + .5, M.shield(), True)
    S.area(aa(.018 - c) * (z > 3.7), (190, 193, 194) if not p['worn'] else (160, 162, 160), 150, 120); wear(S, 'fin', p, (24, 7))


def tex(v):
    p = PAL[v]; w = p['worn']; K.name = 'il28_' + v; K.rng = np.random.default_rng(28); K.alpha[:] = 255; K.rel[:] = 0; common(K); _, _, _, h = K.reg['glass']
    for k, a, b, al in (('glass', (196, 208, 212), (156, 170, 176), 52), ('nglass', (200, 198, 168) if w else (204, 204, 182), (140, 140, 112) if w else (150, 150, 124), 84 if w else 64), ('bglass', (52, 58, 60), (24, 27, 29), 176), ('tglass', (70, 64, 38), (44, 40, 24), 110)): K.cut(K.rgb, k)[:] = np.linspace(a, b, h)[:, None, :]; K.cut(K.alpha, k)[:] = al; K.cut(K.gloss, k)[:] = 235 if k != 'tglass' else 110
    K.fill('under', p['c'], p['gl'], p['met']); K.fill('cani', (74, 84, 82), 40); K.fill('cab', (84, 100, 98), 55, 0, .02, .04); K.fill('cover', (54, 60, 58), 12, 0, .03, .06); K.fill('yoke', (24, 25, 27), 110); K.fill('pan', (92, 92, 70), 30, 0, .03, .06); K.fill('ared', (176, 44, 34), 110); K.fill('green', (40, 110, 60), 110); K.fill('yel', (226, 190, 30), 100)
    K.fill('burn', (30, 28, 27), 60, 40, .05, .10); K.fill('hub', (70, 120, 84) if not w else (96, 120, 100), 90); K.fill('sred', (170, 34, 30), 220); K.fill('sgrn', (30, 128, 72), 220); K.fill('seat', (38, 39, 40), 60, 0, .03, .05); K.fill('duct', (82, 84, 84), 60, 60); K.fill('cloth', (96, 84, 58), 20, 0, .03, .06); K.fill('wht', (214, 214, 206), 60)
    K.draw('panel', panel); K.draw('npan', npanel); K.draw('cons', S5.cons); K.cut(K.rgb, 'cons')[:] *= (.52, .56, .56); K.draw('plug', plug); K.draw('hubd', hub)
    for k, c, r, q in (('steel', (146, 149, 149), 2.2, 110), ('black', (34, 34, 34), 2.6, 0), ('main', p['c'], 3.0, p['met']), ('leg', (96, 112, 104) if not w else (128, 134, 130), 3.0, 0), ('rail', (150, 154, 156), 2.4, 60), ('chrome', (206, 208, 206), 3.4, 220), ('white', (206, 210, 208), 3, 0)): K.paint(k, c, r, .04, 200 if k == 'chrome' else 110, q)
    paint_fus(p); paint_nac(p); paint_wing(p); paint_tail(p)
    for k in ('can', 'cani'):
        S = Skin(K, k); Y_, T, P, L = CAN.grid(K, k); x, z = P[..., 0], P[..., 2]; d = can_glass(Y_, x, z)
        if k == 'can': base(S, k, p, Y_, L, 12); S.line(d - .035, .004, .35, 1.2, d > .02); S.rivets(d - .022, Y_ + z, .05, .0045, .35, d > 0); S.line(D(Y_) - 4.48, .006, .5, 1.8, z > 3.3); wear(S, k, p)
        S.al[:] = np.minimum(S.al, aa(d) * 255)
    S = Skin(K, 'tur'); Y_, T, P, L = TUR.grid(K); x, z = P[..., 0], P[..., 2]; base(S, 'tur', p, Y_, L, 13); dd = D(Y_); e = np.where(dd > 18.1, np.abs(x) - .15, 1); S.area(aa(-e), (118, 122, 124), 120, 120); S.rgb[:] *= (1 - aa(-e) * .35 * ((z / .036) % 1 < .45))[..., None]; S.rel[:] += aa(-e) * ((z / .036) % 1 < .45) * 1.2; e2 = np.where(dd > 18.1, np.abs(x) - .05, 1); S.area(aa(-e2), (26, 27, 27), 30, 0); S.line(e, .008, .6, 2.2); S.line(e2, .006, .6, 2)
    for q in (18.05, 18.4): S.line(D(Y_) - q, .006, .5, 1.8)
    wear(S, 'tur', p)
    S = Skin(K, 'rad'); Y_, T, P, L = RAD.grid(K); S.rgb[:] = np.array((122, 126, 124) if not p['worn'] else (138, 142, 140), float) * (1 + K.n('rad', 20, 20)[..., None] * .02); S.gl[:] = 80; S.me[:] = 0; S.line(D(Y_) - 4.62, .006, .5, 1.6); S.line(D(Y_) - 6.12, .006, .5, 1.6); wear(S, 'rad', p, g=1.4)
    S = Skin(K, 'tcab'); Y_, T, P, L = CAB.grid(K); x, z = P[..., 0], P[..., 2]; base(S, 'tcab', p, Y_, L, 14); g = tail_glass(Y_, x, z); S.window(g, .035, (150, 154, 156) if not p['worn'] else (176, 178, 174)); S.rivets(g - .05, Y_ + z, .045, .005, .4, (g > .01) & (g < .09)); S.line(D(Y_) - 16.72, .006, .5, 1.6); wear(S, 'tcab', p)
    K.fill('tcin', (26, 29, 28), 20, 0, .02, .05); K.cut(K.alpha, 'tcin')[:] = K.cut(K.alpha, 'tcab'); K.cut(K.rgb, 'tcin')[:] *= (.75 + .25 * (K.cut(K.alpha, 'tcab') > 128))[..., None]
    K.fill('door', p['c'], p['gl'], p['met'], .008, .012); S = Skin(K, 'door'); a, b = np.meshgrid((np.arange(420) + .5) / 420, (np.arange(220) + .5) / 220); S.rivets(np.minimum(np.minimum(a, 1 - a), np.minimum(b, 1 - b)) - .05, a + b, .03, .004, .25); S5.hatch(S, a, b, (.40, .56, .40, .62), .02); S.dirt(np.clip(b * .10 + K.n('door', 22, 5) * .05 - .04, 0, .25))
    K.save(nml=v == 'silver')


# ================================================================ геометрія
def warp(m, src, f, s=1):
    q = np.array((s, 1, 1))
    for t in src.tris: Z.add_tri(m, [np.asarray(f(np.array(p, float))) * q for p, _, _ in t], [n * q for _, n, _ in t], [u for _, _, u in t])


def halfw(B, y, z): return float(B.pos(np.array([y]), np.array([B.tz(y, z)]))[0, 0])


def nacelle(m, s, cover):
    """мотогондола ВК-1: круглий повітрозабірник з коком і перетинкою, ніша колеса знизу, сопло"""
    lo = Z.LOW; f = lambda p: (p[0] + CX(p[1]), p[1], p[2]); q = Mesh(); NAC.mesh(q, S5.mid(NAC), np.linspace(0, 1, 9 if lo else 23))
    DUCT.mesh(q, [Y(d) for d in ((4.95, 5.0, 5.12, 5.4, 6.2, 6.8) if not lo else (4.95, 5.12, 6.8))], np.linspace(0, 1, 9 if lo else 21), key='duct', flip=True, uvf=lambda y, t: Z.uv('duct', .5, .5))
    if cover: DUCT.cut(q, Y(5.06), 1, 'plug', N=10 if lo else 22, uvf=lambda p: Z.uv('plug', .5 + p[0] / 1.16, .5 + (p[2] - 2.43) / 1.16))
    else: DUCT.cut(q, Y(6.75), 1, 'dark', N=8, uvf=lambda p: Z.uv('dark', .5, .5))
    warp(m, q, f, s); c = np.array((s * CX(Y(5.6)), Y(5.6), 2.43))
    if not cover:
        turn(m, [(0, -.55), (.10, -.42), (.17, -.22), (.19, 0), (.19, .5)], 'duct', c + (0, .55, 0) - (0, .55, 0), (0, 1, 0), 14 if lo else 28, 40)
        if not lo: box(m, c[0] - .50, c[0] + .50, c[1] - .7, c[1] + .25, 2.41, 2.45, 'duct', .01)
    b = (s * CX(Y(12.9)), Y(12.9), 2.33); n = 16 if lo else 36; turn(m, [(.29, 0), (.285, .012), (.272, .004), (.262, -.05), (.26, -.6)], 'burn', b, (0, -1, 0), n, 40); disc(m, b[0], Y(12.4), b[2], .25, -1, 'dark', n)
    if not lo: turn(m, [(.14, -.55), (.12, -.4), (.06, -.2), (0, -.15)], 'burn', b, (0, -1, 0), 20, 40)


def wheel(m, x, y, r, w):
    tyre(m, x, y, r, r, w, 'hub', 28)
    if Z.LOW: return
    for g in (1, -1): q = Mesh(); disc(q, 0, 0, 0, r * .56, 1, 'hubd', 24); m.tris += moved(q, x + g * w * .45, y, r, -g * math.pi / 2).tris


def main_gear(m, s):
    """основна опора: одне велике колесо, стійка з вилкою з внутрішнього боку, підкіс уперед, бокові стулки ніші"""
    lo = Z.LOW; x = s * CX(0); wheel(m, x, 0, MR, MW); xi = x - s * (MW / 2 + .06)
    pipe(m, [(xi, 0, MR), (x, 0, MR)], .05, 'leg', 12); pipe(m, [(xi, .02, MR + .05), (xi, .06, .98)], .055, 'chrome' if not lo else 'leg', 14); pipe(m, [(xi, .06, .95), (xi + s * .05, .10, 1.36)], .085, 'leg', 16)
    for g in (-1, 1): S5.plate(m, [(1.32, Y(9.30), Y(8.25), 0), (1.12, Y(9.25), Y(8.3), g * .03), (1.02, Y(9.18), Y(8.4), g * .045)], abs(x) + g * .40, .02, 'door' if g > 0 else 'leg', 'leg' if g > 0 else 'door', s)
    if lo: return
    pipe(m, [(xi + s * .02, .12, 1.05), (xi + s * .10, 1.05, 1.36)], .04, 'leg', 10); pipe(m, [(xi, -.05, 1.15), (xi, -.20, 1.0), (xi, -.05, .80)], .026, 'leg', 8, bend=.03); box(m, *sorted((xi - .06, xi + .06)), -.10, .14, .55, .70, 'leg', .02)
    pipe(m, [(xi - s * .03, .08, 1.30), (xi - s * .04, .02, .70), (x - s * .10, .08, .62)], .010, 'black', 6, bend=.06)


def nose_gear(m):
    """передня опора: одне колесо на вилці, довга стійка з підкосом назад, бокові стулки"""
    lo = Z.LOW; y = NWY; wheel(m, 0, y, NR_, .19); S = y + .06
    for g in (-1, 1): pipe(m, [(g * .13, y, NR_), (g * .13, S, NR_ + .32)], .03, 'leg', 10)
    pipe(m, [(-.14, S, NR_ + .32), (.14, S, NR_ + .32)], .035, 'leg', 10); pipe(m, [(0, S, NR_ + .30), (0, S, 1.05)], .045, 'chrome' if not lo else 'leg', 14); pipe(m, [(0, S, 1.0), (0, S, 1.66)], .07, 'leg', 16)
    for g in (-1, 1): S5.plate(m, [(1.66, Y(2.9), Y(1.65), 0), (1.42, Y(2.88), Y(1.68), g * .05), (1.28, Y(2.85), Y(1.72), g * .07)], .33, .02, 'door', 'leg', g)
    if lo: return
    pipe(m, [(0, S - .02, 1.15), (0, S - .75, 1.60)], .035, 'leg', 10); pipe(m, [(0, S + .02, 1.02), (0, S + .22, .86), (0, S + .03, .70)], .024, 'leg', 8, bend=.03); turn(m, [(.0, -.05), (.06, -.04), (.07, .02), (.07, .04)], 'leg', (0, S + .10, 1.45), (0, 1, 0), 16, 40); disc(m, 0, S + .141, 1.45, .062, 1, 'glass', 16)


def bump(m, y, x, z, L, h, w, key='main', n=(1, 0, 0)):
    """каплеподібний обтічник на обшивці: довжина L, висота h, ширина w"""
    n = np.asarray(n, float) / np.linalg.norm(n); e = np.cross((0, 1, 0), n); c = np.array((x, y, z), float); A = np.linspace(0, math.pi, 5 if Z.LOW else 11); U = np.linspace(0, 1, 6 if Z.LOW else 11); G = [[c + (0, L * (.5 - u), 0) + e * w / 2 * math.cos(a) * k + n * (h * math.sin(a) * k - .012) for a in A] for u in U for k in (math.sqrt(max(0, 1 - (2 * u - 1) ** 2)),)]
    Z.grid(m, np.array(G), lambda p, n_, c_: Z.uv(key, .5 + .3 * (p[1] - y) / L, .5), centre=c - n * .05)


def seat(m, x, y, z, lo, back=True, yaw=0.):
    """крісло: чаша, подушка, спинка з заголовником, поручні, ремені"""
    q = Mesh()
    if lo: box(q, -.23, .23, y - .14, y, z - .1, z + .85, 'black'); box(q, -.23, .23, y, y + .46, z - .1, z + .1, 'cab')
    else:
        box(q, -.23, .23, y, y + .46, z - .14, z + .05, 'cab', .02); box(q, -.20, .20, y + .03, y + .44, z + .05, z + .11, 'cloth', .02); box(q, -.23, .23, y - .14, y - .02, z - .12, z + .70, 'cab', .02); box(q, -.19, .19, y - .03, y + .04, z + .08, z + .64, 'cloth', .02)
        if back: box(q, -.15, .15, y - .12, y + .02, z + .66, z + .90, 'yoke', .03)
        for s in (-1, 1): pipe(q, [(s * .10, y + .05, z + .12), (s * .10, y + .06, z + .40), (s * .08, y + .03, z + .66)], .018, 'pan', 4, flat_=(.024, .004)); pipe(q, [(s * .24, y + .40, z), (s * .245, y + .36, z + .22), (s * .245, y + .06, z + .24)], .016, 'black', 8, bend=.05)
    m.tris += moved(q, x, 0, 0, yaw).tris


def cockpit(m):
    """кабіна льотчика: обшивка, підлога, чорна дошка під козирком, штурвал, бокові пульти, крісло"""
    lo = Z.LOW; Q = lambda P, n, k, u=((0, 0), (1, 0), (1, 1), (0, 1)): face(m, P, n, [Z.uv(k, *q) for q in u]); z0 = 2.62; ya, yb = Y(4.85), Y(2.66); ys = [Y(d) for d in ((4.85, 4.3, 3.7, 3.1, 2.66) if not lo else (4.85, 2.66))]
    FUS.mesh(m, ys, np.linspace(FUS.tz(Y(3.5), z0 - .1), FUS.tz(Y(3.5), 3.22), 4 if lo else 7), inset=.04, flip=True, uvf=lambda y, t: Z.uv('cab', .5, .2 + .6 * float(t)))
    for y, n in ((ya, 1), (yb, -1)):
        zs = [z0 - .05, 2.9, 3.1, 3.22]; H = [max(halfw(FUS, y, z) - .04, 0) for z in zs]
        for (a, za), (b, zb) in zip(zip(H, zs), list(zip(H, zs))[1:]): Q([(-a, y, za), (a, y, za), (b, y, zb), (-b, y, zb)], (0, n, 0), 'cab')
        if n > 0: Q([(-.45, y, 3.22), (.45, y, 3.22), (.30, y, 3.66), (-.30, y, 3.66)], (0, 1, 0), 'cab')
    p, r = halfw(FUS, ya, z0) - .04, halfw(FUS, yb, z0) - .04; Q([(-p, ya, z0), (p, ya, z0), (r, yb, z0), (-r, yb, z0)], (0, 0, 1), 'cover')
    Y0 = Y(3.15); W = .45; X = np.linspace(-W, W, 5 if lo else 13); top = lambda x: 3.36 - .04 * abs(x / W) ** 3
    for a, b in zip(X, X[1:]):
        face(m, [(a, Y0 + .05, 2.80), (b, Y0 + .05, 2.80), (b, Y0 - .02, top(b)), (a, Y0 - .02, top(a))], (0, -.99, .13), [Z.uv('panel', .5 + x / 2 / W, (z - 2.80) / .56) for x, z in ((a, 2.80), (b, 2.80), (b, top(b)), (a, top(a)))])
        for e, g in ((.004, 1), (-.012, -1)): face(m, [(a, Y0 + .08, top(a) + e), (b, Y0 + .08, top(b) + e), (b, Y(2.78), top(b) + e - .02), (a, Y(2.78), top(a) + e - .02)], np.array((0, 0, g), float), [Z.uv('cover' if g > 0 else 'yoke', .5, .5)] * 4)
    seat(m, 0, Y(4.55), 2.80, lo)
    if lo: return
    c = np.array((0, Y(3.55), 3.12)); pipe(m, [(0, Y(3.62), z0), (0, Y(3.58), 2.85), (0, Y(3.55), 3.12)], .035, 'yoke', 12, bend=.05)
    for g in (-1, 1): pipe(m, [c, c + (g * .10, 0, .01), c + (g * .16, 0, .08), c + (g * .17, .01, .16)], .018, 'yoke', 8, bend=.04)
    box(m, -.02, .02, c[1] - .02, c[1] + .02, 3.12, 3.16, 'ared', .005)
    for s in (-1, 1):
        h = halfw(FUS, Y(3.8), 2.9) - .06; box(m, s * (h - .16), s * h, Y(4.5), Y(3.25), z0, 2.92, 'cab', .02); Q([(s * (h - .15), Y(4.48), 2.924), (s * (h - .01), Y(4.48), 2.924), (s * (h - .01), Y(3.27), 2.924), (s * (h - .15), Y(3.27), 2.924)], (0, 0, 1), 'cons')
        for i in range(2): x = s * (h - .08) + i * .04 * s; pipe(m, [(x, Y(3.85), 2.92), (x, Y(3.80), 3.06)], .008, 'steel', 6); box(m, x - .02, x + .02, Y(3.82), Y(3.78), 3.05, 3.10, 'yoke', .006)
        pipe(m, [(s * .17, Y(3.25), z0 + .02), (s * .17, Y(3.32), z0 + .12)], .03, 'black', 8)


def navigator(m):
    """кабіна штурмана в заскленому носі: обшивка з вирізами вікон, підлога, крісло, приціл ОПБ біля нижнього скла, прилади на борту"""
    lo = Z.LOW; Q = lambda P, n, k, u=((0, 0), (1, 0), (1, 1), (0, 1)): face(m, P, n, [Z.uv(k, *q) for q in u]); ya, yb = NAV; ys = [Y(d) for d in ((2.55, 2.2, 1.9, 1.64, 1.60, 1.34, 1.31, 1.05, 1.0, .8, .6, .48, .4, .3, .2, .1, .03) if not lo else (2.55, 1.9, 1.3, .8, .4, .03))]
    FUS.mesh(m, ys, np.linspace(0, 1, 13 if lo else 33), inset=.03, flip=True, uvf=lambda y, t: Z.uv('inn', (y - ya) / (yb - ya), t)); FUS.cut(m, ya, 1, 'cab', N=20, uvf=lambda p: Z.uv('cover', .5, .5), scale=.97)
    z0 = 1.98; F = [(y, max(halfw(FUS, y, z0) - .05, .02)) for y in (Y(2.5), Y(1.6), Y(.9))]
    for (a, p), (b, q) in zip(F, F[1:]): Q([(-p, a, z0), (p, a, z0), (q, b, z0), (-q, b, z0)], (0, 0, 1), 'cover')
    seat(m, 0, Y(2.05), 2.22, lo); box(m, .30, .58, Y(1.85), Y(1.25), 2.0, 2.45, 'yoke', .02); Q([(.295, Y(1.83), 2.10), (.295, Y(1.27), 2.10), (.295, Y(1.27), 2.43), (.295, Y(1.83), 2.43)], (-1, 0, 0), 'npan')
    if lo: return
    turn(m, [(0, -.22), (.09, -.22), (.10, -.05), (.075, 0), (.075, .18), (.10, .20), (.10, .26), (0, .27)], 'yoke', (0, Y(.95), 2.30), (0, .45, -.89), 20, 40); turn(m, [(.045, -.05), (.055, .06), (0, .06)], 'yoke', (0, Y(1.12), 2.58), (0, -.6, .8), 14, 40)
    box(m, -.58, -.34, Y(2.0), Y(1.2), 2.0, 2.36, 'yoke', .02); Q([(-.335, Y(1.98), 2.34), (-.335, Y(1.22), 2.34), (-.335, Y(1.22), 2.06), (-.335, Y(1.98), 2.06)], (1, 0, 0), 'cons', ((0, 0), (0, 1), (.6, 1), (.6, 0)))
    for s in (-1, 1): pipe(m, [(s * .45, Y(2.4), 2.80), (s * .40, Y(1.5), 2.86), (s * .30, Y(.8), 2.80)], .010, 'black', 6, bend=.1)


def gun(m, a, b, r=.028):
    """ствол гармати: кожух, перфорований рукав, дульний зріз"""
    a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); n = (b - a) / L; turn(m, [(r * 1.7, 0), (r * 1.7, L * .30), (r, L * .33), (r * .95, L * .90), (r * 1.35, L * .905), (r * 1.35, L), (r * .6, L), (r * .6, L * .94)], 'black', a, n, 9, 30)


def gunner(m, g):
    """кормова установка Іл-К6 з двома НР-23, кабіна стрільця: коробка з обшивкою зсередини, скло, приціл, поручні, спинка крісла"""
    lo = Z.LOW; m.tris += S5.body(TUR, 15, (0, 0)).tris
    for s in (-1, 1): gun(m, (s * .09, Y(18.30), 2.36), (s * .09, Y(19.78), 2.47), .03)
    ys = S5.mid(CAB) if not lo else list(CAB.S[:, 0]); ts = np.linspace(0, 1, 9 if lo else 25); CAB.mesh(m, ys, ts); CAB.mesh(m, ys, ts, inset=.02, flip=True, uvf=lambda y, t: Z.uv('tcin', (y - CAB.y0) / (CAB.y1 - CAB.y0), t))
    CAB.cut(m, CAB.y1, 1, 'tcab', N=10, uvf=lambda p: Z.uv('cab', .5, .5)); CAB.cut(g, CAB.y0, -1, 'tglass', N=10, uvf=lambda p: Z.uv('tglass', .5, .5))
    CAB.mesh(g, ys, ts, inset=.008, uvf=lambda y, t: Z.uv('tglass', .5, .5))
    if lo: return
    box(m, -.12, .12, Y(17.82), Y(17.62), 3.08, 3.30, 'yoke', .02); turn(m, [(0, -.05), (.04, -.05), (.05, .07), (0, .08)], 'yoke', (0, Y(17.84), 3.22), (0, -1, 0), 14, 40)
    for s in (-1, 1): pipe(m, [(s * .10, Y(17.6), 3.05), (s * .20, Y(17.70), 3.18), (s * .21, Y(17.78), 3.18)], .014, 'black', 6, bend=.03)
    box(m, -.20, .20, Y(16.92), Y(16.80), 3.0, 3.45, 'cover', .02); box(m, -.14, .14, Y(16.95), Y(16.90), 3.25, 3.42, 'cloth', .015)


def fittings(m):
    """мачта антени з тросом до кіля, приймач тиску, фари, вогні, носові гармати, обтічники"""
    lo = Z.LOW
    for s in (-1, 1):
        turn(m, [(0, -.08), (.03, -.06), (.042, 0), (.03, .07), (0, .09)], 'sred' if s < 0 else 'sgrn', (s * 10.70, Y(8.75), WZ(10.7)), (0, 1, 0), 12, 60)
        gun(m, (s * .56, Y(1.85), 1.95), (s * .56, Y(1.30), 1.95), .022)
        if lo: continue
        bump(m, Y(1.85), s * (halfw(FUS, Y(1.85), 2.62) - .01), 2.62, .55, .07, .10, 'main', (s, 0, .25)); 
        pipe(m, [(s * 10.45, Y(10.05), WZ(10.45)), (s * 10.45, Y(10.35), WZ(10.45))], .007, 'black', 5)
    if lo: return
    pipe(m, [(0, Y(4.62), 3.68), (0, Y(4.95), 4.10)], .018, 'steel', 8); pipe(m, [(0, Y(4.95), 4.10), (0, Y(18.30), 6.70)], .004, 'black', 4, bend=.01)
    pipe(m, [(-10.55, Y(8.5), WZ(10.55)), (-10.55, Y(7.6), WZ(10.55))], .022, 'steel', 8); pipe(m, [(-10.55, Y(7.6), WZ(10.55)), (-10.55, Y(7.30), WZ(10.55))], .010, 'chrome', 6)
    turn(m, [(.0, -.30), (.03, -.28), (.03, .25), (0, .45)], 'rail', (0, Y(18.65), 6.70), (0, -1, 0), 12, 40)
    turn(m, [(.05, 0), (.045, .05), (0, .08)], 'sred', (0, Y(7.5), 3.30), (0, 0, 1), 14, 50); turn(m, [(.05, 0), (.045, .05), (0, .08)], 'sred', (0, Y(12.5), 1.52), (0, 0, -1), 14, 50)
    pipe(m, [(0, Y(.62), 2.02), (0, Y(.30), 1.80)], .012, 'steel', 6); turn(m, [(0, -.12), (.03, -.10), (.03, .06), (0, .10)], 'white', (0, Y(14.5), 1.58), (0, 0, -1), 12, 40)
    for y, z in ((Y(15.5), 1.62), (Y(9.0), 1.50)): pipe(m, [(0, y, z + .02), (0, y - .05, z - .20)], .008, 'black', 6)
    turn(m, [(.05, 0), (.04, .04), (0, .05)], 'glass', (0, Y(18.0), 3.60), (0, 0, 1), 12, 40)


def build(v):
    lo = Z.LOW; m, g = Mesh(), Mesh(); ts = np.linspace(0, 1, 13 if lo else 33); S = sorted(FUS.S[:, 0])
    ys = S if lo else sorted({*S, *[Y(d) for d in (.03, .1, .2, .4, .48, .65, 1.03, 1.31, 1.34, 1.6, 1.64, 2.25, 2.66, 3.25, 4.4, 4.6, 5.5, 6.5, 7.0, 8.45, 9.3, 10.3, 11.0, 13.5, 14.5, 15.5, 16.2, 16.95, 17.2, 17.43, 17.49, 17.7, 17.88)]})
    FUS.mesh(m, [float(y) for y in ys], ts); FUS.cut(m, FUS.y0, -1, 'under', N=10, uvf=lambda p: Z.uv('under', .5, .5)); yk = S5.mid(CAN); tk = np.linspace(CAN.tz(Y(3.8), 3.12), 1, 9 if lo else 31); f = lambda k: lambda y, t: Z.uv(k, .5, min(max(float(t), .05), .95))
    CAN.mesh(m, yk, tk); CAN.mesh(m, yk, tk, inset=.025, flip=True, uvf=lambda y, t: Z.uv('cani', (y - CAN.y0) / (CAN.y1 - CAN.y0), t))
    yn = [Y(d) for d in ((1.64, 1.60, 1.34, 1.31, 1.05, 1.0, .8, .6, .48, .4, .3, .2, .1, .03, 0) if not lo else (1.64, 1.3, 1.0, .5, .2, 0))]
    for i, fl in ((.014, True), (.007, False)): CAN.mesh(g, yk, tk, inset=i, flip=fl, uvf=f('glass')); FUS.mesh(g, yn, ts, inset=i, flip=fl, uvf=f('nglass'))
    m.tris += S5.body(RAD, 15, (0, 0)).tris; WING.mesh(m, 16); STAB.mesh(m, 12); FIN.mesh(m, 16, sides=(1,)); cockpit(m); navigator(m); nose_gear(m); gunner(m, g); fittings(m)
    for s in (-1, 1): nacelle(m, s, v == 'silver'); main_gear(m, s)
    return m, g


def export(v, lods):
    def get(i):
        if Z.LOW not in CACHE: CACHE[Z.LOW] = build(v)
        return CACHE[Z.LOW][i].tris
    CACHE.clear(); K.name = 'il28_' + v; K.export('aircraft/' + K.name, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


if __name__ == '__main__':
    for v in sys.argv[2:] or ('silver', 'grey'): tex(v); export(v, LODS)
