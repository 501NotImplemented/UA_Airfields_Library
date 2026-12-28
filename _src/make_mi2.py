"""Вертоліт Мі-2 на стоянці без чохла: aircraft/mi2_white (біло-синій), mi2_yellow (жовто-червоний, санітарна авіація), mi2_crimson (малиново-синій).

Розміри: гвинт 14,5 м, кермовий гвинт 2,7 м, колія 3,05 м, стабілізатор 1,85 м - https://en.wikipedia.org/wiki/Mil_Mi-2.
Обводи зняті з проєкцій Мі-2 WSK PZL-Świdnik і Мі-2Х (the-blueprints.com, лише обміри за масштабною лінійкою), ширини - з виду спереду й плану; деталі - з фото Wikimedia Commons
(«Mi-2 in Kyiv», «Mi-2 Kyiv Museum 2018 G1», «Mil Mi-2 SN-02XP MLP 08», «WSK Mi-2FM MLP 03», «Mi-2 cockpit», «Mi-2 cockpit Kosice», «Mi-2(SP-SXA)», «Mi2 MSB in Poland») та оглядів ipms.nl і net-maquettes.com.
Плече кермового гвинта 8,82 м: довжина з гвинтами 17,42 м мінус радіуси 7,25 і 1,35 м; те саме відношення ніс/плече 0,345 дають силует Commons «Mil Mi-2 side-view silhouette» і «Mil Mi-2 schema» (обміри кресленика давали 8,44 м, і диски гвинтів перетиналися б).
Припущення: перерізи між виміряними шпангоутами, висота підлоги, місце лав у салоні, провис лопатей 0,58 м на кінці. Реєстрацій, написів, емблем і знаків СРСР немає, на балці прапорець України.
Осі: x праворуч, y ніс, z вгору; вісь несного гвинта в нулі. Запуск: python make_mi2.py [тека виводу] [white yellow crimson]"""
import math
import sys

import cv2
import numpy as np

import make_skp11 as Z
import airframe
from airframe import Body, Skin, Wing, blade, soft
from asset_kit import Kit, Mesh, face, made, moved, sheet, turn
from make_aeroclub import beads, common, flag, tyre
from make_stand_equipment import box, pipe

NOSE = 3.08; ARM = .38                                                                   # балку подовжено на ARM проти обмірів кресленика (плече кермового гвинта 8,82 м, див. докстрінг)
DN = lambda d: NOSE - (d + ARM * np.clip((np.asarray(d, float) - 5.36) / 3.64, 0, 1))[()]  # розтяг лише між шпангоутами d = 5,36 і 9,0, далі зсув
_D = np.linspace(-1, 13, 2801); UN = lambda y: np.interp(NOSE - np.asarray(y), NOSE - DN(_D), _D)   # обернене: d за y
#                                                    # d - відстань від носа
REG = {'fusR': (0, 0, 4096, 960), 'fusL': (0, 960, 4096, 960), 'cowl': (0, 1920, 1600, 800), 'inner': (1600, 1920, 1300, 640), 'cowlf': (2900, 1920, 480, 360), 'panel': (3380, 1920, 512, 372),
       'pyl': (0, 2720, 900, 260), 'spine': (900, 2720, 2048, 150), 'stt': (0, 2980, 460, 340), 'stb': (460, 2980, 460, 340), 'blade': (900, 2870, 2048, 80), 'tblade': (920, 2960, 700, 80), 'tank': (920, 3040, 900, 460),
       'collar': (1820, 2960, 460, 200), 'floor': (1820, 3160, 512, 340), 'seat': (2332, 2960, 256, 256), 'wall': (2332, 3216, 512, 284), 'wheel': (2588, 2960, 256, 256), 'nac': (2950, 2560, 256, 256),
       'rubber': (3206, 2560, 64, 64), 'glass': (3270, 2560, 64, 64), 'dark': (3334, 2560, 64, 64), 'lred': (3398, 2560, 64, 64), 'lgrn': (3462, 2560, 64, 64), 'plug': (3526, 2560, 64, 64), 'hub': (3206, 2624, 256, 192), 'side': (3462, 2624, 256, 192),
       'steel': (2950, 2820, 1024, 48), 'black': (2950, 2868, 1024, 48), 'main': (2950, 2916, 1024, 48), 'trim': (2950, 2964, 1024, 48), 'alu': (2950, 3012, 1024, 48), 'gear': (2950, 3060, 1024, 48), 'yel': (2950, 3108, 1024, 48)}
K = Kit('mi2_white', REG, 4096, 3520, ('steel', 'black', 'main', 'trim', 'alu', 'gear', 'yel'), 22); K.nml = 'mi2'
# корпус із хвостовою балкою: (d, низ, верх, рівень найбільшої ширини, півширина, опуклість верху, низу)
ST = ((0, 1.01, 1.05, 1.03, .02, 2, 2), (.012, .94, 1.105, 1.03, .13, 2, 2), (.03, .89, 1.14, 1.03, .205, 2.1, 2), (.08, .81, 1.19, 1.03, .325, 2.2, 2.1), (.16, .725, 1.24, 1.03, .43, 2.3, 2.2), (.30, .625, 1.285, 1.03, .53, 2.4, 2.4), (.40, .57, 1.345, 1.03, .565, 2.3, 2.6), (.50, .53, 1.50, 1.04, .595, 2.1, 2.8),
      (.64, .505, 1.70, 1.05, .625, 2.1, 3.0), (.78, .495, 1.86, 1.07, .643, 2.2, 3.1), (.92, .487, 1.955, 1.08, .655, 2.35, 3.2), (1.10, .48, 2.03, 1.10, .663, 2.5, 3.3), (1.5, .475, 2.11, 1.11, .672, 2.7, 3.4), (2.5, .47, 2.15, 1.12, .675, 2.75, 3.4), (3.4, .475, 2.16, 1.13, .665, 2.7, 3.2),
      (3.9, .495, 2.165, 1.16, .632, 2.6, 2.9), (4.3, .555, 2.17, 1.22, .578, 2.5, 2.6), (4.65, .665, 2.165, 1.31, .515, 2.4, 2.4), (5.0, .92, 2.15, 1.47, .432, 2.3, 2.2), (5.22, 1.20, 2.14, 1.64, .372, 2.2, 2.1), (5.36, 1.40, 2.135, 1.76, .345, 2.1, 2.1), (5.6, 1.43, 2.13, 1.775, .335, 2.1, 2.1),
      (7.0, 1.52, 2.10, 1.81, .287, 2.1, 2.1), (8.5, 1.61, 2.055, 1.835, .235, 2.1, 2.1), (9.5, 1.675, 2.025, 1.85, .195, 2, 2), (9.80, 1.71, 2.02, 1.865, .182, 2, 2), (9.92, 1.765, 1.99, 1.875, .135, 2, 2), (9.98, 1.84, 1.925, 1.88, .05, 2, 2))
BODY = Body([(DN(d), *q) for d, *q in ST], 'fusR')
COWL = Body([(DN(d), 1.85, *q) for d, *q in ((1.02, 2.40, 2.12, .43, 2.6, 2.4), (1.06, 2.45, 2.12, .452, 2.4, 2.4), (1.13, 2.545, 2.12, .472, 2.3, 2.4), (1.23, 2.65, 2.12, .487, 2.2, 2.4), (1.36, 2.72, 2.12, .497, 2.2, 2.4), (1.8, 2.785, 2.12, .505, 2.2, 2.4), (2.4, 2.86, 2.12, .508, 2.2, 2.4), (2.85, 2.89, 2.12, .50, 2.15, 2.4),
                                             (3.3, 2.88, 2.12, .475, 2.1, 2.4), (3.7, 2.79, 2.12, .425, 2, 2.4), (4.0, 2.65, 2.12, .355, 2, 2.4), (4.3, 2.43, 2.10, .255, 2, 2.2), (4.52, 2.24, 2.05, .165, 2, 2), (4.62, 2.17, 2.02, .12, 2, 2))], 'cowl')
COLLAR = Body([(DN(d), *q) for d, *q in ((2.40, 2.72, 2.862, 2.78, .16, 2, 2), (2.58, 2.72, 2.90, 2.78, .245, 2.1, 2), (2.76, 2.70, 2.95, 2.77, .29, 2.3, 2), (2.95, 2.68, 2.985, 2.76, .31, 2.5, 2), (3.4, 2.62, 3.0, 2.72, .31, 2.5, 2), (3.55, 2.60, 2.97, 2.70, .295, 2.3, 2), (3.68, 2.58, 2.86, 2.66, .25, 2.1, 2), (3.80, 2.56, 2.74, 2.62, .16, 2, 2))], 'collar')
SPINE = Body([(DN(d), *q) for d, *q in ((4.45, 2.02, 2.285, 2.10, .135, 3.2, 2), (5.4, 2.0, 2.26, 2.08, .132, 3.2, 2), (7.5, 1.96, 2.20, 2.03, .125, 3.2, 2), (9.45, 1.90, 2.135, 1.97, .115, 3, 2), (9.75, 1.90, 2.09, 1.97, .10, 2.4, 2), (9.84, 1.92, 2.0, 1.96, .06, 2, 2))], 'spine')
PYL = Body([(-s, -b, b, 0, a, 2, 2) for s, a, b in ((-.16, .10, .10), (-.08, .165, .15), (.04, .182, .168), (.5, .160, .150), (1.2, .130, .125), (1.86, .105, .105), (1.96, .10, .10))], 'pyl')
PA, PP = math.radians(29.5), (0, DN(9.76), 1.872)                                          # кут і початок кільової балки
TIP = (0, PP[1] - 2.02 * math.cos(PA), PP[2] + 2.02 * math.sin(PA))                        # редуктор кермового гвинта
STAB = Wing([(0, (0, DN(9.02), 1.835), .70, .11, -.16), (.18, (.18, DN(9.02), 1.835), .70, .11, -.16), (.80, (.80, DN(9.06), 1.842), .52, .10, -.16)], 'stt', 'stb', (0, 0, 1), 0, .125, .45)
HZ = 3.42                                                                                # площина несного гвинта
WINS = ([(1.93, 1.23), (2.42, 1.23), (2.42, 1.745), (1.93, 1.745)], [(2.83, 1.23), (3.30, 1.23), (3.30, 1.745), (2.83, 1.745)], [(3.51, 1.225), (4.23, 1.225), (4.23, 1.68), (3.51, 1.68)])
WDOOR = [(.885, 1.155), (1.535, 1.155), (1.535, 1.71), (1.17, 1.71)]; CHIN = [(.05, 1.10), (.56, 1.13), (.675, .98), (.625, .72), (.46, .61), (.28, .67), (.10, .88)]
PAL = {'white': dict(base=(226, 228, 224), two=(20, 70, 160), gear=(196, 200, 200), nose=(20, 70, 160)), 'yellow': dict(base=(232, 178, 20), two=(196, 34, 28), gear=(214, 166, 26), nose=(232, 178, 20)), 'crimson': dict(base=(140, 22, 62), two=(52, 92, 138), gear=(70, 76, 82), nose=(52, 92, 138))}
CACHE = {}


# ================================================================ текстура
def sdf(poly, a, b, r=0.):
    """airframe.sdf лише в околі многокутника (0,2 м), далі 1: на великих ділянках разів у десять швидше"""
    a, b = np.broadcast_arrays(a, b); P = np.array(poly, float); (x0, y0), (x1, y1) = P.min(0) - .2, P.max(0) + .2; i = np.nonzero((a > x0) & (a < x1) & (b > y0) & (b < y1)); D = np.ones(a.shape); D[i] = airframe.sdf(poly, a[i], b[i], r); return D


def glazing(dn, ax, z):
    """відстань до скління кабіни (усередині від'ємна): лобові шибки, підборіддя, двері, салон"""
    lo, up = np.interp(ax, [0, .6], [1.365, 1.30]), np.interp(ax, [0, .55], [1.845, 1.76]); w = np.maximum.reduce([lo - z, z - up, .034 - ax, dn - np.interp(z, [1.3, 1.78], [.80, 1.005]), .30 - dn])
    c = np.maximum(sdf(CHIN, dn, z, .07), .40 - ax); D = [w, c]; side = np.where(ax > .3, 0, 1); return D, [sdf(WDOOR, dn, z, .075) + side] + [sdf(q, dn, z, .075) + side for q in WINS]


def paint(S, v, dn, ax, z, part):
    """ліврея в координатах вертольота: part - fus, cowl, spine, pyl"""
    p = PAL[v]; W, two = (232, 234, 230), p['two']
    if v == 'white':
        if part == 'fus':
            c = np.interp(dn, [.35, .7, 1.1, 1.6, 2.1, 2.7], [.50, .56, .69, .87, 1.03, 1.17]); S.area(soft(np.minimum(1.215 - z, z - c)), two); c2 = np.interp(dn, [.7, 1.2, 1.7, 2.4, 3.2], [.44, .52, .68, .92, 1.10]); S.area(soft(np.minimum(c2 - z, z - c2 + np.interp(dn, [1.0, 1.8, 3.2], [.16, .13, .02]))) * (dn > .8), two)
            S.area(soft(np.minimum(z - np.interp(dn, [.9, 5.4, 9.7], [1.885, 1.925, 1.95]), dn - .93)), two)
        elif part == 'cowl': a = dn - np.interp(z, [2.0, 2.2, 2.4, 2.55, 2.64, 2.72, 2.80, 2.90], [2.98, 2.98, 2.92, 2.78, 2.58, 2.25, 1.75, 1.35]); S.area(soft(np.maximum(a, 2.075 - z)), two)
        else: S.area(np.ones(z.shape), two)
    elif v == 'yellow':
        BL = (24, 62, 134)
        if part == 'fus':
            e = np.minimum(dn - .95 - (z - .5) * 1.25, 2.55 + (z - .5) * 1.55 - dn); S.area(soft(e + .09), BL); S.area(soft(e), two)
            a = np.minimum(dn - 7.2 - (z - 1.8) * 1.4, 7.75 + (z - 1.8) * 1.4 - dn); S.area(soft(a + .09), BL); S.area(soft(a), two)
        elif part == 'cowl': e = np.minimum(dn - .95 - (z - .5) * 1.25, 2.55 + (z - .5) * 1.55 - dn); S.area(soft(e + .09), BL); S.area(soft(e), two)
    else:
        if part == 'fus':
            a = np.minimum.reduce([z - .93, 1.885 - z, 4.28 + (z - .93) * .75 - dn]); S.area(soft(a), two)
            for o in (.005, .068): S.area(soft(np.minimum(a + o + .042, -a - o)), W)
            b = np.where(dn > 4.7, z - np.interp(dn, [4.7, 9.7], [1.90, 1.905]), -1); S.area(soft(b), two); S.area(soft(.012 - np.abs(b + .03)) * (dn > 5.0), W)
        elif part == 'cowl': a = np.minimum.reduce([2.52 - z, dn - 2.05 - (2.5 - z) * .7]); S.area(soft(a), two); S.area(soft(.012 - np.abs(a + .02)), W)
        elif part == 'spine': S.area(np.ones(z.shape), two)


def panel(d, w, h):
    """приладова дошка за фото з Кошице: бірюзова, три ряди приладів, унизу пульти"""
    d.rectangle([0, 0, w, h], fill=(38, 40, 40)); d.rounded_rectangle([9, 9, w - 9, h - 2], 26, fill=(26, 142, 132)); u = w / 6.3
    def dial(x, y, r, a, c=(16, 17, 17)):
        X, Y, R = x * u, y * u, r * u; d.ellipse([X - R - 3, Y - R - 3, X + R + 3, Y + R + 3], fill=(30, 32, 32)); d.ellipse([X - R, Y - R, X + R, Y + R], fill=c, outline=(120, 122, 118), width=1)
        for i in range(10): q = math.radians(130 + i * 31); d.line([X + R * .72 * math.cos(q), Y + R * .72 * math.sin(q), X + R * .92 * math.cos(q), Y + R * .92 * math.sin(q)], fill=(224, 222, 206), width=1)
        d.line([X, Y, X + R * .7 * math.cos(a), Y + R * .7 * math.sin(a)], fill=(236, 232, 214), width=2)
    for x, y, r, a in ((1.0, .62, .33, 1), (1.85, .62, .33, 4), (2.72, .62, .35, 2), (3.6, .62, .35, 5), (4.5, .64, .27, 3), (5.1, .70, .20, 1), (.62, 1.62, .28, 2), (2.45, 1.62, .34, 0), (3.25, 1.68, .36, 4), (4.05, 1.68, .36, 4.4), (1.1, 2.45, .28, 5), (1.72, 2.45, .24, 1), (2.38, 2.45, .33, 3), (3.12, 2.45, .27, 2), (3.8, 2.55, .26, 4), (4.42, 2.55, .26, 1), (3.35, 3.42, .33, 2)): dial(x, y, r, a)
    for x in (1.45, 5.15): R = .50 * u; X, Y = x * u, 1.62 * u; d.rounded_rectangle([X - R, Y - R, X + R, Y + R], 14, fill=(24, 26, 26)); d.pieslice([X - R * .75, Y - R * .75, X + R * .75, Y + R * .75], 180, 360, fill=(70, 104, 128)); d.pieslice([X - R * .75, Y - R * .75, X + R * .75, Y + R * .75], 0, 180, fill=(92, 72, 50)); d.line([X - R * .5, Y, X + R * .5, Y], fill=(236, 232, 214), width=2)
    for x0, x1 in ((.35, 1.62), (1.72, 2.88)): d.rectangle([x0 * u, 3.0 * u, x1 * u, 3.62 * u], fill=(30, 32, 33)); [d.ellipse([(x0 + .16 + .28 * i) * u - 5, (3.16 + .28 * j) * u - 5, (x0 + .16 + .28 * i) * u + 5, (3.16 + .28 * j) * u + 5], fill=(150, 152, 148)) for i in range(4) for j in range(2)]
    for x, y in ((.38, .85), (3.95, .95), (2.45, 1.12), (.45, 2.1), (.66, 2.1)): d.rectangle([x * u, y * u, (x + .18) * u, (y + .2) * u], fill=(196, 190, 170), outline=(20, 20, 20))


def tex(v):
    p = PAL[v]; K.name = 'mi2_' + v; K.alpha[:] = 255; K.rel[:] = 0; base, two = p['base'], p['two']; common(K)
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((205, 215, 224), (160, 172, 184), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 36; K.cut(K.gloss, 'glass')[:] = 235
    K.fill('inner', (168, 170, 160), 40, 0, .02, .03); K.fill('wall', (160, 162, 152), 40); K.fill('floor', (96, 88, 78), 50, 0, .04, .05); K.fill('lgrn', (24, 120, 60), 200); K.fill('plug', (168, 44, 30), 40, 0, .05, .06); K.fill('seat', (104, 104, 98), 40, 0, .03, .04); K.fill('side', (152, 160, 162), 60)
    for k, c, r, q in (('steel', (120, 122, 120), 1.6, 120), ('black', (34, 34, 33), 2.3, 0), ('main', base, 2.4, 0), ('trim', two, 2.4, 0), ('alu', (172, 174, 174), 2.2, 140), ('gear', p['gear'], 2.2, 0), ('yel', (222, 170, 28), 2.2, 0)): K.paint(k, c, r, .06, 110, q)
    for k in ('cowl', 'pyl', 'spine', 'stt', 'stb', 'tank', 'collar', 'cowlf', 'nac', 'fusR', 'fusL'): K.fill(k, base, 160, 0, .008, .022)
    K.fill('hub', (134, 146, 150), 120, 60, .03, .05); K.fill('wheel', (146, 150, 150), 90, 60, .02, .03)
    # корпус: правий і лівий борти
    Y, T, P, L = BODY.grid(K); dn = UN(Y); ax, z = P[..., 0], P[..., 2]; G, Wn = glazing(dn, ax, z); gl = np.minimum.reduce(G + Wn); out = gl > .035; hull = dn < 5.3; cap = lambda q: np.where(ax > .3, q, 1)
    for k in ('fusR', 'fusL'):
        S = Skin(K, k); left = k == 'fusL'; paint(S, v, dn, ax, z, 'fus')
        for q in (.66, 1.63, 2.63, 3.36, 4.66, 5.33, 6.05, 6.75, 7.45, 8.15, 8.85, 9.55): ok = out & ((z < 1.3) | (dn > .9)); S.line(dn - q, .004, .32, 1.2, ok); S.rivets(dn - q + .018, L, .032, .0042, .17, ok); S.rivets(dn - q - .018, L, .032, .0042, .17, ok)
        for q, a, b in ((1.90, 1.0, 5.3), (.60, .5, 4.5), (1.80, 5.35, 9.7), (1.14, 1.65, 4.6)): e = out & (dn > a) & (dn < b); S.line(z - q, .004, .28, 1, e & (q != 1.14)); S.rivets(z - q - .016, dn, .034, .0042, .15, e)
        for q in (2.0, 2.33, 3.0, 3.7, 4.0, 4.33): S.rivets(dn - q, L, .038, .0038, .10, out & hull & (z < 1.18))
        for d_ in G: S.window(d_, .026, (54, 56, 56) if v != 'yellow' else (70, 60, 40)); S.rivets(d_ - .036, dn + z, .045, .0042, .22)
        for d_ in Wn: S.window(d_, .020, (44, 46, 46))
        S.area(soft(.005 - np.abs(Wn[0] + .012)), (172, 174, 174))
        S.line(cap(sdf([(.80, .60), (1.42, .60), (1.605, .78), (1.605, 1.79), (1.11, 1.79), (.80, 1.24)], dn, z, .06)), .006, .62, 2.4)                                 # двері кабіни
        if left: S.line(cap(sdf([(3.40, .62), (4.60, .66), (4.60, 1.79), (3.40, 1.79)], dn, z, .22)), .006, .62, 2.4)                                               # двері салону - лише ліворуч
        else: S.line(cap(sdf([(1.92, .72), (2.62, .72), (2.62, 1.18), (1.92, 1.18)], dn, z, .02)), .004, .42, 1.5); S.line(cap(sdf([(1.97, .92), (2.24, .92), (2.24, 1.13), (1.97, 1.13)], dn, z, .02)), .004, .42, 1.5); S.line(cap(np.hypot(dn - 2.45, z - 1.02) - .06), .004, .5, 1.5)
        S.line(cap(np.hypot(dn - 1.74, z - .77) - .05), .004, .5, 1.6); S.line(cap(np.hypot(dn - 6.2, z - 1.83) - .09), .004, .4, 1.4)
        for zz in (1.34, 1.49): S.area(soft(.024 - np.abs(z - zz - (dn - 4.85) * .08), .01) * soft(.13 - np.abs(dn - 4.87), .01) * (ax > .3), (40, 40, 38), 40)             # жалюзі за салоном
        S.line(sdf([(-1, .84), (.52, .84), (.52, 1.21), (-1, 1.21)], np.where(dn < .5, ax * 1.28, 9), z, .10), .005, .5, 2, dn < .5); S.line(sdf([(-1, .64), (.19, .64), (.19, .80), (-1, .80)], np.where(dn < .6, ax, 9), z, .03), .004, .5, 1.6, dn < .6)     # люки акумуляторів і фари
        flag(S, (dn - 5.55) if left else 5.83 - dn, z - 1.60, .28, .17)
        S.dirt(np.clip(K.n(k, 40, 14) * .06 + np.interp(z, [.5, .85], [.20, 0]) - .03, 0, .28) * hull); S.dirt(np.clip(K.n(k, 60, 8) * .08 + np.interp(dn, [2.2, 3.2, 6, 9], [0, .10, .06, 0]) - .06, 0, .16) * (z > 1.7))
    # внутрішня обшивка з тими самими прорізами: лише до d = 4,62
    a = K.cut(K.alpha, 'fusR'); W = a.shape[1]; c0 = int((DN(4.62) - BODY.y0) / (BODY.y1 - BODY.y0) * W); _, _, w, h = K.reg['inner']; K.cut(K.alpha, 'inner')[:] = np.where(cv2.resize(a[:, c0:].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) < 128, 0, 255)
    S = Skin(K, 'inner'); uu = np.arange(w)[None] / w * 4.62 * np.ones((h, 1)); vv = np.arange(h)[:, None] / h * 2.4 * np.ones((1, w))
    for q in np.arange(.4, 4.6, .42): S.line(uu - q, .012, .22, 1.5); S.rivets(uu - q + .03, vv, .06, .006, .2)
    # капот
    S = Skin(K, 'cowl'); Y, T, P, L = COWL.grid(K, 'cowl'); dn = UN(Y); ax, z = P[..., 0], P[..., 2]; paint(S, v, dn, ax, z, 'cowl'); gr = np.where(dn < 1.6, sdf([(-.135, 2.44), (.135, 2.44), (.135, 2.685), (-.135, 2.685)], ax, z, .09), 1); ok = gr > .02
    for q in (1.84, 2.47, 3.77, 4.18): S.line(dn - q, .005, .5, 2, ok); S.rivets(dn - q + .02, L, .034, .0042, .18, ok); S.rivets(dn - q - .02, L, .034, .0042, .18, ok)
    e = (dn < 1.84) & ok; S.line(z - 2.43, .005, .5, 2, e & (ax > .2)); S.rivets(z - 2.455, dn, .034, .0042, .17, e & (ax > .2)); S.line(ax - .20, .004, .45, 1.6, e & (z > 2.43)); S.rivets(ax - .22, L, .034, .0042, .17, e & (z > 2.43))
    e = np.hypot(dn - 3.28, z - 2.66); S.line(np.where(ax > .1, e - .10, 1), .005, .5, 1.8); S.line(np.where(dn > 4, np.hypot(dn - 4.28, z - 2.24) - .085, 1), .004, .45, 1.6)
    m = np.where(ax > .2, sdf([(2.27, 2.14), (2.42, 2.14), (2.40, 2.42), (2.25, 2.42)], dn, z, .03), 1); S.area(soft(-m), (36, 36, 34), 30); S.line(np.sin((dn + z) * 180) * .006, .003, .4, 1, m < 0); S.line(np.sin((dn - z) * 180) * .006, .003, .4, 1, m < 0); S.line(m, .006, .4, 2)      # сітка
    for zz in (2.52, 2.215): q = np.where(ax > .1, np.hypot(dn - 2.07, z - zz) - .125, 1); S.area(soft(-q), (22, 21, 20), 20); S.dirt(np.clip(.22 - np.abs(z - zz + (dn - 2.2) * .1), 0, .2) * 1.6 * np.interp(dn, [2.15, 2.3, 3.2], [0, 1, 0]), (46, 42, 38))      # вирізи й кіптява
    S.area(soft(-gr), (20, 20, 19), 20); S.line(gr, .012, .3, 2.5); S.dirt(np.clip(K.n('cowl', 40, 14) * .07 - .03, 0, .12))
    S = Skin(K, 'cowlf'); _, _, w, h = K.reg['cowlf']; yy, xx = np.mgrid[0:h, 0:w]; x = (xx / w - .5) * 1.0; z = 2.50 - yy / h * .70; paint(S, v, np.full(z.shape, 1.02), np.abs(x), z, 'cowl')
    for s in (-1, 1): m = sdf([(s * .02, 2.10), (s * .125, 2.10), (s * .125, 2.31), (s * .02, 2.31)], x, z, .03); S.area(soft(-m), (52, 54, 52), 40); S.line(np.sin((x + z) * 200) * .006, .003, .5, 1, m < 0); S.line(np.sin((x - z) * 200) * .006, .003, .5, 1, m < 0); S.line(m, .005, .4, 2)
    for s in (-1, 1): S.line(x - s * .17, .004, .5, 1.8); S.rivets(x - s * .185, z, .034, .0042, .18)
    S.line(z - 2.36, .004, .4, 1.5, np.abs(x) < .17)
    # комір щогли, гребінь, кільова балка, стабілізатор
    S = Skin(K, 'collar'); Y, T, P, L = COLLAR.grid(K, 'collar'); paint(S, v, np.full(Y.shape, 3.6), P[..., 0], np.full(Y.shape, 2.9), 'cowl'); [S.line(Y - DN(q), .004, .4, 1.5) for q in (2.93, 3.55)]
    S = Skin(K, 'spine'); Y, T, P, L = SPINE.grid(K, 'spine'); dn = UN(Y); paint(S, v, dn, P[..., 0], P[..., 2], 'spine')
    for q in (5.2, 6.0, 6.8, 7.6, 8.4, 9.2): S.line(dn - q, .005, .5, 1.8); S.rivets(dn - q + .02, L, .03, .004, .16)
    for q in np.arange(4.8, 9.6, .4): S.area(np.where(np.abs(P[..., 2] - np.interp(dn, [4.5, 9.7], [2.19, 2.04])) < .014, soft(.02 - np.abs(dn - q)), 0), (70, 72, 72))
    S = Skin(K, 'pyl'); Y, T, P, L = PYL.grid(K, 'pyl'); s = -Y; paint(S, v, 9.8 + s, P[..., 0], P[..., 2], 'pyl'); S.line(s - .10, .008, .6, 2.5); S.line(s - .16, .004, .4, 1.5)
    for q in (.13, .5, .95, 1.4, 1.8): S.rivets(s - q, L, .03, .0042, .18)
    S.line(P[..., 2], .004, .3, 1, s > .16)
    for k in ('stt', 'stb'):
        S = Skin(K, k); s, c, _ = STAB.grid(K, k); q = c * STAB.ch(s)
        if v == 'white': S.area(np.ones(s.shape), two)
        for f in (.25, .45, .65, .82): S.line(s - f, .004, .28, 1); S.rivets(s - f, q, .034, .004, .14)
        S.line(q - .42 * STAB.ch(s), .004, .3, 1); S.dirt(np.clip(K.n(k, 14, 10) * .1 - .03, 0, .12))
    # лопаті, бак, обичайка забірника, диск, маточина
    K.fill('blade', (44, 46, 48), 50, 0, .02, .05); S = Skin(K, 'blade'); _, _, w, h = K.reg['blade']; u = np.ones((h, 1)) * (np.arange(w)[None] / w); vv = np.arange(h)[:, None] / h * np.ones((1, w)); S.area(u > .965, (222, 172, 30), 90); S.area(((vv > .80) & (u > .2) & (u < .965)) * .5, (92, 94, 94), 90, 80)
    for f in np.linspace(.24, .94, 19): S.line((u - f) * 7.25, .010, .35, .8, vv < .75)
    K.fill('tblade', (38, 40, 42), 80, 20); S = Skin(K, 'tblade'); _, _, w, h = K.reg['tblade']; u = np.ones((h, 1)) * (np.arange(w)[None] / w); [S.area((u > a) & (u <= b), c, 90) for a, b, c in ((.76, .84, (196, 30, 26)), (.84, .92, (232, 232, 226)), (.92, 1.01, (196, 30, 26)))]
    S = Skin(K, 'tank'); _, _, w, h = K.reg['tank']; uu = np.arange(w)[None] / w * np.ones((h, 1)) * 1.86; vv = np.arange(h)[:, None] / h * np.ones((1, w))
    if v == 'white': S.area(np.ones(uu.shape), (226, 228, 224))
    for q in (.30, .93, 1.56): S.line(uu - q, .005, .5, 2); S.rivets(uu - q + .02, vv * 1.63, .034, .004, .14)
    S.line((vv - .25) * 1.63, .004, .4, 1.4); S.dirt(np.clip(K.n('tank', 40, 14) * .07 - .03, 0, .12))
    S = Skin(K, 'nac'); _, _, w, h = K.reg['nac']; uu = np.arange(w)[None] / w * np.ones((h, 1)); S.line(uu - .62, .012, .5, 1.5); K.fill('nac', base, 150) if v == 'crimson' else None
    def wheel(d, w, h):
        c = w / 2; C = lambda r, **k: d.ellipse([c - r * c, c - r * c, c + r * c, c + r * c], **k); C(.96, outline=(92, 94, 94), width=4); C(.62, outline=(104, 108, 108), width=4); C(.30, fill=(124, 128, 128), outline=(70, 72, 72), width=3)
        for i in range(8): a = math.pi * i / 4; x, y = c + c * .79 * math.cos(a), c + c * .79 * math.sin(a); d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(80, 82, 82))
    K.draw('wheel', wheel); K.draw('panel', panel); K.cut(K.gloss, 'panel')[:] = 90
    S = Skin(K, 'seat'); _, _, w, h = K.reg['seat']; beads(S, np.arange(w)[None] / w * np.ones((h, 1)), .10, .02, .22); S = Skin(K, 'floor'); _, _, w, h = K.reg['floor']; beads(S, np.arange(h)[:, None] / h * np.ones((1, w)), .035, .008, .14)
    S = Skin(K, 'wall'); _, _, w, h = K.reg['wall']; yy, xx = np.mgrid[0:h, 0:w]; S.line((xx % 128) - 64., 3, .25, 1); S.line((yy % 142) - 71., 3, .25, 1)
    K.save(nml=v == 'white')


# ================================================================ геометрія
def skin_top(B, y, x):
    """висота верху обшивки B на відстані x від осі"""
    T = np.linspace(.4, 1, 240); P = B.pos(np.full(240, float(y)), T); return float(np.interp(-abs(x), -P[:, 0], P[:, 2]))


def skin_x(B, y, z): T = np.linspace(0, 1, 300); P = B.pos(np.full(300, float(y)), T); return float(np.interp(z, P[:, 2], P[:, 0]))


def surf(x, z, off=0.):
    """точка носової обшивки над (x, z), піднята на off по нормалі"""
    D = np.linspace(.02, 1.3, 260); X = [_sx(d, z) for d in D]; d = float(np.interp(abs(x), np.maximum.accumulate(X), D)); t = BODY.tz(DN(d), z); n = BODY.nrm(np.array(DN(d)), np.array(t)); return (math.copysign(1, x) * (abs(x) + n[0] * off), DN(d) + n[1] * off, z + n[2] * off)


def _sx(d, z): zb, zt = np.interp(d, [q[0] for q in ST], [q[1] for q in ST]), np.interp(d, [q[0] for q in ST], [q[2] for q in ST]); return skin_x(BODY, DN(d), z) if zb < z < zt else 0.


def along(y0, y1, n): return np.linspace(y0, y1, max(2, n // 3) if Z.LOW else n)


def ell(m, st, key, at, s=1):
    """невеликий обтічник однієї ділянки"""
    B = Body(st, key); q = Mesh(); B.mesh(q, along(B.y0, B.y1, 13), np.linspace(0, 1, 5 if Z.LOW else 11), uvf=lambda y, t: Z.uv(key, .1 + .8 * (y - B.y0) / (B.y1 - B.y0), .2 + .6 * t)); m.tris += moved(q, *at).tris


def engine(m, s, v):
    c = (s * .345, DN(1.34), 2.215); ax = (0, 1, 0); cov = v == 'white'
    turn(m, [(.150, 0), (.172, .10), (.172, .32), (.165, .37), (.140, .395), (.112, .385), (.096, .34)], 'nac', c, ax, 32, 40); turn(m, [(.096, .34), (.088, .20)], 'plug' if cov else 'black', c, ax, 24, 40); e = .30 if cov else .20
    Z.cap(m, [np.array([c[0] + .094 * math.cos(a), c[1] + e, c[2] + .094 * math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 10 if Z.LOW else 24, endpoint=False)], (0, 1, 0), lambda p, n, q: Z.uv('plug' if cov else 'dark', .5, .5))
    if not cov: turn(m, [(.045, .20), (.035, .27), (0, .30)], 'steel', c, ax, 16, 60)                                      # кок входу
    else: pipe(m, [(c[0], c[1] + .29, c[2] - .04), (c[0], c[1] + .345, c[2] - .03), (c[0], c[1] + .345, c[2] + .03), (c[0], c[1] + .29, c[2] + .04)], .008, 'black', 6, bend=.01)
    ell(m, [(-.80, -.05, .05, 0, .02, 2, 2), (-.74, -.12, .12, 0, .07, 2, 2), (-.60, -.155, .155, 0, .125, 2, 2), (-.30, -.165, .165, 0, .15, 2, 2), (-.12, -.14, .14, 0, .12, 2, 2), (-.03, -.08, .08, 0, .065, 2, 2), (0, -.01, .01, 0, .01, 2, 2)], 'nac', (s * .425, DN(1.30), 2.23))
    for x0, z0, L in ((.27, 2.52, .30), (.33, 2.215, .33)):                                                                # два вихлопи на борт
        a = np.array([s * .93, -.27, .18]); a /= np.linalg.norm(a); p = (s * x0, DN(2.02), z0 - .04); turn(m, [(.098, 0), (.106, L - .02), (.113, L)], 'black', p, a, 24, 40); turn(m, [(.113, L), (.104, L - .02), (.094, .10)], 'plug' if cov else 'dark', p, a, 24, 40)
        r = L - .015 if cov else .10; e1 = np.cross(a, (0, 0, 1)); e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1); Z.cap(m, [np.array(p) + a * r + (e1 * math.cos(q) + e2 * math.sin(q)) * .104 for q in np.linspace(0, 2 * math.pi, 8 if Z.LOW else 20, endpoint=False)], a, lambda *q: Z.uv('plug' if cov else 'dark', .5, .5))


def grille(m):
    for x in np.linspace(-.108, .108, 8): pipe(m, [(x, DN(d), skin_top(COWL, DN(d), x) + .006) for d in (1.05, 1.09, 1.13, 1.18, 1.23, 1.29, 1.35)], .006, 'main', 6, bend=.0)


def maingear(m, s):
    w = (s * 1.525, DN(3.52), .30); tyre(m, *w, .30, .18, 'wheel', 36); a = (s * 1.36, w[1], .30); pipe(m, [a, (s * 1.60, w[1], .30)], .035, 'steel', 12)
    top = (s * .655, DN(3.40), .86); k = lambda t: tuple(np.array(a) + (np.array(top) - a) * t); pipe(m, [a, k(.40)], .030, 'steel', 12); pipe(m, [k(.36), k(.74)], .045, 'gear', 14); pipe(m, [k(.72), k(.80)], .038, 'alu', 12); pipe(m, [k(.78), top], .046, 'gear', 14)
    for d, r in ((2.98, .040), (4.02, .036)): pipe(m, [(s * 1.38, w[1], .285), (s * .30, DN(d), .485)], r, 'gear', 12); box(m, s * .30 - .05, s * .30 + .05, DN(d) - .05, DN(d) + .05, .455, .51, 'gear', .01)
    box(m, s * .655 - .05, s * .655 + .03, top[1] - .06, top[1] + .06, .81, .93, 'gear', .015); pipe(m, [(s * 1.30, w[1] - .02, .335), (s * .80, DN(3.80), .41)], .008, 'black', 6)


def nosegear(m):
    y = DN(.90); pipe(m, [(0, DN(.74), .55), (0, DN(.74), .33)], .050, 'gear', 16); pipe(m, [(0, DN(.74), .35), (0, DN(.74), .24)], .038, 'alu', 14); pipe(m, [(0, DN(.72), .27), (0, y, .19)], .035, 'gear', 12); pipe(m, [(-.17, y, .19), (.17, y, .19)], .022, 'steel', 12); pipe(m, [(0, DN(.80), .45), (0, DN(.86), .34), (0, DN(.86), .22)], .020, 'gear', 10)
    for s in (-1, 1): tyre(m, s * .115, y, .19, .19, .105, 'wheel', 30)
    turn(m, [(.075, 0), (.075, .05), (.055, .06)], 'steel', (0, DN(.74), .46), (0, 0, -1), 18, 40)


def tank(m, s):
    x, z = s * 1.0, 1.08; y0 = DN(2.12); turn(m, [(0, 0), (.055, .012), (.12, .06), (.19, .17), (.235, .29), (.25, .38), (.25, 1.40), (.235, 1.49), (.18, 1.62), (.11, 1.72), (.05, 1.77), (0, 1.78)], 'tank', (x, y0, z), (0, -1, 0), 32, 40)
    for d in (.55, 1.22):
        y = y0 - d; turn(m, [(.252, -.022), (.258, -.018), (.258, .018), (.252, .022)], 'steel', (x, y, z), (0, -1, 0), 32, 30)
        pipe(m, [(x - s * .12, y, z - .22), (s * .62, y, .72)], .020, 'gear', 8); pipe(m, [(x + s * .06, y, z - .245), (s * .58, y, .58)], .018, 'gear', 8); pipe(m, [(x - s * .22, y, z + .12), (s * .665, y, 1.22)], .016, 'gear', 8)
    if not Z.LOW: turn(m, [(.05, 0), (.05, .02), (.03, .035), (0, .036)], 'steel', (x, y0 - .75, z + .245), (0, 0, 1), 16, 40)


def rotor(m):
    turn(m, [(.165, 0), (.165, .02), (.13, .035), (.10, .036)], 'hub', (0, 0, 2.985), (0, 0, 1), 28, 40); pipe(m, [(0, 0, 2.95), (0, 0, 3.50)], .060, 'steel', 18)
    turn(m, [(.08, 0), (.20, .005), (.215, .03), (.20, .055), (.09, .06)], 'hub', (0, 0, 3.07), (0, 0, 1), 28, 40); turn(m, [(.07, 0), (.16, .01), (.17, .04), (.07, .055)], 'steel', (0, 0, 3.14), (0, 0, 1), 24, 40)                                        # автомат перекосу
    turn(m, [(.06, -.10), (.115, -.095), (.13, -.06), (.13, .06), (.115, .095), (.10, .11)], 'hub', (0, 0, HZ), (0, 0, 1), 28, 40); turn(m, [(.10, .11), (.105, .12), (.105, .27), (.095, .285), (0, .29)], 'alu', (0, 0, HZ), (0, 0, 1), 12, 30)        # втулка й бачок
    if not Z.LOW:
        for q in range(6): a = q * math.pi / 3; pipe(m, [(.108 * math.cos(a), .108 * math.sin(a), HZ + .13), (.108 * math.cos(a), .108 * math.sin(a), HZ + .26)], .008, 'steel', 6)
    S = [(.105, .10, .045, 6), (.118, .12, .040, 6), (.150, .13, .032, 6), (.186, .14, .030, 6), (.200, .27, .040, 6), (.206, .40, .044, 6), (.35, .40, .043, 5), (.55, .40, .042, 4), (.75, .40, .042, 3), (.90, .40, .042, 2), (.985, .40, .040, 2), (1.0, .37, .020, 2)]
    one = moved(made(blade, 7.25, 'blade', S if not Z.LOW else [S[i] for i in (0, 3, 5, 8, 11)], (0, 0, 0), 0), pitch=math.pi / 2); one.tris = [tuple((np.array(p) - (0, 0, .011 * p[0] ** 2), n, u) for p, n, u in t) for t in one.tris]
    for k in range(3):
        a = math.radians(66 + 120 * k); e = np.array([math.cos(a), math.sin(a), 0]); f = np.array([-e[1], e[0], 0]); P = lambda r, h=0, w=0: tuple(e * r + f * w + (0, 0, HZ + h)); m.tris += moved(one, 0, 0, HZ, a).tris
        pipe(m, [P(.10), P(.30)], .062, 'hub', 14); turn(m, [(.05, 0), (.075, .01), (.075, .10), (.05, .11)], 'black', P(.24), e, 18, 40); turn(m, [(.06, 0), (.078, .02), (.072, .22), (.088, .26), (.088, .30), (.05, .31)], 'hub', P(.34), e, 20, 35); pipe(m, [P(.64), P(.90, -.008)], .042, 'steel', 12)
        if Z.LOW: continue
        for h in (-.055, .055): sheet(m, [P(.60, h, -.06), P(.86, h * .7, -.065), P(.86, h * .7, .065), P(.60, h, .06)], (0, 0, np.sign(h)), 'steel', .014)
        for r in (.66, .74, .82):
            for w in (-.035, .035): pipe(m, [P(r, -.062, w), P(r, .062, w)], .011, 'steel', 6)
        box_ = P(.20, 0, .10); pipe(m, [P(.16, .0, .06), P(.20, .015, .19)], .036, 'hub', 12); pipe(m, [P(.40, -.03, -.05), P(.38, -.03, -.17), P(.30, -.04, -.20)], .022, 'steel', 8, bend=.03)   # демпфер і важіль кроку
        pipe(m, [P(.30, -.05, -.20), P(.195, -.32, -.11)], .013, 'steel', 8); pipe(m, [P(.10, .10, .03), P(.36, .085, .03)], .009, 'black', 6)


def tail(m):
    ys = np.linspace(PYL.y0, PYL.y1, 4 if Z.LOW else 14); one = Mesh(); PYL.mesh(one, ys, np.linspace(0, 1, 7 if Z.LOW else 19)); PYL.cut(one, PYL.y0, -1, 'pyl', uvf=lambda p: Z.uv('pyl', .02, .5)); PYL.cut(one, PYL.y1, 1, 'pyl', uvf=lambda p: Z.uv('pyl', .98, .5)); m.tris += moved(one, *PP, pitch=-PA).tris
    x, y, z = TIP; turn(m, [(0, -.135), (.07, -.13), (.115, -.09), (.125, 0), (.115, .10), (.085, .15), (.075, .36), (.09, .37), (.09, .40), (.05, .41)], 'pyl', (0, y, z), (1, 0, 0), 24, 35); pipe(m, [(.36, y, z), (.52, y, z)], .032, 'steel', 14)
    X = .47; turn(m, [(.03, -.05), (.075, -.045), (.08, .03), (.05, .07), (0, .075)], 'black', (X, y, z), (1, 0, 0), 20, 40); a0 = math.radians(62)
    S = [(.13, .07, .035, 9), (.22, .09, .030, 9), (.27, .22, .026, 8), (.6, .22, .022, 6), (.95, .22, .020, 5), (1.0, .20, .010, 5)]; one = made(blade, 1.35, 'tblade', S if not Z.LOW else [S[i] for i in (0, 2, 5)], (0, 0, 0), 0)
    for k in range(2):
        a = a0 + k * math.pi; m.tris += moved(moved(one, roll=-a), X, y, z, -math.pi / 2).tris; e = np.array([0, math.cos(a), math.sin(a)]); q = moved(one, roll=-a); e = np.mean([p for t in q.tris for p, _, _ in t], 0); e = np.array([e[1], -e[0], e[2]]); e /= np.linalg.norm(e); c = np.array([X, y, z])
        pipe(m, [tuple(c + e * .04), tuple(c + e * .30)], .034, 'black', 12)
        if not Z.LOW: pipe(m, [tuple(c + e * .17 + (.0, 0, 0)), tuple(c + e * .17 + (.085, 0, 0)), tuple(c + e * .05 + (.10, 0, 0))], .012, 'steel', 6, bend=.02)
    turn(m, [(0, 0), (.032, 0), (.032, .04), (0, .07)], 'lred', (0, y - .02, z + .12), (0, 0, 1), 14, 40); pipe(m, [(0, y, z + .08), (0, y - .02, z + .125)], .025, 'black', 10)
    # хвостова опора
    e = (0, DN(9.83), 1.10); pipe(m, [(-.07, DN(9.42), 1.68), e], .022, 'gear', 10); pipe(m, [(.07, DN(9.42), 1.68), e], .022, 'gear', 10); pipe(m, [(0, DN(9.74), 1.74), (0, DN(9.76), 1.42)], .024, 'gear', 10); pipe(m, [(0, DN(9.76), 1.44), e], .016, 'alu', 10)
    pipe(m, [e, (0, DN(9.90), .98), (0, DN(10.03), .86), (0, DN(10.22), .80)], 0.028, 'gear', 12, bend=.10); box(m, -.045, .045, DN(10.30), DN(10.12), .775, .80, 'steel', .008); turn(m, [(.055, -.05), (.06, 0), (.055, .05)], 'gear', (0, DN(9.70), 1.29), (1, 0, 0), 14, 40)


def fittings(m, v):
    lo = Z.LOW
    for s in (-1, 1):
        pipe(m, [(s * .46, DN(.93), .51), (s * .52, DN(.95), .25), (s * .52, DN(1.17), .25), (s * .46, DN(1.17), .51)], .013, 'trim', 8, bend=.03); pipe(m, [(s * .45, DN(.95), .27), (s * .60, DN(.95), .27)], .010, 'trim', 6)       # підніжка
        x = lambda d, z: s * (skin_x(BODY, DN(d), z) + .008)
        for zz in (.64, .56, .505): pipe(m, [(s * (skin_x(BODY, DN(d), zz) + .012), DN(d), zz) for d in (2.06, 2.5, 3.0, 3.32)], .014, 'main', 6, bend=0)                       # поздовжні ребра днища
        P = [(x(d, 1.835), DN(d), 1.835) for d in (1.08, 1.4, 1.78)]; pipe(m, P, .012, 'main', 6, bend=0)                                                                         # водостік над дверима
        if lo: continue
        for zz in (.78, 1.20): box(m, x(.80, zz) - .012, x(.80, zz) + .012, DN(.90), DN(.72), zz - .012, zz + .012, 'yel' if v == 'white' else 'steel', .004)                        # завіси дверей
        pipe(m, [(x(1.50, 1.07) + s * .02, DN(1.42), 1.07), (x(1.55, 1.07) + s * .02, DN(1.54), 1.07)], .010, 'alu', 6)
        turn(m, [(0, 0), (.022, 0), (.022, .02), (.012, .05), (0, .055)], 'lred' if s < 0 else 'lgrn', (x(2.76, 1.88), DN(2.76), 1.885), (s, 0, .2), 12, 40)
        base = (s * .20, 1.335); pipe(m, [surf(*base, .012), surf(*base, .045), surf(s * .30, 1.56, .030)], .008, 'black', 6, bend=.015); pipe(m, [surf(s * (.30 + k * .035), 1.56 + k * .20, .016) for k in (-1, 0, 1)], .008, 'black', 6, bend=0)      # склоочисники
    for z in (1.835, ): pipe(m, [(-(skin_x(BODY, DN(d), z) + .012), DN(d), z) for d in (3.12, 3.6, 4.02)], .016, 'steel', 8, bend=0)                                             # рейка дверей салону
    box(m, -.012, .012, DN(5.80), DN(5.70), 2.22, 2.62, 'black', .004)                                                                                                          # антена
    if lo: return
    for s, d in ((-1, .45), (1, .45)): pipe(m, [(s * .18, DN(.52), .53), (s * .18, DN(.50), .45), (s * .18, DN(.16), .45)], .009, 'steel', 6, bend=.03)                             # приймачі тиску
    pipe(m, [(-.655, DN(4.52), 1.05), (-.665, DN(4.40), 1.05)], .011, 'alu', 6); turn(m, [(.10, 0), (.10, .05), (.085, .06), (0, .06)], 'main', (0, DN(1.45), .475), (0, 0, -1), 22, 40)
    pipe(m, [(-.60, DN(.93), 1.16), (-.76, DN(.86), 1.22)], .010, 'black', 6); box(m, -.80, -.72, DN(.87), DN(.85), 1.20, 1.34, 'black', .01); face(m, [(-.79, DN(.8705), 1.21), (-.73, DN(.8705), 1.21), (-.73, DN(.8705), 1.33), (-.79, DN(.8705), 1.33)], (0, -1, 0), [Z.uv('alu', .5, .5)] * 4)        # дзеркало
    for x in (-.0,): pipe(m, [(x, DN(4.50), .60), (x, DN(4.62), .42)], .014, 'steel', 8)
    pipe(m, [(0, DN(6.4), 2.24), (0, DN(6.6), 2.40), (0, DN(9.3), 2.32), (0, DN(9.4), 2.14)], .004, 'black', 4, bend=.0)                                                              # дротяна антена


def interior(m):
    lo = Z.LOW; zf = .66; q = lambda x0, x1, d0, d1, z, k: face(m, [(x0, DN(d1), z), (x1, DN(d1), z), (x1, DN(d0), z), (x0, DN(d0), z)], (0, 0, 1), [Z.uv(k, *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    q(-.56, .56, .72, 4.35, zf, 'floor'); q(-.40, .40, .34, .72, .70, 'side'); face(m, [(-.56, DN(4.35), zf), (.56, DN(4.35), zf), (.48, DN(4.55), 2.0), (-.48, DN(4.55), 2.0)], (0, 1, .1), [Z.uv('wall', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    face(m, [(-.50, DN(1.2), 1.96), (.50, DN(1.2), 1.96), (.46, DN(4.5), 1.98), (-.46, DN(4.5), 1.98)], (0, 0, -1), [Z.uv('inner', .5, .02)] * 4)
    # приладова дошка: нахилена до льотчика, за нею короб
    A, B = (-.44, DN(.86), .93), (.24, DN(.86), .93); C, D = (.24, DN(.76), 1.36), (-.44, DN(.76), 1.36); face(m, [A, B, C, D], (0, -.97, .23), [Z.uv('panel', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    E, F = (.16, DN(.50), 1.28), (-.36, DN(.50), 1.28); G, H = (-.36, DN(.45), .72), (.16, DN(.45), .72); a, b = (-.38, DN(.78), .70), (.18, DN(.78), .70); S = [Z.uv('side', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]
    face(m, [D, C, E, F], (0, .3, 1), S); face(m, [B, H, E, C], (1, 0, 0), S); face(m, [A, G, F, D], (-1, 0, 0), S); face(m, [G, H, E, F], (0, 1, 0), S); face(m, [a, b, B, A], (0, -1, -.3), S); face(m, [b, H, B], (1, 0, 0), S[:3]); face(m, [a, G, A], (-1, 0, 0), S[:3])
    box(m, -.46, .26, DN(.90), DN(.76), 1.355, 1.375, 'black', .006)
    def seat(x, y):
        q = Mesh(); box(q, -.21, .21, -.02, .44, 0, .10, 'seat', .035); m.tris += moved(q, x, y - .20, .98, pitch=.07).tris; q = Mesh(); box(q, -.20, .20, -.05, .05, 0, .60, 'seat', .035); m.tris += moved(q, x, y - .20, 1.06, pitch=.17).tris     # подушка й спинка
        if not lo: q = Mesh(); box(q, -.22, .22, -.075, -.04, -.10, .66, 'black', .012); m.tris += moved(q, x, y - .20, 1.06, pitch=.17).tris; [box(m, x + sx * .20 - .015, x + sx * .20 + .015, y - .18, y + .10, 1.20, 1.235, 'black', .01) for sx in (-1, 1)]
        for sx in (-1, 1): pipe(m, [(x + sx * .17, y + .16, zf), (x + sx * .17, y + .12, 1.0)], .016, 'steel', 8); pipe(m, [(x + sx * .17, y - .20, zf), (x + sx * .17, y - .14, 1.0)], .016, 'steel', 8)
        if not lo: [pipe(m, [(x + sx * .09, y - .24, 1.66), (x + sx * .08, y - .16, 1.35), (x + sx * .10, y - .07, 1.10), (x + sx * .05, y + .10, 1.10)], .014, 'black', 5, bend=.03) for sx in (-1, 1)]
    for x in (-.29, .33): seat(x, DN(1.52))
    if not lo:                                                                                                       # ручка, крок-газ, педалі
        pipe(m, [(-.29, DN(1.16), zf), (-.29, DN(1.02), .72), (-.29, DN(.99), .95), (-.29, DN(1.16), 1.08), (-.29, DN(1.18), 1.18)], .015, 'black', 8, bend=.05); pipe(m, [(-.29, DN(1.18), 1.17), (-.29, DN(1.17), 1.29)], .021, 'black', 10); pipe(m, [(-.53, DN(1.55), .74), (-.53, DN(1.15), .98)], .014, 'black', 8); pipe(m, [(-.53, DN(1.20), .95), (-.53, DN(1.08), 1.02)], .020, 'black', 8)
        for x in (-.40, -.18): box(m, x - .045, x + .045, DN(.76), DN(.70), .72, .86, 'steel', .01)
        pipe(m, [(-.52, DN(1.63), 1.90), (-.52, DN(1.63), zf)], .018, 'main', 8); pipe(m, [(.52, DN(1.63), 1.90), (.52, DN(1.63), zf)], .018, 'main', 8)
    # дві лави спинками одна до одної
    for d0, d1, dd in ((2.32, 2.76, 1), (3.24, 2.80, -1)):
        y0, y1 = sorted((DN(d0), DN(d1))); box(m, -.54, .54, y0, y1, 1.0, 1.09, 'seat', .02); box(m, -.54, .54, y0 + .05, y1 - .05, zf, 1.0, 'side', .01)
        yb = DN(d1); P = [(-.54, yb, 1.08), (.54, yb, 1.08), (.50, yb + dd * -.0, 1.58), (-.50, yb + dd * -.0, 1.58)]; sheet(m, P, (0, dd, 0), 'seat', .06)


def build(v):
    lo = Z.LOW; m, g = Mesh(), Mesh(); D = [0, .004, .012, .03, .05, .08, .12, .16, .22, .30, .36, .40, .45, .50, .57, .64, .71, .78, .85, .92, 1.0, 1.1, 1.3, 1.5, 1.8, 2.15, 2.5, 3.0, 3.4, 3.65, 3.9, 4.1, 4.3, 4.48, 4.65, 4.83, 5.0, 5.12, 5.22, 5.30, 5.36, 5.6, 6.3, 7.0, 7.75, 8.5, 9.5, 9.80, 9.87, 9.92, 9.96, 9.98]
    if lo: D = [0, .03, .12, .30, .40, .64, .92, 1.3, 2.5, 3.4, 4.1, 4.65, 5.12, 5.36, 7.0, 9.5, 9.92, 9.98]
    ys = np.array(sorted(DN(d) for d in D)); ts = np.linspace(0, 1, 13 if lo else 41); BODY.mesh(m, ys, ts, 'fusR', sides=(1,)); BODY.mesh(m, ys, ts, 'fusL', sides=(-1,))
    BODY.cut(m, BODY.y1, 1, 'fusR', uvf=lambda p: Z.uv('fusR', .9995, .5)); BODY.cut(m, BODY.y0, -1, 'fusR', uvf=lambda p: Z.uv('fusR', .0005, .5))
    yi = np.array(sorted([DN(d) for d in D if .02 < d < 4.6] + [DN(4.62)])); BODY.mesh(m, yi, ts, inset=.03, flip=True, uvf=lambda y, t: Z.uv('inner', (y - DN(4.62)) / 4.62, t))
    f = lambda y, t: Z.uv('glass', .5, t); tg = ts[(ts > .10) & (ts < .93)]; BODY.mesh(g, yi, tg, inset=.012, flip=True, uvf=f); BODY.mesh(g, yi, tg, inset=.011, uvf=f)
    yc = np.array(sorted(DN(d) for d in ((1.02, 1.13, 1.36, 2.4, 3.3, 3.7, 4.3, 4.62) if lo else (1.02, 1.04, 1.06, 1.09, 1.13, 1.18, 1.23, 1.29, 1.36, 1.5, 1.8, 2.1, 2.4, 2.65, 2.85, 3.1, 3.3, 3.5, 3.7, 3.85, 4.0, 4.15, 4.3, 4.42, 4.52, 4.62)))); COWL.mesh(m, yc, np.linspace(.12, 1, 9 if lo else 31)); COWL.cut(m, COWL.y1, 1, 'cowlf', N=30, uvf=lambda p: Z.uv('cowlf', p[0] / 1.0 + .5, (p[2] - 1.80) / .70))
    COLLAR.mesh(m, along(COLLAR.y0, COLLAR.y1, 16), np.linspace(.2, 1, 5 if lo else 15)); SPINE.mesh(m, [DN(d) for d in (9.84, 9.75, 9.45, 7.5, 6.4, 5.4, 4.45)], np.linspace(.2, 1, 5 if lo else 13)); STAB.mesh(m, 12); tail(m); rotor(m); interior(m); nosegear(m); fittings(m, v)
    if not lo: grille(m)
    for s in (-1, 1): engine(m, s, v); maingear(m, s); tank(m, s)
    return m, g


def export(v, lods):
    def get(i):
        k = v, Z.LOW
        if k not in CACHE: CACHE[k] = build(v)
        return CACHE[k][i].tris
    K.name = 'mi2_' + v; K.export('aircraft/mi2_' + v, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


LODS = ((False, 0, 250), (True, 250, 4000))
if __name__ == '__main__':
    for v in sys.argv[2:] or ('white', 'yellow', 'crimson'): tex(v); export(v, LODS)
