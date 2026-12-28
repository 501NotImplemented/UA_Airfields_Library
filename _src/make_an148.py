"""Ан-148-100 на стоянці без реєстрацій і написів: aircraft/an148_blue (білий із тонкою синьою лінією й сірим низом, білий кіль, як UR-NTB),
aircraft/an148_ua (білий із синьо-жовтою стрічкою, синій кіль із жовтою хвилею, як UR-UKR).

Розміри: довжина 29,13 м, розмах 28,91 м, висота 8,19 м, діаметр фюзеляжу 3,35 м (https://uk.wikipedia.org/wiki/Ан-148).
Обриси зняті з фото Wikimedia Commons «Antonov An-148-100A, Antonov Design Bureau AN1195930» (збоку, масштаб за довжиною), «Antonov-148 crop» (спереду),
«Antonov An-148-100A, Antonov Design Bureau AN1317392», «Ukraine International Airlines Antonov 148-100B, UR-NTA@TXL;14.04».
Ніс, скління, вікна, двері, гондоли й хвіст виміряні з «Antonov An-148-100A, Antonov Design Bureau AN1911950» (точно збоку, 39,3 пкс/м), форма шибок - ще й з
«Antonov An-148-100EA» зблизька; ряд вікон за крилом і двигуном - зі знімка борту UR-NTB знизу; лівреї - борти UR-NTB і UR-UKR.
Припущення: низ фюзеляжу 0,85 м над землею; ширина носа за тричвертними фото; вісь гондоли 4,2 м від осі (рознесення губ на фото спереду); колія 3,7 м.
Реєстрацій, написів і логотипів немає, біля передніх дверей прапорець України. Осі: x праворуч, y ніс, z вгору; нуль - середина фюзеляжу на землі.
Запуск: python make_an148.py [тека виводу]"""
import math

import numpy as np

import cockpit as C
import make_skp11 as Z
from airframe import Body, Skin, Van, Wing, glazed, sdf, soft
from asset_kit import Kit, Mesh, face, moved, turn
from make_aeroclub import common, flag, tyre
from make_stand_equipment import box, pipe

K = Kit('an148_blue', C.AIR, 2048, 2048, ('steel', 'black', 'main', 'trim', 'alu', 'cowl'), 148); K.nml = 'an148'
# фюзеляж: (y, низ, верх, висота найширшого місця, півширина, показники верху й низу)
BODY = Body([(14.43, 1.78, 1.84, 1.81, .03, 2, 2), (14.405, 1.72, 1.90, 1.81, .09, 2, 2), (14.355, 1.65, 1.98, 1.81, .16, 2, 2), (14.205, 1.55, 2.10, 1.82, .29, 2, 2), (13.906, 1.42, 2.287, 1.85, .47, 2, 2), (13.607, 1.32, 2.46, 1.89, .62, 2, 2), (13.16, 1.21, 2.706, 1.95, .82, 2, 2), (12.97, 1.165, 2.82, 1.98, .90, 2, 2),
             (12.71, 1.11, 3.05, 2.05, 1.00, 2, 2), (12.33, 1.05, 3.35, 2.14, 1.15, 2, 2), (12.03, 1.015, 3.56, 2.22, 1.27, 2, 2), (11.66, .98, 3.77, 2.31, 1.40, 2, 2), (11.21, .935, 3.94, 2.40, 1.53, 2, 2), (10.76, .90, 4.05, 2.46, 1.61, 2, 2), (10.16, .87, 4.14, 2.51, 1.66, 2, 2), (9.2, .85, 4.20, 2.525, 1.675, 2, 2),
             (-3.6, .85, 4.20, 2.525, 1.675, 2, 2), (-4.6, .94, 4.20, 2.55, 1.66, 2, 2), (-6.0, 1.19, 4.19, 2.64, 1.60, 2, 2), (-7.5, 1.52, 4.12, 2.76, 1.42, 2, 2), (-9.5, 2.03, 3.82, 2.88, .98, 2, 2), (-10.6, 2.29, 3.42, 2.84, .60, 2, 2), (-11.2, 2.44, 3.13, 2.80, .40, 2, 2), (-11.66, 2.55, 3.00, 2.78, .23, 2, 2)])
WZ = 4.48                                                                                  # середина профілю кореня крила
TS = math.tan(math.radians(25)); AN = math.tan(math.radians(-3))
WING = Wing([(0, (0, 6.2, WZ), 4.60, .14, 0), (1.70, (1.70, 6.2 - 1.70 * TS, WZ), 4.20, .14, 0), (14.30, (14.30, 6.2 - 14.30 * TS, WZ + 12.6 * AN), 1.40, .11, 0)], 'wtop', 'wbot', (0, 0, 1), .02, .15, .40)
SZ = 8.02; ST_ = math.tan(math.radians(30))
STAB = Wing([(0, (0, -10.15, SZ), 2.95, .11, 0), (5.60, (5.60, -10.15 - 5.6 * ST_, SZ), 1.35, .10, 0)], 'stt', 'stb', (0, 0, 1), 0, .10, .40)
DORSAL = Wing([(0, (0, -4.0, 4.12), 4.2, .05, 0), (.80, (0, -7.40, 4.92), .30, .05, 0)], 'fin', 'fin', (1, 0, 0), 0, 0)
FAIR = Van([(8.9, 4.12, 4.20, .30, .04, .05), (8.2, 4.00, 4.36, .90, .05, .25), (7.2, 3.92, 4.50, 1.25, .05, .38), (6.0, 3.90, 4.58, 1.42, .05, .42), (1.0, 3.90, 4.58, 1.42, .05, .42), (-1.5, 3.95, 4.48, 1.20, .05, .35), (-3.4, 4.02, 4.32, .75, .04, .20), (-4.6, 4.08, 4.20, .25, .03, .05)])
FIN = Wing([(0, (0, -6.80, 4.05), 4.90, .11, 0), (3.85, (0, -10.42, 7.90), 3.60, .10, 0)], 'fin', 'fin', (1, 0, 0), 0, 0)
NX, NZ, NY0 = 4.20, 2.50, 8.41                                                             # гондола: вісь, передній край
NAC = [(.70, 0), (.775, .03), (.83, .14), (.885, .45), (.945, 1.0), (.97, 1.7), (.945, 2.5), (.86, 3.2), (.70, 3.87)]
PYLON = Body([(7.70, 3.36, 3.42, 3.39, .04, 2, 2), (7.3, 3.2, 3.56, 3.35, .12, 2, 2), (6.6, 3.1, 3.76, 3.4, .20, 2, 2), (5.6, 3.1, 4.00, 3.5, .24, 2.2, 2.2), (4.6, 3.05, 4.28, 3.6, .24, 2.4, 2.4), (4.0, 3.25, 4.36, 3.7, .22, 2.4, 2.4), (2.4, 3.70, 4.34, 4.0, .18, 2.4, 2.4), (.9, 4.08, 4.28, 4.18, .05, 2, 2)])
POD = Body([(3.95, 1.18, 1.32, 1.25, .06, 2, 2), (3.7, .98, 1.52, 1.25, .28, 2, 2), (3.0, .80, 1.74, 1.26, .55, 2, 2), (2.0, .73, 1.82, 1.27, .70, 2.2, 2.3), (.2, .73, 1.82, 1.27, .70, 2.2, 2.3), (-.9, .84, 1.74, 1.29, .56, 2, 2), (-1.7, 1.02, 1.56, 1.30, .30, 2, 2), (-2.05, 1.22, 1.38, 1.30, .06, 2, 2)])
PAL = {'blue': dict(base=(238, 240, 238), line=(22, 52, 140), s2=None, fin=(30, 80, 170)),
       'ua': dict(base=(238, 240, 238), line=(0, 87, 183), s2=(250, 196, 0), fin=(0, 87, 183))}
WIN = [7.95, 7.43, 6.92, 6.41, 5.87, 4.97, 4.50, 4.03, 3.57, 3.12, 2.63, 1.58, 1.03, .46, -.07, -.61, -1.16, -1.73, -2.29]                # середини вікон салону
CACHE = {}
# дошка за фото «Antonov An-148-100B AN1844124»: п'ять екранів, резервні прилади посередині, по два прилади з країв
DIALS = [(.040, .30, .020, 'clock'), (.040, .70, .020, 'small'), (.960, .30, .020, 'clock'), (.960, .70, .020, 'small'), (.385, .24, .030, 'adi'), (.590, .72, .018, 'small')]


def extra(d, w, h):
    for u in (.155, .278, .487, .697, .820): C.screen(d, w, h, u, .50, .094, 1.32, (9, 12, 17), (24, 40, 52))
    C.screen(d, w, h, .385, .72, .046, .95); C.screen(d, w, h, .590, .24, .046, .95); C.switches(d, w * .567, h * .48, w * .613, h * .60, 3, 1, (1,))


def stripe(y): return np.interp(y, [-10.5, -4.0, 9.5, 13.4, 14.4], [2.42, 2.06, 2.11, 2.07, 1.95])


def taper(y):
    """смуги звужуються разом із носом і обходять його без обриву"""
    return np.interp(y, [9.5, 13.44], [1, 0])



def corner(a, b, r=.04):
    """перетин двох півплощин (a < 0 і b < 0) із заокругленим кутом"""
    u, v = np.maximum(a + r, 0), np.maximum(b + r, 0); return np.hypot(u, v) + np.minimum(np.maximum(a + r, b + r), 0) - r


def glazing(y, x, z):
    """відстань до межі скління (усередині від'ємна): лобова шибка від тонкої середньої стійки до похилої задньої кромки, далі трапеція й майже квадратне вікно; збоку, метри (y, z)"""
    ax = np.abs(x); front = corner(sdf([(12.23, 3.33), (12.62, 2.87), (13.3, 2.87), (13.3, 3.33)], y, z, .05), .045 - ax)
    side = np.minimum(sdf([(11.56, 2.83), (11.88, 2.83), (11.87, 3.28), (11.56, 3.28)], y, z, .035), sdf([(11.98, 2.85), (12.47, 2.88), (12.19, 3.29), (11.98, 3.29)], y, z, .04))
    return np.where(z > 2.4, np.minimum(front, np.where(y < 12.6, side, 1)), 1)


def tex(v):
    p = PAL[v]; K.name = 'an148_' + v; K.alpha[:] = 255; K.rel[:] = 0; base = p['base']; common(K)
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((205, 215, 224), (160, 172, 184), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 40; K.cut(K.gloss, 'glass')[:] = 235; C.air_tex(K, DIALS, extra, base, cloth=(92, 94, 112))
    for k in ('fus', 'wtop', 'wbot', 'stt', 'stb', 'nac', 'fin'): K.fill(k, base, 150, 0, .004, .008)
    for k, c, r, q in (('steel', (128, 130, 128), 1.6, 120), ('black', (34, 34, 33), 2.3, 0), ('main', base, 2.2, 0), ('trim', (190, 192, 194), 2.1, 120), ('alu', (176, 178, 178), 2.2, 140)): K.paint(k, c, r, .05, 110, q)
    K.fill('spin', (60, 62, 64), 140, 100); K.fill('fan', (40, 42, 44), 80, 80); S = Skin(K, 'fan'); _, _, w, h = K.reg['fan']; yy, xx = np.mgrid[0:h, 0:w]; r = np.hypot(xx - w / 2, yy - h / 2) / (w / 2); ang = np.arctan2(yy - h / 2, xx - w / 2)
    S.area(soft(np.abs(np.sin(ang * 14 + r * 2.2)) - .55, .02) * (r > .30) * (r < .97), (110, 114, 118), 120, 120); S.area(soft(r - .97, .01), (30, 30, 30))
    # фюзеляж
    S = Skin(K, 'fus'); Y, T, P, L = BODY.grid(K); x, z = P[..., 0], P[..., 2]; ax = np.abs(x); st = stripe(Y); side = ax > 1.1; k = taper(Y)
    on = (Y < 13.44) * 1.                                                                                                                 # стрічки сходяться вістрям біля обтічника антени
    if p['s2']: S.area(soft(.07 * k - np.abs(z - st - .06 * k), .004) * on, p['line']); S.area(soft(.05 * k - np.abs(z - st + .10 * k), .004) * on, p['s2'])
    else: S.area(soft(.035 * np.maximum(k, .25) - np.abs(z - st), .004) * on, p['line'])
    S.area(soft(np.interp(Y, [-9, -5, 10, 13.2, 14.0], [2.0, 1.55, 1.52, 1.30, 1.2]) - z, .01) * (v == 'blue'), (196, 199, 200), 140)                          # сірий низ, як на UR-NTB
    gl = glazing(Y, x, z)
    cab = np.ones_like(Y)
    for c in WIN: cab = np.minimum(cab, sdf([(c - .125, 2.63), (c + .125, 2.63), (c + .125, 3.00), (c - .125, 3.00)], Y, z, .10))
    S.window(np.where(side, cab, 1), .028, (52, 54, 54))
    cab = np.minimum(sdf([(8.98, 2.72), (9.18, 2.72), (9.18, 3.02), (8.98, 3.02)], Y, z, .09), sdf([(-5.17, 2.55), (-5.01, 2.55), (-5.01, 2.71), (-5.17, 2.71)], Y, z, .078)); S.window(np.where(side, cab, 1), .02, (52, 54, 54))          # віконця у дверях
    for q in ([(8.60, 1.62), (9.60, 1.62), (9.60, 3.42), (8.60, 3.42)], [(-5.47, 1.60), (-4.72, 1.60), (-4.72, 2.96), (-5.47, 2.96)]):
        d = np.where(side, sdf(q, Y, z, .14), 1); S.line(d, .007, .7, 2.6); S.area(soft(.020 - np.abs(d - .030), .004), p['line'])     # двері з кольоровою обвідкою
    C.inner_edges(K); S.line(Y - 13.45, .005, .5, 1.6)                                                                                    # стик обтічника антени
    for q in np.arange(-11.5, 13.0, .53): S.line(Y - q, .0025, .14, .6, gl > .03); S.rivets(Y - q + .014, L, .03, .0034, .08, gl > .03)
    for q in (1.60, 3.65): S.line(z - q, .004, .3, 1, side & (gl > .03)); S.rivets(z - q - .013, Y, .032, .0034, .12, side & (gl > .03))
    flag(S, 10.45 - Y, z - 2.95, .60, .40)
    S.dirt(np.clip(K.n('fus', 14, 5) * .06 + np.interp(z, [.85, 1.2], [.12, 0]) - .03, 0, .18) * (z < 1.2))
    # крило
    for k in ('wtop', 'wbot'):
        S = Skin(K, k); s, c, _ = WING.grid(K, k); S.line(np.where(s > 1.8, c - .74, 1), .006, .6, 2.5); S.line(np.where(s > 4.6, c - .13, 1), .004, .35, 1.2)
        for r in (1.8, 4.6, 9.2, 13.9): S.line(s - r, .006, .55, 2, c > .72)
        for r in np.arange(4.6, 14.0, 1.3): S.line(s - r, .004, .35, 1.2, c < .13)
        for r in np.arange(1.0, 14.0, .80): S.line(s - r, .003, .25, .8, (c > .13) & (c < .72))
        for f in (.06, .35, .74): S.rivets(c - f, s, .035, .0034, .12)
        S.dirt(np.clip(K.n(k, 30, 6) * .06 - .02, 0, .2))
    for k in ('stt', 'stb'): S = Skin(K, k); s, c, _ = STAB.grid(K, k); S.line(c - .70, .007, .55, 2.5); [S.line(s - f, .003, .25, .8, c < .70) for f in (1.9, 3.8)]
    S = Skin(K, 'fin'); s, c, _ = FIN.grid(K, 'fin'); q = c * FIN.ch(s); S.line(c - .70, .007, .55, 2.5); [S.line(s - f, .004, .3, 1) for f in (1.3, 2.6)]
    if v == 'ua': S.area(np.ones_like(c), p['fin']); S.area(soft(.17 - np.abs(q - 1.15 - .35 * np.sin(s * 1.5)), .006), p['s2'])                 # синій кіль із жовтою хвилею, як на UR-UKR
    S.area(soft(.30 - q, .006) * (s > .9), (150, 153, 156), 150, 60)                                                                          # протиобмерзач передньої кромки
    # гондола: u - уздовж від повітрозабірника, v - навколо
    S = Skin(K, 'nac'); _, _, w, h = K.reg['nac']; sl = np.cumsum([0] + [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(NAC, NAC[1:])]); a = np.interp(np.arange(w)[None] / w * sl[-1], sl, [q[1] for q in NAC]) * np.ones((h, 1)); ar = np.arange(h)[:, None] / h * np.ones((1, w)) * 4.9
    S.area(soft(.22 - a, .006), (190, 192, 194), 180, 120)                                                                                # губа повітрозабірника
    for q in (.25, 1.55, 2.55): S.line(a - q, .004, .4, 1.4); S.rivets(a - q + .014, ar, .03, .0034, .13)
    [S.area(soft(.035 - np.abs(ar - q), .004) * (a > .25), p['line']) for q in (0, 2.45, 4.9)]
    S.dirt(np.clip(K.n('nac', 5, 60) * .10 + np.clip(a - 3.3, 0, 1) * .35 - .06, 0, .35))
    K.save(nml=v == 'blue')


# ================================================================ геометрія
def nacelle(m, s):
    x = s * NX; at = (x, NY0, NZ); turn(m, NAC, 'nac', at, (0, -1, 0), 40, 30); black = lambda p, n, c: Z.uv('black', .5, .5)
    turn(m, [(.67, .85), (.67, .20), (.70, 0)], 'cowl', at, (0, -1, 0), 40, 40); ring = lambda r, a: [np.array([x + r * math.cos(q), NY0 - a, NZ + r * math.sin(q)]) for q in np.linspace(0, 2 * math.pi, 14 if Z.LOW else 36, endpoint=False)]        # стінка каналу
    Z.cap(m, ring(.67, .85), (0, 1, 0), lambda p, n, c: Z.uv('fan', .5 + (p[0] - x) / 1.34, .5 + (p[2] - NZ) / 1.34))
    turn(m, [(0, -.14), (.10, -.09), (.18, .02), (.19, .06)], 'spin', (x, NY0 - .85, NZ), (0, -1, 0), 20, 40)                       # кок вентилятора
    turn(m, [(.70, 3.87), (.56, 3.875)], 'black', at, (0, -1, 0), 40, 5); turn(m, [(.56, 3.80), (.53, 4.15), (.43, 4.71)], 'steel', at, (0, -1, 0), 36, 40)            # торець капота й сопло
    turn(m, [(.45, 4.20), (.43, 4.71)][::-1], 'black', at, (0, -1, 0), 36, 40); Z.cap(m, ring(.45, 4.20), (0, -1, 0), black); turn(m, [(.20, 4.20), (.15, 4.40), (0, 4.62)], 'steel', at, (0, -1, 0), 18, 40)      # канал сопла й центральне тіло
    g = Mesh(); c = lambda y, t: Z.uv('cowl', .5, .5); PYLON.mesh(g, np.linspace(PYLON.y0, PYLON.y1, 8 if Z.LOW else 28), np.linspace(0, 1, 7 if Z.LOW else 17), 'cowl', uvf=c); [PYLON.cut(g, y, q, 'cowl', uvf=lambda p: Z.uv('cowl', .5, .5)) for y, q in ((PYLON.y0, -1), (PYLON.y1, 1))]; m.tris += moved(g, x).tris


def gear(m, s):
    g = Mesh(); c = lambda y, t: Z.uv('cowl', .5, .5); POD.mesh(g, np.linspace(POD.y0, POD.y1, 9 if Z.LOW else 30), np.linspace(0, 1, 9 if Z.LOW else 21), 'fus', uvf=lambda y, t: Z.uv('fus', .52, .06)); [POD.cut(g, y, q, 'fus', uvf=lambda p: Z.uv('fus', .52, .06)) for y, q in ((POD.y0, -1), (POD.y1, 1))]; m.tris += moved(g, s * 1.25).tris      # обтічник шасі
    y = 1.20
    for wx in (1.62, 2.08): tyre(m, s * wx, y, .45, .45, .30, 'steel', 30)
    pipe(m, [(s * 1.70, y + .1, 1.0), (s * 1.85, y, .45)], .09, 'steel', 14); pipe(m, [(s * 1.56, y, .45), (s * 2.14, y, .45)], .07, 'steel', 10)
    pipe(m, [(s * 1.75, y - .1, .95), (s * 1.70, y - 1.0, 1.10)], .05, 'steel', 10)


def interior(m):
    face(m, [(-1.20, 10.5, 1.45), (1.20, 10.5, 1.45), (1.15, -4.1, 1.45), (-1.15, -4.1, 1.45)], (0, 0, 1), [Z.uv('dark', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    C.flightdeck(m, BODY, DIALS, 1.96, .57, 11.72, 2.24, 1.80, 2.22, 10.47, 12.80, 2.80, .56, (11.45, 3.52, 10.80, 3.72, .56), 1.10)
    BODY.cut(m, 10.47, 1, 'lining', uvf=lambda p: Z.uv('lining', .5, .5), scale=.97)
    if not Z.LOW:
        for yy in np.arange(8.3, -3.6, -.80):
            for x0 in (-1.20, -.70, .30, .80): box(m, x0, x0 + .44, yy, yy - .45, 1.45, 1.90, 'dark', .02); box(m, x0, x0 + .44, yy - .40, yy - .48, 1.45, 2.45, 'seat', .02)


def build():
    lo = Z.LOW; m, g = Mesh(), Mesh()
    ys = sorted({14.43, 14.422, 14.412, 14.405, 14.38, 14.355, 14.3, 14.25, 14.15, 14.0, 13.8, 13.6, 13.4, 13.2, 13.0, 12.9, 12.8, 12.7, 12.6, 12.5, 12.4, 12.3, 12.2, 12.1, 12.0, 11.9, 11.8, 11.7, 11.6, 11.45, 11.3, 11.15, 11.0, 10.8, 10.5, 10.0} | set(np.round(np.arange(9.5, -5.01, -.5), 2)) | set(np.round(np.arange(-5.5, -11.51, -.5), 2)) | {-11.66})
    ys = sorted(set(ys[::3]) | {ys[-1], ys[0]}) if lo else ys; ts = np.linspace(0, 1, 15 if lo else 53)
    yi = [y for y in ys if -6.0 <= y <= 13.0]; glazed(m, BODY, ys, ts, yi, .04, glazing, lambda y, t: Z.uv('inner', (y - BODY.y0) / (BODY.y1 - BODY.y0), t))
    for y, n in ((yi[0], 1), (yi[-1], -1)): BODY.cut(m, y, n, 'lining', uvf=lambda p: Z.uv('lining', .5, .5), scale=.97)
    BODY.cut(m, BODY.y0, -1, 'black', uvf=lambda p: Z.uv('black', .5, .5)); BODY.cut(m, BODY.y1, 1, 'fus', uvf=lambda p: Z.uv('fus', .9995, BODY.tz(BODY.y1, p[2])))
    f = lambda y, t: Z.uv('glass', .5, .5); tg = ts[ts > .40]; BODY.mesh(g, yi, tg, inset=.012, flip=True, uvf=f); BODY.mesh(g, yi, tg, inset=.011, uvf=f)
    WING.mesh(m, 14); STAB.mesh(m, 10); FIN.mesh(m, 12, sides=(1,)); DORSAL.mesh(m, 6, sides=(1,)); interior(m)
    FAIR.mesh(m, np.linspace(FAIR.y0, FAIR.y1, 8 if lo else 22), np.linspace(0, 1, 9 if lo else 25), 'cowl', uvf=lambda y, t: Z.uv('cowl', .5, .5))
    turn(m, [(0, 0), (.30, .25), (.32, 2.2), (.25, 2.9), (0, 3.2)], 'fin', (0, -9.60, 8.00), (0, -1, 0), 16, 30)                        # обтічник на перетині кіля й стабілізатора
    for s in (-1, 1): nacelle(m, s); gear(m, s)
    y, r = 11.30, .33                                                                                                                  # передня нога
    for wx in (-.19, .19): tyre(m, wx, y, r, r, .18, 'steel', 26)
    pipe(m, [(0, y + .1, 1.05), (0, y, .33)], .075, 'steel', 12); pipe(m, [(-.29, y, .33), (.29, y, .33)], .05, 'steel', 10); pipe(m, [(0, y - .05, .80), (0, y - .85, 1.00)], .04, 'steel', 10)
    if not lo:
        for sx in (-1, 1): pipe(m, [(sx * 1.55, 10.95, 2.12), (sx * 1.66, 11.05, 2.12), (sx * 1.66, 11.25, 2.12)], .014, 'steel', 6)                               # ПВД
        pipe(m, [(0, 8.0, 4.19), (0, 8.1, 4.50)], .01, 'black', 6); pipe(m, [(0, -4.0, 4.19), (0, -4.1, 4.45)], .01, 'black', 6); pipe(m, [(0, 2.0, .86), (0, 2.0, .68)], .01, 'black', 6)
        pipe(m, [(0, -2.5, 4.18), (0, -2.5, 4.26)], .03, 'steel', 8); turn(m, [(0, 0), (.06, 0), (.06, .06), (0, .11)], 'lred', (0, -2.5, 4.26), (0, 0, 1), 12)          # проблисковий
    return m, g


def export(v, lods):
    def get(i):
        if Z.LOW not in CACHE: CACHE[Z.LOW] = build()
        return CACHE[Z.LOW][i].tris
    K.export('aircraft/an148_' + v, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


if __name__ == '__main__':
    L = ((False, 0, 300), (True, 300, 5000))
    for v in ('blue', 'ua'): tex(v); export(v, L)
