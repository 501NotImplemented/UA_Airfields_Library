"""Ан-148-100 на стоянці без реєстрацій і написів: aircraft/an148_blue (білий із тонкою синьою лінією й синьою смугою на кілі, як борти Антонова),
aircraft/an148_ua (білий із синьо-жовтою стрічкою й такими ж смугами на кілі).

Розміри: довжина 29,13 м, розмах 28,91 м, висота 8,19 м, діаметр фюзеляжу 3,35 м (https://uk.wikipedia.org/wiki/Ан-148).
Обриси зняті з фото Wikimedia Commons «Antonov An-148-100A, Antonov Design Bureau AN1195930» (збоку, масштаб за довжиною), «Antonov-148 crop» (спереду),
«Antonov An-148-100A, Antonov Design Bureau AN1317392», «Ukraine International Airlines Antonov 148-100B, UR-NTA@TXL;14.04».
Припущення: низ фюзеляжу 0,85 м над землею; крило зі стріловидністю 25 градусів по передній кромці, хорда 4,6 -> 1,4 м, поперечне V мінус 3 градуси;
гондоли діаметром 1,56 м на 3,6 м від осі, винесені вперед на пілонах; кіль зі стріловидністю 46 градусів, стабілізатор 11,4 м; колія основних коліс 3,7 м.
Реєстрацій, написів і логотипів немає, біля передніх дверей прапорець України. Осі: x праворуч, y ніс, z вгору; нуль - середина фюзеляжу на землі.
Запуск: python make_an148.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
from airframe import Skin, Van, Wing, sdf, soft
from asset_kit import Kit, Mesh, face, made, moved, turn
from make_aeroclub import common, flag, inner_holes, seat, tyre
from make_stand_equipment import box, pipe

REG = {'fus': (0, 0, 2048, 880), 'wtop': (0, 880, 2048, 260), 'wbot': (0, 1140, 2048, 260), 'fin': (0, 1400, 420, 300), 'stt': (420, 1400, 520, 150), 'stb': (420, 1550, 520, 150),
       'nac': (940, 1400, 1108, 200), 'inner': (940, 1600, 1024, 160), 'panel': (0, 1700, 200, 120), 'seat': (200, 1700, 100, 100), 'rubber': (300, 1700, 64, 64), 'glass': (364, 1700, 64, 64),
       'dark': (428, 1700, 64, 64), 'lred': (492, 1700, 64, 64), 'spin': (556, 1700, 64, 64), 'fan': (620, 1700, 128, 128),
       'steel': (0, 1840, 1024, 40), 'black': (0, 1880, 1024, 40), 'main': (0, 1920, 1024, 40), 'trim': (0, 1960, 1024, 40), 'alu': (1024, 1840, 1024, 40)}
K = Kit('an148_blue', REG, 2048, 2048, ('steel', 'black', 'main', 'trim', 'alu'), 148); K.nml = 'an148'
# фюзеляж: (y, низ, верх, півширина, радіус знизу, радіус зверху)
BODY = Van([(14.4, 1.86, 2.02, .10, .06, .06), (14.2, 1.50, 2.30, .52, .32, .32), (13.6, 1.32, 2.45, .86, .48, .55), (13.2, 1.18, 2.61, 1.05, .64, .70), (12.8, 1.06, 2.76, 1.24, .80, .84), (11.9, .90, 3.42, 1.54, 1.30, 1.18),
            (11.2, .87, 3.78, 1.66, 1.55, 1.45),             (10.4, .85, 4.10, 1.675, 1.62, 1.60), (9.6, .85, 4.19, 1.675, 1.62, 1.62), (10.0, .85, 4.20, 1.675, 1.62, 1.62), (-5.0, .85, 4.20, 1.675, 1.62, 1.62), (-5.8, .92, 4.20, 1.66, 1.58, 1.61), (-7.0, 1.20, 4.19, 1.57, 1.42, 1.52),
            (-8.3, 1.62, 4.13, 1.36, 1.10, 1.26), (-9.5, 2.20, 4.02, 1.02, .75, .90), (-10.8, 2.88, 3.78, .52, .36, .42), (-11.8, 3.22, 3.52, .18, .12, .12)])
WZ = 4.48                                                                                  # середина профілю кореня крила
TS = math.tan(math.radians(25)); AN = math.tan(math.radians(-3))
WING = Wing([(0, (0, 5.0, WZ), 4.60, .14, 0), (1.70, (1.70, 5.0 - 1.70 * TS, WZ), 4.20, .14, 0), (14.30, (14.30, 5.0 - 14.30 * TS, WZ + 12.6 * AN), 1.40, .11, 0)], 'wtop', 'wbot', (0, 0, 1), .02, .15, .40)
SZ = 8.02; ST_ = math.tan(math.radians(30))
STAB = Wing([(0, (0, -10.15, SZ), 2.95, .11, 0), (5.60, (5.60, -10.15 - 5.6 * ST_, SZ), 1.35, .10, 0)], 'stt', 'stb', (0, 0, 1), 0, .10, .40)
DORSAL = Wing([(0, (0, -2.60, 4.12), 3.60, .05, 0), (.45, (0, -6.05, 4.57), .15, .05, 0)], 'fin', 'fin', (1, 0, 0), 0, 0)
FAIR = Van([(5.4, 4.05, 4.15, .30, .04, .05), (4.5, 3.95, 4.42, 1.10, .05, .30), (2.5, 3.95, 4.55, 1.35, .05, .40), (-1.5, 3.95, 4.55, 1.35, .05, .40), (-3.4, 3.98, 4.38, .90, .04, .25), (-4.4, 4.05, 4.12, .20, .03, .04)])
FIN = Wing([(0, (0, -6.10, 4.05), 4.90, .11, 0), (3.85, (0, -6.10 - 3.85 * math.tan(math.radians(46)), 7.90), 2.55, .10, 0)], 'fin', 'fin', (1, 0, 0), 0, 0)
NX, NZ, NY0 = 3.40, 3.12, 7.70                                                             # гондола: вісь, передній край
NAC = [(.68, 0), (.80, .04), (.87, .26), (.88, .95), (.85, 2.1), (.74, 3.0), (.60, 3.45)]
PAL = {'blue': dict(base=(238, 240, 238), line=(22, 52, 140), s2=None, fin=(30, 80, 170)),
       'ua': dict(base=(238, 240, 238), line=(0, 87, 183), s2=(250, 196, 0), fin=(0, 87, 183))}
WIN = list(np.round(np.arange(4.40, -4.5, -.62), 2))   # середини вікон салону
CACHE = {}


def stripe(y): return np.interp(y, [-10.5, -6.0, 12.6, 14.1], [3.40, 2.42, 2.40, 2.36])


def glazing(y, x, z):
    """відстань до межі скління кабіни (усередині від'ємна) з рамами: на борт лобовий шибок і два бічні вікна (фото «Antonov-148 crop», AN1195930)"""
    ax = np.abs(x)
    front = np.where((y > 11.80) & (y < 12.42), sdf([(.06, 2.84), (1.10, 2.84), (1.14, 3.40), (.06, 3.46)], ax, z, .04), 1)
    side = np.minimum(sdf([(10.96, 2.81), (11.38, 2.81), (11.38, 3.35), (10.96, 3.35)], y, z, .07), sdf([(11.46, 2.81), (12.02, 2.81), (11.88, 3.35), (11.46, 3.35)], y, z, .05))
    return np.minimum(front, np.where((ax > 1.17) & (y < 12.1), side, 1))


def tex(v):
    p = PAL[v]; K.name = 'an148_' + v; K.alpha[:] = 255; K.rel[:] = 0; base = p['base']; common(K)
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((205, 215, 224), (160, 172, 184), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 40; K.cut(K.gloss, 'glass')[:] = 235; K.fill('inner', (152, 156, 150), 40)
    for k in ('fus', 'wtop', 'wbot', 'stt', 'stb', 'nac', 'fin'): K.fill(k, base, 150, 0, .004, .008)
    for k, c, r, q in (('steel', (128, 130, 128), 1.6, 120), ('black', (34, 34, 33), 2.3, 0), ('main', base, 2.2, 0), ('trim', (190, 192, 194), 2.1, 120), ('alu', (176, 178, 178), 2.2, 140)): K.paint(k, c, r, .05, 110, q)
    K.fill('spin', (60, 62, 64), 140, 100); K.fill('fan', (40, 42, 44), 80, 80); S = Skin(K, 'fan'); _, _, w, h = K.reg['fan']; yy, xx = np.mgrid[0:h, 0:w]; r = np.hypot(xx - w / 2, yy - h / 2) / (w / 2); ang = np.arctan2(yy - h / 2, xx - w / 2)
    S.area(soft(np.abs(np.sin(ang * 14 + r * 2.2)) - .55, .02) * (r > .30) * (r < .97), (110, 114, 118), 120, 120); S.area(soft(r - .97, .01), (30, 30, 30))
    # фюзеляж
    S = Skin(K, 'fus'); Y, T, P, L = BODY.grid(K); x, z = P[..., 0], P[..., 2]; ax = np.abs(x); st = stripe(Y); side = ax > 1.1
    if p['s2']: S.area(soft(.07 - np.abs(z - st - .06), .004) * (Y < 13.7), p['line']); S.area(soft(.05 - np.abs(z - st + .10), .004) * (Y < 13.7), p['s2'])
    else: S.area(soft(.035 - np.abs(z - st), .004) * (Y < 13.7), p['line'])
    S.area(soft(z - 4.05, .01) * (Y < 9.0) * (Y > -6.0), (222, 224, 222), 130)
    gl = glazing(Y, x, z); S.window(gl, .024, (40, 42, 42))
    cab = np.ones_like(Y)
    for c in WIN: cab = np.minimum(cab, sdf([(c - .15, 2.60), (c + .15, 2.60), (c + .15, 3.06), (c - .15, 3.06)], Y, z, .12))
    S.window(np.where(side, cab, 1), .028, (52, 54, 54)); inner_holes(K)
    for q in ([(8.62, 1.25), (9.55, 1.25), (9.55, 3.25), (8.62, 3.25)], [(-5.72, 1.35), (-4.88, 1.35), (-4.88, 3.20), (-5.72, 3.20)], [(4.55, 2.45), (5.15, 2.45), (5.15, 3.30), (4.55, 3.30)]):
        d = np.where(side, sdf(q, Y, z, .14), 1); S.line(d, .007, .7, 2.6); S.area(soft(.010 - np.abs(d - .012), .003), (150, 154, 156))     # двері й аварійний люк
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
    S.area(soft(.16 - np.abs(q - 1.05 - s * .45), .006) * (c < .68), p['fin'])                                                            # смуга на кілі
    if p['s2']: S.area(soft(.08 - np.abs(q - 1.42 - s * .45), .006) * (c < .68), p['s2'])
    # гондола: u - уздовж від повітрозабірника, v - навколо
    S = Skin(K, 'nac'); _, _, w, h = K.reg['nac']; sl = np.cumsum([0] + [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(NAC, NAC[1:])]); a = np.interp(np.arange(w)[None] / w * sl[-1], sl, [q[1] for q in NAC]) * np.ones((h, 1)); ar = np.arange(h)[:, None] / h * np.ones((1, w)) * 4.9
    S.area(soft(.22 - a, .006), (190, 192, 194), 180, 120)                                                                                # губа повітрозабірника
    for q in (.25, 1.35, 2.25, 3.2): S.line(a - q, .004, .4, 1.4); S.rivets(a - q + .014, ar, .03, .0034, .13)
    S.line(np.where((a > .25) & (a < 2.25), np.abs(ar - 2.45) - .004, 1), .005, .5, 1.6); S.area(soft(.04 - np.abs(a - 1.6), .004) * (np.abs(ar - 1.2) < .6), p['line'] if v == 'blue' else p['s2'])
    S.dirt(np.clip(K.n('nac', 30, 6) * .10 + np.clip(a - 3.0, 0, 1) * .5 - .06, 0, .35))
    K.save(nml=v == 'blue')


# ================================================================ геометрія
def nacelle(m, s):
    x = s * NX; at = (x, NY0, NZ); turn(m, NAC, 'nac', at, (0, -1, 0), 40, 30)
    turn(m, [(.68, 0), (.66, .10), (.66, .45)], 'black', at, (0, -1, 0), 40, 40)                                                           # стінка каналу
    Z.cap(m, [np.array([x + .66 * math.cos(a), NY0 - .45, NZ + .66 * math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 14 if Z.LOW else 36, endpoint=False)], (0, 1, 0), lambda p, n, c: Z.uv('fan', .5 + (p[0] - x) / 1.32, .5 + (p[2] - NZ) / 1.32))
    turn(m, [(0, -.12), (.10, -.08), (.17, .02), (.18, .06)], 'spin', (x, NY0 - .45, NZ), (0, -1, 0), 20, 40)                       # кок вентилятора
    turn(m, [(.60, 3.45), (.54, 3.57), (.44, 3.61)], 'black', at, (0, -1, 0), 32, 40); turn(m, [(.38, 3.53), (.26, 3.80), (.08, 4.01), (0, 4.02)], 'steel', at, (0, -1, 0), 20, 40)   # сопло й конус
    y0, y1 = NY0 - 1.2, NY0 - 6.0; ztop = WZ + (NX - 1.70) * AN - .05; box(m, x - .15, x + .15, y0, y1, NZ + .70, ztop, 'main', .10)                        # пілон


def gear(m, s):
    turn(m, [(0, 0), (.22, .3), (.44, 1.0), (.50, 1.6), (.50, 3.2), (.40, 4.1), (.20, 4.8), (0, 5.1)], 'main', (s * 1.18, 3.70, 1.22), (0, -1, 0), 24, 30)      # обтічник шасі
    y = .90
    for wx in (1.48, 1.92): tyre(m, s * wx, y, .45, .45, .30, 'steel', 30)
    pipe(m, [(s * 1.70, y + .1, 1.0), (s * 1.70, y, .45)], .09, 'steel', 14); pipe(m, [(s * 1.42, y, .45), (s * 1.98, y, .45)], .07, 'steel', 10)
    pipe(m, [(s * 1.70, y - .1, .95), (s * 1.70, y - 1.0, 1.30)], .05, 'steel', 10)


def interior(m):
    face(m, [(-1.20, 12.6, 1.45), (1.20, 12.6, 1.45), (1.20, -6.0, 1.45), (-1.20, -6.0, 1.45)], (0, 0, 1), [Z.uv('dark', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    for x in (-.55, .55): m.tris += moved(made(seat, 10.95, 1.47, .52, .78, .27), x).tris
    face(m, [(-1.00, 11.85, 2.50), (1.00, 11.85, 2.50), (.98, 11.72, 2.84), (-.98, 11.72, 2.84)], (0, 1, .3), [Z.uv('panel', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]); box(m, -1.00, 1.00, 11.62, 11.86, 2.82, 2.88, 'black', .02)
    BODY.cut(m, 10.47, 1, 'dark', uvf=lambda p: Z.uv('dark', .5, .5), scale=.97)                                                       # перегородка кабіни
    if not Z.LOW:
        for x in (-.55, .55): pipe(m, [(x, 11.45, 1.50), (x, 11.50, 2.05)], .016, 'black', 8)
        box(m, -.14, .14, 11.70, 11.10, 1.45, 2.00, 'black', .02)
        for yy in np.arange(8.3, -5.5, -.80):
            for x0 in (-1.20, -.70, .30, .80): box(m, x0, x0 + .44, yy, yy - .45, 1.45, 1.90, 'dark', .02); box(m, x0, x0 + .44, yy - .40, yy - .48, 1.45, 2.45, 'seat', .02)


def build():
    lo = Z.LOW; m, g = Mesh(), Mesh()
    ys = sorted({14.4, 14.38, 14.35, 14.3, 14.25, 14.15, 14.0, 13.8, 13.6, 13.4, 13.2, 12.95, 12.8, 12.6, 12.4, 12.2, 12.1, 12.0, 11.9, 11.8, 11.7, 11.6, 11.45, 11.3, 11.15, 11.0, 10.8, 10.5, 10.0} | set(np.round(np.arange(9.5, -5.01, -.5), 2)) | set(np.round(np.arange(-5.5, -11.81, -.5), 2)) | {-11.8})
    ys = sorted(set(ys[::3]) | {ys[-1], ys[0]}) if lo else ys; ts = np.linspace(0, 1, 15 if lo else 53)
    BODY.mesh(m, ys, ts); yi = [y for y in ys if -6.0 <= y <= 12.6]; BODY.mesh(m, yi, ts, inset=.04, flip=True, uvf=lambda y, t: Z.uv('inner', (y - BODY.y0) / (BODY.y1 - BODY.y0), t))
    for y, n in ((yi[0], 1), (yi[-1], -1)): BODY.cut(m, y, n, 'dark', uvf=lambda p: Z.uv('dark', .5, .5), scale=.97)
    BODY.cut(m, BODY.y0, -1, 'main', uvf=lambda p: Z.uv('main', .5, .5)); BODY.cut(m, BODY.y1, 1, 'main', uvf=lambda p: Z.uv('main', .5, .5))
    f = lambda y, t: Z.uv('glass', .5, .5); tg = ts[ts > .40]; BODY.mesh(g, yi, tg, inset=.012, flip=True, uvf=f); BODY.mesh(g, yi, tg, inset=.011, uvf=f)
    WING.mesh(m, 14); STAB.mesh(m, 10); FIN.mesh(m, 12, sides=(1,)); DORSAL.mesh(m, 6, sides=(1,)); interior(m)
    FAIR.mesh(m, np.linspace(FAIR.y0, FAIR.y1, 8 if lo else 22), np.linspace(0, 1, 9 if lo else 25), 'main', uvf=lambda y, t: Z.uv('main', .5, .5))
    turn(m, [(0, 0), (.30, .25), (.32, 2.2), (.25, 2.9), (0, 3.2)], 'fin', (0, -9.60, 8.00), (0, -1, 0), 16, 30)                        # обтічник на перетині кіля й стабілізатора
    for s in (-1, 1): nacelle(m, s); gear(m, s)
    y, r = 11.30, .33                                                                                                                  # передня нога
    for wx in (-.19, .19): tyre(m, wx, y, r, r, .18, 'steel', 26)
    pipe(m, [(0, y + .1, 1.05), (0, y, .33)], .075, 'steel', 12); pipe(m, [(-.29, y, .33), (.29, y, .33)], .05, 'steel', 10); pipe(m, [(0, y - .05, .80), (0, y - .85, 1.00)], .04, 'steel', 10)
    if not lo:
        for sx in (-1, 1): pipe(m, [(sx * .92, 13.45, 2.05), (sx * .97, 13.7, 2.05)], .014, 'steel', 6)                               # ПВД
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
