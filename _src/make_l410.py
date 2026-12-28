"""Л-410УВП «Турболет» на стоянці: aircraft/l410_red (червона й чорна смуги, як UR-MAG) і aircraft/l410_blue (блакитна смуга, сірий низ, чорний ніс, як UR-SKD), без назв і реєстрацій.

Довжина 14,4 м, розмах 19,48 м, висота 5,83 м, хорда крила 2,53 -> 1,27 м, база шасі 3,67 м, колія 3,65 м (опубліковані дані виробника).
Обвід збоку, скління, вікна, гондоли, кіль, колеса виміряно з фото Wikimedia Commons «Let L-410 - RIAT 2017 (36273769233) (2)»: знімок розвернуто на 5,1 градуса,
масштаб за довжиною, бокові деталі виправлено на поворот літака 11,5 градуса (його дає різниця положень близького й далекого колеса; база тоді збігається з опублікованою).
Вигляд спереду - «Лет Л-410 820924 RP5854», «Let L-410UVP-E3 Turbolet AN0193628», «Let L-410UVP Turbolet, Rair Aero AN1502833».
Лівреї: UR-MAG - «Let L-410UVP Turbolet, Magellan AN1769570», «Лет Л-410 820924 RP5853» і RP5854 (опуклі бокові шибки кабіни); UR-SKD - «Skaiden AN0800999», «Skaidens AN1243022». Дошка - «L-410 Cockpit».
Обтічник шасі, щиток, стійка, корма гондоли, кронштейни закрилка й елерона - з фото JetPhotos борту «02» (зав. № 820739) і 7Q-OLV: масштаб за колесом 0,73 м.
Припущення: ширини носа й хвоста (креслення згори у відкритому доступі немає), товщина профілів, крок дев'яти вікон правого борту, крісла салону, місце прапорця на червоному. Осі: x праворуч, y ніс, z вгору.
Запуск: python make_l410.py [тека виводу [red|blue]], потім close_holes.py --fix"""
import math
import sys

import numpy as np

import cockpit as C
import make_skp11 as Z
from airframe import Body, Skin, Wing, blade, duct, glazed, sdf, soft
from asset_kit import Kit, Mesh, face, moved, turn
from make_aeroclub import common, flag, tyre
from make_stand_equipment import box, pipe

K = Kit('l410_red', dict(C.AIR, fus=(12, 0, 2024, 690), spon=(0, 690, 1100, 190), plate=(1100, 690, 948, 190)), 2048, 2048, ('steel', 'black', 'main', 'trim', 'alu', 'cowl'), 410); K.nml = 'l410'
NOSE = 7.21                                                                                   # u - відстань від носа, y = NOSE - u


def body(rows, nu, nl, reg='fus'): return Body([(NOSE - r[0], *r[1:5], *(r[5:] or (nu, nl))) for r in rows], reg)


# (u, низ, верх, висота найширшого місця, півширина, показники дуг)
BODY = body([(.002, 1.20, 1.25, 1.225, .03, 2, 2), (.02, 1.15, 1.30, 1.225, .14, 2, 2), (.05, 1.10, 1.37, 1.23, .24, 2, 2), (.10, 1.065, 1.405, 1.235, .34, 2, 2), (.20, .995, 1.465, 1.24, .46, 2, 2.1), (.35, .925, 1.555, 1.25, .57, 2, 2.1), (.50, .875, 1.62, 1.26, .65, 2, 2.2),
             (.80, .81, 1.73, 1.30, .77, 2.1, 2.2), (1.10, .75, 1.82, 1.35, .86, 2.1, 2.2), (1.50, .71, 1.945, 1.43, .945, 2.2, 2.2), (1.82, .69, 2.05, 1.50, .99, 2.2, 2.3), (2.0, .69, 2.24, 1.55, 1.005, 2.4, 2.3), (2.20, .70, 2.425, 1.59, 1.02, 2.5, 2.3), (2.40, .70, 2.58, 1.62, 1.03, 2.6, 2.3),
             (2.55, .70, 2.66, 1.64, 1.035, 2.6, 2.3), (2.70, .705, 2.72, 1.65, 1.035, 2.6, 2.3), (2.90, .71, 2.77, 1.67, 1.04, 2.6, 2.3), (3.20, .71, 2.82, 1.68, 1.04, 2.6, 2.3), (3.60, .71, 2.84, 1.68, 1.04, 2.6, 2.3), (5.0, .72, 2.845, 1.68, 1.04, 2.6, 2.3), (7.0, .745, 2.86, 1.68, 1.04, 2.6, 2.3),
             (8.0, .78, 2.86, 1.69, 1.04, 2.6, 2.3), (8.6, .82, 2.85, 1.70, 1.01, 2.6, 2.2), (9.2, .90, 2.835, 1.72, .97, 2.5, 2.2), (9.6, .975, 2.82, 1.74, .93, 2.5, 2.2), (10.0, 1.08, 2.79, 1.77, .88, 2.4, 2.1), (10.5, 1.23, 2.765, 1.83, .79, 2.4, 2.1), (11.0, 1.39, 2.74, 1.90, .69, 2.3, 2),
             (11.6, 1.615, 2.665, 2.03, .54, 2.2, 2), (12.2, 1.79, 2.58, 2.13, .38, 2.2, 2), (12.8, 2.0, 2.50, 2.24, .20, 2, 2), (13.1, 2.13, 2.45, 2.29, .08, 2, 2)], 2.6, 2.3)
WZ, SPAN = 2.90, 9.74
WING = Wing([(0, (0, 2.46, WZ), 2.53, .18, .01), (SPAN - .20, (SPAN - .20, 2.15, WZ + (SPAN - .20) * math.tan(math.radians(1.75))), 1.28, .12, 0)], 'wtop', 'wbot', (0, 0, 1), .03, .20, .40)
STAB = Wing([(0, (0, NOSE - 11.20, 3.27), 1.80, .11, 0), (3.30, (3.30, NOSE - 11.72, 3.27 + 3.30 * math.tan(math.radians(7))), 1.08, .10, 0)], 'stt', 'stb', (0, 0, 1), 0, .10, .45)
FZ = 2.35
FIN = Wing([(0, (0, NOSE - 11.0, FZ), 2.02, .11, 0), (.71, (0, NOSE - 10.80, FZ + .71), 2.42, .11, 0), (3.45, (0, NOSE - 12.94, FZ + 3.45), 1.39, .10, 0)], 'fin', 'fin', (1, 0, 0), 0, .03, .5)
DORSAL = body([(8.70, 2.70, 2.86, 2.80, .02), (9.3, 2.65, 2.93, 2.75, .10), (10.0, 2.60, 3.03, 2.72, .13), (10.6, 2.55, 3.11, 2.70, .13), (11.0, 2.5, 3.15, 2.70, .12), (11.4, 2.5, 3.15, 2.70, .10)], 1.7, 2)
VENT = body([(10.45, 1.20, 1.28, 1.24, .02), (10.65, 1.165, 1.36, 1.28, .045), (11.6, 1.32, 1.70, 1.5, .05), (12.55, 1.49, 2.0, 1.8, .045), (12.78, 1.53, 2.05, 1.85, .035), (12.98, 1.90, 2.20, 2.05, .015)], 2, 2)
# обтічник шасі: суцільний під черевом, попереду ноги широкий і обрізаний на SY, далі вужчий; виміряно з фото JetPhotos 12151... («02», зав. № 820739) за колесом 0,73 м
SPON = body([(4.22, .74, .84, .80, .88), (4.40, .65, .98, .82, 1.03), (4.55, .585, 1.05, .82, 1.17), (4.72, .53, 1.10, .82, 1.32), (4.95, .475, 1.15, .82, 1.45), (5.20, .44, 1.18, .82, 1.52), (5.34, .43, 1.19, .82, 1.54)], 3, 3.2, 'spon')
SPOR = body([(5.34, .43, 1.17, .82, 1.26), (5.80, .44, 1.17, .82, 1.24), (6.20, .48, 1.12, .82, 1.19), (6.60, .56, 1.02, .82, 1.10), (6.95, .67, .92, .82, 1.0), (7.10, .72, .86, .80, .94)], 3, 3.2, 'spon'); SY = NOSE - 5.34
PLU, PLZ, PLX = [5.10, 5.30, 5.55, 5.90, 6.30, 6.60, 6.85, 7.02], [1.07, 1.125, 1.15, 1.145, 1.095, 1.01, .90, .80], [1.50, 1.86, 2.02, 2.06, 2.05, 1.94, 1.66, 1.20]      # щиток над колесом: відстань від носа, висота кореня, зовнішній край
FLAPS, AIL = (2.92, 3.92, 5.02), (6.45, 8.35)                                               # кронштейни закрилка й елерона, м від осі (за перспективою фото, приблизно)
NX, NYP, NZ = 2.41, 3.60, 2.69                                                              # гондола: вісь, площина гвинта
NAC = Body([(3.43, 2.43, 2.95, 2.69, .262, 2, 2), (3.20, 2.40, 2.965, 2.69, .31, 2, 2), (3.18, 2.13, 2.97, 2.51, .335, 2.5, 2.6), (3.10, 2.10, 2.98, 2.50, .36, 2.6, 2.7), (2.80, 2.085, 3.0, 2.49, .385, 2.6, 2.8), (2.50, 2.10, 3.02, 2.50, .39, 2.6, 2.8), (2.10, 2.11, 3.05, 2.53, .385, 2.6, 2.7), (1.70, 2.15, 3.07, 2.58, .375, 2.6, 2.6),
            (1.20, 2.245, 3.08, 2.68, .355, 2.5, 2.4), (.80, 2.355, 3.0, 2.72, .32, 2.4, 2.2), (.50, 2.49, 2.95, 2.75, .27, 2.3, 2), (.34, 2.60, 2.92, 2.78, .21, 2.2, 2), (.24, 2.70, 2.88, 2.80, .12, 2, 2), (.20, 2.79, 2.82, 2.805, .02, 2, 2)], 'nac')
WIN = {-1: [4.19, 4.66, 5.14, 5.67, 6.20, 6.76, 8.0], 1: [4.19, 4.66, 5.14, 5.67, 6.20, 6.76, 7.30, 7.84, 8.38]}; WINZ = (1.845, 2.21)      # середини вікон, u; двері салону ліворуч
RED, BLUE, BLACK, GREY = (200, 32, 26), (58, 134, 190), (28, 29, 32), (170, 176, 178)
PAL = {'red': dict(s=RED, low=None), 'blue': dict(s=BLUE, low=GREY)}
VAR = ['red']; CACHE = {}
US = [0, .5, 1.1, 1.9, 2.8, 3.8, 9.0, 11.0, 12.5, 13.1]
BAND = {'red': ([1.29, 1.36, 1.47, 1.60, 1.72, 1.79, 1.79, 1.93, 2.10, 2.15], [1.35, 1.50, 1.72, 1.95, 2.15, 2.24, 2.24, 2.25, 2.33, 2.33]),
        'blue': ([1.20, 1.28, 1.40, 1.55, 1.68, 1.76, 1.76, 1.95, 2.13, 2.18], [1.28, 1.42, 1.62, 1.85, 2.0, 2.10, 2.10, 2.20, 2.29, 2.31])}
# дошка за фото «L-410 Cockpit»: по шість приладів у пілотів, посередині два стовпці по чотири прилади двигунів і дрібні ліворуч
DIALS = [(u + o, v, r, k) for o in (0, .69) for u, v, r, k in ((.065, .30, .030, 'speed'), (.150, .30, .036, 'adi'), (.235, .30, .030, 'alt'), (.065, .70, .030, 'clock'), (.150, .72, .032, 'compass'), (.235, .70, .030, 'vario'))] + \
        [(u, v, .026, k) for u in (.555, .625) for v, k in ((.13, 'rpm'), (.37, 'temp'), (.61, 'rpm'), (.85, 'tri'))] + [(.40, .30, .018, 'small'), (.455, .30, .018, 'small'), (.375, .85, .018, 'small'), (.425, .85, .018, 'small'), (.475, .87, .018, 'small')]


def extra(d, w, h):
    C.lamps(d, w * .37, h * .06, w * .48, h * .15, 5, 2); C.switches(d, w * .38, h * .50, w * .49, h * .62, 6, 1, (2,)); C.lamps(d, w * .05, h * .03, w * .26, h * .09, 8, 1); C.lamps(d, w * .74, h * .03, w * .95, h * .09, 8, 1)


def band(y, v):
    from scipy.interpolate import PchipInterpolator as Pc
    u = np.clip(NOSE - y, 0, 13.1); return Pc(US, BAND[v][0])(u), Pc(US, BAND[v][1])(u)


def bulge(y, z): return np.sqrt(np.clip(1 - ((NOSE - y - 2.98) / .285) ** 2 - ((z - 2.365) / .225) ** 2, 0, 1)) if VAR[0] == 'red' else np.zeros_like(np.asarray(y, float))      # опукла бокова шибка UR-MAG


def glazing(y, x, z):
    """відстань до межі скління (усередині від'ємна), u вздовж, z: дві лобові шибки, трикутна й бокова; у UR-MAG бокова кругла опукла"""
    u, ax = NOSE - np.asarray(y, float), np.abs(x); f = np.maximum(sdf([(1.0, 2.165), (2.19, 2.21), (2.47, 2.485), (1.0, 2.465)], u, z, .03), .045 - ax); t = sdf([(2.31, 2.155), (2.69, 2.19), (2.67, 2.505), (2.62, 2.505)], u, z, .02)
    s = (np.hypot((u - 2.98) / .285, (z - 2.365) / .225) - 1) * .25 if VAR[0] == 'red' else sdf([(2.77, 2.54), (3.20, 2.545), (3.23, 2.24), (2.80, 2.21)], u, z, .03)
    return np.where((z > 1.9) & (u < 3.6), np.minimum(f, np.minimum(t, s)), 1)


def tex(v):
    p = PAL[v]; VAR[0] = v; K.name = 'l410_' + v; K.alpha[:] = 255; K.rel[:] = 0; base = (232, 233, 230); low = p['low'] or base; common(K)
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((205, 215, 224), (160, 172, 184), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 40; K.cut(K.gloss, 'glass')[:] = 235; C.air_tex(K, DIALS, extra, base, cloth=(70, 62, 52))
    for k in ('fus', 'wtop', 'wbot', 'fin', 'stt', 'stb', 'nac'): K.fill(k, base, 150, 0, .004, .008)
    for k, c, r, q in (('steel', (128, 130, 128), 1.6, 120), ('black', (30, 30, 30), 2.3, 0), ('trim', p['s'], 2.1, 0), ('alu', (176, 178, 178), 2.2, 140)): K.paint(k, c, r, .05, 110, q)
    K.fill('main', low, 150, 0, .004, .008)                                                                                                    # обтічники й щитки: рівна фарба низу
    for k in ('spon', 'plate'): K.fill(k, low, 150, 0, .004, .01); S = Skin(K, k); _, _, w, h = K.reg[k]; a = 4.22 + np.arange(w)[None] / w * 2.88 * np.ones((h, 1)) if k == 'spon' else 5.10 + np.arange(w)[None] / w * 1.92 * np.ones((h, 1)); b = np.arange(h)[:, None] / h * np.ones((1, w)) * (2.1 if k == 'spon' else 1.05); [(S.line(a - f, .004, .4, 1.4), S.rivets(a - f + .014, b, .03, .0034, .2)) for f in (4.62, 5.0, 5.30, 5.80, 6.30, 6.80)]; [(S.line(b - f, .004, .3, 1.2), S.rivets(b - f + .014, a, .03, .0034, .2)) for f in ((.5, 1.0) if k == 'spon' else (.35, .97))]
    K.fill('wbot', (196, 200, 201), 150, 0, .004, .01); K.fill('spin', (40, 41, 43), 120, 0, .004, .01); K.fill('prop', (168, 171, 172), 110, 0, .01, .02); S = Skin(K, 'prop'); _, _, w, h = K.reg['prop']; q = np.ones((h, 1)) * np.arange(w) / w; S.area(soft(q - .90, .004), (226, 164, 30), 100); S.area(soft(.38 - q, .01), (40, 41, 43), 90)
    # фюзеляж
    S = Skin(K, 'fus'); Y, T, P, L = BODY.grid(K); u = NOSE - Y; x, z = P[..., 0], P[..., 2]; ax = np.abs(x); lo, hi = band(Y, v)
    if v == 'blue':
        S.area(soft(lo - .11 - z, .006), GREY); S.area(soft(np.minimum(z - lo, hi - z), .006), BLUE); sill = np.interp(u, [2.2, 2.6, 3.42], [2.14, 2.13, 2.12])
        S.area(soft(np.minimum(np.minimum(z - hi, sill - z), 3.43 - u), .006), BLACK); S.area(soft(.46 - u, .006), BLACK)
    else:
        c, d = np.interp(u, [1.0, 1.9, 2.8, 3.8, 9.0, 10.5, 12.0], [1.33, 1.46, 1.53, 1.57, 1.57, 1.66, 1.85]), np.interp(u, [1.0, 1.9, 2.8, 3.8, 9.0, 10.5, 12.0], [0, .08, .12, .13, .13, .10, 0])
        S.area(soft(d - np.abs(z - c), .006) * (d > .004), BLACK); k = np.clip((u - 1.8) / 1.0, 0, 1); k = k * k * (3 - 2 * k); hi = hi * k + (1.33 + .72 * ax) * (1 - k); lo = lo * k + (1.24 + .40 * ax) * (1 - k)      # на носі смуги сходяться клином (RP5854)
        S.area(soft(np.minimum(z - lo, hi - z), .006), RED); sill = np.interp(u, [2.0, 2.55], [2.145, 2.10]); S.area(soft(np.minimum(np.minimum(z - hi - .06, sill - z), 2.55 - u), .006), BLACK)
    S.area(soft(np.minimum(np.minimum(u - 3.43, 3.66 - u), z - 1.68), .006), (34, 35, 36), 60)                                                  # протиобмерзальна накладка в площині гвинта
    gl = glazing(Y, x, z); side = ax > .6; cab = np.ones_like(Y)
    for s in (-1, 1):
        for c in WIN[s]: cab = np.where(x * s > 0, np.minimum(cab, sdf([(c - .165, WINZ[0]), (c + .165, WINZ[0]), (c + .165, WINZ[1]), (c - .165, WINZ[1])], u, z, .085)), cab)
    S.window(np.where(side, cab, 1), .020, (52, 54, 54)); C.inner_edges(K)
    door = np.where(side & (x < 0), sdf([(7.55, .98), (8.42, .98), (8.42, 2.56), (7.55, 2.56)], u, z, .10), 1); hatch = np.where(side & (x > 0), sdf([(2.80, 1.02), (3.40, 1.02), (3.40, 2.13), (2.80, 2.13)], u, z, .10), 1)
    if v == 'blue': S.area(soft(.020 - np.abs(door - .024), .004), BLUE); S.area(soft(.020 - np.abs(door - .024), .004) * (z > lo) * (z < hi), base)
    else:
        for q in (door, hatch): S.area(soft(.016 - np.abs(q - .02), .004), RED); S.area(soft(.016 - np.abs(q - .02), .004) * (z > lo) * (z < hi), base)
    S.line(door, .005, .55, 2.2); S.line(hatch, .005, .55, 2.2)
    lens = sdf([(.02, 1.09), (.30, 1.075), (.44, 1.0), (.36, .90), (.02, .90)], u, z, .03); S.area(soft(-lens, .004), (52, 56, 60), 215); S.line(np.where(u < .8, lens, 1), .006, .6, 1.8)         # скло фар
    for c in (-.30, 0, .30): q = np.hypot(x - c, (z - .995) * 1.6); S.area(soft(.105 - q, .006) * (u < .6), (186, 190, 192), 200, 90); S.area(soft(.045 - q, .006) * (u < .6), (236, 236, 224), 220)
    k = (gl > .03) & (cab > .02) & (u > .6); S.line(u - .47, .005, .5, 1.8)
    S.line(np.where(side | (u < 2), sdf([(1.10, 1.47), (1.90, 1.47), (1.90, 1.98), (1.10, 1.78)], u, z, .04), 1), .004, .4, 1.4)                         # кришка носового багажника
    for q in (1.05, 1.95, 2.55, 3.30, 4.0, 4.9, 5.9, 6.9, 7.5, 8.65, 9.2, 9.8, 10.4, 11.0, 11.7, 12.4): S.line(u - q, .004, .30, 1.1, k); S.rivets(u - q + .014, L, .035, .0036, .13, k)
    for q in (1.42, 2.62): S.line(z - q, .004, .28, 1, side & k); S.rivets(z - q - .013, Y, .035, .0036, .12, side & k)
    for s in (-1, 1): q = (u - 2.05) if s < 0 else (2.51 - u); m = (x * s > 0) & (ax > .3); flag(S, np.where(m, q, -9), z - (1.20 if v == 'blue' else 1.02), .46, .30)
    S.dirt(np.clip(K.n('fus', 14, 5) * .06 + np.interp(z, [.72, 1.0], [.14, 0]) - .03, 0, .2) * (z < 1.0)); S.dirt(np.clip(np.interp(u, [4.5, 6.5, 12], [0, .08, 0]) * (1 + K.n('fus', 20, 4) * .3), 0, .13) * (z < 1.5) * (ax < .6))
    for a in (K.rgb, K.alpha, K.gloss, K.metal, K.rel): a[:690, :12] = a[:690, 12:13]; a[:690, -12:] = a[:690, -13:-12]                                # поля, щоб ніс не змішувався з хвостом на краю текстури
    # крило: чорні пневматичні протиобмерзачі на носку
    for k in ('wtop', 'wbot'):
        S = Skin(K, k); s, c, _ = WING.grid(K, k); q = c * WING.ch(s); S.line(np.where(s > 1.05, c - .74, 1), .006, .6, 2.5)
        for r in (1.05, 5.75, 9.45): S.line(s - r, .006, .55, 2, c > .72)
        for r in np.arange(1.5, 9.5, .62): S.line(s - r, .003, .25, .8, c < .72); S.rivets(s - r + .014, q, .035, .0036, .10, c < .72)
        for f in (.10, .35, .72): S.rivets(c - f, s, .035, .0036, .12)
        S.area(soft(.17 - q, .006) * ((s > 2.8) | (s < 2.0)) * (s > 1.05), (30, 31, 32), 60); S.area(soft(s - 9.60, .01), RED, 140)
        S.dirt(np.clip(K.n(k, 30, 6) * .08 + np.clip(.5 - np.abs(s - NX) * .8, 0, .25) * (c > .3) * (k == 'wtop') - .02, 0, .25))
    for k in ('stt', 'stb'): S = Skin(K, k); s, c, _ = STAB.grid(K, k); S.line(c - .62, .007, .55, 2.5); [S.line(s - f, .003, .25, .8, c < .62) for f in (.8, 1.6, 2.4)]; S.area(soft(.12 - c * STAB.ch(s), .006), (30, 31, 32), 60); S.area(soft(s - 3.22, .01), RED)
    S = Skin(K, 'fin'); s, c, _ = FIN.grid(K, 'fin'); hinge = np.interp(s, [0, 3.45], [.70, .62])
    if v == 'red': S.area(soft(c - hinge, .003), RED)
    S.line(c - hinge, .008, .6, 2.5); [S.line(s - f, .003, .25, .8, c < hinge) for f in (.75, 1.5, 2.3, 3.0)]; S.rivets(c - hinge + .03, s, .035, .0036, .12); S.area(soft(.11 - c * FIN.ch(s), .006) * (s > .85) * (s < 3.2), (30, 31, 32), 60)
    # гондола
    S = Skin(K, 'nac'); Y, T, P, L = NAC.grid(K); x, z = P[..., 0], P[..., 2]
    if v == 'red':
        S.area(soft(z - 2.86, .006), RED); S.area(soft(np.minimum(z - 2.90, Y - 2.75), .02), base); S.area(soft(np.minimum(z - 2.52, 2.83 - z), .006), BLACK); S.area(soft(np.minimum(z - 2.45, 2.49 - z), .006), RED); S.area(soft(np.minimum(1.95 - Y, 2.45 - z), .006), RED); S.area(soft(Y - 3.12, .006), BLACK)      # торець капота суцільний: на крутій стінці смуги рвуться
    else: S.area(soft(np.minimum(z - 2.78 - (Y - 2.4) * .12, 3.05 - Y), .006), BLUE); S.area(soft(np.minimum(np.minimum(z - 2.46, 2.76 + (Y - 2.4) * .12 - z), 2.92 - Y), .006), BLACK)
    for q in (3.12, 2.72, 1.95, 1.30): S.line(Y - q, .004, .45, 1.5); S.rivets(Y - q + .014, L, .03, .0034, .13)
    S.line(np.where(Y < 3.3, z - 2.44, 1), .004, .45, 1.5); S.rivets(np.where(Y < 3.3, z - 2.425, 1), Y, .03, .0034, .13)
    for k in range(6): S.line(np.where((np.abs(x) > .2) & (z > 2.60) & (z < 2.74), Y - 1.75 - k * .028, 1), .004, .5, 1.6)                               # жалюзі
    S.dirt(np.clip(K.n('nac', 5, 60) * .06 + np.clip(1 - np.abs(z - 2.72) / .16, 0, 1) * np.interp(Y, [.8, 2.8, 2.95], [.10, .38, 0]) - .04, 0, .4)); K.save(nml=v == 'red')


# ================================================================ геометрія
def nacelle(m, s):
    lo = Z.LOW; x = s * NX; g = Mesh(); ys = [.20, .215, .24, .29, .34, .42, .50, .62, .80, 1.0, 1.20, 1.45, 1.70, 1.90, 2.10, 2.30, 2.50, 2.65, 2.80, 2.95, 3.10, 3.18, 3.20, 3.28, 3.36, 3.43]; b = lambda p: Z.uv('black', .5, .5)
    NAC.mesh(g, [y for i, y in enumerate(ys) if i % 2 == 0 or y in (3.18, 3.20, 3.43)] if lo else ys, np.linspace(0, 1, 11 if lo else 35)); NAC.cut(g, 3.43, 1, 'black', uvf=b); NAC.cut(g, .20, -1, 'cowl', uvf=lambda p: Z.uv('cowl', .5, .5))
    duct(g, 3.40, 2.285, .315, .150, 2.8, .265, .095, 3.05, .19)                                                                                # широкий забірник під коком
    for q in (-1, 1): turn(g, [(.115, 0), (.115, .26), (.105, .285), (.095, .26), (.095, .06)], 'steel', (q * .24, 3.0, 2.73), (q, 0, 0), 14 if lo else 24, 40); turn(g, [(0, .10), (.096, .10)], 'black', (q * .24, 3.0, 2.73), (q, 0, 0), 14 if lo else 24, 40)   # вихлопні патрубки
    m.tris += moved(g, x).tris
    turn(m, [(0, -.36), (.05, -.345), (.11, -.27), (.17, -.16), (.215, -.05), (.243, .06), (.255, .16), (.10, .165)], 'spin', (x, NYP, NZ), (0, -1, 0), 32, 40)
    ST = [(.12, .10, .09, 60), (.20, .12, .07, 56), (.30, .19, .048, 48), (.45, .235, .032, 38), (.62, .245, .022, 29), (.82, .235, .016, 23), (.94, .215, .012, 20), (.985, .16, .008, 19), (1.0, .08, .005, 19)]
    for k in range(3): blade(m, 1.25, 'prop', ST if not lo else ST[::2] + [ST[-1]], (x, NYP + .02, NZ), math.pi / 2 + k * 2 * math.pi / 3, 8, s)


def plate(m, tri, x, t, reg='wbot'):
    """плоска деталь товщиною t у площині x = const: tri - опуклий контур (y, z)"""
    c = np.mean(tri, 0); u = Z.uv(reg, .515, .55)
    for q in (-1, 1): face(m, [(x + q * t / 2, y, z) for y, z in tri], (q, 0, 0), [u] * len(tri))
    for (y0, z0), (y1, z1) in zip(tri, tri[1:] + tri[:1]):
        n = np.array([0, z1 - z0, y0 - y1], float); n /= np.linalg.norm(n); n = n if n[1] * ((y0 + y1) / 2 - c[0]) + n[2] * ((z0 + z1) / 2 - c[1]) > 0 else -n
        face(m, [(x - t / 2, y0, z0), (x + t / 2, y0, z0), (x + t / 2, y1, z1), (x - t / 2, y1, z1)], n, [u] * 4)


def low(r, c):
    """низ крила: точка на відстані r від осі, частка хорди c від носка"""
    from airframe import naca
    x, _, lo = naca(float(np.interp(r, [0, 9.54], [.18, .12])), .03, 40); return WING.yle(r) - c * WING.ch(r), WZ + r * math.tan(math.radians(1.75)) + float(np.interp(c, x, lo)) * WING.ch(r)


def brackets(m, s):
    """зовнішні шарніри закрилка: нерухома трикутна щока на крилі, важіль закрилка, вісь у нижній точці, тяга; далі обтічник і тяга елерона"""
    lug = lambda x, y, z, r, w: turn(m, [(0, -w), (r, -w), (r, w), (0, w)], 'steel', (x, y, z), (1, 0, 0), 14, 40)
    for r in FLAPS:
        x = s * r; f, a, b, e, t = (low(r, c) for c in (.44, .665, .705, .80, .90)); py, pz = low(r, .70)[0], low(r, .68)[1] - .235; up = .03
        for q in (-.024, .024):                                                              # дві щоки з прорізом для важеля
            plate(m, [(f[0], f[1] + up), (a[0], a[1] + up), (py - .032, pz - .012), (py + .012, pz - .036), (py + .036, pz + .004)], x + q, .008)
        k = ((b[0] + e[0]) / 2, (b[1] + e[1]) / 2)
        plate(m, [(b[0], b[1] + up), (k[0] - .02, k[1] + up), (k[0] - .01, k[1] - .05), (py - .030, pz + .004), (py - .004, pz - .030), (py + .030, pz + .004)], x, .022)
        plate(m, [(k[0] + .02, k[1] + up), (t[0], t[1] + up), (e[0] - .025, e[1] - .115), (e[0], e[1] - .140), (e[0] + .025, e[1] - .115)], x + .012, .010)
        lug(x, py, pz, .026, .042); lug(x, e[0], e[1] - .115, .018, .03); lug(x, a[0] + .06, a[1] - .045, .013, .036)
        if not Z.LOW: pipe(m, [(x + .02, e[0], e[1] - .115), (x + .02, a[0] - .02, a[1] - .15)], .011, 'steel', 8)
    r = AIL[0]; f, a, h = (low(r, c) for c in (.42, .64, .83)); x = s * r; g = Body([(a[0], a[1] - .062, a[1] + .02, a[1] - .02, .040, 2, 2), ((a[0] * 2 + f[0]) / 3, a[1] - .045, a[1] + .03, a[1] - .01, .034, 2, 2), (f[0], f[1] - .003, f[1] + .02, f[1] + .006, .004, 2, 2)])
    q = Mesh(); c = lambda y, t: Z.uv('cowl', .5, .5); g.mesh(q, np.linspace(g.y0, g.y1, 4 if Z.LOW else 10), np.linspace(0, 1, 5 if Z.LOW else 13), 'cowl', uvf=c); g.cut(q, g.y0, -1, 'black', uvf=lambda p: Z.uv('black', .5, .5)); m.tris += moved(q, x).tris
    pipe(m, [(x, a[0] + .02, a[1] - .028), (x, h[0], h[1] - .095)], .010, 'steel', 8); plate(m, [(h[0] + .05, h[1] + .02), (h[0] - .05, h[1] + .02), (h[0] - .012, h[1] - .11), (h[0] + .014, h[1] - .11)], x, .010); lug(x, h[0], h[1] - .095, .014, .02)
    r = AIL[1]; a, h = low(r, .70), low(r, .80); plate(m, [(a[0] + .07, a[1] + .02), (h[0], h[1] + .02), (a[0] - .05, a[1] - .075), (a[0] - .02, a[1] - .08)], s * r, .012); lug(s * r, a[0] - .035, a[1] - .062, .013, .016)      # зовнішній шарнір елерона


def fender(m, s):
    """щиток над колесом: вигнутий лист із відігнутим краєм і ребрами знизу"""
    us = np.linspace(PLU[0], PLU[-1], 7 if Z.LOW else 25); ks = np.linspace(0, 1, 4 if Z.LOW else 11); z0, xo = np.interp(us, PLU, PLZ), np.interp(us, PLU, PLX); X = .98 + (xo - .98)[:, None] * ks[None]; H = z0[:, None] - .25 * np.clip((X - 1.12) / .94, 0, 1) ** 2.1
    G = np.stack([X * s, NOSE - us[:, None] * np.ones_like(X), H], -1); N = np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1)); N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9); N *= np.where(N[..., 2:] < 0, -1, 1)
    for sg in (1, -1):
        for i in range(len(us) - 1):
            for j in range(len(ks) - 1):
                I = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]; U = [Z.uv('plate', a / (len(us) - 1), b / (len(ks) - 1)) for a, b in I]
                for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [G[I[k]] - N[I[k]] * (.014 if sg < 0 else 0) for k in t], [N[I[k]] * sg for k in t], [U[k] for k in t])
    e = [G[i, -1] for i in range(len(us))]
    for a, b in zip(e, e[1:]): face(m, [a, b, b - (0, 0, .032), a - (0, 0, .032)], (s, 0, 0), [Z.uv('plate', .5, .99)] * 4); face(m, [a - (s * .006, 0, 0), b - (s * .006, 0, 0), b - (s * .006, 0, .032), a - (s * .006, 0, .032)], (-s, 0, 0), [Z.uv('plate', .5, .99)] * 4)
    if not Z.LOW:
        for u in (5.62, 5.95, 6.28, 6.58):                                                      # ребра під листом
            w = float(np.interp(u, PLU, PLX)) - .10; z = float(np.interp(u, PLU, PLZ)); Q = [(x, z - .25 * max(0, (x - 1.12) / .94) ** 2.1 - .013) for x in np.linspace(1.16, w, 6)]
            for (xa, za), (xb, zb) in zip(Q, Q[1:]):
                for q in (-1, 1): face(m, [(s * xa, NOSE - u + q * .008, za), (s * xb, NOSE - u + q * .008, zb), (s * xb, NOSE - u + q * .008, zb - .045), (s * xa, NOSE - u + q * .008, za - .045)], (0, q, 0), [Z.uv('alu', .5, .5)] * 4)


def gear(m, s):
    """головна нога за фото зблизька: похила стійка з кільцями, коротка вісь назовні, підкіс, гальмо й болти маточини, щиток над колесом"""
    x, y, r = s * 1.825, NOSE - 6.04, .365; tyre(m, x, y, r, r, .23, 'steel', 32); top, kn = np.array([s * 1.36, NOSE - 5.40, .90]), np.array([s * 1.56, NOSE - 5.80, .43]); d = kn - top; L = np.linalg.norm(d); d /= L
    turn(m, [(0, -.03), (.070, -.03), (.074, .0), (.074, .05), (.064, .055), (.064, .20), (.071, .205), (.071, .235), (.064, .24), (.064, .36), (.072, .365), (.072, .40), (.050, .405), (.050, L), (0, L + .01)], 'cowl', top, d, 22, 30)
    ax = np.array([s * 1.60, y, r]); pipe(m, [tuple(kn - d * .02), tuple(ax)], .050, 'cowl', 14); pipe(m, [tuple(ax - (s * .05, 0, 0)), (s * 1.74, y, r)], .046, 'steel', 14); turn(m, [(.05, 0), (.125, .005), (.125, .055), (.05, .06)], 'black', (s * 1.655, y, r), (s, 0, 0), 24, 30)           # важіль, вісь, гальмо
    hub = s * (1.825 + .115 * .8); turn(m, [(.078, 0), (.078, .045), (.05, .05), (.05, .085), (0, .09)], 'steel', (hub, y, r), (s, 0, 0), 20, 30)
    if not Z.LOW:
        for k in range(8): q = k * math.pi / 4 + .2; turn(m, [(0, .03), (.013, .03), (.013, .072), (0, .074)][0:], 'alu', (hub, y + .062 * math.cos(q), r + .062 * math.sin(q)), (s, 0, 0), 8, 30)
        a, b = top + d * .10, top + d * .34
        pipe(m, [tuple(a + (0, .085, .0)), tuple(top + d * .60 + (0, .075, 0)), tuple(ax + (0, .10, .09))], .009, 'black', 6)                                                                                    # гальмівний шланг
    pipe(m, [tuple(top + d * .36 + (0, -.05, 0)), (s * 1.24, NOSE - 6.12, .86)], .030, 'cowl', 12); pipe(m, [tuple(top + (0, 0, .02)), (s * 1.0, NOSE - 5.40, .86)], .045, 'cowl', 12); pipe(m, [(s * 1.20, NOSE - 5.62, .98), (s * 1.24, NOSE - 6.40, .93)], .026, 'cowl', 10)       # підкоси
    plate(m, [(NOSE - 5.22, .88), (NOSE - 5.40, .60), (NOSE - 5.46, .62), (NOSE - 5.38, .92)], s * 1.50, .010); fender(m, s)


def interior(m):
    face(m, [(-.82, 5.0, 1.10), (.82, 5.0, 1.10), (.84, -1.5, 1.10), (-.84, -1.5, 1.10)], (0, 0, 1), [Z.uv('dark', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    C.flightdeck(m, BODY, DIALS, 1.60, .45, 4.95, 1.66, 1.20, 1.58, 3.80, 5.50, 1.86, .44, (4.50, 2.50, 4.05, 2.62, .40), .78); BODY.cut(m, 3.80, 1, 'lining', uvf=lambda p: Z.uv('lining', .5, .5), scale=.97)
    if not Z.LOW:
        for yy in np.arange(3.05, -.9, -.76):                                                                                                       # салон 1 + 2
            for a, b in ((-.80, -.38), (.02, .80)): box(m, a, b, yy, yy - .42, 1.42, 1.52, 'dark', .02); box(m, a, b, yy - .38, yy - .46, 1.46, 2.08, 'seat', .02)


def build(v):
    lo = Z.LOW; VAR[0] = v; m, g = Mesh(), Mesh(); us = [.002, .01, .02, .035, .05, .075, .10, .15, .20, .27, .35, .42, .50, .65, .80, .95, 1.10, 1.3, 1.50, 1.66, 1.82] + list(np.arange(1.9, 3.7, .08)) + list(np.arange(3.9, 9.0, .35)) + list(np.arange(9.2, 13.05, .3)) + [13.1]
    ys = sorted({round(NOSE - u, 4) for u in us}); ys[0], ys[-1] = BODY.y0, BODY.y1; ys = sorted(set(ys[::3]) | {ys[-1], ys[0]}) if lo else ys; ts = np.linspace(0, 1, 13 if lo else 49)
    yi = [y for y in ys if -1.5 <= y <= 5.6]; glazed(m, BODY, ys, ts, yi, .035, glazing, lambda y, t: Z.uv('inner', (y - BODY.y0) / (BODY.y1 - BODY.y0), t), step=.022)
    for y, n in ((yi[0], 1), (yi[-1], -1)): BODY.cut(m, y, n, 'lining', uvf=lambda p: Z.uv('lining', .5, .5), scale=.96)
    c = lambda y, t: Z.uv('cowl', .5, .5); BODY.cut(m, BODY.y0, -1, 'cowl', uvf=lambda p: Z.uv('cowl', .5, .5)); BODY.cut(m, BODY.y1, 1, 'fus', uvf=lambda p: Z.uv('fus', .9995, BODY.tz(BODY.y1, p[2])))
    f = lambda y, t: Z.uv('glass', .5, .5); tg = ts[ts > .30] if lo else np.linspace(.30, 1, 45); yi = yi if lo else sorted(set(yi) | set(np.round(np.arange(3.8, 5.5, .04), 3))); yg, zg = np.meshgrid(yi, tg, indexing='ij'); b = (.17 * bulge(yg, BODY.pos(yg, zg)[..., 2]))[..., None]
    BODY.mesh(g, yi, tg, inset=.010 - b, flip=True, uvf=f); BODY.mesh(g, yi, tg, inset=.009 - b, uvf=f); WING.mesh(m, 14); STAB.mesh(m, 10); FIN.mesh(m, 14, sides=(1,)); interior(m)
    for q, n in ((DORSAL, 14), (VENT, 12)): q.mesh(m, np.linspace(q.y0, q.y1, 6 if lo else n), np.linspace(0, 1, 7 if lo else 17), 'cowl', uvf=c)
    for q, n in ((SPON, 14), (SPOR, 12)): q.mesh(m, np.linspace(q.y0, q.y1, 5 if lo else n), np.linspace(0, 1, 9 if lo else 31), uvf=lambda y, t: Z.uv('spon', (NOSE - y - 4.22) / 2.88, t))
    SPON.cut(m, SY, -1, 'black', uvf=lambda p: Z.uv('black', .5, .5)); SPON.cut(m, SPON.y1, 1, 'spon', uvf=lambda p: Z.uv('spon', .01, .5)); SPOR.cut(m, SPOR.y0, -1, 'spon', uvf=lambda p: Z.uv('spon', .99, .5))
    for s in (-1, 1): nacelle(m, s); gear(m, s); brackets(m, s)
    y, r = NOSE - 2.37, .28; tyre(m, 0, y, r, r, .19, 'steel', 28); pipe(m, [(0, y + .14, .85), (0, y + .10, .56)], .065, 'steel', 12); pipe(m, [(0, y + .10, .60), (0, y + .06, .50)], .05, 'alu', 12)              # передня нога
    for s in (-1, 1): box(m, s * .13 - .015, s * .13 + .015, y - .07, y + .14, r - .03, .60, 'steel', .008)
    box(m, -.145, .145, y + .02, y + .14, .56, .61, 'steel', .01); box(m, -.16, .16, y + .28, y + .30, .42, .76, 'main', .006)                              # щиток ніші попереду колеса
    if not lo:
        pipe(m, [(-.20, NOSE - 3.35, .76), (-.24, NOSE - 3.62, .52)], .018, 'main', 8); pipe(m, [(.20, NOSE - 3.35, .76), (.24, NOSE - 3.62, .52)], .018, 'main', 8)                                        # антени під кабіною
        pipe(m, [(0, NOSE - 3.12, 2.80), (0, NOSE - 3.20, 3.10)], .022, 'main', 8); pipe(m, [(0, NOSE - 3.02, 3.10), (0, NOSE - 3.45, 3.10)], .014, 'main', 8)                                                  # Т-подібна антена над кабіною
        for u in (8.2, 9.1): pipe(m, [(0, NOSE - u, 2.83), (0, NOSE - u - .28, 3.24)], .010, 'alu', 6)
        for s in (-1, 1): q = np.array([BODY.tz(NOSE - 2.28, 1.51)]); p = BODY.pos(np.array([NOSE - 2.28]), q)[0] * (s, 1, 1); pipe(m, [tuple(p), tuple(p + (s * .10, .02, 0)), tuple(p + (s * .10, .20, 0))], .012, 'steel', 6)
        turn(m, [(0, 0), (.045, 0), (.045, .05), (0, .085)], 'lred', (0, NOSE - 13.55, FZ + 3.47), (0, 0, 1), 12)
    return m, g


def export(v, lods):
    CACHE.clear()

    def get(i):
        if Z.LOW not in CACHE: CACHE[Z.LOW] = build(v)
        return CACHE[Z.LOW][i].tris
    K.export('aircraft/l410_' + v, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


if __name__ == '__main__':
    for v in ('red', 'blue'):
        if v in sys.argv[2:] or not sys.argv[2:]: tex(v); export(v, ((False, 0, 250), (True, 250, 4000)))
