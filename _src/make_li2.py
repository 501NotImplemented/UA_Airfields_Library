"""Лі-2 на стоянці без реєстрацій, написів і розпізнавальних знаків: aircraft/li2_green (олива з темно-сірим низом, капоти зі стулками-жалюзі, як музейний борт у Києві),
aircraft/li2_metal (нефарбований пасажирський із синіми лініями вздовж вікон, як борти 1950-х у Жулянах).

Обриси, вікна, двері, крило, оперення, мотогондоли й шасі зняті з креслення Wikimedia Commons «Lisunov Li-2.svg» (MMK-Draw, CC BY-SA 4.0), масштаб за розмахом 28,81 м.
Фарба й деталі - за фото київського музейного борту, Жулян 1950-х, Банської Бистриці та Городця (жалюзі, кок, патрубки, вузька щілина капота).
Припущення: профіль крила, глибина ніші шасі, меблі кабіни й салону; лопаті на малому кроці.
Пасажирські двері на правому борту, вантажні - на лівому (лише li2_green). Осі: x праворуч, y ніс, z вгору; літак стоїть на хвостовому колесі.
Обводи задано в осях креслення: d - від носа, z - від низу капота; Y(d) - координата вздовж літака; стоянковий кут дає stand().
Запуск: python make_li2.py [тека виводу] [green] [metal]"""
import math
import sys

import numpy as np

import make_skp11 as Z
from airframe import Body, Skin, Wing, blade, sdf, smooth, soft, stand
from asset_kit import Kit, Mesh, face, made, moved, turn
from make_aeroclub import common, seat, tyre
from make_stand_equipment import box, pipe

REG = {'fus': (0, 0, 4096, 640), 'fusl': (0, 640, 4096, 640), 'wtop': (0, 1280, 2048, 300), 'wbot': (2048, 1280, 2048, 300), 'fin': (0, 1580, 640, 300), 'stt': (640, 1580, 640, 150), 'stb': (640, 1730, 640, 150),
       'nac': (1280, 1580, 800, 300), 'low': (2080, 1580, 400, 300), 'cowl': (2480, 1580, 400, 300), 'inner': (2880, 1580, 900, 300), 'fil': (3780, 1580, 316, 300), 'panel': (0, 1880, 500, 168), 'over': (500, 1880, 260, 100), 'prop': (500, 1984, 500, 60),
       'seat': (760, 1880, 100, 100), 'rubber': (860, 1880, 64, 64), 'glass': (924, 1880, 64, 64), 'dark': (988, 1880, 64, 64), 'lred': (1052, 1880, 64, 64), 'spin': (1116, 1880, 64, 64), 'wall': (1180, 1880, 128, 64), 'floor': (1308, 1880, 128, 64), 'ivory': (1436, 1880, 64, 64),
       'cyl': (1500, 1880, 64, 64), 'lgreen': (1564, 1880, 64, 64), 'lamp': (1628, 1880, 64, 64), 'dors': (1010, 1950, 680, 96), 'front': (1700, 1880, 168, 168), 'boot': (1870, 1880, 64, 64),
       'steel': (2048, 1880, 1024, 40), 'black': (2048, 1920, 1024, 40), 'main': (2048, 1960, 1024, 40), 'trim': (2048, 2000, 1024, 40), 'alu': (3072, 1880, 1024, 40), 'sec': (3072, 1920, 1024, 40)}
K = Kit('li2_green', REG, 4096, 2048, ('steel', 'black', 'main', 'trim', 'alu', 'sec'), 2)
C0 = 9.8
Y = lambda d: C0 - d
UY, UU = (Y(19.65), Y(3.10), Y(.95), Y(0)), (0, .691, .960, 1)                              # розгортка фюзеляжу: на кабіну втричі більше текселів
step = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))


CACHE = {}
CHD, CHZ = (.8, .9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4), (1.4, 1.5, 1.7, 1.8, 1.9, 2.0, 2.05, 2.1, 2.16)
CHX = ((.69, .73, .765, .79, .82, .87, .92, .96, .995, 1.03, 1.06), (.70, .73, .76, .79, .82, .875, .925, .965, 1.0, 1.03, 1.06), (.665, .70, .735, .775, .81, .872, .925, .965, 1.0, 1.035, 1.06), (.62, .66, .70, .75, .79, .862, .915, .96, .995, 1.03, 1.057), (.55, .60, .65, .705, .755, .84, .90, .95, .99, 1.025, 1.05),
       (.43, .49, .56, .63, .695, .805, .88, .932, .975, 1.015, 1.04), (.34, .41, .49, .57, .645, .775, .862, .917, .963, 1.005, 1.03), (.16, .25, .35, .455, .55, .72, .842, .90, .95, .995, 1.02), (.0, .08, .20, .33, .45, .665, .82, .885, .94, .985, 1.01))


def chin(d, z):
    """півширина борту під підвіконням кабіни (d, z): гладкий перехід носа в борт, знято за фото й кресленням"""
    if 'chin' not in CACHE: D = np.linspace(.8, 2.4, 161); A = np.array([smooth(np.array(CHD), np.array(r), D) for r in CHX]); V = np.linspace(1.4, 2.16, 153); CACHE['chin'] = np.array([smooth(np.array(CHZ), A[:, i], V) for i in range(161)])
    u, v = np.clip((d - .8) / .01, 0, 159.999), np.clip((z - 1.4) / .005, 0, 151.999); i, j = u.astype(int), v.astype(int); f, g = u - i, v - j; T = CACHE['chin']; return (T[i, j] * (1 - f) + T[i + 1, j] * f) * (1 - g) + (T[i, j + 1] * (1 - f) + T[i + 1, j + 1] * f) * g


class Hull(Body):
    """фюзеляж: нерівномірна розгортка і лобове скло клином (точки вище підвіконня відходять назад пропорційно відстані від осі)"""
    def pos(self, y, t):
        P = super().pos(y, t); x, z, d = P[..., 0].copy(), P[..., 2], Y(0) - P[..., 1]; q = .42 * x * step((z - 1.35) / .72) * step((d - .60) / .45) * (1 - step((d - 1.30) / .95)); P[..., 1] -= q; d = d + q
        k = step((z - 1.42) / .16) * (1 - step((z - 2.085) / .04)) * step((d - .88) / .1) * (1 - step((d - 2.15) / .25)); P[..., 0] = x + (chin(d, z) - x) * k; return P

    def _pixels(self, kit, key):
        _, _, w, h = kit.reg[key or self.key]; y = np.interp((np.arange(w) + .5) / w, UU, UY); U, T = np.meshgrid(y, 1 - (np.arange(h) + .5) / h); P = self.pos(U, T); d = np.linalg.norm(np.diff(P, axis=0, append=P[-1:]), axis=2); return U, T, P, np.cumsum(d[::-1], 0)[::-1]


def hull_uv(key): return lambda y, t: Z.uv(key, float(np.interp(y, UY, UU)), t)


def aa(d, w=.006):
    """soft, але перехід не вужчий за піксель"""
    gy, gx = np.gradient(d); return np.clip(.5 + d / np.maximum(np.hypot(gx, gy) * 1.5, w), 0, 1)


def window(S, d, frame, rim): S.area(aa(frame - d), rim, 60, 0); S.rel[(d > 0) & (d < frame)] += 1; S.al[:] = np.minimum(S.al, aa(d) * 255)


def bd(rows, key='fus', cls=Body): return cls([(Y(r[0]), *r[1:]) for r in rows], key)


# обводи: (d, низ, верх, рівень найбільшої ширини, півширина, показники опуклості верху й низу)
BODY = bd([(0, 1.52, 1.60, 1.56, .03, 2, 2), (.03, 1.36, 1.74, 1.56, .17, 2, 2), (.10, 1.25, 1.80, 1.56, .30, 2.1, 2), (.25, 1.12, 1.93, 1.55, .44, 2.2, 2.2), (.53, .985, 2.05, 1.53, .585, 2.4, 2.3), (.80, .89, 2.11, 1.53, .70, 2.5, 2.2), (1.02, .825, 2.15, 1.54, .775, 2.6, 2.2), (1.08, .81, 2.17, 1.55, .79, 2.7, 2.15),
           (1.16, .785, 2.33, 1.55, .815, 3.6, 2.1), (1.25, .755, 2.50, 1.55, .84, 5, 2.1), (1.29, .745, 2.535, 1.55, .85, 4.8, 2.1), (1.45, .70, 2.61, 1.56, .895, 4.0, 2.1), (1.75, .605, 2.74, 1.58, .96, 3.1, 2.05), (2.25, .50, 2.93, 1.60, 1.045, 2.45, 2), (2.6, .455, 3.0, 1.61, 1.09, 2.2, 2), (3.0, .42, 3.045, 1.62, 1.13, 2.05, 2),
           (3.6, .35, 3.05, 1.63, 1.18, 2, 2), (4.3, .29, 3.05, 1.63, 1.21, 2, 2), (5.0, .26, 3.05, 1.63, 1.23, 2, 2), (8.0, .26, 3.05, 1.64, 1.23, 2, 2), (9.25, .34, 3.05, 1.65, 1.23, 2, 2), (10.4, .41, 3.05, 1.66, 1.23, 2, 2), (11.4, .49, 3.05, 1.67, 1.225, 2, 2), (12.3, .58, 3.045, 1.69, 1.18, 2, 2), (13.2, .69, 3.01, 1.72, 1.12, 2, 2),
           (14.0, .80, 2.965, 1.79, 1.035, 2, 2), (15.0, .97, 2.86, 1.89, .88, 2, 2), (16.0, 1.16, 2.73, 1.97, .71, 2, 2), (17.0, 1.39, 2.59, 2.04, .53, 2, 2), (18.0, 1.64, 2.45, 2.10, .34, 2, 2), (19.0, 1.90, 2.28, 2.13, .16, 2, 2), (19.5, 2.04, 2.21, 2.145, .07, 2, 2), (19.65, 2.12, 2.17, 2.15, .02, 2, 2)], 'fus', Hull)
WZ = lambda x: .605 + .0985 * max(0., x - 3.7)                                             # рівень носка крила
WLE = [(0, 4.93, 9.25, .165, .045), (1.2, 4.93, 9.25, .165, .045), (3.62, 4.93, 9.25, .160, .045), (3.75, 4.98, 9.25, .160, .045), (6, 5.61, 9.25, .152, .038), (9, 6.455, 9.255, .142, .027), (12.25, 7.37, 9.255, .132, .015), (12.8, 7.56, 9.25, .128, .012), (13.3, 7.79, 9.22, .122, .01), (13.7, 8.03, 9.155, .112, .008), (14.0, 8.22, 9.06, .10, .006), (14.2, 8.37, 8.96, .088, 0), (14.33, 8.51, 8.85, .07, 0), (14.40, 8.63, 8.74, .05, 0)]
WING = Wing([(x, (x, Y(a), WZ(x)), b - a, t, w) for x, a, b, t, w in WLE], 'wtop', 'wbot', (0, 0, 1), .020, 0)
STAB = Wing([(x, (x, Y(a), 2.16), b - a, t, 0) for x, a, b, t in ((0, 15.67, 19.16, .10), (.55, 15.99, 19.16, .10), (.70, 16.07, 19.19, .10), (.82, 16.14, 19.28, .10), (.92, 16.19, 19.37, .10), (1.02, 16.25, 19.43, .098), (1.12, 16.31, 19.44, .098), (3.35, 17.58, 19.44, .09), (3.5, 17.67, 19.42, .088), (3.62, 17.77, 19.35, .085), (3.73, 17.89, 19.26, .08), (3.83, 18.03, 19.15, .074), (3.91, 18.20, 19.02, .066), (3.97, 18.42, 18.87, .055), (4.0, 18.62, 18.72, .04))], 'stt', 'stb', (0, 0, 1), 0, 0)
FIN = Wing([(z - 2.2, (0, Y(a), z), b - a, t, 0) for z, a, b, t in ((2.2, 15.6, 19.42, .075), (2.6, 15.6, 19.29, .075), (2.83, 15.6, 19.41, .075), (3.36, 15.74, 19.35, .075), (4.2, 16.32, 19.265, .078), (5.1, 16.95, 19.18, .08), (5.22, 17.05, 19.17, .08), (5.30, 17.14, 19.13, .078), (5.40, 17.28, 18.80, .075), (5.48, 17.44, 18.50, .065), (5.54, 17.63, 18.25, .05), (5.57, 17.80, 18.10, .04))], 'fin', 'fin', (1, 0, 0), 0, 0)
DORS = bd([(12.35, 2.6, 3.047, 2.95, .01, 2, 2), (12.6, 2.6, 3.075, 2.95, .06, 2, 2), (13.0, 2.6, 3.10, 2.90, .11, 2, 2), (14.0, 2.5, 3.17, 2.86, .165, 2, 2), (15.0, 2.4, 3.24, 2.75, .175, 2, 2), (15.55, 2.3, 3.28, 2.7, .175, 2, 2), (15.75, 2.3, 3.37, 2.65, .172, 2, 2), (16.2, 2.2, 3.32, 2.55, .160, 2, 2), (16.8, 2.1, 3.1, 2.45, .125, 2, 2), (17.4, 2.0, 2.9, 2.35, .04, 2, 2)], 'dors')
XE, ZE = 2.85, .66                                                                         # вісь двигуна
NAC = bd([(4.00, -.06, 1.385, .66, .715, 2, 2), (4.6, -.05, 1.40, .66, .722, 2, 2), (5.0, .0, 1.395, .66, .715, 2, 2), (5.5, .10, 1.35, .66, .64, 2, 2), (6.0, .2, 1.26, .66, .52, 2, 2), (6.4, .25, 1.12, .66, .40, 2, 2), (6.75, .3, .96, .66, .24, 2, 2), (6.95, .35, .86, .66, .11, 2, 2), (7.04, .4, .82, .66, .02, 2, 2)], 'nac')
LOWN = bd([(4.55, -.04, .5, .30, .60, 2.2, 2.2), (4.75, -.045, .5, .30, .60, 2.2, 2.2), (5.6, -.05, .5, .30, .56, 2.2, 2.3), (6.2, -.05, .5, .30, .48, 2.2, 2.3), (6.8, .02, .5, .30, .37, 2.2, 2.2), (7.3, .13, .5, .32, .20, 2, 2), (7.5, .21, .45, .34, .05, 2, 2)], 'low')
OIL = bd([(3.86, -.30, .0, -.08, .235, 2.4, 2.6), (4.0, -.325, .0, -.08, .25, 2.4, 2.6), (4.3, -.31, .0, -.08, .25, 2.4, 2.6), (4.55, -.24, .0, -.08, .225, 2.4, 2.4), (4.80, -.10, .0, -.05, .17, 2, 2)], 'sec')
PAL = {'green': dict(base=(70, 73, 46), belly=(74, 81, 90), wing=(68, 71, 46), under=(73, 80, 88), wm=0, gl=120, prop=(34, 35, 36), tip=(222, 170, 40), spin=(226, 164, 36), leg=(92, 102, 110), rim=(120, 124, 116)),
       'metal': dict(base=(160, 164, 167), belly=(154, 158, 161), wing=(157, 161, 164), under=(151, 155, 159), wm=165, gl=135, prop=(142, 146, 149), tip=(200, 160, 40), spin=(166, 170, 173), leg=(118, 134, 144), rim=(150, 154, 156))}
WIN = [4.45, 5.43, 6.41, 7.385, 8.36, 9.34, 10.32, 11.28]                                   # осі вікон салону, 0,42 x 0,31 м
VAR = 'green'
FL, FC = 1.12, .97                                                                        # підлога кабіни й салону


def glazing(d, x, z, v):
    """відстань до межі скління кабіни (усередині від'ємна): лобове, кутове, бічне вікна"""
    ax = np.abs(x); up = z > 2.0; fr = np.where(up & (d < 1.75) & (d - .42 * ax < 1.32), sdf([(.045, 2.185), (.665, 2.165), (.605, 2.435), (.045, 2.465)], ax, z, .03), 1); sd = np.ones_like(fr); s = up & (ax > .62)
    Q = [([(1.50, 2.17), (1.625, 2.16), (1.685, 2.43), (1.565, 2.43)], .025), ([(1.685, 2.13), (2.11, 2.12), (2.11, 2.45), (1.755, 2.45)], .035)] + ([([(2.30, 2.13), (2.56, 2.13), (2.56, 2.42), (2.30, 2.42)], .03)] if v == 'metal' else [])
    for q, r in Q: sd = np.minimum(sd, sdf(q, d, z, r))
    return np.minimum(fr, np.where(s, sd, 1))


def rect(d, z, a, b, lo, hi, r): return sdf([(a, lo), (b, lo), (b, hi), (a, hi)], d, z, r)


def arch(d, z, a, b, lo, hi):
    c, r = (a + b) / 2, (b - a) / 2; h = .8 * r; return sdf([(a, lo), (b, lo)] + [(c + r * math.cos(t), hi - h + h * math.sin(t)) for t in np.linspace(0, math.pi, 13)], d, z, 0)


def salon(d, z, on, v, port):
    q = np.ones_like(d)
    for c in WIN:
        if (c == 4.45 and v == 'green') or (c == 11.28 and not port): continue
        q = np.where(on, np.minimum(q, rect(d, z, c - .20, c + .20, 1.71, 2.00, .03)), q)
    return q


def fuselage(key, p, v):
    S = Skin(K, key); U, T, P, L = BODY.grid(K, key); x, z, d = P[..., 0], P[..., 2], C0 - P[..., 1]; ax = np.abs(x); side = ax > .5; port = key == 'fusl'
    zl = np.interp(d, [0, .4, 1.2, 3, 9, 12, 14, 16, 18, 19.6], [1.30, 1.16, 1.02, .88, .86, .98, 1.22, 1.55, 1.92, 2.13]) + (.012 * np.sin(d * 5) if v == 'green' else 0)
    if v == 'green': S.area(aa(zl - z, .03), p['belly'], 90)
    else:
        for h, w in ((1.55, .020), (2.16, .032)): lv = h + np.interp(d, [2.2, 4.2, 12, 19], [.05, 0, 0, .22 if h > 2 else .60]); S.area(aa(np.minimum(np.minimum(w - np.abs(z - lv), d - 2.62), 17.2 - d)), (28, 62, 128), 140, 0)
        S.area(aa(np.minimum(np.minimum(np.minimum(z - 2.02 - .08 * (d - .5), 1.55 - d), d - .56), .56 - np.abs(x))) * (z < 2.24), (44, 47, 48), 30, 0)                                 # протиблискова пляма
    ok = np.ones_like(d, bool); gl = glazing(d, x, z, v); window(S, gl, .024, p['rim']); S.line(gl - .026, .004, .5, 1.6)
    on = side & (z > 1.5) & (z < 2.25); cab = salon(d, z, on, v, port); window(S, cab, .030, p['rim']); S.line(np.where(on, cab - .034, 1), .004, .55, 1.8); ok = (gl > .03) & (cab > .045)
    if v == 'green':                                                                      # заглушені вікна й люк штурмана
        for a, b, lo, hi in ((2.45, 2.90, 2.08, 2.45), (3.62, 4.02, 1.92, 2.28), (4.24, 4.66, 1.66, 2.05)): e = np.where(side, rect(d, z, a, b, lo, hi, .03), 1); S.line(e, .006, .5, 1.6); S.rivets(np.where(e < 0, e + .025, 1), d + z, .035, .005, .2)
        e = np.where(side, rect(d, z, 13.90, 14.60, 1.55, 2.19, .10), 1); S.line(e, .008, .6, 2.2)
    e = np.where(side, rect(d, z, 2.29, 2.89, .92, 1.96, .24), 1); S.line(e, .008, .6, 2.2)                                                                 # передній люк екіпажу
    for h in (1.10, 1.53): S.area(aa(-np.where(side, rect(d, z, 2.21, 2.33, h - .022, h + .022, .008), 1)), (58, 60, 56))
    if port and v == 'green':
        e = np.where(side, rect(d, z, 10.05, 11.67, .90, 2.53, .07), 1); S.line(e, .010, .75, 2.8); S.area(soft(.012 - np.abs(e - .02), .004), p['rim'], 90); e = np.where(side, arch(d, z, 10.93, 11.63, .98, 2.40), 1); S.line(e, .008, .7, 2.4); ok &= np.abs(e) > .01
        S.line(np.where(side & (z > .9) & (z < 2.53), d - 10.86, 1), .008, .65, 2.4); S.area(aa(-np.where(side, rect(d, z, 10.72, 10.84, 1.40, 1.43, .008), 1)), (52, 54, 54))
    if not port:
        e = np.where(side, arch(d, z, 10.90, 11.62, .98, 2.44), 1); S.line(e, .010, .75, 2.8); S.area(soft(.013 - np.abs(e - .022), .004), p['rim'], 90); S.area(aa(-np.where(side, rect(d, z, 10.98, 11.10, 1.52, 1.55, .008), 1)), (52, 54, 54)); ok &= np.abs(e) > .02
    if not port and v == 'metal': e = np.where(side, rect(d, z, 13.10, 13.48, 2.30, 2.52, .03), 1); S.area(aa(.025 - e), p['rim'], 60, 0); S.area(aa(-e), (36, 42, 46), 225, 0)          # віконце за дверима (фото Жулян)
    if key == 'fus': lining(v)
    # шви обшивки за кресленням: шпангоути й стрингери
    for q in (.53, 2.25, 3.0, 3.42, 4.70, 5.16, 6.14, 7.12, 8.10, 9.08, 10.05, 11.0, 12.55, 13.33, 14.78, 16.03, 17.95, 19.15): S.line(d - q, .006, .38, 1.4, ok); S.rivets(d - q - .022, L, .038, .0052, .20, ok); S.rivets(d - q + .022, L, .038, .0052, .16, ok)
    for q in np.arange(3.9, 16, .49): S.rivets(d - q, L, .045, .0048, .11, ok)
    tail = np.interp(d, [0, 12.3, 19.6], [1, 1, .12])
    for h in (.72, 1.20, 1.56, 2.07, 2.40, 2.66, 2.92): q = 1.66 + (h - 1.66) * tail + np.interp(d, [0, 12.3, 19.6], [0, 0, .48]); m = ok & (d > .53); S.line(z - q, .0048, .28, 1.1, m); S.rivets(z - q - .02, d, .04, .0048, .13, m)
    if v == 'green': S.area(np.clip(K.n(key, 40, 9) * .05, 0, .12), (110, 106, 72)); S.dirt(np.clip(K.n(key, 7, 34) * .10 - .05, 0, .16), (66, 66, 46)); S.area(np.clip(K.n(key, 2, 3) * .5 - 1.35, 0, .35), (118, 118, 96))
    else:                                                                                 # листи дюралю різного відтінку
        k = (np.digitize(d, (.53, 2.25, 3.42, 4.70, 6.14, 8.10, 10.05, 12.55, 14.78, 16.03, 17.95)) * 7 + np.digitize(z, (.72, 1.20, 1.56, 2.07, 2.40, 2.66)) * 5) % 11; S.rgb[:] *= (1 + (k - 5) * .0075)[..., None]; S.dirt(np.clip(K.n(key, 9, 30) * .07 - .03, 0, .13), (120, 118, 112))
    S.dirt(np.clip(K.n(key, 14, 5) * .06 + np.interp(z, [.3, .75], [.15, 0]) - .03, 0, .2) * (z < .75)); S.dirt(np.clip(np.interp(d, [4.8, 5.5, 9, 12], [0, .22, .10, 0]) * step((1.3 - z) / .5) + K.n(key, 30, 5) * .03, 0, .3) * (d > 4.6) * (z < 1.3), (58, 56, 50))


def lining(v):
    """прорізи в облицюванні трохи ширші за вікна"""
    U, T, P, L = BODY.grid(K, 'inner'); x, z, d = P[..., 0], P[..., 2], C0 - P[..., 1]; on = (np.abs(x) > .5) & (z > 1.5) & (z < 2.25); K.cut(K.alpha, 'inner')[:] = aa(np.minimum(glazing(d, x, z, v), salon(d, z, on, v, True)) - .012) * 255


def panel(d, w, h):
    """приладова дошка: дві групи пілотів і середня група двигунів"""
    d.rectangle([0, 0, w, h], fill=(44, 48, 48)); m = w / 1.5
    def dial(x, y, r, a): X, Q, R = x * m, y * m, r * m; d.ellipse([X - R, Q - R, X + R, Q + R], fill=(108, 112, 110)); R *= .85; d.ellipse([X - R, Q - R, X + R, Q + R], fill=(13, 14, 15)); d.line([X, Q, X + R * .7 * math.cos(a), Q + R * .7 * math.sin(a)], fill=(228, 226, 206), width=2)
    for o in (.12, .98):
        for i in range(4):
            for j in range(3): dial(o + i * .125, .10 + j * .135, .050 if j < 2 else .040, i * 1.7 + j * 2.3 + o)
    d.rectangle([.60 * m, 0, .90 * m, h], fill=(58, 62, 62))
    for i in range(3):
        for j in range(4): dial(.66 + i * .09, .08 + j * .115, .036, i * 2 + j)


def tex(v):
    p = PAL[v]; K.name = K.nml = 'li2_' + v; K.alpha[:] = 255; K.rel[:] = 0; common(K); wm, G = p['wm'], p['gl']; green = v == 'green'
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((205, 215, 224), (160, 172, 184), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 40; K.cut(K.gloss, 'glass')[:] = 235
    K.fill('inner', (112, 124, 112), 35); K.fill('wall', (108, 120, 108), 35, 0, .03, .04); K.fill('floor', (70, 66, 58), 15, 0, .06, .08); K.fill('ivory', (30, 30, 30), 110); K.wood('seat', (92, 70, 48), 1, 'y'); K.draw('panel', panel); K.fill('over', (52, 56, 56), 40)
    K.fill('lgreen', (24, 120, 70), 200); K.fill('lamp', (206, 212, 214), 235, 60); K.fill('boot', (64, 62, 54), 15, 0, .06, .08); K.fill('spin', p['spin'], 170, wm * .8)
    K.fill('cyl', (74, 76, 76), 60, 90); _, _, w, h = K.reg['cyl']; q = (np.arange(w) % 6 < 3)[None] * np.ones((h, 1)); K.cut(K.rgb, 'cyl')[:] *= (1 - .55 * q)[..., None]; K.cut(K.rel, 'cyl')[:] -= 2.5 * q
    for k in ('fus', 'fusl', 'fin', 'dors', 'fil', 'nac', 'cowl'): K.fill(k, p['base'], G, wm, .005, .014)
    for k, c in (('wtop', 'wing'), ('stt', 'wing'), ('wbot', 'under'), ('stb', 'under'), ('low', 'belly')): K.fill(k, p[c], G - 10, wm, .006, .016)
    for k, c, r, q in (('steel', (142, 145, 146), 1.9, 110), ('black', (34, 35, 35), 2.4, 0), ('main', p['base'], 2.6, wm), ('trim', p['leg'], 2.2, 0), ('alu', (168, 172, 174), 2.4, 130), ('sec', tuple(int(c * (.80 if green else .92)) for c in p['belly']), 2.4, wm)): K.paint(k, c, r, .04, 110, q)
    K.fill('prop', p['prop'], 80, 0 if green else 120); S = Skin(K, 'prop'); _, _, w, h = K.reg['prop']; u = np.ones((h, 1)) * np.arange(w) / w; S.area(soft(u - .955, .004), p['tip'], 90, 0); S.area(np.clip(K.n('prop', 2, 14) * .2 - .30, 0, .2), (120, 122, 120))
    for k in ('fus', 'fusl'): fuselage(k, p, v)
    # крило
    for k in ('wtop', 'wbot'):
        S = Skin(K, k); s, c, y = WING.grid(K, k); d = C0 - y; hin = np.interp(s, [6.38, 13.7], [8.60, 9.0]) - d; ail = (s > 6.38) & (s < 13.70); oc = (s > 3.9) & (s < 12.2)
        if green: S.area(soft(.035 - c, .02) * (k == 'wbot'), p['wing'])
        for f0, f1 in ((.065, .10), (.19, .22), (.40, .43), (.62, .65)): q = c - (f0 + (f1 - f0) * np.clip((s - 3.7) / 8.5, 0, 1)); S.line(np.where(s > 3.9, q, 1) * 3, .005, .32, 1.1); S.rivets(np.where(s > 3.9, q, 1) * 3 - .02, s, .042, .0055, .14)
        for q in (5.27, 6.75, 7.6, 8.55): S.line(np.where(s < 3.55, d - q, 1), .005, .32, 1.1); S.rivets(np.where(s < 3.55, d - q - .02, 1), s, .042, .0055, .14)
        for q in np.arange(4.3, 12.2, .48): S.rivets(s - q, d, .05, .005, .09, (c < .80))
        for q, a, b in ((5.93, 0, .08), (7.68, 0, .09), (9.36, 0, .10), (6.45, .08, .2), (7.75, .09, .22), (5.56, .2, .41), (8.2, .2, .42), (6.14, .41, .63), (7.87, .41, .64), (10.18, .42, .64), (5.09, .63, .83), (6.75, .63, .8), (9.3, .64, .8)): S.line(s - q, .005, .32, 1.1, (c > a) & (c < b))
        S.line(s - 12.22, .009, .5, 1.8); S.rivets(s - 12.27, d, .04, .006, .2)
        S.area(soft(.075 - np.abs(s - 3.69), .006), np.array(p['wing' if k == 'wtop' else 'under']) * (.90 if green else .94), 110); S.line(np.abs(s - 3.69) - .075, .006, .6, 2.2); S.rivets(np.abs(s - 3.69) - .045, d, .055, .012, .5)                                 # стрічка роз'єму
        S.line(np.where(ail, hin, 1), .012, .75, 3); S.line(np.where(hin < 0, np.minimum(np.abs(s - 6.38), np.abs(s - 13.7)), 1), .010, .7, 2.6)
        for q in np.arange(6.6, 13.6, .29): S.line(s - q, .012, .10, -1.2, ail & (hin < -.05))                                                                 # нервюри під полотном елерона
        if k == 'wbot':
            fl = (s < 6.36) & (s > 1.25); S.line(np.where(fl, d - 8.52, 1), .009, .7, 2.8); S.line(np.where(d > 8.52, np.minimum(np.abs(s - 6.36), np.minimum(np.abs(s - 2.12), np.abs(s - 3.60))), 1), .008, .6, 2.2)
            S.area(soft(-rect(d, s, 4.98, 6.92, 2.42, 3.28, .1), .02), (24, 24, 23), 10, 0); S.dirt(np.clip((1 - np.abs(s - 3.45) / .42), 0, 1) * np.clip((d - 5.4) / 2, 0, .7), (44, 42, 39))
        else:
            for a, b in ((5.98, 1.74), (6.92, 1.74), (6.47, 4.5), (7.30, 4.5)): e = np.hypot(d - a, s - b) - .125; S.line(e, .006, .5, 1.6); S.area(soft(-e, .006), np.array(p['wing']) * .93, 90)
        e = np.where(c > .7, np.maximum(np.abs(s - 7.45) - .44, 9.03 - d), 1); S.line(np.where(e < .03, e, 1), .007, .6, 2.2)
        if green: S.area(np.clip(K.n(k, 38, 9) * .05, 0, .12), (108, 104, 72)); S.area(np.clip(K.n(k, 2, 3) * .5 - 1.3, 0, .4) * (c < .3), (120, 120, 104))
        else: q = (np.digitize(s, (3.7, 5.56, 6.45, 7.75, 9.36, 10.5, 12.22)) * 5 + np.digitize(c, (.09, .2, .42, .64, .82)) * 7) % 11; S.rgb[:] *= (1 + (q - 5) * .007)[..., None]
        S.dirt(np.clip(K.n(k, 30, 6) * .06 - .015, 0, .14)); S.dirt(np.clip(1 - np.abs(s - 2.85) / .75, 0, 1) * np.clip((d - 6.6) / 2.6, 0, .32) * (k == 'wtop') + 0., (56, 53, 48))
    for k in ('stt', 'stb'):
        S = Skin(K, k); s, c, y = STAB.grid(K, k); d = C0 - y; S.line(np.where(s > .45, d - 18.32, 1), .014, .5, 2.6); el = d > 18.36
        for f in (.10, .28, .46, .64, .82): S.line((d - (np.interp(s, [.7, 3.35], [16.1, 17.58]) + f * (18.32 - np.interp(s, [.7, 3.35], [16.1, 17.58])))) * (s < 3.35) + (s >= 3.35), .004, .28, 1);
        S.line(np.where(~el, s - 3.35, 1), .007, .45, 1.6)
        for f in np.arange(.75, 3.95, .30): S.line(s - f, .012, .10, -1.3, el);
        for f in np.arange(1.0, 3.3, .33): S.rivets(s - f, d, .05, .005, .10, ~el)
        S.line(np.where((d > 19.13) & (s > 1.05) & (s < 1.85), np.minimum(np.abs(d - 19.16), np.minimum(np.abs(s - 1.07), np.abs(s - 1.83))), 1), .007, .55, 2); S.dirt(np.clip(K.n(k, 24, 6) * .06, 0, .14))
    S = Skin(K, 'fin'); s, c, y = FIN.grid(K, 'fin'); z = s + 2.2; d = C0 - y; hinge = d - np.interp(z, [2.75, 3.72, 5.14, 5.56], [18.02, 17.69, 17.69, 18.12]); base = z - (2.74 - .125 * (d - 18.0)); rud = (hinge > 0) & (base > 0)
    S.line(np.where(base > -.02, hinge, 1), .010, .55, 2.6); S.line(np.where(hinge > -.02, base, 1), .010, .55, 2.6); S.line(np.where(rud, d - 18.14, 1), .006, .35, 1.2)
    for q in (2.96, 3.33, 3.6, 3.83, 4.17, 4.52, 4.78, 5.13, 5.33): S.line(z - q, .013, .12, -1.4, rud & (d > 18.14))
    S.line(np.where(rud & (z > 3.32) & (z < 4.55), np.minimum(np.abs(d - 18.99), np.where(d > 18.99, np.minimum(np.abs(z - 3.33), np.abs(z - 4.53)), 1)), 1), .009, .65, 2.4)
    for a, b in ((15.9, 16.98), (16.15, 17.15), (16.5, 17.35), (16.86, 17.55)): q = d - np.interp(z, [3.03, 5.15], [a, b]); S.line(np.where((hinge < -.02) & (z > 3.0) & (z < 5.15), q, 1), .005, .3, 1); S.rivets(np.where((hinge < -.02) & (z > 3.0) & (z < 5.15), q - .02, 1), z, .04, .006, .13)
    for q in (4.74, 5.16): S.line(np.where(hinge < 0, z - q, 1), .006, .4, 1.4)
    for q in (3.77, 4.80): S.area(aa(-rect(d, z, 17.72, 18.06, q, q + .09, .04)), (40, 41, 40))
    if green: S.area(np.clip(K.n('fin', 30, 9) * .05, 0, .12), (108, 104, 72))
    S.dirt(np.clip(K.n('fin', 24, 6) * .06 - .01, 0, .14))
    S = Skin(K, 'dors'); U, T, P, L = DORS.grid(K); S.line(C0 - U - 14.4, .006, .4, 1.4); S.line(C0 - U - 15.8, .007, .5, 1.6)
    # гондола, капот, ніша, зализ
    S = Skin(K, 'nac'); U, T, P, L = NAC.grid(K); z, d, ax = P[..., 2], C0 - U, P[..., 0]
    if green: S.area(aa(.42 + .0 * z - z, .03), p['belly'], 90)
    for q in (4.60, 5.45, 6.1): S.line(d - q, .012 if q < 5 else .007, .7 if q < 5 else .5, 2.2); S.rivets(d - q - .025, L, .04, .0052, .2)
    for q in (.45, .75, 1.05): S.line(np.where(d > 4.6, L - q, 1), .005, .32, 1.1); S.rivets(np.where(d > 4.6, L - q - .02, 1), d, .04, .005, .14)
    for q in (.42, .98): S.line(np.where(d < 4.6, z - q, 1), .007, .5, 1.8)
    e = np.hypot(d - 5.1, z - 1.18) - .07; S.line(np.where(ax > .1, e, 1), .006, .6, 2)
    S.dirt(np.clip(K.n('nac', 20, 5) * .08 + np.interp(z, [.2, .8], [.2, .0]), 0, .3), (52, 50, 46))
    S = Skin(K, 'cowl'); _, _, w, h = K.reg['cowl']; pr = np.array(COWL); cs = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pr, axis=0).T))]); a = np.interp((np.arange(w) + .5) / w * cs[-1], cs, pr[:, 1]); i = np.arange(w) / w * cs[-1]; V = 1 - (np.arange(h) + .5) / h; A, V = np.meshgrid(a, V); I = np.ones((h, 1)) * i[None]; zz = ZE - .73 * np.sin(2 * np.pi * V); xx = .73 * np.cos(2 * np.pi * V); inn = I > cs[7]
    if green: S.area(aa(.42 - zz, .03), p['belly'], 90)
    S.line(np.where(inn, 1, A + .26), .006, .5, 1.7); S.rivets(np.where(inn, 1, A + .29), V * 4.6, .04, .006, .18)
    for q in (.02, .23, .27, .48, .75): e = (V - q) * 4.6; S.line(np.where(inn | (A > -.26), 1, e), .006, .5, 1.8); S.area(aa(-rect(A, e, -.62, -.56, -.018, .018, .004)) * ~inn, (46, 47, 46)); S.area(aa(-rect(A, e, -.36, -.30, -.018, .018, .004)) * ~inn, (46, 47, 46))
    S.area(np.where(inn, 1., 0.), (40, 41, 41), 25, 0); S.dirt(np.clip(K.n('cowl', 18, 5) * .07 + np.interp(zz, [0, .6], [.2, 0]), 0, .3), (56, 53, 48))
    S = Skin(K, 'low'); U, T, P, L = LOWN.grid(K); z, ax, d = P[..., 2], P[..., 0], C0 - U; e = np.where(z < .20, sdf([(5.0, -.5), (6.90, -.5), (6.90, .25), (6.3, .40), (5.0, .47)], d, ax, .03), 1); S.al[:] = np.minimum(S.al, aa(e) * 255); S.line(e - .02, .010, .6, 2.2); S.area(aa(.03 - e), (60, 62, 62), 40); S.dirt(np.clip(K.n('low', 24, 6) * .12 + .14, 0, .4), (48, 46, 42))
    S = Skin(K, 'fil'); _, _, w, h = K.reg['fil']; q, V = np.meshgrid((np.arange(w) + .5) / w, 1 - (np.arange(h) + .5) / h); dd = FD[0] + q * (FD[-1] - FD[0])
    for j in (5.7, 6.65, 7.6, 8.6, 9.5): S.line(dd - j, .010, .45, 1.6)
    S.line(np.minimum(V, 1 - V) - .02, .010, .5, 1.6); S.rivets(np.minimum(V, 1 - V) - .055, dd, .06, .014, .3); S.dirt(np.clip(K.n('fil', 24, 6) * .03 + V * .10, 0, .3))
    if green: shutters(p)
    else: K.fill('front', (30, 31, 31), 20)
    K.save()


def shutters(p):
    """жалюзі капота: диск із дев'ятьма закругленими прорізами (фото київського борту)"""
    _, _, w, h = K.reg['front']; v, u = np.mgrid[0:h, 0:w]; x, y = (u + .5) / w * 2.1 - 1.05, (v + .5) / h * 2.1 - 1.05; r = np.hypot(x, y); a = (np.arctan2(y, x) / (2 * np.pi / 9)) % 1 - .5; q = a * 2 * np.pi / 9 * r
    K.fill('front', (124, 130, 132), 70, 0, .02, .04); S = Skin(K, 'front'); e = np.maximum(np.abs(r - .70) - .17, np.abs(q) - .125 * r / .70); S.area(soft(.030 - e, .015), (78, 83, 85)); S.area(soft(-e, .015), (17, 17, 17), 10); S.area(soft(.36 - r, .015), (88, 93, 95)); S.line(r - .36, .012, .6, 2); S.line(np.where((r > .4), np.abs(q) - .205 * r / .7 * 1.6, 1), .008, .4, 1.4)


# ================================================================ геометрія
COWL = [(.700, -.72), (.728, -.52), (.730, -.28), (.715, -.16), (.680, -.06), (.640, -.012), (.600, 0), (.572, -.02), (.560, -.07), (.560, -.20)]
FD = [4.78, 4.95, 5.2, 5.6, 6.1, 6.7, 7.3, 7.9, 8.5, 9.0, 9.24, 9.4, 9.6, 9.85, 10.1, 10.4, 10.75]
FZ = lambda d: float(np.interp(d, [4.78, 4.95, 5.2, 5.6, 6.1, 6.7, 8.3, 9.0, 9.24, 10.0, 10.75], [.68, 1.00, 1.18, 1.34, 1.45, 1.50, 1.50, 1.36, 1.27, .98, .56]))
FX = lambda d: float(np.interp(d, [4.78, 4.95, 5.2, 6, 7, 8, 9.24, 9.4, 9.6, 9.85, 10.1, 10.4, 10.75], [1.18, 1.38, 1.42, 1.46, 1.56, 1.70, 1.90, 1.72, 1.56, 1.40, 1.18, .88, .44]))


def hx(y, z):
    """півширина фюзеляжу на висоті z"""
    P = BODY.pos(np.full(300, float(y)), np.linspace(0, 1, 300)); return float(np.interp(z, P[:, 2], P[:, 0]))


def cx(d, z):
    """півширина кабіни на справжній відстані d від носа: враховує клин лобового скла"""
    if 'cx' not in CACHE: D = np.linspace(.6, 3.3, 90); CACHE['cx'] = [BODY.pos(np.full(200, Y(q)), np.linspace(0, 1, 200)) for q in D]
    A = np.array([(C0 - np.interp(z, P[:, 2], P[:, 1]), np.interp(z, P[:, 2], P[:, 0]) if z < P[-1, 2] else 0) for P in CACHE['cx']]); o = np.argsort(A[:, 0]); return float(np.interp(d, A[o, 0], A[o, 1]))


def wing_z(x, d, up=True):
    """рівень обшивки крила"""
    S = [r[0] for r in WLE]; a, b, t, w = (float(np.interp(x, S, [r[i] for r in WLE])) for i in (1, 2, 3, 4)); from airframe import naca
    q, hi, lo = naca(t, .020, 40); c = min(max((d - a) / (b - a), 0), 1); return WZ(x) + (float(np.interp(c, q, hi if up else lo)) - c * w) * (b - a)


def fillet(m):
    """зализ крила з фюзеляжем: увігнута чверть еліпса від борту до крила, за крилом сходить до борту"""
    D = FD[::2] + FD[-1:] if Z.LOW else FD; n = 4 if Z.LOW else 9; F = np.linspace(0, math.pi / 2, n); G = []; B = []
    for d in D:
        zf, xw = FZ(d), FX(d); zw = wing_z(xw, d) + .020 if 4.94 < d < 9.25 else WZ(0) if d < 4.94 else float(np.interp(d, [9.24, 10.75], [wing_z(1.9, 9.24), .54])); xf = hx(Y(d), zf) - .012; xw = max(xw, xf + .01); G.append([(xw - (xw - xf) * math.cos(a), Y(d), zf - (zf - zw) * math.sin(a)) for a in F]); B.append((xw, zw, min(max(hx(Y(d), max(zw - .03, .34)) - .02, .1), xw)))
    G = np.array(G); N = np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1)); N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9); N *= np.where(N[..., 0:1] + N[..., 2:3] < 0, -1, 1)
    for s in (1, -1):
        f = np.array([s, 1, 1]); U = lambda i, j: Z.uv('fil', (D[i] - FD[0]) / (FD[-1] - FD[0]), j / (n - 1))
        for i in range(len(D) - 1):
            for j in range(n - 1):
                I = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [G[I[k]] * f for k in t], [N[I[k]] * f for k in t], [U(*I[k]) for k in t])
            if D[i] >= 9.24:                                                              # низ зализу за крилом
                (xa, za, ba), (xb, zb, bb) = B[i], B[i + 1]; ya, yb = Y(D[i]), Y(D[i + 1]); face(m, [(s * xa, ya, za), (s * xb, yb, zb), (s * bb, yb, zb - .03), (s * ba, ya, za - .03)], (0, 0, -1), [Z.uv('fil', .9, .9)] * 4)


def engine(m, s, v):
    x = s * XE; lo = Z.LOW; c = (x, Y(3.22), ZE); ax = (0, 1, 0); n = 40
    turn(m, COWL, 'cowl', c, ax, n, 50);
    turn(m, [(.700, -.70), (0, -.70)][::-1], 'dark', c, ax, 24); turn(m, [(.70, -.69), (0, -.69)], 'dark', c, ax, 24)                                        # перегородка за двигуном: видно спереду й крізь щілину
    turn(m, [(.60, -.86), (.60, -.68)], 'dark', c, ax, 24)
    q = Mesh(); ds = sorted({4.00, 4.3, 4.6, 4.8, 5.0, 5.25, 5.5, 5.75, 6.0, 6.2, 6.4, 6.6, 6.75, 6.86, 6.95, 7.0, 7.04}); ds = ds[::3] + [7.04] if lo else ds; NAC.mesh(q, sorted(Y(d) for d in ds), np.linspace(0, 1, 9 if lo else 21)); NAC.cut(q, Y(4.00), 1, 'dark', uvf=lambda p: Z.uv('dark', .5, .5))
    ds = [4.55, 5.2, 6.2, 7.0, 7.5] if lo else [4.55, 4.75, 5.0, 5.3, 5.6, 5.9, 6.2, 6.5, 6.8, 7.05, 7.3, 7.42, 7.5]; ts = np.linspace(0, 1, 7 if lo else 17); LOWN.mesh(q, sorted(Y(d) for d in ds), ts); LOWN.mesh(q, sorted(Y(d) for d in ds), ts, inset=.012, flip=True, uvf=lambda y, t: Z.uv('dark', .5, .5)); LOWN.cut(q, Y(4.55), 1, 'sec', uvf=lambda p: Z.uv('sec', .5, .5))
    ds = [3.86, 4.3, 4.8] if lo else [3.86, 3.93, 4.0, 4.15, 4.3, 4.45, 4.55, 4.68, 4.80]; OIL.mesh(q, sorted(Y(d) for d in ds), np.linspace(0, 1, 5 if lo else 11)); OIL.cut(q, Y(3.86), 1, 'dark', uvf=lambda p: Z.uv('dark', .5, .5)); m.tris += moved(q, x).tris
    # вихлоп: обтічник на зовнішньому боці й труба під крило
    e = s * 1; X = lambda q, d, z: (x + e * q, Y(d), z); pipe(m, [X(.50, 4.05, .40), X(.63, 4.25, .31), X(.70, 4.55, .235), X(.71, 4.78, .20)], .135, 'sec', 14, bend=.2); pipe(m, [X(.70, 4.50, .245), X(.71, 4.80, .20), X(.71, 5.62, .045)], .105, 'black', 14, bend=.25, caps=False)
    if not lo: k = np.array([0, .82, .155]) / math.hypot(.82, .155); c1 = np.array(X(.71, 5.62, .045)); turn(m, [(.105, 0), (.092, 0)], 'black', c1, -k, 14); turn(m, [(.092, -.22), (.092, 0)][::-1], 'dark', c1, -k, 14); turn(m, [(.092, -.22), (0, -.22)], 'dark', c1, -k, 14)
    # гвинт і втулка
    A = np.array([(.10, .13, .13, 45), (.18, .15, .10, 43), (.30, .22, .070, 37), (.45, .275, .050, 30), (.60, .285, .038, 25), (.75, .26, .028, 21), (.88, .205, .020, 18), (.95, .145, .014, 17), (.985, .08, .009, 16), (1., .02, .005, 16)]); q = (.10, .45, .82, 1.) if lo else (.10, .15, .20, .27, .35, .44, .53, .62, .71, .80, .87, .92, .955, .98, .993, 1.)
    ST = list(zip(q, *(smooth(A[:, 0], A[:, i], np.array(q)) for i in (1, 2, 3)))); PY = Y(3.02)
    for k in range(3): blade(m, 1.80, 'prop', ST, (x, PY, ZE), math.pi / 2 + (.0 if s > 0 else .35) + k * 2 * math.pi / 3, 8, 1)
    turn(m, [(.21, -.52), (.20, -.30), (.15, -.18), (.11, -.10)], 'steel', (x, PY, ZE), ax, 20, 40)
    turn(m, [(.115, -.12), (.15, -.08), (.15, .08), (.115, .12), (.115, .16)], 'black', (x, PY, ZE), ax, 20, 40); turn(m, [(.115, .13), (.128, .17), (.128, .33), (.105, .39), (.06, .42), (.045, .425), (.045, .47), (0, .48)], 'spin', (x, PY, ZE), ax, 20, 45)
    if v == 'green': disk(m, x, Y(3.37), ZE, .562); return
    if lo: return
    for k in range(9):                                                                    # дев'ять циліндрів АШ-62ІР
        a = math.pi / 2 + k * 2 * math.pi / 9; u = np.array([math.cos(a), 0, math.sin(a)]); w = np.array([-math.sin(a), 0, math.cos(a)]); b = np.array([x, Y(3.52), ZE]); turn(m, [(.082, .20), (.082, .38), (.098, .385), (.102, .50), (.07, .535), (0, .54)], 'cyl', b, u, 14, 45)
        for h in (-1, 1): pipe(m, [b + u * .20 + w * h * .045 + (0, .13, 0), b + u * .47 + w * h * .075 + (0, .09, 0)], .012, 'steel', 6); pipe(m, [b + u * .455 + w * h * .075 + (0, .10, 0), b + u * .515 + w * h * .06 + (0, .03, 0)], .032, 'black', 8)
        pipe(m, [b + u * .22 + w * .11 + (0, .10, 0), b + u * .42 + w * .10 + (0, .06, 0)], .007, 'alu', 5)
    turn(m, [(.24, -.60), (.24, -.38), (.215, -.33)], 'steel', (x, Y(3.02) + .0, ZE), ax, 24, 40); turn(m, [(.225, -.012), (.225, .012)], 'black', (x, Y(3.40), ZE), ax, 24)


def disk(m, x, y, z, r):
    """диск жалюзі: злегка опуклий, текстура front проєкцією спереду"""
    n = 12 if Z.LOW else 48; U = lambda p: Z.uv('front', .5 + (p[0] - x) / r / 2.1, .5 + (p[2] - z) / r / 2.1); R = [(r, 0), (r * .36, .05), (.12, .06)]
    for (a, ya), (b, yb) in zip(R, R[1:]):
        for k in range(n): P = [(x + q * math.cos(t), y + h, z + q * math.sin(t)) for q, h, t in ((a, ya, 2 * math.pi * k / n), (b, yb, 2 * math.pi * k / n), (b, yb, 2 * math.pi * (k + 1) / n), (a, ya, 2 * math.pi * (k + 1) / n))]; face(m, P, (0, 1, 0), [U(p) for p in P])


def gear(m, s):
    """основна стійка: два амортизатори, місток над колесом, задні підкоси"""
    x, zw, r = s * XE, -1.14, .597; y = Y(5.82); tyre(m, x, y, zw, r, .44, 'alu', 30); pipe(m, [(x - .47, y, zw), (x + .47, y, zw)], .042, 'trim', 12)
    for q in (-1, 1):
        a = x + q * .39; pipe(m, [(a, y, zw - .02), (a, y, -.62)], .048, 'alu', 12); pipe(m, [(a, y, -.66), (a, y, -.02)], .062, 'trim', 14); pipe(m, [(a, y, -.05), (x + q * .36, y + .01, .30)], .050, 'trim', 10)
        pipe(m, [(a, y - .06, zw + .05), (a, y - .42, zw + .48), (x + q * .30, y - .98, .02), (x + q * .27, y - 1.08, .20)], .042, 'trim', 12, bend=.02)
        if Z.LOW: continue
        for h, k in ((-.68, .072), (-.40, .076), (-.90, .062)): turn(m, [(.048, -.035), (k, -.03), (k, .03), (.048, .035)], 'steel', (a, y, h), (0, 0, 1), 14)
        box(m, a - .06, a + .06, y - .07, y + .07, zw - .08, zw + .08, 'trim', .02); pipe(m, [(a, y, -.10), (x + q * .06, y, -.42)], .026, 'trim', 10); pipe(m, [(a, y, -.60), (x + q * .05, y, -.42)], .026, 'trim', 10); pipe(m, [(a, y - .52, -.52), (a, y - .02, -.30)], .020, 'steel', 8); pipe(m, [(a - q * .03, y - .06, zw + .10), (a - q * .03, y - .30, -.62), (a - q * .03, y - .10, -.10)], .010, 'black', 6)
    if Z.LOW: return
    pipe(m, [(x - .38, y, -.52), (x - .24, y, -.46), (x + .24, y, -.46), (x + .38, y, -.52)], .036, 'trim', 12); pipe(m, [(x - .37, y - .55, -.48), (x + .37, y - .55, -.48)], .026, 'trim', 10); pipe(m, [(x - .37, y - .55, -.48), (x + .37, y - .95, -.02)], .016, 'steel', 8); pipe(m, [(x + .37, y - .55, -.48), (x - .37, y - .95, -.02)], .016, 'steel', 8); box(m, x - .07, x + .07, y - .045, y + .045, -.47, -.37, 'steel', .02)


def cockpit(m):
    lo = Z.LOW; d0 = 1.56; w = cx(d0, 2.02) - .09; wb = cx(d0, 1.5) - .09; full = ((0, 0), (1, 0), (1, 1), (0, 1)); dk = [Z.uv('dark', .5, .5)] * 4
    face(m, [(-wb, Y(d0) - .05, 1.50), (wb, Y(d0) - .05, 1.50), (w, Y(d0), 2.02), (-w, Y(d0), 2.02)], (0, -.99, .1), [Z.uv('panel', *u) for u in full]); face(m, [(-wb, Y(d0) - .05, 1.12), (wb, Y(d0) - .05, 1.12), (wb, Y(d0) - .05, 1.50), (-wb, Y(d0) - .05, 1.50)], (0, -1, 0), dk)
    G = [(d, max(cx(d, 2.03) - .06, .08)) for d in (1.68, 1.5, 1.3, 1.16)]
    for (a, p), (b, q) in zip(G, G[1:]):
        for z, n in ((2.045, 1), (2.03, -1)): face(m, [(-p, Y(a), z), (p, Y(a), z), (q, Y(b), z), (-q, Y(b), z)], (0, 0, n), dk)
    F = [(d, cx(d, FL) - .06) for d in (3.0, 2.4, 1.9, 1.4)]
    for (a, p), (b, q) in zip(F, F[1:]): face(m, [(-p, Y(a), FL), (p, Y(a), FL), (q, Y(b), FL), (-q, Y(b), FL)], (0, 0, 1), [Z.uv('floor', *u) for u in full])
    for n, d in ((1, 3.0), (-1, 3.04)): BODY.cut(m, Y(d), n, 'wall', N=20, uvf=lambda p: Z.uv('wall', .5 + p[0] / 3, min(max((p[2] - .4) / 2.8, .02), .98)), scale=.97)
    for x in (-.46, .46): m.tris += moved(made(seat, Y(2.42), 1.50, .46, .72, .14), x).tris; box(m, x - .15, x + .15, Y(2.40), Y(2.05), FL, 1.48, 'black', .02)
    if lo: return
    box(m, -.17, .17, Y(2.05), Y(1.62), FL, 1.62, 'steel', .02)
    for i in range(6): x = -.11 + i * .044; pipe(m, [(x, Y(1.82), 1.60), (x, Y(1.76), 1.80)], .007, 'steel', 6); turn(m, [(0, -.025), (.016, -.015), (.016, .025), (0, .035)], ('ivory', 'lred', 'ivory')[i // 2], (x, Y(1.76), 1.81), (0, 0, 1), 8)
    for s in (-1, 1):
        c = np.array((s * .46, Y(1.80), 1.86)); pipe(m, [(s * .46, Y(1.70), FL), (s * .46, Y(1.74), 1.86)], .026, 'black', 10); R = .17; pipe(m, [c + (R * math.cos(a), 0, R * math.sin(a)) for a in np.linspace(math.radians(140), math.radians(400), 18)], .014, 'black', 7, bend=.004)
        for a in (150, 270, 390): pipe(m, [c, c + (R * math.cos(math.radians(a)), 0, R * math.sin(math.radians(a)))], .010, 'steel', 6)


def cabin(m):
    F = [(d, max(hx(Y(d), FC) - .07, .2)) for d in (3.04, 4.5, 9, 12, 13.2)]
    for (a, p), (b, q) in zip(F, F[1:]): face(m, [(-p, Y(a), FC), (p, Y(a), FC), (q, Y(b), FC), (-q, Y(b), FC)], (0, 0, 1), [Z.uv('floor', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    if Z.LOW: return
    Z.LOW = True
    for d in np.arange(4.4, 10.6, .98):
        for s, a, b in ((-1, .22, 1.05), (1, .55, 1.05)): box(m, s * a, s * b, Y(d), Y(d + .45), FC + .34, FC + .44, 'black', .02); box(m, s * a, s * b, Y(d + .42), Y(d + .54), FC + .36, FC + 1.02, 'seat', .03)
    Z.LOW = False


def build(v):
    lo = Z.LOW; m, g = Mesh(), Mesh(); D = {*(C0 - BODY.S[:, 0]).round(3), .015, .06, .17, .38, .66, .92, 1.05, 1.10, 1.13, 1.20, 1.27, 1.36, 1.6, 1.9, 2.05, 2.4, 2.8, 3.3, 3.95, 4.65, *np.arange(5.75, 12, .75), 12.75, 13.6, 14.5, 15.5, 16.5, 17.5, 18.5, 19.3, 19.58}; D = {0, .10, .38, .8, 1.08, 1.25, 1.75, 2.6, 4.3, 8, 11.4, 14, 16, 18, 19.65} if lo else D
    ys = sorted(float(round(Y(d), 4)) for d in D); ys[0], ys[-1] = BODY.y0, BODY.y1; ts = np.linspace(0, 1, 13 if lo else 41); ti = ts if lo else ts[::2]
    for s, k in ((1, 'fus'), (-1, 'fusl')): BODY.mesh(m, ys, ts, sides=(s,), uvf=hull_uv(k))
    yi = [y for y in ys if Y(13.3) <= y <= Y(1.0799)]; BODY.mesh(m, yi, ti, inset=.040, flip=True, uvf=hull_uv('inner')); BODY.cut(m, yi[0], 1, 'wall', N=20, uvf=lambda p: Z.uv('wall', .5, .5), scale=.97); BODY.cut(m, yi[-1], -1, 'wall', N=20, uvf=lambda p: Z.uv('wall', .5, .5), scale=.95)
    for y, n in ((BODY.y0, -1), (BODY.y1, 1)): BODY.cut(m, y, n, 'main', uvf=lambda p, y=y, n=n: hull_uv('fus')(y - n * .02, .5))
    f = lambda y, t: Z.uv('glass', .5, min(max(float(t), .05), .95)); tg = ts[ts > .55]; tw = ts[(ts > .42) & (ts < .70)]
    for Q, T in (([y for y in yi if y >= Y(2.81)], tg), ([y for y in yi if Y(11.9) <= y <= Y(3.9)], tw)): BODY.mesh(g, Q, T, inset=.014, flip=True, uvf=f); BODY.mesh(g, Q, T, inset=.012, uvf=f)
    WING.mesh(m, 18); STAB.mesh(m, 14); FIN.mesh(m, 16, sides=(1,)); DORS.mesh(m, sorted(DORS.S[:, 0]) if lo else sorted({*DORS.S[:, 0], *map(Y, (12.45, 12.8, 13.5, 14.5, 15.3, 15.65, 16.0))}), np.linspace(.4, 1, 5 if lo else 10)); fillet(m); cabin(m); cockpit(m)
    for s in (-1, 1): engine(m, s, v); gear(m, s)
    # хвостове колесо: вилка з брезентовим чохлом
    c = np.array((0, Y(16.83), .655)); tyre(m, *c, .322, .17, 'alu', 26); top = np.array((0, Y(16.27), 1.22)); pipe(m, [top + (0, -.02, .10), top + (0, -.16, -.12), c + (0, .20, .33)], .085, 'boot', 12, bend=.1)
    for s in (-1, 1): pipe(m, [c + (0, .24, .36), c + (s * .125, .16, .26), c + (s * .125, 0, 0)], .030, 'trim', 10, bend=.05)
    pipe(m, [c - (.15, 0, 0), c + (.15, 0, 0)], .026, 'steel', 8)
    if lo: return stand((m, g), Y(11))
    # приймачі тиску, антени, вогні, фари, вузли
    pipe(m, [(0, Y(1.0), .86), (0, Y(.90), .50)], .028, 'sec', 10); pipe(m, [(0, Y(1.02), .50), (0, Y(.62), .47)], .013, 'steel', 8)
    for s in (-1, 1): pipe(m, [(s * .60, Y(.52), 1.40), (s * .64, Y(.50), 1.40), (s * .64, Y(.38), 1.40)], .010, 'steel', 6, bend=.02)
    if v == 'green': pipe(m, [(0, Y(3.36), 3.03), (0, Y(3.33), 3.27)], .030, 'black', 8, flat_=(.012, .035)); box(m, -.05, .05, Y(3.72), Y(3.55), 3.04, 3.12, 'main', .015)
    else: pipe(m, [(0, Y(3.05), 3.02), (0, Y(3.30), 3.62)], .012, 'steel', 7); turn(m, [(0, -.24), (.055, -.17), (.09, -.04), (.10, .08), (.075, .20), (0, .28)], 'main', (0, Y(2.75), 3.20), (0, 1, 0), 18, 60); pipe(m, [(0, Y(2.75), 3.0), (0, Y(2.75), 3.13)], .025, 'steel', 8); pipe(m, [(0, Y(3.75), 3.04), (0, Y(3.75), 3.80)], .016, 'steel', 8); pipe(m, [(0, Y(3.75), 3.78), (0, Y(16.94), 5.12)], .005, 'black', 4)
    for q in (5.3, 9.7): turn(m, [(.07, -.02), (.065, .03), (.03, .06), (0, .065)], 'main', (0, Y(q), 3.045), (0, 0, 1), 12)
    turn(m, [(.04, -.02), (.038, .02), (.02, .045), (0, .05)], 'lamp', (0, Y(19.63), 2.145), (0, -1, 0), 10)
    for s, k in ((1, 'lgreen'), (-1, 'lred')): turn(m, [(0, -.09), (.028, -.05), (.036, 0), (.026, .05), (0, .08)], k, (s * 14.28, Y(8.49), WZ(14.28) + .005), (0, 1, 0), 10)
    for s in (-1, 1):
        a = 5.62; q = Y(4.985 + .2807 * (a - 3.72)); turn(m, [(.115, -.42), (.11, -.12), (.10, -.01), (.085, .010)], 'main', (s * a, q, WZ(a) + .0), (0, 1, 0), 20, 50); turn(m, [(.085, .008), (.05, .024), (0, .030)], 'lamp', (s * a, q, WZ(a) + .0), (0, 1, 0), 20, 60)
        for b, z in ((3.05, 2.62),): turn(m, [(.05, -.12), (.055, -.02), (.045, .06), (0, .08)], 'dark', (s * (hx(Y(b), z) + .01), Y(b), z), (0, 1, 0), 10)        # забірник вентиляції за кабіною
        pipe(m, [(s * XE, Y(4.02), ZE + .70), (s * XE, Y(4.02), ZE + .80), (s * XE, Y(4.30), ZE + .75)], .055, 'main', 10, bend=.06)                               # повітрозабірник у щілині капота
        for e in (6.8, 9.52, 11.8): pipe(m, [(s * e, Y(8.52), wing_z(e, 8.5, False) + .01), (s * e, Y(8.78), wing_z(e, 8.75, False) - .035)], .016, 'steel', 6)
    return stand((m, g), Y(11))


def export(v, lods):
    def get(i):
        if Z.LOW not in CACHE: CACHE[Z.LOW] = build(v)
        return CACHE[Z.LOW][i].tris
    K.export('aircraft/li2_' + v, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


if __name__ == '__main__':
    L = ((False, 0, 320), (True, 320, 5000))
    for v in sys.argv[2:] or ('green', 'metal'): CACHE.clear(); tex(v); export(v, L)
