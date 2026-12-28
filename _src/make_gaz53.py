"""Бортовий ГАЗ-53-12 (vehicles/gaz53_blue цивільний: блакитна кабіна, білий передок, зелена платформа; gaz53_khaki - увесь захисний).

Зразок - заводська габаритна схема (база 3700 мм, 6395 x 2380 x 2220 мм, платформа 3740 x 2170 мм) і фото ГАЗ-53-12 спереду, спереду збоку й збоку; усе лише для перегляду.
Припущення: низ рами узагальнений, задня стінка кабіни спрощена; написів і номерів немає.
Осі: x праворуч, y вперед, z вгору; початок координат на землі посередині довжини. У коді кабіни y рахується від переднього моста (додаємо FA). Запуск: python make_gaz53.py [тека виводу]
Скло кабіни справжнє, прозоре, із салоном (cab_glass.py); форма й місце шибок - за фото, крісла й панель приладів приблизні. Після генератора: headlamps.py."""
import math

import numpy as np

import cab_glass as CG
import make_aa60 as A
import make_aa8 as E
import make_skp11 as Z
from asset_kit import Kit, turn
from make_stand_equipment import box, pipe

V = np.array
REG = {'cabs': (0, 0, 1000, 720), 'plain': (1000, 0, 400, 400), 'face': (1400, 0, 640, 300), 'cabr': (1400, 300, 500, 400), 'wscreen': (1000, 400, 400, 180), 'dwin': (1000, 580, 260, 180), 'cwin': (1260, 580, 130, 180), 'rwin': (1400, 700, 300, 120), 'board': (0, 720, 1000, 200), 'bend': (0, 920, 620, 200), 'floor': (0, 1120, 1000, 560), 'inner': (1000, 820, 1000, 200),
       'cab': (0, 1740, 1024, 44), 'white': (0, 1784, 1024, 44), 'steel': (0, 1828, 1024, 44), 'black': (0, 1872, 1024, 44), 'under': (0, 1916, 1024, 44), 'body': (0, 1960, 1024, 44), 'wood': (0, 2004, 1024, 40), 'tyre': (1300, 1500, 240, 200), 'rim': (1540, 1500, 200, 200), 'lamp': (1740, 1500, 128, 128),
       **{k: (1100 + 50 * (i % 6), 1740 + 50 * (i // 6), 46, 46) for i, k in enumerate(('dark', 'amber', 'lred', 'steelk', 'rubber', 'cabk', 'bodyk', 'whitek', 'mirror', 'glassw'))}}
COL = {'blue': ((62, 132, 176), (212, 212, 204), (58, 96, 62)), 'khaki': ((86, 94, 62), (86, 94, 62), (84, 90, 60))}                                        # кабіна, передок, платформа
KITS = {c: Kit('gaz53_' + c, REG, 2048, 2048, ('cab', 'white', 'steel', 'black', 'under', 'body', 'wood'), 53) for c in COL}
for k_ in KITS.values(): k_.nml = 'gaz53'
GL = ('wscreen', 'dwin', 'cwin', 'rwin')
FA = 2.33; RA = FA - 3.70; R = .478                                                          # мости, радіус шини 8,25-20
YF, YB, ZF, ZB, WB = FA - 1.72, FA - 5.49, 1.17, 1.86, 1.11                                   # платформа: передній і задній борти, підлога, верх борту, півширина
I = lambda q, a, b: float(np.interp(q, a if a[0] < a[-1] else a[::-1], b if a[0] < a[-1] else b[::-1]))


# ---------------------------------------------------------------- форми кабіни, крил, капота (y від моста)
w = lambda z: I(z, (.80, 1.00, 1.35, 1.50, 2.00, 2.06), (.812, .828, .834, .822, .700, .682))
yf = lambda z: I(z, (.80, 1.40, 1.48, 1.56, 1.64, 2.06), (-.35, -.36, -.405, -.47, -.545, -.800))
yr = lambda z: I(z, (.80, 1.50, 2.06), (-1.555, -1.575, -1.545))
FY = (.46, .42, .39, .35, .29, .23, .12, 0, -.12, -.22, -.30, -.36, -.41, -.45, -.49, -.52, -.545, -.560, -.572)
FB = (.70, .75, .86, .955, 1.035, 1.075, 1.095, 1.10, 1.095, 1.07, 1.02, .955, .875, .79, .68, .59, .52, .495, .485)
FC = (1.33, 1.335, 1.34, 1.345, 1.352, 1.358, 1.364, 1.366, 1.364, 1.358, 1.345, 1.305, 1.235, 1.145, 1.02, .90, .77, .66, .54)
HY, HT, HW = (.655, .645, .62, .57, .48, .30, .05, -.25, -.495), (1.335, 1.375, 1.42, 1.465, 1.51, 1.553, 1.578, 1.592, 1.600), (.42, .47, .515, .545, .565, .59, .625, .675, .722)


def smoothed(X, Y):
    """монотонна гладка крива через точки (кубічний Ерміт із гармонійними схилами)"""
    X, Y = V(X, float)[::-1], V(Y, float)[::-1]; d = np.diff(Y) / np.diff(X); ok = d[1:] * d[:-1] > 0; s = np.r_[d[0], np.where(ok, 2 * d[1:] * d[:-1] / np.where(ok, d[1:] + d[:-1], 1), 0), d[-1]]
    def f(q):
        i = int(np.clip(np.searchsorted(X, q) - 1, 0, len(d) - 1)); h = X[i + 1] - X[i]; t = np.clip((q - X[i]) / h, 0, 1)
        return float((2 * t ** 3 - 3 * t ** 2 + 1) * Y[i] + (t ** 3 - 2 * t ** 2 + t) * h * s[i] + (3 * t ** 2 - 2 * t ** 3) * Y[i + 1] + (t ** 3 - t ** 2) * h * s[i + 1])
    return f


fb, fc, ht, hw = smoothed(FY, FB), smoothed(FY, FC), smoothed(HY, HT), smoothed(HY, HW)
xf = lambda y: I(y, (-.572, -.40, -.1, .25, .46), (.905, .938, .947, .938, .915))
gut = lambda y: I(y, (-.495, -.1, .46, .655), (1.385, 1.350, 1.318, 1.300))                  # нижній край капота


def textures(c):
    K = KITS[c]; cab, face, body = COL[c]; E.K = K
    for k in ('cabs', 'plain', 'cabr'): K.paint(k, cab, 9, .02, 130, 0, .03)
    K.paint('face', face, 9, .03, 130, 0, .03); K.paint('cab', cab, 9, 0, 125); K.paint('white', face, 9, .02, 120); K.paint('steel', (164, 166, 166), 9, .05, 130, 150); K.paint('black', (34, 34, 33), 9, .08, 60); K.paint('under', (42, 41, 38), 9, .2, 40); K.paint('body', body, 9, .06, 70); K.paint('wood', (118, 98, 72), 9, .1, 25)
    for k in ('cabs', 'face'): h = REG[k][3]; K.blend(k, np.clip(np.linspace(-1.9, 1, h), 0, 1)[:, None] * np.clip(K.n(k, 8) * .3 + .5, 0, 1) * .24, (116, 100, 82))
    C = lambda y, z: ((y + 1.62) / 2.30 * 1000, (1 - (z - .45) / 1.65) * 720); ln = tuple(int(x * .42) for x in cab)
    def cd(d, a, b):
        d.line([C(*q) for q in [(-.585, .83), (-.585, 1.50), (-.69, 1.66), (-.835, 2.015), (-1.38, 2.015), (-1.425, 1.97), (-1.43, .87), (-1.39, .83), (-.585, .83)]], fill=ln, width=3)
        d.line([C(-.60, 1.515), C(-1.42, 1.515)], fill=tuple(int(x * .8) for x in cab), width=2)
    E.smooth('cabs', cd); B = lambda x, z: ((x + .85) / 1.70 * 500, (1 - (z - .80) / 1.30) * 400)
    def rd(d, a, b):
        for z in (1.05, 1.30): d.line([B(-.70, z), B(.70, z)], fill=tuple(int(x * .72) for x in cab), width=4)
    E.smooth('cabr', rd); F = lambda x, z: ((x + .95) / 1.90 * 640, (1 - (z - .68) / .69) * 300); _, _, a, b = REG['face']; yy, xx = np.mgrid[0:b, 0:a]
    for x0, x1, z0, z1 in ((-.50, .50, .765, 1.255), (-.86, -.56, .80, 1.26), (.56, .86, .80, 1.26)):                                  # виштампувані поля навколо решітки й фар
        u0, v1 = F(x0, z0); u1, v0 = F(x1, z1); r = 22; q = np.hypot(np.maximum(np.abs(xx - (u0 + u1) / 2) - (u1 - u0) / 2 + r, 0), np.maximum(np.abs(yy - (v0 + v1) / 2) - (v1 - v0) / 2 + r, 0)) - r
        K.cut(K.rel, 'face')[:] += np.clip(-q / 5, 0, 1) * 1.6; K.cut(K.rgb, 'face')[:] *= (1 - .10 * np.exp(-((q + 1) / 2.2) ** 2))[..., None]
    for k, col in (('board', body), ('bend', body), ('inner', body)):                        # дошки бортів: щілини, волокно, потертості
        K.paint(k, col, 9, .07, 55, 0, .05); _, _, a, b = REG[k]; yy, xx = np.mgrid[0:b, 0:a]; g = yy * 5 / b % 1; gr = (g < .035) | (g > .965); K.cut(K.rgb, k)[:] *= np.where(gr, .45, 1 + .05 * np.sin(xx * .02 + np.floor(yy * 5 / b) * 2.1 + K.n(k, 30)))[..., None]; K.cut(K.rel, k)[:] -= gr * 2.4
        K.blend(k, np.clip(K.n(k, 14) * .07 + K.n(k, 3) * .06, 0, .16) + (g < .09) * .12, (124, 112, 88))
    K.paint('floor', (112, 94, 70), 9, .12, 25); _, _, a, b = REG['floor']; yy, xx = np.mgrid[0:b, 0:a]; g = yy * 14 / b % 1; gr = (g < .05) | (g > .95); t = np.sin(np.floor(yy * 14 / b) * 12.9) * .5; K.cut(K.rgb, 'floor')[:] *= (np.where(gr, .42, 1 + .12 * t + .05 * np.sin(yy * 2.1 + K.n('floor', 25) * 2)))[..., None]; K.cut(K.rel, 'floor')[:] -= gr * 2.4
    CG.clear(K, GL); A.tyre_tex(K, (40, 40, 39) if c == 'blue' else (80, 88, 58))
    g, r = K.cut(K.rgb, 'tyre'), K.cut(K.rel, 'tyre'); h, wd = r.shape; vv, uu = np.mgrid[0:h, 0:wd]; u = uu / wd; g[:] = g * .5 + V((44, 43, 41)) * .5; n = 10 * vv / h                # протектор: ґрунтозачепи в шаховому порядку
    t = np.abs(u - .5) < .19; gr = t & ((((n + (u > .5) * .5) % 1) < .30) | (np.abs(u - .5 - .03 * np.sign(np.sin(n * math.pi * 2))) < .018)); g[gr] *= .42; r[gr] -= 2.6
    K.fill('lamp', (208, 214, 214), 240); yy, xx = np.mgrid[0:128, 0:128]; q = np.hypot(xx - 64, yy - 64) / 64; K.cut(K.rgb, 'lamp')[:] *= np.where(q > .94, .45, np.where(q < .30, 1.12, 1 - .12 * ((xx % 10) < 2)))[..., None]
    for k, cc, gl in (('dark', (14, 14, 13), 12), ('amber', (228, 124, 24), 210), ('lred', (160, 18, 16), 210), ('steelk', (126, 128, 128), 130), ('rubber', (30, 30, 29), 30), ('cabk', cab, 120), ('bodyk', body, 70), ('whitek', face, 120), ('mirror', (150, 166, 178), 250), ('glassw', (204, 210, 210), 235)): K.fill(k, cc, gl)
    K.save(nml=c == 'blue')


# ---------------------------------------------------------------- кабіна
def f_cab(p, n, c):
    y = p[1] - FA
    if abs(n[0]) > .50: return Z.uv('cabs', (y + 1.62) / 2.30, (p[2] - .45) / 1.65)
    if n[1] < -.6: return Z.uv('cabr', (p[0] + .85) / 1.70, (p[2] - .80) / 1.30)
    return Z.uv('plain', (p[0] + 1) / 2, (y + 1.62) / 2.40 if abs(n[2]) > .5 else (p[2] - .45) / 1.8)


f_face = lambda p, n, c: Z.uv('face', (p[0] + .95) / 1.90, (p[2] - .68) / .69)
bow = lambda x, z: yf(z) - .085 * (x / w(z)) ** 2                                            # лобова стінка вигнута в плані


def plan(z, d=0., rf=.13, front=None, back=None, k=1.):
    """горизонтальний переріз кабіни: вигнутий перед, заокруглені кути; d - звуження, k - множник ширини"""
    hi = not Z.LOW; n, m_ = (9, 6) if hi else (3, 2); W = w(z) * k - d; f = (lambda x: bow(x, z) - d) if front is None else (lambda x: front - d - .085 * (x / W) ** 2); b = (yr(z) if back is None else back) + d; P = [(x, FA + f(x)) for x in np.linspace(-(W - rf), W - rf, n)]; ye = f(W - rf); Q = np.linspace(0, math.pi / 2, m_); rb = .07
    P += [(W - rf + rf * math.sin(a), FA + ye - rf + rf * math.cos(a)) for a in Q[1:]] + [(W - rb + rb * math.cos(a), FA + b + rb - rb * math.sin(a)) for a in Q] + [(-W + rb - rb * math.sin(a), FA + b + rb - rb * math.cos(a)) for a in Q]
    return P + [(-(W - rf) - rf * math.cos(a), FA + ye - rf + rf * math.sin(a)) for a in Q[:-1]]


def cabin(m):
    hi = not Z.LOW; r4 = 4 if hi else 1
    A.loft_z(m, [(z, plan(z)) for z in ((.80, .82, 1.0, 1.2, 1.35, 1.40, 1.44, 1.48, 1.50, 1.52, 1.56, 1.60, 1.64, 1.75, 1.90, 2.0, 2.06) if hi else (.80, 1.0, 1.40, 1.50, 1.64, 2.06))], f_cab, top=False)
    # дах із козирком і водостоком
    roof = lambda d: plan(2.06, d, .16, -.700, -1.555, 1.018)
    A.loft_z(m, [(2.044, roof(.006)), (2.050, roof(0)), (2.066, roof(0))] + [(2.066 + .145 * math.sin(a), roof(.34 * (1 - math.cos(a)) ** 1.25)) for a in np.linspace(0, math.pi / 2, 9 if hi else 4)[1:]], f_cab)
    q = [(x, y, 2.056) for x, y in roof(-.006)]; pipe(m, q + q[:1], .010, 'cab', 8, bend=0, caps=False)
    # лобове скло по вигнутій поверхні з круглими кутами
    zs = 1.668 + .355 * (np.r_[0, .02, .06, .12, .20, .35, .5, .65, .80, .88, .94, .98, 1] if hi else np.r_[0, .12, .88, 1]); rr = .075
    def X(z): d = min(z - zs[0], zs[-1] - z); q = max(0, rr - d); return I(z, (zs[0], zs[-1]), (.640, .572)) - (rr - math.sqrt(max(0, rr * rr - q * q)))
    nn = V((0, .852, .523)); S = lambda x, z, e=.005: V((x, FA + bow(x, z), z)) + nn * e
    Z.grid(m, [[S(X(z) * u, z) for u in np.linspace(-1, 1, 13 if hi else 5)] for z in zs], lambda p, n, c: Z.uv('wscreen', .5 - p[0] / 1.30, (p[2] - 1.668) / .355), nfix=lambda p, n: n if n[1] >= 0 else -n)
    us = np.linspace(-1, 1, 9 if hi else 3)[1:-1]; e = [S(X(z), z, .008) for z in zs] + [S(X(zs[-1]) * u, zs[-1], .008) for u in us[::-1]] + [S(-X(z), z, .008) for z in zs[::-1]] + [S(X(zs[0]) * u, zs[0], .008) for u in us]; pipe(m, e + e[:1], .015, 'rubber', 8, bend=0, caps=False)
    for s in (-1, 1) if hi else ():
        a, b = S(s * .34, 1.635, .012), S(s * .13, 1.765, .030); turn(m, [(.018, 0), (.018, .012), (0, .016)], 'steelk', tuple(a), tuple(nn), 12); pipe(m, [a + nn * .012, b], .006, 'steelk', 6); pipe(m, [S(s * .33, 1.735, .016), S(s * .20, 1.755, .016), S(s * .04, 1.772, .016)], .007, 'rubber', 6, bend=0)
    # шибки дверей, заднє вікно
    for s in (-1, 1):
        n = V((s, 0, .244)); Q = lambda y, z, e=0: V((s * (w(z) + e), FA + y, z))
        P = Z.rounded([(-.790, 1.575), (-.945, 1.575), (-.945, 1.955), (-.928, 1.955)], .006, 2 if hi else 1); E.pane(m, [Q(*q) for q in P], n, 'cwin', [((-.78 - y) / .18, (z - 1.575) / .38) for y, z in P], .012)
        P = Z.rounded([(-.965, 1.575), (-1.365, 1.575), (-1.365, 1.955), (-.965, 1.955)], .045, r4); E.pane(m, [Q(*q) for q in P], n, 'dwin', [((-.965 - y) / .40, (z - 1.575) / .38) for y, z in P], .012)
        box(m, *sorted((s * (w(1.42) - .01), s * (w(1.42) + .008))), FA - 1.37, FA - 1.23, 1.405, 1.435, 'steelk', .005); pipe(m, [Q(-1.35, 1.42, .004), Q(-1.35, 1.42, .038), Q(-1.24, 1.42, .038), Q(-1.24, 1.42, .030)], .009, 'steelk', 8, bend=.012)
        for z in (1.18, 1.40) if hi else (): pipe(m, [Q(-.583, z - .05, .006), Q(-.583, z + .05, .006)], .012, 'cabk', 8)
        # дзеркало на трьох стійках
        M = V((s * 1.13, FA - .40, 1.90)); D = M + V((0, -.005, -.17)); pipe(m, [(s * .79, FA - .52, 1.44), D], .010, 'cab', 8); pipe(m, [(s * .70, FA - .56, 1.60), D + V((0, 0, .05))], .010, 'cab', 8); pipe(m, [(s * .82, FA - .62, 1.36), D], .010, 'cab', 8); pipe(m, [D, M], .010, 'cab', 8)
        Z.rext(m, Z.rounded([(M[0] - .075, 1.76), (M[0] + .075, 1.76), (M[0] + .075, 2.04), (M[0] - .075, 2.04)], .05, r4), M[1] - .025, M[1] + .020, .015 if hi else 0, Z.flat('rubber'), 'y', 2 if hi else 0)
        P = Z.rounded([(M[0] - .058, 1.778), (M[0] + .058, 1.778), (M[0] + .058, 2.022), (M[0] - .058, 2.022)], .04, r4); E.face(m, [(a, M[1] - .027, b) for a, b in P], V((0, -1., 0)), [Z.uv('mirror', .5, .5)] * len(P))
    P = Z.rounded([(-.43, 1.60), (.43, 1.60), (.40, 1.93), (-.40, 1.93)], .07, r4); E.pane(m, [(x, FA + yr(z), z) for x, z in P], (0, -1, .054), 'rwin', [((x + .43) / .86, (z - 1.6) / .33) for x, z in P], .015)


# ---------------------------------------------------------------- передок, крила, капот
def front(m):
    hi = not Z.LOW; k = 6 if hi else 2; r0 = .15; TA = np.linspace(0, math.pi / 2, k + 1)
    def outline(d):
        """переріз передка: боки й верх втягнуті на d"""
        X, T_, r = .915 - d, 1.33 - d, max(.04, r0 - d * .6); return [(X, .70 + d * .5), (X, 1.0)] + [(X - r + r * math.cos(t), T_ - r + r * math.sin(t)) for t in TA] + [(.3, T_), (-.3, T_)] + [(-X + r - r * math.sin(t), T_ - r + r * math.cos(t)) for t in TA] + [(-X, 1.0), (-X, .70 + d * .5)]
    q = .12; st = [(.46, 0), (.52, 0)] + [(.58 + q * math.sin(a), q * (1 - math.cos(a))) for a in np.linspace(0, math.pi / 2 * .98, k + 1)]; G = [[V((x, FA + y, z)) for x, z in outline(d)] for y, d in st]; C = V((0, FA + .5, 1.)); y0 = FA + .70
    Z.grid(m, G[:2], f_cab, close_j=True, nfix=lambda p, n: n if np.dot(n, p - V((0, p[1], 1.0))) >= 0 else -n); Z.grid(m, G[1:], f_face, close_j=True, nfix=lambda p, n: n if np.dot(n, p - C) >= 0 else -n); Z.cap(m, G[-1], (0, 1, 0), f_face)
    # решітка: темна ніша й вертикальні перемички
    P = Z.rounded([(-.425, .805), (.425, .805), (.425, 1.205), (-.425, 1.205)], .03, 3 if hi else 1); E.face(m, [(x, y0 + .003, z) for x, z in P[::-1]], V((0, 1., 0)), [Z.uv('dark', .5, .5)] * len(P)); pipe(m, [(x, y0 + .004, z) for x, z in P + P[:1]], .016, 'white', 8, bend=0, caps=False)
    for i in range(8): x = (i - 3.5) * .0944; box(m, x - .019, x + .019, y0 - .01, y0 + .015, .80, 1.21, 'whitek', .006)
    for z in np.linspace(.86, 1.15, 5) if hi else (): pipe(m, [(-.42, y0 + .004, z), (.42, y0 + .004, z)], .004, 'black', 6)
    for s in (-1, 1):
        A.lamp(m, (s * .70, y0 + .002, .965), (0, 1, 0), .104, 'lamp', 'steelk', .05); turn(m, [(.130, -.004), (.130, .012), (.124, .022), (.114, .024), (.102, .014)], 'rubber', (s * .70, y0, .965), (0, 1, 0), 32); A.lamp(m, (s * .71, y0 - .01, 1.165), (0, 1, 0), .050, 'amber', 'steelk', .03); A.lamp(m, (s * (xf(.34) - .006), FA + .34, 1.17), (s, 0, 0), .034, 'amber', 'rubber', .022)
        # крило з аркою: від передка до дверей
        ys = np.r_[np.linspace(.46, .30, 9), np.linspace(.26, -.26, 10), np.linspace(-.30, -.572, 18)] if hi else V(FY[::2]); rows = []; ed = []
        for y in ys:
            b, c, X_ = fb(y), fc(y), xf(y); r = min(r0, (c - b) * .8); bul = .010 * math.sin(math.pi * np.clip((y + .57) / 1.03, 0, 1)); ed.append(V((s * X_, FA + y, b)))
            rows.append([ed[-1], V((s * (X_ + bul), FA + y, b + (c - r - b) * .5))] + [V((s * (X_ - r + r * math.cos(t)), FA + y, c - r + r * math.sin(t))) for t in TA] + [V((s * .40, FA + y, c))])
        Z.grid(m, rows, f_cab, nfix=lambda p, n, s=s: n if np.dot(n, p - V((s * .5, FA - .1, .9))) >= 0 else -n); pipe(m, ed, .011, 'cab', 8, bend=0)
        Z.grid(m, [[p - V((s * .004, 0, .004)), V((s * .50, p[1], p[2] - .004))] for p in ed], Z.flat('rubber'), nfix=lambda p, n: n if np.dot(n, p - V((p[0], FA - .05, .6))) < 0 else -n)
        Z.grid(m, [[V((s * .502, p[1], .60)), V((s * .502, p[1], max(.61, p[2])))] for p in ed if p[2] > .62], Z.flat('rubber'), nfix=lambda p, n, s=s: V((s, 0, 0.)))
        # підніжка з ящиком
        box(m, *sorted((s * .52, s * .80)), FA - 1.42, FA - .66, .60, .80, 'black', .012); box(m, *sorted((s * .78, s * .93)), FA - 1.44, FA - .62, .585, .612, 'black', .008)
        for i in range(6 if hi else 0): y = FA - .74 - i * .12; box(m, *sorted((s * .798, s * .806)), y - .035, y + .035, .64, .77, 'black', .003)
        for i in range(9 if hi else 0): y = FA - .68 - i * .088; pipe(m, [(s * .80, y, .614), (s * .915, y, .614)], .006, 'black', 6)
    # капот: еліптичні перерізи, ребро посередині, щілина по краю
    ys = np.r_[np.linspace(.655, .60, 6), np.linspace(.57, .40, 6), np.linspace(.32, -.495, 11)] if hi else V((.655, .60, .48, .25, -.1, -.495)); TT = np.linspace(0, math.pi, 25 if hi else 9); pw = lambda q: math.copysign(abs(q) ** .62, q)
    G = [[V((hw(y) * pw(math.cos(t)), FA + y, gut(y) + (ht(y) - gut(y)) * pw(math.sin(t)))) for t in TT] for y in ys]
    Z.grid(m, G, lambda p, n, c: Z.uv('plain', (p[0] + 1) / 2, (p[1] - FA + 1.62) / 2.40), nfix=lambda p, n: n if n[2] >= 0 else -n); Z.cap(m, G[0], (0, 1, 0), Z.flat('cabk')); Z.cap(m, G[-1], (0, -1, 0), Z.flat('dark'))
    if hi: pipe(m, [(0, FA + y, ht(y) - .003) for y in ys[4:]], .008, 'cab', 8, bend=0)
    for s in (-1, 1): pipe(m, [(s * (hw(y) + .002), FA + y, max(gut(y), fc(min(y, .46))) + .003) for y in ys if -.30 < y < .60], .006, 'rubber', 6, bend=0)
    # бампер і буксирні гаки
    pl = lambda d: Z.rounded([(-.925, FA + .695), (.925, FA + .695), (.925, FA + .79 - d), (.80, FA + .865 - d), (-.80, FA + .865 - d), (-.925, FA + .79 - d)], .03, 3 if hi else 1); A.loft_z(m, [(z, pl(d)) for z, d in ((.595, .020), (.605, .004), (.615, 0), (.745, 0), (.755, .004), (.765, .020))], lambda p, n, c: Z.uv('black', (p[0] + 1) / 3, .5))
    for s in (-1, 1): pipe(m, [(s * .42, FA + .66, .79), (s * .42, FA + .735, .80), (s * .42, FA + .78, .865), (s * .42, FA + .835, .84), (s * .42, FA + .825, .775)], .017, 'black', 10, bend=.03); box(m, *sorted((s * .34, s * .44)), FA + .40, FA + .73, .62, .74, 'under', .01)


# ---------------------------------------------------------------- ходова
def tyre(m, at, ax, k=1.):
    h = .115 * k; turn(m, [(.246, -h * .80), (.29, -h * .96), (.37, -h), (.43, -h * .95), (.463, -h * .86), (.474, -h * .66), (R, 0), (.474, h * .66), (.463, h * .86), (.43, h * .95), (.37, h), (.29, h * .96), (.246, h * .80)], 'tyre', at, ax, 48, 60, rep=4)


def front_wheel(m, s):
    """випуклий диск із маточиною на шести гайках"""
    hi = not Z.LOW; c = V((s * .815, FA, R)); ax = V((s, 0, 0.)); tyre(m, tuple(c), tuple(ax)); turn(m, [(0, -.102), (.28, -.100)], 'under', tuple(c), tuple(ax), 30)
    turn(m, [(0, .125), (.045, .123), (.055, .118), (.058, .075), (.105, .072), (.125, .080), (.170, .062), (.205, .030), (.222, .022), (.232, .085), (.246, .104), (.262, .106)][::-1], 'rim', tuple(c), tuple(ax), 30, 28)
    for k in range(6 if hi else 0): t = 2 * math.pi * k / 6; d = V((0, math.cos(t), math.sin(t))); pipe(m, [c + d * .085 + ax * .070, c + d * .085 + ax * .094], .015, 'steelk', 6)
    for k in range(6 if hi else 0): t = 2 * math.pi * (k + .5) / 6; d = V((0, math.cos(t), math.sin(t))); n = ax + d * .91; n = n / np.linalg.norm(n); turn(m, [(.018, 0), (0, 0)], 'dark', tuple(c + d * .1875 + ax * .046 + n * .003), tuple(n), 14)


def rear_wheel(m, s):
    """спарені шини, увігнутий диск і довга маточина"""
    hi = not Z.LOW; x1, x0 = s * .980, s * .720; ax = V((s, 0, 0.)); c = V((x1, RA, R)); tyre(m, tuple(c), tuple(ax)); tyre(m, (x0, RA, R), tuple(ax))
    turn(m, [(0, -.102), (.28, -.100)], 'under', (x0, RA, R), tuple(ax), 30); turn(m, [(.246, 0), (.246, .10)], 'under', (s * .80, RA, R), tuple(ax), 30); Z.revolve(m, [(.262, .106), (.246, .104), (.234, .07), (.228, -.13)], c, ax, Z.flat('rim'), 30 if hi else 12, caps=False, face='in')
    turn(m, [(0, .045), (.050, .043), (.060, .036), (.064, -.02), (.085, -.03), (.088, -.085), (.130, -.092), (.200, -.112), (.232, -.128)][::-1], 'rim', tuple(c), tuple(ax), 24, 28)
    for k in range(6 if hi else 0): t = 2 * math.pi * k / 6; d = V((0, math.cos(t), math.sin(t))); pipe(m, [c + d * .110 - ax * .092, c + d * .110 - ax * .062], .015, 'steelk', 6)
    for k in range(6 if hi else 0): t = 2 * math.pi * (k + .5) / 6; d = V((0, math.cos(t), math.sin(t))); n = ax + d * .28; n = n / np.linalg.norm(n); turn(m, [(.021, 0), (0, 0)], 'dark', tuple(c + d * .172 - ax * .104 + n * .003), tuple(n), 14)
    for k in range(8 if hi else 0): t = 2 * math.pi * k / 8; d = V((0, math.cos(t), math.sin(t))); pipe(m, [c + d * .042 + ax * .040, c + d * .042 + ax * .050], .007, 'steelk', 6)


def chassis(m):
    hi = not Z.LOW
    for s in (-1, 1):
        front_wheel(m, s); rear_wheel(m, s); box(m, *sorted((s * .37, s * .44)), FA - 5.25, FA + .66, .66, .84, 'under', .010)
        pipe(m, [(s * .46, FA + .60, .66), (s * .46, FA + .15, .55), (s * .46, FA - .15, .55), (s * .46, FA - .62, .66)], .030, 'under', 10, bend=.25); pipe(m, [(s * .52, RA + .70, .70), (s * .52, RA + .15, .58), (s * .52, RA - .15, .58), (s * .52, RA - .70, .70)], .042, 'under', 10, bend=.3)
        for y in (RA + .70, RA - .70): box(m, *sorted((s * .42, s * .57)), y - .05, y + .05, .66, .80, 'under', .012)
        box(m, *sorted((s * .60, s * 1.08)), RA - .655, RA - .640, .34, 1.06, 'rubber', .004); pipe(m, [(s * .60, RA - .648, 1.06), (s * 1.08, RA - .648, 1.06)], .012, 'under', 8)                                                                   # бризковик на кронштейнах
        for x in (.64, 1.04): box(m, *sorted((s * (x - .02), s * (x + .02))), RA - .66, RA - .635, 1.05, 1.15, 'under', .004)
        box(m, *sorted((s * .66, s * .70)), FA - 5.40, FA - 5.36, .84, 1.15, 'under', .005); box(m, *sorted((s * .62, s * .92)), FA - 5.46, FA - 5.40, .84, .97, 'black', .010); [box(m, *sorted((s * a, s * b)), FA - 5.472, FA - 5.452, .857, .953, g, .006) for a, b, g in ((.64, .78, 'lred'), (.79, .90, 'amber'))]
    pipe(m, [(-.74, FA, .46), (-.50, FA, .40), (.50, FA, .40), (.74, FA, .46)], .045, 'under', 12, bend=.08); pipe(m, [(-.70, RA, R), (.70, RA, R)], .075, 'under', 14); turn(m, [(0, -.22), (.13, -.18), (.185, 0), (.13, .18), (0, .22)], 'under', (0, RA, R), (0, 1, 0), 20)
    for y in (FA + .55, FA - .95, FA - 2.0, FA - 2.85, RA + .4, RA - .7, FA - 5.22): box(m, -.38, .38, y - .035, y + .035, .68, .82, 'under', .008)
    box(m, -.30, .30, FA - .60, FA + .40, .50, 1.05, 'under', .06); box(m, -.20, .20, FA - 1.35, FA - .58, .48, .80, 'under', .05); pipe(m, [(0, FA - 1.3, .62), (0, FA - 2.35, .60)], .038, 'under', 12); pipe(m, [(0, FA - 2.35, .60), (0, RA + .2, R + .02)], .038, 'under', 12); box(m, -.10, .10, FA - 2.40, FA - 2.30, .54, .70, 'under', .02)
    # ліворуч бак, праворуч запаска під платформою й глушник
    Z.rext(m, Z.rounded([(-1.06, .55), (-.52, .55), (-.52, .90), (-1.06, .90)], .08, 4 if hi else 1), FA - 2.70, FA - 1.88, .03 if hi else 0, Z.flat('black'), 'y', 3 if hi else 0); turn(m, [(.04, 0), (.04, .04), (.05, .045), (.05, .06), (0, .065)], 'steelk', (-.97, FA - 2.0, .895), n=16)
    for y in (FA - 2.52, FA - 2.06): Z.rext(m, Z.rounded([(-1.068, .542), (-.43, .542), (-.43, .908), (-1.068, .908)], .085, 4 if hi else 1), y - .018, y + .018, 0, Z.flat('steelk'), 'y', 0)
    tyre(m, (.62, FA - 2.23, .963), (0, 0, 1), .97); turn(m, [(0, -.09), (.26, -.089)], 'rim', (.62, FA - 2.23, .963), (0, 0, 1), 30, 28); turn(m, [(.26, .089), (0, .09)], 'rim', (.62, FA - 2.23, .963), (0, 0, 1), 30, 28)
    box(m, .445, 1.00, FA - 2.27, FA - 2.19, .828, .848, 'under', .005); pipe(m, [(.62, FA - 2.23, .80), (.62, FA - 2.23, ZF - .025)], .02, 'steelk', 8)
    turn(m, [(0, -.42), (.07, -.41), (.085, -.37), (.085, .37), (.07, .41), (0, .42)], 'steel', (.66, FA - 1.95, .585), (0, 1, 0), 18); pipe(m, [(.28, FA - .55, .56), (.50, FA - 1.2, .55), (.66, FA - 1.55, .585)], .028, 'under', 10, bend=.1); pipe(m, [(.66, FA - 2.35, .585), (.66, FA - 2.62, .57), (.92, FA - 2.80, .52)], .028, 'under', 10, bend=.08)
    for y in (FA - 1.68, FA - 2.22): box(m, .42, .70, y - .015, y + .015, .662, .682, 'under', .004)
    turn(m, [(.03, .08), (.05, .07), (.05, .03), (.07, .02), (.07, 0)][::-1], 'under', (0, FA - 5.25, .75), (0, -1, 0), 20); pipe(m, [(0, FA - 5.43 - .05 * math.cos(a), .735 - .05 * math.sin(a)) for a in np.linspace(math.radians(115), math.radians(-150), 14 if hi else 6)], .018, 'steelk', 10, bend=0); pipe(m, [(0, FA - 5.37, .80), (0, FA - 5.49, .79)], .012, 'steelk', 8); pipe(m, [(0, FA - 5.32, .75), (0, FA - 5.385, .735)], .022, 'steelk', 8)


# ---------------------------------------------------------------- платформа
def wall(m, P, n, A0, reg):
    """дощатий борт: P(u, v, d) - точка; п'ять дощок із щілинами й темною серцевиною"""
    hi = not Z.LOW; H = ZB - ZF; gap = .005 if hi else 0; f5 = np.linspace(0, 1, 6); n = V(n, float)
    for i in range(5):
        a, b = f5[i] + (gap if i else 0), f5[i + 1] - (gap if i < 4 else 0); v0, v1 = a * H, b * H
        for d, sg, rg in ((.0, 1, reg), (-.032, -1, 'inner')):
            Q = [P(u, v, d) for u, v in ((0, v0), (A0, v0), (A0, v1), (0, v1))]; U = [(0, a), (1, a), (1, b), (0, b)]; k = np.dot(np.cross(Q[1] - Q[0], Q[2] - Q[0]), n * sg) > 0; E.face(m, Q if k else Q[::-1], n * sg, [Z.uv(rg, *q) for q in (U if k else U[::-1])])
        for v, sg in ((v1, 1), (v0, -1)):
            if hi or v in (0, H): E.flatface(m, [P(u, v, d) for u, d in ((0, 0), (A0, 0), (A0, -.032), (0, -.032))], (0, 0, sg), 'bodyk')
    if hi:
        for d, sg in ((-.012, 1), (-.020, -1)): E.flatface(m, [P(u, v, d) for u, v in ((.01, .01), (A0 - .01, .01), (A0 - .01, H - .01), (.01, H - .01))], n * sg, 'dark')
    e = P(1, 0, 0) - P(0, 0, 0)
    for u in (0, A0): E.flatface(m, [P(u, 0, 0), P(u, H, 0), P(u, H, -.032), P(u, 0, -.032)], e * (1 if u else -1), 'bodyk')


def platform(m):
    hi = not Z.LOW; L = YF - YB; bolts = np.linspace(ZF + .07, ZB - .08, 5) if hi else ()
    for z, sg in ((ZF - .03, -1), (ZF, 1)): Z.cap(m, [(-WB, YB, z), (WB, YB, z), (WB, YF, z), (-WB, YF, z)][::sg], (0, 0, sg), lambda p, n, c: Z.uv('floor', (p[1] - YB) / L, (p[0] + WB) / (2 * WB)))
    for q, n in (([(-WB, YB), (WB, YB)], (0, -1, 0)), ([(WB, YB), (WB, YF)], (1, 0, 0)), ([(WB, YF), (-WB, YF)], (0, 1, 0)), ([(-WB, YF), (-WB, YB)], (-1, 0, 0))): E.flatface(m, [(*q[0], ZF - .03), (*q[1], ZF - .03), (*q[1], ZF), (*q[0], ZF)], n, 'bodyk')
    for s in (-1, 1): box(m, *sorted((s * .36, s * .45)), YB + .04, FA - 2.74, .842, 1.075, 'body', .008)
    for y in (FA - 1.745, *np.linspace(FA - 2.80, YB + .12, 6 if hi else 4)): box(m, -WB + .02, WB - .02, y - .022, y + .022, 1.072, ZF - .028, 'body', .006)
    for y in (FA - 1.745, FA - 2.80): [box(m, *sorted((s * .36, s * .45)), y - .022, y + .022, .842, 1.09, 'body', .006) for s in (-1, 1)]
    for s in (-1, 1):
        wall(m, lambda u, v, d, s=s: V((s * (WB + d), YB + u, ZF + v)), (s, 0, 0), L, 'board')
        for y in (YB + .10, FA - 4.39, FA - 3.57, FA - 2.75, YF - .10):                      # стояки, завіси, болти
            box(m, *sorted((s * (WB - .002), s * (WB + .022))), y - .028, y + .028, ZF - .02, ZB - .015, 'body', .005); box(m, *sorted((s * (WB - .05), s * (WB + .030))), y - .05, y + .05, ZF - .095, ZF - .035, 'body', .006); pipe(m, [(s * (WB + .022), y - .055, ZF - .022), (s * (WB + .022), y + .055, ZF - .022)], .014, 'body', 8)
            for z in bolts: turn(m, [(.010, 0), (.008, .006), (0, .008)], 'bodyk', (s * (WB + .022), y, z), (s, 0, 0), 8)
        box(m, *sorted((s * (WB + .020), s * (WB + .050))), FA - 4.82, FA - 2.30, ZB - .185, ZB - .115, 'body', .008)                                                                      # брус-лава
        for y, z in [(FA - q, ZB - .085) for q in (4.95, 3.98, 3.16, 2.10)] + [(FA - q, ZB - .35) for q in (4.95, 2.10)]: box(m, *sorted((s * (WB - .002), s * (WB + .018))), y - .075, y + .075, z, z + .035, 'body', .004)
        for y, d in ((YB, 1), (YF, -1)): box(m, *sorted((s * (WB - .001), s * (WB + .024))), *sorted((y, y + d * .05)), ZB - .16, ZB - .06, 'body', .004); pipe(m, [(s * (WB + .020), y + d * .02, ZB - .07), (s * (WB + .045), y - d * .03, ZB - .065), (s * (WB + .045), y - d * .035, ZB - .20)], .010, 'body', 8, bend=.02)                # запори кутів
    for y, d in ((YB, -1), (YF, 1)):
        wall(m, lambda u, v, q, y=y, d=d: V((-WB + .031 + u, y + d * (q - .004), ZF + v)), (0, d, 0), 2 * WB - .062, 'bend')
        for x in (-.95, -.32, .32, .95):
            box(m, x - .028, x + .028, *sorted((y - d * .006, y + d * .020)), ZF - .02, ZB - .015, 'body', .005)
            if d < 0: box(m, x - .05, x + .05, y - .030, y + .05, ZF - .095, ZF - .035, 'body', .006); pipe(m, [(x - .055, y - .022, ZF - .022), (x + .055, y - .022, ZF - .022)], .014, 'body', 8)
            for z in bolts: turn(m, [(.010, 0), (.008, .006), (0, .008)], 'bodyk', (x, y + d * .020, z), (0, d, 0), 8)


def salon(m):
    """суцільне сидіння, щиток, кермо ліворуч, важіль коробки"""
    Z.boxr(m, -.68, .68, FA - 1.44, FA - .98, 1.02, 1.18, 'rubber', .04); Z.rext(m, [(FA - 1.50, 1.14), (FA - 1.38, 1.14), (FA - 1.44, 1.66), (FA - 1.52, 1.66)], -.68, .68, .03 if not Z.LOW else 0, Z.flat('rubber'), 'x', 2 if not Z.LOW else 0)
    Z.boxr(m, -.72, .72, FA - .66, FA - .46, 1.32, 1.55, 'cabk', .03); CG.wheel(m, -.36, FA - .84, 1.50, .62, .205, L=.50); CG.dials(m, -.36, FA - .662, 1.45, 4, .085); box(m, -.76, .76, FA - 1.5, FA - .38, .82, .85, 'under', .004)
    if not Z.LOW: pipe(m, [(.02, FA - .62, .85), (.02, FA - .84, 1.28)], .010, 'black', 6); turn(m, [(0, -.02), (.02, 0), (0, .02)], 'black', (.02, FA - .845, 1.29), n=12)


def truck(m): chassis(m); cabin(m); front(m); platform(m)


def main():
    for c in COL: textures(c)
    for c, K in KITS.items(): CG.export(K, 'vehicles/gaz53_' + c, truck, ((False, 0, 300), (True, 300, 3000)), GL, (-1, 1, FA - 1.62, FA - .30, .8, 2.3), ('cabs', 'cabr', 'plain'), 'cabk', salon, extra=('face', 'cab'))


if __name__ == '__main__': main()
