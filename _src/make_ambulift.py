"""Амбуліфт - ліфт для пасажирів на візку на шасі Mercedes-Benz Vario (vehicles/ambulift_*): похідний стан, посадка із землі, піднятий до літака.

Зразок - машина аеропорту Одеса, три фото з різних боків (culturemeter.od.ua, avianews.com); кабіна за габаритним кресленням Vario 814 (vector-templates.com). Усе лише для перегляду.
Припущення: база 4,25 м (довге шасі), салон 4,35 x 2,50 x 2,25 м виведено з фото; підлога у піднятому стані на 2,75 м (двері Boeing 737). Назв, емблем і номерів немає, лише знак візка.
Осі: x праворуч, y вперед, z вгору; початок координат на землі посередині між мостами. Запуск: python make_ambulift.py [тека виводу]
Скло кабіни справжнє, прозоре, із салоном (cab_glass.py); форма й місце шибок - за фото, крісла й панель приладів приблизні. Вікна салону й дверей теж прорізано, усередині лави й поручні.
Після генератора: headlamps.py."""
import math

import numpy as np

import cab_glass as C
import make_aa60 as A
import make_skp11 as Z
from asset_kit import Kit, face, put, turn
from make_stand_equipment import box, pipe

V = np.array
REG = {'boxs': (0, 0, 1400, 724), 'boxr': (1400, 0, 648, 584), 'cabs': (0, 724, 900, 900), 'cabf': (900, 724, 800, 724), 'white': (0, 1624, 1024, 48), 'grey': (0, 1672, 1024, 48), 'black': (0, 1720, 1024, 48), 'alu': (0, 1768, 1024, 48), 'under': (0, 1816, 1024, 48),
       'haz': (0, 1864, 512, 48), 'redw': (512, 1864, 512, 48), 'mesh': (0, 1912, 256, 128), 'deck': (256, 1912, 256, 128), 'tyre': (1024, 1450, 300, 136), 'rim': (1324, 1450, 200, 136), 'wscreen': (1700, 584, 348, 200), 'dwin': (1700, 784, 348, 200), 'bwin': (1700, 984, 348, 300),
       'plain': (1300, 1700, 740, 340), 'lamp': (1700, 1284, 128, 128), 'grille': (1828, 1284, 220, 128), 'sign': (1540, 1450, 200, 200), **{k: (1030 + 50 * (i % 5), 1600 + 50 * (i // 5), 46, 46) for i, k in enumerate(('dark', 'amber', 'lred', 'steelk', 'rubber', 'orange', 'glass', 'lampc', 'seatb'))}}
K = Kit('ambulift', REG, 2048, 2048, ('white', 'grey', 'black', 'alu', 'under', 'haz', 'redw'), 814)
FA, RA, R = 2.125, -2.125, .375                                                              # мости й радіус колеса
BF, BR, BW, BH = .80, -3.55, 1.25, 2.25                                                      # салон: перед, зад, півширина, висота
ARC = .47
GL = ('wscreen', 'dwin', 'bwin')


def w(z): return float(np.interp(z, [.50, 1.00, 1.25, 1.45, 2.33, 2.38, 2.42, 2.43], [1.05, 1.09, 1.07, 1.01, .905, .88, .80, .74]))
def yf(z): return FA + float(np.interp(z, [.50, .85, 1.20, 1.25, 1.31, 1.48, 2.33, 2.39, 2.42, 2.43], [.66, .72, .71, .68, .58, .30, -.16, -.22, -.32, -.42]))
def f_cab(p, n, c):
    a = np.abs(n)
    if a[0] > max(a[1], a[2]): return Z.uv('cabs', (p[1] - 1.0) / 1.95, (p[2] - .48) / 1.95)
    return Z.uv('cabf', (p[0] + 1.1) / 2.2, (p[2] - .48) / 1.95) if a[1] > .5 and n[1] > 0 else Z.uv('plain', (p[0] + 1.1) / 2.2, (p[1] - 1.0) / 2 if abs(n[2]) > .5 else (p[2] - .48) / 2)


def textures():
    wh = V((222, 224, 222.))
    for k in ('boxs', 'boxr', 'cabs', 'cabf'): K.paint(k, wh, 9, .012, 130, 0, .02)
    K.paint('white', wh, 9, .012, 130); K.paint('plain', wh, 9, .012, 130, 0, .02); K.paint('grey', (150, 154, 156), 2.6, .06, 110); K.paint('black', (36, 37, 38), 9, .08, 60); K.paint('alu', (176, 180, 182), 9, .04, 130, 170); K.paint('under', (42, 41, 38), 9, .2, 40)
    for k in ('boxs', 'boxr', 'cabs', 'cabf'): h = REG[k][3]; K.blend(k, np.clip(np.linspace(-2.2, 1, h), 0, 1)[:, None] * np.clip(K.n(k, 8) * .3 + .5, 0, 1) * .22, (132, 126, 114))
    K.lines('boxs', (.25, .5, .75), (), 2, .9, -.5); K.lines('boxr', (.45,), (), 2, .9, -.5)
    for k, a, b in (('haz', (232, 130, 20), (28, 28, 27)), ('redw', (196, 30, 24), (226, 226, 222))):
        K.paint(k, a, 9, .06, 90); _, _, W, H = REG[k]; yy, xx = np.mgrid[0:H, 0:W]; K.cut(K.rgb, k)[((xx + (yy if k == 'haz' else 0)) % 128) < 64] = b
    # шви дверей кабіни: задній край, поріг, обхід арки, передня стійка
    _, _, W, H = REG['cabs']; P = lambda y, z: ((FA + y - 1.0) / 1.95 * W, (1 - (z - .48) / 1.95) * H); arc = [(.50 * math.cos(t) * 1, .375 + .52 * math.sin(t)) for t in np.linspace(math.pi * .93, math.pi * .62, 12)]
    L = [P(*q) for q in [(-.20, 2.36), (-1.02, 2.36), (-1.02, .56), (-.50, .56)] + arc + [(-.04, 1.00), (.02, 1.50), (-.20, 2.36)]]
    def dr(d, w_, h_): d.line(L, fill=(96, 98, 98), width=5, joint='curve'); d.line([P(.45, 1.22), P(.45, .98), P(-.02, .98)], fill=(150, 152, 152), width=3); d.line([P(-1.0, 1.12), P(.60, 1.12)], fill=(188, 190, 190), width=3)
    K.draw('cabs', dr); _, _, W, H = REG['cabf']; F = lambda x, z: ((x + 1.1) / 2.2 * W, (1 - (z - .48) / 1.95) * H)
    def fr(d, w_, h_): d.line([F(-.80, 1.46), F(-.74, 1.24), F(.74, 1.24), F(.80, 1.46)], fill=(120, 122, 122), width=4, joint='curve')
    K.draw('cabf', fr)
    C.clear(K, GL)
    A.tyre_tex(K, (176, 178, 178)); K.fill('grille', (24, 24, 24), 40); K.paint('deck', (150, 154, 156), 9, .14, 90, 90); _, _, W, H = REG['deck']; yy, xx = np.mgrid[0:H, 0:W]; K.cut(K.rel, 'deck')[:] += ((((xx + yy) % 16 < 4) & ((xx - yy) % 32 < 14)) | (((xx - yy) % 16 < 4) & ((xx + yy) % 32 >= 16))) * 1.5
    # сітка огородження: прозорі комірки
    K.paint('mesh', (176, 180, 182), 9, .04, 110, 120); _, _, W, H = REG['mesh']; yy, xx = np.mgrid[0:H, 0:W]; K.cut(K.alpha, 'mesh')[:] = np.where((xx % 16 < 4) | (yy % 16 < 4), 255, 0)
    K.fill('lamp', (208, 214, 214), 240); yy, xx = np.mgrid[0:128, 0:128]; r = np.hypot(xx - 64, yy - 64) / 64; K.cut(K.rgb, 'lamp')[:] *= np.where(r < .42, .78 + .5 * r, np.where(r < .48, .45, .86 - .14 * ((xx % 10) < 2)))[..., None]
    # знак: пасажир на візку, білий на синьому
    K.fill('sign', (24, 82, 160), 120)
    def sg(d, w_, h_):
        c = (240, 242, 242); p = lambda x, y: (x * w_, y * h_); d.rounded_rectangle([6, 6, w_ - 7, h_ - 7], 18, outline=c, width=5); d.ellipse([*p(.37, .13), *p(.50, .26)], fill=c); d.line([p(.44, .30), p(.46, .55), p(.66, .55), p(.75, .78), p(.83, .75)], fill=c, width=13, joint='curve'); d.line([p(.45, .41), p(.62, .41)], fill=c, width=10); d.arc([*p(.22, .43), *p(.66, .87)], 20, 265, fill=c, width=11)
    K.draw('sign', sg)
    for k, q, g in (('dark', (14, 14, 14), 14), ('amber', (228, 124, 24), 210), ('lred', (170, 18, 16), 210), ('steelk', (126, 128, 128), 130), ('rubber', (28, 28, 27), 30), ('orange', (232, 130, 20), 110), ('glass', (40, 48, 52), 235), ('lampc', (176, 182, 182), 235), ('seatb', (38, 58, 92), 40)): K.fill(k, q, g)
    K.save()


# ---------------------------------------------------------------- засоби
def quad(m, P, n, reg, two=False, rep=1.):
    """чотирикутник із текстурою reg; two - видно з обох боків"""
    P = [V(p, float) for p in P]; n = V(n, float); U = [(0, 0), (rep, 0), (rep, 1), (0, 1)]
    for s in ((1, -1) if two else (1,)): k = np.dot(np.cross(P[1] - P[0], P[2] - P[0]), n * s) > 0; face(m, [p + n * s * (.002 if two else 0) for p in (P if k else P[::-1])], n * s, [Z.uv(reg, *u) for u in (U if k else U[::-1])])


def window(m, o, u, n, W, H, reg='bwin'):
    """вікно салону: чорна рама з заокругленими кутами, скло втоплене в раму; o - центр на стіні, u - напрям ширини"""
    o, u, n = V(o, float), V(u, float), V(n, float); P = Z.rounded([(-W / 2, -H / 2), (W / 2, -H / 2), (W / 2, H / 2), (-W / 2, H / 2)], .05, 1 if Z.LOW else 4); X = lambda a, b, d: o + u * a + V((0, 0, 1.)) * b + n * d
    Q = [X(a, b, .006) for a, b in P]; k = np.dot(np.cross(Q[len(Q) // 4] - Q[0], Q[len(Q) // 2] - Q[0]), n) > 0; I = range(len(P)) if k else range(len(P))[::-1]; face(m, [Q[i] for i in I], n, [Z.uv(reg, P[i][0] / W + .5, P[i][1] / H + .5) for i in I])
    pts = [tuple(X(a, b, .008)) for a, b in P]; pipe(m, pts + pts[:1], .026, 'black', 8, bend=0, caps=False)


def wheel(m, s, y, dual=False):
    for x, out in (((.86, 0), (1.105, 1)) if dual else ((.93, 1),)):
        hw = .108; c, a = (s * x, y, R), (s, 0, 0); rt = R
        turn(m, [(.222, -hw * .80), (.245, -hw * .96), (.30, -hw), (.345, -hw * .94), (rt - .006, -hw * .80), (rt, -hw * .66), (rt, hw * .66), (rt - .006, hw * .80), (.345, hw * .94), (.30, hw), (.245, hw * .96), (.222, hw * .80)], 'tyre', c, a, 42, 60, rep=3)
        if not Z.LOW:
            for q in (-.045, -.015, .015, .045): turn(m, [(rt + .0006, q - .004), (rt + .0006, q + .004)], 'dark', c, a, 40)
        d = [(.226, hw * .82), (.208, hw * .86), (.204, hw * .40)] + ([(.17, hw * .10), (.10, -hw * .15), (.095, hw * .35), (.07, hw * .42), (0, hw * .44)] if dual else [(.18, hw * .42), (.145, hw * .70), (.10, hw * .78), (.095, hw * .95), (.07, hw * 1.02), (0, hw * 1.02)])
        turn(m, d, 'rim', c, a, 36, 28); turn(m, [(0, -hw * .7), (.224, -hw * .80)], 'under', c, a, 42)
        if Z.LOW or not out: continue
        for k in range(8):                                                                   # отвори диска й гайки
            t = 2 * math.pi * k / 8; e, q = (.155, hw * (.07 if dual else .64)) if not dual else (.152, hw * .03); turn(m, [(.018, .006), (0, .006)], 'dark', (s * (x + q), y + e * math.cos(t), R + e * math.sin(t)), a, 10)
        for k in range(6): t = 2 * math.pi * (k + .5) / 6; e, q = .115, (-hw * .10 if dual else hw * .74); pipe(m, [(s * (x + q), y + e * math.cos(t), R + e * math.sin(t)), (s * (x + q + .028), y + e * math.cos(t), R + e * math.sin(t))], .012, 'steelk', 6)


# ---------------------------------------------------------------- кабіна
def cab(m):
    hi = not Z.LOW; yr = FA - 1.12; nc = 4 if hi else 1
    plan = lambda z: Z.rounded([(-w(z), yr), (-w(z), yf(z) - .10), (-w(z) + .16, yf(z)), (w(z) - .16, yf(z)), (w(z), yf(z) - .10), (w(z), yr)], .09 if z < 1.4 else .06, nc)
    lv = (1.22, 1.25, 1.28, 1.31, 1.40, 1.47, 1.49, 1.75, 2.05, 2.31, 2.34, 2.37, 2.39, 2.41, 2.42, 2.43) if hi else (1.22, 1.25, 1.31, 1.48, 2.33, 2.39, 2.43); A.loft_z(m, [(z, plan(z)) for z in lv], f_cab, bottom=False)
    # нижній пояс із вирізом колісної арки: стовпці від краю арки до поясної лінії
    T = [math.pi * k / (20 if hi else 8) for k in range(21 if hi else 9)]; ys = [yr, FA - .80] + [FA - ARC * math.cos(t) for t in T] + [yf(1.22) - .10]; col = []
    zb = lambda y: max(.50, .375 + math.sqrt(max(0, ARC ** 2 - (y - FA) ** 2))) if abs(y - FA) <= ARC else .50
    for y in ys: col.append((-1, y, zb(y)))
    for a in np.linspace(0, math.pi / 2, 5 if hi else 3)[1:]: col.append(('L', a, .50))
    for a in np.linspace(math.pi / 2, 0, 5 if hi else 3)[:-1]: col.append(('R', a, .50))
    for y in ys[::-1]: col.append((1, y, zb(y)))
    def pt(c, t):
        k, v, z0 = c; z = z0 + (1.22 - z0) * t
        if k in (-1, 1): return V((k * w(z), min(v, yf(z) - .10), z))
        s = -1 if k == 'L' else 1; return V((s * (w(z) - .16 + .16 * math.cos(v)), yf(z) - .10 + .10 * math.sin(v), z))
    G = [[pt(c, t) for t in (0, .25, .5, .75, 1.)] for c in col]; Z.grid(m, G, f_cab, nfix=lambda p, n: n if np.dot(n, p - V((0, FA - .3, p[2]))) >= 0 else -n)
    G = [[V((k * w(z), yr, z)) for z in (.50, .68, .86, 1.04, 1.22)] for k in (-1, -.5, 0, .5, 1)]; Z.grid(m, G, f_cab, nfix=lambda p, n: n if n[1] < 0 else -n); [quad(m, [(s * (w(1.22) - q), y, 1.2195) for q, y in ((0, yr), (.12, yr), (.12, yr + .12), (0, yr + .12))], (0, 0, 1), 'plain') for s in (-1, 1)]; quad(m, [(-1.04, yr, .52), (1.04, yr, .52), (1.04, FA - ARC, .52), (-1.04, FA - ARC, .52)], (0, 0, -1), 'under')
    box(m, -.52, .52, FA - ARC, FA + .60, .46, .90, 'under', .02)
    for s in (-1, 1):
        # підкрилок і кромка арки
        r = ARC - .005; G = [[V((s * x, FA - r * math.cos(t), .375 + r * math.sin(t))) for x in (1.05, .50)] for t in T]; Z.grid(m, G, Z.flat('dark'), nfix=lambda p, n: n if np.dot(n, V((0, FA, .375)) - V((0, p[1], p[2]))) >= 0 else -n)
        pipe(m, [(s * (w(.375 + ARC * math.sin(t)) + .002), FA - ARC * math.cos(t), .375 + ARC * math.sin(t)) for t in T if .375 + ARC * math.sin(t) > .50], .018, 'white', 8, bend=0)
        wheel(m, s, FA)
        # бічне вікно з кватиркою
        X = lambda y, z, e: V((s * (w(z) + e), FA + y, z)); P = Z.rounded([(-.085, 1.50), (-.96, 1.50), (-.96, 2.29), (-.30, 2.29)], .05, nc); Q = [X(y, z, .004) for y, z in P]; n = V((s * .993, 0, .118)); k = np.dot(np.cross(Q[len(Q) // 4] - Q[0], Q[len(Q) // 2] - Q[0]), n) > 0; I = range(len(P)) if k else range(len(P))[::-1]
        face(m, [Q[i] for i in I], n, [Z.uv('dwin', -P[i][0], (P[i][1] - 1.50) / .79) for i in I]); q = [tuple(X(y, z, .006)) for y, z in P]; pipe(m, q + q[:1], .014, 'rubber', 8, bend=0, caps=False); pipe(m, [X(-.42, 1.50, .008), X(-.42, 2.29, .008)], .014, 'rubber', 8)
        box(m, s * (w(1.24) - .01), s * (w(1.24) + .028), FA - .92, FA - .78, 1.225, 1.262, 'black', .008)                                                                          # ручка
        box(m, s * 1.06, s * 1.095, FA + .02, FA + .12, 1.085, 1.125, 'amber', .006)
        pipe(m, [(s * .99, FA - .12, 1.66), (s * 1.16, FA - .02, 1.64), (s * 1.16, FA - .02, 2.16), (s * .94, FA - .20, 2.18)], .012, 'black', 8, bend=.05); Z.rext(m, Z.rounded([(s * 1.06, 1.74), (s * 1.26, 1.74), (s * 1.26, 2.10), (s * 1.06, 2.10)], .04, nc), FA - .06, FA + .02, .02 if hi else 0, Z.flat('black'), 'y', 2 if hi else 0)
        quad(m, [(s * 1.075, FA - .062, 1.76), (s * 1.245, FA - .062, 1.76), (s * 1.245, FA - .062, 2.08), (s * 1.075, FA - .062, 2.08)], (0, -1, 0), 'steelk')
        # фара й покажчик повороту в куті
        y = yf(1.03); Z.rext(m, Z.rounded([(s * a, b) for a, b in ((.70, .90), (.955, .90), (.955, 1.17), (.72, 1.17))], .03, nc), y - .05, y + .012, .010 if hi else 0, lambda p, n, c: Z.uv('lamp', (abs(p[0]) - .70) / .26, (p[2] - .90) / .27) if n[1] > .5 else Z.uv('black', .5, .5), 'y', 2 if hi else 0)
        C = [(s * (w(1.03) - .16 + .168 * math.cos(a)), yf(1.03) - .10 + .108 * math.sin(a)) for a in np.linspace(math.pi / 2 * .93, -.0, 7 if hi else 3)] + [(s * (w(1.03) + .008), FA + ARC + .03)]
        G = [[V((x, yy, z)) for z in (1.045, 1.165)] for x, yy in C]; G2 = [[V((x, yy, z)) for z in (.91, 1.045)] for x, yy in C]; Z.grid(m, G2, Z.flat('lampc'), nfix=lambda p, n: n if n[0] * s + n[1] >= 0 else -n); Z.grid(m, G, Z.flat('amber'), nfix=lambda p, n: n if n[0] * s + n[1] >= 0 else -n)
        for z in (.91, 1.045, 1.165): pipe(m, [(x, yy, z) for x, yy in C], .006, 'black', 6, bend=0)
    # лобове скло, двірники, решітка, бампер
    U = lambda x, z: (x / 1.74 + .5, (z - 1.50) / .80); P = Z.rounded([(-.90, 1.515), (.90, 1.515), (.82, 2.30), (-.82, 2.30)], .06, nc); n = V((0, .85, .46)); n = n / np.linalg.norm(n); Q = [V((x, yf(z), z)) + n * .004 for x, z in P]
    face(m, Q[::-1] if np.dot(np.cross(Q[len(Q) // 4] - Q[0], Q[len(Q) // 2] - Q[0]), n) < 0 else Q, n, [Z.uv('wscreen', 1 - U(x, z)[0], U(x, z)[1]) for x, z in (P[::-1] if np.dot(np.cross(Q[len(Q) // 4] - Q[0], Q[len(Q) // 2] - Q[0]), n) < 0 else P)]); q = [tuple(p + n * .003) for p in Q]; pipe(m, q + q[:1], .016, 'rubber', 8, bend=0, caps=False)
    if hi:
        for x in (-.62, .10): p0, p1 = V((x, yf(1.50) + .02, 1.505)), V((x + .50, yf(1.72), 1.70)) + n * .02; pipe(m, [p0, (p0 + p1) / 2 + n * .02, p1], .008, 'black', 6, bend=.03); pipe(m, [p1 - V((.30, 0, .10)) * .9, p1 + V((.26, 0, .09))], .006, 'rubber', 6)
    y = yf(1.05); box(m, -.69, .69, y - .05, y + .004, .885, 1.185, 'black', .012); [box(m, -.66, .66, y, y + .022, z - .012, z + .012, 'grille', .006) for z in ((.93, .985, 1.04, 1.095, 1.15) if hi else (.95, 1.04, 1.13))]
    P = [(-1.09, FA + ARC + .02), (-1.095, FA + .62), (-.92, FA + .84), (.92, FA + .84), (1.095, FA + .62), (1.09, FA + ARC + .02), (.80, FA + .45), (-.80, FA + .45)]; sc = lambda d: Z.rounded([(x * (1 - d * .5), yy - d if yy > FA + .5 else yy) for x, yy in P], .05, nc); A.loft_z(m, [(z, sc(d)) for z, d in ((.40, .05), (.44, .015), (.60, 0), (.80, 0), (.855, .02))], lambda p, n, c: Z.uv('black', (p[0] + 1.2) / 3, .5))
    box(m, -.28, .28, FA + .825, FA + .846, .62, .75, 'under', .004); box(m, -.50, .50, FA + .80, FA + .845, .47, .55, 'dark', .004); [A.lamp(m, (s * .70, FA + .842, .60), (0, 1, 0), .055, 'lamp') for s in (-1, 1)]
    # драбинка на капот, упори, маячок
    for x in (.34, .62): pipe(m, [(x, FA + .80, 1.34), (x, FA + .91, 1.33), (x, FA + .91, .52), (x, FA + .83, .52)], .016, 'white', 10, bend=.04)
    for z in (.60, .82, 1.04, 1.26): pipe(m, [(.34, FA + .91, z), (.62, FA + .91, z)], .014, 'white', 8)
    pipe(m, [(.34, FA + .80, 1.34), (.34, FA + .62, 1.31)], .014, 'white', 8); pipe(m, [(.62, FA + .80, 1.34), (.62, FA + .62, 1.31)], .014, 'white', 8)
    turn(m, [(.07, -.005), (.07, .02), (.055, .025), (.055, .10), (.045, .12), (0, .125)], 'amber', (-.30, FA - .72, 2.43), n=22)


# ---------------------------------------------------------------- рама й опори
def frame(m, down):
    hi = not Z.LOW
    for s in (-1, 1):
        wheel(m, s, RA, True); box(m, s * .36, s * .43, -3.35, FA + .55, .56, .76, 'under', .01); box(m, s * .42, s * .56, -3.20, .85, .76, .90, 'black', .01)
        r = .46; T = np.linspace(math.radians(8), math.radians(172), 18 if hi else 8)         # крило заднього колеса
        for q, sg in ((r, 1), (r - .012, -1)): G = [[V((s * x, RA + q * math.cos(t), R + .02 + q * math.sin(t))) for x in (.74, 1.23)] for t in T]; Z.grid(m, G, Z.flat('alu'), nfix=lambda p, n: n if np.dot(n, (0, p[1] - RA, p[2] - R - .02)) * sg >= 0 else -n)
        pipe(m, [(s * 1.23, RA + (r - .006) * math.cos(t), R + .02 + (r - .006) * math.sin(t)) for t in T], .012, 'alu', 8, bend=0); pipe(m, [(s * .5, RA, R + .02 + r - .03), (s * 1.2, RA, R + .02 + r - .02)], .016, 'under', 8)
        box(m, s * .98, s * 1.16, -.95, -.35, .72, 1.28, 'grey', .015) if s < 0 else box(m, s * .72, s * 1.16, -1.05, -.10, .50, .88, 'grey', .02)                                  # шафа керування, акумулятори
        if hi and s < 0: box(m, -1.172, -1.158, -.91, -.39, .76, 1.24, 'grey', .004); box(m, -1.185, -1.17, -.50, -.46, .98, 1.06, 'black', .004); [turn(m, [(.014, 0), (.014, .012), (0, .014)], r_, (-1.16, -.80 + i * .07, 1.19), (-1, 0, 0), 10) for i, r_ in enumerate(('lred', 'amber', 'steelk'))]
        box(m, s * .70, s * 1.08, .12, .62, .48, .80, 'white', .05); turn(m, [(.04, 0), (.04, .03), (0, .035)], 'black', (s * .95, .37, .80), n=14)                                   # бак
        for z in (.52, .70): box(m, s * 1.175, s * 1.195, -1.58, -1.12, z - .05, z + .05, 'redw', .006); pipe(m, [(s * .5, -1.35, z), (s * 1.18, -1.35, z)], .018, 'under', 8)
        # відкидні опори: поперечина, нога з п'ятою, гідроциліндр
        for y, dy in ((.72, .10), (-3.05, -.10)):
            box(m, s * .40, s * 1.10, y - .07, y + .07, .60, .80, 'black', .012); box(m, s * 1.02, s * 1.14, y - .10, y + .10, .70, .95, 'black', .012); box(m, s * 1.135, s * 1.15, y - .035, y + .035, .86, .92, 'amber', .004)
            a, b = (V((s * 1.10, y, .74)), V((s * 1.52, y + dy, .07))) if down else (V((s * 1.10, y, .74)), V((s * 1.175, y + dy * 5.6, (.93))))
            if not down and y > 0: b = V((s * 1.175, y - .50, .93))
            d = (b - a) / np.linalg.norm(b - a); pipe(m, [a, b], .050, 'orange', 12); [pipe(m, [a + d * t, a + d * (t + .07)], .0515, 'black', 12, caps=False) for t in (.16, .32, .48)] if hi else None; pipe(m, [a + (0, .085 * np.sign(dy), .12), a + d * .48 + (0, .06 * np.sign(dy), .02)], .022, 'steelk', 10)
            turn(m, [(0, -.07), (.10, -.07), (.10, -.045), (.03, -.02), (.03, .03)], 'orange', tuple(b), (0, 0, 1) if down else tuple(-d), 20)
    for y in (FA + .40, 1.2, .72, -.6, -1.4, -2.7, -3.30): box(m, -.37, .37, y - .04, y + .04, .58, .74, 'under', .008)
    for y in (FA, RA): pipe(m, [(-.80, y, R), (.80, y, R)], .05, 'under', 12)
    turn(m, [(0, -.20), (.15, -.17), (.19, 0), (.15, .17), (0, .20)], 'under', (0, RA, R), (0, 1, 0), 18); pipe(m, [(0, RA, R + .05), (0, .6, .55), (0, FA - .4, .60)], .04, 'under', 10)
    box(m, -1.12, 1.12, -3.42, -3.34, .52, .70, 'black', .012)                               # задній брус із ліхтарями
    for s in (-1, 1): box(m, s * .72, s * 1.10, -3.445, -3.415, .55, .67, 'black', .006); [box(m, s * a, s * b, -3.456, -3.44, .565, .655, g, .005) for a, b, g in ((.74, .85, 'amber'), (.86, .98, 'lred'), (.99, 1.08, 'lred'))]; box(m, s * .86, s * 1.22, RA - .470, RA - .452, .22, .62, 'black', .006)


def scissor(m, z0, z1):
    """двоярусні ножиці: ярус - перехрещені балки завдовжки L, гідроциліндри"""
    hi = not Z.LOW; L, yc, h = 2.70, -1.30, (z1 - z0) / 2; dy = math.sqrt(L * L - h * h) / 2; an = math.asin(h / L)
    arm = lambda q: box(q, -.030, .030, -L / 2 - .05, L / 2 + .05, -.060, .060, 'black', .010)
    for s in (-1, 1):
        for k in (0, 1):
            zc = z0 + h * (k + .5); put(m, arm, at=(s * .60, yc, zc), pitch=an * (1 if k == 0 else -1)); put(m, arm, at=(s * .525, yc, zc), pitch=-an * (1 if k == 0 else -1)); turn(m, [(.045, 0), (.045, .02), (.02, .03), (0, .03)], 'steelk', (s * .63, yc, zc), (s, 0, 0), 14)
        for k in (0, 1, 2):
            for e in (-1, 1): turn(m, [(.045, 0), (.045, .02), (.02, .03), (0, .03)], 'steelk', (s * .63, yc + e * dy, z0 + h * k), (s, 0, 0), 14)
        a, b = V((s * .30, yc + dy * .62, z0 + h * .19)), V((s * .30, yc - dy * .30, z0 + h * 1.35)); d = b - a; pipe(m, [a, a + d * .58], .050, 'black', 14); pipe(m, [a + d * .56, b], .028, 'steelk', 12)
    for k in (0, 1, 2):
        for e in (-1, 1): pipe(m, [(-.60, yc + e * dy, z0 + h * k), (.60, yc + e * dy, z0 + h * k)], .030, 'black', 10)
    for k in (0, 1): pipe(m, [(-.60, yc, z0 + h * (k + .5)), (.60, yc, z0 + h * (k + .5))], .030, 'black', 10)
    [pipe(m, [(-.60, yc + dy * a, z0 + h * b), (.60, yc + dy * a, z0 + h * b)], .030, 'black', 10) for a, b in ((-.30, 1.35), (.62, .19))]; [turn(m, [(.062, -.04), (.062, .04), (0, .045)], 'black', (s * .30, yc + dy * a, z0 + h * b), (s, 0, 0), 14) for s in (-1, 1) for a, b in ((-.30, 1.35), (.62, .19))]
    if h > .3: pipe(m, [(-.49, BR + .45, z0 - .07), (-.49, BR + .25, z0 + h * .5), (-.49, BR + .45, z0 + h), (-.49, BR + .25, z0 + h * 1.5), (-.49, BR + .45, z1 + .02)], .030, 'rubber', 10, bend=.2)               # кабельний ланцюг


# ---------------------------------------------------------------- салон
def salon(m, zb, state):
    hi = not Z.LOW; zt = zb + BH; fs = lambda p, n, c: Z.uv('boxs', (p[1] - BR) / (BF - BR), (p[2] - zb) / BH) if abs(n[0]) > .6 else Z.uv('boxr', (p[0] + BW) / (2 * BW), (p[2] - zb) / BH) if abs(n[1]) > .6 else Z.uv('plain', (p[1] - BR) / (BF - BR), (p[0] + BW) / (2 * BW))
    Z.rext(m, Z.rounded([(-BW, zb), (BW, zb), (BW, zt - .05), (BW - .12, zt), (-BW + .12, zt), (-BW, zt - .05)], .03, 3 if hi else 1), BR, BF, .025 if hi else 0, fs, 'y', 2 if hi else 0)
    for s in (-1, 1):
        for y in (BR + .02, BF - .02): pipe(m, [(s * (BW - .012), y, zb + .02), (s * (BW - .012), y, zt - .07)], .028, 'alu', 10)                                                  # кутові профілі
        pipe(m, [(s * (BW - .010), BR + .03, zt - .045), (s * (BW - .010), BF - .03, zt - .045)], .022, 'alu', 10); box(m, s * (BW - .06), s * (BW + .012), BR, BF, zb - .10, zb + .035, 'alu', .008)
        for y in (-.62, -2.42): window(m, (s * BW, y, zb + 1.46), (0, -s, 0), (s, 0, 0), 1.10, .86)
        quad(m, [(s * (BW + .004), y, z) for y, z in ((-1.52 - s * .17, zb + .55), (-1.52 + s * .17, zb + .55), (-1.52 + s * .17, zb + .89), (-1.52 - s * .17, zb + .89))], (s, 0, 0), 'sign')
        if hi: [box(m, s * (BW - .004), s * (BW + .012), y - .045, y + .045, zb + .06, zb + .09, 'amber', .004) for y in (BF - .25, -1.4, BR + .25)]; [turn(m, [(.008, 0), (.006, .004), (0, .005)], 'alu', (s * (BW + .010), y, zb - .03), (s, 0, 0), 6) for y in np.arange(BR + .1, BF, .30)]
    for y in np.arange(BR + .25, BF, .62): box(m, -BW + .05, BW - .05, y - .04, y + .04, zb - .11, zb - .004, 'black', .008)
    for s in (-1, 1): box(m, s * .48, s * .66, BR + .10, BF - .10, zb - .10, zb - .01, 'black', .008)
    box(m, -.55, .55, -2.1, -1.1, zt, zt + .16, 'white', .05); [box(m, -.40, .40, y - .02, y + .02, zt + .157, zt + .166, 'black', .003) for y in np.arange(-1.95, -1.2, .09)] if hi else None                        # вентиляція
    # перед: двері до літака, поріг, козирок
    y = BF; box(m, -.60, .60, y - .01, y + .022, zb + .02, zb + 2.08, 'grey', .012); box(m, -.52, .52, y + .01, y + .030, zb + .06, zb + 2.02, 'white', .010); window(m, (.0, y + .030, zb + 1.40), (-1, 0, 0), (0, 1, 0), .62, .95); box(m, -.48, -.44, y + .028, y + .075, zb + .86, zb + 1.10, 'black', .010)
    raised = state == 'raised'; P0, P1 = y + .04, y + 1.86
    if raised:
        box(m, -1.00, 1.00, P0, P1, zb - .02, zb + .03, 'alu', .012); quad(m, [(-.97, P0 + .02, zb + .032), (.97, P0 + .02, zb + .032), (.97, P1 - .02, zb + .032), (-.97, P1 - .02, zb + .032)], (0, 0, 1), 'deck', rep=1.); box(m, -1.02, 1.02, P1 - .02, P1 + .10, zb - .05, zb + .02, 'rubber', .03)
        for s in (-1, 1):
            xx = s * .98
            for a, b in ((P0 + .03, P0 + .95), (P0 + .99, P1 - .04)):                        # дві секції огородження: рамка й сітка
                pipe(m, [(xx, a, zb + .04), (xx, a, zb + 1.12), (xx, b, zb + 1.12), (xx, b, zb + .04), (xx, a, zb + .04)], .020, 'alu', 10, bend=.04); pipe(m, [(xx, a, zb + .58), (xx, b, zb + .58)], .014, 'alu', 8)
                for z0, z1 in ((zb + .05, zb + .57), (zb + .59, zb + 1.11)): quad(m, [(xx, a, z0), (xx, b, z0), (xx, b, z1), (xx, a, z1)], (s, 0, 0), 'mesh', True)
            pipe(m, [(s * 1.04, P1 - .12, zb + .02), (s * 1.04, y + .015, zb + 1.95)], .026, 'alu', 10); pipe(m, [(s * .62, y + .02, zb - .06), (s * .62, P1 - .15, zb - .05)], .04, 'black', 10); turn(m, [(.05, -.02), (.05, .02), (0, .025)], 'steelk', (s * 1.04, P1 - .12, zb + .04), (s, 0, 0), 12)
        yc, zc = y + .98, zb + 2.40
        for d, sg in ((0, 1), (-.025, -1)): quad(m, [(-.80, y, zb + 2.16 + d), (.80, y, zb + 2.16 + d), (.80, yc, zc + d), (-.80, yc, zc + d)], (0, -.24 * sg, .97 * sg), 'black')
        pipe(m, [(-.80, y, zb + 2.148), (-.80, yc, zc - .012), (.80, yc, zc - .012), (.80, y, zb + 2.148)], .018, 'black', 8, bend=.02); [pipe(m, [(s * .74, y + .02, zb + 1.70), (s * .74, yc - .15, zc - .05)], .014, 'alu', 8) for s in (-1, 1)]
    else:                                                                                    # платформа складена вгору до передньої стінки, козирок опущено
        box(m, -1.00, 1.00, y + .085, y + .125, zb + .30, zb + 2.10, 'alu', .010); [box(m, s * .55, s * .62, y + .03, y + .10, zb + .10, zb + .40, 'black', .01) for s in (-1, 1)]; [pipe(m, [(s * .86, y + .02, zb + z), (s * .86, y + .10, zb + z)], .02, 'steelk', 8) for s in (-1, 1) for z in (.45, 1.9)]
        box(m, -.80, .80, y - .005, y + .075, zb + 2.11, zb + 2.16, 'black', .015)
    # зад: віконна панель ліворуч, двері з підйомною площадкою праворуч
    y = BR; window(m, (-.82, y, zb + 1.46), (1, 0, 0), (0, -1, 0), .56, .92); box(m, -1.20, -1.12, y - .012, y + .01, zb + .20, zb + .62, 'lred', .004); box(m, .02, 1.02, y - .022, y + .01, zb + .02, zb + 2.08, 'grey', .010); box(m, .08, .96, y - .032, y, zb + .06, zb + 2.02, 'white', .008)
    window(m, (.52, y - .032, zb + 1.46), (1, 0, 0), (0, -1, 0), .58, .92); box(m, .84, .88, y - .078, y - .03, zb + .86, zb + 1.10, 'black', .010)
    load = state == 'loading'; zl = .05 if load else zb + .10; z0 = .08 if load else zb - .55
    for x in (-.04, 1.08):                                                                   # стояки підйомника
        box(m, x - .04, x + .04, y - .12, y - .02, z0, zb + 1.18, 'alu', .012); box(m, x - .025, x + .025, y - .128, y - .115, z0 + .04, zb + 1.14, 'dark', .002); box(m, x - .06, x + .06, y - .02, y + .01, zb + .10, zb + .24, 'grey', .008); box(m, x - .06, x + .06, y - .02, y + .01, zb + .95, zb + 1.08, 'grey', .008)
        pipe(m, [(x, y - .07, zb - .05), (x, y + .10, zb - .08)], .03, 'grey', 8)
    box(m, -.08, 1.12, y - .115, y - .03, zb + 1.15, zb + 1.22, 'alu', .012); box(m, -.04, 1.08, y - .09, y - .05, z0 + .02, z0 + .10, 'alu', .008)
    if load:
        a, b = y - .16, y - 1.56; box(m, .0, 1.04, b, a, .03, .085, 'alu', .010); quad(m, [(.02, b + .02, .087), (1.02, b + .02, .087), (1.02, a - .02, .087), (.02, a - .02, .087)], (0, 0, 1), 'deck'); box(m, 1.035, 1.055, b + .05, a - .05, .03, .08, 'haz', .004); box(m, .0, 1.04, b - .30, b - .01, .02, .04, 'alu', .006); box(m, .05, .99, y - .10, y - .065, .10, zb + .02, 'white', .006)
        for x in (.02, 1.02):
            pipe(m, [(x, a - .04, .08), (x, a - .04, 1.05), (x, b + .06, 1.05), (x, b + .06, .08)], .022, 'alu', 12, bend=.12); [pipe(m, [(x, a - .04, z), (x, b + .06, z)], .016, 'alu', 10) for z in (.30, .52, .76)]; pipe(m, [(x, (a + b) / 2, .08), (x, (a + b) / 2, 1.05)], .018, 'alu', 10)
        box(m, .95, 1.01, a - .30, a - .18, .70, .95, 'grey', .010); [turn(m, [(.016, 0), (.016, .012), (0, .014)], r_, (.95, a - .24, z), (-1, 0, 0), 10) for r_, z in (('lred', .90), ('amber', .83), ('steelk', .76))] if hi else None
        for x in (-.04, 1.08): box(m, min(x, .52) if x < 0 else .99, .05 if x < 0 else x, y - .17, y - .12, .04, .30, 'grey', .010)
    else:
        box(m, .0, 1.04, y - .20, y - .15, zl, zl + 1.40, 'alu', .010); quad(m, [(.03, y - .1495, zl + .03), (1.01, y - .1495, zl + .03), (1.01, y - .1495, zl + 1.37), (.03, y - .1495, zl + 1.37)], (0, 1, 0), 'deck'); box(m, .05, .99, y - .212, y - .198, zl + .10, zl + .16, 'haz', .003)
        for k in range(3): box(m, .06 + k * .33, .30 + k * .33, y - .208, y - .198, zl + .25, zl + 1.30, 'grey', .004)
        for x in (-.04, 1.08): box(m, x - .03, x + .03, y - .17, y - .11, zl, zl + .22, 'grey', .008); box(m, min(x, .01), max(x, .02) if x < 0 else x, y - .185, y - .145, zl + .04, zl + .12, 'grey', .006) if x < 0 else box(m, 1.02, x, y - .185, y - .145, zl + .04, zl + .12, 'grey', .006)


def interior(m, state):
    """кабіна базового шасі: два сидіння з підголівниками, щиток, кермо"""
    [C.seat(m, s * .48, FA - .72, .98, .50, .48, .62, head=True) for s in (-1, 1)]; Z.boxr(m, -.96, .96, FA - .16, FA + .16, 1.18, 1.46, 'black', .05); C.wheel(m, -.48, FA - .30, 1.50, .50, .20, L=.45); C.dials(m, -.48, FA - .162, 1.38, 4, .09); box(m, -.96, .96, FA - 1.08, FA + .2, .90, .93, 'under', .004)


def floor(state): return 2.75 if state == 'raised' else 1.40


def inside(m, state):
    """салон: лави вздовж бортів, поручні, вільна середина для візків; розстановка сидінь узагальнена"""
    interior(m, state); zb = floor(state); quad(m, [(-BW + .06, BR + .06, zb + .040), (BW - .06, BR + .06, zb + .040), (BW - .06, BF - .06, zb + .040), (-BW + .06, BF - .06, zb + .040)], (0, 0, 1), 'under')
    for s in (-1, 1):
        for y in (-.30, -.80, -1.30) + ((-1.80, -2.30) if s < 0 else ()):
            box(m, s * .74, s * 1.17, y - .22, y + .22, zb + .40, zb + .48, 'seatb', .03); box(m, s * 1.12, s * 1.19, y - .22, y + .22, zb + .50, zb + 1.02, 'seatb', .03)
            if not Z.LOW: [pipe(m, [(s * .80, y + d, zb + .41), (s * .80, y + d, zb + .05), (s * 1.12, y + d, zb + .05), (s * 1.12, y + d, zb + .41)], .012, 'alu', 6) for d in (-.17, .17)]
        pipe(m, [(s * .70, BR + .30, zb + 1.98), (s * .70, BF - .30, zb + 1.98)], .016, 'alu', 8); [pipe(m, [(s * .70, y, zb + 1.98), (s * .70, y, zb + BH - .04)], .010, 'alu', 6) for y in (BR + .4, (BR + BF) / 2, BF - .4)]


def boxes(state): zb = floor(state); return [(-1.2, 1.2, FA - 1.2, FA + .8, .9, 2.5), (-BW - .01, BW + .01, BR - .01, BF + .01, zb - .01, zb + BH + .01)]


def truck(m, state):
    zb = floor(state); cab(m); frame(m, state != 'travel'); scissor(m, .95, zb - .10); salon(m, zb, state)


def main():
    textures()
    for s in ('travel', 'loading', 'raised'): C.export(K, 'vehicles/ambulift_' + s, truck, ((False, 0, 350), (True, 350, 4000)), GL, boxes, ('cabs', 'cabf', 'plain', 'boxs', 'boxr'), 'plain', inside, extra=('grey', 'white'), state=s)


if __name__ == '__main__': main()
