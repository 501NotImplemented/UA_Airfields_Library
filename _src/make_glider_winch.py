"""Планерна лебідка на шасі ЗІЛ-131: vehicles/glider_winch_yellow і glider_winch_blue.

Компонування за фото клубних лебідок Wikimedia Commons (Bamberg-Breitenau airfield, 1962 Daf A 1600 DD, AFK-3): вантажівка, за кабіною двигун,
вища кабіна оператора обличчям назад, два барабани за сіткою, роликові напрямні ззаду. Конкретної клубної машини з України не знайдено,
тож надбудова узагальнена, розміри припущено. Кабіна, передок, рама й колеса - з make_ac40 (ЗІЛ-131).
Осі: x праворуч, y уперед, z вгору; y = 0 задній край машини, трос із парашутиком тягнеться на південь до y = -5.
Запуск: python make_glider_winch.py [тека виводу]"""
import math

import numpy as np

import make_ac40 as C
from asset_kit import face, sheet, wall
from library_paths import object_path
from make_atz import box_uv
from xpobj import Mesh, write_obj8

A, Z = C.A, C.Z; Z.REG, Z.W, Z.H = A.REG, A.W, A.H                                          # asset_kit підміняє атлас на свій
uv, grid, cap, rext, revolve, tube, boxr, flat, rounded, sweep, obox, cable = Z.uv, Z.grid, Z.cap, Z.rext, Z.revolve, Z.tube, Z.boxr, Z.flat, Z.rounded, Z.sweep, A.obox, A.cable
PT = 'bodytop'; YR, ZR = (.10, 3.32), (1.20, 2.30)
PAL = {'yellow': {'cab': (222, 168, 30), 'body': (222, 168, 30), 'rim': (40, 42, 44), 'bumper': (44, 46, 46), 'ink': (30, 30, 30), 'wear': .8},
       'blue': {'cab': (52, 100, 148), 'body': (206, 204, 194), 'rim': (40, 42, 44), 'bumper': (206, 206, 200), 'ink': (30, 30, 30), 'wear': .8}}
DRUMS = (-.52, .52); YD, ZD, RD = .98, 1.80, .54                                             # барабани


def deck(m, hi):
    for s in (-1, 1): boxr(m, s * .42 - .045, s * .42 + .045, .16, 4.05, 1.00, 1.16, 'chassis', .01)
    for y in (.22, 1.2, 2.0, 3.0, 3.95): boxr(m, -1.06, 1.06, y - .035, y + .035, 1.10, 1.17, 'chassis', .006)
    boxr(m, -1.10, 1.10, .12, 4.06, 1.165, 1.215, PT, .008); wall(m, (-1.09, .13, 1.217), (1, 0, 0), 2.18, 3.92, 'plate', (.545, .56), dv=(0, 1, 0))
    for s in (-1, 1):
        boxr(m, s * .50, s * 1.04, 3.42, 4.0, .62, 1.10, 'chassis', .02)                      # ящики інструменту
        for y in (3.56, 3.86): boxr(m, s * 1.035, s * 1.055, y - .02, y + .02, .82, .92, 'steel', .004)
        boxr(m, s * .70, s * 1.10, .62, .645, .40, 1.168, 'black', .003); boxr(m, s * .70, s * 1.10, .10, .125, .98, 1.14, 'chassis', .006)      # бризковик, ліхтарна панель
        for x, nm in ((1.02, 'amber'), (.90, 'red')): revolve(m, [(.056, -.004), (.056, .02), (.050, .022)], (s * x, .10, 1.06), (0, -1, 0), flat('black'), 16 if hi else 5, caps=False); revolve(m, [(.050, .018), (.036, .034), (.0, .040)], (s * x, .10, 1.06), (0, -1, 0), flat(nm), 16 if hi else 5, caps=False)
        boxr(m, s * .94 - .06, s * .94 + .06, .24, .38, .62, 1.168, 'chassis', .008); tube(m, (s * .94, .32, .05), (s * .94, .32, .70), .038, 'chrome', 14 if hi else 4); revolve(m, [(0, 0), (.14, 0), (.14, .02), (.05, .05)], (s * .94, .32, .0), (0, 0, 1), flat('steel'), 20 if hi else 6, caps=False)      # опори
        for y0 in (A.AXF - .74, A.AXF + .38):                                                 # клини під передніми колесами
            f = y0 < A.AXF; a, b = (y0, y0 + .30) if f else (y0 + .36, y0 + .06); x0, x1 = sorted((s * .78, s * 1.04)); U = [uv('yellow', .5, .5)] * 4
            face(m, [(x0, a, 0), (x1, a, 0), (x1, b, .22), (x0, b, .22)], (0, a - b, .4), U); face(m, [(x0, b, 0), (x1, b, 0), (x1, b, .22), (x0, b, .22)], (0, b - a, 0), U)
            for x, n in ((x0, -1), (x1, 1)): face(m, [(x, a, 0), (x, b, 0), (x, b, .22)], (n, 0, 0), U)


def engine(m, hi):
    """двигун лебідки в капоті з жалюзі, радіатором і вихлопом"""
    W, y0, y1 = 1.02, 3.02, 4.02; rext(m, rounded([(-W, 1.22), (W, 1.22), (W, 2.02), (W - .12, 2.22), (-W + .12, 2.22), (-W, 2.02)], .05, 3 if hi else 1), y0, y1, .025, box_uv, 'y', 3 if hi else 1)
    for s in (-1, 1):
        rext(m, rounded([(y0 + .06, 1.30), (y1 - .06, 1.30), (y1 - .06, 1.95), (y0 + .06, 1.95)], .02, 2 if hi else 1), *sorted((s * (W - .01), s * (W + .012))), .005, box_uv, 'x', 1)
        boxr(m, s * (W + .012), s * (W + .016), y0 + .16, y1 - .16, 1.42, 1.86, 'dark', .001)
        for k in range(11 if hi else 0): obox(m, (s * (W + .022), (y0 + y1) / 2, 1.44 + k * .04), (s * .012, 0, -.008), (0, .33, 0), (s * .002, 0, .012), PT)
        for y in (y0 + .09, y1 - .09): boxr(m, s * (W + .010), s * (W + .032), y - .015, y + .015, 1.58, 1.70, 'chrome', .006)
    tube(m, (.70, 3.60, 2.18), (.70, 3.60, 2.42), .045, 'chassis', 14 if hi else 4); revolve(m, [(.04, 0), (.085, .03), (.085, .48), (.04, .51)], (.70, 3.60, 2.36), (0, 0, 1), flat('steel'), 20 if hi else 6, caps=False)
    tube(m, (.70, 3.60, 2.85), (.70, 3.60, 2.98), .035, 'chassis', 12 if hi else 4); tube(m, (.70, 3.60, 2.97), (.70, 3.50, 3.06), .035, 'chassis', 12 if hi else 4)
    revolve(m, [(.0, 0), (.09, 0), (.09, .03), (.16, .05), (.16, .14), (.10, .18), (0, .19)], (-.45, 3.5, 2.21), (0, 0, 1), flat('black'), 20 if hi else 6, caps=False)
    # гідробак, редуктор і карданний вал праворуч від кабіни
    boxr(m, .42, .98, 2.30, 2.92, 1.22, 1.72, 'chassis', .03); revolve(m, [(.06, 0), (.06, .04), (0, .05)], (.70, 2.72, 1.72), (0, 0, 1), flat('steel'), 14 if hi else 5, caps=False)
    for y in (2.42, 2.80): boxr(m, .40, 1.0, y - .02, y + .02, 1.21, 1.735, 'steel', .003)
    boxr(m, -.16, .16, 1.64, 1.98, 1.22, 1.96, 'chassis', .04); tube(m, (0, 1.66, ZD), (0, 1.42, ZD), .07, 'steel', 14 if hi else 4); tube(m, (0, 1.96, 1.55), (0, 2.1, 1.40), .04, 'steel', 10 if hi else 4)


def operator(m, hi):
    """кабіна оператора: каркас, нижні щити, скло, сидіння, пульт"""
    x0, x1, y0, y1, z0, zs, zt = -1.04, .26, 2.08, 2.96, 1.22, 1.98, 2.92; R = 2 if hi else 1
    rext(m, rounded([(x0, z0), (x1, z0), (x1, zs), (x0, zs)], .02, R), y0, y0 + .03, .004, box_uv, 'y', 1); rext(m, rounded([(x0, z0), (x1, z0), (x1, zt), (x0, zt)], .02, R), y1 - .03, y1, .004, box_uv, 'y', 1)
    for x, a, b in ((x0, y0, y0 + .34), (x0, y0 + .78, y1), (x1 - .03, y0, y1)): rext(m, rounded([(a, z0), (b, z0), (b, zs), (a, zs)], .02, R), x, x + .03, .004, box_uv, 'x', 1)
    tube(m, (x0 + .015, y0 + .34, z0 + .72), (x0 + .015, y0 + .78, z0 + .72), .008, 'steel', 6)                       # проріз входу з ланцюжком над драбиною
    for x in (x0 + .03, x1 - .03):
        for y in (y0 + .03, y1 - .05): boxr(m, x - .03, x + .03, y - .03, y + .03, zs - .02, zt, PT, .008)
        boxr(m, x - .03, x + .03, y0, y1, zt - .06, zt, PT, .006); [boxr(m, x - .034, x + .034, a, b, zs - .02, zs + .022, 'black', .006) for a, b in (((y0 + .003, y0 + .34), (y0 + .78, y1 - .003)) if x < 0 else ((y0 + .003, y1 - .003),))]
    for z in (zs, zt - .04): boxr(m, x0 + .002, x1 - .002, y0 - .004, y0 + .058, z - .02, z + .04, PT, .006)
    boxr(m, -.42, -.38, y0 + .005, y0 + .05, zs, zt, PT, .005); rext(m, rounded([(x0 - .06, zt), (x1 + .06, zt), (x1 + .02, zt + .06), (x0 - .02, zt + .06)], .015, R), y0 - .16, y1 + .03, .015, box_uv, 'y', 2 if hi else 1)
    g = flat('glass'); q = lambda P, n: (face(m.glass, P, n, [g(0, 0, 0)] * 4), face(m.glass, P, -np.asarray(n, float), [g(0, 0, 0)] * 4) if hi else None)
    q([(x0 + .05, y0 + .03, zs), (x1 - .05, y0 + .03, zs), (x1 - .05, y0 + .03, zt - .05), (x0 + .05, y0 + .03, zt - .05)], (0, -1, 0))
    for x, s in ((x0 + .03, -1), (x1 - .03, 1)): q([(x, y0 + .05, zs), (x, y1 - .06, zs), (x, y1 - .06, zt - .05), (x, y0 + .05, zt - .05)], (s, 0, 0))
    rext(m, rounded([(-.68, 1.60), (-.20, 1.60), (-.20, 1.72), (-.68, 1.72)], .04, R), 2.40, 2.84, .03, flat('seat'), 'y', R); rext(m, rounded([(-.66, 1.70), (-.22, 1.70), (-.22, 2.34), (-.66, 2.34)], .05, R), 2.80, 2.89, .03, flat('seat'), 'y', R); boxr(m, -.52, -.36, 2.54, 2.70, 1.22, 1.60, 'chassis', .01)
    obox(m, (-.40, 2.20, 1.94), (.50, 0, 0), (0, .09, .05), (0, -.03, .05), 'black')
    for k in range(5 if hi else 0): x = -.74 + k * .17; revolve(m, [(.045, 0), (.045, .012), (0, .012)], (x, 2.235, 1.985), (0, .5, .87), flat('white'), 14, caps=False)
    for x in (-.72, -.60, -.22): tube(m, (x, 2.30, 1.90), (x, 2.36, 2.14), .012, 'steel', 8 if hi else 4); revolve(m, [(0, -.03), (.028, -.015), (.028, .015), (0, .03)], (x, 2.365, 2.16), (0, 0, 1), flat('red'), 12 if hi else 5, caps=False)
    for s, y in ((-1, y0 + .35), (-1, y0 + .75)): tube(m, (x0 - .08, y, .78), (x0 - .08, y, 2.25), .014, 'steel', 8 if hi else 4)
    for z in (.82, 1.06, 1.30, 1.55, 1.80): tube(m, (x0 - .08, y0 + .35, z), (x0 - .08, y0 + .75, z), .012, 'steel', 8 if hi else 4)
    for y in (y0 + .35, y0 + .75): tube(m, (x0 - .08, y, 1.85), (x0 + .01, y, 1.85), .012, 'steel', 6)
    n = 20 if hi else 6; revolve(m, [(.07, 0), (.07, .04), (.06, .045)], (-.85, 2.75, zt + .06), (0, 0, 1), flat('black'), n, caps=False); revolve(m, [(.058, .04), (.062, .06), (.056, .15), (.03, .18), (0, .185)], (-.85, 2.75, zt + .06), (0, 0, 1), flat('amber'), n, caps=False)
    tube(m, (.10, 2.80, zt + .05), (.14, 2.84, zt + 1.05), .006, 'black', 6); tube(m, (-.42, y0 - .02, zt + .02), (-.42, y0 - .10, zt + .10), .012, 'steel', 6); revolve(m, [(0, -.06), (.08, -.05), (.095, .02), (.085, .03), (0, .035)], (-.42, y0 - .12, zt + .12), (0, -1, -.35), flat('lens_w'), 20 if hi else 6, caps=False)


def drums(m, hi):
    """два барабани на спільній осі, стрічкові гальма, сітчаста огорожа"""
    sg = 44 if hi else 12; tube(m, (-.95, YD, ZD), (.95, YD, ZD), .05, 'steel', 16 if hi else 4)
    for x in DRUMS:
        revolve(m, [(.10, -.19), (RD - .02, -.19), (RD, -.185), (RD, -.165), (RD - .02, -.16), (.40, -.155)], (x, YD, ZD), (1, 0, 0), flat('white'), sg, caps=False, face='out'); revolve(m, [(.40, .155), (RD - .02, .16), (RD, .165), (RD, .185), (RD - .02, .19), (.10, .19)], (x, YD, ZD), (1, 0, 0), flat('white'), sg, caps=False, face='out')
        prof = [(.41 + (.008 if k % 2 else 0), -.155 + .31 * k / 10) for k in range(11)] if hi else [(.415, -.155), (.415, .155)]; revolve(m, prof, (x, YD, ZD), (1, 0, 0), flat('cable'), sg, caps=False, face='out')
        for s in (-1, 1):
            for k in range(6 if hi else 0): a = k * math.pi / 3 + .3; revolve(m, [(.085, 0), (0, .0005)], (x + s * .1915, YD + .29 * math.cos(a), ZD + .29 * math.sin(a)), (s, 0, 0), flat('dark'), 14, caps=False)
            for k in range(3 if hi else 0): a = k * 2 * math.pi / 3; face(m, [(x + s * .1925, YD + r * math.cos(b), ZD + r * math.sin(b)) for r, b in ((RD - .12, a), (RD - .03, a), (RD - .03, a + .35), (RD - .12, a + .35))], (s, 0, 0), [uv('red', .5, .5)] * 4)
            revolve(m, [(0, 0), (.14, 0), (.14, .05), (.07, .07), (0, .07)], (x + s * .19, YD, ZD), (s, 0, 0), flat('chassis'), 18 if hi else 5, caps=False)
        boxr(m, x - .10, x + .10, YD + .50, YD + .60, 1.22, 2.10, 'chassis', .012)            # стояк гальма
    for x in (-.90, 0, .90): boxr(m, x - .045, x + .045, YD - .12, YD + .12, 1.22, ZD + .12, 'chassis', .012); boxr(m, x - .07, x + .07, YD - .20, YD + .20, 1.22, 1.25, 'steel', .004)
    X, y0, y1, z0, z1 = 1.04, .34, 1.60, 1.22, 2.46; r = 10 if hi else 4                     # огорожа
    for x in (-X, X):
        P = [(x, y0, z0), (x, y0, z1 - .22), (x, y0 + .22, z1), (x, y1, z1), (x, y1, z0)]
        for a, b in zip(P, P[1:]): tube(m, a, b, .022, PT, r)
    for y, z in ((y0, z1 - .22), (y0 + .22, z1), (y1, z1)): tube(m, (-X, y, z), (X, y, z), .022, PT, r)
    tube(m, (0, y0 + .22, z1), (0, y1, z1), .018, PT, r)
    if hi:
        for s in (-1, 1):
            for k in range(1, 12): y = y0 + (y1 - y0) * k / 12; tube(m, (s * X, y, z0), (s * X, y, z1 - max(0, y0 + .22 - y)), .0035, 'steel', 4, caps=False)
            for k in range(1, 12): z = z0 + (z1 - z0) * k / 12; tube(m, (s * X, y0 + max(0, z - z1 + .22), z), (s * X, y1, z), .0035, 'steel', 4, caps=False)
        for k in range(1, 20): x = -X + 2 * X * k / 20; tube(m, (x, y0 + .22, z1), (x, y1, z1), .0035, 'steel', 4, caps=False); tube(m, (x, y0, z1 - .22), (x, y0 + .22, z1), .0035, 'steel', 4, caps=False)
        for k in range(1, 10): y = y0 + .22 + (y1 - y0 - .22) * k / 10; tube(m, (-X, y, z1), (X, y, z1), .0035, 'steel', 4, caps=False)


def guides(m, hi):
    """роликові напрямні з гільйотиною, трос і парашутик на траві"""
    sg = 18 if hi else 6; rg = np.random.default_rng(3)
    for k, x in enumerate(DRUMS):
        for s in (-1, 1): boxr(m, x + s * .17 - .012, x + s * .17 + .012, .10, .34, 1.22, 2.02, PT, .005); boxr(m, x + s * .17 - .03, x + s * .17 + .03, .08, .38, 1.215, 1.24, 'steel', .003)
        boxr(m, x - .18, x + .18, .14, .30, 2.0, 2.10, PT, .008); revolve(m, [(0, 0), (.05, 0), (.05, .20), (0, .21)], (x, .22, 2.10), (0, 0, 1), flat('red'), sg, caps=False); tube(m, (x, .22, 1.88), (x, .22, 2.0), .02, 'chrome', 10 if hi else 4); boxr(m, x - .12, x + .12, .205, .235, 1.80, 1.89, 'steel', .004)      # гільйотина
        for z in (1.52, 1.68): revolve(m, [(.0, -.155), (.045, -.155), (.035, 0), (.045, .155), (.0, .155)], (x, .17, z), (1, 0, 0), flat('chrome'), sg, caps=False)
        for q in (-.07, .07): revolve(m, [(.0, -.36), (.016, -.36), (.016, -.145), (.032, -.14), (.032, .14), (.016, .145), (.016, .41), (.0, .41)], (x + q, .29, 1.60), (0, 0, 1), flat('steel'), sg, caps=False)
        e = x * 1.5; P = [(x, YD - .12, ZD - .40), (x, .29, 1.60), (x, .17, 1.60), (x, -.6, 1.02), (x * 1.1, -1.6, .42), (x * 1.2, -2.6, .10), (e * .9, -3.2, .025), (e, -3.9 - k * .5, .018)]; cable(m, P, .009, 8 if hi else 3)
        y = -4.55 - k * .5; n = 24 if hi else 10; h = rg.uniform(.5, 1.3, n); G = [[(e + r * 1.0 * math.cos(a) * (1 + .12 * math.sin(a * 5 + k)), y + r * .72 * math.sin(a) * (1 + .10 * math.sin(a * 4)), .02 + H * h[j] * .16) for j, a in enumerate(np.linspace(0, 2 * math.pi, n, endpoint=False))] for r, H in ((.58, 0), (.54, .55), (.40, 1.0), (.25, .55), (.12, .9), (.01, .75))]
        grid(m, G, lambda p, nn, c, e=e, y=y: uv('red' if int((math.atan2(c[1] - y, c[0] - e) + math.pi) / math.pi * 4) % 2 else 'white', .5, .5), centre=np.array([e, y, -3.]), close_j=True)
        for q in (-.35, -.12, .12, .35): tube(m, (e, -3.9 - k * .5, .02), (e + q, y + .30, .05), .004, 'white', 4, caps=False)
        tube(m, (e, -3.85 - k * .5, .03), (e, -3.55 - k * .5, .03), .02, 'steel', 8 if hi else 4)


def fenders(m, hi):
    for s in (-1, 1):
        x = s * .905; path = [(x, y, z) for y, z in ((3.40, .86), (3.32, 1.04), (3.24, 1.12), (3.0, 1.145), (.95, 1.145), (.74, 1.12), (.64, 1.06))]; sweep(m, path, [(-.20, -.008), (.20, -.008), (.20, .008), (-.20, .008)], flat(PT), closed=True)
    boxr(m, -1.10, 1.10, .06, .12, 1.06, 1.21, 'red', .004)
    for k in range(5): a = -1.0 + k * .44; boxr(m, a, a + .22, .052, .062, 1.075, 1.195, 'white', .002)


def marks(d, rel, P):
    def rect(name, col): x, y, w, h = A.REG[name]; d.rectangle([x, y, x + w - 1, y + h - 1], fill=col)
    for n, col in (('bumper', P['bumper']), ('blue', (24, 60, 190)), ('plate', (112, 114, 112))): rect(n, col)
    x, y, w, h = A.REG['plate']
    for i in range(0, w, 8):
        for j in range(0, h, 8): q = 2 if (i + j) // 8 % 2 else -2; d.line([(x + i + 2, y + j + 4 - q), (x + i + 6, y + j + 4 + q)], fill=(150, 152, 150), width=1)


def build(seg):
    Z.LOW = seg <= 6; hi = seg > 12; m = Mesh(); m.glass = Mesh()
    for y in (A.AXF, A.AXM, A.AXR):
        for s in (-1, 1): A.wheel(m, s * A.TR, y, A.R, s, 32 if hi else seg)
    C.chassis(m, seg, tank=False); C.front(m, seg); C.cab(m, seg, crew=False)
    for f in (deck, fenders, engine, operator, drums, guides): f(m, hi)
    g = m.glass; del m.glass; Z.LOW = False; return m, g


if __name__ == '__main__':
    for v in PAL: A.textures(v, 'glider_winch', PAL, marks, YR, ZR, C.CAB0)
    near, far = build(24), build(6)
    for v in PAL:
        write_obj8(object_path('vehicles/glider_winch_%s.obj' % v), [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 200, near), (200, 1800, far))], '../../textures/glider_winch_%s.png' % v, '../../textures/glider_winch_NML.png'); print('glider_winch_%s' % v, *(sum(len(p.tris) for p in q) for q in (near, far)))
