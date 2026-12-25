"""Аеродромний автоліфт на ЗІЛ-130 (vehicles/autolift_blue_*, autolift_yellow_*): закритий кузов на ножицях, передній майданчик на напрямних. _up - піднятий, _down - складений.

Вигляд і пропорції - за фото автоліфта АЛ-3 на ЗІЛ-130 збоку та спереду (лише перегляд), масштаб за базою 3,8 м. Кабіна й шасі - make_skp11 і make_apm90, карта нормалей skp11_NML.
Припущення: висота підйому підлоги кузова 2,95 м, переріз важелів, механізм майданчика; у складеному стані майданчик стоїть над кабіною. Без написів і емблем.
Осі: x праворуч, y уперед, z вгору. Запуск: python make_autolift.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

import make_skp11 as Z
from library_paths import object_path, texture_path
from make_apm90 import obox, truck
from make_pm130 import rope
from tileable import noise
from xpobj import Mesh, write_obj8

Z.REG = dict(Z.REG, beam=(1280, 656, 768, 120), plate=(1280, 784, 384, 232), inner=(1672, 784, 376, 232))
uv, rext, revolve, tube, flat, rounded, cap = Z.uv, Z.rext, Z.revolve, Z.tube, Z.flat, Z.rounded, Z.cap
P, YA, YB, XB, HB, ARM = 'kframe', 1.10, 4.68, 1.18, 1.95, 3.04                                # кузов: торці, півширина, висота; довжина важеля
YP, ZL, DW = 4.56, 1.17, .62                                                              # нерухомі шарніри ножиць; півширина переднього прорізу
STATE = {'up': (2.95, 3.24), 'down': (1.36, 2.50)}                                        # низ кузова, настил майданчика


def bx(m, x0, x1, y0, y1, z0, z1, f, r=.005):
    f = flat(f) if isinstance(f, str) else f; x0, x1 = sorted((x0, x1)); rext(m, rounded([(y0, z0), (y1, z0), (y1, z1), (y0, z1)], r, 1) if not Z.LOW else [(y0, z0), (y1, z0), (y1, z1), (y0, z1)], x0, x1, 0 if Z.LOW else min(r, (x1 - x0) * .3), f, 'x', 0 if Z.LOW else 1)


def beam_uv(p, n, c): k = p[1] + p[2]; return uv('beam', .02 + (k % 7.5) / 8, .1 + .8 * ((p[0] * 3 + p[2] * 1.7) % 1 if abs(n[0]) < .5 else .5 + (p[2] - c[2])))


def quad(m, P4, n, f): cap(m, [np.asarray(q, float) for q in P4], n, flat(f) if isinstance(f, str) else f)


def body_uv(z0):
    def f(p, n, c):
        a = np.abs(n); v = (p[2] - z0 + .02) / 2.0
        if a[2] > max(a[0], a[1]): return uv('roof', (p[0] + 1.28) / 2.56, (p[1] + .07) / 5.12) if n[2] > 0 else uv('chassis', .5, .5)
        if a[1] > a[0]: return uv('kfront', (p[0] if n[1] < 0 else -p[0]) / 2.5 + .5, v)
        u = (p[1] - YA + .2) / 5; return uv('kside', u if n[0] < 0 else 1 - u, v)
    return f


def body(m, hi, z0, up):
    f = body_uv(z0); z1 = z0 + HB; zf, zt = z0 + .30, z1 - .12; r = 2 if hi else 1; nr = 3 if hi else 0
    rext(m, rounded([(-XB, z0), (XB, z0), (XB, z1), (-XB, z1)], .03, r + 1), YA, YB, .02, f, 'y', nr, caps=False)
    quad(m, [(-XB + .02, YA, z0 + .02), (XB - .02, YA, z0 + .02), (XB - .02, YA, z1 - .02), (-XB + .02, YA, z1 - .02)], (0, -1, 0), f)
    for a, b, c, d in ((-XB + .02, -DW, z0 + .02, z1 - .02), (DW, XB - .02, z0 + .02, z1 - .02), (-DW, DW, z0 + .02, zf), (-DW, DW, zt, z1 - .02)): quad(m, [(a, YB, c), (b, YB, c), (b, YB, d), (a, YB, d)], (0, 1, 0), f)
    if up:                                                                                  # нутро видно крізь відчинені двері
        I = lambda p, n, c: uv('inner', (p[1] - YA) / 3.7 if abs(n[0]) > .5 or abs(n[2]) > .5 else .2 + p[0] / 4, (p[2] - z0) / 2); X, y0 = XB - .06, YA + .06
        for q, n in (((DW, zf, zt), 1), ((-DW, zf, zt), -1)): x = q[0]; quad(m, [(x, YB, zf), (x, YB - .05, zf), (x, YB - .05, zt), (x, YB, zt)], (-n, 0, 0), P)
        quad(m, [(-DW, YB, zt), (DW, YB, zt), (DW, YB - .05, zt), (-DW, YB - .05, zt)], (0, 0, -1), P); quad(m, [(-X, y0, zf), (X, y0, zf), (X, YB, zf), (-X, YB, zf)], (0, 0, 1), lambda p, n, c: uv('plate', (p[0] + 1.2) / 2.4, (p[1] % 1.6) / 1.6)); quad(m, [(-X, y0, zt), (X, y0, zt), (X, YB - .05, zt), (-X, YB - .05, zt)], (0, 0, -1), I)
        quad(m, [(-X, y0, zf), (X, y0, zf), (X, y0, zt), (-X, y0, zt)], (0, 1, 0), I)
        for s in (-1, 1): quad(m, [(s * X, y0, zf), (s * X, YB - .05, zf), (s * X, YB - .05, zt), (s * X, y0, zt)], (-s, 0, 0), I); quad(m, [(s * DW, YB - .05, zf), (s * X, YB - .05, zf), (s * X, YB - .05, zt), (s * DW, YB - .05, zt)], (0, -1, 0), I)
        if hi:                                                                              # контейнери бортового харчування
            for s in (-1, 1):
                for y in (1.22, 1.98, 2.74): bx(m, s * .50, s * 1.08, y, y + .70, zf, zf + 1.02, 'steel', .02); bx(m, s * .49, s * .502, y + .05, y + .65, zf + .06, zf + .96, 'white', .004); tube(m, (s * .475, y + .12, zf + .62), (s * .475, y + .12, zf + .84), .010, 'black', 6)
    # рами й пояси
    for s in (-1, 1):
        bx(m, s * (XB - .004), s * (XB + .014), YA + .02, YB - .02, z0 + .385, z0 + .43, 'white'); bx(m, s * (XB - .006), s * (XB + .020), YA - .004, YB + .004, z1 - .05, z1 + .006, P); bx(m, s * (XB - .006), s * (XB + .016), YA, YB, z0 - .004, z0 + .05, P)
        bx(m, s * .66, s * .72, YA + .05, YB - .05, z0 - .10, z0 + .005, 'chassis')
        for y in (YA, YB): bx(m, s * (XB - .10), s * (XB - .02), *sorted((y, y + (.03 if y > 3 else -.03))), z1 - .16, z1 - .09, 'amber' if y > 3 else 'red', .008)
        for y in (2.17, 3.30): bx(m, s * .70, s * 1.14, y - .006, y + .006, z0 - .62, z0 + .01, 'rubber', .002); bx(m, s * .70, s * 1.14, y - .02, y + .02, z0 - .03, z0 + .005, 'chassis', .003)   # бризковики коліс висять на кузові
    for y in (1.5, 2.3, 3.1, 3.9, 4.5) if hi else (): bx(m, -XB + .05, XB - .05, y - .03, y + .03, z0 - .035, z0 + .005, 'chassis')
    bx(m, -XB, XB, YB - .002, YB + .016, z1 - .05, z1 + .006, P); bx(m, -XB, XB, YA - .016, YA + .002, z1 - .05, z1 + .006, P)
    # задні двері, драбинка
    for s in (-1, 1):
        rext(m, rounded([(s * .015, zf), (s * .78, zf), (s * .78, zt), (s * .015, zt)][::s], .03, 3 if hi else 1), YA - .020, YA + .004, .006, f, 'y', 1)
        if not hi: continue
        for z in (zf + .22, zf + .78, zt - .22): bx(m, s * .74, s * .86, YA - .036, YA - .012, z - .022, z + .022, P)
        x = s * .085; tube(m, (x, YA - .042, zf - .05), (x, YA - .042, zt + .05), .012, 'steel', 8); bx(m, x - .02, x + .02, YA - .055, YA - .018, zf + .60, zf + .68, 'steel'); tube(m, (x, YA - .055, zf + .64), (x + s * .20, YA - .060, zf + .61), .009, 'steel', 6)
        for z in (zf + .10, zt - .10): bx(m, x - .03, x + .03, YA - .048, YA - .012, z - .02, z + .02, 'chassis')
    for x in (-.98, -.62): rope(m, [(x, YA + .10, z0 + .01), (x, YA - .02, z0 - .02), (x, YA - .05, z0 - .12), (x, YA - .05, z0 - .50)], .012, 'steel', hi, 8)
    for z in (z0 - .18, z0 - .48): bx(m, -.98, -.62, YA - .068, YA - .032, z - .012, z + .012, 'steel')
    for x in (-.98, -.62) if hi else (): rope(m, [(x, YA - .01, z0 + .45), (x, YA - .07, z0 + .48), (x, YA - .07, z0 + 1.0), (x, YA - .01, z0 + 1.03)], .010, 'steel', hi, 6)
    # передні двері: складені пласкі або відчинені назовні
    for s in (-1, 1):
        w = DW - .002; h = [(0, 0), (w, 0), (w, zt - zf), (0, zt - zf)]; a = math.radians(90 if up else 0); H = np.array([s * (DW + .0), YB + .022, 0]); e = np.array([-s * math.cos(a), math.sin(a), 0]); n = np.array([s * math.sin(a), math.cos(a), 0])
        o = lambda u, v, t: H + e * u + n * t + np.array([0, 0, zf + v])
        obox(m, o(w / 2, (zt - zf) / 2, 0), e * w / 2, n * .016, (0, 0, (zt - zf) / 2), lambda p, q, c: uv('kfront', .5 + float(np.dot(p - H, e)) / 2.5 - .2, (p[2] - z0 + .02) / 2.0))
        for t in (1, -1):                                                                   # овальна шибка й рамка
            k = 20 if hi else 8; C = o(w * .48, (zt - zf) * .70, 0); ov = lambda a_, b_, t_: [C + n * t_ * t + e * (a_ * math.cos(2 * math.pi * j / k)) + np.array([0, 0, b_ * np.sign(math.sin(2 * math.pi * j / k)) * abs(math.sin(2 * math.pi * j / k)) ** .5]) for j in range(k)]
            cap(m, ov(.075, .27, .0185), tuple(n * t), flat('chassis')); cap(m, ov(.055, .25, .0205), tuple(n * t), flat('cabglass'))
        for v in (.20, .85, 1.35) if hi else (): tube(m, o(-.004, v - .05, .012), o(-.004, v + .05, .012), .014, 'steel', 8); obox(m, o(.06, v, .020), e * .06, n * .004, (0, 0, .022), 'steel')
        if hi: rope(m, [o(w - .06, .62, .016), o(w - .06, .64, .05), o(w - .06, .80, .05), o(w - .06, .82, .016)], .009, 'steel', hi, 8)


def scissor(m, hi, z0):
    zu = z0 - .07; h = zu - ZL; L = math.sqrt(ARM * ARM - h * h); yr = YP - L; sg = 16 if hi else 6
    for s in (-1, 1):
        bx(m, s * .45, s * .64, 1.0, 4.84, 1.02, 1.105, 'chassis'); bx(m, s * .46, s * .475, 1.35, 4.80, 1.10, 1.15, 'chassis', .002); bx(m, s * .625, s * .64, 1.35, 4.80, 1.10, 1.15, 'chassis', .002)
        for x, (a, b) in ((s * .505, ((YP, ZL), (yr, zu))), (s * .590, ((yr, ZL), (YP, zu)))):
            a, b = np.array(a), np.array(b); t = (b - a) / ARM; n = np.array([-t[1], t[0]]); M = (a + b) / 2; pr = [a - t * .05 - n * .05, a - t * .05 + n * .05, M - t * .35 + n * .095, M + t * .35 + n * .095, b + t * .05 + n * .05, b + t * .05 - n * .05, M + t * .35 - n * .095, M - t * .35 - n * .095]
            rext(m, rounded([tuple(q) for q in pr[::-1]], .018, 2 if hi else 1), x - .030, x + .030, .006 if hi else 0, beam_uv, 'x', 1 if hi else 0)
            for q in (a, M, b): revolve(m, [(.055, -.042), (.055, .042), (.03, .050), (0, .051)], (x, *q), (s, 0, 0), flat('steel'), sg, caps=False, face='out')
            for k in (.22, .34, .66, .78) if hi else (): q = a + (b - a) * k; revolve(m, [(.030, .0301), (.026, .034), (0, .0341)], (x, *q), (s, 0, 0), flat('chassis'), 12, caps=False, face='out')
        for y, z in ((YP, zu), (yr, zu)): bx(m, s * .46, s * .64, y - .05, y + .05, z + .045, z0 + .004, 'chassis')
        bx(m, s * .64, s * .655, YP - .07, YP + .07, 1.04, ZL + .05, 'chassis')
    M = np.array([0, (YP + yr) / 2, (ZL + zu) / 2])
    for y, z in ((YP, ZL), (yr, ZL), (YP, zu), (yr, zu)): tube(m, (-.60, y, z), (.60, y, z), .028, 'chassis', 12 if hi else 5)
    for s in (-1, 1): tube(m, (s * .44, M[1], M[2]), (s * .64, M[1], M[2]), .028, 'chassis', 12 if hi else 5)            # середні пальці окремі, між ними ходять циліндри
    for y in (1.35, 2.2, 3.3, 4.2, 4.78): bx(m, -.64, .64, y - .035, y + .035, 1.0, 1.035, 'chassis')
    # гідроциліндри: від підрамника до поперечки на похилих важелях
    q = np.array([0, *(np.array([yr, ZL]) + (np.array([YP, zu]) - (yr, ZL)) * .64)]); tube(m, (-.60, q[1], q[2]), (.60, q[1], q[2]), .034, 'chassis', 12 if hi else 5)
    for s in (-1, 1):
        o = np.array([s * .26, 1.95 if h < .5 else 2.35, 1.13]); e = q + (s * .26, 0, 0); d = e - o; D = np.linalg.norm(d); d /= D; k = min(1.25, D * .62); bx(m, s * .19, s * .33, o[1] - .06, o[1] + .06, 1.03, 1.17, 'chassis')
        tube(m, o, o + d * k, .062, 'chassis', 16 if hi else 6); tube(m, o + d * (k - .04), o + d * k, .070, 'steel', 16 if hi else 6); tube(m, o + d * k, e, .034, 'chrome', 12 if hi else 5)
        if hi: rope(m, [(s * .26, o[1] + .05, 1.21), (s * .36, o[1] + .30, 1.12), (s * .38, 3.6, 1.06), (s * .30, 4.2, 1.06)], .012, 'black', hi, 8)
    bx(m, -.36, .36, 4.30, 4.70, 1.035, 1.10, 'chassis'); bx(m, -.30, .05, 3.55, 3.95, .80, 1.0, 'tank', .03)


def deck(m, hi, z0, zd):
    """майданчик: напрямні на передній стіні, каретка з косинками, настил, висувна губа, поручні"""
    y0, y1 = YB + .12, 7.30; f = beam_uv
    for s in (-1, 1):
        x = s * .74; bx(m, x - .045, x + .045, YB + .005, YB + .085, z0 - .55, z0 + HB - .02, f); bx(m, x - .02, x + .02, YB + .085, YB + .10, z0 - .53, z0 + HB - .05, 'steel', .003)
        for z in (z0 + .03, z0 + HB - .10): bx(m, x - .07, x + .07, YB, YB + .04, z - .05, z + .05, 'chassis')
        bx(m, x - .06, x + .06, YB + .10, YB + .14, zd - .40, zd + .10, f)
        pr = [(y0, zd - .40), (y0 + .46, zd - .08), (y0 + .46, zd - .03), (y0, zd - .03)]; rext(m, pr, *sorted((x - .012, x + .012)), 0, f, 'x', 0)
        rext(m, rounded([(y0, zd - .13), (y1 - .5, zd - .10), (y1, zd - .05), (y1, zd + .02), (y0, zd + .02)], .006, 1), *sorted((s * .70, s * .78)), .004 if hi else 0, f, 'x', 1 if hi else 0)
    tr = lambda p, n, c: uv('plate', (p[0] + .72) / 2.4, (p[1] % 1.6) / 1.6)
    bx(m, -.72, .72, y0, y1 - .02, zd - .025, zd, lambda p, n, c: tr(p, n, c) if abs(n[2]) > .5 else uv('chassis', .5, .5), .002)
    for y in np.linspace(y0 + .06, y1 - .12, 6) if hi else (y1 - .12,): bx(m, -.71, .71, y - .02, y + .02, zd - .08, zd - .02, 'chassis', .003)
    bx(m, -.66, .66, y1 - .10, y1 + .16, zd - .052, zd - .030, 'steel', .004); tube(m, (-.74, y1 + .045, zd - .03), (.74, y1 + .045, zd - .03), .045, 'rubber', 14 if hi else 5)
    if not up_(z0): bx(m, -.80, .80, YB + .10, YB + .14, zd - .16, zd - .06, f)
    else: bx(m, -.80, .80, YB + .10, YB + .14, zd - .14, zd - .04, f)
    for s in (-1, 1):                                                                       # поручні: дві нитки, передні стояки червоні
        x = s * .74; top = zd + 1.05
        rope(m, [(x, y0 + .06, zd), (x, y0 + .06, top - .12), (x, y0 + .10, top - .02), (x, y0 + .22, top), (x, y1 - .42, top), (x, y1 - .30, top - .02), (x, y1 - .26, top - .12), (x, y1 - .26, zd)], .017, 'white', hi, 8)
        for z in (zd + .36, zd + .70): tube(m, (x, y0 + .06, z), (x, y1 - .26, z), .012, 'white', 8 if hi else 4)
        for y in (y0 + .85, y0 + 1.55): tube(m, (x, y, zd), (x, y, top), .013, 'white', 8 if hi else 4)
        bx(m, x - .022, x + .022, y1 - .16, y1 - .12, zd, zd + .62, 'red'); bx(m, s * .70, s * .715, y0 + .02, y1 - .10, zd, zd + .10, f, .002)


def up_(z0): return z0 > 2


def base(m, hi, up):
    """аутригери, задня відкидна полиця, балка ліхтарів, запобіжна стійка"""
    f = beam_uv
    bx(m, -.97, .97, 1.06, 1.14, 1.10, 1.17, 'chassis')
    for y in (1.36, 4.62):
        bx(m, -.82, .82, y - .045, y + .045, .88 if y < 2 else .90, .99, 'chassis')
        for s in (-1, 1):
            x = s * .86; bx(m, x - .05, x + .05, y - .05, y + .05, .52, 1.03, f); d = 0 if up else .26
            tube(m, (x, y, .06 + d), (x, y, .60), .030, 'chrome', 12 if hi else 5); revolve(m, [(0, .03), (.10, .03), (.10, .045), (.045, .06), (.035, .10)], (x, y, d - .03), (0, 0, 1), flat('chassis'), 18 if hi else 6, caps=False, face='out'); revolve(m, [(0, .03), (.10, .03)], (x, y, d - .03), (0, 0, 1), flat('chassis'), 18 if hi else 6, caps=False, face=-1)
            if hi: rope(m, [(x - s * .03, y, 1.03), (x - s * .05, y, 1.09), (s * .70, y, 1.07), (s * .62, y, 1.0)], .010, 'black', hi, 6)
    for s in (-1, 1):                                                                       # полиця на похилих опорах
        rext(m, [(1.04, .90), (1.04, 1.00), (.30, 1.25), (.24, 1.25), (.30, 1.18)][::-1], *sorted((s * .46, s * .52)), 0, f, 'x', 0); bx(m, s * .46, s * .52, .98, 1.06, .86, 1.04, f)
    bx(m, -.86, .86, .12, .92, 1.25, 1.29, lambda p, n, c: uv('plate', (p[0] + 1) / 2.4, p[1] / 1.6) if abs(n[2]) > .5 else f(p, n, c), .004)
    for s in (-1, 1) if hi else (): bx(m, s * .80, s * .86, .12, .92, 1.21, 1.25, f)


def build(seg, st):
    Z.LOW = seg <= 6; hi = seg > 12; z0, zd = STATE[st]; m = Mesh(); m.glass = Mesh(); truck(m, seg); scissor(m, hi, z0); body(m, hi, z0, st == 'up'); deck(m, hi, z0, zd); base(m, hi, st == 'up'); g = m.glass; del m.glass; Z.LOW = False; return Z.tidy(m), g


PAL = {'blue': {'cab': (66, 132, 168), 'ends': (218, 176, 74), 'roof': (204, 168, 80), 'b': (218, 176, 74), 'rim': (206, 204, 194)}, 'yellow': {'cab': (220, 164, 36), 'ends': (214, 210, 196), 'roof': (200, 198, 188), 'b': (214, 210, 196), 'rim': (206, 204, 194)}}


def paint(v):
    """доповнює атлас make_skp11: червона фарба важелів, рифлений настил, нутро кузова"""
    f = texture_path('autolift_%s.png' % v); a = np.asarray(Image.open(f).convert('RGBA')).astype(float); g = np.random.default_rng(8)
    def reg(k, col, rough=.03):
        x, y, w, h = Z.REG[k]; c = np.ones((h, w, 3)) * col * (1 + noise(g, h, w, 22)[..., None] * rough + noise(g, h, w, 1.5)[..., None] * .025); a[y:y + h, x:x + w, :3] = c; a[y:y + h, x:x + w, 3] = 255; return a[y:y + h, x:x + w, :3]
    def mix(t, k, col): t[:] = t * (1 - k[..., None]) + np.array(col, float) * k[..., None]
    t = reg('beam', (172, 38, 28), .06); h, w = t.shape[:2]; mix(t, np.clip((noise(g, h, w, 1.3) * .6 + noise(g, h, w, 16) * .5 - 1.6) * 2, 0, .85), (96, 58, 40)); mix(t, np.clip(noise(g, h, w, 14) * .25 + .06, 0, .35), (60, 44, 38))
    t = reg('plate', (104, 104, 100), .05); h, w = t.shape[:2]; y, x = np.mgrid[0:h, 0:w]; k = ((x // 10 + y // 10) % 2) * 2 - 1; d = np.abs(((x % 10 - 4.5) + k * (y % 10 - 4.5))) < 1.6; t *= 1 + .28 * (d & (np.hypot(x % 10 - 4.5, y % 10 - 4.5) < 4.2))[..., None]; mix(t, np.clip(noise(g, h, w, 24) * .25 + .15, 0, .5), (84, 70, 54))
    t = reg('inner', (170, 172, 164), .03); h, w = t.shape[:2]; [t.__setitem__((slice(None), slice(q, q + 2)), t[:, q:q + 2] * .72) for q in range(30, w - 4, 62)]; mix(t, np.clip((np.arange(h)[:, None] / h - .7) * 1.6, 0, .5) * np.ones((h, w)), (96, 88, 74))
    Image.fromarray(a.clip(0, 255).astype(np.uint8), 'RGBA').save(f, optimize=True)


def main():
    Z.texture_path = lambda n: texture_path(n.replace('zil130_', 'autolift_'))
    for v in PAL: Z.PAL[v] = PAL[v]; Z.textures(v); paint(v)
    for st in STATE:
        near, far = build(24, st), build(6, st)
        for v in PAL:
            lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 600, near), (600, 4000, far))]
            write_obj8(object_path('vehicles/autolift_%s_%s.obj' % (v, st)), lods, '../../textures/autolift_%s.png' % v, '../../textures/skp11_NML.png')
        print('autolift_*_%s' % st, [sum(len(g.tris) for g in q) for q in (near, far)])


if __name__ == '__main__': main()
