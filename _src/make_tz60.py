"""Великий аеродромний паливозаправник ТЗ-60: сідловий тягач МАЗ-537 з тривісним напівпричепом-цистерною на 60 м³ (vehicles/tz60_*).

Джерела: габарити автопоїзда 23,5 x 3,135 x 3,97 м і будова цистерни (aviaros.narod.ru/tz-60.htm); осі напівпричепа, злам днища й початок насосного відсіку
знято з чорно-білого фото збоку за перспективою і базою тягача (kolesa.ru, похибка до 0,3 м); форма - ще за фото з МАЗ-537 (pinterest) і МАЗ-7410. Усе лише для перегляду.
Припущення: задня стінка, низ напівпричепа й опори узагальнені (фото ззаду не знайдено), вміст насосного відсіку не показано. Тягач - make_maz537 без баластної платформи.
tz60_khaki - військовий, tz60_orange - цивільний помаранчевий. Написи українські, без номерів і емблем.
Осі: x праворуч, y вперед, z вгору; початок координат на землі посередині між другим і третім мостами тягача. Запуск: python make_tz60.py [тека виводу]
Скло кабіни справжнє, прозоре, із салоном (cab_glass.py); форма й місце шибок - за фото, крісла й панель приладів приблизні. Після генератора: headlamps.py."""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import make_maz537 as M
from asset_kit import Kit, face, turn
from make_stand_equipment import box, pipe

A, Z, V = M.A, M.Z, np.array
REG = {**M.REG, 'sideR': (2048, 0, 2048, 560), 'sideL': (2048, 560, 2048, 560), 'mid': (2048, 1120, 1140, 560), 'cabin': (3188, 1120, 908, 560), 'tface': (2048, 1680, 720, 368), 'trear': (2768, 1680, 720, 368)}
PAL = {'khaki': ((92, 98, 60), (224, 224, 214)), 'orange': ((214, 120, 42), (120, 24, 20))}
YF, YM, YC, YR = -.93, -9.20, -14.40, -18.60                                                 # передній край цистерни, стик ділянок текстури, початок відсіку, задня стінка
HX, WC, ZS, ZE, EC, DR = 1.545, 1.5675, 2.45, 1.31, 3.2, 1.05                                # півширина цистерни й відсіку; відсік: верх прямого борту, висота дуги, показник, довжина задньої дуги
AXT, RT, TW = (-10.80, -12.25, -13.70), .575, .145                                           # осі, радіус і півширина шини напівпричепа
DUAL = (.985, 1.325)


def zb(y): return float(np.interp(y, [-5.12, -5.02, -4.90, -4.74, -4.60, -4.52, -4.46], [1.65, 1.67, 1.76, 1.97, 2.20, 2.31, 2.34]))
def zt(y): return 3.74
def ex(y): return float(np.interp(y, [-5.1, -4.5], [2.75, 2.25]))
def prof(y): a, b = zb(y), zt(y); return (a + b) / 2, (b - a) / 2, ex(y)
def pt(y, t): zc, h, e = prof(y); c, s = max(math.cos(t), 0), math.sin(t); return HX * c ** (2 / e), zc + h * math.copysign(abs(s) ** (2 / e), s)
def ptn(y, t, d):
    """точка перерізу, зсунута на d уздовж справжньої нормалі"""
    x, z = pt(y, t); zc, h, e = prof(y); q = (z - zc) / h; n = V((max(x / HX, 0) ** (e - 1) / HX, math.copysign(abs(q) ** (e - 1), q) / h)); n /= np.linalg.norm(n); return x + d * n[0], z + d * n[1]
def x_at(y, z): zc, h, e = prof(y); return HX * max(1 - min(abs(z - zc) / h, 1) ** e, 0) ** (1 / e)
def vt(p): zc, h, e = prof(p[1]); q = (p[2] - zc) / h; return .5 + math.atan2(math.copysign(min(abs(q), 1) ** (e / 2), q), min(abs(p[0]) / HX, 1) ** (e / 2)) / math.pi


def f_tank(p, n, c):
    if c[1] < YM: return Z.uv('mid', (p[1] - YC) / (YM - YC), vt(p))
    u = (p[1] - YM) / (YF - YM); return Z.uv('sideR', u, vt(p)) if c[0] > 0 else Z.uv('sideL', 1 - u, vt(p))


def zlow(y): return float(np.interp(y, [YR, YR + .05, -17.35, -17.15, YC], [1.16, 1.13, .75, .72, .72]))
def xc(z): return WC if z <= ZS else WC * max(1 - ((z - ZS) / ZE) ** EC, 0) ** (1 / EC)
def zr(y): d = min(max(y - YR, 0) / DR, 1); return ZS + ZE * (1 - (1 - d) ** 2) ** .5
_f = np.linspace(0, math.pi / 2, 400); _x, _z = WC * np.maximum(np.cos(_f), 0) ** (2 / EC), ZE * np.sin(_f) ** (2 / EC); _s = np.r_[0, np.cumsum(np.hypot(np.diff(_x), np.diff(_z)))]; _s /= _s[-1]
def arc_v(x, z): return float(np.interp(math.atan2(max((z - ZS) / ZE, 0) ** (EC / 2), max(abs(x) / WC, 1e-9) ** (EC / 2)), _f, _s))        # частка довжини дуги даху
def f_cabin(p, n, c): return Z.uv('cabin', (p[1] - YR) / (YC - YR), (p[2] - .70) / 1.75 * .43 if p[2] <= ZS else .43 + .57 * arc_v(p[0], p[2]))
def yz(z): return YR + DR * (1 - max(1 - ((z - ZS) / ZE) ** 2, 0) ** .5)
def f_rear(p, n, c): return Z.uv('trear', (p[0] + WC) / (2 * WC), (p[2] - 1.1) / 2.7)
def out(p, n): return n if np.dot(n, (p[0], 0, p[2] - 2.6)) >= 0 else -n


def tank(m):
    hi = not Z.LOW; N = 26 if hi else 8; ts = [-math.pi / 2 + math.pi * k / N for k in range(N + 1)]
    ts = [math.copysign(abs(t / (math.pi / 2)) ** 1.0, t) * math.pi / 2 for t in ts]; ys = [YC - .04, -13, -11, YM, -8, -7, -6, -5.12, -5.02, -4.90, -4.82, -4.74, -4.67, -4.60, -4.52, -4.46, -3.5, -2.5, -1.6, YF] if hi else [YC - .04, YM, -5.12, -4.74, -4.46, YF]
    for s in (-1, 1): Z.grid(m, [[V([s * pt(y, t)[0], y, pt(y, t)[1]]) for t in ts] for y in ys], f_tank, nfix=out)
    ring = [pt(YF, t) for t in ts]; ring += [(-x, z) for x, z in reversed(ring[1:-1])]; zc = prof(YF)[0]
    K = ((1, 0), (.995, .020), (.98, .040), (.95, .062), (.82, .115), (.6, .165), (.3, .20), (0, .21)) if hi else ((1, 0), (.95, .06), (.6, .165), (0, .21))
    Z.grid(m, [[V([x * k, YF + d, zc + (z - zc) * k]) for x, z in ring] for k, d in K], lambda p, n, c: Z.uv('tface', (p[0] + HX) / (2 * HX), (p[2] - 2.3) / 1.48), close_j=True, nfix=lambda p, n: n if np.dot(n, (p[0] * .3, 1, (p[2] - zc) * .3)) >= 0 else -n)
    for y in (-1.06, -6.7, -9.9, -12.6) if hi else ():                                 # бандажі на зварних стиках
        for s in (-1, 1): Z.grid(m, [[V([s * ptn(y, t, d)[0], y + a, ptn(y, t, d)[1]]) for t in ts] for a, d in ((-.035, -.002), (-.028, .010), (.028, .010), (.035, -.002))], f_tank, nfix=out)


def cabin(m):
    """насосний відсік: прямі борти, дах дугою, спадає до задньої стінки"""
    hi = not Z.LOW; nf = 16 if hi else 5; arc = [YR + DR * (1 - math.cos(a)) for a in np.linspace(0, math.pi / 2, 12 if hi else 4)]; ys = sorted({round(y, 4) for y in arc + [-17.35, -17.15, -16, YC]})
    def rim(f): c, s = max(math.cos(f), 0), max(math.sin(f), 0); return WC * c ** (2 / EC), ZS + ZE * s ** (2 / EC)
    for s in (-1, 1):
        G = []
        for y in ys: fm = math.asin(min((zr(y) - ZS) / ZE, 1) ** (EC / 2)); lo = zlow(y); G.append([V([s * WC, y, lo + (ZS - lo) * t]) for t in (0, .5, 1)] + [V([s * x, y, z]) for x, z in (rim(min(fm, math.pi / 2 * k / nf)) for k in range(1, nf + 1))])
        Z.grid(m, G, f_cabin, nfix=lambda p, n, s=s: V([s * (abs(p[0]) / WC) ** (EC - 1) / WC, 0, (max(p[2] - ZS, 0) / ZE) ** (EC - 1) / ZE]))
        e = [(s * WC, YR, z) for z in (1.16, 1.8, ZS)] + [(s * x, yz(z), z) for x, z in (rim(a) for a in np.linspace(.06, math.pi / 2, 24 if hi else 6))]
        pipe(m, e, .020, 'pnt', 8, bend=0); pipe(m, [(s * (WC - .01), y, zlow(y)) for y in ys], .018, 'pnt', 8, bend=0)
    rows = [(WC, YR, z) for z in (1.16, 1.8, ZS)] + [(x, yz(z), z) for x, z in (rim(a) for a in np.linspace(0, math.pi / 2 - .02, 20 if hi else 6)[1:])]
    Z.grid(m, [[V([w * t, y, z]) for t in np.linspace(-1, 1, 13 if hi else 5)] for w, y, z in rows], f_rear, nfix=lambda p, n: n if np.dot(n, (0, -1, .6)) >= 0 else -n)
    o = [(WC, zlow(YC)), (WC, ZS)] + [rim(math.pi / 2 * k / nf) for k in range(1, nf + 1)]; o += [(-x, z) for x, z in reversed(o[:-1])]; Z.cap(m, [V([x, YC, z]) for x, z in o], (0, 1, 0), Z.flat('pnt')); pipe(m, [(x, YC, z) for x, z in o], .016, 'pnt', 8, bend=0)
    Z.grid(m, [[V([x, y, zlow(y) + .015]) for x in (-WC + .01, WC - .01)] for y in ys], Z.flat('under'), nfix=lambda p, n: n if n[2] < 0 else -n)
    for s in (-1, 1):                                                                        # дверцята з поземними ребрами, ручки, петлі
        for a, b in ((-18.35, -16.70), (-16.55, -14.70)):
            Z.rext(m, Z.rounded([(a, 1.24), (b, 1.24), (b, 2.20), (a, 2.20)], .04, 3 if hi else 1), *sorted((s * (WC - .01), s * (WC + .014))), .005, f_cabin, 'x', 1)
            for z in (1.36, 1.53, 1.70, 1.87) if hi else (): box(m, s * (WC + .008), s * (WC + .030), a + .08, b - .08, z - .016, z + .016, 'pnt', .008)
            for y in (a + .25, b - .25) if hi else (): box(m, s * (WC + .010), s * (WC + .018), y - .05, y + .05, 1.99, 2.12, 'dark', .003); pipe(m, [(s * (WC + .012), y, 2.01), (s * (WC + .040), y, 2.02), (s * (WC + .040), y, 2.09), (s * (WC + .012), y, 2.10)], .008, 'steelk', 8, bend=.01)
            for k in range(4) if hi else (): y = a + .18 + k * (b - a - .36) / 3; pipe(m, [(s * (WC + .012), y - .05, 2.215), (s * (WC + .012), y + .05, 2.215)], .013, 'under', 8)
        for z in (.82, .95, 1.08) if hi else (): box(m, s * (WC - .004), s * (WC + .016), -17.0, YC - .08, z - .014, z + .014, 'pnt', .006)
        for y, r in ((-15.0, .075), (-15.35, .075), (-16.0, .055)): turn(m, [(r * 1.2, -.01), (r * 1.2, .010), (r, .014), (r, .028), (r * .9, .034), (0, .034)], 'pnt', (s * WC, y, 1.00), (s, 0, 0), 22)
        turn(m, [(.035, 0), (.035, .02), (.02, .03), (0, .032)], 'lred', (s * WC, -17.9, 1.62), (s, 0, 0), 14)
    for s in (-1, 1):                                                                        # задні двостулкові двері, ліхтарі, відбійник
        Z.rext(m, Z.rounded([(s * .02, 1.30), (s * 1.12, 1.30), (s * 1.12, 2.40), (s * .02, 2.40)], .04, 3 if hi else 1), YR - .016, YR + .01, .005, f_rear, 'y', 1)
        for z in (1.46, 1.66, 1.86, 2.06, 2.26) if hi else (): box(m, s * .10, s * 1.04, YR - .032, YR - .008, z - .015, z + .015, 'pnt', .008)
        for z in (1.5, 2.2) if hi else (): pipe(m, [(s * 1.135, YR - .010, z - .06), (s * 1.135, YR - .010, z + .06)], .015, 'under', 8)
        for x, c in ((1.40, 'amber'), (1.26, 'lred')): A.lamp(m, (s * x, YR - .004, 1.40), (0, -1, 0), .055, c, 'black', .02)
        box(m, s * .55, s * .66, YR + .05, YR + .9, .86, 1.00, 'under', .01); pipe(m, [(s * .60, YR + .08, .98), (s * .60, YR + .30, 1.25)], .03, 'under', 8)
    box(m, -1.35, 1.35, YR - .03, YR + .07, .84, .98, 'bump', .012); box(m, -.04, .04, YR - .045, YR - .015, 1.80, 1.96, 'steelk', .006)


def roof(m):
    """настил між двома поручнями, люки, клапани, драбина на передньому днищі"""
    hi = not Z.LOW; W = .60; zd = 3.745; y0, y1 = -12.35, -1.10; zs = zt(0) - .01
    for s in (-1, 1):
        zx = lambda x: prof(-8)[0] + prof(-8)[1] * (1 - (x / HX) ** 2.25) ** (1 / 2.25)
        P = [(s * W, y0, zx(W) - .02), (s * W, y0, 3.945), (s * W, y1, 3.945), (s * W, y1, zx(W) - .03)]; pipe(m, P, .016, 'pnt', 10, bend=.06)
        for y in np.arange(y0 + 1.25, y1 - .4, 1.25): pipe(m, [(s * W, y, zx(W) - .03), (s * W, y, 3.945)], .012, 'pnt', 8, caps=False)
        if hi: pipe(m, [(s * W, y0, 3.85), (s * W, y1, 3.85)], .009, 'pnt', 8)
        for a, b in ((y0 + .1, -11.62), (-10.9, -8.62), (-7.9, -5.42), (-4.7, y1 - .1)): box(m, s * .10, s * .50, a, b, zd + .012, zd + .030, 'pnt', .004)
        for y in np.arange(y0 + .2, y1 - .1, .9) if hi else (): box(m, s * .08, s * .54, y - .02, y + .02, zd - .10, zd + .014, 'under', .004)
        if hi:                                                                               # рифлення настилу текстурою
            for a, b in ((y0 + .1, -11.62), (-10.9, -8.62), (-7.9, -5.42), (-4.7, y1 - .1)):
                k = max(1, round((b - a) / .8))
                for i in range(k): p, q = a + (b - a) * i / k, a + (b - a) * (i + 1) / k; x0, x1 = sorted((s * .105, s * .495)); face(m, [(x0, p, zd + .0315), (x1, p, zd + .0315), (x1, q, zd + .0315), (x0, q, zd + .0315)], (0, 0, 1), [Z.uv('deck', a_ if i % 2 else 1 - a_, b_) for a_, b_ in ((0, 0), (0, 1), (1, 1), (1, 0))])
    for y in (-11.26, -8.26, -5.06):
        turn(m, [(.33, -.05), (.33, .05), (.30, .06), (.29, .10), (.31, .105), (.31, .13), (.22, .155), (0, .165)], 'pnt', (0, y, zs), n=30)
        for k in range(8) if hi else (): a = math.pi / 4 * k; pipe(m, [(.30 * math.cos(a), y + .30 * math.sin(a), zs + .07), (.30 * math.cos(a), y + .30 * math.sin(a), zs + .145)], .013, 'steelk', 8)
        if hi: pipe(m, [(-.11, y, zs + .155), (-.11, y, zs + .19), (.11, y, zs + .19), (.11, y, zs + .155)], .009, 'steelk', 8, bend=.02)
    for y in (-10.6, -7.6, -4.4): turn(m, [(.045, -.03), (.045, .08), (.075, .085), (.075, .12), (.04, .15), (0, .153)], 'steelk', (0, y, zs), n=16)
    yl = YF + .30                                                                            # драбина
    for s in (-1, 1): pipe(m, [(s * .21, YF + .08, 2.42), (s * .21, yl, 2.46), (s * .21, yl, 3.93), (s * .21, yl - .16, 3.95), (s * .21, y1 - .05, 3.945), (s * .21, y1 - .05, 3.74)], .016, 'pnt', 10, bend=.07)
    for z in np.arange(2.58, 3.85, .27): pipe(m, [(-.21, yl, z), (.21, yl, z)], .012, 'pnt', 8, caps=False)


def wheel(m, s, x, y):
    n = 32 if x > 1.2 else 18; a = (s, 0, 0); c = (s * x, y, RT); r = RT
    turn(m, [(.262, -TW * .8), (.30, -TW * .96), (.40, -TW), (.50, -TW * .95), (r - .012, -TW * .80), (r, -TW * .60), (r, TW * .60), (r - .012, TW * .80), (.50, TW * .95), (.40, TW), (.30, TW * .96), (.262, TW * .8)], 'tyre', c, a, n, 50, rep=3)
    if x < 1.2: return turn(m, [(0, -TW * .5), (.27, -TW * .8)], 'under', c, a, n)
    turn(m, [(.276, TW * .84), (.256, TW * .86), (.250, -.02), (.215, -.06), (.17, -.05), (.14, -.01), (.115, .00), (.105, .10), (.06, .12), (0, .122)], 'rim', c, a, n, 28)
    for k in range(10) if not Z.LOW else (): t = 2 * math.pi * k / 10; q = V((c[0], y + .19 * math.cos(t), RT + .19 * math.sin(t))); pipe(m, [q - V((s * .055, 0, 0)), q - V((s * .015, 0, 0))], .014, 'steelk', 6)


def running(m):
    """візок, рама, опори, сідло, труби під цистерною"""
    hi = not Z.LOW
    for y in AXT:
        pipe(m, [(-1.25, y, RT), (1.25, y, RT)], .062, 'under', 12)
        for s in (-1, 1):
            for x in DUAL: wheel(m, s, x, y)
            turn(m, [(0, -.07), (.20, -.07), (.20, .07), (0, .07)], 'under', (s * .72, y, RT), (s, 0, 0), 18)
            for k in range(3) if hi else (1,): box(m, s * .46, s * .56, y - .62 + k * .13, y + .62 - k * .13, RT + .16 - k * .026, RT + .182 - k * .026, 'under', .004)
    for s in (-1, 1):
        box(m, s * .45, s * .57, -14.35, -9.6, 1.12, 1.40, 'under', .012)
        for y in (-14.2, -12.98, -11.52, -10.0): box(m, s * .46, s * .56, y - .07, y + .07, .72, 1.14, 'under', .012); box(m, s * .40, s * .80, y - .05, y + .05, 1.38, 1.86, 'under', .01)
        for y in (-14.38, -10.10): box(m, s * .84, s * 1.47, y - .008, y + .008, .30, 1.36, 'rubber', .004)
        # спідниця борту з ребрами
        P = [(YC - .02, 1.37), (-7.72, 1.37), (-7.38, 2.06), (YC - .02, 2.06)]; X = 1.532
        for d, q in ((0, s), (-.012, -s)): R = [V((s * (X + d - (.01 if z > 2 else 0)), y, z)) for y, z in P]; n = V((q, 0, 0)); k = np.dot(np.cross(R[1] - R[0], R[2] - R[0]), n) > 0; U = [Z.uv('body', (y - YC) / 7.1, (z - 1.37) / .7) for y, z in P]; face(m, R if k else R[::-1], n, U if k else U[::-1])
        pipe(m, [(s * X, y, z) for y, z in (P[0], P[1], P[2], P[3])], .014, 'pnt', 8, bend=0)
        for z in (1.50, 1.65, 1.80, 1.95) if hi else (): box(m, s * (X - .006), s * (X + .018), YC + .06, -7.72 + (z - 1.37) * .49 - .08, z - .016, z + .016, 'pnt', .008)
        for y in np.arange(-13.9, -7.8, 1.2): box(m, s * .56, s * (X - .01), y - .03, y + .03, 1.40, 1.50, 'under', .006)
        # передня рама й опори
        box(m, s * .50, s * .62, -4.40, -1.35, 1.68, 1.86, 'under', .012)
        for y in (-1.5, -2.175, -3.0, -4.1): box(m, s * .46, s * .95, y - .05, y + .05, 1.84, 2.44, 'under', .01)
        x = s * .98; box(m, x - .075, x + .075, -4.62, -4.46, .62, 2.36, 'pnt', .02); box(m, x - .05, x + .05, -4.59, -4.49, .40, .70, 'steelk', .01); box(m, x - .17, x + .17, -4.70, -4.38, .36, .40, 'under', .01)
        pipe(m, [(x, -4.60, .95), (x - s * .12, -5.55, 1.78)], .034, 'pnt', 10); box(m, x - .10, x + .10, -5.70, -5.45, 1.64, 1.86, 'under', .015); pipe(m, [(x + s * .08, -4.54, 1.30), (x + s * .20, -4.54, 1.30), (x + s * .20, -4.54, 1.10)], .014, 'steelk', 8) if hi else None
        Z.rext(m, [(-4.95, 1.90), (-4.48, 2.36), (-3.95, 2.42), (-3.95, 2.30), (-4.46, 1.96)], s * 1.10 - .012, s * 1.10 + .012, 0, Z.flat('pnt'), 'x', 0)
    box(m, -.98, .98, -4.60, -4.48, 1.02, 1.12, 'under', .01)
    for y in (-13.6, -11.4, -9.7): box(m, -.46, .46, y - .05, y + .05, 1.14, 1.36, 'under', .01)
    turn(m, [(.50, 0), (.50, .06), (.46, .09), (0, .09)], 'under', (0, -2.175, 1.585), n=30); box(m, -.58, .58, -2.65, -1.70, 1.32, 1.59, 'under', .04); box(m, -.62, .62, -2.9, -1.45, 1.655, 1.70, 'under', .01)
    pipe(m, [(.30, -5.35, 1.72), (.30, -5.35, 1.48), (.30, -14.45, 1.48)], .075, 'pnt', 14, bend=.12); pipe(m, [(-.30, -8.0, 1.70), (-.30, -8.0, 1.50), (-.30, -14.45, 1.50)], .05, 'pnt', 12, bend=.10)
    for y in (-7.0, -9.2) if hi else (): turn(m, [(.12, -.015), (.12, .015)], 'steelk', (.30, y, 1.48), (0, 1, 0), 18)
    for x, c in ((-.14, 'rubber'), (.0, 'rubber'), (.14, 'lred')) if hi else (): pipe(m, [(x, -.46, 1.95), (x, -.72, 1.72), (x, -1.05, 1.80), (x, -1.42, 1.78)], .016, c, 8, bend=.14)
    # крила над задніми колесами тягача
    for s in (-1, 1):
        x0, x1 = sorted((s * .84, s * 1.42)); Q = [(-3.93, 1.50), (-3.80, 1.62), (-.66, 1.62)]
        for (a, za), (b, zb_) in zip(Q, Q[1:]):
            for q, n in ((0, 1), (-.016, -1)): R = [V(p) for p in ((x0, a, za + q), (x1, a, za + q), (x1, b, zb_ + q), (x0, b, zb_ + q))][::n]; nn = np.cross(R[1] - R[0], R[2] - R[0]); nn /= np.linalg.norm(nn); face(m, R, nn, [Z.uv('pnt' if n > 0 else 'under', *u) for u in ((0, 0), (0, 1), (.8, 1), (.8, 0))][::n])
        pipe(m, [(s * 1.42, y, z - .008) for y, z in Q], .014, 'pnt', 8, bend=0); pipe(m, [(s * .84, y, z - .008) for y, z in Q], .010, 'pnt', 8, bend=0)
        for y in (-.80, -2.175, -3.72): box(m, s * .46, s * 1.38, y - .03, y + .03, 1.54, 1.60, 'under', .006); box(m, s * .46, s * .54, y - .03, y + .03, 1.28, 1.58, 'under', .006)


def build(m): M.chassis(m); M.hull(m); M.front(m); M.fenders(m); M.rear(m); tank(m); cabin(m); roof(m); running(m)


# ---------------------------------------------------------------- розмальовка
def textures(K, c, ink):
    M.textures(K, c); c = V(c, float)
    for k in ('sideR', 'sideL', 'mid', 'cabin', 'tface', 'trear'):
        K.paint(k, c, 2.15, .08, 60, 0, .10); _, _, w, h = REG[k]; vy = np.linspace(1, 0, h)[:, None]
        K.blend(k, np.clip(K.n(k, 90, 2.2) * .5 + K.n(k, 30, 14) * .4 - .35, 0, 1) * np.clip((vy - .25) * 1.6, .15, 1) * .30, c * .55)          # патьоки згори
        if k not in ('tface', 'trear'): K.blend(k, np.clip((.42 - vy) / .42, 0, 1) * np.clip(K.n(k, 10) * .3 + .6, 0, 1) * .45, (116, 103, 84))
        K.blend(k, np.clip(K.n(k, 60) * .35 - .1, 0, .30), np.minimum(c * 1.25 + 14, 235))                                                     # вигорілі місця
    for k, a, b in (('sideR', YM, YF), ('mid', YC, YM)): K.lines(k, us=[(y - a) / (b - a) for y in (-12.6, -11.3, -9.9, -8.3, -6.7, -4.40, -1.06) if a < y < b], vs=(.36, .78), w=2, dark=.78, depth=1.2)
    K.lines('sideL', us=[1 - (y - YM) / (YF - YM) for y in (-8.3, -6.7, -4.40, -1.06)], vs=(.36, .78), w=2, dark=.78, depth=1.2)
    K.lines('cabin', us=[(y - YR) / (YC - YR) for y in (-18.45, -16.62, -14.6)], vs=(.44,), w=2, dark=.7, rivets=14); K.lines('trear', us=(.5,), vs=(.50,), w=2, dark=.7)
    f = ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf', 200); f.set_variation_by_axes([600, 78]); s = 'ВОГНЕНЕБЕЗПЕЧНО'; bb = f.getbbox(s); g = Image.new('L', (bb[2] + 24 * 20, bb[3] - bb[1]), 0); q = ImageDraw.Draw(g); x = 0
    for ch in s: e = f.getbbox(ch); q.text((x - e[0], -bb[1]), ch, font=f, fill=255); x += e[2] - e[0] + 24
    g = g.crop((0, 0, x - 24, g.height))
    def stamp(k, mask, u0, u1, v0, v1, col, al=.92):
        _, _, w, h = REG[k]; a, b, c0, d = round(u0 * w), round(u1 * w), round((1 - v1) * h), round((1 - v0) * h); t = np.asarray(mask.resize((b - a, d - c0), Image.LANCZOS)) / 255.; full = np.zeros((h, w)); full[c0:d, a:b] = t * al * np.clip(1.15 - np.abs(K.n(k, 1.5)[c0:d, a:b]) * .14, 0, 1); K.blend(k, full, col)
    v = lambda y, z: vt((x_at(y, z), y, z)); y0, y1 = -4.25, -1.55; U = lambda y: (y - YM) / (YF - YM)
    for k, a, b in (('sideR', U(y0), U(y1)), ('sideL', 1 - U(y1), 1 - U(y0))): stamp(k, g, a, b, v(-3, 2.98), v(-3, 3.24), ink)
    n = 8; W, H = 80 * n, 74 * n                                                             # трикутник «легкозаймисте»
    def tri(P): t = Image.new('L', (W, H), 0); ImageDraw.Draw(t).polygon([(a * W, b * H) for a, b in P], fill=255); return t
    fl = [(.50, .34), (.545, .46), (.58, .42), (.64, .58), (.655, .72), (.60, .83), (.53, .87), (.555, .76), (.50, .62), (.45, .76), (.47, .87), (.40, .83), (.345, .72), (.36, .58), (.42, .42), (.455, .46)]
    u0, u1 = (-15.35 - YR) / (YC - YR), (-14.83 - YR) / (YC - YR); w1 = .43 * (2.23 - .70) / 1.75 + .012; w2 = w1 + .125
    for P, col in (([(.5, 0), (1, 1), (0, 1)], (24, 24, 22)), ([(.5, .10), (.925, .955), (.075, .955)], (236, 196, 38)), (fl, (24, 24, 22))): stamp('cabin', tri(P), u0, u1, w1, w2, col, .97)


def main():
    for i, (n, (c, ink)) in enumerate(PAL.items()):
        K = Kit('tz60_' + n, REG, 4096, 2048, ('pnt', 'steel', 'black', 'under'), 60); K.nml = 'tz60'; textures(K, c, ink); K.save(nml=not i); M.C.export(K, 'vehicles/tz60_' + n, build, ((False, 0, 450), (True, 450, 5000)), M.GL, M.BOX, ('side', 'front', 'roof', 'tail'), salon=M.salon)


if __name__ == '__main__': main()
