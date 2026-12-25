"""Ножична стрем'янка до кабіни великого літака (Ту-22М3, підходить Ту-160, Ту-95, Ту-142): ground_equipment/scissor_lift_raised
(настил на 3,5 м) і ground_equipment/scissor_lift_lowered (складена, настил на 2,0 м, дишло на бетоні).

Розміри - ОСТ 1 03921-78, тип 5 (https://dnaop.com/html/79266/): настил 3600 x 800 мм, підйом 2000-4500 мм, база коліс 3500, ширина 2500 мм, похила частина
сходів і поручні з обох боків. Будова й пропорції - кадри https://www.youtube.com/watch?v=anwdI8_vRvU (Полтава, 1:24, 3:17-3:31) і wacUx_a-ffY (12:46).
Припущення: рама складеного стану (кадрів немає), гідроциліндр і пульт, діаметри труб, щабель нижньої драбини. Написів немає.
Осі: x праворуч, y до літака, z вгору; сходи з півдня, верхня площадка на сході. Запуск: python make_scissor_lift.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw

import make_stand_equipment as S
from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import write_obj8

Z, pipe, box, bolt = S.Z, S.pipe, S.box, S.bolt
W, H = 1024, 512
REG = {'orange': (0, 0, 1024, 192), 'step': (0, 196, 1024, 64), 'plate': (0, 264, 768, 180), 'grey': (772, 264, 128, 64), 'steel': (904, 264, 116, 64),
       'dark': (772, 332, 64, 64), 'rubber': (840, 332, 64, 64), 'rim': (908, 332, 64, 64)}
Z.REG, Z.W, Z.H = REG, W, H; S.LONG = ('orange', 'step')
flat, cap, revolve, uv = Z.flat, Z.cap, Z.revolve, Z.uv
P = 'orange'
ZB, X0, ARM = 1.47, -1.30, 2.80                                                              # верх рами, нерухомі шарніри, довжина плеча «ножиць»
SX, SY = 1.15, (-1.02, -.46)                                                                 # верх сходів, межі сходів упоперек


def prism(m, pts, off, paint):
    """опукла пластина pts, витиснута на вектор off"""
    A = [np.asarray(p, float) for p in pts]; off = np.asarray(off, float); B = [p + off for p in A]; n = off / np.linalg.norm(off); c = sum(A) / len(A) + off / 2; st = S.start(1)
    e = A[1] - A[0]; e /= np.linalg.norm(e); g = np.cross(n, e); w = max(np.ptp([p @ g for p in A]), .3); f = lambda p, n_, c_: uv(paint, st + (p - A[0]) @ e / 4 % 1 * .9, ((p - A[0]) @ g / w) % 1 * .9 + .05)
    cap(m, A, -n, f); cap(m, B, n, f)
    for i in range(len(A)):
        j = (i + 1) % len(A); q = np.cross(A[j] - A[i], n); q /= np.linalg.norm(q)
        if q @ ((A[i] + A[j] + off) / 2 - c) < 0: q = -q
        d = A[j] - A[i]; L = np.linalg.norm(d); cap(m, [A[i], A[j], B[j], B[i]], q, lambda p, n_, c_, a=A[i], d=d / L: uv(paint, st + (p - a) @ d / 4, .05 + .4 * ((p - a) @ n) / np.linalg.norm(off)))


def beam(m, a, b, w, h, paint=P):
    """прямокутна балка в площині x-z: ширина w уздовж y, висота h"""
    a, b = np.asarray(a, float), np.asarray(b, float); t = (b - a) / np.linalg.norm(b - a); u = np.array([-t[2], 0, t[0]]) * h / 2; o = np.array([0, w / 2, 0]); prism(m, [a - u - o, b - u - o, b + u - o, a + u - o], 2 * o, paint)


def wheel(m, c, ax, r=.165, w=.10):
    lo = Z.LOW; sg = 10 if lo else 26; ax = np.asarray(ax, float)
    revolve(m, [(r * .62, -w / 2), (r * .86, -w / 2), (r * .97, -w * .34), (r, -w * .14), (r, w * .14), (r * .97, w * .34), (r * .86, w / 2), (r * .62, w / 2)], c, ax, flat('rubber'), sg, caps=False)
    for q in (-1, 1): revolve(m, [(.002, q * w * .52), (r * .20, q * w * .52), (r * .24, q * w * .30), (r * .52, q * w * .26), (r * .62, q * w * .5)], c, ax, flat('rim'), sg, caps=False, face=q)


def leg(m, sx, sy):
    """ферма ноги від торця рами до косинки, поворотне колесо й гвинтова опора"""
    A, C, D = np.array([sx * 1.30, sy * .42, ZB - .03]), np.array([sx * 1.30, sy * .03, ZB - .05]), np.array([sx * 1.30, sy * .03, .93])
    w = np.array([sx * 1.75, sy * 1.20, 0]); u = np.array([sx * .45, sy * 1.0, 0]); u /= np.linalg.norm(u); v = np.cross(u, (0, 0, 1)); g = lambda s, z: w + u * s + (0, 0, z)
    G, G1 = g(-.34, .77), g(-.30, .60)
    pipe(m, [A, G], .024, P, 10, caps=False); pipe(m, [C, G], .021, P, 10, caps=False); pipe(m, [D, G1], .021, P, 10, caps=False)
    T = (0, .34, .62, .84); E = [(C + (G - C) * t, D + (G1 - D) * t) for t in T]
    for k in range(1, 4): pipe(m, [E[k - 1][k % 2], E[k][1 - k % 2]], .013, P, 8, caps=False)
    pipe(m, [E[1][0], E[1][1]], .013, P, 8, caps=False); pipe(m, [G, (sx * .55, sy * .42, ZB - .04)], .019, P, 10, caps=False)
    # косинка з двох щік
    for q in (-1, 1): prism(m, [g(-.50, .96) + v * q * .045, g(-.38, .50) + v * q * .045, g(-.06, .39) + v * q * .045, g(.07, .40) + v * q * .045, g(.07, .52) + v * q * .045], v * q * .008, P)
    prism(m, [g(-.50, .96) - v * .045, g(.07, .52) - v * .045, g(.07, .52) + v * .045, g(-.50, .96) + v * .045], (0, 0, .008), P)
    prism(m, [g(-.06, .39) - v * .045, g(.07, .40) - v * .045, g(.07, .40) + v * .045, g(-.06, .39) + v * .045], (0, 0, -.008), P)
    a = .28 * sx * sy + (.25 if sx > 0 else 0); ax = np.array([math.sin(a), math.cos(a), 0]); f = np.array([ax[1], -ax[0], 0]); c = w - f * .05 + (0, 0, .165)
    pipe(m, [w + (0, 0, .33), w + (0, 0, .56)], .030, 'steel', 12)
    prism(m, [w + (0, 0, .345) + ax * p + f * q for p, q in ((-.075, -.07), (.075, -.07), (.075, .05), (-.075, .05))], (0, 0, .012), P)
    for q in (-1, 1): prism(m, [c + ax * q * .067 + f * i + (0, 0, k) for i, k in ((-.03, -.03), (.03, -.03), (.10, .185), (-.02, .185))], ax * q * .008, P)
    pipe(m, [c - ax * .088, c + ax * .088], .013, 'steel', 8); wheel(m, c, ax)
    j, zj = g(-.27, 0), .80 if sx < 0 and sy < 0 else .92; pipe(m, [j + (0, 0, .28), j + (0, 0, zj)], .014, 'steel', 8); pipe(m, [j - v * .09 + (0, 0, zj), j + v * .09 + (0, 0, zj)], .010, 'steel', 8)
    revolve(m, [(.002, -.012), (.055, -.012), (.055, .006), (.018, .018), (.002, .018)], j + (0, 0, .28), (0, 0, 1), flat('steel'), 8 if Z.LOW else 16, caps=False, face='out')


def base(m, down):
    for s in (-1, 1):
        box(m, -1.50, 1.50, s * .42 - .030, s * .42 + .030, ZB - .05, ZB + .05, P)               # швелери, якими ковзають ролики
        pipe(m, [(-1.30, s * .03, .93), (1.30, s * .03, .93)], .018, P, 10, caps=False)
        for a, b in ((-1.3, -.65), (-.65, 0), (0, .65), (.65, 1.3)): x, y = (a, b) if a in (-1.3, 0) else (b, a); pipe(m, [(x, s * .42, ZB - .04), (y, s * .03, .93)], .014, P, 8, caps=False)
    for x in (-1.47, -1.30, 1.30, 1.47): box(m, x - .025, x + .025, -.42, .42, ZB - .045, ZB + .03, P)
    for x in (-1.3, 1.3): pipe(m, [(x, 0, ZB), (x, 0, .93)], .020, P, 10)
    for sx in (-1, 1):
        for sy in (-1, 1): leg(m, sx, sy)
    # винесена рама сходів
    y0, y1 = SY
    box(m, -1.52, 1.34, y0 - .025, y0 + .025, ZB - .035, ZB + .025, P)
    for x in (-1.495, -.62, .36, 1.315): box(m, x - .02, x + .02, y0, -.42, ZB - .03, ZB + .02, P)
    for x in (-.62, .36): pipe(m, [(x, y0, ZB - .02), (x, -.03, .95)], .015, P, 8, caps=False)
    box(m, -1.52, -1.04, y0 + .01, y1, ZB + .012, ZB + .030, 'step', .003); box(m, -1.08, -1.04, y0, -.42, ZB - .03, ZB + .012, P)   # місток між маршами
    box(m, .60, 1.00, -.61, -.42, ZB + .036, ZB + .052, P, .003)                              # полиця пульта
    for x in (.63, .97): pipe(m, [(x, -.60, ZB + .038), (x, -.44, ZB - .04)], .010, P, 8, caps=False)
    # пульт насоса з важелем
    box(m, .62, .98, -.60, -.45, ZB + .05, ZB + .27, 'grey', .012); pipe(m, [(.70, -.53, ZB + .26), (.70, -.53, ZB + .31), (.98, -.53, ZB + .33)], .010, 'steel', 8, bend=.03); revolve(m, [(0, 0), (.030, 0), (.030, .012), (0, .012)], (.80, -.60, ZB + .18), (0, -1, 0), flat('steel'), 8 if Z.LOW else 16, caps=False, face='out')
    # дишло: підняте торчма або опущене на бетон
    if down: a, b, e = np.array([1.34, 0, .93]), np.array([2.62, 0, .10]), np.array([.84, 0, -.54])
    else: a, b, e = np.array([1.505, 0, ZB]), np.array([1.55, 0, ZB + .78]), np.array([.03, 0, 1.])
    e /= np.linalg.norm(e)
    for s in (-1, 1): pipe(m, [a + (0, s * .16, 0), a + (b - a) * .55 + (0, s * .05, 0), b + (0, s * .022, 0)], .016, P, 10, bend=.1)
    pipe(m, [a - (0, .19, 0), a + (0, .19, 0)], .018, 'steel', 8); o = b + e * .055; n = np.cross(e, (0, 1., 0)); k = 8 if Z.LOW else 18
    pipe(m, [o + (e * math.cos(q) + np.array([0, 1., 0]) * math.sin(q)) * .050 for q in np.linspace(0, 2 * math.pi, k + 1)], .013, 'steel', 8, bend=0, caps=False)


def scissors(m, zt, rise):
    sp = math.sqrt(ARM ** 2 - rise ** 2); X1 = X0 + sp; z1 = ZB + rise
    A = lambda t, y: np.array([X0 + sp * t, y, ZB + rise * t]); B = lambda t, y: np.array([X1 - sp * t, y, ZB + rise * t])
    for s in (-1, 1):
        beam(m, A(0, s * .345), A(1, s * .345), .045, .11); beam(m, B(0, s * .275), B(1, s * .275), .045, .11)
        for q in (A(0, s * .38), A(1, s * .38), B(0, s * .31), B(1, s * .31)): revolve(m, [(0, -.03), (.045, -.03), (.045, .03), (0, .03)], q, (0, 1, 0), flat('steel'), 8 if Z.LOW else 18, caps=False, face='out')
        bolt(m, A(.5, s * .368), (0, s, 0), .032)
    for t in (.03, .5, .97): pipe(m, [A(t, -.34), A(t, .34)], .024, P, 10, caps=False)
    for t in (.04, .30, .70, .96): pipe(m, [B(t, -.27), B(t, .27)], .020, P, 10, caps=False)
    pipe(m, [B(.30, -.26), B(.04, .26)], .014, P, 8, caps=False); pipe(m, [B(.70, .26), B(.96, -.26)], .014, P, 8, caps=False)
    a, b = np.array([.62, 0, ZB - .02]), A(.42, 0); d = (b - a) / np.linalg.norm(b - a); pipe(m, [A(.42, -.34), A(.42, .34)], .024, P, 10, caps=False)   # гідроциліндр
    pipe(m, [a, a + d * .60], .045, P, 14); pipe(m, [a + d * .60, b], .024, 'steel', 12); pipe(m, [(.62, -.42, ZB - .02), (.62, .42, ZB - .02)], .022, P, 10, caps=False)
    if rise > 1: pipe(m, [(.66, -.47, ZB + .12), (.50, -.40, ZB + .20), tuple(B(.25, -.32)), tuple(B(.5, -.42) + (.10, 0, -.10)), tuple(B(.72, -.40) + (.14, 0, -.20)), tuple(B(.95, -.34) + (0, 0, -.05)), (-1.30, -.33, zt - .12)], .011, 'dark', 6, bend=.16)
    else: pipe(m, [(.66, -.47, ZB + .12), (.45, -.40, ZB + .10), (.2, -.36, ZB + .08), (-.4, -.38, ZB + .10)], .011, 'dark', 6, bend=.10)


def rail(m, a, b, z, posts, diag=(), mid=(.52,), r=.017):
    """секція огорожі заввишки 1,1 м між точками плану a і b; diag - прольоти з перехрещеними розкосами"""
    a, b = np.array([*a, z]), np.array([*b, z]); up = np.array([0, 0, 1.10]); q = [a + (b - a) * t for t in posts]
    for p in q: pipe(m, [p - (0, 0, .06), p + up], r, P, 10)
    pipe(m, [a + up, b + up], r, P, 10)
    for h in mid: pipe(m, [a + (0, 0, h), b + (0, 0, h)], .012, P, 8, caps=False)
    for k in diag: pipe(m, [q[k] + (0, 0, .06), q[k + 1] + up * .97], .011, P, 8, caps=False); pipe(m, [q[k + 1] + (0, 0, .06), q[k] + up * .97], .011, P, 8, caps=False)


def deck(m, z):
    x, y0, y1 = 1.80, -.40, .40; ly = SY[0] - .03
    def floor(xa, xb, ya, yb):
        box(m, xa, xb, ya, yb, z - .035, z - .002, 'step', .003)
        cap(m, [np.array(q) for q in ((xa, ya, z), (xb, ya, z), (xb, yb, z), (xa, yb, z))], (0, 0, 1), lambda q, n, c: uv('plate', (q[0] + 1.8) / 3.6, (q[1] + 1.05) / 1.5 * .98))
    floor(-x, x, y0, y1); floor(SX, x, ly, y0)
    for y in (y0, y1): box(m, -x, x, y - .022, y + .022, z - .145, z - .004, P)
    for q in (-x + .02, -.9, 0, .9, x - .02): box(m, q - .02, q + .02, y0, y1, z - .13, z - .036, P)
    for s in (-1, 1): box(m, -1.55, 1.55, s * .345 - .018, s * .345 + .018, z - .20, z - .10, P)     # напрямні верхніх роликів
    box(m, SX, x, ly - .02, ly + .02, z - .10, z - .004, P)
    for q in (SX + .02, x - .02): box(m, q - .02, q + .02, ly, y0, z - .10, z - .036, P)
    b = .012                                                                                 # бортики 100 мм
    box(m, -x, SX - .02, y0 - b, y0 + b, z, z + .10, P, .003); box(m, x - b, x + b, ly, y1, z, z + .10, P, .003); box(m, -x - b, -x + b, y0, y1, z, z + .10, P, .003); box(m, SX, x, ly - b, ly + b, z, z + .10, P, .003)
    # огорожа: зовнішній бік, торці, площадка сходів; до літака лише середня секція й куточки біля торців
    rail(m, (-x, y0), (SX, y0), z, (0, .22, .49, .745, 1), (0,)); rail(m, (-x, y0), (-x, y1), z, (0, 1), (0,)); rail(m, (x, ly), (x, y1), z, (0, .45, 1), (0, 1)); rail(m, (SX, ly), (x, ly), z, (0, 1), (0,))
    for a, c in ((-.52, -.02), (.06, .56)):                                                    # відкидні дуги між люками
        pipe(m, [(a, y1, z - .05), (a, y1, z + 1.0), (c, y1, z + 1.0), (c, y1, z - .05)], .015, P, 10, bend=.12); pipe(m, [(a, y1, z + .5), (c, y1, z + .5)], .011, P, 8, caps=False)
    for s in (-1, 1): pipe(m, [(s * x, y1, z + 1.10), (s * (x - .16), y1, z + 1.02), (s * (x - .16), y1, z)], .013, P, 8, bend=.08)
    for q in (-1.3, -.2, .9): pipe(m, [(q - .16, y1 + .055, z - .07), (q + .16, y1 + .055, z - .07)], .035, 'rubber', 10)   # гумові упори до борту


def stairs(m, z, rise_s):
    """верхній марш з горизонтальними сходинками, поручні й нижня драбина"""
    y0, y1 = SY; dx = math.sqrt(2.96 ** 2 - rise_s ** 2); a, b = np.array([SX, 0, z - .06]), np.array([SX - dx, 0, z - .06 - rise_s]); d = b - a
    for y in (y0 + .018, y1 - .018): beam(m, a + (0, y, 0), b + (0, y, 0), .032, .095)
    for k in range(9):
        p = a + d * (k + .75) / 9.35; box(m, p[0] - .085, p[0] + .085, y0 + .03, y1 - .03, p[2] - .012, p[2] + .016, 'step', .004)
        if not Z.LOW: box(m, p[0] - .092, p[0] - .080, y0 + .03, y1 - .03, p[2] - .035, p[2] + .016, P, .003)
    xt, xl, zl = -1.50, -2.02, .26                                                            # нижня драбина: верх, низ
    xk = min(b[0] - .10, xt + .16)
    for y in (y0 - .01, y1 + .01):
        n = np.array([0, y, .95]); q = a + n + (0, 0, .06); w = b + n; pipe(m, [q, w, (xk - .26, y, b[2] + .62), (xl - .12, y, zl + .58), (xl + .015, y, zl + .06)], .016, P, 10, bend=.12)
        for t in (.34, .68, .985): p = a + d * t + (0, y, 0); pipe(m, [p, p + (0, 0, .95 + .06 * (1 - t))], .013, P, 8, caps=False)
        pipe(m, [(xt, y, ZB), (xl, y, zl)], .021, P, 10)
    for k in range(5): t = (k + .55) / 5; x, q = xt + (xl - xt) * t, ZB + (zl - ZB) * t; box(m, x - .055, x + .055, y0, y1, q - .012, q + .012, 'step', .004)
    pipe(m, [(-1.33, y0 + .02, 1.02), (xt + (xl - xt) * .37, y0 + .02, 1.02)], .012, P, 8, caps=False); pipe(m, [(-1.33, y0 + .02, 1.02), (-1.20, y0, ZB)], .012, P, 8, caps=False)
    for y in (y0 + .01, -.50): pipe(m, [(1.76, y, z - .08), (1.30, y, ZB)], .018, P, 10, caps=False)      # телескопічні підпори площадки


def lift(z):
    def f(m): base(m, z < 2.5); scissors(m, z, z - .15 - ZB); deck(m, z); stairs(m, z, z - .06 - ZB - .05)
    return f


def textures():
    rng = np.random.default_rng(22); n = lambda h, w, *s: noise(rng, h, w, *s); im = Image.new('RGB', (W, H), (120, 60, 40)); d = ImageDraw.Draw(im); rel = np.zeros((H, W)); gloss = np.full((H, W), 60.)
    for k, c in (('orange', (190, 58, 30)), ('step', (84, 52, 40)), ('plate', (112, 70, 52)), ('grey', (120, 124, 120)), ('steel', (150, 150, 148)), ('dark', (28, 27, 27)), ('rubber', (44, 42, 40)), ('rim', (118, 112, 104))):
        x, y, w, h = REG[k]; d.rectangle([x, y, x + w - 1, y + h - 1], fill=c)
    rgb = np.asarray(im).astype(float).copy(); part = lambda a, k: a[REG[k][1]:REG[k][1] + REG[k][3], REG[k][0]:REG[k][0] + REG[k][2]]
    RUST, DARK, PALE, OR = np.array([98, 50, 32.]), np.array([56, 40, 34.]), np.array([206, 100, 66.]), np.array([180, 64, 36.])
    def blend(k, q, c): s = part(rgb, k); s[:] = s * (1 - q[..., None]) + c * q[..., None]
    x, y, w, h = REG['plate']; yy, xx = np.mgrid[0:h, 0:w]; r = np.maximum(np.abs((xx + yy) % 12 - 6) < 1.4, 0) * ((xx // 6 + yy // 6) % 2 == 0); part(rel, 'plate')[:] += r * 1.4; blend('plate', r * .35, np.array([150, 128, 112.]))   # рифлений лист
    e = np.minimum(np.minimum(xx, w - 1 - xx) / 30, np.minimum(np.abs(yy - 78), h - 1 - yy) / 26); blend('plate', np.clip(.75 - e + n(h, w, 6, 9) * .3, 0, .8), OR)                                    # фарба вціліла по краях
    rgb *= 1 + n(H, W, 2.5)[..., None] * .03
    for k, chip in (('orange', 1.25), ('step', 1.2), ('plate', 1.6), ('grey', 1.6), ('rim', 1.4)):
        _, _, w, h = REG[k]; blend(k, np.clip(n(h, w, 10, 60) * .18 + .08, 0, .34), PALE if k == 'orange' else OR if k == 'step' else RUST)
        c = np.clip((n(h, w, 1.6, 2.6) * .55 + n(h, w, 12, 22) * .8 - chip) * 2, 0, 1); blend(k, np.clip(c * 1.2, 0, .75), RUST); blend(k, np.clip(c - .5, 0, 1) * .8, DARK); part(rel, k)[:] -= c * .6; part(gloss, k)[:] = 90 - c * 60
    part(gloss, 'steel')[:] = 140; part(gloss, 'rubber')[:] = 30
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(texture_path('scissor_lift.png'), optimize=True)
    nm = np.asarray(normal_map(rel, gloss, 0)).copy(); part(nm[..., 2], 'steel')[:] = 170; Image.fromarray(nm, 'RGBA').save(texture_path('scissor_lift_NML.png'), optimize=True)


def main():
    textures()
    for name, z in (('scissor_lift_raised', 3.50), ('scissor_lift_lowered', 2.00)):
        L = []
        for low in (False, True): Z.LOW = low; S._k[0] = 7; L.append(S.made(lift(z)))
        Z.LOW = False; write_obj8(object_path('ground_equipment/%s.obj' % name), [(L[0], 0, 250), (L[1], 250, 2000)], '../../textures/scissor_lift.png', '../../textures/scissor_lift_NML.png')
        q = np.array([v[0] for t in L[0].tris for v in t]); print(name, len(L[0].tris), len(L[1].tris), q.min(0).round(2), q.max(0).round(2))


if __name__ == '__main__':
    main()
