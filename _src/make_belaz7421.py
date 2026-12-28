"""Важкий аеродромний тягач БелАЗ-7421 (vehicles/belaz7421_yellow): дві кабіни спереду, одна ззаду.

Зразок - фото спереду, збоку й ззаду (foto-avto.narod.ru, abw.by, avtointeres.ru, hdpic.club), масштабна модель збоку (karopka.ru) і схема з blogspot; усе лише для перегляду.
Довжина 8,4 м, ширина 3,3 м і шини 18.00-25 - з сайту заводу; база 2,63 м, звиси й висоти зняті зі схеми та фото. Припущення: колія 2,5 м, будова низу узагальнена; написів, номерів і емблем немає.
Осі: x праворуч, y вперед, z вгору; початок координат на землі посередині довжини. Запуск: python make_belaz7421.py [тека виводу]
Скло кабіни справжнє, прозоре, із салоном (cab_glass.py); форма й місце шибок - за фото, крісла й панель приладів приблизні. Після генератора: headlamps.py."""
import math

import numpy as np

import cab_glass as C
import make_aa60 as A
import make_skp11 as Z
from asset_kit import Kit, put, turn
from make_aa8 import beacon, flatface, pane
from make_stand_equipment import box, pipe
from xpobj import Mesh

V = np.array
REG = {'side': (0, 0, 1680, 400), 'deck': (0, 400, 1260, 500), 'plain': (1260, 400, 680, 500), 'rear': (0, 900, 800, 480), 'front': (800, 900, 1000, 180), 'wscreen': (800, 1080, 400, 280), 'dwin': (1200, 1080, 300, 220), 'cwin': (1500, 1080, 220, 220), 'tyre': (1680, 0, 300, 400), 'rim': (1800, 900, 200, 180), 'lamp': (1720, 1080, 128, 128),
       'yellow': (0, 1400, 1024, 48), 'steel': (0, 1448, 1024, 48), 'black': (0, 1496, 1024, 48), 'under': (0, 1544, 1024, 48), 'redp': (0, 1592, 1024, 48),
       **{k: (1100 + 50 * (i % 5), 1400 + 50 * (i // 5), 46, 46) for i, k in enumerate(('dark', 'amber', 'lred', 'blue', 'steelk', 'rubber', 'glass', 'yel', 'redk'))}}
K = Kit('belaz7421_yellow', REG, 2048, 2048, ('yellow', 'steel', 'black', 'under', 'redp'), 7421)
W, FA, RA, R, TR = 1.65, 1.17, -1.46, .81, 1.25                                             # півширина, мости, радіус шини, півколія
ZD, YC = 1.80, 2.28                                                                          # палуба, задня стінка передніх кабін
LOWC = [(YC, .37), (3.88, .37), (3.94, .46), (3.94, 1.08), (3.54, 1.86), (YC, 1.88)]
HIGHC = [(2.16, .37), (3.88, .37), (3.94, .46), (3.94, 1.48), (3.50, 2.36), (2.24, 2.39), (2.16, 2.30)]


GL, BOX = ('wscreen', 'dwin', 'cwin'), ((.50, 1.72, 2.2, 4.0, .36, 1.95), (-1.72, -.36, 2.1, 4.0, .36, 2.45), (.55, 1.72, -4.15, -2.2, .36, 1.95))      # шибки й межі трьох кабін


def fs(p, n, c):
    a = np.abs(n)
    if a[0] > max(a[1], a[2]): return Z.uv('side', (p[1] + 4.2) / 8.4, (p[2] - .35) / 2.05)
    if a[2] > .75 and n[2] > 0 and p[2] < 1.845: return Z.uv('deck', (p[1] + 4.2) / 8.4, (p[0] + W) / (2 * W))
    if n[1] < -.6 and p[1] < -3.5: return Z.uv('rear', (p[0] + W) / (2 * W), (p[2] - .35) / 1.6)
    return Z.uv('plain', (p[0] + W) / (2 * W), (abs(p[1]) - 2.0) / 2.3 if a[2] > .75 else (p[2] - .3) / 2.2)


def f_front(p, n, c):
    x = p[0] if abs(n[2]) > .7 else math.copysign(abs(p[0]) + max(0, 4.08 - p[1]), p[0]) if abs(p[0]) > 1.2 else p[0]                    # смуги обходять скошений кут без розриву
    return Z.uv('front', x / 3.9 + .5, (p[2] - .40) / .62)


def textures():
    ye = V((226, 158, 22))
    for k in ('side', 'plain', 'rear', 'deck'): K.paint(k, ye, 9, .03, 110, 0, .05)
    K.paint('yellow', ye, 9, .02, 110); K.paint('steel', (160, 162, 162), 9, .05, 120, 140); K.paint('black', (34, 34, 33), 9, .06, 60); K.paint('under', (44, 42, 38), 9, .2, 35); K.paint('redp', (172, 30, 26), 9, .10, 80)
    _, _, a, b = REG['deck']; yy, xx = np.mgrid[0:b, 0:a]; K.cut(K.rel, 'deck')[:] += ((((xx + yy) % 14 < 4) & ((xx - yy) % 28 < 12)) | (((xx - yy) % 14 < 4) & ((xx + yy) % 28 >= 14))) * 1.0
    K.blend('deck', np.clip(K.n('deck', 6) * .12, 0, .16), (120, 100, 70))
    for k in ('side', 'rear', 'plain'): h = REG[k][3]; K.blend(k, np.clip(np.linspace(-1.6, 1, h), 0, 1)[:, None] * np.clip(K.n(k, 8) * .3 + .5, 0, 1) * .30, (112, 96, 74))
    def stripes(k, c0, c1, sw, z1, w=3.3, mir=True):                                         # похилі смуги, дзеркальні відносно осі
        _, _, a, b = REG[k]; yy, xx = np.mgrid[0:b, 0:a]; x = (xx / a - .5) * w; z = (1 - yy / b) * (.62 if k == 'front' else 1.6); u = (np.abs(x) if mir else x) + z
        on = np.clip(.5 + (.25 - np.abs(((u / sw + .25) % 1) - .5)) * sw * a / w / 1.4, 0, 1)[..., None]; m = np.ones(on.shape[:2], bool) if z1 is None else z1(x, z + .35)
        g = K.cut(K.rgb, k); g[m] = (V(c0, float) * on + V(c1, float) * (1 - on))[m] * (g[m].mean(1, keepdims=True) / g.mean() if k == 'rear' else 1)
    K.paint('front', (214, 214, 208), 9, .03, 110); stripes('front', (190, 28, 24), (220, 220, 214), .34, None, 3.9)
    stripes('rear', (30, 30, 28), tuple(ye), .42, lambda x, z: (z < 1.50) & ((x < .56) | (z < .97)))
    C.clear(K, GL); A.tyre_tex(K, (206, 146, 26)); K.blend('tyre', .62, (46, 45, 43))
    K.fill('lamp', (208, 214, 214), 240); yy, xx = np.mgrid[0:128, 0:128]; r = np.hypot(xx - 64, yy - 64) / 64; K.cut(K.rgb, 'lamp')[:] *= np.where(r > .94, .45, np.where(r < .30, 1.12, 1 - .12 * ((xx % 10) < 2)))[..., None]
    for k, c, g in (('dark', (14, 14, 13), 12), ('amber', (230, 120, 22), 210), ('lred', (160, 18, 16), 210), ('blue', (26, 60, 190), 235), ('steelk', (126, 128, 128), 130), ('rubber', (28, 28, 27), 30), ('glass', (40, 48, 52), 235), ('yel', tuple(ye), 110), ('redk', (172, 30, 26), 80)): K.fill(k, c, g)
    K.save()


def prism(m, P, x0, x1, f=fs, r=.02, k=2, rc=.03):
    """профіль (y, z) уздовж x із заокругленими кутами й ребрами"""
    hi = not Z.LOW; Z.rext(m, Z.rounded(P, rc, 3 if hi else 1) if rc else P, min(x0, x1), max(x0, x1), r if hi else 0, f, 'x', k if hi and r else 0)


def panel(m, o, ax, P, reg='yel', f=None, t=.010, r=.02):
    """стулка з темною щілиною на борту: o - площина x, ax - бік (+1/-1), P - кути (y, z)"""
    A.plate(m, ax, P, o, f or fs, t, r)


# ---------------------------------------------------------------- ходова
def wheels(m):
    hi = not Z.LOW; A.DISC, A.NL = None, 18; A.R, A.TR, A.HW = .75, 0, .235
    for y in (FA, RA):
        for s in (-1, 1):
            put(m, A.wheel, s, 0, at=(s * TR, y, 0), s=R / .75)
            turn(m, [(.315, .03), (.315, .17), (.300, .19), (.215, .195), (.205, .255), (.185, .275), (.10, .28), (.09, .30), (0, .302)], 'rim', (s * TR, y, R), (s, 0, 0), 36, 30)      # винесена маточина з кришкою планетарної передачі
            for k in range(16 if hi else 0): t = 2 * math.pi * k / 16; pipe(m, [(s * (TR + .18), y + .258 * math.cos(t), R + .258 * math.sin(t)), (s * (TR + .222), y + .258 * math.cos(t), R + .258 * math.sin(t))], .016, 'yel', 6)
            for k in range(8 if hi else 0): t = 2 * math.pi * (k + .5) / 8; pipe(m, [(s * (TR + .27), y + .145 * math.cos(t), R + .145 * math.sin(t)), (s * (TR + .292), y + .145 * math.cos(t), R + .145 * math.sin(t))], .012, 'steelk', 6)
            pipe(m, [(s * .70, y + .30, 1.50), (s * .86, y + .22, .95)], .075, 'under', 14); pipe(m, [(s * .70, y - .30, 1.50), (s * .86, y - .22, .95)], .075, 'under', 14)                        # пневмогідравлічні циліндри
        pipe(m, [(-1.02, y, R), (1.02, y, R)], .13, 'under', 18); turn(m, [(0, -.30), (.20, -.27), (.29, -.12), (.29, .12), (.20, .27), (0, .30)], 'under', (0, y, R), (0, 1, 0), 24)
    pipe(m, [(0, FA - .25, R), (0, RA + .25, R)], .07, 'under', 14)


def hull(m):
    hi = not Z.LOW
    box(m, -.72, .72, -3.9, 2.9, 1.00, 1.60, 'under', .02); box(m, -.55, .55, FA + .45, 3.7, .46, 1.02, 'under', .03); box(m, -.55, .55, -3.9, RA - .45, .46, 1.2, 'under', .03); box(m, -.50, .50, RA + .42, FA - .42, .50, 1.2, 'under', .03)
    # палуба з бортовою балкою, фартух між колесами, скоси арок
    prism(m, [(-2.34, 1.67), (YC - .01, 1.67), (YC - .01, ZD), (-2.34, ZD)], -W, W, r=.015, rc=0); c = (FA + RA) / 2
    for s in (-1, 1):
        a, b = s * 1.28, s * W; prism(m, [(c - .30, .40), (c + .30, .40), (c + .35, .47), (c + .35, 1.46), (c - .35, 1.46), (c - .35, .47)], a, b, r=.012, rc=0); prism(m, [(c - .35, 1.455), (c + .35, 1.455), (c + .50, 1.675), (c - .50, 1.675)], a, b, r=0, rc=0)
        y1 = YC if s > 0 else 2.16; prism(m, [(y1 - .26, 1.675), (y1, 1.30), (y1, 1.675)], a, b, r=0, rc=0); prism(m, [(-2.35, 1.30), (-2.09, 1.675), (-2.35, 1.675)], a, b, r=0, rc=0)
        panel(m, W, s, [(c - .26, .50), (c + .26, .50), (c + .26, 1.38), (c - .26, 1.38)], r=.03); box(m, s * W, s * (W + .02), c - .10, c + .10, 1.40, 1.44, 'black', .005) if hi else None
        for y in (y1 - .16, -2.22): turn(m, [(.035, -.005), (.035, .012), (.026, .022), (0, .026)], 'lred' if y < 0 else 'amber', (s * W, y, 1.735), (s, 0, 0), 16)
        for y in (1.75, .6, -.6, -1.8) if hi else (): pipe(m, [(s * 1.52, y - .05, ZD), (s * 1.52, y - .05, ZD + .05), (s * 1.52, y + .05, ZD + .05), (s * 1.52, y + .05, ZD)], .010, 'yel', 8, bend=.02)                # вантажні вушка
    # гребінь двигуна вздовж палуби, знімні люки, горловини
    sec = [(-.12, ZD - .02), (-.12, 2.02), (-.06, 2.07), (.90, 2.07), (.96, 2.02), (.96, ZD - .02)]
    Z.rext(m, sec, -2.05, 1.95, .02 if hi else 0, lambda p, n, c: Z.uv('deck', (p[1] + 4.2) / 8.4, (p[0] + (p[2] - ZD) + W) / (2 * W)), 'y', 1 if hi else 0)
    for a, b in ((-1.98, -.72), (-.66, .60), (.66, 1.88)):
        box(m, -.02, .86, a, b, 2.06, 2.085, 'yel', .008)
        for x in (.12, .72): pipe(m, [(x - .06, (a + b) / 2, 2.083), (x - .06, (a + b) / 2, 2.115), (x + .06, (a + b) / 2, 2.115), (x + .06, (a + b) / 2, 2.083)], .009, 'black', 8, bend=.015)
        for x in np.linspace(.03, .81, 5) if hi else (): [turn(m, [(.016, 0), (.016, .010), (0, .012)], 'steelk', (x, yy, 2.084), n=6) for yy in (a + .04, b - .04)]
    for x, y, r in ((-.75, -2.9, .13), (-.40, -2.9, .13), (-1.0, -.1, .10)): turn(m, [(r, -.02), (r, .03), (r * 1.12, .035), (r * 1.12, .065), (r * .9, .085), (0, .09)], 'redk' if r > .12 else 'steelk', (x, y, ZD - .03 if y < -2 else ZD), n=24)
    for a, b in ((-1.9, -.72), (.40, 1.70)):                                                  # люки на лівій половині палуби
        box(m, -1.38, -.36, a, b, ZD - .01, ZD + .016, 'yel', .006); [box(m, x - .05, x + .05, a - .02, a + .05, ZD + .01, ZD + .03, 'steelk', .004) for x in (-1.15, -.6)] if hi else None
    # випуск: труба між задньою кабіною й колесом
    pipe(m, [(.60, -2.24, 1.45), (.88, -2.26, 1.40), (.88, -2.26, .62), (1.02, -2.29, .44)], .055, 'black', 16, bend=.12)
    for s in (-1, 1): pipe(m, [(s * .74, -2.2, 1.0), (s * .78, RA, 1.22), (s * .78, FA, 1.22), (s * .74, 2.1, 1.0)], .022, 'rubber', 8, bend=.2)


# ---------------------------------------------------------------- кабіни
def cabin(m, q, s, P, x0, x1, high=False):
    """кабіна в осях Y (назовні кінця машини) і s (зовнішній бік); q=1 спереду, -1 ззаду. Бік завалений усередину вище підвіконня"""
    hi = not Z.LOW; t = Mesh(); Y = lambda y: q * y; n3 = 4 if hi else 1; zt = P[-3][1] if high else 1.86; z0 = 1.50 if high else 1.08; y0, y1 = 3.94, P[-3][0] if high else 3.54; yb = P[0][0]
    prism(t, [(Y(a), b) for a, b in P], x0, x1, r=.028, k=3, rc=.045); fr = lambda z: y0 + (y1 - y0) * (z - z0) / (zt - z0)
    xo = max(x0, x1, key=lambda x: x * s); xi = min(x0, x1, key=lambda x: x * s); sl = V((0, q * (zt - z0), y0 - y1)); sl /= np.linalg.norm(sl); w = abs(xo - xi); xa, xb = sorted((x0, x1))
    a, b = z0 + .07, zt - .07; Q = Z.rounded([(xa + .07, a), (xb - .07, a), (xb - .07, b), (xa + .07, b)], .07, n3); pane(t, [(x, Y(fr(z)), z) for x, z in Q], sl, 'wscreen', [((x - xa) / w if q < 0 else (xb - x) / w, (z - a) / (b - a)) for x, z in Q], .017)
    for k in (0, 1) if hi else ():                                                           # двірники
        x = xa + w * (.30 + .30 * k); g = lambda z, d=.022: Y(fr(z) + d); pipe(t, [(x, g(a + .00, .015), a - .03), (x + .10, g(a + .20, .035), a + .20), (x + .24, g(a + .42), a + .42)], .009, 'black', 6, bend=.02); pipe(t, [(x + .10, g(a + .18), a + .18), (x + .36, g(a + .58), a + .58)], .008, 'rubber', 6)
    S = lambda y, z, d=0: (xo + s * d, Y(y), z); N = (s, 0, 0); dz = .55 if high else 0
    # двері: стулка, шибка з поділом, ручка, завіси; кутова шибка за стояком
    d0, d1 = yb + .12, yb + .98; panel(t, abs(xo), s, [(Y(d0), .50), (Y(d1), .50), (Y(d1), 1.80 + dz * .92), (Y(d0), 1.80 + dz * .92)], r=.04)
    z1, z2 = 1.22 + dz * .80, 1.74 + dz * .90; Q = Z.rounded([(d0 + .08, z1), (d1 - .08, z1), (d1 - .08, z2), (d0 + .08, z2)], .035, n3); pane(t, [S(y, z, .012) for y, z in Q], N, 'dwin', [((y - d0) / .9, (z - z1) / (z2 - z1)) for y, z in Q], .014); c = (d0 + d1) / 2; pipe(t, [S(c, z1, .016), S(c, z2, .016)], .010, 'rubber', 8)
    e = d1 + .07; z3 = z1 - .10; Q = Z.rounded([(e, z1 - .02), (e + .12, z3), (fr(z3) - .10 if not high else fr(z0 + .12) - .10, z3 + .05), (fr(z2) - .07, z2), (e, z2)], .05, n3); pane(t, [S(y, z, .001) for y, z in Q], N, 'cwin', [((y - e) / .6, (z - z3) / (z2 - z3)) for y, z in Q], .015)
    zh = 1.05 + dz * .75; box(t, xo, xo + s * .022, Y(d0 + .05), Y(d0 + .19), zh - .025, zh + .025, 'black', .006); pipe(t, [S(d0 + .06, zh, .02), S(d0 + .07, zh, .045), S(d0 + .19, zh, .045)], .011, 'steelk', 8, bend=.015)
    for z in (.72, 1.12, z2 - .05) if hi else (): pipe(t, [S(d1 + .012, z - .05, .010), S(d1 + .012, z + .05, .010)], .014, 'yel', 8)
    # внутрішній і задній бік
    if high:
        Q = Z.rounded([(yb + .22, 1.62), (3.62, 1.62), (3.42, 2.24), (yb + .22, 2.24)], .12, n3); pane(t, [(xi - s * .001, Y(y), z) for y, z in Q], (-s, 0, 0), 'cwin', [((y - yb - .2) / 1.3, (z - 1.6) / .66) for y, z in Q], .015)
        Q = Z.rounded([(xa + .12, 1.96), (xb - .12, 1.96), (xb - .12, 2.24), (xa + .12, 2.24)], .05, n3); pane(t, [(x, Y(yb) - q * .001, z) for x, z in Q], (0, -q, 0), 'cwin', [((x - xa) / w, .5 + (z - 1.96) / .6) for x, z in Q], .014)
        for k in range(6 if hi else 0): z = 1.18 + k * .035; box(t, xa + .42, xa + .62, 3.935, 3.952, z, z + .016, 'black', .003)
    elif q > 0: Q = Z.rounded([(yb + .55, 1.66 - .34), (3.66, 1.34), (3.50, 1.74), (yb + .55, 1.74)], .06, n3); pane(t, [(xi - s * .001, Y(y), z) for y, z in Q if True], (-s, 0, 0), 'cwin', [((y - yb - .5) / .9, (z - 1.3) / .46) for y, z in Q], .014)
    # дзеркала на дужках, шукач, водостік
    for k, x, sg in ((0, xo, s), (1, xi, -s)):
        if k and q < 0: continue
        zm = z0 + .52; yy = fr(zm); o = .20 if not k else .14; pipe(t, [(x - sg * .02, Y(fr(z0 + .02) - .03), z0 + .02), (x + sg * o, Y(yy + .10), z0 + .12), (x + sg * o, Y(yy + .12), zt - .08), (x - sg * .04, Y(y1 - .04), zt - .03)], .011, 'yel', 8, bend=.07); yy = fr(zm) + .13
        Z.rext(t, Z.rounded([(x + sg * o - .09, zm - .20), (x + sg * o + .09, zm - .20), (x + sg * o + .09, zm + .18), (x + sg * o - .09, zm + .18)], .035, n3), *sorted((Y(yy - .03), Y(yy + .04))), .014 if hi else 0, Z.flat('black'), 'y', 2 if hi else 0); flatface(t, [(x + sg * o + a, Y(yy - .032), zm + b) for a, b in ((-.075, -.185), (.075, -.185), (.075, .165), (-.075, .165))], (0, -q, 0), 'steelk')
    if hi: pipe(t, [S(yb + .05, zt - .015, .006), S(y1 - .05, zt - .015, .006)], .011, 'yel', 8)
    x = xo - s * .02; A.lamp(t, (x, Y(fr(z0 + .20) + .10), z0 + .24), (0, q, 0), .085, 'lamp', 'black', .10); pipe(t, [(x, Y(fr(z0 + .05) - .02), z0 + .06), (x, Y(fr(z0 + .2) + .05), z0 + .17)], .014, 'yel', 8)
    for tri in t.tris:                                                                       # завал зовнішнього боку всередину
        m.tris.append(tuple((V((p[0] - s * .10 * max(0, p[2] - z0) * np.clip((p[0] - xi) * s / w, 0, 1.4), p[1], p[2])), n, u) for p, n, u in tri))


def front(m):
    hi = not Z.LOW; cabin(m, 1, 1, LOWC, .55, W); cabin(m, 1, -1, HIGHC, -W, -.42, True)
    # капот між кабінами з жалюзі
    prism(m, [(YC - .02, .60), (3.92, .60), (3.92, 1.02), (3.84, 1.06), (3.10, 1.60), (YC - .02, ZD)], -.425, .555, r=0); sl = V((0, 1.06 - 1.60, 3.84 - 3.10)) * -1; sl = V((0, 3.84 - 3.10, 1.06 - 1.60)); sl /= np.linalg.norm(sl); nn = V((0, -sl[2], sl[1])); o = V((.065, 3.10, 1.60))
    flatface(m, [o + sl * a + V((x, 0, 0)) + nn * .004 for a, x in ((.10, -.40), (.86, -.40), (.86, .40), (.10, .40))], nn, 'dark')
    for k in range(10): a = .12 + k * .076; c = o + sl * a + nn * .012; b = c + sl * .058 + nn * .022; flatface(m, [c + (-.41, 0, 0), c + (.41, 0, 0), b + (.41, 0, 0), b + (-.41, 0, 0)], nn + sl * -.3, 'yel'); flatface(m, [b + (-.41, 0, 0), b + (.41, 0, 0), b + (.41, 0, 0) - nn * .030, b + (-.41, 0, 0) - nn * .030], sl, 'yel')
    for x in (-.42, 0, .42): pipe(m, [o + sl * .09 + V((x, 0, 0)) + nn * .02, o + sl * .88 + V((x, 0, 0)) + nn * .02], .016, 'yel', 8)
    for a in (.09, .88): pipe(m, [o + sl * a + V((-.42, 0, 0)) + nn * .02, o + sl * a + V((.42, 0, 0)) + nn * .02], .016, 'yel', 8)
    # смугастий бампер, фари, покажчики, вікна для стропів
    pl = lambda d: Z.rounded([(-W, 3.84), (W, 3.84), (W, 3.96 - d), (W - .10, 4.08 - d), (-W + .10, 4.08 - d), (-W, 3.96 - d)], .02, 2 if hi else 1); A.loft_z(m, [(z, pl(d)) for z, d in ((.40, .018), (.415, 0), (.94, 0), (.955, .018))], f_front); Z.rext(m, [(-.42, .93), (.55, .93), (.55, 1.02), (-.42, 1.02)], 3.86, 4.08, .01 if hi else 0, f_front, 'y', 1 if hi else 0)
    for x, r, g in ((1.12, .095, 'lamp'), (1.36, .055, 'amber'), (-1.22, .095, 'lamp'), (-1.42, .055, 'amber'), (-.66, .080, 'lamp')): A.lamp(m, (x, 4.082, .70), (0, 1, 0), r, g, 'black', .04)
    for x in (-.42, .42): box(m, x - .05, x + .05, 4.06, 4.088, .66, .76, 'dark', .004); [box(m, x + a - .006, x + a + .006, 4.07, 4.10, .65, .77, 'redp', .003) for a in (-.056, .056)]
    hitch(m, 1, 4.08); beacon(m, (-1.02, 2.72, 2.375), 'amber', 1.5); turn(m, [(.08, -.01), (.08, .012), (0, .014)], 'black', (-1.02, 2.72, 2.372), n=20)


def hitch(m, q, y):
    """зчіпний пристрій: плита, чотири вилки на двох рівнях, шворінь"""
    hi = not Z.LOW; Y = lambda a: q * (y + a); box(m, -.20, .20, Y(-.01), Y(.03), .44, 1.00, 'redp', .008)
    for z in (.50, .64, .80, .94):
        C = Z.rounded([(-.16, 0), (.16, 0), (.12, .16), (-.12, .16)], .05, 3 if hi else 1); A.loft_z(m, [(z - .018, [(x, Y(a)) for x, a in C]), (z + .018, [(x, Y(a)) for x, a in C])], Z.flat('redk'))
    for x in (-.17, .17): box(m, x - .012, x + .012, Y(.02), Y(.09), .46, .98, 'redp', .004)
    turn(m, [(0, -.02), (.030, -.015), (.030, .56), (.045, .565), (.045, .59), (0, .60)], 'steelk', (0, Y(.10), .45), n=16); pipe(m, [(.02, Y(.10), 1.03), (.10, Y(.10), 1.06), (.15, Y(.06), 1.02)], .008, 'steelk', 6, bend=.02)
    for x in (-.175, .175) if hi else (): [turn(m, [(.018, 0), (.018, .012), (0, .014)], 'steelk', (x * .92, Y(.03), z), (0, q, 0), 6) for z in (.57, .72, .87)]


def rear(m):
    hi = not Z.LOW; P = [(a if a < 3.8 else a + .16, b) for a, b in LOWC]; cabin_rear(m)
    prism(m, [(-2.34, .40), (-4.02, .40), (-4.08, .48), (-4.08, 1.62), (-3.98, 1.72), (-2.34, ZD)], -W, .62, r=.02, k=2)
    for a, b in ((-3.98, -3.46), (-3.42, -2.90), (-2.86, -2.40)):                             # шафки лівого борту
        for c, d in ((.50, .88), (.92, 1.30), (1.34, 1.64)): panel(m, W, -1, [(a, c), (b, c), (b, d), (a, d)]); A.knob(m, (-W - .010, (a + b) / 2, d - .07), (-1, 0, 0))
    box(m, -1.60, -.90, -3.0 - .75, -2.42, 1.70, 1.90, 'yel', .03)                             # підвищена кришка в кутку палуби
    # решітка, підніжки, ліхтарі в коробах, поручень, прожектор
    y = -4.08; box(m, -.36, .56, y - .008, y + .01, 1.10, 1.50, 'dark', .004)
    for k in range(7): z = 1.115 + k * .053; G = [(-.34, y - .012, z), (.54, y - .012, z), (.54, y - .050, z + .034), (-.34, y - .050, z + .034)]; flatface(m, G, (0, -.65, -.75), 'yel'); flatface(m, [(a, b - .002, c + .004) for a, b, c in G], (0, .65, .75), 'yel')
    for a, b in (((-.36, 1.10), (.56, 1.10)), ((-.36, 1.50), (.56, 1.50)), ((-.36, 1.10), (-.36, 1.50)), ((.56, 1.10), (.56, 1.50))): pipe(m, [(a[0], y - .03, a[1]), (b[0], y - .03, b[1])], .020, 'yel', 8)
    for z in (.62, .94, 1.26): box(m, -1.08, -.74, y - .13, y, z - .012, z + .012, 'steel', .005); [flatface(m, [(x + d * .004, y, z - .012), (x + d * .004, y - .12, z - .012), (x + d * .004, y, z - .11)], (d, 0, 0), 'yel') for x in (-1.06, -.76) for d in (-1, 1)]
    for x in (-1.36, 1.36):
        Z.rext(m, Z.rounded([(x - .22, .50), (x + .22, .50), (x + .22, .68), (x - .22, .68)], .02, 2 if hi else 1), y - .07, y + .01, .008 if hi else 0, Z.flat('yel'), 'y', 1 if hi else 0); g = 1 if x > 0 else -1
        for a, b, c in ((-.19, .02, 'lred'), (.03, .19, 'amber')): box(m, x + g * a, x + g * b, y - .085, y - .06, .53, .65, c, .008)
    for x in (-.42, .42): box(m, x - .05, x + .05, y - .010, y + .01, .66, .76, 'dark', .004)
    hitch(m, -1, 4.08)
    pipe(m, [(-1.52, -4.0, 1.68), (-1.52, -4.0, 2.28), (-1.52, -3.62, 2.28), (-1.52, -3.40, 1.88)], .016, 'yel', 10, bend=.08); pipe(m, [(-1.30, -3.98, 1.68), (-1.30, -3.98, 1.98)], .014, 'black', 8); A.lamp(m, (-1.30, -4.02, 2.05), (0, -1, 0), .085, 'lamp', 'black', .10)
    pipe(m, [(-.80, y - .01, 1.42), (-.80, y - .06, 1.44), (-.80, y - .06, 1.60), (-.80, y - .01, 1.62)], .012, 'yel', 8, bend=.02); pipe(m, [(-1.04, y - .01, 1.42), (-1.04, y - .06, 1.44), (-1.04, y - .06, 1.60), (-1.04, y - .01, 1.62)], .012, 'yel', 8, bend=.02)
    for s, x in ((-1, -1.45), (1, 1.42)): box(m, x - .18, x + .18, -2.352, -2.336, .16, .62, 'rubber', .004)


def cabin_rear(m):
    """задня кабіна: той самий профіль, зсунутий до кінця машини"""
    t = Mesh(); cabin(t, -1, 1, [(a - (.07 if a < 3 else 0), b) for a, b in LOWC], .62, W); m.tris += [tuple((V((p[0], p[1] - .14, p[2])), n, u) for p, n, u in tri) for tri in t.tris]


def salon(m):
    """по водійському місцю в кожній кабіні, у верхній - ще сидіння супровідника"""
    def post(x, z, q=1, L=.55):
        t = Mesh(); C.seat(t, x, 2.98, z, .46, .44, .58, head=True); C.wheel(t, x, 3.40, z + .42, .55, .21, L=L); Z.boxr(t, x - .42, x + .42, 3.52, 3.74, z - .02, z + .30, 'black', .03); C.dials(t, x, 3.518, z + .20, 5, .085); m.tris += [tuple((V((p[0], q * p[1] - .14 * (q < 0), p[2])), V((n[0], q * n[1], n[2])), u) for p, n, u in (tri if q > 0 else tri[::-1])) for tri in t.tris]
    post(1.10, .74); post(1.13, .74, -1); post(-1.02, 1.18); C.seat(m, -1.02, 2.48, 1.18, .46, .36, .50)


def tug(m): wheels(m); hull(m); front(m); rear(m)


def main(): textures(); C.export(K, 'vehicles/belaz7421_yellow', tug, ((False, 0, 350), (True, 350, 4000)), GL, BOX, ('side', 'plain', 'deck', 'rear'), 'plain', salon, extra=('yel', 'front'))


if __name__ == '__main__': main()
