"""Аеродромний пожежний автомобіль АА-8/60 на шасі КамАЗ-43118 із кабіною на дві двері з боку (vehicles/aa8_red).

Зразок - чотири заводські фото машини (pozhtechnika.ru) і її габаритна схема; бази 3,69 + 1,32 м, колія 2,05 м, висота й перед кабіни - за кресленням шасі КамАЗ-43118 (vmasshtabe.ru). Усе лише для перегляду.
Межі відсіків, вікон і смуг знято з бічного фото з поправкою на перспективу. Припущення: начиння між мостами й лафетний ствол узагальнені; написів, номерів і емблем немає.
Осі: x праворуч, y вперед, z вгору; початок координат на землі посередині довжини. Запуск: python make_aa8.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw

import make_aa60 as A
import make_skp11 as Z
import kamaz_cab as C_
from asset_kit import Kit, face, put, turn
from make_stand_equipment import box, pipe

V = np.array
REG = {'side': (0, 0, 1500, 560), 'rear': (1500, 0, 548, 420), 'cabs': (0, 560, 900, 600), 'cabf': (900, 560, 780, 600), 'deck': (0, 1160, 900, 400), 'plain': (900, 1160, 500, 300), 'shut': (1680, 420, 368, 340), 'wscreen': (1680, 760, 368, 200), 'dwin': (1680, 960, 368, 220), 'cwin': (1400, 1180, 220, 200),
       'red': (0, 1560, 1024, 48), 'white': (0, 1608, 1024, 48), 'steel': (0, 1656, 1024, 48), 'black': (0, 1704, 1024, 48), 'under': (0, 1752, 1024, 48), 'stripe': (0, 1800, 1024, 96), 'tyre': (1100, 1560, 300, 136), 'rim': (1400, 1560, 200, 136), 'lamp': (1620, 1180, 128, 128), 'rungs': (1760, 1180, 280, 120),
       **{k: (1100 + 50 * (i % 5), 1720 + 50 * (i // 5), 46, 46) for i, k in enumerate(('dark', 'amber', 'lred', 'blue', 'steelk', 'rubber', 'glass', 'redk', 'interior', 'seat', 'dash', 'chrome'))}}
K = Kit('aa8', REG, 2048, 2048, ('red', 'white', 'steel', 'black', 'under'), 860)
FA = 2.93; AX = (FA, FA - 3.69, FA - 5.01); RW = .59                                         # мости
W, YF, Y1, Y2, YB, ZT = 1.24, 1.36, .62, -2.57, -4.27, 2.80                                  # надбудова: півширина, перед, межі шаф, корма, дах
CR, ARC, AZ, DZ = FA - 1.27, .88, .59, .42                                                            # задня стінка кабіни, арка
ip = lambda a, b: (lambda z: float(np.interp(z, a, b)))
w = ip([1.23, 1.60, 2.06, 2.80, 2.87, 2.92, 2.95], [1.13, 1.155, 1.155, 1.06, 1.03, .96, .86])
yf_ = ip([1.23, 1.60, 2.02, 2.08, 2.80, 2.87, 2.92, 2.95], [1.29, 1.32, 1.32, 1.28, 1.05, 1.00, .92, .80])
yr_ = ip([1.23, 2.80, 2.90, 2.95], [0, 0, .04, .12])
def yf(z): return FA + yf_(z)


def f_side(p, n, c):
    if abs(n[0]) > .5: return Z.uv('side', (p[1] - YB) / (YF - YB), (p[2] - .75) / 2.10)
    return Z.uv('rear', (p[0] + W) / (2 * W), (p[2] - 1.0) / 1.85) if abs(n[1]) > .6 else Z.uv('deck', (p[1] - YB) / (YF - YB), (p[0] + W) / (2 * W))


def f_cab(p, n, c):
    if abs(n[0]) > max(abs(n[1]), abs(n[2])): return Z.uv('cabs', (p[1] - CR + .02) / 2.70, (p[2] - 1.20) / 1.80)
    if n[1] > .4: return Z.uv('cabf', (p[0] + 1.17) / 2.34, (p[2] - 1.20) / 1.80)
    return Z.uv('plain', (p[0] + 1.17) / 2.34, (p[1] - CR) / 2.70 if abs(n[2]) > .5 else (p[2] - 1.2) / 1.8)


class Fine:
    """ImageDraw у вчетверо більшому масштабі: краї без сходинок"""
    def __init__(self, d, q): self.d, self.q = d, q
    def _p(self, P): return [(x * self.q, y * self.q) for x, y in P]
    def polygon(self, P, **k): self.d.polygon(self._p(P), **k)
    def line(self, P, width=1, **k): self.d.line(self._p(P), width=width * self.q, **k)


def smooth(k, fn, q=4):
    s = K.cut(K.rgb, k); h, w = s.shape[:2]; im = Image.fromarray(s.clip(0, 255).astype(np.uint8)).resize((w * q, h * q), Image.BICUBIC); fn(Fine(ImageDraw.Draw(im), q), w, h); s[:] = np.asarray(im.resize((w, h), Image.BOX)).astype(float)


def textures():
    red = V((178, 24, 22)); wh = (222, 222, 216)
    for k in ('side', 'rear', 'cabs', 'cabf', 'plain'): K.paint(k, red, 9, .012, 140, 0, .02)
    K.paint('red', red, 9, 0, 130); K.paint('white', wh, 9, .05, 110); K.paint('steel', (166, 168, 168), 9, .05, 130, 150); K.paint('black', (36, 36, 35), 9, .08, 55); K.paint('under', (40, 39, 36), 9, .2, 40)
    K.paint('deck', (150, 152, 150), 9, .14, 90, 70); _, _, a, b = REG['deck']; yy, xx = np.mgrid[0:b, 0:a]; K.cut(K.rel, 'deck')[:] += ((((xx + yy) % 16 < 4) & ((xx - yy) % 32 < 14)) | (((xx - yy) % 16 < 4) & ((xx + yy) % 32 >= 16))) * 1.4
    for k in ('side', 'cabs', 'cabf', 'rear'): h = REG[k][3]; K.blend(k, np.clip(np.linspace(-1.9, 1, h), 0, 1)[:, None] * np.clip(K.n(k, 8) * .3 + .5, 0, 1) * .22, (118, 96, 82))
    def px(k, u0, du, z0, dz):
        _, _, a, b = REG[k]; return lambda y, z: ((y - u0) / du * a, (1 - (z - z0) / dz) * b)
    S = px('side', YB, YF - YB, .75, 2.10)
    def sd(d, a, b):                                                                         # біла смуга посередині борту, шви люків у нижньому поясі
        d.rectangle([*S(Y2 + .06, 2.27), *S(Y1 - .06, 2.02)], fill=wh)
        for y0, y1, z0, z1 in ((.10, .70, .84, 1.50), (-3.66, -3.06, 1.11, 1.50), (-4.22, -3.70, 1.11, 1.50)): d.rectangle([*S(y0, z1), *S(y1, z0)], outline=(92, 14, 13), width=2)
    K.draw('side', sd)
    C = px('cabs', CR - .02, 2.70, 1.20, 1.80); Y = lambda q: FA + q
    def cd(d, a, b):                                                                         # білі передні двері за швами kamaz_cab
        d.polygon([C(*q) for q in [(Y(-.060), 1.25), (Y(.965), 1.25), (Y(.965), 1.80 + DZ), (Y(.759), 2.398 + DZ), (Y(-.060), 2.398 + DZ)]], fill=wh)
    smooth('cabs', cd); F = px('cabf', -1.17, 2.34, 1.20, 1.80)
    def fr(d, a, b):
        for x in (-.155, .035): d.rectangle([*F(x, 2.085), *F(x + .12, 1.755)], fill=wh)
    K.draw('cabf', fr); R_ = px('rear', -W, 2 * W, 1.0, 1.85)
    def rd(d, a, b):
        for x in (-.17, .05): d.rectangle([*R_(x, 2.42), *R_(x + .12, 1.36)], fill=wh)
    K.draw('rear', rd)
    # рулонні штори: вузькі рейки
    K.paint('shut', (196, 200, 202), 9, .03, 130, 120); _, _, a, b = REG['shut']; q = np.arange(b) % 17; K.cut(K.rel, 'shut')[:] += (np.sin(q / 17 * math.pi) * 2.4)[:, None]; K.cut(K.rgb, 'shut')[:] *= (1 - .30 * (q < 2))[:, None, None]
    A.glass(K, 'wscreen', (.12, .62)); A.glass(K, 'dwin', (.36,)); A.glass(K, 'cwin', (.30,)); A.tyre_tex(K, (34, 34, 33)); K.paint('rungs', (170, 172, 172), 9, .04, 120, 140)
    K.paint('stripe', red, 9, 0, 130); g = K.cut(K.rgb, 'stripe'); a = g.shape[1]; g[:, :a // 2] = V(wh)
    K.fill('lamp', (208, 214, 214), 240); yy, xx = np.mgrid[0:128, 0:128]; r = np.hypot(xx - 64, yy - 64) / 64; K.cut(K.rgb, 'lamp')[:] *= np.where(r > .94, .45, np.where(r < .30, 1.12, 1 - .12 * ((xx % 10) < 2)))[..., None]
    for k, c, g in (('dark', (14, 14, 13), 12), ('amber', (228, 124, 24), 210), ('lred', (160, 18, 16), 210), ('blue', (26, 60, 190), 235), ('steelk', (126, 128, 128), 130), ('rubber', (28, 28, 27), 30), ('glass', (150, 168, 176), 240), ('interior', (74, 74, 68), 40), ('seat', (58, 46, 38), 30), ('dash', (40, 40, 38), 60), ('chrome', (186, 190, 194), 220), ('redk', tuple(red), 120)): K.fill(k, c, g)
    K.cut(K.alpha, 'glass')[:] = 72; K.save()


# ---------------------------------------------------------------- засоби
def flatface(m, P, n, reg):
    P = [V(p, float) for p in P]; k = np.dot(np.cross(P[1] - P[0], P[2] - P[0]), n) > 0; U = [(0, 0), (1, 0), (1, 1), (0, 1)]
    face(m, P if k else P[::-1], n, [Z.uv(reg, *u) for u in (U if k else U[::-1])])


def pane(m, pts, n, reg, uvs, r=.016, frame='rubber'):
    """шибка: опукла грань на поверхні й гумовий ущільнювач по краю"""
    n = V(n, float); n /= np.linalg.norm(n); P = [V(p, float) + n * .004 for p in pts]; i = len(P) // 4; k = np.dot(np.cross(P[i] - P[0], P[2 * i] - P[0]), n) > 0; I = range(len(P)) if k else range(len(P))[::-1]
    face(m, [P[j] for j in I], n, [Z.uv(reg, *uvs[j]) for j in I]); q = [tuple(p + n * .003) for p in P]; pipe(m, q + q[:1], r, frame, 8, bend=0, caps=False)


def xbox(m, P, x0, x1, f, r=.012):
    """тіло з профілем (y, z), витягнуте вздовж x"""
    Z.rext(m, P, min(x0, x1), max(x0, x1), 0 if Z.LOW else r, f, 'x', 0 if Z.LOW or not r else 1)


def beacon(m, p, reg, s=1.): turn(m, [(.062 * s, -.005), (.062 * s, .020), (.050 * s, .026), (.052 * s, .10 * s), (.042 * s, .125 * s), (0, .135 * s)], reg, p, n=20)


# ---------------------------------------------------------------- шасі
def chassis(m):
    hi = not Z.LOW; A.DISC, A.NL = None, 18; A.R, A.TR, A.HW = .75, 0, .255
    for y in AX:
        for s in (-1, 1): put(m, A.wheel, s, 0, at=(s * 1.025, y, 0), s=RW / .75)
        pipe(m, [(-.82, y, RW), (.82, y, RW)], .075, 'under', 14); turn(m, [(0, -.20), (.15, -.17), (.20, 0), (.15, .17), (0, .20)], 'under', (-.08, y, RW), (0, 1, 0), 18)
        for s in (-1, 1) if hi else ():
            if y == FA: [pipe(m, [(s * .52, y + a, .86), (s * .52, y + b, .80), (s * .52, y - b, .80), (s * .52, y - a, .86)], .022, 'under', 8, bend=.1) for a, b in ((.72, .2), (.60, .18))]; pipe(m, [(s * .60, y + .22, .62), (s * .56, y + .30, 1.15)], .032, 'under', 10)
    for s in (-1, 1):
        box(m, s * .35, s * .43, -4.16, FA + 1.25, .90, 1.16, 'under', .012)
        pipe(m, [(s * .56, AX[1] + .1, .62), (s * .56, (AX[1] + AX[2]) / 2, .92), (s * .56, AX[2] - .1, .62)], .045, 'under', 10, bend=.3); box(m, s * .46, s * .64, (AX[1] + AX[2]) / 2 - .12, (AX[1] + AX[2]) / 2 + .12, .74, 1.02, 'under', .02)
    for y in (FA + 1.15, 1.9, .9, -.3, -1.42, -2.7, -4.05): box(m, -.36, .36, y - .05, y + .05, .94, 1.14, 'under', .01)
    pipe(m, [(0, FA - .3, .78), (0, AX[2], .70)], .05, 'under', 12); box(m, -.34, .34, FA - .75, FA + 1.0, .78, 1.22, 'under', .05); box(m, -.26, .26, FA - 2.2, FA - 1.6, .62, 1.0, 'under', .05)
    # паливний бак ліворуч, ящик АКБ і ресивери праворуч, підніжки
    Z.rext(m, Z.rounded([(-1.16, .62), (-.50, .62), (-.50, 1.22), (-1.16, 1.22)], .08, 4 if hi else 1), .78, 1.42, .02 if hi else 0, Z.flat('black'), 'y', 2 if hi else 0); turn(m, [(.05, 0), (.05, .03), (0, .035)], 'steelk', (-1.0, 1.02, 1.22), n=16)
    for y in (.92, 1.28): Z.rext(m, Z.rounded([(-1.172, .61), (-.49, .61), (-.49, 1.232), (-1.172, 1.232)], .085, 4 if hi else 1), y - .02, y + .02, 0, Z.flat('steelk'), 'y', 0)
    box(m, .52, 1.14, 1.00, 1.42, .70, 1.24, 'black', .02); box(m, 1.135, 1.15, 1.04, 1.38, .74, 1.20, 'black', .005); box(m, .50, .60, 1.0, 1.66, 1.08, 1.16, 'under', .01)
    for x in (.72, 1.0): turn(m, [(0, -.24), (.09, -.22), (.12, -.17), (.12, .17), (.09, .22), (0, .24)], 'black', (x, .86 - .02, .82), (0, 1, 0), 18); box(m, x - .02, x + .02, .72, .96, .93, 1.10, 'under', .005)
    box(m, .45, 1.05, .80, .88, 1.06, 1.12, 'under', .008)
    for s in (-1, 1):
        box(m, s * .98, s * 1.22, .86, 1.58, .52, .545, 'steel', .006); [pipe(m, [(s * 1.17, y, .54), (s * 1.17, y, 1.50)], .014, 'black', 8) for y in (.92, 1.52)]; box(m, s * 1.178, s * 1.215, .90, 1.54, 1.02, 1.045, 'steel', .006)                                  # підніжки до кабіни й шафи
        for y in (AX[2] - .66,): box(m, s * .80, s * 1.22, y - .008, y + .008, .36, 1.12, 'rubber', .004)                                                                          # бризковик
    pipe(m, [(1.0, CR - .16, 1.0), (1.0, CR - .16, 2.62)], .055, 'black', 14); turn(m, [(.075, 0), (.10, .05), (.10, .30), (.06, .34), (0, .35)], 'black', (1.0, CR - .16, 2.60), n=20)                                                                    # забір повітря
    pipe(m, [(-.95, CR - .16, .80), (-.95, CR - .16, 2.30), (-.95, CR - .10, 2.48)], .05, 'steelk', 14, bend=.06); box(m, -1.03, -.87, CR - .24, CR - .08, 1.2, 2.1, 'black', .03)                                                                                # випуск у кожусі
    box(m, -.90, .90, CR - .27, CR - .03, 1.06, 1.22, 'under', .02); [pipe(m, [(x, CR + .02, 1.6 + x * .2), (x + .05, CR - .15, 1.35), (x, CR - .32, 1.62)], .022, 'rubber', 8, bend=.06) for x in (-.5, -.3, .2, .45)] if hi else None


# ---------------------------------------------------------------- кабіна
def cab(m, g=None):
    """дворядна кабіна: kamaz_cab з подовженням; на даху балка з маяками"""
    hi = not Z.LOW; C_.build(m, g, hi, FA, f_cab, dz=DZ, crew=True, back=-1.27, vents=False, front=False)
    for s in (-1, 1): beacon(m, (s * .84, FA + .22, 2.955), 'amber'); Z.rext(m, Z.rounded([(FA + .40, 3.03), (FA + .62, 3.03), (FA + .62, 3.13), (FA + .40, 3.13)], .03, 3 if hi else 1), *sorted((s * .10, s * .72)), .02 if hi else 0, Z.flat('blue'), 'x', 2 if hi else 0); box(m, s * .60, s * .66, FA + .47, FA + .55, 2.95, 3.04, 'steelk', .004)
    box(m, -.10, .10, FA + .41, FA + .61, 3.02, 3.12, 'steelk', .01); box(m, -.76, .76, FA + .44, FA + .58, 3.005, 3.03, 'steelk', .006); box(m, -.30, .30, FA - .75, FA - .25, 2.965, 2.995, 'redk', .015); pipe(m, [(.62, FA - .55, 2.94), (.62, FA - .75, 3.60)], .005, 'black', 6)
    for s in (-1, 1):                                                                        # шукач на кронштейні біля стояка
        pipe(m, [(s * 1.17, FA + .93, 2.07), (s * 1.27, FA + 1.00, 2.10), (s * 1.27, FA + 1.02, 2.19)], .012, 'steelk', 8, bend=.03); A.lamp(m, (s * 1.27, FA + 1.07, 2.26), (0, 1, 0), .085, 'lamp', 'steelk', .10)


def bumper(m):
    hi = not Z.LOW; P = [(-1.24, FA + 1.02), (-1.24, FA + 1.26), (-1.10, FA + 1.42), (1.10, FA + 1.42), (1.24, FA + 1.26), (1.24, FA + 1.02), (1.10, FA + 1.02), (-1.10, FA + 1.02)]
    sc = lambda d: Z.rounded([(x * (1 - d * .5), y - d if y > FA + 1.1 else y) for x, y in P], .03, 3 if hi else 1); A.loft_z(m, [(z, sc(d)) for z, d in ((.78, .025), (.80, 0), (1.06, 0), (1.085, .02))], lambda p, n, c: Z.uv('white', (p[0] + 1.3) / 3, .5)); y = FA + 1.42
    for s in (-1, 1):
        A.lamp(m, (s * .98, y - .004, .93), (0, 1, 0), .062, 'amber'); Z.rext(m, Z.rounded([(s * .66, .84), (s * .86, .84), (s * .86, 1.01), (s * .66, 1.01)], .02, 2 if hi else 1), y - .02, y + .006, 0, Z.flat('white'), 'y', 0); flatface(m, [(s * a, y + .008, z) for a, z in ((.69, .865), (.83, .865), (.83, .985), (.69, .985))], (0, 1, 0), 'steelk')
        pipe(m, [(s * .40, y - .10, .80), (s * .40, y - .04, .56), (s * .56, y - .04, .56), (s * .56, y - .10, .80)], .014, 'black', 8, bend=.04); box(m, s * .44, s * .52, y - .03, y + .05, .86, .99, 'black', .012); box(m, s * .34, s * .44, FA + 1.0, y - .03, .86, 1.0, 'under', .01)
    for q, z in ((1.33, 1.135), (1.20, 1.135)):                                              # всмоктувальні рукави над бампером
        turn(m, [(0, -1.06), (.052, -1.05), (.052, -.94), (.044, -.93), (.044, .93), (.052, .94), (.052, 1.05), (0, 1.06)], 'black', (0, FA + q, z), (1, 0, 0), 18)
        for x in np.arange(-.85, .86, .10) if hi else (): turn(m, [(.048, -.010), (.048, .010)], 'rubber', (x, FA + q, z), (1, 0, 0), 14)
    for x in (-.7, 0, .7): box(m, x - .02, x + .02, FA + 1.13, FA + 1.40, 1.075, 1.192, 'steelk', .005)


# ---------------------------------------------------------------- надбудова
def shutter(m, o, u, n, B, H):
    """рулонна штора: рамка, полотно, ручка-поперечина з замком"""
    hi = not Z.LOW; o, u, n = V(o, float), V(u, float), V(n, float); e = V((0, 0, 1.)); X = lambda a, b, d: o + u * a + e * b + n * d
    flatface(m, [X(a, b, .006) for a, b in ((-B / 2, 0), (B / 2, 0), (B / 2, H), (-B / 2, H))], n, 'shut')
    for a, b, c, d in ((-B / 2, 0, -B / 2, H), (B / 2, 0, B / 2, H), (-B / 2, H, B / 2, H), (-B / 2, 0, B / 2, 0)): pipe(m, [X(a, b, .010), X(c, d, .010)], .016, 'steel', 8)
    if hi: pipe(m, [X(-B * .28, .06, .03), X(B * .28, .06, .03)], .011, 'black', 8); [pipe(m, [X(a, .06, .005), X(a, .06, .03)], .009, 'black', 6) for a in (-B * .28, B * .28)]; turn(m, [(.028, 0), (.028, .02), (0, .024)], 'black', tuple(X(0, .09, .006)), tuple(n), 14); pipe(m, [X(0, .09, .03), X(.07, .10, .032)], .008, 'black', 6)


def body(m):
    hi = not Z.LOW; r = .03; nc = 3 if hi else 1
    for a, b in ((Y1, YF), (YB + .22, Y2)): Z.rext(m, Z.rounded([(-W, 1.53), (W, 1.53), (W, ZT), (-W, ZT)], r, nc), a, b, .012 if hi else 0, f_side, 'y', 1 if hi else 0)
    Z.rext(m, Z.rounded([(-W, 1.53), (W, 1.53), (W, 2.37), (1.13, 2.70), (1.08, 2.74), (-1.08, 2.74), (-1.13, 2.70), (-W, 2.37)], .02, nc), Y2 - .01, Y1 + .01, 0, f_side, 'y', 0)
    for s in (-1, 1):
        # нижній пояс із прорізом над візком, біла облямівка прорізу
        for P in ([(-.17, 1.40), (-.02, .79), (.75, .79), (.75, 1.54), (-.17, 1.54)], [(YB + .22, 1.07), (-2.87, 1.07), (-2.72, 1.40), (-2.72, 1.54), (YB + .22, 1.54)], [(-2.73, 1.40), (-.16, 1.40), (-.16, 1.54), (-2.73, 1.54)]): xbox(m, P, s * .74, s * W, f_side, .0)
        for P in ([(-.17, 1.40), (-.02, .80), (.11, .80), (.11, 1.53), (-.17, 1.53)], [(-3.02, 1.08), (-2.87, 1.08), (-2.72, 1.40), (-2.72, 1.53), (-3.02, 1.53)], [(-2.72, 1.385), (-.17, 1.385), (-.17, 1.53), (-2.72, 1.53)]): xbox(m, P, s * (W - .01), s * (W + .010), lambda p, n, c: Z.uv('white', (p[1] + 4) / 8, .5), .003)
        xbox(m, [(YB, 1.07), (YB + .22, 1.07), (YB + .22, ZT), (YB, ZT)], s * .60, s * W, f_side, .012)                                                                                     # бокові стовпи корми
        shutter(m, (s * W, (Y1 + YF) / 2 - .01, 1.57), (0, -s, 0), (s, 0, 0), .60, 1.10); shutter(m, (s * W, -3.40, 1.60), (0, -s, 0), (s, 0, 0), 1.30, 1.06)
        pipe(m, [(s * (W + .004), y, 2.37) for y in (Y2, Y1)], .012, 'red', 8); pipe(m, [(s * (W + .004), y, 1.545) for y in (YB + .02, YF - .02)], .010, 'red', 8)
        if hi:
            for y in (Y1 + .02, Y2 - .02): pipe(m, [(s * W, y, 1.95), (s * (W + .05), y, 1.98), (s * (W + .05), y, 2.22), (s * W, y, 2.25)], .011, 'red', 8, bend=.03)       # поручні біля шаф
            for y, z in ((.60, 1.42), (-3.12, 1.44), (-3.76, 1.44)): box(m, s * W, s * (W + .010), y - .04, y + .04, z - .03, z + .03, 'steelk', .004)
            for y in np.arange(YB + .35, YF, .62): box(m, s * (W - .002), s * (W + .008), y - .035, y + .035, 1.555, 1.580, 'amber', .003) if not (-2.7 < y < -.1) else None
        # поручні й релінг даху
        for a, b in ((Y1 + .06, YF - .06), (Y2 + .05, Y1 - .05), (YB + .28, Y2 - .05)):
            k = 2 if b - a < 1.6 else 4; z = ZT if not a > Y2 + .04 or a > Y1 else 2.74; x = s * (1.16 if z == ZT else 1.06); pipe(m, [(x, a, z), (x, a, 2.96), (x, b, 2.96), (x, b, z)], .015, 'red', 8, bend=.06); [pipe(m, [(x, y, z), (x, y, 2.96)], .012, 'red', 8) for y in np.linspace(a, b, k + 1)[1:-1]]
        # кормова драбина
        xs = (s * .70, s * 1.12); [pipe(m, [(x, YB + .01, 1.16), (x, YB - .09, 1.18), (x, YB - .09, 2.92), (x, YB + .10, 2.92), (x, YB + .10, ZT)], .016, 'red', 10, bend=.05) for x in xs]; [pipe(m, [(xs[0], YB - .09, z), (xs[1], YB - .09, z)], .013, 'red', 8) for z in np.arange(1.28, 2.85, .27)]
        pipe(m, [(s * .60, YB + .10, 1.30), (s * .52, YB + .02, 1.02), (s * .70, YB + .02, .97), (s * 1.16, YB + .02, .99)], .05, 'red', 14, bend=.10); turn(m, [(.062, 0), (.062, .07), (.045, .08), (.045, .11), (0, .112)], 'steelk', (s * 1.15, YB + .02, .99), (s, 0, 0), 18)                # напірні патрубки
    # ніша корми: стулка зі смугами, козирок із ліхтарями
    y = YB + .22; flatface(m, [(-.60, y + .01, 1.07), (.60, y + .01, 1.07), (.60, y + .01, 1.54), (-.60, y + .01, 1.54)], (0, -1, 0), 'redk'); Z.rext(m, Z.rounded([(-.55, 1.12), (.55, 1.12), (.55, 2.50), (-.55, 2.50)], .03, nc), y - .025, y + .005, .006 if hi else 0, f_side, 'y', 1 if hi else 0)
    for x in (-.35, .35): pipe(m, [(x - .06, y - .03, 2.49), (x + .06, y - .03, 2.49)], .014, 'steelk', 8)
    pipe(m, [(-.09, y - .03, 1.22), (-.09, y - .06, 1.22), (.09, y - .06, 1.22), (.09, y - .03, 1.22)], .010, 'steelk', 8, bend=.015)
    Z.rext(m, [(y + .02, 2.66), (YB - .10, 2.60), (YB - .10, 2.63), (y + .02, 2.74)], -.60, .60, 0, Z.flat('redk'), 'x', 0); beacon(m, (-.34, y + .16, ZT), 'blue', 1.1); beacon(m, (.36, y + .16, ZT), 'amber', 1.1); A.lamp(m, (0, y + .10, ZT + .10), (0, -1, 0), .08, 'lamp', 'black', .08); pipe(m, [(0, y + .14, ZT), (0, y + .14, ZT + .08)], .014, 'black', 8)
    # задній брус із ліхтарями, відкидна підніжка
    box(m, -1.20, 1.20, YB - .06, YB + .03, .80, .91, 'white', .012)
    for s in (-1, 1):
        box(m, s * .33, s * .44, YB - .0, YB + .30, .84, 1.14, 'under', .01); box(m, s * .84, s * 1.21, YB - .085, YB - .055, .795, .915, 'black', .006); [box(m, s * a, s * b, YB - .098, YB - .08, .808, .902, g, .005) for a, b, g in ((.86, .97, 'lred'), (.98, 1.09, 'lred'), (1.10, 1.195, 'amber'))]
        pipe(m, [(s * .42, YB, .82), (s * .42, YB - .06, .56)], .014, 'black', 8)
    box(m, -.44, .44, YB - .16, YB + .02, .545, .57, 'steel', .006); box(m, -.06, .06, YB - .16, YB + .05, .70, .84, 'black', .02)


def roof(m):
    """лафетний ствол, драбина, рукави, люки цистерни"""
    hi = not Z.LOW; y = 1.02; z = ZT
    turn(m, [(.16, -.01), (.16, .03), (.09, .04), (.09, .16), (.12, .17), (.12, .21), (.08, .22), (.08, .30)], 'red', (0, y, z), n=24); g = V((0, y, z + .36)); d = V((0, math.cos(.06), math.sin(.06)))
    for s in (-1, 1): box(m, s * .085, s * .11, y - .06, y + .06, z + .22, z + .42, 'red', .01)
    turn(m, [(0, -.34), (.06, -.33), (.07, -.28), (.07, .10), (.09, .11), (.09, .16), (.065, .17), (.060, .78), (.085, .80), (.085, .95), (.070, .95)], 'red', tuple(g), tuple(d), 24); Z.revolve(m, [(.070, .95), (.060, .80), (0, .79)], g, d, Z.flat('dark'), 20 if hi else 8, caps=False, face='in')
    for s in (-1, 1): pipe(m, [g + (s * .05, -.15, 0), g + (s * .20, -.30, .06), g + (s * .24, -.52, .20)], .013, 'black', 8, bend=.06)
    for s in (-1, 1): turn(m, [(0, -.30), (.055, -.28), (.065, -.22), (.065, .20), (.05, .24), (0, .25)], 'red', (s * .52, y + .02, z + .10), (1, 0, 0), 20); [pipe(m, [(s * .52 + q, y + .02, z), (s * .52 + q, y + .02, z + .06)], .018, 'redk', 8) for q in (-.18, .18)]
    # сходова драбина на кронштейнах
    x0, x1, zz = -.98, -.56, 2.93
    for x in (x0, x1): box(m, x - .016, x + .016, YB + .35, Y1 - .10, zz - .03, zz + .03, 'steel', .005); box(m, x + .04 * (1 if x < -.7 else -1) - .012, x + .04 * (1 if x < -.7 else -1) + .012, YB + .60, Y1 - .30, zz + .035, zz + .085, 'steel', .005)
    for yy in np.arange(YB + .50, Y1 - .15, .33 if hi else 1.0): pipe(m, [(x0, yy, zz), (x1, yy, zz)], .012, 'steel', 8)
    for yy in (YB + .75, -1.6, Y1 - .45): pipe(m, [(x0 - .03, yy, ZT - .065), (x0 - .03, yy, zz - .04), (x1 + .03, yy, zz - .04), (x1 + .03, yy, ZT - .065)], .014, 'red', 8, bend=.02)
    # гофровані рукави дугами, люки
    for x, yy in ((.52, .28), (.74, .20)): pipe(m, [(x, yy, 2.74), (x, yy + .02, 3.08), (x, yy - .32, 3.12), (x, yy - .40, 2.80), (x, yy - 1.5, 2.80)], .042, 'rubber', 12, bend=.14)
    for yy in (-.55, -1.75): turn(m, [(.30, -.02), (.30, .07), (.32, .075), (.32, .10), (.28, .12), (0, .135)], 'redk', (.10, yy, 2.74), n=30); pipe(m, [(.02, yy, 2.86), (.02, yy, 2.91), (.18, yy, 2.91), (.18, yy, 2.86)], .010, 'steelk', 8, bend=.02); [turn(m, [(.022, 0), (.022, .03), (0, .034)], 'steelk', (.10 + .31 * math.cos(t), yy + .31 * math.sin(t), 2.82), n=8) for t in np.linspace(0, 5.2, 6)] if hi else None
    box(m, .35, 1.0, YB + .55, Y2 - .25, ZT, ZT + .16, 'redk', .02); [box(m, x - .03, x + .03, YB + .535, YB + .56, ZT + .08, ZT + .13, 'steelk', .005) for x in (.50, .85)]


def truck(m): chassis(m); cab(m); bumper(m); body(m); roof(m)
def panes(m): cab(Z.Mesh(), m)


def main(): textures(); K.export('vehicles/aa8_red', truck, ((False, 0, 350), (True, 350, 4000)), glass=panes)


if __name__ == '__main__': main()
