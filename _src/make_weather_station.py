"""Метеомайданчик і прилади (weather_station/*): психрометрична будка, опадомір Третьякова, плювіограф П-2, геліограф,
ожеледний станок, снігомірна рейка, щогла з флюгером Вільда, драбинка спостерігача, огорожі й готові майданчики 22 x 19 та 26 x 26 м.

План 22 x 19 м узято з Дрогобича (UKMD): огорожа, хвіртка біля південно-західного кута, щогла в північно-західному. Форми приладів - за фото
діючих станцій (Полтава, Бахмут, Іжевськ, навчальна станція ОДУ): будка на розхилених ніжках і окрема драбинка з поруччям, що її не торкається,
дверцята на північ; приймальні посудини опадоміра й плювіографа - на висоті 2 м; флюгер Вільда з клином-вітрилом, кулею-противагою
і дошкою на дузі зі штифтами. Розміри дрібних деталей зняті з фото, точність 3-5 см.
Осі: x схід, y північ, z вгору; початок у центрі на землі. Запуск: python make_weather_station.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from asset_kit import Kit, Z, face, put, sheet, turn, wall
from make_stand_equipment import box, pipe
from xpobj import Mesh

LONG = ('white', 'galv', 'dark', 'black', 'wood', 'rail', 'red', 'zinc')
REG = {'mesh': (16, 16, 512, 280), 'louvre': (560, 0, 256, 256), 'soil': (832, 0, 512, 512), 'plank': (1360, 0, 512, 256), 'sign': (1360, 272, 512, 256), 'stake': (1888, 0, 64, 1024),
       'conc': (560, 272, 256, 256), 'roof': (0, 320, 512, 208), 'cabinet': (0, 1152, 512, 384), 'glass': (1968, 0, 64, 64), 'shade': (1968, 80, 64, 64),
       **{k: (0, 544 + 72 * i, 1024, 64) for i, k in enumerate(LONG)}}
BLUE = (28, 58, 120)
SQ = ((0, 0), (1, 0), (1, 1), (0, 1))
rng = np.random.default_rng(5)


def font(s, w=650, wd=90): f = ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf', s); f.set_variation_by_axes([w, wd]); return f


def textures(K):
    # сітка-рабиця: комірка 5 см, 2 м на 512 px, навколо прозоре поле
    x, y, w, h = REG['mesh']; K.alpha[:y + h + 14, :x + w + 14] = 0; S = 4; im = Image.new('L', (w * S, h * S), 0); d = ImageDraw.Draw(im); p = w * S / 40
    for i in range(-40, 82): d.line([(i * p, 0), (i * p + h * S, h * S)], fill=255, width=7); d.line([(i * p, h * S), (i * p + h * S, 0)], fill=255, width=7)
    K.rgb[:y + h + 14, :x + w + 14] = (104, 106, 102); K.fill('mesh', (112, 114, 110), 70, 90, .05, .08)
    K.blend('mesh', np.clip(K.n('mesh', 30) * .5 + np.linspace(-.5, .5, h)[:, None], 0, .8), (112, 72, 44)); K.cut(K.alpha, 'mesh')[:] = np.clip(np.asarray(im.resize((w, h), Image.BOX)).astype(float) * 1.7, 0, 255)
    W = (222, 222, 214); K.paint('white', W, 1.85, .05, 60); K.paint('roof', W, 1.95, .10, 45); K.paint('galv', (158, 162, 163), 2.3, .08, 100, 140); K.paint('zinc', (134, 139, 141), 2.2, .12, 85, 120)
    K.paint('dark', (62, 66, 68), 1.9, .10, 70, 60); K.paint('black', (34, 35, 36), 2.1, .08, 80); K.paint('rail', (72, 80, 82), 1.5, .10, 60); K.paint('red', (170, 42, 32), 2.0, .08, 70); K.wood('wood', (150, 138, 118)); K.concrete('conc')
    K.fill('glass', (74, 90, 98), 250); K.fill('shade', (78, 80, 76), 25)
    K.paint('louvre', W, 2.2, .06, 50); q = np.arange(256) / 256 * 15 % 1; K.cut(K.rgb, 'louvre')[:] *= (.52 + .50 * np.clip(q * 1.6, 0, 1))[:, None, None]
    K.paint('cabinet', (150, 154, 154), 2.2, .10, 80, 70, .10); K.lines('cabinet', us=(.30, .70), w=3, dark=.5); K.lines('cabinet', vs=(.06, .94), w=2, dark=.7)
    K.fill('soil', (104, 84, 62), 10, 0, .09, .07); K.cut(K.rel, 'soil')[:] += K.n('soil', 3) * 1.4 + K.n('soil', 9) * 2
    K.blend('soil', np.clip(K.n('soil', 4) - 1.2, 0, 1) * .6, (70, 56, 42)); K.blend('soil', np.clip(K.n('soil', 2) - 2.0, 0, 1), (150, 140, 122))
    K.wood('plank', (146, 136, 118), 7, 'y'); K.blend('plank', np.clip(K.n('plank', 24) * .4 - .1, 0, .4), (104, 102, 84)); K.fill('stake', (228, 228, 220), 40, 0, .02, .03)

    def st(d, w, h):
        for i in range(20):
            b = h - i * h / 20; a = (0, w / 2) if i % 2 else (w / 2, w); c = (w / 2, w) if i % 2 else (0, w / 2)
            d.rectangle([a[0], b - h / 20, a[1], b - h / 40], fill=(24, 24, 24)); d.rectangle([c[0], b - h / 40, c[1], b], fill=(24, 24, 24))
            if i: d.text(((a[0] + a[1]) / 2, b - h / 80), str(i), font=font(24, 700, 75), fill=(24, 24, 24), anchor='mm')   # дециметри від землі

    def sign(d, w, h):
        d.rectangle([10, 10, w - 11, h - 11], outline=BLUE, width=7); d.text((w / 2, 96), 'МЕТЕОМАЙДАНЧИК', font=font(62, 700, 78), fill=BLUE, anchor='mm'); d.text((w / 2, 174), 'ВХІД ЗАБОРОНЕНО', font=font(44, 600, 80), fill=(164, 34, 28), anchor='mm')
    K.draw('stake', st); K.paint('sign', (232, 232, 224), 2.3, .05, 70); K.draw('sign', sign)


# ---------------------------------------------------------------- дрібні помічники
def quad(m, V):
    """чотирикутник із вершин (точка, нормаль, uv)"""
    for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, *zip(*[V[i] for i in t]))


def facing(P, n):
    """порядок вершин лицем у бік n"""
    return P if np.dot(np.cross(np.subtract(P[1], P[0]), np.subtract(P[2], P[0])), n) > 0 else P[::-1]


def slab(m, x0, x1, y0, y1, z0, z1, reg, u=0., v=0., tile=(4.0, .4), bottom=False):
    """брусок без фаски, волокна вздовж x"""
    U = lambda a, b: Z.uv(reg, min(u + a / tile[0], 1), min(v + b / tile[1], 1)); dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    face(m, [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1), [U(0, 0), U(dx, 0), U(dx, dy), U(0, dy)])
    face(m, [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0), [U(0, 0), U(dx, 0), U(dx, dz), U(0, dz)])
    face(m, [(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], (0, 1, 0), [U(0, 0), U(dx, 0), U(dx, dz), U(0, dz)])
    face(m, [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0), [U(0, 0), U(0, dy), U(dz, dy), U(dz, 0)])
    face(m, [(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], (-1, 0, 0), [U(0, 0), U(0, dy), U(dz, dy), U(dz, 0)])
    if bottom: face(m, [(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)], (0, 0, -1), [U(0, 0), U(dx, 0), U(dx, dy), U(0, dy)])


def steps(m, h=.75, rail=1, w=.50):
    """драбинка: площадка h над землею при y 0...0,40, сходинки спускаються на північ (+y); rail - бік поруччя або 0"""
    d, run, lo = .40, h * .68, Z.LOW; x = w / 2; k = max(2, round(h / .22))
    for s in (-1, 1):
        pipe(m, [(s * x, .02, 0), (s * x, .02, h), (s * x, d, h), (s * x, d + run, 0)], .015, 'white', 8, bend=.03); pipe(m, [(s * x, d - .02, h), (s * x, d - .02, .0)], .012, 'white', 8); pipe(m, [(s * x, .02, .07), (s * x, d + run - .05, .07)], .010, 'white', 6)
    for y, z, r in ((.02, .07, .010), (.02, h, .013), (d, h, .013)): pipe(m, [(-x, y, z), (x, y, z)], r, 'white', 8)
    if lo: slab(m, -x - .01, x + .01, .03, d, h + .013, h + .033, 'wood')
    else: [slab(m, -x - .01, x + .01, .035 + i * .073, .093 + i * .073, h + .013, h + .033, 'wood', .13 * i, .02 + .15 * i) for i in range(5)]
    for i in range(1, k):
        y, z = d + run * i / k, h * (1 - i / k)
        if lo: slab(m, -x, x, y - .085, y + .085, z - .010, z + .010, 'wood', bottom=True)
        else: [slab(m, -x, x, y - .085 + j * .088, y - .003 + j * .088, z - .010, z + .010, 'wood', .17 * i + .3 * j, .25 * j + .2, bottom=True) for j in (0, 1)]
    if rail: X = rail * (x + .02); e = d + run * .86; pipe(m, [(X, .02, .30), (X, .02, h + .78), (X, d, h + .78), (X, e, h * .14 + .62), (X, e, h * .14 - .01)], .014, 'white', 8, bend=.10)


def foot(m, x, y, r=.09): box(m, x - r, x + r, y - r, y + r, -.05, .05, 'conc', .012)


# ---------------------------------------------------------------- прилади
def screen(m, ladder=1):
    """психрометрична будка: коробка 0,60 x 0,44 x 0,62 м із жалюзі, низ на 1,72 м, дверцята й драбинка з півночі"""
    X, Y, b, t = .30, .22, 1.72, 2.34; L = lambda s, q, z: (s * (X - .03 + (1 - z / b) * .20), q * (Y - .03 + (1 - z / b) * .20), z)
    for s in (-1, 1):
        for q in (-1, 1): pipe(m, [L(s, q, 0), L(s, q, b)], .026, 'white', 8, flat_=(.026, .026)); foot(m, *L(s, q, 0)[:2], .07)
    for z in (.42, 1.10):
        for q in (-1, 1): pipe(m, [L(-1, q, z), L(1, q, z)], .016, 'white', 8); pipe(m, [L(q, -1, z), L(q, 1, z)], .016, 'white', 8)
    for q in (-1, 1): pipe(m, [L(q, -1, .42), L(q, 1, 1.10)], .012, 'white', 6)
    pipe(m, [L(-1, -1, .42), L(1, -1, 1.10)], .012, 'white', 6); box(m, -X - .03, X + .03, -Y - .03, Y + .03, b - .035, b, 'white', .004)
    for s in (-1, 1):
        for q in (-1, 1): box(m, s * X - .022 * (1 + s), s * X + .022 * (1 - s), q * Y - .022 * (1 + q), q * Y + .022 * (1 - q), b, t, 'white', .003)
    for z0, z1 in ((b, b + .045), (t - .045, t)):
        for q in (-1, 1): box(m, -X + .03, X - .03, q * (Y - .032), q * (Y - .002), z0, z1, 'white', .003); box(m, q * (X - .032), q * (X - .002), -Y + .03, Y - .03, z0, z1, 'white', .003)
    box(m, -.016, .016, Y - .034, Y + .002, b + .04, t - .04, 'white', .003)                  # стик двох стулок дверцят
    z0, z1, N = b + .045, t - .045, 15; dz = (z1 - z0) / N
    for o, hw, hd in (((0, 1, 0), X - .044, Y), ((0, -1, 0), X - .044, Y), ((1, 0, 0), Y - .044, X), ((-1, 0, 0), Y - .044, X)):
        o = np.array(o, float); e = np.cross((0, 0, 1.), o); Q = lambda u, k, z: e * u * hw + o * (hd - k) + np.array((0, 0, z))
        if Z.LOW: face(m, [Q(-1, .010, z0), Q(1, .010, z0), Q(1, .010, z1), Q(-1, .010, z1)], o, [Z.uv('louvre', *u) for u in SQ]); continue
        face(m, [Q(-1, .040, z0), Q(1, .040, z0), Q(1, .040, z1), Q(-1, .040, z1)], o, [Z.uv('shade', *u) for u in SQ])
        for i in range(N):                                                                      # ламель: зовнішній край нижчий
            a = z0 + i * dz + .002; c = min(z0 + (i + 1.15) * dz, z1); V = [Z.uv('white', .05 + .045 * i + u * .13, v) for u, v in ((0, .2), (1, .2), (1, .8), (0, .8))]
            face(m, [Q(-1, .004, a + .006), Q(1, .004, a + .006), Q(1, .036, c), Q(-1, .036, c)], o * .62 + np.array((0, 0, .78)), V); face(m, [Q(-1, .004, a), Q(1, .004, a), Q(1, .004, a + .006), Q(-1, .004, a + .006)], o, V)
    box(m, -X - .005, X + .005, -Y - .005, Y + .005, t, t + .015, 'white', .002)                # стеля, просвіт і похилий дах зі звісом
    for s in (-1, 1): box(m, s * (X - .05) - .02, s * (X - .05) + .02, -Y, Y, t + .015, t + .055, 'white', .002)
    rf = lambda y: t + .048 + (y + .34) * .07; x1, y1 = .44, .34; n = np.array((0, -.07, 1.)); n /= np.linalg.norm(n); R = [(-x1, -y1), (x1, -y1), (x1, y1), (-x1, y1)]; U = [Z.uv('roof', *u) for u in SQ]
    for q, g in ((1, .022), (-1, 0)): P = [(x, y, rf(y) + g) for x, y in R]; face(m, P if q > 0 else P[::-1], n * q, U if q > 0 else U[::-1])
    for (a, c), o in zip(zip(R, R[1:] + R[:1]), ((0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0))): face(m, [(*a, rf(a[1])), (*c, rf(c[1])), (*c, rf(c[1]) + .022), (*a, rf(a[1]) + .022)], o, [Z.uv('white', *u) for u in ((.1, .2), (.3, .2), (.3, .8), (.1, .8))])
    for s in (-1, 1):
        for z in (b + .12, t - .12): pipe(m, [(s * (X - .01), Y + .008, z - .035), (s * (X - .01), Y + .008, z + .035)], .008, 'dark', 6)
    pipe(m, [(.05, Y - .01, 2.0), (.05, Y + .03, 2.0), (.05, Y + .03, 2.08), (.05, Y - .01, 2.08)], .005, 'dark', 6, bend=.01)
    if ladder: put(m, steps, .75, ladder, at=(0, Y + .24, 0))


def plates(m, n=16):
    """планковий захист Третьякова: вигнуті трапеції, що розходяться вгору"""
    Q = [(.135, 1.62), (.150, 1.72), (.200, 1.83), (.290, 1.93), (.385, 1.985)]; Q = [np.array(q) for q in (Q[::2] if Z.LOW else Q)]
    T = [Q[min(i + 1, len(Q) - 1)] - Q[max(i - 1, 0)] for i in range(len(Q))]; T = [t / np.linalg.norm(t) for t in T]
    for k in range(n):
        a = 2 * math.pi * k / n; c, e = np.array((math.cos(a), math.sin(a), 0)), np.array((-math.sin(a), math.cos(a), 0)); rows = []
        for i, (q, t) in enumerate(zip(Q, T)): f = i / (len(Q) - 1); w = .025 + .030 * f; o = c * q[0] + np.array((0, 0, q[1])); rows.append((o - e * w, o + e * w, c * t[1] - np.array((0, 0, t[0])), f))
        for g in (1, -1):
            uv = lambda f, v: Z.uv('zinc', (k % 8) * .11 + f * .10, v)
            for (a0, b0, n0, f0), (a1, b1, n1, f1) in zip(rows, rows[1:]):
                V = [(p + nn * g * .0012, nn * g, uv(f, v)) for p, nn, f, v in ((a0, n0, f0, .1), (b0, n0, f0, .9), (b1, n1, f1, .9), (a1, n1, f1, .1))]; quad(m, V if g > 0 else V[::-1])


def rain_gauge(m, ladder=1):
    """опадомір Третьякова О-1: відро 200 см2, край на 2 м, 16 планок"""
    turn(m, [(.062, -.05), (.062, 1.56), (.052, 1.565)], 'white', n=20); foot(m, 0, 0, .16); turn(m, [(0, 1.555), (.10, 1.555), (.10, 1.575), (.0, 1.575)], 'zinc', n=20)
    turn(m, [(.081, 1.575), (.081, 1.80), (.0825, 1.80), (.0825, 2.0), (.079, 2.0), (.079, 1.90), (0, 1.89)], 'galv', n=24); pipe(m, [(.08, 0, 1.70), (.125, 0, 1.73)], .010, 'galv', 8)
    N = 24 if not Z.LOW else 8
    for z, r in ((1.655, .139), (1.79, .180)): pipe(m, [(r * math.cos(2 * math.pi * k / N), r * math.sin(2 * math.pi * k / N), z) for k in range(N + 1)], .005, 'dark', 5, bend=0, caps=False)   # кільця, що тримають планки
    for k in range(4): a = math.pi / 4 + k * math.pi / 2; pipe(m, [(.06 * math.cos(a), .06 * math.sin(a), 1.50), (.139 * math.cos(a), .139 * math.sin(a), 1.655)], .006, 'dark', 6)
    plates(m)
    if ladder: put(m, steps, .75, 0, at=(0, .46, 0))


def pluviograph(m, ladder=1):
    """плювіограф П-2: циліндрична шафка з дверцятами на стовпі, приймальна посудина 500 см2 на висоті 2 м"""
    turn(m, [(.055, -.05), (.055, .70), (.060, .70), (.165, .80), (.165, .82), (.150, .82)], 'zinc', n=20); foot(m, 0, 0, .16)
    N = 28 if not Z.LOW else 10; R, z0, z1 = .150, .82, 1.66

    def V(j, z, v): q = math.pi / 2 + 2 * math.pi * (j / N - .5); c = np.array((math.cos(q), math.sin(q), 0)); return c * R + np.array((0, 0, z)), c, Z.uv('cabinet', j / N, v)
    for k in range(N): quad(m, [V(k, z0, 0), V(k + 1, z0, 0), V(k + 1, z1, 1), V(k, z1, 1)])       # дверцята посередині ділянки, лицем на північ
    turn(m, [(.150, 1.66), (.178, 1.665), (.178, 1.70), (.135, 1.725), (.135, 1.80), (.1275, 1.80), (.1275, 2.0), (.1245, 2.0), (.1245, 1.95), (.01, 1.86), (0, 1.86)], 'galv', n=28)
    c, s = math.cos(math.pi / 2 + 1.26), math.sin(math.pi / 2 + 1.26)
    for z in (1.0, 1.48): pipe(m, [(-.154 * c, .154 * s, z - .035), (-.154 * c, .154 * s, z + .035)], .009, 'dark', 6)
    c, s = math.cos(math.pi / 2 + 1.0), math.sin(math.pi / 2 + 1.0); pipe(m, [(.145 * c, .145 * s, 1.20), (.185 * c, .185 * s, 1.20), (.185 * c, .185 * s, 1.29), (.145 * c, .145 * s, 1.29)], .006, 'dark', 6, bend=.012)
    if ladder: put(m, steps, .55, 0, at=(0, .30, 0))


def heliograph(m, ladder=0):
    """геліограф ГУ-1: скляна куля 96 мм у чаші на литій основі; стовп 1,74 м"""
    turn(m, [(.060, -.05), (.060, 1.74), (.050, 1.745)], 'white', n=20); foot(m, 0, 0, .16); box(m, -.13, .13, -.13, .13, 1.74, 1.775, 'conc', .006); box(m, -.085, .085, -.075, .075, 1.775, 1.790, 'dark', .003)
    c = np.array((0, 0, 1.955)); f = math.radians(50); ax = np.array((0, math.cos(f), math.sin(f))); e1, e2 = np.array((1., 0, 0)), np.array((0, math.sin(f), -math.cos(f)))
    turn(m, [(.048 * math.sin(t), -.048 * math.cos(t)) for t in np.linspace(0, math.pi, 13 if not Z.LOW else 5)], 'glass', c, n=24, hard=80)
    N = 20 if not Z.LOW else 6; K = [e1 * math.cos(t) + e2 * math.sin(t) for t in np.linspace(-.12, math.pi + .12, N + 1)]
    for i in range(N):
        for r, g in ((.078, 1), (.071, -1)): V = [(c + k * r + ax * d, k * g, Z.uv('dark', .1 + .06 * j / N, v)) for k, d, j, v in ((K[i], -.026, i, 0), (K[i + 1], -.026, i + 1, 0), (K[i + 1], .026, i + 1, 1), (K[i], .026, i, 1))]; quad(m, V if np.dot(np.cross(V[1][0] - V[0][0], V[2][0] - V[0][0]), V[0][1]) > 0 else V[::-1])
        for d in (-.026, .026): face(m, facing([c + K[i] * .071 + ax * d, c + K[i + 1] * .071 + ax * d, c + K[i + 1] * .078 + ax * d, c + K[i] * .078 + ax * d], ax * d), ax * np.sign(d), [Z.uv('galv', .5, .5)] * 4)   # торці чаші
    for s in (-1, 1): pipe(m, [(s * .060, -.01, 1.79), (s * .034, .02, 1.85), (s * .020, .052, 1.898)], .010, 'dark', 8, bend=.02); pipe(m, [c + e1 * s * .074, c + e1 * s * .046], .006, 'galv', 8)
    if ladder: put(m, steps, .55, 0, at=(0, .30, 0))


def ice_stand(m, ladder=1):
    """ожеледний станок: три стояки кутом, дроти на 1,90 і 2,20 м у двох напрямах"""
    A, B, C = (-.45, .45), (.45, .45), (-.45, -.45)
    for x, y in (A, B, C): pipe(m, [(x, y, -.05), (x, y, 2.30)], .028, 'white', 10); foot(m, x, y, .11); turn(m, [(.030, 2.295), (.030, 2.31), (0, 2.325)], 'dark', (x, y, 0), n=10)
    for z in (1.90, 2.20):
        for p, q in ((A, B), (A, C)):
            p, q = np.array((*p, z)), np.array((*q, z)); d = (q - p) / np.linalg.norm(q - p); w = np.array((-d[1], d[0], 0)) * .05
            for o in (p, q): pipe(m, [o, o + w * 1.6], .007, 'dark', 6); pipe(m, [o + w * 1.5 + (0, 0, -.02), o + w * 1.5 + (0, 0, .035)], .008, 'dark', 6)
            pipe(m, [p + w * 1.5 - d * .03, q + w * 1.5 + d * .03], .004, 'galv', 5)
    turn(m, [(0, .42), (.14, .42), (.14, .445), (0, .445)], 'zinc', (*B, 0), n=20)               # столик під ванночку
    if ladder: put(m, steps, .75, 1, at=(.10, -.12, 0), yaw=math.pi)


def snow_stake(m):
    """снігомірна рейка: 2 м, поділки з обох боків"""
    x, t, h = .030, .012, 2.0
    for q in (-1, 1): P = [(-x, q * t, 0), (x, q * t, 0), (x, q * t, h), (-x, q * t, h)]; U = [Z.uv('stake', *u) for u in SQ]; face(m, P if q < 0 else P[::-1], (0, q, 0), U if q < 0 else U[::-1])
    for s in (-1, 1): P = [(s * x, -t, 0), (s * x, t, 0), (s * x, t, h), (s * x, -t, h)]; U = [Z.uv('white', *u) for u in ((.1, .2), (.1, .4), (.6, .4), (.6, .2))]; face(m, P if s > 0 else P[::-1], (s, 0, 0), U if s > 0 else U[::-1])
    face(m, [(-x, -t, h), (x, -t, h), (x, t, h), (-x, t, h)], (0, 0, 1), [Z.uv('white', .3, .5)] * 4); box(m, -.05, .05, .0125, .06, -.05, .22, 'wood', .004)


def vane(m, z, yaw=.6):
    """флюгер Вільда: нерухомі штифти румбів, вітрило з двох пластин клином, противага, дошка на дузі"""
    lo = Z.LOW; pipe(m, [(0, 0, z), (0, 0, z + 1.18)], .013, 'black', 8); turn(m, [(.030, z + .10), (.030, z + .18)], 'black', n=12)
    for k in range(8): a = k * math.pi / 4; L = .34 if k % 2 == 0 else .24; pipe(m, [(0, 0, z + .14), (L * math.cos(a), L * math.sin(a), z + .14)], .006, 'black', 6)
    pipe(m, [(-.045, .36, z + .075), (-.045, .36, z + .205), (.045, .36, z + .075), (.045, .36, z + .205)], .007, 'black', 6, bend=0)                                         # літера N на північному штифті
    c, s = math.cos(yaw), math.sin(yaw); R = lambda u, v, h: np.array((u * c - v * s, u * s + v * c, z + h))
    turn(m, [(.026, z + .40), (.026, z + .52)], 'black', n=12); pipe(m, [R(0, 0, .46), R(.36, 0, .46)], .008, 'black', 6); turn(m, [(.036 * math.sin(t), -.036 * math.cos(t)) for t in np.linspace(0, math.pi, 9 if not lo else 4)], 'black', R(.385, 0, .46), n=14, hard=80)

    def plate(P, t): n = np.cross(P[1] - P[0], P[2] - P[0]); sheet(m, P, n / np.linalg.norm(n), 'black', t)
    for q in (-1, 1): plate([R(-.03, q * .006, .41), R(-.50, q * .075, .36), R(-.50, q * .075, .56), R(-.03, q * .006, .51)], .003)
    pipe(m, [R(0, -.10, 1.10), R(0, .14, 1.10)], .007, 'black', 6); plate([R(-.016, -.10, 1.10), R(-.016, .05, 1.10), R(-.104, .05, .81), R(-.104, -.10, .81)], .004)
    r = .30; A = lambda t, r: R(-r * math.sin(t), .125, 1.10 - r * math.cos(t)); arc = [A(t, r) for t in np.linspace(0, 1.45, 9 if not lo else 4)]; pipe(m, arc, .005, 'black', 6, bend=0); pipe(m, [R(0, .125, 1.10), arc[0]], .005, 'black', 6)
    for i, t in enumerate(np.linspace(.02, 1.43, 8)): pipe(m, [A(t, r), A(t, r + (.10 if i % 2 == 0 else .055))], .004, 'black', 5)


def wind_mast(m, H=12., guy=4.5, a0=90):
    """щогла з труб на шарнірі, два яруси розтяжок по три; флюгер угорі"""
    box(m, -.24, .24, -.24, .24, -.05, .10, 'conc', .015); box(m, -.14, .14, -.14, .14, .10, .115, 'dark', .003); pipe(m, [(-.10, 0, .23), (.10, 0, .23)], .014, 'galv', 8)
    for s in (-1, 1): box(m, s * .075 - .006, s * .075 + .006, -.07, .07, .115, .30, 'dark', .002)
    turn(m, [(.057, .13), (.057, 4.0), (.048, 4.0), (.048, 8.0), (.038, 8.0), (.038, H - 1.2)], 'galv', n=16, hard=25)
    for i in range(4): turn(m, [(.039, H - 1.2 + .3 * i), (.039, H - .9 + .3 * i)], ('red', 'white')[i % 2], n=16)
    for z, r in ((4.0, .057), (8.0, .048)): turn(m, [(r, z - .10), (r + .020, z - .10), (r + .020, z + .10), (r - .012, z + .10)], 'dark', n=16)
    for z in (5.9, 9.9): turn(m, [(.038, z - .04), (.066, z - .04), (.066, z + .04), (.038, z + .04)], 'dark', n=14)
    for k in range(3):
        a = math.radians(a0 + 120 * k); c, s = math.cos(a), math.sin(a); X, Y = guy * c, guy * s; box(m, X - .16, X + .16, Y - .16, Y + .16, -.05, .12, 'conc', .02); pipe(m, [(X, Y, .11), (X, Y, .20)], .012, 'dark', 6)
        for z in (5.9, 9.9): p, q = np.array((.05 * c, .05 * s, z)), np.array((X, Y, .20)); d = (p - q) / np.linalg.norm(p - q); pipe(m, [p, q + d * .40], .0045, 'galv', 5, caps=False); pipe(m, [q + d * .08, q + d * .38], .014, 'galv', 8); pipe(m, [q, q + d * .42], .006, 'dark', 6)
    turn(m, [(.040, H - .02), (.044, H - .01), (.044, H + .01), (0, H + .03)], 'dark', n=14); vane(m, H)


# ---------------------------------------------------------------- майданчик
def soil(m, w, d, kind):
    """оголена ділянка в дощаному борті: kind 'bent' - колінчасті термометри Савинова й напочвені, 'tube' - витяжні в трубках і місток"""
    lo = Z.LOW; N, M = (round(w * 2.5), round(d * 2.5)) if not lo else (2, 2); X, Y = np.linspace(-w / 2 + .02, w / 2 - .02, N + 1), np.linspace(-d / 2 + .02, d / 2 - .02, M + 1); h = lambda x, y: .035 + .012 * math.sin(x * 3.1 + 1) * math.cos(y * 2.3) + .008 * math.sin(x * 7 + y * 5)
    f = lambda a: (lambda t: t if t <= 1 else 2 - t)(a % 2); Z.grid(m, [[np.array((x, y, h(x, y))) for x in X] for y in Y], lambda p, *_: Z.uv('soil', f((p[0] + w / 2) / 2), f((p[1] + d / 2) / 2)), nfix=lambda p, n: n if n[2] > 0 else -n)
    for s in (-1, 1): box(m, -w / 2, w / 2, s * d / 2 - .025, s * d / 2 + .025, -.05, .075, 'wood', .004); box(m, s * w / 2 - .025, s * w / 2 + .025, -d / 2 + .025, d / 2 - .025, -.05, .075, 'wood', .004)
    if kind == 'bent':
        for k in range(4): x = -.9 + k * .16; L = .18 + .05 * k; pipe(m, [(x, -.5, .0), (x, -.5 + L * .72, L * .70)], .010, 'white', 8); pipe(m, [(x - .05, -.5 + L * .5, 0), (x, -.5 + L * .5, L * .50), (x + .05, -.5 + L * .5, 0)], .004, 'dark', 5, bend=0)
        for k in range(3):
            y = -.45 + k * .08; pipe(m, [(.35, y, .062), (.69, y, .062)], .007, 'glass', 8)
            for x in (.40, .64): box(m, x - .006, x + .006, y - .02, y + .02, .0, .058, 'wood', .001)
        for j in range(3 if not lo else 1): slab(m, -.75, .55, -1.23 + j * .12, -1.12 + j * .12 if not lo else -.88, .07, .095, 'wood', .1, .25 * j)     # відкидний настил
    else:
        for x, q in zip(np.linspace(-1.2, 1.2, 5), (.45, .45, .50, .50, .55)): turn(m, [(.022, -.05), (.022, q), (.028, q), (.028, q + .05), (0, q + .06)], 'white', (x, .35, 0), n=12); pipe(m, [(x, .35, q + .05), (x, .35, q + .10)], .006, 'dark', 6)
        for s in (-1, 1):                                                                       # місток перед трубками
            for y in (-.35, .10): pipe(m, [(s * 1.30, y, -.05), (s * 1.30, y, .34)], .018, 'white', 8)
            pipe(m, [(s * 1.30, -.35, .30), (s * 1.30, .10, .30)], .014, 'white', 8)
        for j in range(4 if not lo else 1): a = -.36 + j * .12; slab(m, -1.40, 1.40, a, a + .105 if not lo else .12, .34, .365, 'wood', .05 * j, .2 * j, bottom=True)
        for x in (-1.30, 0, 1.30): pipe(m, [(x, -.39, .30), (x, -.39, 1.05)], .014, 'white', 8)
        pipe(m, [(-1.30, -.39, 1.05), (1.30, -.39, 1.05)], .016, 'white', 8)


def cross_plank(m, x0, x1, y0, y1, z0, z1, c, v):
    """поперечна дошка доріжки: волокна вздовж y"""
    U = lambda a, b: Z.uv('plank', c + .006 + a * .13, v + b * .62); Q = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]; face(m, [(*q, z1) for q in Q], (0, 0, 1), [U(*u) for u in SQ])
    for (a, b), n in zip(zip(Q, Q[1:] + Q[:1]), ((0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0))): face(m, [(*a, z0), (*b, z0), (*b, z1), (*a, z1)], n, [U(0, 0), U(1, 0), U(1, .04), U(0, .04)] if n[0] == 0 else [U(0, 0), U(0, 1), U(.15, 1), U(.15, 0)])


def walk(m, pts, w=.62, z=.06):
    """дощата доріжка: поперечні дошки на двох лагах; у кутах відрізки перекриваються"""
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.linalg.norm(d); d /= L; e = w / 2 + .01 if i else 0; a = a + d * e; L += (w / 2 if i < len(pts) - 2 else 0) - e

        def seg(q):
            if Z.LOW: [slab(q, k, min(k + 1, L), -w / 2, w / 2, -.02, z, 'plank', 0, 0, (1., w)) for k in range(math.ceil(L))]; return
            for s in (-1, 1): slab(q, 0, L, s * .20 - .03, s * .20 + .03, -.03, z - .022, 'wood', 0, 0, (max(L, 4), .2))
            n = round(L / .150); p = L / n
            for k in range(n): j = rng.uniform(-.012, .012); cross_plank(q, k * p + .005, (k + 1) * p - .005, -w / 2 + j, w / 2 + j, z - .022, z + rng.uniform(0, .003), rng.integers(7) / 7, rng.uniform(0, .35))
        put(m, seg, at=(*a, 0), yaw=math.atan2(d[1], d[0]))


def fence(m, w, d, gx=0., gw=1.2):
    """огорожа: білі стовпчики, темний верхній прожил, сітка-рабиця; хвіртка з табличкою в південному боці"""
    X, Y = w / 2, d / 2; C = [(-X, -Y), (X, -Y), (X, Y), (-X, Y)]; g0, g1 = gx + X - gw / 2, gx + X + gw / 2

    def post(x, y, h=1.28, r=.038): pipe(m, [(x, y, -.05), (x, y, h)], r, 'white', 10, caps=False); turn(m, [(r + .004, h - .025), (r + .004, h), (0, h + .022)], 'dark', (x, y, 0), n=10)

    def net(p, e, L, z0, z1):
        f = Mesh(); wall(f, (*p, z0), (*e, 0), L, z1 - z0, 'mesh', (2., z1 - z0 + 1e-4)); m.tris += f.tris + [tuple((v[0], -np.asarray(v[1]), v[2]) for v in q[::-1]) for q in f.tris]   # обидва боки з однаковим UV: інакше дві сітки в одній площині мерехтять
    for i in range(4):
        a, b = np.array(C[i], float), np.array(C[(i + 1) % 4], float); L = np.linalg.norm(b - a); e = (b - a) / L; n = round(L / 2); T = [k * L / n for k in range(n)]; S = [(0, L)]
        if i == 0: T = [t for t in T if t < g0 - .45 or t > g1 + .45] + [g0, g1]; S = [(0, g0), (g1, L)]
        for t in T: post(*(a + e * t), *((1.42, .045) if i == 0 and t in (g0, g1) else ()))
        for s0, s1 in S:
            p, q = a + e * s0, a + e * s1; pipe(m, [(*p, 1.22), (*q, 1.22)], .021, 'rail', 8); net(p, e, s1 - s0, .07, 1.20)
            for z in (.085, .64): pipe(m, [(*p, z), (*q, z)], .004, 'galv', 5, caps=False)
        for t, s in ((0, 1), (L, -1)): p = a + e * t; pipe(m, [(*(p + e * s * .03), 1.05), (*(p + e * s * .95), 0.)], .018, 'white', 8); foot(m, *(p + e * s * .95), .08)   # підкоси кутових стовпчиків
    y = -Y; x0, x1 = gx - gw / 2 + .07, gx + gw / 2 - .07; pipe(m, [(x0, y, .10), (x0, y, 1.24), (x1, y, 1.24), (x1, y, .10), (x0, y, .10)], .017, 'white', 8, bend=.05); pipe(m, [(x0, y, .66), (x1, y, .66)], .012, 'white', 8); net(np.array((x0, y)), np.array((1., 0)), x1 - x0, .10, 1.24)
    for z in (.30, 1.05): pipe(m, [(gx - gw / 2, y, z), (x0, y, z)], .012, 'dark', 8)
    pipe(m, [(x1 - .03, y - .022, .74), (gx + gw / 2 + .02, y - .022, .74)], .009, 'dark', 8); box(m, x1 + .005, x1 + .045, y - .05, y - .032, .66, .71, 'galv', .004)
    sheet(m, [(gx + s * .33, y - .026, z) for s, z in ((-1, .80), (1, .80), (1, 1.13), (-1, 1.13))], (0, -1, 0), 'sign', .003, back='roof')


def plot22(m):
    """план Дрогобича: 22 x 19 м, хвіртка на x -8, щогла в північно-західному куті"""
    for f, at, a in ((screen, (-1.5, 1.8), (1,)), (screen, (1.5, 1.8), (-1,)), (rain_gauge, (6.5, 3.5), ()), (pluviograph, (4.0, 5.6), ()), (ice_stand, (-5., 5.25), ()), (soil, (-4.5, -5.), (4., 4., 'bent')), (soil, (5., -5.), (4., 4., 'tube')), (heliograph, (8.5, -1.), (1,)),
                     (snow_stake, (3., 8.2), ()), (snow_stake, (-9.5, -1.), ()), (snow_stake, (9.5, 7.5), ()), (wind_mast, (-7.8, 6.6), (12., 2.8, 65))): put(m, f, *a, at=(*at, 0))
    walk(m, [(-8., -9.4), (-8., 3.75), (6.0, 3.75)]); walk(m, [(-7.68, -1.9), (7.8, -1.9)]); fence(m, 22., 19., -8.)


def plot26(m):
    """загальний план 26 x 26 м, хвіртка посередині південного боку"""
    for f, at, a in ((screen, (-2., 2.), (1,)), (screen, (1.2, 2.), (-1,)), (rain_gauge, (7., 4.), ()), (pluviograph, (4.4, 7.), ()), (ice_stand, (-5.4, 5.), ()), (soil, (-5.5, -6.), (4., 6., 'bent')), (soil, (5., -6.), (4., 4., 'tube')), (heliograph, (9., -1.), (1,)),
                     (snow_stake, (3.5, 10.), ()), (snow_stake, (-10., -1.), ()), (snow_stake, (10., 9.), ()), (wind_mast, (-9., 8.6), (12., 3.6))): put(m, f, *a, at=(*at, 0))
    walk(m, [(0., -12.9), (0., -1.6)]); walk(m, [(8.2, -1.6 + .32), (-4.2, -1.6 + .32), (-4.2, 4.0), (6.0, 4.0)]); fence(m, 26., 26.)


def main():
    K = Kit('weather_station', REG, 2048, 1568, LONG, 61); textures(K); K.save(); one = ((False, 0, 80), (True, 80, 900)); plot = ((False, 0, 150), (True, 150, 2500))
    for n, f, k, l in (('instrument_shelter', screen, {}, one), ('rain_gauge', rain_gauge, {}, one), ('pluviograph', pluviograph, {}, one), ('sunshine_recorder', heliograph, {}, one), ('icing_stand', ice_stand, {}, one), ('snow_stake', snow_stake, {}, one), ('observer_steps', steps, {}, one),
                       ('wind_mast_12m', wind_mast, {}, ((False, 0, 150), (True, 150, 3000))), ('plot_fence_26x26m', fence, {'w': 26., 'd': 26.}, plot), ('plot_fence_22x19m', fence, {'w': 22., 'd': 19., 'gx': -8.}, plot), ('plot_26x26m', plot26, {}, plot), ('plot_22x19m', plot22, {}, plot)):
        K.export('weather_station/' + n, f, l, header=('GLOBAL_no_blend\t0.5',), **k)


if __name__ == '__main__': main()
