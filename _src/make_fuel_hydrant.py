"""Гідрантна заправка на пероні: колодязь із кришкою, колодязь під час заправки, роздавальні рукави на бетоні (apron/fuel_hydrant_*, apron/fuel_hose_*).

Вигляд - за фото гідрантних колодязів і приєднувачів на перонах (aviationlearnings.com, airportcomponents.com, каталоги приєднувачів; лише перегляд).
Розміри прийняті: темна накладка 2,4 x 2,4 м, кришка 0,46 м, рукав зовнішнім діаметром 0,10 м. Написів, крім «ПАЛИВО», номерів і знаків фірм немає.
fuel_hydrant_closed - кришка зачинена; fuel_hydrant_open - приєднувач, прапорець і рукав на 6 м на північ (стикується з fuel_hose_*);
fuel_hose_straight_6m, fuel_hose_curve_90 (радіус 3 м, від початку координат на північ і далі на схід), fuel_hose_nozzle (кінець із наконечником закритої заправки), fuel_hose_coil (бухта).
Осі: x праворуч, y вперед (північ), z вгору. Запуск: python make_fuel_hydrant.py [тека виводу]"""
import math

import numpy as np
from PIL import ImageFont

from asset_kit import Kit, Z, face, turn
from make_stand_equipment import box, pipe

V = np.array
REG = {'mat': (0, 0, 1024, 1024), 'lid': (1024, 0, 512, 512), 'conc': (1536, 0, 512, 512), 'hose': (1024, 512, 1024, 128), 'flag': (1024, 640, 256, 256), 'alu': (1280, 640, 512, 64), 'red': (1280, 704, 512, 64), 'orange': (1280, 768, 512, 64),
       'steel': (1280, 832, 512, 64), 'black': (1792, 640, 256, 128), 'pit': (1792, 768, 256, 128), 'yellow': (1024, 896, 512, 64), 'brass': (1536, 896, 512, 64)}
RH, ZH = .050, .058                                                                         # радіус рукава, висота осі над бетоном


def textures(K):
    K.fill('mat', (52, 53, 53), 22, 0, .10, .07); n = K.n('mat', 1.1); K.blend('mat', np.clip((n - 1.35) * 1.6, 0, 1) * .75, (150, 146, 136)); K.cut(K.rel, 'mat')[:] += n * .5; K.blend('mat', np.clip(K.n('mat', 26) * .5 - .35, 0, 1) * .6, (34, 33, 31))   # крихта й плями пального
    _, _, w, h = REG['mat']; yy, xx = np.mgrid[0:h, 0:w]; e = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)); K.blend('mat', np.clip(1 - np.abs(e - 34) / 9., 0, 1) * np.clip(K.n('mat', 2) * .5 + .75, 0, 1), (214, 168, 40))
    def word(d, W, H): f = ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf', 84); f.set_variation_by_axes([600, 100]); d.text((W / 2, H * .86), 'ПАЛИВО', font=f, fill=(206, 162, 42), anchor='mm')
    K.draw('mat', word); K.concrete('conc', (150, 147, 138), .5, moss=0); K.fill('pit', (34, 33, 31), 25, 0, .06, .08)
    K.paint('lid', (206, 172, 62), 1.7, .10, 70); _, _, w, h = REG['lid']; yy, xx = np.mgrid[0:h, 0:w]; r = np.hypot(xx - w / 2, yy - h / 2) / (w / 2)
    d = (((xx + yy) % 34 < 8) & ((xx - yy) % 68 < 30)) | (((xx - yy) % 34 < 8) & ((xx + yy) % 68 >= 34)); k = (r < .70); K.cut(K.rel, 'lid')[:] += d * k * 2.2; K.blend('lid', d * k * .28, (236, 206, 110)); K.blend('lid', (r > .74) * .92, (112, 112, 108)); K.blend('lid', np.clip(1 - np.abs(r - .74) / .018, 0, 1) * .8, (40, 38, 34))
    K.fill('hose', (30, 30, 30), 45, 0, .06, .05); _, _, w, h = REG['hose']; x = np.arange(w); K.cut(K.rel, 'hose')[:] += (np.sin(x * 2 * math.pi / 8) * .7)[None]; K.blend('hose', np.clip(K.n('hose', 14) * .06 + .07, 0, .18), (104, 99, 88)); K.blend('hose', np.clip(1 - np.abs(np.arange(h) / h - .25) / .02, 0, 1)[:, None] * np.ones((1, w)) * .7, (196, 160, 46))
    for k, c, g, me in (('alu', (146, 148, 146), 130, 170), ('steel', (112, 114, 112), 105, 150), ('brass', (176, 148, 84), 150, 190)): K.paint(k, c, 9, .10, g, me)
    for k, c in (('red', (176, 34, 26)), ('orange', (226, 112, 30)), ('yellow', (220, 174, 40))): K.paint(k, c, 2.3, .10, 70)
    K.paint('black', (34, 34, 33), 9, .12, 45)
    def cross(d, W, H):
        for a, b in (((46, 40), (W - 46, H - 40)), ((W - 46, 40), (46, H - 40))): d.line([a, b], fill=(236, 234, 226), width=34)
    K.fill('flag', (224, 116, 30), 25, 0, .05, .05); K.draw('flag', cross)


# ---------------------------------------------------------------- рукав
def hose(m, P, caps=True):
    """рукав уздовж точок: текстура повторюється щопівметра, на бетоні він трохи сплющений"""
    P = [V(p, float) for p in P]; n = 8 if Z.LOW else 16; s = [0.]
    for a, b in zip(P, P[1:]): s.append(s[-1] + np.linalg.norm(b - a))
    R = []
    for i, p in enumerate(P):
        t = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]; t /= np.linalg.norm(t); e = np.cross(t, (0, 0, 1.)) if abs(t[2]) < .95 else V((1., 0, 0)); e /= np.linalg.norm(e); f = np.cross(e, t); R.append([(p + (e * math.cos(q) + f * math.sin(q)) * RH, e * math.cos(q) + f * math.sin(q)) for q in (2 * math.pi * j / n for j in range(n + 1))])
    for i in range(len(P) - 1):
        u0 = s[i] / .5; u1 = s[i + 1] / .5; k = math.floor(u0 + 1e-6); u0 -= k; u1 = min(u1 - k, 1.)
        for j in range(n):
            a, b, c, d = R[i][j], R[i + 1][j], R[i + 1][j + 1], R[i][j + 1]; U = [Z.uv('hose', u, v) for u, v in ((u0, j / n), (u1, j / n), (u1, (j + 1) / n), (u0, (j + 1) / n))]
            for q in ((0, 1, 2), (0, 2, 3)): X = [(a, b, c, d)[i_] for i_ in q]; Z.add_tri(m, [x[0] for x in X], [x[1] for x in X], [U[i_] for i_ in q])
    if caps: [Z.cap(m, [q[0] for q in r[:-1]], t, Z.flat('black')) for r, t in ((R[0], P[0] - P[1]), (R[-1], P[-1] - P[-2]))]


def resample(P, st=.25):
    """рівний крок, щоб стик повтору текстури припадав на точку"""
    P = [V(p, float) for p in P]; s = np.r_[0, np.cumsum([np.linalg.norm(b - a) for a, b in zip(P, P[1:])])]; n = max(1, round(s[-1] / st)); q = np.linspace(0, s[-1], n + 1); return [V([np.interp(x, s, [p[i] for p in P]) for i in range(3)]) for x in q]


def union(m, p, d, female=False):
    """з'єднувальна муфта рукава: обтискач, накидна гайка з вушками"""
    p, d = V(p, float), V(d, float); turn(m, [(.050, -.16), (.060, -.155), (.060, -.06), (.062, -.05), (.062, -.02), (.068, -.015), (.068, .045), (.062, .05), (.054, .052)], 'alu', p, d, 24)
    if Z.LOW: return
    e = np.cross(d, (0, 0, 1.)); f = np.cross(e, d)
    for k in range(4): a = math.pi / 4 + k * math.pi / 2; q = e * math.cos(a) + f * math.sin(a); pipe(m, [p + d * .015 + q * .064, p + d * .015 + q * .076], .010, 'alu', 8)
    for x in (-.14, -.10): turn(m, [(.0605, x - .006), (.064, x), (.0605, x + .006)], 'steel', p, d, 24)


def skid(m, p, d):
    """помаранчеве кільце, яке не дає рукаву тертися об бетон"""
    turn(m, [(.050, -.03), (.0515, -.032), (.0515, .032), (.050, .03)], 'orange', p, d, 20)


# ---------------------------------------------------------------- колодязь
def plate_(m):
    """накладка з отвором: вісім трапецій навколо кола"""
    n = 16 if Z.LOW else 40; a0 = 1.20; r = .30; zt = .006; U = lambda p: Z.uv('mat', (p[0] + a0) / (2 * a0), (p[1] + a0) / (2 * a0)); O = []
    for k in range(n): t = 2 * math.pi * k / n; c, s = math.cos(t), math.sin(t); q = a0 / max(abs(c), abs(s)); O.append((V((r * c, r * s, zt)), V((q * c, q * s, zt))))
    for (a, b), (c, d) in zip(O, O[1:] + O[:1]): face(m, [a, b, d, c], (0, 0, 1), [U(p) for p in (a, b, d, c)])
    for x, y, p, q in ((-1, -1, 1, -1), (1, -1, 1, 1), (1, 1, -1, 1), (-1, 1, -1, -1)): A, B = V((x * a0, y * a0, 0)), V((p * a0, q * a0, 0)); nn = V((B - A)[[1, 0, 2]]) * (1, -1, 1) / (2 * a0); face(m, [A, B, B + (0, 0, zt), A + (0, 0, zt)], nn, [Z.uv('black', .5, .5)] * 4)


def rim_(m): turn(m, [(.315, .004), (.305, .018), (.262, .022), (.245, .020), (.238, .012)], 'steel', n=48)


def lid(m, at=(0, 0, 0), ax=(0, 0, 1), y=(0, 1, 0)):
    """кругла кришка Ø 0,46 м з рифленням, ручкою в заглибині й петлею"""
    at, ax, y = V(at, float), V(ax, float), V(y, float); x = np.cross(y, ax); n = 14 if Z.LOW else 40; P = [x * math.cos(2 * math.pi * k / n) + y * math.sin(2 * math.pi * k / n) for k in range(n)]
    Z.cap(m, [at + p * .222 + ax * .014 for p in P], ax, lambda p, *_: Z.uv('lid', np.dot(p - at, x) / .46 + .5, np.dot(p - at, y) / .46 + .5)); turn(m, [(0, -.014), (.215, -.014), (.232, -.006), (.232, .006), (.222, .014)], 'steel', at, ax, 40)
    if Z.LOW: return
    for s in (-1, 1): pipe(m, [at + x * s * .05 + y * .150 + ax * .010, at + x * s * .05 + y * .150 + ax * .030], .007, 'steel', 8)
    pipe(m, [at + x * -.05 + y * .150 + ax * .030, at + x * .05 + y * .150 + ax * .030], .008, 'steel', 8); pipe(m, [at - y * .236 - x * .05, at - y * .236 + x * .05], .013, 'steel', 10)


def closed(m): plate_(m); rim_(m); lid(m, (0, 0, .010))


def opened(m):
    hi = not Z.LOW; plate_(m); rim_(m); lid(m, (-.40, 0, .268), (.94, 0, .342), (-.342, 0, .94))
    pipe(m, [(-.262, -.05, .03), (-.262, .05, .03)], .014, 'steel', 10); box(m, -.335, -.262, -.035, .035, .016, .050, 'steel', .006)
    n = 14 if not hi else 40                                                                 # темна шахта: лише дно на рівні бетону, нижче землі нічого не видно
    Z.cap(m, [V((.240 * math.cos(2 * math.pi * k / n), .240 * math.sin(2 * math.pi * k / n), .009)) for k in range(n)], (0, 0, 1), lambda p, *_: Z.uv('pit', p[0] + .5, p[1] + .5))
    # клапан і приєднувач: фланець, корпус, коліно на північ, важіль, червоні дужки
    turn(m, [(.150, .009), (.150, .030), (.118, .036), (.112, .085), (.128, .092), (.128, .118), (.104, .126), (.094, .19), (.100, .205), (.100, .235), (.082, .25), (.074, .31)], 'alu', n=36)
    for k in range(8) if hi else (): a = math.pi / 4 * k; pipe(m, [(.133 * math.cos(a), .133 * math.sin(a), .03), (.133 * math.cos(a), .133 * math.sin(a), .044)], .010, 'steel', 6)
    C = [V((0, .16 - .16 * math.cos(a), .31 + .16 * math.sin(a) * .62)) for a in np.linspace(0, math.pi / 2, 10 if hi else 4)]; pipe(m, C + [V((0, .26, .409))], .070, 'alu', 24, bend=0)
    turn(m, [(.070, 0), (.092, .004), (.092, .030), (.076, .036), (.076, .075), (.086, .080), (.086, .115), (.064, .12)], 'alu', (0, .24, .409), (0, 1, 0), 30); turn(m, [(.0925, .010), (.095, .014), (.095, .022), (.0925, .026)], 'red', (0, .24, .409), (0, 1, 0), 30)
    for s in (-1, 1): pipe(m, [(s * .10, -.02, .20), (s * .15, -.05, .24), (s * .15, -.04, .43), (s * .06, -.03, .50), (0, -.03, .505)], .011, 'red', 10, bend=.06)
    pipe(m, [(.09, 0, .16), (.16, .02, .165), (.27, .06, .20)], .012, 'steel', 10, bend=.04); turn(m, [(.016, 0), (.020, .01), (.020, .09), (.012, .10), (0, .10)], 'red', (.255, .055, .195), V((.11, .04, .035)) / np.linalg.norm((.11, .04, .035)), 14)
    if hi: pipe(m, [(-.10, .02, .10), (-.20, .10, .06), (-.22, .30, .022), (-.18, .7, .016), (-.16, 1.4, .016), (-.12, 2.2, .016)], .007, 'red', 8, bend=.10); turn(m, [(.020, 0), (.026, .01), (.026, .03), (0, .034)], 'brass', (.075, -.06, .17), (.78, -.62, 0), 14)
    # рукав від приєднувача на бетон і далі на північ до y = 6
    z0 = .409; P = [(0, .34, z0)] + [(0, .34 + t * 1.5, ZH + (z0 - ZH) * (1 + math.cos(math.pi * t)) / 2) for t in np.linspace(.08, 1, 14)] + [(.0, 2.4, ZH), (.0, 4, ZH), (0, 5.92, ZH)]
    hose(m, resample(P, .25 if not hi else .125)); union(m, (0, .50, z0 - .012), (0, -1, .05) / np.linalg.norm((0, -1, .05))); union(m, (0, 5.94, ZH + .004), (0, 1., 0)); [skid(m, (0, y, ZH), (0, 1., 0)) for y in (2.2, 3.4, 4.6)]
    # сигнальний прапорець із чотирьох полотнищ на стійці
    pipe(m, [(.46, -.34, .03), (.46, -.34, .98)], .012, 'steel', 10); turn(m, [(.16, .0), (.165, .006), (.16, .03), (.04, .045), (.02, .10)], 'black', (.46, -.34, .006), n=28)
    for k in range(4):
        a = math.pi / 2 * k + .5; d = V((math.cos(a), math.sin(a), 0)); nn = V((-d[1], d[0], 0)); o = V((.46, -.34, 0)); Q = lambda q, z: o + d * q + nn * (.02 * math.sin(q * 16)) + (0, 0, z - .03 * q); N = 5 if hi else 1; X = np.linspace(.012, .30, N + 1)
        for a_, b in zip(X, X[1:]):
            P = [Q(a_, .62), Q(b, .62), Q(b, .92), Q(a_, .92)]; U = [Z.uv('flag', (x - .012) / .288, v) for x, v in ((a_, 0), (b, 0), (b, 1), (a_, 1))]
            q = np.cross(P[1] - P[0], P[2] - P[0]); q /= np.linalg.norm(q); face(m, P, q, U); face(m, [p - nn * (.003 if np.dot(q, nn) > 0 else -.003) for p in P[::-1]], -q, U[::-1])


# ---------------------------------------------------------------- рукави
def straight(m):
    w = lambda y: .035 * math.sin(y / 6 * 2 * math.pi) ** 2 * math.sin(y * 1.1); hose(m, resample([(w(y), y, ZH) for y in np.linspace(.06, 5.92, 40)], .25)); union(m, (0, .06, ZH + .004), (0, -1., 0)); union(m, (0, 5.94, ZH + .004), (0, 1., 0)); [skid(m, (w(y), y, ZH), (0, 1., 0)) for y in (1.2, 2.4, 3.6, 4.8)]


def curve(m):
    f = lambda a: V((3 - 3 * math.cos(a), 3 * math.sin(a), ZH)); e = .06 / 3; hose(m, resample([f(a) for a in np.linspace(e, math.pi / 2 - e, 50)], .25 if Z.LOW else .125)); union(m, f(e) + (0, 0, .004), (0, -1., 0)); union(m, f(math.pi / 2 - e) + (0, 0, .004), (1., 0, 0))
    for a in (.4, .8, 1.2): skid(m, f(a), (math.sin(a), math.cos(a), 0))


def nozzle(m):
    """кінець рукава з наконечником закритої заправки: корпус, фланець, дві ручки, важіль, пиловий ковпачок"""
    hi = not Z.LOW; P = [(0, .06, ZH), (.02, .8, ZH), (.10, 1.6, ZH), (.05, 2.25, ZH), (0, 2.66, .092)]; from_ = resample([V([np.interp(t, np.linspace(0, 1, 5), [p[i] for p in P]) for i in range(3)]) for t in np.linspace(0, 1, 5)], .25 if not hi else .125)
    for _ in range(6): from_ = [from_[0]] + [(a + b * 2 + c) / 4 for a, b, c in zip(from_, from_[1:], from_[2:])] + [from_[-1]]
    hose(m, resample(from_, .25 if not hi else .125)); union(m, (0, .06, ZH + .004), (0, -1., 0)); o = V((0, 2.72, .092)); d = V((0, 1., 0))
    turn(m, [(.052, -.10), (.062, -.095), (.062, .0), (.050, .02), (.050, .09), (.066, .13), (.078, .16), (.078, .20), (.092, .205), (.092, .245), (.084, .25), (.084, .285), (.070, .29), (0, .29)], 'alu', o, d, 34)
    turn(m, [(.0925, .212), (.0955, .216), (.0955, .234), (.0925, .238)], 'red', o, d, 34)
    for s in (-1, 1): pipe(m, [o + (s * .070, .18, 0), o + (s * .15, .16, .02), o + (s * .17, .05, .03), o + (s * .11, -.03, .02), o + (s * .058, -.05, 0)], .013, 'yellow', 10, bend=.05)
    pipe(m, [o + (0, .10, .05), o + (0, .09, .10), o + (0, .0, .145)], .010, 'steel', 8, bend=.03); turn(m, [(.016, 0), (.016, .07), (0, .075)], 'red', o + V((0, .005, .143)), V((0, -.9, .436)), 12)
    turn(m, [(.095, 0), (.098, .004), (.098, .035), (.088, .042), (0, .042)], 'red', (.27, 2.98, .0), n=30)
    if hi: pipe(m, [(.18, 2.95, .022), (.13, 2.90, .016), (.10, 2.84, .06), (.055, 2.80, .105)], .004, 'steel', 6, bend=.04)


def coil(m):
    """бухта рукава: спіраль із двох шарів, кінець збоку"""
    P = []; r0 = .46; N = 44 if not Z.LOW else 16
    for k in range(int(3.0 * N) + 1): a = 2 * math.pi * k / N; r = r0 + .108 * a / (2 * math.pi); P.append((r * math.cos(a), r * math.sin(a), ZH))
    for k in range(1, int(2.3 * N) + 1): a = 2 * math.pi * k / N; r = r0 + .324 - .108 * a / (2 * math.pi) - .050 * min(a / 1.2, 1); z = ZH + .090 * (1 - math.cos(min(a / 1.0, 1) * math.pi)) / 2; P.append((r * math.cos(a), r * math.sin(a), z))
    hose(m, P); a, b = V(P[0]), V(P[1]); d = (a - b) / np.linalg.norm(a - b); union(m, a + d * .02, d); a, b = V(P[-1]), V(P[-2]); d = (a - b) / np.linalg.norm(a - b); union(m, a + d * .02, d)
    for t in (.9, 2.9, 4.9):                                                                 # стяжки прилягають до обох шарів
        c, s, q = math.cos(t), math.sin(t), .108 * t / (2 * math.pi); i, o2, o1 = .46 + q - .058, .734 - q + .050, .676 + q + .058; R = [(i, .008), (i, .09), (i + .03, .165), (i + .10, .204), (o2 - .06, .204), (o2 + .004, .155), (max(o1 - .02, o2 + .006), .100), (o1, .055), (o1, .008)]
        pipe(m, [(c * r, s * r, z) for r, z in R], .006, 'orange', 8, bend=.02)


def main():
    K = Kit('fuel_hydrant', REG, 2048, 1024, ('alu', 'steel', 'red', 'orange', 'yellow', 'brass'), 13); textures(K); K.save()
    for n, f, d in (('fuel_hydrant_closed', closed, 120), ('fuel_hydrant_open', opened, 150), ('fuel_hose_straight_6m', straight, 100), ('fuel_hose_curve_90', curve, 100), ('fuel_hose_nozzle', nozzle, 100), ('fuel_hose_coil', coil, 120)): K.export('apron/' + n, f, ((False, 0, d), (True, d, 900)))


if __name__ == '__main__': main()
