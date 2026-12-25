"""Автобус ЛАЗ-42021 (vehicles/laz42021_white білий із блакитними смугами й вохристим поясом, laz42021_orange помаранчевий із білим низом).

Зразок - габарити ЛАЗ-42021 (9700 x 2500 x 3100 мм, база 4370 мм), креслення ЛАЗ-4202 (звиси 2400 і 2930 мм, колія 2100 і 1830 мм, висота кузова 2980 мм, вікна)
і фото ЛАЗ-42021 Львівського телебачення спереду справа, спереду зліва й ззаду; усе лише для перегляду.
Припущення: двері вужчі, ніж у міського ЛАЗ-4202 (по 0,9 м, ширину виведено з одного фото), лівий борт розбито на рівні вікна, розстановка сидінь,
низ рами й дах узагальнені; колеса від ГАЗ-53, збільшені до радіуса 0,52 м. Написів, номерів і емблем немає.
Осі: x праворуч, y вперед, z вгору; початок координат на землі посередині довжини. У таблицях y рахується від переднього моста (додаємо FA). Запуск: python make_laz42021.py [тека виводу]"""
import math

import cv2
import numpy as np

import make_aa60 as A
import make_aa8 as E
import make_gaz53 as G53
import make_skp11 as Z
from asset_kit import Kit, made, moved, turn
from make_stand_equipment import box, pipe

V = np.array; S_ = lambda a, b: (min(a, b), max(a, b))
REG = {'sideR': (0, 0, 2048, 600), 'sideL': (0, 600, 2048, 600), 'front': (2048, 0, 730, 740), 'rear': (2048, 740, 730, 740), 'roof': (2778, 0, 1318, 480), 'inR': (2778, 480, 1024, 370), 'inL': (2778, 850, 1024, 370), 'inF': (2778, 1220, 365, 370), 'inB': (3143, 1220, 365, 370), 'floor': (3508, 1220, 588, 300),
       'glass': (3802, 480, 290, 370), 'white': (0, 1500, 2048, 44), 'black': (0, 1544, 2048, 44), 'under': (0, 1588, 2048, 44), 'steel': (0, 1632, 2048, 44), 'yellow': (0, 1676, 2048, 44), 'seat': (0, 1740, 300, 300), 'tyre': (320, 1740, 240, 200), 'rim': (580, 1740, 200, 200), 'lamp': (800, 1740, 128, 128),
       **{k: (960 + 50 * (i % 6), 1740 + 50 * (i // 6), 46, 46) for i, k in enumerate(('dark', 'amber', 'lred', 'steelk', 'rubber', 'whitek', 'grey', 'mirror', 'glassw', 'dash', 'door'))}}
WH = (226, 227, 222)
COL = {'white': {'base': WH, 'stripe': (40, 104, 186), 'band': (178, 112, 42), 'skirt': WH},                                  # фото Львівського телебачення
       'orange': {'base': (214, 98, 42), 'stripe': None, 'band': None, 'skirt': (214, 214, 208)}}                             # фото фастівського приміського
KITS = {c: Kit('laz42021_' + c, REG, 4096, 2048, ('white', 'black', 'under', 'steel', 'yellow'), 4202) for c in COL}
for k_ in KITS.values(): k_.nml = 'laz42021'
FA = 2.45; BASE = 4.37; RA = FA - BASE; SC = .521 / G53.R; AR = .62                          # мости, масштаб колеса ГАЗ-53, радіус арки
UY, UL, UZ, UH = -7.40, 9.90, .38, 2.62                                                       # розгортка бортів: y від моста, довжина, низ і висота
I = lambda q, a, b: float(np.interp(q, a, b))
W = lambda z: I(z, (.38, .60, 1.60, 1.70, 2.76), (1.225, 1.250, 1.250, 1.245, 1.205))
YF = lambda z: I(z, (.38, .75, 1.25, 1.40, 2.76), (2.330, 2.400, 2.390, 2.360, 2.270))
YB = lambda z: I(z, (.38, .60, 1.60, 2.76), (-7.220, -7.300, -7.300, -7.240))
BF, BR, CF, CR = .060, .040, .20, .16                                                         # прогин лоба й корми, радіуси кутів
ZS, RR = 2.76, .22                                                                            # верх борту, радіус заокруглення даху
FD, MD = (.87, 1.77, .40, 2.58), (-3.51, -2.61, .40, 2.58)                                    # двері: передні й середні (y0, y1, z0, z1)


def door_glass(d):
    y0, y1 = d[:2]; m = (y0 + y1) / 2; return [('R', a + .05, b - .05, z0, z1, .04) for a, b in ((y0, m), (m, y1)) for z0, z1 in ((.78, 1.50), (1.62, 2.46))]


_LW = (.88 - (-6.79) - 5 * .09) / 6                                                           # шість однакових вікон лівого борту
WIN = [('R', -6.79, -5.28, 1.67, 2.63, .08), ('R', -5.19, -3.63, 1.67, 2.63, .08), ('R', -2.49, -.90, 1.67, 2.63, .08), ('R', -.82, .76, 1.67, 2.63, .08), ('R', 1.88, 2.16, 1.67, 2.50, .05), *door_glass(FD), *door_glass(MD),
       *[('L', -6.79 + i * (_LW + .09), -6.79 + i * (_LW + .09) + _LW, 1.67, 2.63, .08) for i in range(6)], ('L', .97, 2.16, 1.67, 2.55, .08),
       ('F', -1.10, 1.10, 1.32, 2.52, .10), ('B', -.98, .98, 1.80, 2.60, .10)]


# ---------------------------------------------------------------- поверхня кузова
def yfront(x, z, d=0.): return YF(z) - d - BF * (x / (W(z) - d)) ** 2


def yrear(x, z, d=0.): return YB(z) + d + BR * (x / (W(z) - d)) ** 2


def side(s, y, z, d=0.):
    """точка борту: рівна стінка, що переходить у заокруглення кутів"""
    w = W(z) - d; e = yfront(w - CF, z, d) - CF; b = yrear(w - CR, z, d) + CR; x = w
    if y > e: x = w - CF + math.sqrt(max(0, CF ** 2 - (y - e) ** 2))
    if y < b: x = w - CR + math.sqrt(max(0, CR ** 2 - (b - y) ** 2))
    return V((s * x, FA + y, z))


def at(k, a, z, d=0.):
    """точка поверхні: борт (a = y) або торець (a = x)"""
    if k in 'RL': return side(1 if k == 'R' else -1, a, z, d)
    w = W(z) - d; r = CF if k == 'F' else CR; q = min(abs(a), w - 1e-4); f = yfront if k == 'F' else yrear; sg = 1 if k == 'F' else -1; y = f(min(q, w - r), z, d)
    if q > w - r: y -= sg * (r - math.sqrt(max(0, r * r - (q - w + r) ** 2)))
    return V((a, FA + y, z))


NRM = {'R': V((1., 0, .04)), 'L': V((-1., 0, .04)), 'F': V((0, 1., .08)), 'B': V((0, -1., .06))}


def plan(z, d=0.):
    hi = not Z.LOW; n, m_ = (11, 8) if hi else (5, 3); w = W(z) - d; cf, cr = CF, CR; Q = np.linspace(0, math.pi / 2, m_); yf, yb = yfront(w - cf, z, d), yrear(w - cr, z, d)
    P = [(x, FA + yfront(x, z, d)) for x in np.linspace(-(w - cf), w - cf, n)] + [(w - cf + cf * math.sin(a), FA + yf - cf + cf * math.cos(a)) for a in Q[1:]]
    P += [(w - cr + cr * math.cos(a), FA + yb + cr - cr * math.sin(a)) for a in Q] + [(x, FA + yrear(x, z, d)) for x in np.linspace(w - cr, -(w - cr), n)[1:-1]] + [(-(w - cr) - cr * math.sin(a), FA + yb + cr - cr * math.cos(a)) for a in Q]
    return P + [(-(w - cf) - cf * math.cos(a), FA + yf - cf + cf * math.sin(a)) for a in Q[:-1]]


def clip(P, k, v, s):
    """частина опуклого контуру, де s * (координата k - v) >= 0"""
    out = []
    for p, q in zip(P, P[1:] + P[:1]):
        a, b = s * (p[k] - v), s * (q[k] - v)
        if a >= 0: out.append(p)
        if (a > 0 > b) or (a < 0 < b): f = a / (a - b); out.append(tuple(p[i] + (q[i] - p[i]) * f for i in (0, 1)))
    return out


def base(y):
    """висота опори над підлогою чи підкрилком"""
    d = min(abs(y - FA), abs(y - FA + BASE)); return max(.88, .521 + math.sqrt(AR ** 2 - d * d) if d < AR else 0)


def uvf(R_, L_, F_, B_, sg=1):
    def f(p, n, c):
        n = n * sg; y = p[1] - FA; v = (p[2] - UZ) / UH
        if abs(n[0]) > .71: return Z.uv(R_, (y - UY) / UL, v) if p[0] > 0 else Z.uv(L_, (UY + UL - y) / UL, v)
        if abs(n[2]) > .75: return Z.uv('roof', (y - UY) / UL, (p[0] + 1.27) / 2.54) if sg > 0 else Z.uv('grey', .5, .5)
        return Z.uv(F_, (1.265 - p[0]) / 2.53, v) if n[1] > 0 else Z.uv(B_, (p[0] + 1.265) / 2.53, v)
    return f


f_out, f_in = uvf('sideR', 'sideL', 'front', 'rear'), uvf('inR', 'inL', 'inF', 'inB', -1)


# ---------------------------------------------------------------- текстури
def px(k, a, z):
    """(a, z) у метрах -> піксель ділянки"""
    _, _, w, h = REG[{'R': 'sideR', 'L': 'sideL', 'F': 'front', 'B': 'rear'}[k]]; u = {'R': (a - UY) / UL, 'L': (UY + UL - a) / UL, 'F': (1.265 - a) / 2.53, 'B': (a + 1.265) / 2.53}[k]
    return 1.5 + u * (w - 3), h - 1.5 - (z - UZ) / UH * (h - 3)


def rect(k, a0, a1, z0, z1): (x0, y1), (x1, y0) = px(k, a0, z0), px(k, a1, z1); return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def textures(c):
    K = KITS[c]; L_ = COL[c]; E.K = K; ln = (110, 112, 110); names = {'R': 'sideR', 'L': 'sideL', 'F': 'front', 'B': 'rear'}
    for k in (*names.values(), 'roof'): K.paint(k, L_['base'], 9, .02, 140, 0, .02)
    K.paint('white', WH, 9, .02, 130); K.paint('black', (34, 34, 33), 9, .08, 60); K.paint('under', (42, 41, 38), 9, .2, 40); K.paint('steel', (170, 172, 172), 9, .04, 140, 160); K.paint('yellow', (222, 176, 30), 9, .03, 130); K.paint('floor', (92, 88, 82), 9, .14, 40)
    fillr = lambda d, r, fill: d.polygon([(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])], fill=fill)
    span = {'R': (UY, UY + UL), 'L': (UY, UY + UL), 'F': (-1.3, 1.3), 'B': (-1.3, 1.3)}
    def paint(d, k):
        a, b = span[k]
        fillr(d, rect(k, a, b, UZ - .1, .60), L_['skirt'])
        if L_['band']: fillr(d, rect(k, a, b, .62, 1.12), L_['band'])
        if L_['stripe']: [fillr(d, rect(k, a, b, z0, z1), L_['stripe']) for z0, z1 in ((1.17, 1.29), (1.33, 1.37))]
        if k == 'R':                                                                         # стулки дверей
            for y0, y1, z0, z1 in (FD, MD): fillr(d, rect(k, y0, y1, z0, z1), (198, 200, 198)); seam(d, k, y0, y1, z0, z1, 5); m = (y0 + y1) / 2; d.line([px(k, m, z0), px(k, m, z1)], fill=(60, 60, 60), width=4)
    def seam(d, k, a0, a1, z0, z1, w=3): x0, y0, x1, y1 = rect(k, a0, a1, z0, z1); d.line([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], fill=ln, width=w)
    def louvres(d, k, a0, a1, z0, z1):
        for z in np.arange(z0, z1, .045): d.line([px(k, a0, z), px(k, a1, z)], fill=(40, 40, 38), width=3)
    def sR(d, a, b):
        paint(d, 'R'); louvres(d, 'R', -7.12, -6.86, 1.92, 2.48); seam(d, 'R', -6.70, -5.40, .66, 1.12); seam(d, 'R', -1.90, -.90, .66, 1.12)
        for y in (-5.235, -3.58, -.86): d.line([px('R', y, 1.62), px('R', y, 2.68)], fill=(52, 52, 50), width=4)
    def sL(d, a, b):
        paint(d, 'L'); louvres(d, 'L', -7.12, -6.86, 1.92, 2.48); seam(d, 'L', -6.70, -5.40, .66, 1.12); seam(d, 'L', -3.60, -2.20, .66, 1.12); seam(d, 'L', .95, 2.20, .66, 1.12); d.line([px('L', 1.55, 1.67), px('L', 1.55, 2.55)], fill=(52, 52, 50), width=4)
    def sF(d, a, b):
        paint(d, 'F'); fillr(d, rect('F', -.92, .92, 2.57, 2.76), (24, 24, 24)); [d.line([px('F', x, 2.57), px('F', x, 2.76)], fill=(150, 150, 146), width=4) for x in (-.36, .36)]
        seam(d, 'F', -.92, .92, 2.57, 2.76, 4); seam(d, 'F', -1.05, 1.05, .66, 1.12, 2)
    def sB(d, a, b):
        paint(d, 'B'); seam(d, 'B', -.95, .95, .66, 1.62, 4); seam(d, 'B', -.24, .24, .70, .84, 2); louvres(d, 'B', -.80, .80, 1.32, 1.56)
    for k, fn in (('R', sR), ('L', sL), ('F', sF), ('B', sB)): E.smooth(names[k], fn)
    for k in names.values(): h = REG[k][3]; K.blend(k, np.clip(np.linspace(-2.6, 1, h), 0, 1)[:, None] * np.clip(K.n(k, 8) * .3 + .5, 0, 1) * .30, (124, 108, 88))
    K.lines('roof', us=[(i + .5) / 24 for i in range(24)], w=5, dark=.93, depth=1.4)
    # отвори вікон і арок, низ бортів
    for k, nm in names.items():
        _, _, w, h = REG[nm]; q = 4; m = np.full((h * q, w * q), 255, np.uint8)
        for k2, a0, a1, z0, z1, r in WIN:
            if k2 != k: continue
            x0, y0, x1, y1 = [int(round(v * q)) for v in rect(k, a0, a1, z0, z1)]; rr = max(1, int(r * (w - 3) / (UL if k in 'RL' else 2.53) * q)); cv2.rectangle(m, (x0 + rr, y0), (x1 - rr, y1), 0, -1); cv2.rectangle(m, (x0, y0 + rr), (x1, y1 - rr), 0, -1)
            for u in (x0 + rr, x1 - rr): [cv2.circle(m, (u, v), rr, 0, -1) for v in (y0 + rr, y1 - rr)]
        if k in 'RL':
            e = AR * (w - 3) / UL
            for y in (0, -BASE): cx, cy = px(k, y, .521); cv2.ellipse(m, (int(cx * q), int(cy * q)), (int(e * q), int(AR / UH * (h - 3) * q)), 0, 0, 360, 0, -1); x0, y0, x1, y1 = [int(v * q) for v in rect(k, y - AR, y + AR, .30, .521)]; cv2.rectangle(m, (x0, y0), (x1, y1 + 20), 0, -1)
            bot = [(UY, .52), (-6.40, .45), (-5.10, .43), (2.30, .43), (UY + UL, .46)]; pts = [px(k, y, z) for y, z in bot]; sg = 1 if k == 'R' else -1; x = np.arange(w * q); z = np.interp(sg * x, sorted(p[0] * q * sg for p in pts), [p[1] * q for p in sorted(pts, key=lambda p: sg * p[0])]); m[np.arange(h * q)[:, None] > z[None]] = 0
        else: m[int(px(k, 0, .44 if k == 'F' else .50)[1] * q):] = 0
        al = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA); K.cut(K.alpha, nm)[:] = al; nm2 = {'R': 'inR', 'L': 'inL', 'F': 'inF', 'B': 'inB'}[k]; K.fill(nm2, (186, 182, 170), 60, 0, .03, .04); _, _, w2, h2 = REG[nm2]; K.cut(K.alpha, nm2)[:] = cv2.resize(al, (w2, h2), interpolation=cv2.INTER_AREA)
        g = K.cut(K.rgb, nm2); yy = np.linspace(UZ + UH, UZ, h2); g[(yy < 1.62)] *= .80; g[(yy < .87)] *= .34
    _, _, w, h = REG['glass']; g = np.linspace(0, 1, h)[:, None, None]; K.fill('glass', (150, 168, 176), 245); K.cut(K.rgb, 'glass')[:] = V((176, 192, 200)) * (1 - g) + V((112, 128, 136)) * g; yy, xx = np.mgrid[0:h, 0:w]; K.cut(K.alpha, 'glass')[:] = (60 + 34 * np.clip(1 - np.abs((xx + yy * .7) % 260 - 70) / 30, 0, 1)).astype(np.uint8)
    K.fill('seat', (96, 48, 36), 40, 0, .05, .05); K.lines('seat', us=(.49, .51), w=3, dark=.6, depth=2); K.lines('seat', vs=[i / 8 for i in range(1, 8)], w=2, dark=.85, depth=.8)
    A.tyre_tex(K, (196, 196, 190)); g, r = K.cut(K.rgb, 'tyre'), K.cut(K.rel, 'tyre'); h, wd = r.shape; vv, uu = np.mgrid[0:h, 0:wd]; u = uu / wd; g[:] = g * .5 + V((44, 43, 41)) * .5; n = 10 * vv / h
    t = np.abs(u - .5) < .19; gr = t & ((((n + (u > .5) * .5) % 1) < .30) | (np.abs(u - .5 - .03 * np.sign(np.sin(n * math.pi * 2))) < .018)); g[gr] *= .42; r[gr] -= 2.6
    K.fill('lamp', (208, 214, 214), 240); yy, xx = np.mgrid[0:128, 0:128]; q = np.hypot(xx - 64, yy - 64) / 64; K.cut(K.rgb, 'lamp')[:] *= np.where(q > .94, .45, np.where(q < .30, 1.12, 1 - .12 * ((xx % 10) < 2)))[..., None]
    for k, cc, gl in (('dark', (14, 14, 13), 12), ('amber', (228, 124, 24), 210), ('lred', (160, 18, 16), 210), ('steelk', (126, 128, 128), 130), ('rubber', (30, 30, 29), 30), ('whitek', WH, 120), ('grey', (196, 192, 180), 50), ('mirror', (150, 166, 178), 250), ('glassw', (206, 212, 212), 235), ('dash', (44, 44, 42), 40), ('door', (198, 200, 198), 110)): K.fill(k, cc, gl)
    K.save(alpha=True, nml=c == 'white')


# ---------------------------------------------------------------- кузов
def ring(k, a0, a1, z0, z1, r, d=0., n=4):
    """контур вікна на поверхні (кути заокруглені, довгі сторони поділені за вигином)"""
    Q = Z.rounded([(a0, z0), (a1, z0), (a1, z1), (a0, z1)], r, n); out = []
    for i, p in enumerate(Q):
        q = Q[(i + 1) % len(Q)]; j = max(1, int(np.hypot(*(V(q) - V(p))) / (.18 if not Z.LOW else .5))); out += [tuple(V(p) + (V(q) - V(p)) * t / j) for t in range(j)]
    return [at(k, a, z, d) for a, z in out]


def body(m):
    hi = not Z.LOW; lv = (.43, .60, .90, 1.00, 1.60, 1.67, 1.75, 2.10, 2.45, ZS) if hi else (.43, .60, 1.60, 1.70, ZS)
    roof = lambda d: [(ZS + RR * math.sin(a), plan(ZS, d + .9 * (1 - math.cos(a)) ** 1.3)) for a in np.linspace(0, math.pi / 2, 9 if hi else 4)[1:]]
    A.loft_z(m, [(z, plan(z)) for z in lv] + roof(0), f_out, bottom=False); low = [z for z in lv if z > .87]
    g = [[V((x, y, z)) for x, y in plan(z, .04)] for z in (.88, *low)] + [[V((x, y, z - .04)) for x, y in q] for z, q in roof(.04)]; Z.grid(m, g, f_in, close_j=True, nfix=lambda p, n: n if np.dot(n, p - V((0, np.clip(p[1], FA - 6.9, FA + 1.9), 1.75))) < 0 else -n); Z.cap(m, g[-1], (0, 0, -1), Z.flat('grey'))
    Z.grid(m, [[V((x, y, z)) for x, y in plan(z, .012 if hi else .065)] for z in (.43, .60, .842)], f_in, close_j=True, nfix=lambda p, n: n if np.dot(n[:2], p[:2] - V((0, np.clip(p[1], FA - 6.9, FA + 1.9)))) < 0 else -n)      # спідниця зсередини
    for z, sg, reg in ((.88, 1, None), (.84, -1, 'rubber')):                                  # підлога обходить колісні ніші
        e = math.sqrt(AR ** 2 - (z - .521) ** 2); Y = [-9, -BASE - e, -BASE + e, -e, e, 9]
        for i, (c, d) in enumerate(zip(Y, Y[1:])):
            q = clip(clip(plan(z, .03 if sg > 0 else .002), 1, FA + c, 1), 1, FA + d, -1); q = clip(clip(q, 0, -.516, 1), 0, .516, -1) if i % 2 else q
            Z.cap(m, [(x, y, z) for x, y in q], (0, 0, sg), Z.flat(reg) if reg else lambda p, n, c: Z.uv('floor', (p[1] - FA - UY) / UL, (p[0] + 1.25) / 2.5))
    # гумові рамки й перемички вікон
    for k, a0, a1, z0, z1, r in WIN:
        q = ring(k, a0, a1, z0, z1, r); pipe(m, q + q[:1], .019 if k in 'FB' else .016, 'rubber', 8, bend=0, caps=False)
        if k in 'RL' and a1 - a0 > 1.0:
            p, e = at(k, a0, 2.30), at(k, a1, 2.30); pipe(m, [p, e], .011, 'steel', 8); p, e = at(k, (a0 + a1) / 2, 2.30), at(k, (a0 + a1) / 2, z1); pipe(m, [p, e], .011, 'steel', 8)
    pipe(m, [at('F', 0, z, -.002) for z in np.linspace(1.32, 2.52, 5)], .020, 'rubber', 8, bend=0); pipe(m, [at('L', 1.55, z) for z in (1.67, 2.55)], .011, 'rubber', 8)
    def hub(p, s, y): a = V((p[1] - FA - y, p[2] - .521)); a = a / np.linalg.norm(a) * (AR + .03); return V((s * 1.225, FA + y + a[0], .521 + a[1]))
    for s in (-1, 1):
        for y in (0, -BASE):                                                                 # розширювачі арок і підкрилки
            T = np.linspace(-.02, math.pi + .02, 29 if hi else 9); P = [[V((s * (1.247 + x), FA + y + q * math.cos(t), max(.44, .521 + q * math.sin(t)))) for q, x in ((AR - .012, -.06), (AR - .010, .030), (AR + .022, .036), (AR + .060, .004), (AR + .062, -.01))] for t in T]
            Z.grid(m, P, Z.flat('rubber'), nfix=lambda p, n, s=s, y=y: n if np.dot(n, p - hub(p, s, y)) >= 0 else -n)
            Z.grid(m, [[V((x, FA + y + (AR - .004) * math.cos(t), .521 + (AR - .004) * math.sin(t))) for x in (s * .52, s * 1.22)] for t in T], Z.flat('under'), nfix=lambda p, n, y=y: n if np.dot(n, p - V((p[0], FA + y, .521))) < 0 else -n)
            q = [V((s * .521, FA + y + (AR - .004) * math.cos(t), .521 + (AR - .004) * math.sin(t))) for t in T]; Z.cap(m, q, (s, 0, 0), Z.flat('rubber')); w_ = [V((s * .515, *p[1:])) for p in q]; Z.cap(m, w_, (-s, 0, 0), Z.flat('grey')); Z.grid(m, [[V((x, FA + y + AR * math.cos(t), .521 + AR * math.sin(t))) for x in (s * .515, s * 1.20)] for t in np.linspace(math.asin((.87 - .521) / AR), math.pi - math.asin((.87 - .521) / AR), 21 if hi else 7)], Z.flat('grey'), nfix=lambda p, n, y=y: n if np.dot(n, p - V((p[0], FA + y, .521))) >= 0 else -n)
    # бампери обгинають кути
    for sg, lim, zz in ((1, 1.85, ((.405, .020), (.42, .060), (.44, .072), (.62, .078), (.64, .066), (.65, 0))), (-1, -6.75, ((.445, .020), (.46, .055), (.48, .066), (.62, .070), (.64, .060), (.65, 0)))):
        G = [[V((x * .972, y, z)) for x, y in sorted((p for p in plan(z, -d) if sg * (p[1] - FA - lim) > 0), key=lambda p: sg * math.atan2(p[0], sg * (p[1] - FA - lim + sg * .6)))] for z, d in zz]
        c = V((0, FA + lim + sg * .4, .53)); Z.grid(m, G, Z.flat('whitek'), nfix=lambda p, n, c=c: n if np.dot(n, p - c) >= 0 else -n)
        for e in (0, -1): Z.cap(m, [g[e] for g in G], (0, -sg, 0), Z.flat('whitek'))
    bf = lambda x, z, d=.078: V((x, FA + yfront(x, .55) + d, z))
    for a, b in ((-.66, -.50), (.50, .66)): E.flatface(m, [bf(x, z, .087) for x, z in ((a, .42), (b, .42), (b, .62), (a, .62))], (0, 1, 0), 'rubber')


def front(m):
    """передок: фари, покажчики, решітка обдуву, двірники, дзеркала, маршрутне табло"""
    hi = not Z.LOW; P = lambda x, z, d=0.: at('F', x, z, -d)
    G = [[P(x, z, d) for x in np.linspace(-.28, .08, 5 if hi else 2)] for z, d in ((1.10, .0), (1.105, .012), (1.235, .012), (1.24, .0))]; Z.grid(m, G, Z.flat('grey'), nfix=lambda p, n: n if n[1] >= 0 else -n)
    for z in np.linspace(1.12, 1.22, 6) if hi else (): pipe(m, [P(x, z, .014) for x in (-.26, .06)], .006, 'dark', 6, bend=0)
    for s in (-1, 1):
        p = P(s * .90, .82, .0); A.lamp(m, tuple(p - V((0, .010, 0))), (0, 1, 0), .085, 'lamp', 'steelk', .04); q = [P(s * a, z, .012) for a, z in ((.64, .86), (.76, .86), (.76, .96), (.64, .96))]; n = np.cross(q[1] - q[0], q[3] - q[0]); n = n / np.linalg.norm(n) * (1 if n[1] > 0 else -1); E.flatface(m, q, n, 'amber'); pipe(m, q + q[:1], .008, 'black', 6, bend=0, caps=False)
        for a, b in zip(q, q[1:] + q[:1]): E.flatface(m, [a, b, b - V((0, .04, 0)), a - V((0, .04, 0))], (a + b) / 2 - sum(q) / 4, 'amber')
        A.lamp(m, tuple(P(s * .74, .74, .006)), (0, 1, 0), .028, 'glassw', 'black', .02)
        # двірник, дзеркала на дузі
        a, b = P(s * .30, 1.36, .012), P(s * .64, 1.82, .030); turn(m, [(.020, 0), (.020, .015), (0, .020)], 'steelk', tuple(a), (0, 1, .1), 12); pipe(m, [a + V((0, .012, 0)), b], .008, 'black', 6); pipe(m, [P(s * (.52 + .26 * t), 1.44 + .52 * t, .020) for t in (0, .5, 1)], .008, 'rubber', 6, bend=0)
        M = V((s * 1.47, FA + 2.08, 2.12)); pipe(m, [P(s * 1.06, 2.70, .004), V((s * 1.36, FA + 2.24, 2.62)), V((M[0], M[1], 2.50)), V((M[0], M[1], 1.62))], .013, 'black', 8, bend=.10)
        for z0, z1 in ((2.02, 2.42), (1.66, 1.94)):
            Z.rext(m, Z.rounded([(M[0] - .10, z0), (M[0] + .10, z0), (M[0] + .10, z1), (M[0] - .10, z1)], .05, 4 if hi else 1), M[1] - .035, M[1] + .03, .02 if hi else 0, Z.flat('rubber'), 'y', 2 if hi else 0)
            Q = Z.rounded([(M[0] - .082, z0 + .02), (M[0] + .082, z0 + .02), (M[0] + .082, z1 - .02), (M[0] - .082, z1 - .02)], .04, 4 if hi else 1); E.face(m, [(x, M[1] - .037, z) for x, z in Q], V((0, -1., 0)), [Z.uv('mirror', .5, .5)] * len(Q))
        A.lamp(m, tuple(P(s * .98, 2.82, -.006)), (0, 1, .5), .030, 'amber', 'black', .02)
    q = ring('F', -.92, .92, 2.57, 2.76, .03); pipe(m, q + q[:1], .014, 'rubber', 6, bend=0, caps=False)


def details(m):
    """двері, молдинги, ліхтарі, люки даху"""
    hi = not Z.LOW; q = lambda k, y, z, d=0.: at(k, y, z, -d)
    def strip(k, y0, y1, z0, z1, t, reg): s = 1 if k == 'R' else -1; x = W((z0 + z1) / 2); box(m, *S_(s * (x - .02), s * (x + t)), FA + y0, FA + y1, z0, z1, reg, min(.006, t / 2))
    for y0, y1 in ((-7.15, MD[0] - .02), (MD[1] + .02, FD[0] - .02), (FD[1] + .02, 2.20)): strip('R', y0, y1, 1.600, 1.630, .012, 'steel')
    strip('L', -7.15, 2.20, 1.600, 1.630, .012, 'steel')
    for y0, y1, z0, z1 in (FD, MD):
        y = (y0 + y1) / 2; zz = (z0 + .02, .60, .90, 1.30, 1.60, 1.70, 2.15, z1) if hi else (z0 + .02, .60, 1.60, z1)
        for e in (y - .012, y + .012): pipe(m, [q('R', e, z, .002) for z in zz[:-1]] + [q('R', e, z1 - .02, .002)], .012, 'black', 8, bend=0)
        pipe(m, [q('R', y0 + .01, z, .003) for z in zz] + [q('R', y1 - .01, z, .003) for z in zz[::-1]], .010, 'black', 6, bend=0); strip('R', y0, y1, .40, .425, .016, 'steel')
        for s in (-1, 1): pipe(m, [q('R', y + s * .06, 1.05, .006), q('R', y + s * .06, 1.45, .006)], .010, 'steelk', 6)
    for y in np.linspace(-7.10, -6.90, 6) if hi else (): [pipe(m, [q(k, y, 1.92, .001), q(k, y, 2.48, .001)], .007, 'dark', 6) for k in 'RL']
    for s, k in ((1, 'R'), (-1, 'L')):
        for y, z in ((2.00, .74), (-2.20, .74), (-6.95, .74)): strip(k, y - .045, y + .045, z - .022, z + .022, .018, 'black'); strip(k, y - .038, y + .038, z - .016, z + .016, .026, 'amber')
    # корма
    P = lambda x, z, d=0.: at('B', x, z, -d); ax = (0, -1, .0)
    for s in (-1, 1):
        for z, g in ((1.06, 'lred'), (.94, 'amber'), (.82, 'lred')): A.lamp(m, tuple(P(s * .97, z) + V((0, -.012, 0))), ax, .046, g, 'steelk', .03)
        A.lamp(m, tuple(P(s * .76, .82) + V((0, -.010, 0))), ax, .040, 'glassw', 'steelk', .03); A.lamp(m, tuple(P(s * .80, 2.84)), (0, -1, .3), .032, 'lred', 'whitek', .03)
        box(m, s * .55 - .05, s * .55 + .05, *S_(P(.55, 1.2)[1] + .01, P(.55, 1.2)[1] - .022), 1.18, 1.22, 'steel', .006)
    box(m, -.26, .26, P(0, .77)[1] - .012, P(0, .77)[1] + .004, .69, .85, 'dark', .004)
    # люки даху
    for y in (.40, -2.90, -5.70): box(m, -.32, .32, FA + y - .32, FA + y + .32, 2.94, 3.02, 'white', .02)


def seat(m, x0, x1, y):
    """подвійне сидіння: подушка, нахилена спинка, поручень на спинці"""
    hi = not Z.LOW; f = lambda p, n, c: Z.uv('seat', (p[0] - x0) / (x1 - x0), np.clip((p[2] - 1.25) / .7, 0, 1) if abs(n[1]) > .4 else np.clip((p[1] - y) / .5, 0, 1)); r = .03 if hi else 0; nr = 1 if hi else 0
    Z.rext(m, Z.rounded([(y - .02, 1.26), (y + .44, 1.28), (y + .44, 1.37), (y - .02, 1.34)], .03, 2 if hi else 1), x0, x1, r, f, 'x', nr); Z.rext(m, Z.rounded([(y - .02, 1.34), (y + .06, 1.34), (y - .06, 1.96), (y - .13, 1.95)], .03, 2 if hi else 1), x0, x1, r, f, 'x', nr)
    if hi: pipe(m, [(x0 + .05, y - .095, 1.93), (x0 + .05, y - .11, 2.03), (x1 - .05, y - .11, 2.03), (x1 - .05, y - .095, 1.93)], .013, 'steel', 8, bend=.04); [pipe(m, [(x, y + .10, 1.28), (x, y + .10, base(y + .10) if abs(x) > .515 else .88)], .014, 'steel', 6) for x in (x0 + .12, x1 - .12)]


def salon(m):
    hi = not Z.LOW; rows = np.arange(.30, -6.50, -.76)
    for y in rows: seat(m, -1.17, -.33, FA + y)
    for y in rows:
        if not (MD[0] - .55 < y < MD[1] + .05): seat(m, .33, 1.17, FA + y)
    seat(m, -1.15, 1.15, FA - 6.92); seat(m, -1.00, -.50, FA + 1.15)
    box(m, -1.06, 1.06, FA + 1.98, FA + 2.24, 1.10, 1.34, 'dash', .04)
    if hi:
        c = V((-.75, FA + 1.80, 1.50)); u, v = V((1., 0, 0)), V((0, .55, .835)); t = np.linspace(0, 2 * math.pi, 25); pipe(m, [c + (u * math.cos(a) + v * math.sin(a)) * .24 for a in t], .014, 'black', 8, bend=0, caps=False); pipe(m, [c, c + V((0, .28, -.25))], .022, 'black', 8); [pipe(m, [c, c + (u * math.cos(a) + v * math.sin(a)) * .23], .010, 'black', 6) for a in (math.pi / 2 * 3, math.pi / 6, math.pi * 5 / 6)]
    for x, y in ((1.02, FD[0] - .06), (1.02, MD[1] + .06), (1.02, MD[0] - .06), (-.20, .80)): pipe(m, [(x, FA + y, .88), (x, FA + y, 2.70)], .016, 'yellow', 8)
    for s in (-1, 1): pipe(m, [(s * .52, FA + 1.0, 2.50), (s * .52, FA - 6.6, 2.50)], .014, 'yellow', 8); [pipe(m, [(s * .52, FA + y, 2.50), (s * .52, FA + y, 2.74)], .010, 'yellow', 6) for y in (.95, -2.8, -6.55)]


def chassis(m):
    hi = not Z.LOW
    for s in (-1, 1):
        m.tris += moved(made(G53.front_wheel, s), s * (1.05 - .815 * SC), FA - G53.FA * SC, 0, s=SC).tris; m.tris += moved(made(G53.rear_wheel, s), s * (.915 - .85 * SC), RA - G53.RA * SC, 0, s=SC).tris
        box(m, *S_(s * .40, s * .48), FA - 7.10, FA + 2.10, .58, .80, 'under', .010)
        for y, r in ((FA, .03), (RA, .045)): pipe(m, [(s * .55, y + .70, .68), (s * .55, y + .15, .57), (s * .55, y - .15, .57), (s * .55, y - .70, .68)], r, 'under', 10, bend=.25)
        box(m, *S_(s * .62, s * 1.18), RA - .74, RA - .725, .24, .70, 'rubber', .004)
    pipe(m, [(-.95, FA, .50), (-.55, FA, .42), (.55, FA, .42), (.95, FA, .50)], .045, 'under', 12, bend=.08); pipe(m, [(-.72, RA, .521), (.72, RA, .521)], .08, 'under', 14); turn(m, [(0, -.22), (.13, -.18), (.19, 0), (.13, .18), (0, .22)], 'under', (0, RA, .521), (0, 1, 0), 20); pipe(m, [(0, RA - 1.10, .62), (0, RA - .2, .53)], .040, 'under', 12)
    for y in (FA + 1.9, FA + .9, FA - 1.0, FA - 2.2, FA - 3.3, RA - .8, FA - 7.0): box(m, -.40, .40, y - .035, y + .035, .62, .78, 'under', .008)
    for y in np.linspace(2.1, -7.1, 12): box(m, -1.18, 1.18, FA + y - .025, FA + y + .025, .79, .845, 'under', .006) if min(abs(y), abs(y + BASE)) > .70 else None
    box(m, -.62, .62, FA - 7.05, FA - 5.45, .50, .84, 'under', .04); box(m, -.55, .55, FA - 6.95, FA - 6.20, .46, .52, 'black', .02)                                   # двигун ззаду під підлогою
    box(m, -1.12, -.55, FA - 3.30, FA - 2.40, .48, .80, 'black', .03); box(m, .55, 1.15, FA - 1.95, FA - 1.05, .50, .80, 'under', .02); pipe(m, [(-.70, FA - 6.9, .52), (-.95, FA - 7.32, .48)], .030, 'under', 10)
    for y0, y1, _, _ in (FD, MD): box(m, .50, 1.20, FA + y0 + .02, FA + y1 - .02, .62, .65, 'steel', .006); box(m, .50, .53, FA + y0 + .02, FA + y1 - .02, .62, .84, 'under', .004)                # сходинки дверей


def bus(m): body(m); front(m); details(m); salon(m); chassis(m)


def glass(m):
    """шибки на поверхні кузова, трохи втоплені за рамки"""
    hi = not Z.LOW
    for k, a0, a1, z0, z1, r in WIN:
        n = max(2, int((a1 - a0) / (.16 if k in 'FB' else .30)) + 1) if hi else 3; A_ = np.linspace(a0 + .002, a1 - .002, n); zz = np.linspace(z0 + .002, z1 - .002, 3); N = NRM[k]
        Z.grid(m, [[at(k, a, z, .012) for a in A_] for z in zz], lambda p, q, c, k=k, a0=a0, a1=a1, z0=z0, z1=z1: Z.uv('glass', ((p[1] - FA if k in 'RL' else p[0]) - a0) / (a1 - a0), (p[2] - z0) / (z1 - z0)), nfix=lambda p, n, N=N: n if np.dot(n, N) >= 0 else -n)


def main():
    for c in COL: textures(c)
    for c, K in KITS.items(): K.export('vehicles/laz42021_' + c, bus, ((False, 0, 300), (True, 300, 3000)), glass=glass)


if __name__ == '__main__': main()
