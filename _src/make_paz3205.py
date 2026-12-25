"""Автобус ПАЗ-3205 (vehicles/paz3205_blue білий із блакитними смугами, paz3205_green білий із зеленим низом).

Зразок - габаритна схема (7000 x 2500 x 2947 мм, база 3600, передній звис 1274, підлога 875 мм) і фото справа, зліва, спереду збоку й ззаду; усе лише для перегляду.
Вікна й колісні арки вирізано альфою, за ними прозоре скло й салон. Припущення: розстановка сидінь, низ рами й дах узагальнені; написів, номерів і емблем немає.
Осі: x праворуч, y вперед, z вгору; початок координат на землі посередині довжини. У таблицях y рахується від переднього моста (додаємо FA). Запуск: python make_paz3205.py [тека виводу]"""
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
REG = {'sideR': (0, 0, 2048, 740), 'sideL': (0, 740, 2048, 740), 'front': (2048, 0, 730, 740), 'rear': (2048, 740, 730, 740), 'roof': (2778, 0, 1318, 480), 'inR': (2778, 480, 1024, 370), 'inL': (2778, 850, 1024, 370), 'inF': (2778, 1220, 365, 370), 'inB': (3143, 1220, 365, 370), 'floor': (3508, 1220, 588, 300),
       'glass': (3802, 480, 290, 370), 'white': (0, 1500, 2048, 44), 'black': (0, 1544, 2048, 44), 'under': (0, 1588, 2048, 44), 'steel': (0, 1632, 2048, 44), 'yellow': (0, 1676, 2048, 44), 'seat': (0, 1740, 300, 300), 'tyre': (320, 1740, 240, 200), 'rim': (580, 1740, 200, 200), 'lamp': (800, 1740, 128, 128),
       **{k: (960 + 50 * (i % 6), 1740 + 50 * (i // 6), 46, 46) for i, k in enumerate(('dark', 'amber', 'lred', 'steelk', 'rubber', 'whitek', 'grey', 'mirror', 'glassw', 'dash'))}}
COL = {'blue': (44, 104, 176), 'green': (24, 104, 66)}; WH = (226, 227, 222)
KITS = {c: Kit('paz3205_' + c, REG, 4096, 2048, ('white', 'black', 'under', 'steel', 'yellow'), 3205) for c in COL}
for k_ in KITS.values(): k_.nml = 'paz3205'
FA = 2.226; RA = FA - 3.60; R = G53.R; AR = .585                                              # мости, колесо, радіус арки
I = lambda q, a, b: float(np.interp(q, a, b))
W = lambda z: I(z, (.36, .60, 1.50, 1.66, 2.64), (1.225, 1.245, 1.250, 1.243, 1.172))
YF = lambda z: I(z, (.36, .90, 1.46, 2.64), (1.165, 1.185, 1.175, 1.000))
YB = lambda z: I(z, (.36, .55, 1.00, 1.60, 2.64), (-5.680, -5.700, -5.715, -5.700, -5.560))
BF, BR, CF, CR = .100, .045, .27, .16                                                         # прогин лоба й корми, радіуси кутів
# вікна: (сторона, y0, y1, z0, z1, радіус); сторони R, L - борти (y від моста), F, B - лоб і корма (x)
WIN = [('R', -5.03, -4.39, 1.66, 2.34, .07), ('R', -4.24, -3.06, 1.64, 2.60, .09), ('R', -2.97, -1.80, 1.64, 2.60, .09), ('R', -1.665, -1.355, 1.44, 2.38, .06), ('R', -1.285, -.975, 1.44, 2.38, .06), ('R', -.84, -.50, 1.66, 2.60, .08), ('R', -.43, .78, 1.66, 2.60, .09),
       ('L', .02, .80, 1.68, 2.56, .09), ('L', -1.42, -.12, 1.64, 2.60, .09), ('L', -2.66, -1.50, 1.64, 2.60, .09), ('L', -3.78, -2.74, 1.64, 2.60, .09), ('L', -4.90, -3.86, 1.64, 2.60, .09), ('F', -1.085, 1.085, 1.52, 2.58, .10), ('B', -1.02, 1.02, 1.66, 2.58, .11)]
DR, DE, DD = (-1.72, -.92, .42, 2.47), (-5.12, -4.28, .40, 2.46), (-.06, .88, 1.00, 2.62)      # двері: службові, запасні, водія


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


NRM = {'R': V((1., 0, .05)), 'L': V((-1., 0, .05)), 'F': V((0, 1., .12)), 'B': V((0, -1., .1))}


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
    d = min(abs(y - FA), abs(y - FA + 3.60)); return max(.88, R + math.sqrt(AR ** 2 - d * d) if d < AR else 0)


def uvf(R_, L_, F_, B_, sg=1):
    def f(p, n, c):
        n = n * sg; y = p[1] - FA; v = (p[2] - .36) / 2.56
        if abs(n[0]) > .71: return Z.uv(R_, (y + 5.80) / 7.10, v) if p[0] > 0 else Z.uv(L_, (1.30 - y) / 7.10, v)
        if abs(n[2]) > .75: return Z.uv('roof' if sg > 0 else 'grey', (y + 5.80) / 7.10, (p[0] + 1.27) / 2.54) if sg > 0 else Z.uv('grey', .5, .5)
        return Z.uv(F_, (1.265 - p[0]) / 2.53, v) if n[1] > 0 else Z.uv(B_, (p[0] + 1.265) / 2.53, v)
    return f


f_out, f_in = uvf('sideR', 'sideL', 'front', 'rear'), uvf('inR', 'inL', 'inF', 'inB', -1)


# ---------------------------------------------------------------- текстури
def px(k, a, z):
    """(a, z) у метрах -> піксель ділянки"""
    _, _, w, h = REG[{'R': 'sideR', 'L': 'sideL', 'F': 'front', 'B': 'rear'}[k]]; u = {'R': (a + 5.80) / 7.10, 'L': (1.30 - a) / 7.10, 'F': (1.265 - a) / 2.53, 'B': (a + 1.265) / 2.53}[k]
    return 1.5 + u * (w - 3), h - 1.5 - (z - .36) / 2.56 * (h - 3)


def rect(k, a0, a1, z0, z1): (x0, y1), (x1, y0) = px(k, a0, z0), px(k, a1, z1); return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def textures(c):
    K = KITS[c]; col = COL[c]; E.K = K; ln = (120, 122, 120); names = {'R': 'sideR', 'L': 'sideL', 'F': 'front', 'B': 'rear'}
    for k in (*names.values(), 'roof'): K.paint(k, WH, 9, .006, 140, 0, .01)
    K.paint('white', WH, 9, .02, 130); K.paint('black', (34, 34, 33), 9, .08, 60); K.paint('under', (42, 41, 38), 9, .2, 40); K.paint('steel', (170, 172, 172), 9, .04, 140, 160); K.paint('yellow', (222, 176, 30), 9, .03, 130); K.paint('floor', (92, 88, 82), 9, .14, 40)
    fillr = lambda d, r, fill: d.polygon([(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])], fill=fill)
    def stripes(d, k):
        B = (-9, 9) if k in 'FB' else (-5.9, 1.4); skip = DR if k == 'R' else None
        segs = [B] if not skip else [(B[0], skip[0] - .02), (skip[1] + .02, B[1])]
        for a, b in segs:
            a, b = max(a, -1.265 if k in 'FB' else -5.8), min(b, 1.265 if k in 'FB' else 1.3)
            if k in 'RLB': [fillr(d, rect(k, a, b, z0, z1), fill=col) for z0, z1 in ((1.50, 1.535), (1.44, 1.475))]
            if c == 'blue' and k in 'RL': fillr(d, rect(k, a, b, .88, 1.02), fill=col)
            if c == 'green' and k in 'RLB': fillr(d, rect(k, a, b, .36, 1.00), fill=col)
    def seam(d, k, a0, a1, z0, z1, w=3): x0, y0, x1, y1 = rect(k, a0, a1, z0, z1); d.line([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], fill=ln, width=w)
    def sR(d, a, b):
        stripes(d, 'R'); seam(d, 'R', *DE); seam(d, 'R', *DR, 5); seam(d, 'R', -2.975, -2.395, .55, 1.09); seam(d, 'R', -2.385, -1.80, .55, 1.09); seam(d, 'R', -.04, .57, 1.18, 1.59, 2)
        for y in (-5.30, -5.45): d.line([px('R', y, 1.7), px('R', y, 2.5)], fill=(196, 197, 193), width=3)
    def sL(d, a, b): stripes(d, 'L'); seam(d, 'L', *DD); seam(d, 'L', -2.4, -1.75, .55, 1.09); seam(d, 'L', -4.95, -4.45, .62, 1.20)
    def sF(d, a, b): stripes(d, 'F'); seam(d, 'F', -1.02, 1.02, 1.285, 1.50, 2); fillr(d, rect('F', -1.09, 1.09, .89, 1.265), fill=(26, 26, 26))
    def sB(d, a, b): stripes(d, 'B'); seam(d, 'B', -.50, .50, .84, 1.60); seam(d, 'B', -.26, .26, .86, 1.16, 2); seam(d, 'B', -1.04, -.54, .83, 1.10, 2); seam(d, 'B', .54, 1.04, .83, 1.10, 2)
    for k, fn in (('R', sR), ('L', sL), ('F', sF), ('B', sB)): E.smooth(names[k], fn)
    for k in names.values(): h = REG[k][3]; K.blend(k, np.clip(np.linspace(-2.6, 1, h), 0, 1)[:, None] * np.clip(K.n(k, 8) * .12 + .5, 0, 1) * .30, (124, 108, 88))
    K.lines('roof', us=[(i + .5) / 18 for i in range(18)], w=5, dark=.93, depth=1.4)
    # отвори вікон і арок, низ бортів
    for k, nm in names.items():
        _, _, w, h = REG[nm]; q = 4; m = np.full((h * q, w * q), 255, np.uint8); e = AR * (w - 3) / 7.10
        for k2, a0, a1, z0, z1, r in WIN:
            if k2 != k: continue
            x0, y0, x1, y1 = [int(round(v * q)) for v in rect(k, a0, a1, z0, z1)]; rr = int(r * (w - 3) / (7.10 if k in 'RL' else 2.53) * q); cv2.rectangle(m, (x0 + rr, y0), (x1 - rr, y1), 0, -1); cv2.rectangle(m, (x0, y0 + rr), (x1, y1 - rr), 0, -1)
            for u in (x0 + rr, x1 - rr): [cv2.circle(m, (u, v), rr, 0, -1) for v in (y0 + rr, y1 - rr)]
        if k in 'RL':
            for y in (0, -3.60): cx, cy = px(k, y, R); cv2.ellipse(m, (int(cx * q), int(cy * q)), (int(e * q), int(AR / 2.56 * (h - 3) * q)), 0, 0, 360, 0, -1); x0, y0, x1, y1 = [int(v * q) for v in rect(k, y - AR, y + AR, .30, R)]; cv2.rectangle(m, (x0, y0), (x1, y1 + 20), 0, -1)
            bot = [(-5.8, .56), (-5.16, .56), (-5.14, .39), (-4.26, .39), (-4.24, .47), (-1.75, .47), (-1.74, .41), (-.90, .41), (-.89, .48), (1.3, .50)] if k == 'R' else [(-5.8, .56), (-4.24, .50), (1.3, .50)]; pts = [px(k, y, z) for y, z in bot]; x = np.arange(w * q); z = np.interp(x if k == 'R' else -x, [p[0] * q * (1 if k == 'R' else -1) for p in pts], [p[1] * q for p in pts]); m[np.arange(h * q)[:, None] > z[None]] = 0
        else: m[int(px(k, 0, .50 if k == 'F' else .56)[1] * q):] = 0
        al = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA); K.cut(K.alpha, nm)[:] = al; nm2 = {'R': 'inR', 'L': 'inL', 'F': 'inF', 'B': 'inB'}[k]; K.fill(nm2, (186, 182, 170), 60, 0, .03, .04); _, _, w2, h2 = REG[nm2]; K.cut(K.alpha, nm2)[:] = cv2.resize(al, (w2, h2), interpolation=cv2.INTER_AREA)
        g = K.cut(K.rgb, nm2); yy = np.linspace(2.92, .36, h2); g[(yy < 1.62)] *= .80; g[(yy < .87)] *= .34
    _, _, w, h = REG['glass']; g = np.linspace(0, 1, h)[:, None, None]; K.fill('glass', (150, 168, 176), 245); K.cut(K.rgb, 'glass')[:] = V((176, 192, 200)) * (1 - g) + V((112, 128, 136)) * g; yy, xx = np.mgrid[0:h, 0:w]; K.cut(K.alpha, 'glass')[:] = (60 + 34 * np.clip(1 - np.abs((xx + yy * .7) % 260 - 70) / 30, 0, 1)).astype(np.uint8)
    K.fill('seat', (108, 44, 40), 40, 0, .05, .05); K.lines('seat', us=(.49, .51), w=3, dark=.6, depth=2); K.lines('seat', vs=[i / 8 for i in range(1, 8)], w=2, dark=.85, depth=.8)
    A.tyre_tex(K, (206, 206, 200)); g, r = K.cut(K.rgb, 'tyre'), K.cut(K.rel, 'tyre'); h, wd = r.shape; vv, uu = np.mgrid[0:h, 0:wd]; u = uu / wd; g[:] = g * .5 + V((44, 43, 41)) * .5; n = 10 * vv / h
    t = np.abs(u - .5) < .19; gr = t & ((((n + (u > .5) * .5) % 1) < .30) | (np.abs(u - .5 - .03 * np.sign(np.sin(n * math.pi * 2))) < .018)); g[gr] *= .42; r[gr] -= 2.6
    K.fill('lamp', (208, 214, 214), 240); yy, xx = np.mgrid[0:128, 0:128]; q = np.hypot(xx - 64, yy - 64) / 64; K.cut(K.rgb, 'lamp')[:] *= np.where(q > .94, .45, np.where(q < .30, 1.12, 1 - .12 * ((xx % 10) < 2)))[..., None]
    for k, cc, gl in (('dark', (14, 14, 13), 12), ('amber', (228, 124, 24), 210), ('lred', (160, 18, 16), 210), ('steelk', (126, 128, 128), 130), ('rubber', (30, 30, 29), 30), ('whitek', WH, 120), ('grey', (196, 192, 180), 50), ('mirror', (150, 166, 178), 250), ('glassw', (206, 212, 212), 235), ('dash', (44, 44, 42), 40)): K.fill(k, cc, gl)
    K.save(alpha=True, nml=c == 'blue')


# ---------------------------------------------------------------- кузов
def ring(k, a0, a1, z0, z1, r, d=0., n=4, m_=6):
    """контур вікна на поверхні (кути заокруглені, довгі сторони поділені за вигином)"""
    Q = Z.rounded([(a0, z0), (a1, z0), (a1, z1), (a0, z1)], r, n); out = []
    for i, p in enumerate(Q):
        q = Q[(i + 1) % len(Q)]; j = max(1, int(np.hypot(*(V(q) - V(p))) / .18)) if not Z.LOW else max(1, int(np.hypot(*(V(q) - V(p))) / .5)); out += [tuple(V(p) + (V(q) - V(p)) * t / j) for t in range(j)]
    return [at(k, a, z, d) for a, z in out]


def body(m):
    hi = not Z.LOW; lv = (.36, .60, .90, 1.00, 1.46, 1.60, 1.66, 2.00, 2.35, 2.64) if hi else (.36, .60, 1.46, 1.66, 2.64)
    roof = lambda d: [(2.64 + .245 * math.sin(a), plan(2.64, d + .9 * (1 - math.cos(a)) ** 1.3)) for a in np.linspace(0, math.pi / 2, 9 if hi else 4)[1:]]
    A.loft_z(m, [(z, plan(z)) for z in lv] + roof(0), f_out, bottom=False); low = [z for z in lv if z > .87]
    g = [[V((x, y, z)) for x, y in plan(z, .04)] for z in (.88, *low)] + [[V((x, y, z - .04)) for x, y in q] for z, q in roof(.04)]; C = V((0, FA - 2.3, 1.75)); Z.grid(m, g, f_in, close_j=True, nfix=lambda p, n: n if np.dot(n, p - V((0, np.clip(p[1], FA - 4.4, FA - .1), 1.75))) < 0 else -n); Z.cap(m, g[-1], (0, 0, -1), Z.flat('grey'))
    Z.grid(m, [[V((x, y, z)) for x, y in plan(z, .012)] for z in (.36, .60, .842)], f_in, close_j=True, nfix=lambda p, n: n if np.dot(n[:2], p[:2] - V((0, np.clip(p[1], FA - 4.4, FA - .1)))) < 0 else -n)      # спідниця зсередини
    for z, sg, reg in ((.88, 1, None), (.84, -1, 'rubber')):                                  # підлога обходить колісні ніші
        e = math.sqrt(AR ** 2 - (z - R) ** 2); Y = [-9, *sorted((-3.60 - e, -3.60 + e, -e, e)), 9]
        for i, (c, d) in enumerate(zip(Y, Y[1:])):
            q = clip(clip(plan(z, .03 if sg > 0 else .002), 1, FA + c, 1), 1, FA + d, -1); q = clip(clip(q, 0, -.516, 1), 0, .516, -1) if i % 2 else q
            Z.cap(m, [(x, y, z) for x, y in q], (0, 0, sg), Z.flat(reg) if reg else lambda p, n, c: Z.uv('floor', (p[1] - FA + 5.8) / 7.1, (p[0] + 1.25) / 2.5))
    # гумові рамки й перемички вікон
    for k, a0, a1, z0, z1, r in WIN:
        q = ring(k, a0, a1, z0, z1, r); pipe(m, q + q[:1], .019 if k in 'FB' else .016, 'rubber', 8, bend=0, caps=False)
        if k in 'RL' and z1 == 2.60 and a1 - a0 > .9 and a1 < -1.4 or (k, a0) == ('L', -1.42):
            for f in (lambda t: (a0 + (a1 - a0) * t, 2.28), lambda t: ((a0 + a1) / 2, 2.28 + .32 * t)): p, e = at(k, *f(0)), at(k, *f(1)); pipe(m, [p, e], .011, 'steel', 8)
    pipe(m, [at('F', 0, z, -.002) for z in np.linspace(1.52, 2.58, 5)], .020, 'rubber', 8, bend=0); pipe(m, [at('B', 0, z, -.002) for z in (1.66, 2.12, 2.58)], .012, 'rubber', 8, bend=0); p = [at('L', .42, z) for z in (1.68, 2.56)]; pipe(m, p, .011, 'rubber', 8)
    def hub(p, s, y): a = V((p[1] - FA - y, p[2] - R)); a = a / np.linalg.norm(a) * (AR + .03); return V((s * 1.225, FA + y + a[0], R + a[1]))
    for s in (-1, 1):
        for y in (0, -3.60):                                                                 # розширювачі арок і підкрилки
            T = np.linspace(-.02, math.pi + .02, 29 if hi else 9); P = [[V((s * (1.247 + x), FA + y + q * math.cos(t), max(.44, R + q * math.sin(t)))) for q, x in ((AR - .012, -.06), (AR - .010, .030), (AR + .025, .040), (AR + .070, .004), (AR + .072, -.01))] for t in T]
            Z.grid(m, P, Z.flat('rubber'), nfix=lambda p, n, s=s, y=y: n if np.dot(n, p - hub(p, s, y)) >= 0 else -n)
            Z.grid(m, [[V((x, FA + y + (AR - .004) * math.cos(t), R + (AR - .004) * math.sin(t))) for x in (s * .52, s * 1.22)] for t in T], Z.flat('under'), nfix=lambda p, n, y=y: n if np.dot(n, p - V((p[0], FA + y, R))) < 0 else -n)
            q = [V((s * .521, FA + y + (AR - .004) * math.cos(t), R + (AR - .004) * math.sin(t))) for t in T]; Z.cap(m, q, (s, 0, 0), Z.flat('rubber')); w_ = [V((s * .515, *p[1:])) for p in q]; Z.cap(m, w_, (-s, 0, 0), Z.flat('grey')); Z.grid(m, [[V((x, FA + y + AR * math.cos(t), R + AR * math.sin(t))) for x in (s * .515, s * 1.20)] for t in np.linspace(math.asin((.87 - R) / AR), math.pi - math.asin((.87 - R) / AR), 21 if hi else 7)], Z.flat('grey'), nfix=lambda p, n, y=y: n if np.dot(n, p - V((p[0], FA + y, R))) >= 0 else -n)
    # передній бампер обгинає кути
    G = [[V((x * .972, y, z)) for x, y in sorted((p for p in plan(z, -d) if p[1] - FA > .62), key=lambda p: math.atan2(p[0], p[1] - FA + .3))] for z, d in ((.485, .020), (.50, .060), (.52, .072), (.82, .078), (.845, .066), (.855, 0))]
    Z.grid(m, G, Z.flat('whitek'), nfix=lambda p, n: n if np.dot(n, p - V((0, FA + .5, .68))) >= 0 else -n)
    for e in (0, -1): Z.cap(m, [g[e] for g in G], (0, -1, 0), Z.flat('whitek'))
    bf = lambda x, z, d=.078: V((x, FA + yfront(x, .7) + d, z))
    for a, b in ((-.62, -.40), (.40, .62)): E.flatface(m, [bf(x, z, .087) for x, z in ((a, .60), (b, .60), (b, .74), (a, .74))], (0, 1, 0), 'dark'); x = (a + b) / 2; pipe(m, [bf(x - .045, .64, .07), bf(x - .045, .64, .11), bf(x + .045, .64, .11), bf(x + .045, .64, .07)], .013, 'black', 8, bend=.02)


def front(m):
    """передок: чорне поле з рейками, фари, прорізи, двірники, дзеркала"""
    hi = not Z.LOW; P = lambda x, z, d=0.: at('F', x, z, -d); xs = lambda a, b: np.linspace(a, b, 9 if hi else 3)
    for z in (1.250, 1.215, 1.180, 1.145, 1.110) if hi else (1.25, 1.11): pipe(m, [P(x, z, .004) for x in xs(-.66, .66)], .009, 'black', 6, bend=0)
    G = [[P(x, z, d) for x in xs(-.57, .57)] for z, d in ((.895, .0), (.90, .016), (1.075, .016), (1.08, .0))]; Z.grid(m, G, Z.flat('whitek'), nfix=lambda p, n: n if n[1] >= 0 else -n)
    for x0 in (-.36, 0, .36):
        for z in (.955, 1.015): pipe(m, [P(x, z, .016) for x in np.linspace(x0 - .12, x0 + .12, 3)], .010, 'dark', 6, bend=0)
    for s in (-1, 1):
        p = P(s * .775, 1.065, .0); A.lamp(m, tuple(p - V((0, .010, 0))), (0, 1, 0), .085, 'lamp', 'steelk', .04); q = [P(s * a, z, .012) for a, z in ((.885, .98), (1.00, .98), (1.00, 1.15), (.885, 1.15))]; n = np.cross(q[1] - q[0], q[3] - q[0]); n = n / np.linalg.norm(n) * (1 if n[1] > 0 else -1); E.flatface(m, q, n, 'amber'); pipe(m, q + q[:1], .008, 'black', 6, bend=0, caps=False)
        for a, b in zip(q, q[1:] + q[:1]): E.flatface(m, [a, b, b - V((0, .05, 0)), a - V((0, .05, 0))], (a + b) / 2 - sum(q) / 4, 'amber')
        # двірник, дзеркало на дузі
        a, b = P(s * .30, 1.49, .012), P(s * .62, 1.86, .030); turn(m, [(.020, 0), (.020, .015), (0, .020)], 'steelk', tuple(a), (0, 1, .1), 12); pipe(m, [a + V((0, .012, 0)), b], .008, 'black', 6); pipe(m, [P(s * (.50 + .24 * t), 1.60 + .50 * t, .020) for t in (0, .5, 1)], .008, 'rubber', 6, bend=0)
        M = V((s * 1.46, FA + .86, 2.16)); pipe(m, [P(s * 1.06, 2.66, .004), V((s * 1.34, FA + 1.02, 2.60)), V((M[0], M[1], 2.50)), V((M[0], M[1], 1.92))], .013, 'black', 8, bend=.10); Z.rext(m, Z.rounded([(M[0] - .10, 1.95), (M[0] + .10, 1.95), (M[0] + .10, 2.38), (M[0] - .10, 2.38)], .05, 4 if hi else 1), M[1] - .035, M[1] + .03, .02 if hi else 0, Z.flat('rubber'), 'y', 2 if hi else 0)
        Q = Z.rounded([(M[0] - .082, 1.97), (M[0] + .082, 1.97), (M[0] + .082, 2.36), (M[0] - .082, 2.36)], .04, 4 if hi else 1); E.face(m, [(x, M[1] - .037, z) for x, z in Q], V((0, -1., 0)), [Z.uv('mirror', .5, .5)] * len(Q))
        # габарит на даху
        A.lamp(m, tuple(P(s * .86, 2.62, -.006)), (0, 1, .5), .030, 'amber', 'black', .02)
    # прорізи обдуву під склом і решітка над склом
    for x in np.linspace(.42, .98, 12) if hi else (): pipe(m, [P(x, 1.335, .002), P(x, 1.435, .002)], .011, 'dark', 6)


def details(m):
    """двері, ручки, молдинги, решітка, ліхтарі, люки даху"""
    hi = not Z.LOW; q = lambda k, y, z, d=0.: at(k, y, z, -d)
    def strip(k, y0, y1, z0, z1, t, reg): s = 1 if k == 'R' else -1; x = W((z0 + z1) / 2); box(m, *S_(s * (x - .02), s * (x + t)), FA + y0, FA + y1, z0, z1, reg, min(.006, t / 2))
    strip('R', -4.24, -1.78, 1.100, 1.130, .014, 'black'); strip('L', -4.90, -.66, 1.100, 1.130, .014, 'black')
    y = (DR[0] + DR[1]) / 2; zz = (.42, .90, 1.30, 1.50, 1.66, 2.10, DR[3]) if hi else (.42, 1.50, DR[3])
    for e in (y - .014, y + .014): pipe(m, [q('R', e, z, .002) for z in zz[:-1]] + [q('R', e, 2.45, .002)], .014, 'black', 8, bend=0)
    pipe(m, [q('R', DR[0] + .01, z, .003) for z in zz] + [q('R', DR[1] - .01, z, .003) for z in zz[::-1]], .010, 'black', 6, bend=0); strip('R', DR[0], DR[1], .40, .425, .016, 'steel')
    for a in (-1.665, -1.285): pipe(m, [q('R', a + .02, 1.36, .004), q('R', a + .29, 1.36, .004)], .006, 'grey', 6)
    strip('R', -4.40, -4.36, 1.02, 1.12, .016, 'white')                                      # завіси й ручка запасних дверей
    for z in (.70, 1.36, 2.28): strip('R', -4.305, -4.255, z - .04, z + .04, .016, 'white')
    pipe(m, [q('R', -5.04, 1.50, .0), q('R', -5.04, 1.50, .04), q('R', -4.90, 1.50, .04)], .010, 'steelk', 8, bend=.02); box(m, *S_(W(1.5) - .01, W(1.5) + .008), FA - 5.07, FA - 4.95, 1.48, 1.52, 'black', .005)
    pipe(m, [q('L', .02, 1.50, .0), q('L', .02, 1.50, .035), q('L', .14, 1.50, .035)], .009, 'steelk', 8, bend=.015); box(m, *S_(-W(1.5) + .01, -W(1.5) - .008), FA - .01, FA + .16, 1.48, 1.52, 'black', .005)
    for z in (1.20, 2.40): strip('L', .86, .90, z - .05, z + .05, .014, 'white')
    for y in np.linspace(.0, .53, 15) if hi else (): pipe(m, [q('R', y, 1.22, .001), q('R', y, 1.55, .001)], .007, 'dark', 6)
    for y in (-2.47, -2.00): turn(m, [(.018, 0), (.018, .006), (0, .008)], 'steelk', tuple(q('R', y, .60)), (1, 0, 0), 12)
    for s, k in ((1, 'R'), (-1, 'L')):
        for y, z in ((-.72, .86), (-2.94 if s > 0 else -2.90, .80), (-5.40, .70)): strip(k, y - .045, y + .045, z - .022, z + .022, .018, 'black'); strip(k, y - .038, y + .038, z - .016, z + .016, .026, 'amber')
    # корма
    P = lambda x, z, d=0.: at('B', x, z, -d); ax = (0, -1, .0)
    for s in (-1, 1):
        for x, g in ((.64, 'lred'), (.79, 'glassw'), (.94, 'lred')): p = P(s * x, .965); A.lamp(m, tuple(p + V((0, .012, 0))), ax, .058, g, 'steelk', .03)
        A.lamp(m, tuple(P(s * .98, .70, .012) + V((0, .01, 0))), ax, .036, 'lred', 'black', .02); A.lamp(m, tuple(P(s * .72, 2.70)), (0, -1, .3), .036, 'lred', 'whitek', .03)
        for z in (1.60,): box(m, s * .32 - .035, s * .32 + .035, *S_(P(.3, z)[1] + .01, P(.3, z)[1] - .020), z - .03, z + .04, 'white', .006)
    G = [[P(x, z, d) for x in np.linspace(-1.13, 1.13, 13 if hi else 5)] for z, d in ((.555, .0), (.56, .022), (.785, .026), (.80, .0))]; Z.grid(m, G, Z.flat('whitek'), nfix=lambda p, n: n if n[1] < 0 else -n)
    box(m, -.17, .17, P(0, 1.2)[1] - .045, P(0, 1.2)[1] + .01, 1.18, 1.23, 'white', .010); turn(m, [(.022, 0), (.022, .010), (0, .014)], 'steelk', tuple(P(0, .90)), ax, 14)
    # люки даху й ребра
    for y in (-.70, -2.26, -3.54): box(m, -.30, .30, FA + y - .28, FA + y + .28, 2.87, 2.935, 'white', .02)


def seat(m, x0, x1, y):
    """подвійне сидіння: подушка, нахилена спинка, труба з поручнем"""
    hi = not Z.LOW; f = lambda p, n, c: Z.uv('seat', (p[0] - x0) / (x1 - x0), np.clip((p[2] - 1.25) / .7, 0, 1) if abs(n[1]) > .4 else np.clip((p[1] - y) / .5, 0, 1)); r = .03 if hi else 0; nr = 1 if hi else 0
    Z.rext(m, Z.rounded([(y - .02, 1.26), (y + .42, 1.28), (y + .42, 1.37), (y - .02, 1.34)], .03, 2 if hi else 1), x0, x1, r, f, 'x', nr); Z.rext(m, Z.rounded([(y - .02, 1.34), (y + .06, 1.34), (y - .05, 1.90), (y - .12, 1.89)], .03, 2 if hi else 1), x0, x1, r, f, 'x', nr)
    if hi: pipe(m, [(x0 + .05, y - .085, 1.87), (x0 + .05, y - .10, 1.97), (x1 - .05, y - .10, 1.97), (x1 - .05, y - .085, 1.87)], .013, 'steel', 8, bend=.04); [pipe(m, [(x, y + .10, 1.28), (x, y + .10, base(y + .10) if abs(x) > .515 else .88)], .014, 'steel', 6) for x in (x0 + .12, x1 - .12)]


def salon(m):
    hi = not Z.LOW
    for y in (-1.15, -1.88, -2.61, -3.34, -4.07): seat(m, -1.17, -.33, FA + y)
    for y in (-2.50, -3.23, -3.96): seat(m, .33, 1.17, FA + y)
    seat(m, -1.10, .45, FA - 5.22); seat(m, -.95, -.45, FA - .25)
    box(m, -1.10, 1.10, FA + .62, FA + .98, 1.20, 1.50, 'dash', .04); box(m, -.36, .42, FA - .35, FA + .75, .88, 1.30, 'dash', .06)                                           # панель, кожух двигуна
    if hi:
        c = V((-.70, FA + .38, 1.62)); u, v = V((1., 0, 0)), V((0, .55, .835)); t = np.linspace(0, 2 * math.pi, 25); pipe(m, [c + (u * math.cos(a) + v * math.sin(a)) * .23 for a in t], .014, 'black', 8, bend=0, caps=False); pipe(m, [c, c + V((0, .28, -.25))], .022, 'black', 8); [pipe(m, [c, c + (u * math.cos(a) + v * math.sin(a)) * .22], .010, 'black', 6) for a in (math.pi / 2 * 3, math.pi / 6, math.pi * 5 / 6)]
    for x, y in ((1.02, -.86), (1.02, -1.78), (-.30, -.62), (.62, -4.30)): pipe(m, [(x, FA + y, .88), (x, FA + y, 2.70 if abs(x) < .9 else 2.60)], .016, 'yellow', 8)
    for s in (-1, 1): pipe(m, [(s * .52, FA - .7, 2.56), (s * .52, FA - 4.9, 2.56)], .014, 'yellow', 8); [pipe(m, [(s * .52, FA + y, 2.56), (s * .52, FA + y, 2.80)], .010, 'yellow', 6) for y in (-.75, -2.8, -4.85)]


def chassis(m):
    hi = not Z.LOW
    for s in (-1, 1):
        m.tris += moved(made(G53.front_wheel, s), s * .175, FA - G53.FA, 0).tris; m.tris += moved(made(G53.rear_wheel, s), s * .030, RA - G53.RA, 0).tris; box(m, *S_(s * .37, s * .44), FA - 5.40, FA + 1.0, .60, .80, 'under', .010)
        for y, r in ((FA, .03), (RA, .042)): pipe(m, [(s * .50, y + .66, .66), (s * .50, y + .15, .55), (s * .50, y - .15, .55), (s * .50, y - .66, .66)], r, 'under', 10, bend=.25)
        box(m, *S_(s * .62, s * 1.18), RA - .70, RA - .685, .22, .70, 'rubber', .004)
    pipe(m, [(-.90, FA, .46), (-.55, FA, .40), (.55, FA, .40), (.90, FA, .46)], .045, 'under', 12, bend=.08); pipe(m, [(-.72, RA, R), (.72, RA, R)], .075, 'under', 14); turn(m, [(0, -.22), (.13, -.18), (.185, 0), (.13, .18), (0, .22)], 'under', (0, RA, R), (0, 1, 0), 20); pipe(m, [(0, FA - .8, .62), (0, RA + .2, R + .02)], .038, 'under', 12)
    for y in (FA + .9, FA - 1.0, FA - 2.2, RA + .6, RA - .9, FA - 5.3): box(m, -.38, .38, y - .035, y + .035, .62, .78, 'under', .008)
    for y in np.linspace(.8, -5.3, 8): box(m, -1.18, 1.18, FA + y - .025, FA + y + .025, .79, .845, 'under', .006) if min(abs(y), abs(y + 3.6)) > .66 else None
    box(m, -.30, .30, FA - .75, FA + .55, .42, .84, 'under', .05); box(m, -1.12, -.48, FA - 2.35, FA - 1.55, .44, .80, 'black', .03); box(m, .50, 1.15, FA - 2.95, FA - 1.85, .50, .80, 'under', .02); turn(m, [(0, -.40), (.08, -.39), (.095, -.35), (.095, .35), (.08, .39), (0, .40)], 'steel', (-.62, FA - 4.75, .56), (0, 1, 0), 18); pipe(m, [(-.62, FA - 5.14, .56), (-.62, FA - 5.62, .50)], .028, 'under', 10)
    box(m, .42, 1.18, FA - 1.66, FA - .98, .44, .47, 'steel', .006); box(m, .44, .47, FA - 1.66, FA - .98, .46, .84, 'under', .004)                                  # підніжка службових дверей


def bus(m): body(m); front(m); details(m); salon(m); chassis(m)


def glass(m):
    """шибки на поверхні кузова, трохи втоплені за рамки"""
    hi = not Z.LOW
    for k, a0, a1, z0, z1, r in WIN:
        n = max(2, int((a1 - a0) / (.16 if k in 'FB' else .30)) + 1) if hi else 3; A_ = np.linspace(a0 + .002, a1 - .002, n); zz = np.linspace(z0 + .002, z1 - .002, 3); N = NRM[k]
        # кути шибки лежать за кузовом (панель втоплена на 1 см), тому зрізати їх не треба
        Z.grid(m, [[at(k, a, z, .012) for a in A_] for z in zz], lambda p, q, c, k=k, a0=a0, a1=a1, z0=z0, z1=z1: Z.uv('glass', ((p[1] - FA if k in 'RL' else p[0]) - a0) / (a1 - a0), (p[2] - z0) / (z1 - z0)), nfix=lambda p, n, N=N: n if np.dot(n, N) >= 0 else -n)


def main():
    for c in COL: textures(c)
    for c, K in KITS.items(): K.export('vehicles/paz3205_' + c, bus, ((False, 0, 300), (True, 300, 3000)), glass=glass)


if __name__ == '__main__': main()
