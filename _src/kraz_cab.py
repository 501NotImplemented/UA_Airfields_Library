"""Кабіна, передок і диски КрАЗ-255/257/258 для make_tz22 та машин на цьому шасі.

Габарити - з креслення КрАЗ-258 (the-blueprints.com, 86589: вид збоку, спереду, ззаду, згори). Шви, жалюзі, двері, крило, решітка й диск - за фото
Wikimedia Commons: Semi-trailer KrAZ-255V Left side.jpg і Back side.jpg, KrAZ 12. Internationales Maritimes-Fahrzeugtreffen (P1060838, 1060846-HDR),
KrAZ (36286566724).jpg, Kraz-257 in Techical museum Togliatti.JPG, KRAZ 257 front.jpg, Tu-134 - KrAZ-258 + TZ-22.jpg.
Приблизні: глибина рельєфу (1-3 см), салон, радіуси кутів. Заводський напис на решітці не відтворено.
Осі локально: x праворуч, Y уперед від передньої осі, z від землі."""
import math

import numpy as np

import make_skp11 as Z
import ural_cab as U
import zil130_cab as K
from zil130_cab import box_sd, ip, smooth, spline, surf

F, cu, place = Z.flat, U.cu, U.place
SM = 1.715                                                                                  # шов між кришкою капота й боковиною
W = lambda Y: ip(Y, (-1.16, -.85, .74), (.966, .868, .447))                                 # півширина капота й щита
T = lambda Y: ip(Y, (-1.2, -.90, -.75, -.19, .41, .71, .80), (1.912, 1.908, 1.888, 1.852, 1.812, 1.782, 1.768))
FR = .795                                                                                   # площина решітки


def run(m, R, r, key, n=5):
    for a, b in zip(R, R[1:]): Z.tube(m, np.asarray(a, float), np.asarray(b, float), r, key, n, caps=False)


# ---------------------------------------------------------------- капот
def top(u, Y): return SM + (T(Y) - SM) * (1 - abs(u) ** 2.6) ** .40


def hood(m, hi):
    a = np.array([0, .15, .3, .45, .58, .68, .77, .84, .90, .94, .97, .985, .995, 1.]) if hi else np.array([0, .45, .75, .93, 1.]); us = np.r_[-a[:0:-1], a]
    ts = np.array([0, .15, .35, .55, .72, .84, .90, .94, .965, .98, .992, 1]) if hi else np.array([0, .5, .9, 1]); G = []
    for t in ts:
        Y = -.85 + (FR + .03 + .85) * t; g = (1 - (1 - min((FR + .03 - Y) / .060, 1)) ** 2.4) ** .42; G.append([(u * W(Y), Y - .012 * u * u * t, SM + (top(u, Y) - SM) * (.30 + .70 * g)) for u in us])
    c = lambda p: (p[0] * .7, max(p[1] - .5, 0), p[2] - 1.3); surf(m, G, cu, c); e = np.array(G[-1]); surf(m, [e, [(x, y, SM - .004) for x, y, z in e]], cu, lambda p: (0, 1, 0))
    if not hi: return
    surf(m, np.array(G) - (0, .012, .014), F('black'), lambda p: -np.array(c(p)))
    for s in (-1, 1): run(m, [(s * (W(y) + .0015), y, SM - .002) for y in np.linspace(-.85, .80, 14)], .0055, 'black', 4); run(m, [(s * (W(-.85) + .001), -.85, z) for z in (1.03, 1.35, SM)], .005, 'black', 4)
    run(m, [np.array(p) + (0, 0, .001) for p in G[0]], .0045, 'black', 4)
    for x in (-.15, .15):                                                                   # Т-подібні затяжки капота на решітці
        run(m, [(x, FR + .040, 1.555), (x, FR + .050, 1.745), (x, FR + .022, 1.775)], .009, 'cabpaint', 6); Z.tube(m, np.array((x - .035, FR + .024, 1.778)), np.array((x + .035, FR + .024, 1.778)), .009, 'cabpaint', 6); Z.boxr(m, x - .035, x + .035, FR + .005, FR + .046, 1.535, 1.557, 'cabpaint', .004)


LV = [-.67 + .0635 * k for k in range(16)]                                                  # видавлені жалюзі


def side(m, s, hi):
    """пласка боковина: рамка люка, шістнадцять видавлених жалюзі, стояк решітки"""
    Ys = sorted({-.85, -.835, -.80, -.785, -.77, -.72, .34, .45, .53, .545, .56, .572, .585, .66, .74, *(sum([[y - .016, y - .008, y, y + .008, y + .016] for y in LV], []))}, reverse=True) if hi else [.74, .0, -.85]
    zs = [SM, 1.700, 1.688, 1.676, 1.640, 1.612, 1.600, 1.588, 1.55, 1.50, 1.462, 1.450, 1.438, 1.40, 1.30, 1.262, 1.250, 1.238, 1.20, 1.03] if hi else [SM, 1.03]; G = []
    for Y in Ys:
        r = []
        for z in zs:
            d = 0.
            if hi:
                q = box_sd(Y, z, -.785, .545, 1.250, 1.688, .02); d += .008 * smooth((.012 - q) / .012)
                for y in LV: d += .013 * math.exp(-((Y - y) / .0085) ** 2) * smooth((z - 1.440) / .016) * smooth((1.610 - z) / .016)
            r.append((s * (W(Y) + d), Y, z))
        G.append(r)
    surf(m, G, cu, lambda p: (s, 0, 0)); surf(m, np.array(G)[:, [0, -1]] - (s * .03, 0, 0), F('black'), lambda p: (-s, 0, 0))
    if hi:
        for y in LV: run(m, [(s * (W(y) + .003), y - .0125, z) for z in (1.458, 1.592)], .0036, 'black', 4)                                                  # щілина за жалюзі
        run(m, [(s * (W(.565) + .001), .565, z) for z in (1.04, 1.70)], .0045, 'black', 4)
        for z in (1.60, 1.36, 1.12): Z.revolve(m, [(.010, 0), (.008, .006), (0, .007)], (s * W(.655), .655, z), (s, .2, 0), F('steel'), 8, caps=False, face='out')
        x = W(.47) + .018; run(m, [(s * (x - .015), .50, 1.335), (s * (x + .012), .50, 1.335), (s * (x + .022), .41, 1.335), (s * (x + .010), .41, 1.335)], .006, 'steel', 6)


def grille(m, hi):
    """відкрита решітка: дев'ять прутків, поперечина, два розкоси, за ними радіатор"""
    for s in (-1, 1):
        P = [(.447, .74), (.443, FR), (.438, FR + .004), (.392, FR + .004), (.388, FR), (.388, .70)]; surf(m, [[(s * x, y, z) for x, y in P] for z in (1.03, SM)], cu, lambda p: ((abs(p[0]) - .415) * s * 3, .06 if p[1] > .78 else 0, 0))
        surf(m, [[(s * .388, y, z) for y in (.70, .56)] for z in (1.03, 1.76)], F('black'), lambda p: (-s, 0, 0))
        run(m, [(s * .390, FR - .004, 1.355), (0, FR - .004, 1.052)], .0085, 'cabpaint', 6 if hi else 4)
    Z.boxr(m, -.39, .39, FR - .018, FR + .004, 1.030, 1.050, 'cabpaint', .004); Z.boxr(m, -.392, .392, FR - .006, FR + .012, 1.362, 1.384, 'cabpaint', .004)
    for k in range(9 if hi else 5): x = (-.312 + .078 * k) if hi else -.312 + .156 * k; Z.tube(m, np.array((x, FR + .002, 1.04)), np.array((x, FR + .002, SM + .005)), .0075, 'cabpaint', 8 if hi else 4, caps=False)
    y = .66; Z.cap(m, [np.array(p) for p in ((-.39, y, 1.03), (.39, y, 1.03), (.39, y, 1.76), (-.39, y, 1.76))], (0, 1, 0), F('black'))
    if hi:
        for k in range(32): x = -.33 + k * .0213; Z.boxr(m, x - .003, x + .003, y + .002, y + .016, 1.10, 1.66, 'dark', .001)
        for z in (1.10, 1.375, 1.65): Z.boxr(m, -.345, .345, y + .002, y + .026, z - .012, z + .012, 'black', .003)
        for x in (-.345, .345): Z.boxr(m, x - .012, x + .012, y + .002, y + .026, 1.09, 1.66, 'black', .003)


# ---------------------------------------------------------------- крило, гніздо фари, бампер
EO = [(.715, 1.020), (.66, 1.085), (.53, 1.195), (.35, 1.300), (.15, 1.358), (-.09, 1.375), (-.34, 1.330), (-.54, 1.210), (-.69, 1.030), (-.81, .800), (-.90, .600)]


def fender(m, s, hi):
    P = spline(EO, 4 if hi else 1); N = np.gradient(P, axis=0); N = np.c_[N[:, 1], -N[:, 0]]; N *= np.sign((N * (P - (0, .5))).sum(1))[:, None]; N /= np.linalg.norm(N, axis=1)[:, None]; G = []
    S = [(0, 0), (.35, 0), (.62, -.001), (.74, -.006), (.84, -.018), (.92, -.040), (.97, -.070), (.995, -.105), (1., -.128), (1.006, -.134), (.998, -.140)] if hi else [(0, 0), (.70, 0), (.93, -.045), (1., -.135)]
    for (Y, z), n in zip(P, N): xi = min(W(Y) - .01, .88) if Y > -.80 else .88; G.append([(s * (xi + (1.243 - xi) * f), Y + n[0] * d, z + n[1] * d) for f, d in S])
    G = np.array(G); o = lambda p: (s * max(0, abs(p[0]) - .95) * 1.6, p[1] * 1.2, p[2] - .72); k = 6 if hi else 2; surf(m, G[:, :k + 1], lambda p, n, c: cu(p, np.array((0, 0, 1.)), c), o); surf(m, G[:, k:], lambda p, n, c: cu(p, np.array((s, 0, 0.)), c), o)      # межа розгорток - уздовж рядка сітки
    if hi: h = G + 0.; h[..., 1:] -= N[:, None] * .014; h[:, 4:, 0] -= s * .014; surf(m, h[:, :-3], F('black'), lambda p: -np.array(o(p)))
    surf(m, [[(s * x, -.46, z) for x in (.44, .90)] for z in (.95, 1.28)], F('black'), lambda p: (0, 1, 0)); surf(m, [[(s * .60, y, z) for y in (.70, -.88)] for z in (.86, 1.34)], F('black'), lambda p: (s, 0, 0))
    # гніздо фари: пласка коробка на крилі
    yf = .725; O = [(.455, 1.385), (.985, 1.385), (1.035, 1.345), (1.065, 1.10), (.455, 1.06)]; B = [(.62, 1.385, -.05), (.985, 1.385, -.05), (1.035, 1.345, -.02), (1.085, 1.18, .10), (.70, 1.06, .10)]
    f = [np.array((s * x, yf, z)) for x, z in O]; b = [np.array((s * x, y, z)) for x, z, y in B]; Z.cap(m, f, (0, 1, 0), cu)
    for i, v in enumerate(((0, 0, 1), (s, 0, 1), (s, 0, .2))): surf(m, [[f[i] + (b[i] - f[i]) * t for t in (0, .5, 1)], [f[i + 1] + (b[i + 1] - f[i + 1]) * t for t in (0, .5, 1)]], cu, lambda p, v=v: v)
    if hi: run(m, [f[0], f[1], f[2], f[3]], .005, 'cabpaint', 6)
    n = 32 if hi else 8; xc, zc = s * .745, 1.235; ax = (0, 1, 0); L = lambda key, x, z, d: (lambda p, q, c: Z.uv(key, (p[0] - x) / d + .5, (p[2] - z) / d + .5))
    Z.revolve(m, [(.122, -.01), (.122, .028), (.116, .042), (.104, .044), (.099, .034)], (xc, yf, zc), ax, F('black'), n, caps=False); Z.revolve(m, [(.100, .034), (.082, .050), (.046, .062), (0, .066)], (xc, yf, zc), ax, L('lamp', xc, zc, .2), n, caps=False)
    xg, zg = s * .965, 1.265; Z.revolve(m, [(.048, -.01), (.048, .020), (.042, .026)], (xg, yf, zg), ax, F('black'), n, caps=False); Z.revolve(m, [(.042, .024), (.038, .040), (.022, .048), (0, .050)], (xg, yf, zg), ax, L('lamp_a', xg, zg, .1), n, caps=False)
    c = (s * 1.10, -.12, 1.368); Z.revolve(m, [(.036, -.01), (.036, .014), (.028, .018)], c, (0, 0, 1), F('black'), 16 if hi else 6, caps=False, face='out'); Z.revolve(m, [(.029, .016), (.026, .046), (.014, .058), (0, .060)], c, (0, 0, 1), F('amber'), 16 if hi else 6, caps=False, face='out')


def bumper(m, hi):
    A = spline([(0, .945), (.55, .943), (.90, .930), (1.08, .895), (1.19, .835), (1.250, .740)], 3 if hi else 1); H = np.r_[A[:0:-1] * (-1, 1), A]; u = lambda p, n, c: Z.uv('bumper', (p[0] + 1.26) / 2.52, (p[2] - .82) / .21)
    o = lambda p: (p[0] * .25 if abs(p[0]) > .85 else 0, .5, 0); zs = [(-.010, .820), (0, .828), (0, .92), (0, 1.018), (-.010, 1.026)] if hi else [(0, .82), (0, 1.026)]; q = lambda p, d: (p[0] * (1 + d / 1.3), p[1] + d)
    surf(m, [[(*q(p, d), z) for p in H] for d, z in zs], u, o); surf(m, [[(*q(p, -.03), z) for p in H] for z in (.822, 1.02)], F('black'), lambda p: (0, -1, 0))
    for z, v in ((1.026, 1), (.820, -1)): surf(m, [[(*q(p, d), z) for p in H] for d in (-.010, -.085)], F('chassis'), lambda p, v=v: (0, 0, v))
    D = [np.array((x * .955, y - .06, 1.024)) for x, y in H]; Z.cap(m, D + [np.array((1.18, .62, 1.024)), np.array((-1.18, .62, 1.024))], (0, 0, 1), F('plate') if 'plate' in Z.REG else F('chassis'))        # рифлений настил
    for s in (-1, 1):
        surf(m, [[(s * 1.25, .74, z), (s * 1.18, .62, z)] for z in (.822, 1.024)], F('chassis'), lambda p: (s, -.5, 0)); Z.boxr(m, s * .38 - .04, s * .38 + .04, .55, .93, .86, 1.0, 'chassis', .008)
        if hi:
            for x, z in ((.40, .965), (.40, .885), (.46, .965), (.46, .885), (.66, .925)): Z.revolve(m, [(.012, 0), (.010, .006), (0, .008)], (s * x, .943, z), (0, 1, 0), F('black'), 8, caps=False)
    if hi:                                                                                  # буксирна вилка посередині, підніжка праворуч під бампером
        for z, d in ((.985, .075), (.875, .105)): G = [[(x, .93 + d * (1 - (x / .14) ** 2) * t, z + .018 * (z < .9) * -t) for x in np.linspace(-.135, .135, 9)] for t in (0, .5, 1)]; [surf(m, np.array(G) + (0, 0, k), F('chassis'), lambda p, v=v: (0, 0, v)) for k, v in ((0, 1), (-.010, -1))]; surf(m, [np.array(G[-1]), np.array(G[-1]) - (0, 0, .010)], F('chassis'), lambda p: (0, 1, 0))
        Z.boxr(m, -.12, .12, .925, .950, .885, .975, 'black', .004); Z.tube(m, np.array((0, .975, .85)), np.array((0, .975, 1.05)), .016, 'steel', 10); Z.revolve(m, [(.030, 0), (.030, .010), (0, .012)], (0, .975, 1.045), (0, 0, 1), F('steel'), 12, caps=False, face='out')
        run(m, spline([(.60, .88, .83), (.60, .89, .67), (.63, .89, .64), (.81, .89, .64), (.84, .89, .67), (.84, .88, .83)], 2), .010, 'chassis', 6)


# ---------------------------------------------------------------- кабіна
def side_x(z): return .966 - .038 * max(0, (z - 1.90) / .50)
def fy(z): return -1.160 - .165 * smooth((z - 1.86) / .10) * max(0, (z - 1.86) / .54)        # передній край дверей, угорі похилий
def ws_y(x, z): return -.915 - .215 * (z - 1.88) / .52 - .170 * abs(x)
def rear_y(z): return -2.140 + .020 * max(0, (z - 2.0) / .4)


SB = [-1.16, -1.172, -1.19, -1.23, -1.262, -1.275, -1.288, -1.31, -1.34, -1.37, -1.40, -1.55, -1.70, -1.80, -1.815, -1.828, -1.841, -1.86, -1.94, -2.02]
RX = [.80, .60, .40, .365, .350, .340, .330, .318, .30, .15, 0]


def back(z, hi, d=0.):
    yr = rear_y(z) + d; w = side_x(z) - d; P = [(w - .12 * (1 - math.cos(a)), -2.02 - (-2.02 - yr) * math.sin(a)) for a in np.linspace(0, math.pi / 2, 7 if hi else 3)[1:]]; return P + [(x, yr) for x in (RX if hi else (.36, .32, 0))]


def ring(z, hi, d=0.):
    xs = [0, .014, .026, .036, .048, .10, .3, .55, .75, .800, .812, .824, .836, .845] if hi else [0, .03, .4, .845]; w = side_x(z); f = float(fy(z)); y0 = float(ws_y(.845, z)); Q = spline([(.845, y0), (.905, y0 - .018), (w - .008, y0 + (f - y0) * .55), (w, f)], 6 if hi else 1)
    P = [(x, float(ws_y(x, z))) for x in xs] + [tuple(q) for q in Q[1:]] + [(w, f + (y + 1.16) * (-2.02 - f) / -.86) for y in (SB[1:] if hi else [-1.28, -1.40, -1.83, -2.02])]
    return np.array([(x - d * smooth((x - .6) / .25), y - d * (1 - smooth((x - .80) / .12)), z) for x, y in P] + [(x, y, z) for x, y in back(z, hi, d)])


def glass_sd(p, wide):
    x, Y, z = abs(p[0]), p[1], p[2]; o = [9.]
    if wide: o.append(float(box_sd(x, z, .030, .828, 1.930, 2.340, .030)))
    elif x > .87 and Y > -1.95: o.append(max(float(box_sd(Y, z, -1.828, -1.20, 1.905, 2.262, .022)), (Y + 1.270 + .245 * (z - 1.905)) * .97))
    elif Y < -2.06 and x < .7: o.append(float(box_sd(x, z, -.335, .335, 1.985, 2.275, .045)))
    return min(o)


def cowl(m, hi):
    """щит між капотом і склом, борт до дверей"""
    Ys = np.array([-.85, -.856, -.88, -.91, -.94, -.97, -1.0, -1.03, -1.06, -1.09, -1.12, -1.16]) if hi else np.array([-.85, -1.0, -1.16]); a = np.array([0, .15, .3, .45, .58, .68, .77, .84, .90, .94, .97, .985, .995, 1.]) if hi else np.array([0, .45, .75, .93, 1.]); G, D = [], []
    for Y in Ys:
        w = ip(Y, (-1.16, -.85), (.966, .868)); k = ip(Y, (-1.16, -.85), (.12, .40)); r = [(u * w, Y, SM + (T(Y) - SM) * (1 - u ** 2.6) ** k) for u in a] + [(w, Y, z) for z in ((1.68, 1.55, 1.40, 1.25, 1.155) if hi else (1.155,))]; G.append(r); D.append([Y - ws_y(q[0], 1.90) + .03 if j < len(a) - 3 and q[2] > 1.84 else 1. for j, q in enumerate(r)])
    for s in (-1, 1): surf(m, np.array(G) * (s, 1, 1), cu, lambda p: (p[0], 0, max(p[2] - 1.6, 0) * 2.5), np.array(D))
    if not hi: return
    for s in (-1, 1): run(m, [(s * (ip(y, (-1.16, -.85), (.966, .868)) + .001), y, SM) for y in (-.86, -.95, -1.05, -1.10)], .005, 'cabpaint')
    for k, (z, l) in enumerate(((1.640, .33), (1.585, .26))):                               # подвійний сигнал на лівому борту
        q = np.array((-.985 - .02, -1.02, z)); Z.revolve(m, [(.012, 0), (.013, l * .5), (.022, l * .85), (.036, l), (.030, l - .004), (0, l - .06)], q, (0, 1, 0), F('cabpaint'), 14, caps=False, face='out')
    Z.revolve(m, [(.028, -.03), (.032, 0), (.028, .03)], (-1.0, -1.04, 1.612), (0, 1, 0), F('cabpaint'), 14, face='out'); Z.boxr(m, -1.0, -.95, -1.055, -1.025, 1.59, 1.635, 'cabpaint', .004)


def shell(m, hi):
    lo = [1.155, 1.17, 1.25, 1.45, 1.70, 1.84] if hi else [1.155, 1.84]; YB = [-1.16, *SB[1:]] if hi else [-1.16, -2.02]; o = lambda p: (p[0], (p[1] + 1.60) * 1.3, 0)
    up = [1.840, 1.870, 1.890, 1.900, 1.907, 1.916, 1.925, 1.932, 1.942, 1.955, 1.980, 1.990, 2.0, 2.02, 2.08, 2.16, 2.225, 2.240, 2.252, 2.260, 2.267, 2.274, 2.282, 2.30, 2.318, 2.330, 2.338, 2.346, 2.356, 2.38, 2.402] if hi else [1.84, 1.905, 1.93, 2.08, 2.26, 2.34, 2.402]; nq = (14 if hi else 4) + (18 if hi else 3)
    for s in (-1, 1):
        f = np.array((s, 1, 1.)); G = np.array([[(side_x(z), y, z) for y in YB] + [(x, y, z) for x, y in back(z, hi)] for z in lo]) * f; surf(m, G, cu, o); hi and surf(m, np.array([[(side_x(z) - .02, y, z) for y in YB] + [(x, y, z) for x, y in back(z, hi, .02)] for z in lo]) * f, F('interior'), lambda p: -np.array(o(p)))
        k = 14 if hi else 4; G = np.array([ring(z, hi) for z in up]); D = np.array([[glass_sd(p, j < k) for j, p in enumerate(r)] for r in G]); G = G * f; surf(m, G, cu, o, D, (.018, F('black')) if hi else None); hi and surf(m, np.array([ring(z, hi, .020) for z in up]) * f, F('interior'), lambda p: -np.array(o(p)), D)
        g = np.array([ring(z, hi, .010) for z in ([1.90, 2.05, 2.20, 2.36] if hi else [1.90, 2.36])]) * f; j = nq + (19 if hi else 4)
        for q in (g[:, :k], g[:, nq - 1:j], g[:, -(8 if hi else 2):]): surf(m.glass, q, F('glass'), o)
        if not hi: continue
        P = lambda x, z, e=.004: np.array((s * x, ws_y(x, z) + e, z)); R = [P(*q) for q in ((.034, 1.96), (.034, 2.31), (.060, 2.337), (.800, 2.337), (.825, 2.31), (.825, 1.96), (.800, 1.933), (.060, 1.933), (.034, 1.96))]; run(m, R, .009, 'black'); R = [P(*q, .003) for q in ((.012, 1.925), (.012, 2.35), (.845, 2.35), (.852, 1.915), (.012, 1.915))]; run(m, R, .008, 'cabpaint')
        for x in (.14, .43, .72): q = P(x, 2.356, .010); Z.boxr(m, q[0] - .014, q[0] + .014, q[1] - .014, q[1] + .008, 2.338, 2.374, 'cabpaint', .004)            # завіси рам скла
        sx = lambda Y, z, e=.001: np.array((s * (side_x(z) + e), Y, z)); fr = lambda z: float(fy(z))
        run(m, [sx(fr(z), z) for z in (1.16, 1.5, 1.86, 1.93, 2.05, 2.2, 2.315)], .0050, 'black', 4); run(m, [sx(-1.870, z) for z in (1.16, 1.6, 1.9, 2.315)], .0050, 'black', 4); run(m, [sx(y, 1.163) for y in (-1.16, -1.87)], .0050, 'black', 4); run(m, [sx(y, 2.315) for y in (-1.29, -1.87)], .0050, 'black', 4)
        run(m, [sx(*q, .002) for q in ((-1.262, 1.895), (-1.352, 2.272), (-1.838, 2.272), (-1.838, 1.895), (-1.262, 1.895))], .008, 'cabpaint'); Z.tube(m, sx(-1.435, 1.905, -.006), sx(-1.435, 2.262, -.006), .010, 'cabpaint', 6)
        run(m, [sx(y, z, .006) for y, z in ((-1.24, 2.318), (-1.40, 2.334), (-1.75, 2.336), (-2.0, 2.334))], .010, 'cabpaint', 6)                                       # жолоб над дверима
        for z in (1.300, 1.690): Z.tube(m, sx(-1.145, z - .11, .010), sx(-1.145, z + .11, .010), .013, 'cabpaint', 8); Z.boxr(m, s * .975 - .012, s * .975 + .006, -1.215, -1.15, z - .03, z + .03, 'cabpaint', .003)
        for z in (1.22, 1.40, 1.58, 1.76): [Z.revolve(m, [(.006, 0), (.005, .003), (0, .004)], sx(y, z, 0), (s, 0, 0), F('cabpaint'), 6, caps=False, face='out') for y in (-1.19, -1.845)]
        a = sx(-1.825, 1.775, 0); Z.revolve(m, [(.028, 0), (.026, .008), (.014, .012), (.012, .040), (0, .042)], a, (s, 0, 0), F('steel'), 14, caps=False, face='out'); Z.tube(m, a + (s * .036, -.01, 0), a + (s * .036, .115, -.004), .009, 'steel', 8)
        run(m, spline([sx(-1.96, 1.80, -.01), sx(-1.96, 1.79, .05), sx(-1.96, 1.74, .062), sx(-1.96, 1.50, .062), sx(-1.96, 1.45, .05), sx(-1.96, 1.44, -.01)], 2), .010, 'cabpaint', 6)
        # двірник, підвішений над склом
        x0 = .36; a = P(x0, 2.372, .022); e = P(x0 + .16, 2.13, .020); Z.revolve(m, [(.016, -.03), (.016, .012), (0, .016)], a, (0, 1, .35), F('steel'), 10, caps=False, face='out'); Z.tube(m, a, e, .005, 'steel', 6); d = P(x0 + .05, 2.29, .012), P(x0 + .24, 2.02, .012); Z.tube(m, *d, .007, 'black', 5)
        run(m, [(s * x, rear_y(2.1) - .004, z) for x, z in ((0, 1.982), (.325, 1.982), (.338, 2.0), (.338, 2.265), (.325, 2.278), (0, 2.278))], .009, 'black')
    Z.tube(m, np.array((0, ws_y(0, 1.90) + .004, 1.90)), np.array((0, ws_y(0, 2.37) + .004, 2.37)), .018, 'cabpaint', 8, caps=False)
    R = ring(2.395, hi, .004)
    for s in (-1, 1): surf(m, [[(s * p[0], p[1], 2.375) for p in R], [(s * p[0] * .8, -1.6 + (p[1] + 1.6) * .8, 2.45) for p in R], [(0, -1.6 + (p[1] + 1.6) * .8, 2.46) for p in R]], F('interior'), lambda p: (0, 0, -1))
    Z.cap(m, [np.array(p) for p in ((-.86, -.86, 1.157), (.86, -.86, 1.157), (.95, -1.17, 1.157), (.95, -2.0, 1.157), (.85, -2.13, 1.157), (-.85, -2.13, 1.157), (-.95, -2.0, 1.157), (-.95, -1.17, 1.157))], (0, 0, -1), F('black'))


def roof(m, hi):
    def r(e, z, k=1.):
        n = 7 if hi else 3; y0 = lambda x: -1.128 - .170 * x + e; P = [(x, y0(x)) for x in ((0, .2, .4, .6, .74) if hi else (0, .70))]; X = P[-1][0]; w = .928 + e; y1 = y0(X); P += [(X + (w - X) * math.sin(a), y1 - .14 + .14 * math.cos(a)) for a in np.linspace(0, math.pi / 2, n)[1:]]
        P += [(w, y) for y in ((-1.50, -1.75, -2.0) if hi else (-2.0,))] + [(w - (.115 + e) * (1 - math.cos(a)), -2.0 - (.120 + e) * math.sin(a)) for a in np.linspace(0, math.pi / 2, n)[1:]] + [(x, -2.12 - e) for x in ((.5, .25, 0) if hi else (0,))]
        return [(x * k, -1.60 + (y + 1.60) * k, z) for x, y in P]
    R = [r(-.008, 2.392), r(.012, 2.394), r(.016, 2.402), r(.010, 2.412), r(.002, 2.440), r(-.020, 2.480), r(-.060, 2.512), r(-.060, 2.535, .88), r(-.060, 2.550, .70), r(-.060, 2.558, .40), r(-.060, 2.561, .001)]; R = R if hi else [R[k] for k in (0, 2, 5, 7, 10)]; q = 2 if hi else 1
    for s in (-1, 1): surf(m, np.array(R[:q + 1]) * (s, 1, 1), cu, lambda p: (p[0], p[1] + 1.6, -3)); surf(m, np.array(R[q:]) * (s, 1, 1), cu, lambda p: (p[0], p[1] + 1.6, 7 * (p[2] - 2.36)))
    for x in (-.14, 0, .14): c = (x, -1.36, 2.546); Z.boxr(m, x - .035, x + .035, -1.41, -1.31, 2.53, 2.553, 'cabpaint', .006); Z.revolve(m, [(.030, 0), (.028, .026), (.016, .042), (0, .046)], c, (0, 0, 1), F('amber'), 14 if hi else 6, caps=False, face='out')


def details(m, hi):
    for s in (-1, 1):                                                                       # дзеркало на гнутій трубі від завіси
        M = np.array((s * 1.255, -1.06, 2.10)); R = spline([(s * .975, -1.135, 1.86), (s * 1.00, -1.10, 1.90), (s * 1.14, -1.05, 1.93), M + (-s * .02, .035, -.06), M + (0, .035, .04)], 4 if hi else 1); run(m, R, .010, 'cabpaint', 8)
        Z.boxr(m, M[0] - .075, M[0] + .075, M[1] - .008, M[1] + .028, M[2] - .165, M[2] + .165, 'black', .020); Z.boxr(m, M[0] - .064, M[0] + .064, M[1] - .011, M[1] - .006, M[2] - .150, M[2] + .150, 'chrome', .002)


def interior(m, hi):
    k = len(m.tris); K.interior(m, hi); m.tris[k:] = [tuple((np.array((math.copysign(min(abs(p[0]) * .95, W(p[1] - .43) - .045), p[0]), p[1] - .43, 1.175 + (p[2] - .84) * .80)), n, u) for p, n, u in q) for q in m.tris[k:]]


def front(m, seg, axf, uvf):
    hi = seg > 12

    def f(t):
        hood(t, hi); grille(t, hi); bumper(t, hi)
        for s in (-1, 1): side(t, s, hi); fender(t, s, hi)
        Z.cap(t, [np.array(p) for p in ((-.60, .70, .99), (-.60, -.95, .99), (.60, -.95, .99), (.60, .70, .99))], (0, 0, -1), F('black'))
    place(m, axf, uvf, hi, f)


def cab(m, seg, axf, uvf):
    hi = seg > 12; place(m, axf, uvf, hi, lambda t: [q(t, hi) for q in (cowl, shell, roof, details, interior)])


# ---------------------------------------------------------------- диск 8,5В-20
def disc(m, x, y, zc, s, seg, dish, ax='x'):
    """замкове кільце, чотири вікна, десять шпильок, ступиця; dish > 0 - вигин назовні (передні, запаски), < 0 - всередину (здвоєні)"""
    hi = seg > 12; b = Z.Mesh(); fr = lambda p, n, c: Z.uv('rimtex', p[1] / .58 + .5, p[2] / .58 + .5); n = 48 if hi else 10; rv = lambda P, k=n, u=fr, **q: Z.revolve(b, P, (0, 0, 0), (1, 0, 0), u, k if hi else 10, caps=False, **q); e = .116; d = dish
    rv([(.250, d * .1 - .03), (.250, e * .62), (.256, e * .92), (.264, e * .98), (.270, e * .93), (.276, e * 1.02), (.288, e * 1.04), (.294, e * .92)] if hi else [(.250, -.05), (.264, e), (.294, e * .92)], face='in')
    R = [.095, .125, .150, .172, .184, .192, .200, .208, .216, .224, .232, .240, .251] if hi else [.095, .17, .251]; t = np.linspace(0, 2 * math.pi, 65 if hi else 11); pr = lambda r: float(d * (1 - smooth((r - .150) / .10) * .95)); D = []
    for r in R:
        D.append([])
        for q in t: w = (q + math.pi / 4) % (math.pi / 2) - math.pi / 4; D[-1].append(float(box_sd(r * math.sin(w), r * math.cos(w), -.050, .050, .190, .226, .012)))
    surf(b, [[(pr(r), r * math.cos(q), r * math.sin(q)) for q in t] for r in R], fr, lambda p: (1, 0, 0), np.array(D) if hi else None, (.007, F('rim')) if hi else None)
    rv([(0, min(d, 0) - .06), (.255, min(d, 0) - .06)], u=F('black'), face=-1); hi and rv([(0, min(d, 0) - .045), (.255, min(d, 0) - .045)], u=F('black'), face=1)
    h = d + (.095 if d < 0 else .035); rv([(.108, d - .004), (.104, d + .018), (.086, d + .022), (.080, h), (.072, h + .010)], 32, face='out'); rv([(.072, h + .010), (.050, h + .013), (.046, h + .020), (0, h + .022)], 28, face=1)
    if hi:
        for i in range(10): a = 2 * math.pi * i / 10; c = np.array((d, .134 * math.cos(a), .134 * math.sin(a))); Z.tube(b, c - (.004, 0, 0), c + (.022, 0, 0), .0165, 'rim', 6); Z.tube(b, c + (.022, 0, 0), c + (.036, 0, 0), .009, 'rim', 6)
        for i in range(8): a = 2 * math.pi * (i + .5) / 8; c = np.array((h + .010, .061 * math.cos(a), .061 * math.sin(a))); Z.tube(b, c - (.002, 0, 0), c + (.007, 0, 0), .0065, 'rim', 6)
    M = (lambda v: np.array([s * v[0], s * v[1], v[2]])) if ax == 'x' else (lambda v: np.array([-s * v[1], s * v[0], v[2]]))
    for q in b.tris: m.tris.append(tuple((M(p) + (x, y, zc), M(nn), u) for p, nn, u in q))
