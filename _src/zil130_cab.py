"""Кабіна й передок ЗІЛ-130 (випуск до 1977 року) для всіх машин бібліотеки на цьому шасі: cab(m, seg, colour) викликає make_skp11.cab.

Розміри - з чотирьох фото Wikimedia Commons, камери відновлено спільно за 60 точками (база 3,8 м, шина 1,02 м; похибка 1-2 см):
ZIL-130 Bitumen KSM Hörlitz 2022 front.jpeg і right side.jpeg, ZIL-130 APA-30.jpg, Самосвал на базе ЗИЛ-130.jpg. Висота 2,40 м - паспортна.
Колеса - ZiL-130 truck 2015 G1.jpg і ZIL-130 ZVR 572 fire engine: чотири серпасті вікна, вісім гайок на колі 275 мм, ззаду глибока чаша й фланець півосі.
Приблизні: глибина рельєфу облицювання (3-4 см), щиток приладів і сидіння, рисунок протектора. Емблем і написів немає.
Осі: x праворуч, y вперед (передня вісь на AXF), z вгору; у коментарях Y - метри вперед від передньої осі."""
import math

import numpy as np

import make_skp11 as Z

ip = lambda q, a, b: np.interp(q, a, b)
EXT = 0.                                                                                    # подовження кабіни назад: другий ряд сидінь АЦ-40


def surf(m, G, uvf, out, sd=None, lip=None):
    """сітка G[i][j] з гладкими нормалями; out(p) - напрям назовні; sd[i][j] > 0 лишається, решту вирізано по лінії нуля; lip = (глибина, uvf) - відбортовка краю вирізу всередину"""
    G = np.asarray(G, float); N = np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1)); O = np.array([[out(p) for p in r] for r in G], float)
    bad = np.linalg.norm(N, axis=2) < 1e-10; I, J = G.shape[:2]; O /= np.linalg.norm(O, axis=2)[..., None] + 1e-12; d = (N * O).sum(2)      # бік один на всю сітку: на похилій боковині шини out окремої вершини може вказувати хибно
    if Z.DOUBT is not None and abs(d.sum()) < .8 * np.abs(d).sum(): Z.DOUBT.append((round(float(d.sum() / np.abs(d).sum()), 2), 'surf', G.shape[:2], tuple(np.round(G[I // 2, J // 2], 2).tolist())))
    sg = -1 if d.sum() < 0 else 1; N *= sg; N[bad] = O[bad]; N /= np.linalg.norm(N, axis=2)[..., None] + 1e-12
    for i in range(I - 1):
        for j in range(J - 1):
            for t in (((i, j), (i + 1, j), (i + 1, j + 1)), ((i, j), (i + 1, j + 1), (i, j + 1))):
                P = [(G[k], N[k], 1. if sd is None else sd[k]) for k in t]
                if all(q[2] <= 0 for q in P): continue
                Q, E = [], []
                for a, b in zip(P, P[1:] + P[:1]):
                    if a[2] > 0: Q.append(a[:2])
                    if (a[2] > 0) != (b[2] > 0): f = a[2] / (a[2] - b[2]); c = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f); Q.append(c); E.append(c)
                fn = sum(q[1] for q in Q); c = sum(q[0] for q in Q) / len(Q)
                for k in range(1, len(Q) - 1):                                              # обхід за сіткою, а не за згладженими нормалями: на різких згинах вони обманюють
                    T = (Q[0], Q[k], Q[k + 1])[::sg]; g = np.cross(T[1][0] - T[0][0], T[2][0] - T[0][0])
                    if np.linalg.norm(g) >= 1e-7: m.tris.append(tuple((q[0], q[1] / (np.linalg.norm(q[1]) + 1e-12), uvf(q[0], fn, c)) for q in T))
                if lip and len(E) == 2 and np.linalg.norm(E[0][0] - E[1][0]) > 1e-5:
                    (a, na), (b, nb) = E; a2, b2 = a - na * lip[0], b - nb * lip[0]; n = np.cross(b - a, na); n /= np.linalg.norm(n) + 1e-12; e = (b - a) / np.linalg.norm(b - a); w = max(((v - v @ e * e) * (-1 if q[2] > 0 else 1) for q in P for v in (q[0] - a,)), key=np.linalg.norm); n = n if n @ w > 0 else -n      # у бік вирізу; береться найдальша від краю вершина: та, що лежить на самому краю, дала б випадковий знак
                    for T in ((a, b, b2), (a, b2, a2)): Z.add_tri(m, T, [n] * 3, [lip[1](p, fn, c) for p in T])


def box_sd(x, z, x0, x1, z0, z1, r):
    """відстань до заокругленого прямокутника, всередині від'ємна"""
    a, b = np.abs(x - (x0 + x1) / 2) - (x1 - x0) / 2 + r, np.abs(z - (z0 + z1) / 2) - (z1 - z0) / 2 + r; return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r


def smooth(q): q = np.clip(q, 0, 1); return q * q * (3 - 2 * q)


def spline(P, n):
    """Катмулл-Ром крізь точки P, n відрізків між сусідніми"""
    P = [np.asarray(p, float) for p in P]; Q = [2 * P[0] - P[1]] + P + [2 * P[-1] - P[-2]]; o = []
    for i in range(1, len(Q) - 2):
        a, b, c, d = Q[i - 1:i + 3]; o += [.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3) for t in np.linspace(0, 1, n, endpoint=False)]
    return np.array(o + [P[-1]])


# ---------------------------------------------------------------- облицювання
PLAN = spline([(0, .955), (.30, .953), (.52, .944), (.62, .915), (.72, .896), (.90, .885), (.98, .862), (1.035, .82), (1.055, .765)], 8)
SEAM = ((.77, 1.055), (1.10, 1.050), (1.30, 1.036), (1.40, 1.006), (1.44, .960), (1.462, .900), (1.475, .800))      # (z, x) переріз на шві з крилом
LOWER = ((0, .945), (.48, .945), (.62, .905), (.90, .895), (1.0, .80), (1.03, .765), (1.2, .765))
SLOTS = [(.140, .315, 1.145, 1.187, .014), (.362, .538, 1.145, 1.187, .014), (-.088, .088, 1.145, 1.187, .014)]


def slots(x, z):
    d = [box_sd(x, z, *q) for q in SLOTS]
    a = np.clip((1.355 - z) / .07, 0, 1); d.append(np.maximum(box_sd(x, z, -.47, .47, 1.283, 1.355, .03), (x - (.405 + .055 * a)) * .8))          # верхній проріз ширший донизу
    b = np.clip((z - .955) / .115, 0, 1); d.append(np.maximum(box_sd(x, z, .028, .47, .955, 1.07, .03), (x - (.375 + .075 * b)) * .8)); return np.min(d, axis=0)


def fascia(m, s, hi):
    e = lambda a, *q: [a + k for k in q]
    zs = sorted({.765, .80, .85, .895, .92, .945, 1.0, 1.04, 1.09, 1.105, 1.12, 1.166, 1.21, 1.235, 1.26, 1.32, 1.38, 1.40, 1.42, 1.44, 1.455, 1.467, 1.475, *(sum([e(q, 0, .005, .013) for q in (1.145, .955, 1.283)] + [e(q, 0, -.005, -.013) for q in (1.187, 1.07, 1.355)], []))} if hi else {.765, .85, .945, 1.07, 1.17, 1.28, 1.36, 1.42, 1.475})
    xs = sorted({0, .05, .60, .62, .66, .69, .71, .74, .79, .85, .90, .925, .945, .96, .98, 1.0, 1.02, 1.035, 1.045, 1.052, 1.055, .42, .44, .46, .40, *(sum([e(q, 0, .005, .013) for q in (.140, .362, .028)] + [e(q, 0, -.005, -.013) for q in (.315, .538, .088)], []))} if hi else {0, .3, .55, .68, .85, .98, 1.04, 1.055})
    G, D = [], []
    for z in zs:
        r, k = [], ip(z, *zip(*SEAM)) / 1.055
        for x in xs:
            Y = float(ip(x, PLAN[:, 0], PLAN[:, 1])); c = 1 - smooth((x - .55) / .08); u = 1 - smooth((x - .95) / .10)
            Y += .036 * c * (math.exp(-((z - 1.236) / .036) ** 2) + .85 * math.exp(-((z - 1.108) / .026) ** 2)) - .100 * u * max(0, (z - 1.395) / .08) ** 2      # два валики, верх загнуто під капот
            pk = box_sd(x, z, .695, .960, .90, 1.350, .11); Y -= .030 * smooth(-pk / .035) * smooth((z - .97) / .12)                                             # ніша фари
            r.append((s * x * k, Z.AXF + Y, z)); D.append(min(float(slots(x, z)), float(z - ip(x, *zip(*LOWER)) + 1e-6)))
        G.append(r)
    D = np.array(D).reshape(len(zs), len(xs)); surf(m, G, Z.cab_uv, lambda p: (p[0] * .3, 1, p[2] - 1.3), D, (.022, Z.cab_uv) if hi else None)
    if hi: surf(m, np.array(G) - (0, .024, 0), Z.flat('black'), lambda p: (0, -1, 0), D)
    f, g = Z.AXF + .830, Z.uv; P = [(0, f, .90), (s * .62, f, .90), (s * .62, f, 1.42), (0, f, 1.42)]                                                          # радіатор у глибині: на фото за прорізами темно
    for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [P[k] for k in t], [(0, 1, 0)] * 3, [g('black', .5, .5)] * 3)
    if hi:
        for k in range(22): x = s * (.02 + k * .0265); Z.boxr(m, x - .003, x + .003, f, f + .014, .92, 1.40, 'dark', .001)
    e = G[-1]; surf(m, [e, [(p[0] * .985, Z.AXF + .60, 1.470) for p in e]], Z.cab_uv, lambda p: (0, 0, 1))                                                      # полиця під краєм капота
    xc, yf, n = s * .830, Z.AXF + .862, 28 if hi else 8
    Z.revolve(m, [(.128, -.01), (.128, .030), (.120, .044), (.104, .046), (.098, .034)], (xc, yf, 1.178), (0, 1, 0), Z.flat('black'), n, caps=False)               # гумовий обід фари
    Z.revolve(m, [(.099, .034), (.080, .050), (.045, .060), (0, .064)], (xc, yf, 1.178), (0, 1, 0), lambda p, q, c: g('lamp', (p[0] - xc) / .20 + .5, (p[2] - 1.178) / .20 + .5), n, caps=False)
    xg = s * .850; Z.revolve(m, [(.055, -.01), (.055, .034), (.047, .038)], (xg, yf, .985), (0, 1, 0), Z.flat('steel'), n, caps=False); Z.revolve(m, [(.047, .036), (.044, .062), (.036, .072), (0, .074)], (xg, yf, .985), (0, 1, 0), lambda p, q, c: g('lamp_a', (p[0] - xg) / .1 + .5, (p[2] - .985) / .1 + .5), n, caps=False)


# ---------------------------------------------------------------- крила: I край біля капота, M, K гребінь, F злам відбортовки, L край арки; (Y, z) з бокового фото
L_ = [(.765, .770), (.70, .785), (.64, .81), (.58, 1.00), (.50, 1.12), (.38, 1.19), (.19, 1.215), (-.04, 1.22), (-.22, 1.19), (-.37, 1.07), (-.50, .87), (-.56, .72), (-.60, .62)]
F_ = [(.765, .776), (.715, .90), (.66, 1.00), (.58, 1.13), (.50, 1.21), (.40, 1.27), (.19, 1.315), (-.06, 1.325), (-.25, 1.285), (-.41, 1.15), (-.53, .95), (-.60, .78), (-.64, .63)]
K_ = [(.765, 1.400), (.70, 1.405), (.64, 1.41), (.55, 1.415), (.47, 1.42), (.36, 1.42), (.18, 1.42), (-.07, 1.42), (-.22, 1.405), (-.39, 1.33), (-.52, 1.19), (-.60, 1.00), (-.65, .75)]
I_ = [(.765, 1.475), (.70, 1.475), (.64, 1.475), (.55, 1.475), (.47, 1.475), (.36, 1.475), (.18, 1.475), (-.07, 1.475), (-.24, 1.470), (-.46, 1.400), (-.590, 1.235), (-.665, 1.02), (-.71, .755)]
XL = (1.055, 1.070, 1.090, 1.120, 1.140, 1.150, 1.155, 1.160, 1.160, 1.160, 1.163, 1.163, 1.163); XF = (1.055, 1.058, 1.065, 1.075, 1.085, 1.090, 1.090, 1.090, 1.090, 1.090, 1.092, 1.094, 1.095)
XK = (1.006, 1.008, 1.010, 1.012, 1.014, 1.016, 1.018, 1.020, 1.024, 1.030, 1.040, 1.050, 1.055); XI = (.80, .80, .80, .80, .80, .80, .80, .80, .86, .945, .985, 1.015, 1.035)


def fender(m, s, hi):
    q = 4 if hi else 1; k3 = lambda P, X: spline([(x, *p) for p, x in zip(P, X)], q); L, F, K, I = (k3(*a) for a in ((L_, XL), (F_, XF), (K_, XK), (I_, XI))); G = []
    for l, f, k, i in zip(L, F, K, I):
        a = i + (k - i) * .55; w = np.linalg.norm(k - i); a[0] += .12 * w; a[2] += .24 * w * (i[2] > 1.3); a[1] -= .10 * w * (i[2] <= 1.3)                    # опуклий гребінь
        b = k + (f - k) * .5; b[0] += .012; r = list(spline([i, a, k, b, f], 3 if hi else 1)); d = l + (f - l) * .45; d[0] += .014 * min(1, np.linalg.norm(f - l) / .06)
        G.append([(s * p[0], Z.AXF + p[1], p[2]) for p in r + [d, l, l - (.022, 0, 0)]])
    c = lambda p: np.array((p[0] - s * .72, (p[1] - Z.AXF + .02) * .55, p[2] - .75)); surf(m, G, Z.cab_uv, c); G = np.array(G)
    if hi: h = G + 0.; h[..., 0] -= s * .016; h[..., 2] -= .014; surf(m, h, Z.flat('black'), lambda p: -c(p))
    x0 = s * .78; P = [(p[0][1], p[0][2]) for p in G]                                                                                                       # щиток між крилом і мотором
    surf(m, [[(x0, y, .80 if z > 1.0 else z - .02), (x0, y, z)] for y, z in P], Z.flat('black'), lambda p: (s, 0, 0)); [surf(m, [[(x0, *P[j]), tuple(G[j][0])] for j in range(len(P))], u_, lambda p: (0, 0, d_)) for u_, d_ in ((Z.flat('black'), -1), (Z.cab_uv, 1))]      # видно і знизу, і згори крізь щілину біля капота


# ---------------------------------------------------------------- капот
def hood_z(x, Y):
    f = hood_front(x); T = ip(Y, (-.24, 0, .40, .70, .86, .93), (1.772, 1.735, 1.680, 1.635, 1.605, 1.590)); a = np.abs(x); T = T - .055 * (a / .80) ** 3 + .014 * (1 - smooth((a - .54 + .10 * Y) / .06)) * smooth((.86 - Y) / .10)
    g = lambda e, r, p: (1 - (1 - np.clip(e / r, 0, 1)) ** p) ** (1 / p); return 1.468 + (T - 1.468) * g(.815 - a, .085, 2.6) * g((f - Y) * .95, .105, 2.4)


def hood_front(x): return .70 + .245 * (1 - np.clip(np.abs(x) / .8151, 0, 1) ** 3.2) ** (1 / 3.2)


def hood(m, hi):
    a = np.array([0, .15, .30, .42, .48, .54, .60, .66, .71, .745, .77, .79, .803, .811, .815]) if hi else np.array([0, .45, .70, .79, .815]); x = np.r_[-a[:0:-1], a]
    b = np.array([0, .12, .30, .50, .68, .80, .86, .90, .93, .955, .973, .986, .995, 1]) if hi else np.array([0, .5, .86, .95, 1]); G = [[(q, Z.AXF - .235 + (hood_front(q) + .235) * t, float(hood_z(q, -.235 + (hood_front(q) + .235) * t))) for q in x] for t in b]
    c = lambda p: (p[0] * .7, max(p[1] - Z.AXF - .5, 0), p[2] - 1.2); surf(m, G, Z.cab_uv, c)
    if hi: surf(m, np.array(G) - (0, .012, .016), Z.flat('black'), lambda p: -np.array(c(p)))
    if hi:                                                                                                                                                  # край капота: відбортовка й темна щілина під нею
        e = [tuple(p) for p in G[-1]]; surf(m, [e, [(p[0] * .985, p[1] - .02, p[2] - .012) for p in e]], Z.cab_uv, lambda p: (p[0], 1, -1))
        for s in (-1, 1):
            for k in range(5): z = 1.588 + k * .0215; Z.boxr(m, s * .796, s * .8185, Z.AXF - .125, Z.AXF + .150, z, z + .010, 'black', .002); Z.boxr(m, s * .798, s * .824, Z.AXF - .125, Z.AXF + .150, z + .010, z + .0145, 'dark', .002)


# ---------------------------------------------------------------- кабіна: горизонтальні перерізи знизу вгору
WS = lambda z: (ip(z, (1.77, 2.207), (.871, .806)), ip(z, (1.77, 2.207), (-.719, -.711)), ip(z, (1.0, 1.80, 2.221), (-.25, -.316, -.463)), 2.7)      # лобове скло: x кута, Y кута, Y середини, показник


def side_x(Y, z):
    f, r = ip(z, (.80, 1.30, 1.54, 1.77, 2.20, 2.26), (1.050, 1.000, .952, .876, .808, .795)), ip(z, (.80, 1.30, 1.60, 1.77, 2.19, 2.26), (1.058, 1.040, .980, .946, .886, .862)); return f + (r - f) * smooth((-.60 - Y) / .80) ** .8


def rear_y(z): return ip(z, (.80, .93, 1.33, 1.73, 2.22, 2.26), (-1.55, -1.58, -1.59, -1.55, -1.48, -1.46)) - EXT


SIDE = (-.735, -.75, -.80, -.812, -.825, -.86, -.90, -.93, -1.0, -1.10, -1.20, -1.28, -1.31, -1.322, -1.335, -1.37, -1.40)


def sides(hi):
    S = list(SIDE if hi else SIDE[1::5])
    B = [-1.50, -1.60, -1.64, -1.655, -1.67, -1.70, -1.80, -2.0, -2.2, -2.28, -2.32, -2.335, -2.35] if hi else [-1.65, -2.34]
    return S + [y for y in B if y > -1.39 - EXT] + [-1.40 - EXT] if EXT else S              # точки за заднім краєм давали б складку


def ring(z, hi, d=0.):
    """половина обрису кабіни на висоті z від середини спереду до середини ззаду, d - зсув усередину"""
    xc, yk, ym, p = WS(z); t = np.linspace(0, math.pi / 2, 19 if hi else 5); P = [(xc * math.sin(a) ** (2 / p), yk + (ym - yk) * max(math.cos(a), 0) ** (2 / p)) for a in t]; sd = sides(hi); w = side_x(-1.40, z); yr = rear_y(z)
    w0 = side_x(-.735, z); P = [(x * (1 + (w0 / xc - 1) * smooth((x / xc - .80) / .2)), y) for x, y in P]; P += [(float(side_x(y, z)), y) for y in sd]; r = -1.40 - EXT - yr
    P += [(w - .11 * (1 - math.cos(a)), -1.40 - EXT - r * math.sin(a)) for a in np.linspace(0, math.pi / 2, 6 if hi else 2)[1:]] + [(x, yr) for x in ((.72, .60, .585, .57, .45, .25, 0) if hi else (.4, 0))]
    return np.array([(x, Z.AXF + y, z) for x, y in P]) if not d else np.array([(x * (1 - d / 1.0), Z.AXF - 1.0 + (y + 1.0) * (1 - d / .6), z) for x, y in P])


def glass_sd(p):
    """лобове, дверне й заднє скло: від'ємне всередині шибки"""
    x, Y, z = abs(p[0]), p[1] - Z.AXF, p[2]; q = x / WS(z)[0]; lo, up = 1.811 - .041 * q ** 3, 2.221 - .014 * q ** 3; o = [9.]
    if Y > -.725: o.append(max(lo + .010 - z, z - up + .012, (x - WS(z)[0] * .985) if Y < -.55 else -.2) if z > 1.7 else 9.); r = .06; c = (math.hypot(max(0, (Y + .665) * -1 + 0) , 0)); del r, c
    if x > .55 and -1.38 < Y < -.76: o.append(float(box_sd(Y, z, -1.332, -.808, 1.762, 2.165 + .02 * (-.8 - Y) / .53, .045)))
    if EXT and x > .55 and -2.45 < Y < -1.55: o.append(float(box_sd(Y, z, -2.345, -1.665, 1.762, 2.165, .085)))
    if Y < -1.45 - EXT and x < .75: o.append(float(box_sd(x, z, -.60, .60, 1.79, 2.10, .06)))
    return min(o)


def shell(m, hi):
    zs = [.80, .88, 1.0, 1.15, 1.30, 1.42, 1.54, 1.66, 1.73, 1.757, 1.764, 1.775, 1.785, 1.795, 1.81, 1.822, 1.84, 1.90, 1.98, 2.05, 2.085, 2.10, 2.13, 2.155, 2.17, 2.185, 2.20, 2.212, 2.225, 2.245] if hi else [.80, 1.30, 1.60, 1.76, 1.83, 2.0, 2.16, 2.245]
    for s in (-1, 1):
        f = np.array([s, 1, 1.]); G = np.array([ring(z, hi) * f for z in zs]); D = np.array([[glass_sd(p) for p in r] for r in G]); o = lambda p: (p[0], (p[1] - Z.AXF + 1.0) * 1.4, 0)
        if not hi: D[:] = np.where(D < 0, D, D)
        surf(m, G, Z.cab_uv, o, D, (.018, Z.flat('black')) if hi else None)
        if hi: H = np.array([ring(z, hi, .020) * f for z in zs]); surf(m, H, Z.flat('interior'), lambda p: -np.array(o(p)), D)
        g = np.array([ring(z, hi, .010) * f for z in ([1.755, 1.85, 1.95, 2.05, 2.15, 2.225] if hi else [1.76, 2.0, 2.2])]); n = 19 if hi else 5; surf(m.glass, g[:, :n], Z.flat('glass'), o); k = len(sides(hi)); surf(m.glass, g[:, n:n + k], Z.flat('glass'), o); surf(m.glass, g[:, -(6 if hi else 2):], Z.flat('glass'), o)
        if hi:                                                                                                                                            # гумові ущільнювачі
            A = [ring(1.82, 1)[k] * f for k in range(19)]; lo = [(p[0], p[1] + .002, 1.821 - .041 * min(1, abs(p[0]) / WS(1.78)[0]) ** 3) for p in A[:-1]]; B = [ring(2.21, 1)[k] * f for k in range(19)]; up = [(p[0], p[1] + .002, 2.209 - .014 * min(1, abs(p[0]) / WS(2.2)[0]) ** 3) for p in B[:-1]]
            for R in (lo, up, [lo[-1], up[-1]]):
                for a, b in zip(R, R[1:]): Z.tube(m, a, b, .009, 'black', 5, caps=False)
            Z.tube(m, (s * side_x(-.93, 1.765), Z.AXF - .93, 1.765), (s * side_x(-.93, 2.17), Z.AXF - .93, 2.17), .010, 'black', 6)                          # стояк кватирки
            sx = lambda Y, z: (s * (side_x(Y, z) + .0005), Z.AXF + Y, z)
            for R in ([sx(y, z) for y, z in ((-.69, 2.21), (-.665, 1.95), (-.635, 1.75), (-.61, 1.54), (-.60, 1.31), (-.61, 1.05), (-.63, .87))], [sx(-1.40 - .0 * z, z) for z in (.88, 1.1, 1.35, 1.55, 1.71, 1.95, 2.21)], [sx(y, .872) for y in np.linspace(-.63, -1.40, 5)]):
                for a, b in zip(R, R[1:]): Z.tube(m, a, b, .0045, 'black', 4, caps=False)                                                                    # шви дверей
            for z in (1.02, 1.545): a = np.array(sx(-.612, z)); Z.tube(m, a - (0, 0, .045), a + (0, 0, .045), .014, 'cabfront', 8); Z.boxr(m, a[0] - s * .01, a[0] + s * .012, a[1] - .05, a[1], z - .035, z + .035, 'cabfront', .004)     # завіси
            a = np.array(sx(-1.25, 1.632)); b = np.array(sx(-1.385, 1.632)); o_ = np.array((s * .036, 0, 0)); Z.tube(m, b, b + o_, .014, 'chrome', 8); Z.tube(m, a + o_ * .9, b + o_, .010, 'chrome', 8); Z.boxr(m, b[0] - s * .004, b[0] + s * .010, b[1] - .02, b[1] + .05, 1.612, 1.652, 'chrome', .004)
    e = ring(2.226, hi, .004)
    for s in (-1, 1): surf(m, [[(s * p[0], *p[1:]) for p in e], [(s * p[0] * .8, Z.AXF - 1.0 + (p[1] - Z.AXF + 1.0) * .8, 2.262) for p in e], [(0, Z.AXF - 1.0 + (p[1] - Z.AXF + 1.0) * .8, 2.268) for p in e]], Z.flat('interior'), lambda p: (0, 0, -1))      # стеля
    Z.cap(m, [np.array(p) for p in ((-1.03, Z.AXF - .30, .80), (1.03, Z.AXF - .30, .80), (1.03, Z.AXF - 1.53 - EXT, .80), (-1.03, Z.AXF - 1.53 - EXT, .80))], (0, 0, -1), Z.flat('black'))


def roof(m, hi):
    def r(e, z, k=1., n=17):
        n = n if hi else 5; t = np.linspace(0, math.pi / 2, n); P = [((.806 + e) * math.sin(a) ** .8, -.72 + (.262 + e * 1.35) * max(math.cos(a), 0) ** .8) for a in t] + [(ip(y, (-1.40, -.72), (.868, .806)) + e, y) for y in np.linspace(-.80, -1.38 - EXT, 6 if hi else 2)]
        P += [(.868 + e - .11 * (1 - math.cos(a)), -1.38 - EXT - (.09 + e) * math.sin(a)) for a in np.linspace(0, math.pi / 2, 5 if hi else 2)[1:]] + [(x, -1.47 - EXT - e) for x in ((.5, .25, 0) if hi else (0,))]
        return [(x * k, Z.AXF - .95 - EXT / 2 + (y + .95 + EXT / 2) * k, z) for x, y in P]
    R = [r(-.012, 2.232), r(.045, 2.240), r(.052, 2.250), r(.048, 2.266), r(.020, 2.300), r(-.03, 2.328), r(-.03, 2.360, .80), r(-.03, 2.382, .55), r(-.03, 2.395, .25), r(-.03, 2.40, .001)]; R = R if hi else [R[k] for k in (0, 2, 4, 6, 9)]
    for s in (-1, 1): surf(m, np.array(R[:3 if hi else 2]) * (s, 1, 1), Z.cab_uv, lambda p: (p[0], p[1] - Z.AXF + .95, -3)); surf(m, np.array(R[2 if hi else 1:]) * (s, 1, 1), Z.cab_uv, lambda p: (p[0], p[1] - Z.AXF + .95, 6 * (p[2] - 2.22)))
    if hi: Z.rext(m, Z.rounded([(Z.AXF - 1.02, 2.385), (Z.AXF - .72, 2.375), (Z.AXF - .72, 2.402), (Z.AXF - 1.02, 2.412)], .01, 1), -.30, .30, .01, Z.cab_uv, 'x', 1)                                       # кришка вентиляційного люка


def details(m, hi, nose=True):
    b = Z.boxr
    for s in (-1, 1):                                                                       # підніжка з боковиною, ніша під дверима, дзеркало, повторювач, гак
        b(m, s * .84, s * .98, Z.AXF - 1.50, Z.AXF - .60, .66, .81, 'chassis', .01); b(m, s * .93, s * 1.165, Z.AXF - 1.36, Z.AXF - .61, .632, .668, 'steel', .006); b(m, s * 1.150, s * 1.172, Z.AXF - 1.37, Z.AXF - .61, .60, .672, 'chassis', .004)
        for y0, y1 in ((-1.50, -1.36),): Z.tube(m, (s * 1.02, Z.AXF + y0 + .06, .82), (s * 1.15, Z.AXF + y1 - .06, .64), .016, 'cabfront', 8 if hi else 4)
        p = np.array((s * 1.085, Z.AXF + .585, 1.352)); nose and Z.revolve(m, [(.040, -.02), (.040, .022), (.030, .034), (0, .036)], p, (s, 0, 0), Z.flat('amber'), 18 if hi else 6, caps=False, face='out')
        A, B_ = np.array((s * .905, Z.AXF - .37, 1.545)), np.array((s * .895, Z.AXF - .56, 1.60)); M = np.array((s * 1.20, Z.AXF - .40, 1.93))
        if hi:
            for a, c in ((A, M + (0, 0, -.02)), (A + (0, -.02, .03), M + (0, 0, .05)), (B_, M + (0, 0, -.06))): Z.tube(m, a, c, .0075, 'black', 6)
            for a in (A, B_): b(m, a[0] - s * .03, a[0] + s * .008, a[1] - .02, a[1] + .02, a[2] - .03, a[2] + .03, 'black', .004)
        b(m, M[0] - .075, M[0] + .075, M[1] - .018, M[1] + .010, M[2] - .13, M[2] + .16, 'black', .012); b(m, M[0] - .066, M[0] + .066, M[1] - .021, M[1] - .016, M[2] - .12, M[2] + .15, 'chrome', .002)
        if nose: b(m, s * .39, s * .47, Z.AXF + .55, Z.AXF + .92, .72, .84, 'chassis', .006)
        if hi:
            t = np.linspace(-1.3, 2.6, 11); H = [(s * .43, Z.AXF + .955 + .055 * math.cos(a), .915 + .055 * math.sin(a)) for a in t]; H = [(s * .43, Z.AXF + .88, .855)] + H
            for a, c in zip(H, H[1:]) if nose else (): Z.tube(m, a, c, .016, 'chassis', 7, caps=True)
            x, y, z = s * .37, float(ip(.37, *zip(*[(q[0], q[1]) for q in ring(1.80, 1)[:19]]))), 1.80; c = np.array((x, y + .022, z - .004)); e = np.array((x - .43, float(ip(abs(x - .43), *zip(*[(q[0], q[1]) for q in ring(1.84, 1)[:19]]))) + .016, 1.842))
            Z.revolve(m, [(.018, -.03), (.018, .02), (0, .024)], c, (0, .5, .86), Z.flat('steel'), 10, caps=False, face='out'); Z.tube(m, c, (c + e) / 2 + (0, .012, 0), .006, 'steel', 6); q = np.array((.20, 0, 0)); mid = (c + e) / 2 - (.04, 0, -.004)
            W = [(q_, float(ip(abs(q_), *zip(*[(r[0], r[1]) for r in ring(1.845, 1)[:19]]))) + .010, 1.846) for q_ in np.linspace(mid[0] - .21, mid[0] + .17, 6)]
            for a, c in zip(W, W[1:]): Z.tube(m, a, c, .007, 'black', 5)
    if not nose: return
    P = [(-1.06, .872), (-.99, .945), (-.80, .972), (.80, .972), (.99, .945), (1.06, .872)]; S = ((-.055, .655), (.0, .655), (.006, .664), (.006, .838), (.0, .846), (-.055, .846)); G = [[(x, Z.AXF + y + d, z) for d, z in S] for x, y in P]   # бампер-швелер
    surf(m, G, Z.flat('chassis'), lambda p: (0, 1 if p[1] - Z.AXF > ip(abs(p[0]), (.80, .99, 1.06), (.93, .905, .832)) else 0, (p[2] - .75) * 6)); surf(m, np.array(G)[:, 1:5] - (0, .012, 0), Z.flat('black'), lambda p: (0, -1, 0))


def interior(m, hi):
    b = Z.boxr; y = Z.AXF; b(m, -.84, .84, y - .74, y - .50, 1.42, 1.70, 'interior', .03); Z.rext(m, [(y - .745, 1.47), (y - .745, 1.63), (y - .75, 1.63), (y - .75, 1.47)], -.84, .10, 0, lambda p, n, c: Z.uv('dash', (p[0] + .84) / .94, (p[2] - 1.47) / .16), 'x', 0)
    c = np.array([-.44, y - 1.02, 1.62]); a = np.array([0, .50, -.866]); Z.revolve(m, [(.205, -.012), (.222, 0), (.205, .012), (.19, 0)], c, a, Z.flat('black'), 24 if hi else 6, caps=False); e1 = np.array([1., 0, 0]); e2 = np.cross(a, e1)
    for k in range(3 if hi else 0): t = 2 * math.pi * k / 3 + .52; Z.tube(m, c + a * .02, c + (e1 * math.cos(t) + e2 * math.sin(t)) * .20, .010, 'black', 6)
    Z.tube(m, c, c + a * .60, .028, 'black', 8)
    for x, w in ((-.46, .28), (.36, .46)): b(m, x - w, x + w, y - 1.42, y - .98, 1.12, 1.30, 'seat', .05); Z.rext(m, Z.rounded([(y - 1.38, 1.30), (y - 1.27, 1.30), (y - 1.37, 1.80), (y - 1.46, 1.80)], .04, 2), x - w, x + w, .04, Z.flat('seat'), 'x', 2 if hi else 0)
    b(m, -1.0, 1.0, y - 1.50 - EXT, y - .45, .84, .90, 'black', .004); b(m, -.96, .96, y - 1.42, y - 1.0, .90, 1.12, 'interior', .01); Z.tube(m, (.0, y - .84, .90), (-.06, y - .96, 1.46), .011, 'black', 6); Z.revolve(m, [(0, -.028), (.026, 0), (0, .028)], (-.06, y - .96, 1.48), (0, 0, 1), Z.flat('black'), 10, caps=False)


def crew(m, hi):
    """другий ряд: двері, сидіння, спинка"""
    y0, y1 = -1.605, -2.385; X = lambda Y, z: (float(side_x(Y, z)) + .0005)
    for s in (-1, 1) if hi else ():
        for R in ([(y0, z) for z in (.87, 1.1, 1.4, 1.71, 1.95, 2.21)], [(y1, z) for z in (.87, 1.1, 1.4, 1.71, 1.95, 2.21)], [(y0, .872), (y1, .872)]):
            for a, b in zip(R, R[1:]): Z.tube(m, (s * X(*a), Z.AXF + a[0], a[1]), (s * X(*b), Z.AXF + b[0], b[1]), .0045, 'black', 4, caps=False)
        for z in (1.02, 1.545): Z.tube(m, (s * X(y0, z), Z.AXF + y0, z - .045), (s * X(y0, z), Z.AXF + y0, z + .045), .014, 'cabfront', 8)
        a = np.array((s * X(-2.22, 1.632), Z.AXF - 2.22, 1.632)); b = np.array((s * X(-2.36, 1.632), Z.AXF - 2.36, 1.632)); o = np.array((s * .036, 0, 0)); Z.tube(m, b, b + o, .014, 'chrome', 8); Z.tube(m, a + o * .9, b + o, .010, 'chrome', 8)
    Z.boxr(m, -.84, .84, Z.AXF - 2.36, Z.AXF - 1.92, 1.12, 1.30, 'seat', .05); Z.boxr(m, -.80, .80, Z.AXF - 2.46, Z.AXF - 2.34, 1.28, 1.80, 'seat', .04)


def cab(m, seg, colour=None):
    hi = seg > 12; old, Z.LOW = Z.LOW, not hi
    for s in (-1, 1): fascia(m, s, hi); fender(m, s, hi)
    hood(m, hi); shell(m, hi); roof(m, hi); details(m, hi); interior(m, hi)
    b = [(-1.0, .84), (-1.0, -.30), (1.0, -.30), (1.0, .84)]; Z.cap(m, [np.array((x * .76, Z.AXF + y, .84)) for x, y in b], (0, 0, -1), Z.flat('black')); Z.LOW = old


# ---------------------------------------------------------------- колеса 7,0-20 із шиною 260-508
def wheel(m, x, y, dual, seg):
    hi = seg > 12; s = 1 if x > 0 else -1; n = 72 if hi else 10; WR = Z.WR; T = [x + s * .133, x - s * .133] if dual else [x]
    ring_ = lambda r, xx, a: (xx, y + r * math.cos(a), WR + r * math.sin(a)); an = np.linspace(0, 2 * math.pi, n + 1); half = [(.268, .080), (.292, .088), (.335, .121), (.40, .129), (WR - .062, .125), (WR - .030, .116), (WR - .006, .102), (WR, .070), (WR, 0)]
    half = half if hi else [half[k] for k in (0, 3, 6, 8)]; P = [(r, a) for r, a in half] + [(r, -a) for r, a in half[-2::-1]]
    for xc in T:
        G = [[ring_(r - (.016 if hi and k % 2 and .085 < abs(a) < .118 and r > WR - .04 else .010 if hi and k % 2 and r > WR - .07 and abs(a) > .11 else 0), xc + a, t) for k, t in enumerate(an)] for r, a in P]                # ґрунтозацепи на плечах
        def uvt(p, q, c, xc=xc):
            f = lambda v: (math.atan2(v[2] - WR, v[1] - y) / (2 * math.pi)) % 1 * 4
            ap, ac = f(p), f(c); ap += round((ac - ap) / 4) * 4 if abs(ac - ap) > 2 else 0; r = math.hypot(p[1] - y, p[2] - WR); u = ap - math.floor(ac)
            return Z.uv('tread', u, (p[0] - xc) / .26 + .5) if math.hypot(c[1] - y, c[2] - WR) > WR - .022 else Z.uv('tside', u, (r - .26) / (WR - .26))
        surf(m, G, uvt, lambda p, xc=xc: ((p[0] - xc) * 2, p[1] - y, p[2] - WR))
    fr = Z.flat('rim'); ax = (s, 0, 0); rv = lambda xc, prof, u, k, **q: Z.revolve(m, prof, (xc, y, WR), ax, u, k if hi else 10, caps=False, **q); ru = lambda p, q, c: Z.uv('rimtex', (p[1] - y) / .60 + .5, (p[2] - WR) / .60 + .5)
    def disc(xc, prof):                                                                     # диск із чотирма вікнами
        t = np.linspace(0, 2 * math.pi, 65 if hi else 13); G = [[ring_(r, xc + s * a, q) for q in t] for r, a in prof]; D = []
        for r, a in prof:
            row = []
            for q in t: w = (q + math.pi / 4) % (math.pi / 2) - math.pi / 4; u, v = r * math.sin(w), r * math.cos(w); row.append(-min(.237 - r, v - (.194 + .036 * (u / .076) ** 2)))
            D.append(row)
        surf(m, G, ru, lambda p: ax, np.array(D) if hi else None, (.007, Z.flat('rim')) if hi else None)
    def nuts(xc, r, a, k, w, h, t0):
        for q in range(k if hi else 0):
            c = np.array(ring_(r, xc + s * a, t0 + 2 * math.pi * q / k)); e = np.array(ax, float); Z.tube(m, c, c + e * h, w, 'rim', 6); Z.tube(m, c + e * h, c + e * (h + .012), w * .5, 'steel', 6)
    R0 = [.098, .150, .178, .188, .195, .203, .212, .222, .231, .237, .243, .250] if hi else [.098, .19, .25]
    lip = [(.250, -.085), (.250, .058), (.256, .086), (.264, .094), (.274, .100), (.286, .110), (.294, .110), (.297, .104), (.296, .088)]
    xo = T[0]; rv(xo, lip[:7] if hi else [(.25, -.085), (.27, .1), (.296, .1)], ru, 64, face='in'); rv(xo, lip[6:], ru, 64 if hi else 0, face='out') if hi else None
    if dual:
        disc(xo, [(r, float(np.interp(r, (.098, .185, .215, .250), (-.112, -.112, -.100, -.072)))) for r in R0]); nuts(xo, .1375, -.112, 8, .021, .024, math.pi / 8)
        rv(xo, [(.098, -.13), (.098, -.075), (.112, -.072), (.112, -.054), (.108, -.050)], ru, 32, face='out'); rv(xo, [(.108, -.050), (0, -.050)], ru, 32, face=1); rv(xo, [(.050, -.050), (.048, -.044)], ru, 20, face='out'); rv(xo, [(.048, -.044), (0, -.044)], ru, 20, face=1); nuts(xo, .091, -.050, 12, .0125, .014, .1)
        rv(T[1], [(.25, -.09), (.25, .182)], fr, 24, face='in')
    else:
        disc(xo, [(r, float(np.interp(r, (.098, .172, .195, .222, .240, .250), (.094, .098, .090, .066, .052, .048)))) for r in R0]); nuts(xo, .1375, .096, 8, .021, .024, math.pi / 8)
        rv(xo, [(.098, .094), (.096, .030), (.070, .024)], Z.flat('black'), 32, face='in'); rv(xo, [(.074, .02), (.074, .060), (.066, .068), (.050, .070), (.048, .104), (.040, .118), (.022, .126), (0, .128)], fr, 28, face='out')
    xi = T[-1]; rv(xi, [(.205, -.10), (.205, .02 if not dual else .30)], Z.flat('black'), 24, face='out'); rv(xi, [(0, -.10), (.205, -.10)], Z.flat('black'), 24, face=-1); rv(xi, [(.25, -.085), (.27, -.10), (.294, -.10), (.294, -.09)], fr, 40, face='out'); rv(xi, [(.205, -.07), (.25, -.07)], Z.flat('black'), 24, face=-1)


def spare(m, c, seg, down=True):
    """запаска лежить плазом; c - центр"""
    t = Z.Mesh(); wheel(t, 1e-6, 0., False, seg); f = (lambda p: (p[2], p[1], -p[0])) if down else (lambda p: (-p[2], p[1], p[0])); g = lambda p: (p[0], p[1], p[2] - Z.WR)
    for q in t.tris: m.tris.append(tuple((np.array(f(g(p))) + c, np.array(f(n)), u) for p, n, u in q))
