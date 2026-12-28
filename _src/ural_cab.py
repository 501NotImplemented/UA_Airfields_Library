"""Кабіна, передок і диск колеса Уралів для make_apa5d та всіх машин на цьому шасі; kind = '4320' або '375'.

Розміри - з креслень «Ural-4320, Truck, Cargo, 4500 kg, 4.5 tonne, 6x6.png» і «Ural-375, Truck, Cargo, 4000 kg, 4 tonne, 6x6.png»
(Wikimedia Commons, CC BY 4.0; вид збоку, спереду, згори й ззаду, 230,5 px/м за базою 3,525 м). Рельєф - за фото Commons: Ural-375D VS3.jpg, VS4.jpg,
URAL-375D pic1.JPG, Урал-4320.JPG, Ural-4320 (37122505085).jpg. Приблизні: глибина рельєфу (1-3 см), нижній край задніх вікон, щиток і сидіння, крок ребер решітки 375-го.
Осі локально: x праворуч, Y уперед від передньої осі, z від землі."""
import math

import numpy as np

import make_skp11 as Z
import zil130_cab as K
from zil130_cab import box_sd, ip, smooth, spline, surf

F = Z.flat
CAB_UV = None


def place(m, axf, uvf, hi, fn):
    """збирає fn(mesh) у локальних осях і переносить у машину"""
    global CAB_UV
    t = Z.Mesh(); t.glass = Z.Mesh(); o = np.array((0, axf, 0.)); old = Z.LOW, Z.AXF, Z.cab_uv; Z.LOW = not hi; Z.AXF = 0.; CAB_UV = Z.cab_uv = lambda p, n, c: uvf(np.asarray(p) + o, n, np.asarray(c) + o)
    try: fn(t)
    finally: Z.LOW, Z.AXF, Z.cab_uv = old
    for a, b in ((t, m), (t.glass, getattr(m, 'glass', None))):
        if b is not None: b.tris += [tuple((np.asarray(p) + o, n, u) for p, n, u in q) for q in a.tris]


def cu(p, n, c): return CAB_UV(p, n, c)


# ---------------------------------------------------------------- капот і моторний щит
W = lambda Y: ip(Y, (-1.65, -1.45, -.93, -.70, -.50, -.258, .153, .462, .988, 1.09), (.962, .955, .924, .898, .875, .832, .763, .680, .512, .480))     # півширина згори
T = lambda Y: ip(Y, (-.62, -.24, .03, .246, .617, 1.018, 1.09), (2.052, 2.050, 2.038, 2.004, 1.924, 1.831, 1.812))                                     # верх посередині
SM = 1.738                                                                                                                                          # нижній край капота


def side_x(Y, z):
    """борт кабіни: до пояса ширшає донизу, вище - нахилений усередину"""
    return W(Y) + .030 * smooth((1.92 - z) / .30) * smooth((-.25 - Y) / .35) - .042 * max(0, (z - 2.02) / .525) - .007 * math.exp(-((z - 2.010) / .012) ** 2) * (Y < -.645)


def ws_y(x, z):
    """лобове скло: дві пласкі шибки під кутом і вигнуті бокові"""
    t = (z - 2.05) / .48; x = abs(x); return -.447 - .113 * t - (.075 + .040 * t) * min(x, .735) - .95 * max(0, x - .735)


def hood(m, hi, kind):
    a = np.array([0, .10, .19, .22, .26, .29, .32, .45, .58, .68, .77, .84, .90, .94, .97, .985, .995, 1.]) if hi else np.array([0, .45, .75, .93, 1.]); us = np.r_[-a[:0:-1], a]
    ts = np.array([0, .12, .3, .5, .68, .80, .87, .91, .94, .96, .975, .987, .995, 1]) if hi else np.array([0, .4, .8, .95, 1]); G = []
    for t in ts:
        r = []
        for u in us:
            b = abs(u); f = 1.082 - .018 * b * b - .055 * max(0, (b - .88) / .12) ** 2; Y = -.24 + (f + .24) * t; h = T(Y) - SM; x = u * W(Y); g = 1 - (1 - np.clip((f - Y) / .085, 0, 1)) ** 2.4
            w = ip(Y, (-.13, 1.02), (.229, .176)) if kind == '4320' else .098; e = .009 * (1 - smooth((abs(x) - w) / .022)) * smooth((1.05 - Y) / .05) * (smooth((Y + .16) / .08) if kind == '4320' else 1)      # серединне підвищення
            r.append((x, Y, SM + h * (1 - b ** 2.2) ** .416 * g ** .42 + e))
        G.append(r)
    c = lambda p: (p[0] * .7, max(p[1] - .75, 0), p[2] - 1.35); surf(m, G, cu, c)
    if not hi: return
    surf(m, np.array(G) - (0, .012, .016), F('black'), lambda p: -np.array(c(p)))
    for s in (-1, 1):                                                                       # щілина під капотом, застібка-якір
        e = [np.array((s * (W(y) + .0015), y, SM - .002)) for y in np.linspace(-.24, .985, 14)]; [Z.tube(m, p, q, .005, 'black', 4, caps=False) for p, q in zip(e, e[1:])]
        y = .79; x = W(y) + .010; [Z.tube(m, p, q, .008, 'cabpaint', 6) for p, q in (((s * x, y, 1.775), (s * (x + .008), y, 1.655)), ((s * x, y - .035, 1.778), (s * x, y + .035, 1.778)), ((s * (x + .006), y - .035, 1.668), (s * (x + .008), y, 1.655)), ((s * (x + .008), y, 1.655), (s * (x + .006), y + .035, 1.668)))]


def cowl(m, hi):
    """щит між капотом і лобовим склом, далі борт до дверей"""
    Ys = np.array([-.24, -.244, -.30, -.36, -.42, -.45, -.48, -.51, -.54, -.57, -.60, -.635]) if hi else np.array([-.24, -.43, -.635]); a = np.array([0, .15, .3, .45, .58, .68, .77, .84, .90, .94, .97, .985, .995, 1.]) if hi else np.array([0, .45, .75, .93, 1.]); G, D = [], []
    for Y in Ys:
        k = ip(Y, (-.635, -.24), (.075, .416)); r = [(u * side_x(Y, SM + .28 * (1 - u)), Y, SM + (T(Y) - SM) * (1 - u ** 2.2) ** k) for u in a]; r += [(side_x(Y, z), Y, z) for z in ((1.70, 1.62, 1.55, 1.45, 1.30, 1.139) if hi else (1.45, 1.139))]; G.append(r); D.append([Y - ws_y(p[0], 2.05) + .035 if j < len(a) - 4 and p[2] > 1.9 else 1. for j, p in enumerate(r)])
    for s in (-1, 1): surf(m, np.array(G) * (s, 1, 1), cu, lambda p: (p[0], 0, max(p[2] - 1.6, 0) * 2.5), np.array(D))
    if not hi: return
    for s in (-1, 1):
        e = [np.array(p) * (s, 1, 1) + (s * .001, 0, .001) for p in G[0]]; [Z.tube(m, p, q, .0045, 'black', 4, caps=False) for p, q in zip(e, e[1:14])]
        e = [np.array((s * (side_x(y, SM) + .001), y, SM)) for y in (-.25, -.40, -.52, -.625)]; [Z.tube(m, p, q, .006, 'cabpaint', 5, caps=False) for p, q in zip(e, e[1:])]
    Z.boxr(m, -.19, .19, -.452, -.312, 2.03, 2.085, 'cabpaint', .022); Z.boxr(m, -.165, .165, -.318, -.307, 2.052, 2.078, 'black', .003)                      # забірник вентиляції


# ---------------------------------------------------------------- боковини капота з жалюзі
LV = [.575 - .1005 * k for k in range(7)]


def panel(m, s, hi):
    Ys = sorted({.985, .93, .86, .80, .70, .64, .60, .0, -.235, -.24, *(sum([[y, y - .008, y - .055, y - .066, y - .074] for y in LV], []))}, reverse=True) if hi else [.985, .5, .0, -.24]; zs = [1.738, 1.729, 1.722, 1.708, 1.702, 1.692, 1.66, 1.63, 1.612, 1.602, 1.592, 1.58, 1.50, 1.40] if hi else [1.738, 1.40]; G = []
    for Y in Ys:
        r = []
        for z in zs:
            d = 0.
            if hi:
                f = .635 + .045 * (z - 1.59) / .14; q = max(Y - f, -.215 - Y, z - 1.728, 1.588 - z); d += .007 * smooth((.012 - abs(q)) / .008)                    # рамка люка
                for y in LV:
                    if y - .070 < Y <= y + 1e-9 and 1.605 < z < 1.705: d -= .020 * (1 - (y - Y) / .074)                                                       # жалюзі відігнуті всередину переднім краєм
            r.append((s * (W(Y) - .002 + d), Y, z))
        G.append(r)
    surf(m, G, cu, lambda p: (s, .2, 0))
    if hi:
        surf(m, np.array(G) - (s * .028, 0, 0), F('black'), lambda p: (-s, 0, 0))
        for y in LV: x = W(y) - .013; Z.boxr(m, s * x - .009, s * x + .009, y - .010, y - .001, 1.610, 1.700, 'black', .001)
        e = [np.array((s * (W(.846) + .000), .846, z)) for z in (1.735, 1.54)]; Z.tube(m, *e, .0045, 'black', 4)


# ---------------------------------------------------------------- облицювання
def fascia4320(m, s, hi):
    OP = [(.0555, .0325), (.167, .0325), (.278, .0325), (.390, .0335)]; b = [(c - h, c + h, 1.225, 1.667, .022) for c, h in OP] + [(.052, .112, 1.162, 1.188, .012), (.180, .345, 1.162, 1.188, .012), (-.090, .030, 1.162, 1.188, .012)]
    zs = sorted({1.12, 1.135, 1.15, 1.156, 1.162, 1.168, 1.175, 1.182, 1.188, 1.194, 1.21, 1.219, 1.225, 1.231, 1.241, 1.30, 1.38, 1.46, 1.54, 1.60, 1.651, 1.661, 1.667, 1.673, 1.69, 1.708, 1.722, 1.732, 1.738}) if hi else [1.12, 1.25, 1.54, 1.70, 1.738]
    us = sorted({0, .012, .052, .10, .104, .112, .18, .186, .192, .33, .339, .345, .43, .445, .455, .465, .474, .482, .490, .497, .503, .508, .511, *(sum([[c - h - .006, c - h, c - h + .010, c, c + h - .010, c + h, c + h + .006, c + .0555] for c, h in OP[:3]], [])), .3505, .3565, .3665, .39, .4135, .4235, .4295}) if hi else [0, .3, .46, .497, .511]; G, D = [], []
    for z in zs:
        yf = float(ip(z, (1.12, 1.14, 1.25, 1.38, 1.543, 1.65, 1.72, 1.738), (1.088, 1.092, 1.104, 1.132, 1.156, 1.130, 1.100, 1.084))); r, d = [], []
        for x in us:
            Y = yf - .030 * (x / .46) ** 2 - .055 * (1 - math.sqrt(max(0, 1 - max(0, (x - .445) / .0665) ** 2)))
            for c, h in OP: Y -= .012 * smooth((h + .013 - abs(x - c)) / .010) * smooth((z - 1.212) / .012) * smooth((1.680 - z) / .012)                            # проріз штампований углиб, між прорізами ребра
            r.append((s * x, Y, z)); d.append(min(float(box_sd(x, z, *q)) for q in b))
        G.append(r); D.append(d)
    o = lambda p: (p[0] * .4, 1, 0); surf(m, G, cu, o, np.array(D) if hi else None, (.030, cu) if hi else None); hi and surf(m, np.array(G) - (0, .034, 0), F('black'), lambda p: (0, -1, 0), np.array(D))
    S = [[(p[0] + s * (.004 * t - 0), p[1] + (.86 - p[1]) * t, p[2]) for t in ((0, .15, .5, 1) if hi else (0, 1))] for p in (r[-1] for r in G)]; S = [[(s * max(abs(x), min(W(y), .56) if j else 0), y, z) for j, (x, y, z) in enumerate(r)] for r in S]; surf(m, S, cu, lambda p: (s, 0, 0))      # боковина до крила
    core(m, s, hi, .47, 1.13, 1.71)


def fascia375(m, s, hi):
    OP = (-1., .410, 1.02, 1.639, .055); zs = sorted({1.12, 1.135, 1.15, 1.20, 1.30, 1.42, 1.462, 1.468, 1.476, 1.484, 1.490, 1.50, 1.506, 1.514, 1.53, 1.56, 1.584, 1.60, 1.612, 1.625, 1.633, 1.639, 1.645, 1.655, 1.67, 1.684, 1.70, 1.712, 1.722, 1.732, 1.738}) if hi else [1.12, 1.45, 1.52, 1.64, 1.70, 1.738]
    us = sorted({0, .12, .25, .34, .355, .365, .375, .385, .394, .400, .405, .410, .415, .422, .434, .448, .460, .472, .484, .494, .502, .508, .512}) if hi else [0, .25, .409, .411, .47, .50, .512]; G, D = [], []
    for z in zs:
        lo = 1 - smooth((z - 1.488) / .020); wd = .512 + .022 * lo; yf = float(ip(z, (1.12, 1.45, 1.66, 1.70, 1.725, 1.738), (1.092, 1.097, 1.099, 1.092, 1.072, 1.062))); gr = .006 * sum(math.exp(-((z - c) / .006) ** 2) for c in (1.470, 1.508)); r, d = [], []
        for u in us:
            x = u * wd / .512; k = np.clip((x - .455) / (wd - .455), 0, 1); Y = yf - .034 * (x / .49) ** 2 - .062 * (1 - math.sqrt(1 - k * k)) - gr * smooth((x - .425) / .02) - .020 * lo * smooth((x - .425) / .03)
            Y += .012 * smooth((.030 - abs(box_sd(x, z, OP[0], OP[1] + .030, OP[2], OP[3] + .030, .08))) / .022) * (1 - lo * smooth((x - .42) / .02)); r.append((s * x, Y, z)); d.append(float(box_sd(x, z, *OP)))
        G.append(r); D.append(d)
    surf(m, G, cu, lambda p: (p[0] * .4, 1, 0), np.array(D), (.035, cu) if hi else None); hi and surf(m, np.array(G) - (0, .038, 0), F('black'), lambda p: (0, -1, 0), np.array(D))
    S = [[(p[0], p[1], p[2]), (s * (abs(p[0]) + .004), .95, p[2]), (s * max(abs(p[0]) + .006, .555 if p[2] > 1.5 else .56), .86, p[2])] for p in (r[-1] for r in G)]; surf(m, S, cu, lambda p: (s, 0, 0))
    for x in (.052, .153, .254, .352) if hi else (.10, .30): Z.boxr(m, s * x - .011, s * x + .011, 1.045, 1.088, 1.08, 1.645, 'cabpaint', .004)                      # ребра решітки з П-профілю
    if hi:
        for z in (1.235, 1.465): Z.boxr(m, 0 if s > 0 else -.41, .41 if s > 0 else 0, 1.030, 1.046, z - .009, z + .009, 'cabpaint', .003)
        Z.tube(m, (s * .47, 1.090, 1.262), (s * .47, 1.095, 1.20), .005, 'cabpaint', 5)
    core(m, s, hi, .44, 1.05, 1.70)


def core(m, s, hi, w, z0, z1):
    """радіатор за решіткою"""
    y = 1.005; P = [(0, y, z0), (s * w, y, z0), (s * w, y, z1), (0, y, z1)]
    for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [P[k] for k in t], [(0, 1, 0)] * 3, [Z.uv('black', .5, .5)] * 3)
    if hi: [Z.boxr(m, s * (.012 + k * .021) - .0025, s * (.012 + k * .021) + .0025, y, y + .012, z0, z1, 'dark', .001) for k in range(int(w / .021))]
    surf(m, [[(s * w, y, z), (s * (w + .06), 1.05, z)] for z in (z0, z1)], F('black'), lambda p: (-s, 1, 0))


# ---------------------------------------------------------------- крила
EO = [(.985, 1.571), (.90, 1.573), (.50, 1.575), (.10, 1.575), (-.28, 1.572), (-.365, 1.556), (-.434, 1.505), (-.52, 1.395), (-.589, 1.296), (-.68, 1.150), (-.774, 1.003), (-.835, .895), (-.876, .826), (-.908, .765)]      # верхній край крила (Y, z)
XO = lambda Y: ip(Y, (-.9, .431, .93, .985), (1.198, 1.196, 1.000, .955))                                                                                    # зовнішній край згори
UP = [(.80, 1.390), (.60, 1.425), (.40, 1.455), (.20, 1.490), (.05, 1.510), (-.10, 1.505), (-.25, 1.450), (-.40, 1.345), (-.53, 1.235)]                       # верх косинця під крилом
LO = [(.80, 1.154), (.60, 1.154), (.40, 1.180), (.20, 1.270), (.05, 1.325), (-.10, 1.345), (-.25, 1.325), (-.40, 1.270), (-.53, 1.190)]                       # його нижній край


def fender(m, s, hi, kind):
    P = spline(EO, 4 if hi else 1); N = np.gradient(P, axis=0); N = np.c_[-N[:, 1], N[:, 0]]; N /= np.linalg.norm(N, axis=1)[:, None]; N *= np.sign(N @ np.array((-.3, 1.)))[:, None]; G = []
    for (Y, z), n in zip(P, N):
        xi = (W(Y) - .012 if Y > -.24 else side_x(Y, z) - .012); xi = min(xi, .93); xo = float(XO(Y)); w = xo - xi; row = []
        for f, d in ((0, 0), (.30, .001), (.36, .008), (.42, .001), (.66, .0), (.72, .008), (.78, 0), (.93, -.002), (.975, -.008), (1., -.024), (1., -.052)) if hi else ((0, 0), (.93, 0), (1., -.02), (1., -.052)): row.append((s * (xi + w * f), Y + n[0] * d, z + n[1] * d))
        G.append(row)

    def c(p):                                                                               # напрям назовні: нормаль профілю, на відгині - ще й убік
        i = int(np.argmin((P[:, 0] - p[1]) ** 2 + (P[:, 1] - p[2]) ** 2)); v = N[i]; d = (p[1] - P[i, 0]) * v[0] + (p[2] - P[i, 1]) * v[1]; return s * (2. if d < -.015 else .1), v[0], v[1]
    G = np.array(G); tu = lambda p, q, c_: cu(p, np.array((0, 0, 1.)), c_); surf(m, G, tu, c)
    if hi:
        h = G + 0.; h[..., 1:] -= N[:, None] * .014; h[:, -3:, 0] -= s * .012; surf(m, h[:, :-1], tu, lambda p: -np.array(c(p)))
        e = G[0]; surf(m, [e, e + (0, .004, -.028), e + (0, -.012, -.034)], cu, lambda p: (0, 1, 0))                                                       # відігнутий передній край
    # торець із фарою: пласка панель і боковина, що йде назад до косинця
    yf = .925 if kind == '375' else .945; O = [(.50, 1.152), (.60, 1.150), (.800, 1.150), (.830, 1.160), (.930, 1.283), (1.005, 1.378), (1.018, 1.405), (1.020, 1.440), (1.020, 1.562)]; C = [(p[0], 1.562) for p in O]; surf(m, [[(s * a[0], yf, a[1]), (s * a[0], yf, (a[1] + b[1]) / 2), (s * b[0], yf, b[1])] for a, b in zip(O, C)], cu, lambda p: (0, 1, 0))
    cnt = lambda p: (p[0] - s * .72, 0, p[2] - 1.40); surf(m, [[(s * x, yf, z) for x, z in O], [(s * (x + .003), yf - .008, z) for x, z in O], [(s * (x + .003), .80, z) for x, z in O]], cu, cnt)
    # косинець від крила до моторного відсіку: на фото штампований лист, угорі йде під зовнішній край
    U, L = spline(UP, 2 if hi else 1), spline(LO, 2 if hi else 1); g = []
    for (y, a), (_, b) in zip(U, L):
        t = smooth((.80 - y) / .50); xu, xl = 1.023 + .115 * t, .833 - .195 * t; f = min(1.566, float(ip(y, *zip(*[(q[0], q[1]) for q in EO[::-1]]))) - .012); g.append([(s * (xu + .006), y, f), (s * xu, y, a), (s * (xu * .66 + xl * .34), y, a + (b - a) * .30), (s * (xu * .30 + xl * .70), y, a + (b - a) * .72), (s * xl, y, b), (s * (xl - .035), y, b - .004), (s * .60, y, b + .012)])
    surf(m, g, cu, lambda p: ((p[0] - s * .60) * .8, -.15, -.7 + (p[2] < 1.2) * 0)); y0 = float(L[-1][0])
    surf(m, [[(s * .60, y, min(1.0, z)), (s * .60, y, z + .30)] for y, z in L], F('black'), lambda p: (s, 0, 0)); surf(m, [[(s * .60, .94, .98), (s * .60, .94, 1.5)], [(s * .60, .78, .98), (s * .60, .78, 1.5)]], F('black'), lambda p: (s, 0, 0))
    surf(m, [[(s * x, -.62, z) for x in (.0, .60, .895)] for z in (1.0, 1.56)], F('black'), lambda p: (0, 1, 0))                                           # передня стінка під кабіною
    n = 30 if hi else 8; T_ = lambda key, x, z, d: (lambda p, q, c_: Z.uv(key, (p[0] - x) / d + .5, (p[2] - z) / d + .5)); xc, zc, r, xg, zg = (.665, 1.385, .098, .856, 1.444) if kind == '375' else (.700, 1.324, .098, .915, 1.400); xc, xg = s * xc, s * xg; ax = (0, 1, 0)
    Z.revolve(m, [(r + .026, -.02), (r + .026, .045), (r + .018, .058), (r + .004, .060), (r, .048)], (xc, yf, zc), ax, F('black'), n, caps=False); Z.revolve(m, [(r + .001, .048), (r * .82, .066), (r * .46, .078), (0, .082)], (xc, yf, zc), ax, T_('lamp', xc, zc, .20), n, caps=False)
    Z.revolve(m, [(.056, -.01), (.056, .024), (.050, .030)], (xg, yf, zg), ax, F('black'), n, caps=False); Z.revolve(m, [(.050, .028), (.046, .046), (.030, .054), (0, .056)], (xg, yf, zg), ax, T_('lamp' if kind == '375' else 'lamp_a', xg, zg, .11), n, caps=False)
    if hi and kind == '375':                                                                # дві гнуті дуги захисту фари
        for x in (.575, .700): R = [np.array((s * x, y, z)) for x, y, z in ((x, .975, 1.545), (x - .012, 1.040, 1.500), (x - .012, 1.045, 1.300), (x + .010, 1.025, 1.250), (x + .115, .930, 1.195))]; [Z.tube(m, a, b, .008, 'cabpaint', 6) for a, b in zip(R, R[1:])]
    Z.revolve(m, [(.034, -.01), (.036, .012), (.030, .018)], (s * 1.12, -.19, 1.572), (0, 0, 1), F('black'), 16 if hi else 6, caps=False, face='out'); Z.revolve(m, [(.030, .014), (.027, .048), (.016, .060), (0, .062)], (s * 1.12, -.19, 1.572), (0, 0, 1), F('amber'), 16 if hi else 6, caps=False, face='out')


def bumper(m, hi):
    P = [(-1.076, 1.12), (-1.076, 1.262), (-1.070, 1.266), (-.6, 1.266), (0, 1.266), (.6, 1.266), (1.070, 1.266), (1.076, 1.262), (1.076, 1.12)]; u = lambda p, n, c: (lambda a: Z.uv('bumper', a - math.floor((c[0] + 1.22) / 2.44 * 4), (p[2] - .93) / .225))((p[0] + 1.22) / 2.44 * 4)
    X = sorted({-1.076, -1.07, *np.arange(-.61, 1.0, .61).round(3), 1.07, 1.076}); f = [[(x, 1.262 if abs(x) > 1.072 else 1.266, z) for z in (.941, 1.142)] for x in X]; surf(m, f, u, lambda p: (0, 1, 0))                    # лице швелера
    for z, zz, o in ((.941, .935, -1), (1.142, 1.148, 1)): surf(m, [[(x, 1.266, z), (x, 1.258, zz), (x, 1.175, zz), (x * .985, 1.150, zz)] for x in (-1.076, 0, 1.076)], F('chassis'), lambda p, o=o: (0, .3, o)); surf(m, [[(x, 1.258, zz - o * .008), (x, 1.150, zz - o * .008)] for x in (-1.07, 1.07)], F('black'), lambda p, o=o: (0, 0, -o))
    surf(m, [[(x, 1.255, z) for z in (.94, 1.143)] for x in (-1.07, 1.07)], F('black'), lambda p: (0, -1, 0))
    for s in (-1, 1):
        Q = [np.array((s * x, y, 1.152)) for x, y in ((.44, 1.165), (.83, 1.165), (.79, .985), (.44, .985))]; [Z.cap(m, [q + (0, 0, d) for q in Q], (0, 0, 1 if d == 0 else -1), F('chassis')) for d in (0, -.006)]         # рифлений майданчик
        Z.boxr(m, s * .41 - .042, s * .41 + .042, .98, 1.255, .945, 1.135, 'chassis', .006)
        if not hi: Z.boxr(m, s * .41 - .025, s * .41 + .025, 1.13, 1.25, 1.14, 1.26, 'chassis', .01); continue
        Z.boxr(m, s * .41 - .055, s * .41 + .055, 1.10, 1.25, 1.148, 1.168, 'chassis', .004); t = np.linspace(-.3, 3.6, 12); H = [np.array((s * .41, 1.135, 1.165)), np.array((s * .41, 1.132, 1.215))] + [np.array((s * .41, 1.185 - .052 * math.cos(a), 1.225 + .052 * math.sin(a))) for a in t[2:]]
        for i, (a, b) in enumerate(zip(H, H[1:])): Z.tube(m, a, b, .021 - .0007 * i, 'chassis', 8)
        for x in (.52, .66, .80): Z.revolve(m, [(.011, 0), (.010, .006), (0, .008)], (s * x, 1.266, 1.09 if x != .66 else 1.0), (0, 1, 0), F('black'), 8, caps=False)
    if hi: Z.boxr(m, -.09, .09, 1.17, 1.275, 1.105, 1.172, 'chassis', .010); Z.revolve(m, [(.024, 0), (.024, .006), (0, .006)], (0, 1.273, 1.138), (0, 1, 0), F('black'), 12, caps=False); E_ = [np.array(p) for p in ((.62, 1.20, .94), (.62, 1.21, .74), (.82, 1.21, .74), (.82, 1.20, .94))]; [Z.tube(m, a, b, .010, 'chassis', 6) for a, b in zip(E_, E_[1:])]


# ---------------------------------------------------------------- кабіна
SY = [-.70, -.712, -.724, -.736, -.75, -.77, -.80, -.95, -1.10, -1.25, -1.30, -1.33, -1.345, -1.358, -1.371, -1.384, -1.40, -1.457, -1.49, -1.515]


def rear_y(z): return -1.635 + .092 * max(0, (z - 2.02) / .525) + .15 * (1 - math.sqrt(max(0, 1 - max(0, (1.31 - z) / .172) ** 2)))


RX = [.835, .82, .806, .794, .782, .76, .70, .64, .622, .610, .597, .585, .56, .546, .534, .524, .512, .49, .3, 0]


def back(z, hi, d=0.):
    yr = rear_y(z) + d; w = side_x(-1.515, z) - d; n = 7 if hi else 3; P = [(w - .115 * (1 - math.cos(a)), -1.515 - (-1.515 - yr) * math.sin(a)) for a in np.linspace(0, math.pi / 2, n)[1:]]; q = P[-1][0]; return P + [(min(x, q - .002 * (i + 1)), yr) for i, x in enumerate(RX if hi else (.70, .53, 0))]


def ring(z, hi, d=0.):
    """обрис вище пояса від середини лобового скла до середини ззаду, d - зсув усередину"""
    xs = [0, .012, .022, .032, .045, .08, .2, .4, .6, .68, .70, .712, .724, .735] if hi else [0, .022, .4, .735]; w = side_x(-.70, z); y0 = ws_y(.735, z); Q = spline([(.735, y0), (.800, y0 - .040), (w - .012, y0 - (y0 + .70) * .72), (w, -.70)], 8 if hi else 1)
    P = [(x, ws_y(x, z)) for x in xs] + [tuple(q) for q in Q[1:]] + [(side_x(y, z), y) for y in (SY[1:] if hi else [-1.10, -1.371, -1.515])]; P = [(x - d * smooth((x - .6) / .2), y - d * (1 - smooth((x - .75) / .1))) for x, y in P]; k = .036 * smooth((z - 2.505) / .040); return np.array([(x, y, z + k * smooth((y + .80) / .28)) for x, y in P + back(z, hi, d)])


def glass_sd(p, u):
    x, Y, z = abs(p[0]), p[1], p[2]; o = [9.]; t = (z - 2.05) / .48
    if Y > -.6985: o += [float(box_sd(x, z, .022, .729 + .012 * (1 - t), 2.072, 2.500, .050)), max(.752 - x, float(box_sd(u, z, -1, 1., 2.072, 2.500, .045)))]                        # лобова шибка й бокова вигнута
    elif x > .80 and Y > -1.45: o.append(max(float(box_sd(Y, z, -1.371, -.60, 2.072, 2.495, .060)), Y + .708 + .055 * t))                                                              # вікно дверей із похилим переднім краєм
    elif Y < -1.50 and x < .815: o += [float(box_sd(x, z, -.53, .53, 2.10, 2.480, .055)), float(box_sd(x, z, .597, .806, 2.10, 2.457, .045))]                                       # три задні вікна
    return min(o)


def shell(m, hi):
    lo = [1.139, 1.145, 1.16, 1.19, 1.24, 1.31, 1.45, 1.60, 1.70, 1.80, 1.92, 1.97, 1.988, 2.0, 2.010, 2.020, 2.032, 2.045] if hi else [1.139, 1.31, 1.75, 2.045]; YB = [-.632, -.66, *SY] if hi else [-.632, -1.10, -1.515]
    up = [2.030, 2.046, 2.060, 2.067, 2.077, 2.088, 2.095, 2.105, 2.118, 2.135, 2.17, 2.25, 2.33, 2.40, 2.43, 2.445, 2.452, 2.462, 2.475, 2.485, 2.490, 2.497, 2.503, 2.515, 2.548] if hi else [2.030, 2.072, 2.12, 2.44, 2.50, 2.548]; o = lambda p: (p[0], (p[1] + 1.05) * 1.3, 0)
    nq = 14 + 7 if hi else 4
    for s in (-1, 1):
        f = np.array((s, 1, 1.)); G = np.array([[(side_x(y, z), y, z) for y in YB] + [(x, y, z) for x, y in back(z, hi)] for z in lo]) * f; surf(m, G, cu, o); hi and surf(m, np.array([[(side_x(y, z) - .02, y, z) for y in YB] + [(x, y, z) for x, y in back(z, hi, .02)] for z in lo]) * f, F('interior'), lambda p: -np.array(o(p)))
        G = np.array([ring(z, hi) for z in up]); L = np.array([np.r_[0, np.cumsum(np.linalg.norm(np.diff(r[:nq + 1], axis=0), axis=1))] for r in G]); k0 = 13 if hi else 3; UQ = [[(l[min(j, nq)] - l[k0]) / (l[-1] - l[k0]) * 1.12 for j in range(G.shape[1])] for l in L]; D = np.array([[glass_sd(p, u) for p, u in zip(r, q)] for r, q in zip(G, UQ)]); G = G * f
        surf(m, G, cu, o, D, (.018, F('black')) if hi else None); hi and surf(m, np.array([ring(z, hi, .020) for z in up]) * f, F('interior'), lambda p: -np.array(o(p)), D)
        g = np.array([ring(z, hi, .010) for z in ([2.05, 2.16, 2.28, 2.40, 2.52] if hi else [2.05, 2.52])]) * f; j = len(SY) if hi else 4; a = nq + j - (1 if hi else 1); e = 20 if hi else 3
        for q in (g[:, :nq], g[:, nq - 1:a + 1], g[:, -e:]): surf(m.glass, q, F('glass'), o)
        if not hi: continue
        sx = lambda Y, z, e=.001: np.array((s * (side_x(Y, z) + e), Y, z)); run = lambda R, r, key, n=5: [Z.tube(m, a, b, r, key, n, caps=False) for a, b in zip(R, R[1:])]
        A, B = ring(2.074, 1)[:nq], ring(2.498, 1)[:nq]; C = lambda R, d: [(q[0] * s, q[1] + .003, q[2] + d) for q in R[2:]]; run(C(A, 0), .009, 'black'); run(C(B, 0), .009, 'black'); run([np.array((s * .735, ws_y(.735, z) + .003, z)) for z in (2.065, 2.28, 2.505)], .015, 'black', 6); run([np.array((s * .024, ws_y(.024, z) + .003, z)) for z in (2.09, 2.48)], .009, 'black')
        run([sx(-1.0, z, -.004) for z in (2.07, 2.28, 2.495)], .012, 'black', 6)                                                                            # стояк кватирки
        fr = [(-.700, 2.03), (-.712, 2.15), (-.742, 2.40), (-.765, 2.505), (-.80, 2.525), (-1.36, 2.525), (-1.415, 2.50), (-1.435, 2.45), (-1.450, 2.03)]; run([sx(*q, .003) for q in fr], .008, 'cabpaint')                                        # відбортовка рамки дверей
        run([sx(-.640, z) for z in (1.142, 1.4, 1.7, 1.85, 1.95, 2.02)], .0045, 'black', 4); run([sx(-.640 - .10 * smooth((z - 2.02) / .4), z) for z in (2.02, 2.1, 2.2, 2.35, 2.48, 2.54)], .0045, 'black', 4); run([sx(-1.457, z) for z in (1.142, 1.4, 1.7, 1.9, 2.02, 2.2, 2.4, 2.54)], .0045, 'black', 4); run([sx(y, 1.146) for y in (-.64, -.9, -1.2, -1.457)], .0045, 'black', 4)
        run([sx(*q, .000) for q in ((-.66, 1.757), (-1.02, 1.757), (-.985, 1.822), (-1.215, 1.822))], .007, 'cabpaint')                                                # підштамповка дверей
        for z in (1.862, 1.383): a = sx(-.627, z, .012); Z.boxr(m, a[0] - .012, a[0] + .010, a[1] - .028, a[1] + .028, z - .040, z + .040, 'cabpaint', .004); Z.tube(m, a + (s * .006, -.012, -.044), a + (s * .006, -.012, .044), .012, 'cabpaint', 8)
        c = sx(-1.318, 1.822, -.002); dish = lambda pr, u: Z.grid(m, [[sx(-1.318 + q * math.cos(t), 1.822 + q * math.sin(t), e) for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)] for q, e in pr], u, close_j=True, nfix=lambda p, n: (n if n[0] * s > 0 else -n) if np.linalg.norm(n) > 1e-14 else np.array((s, 0., 0.))); dish([(.077, -.003), (.076, .001), (.072, .003), (.060, .0032)], F('cabpaint')); dish([(.060, .0032), (.045, .0032), (.030, .0032), (.015, .0032), (0, .0032)], F('cabfront')); Z.tube(m, sx(-1.395, 1.822, 0), sx(-1.395, 1.822, .040), .015, 'steel', 8); Z.tube(m, sx(-1.395, 1.822, .034), sx(-1.235, 1.818, .036), .010, 'steel', 8)
        run([sx(-1.545, 1.94, -.02), sx(-1.55, 1.935, .055), sx(-1.59, 1.86, .062), sx(-1.59, 1.74, .062), sx(-1.55, 1.665, .055), sx(-1.545, 1.66, -.02)], .010, 'cabpaint', 6)        # поручень за дверима
    R = ring(2.545, hi, .004)
    for s in (-1, 1): surf(m, [[(s * p[0], p[1], 2.532) for p in R], [(s * p[0] * .8, -1.05 + (p[1] + 1.05) * .8, 2.60) for p in R], [(0, -1.05 + (p[1] + 1.05) * .8, 2.61) for p in R]], F('interior'), lambda p: (0, 0, -1))
    Z.cap(m, [np.array(p) for p in ((-.90, -.24, 1.139), (.90, -.24, 1.139), (.96, -.66, 1.139), (.98, -1.47, 1.139), (-.98, -1.47, 1.139), (-.96, -.66, 1.139))], (0, 0, -1), F('black'))


def roof(m, hi):
    def r(e, z, k=1., tilt=0.):
        n = 5 if hi else 2; P = [(x, -.505 - .115 * x + e * 1.0) for x in ((0, .2, .4, .6, .70) if hi else (0, .62))]; y1 = -.505 - .115 * .70; P += [((.70 + (.192 + e - 0) * math.sin(a)), y1 - .15 + (.15 + e) * math.cos(a)) for a in np.linspace(0, math.pi / 2, 7 if hi else 3)[1:]]; w = .892 + e
        P += [(w + ip(y, (-1.46, -.735), (.013, 0)), y) for y in ((-.95, -1.2, -1.46) if hi else (-1.46,))]; P += [(w + .013 - (.115 + e) * (1 - math.cos(a)), -1.46 - (.115 + e) * math.sin(a)) for a in np.linspace(0, math.pi / 2, 7 if hi else 3)[1:]] + [(x, -1.575 - e) for x in ((.5, .25, 0) if hi else (0,))]
        return [(x * k, -1.03 + (y + 1.03) * k, z + tilt * smooth((y + .80) / .28)) for x, y in P]
    g = .040; R = [r(-.012, 2.542, 1, g), r(.018, 2.538, 1, g), r(.022, 2.546, 1, g), r(.014, 2.554, 1, g), r(-.004, 2.556, 1, g), r(-.012, 2.580, 1, g * .8), r(-.035, 2.622, 1, g * .4), r(-.080, 2.656, 1), r(-.080, 2.672, .82), r(-.080, 2.684, .55), r(-.080, 2.690, .25), r(-.080, 2.692, .001)]; R = R if hi else [R[k] for k in (0, 2, 5, 7, 11)]; q = 2 if hi else 1
    for s in (-1, 1): surf(m, np.array(R[:q + 1]) * (s, 1, 1), cu, lambda p: (p[0], p[1] + 1.03, -3)); surf(m, np.array(R[q:]) * (s, 1, 1), cu, lambda p: (p[0], p[1] + 1.03, 7 * (p[2] - 2.50)))
    if hi:
        for x in (0, .195, -.195, .390, -.390, .584, -.584): h = 2.684 - .030 * (abs(x) / .6) ** 2.5; Z.boxr(m, x - .022, x + .022, -1.47, -.88 if x == 0 else -.72, h - .02, h + .008, 'cabpaint', .010)                                                          # зиґи даху
    for x in (-.287, 0, .287): z = 2.672 if x else 2.678; Z.revolve(m, [(.045, -.01), (.045, .012), (.034, .020)], (x, -.765, z), (0, 0, 1), F('black'), 14 if hi else 6, caps=False, face='out'); Z.revolve(m, [(.034, .016), (.031, .046), (.018, .062), (0, .066)], (x, -.765, z), (0, 0, 1), F('amber'), 14 if hi else 6, caps=False, face='out')


def details(m, hi):
    b = Z.boxr; T_ = Z.tube
    for s in (-1, 1):
        # короб підніжки: боковина з трьома зиґами, рифлена сходинка
        X0, X1 = .965, 1.165; G = [[(s * x, y, z) for y in ((-.865, -.93, -1.10, -1.30, -1.40, -1.409))] for x, z in ((X0, 1.142), (X0 + .004, 1.00), (X0 + .02, .86), (X0 + .06, .80), (X1 - .01, .772), (X1, .765), (X1, .735))]; surf(m, G, cu, lambda p: (s, 0, .6))
        surf(m, [[(s * .60, y, 1.13), (s * X0, y, 1.142), (s * (X0 + .06), y, .80), (s * X1, y, .765), (s * X1, y, .735), (s * .60, y, .735)][i:i + 2] for y in (-1.409,) for i in range(0, 6, 2)], F('black'), lambda p: (0, -1, 0)) if 0 else None
        Q = [(X0 - .30, 1.142), (X0, 1.142), (X0 + .004, 1.0), (X0 + .02, .86), (X0 + .06, .80), (X1, .765), (X1, .735), (X0 - .30, .735)]; Z.cap(m, [np.array((s * x, -1.409, z)) for x, z in Q], (0, -1, 0), cu); Z.cap(m, [np.array((s * x, -.865, z)) for x, z in Q], (0, 1, 0), cu); Z.cap(m, [np.array((s * x, y, .735)) for x, y in ((X0 - .30, -1.409), (X1, -1.409), (X1, -.865), (X0 - .30, -.865))], (0, 0, -1), F('black'))
        if hi:
            for z, x in ((1.085, .967), (.985, .971), (.885, .985)): T_(m, (s * x, -.93, z), (s * x, -1.36, z), .009, 'cabpaint', 6)
            b(m, s * (X0 + .065), s * X1, -1.395, -.90, .774, .782, 'chassis', .002)
        M = np.array((s * 1.325, -.72, 2.225)); A = np.array((s * .90, -.52, 2.03))                                                                               # дзеркало на гнутій трубі
        R = spline([A, A + (s * .05, 0, .045), A + (s * .20, -.05, .055), M + (-s * .06, .03, -.06), M + (0, .03, .02)], 4 if hi else 1); [T_(m, p, q, .009, 'cabpaint', 6, caps=False) for p, q in zip(R, R[1:])]
        b(m, M[0] - .067, M[0] + .067, M[1] - .010, M[1] + .022, M[2] - .215, M[2] + .215, 'black', .018); b(m, M[0] - .057, M[0] + .057, M[1] - .013, M[1] - .008, M[2] - .200, M[2] + .200, 'chrome', .002)
        if hi:                                                                              # двірник
            x = s * .37 - .05; a = np.array((x + .24, ws_y(x + .24, 2.055) + .022, 2.055)); e = np.array((x - .10, ws_y(x - .10, 2.20) + .016, 2.205)); Z.revolve(m, [(.018, -.03), (.018, .02), (0, .024)], a, (0, .5, .86), F('steel'), 10, caps=False, face='out'); T_(m, a, e, .006, 'steel', 6)
            d = np.array((-.17, 0, .068)); T_(m, *[np.array((q[0], ws_y(q[0], q[2]) + .010, q[2])) for q in (e - d, e + d)], .007, 'black', 5)
    # повітрозабірник праворуч біля стояка: гнута труба, розтруб і гриб
    n = 20 if hi else 6; R = spline([(.86, -.44, 1.845), (.96, -.42, 1.845), (1.040, -.42, 1.885), (1.072, -.42, 1.975), (1.075, -.42, 2.10)], 4 if hi else 1); [T_(m, p, q, .050, 'cabpaint', n, caps=False) for p, q in zip(R, R[1:])]; Z.revolve(m, [(.092, 0), (.092, .010), (.052, .016)], (.868, -.44, 1.845), (1, 0, 0), F('cabpaint'), n, caps=False, face='out')
    Z.revolve(m, [(.050, 0), (.056, .04), (.074, .11), (.078, .20)], (1.075, -.42, 2.08), (0, 0, 1), F('cabpaint'), n, caps=False, face='out'); Z.revolve(m, [(.0, .19), (.100, .19), (.103, .215), (.100, .262), (.084, .285), (0, .292)], (1.075, -.42, 2.08), (0, 0, 1), F('cabpaint'), n, caps=False, face='out')
    c = np.array((-1.022, -.43, 2.025)); Z.revolve(m, [(0, -.085), (.030, -.080), (.060, -.052), (.074, -.010), (.076, .018), (.070, .024)], c, (0, 1, 0), F('black'), n, caps=False); Z.revolve(m, [(.070, .020), (.045, .034), (0, .038)], c, (0, 1, 0), lambda p, q, c_: Z.uv('lamp', (p[0] - c[0]) / .15 + .5, (p[2] - c[2]) / .15 + .5), n, caps=False)
    T_(m, c - (0, 0, .07), c - (0, 0, .15), .014, 'cabpaint', 8); b(m, -.985, -.885, -.455, -.415, 1.79, 1.885, 'cabpaint', .012); T_(m, c - (0, 0, .14), (-.94, -.435, 1.86), .016, 'cabpaint', 8)


def interior(m, hi):
    k = len(m.tris); g = len(m.glass.tris); K.interior(m, hi); m.tris[k:] = [tuple((np.array((math.copysign(min(abs(p[0]) * .93, W(p[1] + .085) - .035), p[0]), p[1] + .085, 1.17 + (p[2] - .84) * .93)), n, u) for p, n, u in q) for q in m.tris[k:]]


def front(m, seg, axf, uvf, kind='4320'):
    hi = seg > 12

    def f(t):
        hood(t, hi, kind); bumper(t, hi)
        for s in (-1, 1): (fascia375 if kind == '375' else fascia4320)(t, s, hi); fender(t, s, hi, kind); panel(t, s, hi)
        Z.cap(t, [np.array(p) for p in ((-.60, .99, 1.0), (-.60, -.60, 1.0), (.60, -.60, 1.0), (.60, .99, 1.0))], (0, 0, -1), F('black'))
    place(m, axf, uvf, hi, f)


def cab(m, seg, axf, uvf):
    hi = seg > 12; place(m, axf, uvf, hi, lambda t: [q(t, hi) for q in (cowl, shell, roof, details, interior)])


def disc(m, x, y, zc, s, seg):
    """диск 254Г-508: замкове кільце, чотири вікна, десять гайок, ступиця із зірчастою кришкою, важіль підкачки"""
    hi = seg > 12; n = 56 if hi else 10; ax = (s, 0, 0); fr = lambda p, q, c: Z.uv('rimtex', (p[1] - y) / .62 + .5, (p[2] - zc) / .62 + .5); P = lambda r, a, t: (x + s * a, y + r * math.cos(t), zc + r * math.sin(t)); rv = lambda prof, k, u=fr, **q: Z.revolve(m, prof, (x, y, zc), ax, u, k if hi else 10, caps=False, **q)
    lip = [(.244, -.12), (.244, .070), (.250, .112), (.260, .120), (.266, .113), (.272, .126), (.286, .140), (.300, .140), (.303, .128)]; rv(lip[:8] if hi else [lip[0], lip[3], lip[7]], n, face='in'); rv([lip[7], lip[8], (.300, .10)], n, face='out')
    R = [.100, .130, .165, .180, .190, .198, .206, .214, .222, .230, .236, .245] if hi else [.10, .19, .245]; t = np.linspace(0, 2 * math.pi, 65 if hi else 11); prof = lambda r: float(ip(r, (.10, .178, .205, .232, .245), (.040, .040, .030, .004, -.004))); D = []
    for r in R:
        row = []
        for q in t: w = (q + math.pi / 4) % (math.pi / 2) - math.pi / 4; u, v = r * math.sin(w), r * math.cos(w); row.append(-min(.232 - r, v - (.197 + .030 * (u / .062) ** 2)))
        D.append(row)
    surf(m, [[P(r, prof(r), q) for q in t] for r in R], fr, lambda p: ax, np.array(D) if hi else None, (.008, F('rim')) if hi else None)
    rv([(.205, -.09), (.205, -.01)], 24, F('black'), face='out'); Z.revolve(m, [(0, -.10), (.26, -.10)], (x, y, zc), ax, F('black'), n if hi else 10, caps=False, face=1); Z.revolve(m, [(0, -.12), (.30, -.12)], (x, y, zc), ax, F('black'), n if hi else 10, caps=False, face=-1)
    rv([(.118, .03), (.114, .100), (.108, .112), (.104, .116)], 32, face='out'); rv([(.104, .116), (.094, .118)], 32, face=1); rv([(.094, .118), (.090, .132), (.060, .142), (.030, .150)], 32, face='out'); rv([(.030, .150), (0, .152)], 24, face=1)
    if not hi: return
    e = np.array(ax, float)
    for k, r, a, w, h, t0 in ((10, .152, .040, .019, .022, 0), (6, .099, .114, .0075, .008, math.pi / 6)):
        for i in range(k): c = np.array(P(r, a, t0 + 2 * math.pi * i / k)); Z.tube(m, c, c + e * h, w, 'rim', 6); Z.tube(m, c + e * h, c + e * (h + .010), w * .5, 'steel', 6)
    for i in range(6): a = 2 * math.pi * i / 6; Z.tube(m, P(.012, .152, a), P(.086, .134, a), .0065, 'rim', 5)                                                      # ребра кришки
    q = 2.75; H = [np.array(P(r, a, q)) for r, a in ((.02, .154), (.10, .148), (.165, .128), (.228, .122))]
    for a, b, r in zip(H, H[1:], (.020, .021, .018)): Z.tube(m, a, b, r, 'rim', 10)
    c = np.array(P(.232, .122, q)); Z.boxr(m, c[0] - .016, c[0] + .016, c[1] - .026, c[1] + .026, c[2] - .026, c[2] + .026, 'rim', .006); Z.tube(m, c, np.array(P(.262, .10, q)), .008, 'black', 6)
