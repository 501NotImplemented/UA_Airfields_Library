"""Передок, кабіна й диск колеса ЗІЛ-131 для make_ac40 та всіх машин, що беруть звідти front(), cab() і колеса.

Кабіна й капот у ЗІЛ-131 спільні зі ЗІЛ-130, тому оболонка, дах, салон і деталі - з zil130_cab.py. Передок обміряно за фото Wikimedia Commons:
NVA ZiL-131.jpg і 002 - ZIL-131 (30927713007).jpg (камери відновлено за точками кабіни, похибка близько 2 см), посадку над віссю - за бічними
ZIL-131 Stahlpritsche.jpg і 001 - ZIL-131 (45866814341).jpg; колесо - Zil-131 wheels.JPG. Кабіна на 13 см вища, ніж на ЗІЛ-130, дах 2,53 м.
Приблизні: глибина рельєфу облицювання, тильний бік крил, товщина важеля підкачки; друга половина кабіни АЦ-40 - за кресленням із make_ac40.
Осі локально: Y від точки, де в ЗІЛ-130 передня вісь; у машині Y0 = вісь - 0,07 м, z + 0,13 м."""
import math

import numpy as np

import make_skp11 as Z
import zil130_cab as K
from zil130_cab import box_sd, ip, smooth, spline, surf

DY, DZ = -.07, .13
W_ = lambda Y: ip(Y, (-.25, .20, .60, .82), (.825, .765, .700, .668))                        # півширина капота звужується вперед
FR = lambda u: .800 + .165 * (1 - np.clip(np.abs(u), 0, 1) ** 2.8) ** (1 / 2.8)               # передній край капота


def hood(m, hi):
    a = np.array([0, .2, .38, .52, .60, .66, .74, .82, .88, .925, .95, .97, .985, .995, 1.]) if hi else np.array([0, .5, .85, .96, 1.]); us = np.r_[-a[:0:-1], a]
    ts = np.array([0, .12, .30, .50, .68, .80, .86, .90, .93, .955, .973, .986, .995, 1]) if hi else np.array([0, .5, .86, .95, 1]); G = []
    for t in ts:
        r = []
        for u in us:
            f = float(FR(u)); Y = -.235 + (f + .235) * t; b = abs(u); T = ip(Y, (-.24, 0, .40, .70, .86, .95), (1.772, 1.738, 1.690, 1.648, 1.615, 1.590)); T = T - .055 * b ** 3 + .014 * (1 - smooth((b - .68 + .10 * Y) / .08)) * smooth((.88 - Y) / .10)
            g = lambda e, q, p: (1 - (1 - np.clip(e / q, 0, 1)) ** p) ** (1 / p); r.append((u * W_(Y), Y, 1.480 + (T - 1.480) * g((1 - b) * W_(Y), .085, 2.6) * g((f - Y) * .95, .105, 2.4)))
        G.append(r)
    c = lambda p: (p[0] * .7, max(p[1] - .5, 0), p[2] - 1.2); surf(m, G, Z.cab_uv, c)
    if not hi: return
    surf(m, np.array(G) - (0, .012, .016), Z.flat('black'), lambda p: -np.array(c(p))); e = [tuple(p) for p in G[-1]]; surf(m, [e, [(p[0] * .985, p[1] - .02, p[2] - .012) for p in e]], Z.cab_uv, lambda p: (p[0], 1, -1))
    for s in (-1, 1):
        w0, w1 = W_(-.125), W_(.150)
        for k in range(5):
            z = 1.590 + k * .0215
            for d, key, h, o in ((0, 'black', .010, -.0005), (.010, 'dark', .0045, .005)): P = [np.array((s * (w + o), Y, z + d)) for w, Y in ((w0, -.125), (w1, .150))]; Z.tube(m, P[0], P[1], h * .55, key, 5)


SLOTS = [(x - .031, x + .031, 1.150, 1.392, .026) for x in (.062, .176, .288, .398, .512)] + [(.040, .552, 1.008, 1.074, .028)]


def fascia(m, s, hi):
    zs = sorted({.905, .925, .945, .96, .98, 1.0, 1.11, 1.20, 1.30, 1.352, 1.41, 1.425, 1.44, 1.455, 1.468, 1.480, *(sum([[q - .006, q, q + .006, q + .016] for q in (1.008, 1.150)] + [[q + .006, q, q - .006, q - .016] for q in (1.074, 1.392)], []))} if hi else {.905, .98, 1.10, 1.30, 1.42, 1.48})
    us = sorted({0, .012, .022, .60, .615, .63, .645, .66, .668, *(sum([[a - .006, a, a + .010, (a + b) / 2, b - .010, b, b + .006] for a, b, *_ in SLOTS[:5]], [])), .119, .232, .343, .455} if hi else {0, .3, .55, .63, .668}); G, D = [], []
    for z in zs:
        r, d = [], []
        for x in us:
            k = 1 - .035 * smooth((1.05 - z) / .15); Y = float(FR(x / .668)) - .012; e = -box_sd(x, z, .018, .592, .972, 1.428, .045); Y += .013 * smooth(e / .014) - .040 * max(0, (.965 - z) / .06) ** 2 - .016 * max(0, (z - 1.455) / .025)
            r.append((s * x * k, Y, z)); q = [float(box_sd(x, z, *b)) for b in SLOTS]; d.append(min(q + [1.]))
        G.append(r); D.append(d)
    out = lambda p: (p[0] * .5, 1, 0); surf(m, G, Z.cab_uv, out, np.array(D), (.020, Z.cab_uv) if hi else None)
    if hi: surf(m, np.array(G) - (s * .010, .022, 0), Z.flat('black'), lambda p: -np.array(out(p)), np.array(D))
    P = [(0, .84, .93), (s * .60, .84, .93), (s * .60, .84, 1.46), (0, .84, 1.46)]                                  # радіатор за решіткою
    for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [P[k] for k in t], [(0, 1, 0)] * 3, [Z.uv('black', .5, .5)] * 3)
    for k in range(20 if hi else 0): x = s * (.03 + k * .029); Z.boxr(m, x - .003, x + .003, .84, .854, .95, 1.45, 'dark', .001)
    Ys = np.linspace(.800, -.25, 9 if hi else 3); lo = lambda Y: W_(Y) + ip(Y, (-.25, .30), (.085, .0)); X = [[(s * (W_(Y) - .010), Y, 1.480), (s * (W_(Y) - .004), Y, 1.462), (s * ((W_(Y) + lo(Y)) / 2 + .006), Y, 1.385), (s * lo(Y), Y, 1.296)] for Y in Ys]
    surf(m, X, Z.cab_uv, lambda p: (s, 0, .2)); surf(m, np.array(X) - (s * .012, 0, 0), Z.flat('black'), lambda p: (-s, 0, 0)) if hi else None
    if hi:
        a = [np.array(p) + (s * .002, 0, 0) for p in X[0]]; [Z.tube(m, p, q, .0045, 'black', 4, caps=False) for p, q in zip(a, a[1:])]; b = [np.array(r[-1]) + (s * .001, 0, .002) for r in X]; [Z.tube(m, p, q, .004, 'black', 4, caps=False) for p, q in zip(b, b[1:])]
        Z.revolve(m, [(.014, -.004), (.014, .004), (.006, .008), (0, .008)], (s * (W_(.76) + .003), .76, 1.335), (s, 0, 0), Z.flat('black'), 10, caps=False, face='out')


# крило: L край арки, K гребінь - (Y, z); x зовнішнього краю 1.20, гребеня 1.14
L_ = [(.800, .850), (.730, .848), (.650, .905), (.540, 1.050), (.430, 1.185), (.320, 1.222), (0, 1.235), (-.25, 1.225), (-.370, 1.140), (-.460, 1.030), (-.540, .915), (-.585, .790), (-.615, .620)]
K_ = [(.815, .915), (.700, .975), (.615, 1.095), (.550, 1.215), (.465, 1.285), (.350, 1.312), (0, 1.325), (-.22, 1.320), (-.350, 1.260), (-.470, 1.115), (-.565, .985), (-.625, .825), (-.655, .630)]
XI = lambda Y, z: ip(Y, (-.62, -.40, -.25, .30, .82), (1.035, .985, .905, .765, .665))


def slope_y(z): return ip(z, [q[1] for q in K_[:6]], [q[0] for q in K_[:6]])


def fender(m, s, hi):
    q = 4 if hi else 1; L, C = (spline([(0, *p) for p in P], q) for P in (L_, K_)); nn = (C - L)[:, 1:]; nn = nn / (np.linalg.norm(nn, axis=1)[:, None] + 1e-9); G = []
    for l, k in zip(L, C):
        xi = float(XI(k[1], k[2])); n = k - l; n /= np.linalg.norm(n) + 1e-9; a = k + n * .004; pts = [(xi, *a[1:]), ((xi + 1.10) / 2, *(k + n * .008)[1:]), (1.095, *(k + n * .004)[1:]), (1.140, *(k - n * .010)[1:]), (1.172, *(k - n * .030)[1:]), (1.190, *((k * .55 + l * .45))[1:]), (1.198, *((k * .2 + l * .8))[1:]), (1.196, *l[1:]), (1.170, *l[1:])]
        G.append([(s * p[0], p[1], p[2]) for p in pts])
    c = lambda p: np.array(((p[0] - s * .9) * 1.2, p[1] * .55, p[2] - .72)); G = np.array(G); fuv = lambda p, n, q: Z.cab_uv(p, np.array((1., 0, 0)) if abs(q[0]) > 1.145 else np.array((0, n[1], n[2])), q); surf(m, G[:, :-1], fuv, c);      # бік чи верх - за ребром крила, а не за нормаллю трикутника: інакше межа фактури зубчаста
    surf(m, G[:, -2:], Z.cab_uv, lambda p: (0, -p[1], .60 - p[2]))      # відбортовка окремо: інакше знак нормалі скаче вздовж арки
    if hi: h = G[:, :-1] + 0.; h[..., 0] -= s * .014; h[..., 1:] += nn[:, None] * np.array([-.013] * 4 + [-.006, .002, .008, .012])[None, :, None]; surf(m, h, Z.flat('black'), lambda p: -c(p))
    x0 = s * .70; P = [(r[0][1], r[0][2]) for r in G]; surf(m, [[(x0, y, min(.82, z - .02)), (x0, y, z)] for y, z in P], Z.flat('black'), lambda p: (s, 0, 0)); [surf(m, [[(x0, *P[j]), tuple(G[j][0])] for j in range(len(P))], u_, lambda p: (0, 0, d_)) for u_, d_ in ((Z.flat('black'), -1), (Z.cab_uv, 1))]      # видно і знизу, і згори крізь щілину біля капота
    surf(m, [[(s * x, y, z) for x in (.60, .9, 1.19)] for y, z in ((.812, .912), (.815, .880), (.800, .850), (.66, .850))], Z.cab_uv, lambda p: (0, p[1] - .72, p[2] - .90))          # нижня полиця крила до бампера
    # гніздо фари: пласка панель із заокругленим верхом, боки сходять на похиле крило
    O = spline([(.660, .925), (.660, 1.10), (.662, 1.262), (.70, 1.285), (.80, 1.284), (.91, 1.262), (1.01, 1.205), (1.085, 1.11), (1.130, 1.01), (1.148, .925)], 4 if hi else 1); yf = .775
    surf(m, [[(s * p[0], yf, p[1]) for p in O], [(s * (.88 + (p[0] - .88) * .5), yf, 1.06 + (p[1] - 1.06) * .5) for p in O], [(s * .88, yf, 1.06) for p in O]], Z.cab_uv, lambda p: (0, 1, 0))
    B = [(s * (p[0] + .012), min(float(slope_y(p[1])) - .02, yf - .002), p[1] + .010) for p in O]; surf(m, [[(s * p[0], yf, p[1]) for p in O], [((s * p[0] + b[0]) / 2 + s * .008, (yf + b[1]) / 2, (p[1] + b[2]) / 2 + .008) for p, b in zip(O, B)], B], Z.cab_uv, lambda p: (p[0] - s * .85, .1, p[2] - 1.05))
    n = 28 if hi else 8; xc, zc = s * .896, 1.112; f = Z.flat; T = lambda x, z, d: (lambda p, q, c: Z.uv('lamp' if d > .15 else 'lamp_a', (p[0] - x) / d + .5, (p[2] - z) / d + .5))
    Z.revolve(m, [(.118, -.004), (.116, .030), (.108, .042), (.098, .044), (.093, .034)], (xc, yf, zc), (0, 1, 0), Z.cab_uv, n, caps=False); Z.revolve(m, [(.094, .034), (.076, .050), (.042, .060), (0, .064)], (xc, yf, zc), (0, 1, 0), T(xc, zc, .19), n, caps=False)
    xg, zg = s * 1.050, 1.050; Z.revolve(m, [(.050, -.01), (.050, .030), (.044, .034)], (xg, yf - .01, zg), (0, 1, 0), f('black'), n, caps=False); Z.revolve(m, [(.044, .032), (.041, .056), (.030, .066), (0, .068)], (xg, yf - .01, zg), (0, 1, 0), T(xg, zg, .1), n, caps=False)
    if hi:                                                                                  # захисна решітка: смуга по контуру, прутки
        y1 = .905; E_ = [np.array((s * p[0], y1, p[1])) for p in O]; [Z.tube(m, a, b, .0075, 'cabpaint', 6, caps=False) for a, b in zip(E_, E_[1:] + E_[:1])]
        top = lambda x: float(ip(x, O[8:, 0], O[8:, 1])); side = lambda z: float(ip(-z, -O[12:, 1], O[12:, 0]))
        for z in (1.045, 1.165): R = [(s * .66, y1 + .004, z), (s * side(z), y1 + .004, z), (s * side(z), yf - .02, z)]; [Z.tube(m, a, b, .0050, 'cabpaint', 5) for a, b in zip(R, R[1:])]; Z.tube(m, (s * .66, y1, z), (s * .66, yf, z), .005, 'cabpaint', 5)
        for x in (.80, .93, 1.05): Z.tube(m, (s * x, y1 + .007, .925), (s * x, y1 + .007, top(x)), .0050, 'cabpaint', 5); Z.tube(m, (s * x, y1, .925), (s * x, yf, .925), .005, 'cabpaint', 5)
    Z.revolve(m, [(.040, -.02), (.042, .010), (.034, .016)], (s * 1.105, .255, 1.312), (0, 0, 1), f('black'), 16 if hi else 6, caps=False, face='out'); Z.revolve(m, [(.034, .012), (.030, .040), (.018, .050), (0, .052)], (s * 1.105, .255, 1.312), (0, 0, 1), f('amber'), 16 if hi else 6, caps=False, face='out')


def bumper(m, hi):
    P = spline([(-1.215, .925), (-1.19, .985), (-1.10, 1.050), (-.92, 1.100), (-.65, 1.138), (-.33, 1.157), (0, 1.162), (.33, 1.157), (.65, 1.138), (.92, 1.100), (1.10, 1.050), (1.19, .985), (1.215, .925)], 3 if hi else 1)
    S = [(-.012, .842), (0, .838), (.010, .828), (.010, .806), (-.004, .786), (-.006, .72), (-.004, .660), (.012, .634), (.012, .612), (.0, .602), (-.05, .600)]; S = S if hi else S[1::3]; c = lambda p: (p[0] * .25, 1, (p[2] - .72) * 3)
    u = lambda p, n, q: Z.uv('bumper' if 'bumper' in Z.REG else 'chassis', (p[0] + 1.25) / 2.5, (p[2] - .59) / .27); G = [[(x, y + d, z) for d, z in S] for x, y in P]; surf(m, G, u, c)
    surf(m, np.array(G) - (0, .010, 0), Z.flat('black'), lambda p: -np.array(c(p)))
    R = [[(x, y - .012, .842), (x * .995, y - .06, .852), (x * .985, min(y - .10, .83), .905), (x * .985, .79, .912)] for x, y in P]; surf(m, R, Z.flat('chassis'), lambda p: (0, 0, 1)); surf(m, np.array(R) - (0, 0, .006), Z.flat('black'), lambda p: (0, 0, -1))
    for s in (-1, 1):
        Z.boxr(m, s * .43 - .042, s * .43 + .042, .55, 1.14, .70, .83, 'chassis', .006)
        if not hi: continue
        t = np.linspace(-1.2, 2.5, 11); H = [np.array((s * .47, 1.015 + .055 * math.cos(a), .945 + .055 * math.sin(a))) for a in t]; H = [np.array((s * .47, .93, .87))] + H; [Z.tube(m, a, b, .017, 'chassis', 8) for a, b in zip(H, H[1:])]; Z.boxr(m, s * .47 - .05, s * .47 + .05, .87, 1.03, .868, .884, 'chassis', .003)
        E_ = [np.array(p) for p in ((s * .80, 1.06, .61), (s * .78, 1.05, .46), (s * .98, 1.04, .46), (s * .98, 1.05, .61))]; [Z.tube(m, a, b, .010, 'chassis', 6) for a, b in zip(E_, E_[1:])]      # підніжка під бампером


def place(axf, fn):
    """збирає fn(mesh) у локальних осях кабіни й переносить у машину"""
    t = Z.Mesh(); t.glass = Z.Mesh(); old, cu = Z.AXF, Z.cab_uv; o = np.array((0, axf + DY, DZ)); Z.AXF = 0.; Z.cab_uv = lambda p, n, c: CAB_UV(np.asarray(p) + o, n, np.asarray(c) + o)
    try: fn(t)
    finally: Z.AXF, Z.cab_uv = old, cu
    mv = lambda M: [tuple((np.asarray(p) + o, n, u) for p, n, u in q) for q in M.tris]; return mv(t), mv(t.glass)


CAB_UV = None


def front(m, seg, axf, uvf):
    global CAB_UV
    CAB_UV = uvf; hi = seg > 12; old, Z.LOW = Z.LOW, not hi

    def f(t):
        hood(t, hi); bumper(t, hi)
        for s in (-1, 1): fascia(t, s, hi); fender(t, s, hi)
        Z.cap(t, [np.array(p) for p in ((-.68, .80, .90), (-.68, -.30, .90), (.68, -.30, .90), (.68, .80, .90))], (0, 0, -1), Z.flat('black'))
    a, g = place(axf, f); m.tris += a; Z.LOW = old


def cab(m, seg, axf, uvf, ext=0.):
    """ext > 0 - подовжена кабіна з другим рядом (АЦ-40)"""
    global CAB_UV
    CAB_UV = uvf; hi = seg > 12; old, Z.LOW = Z.LOW, not hi; K.EXT = ext

    def f(t):
        K.shell(t, hi); K.roof(t, hi); K.details(t, hi, nose=False); K.interior(t, hi); a = K.ring(1.812, 1)[0]; b = K.ring(2.222, 1)[0]; Z.tube(t, a + (0, .004, 0), b + (0, .004, 0), .013, 'black', 8)     # стояк посередині лобового скла
    try: a, g = place(axf, f)
    finally: K.EXT = 0.; Z.LOW = old
    m.tris += a; m.glass.tris += g


def disc(m, x, y, zc, s, seg):
    """диск 12.00-20: знімне бортове кільце, утоплений диск із чотирма вікнами, фланець півосі й важіль підкачки"""
    hi = seg > 12; n = 56 if hi else 10; ax = (s, 0, 0); fr = lambda p, q, c: Z.uv('rimtex', (p[1] - y) / .62 + .5, (p[2] - zc) / .62 + .5); P = lambda r, a, t: (x + s * a, y + r * math.cos(t), zc + r * math.sin(t)); rv = lambda prof, k, u=fr, **q: Z.revolve(m, prof, (x, y, zc), ax, u, k if hi else 10, caps=False, **q)
    lip = [(.246, -.10), (.246, .060), (.252, .098), (.262, .104), (.268, .098), (.274, .110), (.288, .122), (.300, .122), (.303, .112)]; rv(lip[:8] if hi else [lip[0], lip[3], lip[7]], n, face='in'); rv([lip[7], lip[8], (.300, .09)], n, face='out')
    R = [.075, .120, .165, .180, .190, .198, .206, .214, .222, .230, .236, .247] if hi else [.07, .19, .247]; t = np.linspace(0, 2 * math.pi, 65 if hi else 11); prof = lambda r: float(ip(r, (.075, .175, .205, .235, .247), (.030, .030, .020, -.005, -.012))); D = []
    for r in R:
        row = []
        for q in t: w = (q + math.pi / 4) % (math.pi / 2) - math.pi / 4; u, v = r * math.sin(w), r * math.cos(w); row.append(-min(.234 - r, v - (.196 + .034 * (u / .070) ** 2)))
        D.append(row)
    surf(m, [[P(r, prof(r), q) for q in t] for r in R], fr, lambda p: ax, np.array(D) if hi else None, (.008, Z.flat('rim')) if hi else None)
    rv([(.205, -.08), (.205, -.02)], 24, Z.flat('black'), face='out'); Z.revolve(m, [(0, -.09), (.26, -.09)], (x, y, zc), ax, Z.flat('black'), n if hi else 10, caps=False, face=1); Z.revolve(m, [(0, -.10), (.30, -.10)], (x, y, zc), ax, Z.flat('black'), n if hi else 10, caps=False, face=-1)
    rv([(.100, .02), (.098, .060), (.086, .066), (.084, .088), (.078, .094)], 28, face='out'); rv([(.078, .094), (0, .094)], 28, face=1); rv([(.046, .094), (.044, .118), (.034, .130), (.016, .136), (0, .136)], 20, face='out')
    if not hi: return
    for k, r, a, w, h, t0 in ((8, .1375, .030, .021, .024, math.pi / 8), (10, .068, .094, .0095, .012, 0)):
        for i in range(k): c = np.array(P(r, a, t0 + 2 * math.pi * i / k)); e = np.array(ax, float); Z.tube(m, c, c + e * h, w, 'rim', 6); Z.tube(m, c + e * h, c + e * (h + .010), w * .5, 'steel', 6)
    q = 2.75; H = [np.array(P(r, a, q)) for r, a in ((0, .120), (.10, .124), (.17, .122), (.225, .112))]                                                    # важіль підкачки: від ступиці до крана на ободі
    for a, b, r in zip(H, H[1:], (.026, .021, .017)): Z.tube(m, a, b, r, 'rim', 10)
    c = np.array(P(.236, .108, q)); Z.boxr(m, c[0] - .018, c[0] + .018, c[1] - .020, c[1] + .020, c[2] - .024, c[2] + .024, 'rim', .005); Z.tube(m, c, np.array(P(.262, .085, q)), .008, 'black', 6)
