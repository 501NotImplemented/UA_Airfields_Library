"""Пожежна автоцистерна АЦ-40(131) модель 137 на шасі ЗІЛ-131.

Джерела: креслення ZIL-131 AC-40 (131) Model 137, 1970 (getoutlines.com/blueprints/22141: вид збоку, спереду, ззаду і згори, розміри
3350 + 1250 мм і масштабна лінійка); вигляд за фото Wikimedia Commons: Fire_engine_ZIL-131_2009_G1.jpg (Вінниця),
ZiL-131_fire_engine,_05.07.2017.jpg (Чорнобиль), ZIL_131_fire_engine_pic1.JPG і pic2.JPG (хакі, передок і зад), фото ззаду з Котласа.
Припущення: підвіска й трансмісія спрощені, дрібне спорядження на даху узагальнене, без номерів, написів і емблем.
ac40_red - червона з білими смугами й передніми дверима, ac40_khaki - уся хакі, як на складах і військових аеродромах.
Осі: x праворуч, y уперед, z вгору; y = 0 на задній стінці, драбини звисають до y = -0.3.
Запуск: python make_ac40.py [тека виводу]"""
import math

import numpy as np

import make_apa5d as A
from library_paths import object_path
from xpobj import Mesh, write_obj8

Z = A.Z
uv, grid, cap, rext, revolve, tube, boxr, flat, rounded, offset, sweep, side_grid, flipped = (
    Z.uv, Z.grid, Z.cap, Z.rext, Z.revolve, Z.tube, Z.boxr, Z.flat, Z.rounded, Z.offset, Z.sweep, Z.side_grid, Z.flipped)
quad = A.quad
A.R, A.HW, A.AXF, A.AXM, A.AXR, A.TR = .57, .17, 5.95, 2.60, 1.35, .905                     # шини 12.00-20, осі, півколія: колесо й бруд у make_apa5d беруть звідси
R, AXF, AXM, AXR, TR = A.R, A.AXF, A.AXM, A.AXR, A.TR
for i_, n_ in enumerate(('blue', 'plate')): A.REG[n_] = (1408 + (4 + i_) * 64, 320 + 2 * 64, 64, 64)
CAB0 = 3.3                                                                                  # початок проєкції кабіни вздовж машини
YR, ZR = (-.1, 3.5), (.6, 2.4)                                                              # межі проєкції борту кузова
Z.ZBR = (1.84,)                                                                             # злам боковин кабіни


def cab_w(z): return float(np.interp(z, [.9, 1.84, 2.52], [.97, .97, .86]))                 # боковини кабіни завалені вище підвіконня
Z.cab_w = cab_w


def soft(y, w, ys, vs):
    """ламана з кресленика, згладжена ковзним середнім завширшки w"""
    return float(np.mean(np.interp(y + np.linspace(-w / 2, w / 2, 11), ys, vs)))


def hood_top(y): return float(soft(y, .16, [5.45, 5.67, 6.11, 6.47, 6.66, 6.76, 6.80], [1.935, 1.93, 1.915, 1.88, 1.825, 1.75, 1.68]))
def hood_w(y): return float(soft(y, .10, [5.45, 6.47, 6.74, 6.80], [.93, .68, .635, .60]))
def fen_top(y): return float(soft(y, .12, [5.26, 5.32, 5.70, 5.78, 6.32, 6.55, 6.74], [.74, .97, 1.43, 1.46, 1.46, 1.43, 1.38]))
def fen_bot(y): return float(soft(y, .12, [5.26, 5.30, 5.68, 5.76, 6.28, 6.36, 6.52, 6.74], [.70, .80, 1.30, 1.34, 1.34, 1.31, 1.10, 1.03]))
def body_w(z): return float(np.interp(z, [.7, 1.35, 1.84, 2.20], [1.10, 1.10, 1.075, 1.00]))


# ---------------------------------------------------------------- проєкції UV
def cab_uv(p, n, c):
    a = np.abs(n)
    if a[2] > max(a[0], a[1]) and n[2] > 0: return uv('cabtop', (p[0] + 1.25) / 2.5, (p[1] - CAB0) / 3.6)
    if a[0] >= a[1]: return uv('cab', (p[1] - CAB0) / 3.6, p[2] / 2.9)
    return uv('cabfront', (p[0] + 1.25) / 2.5, p[2] / 2.9)


def body_uv(p, n, c):
    a = np.abs(n); u = (p[1] - YR[0]) / (YR[1] - YR[0]); v = (p[2] - ZR[0]) / (ZR[1] - ZR[0])
    if a[2] > max(a[0], a[1]): return uv('bodytop', (p[0] + 1.25) / 2.5, u) if n[2] > 0 else uv('chassis', .5, .5)
    if a[1] > a[0]: return uv('crear', (p[0] + 1.25) / 2.5, v) if n[1] < 0 else uv('bodyend', (1.25 - p[0]) / 2.5, v)
    return uv('body', u if n[0] < 0 else 1 - u, v)


def lamp_uv(name, xc, zc, d): return lambda p, n, c: uv(name, (p[0] - xc) / d + .5, (p[2] - zc) / d + .5)


# ---------------------------------------------------------------- передок
def hood_sec(y):
    """половина перерізу капота (x, z) від осі назовні: вигнута кришка, плече, відбортовка, пряма боковина до крила"""
    ht, w = hood_top(y), hood_w(y); h = ht - 1.60
    KF = np.array([(0, 1), (.35, .985), (.65, .93), (.84, .78), (.94, .52), (.985, .22), (1.0, 0)]); t = np.linspace(0, 6, 7 if Z.LOW else 19)
    q = [(soft(a, .0 if a in (0, 6) else 1.0, range(7), KF[:, 0]), soft(a, .0 if a in (0, 6) else 1.0, range(7), KF[:, 1])) for a in t]
    return [(w * k, 1.60 + h * f) for k, f in q] + [(w - .012, 1.595), (w - .012, 1.36)]


def hood_x(y, z):
    s = hood_sec(y)[:-2][::-1]; return float(np.interp(z, [q for x, q in s], [x for x, q in s]))


def both(half): return [(-x, z) for x, z in reversed(half) if x > 0] + half


def front(m, seg):
    hi = seg > 12
    ys = list(np.linspace(5.45, 6.45, 9)) + list(np.linspace(6.50, 6.80, 11)) if hi else [5.45, 5.95, 6.47, 6.66, 6.76, 6.80]
    A.liner_grid(m, [[np.array([x, y, z]) for x, z in both(hood_sec(y))] for y in ys], lambda p: np.array([0, p[1], 1.2]), cab_uv)
    w = hood_w(6.80)
    cap(m, [np.array([x, 6.80, z]) for x, z in both(hood_sec(6.80)[:-2] + [(w, 1.055)])], (0, 1, 0), cab_uv)   # лицева панель
    for s in (-1, 1):
        grid(m, [[np.array([s * (hood_w(y) - .012 * (y < 6.79)), y, z]) for z in (1.055, 1.36)] for y in np.linspace(6.36, 6.80, 5)], cab_uv,
             nfix=lambda p, n, s=s: n if n[0] * s > 0 else -n)
        grid(m, [[np.array([s * (hood_w(y) - .012), y, z]) for z in (max(min(fen_top(y) - .04, 1.36), .97), 1.37)] for y in np.linspace(5.40, 5.80, 9)], cab_uv,
             nfix=lambda p, n, s=s: n if n[0] * s > 0 else -n)                                # щока між кабіною, капотом і крилом
        quad(m, [(s * .60, y, z) for y, z in ((5.40, 1.50), (6.40, 1.50), (6.40, .90), (5.40, .90))], 'black')   # бризковик моторного відсіку
    cap(m, [np.array(p) for p in ((-.6, 6.8, 1.056), (.6, 6.8, 1.056), (.6, 5.5, 1.056), (-.6, 5.5, 1.056))], (0, 0, -1), flat('black'))
    # крила: плаский верх зі скосами до носа й підніжки
    fy = list(np.linspace(6.74, 5.26, 34)) if hi else [6.74, 6.55, 6.32, 5.74, 5.5, 5.32, 5.26]
    def sec(y, s):
        t, b = fen_top(y), fen_bot(y); xi = min(hood_w(y) - .03, .88) if y > 5.47 else .90
        return [(s * x, max(z, b)) for x, z in ((xi, t), (.98, t), (1.07, t - .008), (1.115, t - .035), (1.13, t - .08), (1.13, b))]
    for s in (-1, 1):
        A.liner_grid(m, [[np.array([x, y, z]) for x, z in sec(y, s)] for y in fy], lambda p, s=s: np.array([s * .85, p[1], .75]), cab_uv)
        cap(m, [np.array([x, 6.74, z]) for x, z in sec(6.74, s)] + [np.array([s * .60, 6.74, 1.03])], (0, 1, 0), cab_uv)
        sweep(m, [(s * 1.13, y, fen_bot(y)) for y in fy], [(-.012, -.012), (.012, -.012), (.012, .012), (-.012, .012)], flat('cabpaint'), closed=True)   # закраїна арки
        xc, zc = s * .83, 1.225; sg = 22 if hi else 8                                       # фара й підфарник
        revolve(m, [(.125, -.004), (.122, .02), (.115, .035)], (xc, 6.742, zc), (0, 1, 0), cab_uv, sg, caps=False)
        revolve(m, [(.115, .035), (.112, .045), (.102, .05), (.095, .046)], (xc, 6.742, zc), (0, 1, 0), flat('chrome'), sg, caps=False)
        revolve(m, [(.095, .046), (.07, .058), (.0, .064)], (xc, 6.742, zc), (0, 1, 0), lamp_uv('lamp', xc, zc, .19), sg, caps=False)
        xg = s * 1.02
        revolve(m, [(.05, -.004), (.048, .03), (.03, .04), (.0, .043)], (xg, 6.742, 1.14), (0, 1, 0), lamp_uv('lamp_a', xg, 1.14, .1), 12 if hi else 6, caps=False)
        if hi:                                                                              # захисна ґратка фар
            P = [(s * x, 6.84, z) for x, z in ((.64, 1.07), (1.09, 1.07), (1.09, 1.26), (1.00, 1.36), (.64, 1.37))]
            for k in range(5): tube(m, P[k], P[(k + 1) % 5], .007, 'cabpaint', 5, caps=False)
            for x, z1 in ((.76, 1.37), (.89, 1.365)): tube(m, (s * x, 6.84, 1.07), (s * x, 6.84, z1), .006, 'cabpaint', 4, caps=False)
            for z in (1.17, 1.27): tube(m, (s * .64, 6.84, z), (s * 1.085, 6.84, z), .006, 'cabpaint', 4, caps=False)
            for x, z in ((.64, 1.08), (.64, 1.36), (1.08, 1.08), (1.03, 1.32)): tube(m, (s * x, 6.73, z), (s * x, 6.84, z), .006, 'cabpaint', 4)
        for k in range(4 if hi else 0):                                                     # зябра на плечі капота
            z = 1.69 + k * .032; tube(m, (s * hood_x(5.81 + k * .012, z), 5.81 + k * .012, z), (s * hood_x(6.05, z), 6.05, z), .009, 'dark', 6)
    # решітка: дві рельєфні панелі по п'ять прорізів і нижня щілина
    for s in (-1, 1):
        rext(m, rounded([(s * .035, 1.085), (s * .575, 1.085), (s * .575, 1.555), (s * .035, 1.555)], .04, 3 if hi else 1), 6.795, 6.818, .008, cab_uv, 'y', 1)
        for k in range(5):
            x = s * (.10 + k * .102); boxr(m, x - .030, x + .030, 6.81, 6.8215, 1.245, 1.515, 'black', .022)
            if hi:
                for x_ in (x - .033, x + .033): tube(m, (x_, 6.819, 1.262), (x_, 6.819, 1.498), .006, 'cabpaint', 5)   # відбортовка прорізу
        boxr(m, s * .065, s * .54, 6.81, 6.8215, 1.135, 1.195, 'black', .02)
    # бампер: вигнутий у плані швелер, гаки, рама
    path = [(-1.14, 6.83), (-1.05, 6.91), (-.85, 6.965), (-.5, 7.005), (0, 7.02), (.5, 7.005), (.85, 6.965), (1.05, 6.91), (1.14, 6.83)]
    G = [[np.array([x, y + dy, z]) for dy, z in ((-.13, 1.01), (-.01, 1.01), (.01, .995), (.01, .82), (-.01, .805), (-.13, .805))] for x, y in path]
    grid(m, G, lambda p, n, c: uv('bumper', (p[0] + 1.14) / 2.28, (p[2] - .80) / .22), nfix=lambda p, n: n if np.dot(n, p - np.array([p[0] * .9, 6.80, .9])) >= 0 else -n)
    for row, sx in ((G[0], -1), (G[-1], 1)): cap(m, row, (sx, 0, 0), flat('chassis'))
    cap(m, [np.array(p) for p in ((-1.14, 6.70, .805), (-1.14, 6.70, 1.01), (1.14, 6.70, 1.01), (1.14, 6.70, .805))], (0, -1, 0), flat('chassis'))
    boxr(m, -.60, .60, 6.70, 6.95, .985, 1.005, 'chassis', .004)
    for s in (-1, 1):
        boxr(m, s * .42 - .04, s * .42 + .04, 6.60, 6.92, .83, .98, 'chassis', .006)
        hook = [(s * .44, 6.93, 1.01), (s * .44, 6.95, 1.07), (s * .44, 7.00, 1.10), (s * .44, 7.05, 1.07), (s * .44, 7.045, 1.03)]
        for a, b in zip(hook, hook[1:]) if hi else (): tube(m, a, b, .018, 'chassis', 8)


# ---------------------------------------------------------------- кабіна на два ряди
def cab_prof(yr): return [(yr, .97), (5.33, .97), (5.47, 1.60), (5.47, 1.84), (5.29, 2.36), (5.22, 2.46), (4.95, 2.52), (yr + .12, 2.52), (yr, 2.43)]


def cab(m, seg, crew=True):
    """crew=False - звичайна однорядна кабіна ЗІЛ-131 (make_atz), без обладнання на даху"""
    yr = 3.33 if crew else 4.26; sy = 0 if crew else .08
    hi = seg > 12; nr = 3 if hi else 1; r = .07; W_ = cab_w(1)
    P0 = [np.asarray(p, float) for p in rounded(cab_prof(yr), .05, 2)]; prof = []; zb = Z.ZBR[0]
    for a, b in zip(P0, P0[1:] + P0[:1]):
        prof.append(a)
        if min(a[1], b[1]) + 1e-6 < zb < max(a[1], b[1]) - 1e-6: prof.append(a + (b - a) * (zb - a[1]) / (b[1] - a[1]))
    mid = lambda j: (prof[j] + prof[(j + 1) % len(prof)]) / 2
    ws = [j for j in range(len(prof)) if 5.30 < mid(j)[0] < 5.46 and 1.95 < mid(j)[1] < 2.25]
    S = lambda p: np.array([p[0] * cab_w(p[2]) / W_, p[1], p[2]])
    hole = lambda i, j: i == nr and j in ws
    def inner(p): cc = np.array([0, min(max(p[1], yr + .57 if crew else 4.7), 4.9), 1.7]); return p + (cc - p) / np.linalg.norm(cc - p) * .015
    for uvf, inward in ((cab_uv, False), (flat('interior'), True)):
        cm = Mesh(); G = rext(cm, prof, -W_, W_, r, uvf, 'x', nr, caps=False, skip=hole); cm = flipped(cm) if inward else cm
        sh = (lambda p: inner(S(p))) if inward else S
        for t in cm.tris: m.tris.append(tuple((sh(np.asarray(p)), nn, u) for p, nn, u in t))
    ring = offset(prof, r); YB = 4.39                                                       # боковина з двома вікнами: ділимо по стояку між дверима
    def part(keep):
        out = []
        for k in range(len(ring)):
            a, b = np.asarray(ring[k], float), np.asarray(ring[(k + 1) % len(ring)], float)
            if keep(a[0]): out.append(a)
            if (a[0] - YB) * (b[0] - YB) < 0: out.append(a + (b - a) * (YB - a[0]) / (b[0] - a[0]))
        return out
    wins = (rounded([(5.11, 1.90), (4.565, 1.90), (4.565, 2.31), (5.11, 2.31)], .06, 3 if hi else 1), rounded([(4.19, 1.90), (3.50, 1.90), (3.50, 2.29), (4.19, 2.29)], .09, 3 if hi else 1))
    for s in (-1, 1):
        for poly, win in ((part(lambda y: y > YB), wins[0]), (part(lambda y: y < YB), wins[1])) if crew else ((ring, wins[0]),):
            side_grid(m, poly, s, 0, cab_uv, hi, hole=win); side_grid(m, poly, s, -.015, flat('interior'), hi, hole=win, inward=True)
            side_grid(m.glass, win, s, -.012, flat('glass'), hi)
            for k in range(len(win)):
                (y0, z0), (y1, z1) = win[k], win[(k + 1) % len(win)]
                tube(m, (s * (cab_w(z0) - .004), y0, z0), (s * (cab_w(z1) - .004), y1, z1), .012, 'black', 4, caps=False)
        tube(m, (s * (cab_w(1.9) - .006), 4.93, 1.90), (s * (cab_w(2.31) - .006), 4.93, 2.31), .009, 'black', 4, caps=False)   # стояк кватирки
    # лобове скло з середнім стояком і козирок
    js = ws + [ws[-1] + 1]; g_ = lambda i, j: S(np.asarray(G[i][j % len(prof)], float))
    c = [g_(nr, js[0]), g_(nr + 1, js[0]), g_(nr, js[-1]), g_(nr + 1, js[-1])]
    nrm = np.cross(c[1] - c[0], c[2] - c[0]); nrm /= np.linalg.norm(nrm); nrm = nrm if nrm[1] > 0 else -nrm
    grid(m.glass, [[g_(nr, j) + (g_(nr + 1, j) - g_(nr, j)) * t - nrm * .012 for t in np.linspace(0, 1, 9 if hi else 3)] for j in js], flat('glass'),
         nfix=lambda p, n: n if n[1] > 0 else -n)
    tube(m, (c[0] + c[1]) / 2 - nrm * .004, (c[2] + c[3]) / 2 - nrm * .004, .016, 'black', 6)
    for a, b in ((c[0], c[1]), (c[2], c[3]), (c[0], c[2]), (c[1], c[3])): tube(m, a - nrm * .006, b - nrm * .006, .013, 'black', 4, caps=False)
    rext(m, rounded([(5.18, 2.435), (5.38, 2.405), (5.39, 2.425), (5.19, 2.48)], .008, 1), -.84, .84, .004, cab_uv, 'x', 1)
    for s in (-1, 1): tube(m, (s * .42 + .1, 5.47, 1.91), (s * .42 - .18, 5.40, 2.06), .007, 'black', 4)   # двірники
    # салон: щиток, кермо, сидіння водія й пасажира, задня лава
    boxr(m, -.88, .88, 5.12, 5.42, 1.58, 1.80, 'interior', .03)
    rext(m, [(5.115, 1.61), (5.115, 1.77), (5.11, 1.77), (5.11, 1.61)], -.85, .15, 0, lambda p, n, c_: uv('dash', p[0] + .85, (p[2] - 1.61) / .16), 'x', 0)
    wc = np.array([-.46, 4.86, 1.76]); ax = np.array([0, .5, -.866]); revolve(m, [(.21, -.012), (.23, 0), (.21, .012), (.19, 0)], wc, ax, flat('black'), 18 if hi else 6, caps=False)
    e1 = np.array([1., 0, 0]); e2 = np.cross(ax, e1)
    for k in range(3 if hi else 0):
        a = 2 * math.pi * (k / 3 + .25); tube(m, wc, wc + (e1 * math.cos(a) + e2 * math.sin(a)) * .20, .01, 'black', 4)
    tube(m, wc, wc + ax * .5, .025, 'black', 6)
    for x, w in ((-.46, .25), (.42, .36)): boxr(m, x - w, x + w, 4.36 + sy, 4.80 + sy, 1.12, 1.30, 'seat', .04); boxr(m, x - w, x + w, 4.26 + sy, 4.38 + sy, 1.28, 1.92, 'seat', .04)
    if crew: boxr(m, -.86, .86, 3.46, 3.92, 1.12, 1.30, 'seat', .04); boxr(m, -.86, .86, 3.38, 3.50, 1.28, 1.95, 'seat', .04)
    else: boxr(m, -.45, .45, yr - .012, yr + .01, 1.92, 2.28, 'black', .01); boxr(m, -.42, .42, yr - .018, yr, 1.95, 2.25, 'dark', .004)   # заднє віконце
    boxr(m, -.92, .92, yr + .07, 5.28, .985, 1.0, 'interior', .003)
    # двері: шви по кожній стулці, ручки, петлі, дзеркала, підніжки
    for s in (-1, 1):
        for y0, y1, z1 in ((4.51, 5.285, 2.36), (3.43, 4.27, 2.355))[:2 if crew else 1]:
            for y in (y0, y1):
                for za, zb in ((1.02, 1.84), (1.84, z1)): tube(m, (s * (cab_w(za) + .001), y, za), (s * (cab_w(zb) + .001), y, zb), .006, 'dark', 4, caps=False)
            for z in (1.02, z1): tube(m, (s * (cab_w(z) + .001), y0, z), (s * (cab_w(z) + .001), y1, z), .006, 'dark', 4, caps=False)
            boxr(m, s * W_, s * (W_ + .035), y0 + .04, y0 + .17, 1.755, 1.78, 'chrome', .008)
            for z in (1.22, 1.74): boxr(m, s * (W_ - .005), s * (W_ + .022), y1 - .02, y1 + .03, z - .045, z + .045, 'cabpaint', .008)
        if crew: tube(m, (s * .95, 3.385, 1.92), (s * .93, 3.385, 2.18), .010, 'chrome', 5)             # поручень
        boxr(m, s * .80, s * 1.09, 4.53, 5.25, .74, .97, 'chassis', .015)                      # передня підніжка-ящик
        for k in range(5 if hi else 0): boxr(m, s * 1.085, s * 1.10, 4.62 + k * .135, 4.66 + k * .135, .77, .94, 'chassis', .004)
        if crew:
            boxr(m, s * .80, s * 1.12, 3.24, 4.51, .92, .955, 'plate', .006); boxr(m, s * 1.085, s * 1.12, 3.24, 4.51, .75, .93, 'chassis', .006)   # задня підніжка
            for z in (.80, .87) if hi else (): boxr(m, s * 1.115, s * 1.13, 3.30, 4.45, z - .012, z + .012, 'chassis', .005)
            for y in (3.50, 4.30): boxr(m, s * .42, s * 1.09, y - .03, y + .03, .83, .925, 'chassis', .006)   # кронштейни підніжок
        boxr(m, s * .42, s * .82, 4.86, 4.92, .83, .92, 'chassis', .006)
        q = (s * 1.33, 5.52, 1.96)
        for a, b in (((s * .97, 5.36, 1.66), q), ((s * .95, 5.36, 1.98), q), (q, (s * 1.33, 5.52, 2.22))): tube(m, a, b, .012, 'black', 6)
        boxr(m, s * 1.26, s * 1.40, 5.50, 5.53, 1.98, 2.24, 'black', .02); boxr(m, s * 1.272, s * 1.388, 5.492, 5.501, 1.995, 2.225, 'chrome', .003)
    # прожектор на лівому стояку, сині маячки, люк і лафетний ствол на даху
    sg = 24 if hi else 6
    tube(m, (-.95, 5.42, 1.86), (-1.04, 5.50, 2.10), .012, 'black', 6)
    revolve(m, [(.0, -.09), (.05, -.08), (.085, -.02), (.09, .02), (.08, .03)], (-1.04, 5.52, 2.14), (0, 1, 0), flat('cabpaint'), sg, caps=False)
    revolve(m, [(.08, .03), (.05, .038), (.0, .04)], (-1.04, 5.52, 2.14), (0, 1, 0), lamp_uv('lamp', -1.04, 2.14, .16), sg, caps=False)
    if not crew: return
    for s in (-1, 1):
        revolve(m, [(.085, .0), (.085, .03), (.07, .035)], (s * .66, 4.95, 2.505), (0, 0, 1), flat('black'), sg, caps=False)
        revolve(m, [(.068, .03), (.068, .13), (.055, .165), (.03, .18), (.0, .184)], (s * .66, 4.95, 2.505), (0, 0, 1), flat('blue'), sg, caps=False)
    revolve(m, [(.28, .0), (.28, .035), (.25, .05), (.0, .055)], (0, 4.02, 2.515), (0, 0, 1), flat('cabpaint'), 24 if hi else 8, caps=False)
    y0, z0 = 4.80, 2.51
    revolve(m, [(.13, .0), (.13, .02), (.06, .03), (.055, .18), (.075, .19), (.075, .23), (.05, .24), (.05, .26)], (0, y0, z0), (0, 0, 1), flat('cabpaint'), sg, caps=False, face='out')
    for s in (-1, 1): boxr(m, s * .055, s * .085, y0 - .06, y0 + .06, z0 + .19, z0 + .34, 'cabpaint', .01); tube(m, (s * .04, y0 - .08, z0 + .30), (s * .20, y0 - .36, z0 + .38), .012, 'black', 6)
    revolve(m, [(.0, -.14), (.05, -.13), (.055, .12), (.042, .18), (.032, .85), (.044, .88), (.044, .96), (.030, 1.14), (.018, 1.14)], (0, y0, z0 + .27), (0, 1, 0), flat('cabpaint'), sg, caps=False, face='out')
    revolve(m, [(.032, 1.135), (.034, 1.20), (.022, 1.22), (.0, 1.20)], (0, y0, z0 + .27), (0, 1, 0), flat('chrome'), 12 if hi else 6, caps=False)
    pipe = [(.05, y0, z0 + .04), (.24, 4.66, z0 + .04), (.275, 4.50, z0 + .04), (.275, 3.42, z0 + .04), (.275, 3.30, 2.49), (.275, 3.22, 2.36), (.275, 3.18, 2.19)]   # водогін до ствола
    for a, b in zip(pipe, pipe[1:]): tube(m, a, b, .030, 'cabpaint', 14 if hi else 4)


# ---------------------------------------------------------------- кузов із цистерною і насосним відсіком
def plate(m, s, y0, y1, zs, d):
    """стулка відсіку: гнута по зламу борту плита, виступає на d"""
    P = lambda y, z, e: np.array([s * (body_w(z) + e), y, z])
    grid(m, [[P(y, z, d) for z in zs] for y in (y0, y1)], body_uv, nfix=lambda p, n: n if n[0] * s > 0 else -n)
    for a, b in zip(zs, zs[1:]):
        for y, sy in ((y0, -1), (y1, 1)): cap(m, [P(y, a, -.004), P(y, b, -.004), P(y, b, d), P(y, a, d)], (0, sy, 0), flat('cabpaint'))
    for z, sz in ((zs[0], -1), (zs[-1], 1)): cap(m, [P(y0, z, -.004), P(y1, z, -.004), P(y1, z, d), P(y0, z, d)], (0, 0, sz), flat('cabpaint'))


def body(m, seg):
    hi = seg > 12; nr = 2 if hi else 1; sg = 16 if hi else 6; PT = 'cabpaint'
    half = [(1.10, 1.32), (1.10, 1.38), (1.075, 1.84), (1.00, 2.20)]
    rext(m, rounded([(-x, z) for x, z in half] + [(x, z) for x, z in reversed(half)], .03, 2 if hi else 1), .02, 3.27, .05, body_uv, 'y', nr)
    rext(m, [(.02, .76), (.55, .76), (.69, 1.33), (.02, 1.33)], -1.10, 1.10, .03, body_uv, 'x', nr)   # низ насосного відсіку за колесами
    rext(m, [(2.90, 1.33), (3.10, .95), (3.24, .95), (3.24, 1.33)], -1.10, 1.10, .02, body_uv, 'x', 1)   # клин перед візком
    boxr(m, -.64, .64, .60, 3.10, 1.0, 1.33, 'chassis', .01)                                 # днище цистерни й надколісні щитки
    for s in (-1, 1) if hi else ():                                                         # каркас над візком: поздовжні труби, стояки, хомути
        for z in (1.11, 1.25): tube(m, (s * .70, .66, z), (s * .70, 2.98, z), .016, PT, 6)
        for y in (.80, 1.40, 1.975, 2.55, 2.88): boxr(m, s * .64, s * .73, y - .022, y + .022, 1.04, 1.34, PT, .005)
    for y in (.95, 1.98, 3.0): boxr(m, -.80, .80, y - .05, y + .05, 1.00, 1.33, 'chassis', .01)      # поперечки під цистерною
    for s in (-1, 1):
        lip = [(s * 1.10, y, z) for y, z in ((3.11, .95), (2.91, 1.325), (2.86, 1.345), (.74, 1.345), (.69, 1.325), (.545, .76))]
        sweep(m, lip, [(-.018, -.010), (.018, -.010), (.018, .010), (-.018, .010)], flat(PT), closed=True)   # закраїна арки
        for y0, y1 in ((1.86, 3.21), (.12, 1.43)):                                          # стулки відсіків, петлі, ручки
            plate(m, s, y0, y1, (1.40, 1.84, 2.165), .014)
            for y in (y0 + .22, y1 - .22): boxr(m, s * (body_w(2.17) - .01), s * (body_w(2.17) + .025), y - .03, y + .03, 2.14, 2.20, 'chassis', .006)
            yh = (y0 + y1) / 2 - .10; boxr(m, s * body_w(1.46), s * (body_w(1.46) + .045), yh - .08, yh + .08, 1.445, 1.475, 'chrome', .01)
        revolve(m, [(.055, 0), (.055, .02), (.035, .035), (0, .035)], (s * 1.10, .33, 1.0), (s, 0, 0), flat('chrome'), sg, caps=False)   # кришка патрубка
        xr = s * .97                                                                        # поручень уздовж даху, загнутий ззаду
        rail = [(xr, 2.95, 2.19), (xr, 2.95, 2.30), (xr, 2.91, 2.335), (xr, -.04, 2.335), (xr, -.09, 2.29), (xr, -.09, 1.98), (xr, .03, 1.95)]
        for a, b in zip(rail, rail[1:]): tube(m, a, b, .016, PT, 8)
        for y in (2.0, 1.0, .25): tube(m, (xr, y, 2.19), (xr, y, 2.335), .014, PT, 6, caps=False)
        for k in range(5 if hi else 0): boxr(m, s * (.62 + k * .065) - .012, s * (.62 + k * .065) + .012, .15, 3.15, 2.195, 2.212, 'plate', .004)   # ребристий настил
    # задня стінка: підйомні двері з вікном, стійки зі сходинками, ліхтарі, патрубки насоса
    yb = .02
    rext(m, rounded([(-.63, 1.26), (.63, 1.26), (.63, 1.82), (-.63, 1.82)], .03, 2 if hi else 1), yb - .022, yb + .02, .008, body_uv, 'y', 1)
    boxr(m, -.54, .54, yb - .028, yb - .015, 1.385, 1.745, 'black', .05); boxr(m, -.515, .515, yb - .031, yb - .020, 1.41, 1.72, 'dark', .045)
    for s in (-1, 1): boxr(m, s * .42, s * .48, yb - .035, yb + .01, 1.80, 1.86, 'chassis', .006)
    boxr(m, -.10, .06, yb - .05, yb - .02, 1.315, 1.34, 'chrome', .008)
    boxr(m, -.64, .64, yb - .006, yb + .002, 1.885, 1.893, 'dark', .002)
    for s in (-1, 1):
        boxr(m, s * .650 - .004, s * .650 + .004, yb - .005, yb + .002, .80, 2.15, 'dark', .002)   # шов стійки
        for z in (1.97, 1.42, .88):
            boxr(m, s * .73, s * .98, yb - .012, yb + .01, z + .015, z + .075, 'plate', .006); boxr(m, s * .72, s * .99, yb - .13, yb + .01, z - .008, z + .008, 'plate', .004)
            st = [(s * .71, yb, z), (s * .71, yb - .14, z), (s * 1.0, yb - .14, z), (s * 1.0, yb, z)]
            for a, b in zip(st, st[1:]) if hi else (): tube(m, a, b, .012, PT, 6)
        for z, nm in ((1.29, 'red'), (1.14, 'amber')):
            revolve(m, [(.055, -.004), (.055, .02)], (s * .865, yb, z), (0, -1, 0), flat('black'), sg, caps=False)
            revolve(m, [(.055, .02), (.052, .022), (.035, .035), (0, .04)], (s * .865, yb, z), (0, -1, 0), flat(nm), sg, caps=False)
        boxr(m, s * .70, s * 1.10, .50, .52, .42, .80, 'black', .003)                          # бризковик
    revolve(m, [(.125, -.004), (.125, .02), (.10, .03), (.10, .09), (.115, .10), (.115, .13), (.08, .15), (.0, .155)], (-.07, yb, 1.10), (0, -1, 0), flat('steel'), 20 if hi else 8, caps=False)   # кришка всмоктувального патрубка
    for k in range(4 if hi else 0):
        a = math.pi / 4 + k * math.pi / 2; tube(m, (-.07 + .10 * math.cos(a), yb - .115, 1.10 + .10 * math.sin(a)), (-.07 + .145 * math.cos(a), yb - .115, 1.10 + .145 * math.sin(a)), .012, 'steel', 6)
    boxr(m, -.12, .10, yb - .05, yb + .01, .83, .95, 'chassis', .02)
    revolve(m, [(.045, 0), (.045, .06), (.055, .065), (.055, .085), (0, .09)], (.02, yb - .045, .89), (0, -1, 0), flat('steel'), 12 if hi else 6, caps=False)
    # спорядження на даху: рами, два пенали для рукавів, висувна й штурмові драбини, гідроелеватор, сітка
    up = lambda y, z: z + .025 * (y + .2)                                                    # пенали й драбини нахилені: спереду підняті над кабіною
    for y in (3.05, .30):
        for x in (-.66, -.21, .21, .66): boxr(m, x - .02, x + .02, y - .03, y + .03, 2.18, up(y, 2.47), PT, .006)
        boxr(m, -.70, .70, y - .025, y + .025, up(y, 2.44), up(y, 2.48), PT, .006)
    for s in (-1, 1):
        tube(m, (s * .51, -.22, 2.61), (s * .51, 3.75, up(3.75, 2.61)), .13, 'cabpaint', 28 if hi else 6)
        for y in (-.19, .30, 3.05, 3.71) if hi else (): tube(m, (s * .51, y - .02, up(y - .02, 2.61)), (s * .51, y + .02, up(y + .02, 2.61)), .136, 'chassis', 28)
        revolve(m, [(.10, 0), (.10, .012), (0, .016)], (s * .51, -.225, 2.61), (0, -1, 0), flat('steel'), sg, caps=False)
    def ladder(x0, x1, z, ya, yb_):
        for x in (x0, x1): A.obox(m, (x, (ya + yb_) / 2, up((ya + yb_) / 2, z)), (.016, 0, 0), (0, (yb_ - ya) / 2, .0125 * (yb_ - ya)), (0, 0, .035), 'steel')
        st = .34 if hi else 1.02
        for k in range(int((yb_ - ya - .2) / st) + 1): y = ya + .12 + k * st; tube(m, (x0, y, up(y, z)), (x1, y, up(y, z)), .014, 'steel', 6 if hi else 4, caps=False)
    ladder(.33, .69, 2.782, -.30, 3.70); ladder(-.17, .17, 2.517, -.12, 3.60); ladder(-.13, .13, 2.59, -.05, 3.50)
    for y in (3.05, .30):                                                                   # хомути поверх пеналів
        for s in (-1, 1): tube(m, (s * .68, y, up(y, 2.46)), (s * .68, y, up(y, 2.745)), .012, PT, 6, caps=False)
        tube(m, (-.68, y, up(y, 2.745)), (.68, y, up(y, 2.745)), .012, PT, 6)
    revolve(m, [(0, -.52), (.06, -.52), (.06, -.44), (.10, -.34), (.10, .34), (.06, .44), (.06, .52), (0, .52)], (.82, 2.05, 2.315), (0, 1, 0), flat('cabpaint'), sg, caps=False)   # гідроелеватор
    revolve(m, [(0, -.17), (.11, -.17), (.12, -.15), (.12, .10), (.06, .16), (.06, .24), (0, .24)], (-.80, .55, 2.345), (0, 1, 0), flat('steel'), sg, caps=False)
    for x, y in ((-.80, .44), (-.80, .62), (.82, 1.80), (.82, 2.30)): boxr(m, x - .07, x + .07, y - .015, y + .015, 2.18, 2.27, 'chassis', .005)   # всмоктувальна сітка


def chassis(m, seg, tank=True):
    hi = seg > 12
    for s in (-1, 1): boxr(m, s * .42 - .04, s * .42 + .04, .30, 6.70, .80, 1.02, 'chassis', .008)
    for y in (.60, 1.98, 3.3, 4.4, 5.3, 6.55): boxr(m, -.42, .42, y - .04, y + .04, .84, 1.0, 'chassis', .006)
    for y in (AXF, AXM, AXR):
        tube(m, (-TR + .16, y, R), (TR - .16, y, R), .06, 'chassis', 10 if hi else 4)
        revolve(m, [(0, -.19), (.17, -.15), (.215, 0), (.17, .14), (0, .17)], (0, y, R), (0, 1, 0), flat('chassis'), 14 if hi else 4, caps=False)
    for s in (-1, 1):
        for k in range(3):
            boxr(m, s * .42 - .04, s * .42 + .04, AXF - .65 + k * .07, AXF + .65 - k * .07, .77 - k * .035, .80 - k * .035, 'chassis', .004)
            boxr(m, s * .50 - .04, s * .50 + .04, 1.975 - .62 + k * .1, 1.975 + .62 - k * .1, .66 + k * .035, .69 + k * .035, 'chassis', .004)
        boxr(m, s * .42 - .03, s * .50 + .03, AXF - .06, AXF + .06, .60, .72, 'chassis', .006)
        tube(m, (s * .38, 1.975, .74), (s * .60, 1.975, .74), .07, 'chassis', 10 if hi else 4); boxr(m, s * .38, s * .46, 1.88, 2.07, .72, .86, 'chassis', .006)
        boxr(m, s * .42 - .04, s * .42 + .04, .26, .50, .66, .84, 'chassis', .006)
    for a, b in (((0, AXF - .15, R + .04), (0, 4.6, .76)), ((0, 4.2, .76), (0, AXM + .15, R + .04)), ((0, AXM - .15, R + .04), (0, AXR + .15, R + .04))): tube(m, a, b, .04, 'chassis', 8 if hi else 4)
    boxr(m, -.25, .25, 4.18, 4.62, .62, .86, 'chassis', .02)
    if tank: boxr(m, -.96, -.50, 3.55, 4.35, .55, .83, 'chassis', .04)                                # паливний бак
    if tank: tube(m, (.62, 4.35, .66), (.62, 3.45, .66), .085, 'black', 14 if hi else 4); tube(m, (.62, 3.47, .66), (1.02, 3.30, .62), .035, 'black', 8 if hi else 4)
    if tank: boxr(m, .58, .66, 3.88, 3.92, .72, .84, 'chassis', .004); boxr(m, -.42, .70, 3.86, 3.94, .82, .86, 'chassis', .004)
    boxr(m, -.75, .75, .24, .34, .62, .78, 'chassis', .01); tube(m, (0, .24, .70), (0, .06, .70), .035, 'chassis', 8 if hi else 4)   # задня поперечка й гак
    if hi: revolve(m, [(.07, -.02), (.09, 0), (.07, .02), (.05, 0)], (0, .02, .70), (0, 0, 1), flat('chassis'), 12, caps=False)


def build(seg):
    Z.LOW = seg <= 6
    m = Mesh(); m.glass = Mesh()
    for y in (AXF, AXM, AXR):
        for s in (-1, 1): A.wheel(m, s * TR, y, R, s, 32 if seg > 12 else seg)
    chassis(m, seg); front(m, seg); cab(m, seg); body(m, seg)
    g = m.glass; del m.glass; Z.LOW = False; return m, g


# ---------------------------------------------------------------- розмальовки
PAL = {'red': {'cab': (172, 26, 22), 'body': (172, 26, 22), 'rim': (38, 38, 38), 'bumper': (222, 222, 216), 'white': True, 'wear': .45},
       'khaki': {'cab': (86, 94, 62), 'body': (86, 94, 62), 'rim': (64, 70, 52), 'bumper': (44, 46, 40), 'white': False}}


def marks(d, rel, P):
    wh = (222, 222, 216)
    def rect(name, u0, u1, v0, v1, col):
        x, y, w, h = A.REG[name]; d.rectangle([x + u0 * w, y + h - v1 * h, x + u1 * w - 1, y + h - v0 * h - 1], fill=col)
    for n, col in (('bumper', P['bumper']), ('blue', (24, 60, 190)), ('plate', (140, 142, 140))): rect(n, 0, 1, 0, 1, col)
    if P['white']:
        V = lambda z: (z - ZR[0]) / (ZR[1] - ZR[0]); c = lambda y: (y - CAB0) / 3.6
        rect('body', 0, 1, V(1.62), V(1.82), wh)                                            # смуга на стулках борту
        rect('cab', c(4.51), c(5.285), 1.02 / 2.9, 2.36 / 2.9, wh)                           # передні двері
        rect('cab', c(3.33), c(4.27), 1.62 / 2.9, 1.82 / 2.9, wh)                            # смуга на задніх дверях
        for x in (-.20, .06): rect('crear', (x + 1.25) / 2.5, (x + .14 + 1.25) / 2.5, V(1.90), V(2.17), wh)   # дві смуги ззаду
    x, y, w, h = A.REG['plate']                                                             # рифлення «квінтет»
    for i in range(0, w, 8):
        for j in range(0, h, 8): q = 2 if (i + j) // 8 % 2 else -2; d.line([(x + i + 2, y + j + 4 - q), (x + i + 6, y + j + 4 + q)], fill=(176, 178, 176), width=1)


def main():
    for v in PAL: A.textures(v, 'ac40', PAL, marks, YR, ZR, CAB0)
    near, far = build(24), build(6)
    for v in PAL:
        lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 600, near), (600, 4000, far))]
        write_obj8(object_path('vehicles/ac40_%s.obj' % v), lods, '../../textures/ac40_%s.png' % v, '../../textures/ac40_NML.png')
        print('ac40_%s' % v, sum(len(q.tris) for q in near), sum(len(q.tris) for q in far))


if __name__ == '__main__':
    main()
