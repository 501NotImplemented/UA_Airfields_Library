"""Пожежна автоцистерна АЦ-40 на шасі Урал: vehicles/ac40_ural_red і ac40_ural_khaki.

Вигляд - за фото машин АЦ-40(375) з усіх боків (uncle-vova.com, scalemodels.ru; лише перегляд). Шасі, передок і передня кабіна - make_apa5d (за кресленням Урал-4320).
Друга кабіна - зі справжніми дверима Урала (ural_cab.shell), салон за фото АЦ-40(375Д)-Ц1А: бірюзові стінки, перегородка до підвіконня, сидіння на тумбах, труба лафетного ствола, кожух, рукави.
Припущення: розміри сидінь, кожуха й люка в салоні - з фото на око; креслень надбудови немає, розміри виведено з фото за базою шасі (похибка до 7 %); шини й передок від Урал-4320, у 375-го вони майже такі самі.
Номерів, написів і емблем немає. Осі: x праворуч, y вперед, z вгору. Запуск: python make_ural_fire.py [тека виводу]"""
import math

import numpy as np

import cab_glass as CG
import make_apa5d as A
import ural_cab as UC
from library_paths import object_path
from xpobj import Mesh, write_obj8

A.NOSE = '375'                                                                              # передок Урала-375

Z = A.Z; uv, grid, cap, rext, revolve, tube, boxr, flat, rounded, sweep = Z.uv, Z.grid, Z.cap, Z.rext, Z.revolve, Z.tube, Z.boxr, Z.flat, Z.rounded, Z.sweep
V, PT = np.array, 'cabpaint'
for i_, n_ in enumerate(('blue', 'plate')): A.REG[n_] = (1408 + (4 + i_) * 64, 320 + 2 * 64, 64, 64)
A.REG.update(inner=(1408, 512, 512, 256), headliner=(1408, 768, 256, 128), mat=(1664, 768, 256, 128), cushion=(1408, 896, 256, 128), hose=(1664, 896, 256, 128))      # салон другої кабіни
Y0, YB, YC = -.35, 3.08, 4.50                                                              # задок, стик кузова з другою кабіною, стик кабін
WB, ZB, WC, ZC = 1.235, 2.46, .981, 2.732                                                   # півширина й дах кузова, те саме для другої кабіни
YR, ZR = (Y0, 4.6), (.70, 2.80)                                                             # межі проєкції борту


def zbot(y): return float(np.interp(y, [.24, .40, .50, 3.12, 3.22, 3.46, 4.32, 4.50], [.80, 1.28, 1.36, 1.36, 1.28, 1.04, 1.04, 1.25]))
def xside(z, e=0): return float(np.interp(z, [1.95, 2.40], [WB, WB - .065])) - e


def buv(p, n, c):
    a = np.abs(n)
    if a[2] > max(a[0], a[1]): return uv('bodytop', (p[0] + 1.25) / 2.5, (p[1] - Y0) / 4.95) if n[2] > 0 else uv('chassis', .5, .5)
    if a[1] > a[0]: return uv('bodyend', (p[0] + 1.25) / 2.5, (p[2] - ZR[0]) / 2.1)
    return uv('body', (p[1] - YR[0]) / (YR[1] - YR[0]), (p[2] - ZR[0]) / (ZR[1] - ZR[0]))


def half_body(y, e=0.):
    zb = zbot(y); z = [zb, zb + (1.95 - zb) * .5, 1.95, 2.18, 2.36 - e]; P = [(xside(q, e), q) for q in z]; x1 = P[-1][0]
    return P + [(x1 - .012, 2.40 - e), (x1 - .045, 2.437 - e), (x1 - .10, ZB - e), (x1 * .5, ZB + .012 - e), (0, ZB + .015 - e)]


def loft(m, half, ys):
    rows = []
    for y, e in ys: h = half(y, e); rows.append([V([x, y, z]) for x, z in h] + [V([-x, y, z]) for x, z in h[::-1][1:]])
    ctr = lambda p: V([p[0] * .3, p[1], 1.7]); grid(m, rows, buv, nfix=lambda p, n: n if np.dot(n, p - ctr(p)) >= 0 else -n)
    for r, s in ((rows[0], -1), (rows[-1], 1)): cap(m, r, (0, s, 0), buv)
    grid(m, [[V([k * (half(y, e)[0][0] - .021), y, zbot(y) + .006]) for k in (-1, 0, 1)] for y, e in ys], flat('chassis'), nfix=lambda p, n: n if n[2] < 0 else -n)      # днище
    if Z.LOW: return
    for s in (-1, 1):                                                                       # темний зворот боковини по нижньому краю
        grid(m, [[V([s * (half(y, e)[0][0] - .02), y, zbot(y) + d]) for d in (0, .25)] for y, e in ys], flat('black'), nfix=lambda p, n, s=s: n if n[0] * s < 0 else -n)
        grid(m, [[V([s * (half(y, e)[0][0] - d), y, zbot(y)]) for d in (0, .02)] for y, e in ys], flat(PT), nfix=lambda p, n: n if n[2] < 0 else -n)


def door(m, s, y0, y1, z0, z1, d=.012, fx=xside):
    """стулка на борту, що йде за зломом стінки"""
    z = [z0] + [q for q in (1.95, 2.18) if z0 + .02 < q < z1 - .02] + [z1]; P = lambda y, q, e: V([s * (fx(q) + e), y, q]); r = .0 if Z.LOW else .006
    grid(m, [[P(y, q, e) for q in ([z0 + a] + z[1:-1] + [z1 - a])] for y, e, a in ((y0, .0, 0), (y0 + r, d, r), (y1 - r, d, r), (y1, .0, 0))], buv, nfix=lambda p, n: n if n[0] * s > 0 else -n)
    for q, sz, a in ((z0, -1, r), (z1, 1, -r)): cap(m, [P(y0, q, 0), P(y1, q, 0), P(y1 - r, q + a, d), P(y0 + r, q + a, d)], (s * .5, 0, sz * .87), buv)


def handle(m, s, y, z, x):
    """овальна заглиблена ручка з клямкою"""
    if Z.LOW: return
    q = [(x, y + .035 * math.cos(t), z + .065 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 17)]
    for a, b in zip(q, q[1:]): tube(m, (s * a[0], a[1], a[2]), (s * b[0], b[1], b[2]), .009, 'chrome', 6, caps=False)
    boxr(m, *sorted((s * (x - .004), s * (x + .014))), y - .010, y + .010, z - .05, z + .05, 'chrome', .004)


# ---------------------------------------------------------------- друга кабіна
DY = 1.04                                                                                 # її двері - такі самі, як у передньої кабіни, на стільки ближче до задка
YL = lambda Y: A.AXF - DY + Y                                                              # y машини для місця Y на дверях передньої кабіни
SEAM = [(1.139, -.640), (2.02, -.640), (2.1, None), (2.2, None), (2.35, None), (2.48, None), (2.56, None)]; SEAM = [(z, -.640 - .10 * float(UC.smooth((z - 2.02) / .4)) if y is None else y) for z, y in SEAM]      # передній край дверей
YF = lambda z: YL(float(np.interp(z, *zip(*SEAM)))); YR_ = YL(-1.457)                       # передній і задній край прорізу
XC = lambda z: float(UC.side_x(-1.457, z))                                                 # борт: той самий профіль, що й у дверей
OPEN = (-.80, .80, 2.03, 2.50)                                                             # проріз між кабінами над перегородкою


def inuv(p, n, c):
    """салон: проєкція на ділянку inner, 2 м на її ширину"""
    a = np.abs(n); u = (p[1] - 3.0) / 2 if a[0] >= max(a[1], a[2]) else (p[0] + 1) / 2; return uv('inner', u, (p[2] - 1.10) / 1.6 if a[2] < .7 else (p[1] - 3.0) / 1.6)


def key(u): return CG.key_of(KEYS, V(u, float))


class KEYS: W, H, reg = A.W, A.H, A.REG


def cut(Q, planes):
    for o, n in planes:
        if Q is None: return
        Q = CG.side(Q, V(o, float), V(n, float))[0]
    return Q


def doors(m, hi):
    """стулки дверей із моделі передньої кабіни, разом зі склом, кватиркою, завісами й ручкою, поставлені рівно"""
    t = Mesh(); t.glass = Mesh(); UC.place(t, A.AXF, A.cab_uv, hi, lambda q: UC.shell(q, hi)); lim = [((0, YL(-1.457) + DY, 0), (0, -1, 0)), ((0, 0, 1.139), (0, 0, -1)), ((0, 0, 2.548), (0, 0, 1))]; band = list(zip(SEAM, SEAM[1:]))
    for src, dst in ((t, m), (t.glass, m.glass)):
        for tr in src.tris:
            P = V([q[0] for q in tr], float); Yl = P[:, 1] - A.AXF
            if np.abs(P[:, 0]).min() < .70 or Yl.min() > -.62 or Yl.max() < -1.48 or P[:, 2].max() < 1.139: continue
            k_ = key(np.mean([q[2] for q in tr], 0)); whole = k_ in ('cabpaint', 'steel', 'cabfront', 'black') and np.ptp(P, 0).max() < 1.0 and Yl.min() > -1.47 and Yl.max() < -.55     # завіси, ручка, ущільнювачі не ріжуться
            if k_ == 'black' and P[:, 2].max() > 2.50 and np.ptp(P[:, 1]) < .06: tr = [((q[0][0], q[0][1], min(q[0][2], 2.535)), q[1], q[2]) for q in tr]                       # шов дверей кінчається на верхньому краю
            Q0 = V([np.r_[q[0], q[1], q[2]] for q in tr], float); parts = [Q0] if whole else []
            if not whole:
                Q0 = cut(Q0, lim)
                for (z0, y0), (z1, y1) in band if Q0 is not None else (): n = V([0, z1 - z0, -(y1 - y0)]); parts.append(cut(Q0, [((0, 0, z0), (0, 0, -1)), ((0, 0, z1), (0, 0, 1)), ((0, A.AXF + y0, z0), n / np.linalg.norm(n))]))
            for Q in parts:
                if Q is None: continue
                pts = []
                for q in Q:
                    p, n, s = q[:3].copy(), q[3:6].copy(), 1 if q[0] > 0 else -1; Y = p[1] - A.AXF; e = 1e-3; d = (UC.side_x(Y + e, p[2]) - UC.side_x(Y - e, p[2])) / (2 * e); p[0] += s * (XC(p[2]) - UC.side_x(Y, p[2])); p[1] -= DY; n[1] += d * n[0] * s; n /= np.linalg.norm(n) + 1e-12; pts.append((p, n, q[6:8]))
                c = sum(p for p, _, _ in pts) / len(pts); fn = sum(n for _, n, _ in pts); fn = fn / (np.linalg.norm(fn) + 1e-12); f = buv if k_ == 'cab' else inuv if k_ == 'interior' else flat(PT) if k_ == 'cabfront' else None
                for i in range(1, len(pts) - 1): T = (pts[0], pts[i], pts[i + 1]); Z.add_tri(dst, [q[0] for q in T], [q[1] for q in T], [f(q[0], fn, c) if f else tuple(q[2]) for q in T])


def crew(m, hi):
    """стінки навколо дверей, дах, перегородка, салон"""
    S = UC.surf; zs = [1.139, 1.19, 1.31, 1.45, 1.60, 1.80, 1.92, 1.97, 1.988, 2.0, 2.010, 2.020, 2.032, 2.045, 2.1, 2.2, 2.35, 2.48, 2.548] if hi else [1.139, 2.0, 2.1, 2.548]; out = lambda p: (p[0], 0, 0); Q = [YB - .02, 3.12, 3.17, 3.22, 3.34, 3.46, YR_] if hi else [YB - .02, 3.46, YR_]; full = sorted({*Q, 3.7, 3.95, 4.32, YC}) if hi else [YB - .02, 3.46, 4.32, YC]
    x1 = XC(2.548); arc = [(x1 - .110 + .110 * math.cos(a), 2.548 + (ZC - .012 - 2.548) * math.sin(a)) for a in np.radians((0, 15, 32, 50, 70, 90) if hi else (0, 45, 90))] + [(.45, ZC - .004), (0, ZC)]
    for s in (-1, 1):
        S(m, [[(s * XC(z), y, z) for y in Q] for z in zs], buv, out); S(m, [[(s * XC(z), YF(z) + (YC - YF(z)) * k, z) for k in (0, .5, 1)] for z in zs], buv, out)
        S(m, [[(s * XC(z), y, z) for y in full] for z in (1.139, 1.13)], buv, out); S(m, [[(s * XC(1.13), y, zbot(y) + (1.13 - zbot(y)) * k) for y in full if zbot(y) < 1.13] for k in (0, 1)], buv, out)
        S(m, [[(s * x, y, z) for y in full] for x, z in arc], buv, lambda p: (p[0], 0, (p[2] - 2.4) * 3))
        if hi: S(m, [[(s * (XC(z) - .030), y, z) for y in (YB + .035, YR_ + .010)] for z in zs], inuv, lambda p: (-s, 0, 0)); S(m, [[(s * (XC(z) - .030), y, z) for y in (YF(z) - .010, YC - .02)] for z in zs], inuv, lambda p: (-s, 0, 0)); [S(m, [[(s * (XC(z) - d), y(z), z) for d in (0, .032)] for z in zs], flat('black'), lambda p, k=k: (0, k, 0)) for y, k in ((lambda z: YR_, 1), (YF, -1))]
    if hi: [tube(m, (s * (XC(2.535) + .001), YF(2.535), 2.535), (s * (XC(2.535) + .001), YR_, 2.535), .0045, 'black', 4, caps=False) for s in (-1, 1)]
    prof = [(XC(z), z) for z in zs] + arc[1:-1]; ends = [(x, z) for x, z in prof] + [(-x, z) for x, z in prof[::-1]]
    cap(m, [V([x, YB - .02, z]) for x, z in ends], (0, -1, 0), buv)
    def bulk(y, d, f):                                                                      # передня стінка з прорізом у кабіну водія
        xs = np.unique(np.r_[np.linspace(-1., 1., 41 if hi else 9), -.80, .80]); zz = np.unique(np.r_[np.linspace(1.12, 2.74, 34 if hi else 9), OPEN[2:], zs]); top = lambda x: float(np.interp(abs(x), [q[0] for q in arc[::-1]], [q[1] for q in arc[::-1]]))
        S(m, [[(math.copysign(min(abs(x), XC(min(max(z, 1.139), 2.548)) - (.004 if d < 0 else 0)), x), y, min(z, top(x) - (.006 if d < 0 else 0))) for x in xs] for z in zz], f, lambda p: (0, d, 0), V([[float(UC.box_sd(x, z, *OPEN, .05)) for x in xs] for z in zz]), None)
    bulk(YC, 1, lambda p, n, c: inuv(p, n, c) if hi and abs(c[0]) < .86 and c[2] < 2.54 else buv(p, n, c))      # назовні видно лише край за кутом передньої кабіни
    fl = lambda p, n, c: uv('mat', (p[0] + 1) / 2, (p[1] - 3) / 1.6); S(m, [[(x, y, 1.172) for x in (-.95, 0, .95)] for y in (YB + .03, 3.7, YC)], fl, lambda p: (0, 0, 1)); S(m, [[(x, y, zbot(y) + .01 if zbot(y) < 1.12 else 1.12) for x in (-.96, 0, .96)] for y in full], flat('chassis'), lambda p: (0, 0, -1))
    if not hi: return
    bulk(YC - .020, -1, inuv); q = rounded([(OPEN[0], OPEN[2]), (OPEN[1], OPEN[2]), (OPEN[1], OPEN[3]), (OPEN[0], OPEN[3])], .05, 4)
    S(m, [[(x, y, z) for x, z in q + q[:1]] for y in (4.385, YC + .004)], inuv, lambda p: (-p[0], 0, 2.265 - p[2])); [tube(m, (a[0], y, a[1]), (b[0], y, b[1]), .008, 'inner', 6, caps=False) for y in (4.385, YC - .02) for a, b in zip(q, q[1:] + q[:1])]      # окантовка прорізу крізь обидві стінки
    lin = lambda p, n, c: uv('headliner', (p[0] + 1) / 2, (p[1] - 3) / 1.6); S(m, [[(k * x * .97, y, z - .030) for y in (YB + .03, 3.7, YC - .02)] for k, x, z in [(-1, x, z) for x, z in arc] + [(1, x, z) for x, z in arc[::-1][1:]]], lin, lambda p: (-p[0] * .3, 0, -1))      # тканинна стеля
    salon(m)


def salon(m):
    b, T, R_ = boxr, tube, revolve; run = lambda P, r, k_, n=8: [T(m, a, c, r, k_, n, caps=False) for a, c in zip(P, P[1:])]
    S = UC.surf; S(m, [[(k * (XC(max(z, 1.139)) - .026), YB + .035, z) for k in (-1, 0, 1)] for z in (1.17, 1.9, 2.02, 2.548)] + [[(k * .90, YB + .035, 2.62) for k in (-1, 0, 1)]], inuv, lambda p: (0, 1, 0))
    for x0, x1, y0, y1 in ((-.26, .26, 3.52, 3.54), (-.26, .26, 4.02, 4.04), (-.26, -.24, 3.52, 4.04), (.24, .26, 3.52, 4.04)): b(m, x0, x1, y0, y1, ZC - .055, ZC - .030, 'inner', .004)                      # люк у даху зсередини
    rext(m, [(3.54, ZC - .046), (4.02, ZC - .046), (4.02, ZC - .036), (3.54, ZC - .036)], -.24, .24, 0, inuv, 'x', 0); T(m, (-.06, 3.60, ZC - .062), (.06, 3.60, ZC - .062), .008, 'steel', 8)
    cu_ = lambda p, n, c: uv('cushion', (p[0] + 1) / 2, .5 + (p[1] - 4.28) * 1.6 if abs(n[2]) > .6 else (p[2] - 1.5) * 3)
    for s in (-1, 1):                                                                       # тумби з подушками за передніми сидіннями
        x0, x1 = s * .30, s * .90; rext(m, [(4.06, 1.172), (4.47, 1.172), (4.47, 1.50), (4.06, 1.50)], *sorted((x0, x1)), .006, inuv, 'x', 1); rext(m, rounded([(4.03, 1.502), (4.475, 1.502), (4.475, 1.610), (4.03, 1.610)], .035, 4), *sorted((x0 - s * .01, x1 + s * .005)), .022, cu_, 'x', 3)
        run([(x0 + s * .02, 4.032, 1.555), (x1 - s * .02, 4.032, 1.555)], .005, 'seat', 6); R_(m, [(.048, 0), (.048, .012), (.036, .016), (.034, .004)], (s * .72, 4.06, 1.34), (0, -1, 0), flat('black'), 20, caps=False); R_(m, [(.034, .005), (0, .0051)], (s * .72, 4.06, 1.34), (0, -1, 0), flat('dark'), 20, caps=False, face=1)
        for z in (1.72, 1.94): b(m, s * .52, s * .60, YC - .040, YC - .020, z - .012, z + .012, 'steel', .003); R_(m, [(.010, 0), (.008, .012), (0, .013)], (s * .56, YC - .040, z), (0, -1, 0), flat('steel'), 10, caps=False)          # засувки знімних щитів перегородки
        for x in (.27, .79): b(m, s * x - .010, s * x + .010, YC - .030, YC - .018, 1.62, 2.02, 'inner', .003)
        X = lambda z, d=0.: s * (XC(z) - .034 - d)                                          # двері зсередини: видавка, ручка склопідіймача, клямка, лючок
        ov = lambda y, z, a, c, r, n=24: [(X(z + c * math.sin(q), r), y + a * math.cos(q), z + c * math.sin(q)) for q in np.linspace(0, 2 * math.pi, n + 1)]
        ym = YL(-1.03); run(ov(ym, 1.60, .27, .125, .002), .011, 'inner', 8); run(ov(ym, 1.60, .24, .098, -.003), .005, 'black', 6); run(ov(ym, 1.32, .13, .060, .004), .008, 'inner', 8); cap(m, [V(p) for p in ov(ym, 1.32, .128, .058, .006)[:-1]], (-s, 0, 0), inuv)
        c = V([X(1.86), YL(-.90), 1.86]); R_(m, [(.030, 0), (.028, .010), (.012, .014), (.012, .028), (0, .030)], c, (-s, 0, 0), flat('black'), 16, caps=False); run([c - (s * .026, 0, 0), c + (-s * .034, -.05, -.09), c + (-s * .036, -.055, -.10)], .008, 'chrome'); T(m, c + (-s * .034, -.052, -.095), c + (-s * .075, -.052, -.095), .013, 'black', 10)
        c = V([X(1.90), YL(-1.30), 1.90]); R_(m, [(.026, 0), (.024, .010), (0, .012)], c, (-s, 0, 0), flat('chrome'), 16, caps=False); run([c - (s * .012, 0, 0), c + (-s * .040, .02, .004), c + (-s * .045, .07, -.006), c + (-s * .030, .115, -.02)], .008, 'chrome')
        run([(X(2.075, .010), y, 2.066) for y in (YL(-1.40), YL(-.72))], .010, 'inner'); run([(X(1.18), YL(-1.44), 1.176), (X(1.18), YL(-.66), 1.176)], .012, 'steel')          # підвіконня, поріг
    # труба лафетного ствола з засувкою
    c = V([0, 4.455, 0]); T(m, c + (0, 0, 1.172), c + (0, 0, ZC - .01), .045, 'inner', 20)
    for z in (1.19, 1.60, 1.86, 2.56): R_(m, [(.046, -.012), (.078, -.012), (.078, .012), (.046, .012)], c + (0, 0, z), (0, 0, 1), flat('inner'), 24, caps=False, face='out'); R_(m, [(.046, .012), (.078, .012)], c + (0, 0, z), (0, 0, 1), flat('inner'), 24, caps=False, face=1)
    R_(m, [(.050, -.10), (.082, -.05), (.082, .05), (.050, .10)], c + (0, 0, 1.73), (0, 0, 1), flat('inner'), 24, caps=False, face='out'); T(m, c + (0, -.07, 1.73), c + (0, -.19, 1.73), .014, 'steel', 10); g = c + (0, -.19, 1.73); run([g + V([math.cos(a), 0, math.sin(a)]) * .085 for a in np.linspace(0, 2 * math.pi, 25)], .010, 'red'); [T(m, g, g + V([math.cos(a), 0, math.sin(a)]) * .085, .007, 'red', 6) for a in (.5, .5 + math.pi * 2 / 3, .5 + math.pi * 4 / 3)]
    # похилий кожух уздовж задньої стінки з круглими вирізами, рукави й ремені над ним
    rext(m, [(3.115, 1.172), (3.50, 1.172), (3.50, 1.36), (3.36, 1.60), (3.115, 1.62)], -.90, .90, .010, inuv, 'x', 1); n = V([0, .24, .14]); n /= np.linalg.norm(n)
    for x in (-.52, .52): p = V([x, 3.43, 1.48]); R_(m, [(.105, -.002), (.105, .008), (.090, .012), (.086, .002)], p, tuple(n), flat('inner'), 28, caps=False, face='out'); R_(m, [(.088, .003), (0, .0032)], p, tuple(n), flat('black'), 28, caps=False, face=1)
    ho = lambda p, n, c: uv('hose', p[0] * 2.3 % 1, (p[2] - 1.6) * 1.6 % 1)
    for x, r0, k_ in ((-.50, .235, 'hose'), (.50, .235, 'hose')):                            # рукави в скатках на стінці
        for i in range(6): r = r0 - i * .034; P = [V([x + r * math.cos(a), 3.165, 1.96 + r * math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 33)]; run(P, .0165, k_, 8); run([p + V([0, .004, 0]) + V([p[0] - x, 0, p[2] - 1.96]) / r * .017 for p in P], .0035, 'seat', 4)
        for a in (-1, 1): b(m, x + a * .11 - .016, x + a * .11 + .016, 3.180, 3.186, 1.70, 2.22, 'seat', .002); b(m, x + a * .11 - .022, x + a * .11 + .022, 3.184, 3.192, 2.02, 2.06, 'steel', .003)
    run([(.10, 3.15, 2.45), (.14, 3.16, 2.20), (.08, 3.17, 1.95), (-.02, 3.17, 1.80), (-.10, 3.16, 1.95), (-.12, 3.15, 2.30)], .020, 'red', 10)
    run([(-.80, 3.30, ZC - .12), (.80, 3.30, ZC - .12)], .014, 'inner', 10); [T(m, (x, 3.30, ZC - .12), (x, 3.30, ZC - .035), .010, 'inner', 8) for x in (-.72, 0, .72)]


def open_back(m):
    """проріз у задній стінці передньої кабіни замість трьох вікон; внутрішня фарба передньої кабіни така сама, як у другої"""
    q = rounded([(OPEN[0], OPEN[2]), (OPEN[1], OPEN[2]), (OPEN[1], OPEN[3]), (OPEN[0], OPEN[3])], .05, 4); C = [(V([[x, 4.45, z] for x, z in q[::-1]], float), V([0, -1., 0]))]; P = C[0][0]; e = P[1] - P[0]
    if np.dot(np.cross(e, C[0][1]), P.mean(0) - P[0]) > 0: C = [(P[::-1], C[0][1])]
    m.tris[:] = CG.carve(m.tris, C, .11, .09); m.glass.tris[:] = CG.carve(m.glass.tris, C, .11, .09)
    for k, t in enumerate(m.tris):
        if min(q[0][1] for q in t) < 4.3: continue
        k_ = key(np.mean([q[2] for q in t], 0))
        if k_ not in ('interior', 'cab', 'cabfront', 'cabtop', 'cabpaint', 'crear'): continue
        p = V([q[0] for q in t], float); n = V([q[1] for q in t], float).mean(0); c = p.mean(0); Y = c[1] - A.AXF
        if k_ == 'interior' or (p[:, 1].max() < 4.505 and p[:, 2].max() < 2.56 and np.abs(p[:, 0]).max() < .97): m.tris[k] = tuple((q[0], q[1], inuv(V([q[0][0], q[0][1] - 1.5, q[0][2]]), n, c)) for q in t)      # задня стінка зсередини другої кабіни
        elif k_ in ('cabpaint', 'cabfront') and abs(n[0]) + (k_ == 'cabpaint') > .5 and np.abs(p[:, 0]).min() > .84 and np.abs(p[:, 0]).max() < 1.03 and -1.452 < Y < -.655 and 1.15 < c[2] < 2.54: s_ = V([math.copysign(1, c[0]), 0, 0]); m.tris[k] = tuple((q[0], q[1], A.cab_uv(V(q[0], float), s_, c)) for q in t)      # накладні деталі дверей - кольору дверей


def body(m, seg):
    hi = seg > 12; sg = 20 if hi else 6
    ys = [Y0 + .05, .0, .24, .32, .40, .45, .50, 1.2, 2.0, 2.7, YB] if hi else [.24, .42, YB]; loft(m, half_body, [(Y0, .05), (Y0 + .015, .015)] + [(y, 0.) for y in ys] if hi else [(Y0, .02)] + [(y, 0.) for y in ys])
    crew(m, hi); doors(m, hi)
    boxr(m, -.74, .74, .10, 3.07, 1.10, 1.40, 'chassis', .01); boxr(m, -.74, .74, 3.07, 4.30, 1.06, 1.125, 'chassis', .01)                               # основа цистерни й підлога
    for y in (-.20, .55, 1.82, 3.05, 4.2): boxr(m, -WC + .03, WC - .03, y - .04, y + .04, 1.02, 1.12, 'chassis', .006)
    for s in (-1, 1):
        arch = [(s * (WB - .004), y, zbot(y) + .004) for y in (Y0 + .05, .23, .40, .50)] + [(s * (WB - .004), YB, 1.364)]
        if hi: sweep(m, arch, [(-.020, -.014), (.020, -.014), (.020, .014), (-.020, .014)], flat(PT), closed=True)
        z = [(.62, .30), (.95, .42), (1.22, .52)]                                          # внутрішній надколісний щиток
        grid(m, [[V([s * x, y, 1.355]) for x in (.60, WB - .03)] for y in (.46, YB)], flat('black'), nfix=lambda p, n: n if n[2] < 0 else -n)
        for y0, y1 in ((-.24, .80), (.86, 1.92), (1.98, 3.02)):                              # три верхні стулки
            door(m, s, y0, y1, 1.46, 2.35); handle(m, s, (y0 + y1) / 2, 1.64, xside(1.64) + .014)
            if hi: tube(m, (s * (xside(2.365) + .004), y0 + .03, 2.365), (s * (xside(2.365) + .004), y1 - .03, 2.365), .012, PT, 8); [boxr(m, *sorted((s * (xside(2.35) - .01), s * (xside(2.35) + .020))), y - .03, y + .03, 2.325, 2.38, 'chassis', .005) for y in (y0 + .18, y1 - .18)]
        door(m, s, -.25, .20, .86, 1.38); handle(m, s, -.02, 1.10, WB + .014)                   # нижній відсік за колесами
        # двері другої кабіни
        boxr(m, *sorted((s * .86, s * 1.12)), 3.46, 4.50, .60, .635, 'plate', .006); tread(m, *sorted((s * .87, s * 1.11)), 3.47, 4.49, .6365)
        for y in (3.52, 4.44): boxr(m, *sorted((s * .42, s * .90)), y - .025, y + .025, .62, .70, 'chassis', .006); boxr(m, *sorted((s * .42, s * .48)), y - .025, y + .025, .66, .92, 'chassis', .006)
        if hi: pipe = [(s * (WC + .002), 4.44, 1.55), (s * (WC + .05), 4.44, 1.57), (s * (WC + .05), 4.44, 2.28), (s * (WC + .002), 4.44, 2.30)]; [tube(m, a, b, .011, 'chrome', 8) for a, b in zip(pipe, pipe[1:])]      # поручень
    for y, z, r in ((4.50, 1.50, .062), (4.62, 1.34, .085)):                                  # патрубки ліворуч біля водійських дверей
        revolve(m, [(r * 1.25, -.02), (r * 1.25, .012), (r, .016), (r, .075), (r * 1.18, .08), (r * 1.18, .115), (r * .8, .13), (0, .132)], (-.95, y, z), (-1, 0, 0), flat('steel'), sg, caps=False)
        for k in range(3) if hi else (): a = 2.1 * k + .4; c = V([-1.048, y, z]); e = V([0, math.cos(a), math.sin(a)]); tube(m, c + e * r * 1.1, c + e * r * 1.5, .012, 'steel', 6)
    rear(m, hi, sg); roof(m, hi, sg)


def rear(m, hi, sg):
    y = Y0
    for s in (-1, 1):                                                                       # двостулкові двері
        x0, x1 = sorted((s * .012, s * .64)); rext(m, rounded([(x0, 1.235), (x1, 1.235), (x1, 2.33), (x0, 2.33)], .03, 3 if hi else 1), y - .022, y + .01, .006, buv, 'y', 1)
        for z in (1.42, 1.80, 2.18) if hi else (): tube(m, (s * .655, y - .016, z - .05), (s * .655, y - .016, z + .05), .013, PT, 8); boxr(m, *sorted((s * .58, s * .66)), y - .028, y - .020, z - .022, z + .022, PT, .003)
    if hi: boxr(m, -.10, .10, y - .050, y - .022, 1.79, 1.815, 'chrome', .006); revolve(m, [(.04, 0), (.04, .012), (.015, .018), (.015, .03)], (0, y - .02, 1.80), (0, -1, 0), flat('chrome'), 16, caps=False)
    boxr(m, -.62, .62, y - .006, y + .01, .84, 1.20, 'dark', .004)                             # ніша насоса: рамка, колектор, патрубки
    for a, b, c, d in ((-.64, .64, 1.195, 1.215), (-.64, .64, .825, .845), (-.64, -.62, .83, 1.21), (.62, .64, .83, 1.21)) if hi else (): boxr(m, a, b, y - .016, y + .01, c, d, PT, .004)
    tube(m, (-.42, y - .03, 1.06), (.42, y - .03, 1.06), .045, 'steel', 14 if hi else 5)
    revolve(m, [(.085, 0), (.085, .05), (.10, .055), (.10, .085), (.07, .10), (0, .102)], (0, y - .02, .96), (0, -1, 0), flat('steel'), sg, caps=False)
    for x in (-.36, .36): revolve(m, [(.045, 0), (.045, .06), (.058, .065), (.058, .09), (0, .092)], (x, y - .03, 1.06), (0, -1, 0), flat('steel'), sg, caps=False)
    for s in (-1, 1):
        for z, n_ in ((1.40, 'red'), (1.27, 'amber')):
            revolve(m, [(.052, -.004), (.052, .02)], (s * 1.06, y - .001, z), (0, -1, 0), flat('black'), sg, caps=False); revolve(m, [(.049, .018), (.046, .026), (.03, .034), (0, .037)], (s * 1.06, y - .001, z), (0, -1, 0), flat(n_), sg, caps=False)
        for z in (1.00, 1.30, 1.60, 1.90, 2.20) if hi else ():                                     # складані сходинки на стояках
            c = s * .84; boxr(m, c - .10, c + .10, y - .15, y + .004, z - .008, z + .008, 'plate', .004); [boxr(m, c + q - .008, c + q + .008, y - .10, y + .004, z - .055, z, PT, .003) for q in (-.085, .085)]
        x = s * 1.02; q = [(x, y + .005, 1.60), (x, y - .07, 1.62), (x, y - .07, 2.52), (x, y + .02, 2.60), (x, 2.90, 2.60), (x, 2.96, 2.55), (x, 2.96, ZB)]     # поручень: стояк і вздовж даху
        for a, b in zip(q, q[1:]): tube(m, a, b, .016, PT, 10 if hi else 4)
        for yy in (.30, 1.20, 2.10) if hi else (): tube(m, (x, yy, ZB - .01), (x, yy, 2.60), .012, PT, 6, caps=False)
    boxr(m, -1.20, 1.20, y - .27, y - .03, .70, .745, 'plate', .01)                            # підніжка на кронштейнах
    tread(m, -1.18, 1.18, y - .26, y - .04, .7465)
    for x in (-.80, .80): boxr(m, x - .03, x + .03, y - .25, y + .50, .74, .80, 'chassis', .006); boxr(m, x - .03, x + .03, y + .10, y + .16, .76, 1.12, 'chassis', .006)


def tread(m, x0, x1, y0, y1, z):
    """рифлена сталь на підніжці: клітинки по 0,25 м"""
    if Z.LOW: return
    for i in range(max(1, round((x1 - x0) / .25))):
        for j in range(max(1, round((y1 - y0) / .25))):
            a, b, w, h = x0, y0, (x1 - x0) / max(1, round((x1 - x0) / .25)), (y1 - y0) / max(1, round((y1 - y0) / .25)); q = [V([a + (i + p) * w, b + (j + o) * h, z]) for p, o in ((0, 0), (1, 0), (1, 1), (0, 1))]; c = q[0]
            cap(m, q, (0, 0, 1), lambda p, n, _, c=c, w=w, h=h: uv('plate', .02 + .96 * (p[0] - c[0]) / w, .02 + .96 * (p[1] - c[1]) / h))


def tidy(m, k):
    """деталі шасі під цю надбудову: бак і акумулятор нижче, бризковики до днища, без гака й ліхтарів усередині кузова"""
    out = []
    for t in m.tris[k:]:
        P = [p[0] for p in t]; y = [p[1] for p in P]; z = [p[2] for p in P]; x = [abs(p[0]) for p in P]
        if max(y) < .375 and min(z) > .60 and not (min(x) < .9 and max(x) > .9) and (min(z) > .96 or max(y) < .205) and min(y) > -.1: continue
        def mv(p):
            if min(x) > .50 and min(y) > 2.6 and max(y) < 4.6 and min(z) > .55 and p[2] > .98: return V([p[0], p[1], p[2] - .10])
            if min(x) > .94 and min(y) > .40 and max(y) < .46 and p[2] > .9: return V([p[0], p[1], 1.37])
            return p
        out.append(tuple((mv(p), n, u) for p, n, u in t))
    m.tris[k:] = out


def roof(m, hi, sg):
    up = lambda y: 2.70 + .045 * (y + .5)                                                    # пенали й драбина підняті спереду над другою кабіною
    boxr(m, -.88, .88, 3.44, 3.50, ZC - .03, up(3.47) - .12, PT, .006)
    for y in (.10, 2.75):
        for x in (-.82, .0, .82): boxr(m, x - .02, x + .02, y - .025, y + .025, ZB - .02, up(y) - .135, PT, .005)
        boxr(m, -.88, .88, y - .03, y + .03, up(y) - .165, up(y) - .12, PT, .006)
    for x, ya, yb, r in ((.62, -.55, 3.85, .135), (.30, -.50, 3.55, .10), (-.66, -.55, 3.85, .135)):
        a, b = V([x, ya, up(ya) + r - .135]), V([x, yb, up(yb) + r - .135]); tube(m, a, b, r, PT, 30 if hi else 8)
        if not hi: continue
        for k in (.02, .18, .62, .98): c = a + (b - a) * k; d = (b - a) / np.linalg.norm(b - a); tube(m, c - d * .02, c + d * .02, r + .006, 'chassis', 30)
        revolve(m, [(r - .002, -.03), (r + .012, -.03), (r + .012, .012), (r * .8, .022), (.03, .026), (.03, .05), (0, .052)], a, (0, -1, -.045), flat('steel'), 28, caps=False)
    for x in (-.34, .02):                                                                    # драбина-триколінка між пеналами
        for dz in ((.035, .125) if hi else (.08,)): A.obox(m, (x, 1.55, up(1.55) - .13 + dz), (.016, 0, 0), (0, 1.95, .0877), (0, 0, .036), 'steel')
    for k in range(12 if hi else 4): y = -.30 + k * (.335 if hi else 1.1); tube(m, (-.34, y, up(y) - .05), (.02, y, up(y) - .05), .014, 'steel', 8 if hi else 4, caps=False)
    # люк цистерни, маячок, лафетний ствол із пінною насадкою
    if hi: revolve(m, [(.0, 0), (.27, 0), (.27, .05), (.24, .065), (0, .07)], (.0, 1.95, ZB + .005), (0, 0, 1), flat(PT), 28, caps=False)
    for s in (-1, 1): revolve(m, [(.075, 0), (.075, .03), (.062, .035)], (s * .62, 4.72, 2.722), (0, 0, 1), flat('black'), sg, caps=False); revolve(m, [(.060, .03), (.060, .12), (.048, .15), (.025, .165), (0, .167)], (s * .62, 4.72, 2.722), (0, 0, 1), flat('blue'), sg, caps=False)
    c = V([0, 4.52, 2.70]); revolve(m, [(.16, 0), (.16, .025), (.065, .035), (.06, .15), (.085, .16), (.085, .20), (.055, .21), (.055, .30)], c, (0, 0, 1), flat(PT), sg, caps=False, face='out')
    g = c + V([0, 0, .33]); d = V([.10, .985, .10]); d /= np.linalg.norm(d); e = V([d[1], -d[0], 0]); e /= np.linalg.norm(e); f = np.cross(e, d)
    for s in (-1, 1): A.obox(m, g + e * s * .075 - V([0, 0, .045]), e * .010, d * .045, V([0, 0, .085]), PT)
    revolve(m, [(0, -.16), (.055, -.15), (.062, -.02), (.062, .06), (.048, .10), (.048, .24), (.066, .25), (.066, .30), (.10, .36), (.165, .46), (.165, 1.08), (.176, 1.085), (.176, 1.115), (.160, 1.115)], g, d, flat(PT), 28 if hi else 8, caps=False, face='out')
    revolve(m, [(.160, 1.114), (.158, .60), (0, .58)], g, d, flat('dark'), 28 if hi else 8, caps=False, face='in')
    tube(m, g - d * .10, g - d * .10 + e * .02 + f * .0 - d * .05, .02, 'black', 6)
    if hi:
        for s in (-1, 1): A.cable(m, [g - d * .10 + e * s * .05, g - d * .24 + e * s * .14 + f * .03, g - d * .42 + e * s * .19 + f * .05], .012, 8)        # важелі наведення


def build(seg):
    Z.LOW = seg <= 6; m = Mesh(); m.glass = Mesh()
    for y in (A.AXF, A.AXM, A.AXR):
        for s in (-1, 1): A.wheel(m, s * A.TR, y, A.R, s, 28 if seg > 12 else seg)
    k = len(m.tris); A.chassis(m, seg); tidy(m, k); A.front(m, seg); A.cab(m, seg); open_back(m); body(m, seg); g = m.glass; del m.glass; Z.LOW = False; return m, g


PAL = {'red': {'cab': (172, 30, 24), 'body': (172, 30, 24), 'rim': (150, 28, 24), 'bumper': (222, 222, 216), 'white': True, 'wear': .45},
       'khaki': {'cab': (86, 94, 62), 'body': (86, 94, 62), 'rim': (64, 70, 52), 'bumper': (44, 46, 40), 'white': False}}


def salon_paint(d):
    """салон: бірюзова емаль із брудом, потертостями й сколами до ґрунтовки, тканина, гумовий килим у клітинку, дерматин, рукавна тканина"""
    from PIL import Image
    g = np.random.default_rng(375); im = d._image; nz = lambda w, h, *S: sum(np.asarray(Image.fromarray(g.standard_normal((max(2, int(h / q)), max(2, int(w / q)))).astype(np.float32)).resize((w, h), Image.BICUBIC)) for q in S) / len(S)
    def put(n, a): x, y, w, h = A.REG[n]; im.paste(Image.fromarray(np.dstack([np.clip(a, 0, 255), np.full((h, w), 255)]).astype(np.uint8)).convert(im.mode), (x, y))
    st = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1)[..., None]; mix = lambda a, k, c: a * (1 - k) + V(c, float) * k; size = lambda n: A.REG[n][2:]
    w, h = size('inner'); yy = np.mgrid[0:h, 0:w][0] / h; a = np.ones((h, w, 3)) * V([74, 138, 140.]) * (1 + .05 * nz(w, h, 60, 20, 5))[..., None]; low = np.clip((yy - .45) / .55, 0, 1); a = mix(a, st(nz(w, h, 40, 14) + low * 1.5, .7, 2.6) * .60, (92, 82, 66)); f = nz(w, h, 14, 5, 2.5) + low * .5; a = mix(a, st(f, 1.05, 1.2) * .85, (150, 146, 128)); a = mix(a, st(f, 1.35, 1.5), (92, 58, 38)); put('inner', a)
    w, h = size('headliner'); X = np.mgrid[0:h, 0:w]; put('headliner', mix(np.ones((h, w, 3)) * V([92, 72, 54.]) * (1 + .06 * nz(w, h, 50, 12) + .05 * ((X[0] + X[1]) % 3 - 1))[..., None], st(nz(w, h, 60, 25), .5, 1.6) * .4, (60, 48, 38)))
    w, h = size('mat'); X = np.mgrid[0:h, 0:w]; put('mat', mix(np.ones((h, w, 3)) * 34. * (1 + .35 * ((X[0] % 6 < 2) | (X[1] % 6 < 2)))[..., None], st(nz(w, h, 40, 12, 4), -.2, 1.6) * .55, (104, 92, 74)))
    w, h = size('cushion'); put('cushion', mix(np.ones((h, w, 3)) * V([88, 58, 40.]) * (1 + .08 * nz(w, h, 40, 10, 3))[..., None], st(np.abs(nz(w, h, 22, 9)), .0, .05)[..., ::-1] * 0 + st(nz(w, h, 30, 6), .8, 1.6) * .5, (126, 98, 74)))
    w, h = size('hose'); X = np.mgrid[0:h, 0:w]; put('hose', np.ones((h, w, 3)) * V([176, 164, 138.]) * (1 + .07 * nz(w, h, 40, 8) + .06 * ((X[0] % 4 < 2) ^ (X[1] % 4 < 2)))[..., None])


def marks(d, rel, P):
    def rect(name, u0, u1, v0, v1, col): x, y, w, h = A.REG[name]; d.rectangle([x + u0 * w, y + h - v1 * h, x + u1 * w - 1, y + h - v0 * h - 1], fill=col)
    for n, col in (('bumper', P['bumper']), ('blue', (24, 60, 190)), ('plate', (140, 142, 140))): rect(n, 0, 1, 0, 1, col)
    if P['white']:
        wh = (222, 222, 216); v = lambda z: (z - ZR[0]) / (ZR[1] - ZR[0]); u = lambda y: (y - YR[0]) / (YR[1] - YR[0]); rect('body', 0, u(YB - .01), v(1.80), v(2.02), wh)
        x, y, w, h = A.REG['cab']; d.polygon([(x + (p - 4.2) / 3.6 * w, y + h - q / 2.9 * h) for p, q in ((4.594, 1.147), (5.409, 1.147), (5.409, 2.02), (5.36, 2.20), (5.31, 2.54), (4.594, 2.54))], fill=wh)      # двері без крила й стояка
        for x in (-.20, .06): rect('bodyend', (x + 1.25) / 2.5, (x + 1.39) / 2.5, v(1.25), v(2.32), wh)
    salon_paint(d)
    x, y, w, h = A.REG['plate']
    for i in range(0, w, 8):
        for j in range(0, h, 8): q = 2 if (i + j) // 8 % 2 else -2; d.line([(x + i + 2, y + j + 4 - q), (x + i + 6, y + j + 4 + q)], fill=(176, 178, 176), width=1)


def main():
    for v in PAL: A.textures(v, 'ac40_ural', PAL, marks, YR, ZR)
    near, far = build(24), build(6); Q = V([p[0] for t in near[0].tris for p in t]); print([sum(len(q.tris) for q in x) for x in (near, far)], Q.min(0).round(2), Q.max(0).round(2))
    for v in PAL: write_obj8(object_path('vehicles/ac40_ural_%s.obj' % v), [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 400, near), (400, 4000, far))], '../../textures/ac40_ural_%s.png' % v, '../../textures/ac40_ural_NML.png')


if __name__ == '__main__': main()
