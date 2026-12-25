"""Теплова машина ТМС-65 на Уралі: реактивний двигун і кабіна оператора на поворотній рамі, поперечна цистерна (vehicles/tms65_khaki).

Форма - за трьома фото (збоку, ззаду справа, ззаду зліва); лише перегляд. Масштаб від бази 3,525 + 1,4 м і колеса 1,24 м, похибка до 8 %.
Шасі й кабіна - make_apa5d, дрібні деталі - make_zil131_airfield. Припущення: двигун узагальнений (відцентровий компресор, дев'ять камер згоряння), його передній торець, низ рами, правий бік кабіни оператора.
Положення похідне: сопло назад, кришка знята. Напис український «ВОГНЕНЕБЕЗПЕЧНО». Без номерів і емблем.
Осі: x праворуч, y уперед, z вгору. Запуск: python make_tms65.py [тека виводу]"""
import math

import numpy as np

import make_atmz5 as T
from library_paths import object_path
from xpobj import Mesh, write_obj8

U, A, Z = T.U, T.A, T.Z
uv, rext, revolve, tube, boxr, flat, rounded, obox, cap = U.uv, U.rext, U.revolve, U.tube, U.boxr, U.flat, U.rounded, U.obox, Z.cap
P = U.PAINT; YR, ZZ = (-1.0, 4.0), (1.0, 3.4); YT, ZT, RT, XT = 3.28, 2.17, .655, 1.14          # цистерна: вісь, радіус, півдовжина
XE, ZE, ZD, ZF = .38, 2.62, 1.47, 1.68                                                     # вісь двигуна; настил; підлога поворотної рами
EY, EZ = (2.55, 4.01), (1.44, 2.90)                                                        # проєкція днищ цистерни на ділянку crear


def uvf0(p, n, c):
    a = np.abs(n); u = (p[1] - YR[0]) / (YR[1] - YR[0]); v = min(max((p[2] - ZZ[0]) / (ZZ[1] - ZZ[0]), .004), .996)
    if a[2] > max(a[0], a[1]): return uv('bodytop', (p[0] + 1.25) / 2.5, u)
    if a[1] > a[0]: return uv('bodyend', ((p[0] if n[1] < 0 else -p[0]) + 1.25) / 2.5, v)
    return uv('body', u if n[0] > 0 else 1 - u, v)


def end_uv(p, n, c):
    s = 1 if n[0] > 0 else -1; u = (p[1] - EY[0]) / (EY[1] - EY[0]); return uv('crear', u if s > 0 else 1 - u, (p[2] - EZ[0]) / (EZ[1] - EZ[0])) if abs(n[0]) > .7 else uvf0(p, n, c)


def prism(m, plan, rows, uvf):
    """призма з планом [(x, y)]; rows - [(z, відступ усередину)]"""
    G = [[np.array([x, y, z]) for x, y in (U.offset(plan, d) if d > 1e-6 else plan)] for z, d in rows]; q = np.asarray(plan); c = np.array([*((q.min(0) + q.max(0)) / 2), (rows[0][0] + rows[-1][0]) / 2])
    for A_, B_ in zip(G, G[1:]):
        for k in range(len(A_)):
            f = [A_[k], A_[(k + 1) % len(A_)], B_[(k + 1) % len(A_)], B_[k]]; n = np.cross(f[1] - f[0], f[3] - f[0]); n = n / np.linalg.norm(n); cap(m, f, n if np.dot(n, f[0] - c) >= 0 else -n, uvf)
    cap(m, G[-1], (0, 0, 1), uvf); cap(m, G[0], (0, 0, -1), flat('chassis'))


def window(m, O, eu, en, w, h, hi):
    """вікно в гумовій рамці: темне скло з відблиском"""
    O, eu, en = (np.asarray(v, float) for v in (O, eu, en)); ev = np.array([0, 0, 1.]); obox(m, O, eu * (w / 2 + .025), ev * (h / 2 + .025), en * .008, 'rubber'); obox(m, O + en * .004, eu * w / 2, ev * h / 2, en * .006, 'dark')
    q = [O + en * .013 + eu * a * w / 2 + ev * b * h / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; cap(m.glass, q, tuple(en), flat('glass'))


def turret(m, seg):
    """поворотна рама: кабіна оператора, двигун на хитній рамі, дах над двигуном"""
    hi = seg > 12; sg = 40 if hi else 10; nr = 2 if hi else 1
    revolve(m, [(.78, ZD - .01), (.78, ZD + .05), (.72, ZD + .06), (.72, ZF - .05)], (.0, 1.30, 0), (0, 0, 1), flat('chassis'), sg, caps=False)
    for k in range(20 if hi else 0): a = 2 * math.pi * k / 20; revolve(m, [(.016, 0), (.016, .016), (0, .016)], (.75 * math.cos(a), 1.30 + .75 * math.sin(a), ZD + .052), (0, 0, 1), flat('steel'), 6, caps=False)
    rext(m, rounded([(-1.22, ZF - .06), (1.06, ZF - .06), (1.06, ZF), (-1.22, ZF)], .01, 1), .46, 2.08, .006, uvf0, 'y', 1)
    # кабіна оператора: ззаду скошений кут, дах із заломами
    plan = [(-1.20, 2.04), (-1.20, 1.00), (-.98, .52), (-.40, .52), (-.40, 2.04)]; prism(m, plan, [(ZF, .0), (3.00, .0), (3.23, .17), (3.25, .20)], uvf0)
    nb = np.array([-.48, -.22, 0]); nb /= np.linalg.norm(nb); eb = np.array([-nb[1], nb[0], 0]); xs = lambda z: -1.20; O = np.array([-1.09, .76, 2.62])
    window(m, (xs(2.60) - .002, 1.52, 2.60), (0, 1, 0), (-1, 0, 0), .60, .62, hi); window(m, O, eb, nb, .34, .66, hi); window(m, (-.69, .52, 2.62), (1, 0, 0), (0, -1, 0), .40, .62, hi); window(m, (-.80, 2.04, 2.62), (1, 0, 0), (0, 1, 0), .50, .56, hi)
    if hi:
        for y in (1.13, 1.91): obox(m, (xs(2.3) - .001, y, 2.33), (0, .006, 0), (0, 0, .60), (.004, 0, 0), 'dark')            # щілини дверей
        for z in (1.735, 2.925): obox(m, (xs(z) - .001, 1.52, z), (0, .39, 0), (0, 0, .006), (.004, 0, 0), 'dark')
        for z in (1.95, 2.75): tube(m, (xs(z) - .012, 1.925, z - .05), (xs(z) - .012, 1.925, z + .05), .013, P, 8)
        boxr(m, -1.225, -1.195, 1.19, 1.30, 2.13, 2.155, 'chrome', .006); tube(m, (-1.21, 1.08, 1.95), (-1.25, 1.08, 1.95), .010, P, 8); tube(m, (-1.21, 1.08, 2.5), (-1.25, 1.08, 2.5), .010, P, 8); tube(m, (-1.25, 1.08, 1.93), (-1.25, 1.08, 2.52), .012, P, 8)
        pts = [np.array([x, y, 3.0]) for x, y in U.offset(plan, -.012)]; [tube(m, a, b, .012, P, 6) for a, b in zip(pts, pts[1:] + pts[:1])]                          # водостік
    # прожектор, маячок, антена
    L = np.array([-.55, .50, 2.06]); revolve(m, [(.0, -.09), (.05, -.08), (.085, -.02), (.09, .02), (.08, .025)], L - np.array([0, .10, 0]), (0, -1, 0), flat('black'), 20 if hi else 6, caps=False, face='out'); revolve(m, [(.08, .02), (.05, .035), (0, .04)], L - np.array([0, .10, 0]), (0, -1, 0), flat('lens_w'), 20 if hi else 6, caps=False); tube(m, L, L - np.array([0, .03, 0]), .02, 'chassis', 8)
    for pr, c in (([(.085, -.01), (.085, .025), (.07, .03)], 'black'), ([(.068, .025), (.066, .10), (.05, .135), (0, .145)], 'amber')): revolve(m, pr, (-.80, 1.75, 3.25), (0, 0, 1), flat(c), 18 if hi else 6, caps=False, face='out')
    # двигун: повітрозбірник із сіткою, компресор, камери згоряння, турбіна
    S = lambda prof, c, n=sg, **k: revolve(m, prof, (XE, 0, ZE), (0, -1, 0), flat(c), n, **({'caps': False, 'face': 'out'} | k))
    S([(.0, -2.00), (.16, -1.99), (.20, -1.94), (.40, -1.94), (.46, -1.90)], 'dark'); S([(.46, -1.92), (.50, -1.90), (.50, -1.80), (.57, -1.76), (.59, -1.72), (.59, -1.56), (.55, -1.52), (.40, -1.48), (.36, -1.40)], 'steel')
    for y in (-1.74, -1.54) if hi else (): S([(.585, y - .02), (.615, y - .02), (.615, y + .02), (.585, y + .02)], 'chassis')
    for k in range(9):                                                                       # камери згоряння з патрубками
        a = 2 * math.pi * (k + .5) / 9; c, s = math.cos(a), math.sin(a); p = lambda r, y: (XE + r * c, -y, ZE + r * s); n = 14 if hi else 5
        for (r0, y0, q0), (r1, y1, q1) in zip([(.50, -1.60, .07), (.47, -1.42, .105), (.42, -1.22, .105), (.34, -.86, .095)], [(.47, -1.42, .105), (.42, -1.22, .105), (.34, -.86, .095), (.28, -.70, .07)]): tube(m, p(r0, y0), p(r1, y1), (q0 + q1) / 2, 'steel', n)
        if hi: tube(m, p(.47, -1.425), p(.465, -1.40), .115, 'chassis', 14); tube(m, p(.36, -.95), p(.355, -.92), .112, 'chassis', 14); tube(m, p(.555, -1.36), p(.50, -1.10), .012, 'orange', 6)
    S([(.0, -1.5), (.24, -1.48), (.22, -.8), (.0, -.8)], 'chassis'); S([(.28, -.80), (.40, -.76), (.42, -.70), (.42, -.58), (.34, -.50), (.29, -.46)], 'chassis'); hi and S([(.415, -.69), (.445, -.69), (.445, -.65), (.415, -.65)], 'steel')
    # газовідвід в ізоляції з бандажами, сопло, кільце подачі води
    S([(.285, -.50), (.285, .22)], 'seat'); [S([(.283, y), (.300, y + .004), (.300, y + .026), (.283, y + .03)], 'steel') for y in (-.46, -.30, -.14, .02, .16) if hi]
    S([(.29, .18), (.34, .24), (.42, .40), (.445, .50), (.445, .92), (.455, .93), (.455, .95), (.435, .95)], 'steel'); S([(.435, .95), (.425, .50), (.27, .22), (.20, .10), (.0, .10)], 'dark', face='in')
    if hi:
        for k in range(4): a = math.pi / 4 + k * math.pi / 2; tube(m, (XE + .05 * math.cos(a), -.45, ZE + .05 * math.sin(a)), (XE + .43 * math.cos(a), -.45, ZE + .43 * math.sin(a)), .018, 'chassis', 8)
    N = 28 if hi else 8; ring = [(XE + .56 * math.cos(a), -.40, ZE + .56 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, N + 1)]; [tube(m, a, b, .028, P, 10 if hi else 4) for a, b in zip(ring, ring[1:])]
    for k in range(8 if hi else 4): a = 2 * math.pi * (k + .5) / 8; c, s = math.cos(a), math.sin(a); tube(m, (XE + .56 * c, -.40, ZE + .56 * s), (XE + .50 * c, -.88, ZE + .50 * s), .014, 'steel', 8); hi and tube(m, (XE + .50 * c, -.88, ZE + .50 * s), (XE + .475 * c, -.97, ZE + .475 * s), .020, 'red', 8)
    # хитна рама: швелери, поперечки, хомути двигуна, п'єдестали, гідроциліндри, водяна труба
    for s in (-1, 1):
        x = XE + s * .64; boxr(m, x - .03, x + .03, -.50, 2.10, 2.26, 2.42, P, .008); [boxr(m, x - .032 + s * .03, x + .032 + s * .03, -.50, 2.10, z - .012, z + .012, P, .004) for z in (2.27, 2.41)]
        cap(m, [np.array(q) for q in ((x, 1.62, ZF), (x, .78, ZF), (x, 1.04, 2.30), (x, 1.36, 2.30))], (s, 0, 0), uvf0); cap(m, [np.array(q) for q in ((x - s * .012, 1.62, ZF), (x - s * .012, .78, ZF), (x - s * .012, 1.04, 2.30), (x - s * .012, 1.36, 2.30))], (-s, 0, 0), uvf0)
        for a, b in (((x, 1.62, ZF), (x, 1.36, 2.30)), ((x, .78, ZF), (x, 1.04, 2.30))): tube(m, a, b, .022, P, 8 if hi else 4)
        tube(m, (x - s * .05, 1.20, 2.34), (x + s * .07, 1.20, 2.34), .07, 'chassis', 18 if hi else 6)
        xh = x - s * .10; a, b = np.array([xh, .66, ZF + .06]), np.array([xh, -.18, 2.30]); tube(m, a, a + (b - a) * .60, .045, 'chassis', 14 if hi else 5); tube(m, a + (b - a) * .58, b, .024, 'chrome', 12 if hi else 4); boxr(m, xh - .04, xh + .04, .60, .72, ZF - .01, ZF + .09, P, .006); boxr(m, *sorted((xh - s * .03, x)), -.22, -.14, 2.26, 2.34, P, .006)
    boxr(m, XE - .64, XE + .64, -.30, -.24, 2.262, 2.32, P, .006); boxr(m, XE - .64, XE + .64, 2.03, 2.09, 2.262, 2.33, P, .006)
    boxr(m, XE - .64, XE + .64, .50, .57, 2.02, 2.08, P, .006); [boxr(m, XE + s * .64 - .03, XE + s * .64 + .03, .50, .57, 2.02, 2.27, P, .006) for s in (-1, 1)]
    for y, r in ((1.64, .625), (.62, .44)):                                                  # ложементи двигуна
        L = [(XE + r * math.cos(a), y, ZE + r * math.sin(a)) for a in np.linspace(math.pi * 1.06, math.pi * 1.94, 13 if hi else 5)]; [tube(m, a, b, .022, 'chassis', 8 if hi else 4) for a, b in zip(L, L[1:])]
        for s in (-1, 1): tube(m, L[0] if s < 0 else L[-1], (XE + s * .64, y, 2.40), .022, 'chassis', 8)
    # дах над двигуном: гнутий лист на стійках
    prof = [(-.70, -.02), (-.62, .34), (-.30, .62), (.30, .62), (.62, .34), (.70, -.02)]; y0, y1 = .52, 2.06; z0 = 2.80
    for (xa, za), (xb, zb) in zip(prof, prof[1:]):
        a0, b0, b1, a1 = ((XE + xa, y0, z0 + za), (XE + xb, y0, z0 + zb), (XE + xb, y1, z0 + zb), (XE + xa, y1, z0 + za)); d = np.array([zb - za, 0, -(xb - xa)]); d = -d / np.linalg.norm(d); q = [np.array(v) for v in (a0, b0, b1, a1)]; cap(m, q, tuple(d), uvf0); cap(m, [v - d * .008 for v in q], tuple(-d), uvf0)
    for y in (y0, (y0 + y1) / 2, y1): L = [(XE + x, y, z0 + z) for x, z in prof]; [tube(m, a, b, .016, P, 8 if hi else 4) for a, b in zip(L, L[1:])]; [tube(m, (XE + s * .70, y, z0 - .02), (XE + s * .64, y, 2.41), .016, P, 8) for s in (-1, 1)]
    for pr, c in (([(.05, 0), (.05, .02), (.04, .05)], 'black'), ([(.045, .02), (.04, .07), (0, .09)], 'red')): revolve(m, pr, (XE, 1.2, z0 + .62), (0, 0, 1), flat(c), 16 if hi else 5, caps=False, face='out')


def body(m, seg):
    hi = seg > 12; sg = 48 if hi else 12; nr = 2 if hi else 1
    for s in (-1, 1): boxr(m, s * .46 - .05, s * .46 + .05, .25, 3.96, 1.13, 1.33, 'chassis', .01)
    rext(m, rounded([(-.83, 1.33), (.83, 1.33), (.83, ZD), (-.83, ZD)], .01, 1), .44, 3.02, .006, uvf0, 'y', 1)
    for s in (-1, 1):                                                                       # крила над візком зі спусками
        x0, x1 = sorted((s * .82, s * XO)); Q = [(.0, 1.10), (.45, ZD - .004), (3.00, ZD - .004), (3.40, 1.16)]
        for (ya, za), (yb, zb) in zip(Q, Q[1:]):
            c = np.array([(x0 + x1) / 2, (ya + yb) / 2, (za + zb) / 2]); d = np.array([0, yb - ya, zb - za]) / 2; n = np.cross((1., 0, 0), d / np.linalg.norm(d)); obox(m, c, ((x1 - x0) / 2, 0, 0), d, n * .004, P); obox(m, c + np.array([s * (x1 - x0) / 2, 0, 0]) - n * .024, (.006, 0, 0), d, n * .028, P)
        for y in (.95, 1.8, 2.7): boxr(m, *sorted((s * .50, s * 1.20)), y - .025, y + .025, 1.385, 1.46, 'chassis', .005)
        boxr(m, *sorted((s * .86, s * 1.22)), -.02, .06, .93, 1.05, 'black', .01); boxr(m, *sorted((s * .94, s * 1.0)), .02, .06, 1.04, 1.12, 'chassis', .004)
        for x, c in ((s * 1.14, 'amber'), (s * .96, 'red')): revolve(m, [(.045, 0), (.045, .012), (.034, .026), (0, .031)], (x, -.02, .99), (0, -1, 0), flat(c), 20 if hi else 6, caps=False)
    # задній довгий ящик і буксирна балка
    rext(m, rounded([(-.80, 1.14), (.80, 1.14), (.80, 1.40), (-.80, 1.40)], .015, 2), -.02, .40, .012, uvf0, 'y', nr); rext(m, rounded([(-.82, 1.40), (.82, 1.40), (.82, 1.43), (-.82, 1.43)], .006, 1), -.04, .42, .004, uvf0, 'y', 1)
    [U.latch(m, 1, x, 1.33, -.022, hi, rear=True) for x in (-.45, .45)]; boxr(m, -.85, .85, .06, .20, 1.02, 1.14, 'chassis', .01)
    if hi: L = [(.30, .04, 1.02), (.30, .02, .60), (.31, .01, .20), (.33, -.03, .012), (.34, -.12, .010)]; [tube(m, p, q, .008, 'chassis', 6) for p, q in zip(L, L[1:])]
    # поперечна цистерна: обичайка, днища з відбортовкою, ложементи, стяжки, горловини
    pr = [(RT, -XT), (RT, XT)]; revolve(m, [(RT, -XT + i * 2 * XT / 4) for i in range(5)], (0, YT, ZT), (1, 0, 0), uvf0, sg, caps=False, face='out')
    for s in (-1, 1):
        revolve(m, [(RT - .002, -.03), (RT + .018, -.03), (RT + .018, .015), (RT, .022), (RT - .03, .012)], (s * XT, YT, ZT), (s, 0, 0), uvf0, sg, caps=False); revolve(m, [(RT - .03, .012), (.45, .032), (.22, .044), (0, .048)], (s * XT, YT, ZT), (s, 0, 0), end_uv, sg, caps=False)
        for r in (.55,): revolve(m, [(RT - .001, -.025), (RT + .008, -.025), (RT + .008, .025), (RT - .001, .025)], (s * r, YT, ZT), (1, 0, 0), flat('chassis'), sg, caps=False, face='out')
        zb = lambda y: ZT - math.sqrt(max(RT ** 2 - (y - YT) ** 2, 0)); ys = np.linspace(YT - .46, YT + .46, 9 if hi else 4)
        for a, b in zip(ys, ys[1:]):
            for d in (-.04, .04): cap(m, [np.array([s * .50 + d, y, z]) for y, z in ((a, 1.33), (b, 1.33), (b, zb(b) + .01), (a, zb(a) + .01))], (np.sign(d), 0, 0), flat('chassis'))
        for e in (0, -1): y = ys[e]; cap(m, [np.array([s * .50 + d, y, z]) for d, z in ((-.04, 1.33), (.04, 1.33), (.04, zb(y) + .01), (-.04, zb(y) + .01))], (0, -1 if e == 0 else 1, 0), flat('chassis'))
        # горловина з відкидними затискачами
        x = s * .48; zt = ZT + RT; revolve(m, [(.21, -.06), (.21, .05), (.235, .055), (.235, .085), (.16, .11), (0, .12)], (x, YT, zt), (0, 0, 1), flat(P), 28 if hi else 8, caps=False, face='out')
        for k in range(4 if hi else 0): a = math.pi / 4 + k * math.pi / 2; c, w = math.cos(a), math.sin(a); tube(m, (x + .235 * c, YT + .235 * w, zt + .02), (x + .235 * c, YT + .235 * w, zt + .13), .011, 'red', 8); tube(m, (x + .24 * c, YT + .24 * w, zt + .128), (x + .13 * c, YT + .13 * w, zt + .135), .011, 'red', 8)
        hi and tube(m, (x - .07, YT, zt + .15), (x + .07, YT, zt + .15), .010, 'steel', 8); hi and [tube(m, (x + q, YT, zt + .10), (x + q, YT, zt + .15), .010, 'steel', 8) for q in (-.07, .07)]
    revolve(m, [(.04, -.05), (.04, .10), (.07, .105), (.07, .14), (0, .17)], (0, YT, ZT + RT), (0, 0, 1), flat('steel'), 16 if hi else 5, caps=False, face='out')
    tube(m, (0, YT - .30, 1.60), (0, YT - .62, 1.53), .05, 'steel', 14 if hi else 5); tube(m, (0, YT - .62, 1.53), (0, 2.02, 1.53), .05, 'steel', 14 if hi else 5); hi and revolve(m, [(.08, -.008), (.09, 0), (.08, .008), (.07, 0)], (0, 2.42, 1.64), (0, 0, 1), flat('red'), 18, caps=False); hi and tube(m, (0, 2.42, 1.55), (0, 2.42, 1.64), .012, 'steel', 8)
    U.extinguisher(m, -1.10, 2.32, ZD, seg); U.extinguisher(m, 1.10, 2.32, ZD, seg); [(boxr(m, s * 1.10 - .075, s * 1.10 + .075, 2.385, 2.40, ZD - .01, ZD + .36, P, .004), [boxr(m, s * 1.10 - .075, s * 1.10 + .075, 2.245, 2.40, z, z + .025, P, .004) for z in (ZD + .10, ZD + .26)]) for s in (-1, 1) if hi]; U.spare(m, .36, 4.165, 1.76, seg); boxr(m, -.10, .80, 4.02, 4.32, .95, 1.01, 'chassis', .01); turret(m, seg)


XO = 1.24


def marks(M, d, rel, pal):
    U.fill_rect(d, 'plate', tuple(int(c * .72) for c in pal['body'])); E = U.Marks(d, EY, EZ); E.panel('crear', .73 - .53, ZT - .075, 1.06, .15, U.text('ВОГНЕНЕБЕЗПЕЧНО', (214, 214, 200), .70))


PAL = {'khaki': dict(T.PAL['khaki'])}


def build(seg):
    Z.LOW = seg <= 6; m = Mesh(); m.glass = Mesh()
    for y in (A.AXF, A.AXM, A.AXR):
        for s in (-1, 1): A.wheel(m, s * A.TR, y, A.R, s, 32 if seg > 12 else seg)
    A.chassis(m, seg); A.front(m, seg); A.cab(m, seg); body(m, seg); g = m.glass; del m.glass; Z.LOW = False; return m, g


def main():
    for v in PAL: A.textures(v, 'tms65', PAL, U.mk(YR, ZZ, marks), YR, ZZ)
    near, far = build(24), build(6)
    for v in PAL:
        lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 600, near), (600, 4000, far))]
        write_obj8(object_path('vehicles/tms65_%s.obj' % v), lods, '../../textures/tms65_%s.png' % v, '../../textures/tms65_NML.png'); print('tms65_%s' % v, [sum(len(g.tris) for g in q) for q in (near, far)])


if __name__ == '__main__': main()
