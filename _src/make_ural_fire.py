"""Пожежна автоцистерна АЦ-40 на шасі Урал: vehicles/ac40_ural_red і ac40_ural_khaki.

Вигляд - за фото машин АЦ-40(375) з усіх боків (uncle-vova.com, scalemodels.ru; лише перегляд). Шасі, передок і передня кабіна - make_apa5d (за кресленням Урал-4320).
Припущення: креслень надбудови немає, розміри виведено з фото за базою шасі (похибка до 7 %); шини й передок від Урал-4320, у 375-го вони майже такі самі.
Номерів, написів і емблем немає. Осі: x праворуч, y вперед, z вгору. Запуск: python make_ural_fire.py [тека виводу]"""
import math

import numpy as np

import make_apa5d as A
from library_paths import object_path
from xpobj import Mesh, write_obj8

Z = A.Z; uv, grid, cap, rext, revolve, tube, boxr, flat, rounded, sweep = Z.uv, Z.grid, Z.cap, Z.rext, Z.revolve, Z.tube, Z.boxr, Z.flat, Z.rounded, Z.sweep
V, PT = np.array, 'cabpaint'
for i_, n_ in enumerate(('blue', 'plate')): A.REG[n_] = (1408 + (4 + i_) * 64, 320 + 2 * 64, 64, 64)
Y0, YB, YC = -.35, 3.08, 4.50                                                              # задок, стик кузова з другою кабіною, стик кабін
WB, ZB, WC, ZC = 1.235, 2.46, .957, 2.732                                                   # півширина й дах кузова, те саме для другої кабіни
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


def half_crew(y, e=0.):
    zb = zbot(y); w = WC - e; z1 = ZC - e
    return [(w, zb), (w, (zb + 2.0) / 2), (w, 2.0), (w, 2.30), (w, 2.575)] + [(w - .115 + .115 * math.cos(t), z1 - .115 - .04 + .115 * math.sin(t)) for t in np.radians([22, 45, 67, 90])] + [(w * .5, z1 - .008), (0, z1)]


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


def window(m, s, y0, y1, z0, z1):
    q = rounded([(y0, z0), (y1, z0), (y1, z1), (y0, z1)], .05, 1 if Z.LOW else 4); x = s * WC; n = (s, 0, 0)
    cap(m, [V([x + s * .004, a, b]) for a, b in q], n, flat('dark')); cap(m.glass, [V([x + s * .012, a, b]) for a, b in q], n, flat('glass'))
    if not Z.LOW: [tube(m, (x + s * .006, *a), (x + s * .006, *b), .014, 'black', 6, caps=False) for a, b in zip(q, q[1:] + q[:1])]


def body(m, seg):
    hi = seg > 12; sg = 20 if hi else 6
    ys = [Y0 + .05, .0, .24, .32, .40, .45, .50, 1.2, 2.0, 2.7, YB] if hi else [.24, .42, YB]; loft(m, half_body, [(Y0, .05), (Y0 + .015, .015)] + [(y, 0.) for y in ys] if hi else [(Y0, .02)] + [(y, 0.) for y in ys])
    loft(m, half_crew, [(y, 0.) for y in ((YB - .02, 3.12, 3.17, 3.22, 3.34, 3.46, 4.0, 4.32, YC) if hi else (YB - .02, 3.17, 3.46, 4.32, YC))])
    boxr(m, -.74, .74, .10, 4.30, 1.10, 1.40, 'chassis', .01)                               # основа цистерни й підлога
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
        for y in (3.50, 4.36) if hi else (): boxr(m, *sorted((s * (WC - .002), s * (WC + .004))), y - .005, y + .005, 1.12, 2.575, 'dark', .001)
        if hi: boxr(m, *sorted((s * (WC - .002), s * (WC + .004))), 3.50, 4.36, 2.565, 2.575, 'dark', .001); [boxr(m, *sorted((s * (WC - .004), s * (WC + .022))), 4.365, 4.395, q - .05, q + .05, PT, .006) for q in (1.45, 2.15)]; boxr(m, *sorted((s * (WC + .002), s * (WC + .032))), 3.56, 3.69, 1.94, 1.965, 'chrome', .006)
        window(m, s, 3.66, 4.24, 2.10, 2.54); boxr(m, *sorted((s * .86, s * 1.12)), 3.46, 4.50, .60, .635, 'plate', .006); tread(m, *sorted((s * .87, s * 1.11)), 3.47, 4.49, .6365)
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
    k = len(m.tris); A.chassis(m, seg); tidy(m, k); A.front(m, seg); A.cab(m, seg); body(m, seg); g = m.glass; del m.glass; Z.LOW = False; return m, g


PAL = {'red': {'cab': (172, 30, 24), 'body': (172, 30, 24), 'rim': (150, 28, 24), 'bumper': (222, 222, 216), 'white': True, 'wear': .45},
       'khaki': {'cab': (86, 94, 62), 'body': (86, 94, 62), 'rim': (64, 70, 52), 'bumper': (44, 46, 40), 'white': False}}


def marks(d, rel, P):
    def rect(name, u0, u1, v0, v1, col): x, y, w, h = A.REG[name]; d.rectangle([x + u0 * w, y + h - v1 * h, x + u1 * w - 1, y + h - v0 * h - 1], fill=col)
    for n, col in (('bumper', P['bumper']), ('blue', (24, 60, 190)), ('plate', (140, 142, 140))): rect(n, 0, 1, 0, 1, col)
    if P['white']:
        wh = (222, 222, 216); v = lambda z: (z - ZR[0]) / (ZR[1] - ZR[0]); u = lambda y: (y - YR[0]) / (YR[1] - YR[0]); rect('body', 0, u(YB - .01), v(1.80), v(2.02), wh)
        x, y, w, h = A.REG['cab']; d.polygon([(x + (p - 4.2) / 3.6 * w, y + h - q / 2.9 * h) for p, q in ((4.73, .80), (5.215, .80), (5.22, .95), (5.32, 1.10), (5.45, 1.32), (5.58, 1.50), (5.58, 2.17), (5.37, 2.60), (4.73, 2.60))], fill=wh)      # двері без крила й стояка
        for x in (-.20, .06): rect('bodyend', (x + 1.25) / 2.5, (x + 1.39) / 2.5, v(1.25), v(2.32), wh)
    x, y, w, h = A.REG['plate']
    for i in range(0, w, 8):
        for j in range(0, h, 8): q = 2 if (i + j) // 8 % 2 else -2; d.line([(x + i + 2, y + j + 4 - q), (x + i + 6, y + j + 4 + q)], fill=(176, 178, 176), width=1)


def main():
    for v in PAL: A.textures(v, 'ac40_ural', PAL, marks, YR, ZR)
    near, far = build(24), build(6); Q = V([p[0] for t in near[0].tris for p in t]); print([sum(len(q.tris) for q in x) for x in (near, far)], Q.min(0).round(2), Q.max(0).round(2))
    for v in PAL: write_obj8(object_path('vehicles/ac40_ural_%s.obj' % v), [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 400, near), (400, 4000, far))], '../../textures/ac40_ural_%s.png' % v, '../../textures/ac40_ural_NML.png')


if __name__ == '__main__': main()
