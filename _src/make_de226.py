"""Шнекороторний снігоочисник ДЕ-226 на Уралі-4320: два шнеки й ротор спереду, кузов силової установки (vehicles/de226_yellow, de226_orange).

Розміри - з габаритного креслення (база 3525 + 1400 мм, довжина 10050, висота 3000), форма - з фото спереду й збоку; лише перегляд, похибка до 3 %.
Шасі й кабіна - make_apa5d, дрібні деталі - make_zil131_airfield. Припущення: ширина захвату 2,6 м, зворотний бік робочого органа, задня решітка радіатора. Без написів і номерів.
Осі: x праворуч, y уперед, z вгору. Запуск: python make_de226.py [тека виводу]"""
import math

import numpy as np

import make_atmz5 as T
from library_paths import object_path
from xpobj import Mesh, write_obj8

U, A, Z = T.U, T.A, T.Z
uv, rext, revolve, tube, boxr, flat, rounded, obox, cap, grid, sweep = U.uv, U.rext, U.revolve, U.tube, U.boxr, U.flat, U.rounded, U.obox, Z.cap, Z.grid, Z.sweep
P = U.PAINT; YB, YF = -.79, 3.94; YR, ZZ = (-.9, 4.0), (1.1, 2.7); XO, ZT = 1.24, 2.50
WH, YA, ZU, ZD, RA = 1.29, 8.74, 1.12, .49, .28; EY, EZ = (7.2, 9.3), (0, 2.2)                # півширина захвату, вісь шнеків, радіус; проєкція щік на ділянку crear
SIDE = [(9.26, 2.13), (8.96, 1.71), (8.96, 1.47), (9.0, .08), (8.64, .06), (7.32, .74), (7.58, .90), (8.28, .95), (8.35, 1.30), (8.58, 1.49)]


def plate_uv(p, n, c): return uv('crear', (p[1] - EY[0]) / (EY[1] - EY[0]), (p[2] - EZ[0]) / (EZ[1] - EZ[0])) if abs(n[0]) > .7 else uv(P, .5, .5)


def uvf0(p, n, c):
    a = np.abs(n); u = (p[1] - YR[0]) / (YR[1] - YR[0]); v = min(max((p[2] - ZZ[0]) / (ZZ[1] - ZZ[0]), .004), .996)
    if a[2] > max(a[0], a[1]): return uv('bodytop', (p[0] + 1.3) / 2.6, u)
    if a[1] > a[0]: return uv('bodyend', ((p[0] if n[1] < 0 else -p[0]) + 1.3) / 2.6, v)
    return uv('body', u if n[0] > 0 else 1 - u, v)


def slab(m, s, poly, x0, x1, uvf):
    """неопукла пласка деталь у площині yz завтовшки x1 - x0: грані вирізанням вух"""
    Q = [np.array(q, float) for q in poly]; cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if sum(Q[i - 1][0] * Q[i][1] - Q[i][0] * Q[i - 1][1] for i in range(len(Q))) < 0: Q = Q[::-1]
    R = list(Q); T3 = []
    while len(R) > 3:
        for i in range(len(R)):
            a, b, c = R[i - 1], R[i], R[(i + 1) % len(R)]
            if cr(a, b, c) > 1e-9 and not any(cr(a, b, q) >= -1e-9 and cr(b, c, q) >= -1e-9 and cr(c, a, q) >= -1e-9 for q in R if q is not a and q is not b and q is not c): T3.append((a, b, c)); R.pop(i); break
        else: raise AssertionError('щока')
    T3.append(tuple(R))
    for x, d in ((x0, -1), (x1, 1)): [cap(m, [np.array([x, *q]) for q in t], (d, 0, 0), uvf) for t in T3]
    for a, b in zip(Q, Q[1:] + Q[:1]): e = b - a; n = np.array([0, e[1], -e[0]]) / np.linalg.norm(e); cap(m, [np.array(v) for v in ((x0, *a), (x1, *a), (x1, *b), (x0, *b))], tuple(n), uvf)


def auger(m, z, s, x0, x1, hi, ph):
    """половина шнека: стрічка навколо вала, навита до середини"""
    n = int((x1 - x0) / .42 * (26 if hi else 8)); F = []
    for i in range(n + 1): t = i / n; a = ph + s * 2 * math.pi * (x1 - x0) / .42 * t; F.append((s * (x1 + (x0 - x1) * t), math.cos(a), math.sin(a)))
    for d in (-1, 1):
        G = [[np.array([x + d * .009, YA + r * c, z + r * w]) for r in (.06, .18, RA)] for x, c, w in F]; grid(m, G, flat('red'), nfix=lambda p, q, d=d: q if q[0] * d > 0 else -q)
    G = [[np.array([x + d * .009, YA + RA * c, z + RA * w]) for d in (-1, 1)] for x, c, w in F]; grid(m, G, flat('red'), nfix=lambda p, q: q if np.dot(q[1:], (p[1] - YA, p[2] - z)) > 0 else -q)


def head(m, seg):
    """робочий орган: щоки, відвал, два шнеки, ротор у кожусі з викидним патрубком, рама навіски"""
    hi = seg > 12; sg = 30 if hi else 9
    for s in (-1, 1):
        slab(m, s, SIDE, *sorted((s * WH, s * (WH + .02))), plate_uv)
        for y, z, r in ((YA, .776, .125), (8.12, .576, .125), (7.765, .776, .125)):                                            # кришки приводу на щоках
            revolve(m, [(r, 0), (r, .022), (r - .02, .030), (0, .030)], (s * (WH + .02), y, z), (s, 0, 0), flat(P), 24 if hi else 8, caps=False, face='out')
            for k in range(8 if hi else 0): a = k * math.pi / 4; revolve(m, [(.010, 0), (.010, .012), (0, .012)], (s * (WH + .048), y + (r - .035) * math.cos(a), z + (r - .035) * math.sin(a)), (s, 0, 0), flat('steel'), 6, caps=False, face='out')
        for z in (ZU, ZD): revolve(m, [(.075, 0), (.075, .03), (.05, .045), (0, .045)], (s * (WH + .02), YA, z), (s, 0, 0), flat('chassis'), 16 if hi else 6, caps=False, face='out')
        boxr(m, *sorted((s * (WH - .10), s * (WH + .03))), 8.30, 8.92, .0, .07, 'chassis', .012)                              # лижа
        slab(m, s, [(9.02, .10), (8.94, .10), (8.94, 1.45), (9.02, 1.45)], *sorted((s * (WH + .02), s * (WH + .034))), flat('steel'))   # ніж щоки
    W = [(9.10, 1.93), (8.94, 1.69), (8.60, 1.47), (8.42, 1.32), (8.38, 1.15), (8.38, .34), (8.46, .17), (8.64, .09), (9.00, .07)]      # відвал: лист із двома боками
    Wn = [np.array([0, -(zb - za), yb - ya]) / math.hypot(yb - ya, zb - za) for (ya, za), (yb, zb) in zip(W, W[1:])]; Wo = []
    for k, (ya, za) in enumerate(W): n = Wn[max(k - 1, 0)] + Wn[min(k, len(Wn) - 1)]; n /= np.linalg.norm(n); Wo.append(np.array([0, ya, za]) - n * .012 / np.dot(n, Wn[min(k, len(Wn) - 1)]))   # тильний бік зі спільними ребрами, без щілин на згинах
    X = np.array([WH, 0, 0])
    for k, n in enumerate(Wn):
        a, b = np.array([0, *W[k]]), np.array([0, *W[k + 1]]); cap(m, [a - X, a + X, b + X, b - X], tuple(n), flat(P)); cap(m, [Wo[k] - X, Wo[k] + X, Wo[k + 1] + X, Wo[k + 1] - X], tuple(-n), flat(P))
    boxr(m, -WH, WH, 8.97, 9.03, .05, .08, 'steel', .004); tube(m, (-WH, 9.10, 1.935), (WH, 9.10, 1.935), .022, P, 10 if hi else 4)
    for z in (ZU, ZD):
        tube(m, (-WH, YA, z), (WH, YA, z), .06, 'chassis', 18 if hi else 6)
        for s in (-1, 1): auger(m, z, s, .24, WH - .02, hi, 0 if z == ZU else 1.6)
        for k in range(4): a = math.pi * k / 2 + .4; obox(m, (0, YA + .17 * math.cos(a), z + .17 * math.sin(a)), (.20, 0, 0), (0, .12 * math.cos(a), .12 * math.sin(a)), (0, -.008 * math.sin(a), .008 * math.cos(a)), 'red')   # лопаті посередині
    for s in (-1, 1):                                                                        # розкоси вала
        tube(m, (s * .62, 8.39, .80), (s * .62, YA - .02, ZU), .022, P, 8 if hi else 4); tube(m, (s * .62, 8.39, .80), (s * .62, YA - .02, ZD), .022, P, 8 if hi else 4)
    zr = .80; O = (0, 8.40, zr)                                                                # ротор
    revolve(m, [(.50, -.02), (.50, .02), (.46, .025), (.45, -.01)], O, (0, 1, 0), flat(P), sg + 6, caps=False); revolve(m, [(0, .004), (.47, .004)], O, (0, 1, 0), flat('dark'), sg + 6, caps=False, face=1)
    revolve(m, [(.11, 0), (.11, .06), (.07, .10), (0, .11)], O, (0, 1, 0), flat('red'), 18 if hi else 6, caps=False, face='out')
    for k in range(6): a = k * math.pi / 3; e = np.array([math.cos(a), 0, math.sin(a)]); t = np.array([-e[2], 0, e[0]]); obox(m, np.array(O) + e * .27 + (0, .035, 0), e * .17, (0, .028, 0), t * .008, 'red')
    revolve(m, [(.50, -.02), (.53, -.02), (.53, .30), (.48, .33), (0, .33)], (0, 8.37, zr), (0, -1, 0), flat(P), sg + 6, caps=False, face='out')     # кожух
    for r in (.535,) if hi else (): revolve(m, [(r - .01, .13), (r + .012, .13), (r + .012, .17), (r - .01, .17)], (0, 8.37, zr), (0, -1, 0), flat(P), sg + 6, caps=False, face='out')
    sec = rounded([(-.15, -.17), (.15, -.17), (.15, .17), (-.15, .17)], .03, 2 if hi else 1)                                       # викидний патрубок
    L = [np.array(q) for q in ((.36, 8.21, 1.05), (.36, 8.21, 1.48), (.42, 8.21, 1.72), (.60, 8.21, 1.92), (.88, 8.21, 2.02))]
    for a, b, k in zip(L, L[1:], range(9)): ph0, ph1 = ((b - a)[0], (b - a)[2]), 0
    ang = [0, .12, .50, .95, 1.22]; G = [[p + np.array([u * math.cos(a), v, -u * math.sin(a)]) for u, v in sec] for p, a in zip(L, ang)]
    grid(m, G, flat(P), close_j=True, nfix=lambda p, n: n if np.dot(n, p - L[int(np.argmin([np.linalg.norm(p - q) for q in L]))]) >= 0 else -n)
    cap(m, [p * .999 + L[-1] * .001 for p in G[-1]], (math.sin(1.22), 0, math.cos(1.22)), flat('dark'))
    for p, a in ((L[1], .06), (L[3], .95), (L[4], 1.22)): q = [p + np.array([u * 1.06 * math.cos(a), v * 1.06, -u * 1.06 * math.sin(a)]) for u, v in sec]; [tube(m, i, j, .014, P, 6) for i, j in zip(q, q[1:] + q[:1])]
    # редуктор, карданний вал, рама навіски
    boxr(m, -.20, .20, 7.86, 8.06, .60, 1.0, 'chassis', .03); revolve(m, [(.13, 0), (.13, .06), (.07, .09), (.07, .14)], (0, 7.87, zr), (0, -1, 0), flat('chassis'), 18 if hi else 6, caps=False); tube(m, (0, 7.76, zr), (0, 6.95, zr + .02), .05, 'chassis', 16 if hi else 5)
    for y in (7.70, 7.02): revolve(m, [(.075, -.04), (.075, .04)], (0, y, zr + .01), (0, 1, 0), flat('steel'), 14 if hi else 5)
    for s in (-1, 1):
        x = s * .66; boxr(m, x - .05, x + .05, 7.60, 7.70, .66, 1.74, P, .01); boxr(m, x - .04, x + .04, 7.68, 8.40, .70, .82, P, .01)
        boxr(m, x - .05, x + .05, 7.10, 7.64, .66, .80, 'chassis', .01)                                                   # опора до рами машини під бампером
        tube(m, (x, 7.68, 1.66), (x, 8.40, 1.22), .030, P, 10 if hi else 4); tube(m, (x, 8.05, .80), (x, 8.05, 1.43), .022, P, 8 if hi else 4)
        a, b = np.array([s * .565, 7.69, 1.60]), np.array([s * .565, 8.40, 1.0]); tube(m, a, a + (b - a) * .58, .045, 'chassis', 14 if hi else 5); tube(m, a + (b - a) * .56, b, .024, 'chrome', 12 if hi else 4)
        boxr(m, s * .565 - .05, s * .565 + .05, 8.33, 8.40, .94, 1.06, 'chassis', .008)
        if hi: H = [(s * .61, 7.66, 1.30), (s * .55, 7.95, 1.02), (s * .55, 8.15, 1.02), (s * .565, 8.36, .97)]; [tube(m, p, q, .012, 'black', 6) for p, q in zip(H, H[1:])]
        tube(m, (s * 1.12, 8.60, 1.46), (s * 1.12, 8.40, 1.22), .02, P, 8)
    for z in (1.64, .72): boxr(m, -.66, .66, 7.61, 7.69, z - .045, z + .045, P, .01)
    for s in (-1, 1): tube(m, (s * 1.20, 8.62, 1.45), (s * 1.20, 8.62, 2.02), .012, 'steel', 6); revolve(m, [(.03, 0), (.03, .05), (0, .06)], (s * 1.20, 8.62, 2.0), (0, 0, 1), flat('red'), 10 if hi else 4, caps=False)   # габаритні віхи


def body(m, seg, uvf):
    hi = seg > 12; nr = 2 if hi else 1
    rext(m, rounded([(-XO, 1.30), (XO, 1.30), (XO, ZT), (-XO, ZT)], .04, 3 if hi else 1), YB, YF, .02, uvf, 'y', nr); rext(m, rounded([(-XO - .03, ZT - .045), (XO + .03, ZT - .045), (XO + .03, ZT + .03), (-XO - .03, ZT + .03)], .02, 2), YB - .03, YF + .02, .01, uvf, 'y', nr)
    for s in (-1, 1):
        boxr(m, s * .46 - .045, s * .46 + .045, YB + .08, 3.90, 1.13, 1.31, 'chassis', .01); boxr(m, *sorted((s * .90, s * (XO + .02))), YB - .01, YF, 1.255, 1.315, 'chassis', .008)
        for k, (y0, y1) in enumerate(((2.53, 3.79), (1.09, 2.31), (-.35, .87))):
            U.door(m, s, [(y0, 1.43), (y1, 1.43), (y1, 2.36), (y0, 2.36)], XO, uvf, hi); [tube(m, (s * (XO + .012), y - .06, 2.375), (s * (XO + .012), y + .06, 2.375), .012, P, 8) for y in (y0 + .22, y1 - .22) if hi]; [U.latch(m, s, y, 1.50, XO + .012, hi) for y in (y0 + .30, y1 - .30)]
            if k == 1 or (k == 2 and s > 0): U.louvres(m, (s * (XO + .016), (y0 + y1) / 2, 1.97), (0, 1, 0), (0, 0, 1), (s, 0, 0), y1 - y0 - .30, .52, 12, hi)
        for y in (.0, 1.8, 3.4): boxr(m, *sorted((s * .50, s * 1.20)), y - .03, y + .03, 1.22, 1.30, 'chassis', .005)
        for y in (3.215, -.02): obox(m, (s * 1.0, y, .86), (.20, 0, 0), (0, .004, 0), (0, 0, .32), 'rubber'); boxr(m, *sorted((s * .78, s * 1.22)), y - .015, y + .015, 1.10, 1.26, 'chassis', .004)
        boxr(m, *sorted((s * .84, s * 1.22)), YB + .02, YB + .11, 1.12, 1.245, 'black', .01)
        for x, c in ((s * 1.13, 'amber'), (s * .95, 'red')): revolve(m, [(.048, 0), (.048, .012), (.036, .026), (0, .031)], (x, YB + .02, 1.182), (0, -1, 0), flat(c), 20 if hi else 6, caps=False)
        for y in (-.3, 1.7, 3.6) if hi else (): revolve(m, [(.030, 0), (.030, .006), (0, .009)], (s * (XO + .02), y, 1.285), (s, 0, 0), flat('amber'), 14, caps=False)
    # задня стінка: решітка радіатора в рамі; буксирна балка
    if hi: [boxr(m, x - .03, x + .03, YB - .03, YB + .01, 1.50, 2.34, P, .006) for x in (-.98, .98)]
    U.louvres(m, (0, YB - .006, 1.92), (1, 0, 0), (0, 0, 1), (0, -1, 0), 1.90, .78, 16, hi); [boxr(m, -1.01, 1.01, YB - .03, YB + .01, z - .03, z + .03, P, .006) for z in (1.51, 2.33)]
    boxr(m, -1.10, 1.10, YB + .04, YB + .14, 1.0, 1.13, 'chassis', .012); [boxr(m, s * .46 - .04, s * .46 + .04, YB + .06, .10, 1.02, 1.15, 'chassis', .008) for s in (-1, 1)]; tube(m, (0, YB + .05, 1.06), (0, YB - .06, 1.06), .03, 'chassis', 10 if hi else 4)
    if hi: L = [(0, YB - .06 - .05 * math.sin(a), 1.06 + .05 * math.cos(a)) for a in np.linspace(0, 2 * math.pi, 15)]; [tube(m, p, q, .014, 'chassis', 8) for p, q in zip(L, L[1:])]
    # вихлоп, горловина, люк на даху
    zt = ZT + .03; revolve(m, [(.075, -.02), (.075, .02), (.055, .03), (.055, .26)], (.70, 2.9, zt), (0, 0, 1), flat('chassis'), 18 if hi else 6, caps=False); tube(m, (.70, 2.9, zt + .24), (.70, 2.74, zt + .33), .055, 'chassis', 18 if hi else 6)
    rext(m, rounded([(-.62, zt - .01), (.40, zt - .01), (.40, zt + .04), (-.62, zt + .04)], .01, 1), .70, 2.30, .008, uvf, 'y', 1); [boxr(m, x - .04, x + .04, .68, .74, zt, zt + .055, 'steel', .006) for x in (-.4, .2) if hi]
    revolve(m, [(.07, -.02), (.07, .05), (.09, .055), (.09, .08), (0, .09)], (-.85, 3.3, zt), (0, 0, 1), flat('steel'), 18 if hi else 6, caps=False, face='out')
    for s in (-1, 1): pts = [(s * 1.10, .0, zt), (s * 1.10, .0, zt + .10), (s * 1.10, 3.5, zt + .10), (s * 1.10, 3.5, zt)]; [tube(m, p, q, .013, P, 8 if hi else 4) for p, q in zip(pts, pts[1:])]; [tube(m, (s * 1.10, y, zt), (s * 1.10, y, zt + .10), .011, P, 8) for y in (1.1, 2.3) if hi]
    U.spare(m, .36, 4.165, 1.74, seg); boxr(m, -.10, .80, 4.02, 4.32, .95, 1.01, 'chassis', .01)
    # маячок і робочі фари на даху кабіни
    zb = 2.725; revolve(m, [(.085, -.01), (.085, .025), (.07, .03)], (0, 4.75, zb), (0, 0, 1), flat('black'), 18 if hi else 6, caps=False); revolve(m, [(.068, .025), (.066, .10), (.05, .135), (0, .145)], (0, 4.75, zb), (0, 0, 1), flat('amber'), 18 if hi else 6, caps=False, face='out')
    for s in (-1, 1):
        c = np.array([s * .66, 5.0, 2.87]); tube(m, (s * .66, 5.0, 2.70), (s * .66, 5.0, 2.80), .014, 'chassis', 8); revolve(m, [(0, -.10), (.05, -.09), (.095, -.03), (.10, .02), (.09, .03)], c, (0, 1, 0), flat('black'), 22 if hi else 7, caps=False, face='out'); revolve(m, [(.09, .025), (.055, .042), (0, .047)], c, (0, 1, 0), flat('lens_w'), 22 if hi else 7, caps=False)
    head(m, seg)


def marks(M, d, rel, pal):
    x, y, w, h = A.REG['crear']; sx, sy = w / (EY[1] - EY[0]), h / (EZ[1] - EZ[0]); st = .16                     # косі смуги на задній нижній частині щік
    d.rectangle([x, y, x + w - 1, y + h - 1], fill=pal['body'])
    from PIL import Image, ImageDraw
    K = 4; im = Image.new('L', (w * K, h * K)); D = ImageDraw.Draw(im); Q = lambda a, b: ((a - EY[0]) * sx * K, (EZ[1] - b) * sy * K)
    for k in range(-10, 16): a = 7.0 + k * st * 2; D.polygon([Q(a, 0), Q(a + st, 0), Q(a + st + 1.0, 1.0), Q(a + 1.0, 1.0)], fill=255)
    msk = Image.new('L', im.size); ImageDraw.Draw(msk).polygon([Q(a, b) for a, b in ((8.93, 1.44), (8.93, .10), (8.64, .08), (7.36, .75), (7.60, .88), (8.31, .93), (8.38, 1.28), (8.60, 1.44))], fill=255)
    im = Image.fromarray(np.minimum(np.asarray(im), np.asarray(msk))).resize((w, h), Image.LANCZOS); M.im.paste(Image.new('RGBA', (w, h), (26, 26, 24, 255)), (x, y), im)


PAL = {'yellow': {'cab': (222, 160, 24), 'body': (222, 160, 24), 'rim': (54, 54, 52), 'bumper': (40, 40, 40), 'wear': .9}, 'orange': {'cab': (206, 92, 28), 'body': (206, 92, 28), 'rim': (40, 40, 40), 'bumper': (40, 40, 40), 'wear': .7}}


def build(seg, uvf):
    Z.LOW = seg <= 6; m = Mesh(); m.glass = Mesh()
    for y in (A.AXF, A.AXM, A.AXR):
        for s in (-1, 1): A.wheel(m, s * A.TR, y, A.R, s, 32 if seg > 12 else seg)
    A.chassis(m, seg); A.front(m, seg); A.cab(m, seg); body(m, seg, uvf); g = m.glass; del m.glass; Z.LOW = False; return Z.tidy(m), g


def main():
    for v in PAL: A.textures(v, 'de226', PAL, U.mk(YR, ZZ, marks), YR, ZZ)
    near, far = build(24, uvf0), build(6, uvf0)
    for v in PAL:
        lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 300, near), (300, 4000, far))]
        write_obj8(object_path('vehicles/de226_%s.obj' % v), lods, '../../textures/de226_%s.png' % v, '../../textures/de226_NML.png'); print('de226_%s' % v, [sum(len(g.tris) for g in q) for q in (near, far)])


if __name__ == '__main__': main()
