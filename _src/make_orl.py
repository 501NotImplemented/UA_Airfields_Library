"""Аеродромний оглядовий радіолокатор у 20-футовому контейнері з решітчастим дзеркалом, тип «Іртиш» (navaids/radar_orl*).

Форма й пропорції - за шістьма фото (вигляд спереду, три чверті, ззаду; лише перегляд); масштаб за контейнером 6,06 x 2,44 x 2,59 м: дзеркало 7,4 x 3,9 м.
radar_orl - на бетонних балках, radar_orl_tower - на сталевій естакаді 6 м зі сходами; *_rot - антена обертається, 10 об/хв.
Припущення: естакада, тильні ферми дзеркала й обладнання на бортах узагальнені; написів немає.
Осі: x праворуч, y вперед, z вгору; вісь антени на y = YA. Запуск: python make_orl.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
import make_stand_equipment as E
from airframe import Skin, sdf, soft
from asset_kit import Kit, Mesh, face, moved, sheet, turn
from library_paths import object_path
from make_stand_equipment import box, pipe
from xpobj import write_obj8

REG = {'sideL': (0, 0, 1024, 440), 'sideR': (1024, 0, 1024, 440), 'door': (0, 444, 420, 440), 'back': (424, 444, 420, 440), 'roof': (848, 444, 1024, 420), 'netR': (0, 888, 256, 256), 'netW': (260, 888, 256, 256), 'ribR': (520, 888, 700, 64), 'ribW': (520, 956, 700, 64),
       'red': (1224, 888, 820, 60), 'white': (1224, 952, 820, 60), 'steel': (1224, 1016, 600, 40), 'grey': (520, 1024, 700, 60), 'deck': (520, 1088, 256, 128), 'conc': (780, 1088, 400, 128), 'lred': (1184, 1088, 64, 64), 'dark': (1252, 1088, 64, 64), 'cabinet': (1320, 1060, 256, 160), 'rubber': (1184, 1156, 64, 64)}
K = Kit('radar_orl', REG, 2048, 1224, ('red', 'white', 'grey', 'steel', 'conc'), 31)
RED, WHITE = (158, 30, 26), (208, 206, 198)
L, W, H = 6.06, 2.44, 2.59; YA, Z0 = 1.55, .32                                                # контейнер; вісь антени, низ контейнера над опорою
F, XE, HD, ZV = 2.9, 3.70, 3.90, .55                                                          # дзеркало: фокус, півширина, висота, висота вершини
X1, X2, XM, XC, PLAIN = 1.06, 2.06, 2.88, .86, False                                         # ребра, місце бічної колони; PLAIN - ґратчасті ребра й без блока за сіткою (make_drl7)
XB = (-XE, -X2, -X1, X1, X2, XE); BZ = 1.32                                       # межі панелей; низ дзеркала над дахом
TOW = 5.6                                                                                     # настил естакади
SPIN = ['ANIM_begin', 'ANIM_trans\t0\t0\t%.2f\t0\t0\t%.2f\t0\t0\tno_ref' % (-YA, -YA), 'ANIM_rotate_begin\t0\t1\t0\tsim/time/total_running_time_sec', 'ANIM_rotate_key\t0\t0', 'ANIM_rotate_key\t6\t-360', 'ANIM_keyframe_loop\t6', 'ANIM_rotate_end']


def grid(k, l, h): w, q = REG[k][2:]; return np.meshgrid((np.arange(w) + .5) / w * l, h - (np.arange(q) + .5) / q * h)


def textures():
    red, white = np.array(RED, float), np.array(WHITE, float)
    for k, l, bars in (('sideL', L, (.9, 1.75, 2.75, 3.7, 4.6, 5.35)), ('sideR', L, (.9, 1.75, 2.75, 3.7, 4.6, 5.35)), ('back', W, (.82, 1.62)), ('roof', L, (1.5, 3.0, 4.5)), ('door', W, (.82, 1.62))):
        K.paint(k, RED, 2.1, .05, 90, 0, .2 if k != 'roof' else 0); S = Skin(K, k); u, t = grid(k, l, H if k != 'roof' else W); n = np.searchsorted(bars, u); S.area((n % 2 == 1) * .97, white * (1 + K.n(k, 20)[..., None] * .02))
        S.dirt(np.clip((.5 - t) * .30 + K.n(k, 26, 9) * .05, 0, .3) if k != 'roof' else np.clip(K.n(k, 14) * .12 + .16, 0, .4), (116, 106, 90)); S.area(np.clip(K.n(k, 70, 3) * .5 - .55, 0, 1) * np.clip(t / H, 0, 1) * .5, (112, 62, 38))
        if k == 'door':
            S.line(u - W / 2, .010, .7, -3)
            for s in (-1, 1): S.line(sdf([(W / 2 + s * .04, .14), (W / 2 + s * 1.10, .14), (W / 2 + s * 1.10, H - .14), (W / 2 + s * .04, H - .14)], u, t), .008, .45, -1.6)
            for a in (.52, .98, 1.44, 1.90): S.rel[:] += soft(.10 - np.abs(t - a - .2), .03) * 2.5; S.line(np.abs(t - a - .2) - .10, .006, .18, 0)
        if k == 'roof': S.rel[:] += np.sin(u / .21 * 2 * math.pi) * 1.4
    for k, c in (('red', RED), ('white', WHITE), ('grey', (92, 96, 96))): K.paint(k, c, 2.1, .05, 90, 0, .15)
    K.paint('steel', (142, 142, 138), 2.0, .05, 130, 130); K.concrete('conc', (150, 147, 138), .5); K.paint('cabinet', (176, 178, 172), 2.2, .07, 80, 0, .25); S = Skin(K, 'cabinet'); u, t = grid('cabinet', 1., .65)
    S.line(sdf([(.05, .05), (.48, .05), (.48, .60), (.05, .60)], u, t), .006, .6, 2); S.area(soft(-sdf([(.56, .10), (.94, .10), (.94, .55), (.56, .55)], u, t), .006) * ((t % .045) < .020) * .9, (34, 34, 33))
    for k, c in (('netR', RED), ('netW', WHITE)):                                             # сітка: часті горизонтальні дроти, рідші вертикальні
        K.fill(k, np.asarray(c) * .92, 70, 0); w, h = REG[k][2:]; y, x = np.mgrid[0:h, 0:w]; a = np.where((y % 16 < 5) | (x % 64 < 6), 235, 40); K.cut(K.alpha, k)[:] = a
    for k, c in (('ribR', RED), ('ribW', WHITE)):                                             # ребра з круглими отворами
        K.paint(k, c, 2.2, .04, 90); u, t = grid(k, 8.75 / .24, 1.); q = np.hypot((u % 1.6) - .8, (t - .5)) - .30; S = Skin(K, k); S.line(q, .07, .25, -1.5); K.cut(K.alpha, k)[q < 0] = 0
    K.paint('deck', (104, 106, 102), 1.9, .12, 60, 60); w, h = REG['deck'][2:]; y, x = np.mgrid[0:h, 0:w]; a = (((x // 8 + y // 8) % 2 == 0) & (np.abs((x % 8) - 4) + np.abs((y % 8) - 4) < 4)); K.cut(K.rgb, 'deck')[a] *= 1.22; K.cut(K.rel, 'deck')[:] += a * 1.2
    for k, c, g in (('lred', (176, 22, 16), 220), ('dark', (22, 22, 21), 15), ('rubber', (40, 40, 39), 30)): K.fill(k, c, g)
    K.save(alpha=True)


# ---------------------------------------------------------------- контейнер
def corr(m, o, d, l, n, reg, u0, U, zl, zh, per=.2755):
    """профільований борт від точки o уздовж d; n - назовні, виступи 36 мм"""
    o, d, n = (np.asarray(a, float) for a in (o, d, n)); Q = [(0, .0)]; c = max(1, round(l / per)); p = l / c
    if Z.LOW: Q = [(0, 0), (l, 0)]
    else:
        Q = []
        for i in range(c): Q += [(i * p, -.036), (i * p + p * .12, 0), (i * p + p * .50, 0), (i * p + p * .62, -.036)]
        Q.append((l, -.036))
    for (a, e), (b, f) in zip(Q, Q[1:]):
        A, B = o + d * a + n * e, o + d * b + n * f; g = B - A; nn = np.cross(g, (0, 0, 1)); nn = nn / np.linalg.norm(nn); nn = nn if nn @ n > 0 else -nn; P = [A + (0, 0, zl), B + (0, 0, zl), B + (0, 0, zh), A + (0, 0, zh)]
        uv = [Z.uv(reg, (u0 + U * q) if U > 0 else (u0 + U * q), v) for q, v in ((a, (zl) / H), (b, (zl) / H), (b, (zh) / H), (a, (zh) / H))]; k = 1 if np.cross(P[1] - P[0], P[2] - P[0]) @ nn > 0 else -1; face(m, P[::k], nn, uv[::k])


def container(m, zb):
    lo = Z.LOW; a = Mesh(); x, y = W / 2, L / 2; p = .085
    corr(a, (x - .02, -y + p, 0), (0, 1, 0), L - 2 * p, (1, 0, 0), 'sideR', p / L, 1 / L, .14, H - .10); corr(a, (-x + .02, -y + p, 0), (0, 1, 0), L - 2 * p, (-1, 0, 0), 'sideL', 1 - p / L, -1 / L, .14, H - .10)
    corr(a, (-x + p, -y + .02, 0), (1, 0, 0), W - 2 * p, (0, -1, 0), 'back', p / W, 1 / W, .14, H - .10)
    face(a, [(x - p, y - .03, .12), (-x + p, y - .03, .12), (-x + p, y - .03, H - .08), (x - p, y - .03, H - .08)], (0, 1, 0), [Z.uv('door', *q) for q in ((p / W, .05), (1 - p / W, .05), (1 - p / W, .97), (p / W, .97))])
    face(a, [(-x + .04, -y + .04, H - .015), (x - .04, -y + .04, H - .015), (x - .04, y - .04, H - .015), (-x + .04, y - .04, H - .015)], (0, 0, 1), [Z.uv('roof', *q) for q in ((0, 0), (0, 1), (1, 1), (1, 0))])
    for s in (-1, 1):
        for e in (-1, 1):
            box(a, *sorted((s * x, s * (x - p))), *sorted((e * y, e * (y - p))), .10, H - .10, 'red', .008)
            for z in (0, H - .118): box(a, *sorted((s * (x + .004), s * (x - .160))), *sorted((e * (y + .004), e * (y - .175))), z, z + .118, 'red', .010)
        box(a, *sorted((s * x, s * (x - .06))), -y + p, y - p, .02, .15, 'red', .006); box(a, *sorted((s * x, s * (x - .06))), -y + p, y - p, H - .11, H, 'red', .006); box(a, -x + p, x - p, *sorted((s * y, s * (y - .06))), .02, .13, 'red', .006); box(a, -x + p, x - p, *sorted((s * y, s * (y - .06))), H - .11, H, 'red', .006)
    if not lo:
        for q in (-.82, -.34, .34, .82):                                                      # замки дверей контейнера
            pipe(a, [(q, y - .005, .10), (q, y - .005, H - .06)], .017, 'steel', 8); [box(a, q - .045, q + .045, y - .03, y + .012, z - .03, z + .03, 'steel', .006) for z in (.30, .95, 1.65, 2.30)]; h = .16 if q < 0 else -.16; pipe(a, [(q, y + .004, 1.12), (q, y + .03, 1.12), (q + h * 1.6, y + .03, 1.08)], .012, 'steel', 8, bend=.01)
        for s in (-1, 1): [box(a, *sorted((s * (x + .006), s * (x - .05))), y - .035, y + .012, z - .06, z + .06, 'red', .008) for z in (.35, .95, 1.60, 2.25)]
    # двері в борту, кондиціонер, щит, труба вентиляції
    box(a, x - .03, x + .022, -1.25, -.37, .16, 2.18, 'red', .012)
    if not lo:
        pipe(a, [(x + .024, -1.28, .14), (x + .024, -1.28, 2.21), (x + .024, -.34, 2.21), (x + .024, -.34, .14)], .016, 'red', 8, bend=.02); pipe(a, [(x + .02, -.47, 1.14), (x + .065, -.47, 1.14), (x + .065, -.59, 1.14)], .011, 'steel', 8, bend=.01)
        [box(a, x + .01, x + .05, -1.31, -1.23, z - .05, z + .05, 'steel', .008) for z in (.4, 1.2, 1.95)]
    for yy, z, sx, reg in ((.60, 1.50, 1, 'cabinet'), (.85, 1.55, -1, 'cabinet'), (-.85, 1.0, -1, 'cabinet')):
        x0, x1 = sorted((sx * (x - .02), sx * (x + .30))); box(a, x0, x1, yy - .5, yy + .5, z - .325, z + .325, 'white', .015); f = sx * (x + .3015); P = [(f, yy - .49, z - .315), (f, yy + .49, z - .315), (f, yy + .49, z + .315), (f, yy - .49, z + .315)]; U = [Z.uv(reg, *q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))]; k = sx; face(a, P[::k], (sx, 0, 0), U[::k])
        if not lo: [pipe(a, [(sx * (x + .02), yy + q, z - .33), (sx * (x + .28), yy + q, z - .33), (sx * (x + .28), yy + q, z - .34)], .012, 'steel', 6, bend=.01) for q in (-.4, .4)]
    turn(a, [(.11, 0), (.11, .30), (.20, .31), (.20, .36), (0, .44)], 'white', (-.6, -2.3, H - .02), n=20)
    for lx in (-.40, 1.0): pipe(a, [(lx, -2.85, H - .03), (lx, -2.85, H + .28)], .020, 'steel', 8); turn(a, [(.05, 0), (.06, .01), (.06, .06), (.05, .16), (.025, .20), (0, .205)], 'lred', (lx, -2.85, H + .28), n=16)
    if not lo:                                                                                # драбина на дах, кабель
        for s in (-1, 1): pipe(a, [(-x - .02, -2.79 + s * .2, .12), (-x - .10, -2.79 + s * .2, .03), (-x - .10, -2.79 + s * .2, H + .55), (-x + .25, -2.79 + s * .2, H + .55), (-x + .25, -2.79 + s * .2, H - .03)], .015, 'steel', 8, bend=.08)
        for i in range(-1, 9): pipe(a, [(-x - .10, -2.99, .42 + .27 * i), (-x - .10, -2.59, .42 + .27 * i)], .011, 'steel', 6)
        pipe(a, [(x + .02, -2.75, 1.9), (x + .06, -2.75, 1.9), (x + .06, -2.75, .05), (x + .06, -2.75, -.05)], .022, 'rubber', 8, bend=.03); pipe(a, [(.42, YA - .4, H), (.42, YA - 1.0, H + .02), (.2, -1.2, H + .02), (.2, -1.2, H - .03)], .03, 'rubber', 8, bend=.1)
    # нерухома частина опори антени
    box(a, -.75, .75, YA - .60, YA + .60, H - .03, H + .08, 'red', .02); turn(a, [(.58, H + .07), (.58, H + .11), (.50, H + .13), (.46, H + .30), (.52, H + .31), (.52, H + .37), (.30, H + .38)], 'white', (0, YA, 0), n=32)
    if not lo: [turn(a, [(.028, 0), (.028, .025), (0, .03)], 'steel', (.545 * math.cos(q), YA + .545 * math.sin(q), H + .11), n=6, hard=20) for q in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    m.tris += moved(a, z=zb).tris


def struts(m):
    """бічні трикутні упори й бетонні балки під контейнером"""
    for y in (-2.45, 0., 2.45): box(m, -2.35 if y else -1.7, 2.35 if y else 1.7, y - .26, y + .26, -.02, Z0, 'conc', .02)
    for s in (-1, 1):
        for y in (-2.45, 2.45):
            for d in (-.34, .34) if not Z.LOW else (0,): pipe(m, [(s * 2.10, y + d * .3, Z0 + .03), (s * (W / 2 + .03), y + d - (.35 if y > 0 else -.35), Z0 + 1.95)], .045, 'red', 10)
            pipe(m, [(s * 2.10, y, Z0 + .04), (s * (W / 2), y, Z0 + .10)], .05, 'red', 10); box(m, *sorted((s * 1.96, s * 2.26)), y - .16, y + .16, Z0, Z0 + .03, 'steel', .006); box(m, *sorted((s * (W / 2 - .03), s * (W / 2 + .06))), y - (.35 if y > 0 else -.35) - .42, y - (.35 if y > 0 else -.35) + .42, Z0 + 1.86, Z0 + 2.02, 'red', .01)


def rail(m, P, z, r=.021):
    pipe(m, [(*p, z + 1.1) for p in P], r, 'red', 8, bend=0); pipe(m, [(*p, z + .58) for p in P], .014, 'red', 6, bend=0)
    for a, b in zip(P, P[1:]):
        a, b = np.array(a, float), np.array(b, float); n = max(1, round(np.linalg.norm(b - a) / 1.3))
        for i in range(n + 1): q = a + (b - a) * i / n; pipe(m, [(*q, z), (*q, z + 1.1)], r, 'red', 8)
        if not Z.LOW: d = (b - a) / np.linalg.norm(b - a); sheet(m, [(*a, z), (*b, z), (*b, z + .12), (*a, z + .12)], (d[1], -d[0], 0), 'red', .006, ((0, 0), (1, 0), (1, 1), (0, 1)))


def tower(m):
    """сталева естакада: шість стояків з розкосами, настил, огорожа, сходи"""
    lo = Z.LOW; X, Y = 2.35, (-3.5, 0., 3.5); T = TOW
    for s in (-1, 1):
        for y in Y:
            box(m, s * X - .10, s * X + .10, y - .10, y + .10, .30, T - .24, 'red' if y else 'white', .012); box(m, s * X - .42, s * X + .42, y - .42, y + .42, -.02, .28, 'conc', .03); box(m, s * X - .20, s * X + .20, y - .20, y + .20, .28, .31, 'steel', .004)
        for a, b in zip(Y, Y[1:]):
            for z0, z1 in ((.5, 2.9), (2.9, T - .3)): pipe(m, [(s * X, a, z0), (s * X, b, z1)], .038, 'red', 8); pipe(m, [(s * X, b, z0), (s * X, a, z1)], .038, 'red', 8)
        box(m, s * X - .06, s * X + .06, -3.5, 3.5, 2.83, 2.95, 'white', .008); box(m, s * X - .09, s * X + .09, -4.0, 4.0, T - .26, T - .04, 'red', .01)
    for y in Y:
        for z0, z1 in ((.5, 2.9), (2.9, T - .3)): pipe(m, [(-X, y, z0), (X, y, z1)], .034, 'red', 8); pipe(m, [(X, y, z0), (-X, y, z1)], .034, 'red', 8)
        box(m, -X, X, y - .05, y + .05, 2.84, 2.94, 'white', .008)
    for y in np.linspace(-3.9, 3.9, 5 if lo else 9): box(m, -2.75, 2.75, y - .05, y + .05, T - .20, T - .04, 'grey', .008)
    for s in (1, -1):                                                                         # настил з рифленого листа
        z = T if s > 0 else T - .04
        for a, b in zip(np.linspace(-2.8, 2.8, 5), np.linspace(-2.8, 2.8, 5)[1:]):
            for c, d in zip(np.linspace(-4.1, 4.1, 5), np.linspace(-4.1, 4.1, 5)[1:]): P = [(a, c, z), (b, c, z), (b, d, z), (a, d, z)]; U = [Z.uv('deck', *q) for q in ((0, 0), (0, 1), (1, 1), (1, 0))]; face(m, P[::s], (0, 0, s), U[::s])
    for a, b in (((-2.8, -4.1), (2.8, -4.1)), ((2.8, -4.1), (2.8, 4.1)), ((2.8, 4.1), (-2.8, 4.1)), ((-2.8, 4.1), (-2.8, -4.1))): d = np.subtract(b, a) / np.hypot(*np.subtract(b, a)); sheet(m, [(*a, T - .16), (*b, T - .16), (*b, T + .002), (*a, T + .002)], (d[1], -d[0], 0), 'red', .012)
    rail(m, [(2.74, -2.95), (2.74, 4.04), (-2.74, 4.04), (-2.74, -4.04), (2.74, -4.04)], T)
    xs, xe, y0, y1 = 2.80, 3.60, -4.0, -3.05; n = 26; run = 6.6                                # сходи вздовж борту: вгору назад, вихід на площадку з борту
    box(m, xs, xe, y0, y1, T - .05, T, 'grey', .006); ys = y1; ye = y1 + run
    for x in (xs + .03, xe - .03):
        sheet(m, [(x, ys, T - .22), (x, ye, .02), (x, ye, .24), (x, ys, T)], (1, 0, 0), 'red', .03); pipe(m, [(x, ys, T + 1.0), (x, ye, 1.02)], .021, 'red', 8); pipe(m, [(x, ys, T + .50), (x, ye, .52)], .014, 'red', 6)
        for k in range(6): q = k / 5; pipe(m, [(x, ys + run * q, T * (1 - q) + .02), (x, ys + run * q, T * (1 - q) + 1.01)], .018, 'red', 8)
    for k in range(1, n): q = k / n; box(m, xs + .04, xe - .04, ys + run * q - .13, ys + run * q + .13, T * (1 - q) - .015, T * (1 - q) + .015, 'grey', .004)
    rail(m, [(xe - .03, ys), (xe - .03, y0 + .03), (xs - .06, y0 + .03)], T)
    for y in (y0 + .1, y1 - .1): pipe(m, [(xe - .05, y, T - .05), (X + .05, -3.5 + (y + 3.52) * .15, T - 1.1)], .034, 'red', 8)
    box(m, xs - .05, xe + .05, ye - .25, ye + .45, -.02, .05, 'conc', .01)


# ---------------------------------------------------------------- антена: вісь обертання - початок координат, z = 0 на даху
def low_z(x): return float(np.interp(abs(x), (0, .7, 1.15, 2.10, XE), (0, .01, .06, .46, 1.52)))
def top_z(x): return HD - .10 * (1 - (x / XE) ** 2)
def D(x, z, b=0.): n = np.array([-x / (2 * F), 1, -(z - ZV) / (2 * F)]); return np.array([x, -.55 + (x * x + (z - ZV) ** 2) / (4 * F), BZ + z]) - n / np.linalg.norm(n) * b
def Nm(x, z): n = np.array([-x / (2 * F), 1, -(z - ZV) / (2 * F)]); return n / np.linalg.norm(n)
def zt(x, t): return low_z(x) + (top_z(x) - low_z(x)) * t
def col(x): return 'white' if 1.06 < abs(x) < 2.06 else 'red'


def rib(m, pts, d, k):
    """перфороване ребро за сіткою: pts [(x, z)], d - глибина"""
    P = [D(*p) for p in pts]; Q = [D(*p, d) for p in pts]; s = 0.
    for i in range(len(P) - 1):
        l = np.linalg.norm(P[i + 1] - P[i]); n = np.cross(P[i + 1] - P[i], Q[i] - P[i]); n /= np.linalg.norm(n); u0, u1 = s / 8.75, (s + l) / 8.75; s += l
        for w in (1, -1): a = [P[i], P[i + 1], Q[i + 1], Q[i]]; U = [Z.uv(k, min(u, 1), v) for u, v in ((u0, 1), (u1, 1), (u1, 0), (u0, 0))]; o = w if np.cross(a[1] - a[0], a[2] - a[0]) @ n > 0 else -w; face(m, [q + n * w * .006 for q in a[::o]], n * w, U[::o])


def antenna(m):
    lo = Z.LOW; T = np.linspace(0, 1, 4 if lo else 11)
    for x in (*XB, -XM, XM) if not lo else XB:                                            # вертикальні ребра
        k = 'W' if abs(x) == X2 and not PLAIN else 'R'; e = abs(x) == XE; P = [(x, zt(x, t)) for t in T]; pipe(m, [tuple(D(*p)) for p in P], .026 if abs(x) != XM else .018, 'white' if k == 'W' else 'red', 5 if lo else 8, bend=0)
        if not lo and abs(x) != XM: rib(m, P, .13 if e else .24, 'rib' + k) if not PLAIN else [pipe(m, [tuple(D(*P[q], .24 * (q % 2))), tuple(D(*P[q + 1], .24 * (1 - q % 2)))], .012, 'red', 6) for q in range(len(P) - 1)]; pipe(m, [tuple(D(*p, .13 if e else .24)) for p in P], .016, 'white' if k == 'W' else 'red', 6, bend=0)
    for i, (a, b) in enumerate(zip(XB, XB[1:])):                                              # горизонтальні пояси панелей
        X = np.linspace(a, b, 3 if lo else 7); c = col((a + b) / 2)
        for j, t in enumerate((0, 1) if lo else (0, .2, .4, .6, .8, 1)):
            P = [(x, zt(x, t)) for x in X]; pipe(m, [tuple(D(*p)) for p in P], .026 if t in (0, 1) else .016, c, 5 if lo else 8, bend=0)
            if not lo and 0 < t < 1: pipe(m, [tuple(D(*p, .16)) for p in P], .014, c, 6, bend=0); [pipe(m, [tuple(D(*P[q])), tuple(D(*P[q + 1], .16))], .009, c, 6) for q in range(0, 6, 2)]; [pipe(m, [tuple(D(*P[q], .16)), tuple(D(*P[q + 1]))], .009, c, 6) for q in range(1, 6, 2)]
        if not lo:                                                                            # проміжні прутки й діагоналі крайніх панелей
            for x in X[2:-1:2]: pipe(m, [tuple(D(x, zt(x, t))) for t in T], .009, c, 6, bend=0)
            if i in (0, 4): o, e = (b, a) if i == 0 else (a, b); pipe(m, [tuple(D(x, zt(x, t), .02)) for x, t in zip(np.linspace(o, e, 7), np.linspace(.80, 1, 7))], .016, c, 6, bend=0); pipe(m, [tuple(D(x, zt(x, t), .02)) for x, t in zip(np.linspace(o, e, 7), np.linspace(.40, 0, 7))], .016, c, 6, bend=0)
    # поворотна плита й нижня рама
    turn(m, [(0, .385), (.44, .385), (.44, .43), (0, .43)], 'steel', n=28); box(m, -.80, .80, -.30, .30, .43, .60, 'white', .03); box(m, -.52, .52, -.42, .42, .59, .68, 'red', .02)
    B = [(-.62, -.45), (.62, -.45), (.62, .40), (-.62, .40)]; C = [(-1.15, -.95), (1.15, -.95), (1.15, .30), (-1.15, .30)]; zc = 1.16
    for i in range(4):
        j = (i + 1) % 4; pipe(m, [(*B[i], .66), (*B[j], .66)], .040, 'red', 10); pipe(m, [(*C[i], zc), (*C[j], zc)], .040, 'red', 10); pipe(m, [(*B[i], .66), (*C[i], zc)], .040, 'red', 10)
        if not lo: pipe(m, [(*B[i], .66), (*C[j], zc)], .022, 'red', 8)
    for s in (-1, 1):                                                                         # кронштейни до ребер
        box(m, s * X1 - .05, s * X1 + .05, -.98, .25, zc - .02, zc + .10, 'red', .012); p = D(s * X1, zt(X1, .02), .05); pipe(m, [(s * 1.12, .10, zc), tuple(p)], .04, 'red', 10)
        for t, r in ((.30, .034), (.62, .032)): pipe(m, [(s * 1.10, -.92, zc + .04), tuple(D(s * X1, zt(X1, t), .24))], r, 'red', 10)
        pipe(m, [(s * 1.15, -.95, zc), tuple(D(s * X2, zt(X2, .30), .24))], .030, 'red', 8); pipe(m, [(s * 1.15, .30, zc), tuple(D(s * X2, zt(X2, .02), .24))], .030, 'red', 8); pipe(m, [(s * 1.10, -.92, zc + .04), tuple(D(s * X2, zt(X2, .62), .24))], .024, 'red', 8)
    if not PLAIN: q = D(0, .57 * HD, .02); box(m, -.17, .17, q[1] - .34, q[1] - .03, q[2] - .20, q[2] + .22, 'red', .02); [pipe(m, [(s * .12, q[1] - .16, q[2]), tuple(D(s * X1, .57 * HD, .12))], .016, 'red', 8) for s in (-1, 1)]
    # стріла опромінювача: ферма вперед і вгору
    a, b = np.array([0, .35, .95]), np.array([0, F - .62, BZ + ZV - .18]); V = [(-.16, -.10), (.16, -.10), (0, .16)]; d = b - a; up = np.cross((1., 0, 0), d); up /= np.linalg.norm(up); pt = lambda i, t: a + d * t + np.array([1., 0, 0]) * V[i][0] * (1 - .35 * t) + up * V[i][1]
    for i in range(3): pipe(m, [tuple(pt(i, 0)), tuple(pt(i, 1))], .022, 'white', 8)
    for s, i in ((-.30, 0), (.30, 1)): pipe(m, [(s, .30, .64), tuple(pt(i, .03))], .022, 'white', 6); pipe(m, [(s, -.15, .64), tuple(pt(2, .03))], .018, 'white', 6)
    for k in range(0 if lo else 7):
        for i in range(3): pipe(m, [tuple(pt(i, k / 7)), tuple(pt((i + 1) % 3, (k + 1) / 7))], .011, 'white', 6); pipe(m, [tuple(pt(i, k / 7)), tuple(pt((i + 1) % 3, k / 7))], .010, 'white', 6)
    pipe(m, [(0, -.1, .68), (0, .25, .80), tuple(pt(2, .12) + up * .05), tuple(pt(2, .92) + up * .05), tuple(b + (0, .1, .25))], .035, 'steel', 8, bend=.10)
    y, z = b[1], b[2]; pipe(m, [(0, y, z - .05), (0, y + .02, z + .38)], .07, 'red', 12); pipe(m, [(-.16, y, z + .02), (.16, y, z + .02)], .05, 'red', 10); box(m, -.26, .26, y - .08, y + .34, z + .32, z + .64, 'red', .03); box(m, -.36, -.26, y + .02, y + .22, z + .40, z + .56, 'red', .015); box(m, .26, .36, y + .02, y + .22, z + .40, z + .56, 'red', .015)
    P0 = [(-.15, y - .06, z + .40), (.15, y - .06, z + .40), (.15, y - .06, z + .56), (-.15, y - .06, z + .56)]; P1 = [(-.24, y - .30, z + .34), (.24, y - .30, z + .34), (.24, y - .30, z + .62), (-.24, y - .30, z + .62)]                     # рупор до дзеркала
    for i, n in enumerate(((0, 0, -1), (1, 0, 0), (0, 0, 1), (-1, 0, 0))): j = (i + 1) % 4; sheet(m, [P0[i], P0[j], P1[j], P1[i]] if np.cross(np.subtract(P0[j], P0[i]), np.subtract(P1[j], P0[i])) @ np.array(n) > 0 else [P0[j], P0[i], P1[i], P1[j]], n, 'red', .012, ((0, 0), (.1, 0), (.1, 1), (0, 1)))
    box(m, -.14, .14, y - .115, y - .078, z + .41, z + .55, 'dark', .002)
    if not lo:
        for s in (-1, 1): pipe(m, [(s * .30, y + .12, z + .40), (s * .34, y + .10, z - .05), tuple(pt((s + 1) // 2, .90))], .014, 'rubber', 8, bend=.08)
        for s in (-.14, .14): pipe(m, [tuple(D(-.70 + s, zt(0, t), .024)) for t in np.linspace(.10, .62, 6)], .012, 'grey', 6, bend=0)           # драбинка за сіткою
        for t in np.linspace(.12, .60, 8): pipe(m, [tuple(D(-.84, zt(0, t), .024)), tuple(D(-.56, zt(0, t), .024))], .010, 'grey', 6)
    # колона додаткової антени на лівому краю
    e = D(-XE, HD * XC); x, y = e[0] - .24, e[1]; zb, zt_ = e[2] - 1.0, e[2] + 1.15; box(m, x - .13, x + .13, y - .11, y + .11, zb, zt_, 'red', .015); box(m, x - .10, x + .10, y + .105, y + .125, zb + .06, zt_ - .06, 'white', .004)
    turn(m, [(.10, 0), (.10, .10), (.16, .11), (.17, .16), (.12, .20), (.12, .30), (.17, .31), (.15, .38), (0, .42)], 'red', (x, y, zt_), n=20)
    for q in (zb + .35, zb + 1.0, zb + 1.55): box(m, x - .15, x + .15, y - .13, y + .13, q - .03, q + .03, 'red', .008)
    for t, q in ((.95, .9), (.72, .25)): pipe(m, [tuple(D(-XE, zt(XE, t))), (x + .12, y, zb + q)], .022, 'red', 8)


def net(g):
    """сітка дзеркала прозорою текстурою з двох боків"""
    for a, b in zip(XB, XB[1:]):
        k = 'netW' if col((a + b) / 2) == 'white' else 'netR'; X = np.linspace(a, b, 2 if Z.LOW else 1 + round((b - a) / .41)); T = np.linspace(0, 1, 4 if Z.LOW else 9)
        for c, d in zip(X, X[1:]):
            for p, q in zip(T, T[1:]):
                v = [(c, zt(c, p)), (d, zt(d, p)), (d, zt(d, q)), (c, zt(c, q))]; P = [D(*e) for e in v]; n = [Nm(*e) for e in v]; U = [Z.uv(k, *e) for e in ((0, 0), (1, 0), (1, 1), (0, 1))]
                for j in ((0, 1, 2), (0, 2, 3)):
                    for s in (1, -1): o = j[::s]; Z.add_tri(g, [P[e] for e in o], [n[e] * s for e in o], [U[e] for e in o])


def main():
    K.bind(); textures(); R = {}
    for low in (False, True):
        Z.LOW = low; K.bind(); E._k[0] = 5; G, A, N, TT = (Mesh() for _ in range(4)); container(G, Z0); struts(G); container(TT, TOW + .06); tower(TT)
        if not low: [box(TT, -1.3, 1.3, y - .08, y + .08, TOW, TOW + .06, 'steel', .004) for y in (-2.7, 0, 2.7)]
        antenna(A); net(N); R[low] = G, TT, A, N
    Z.LOW = False
    for i, (name, zb) in enumerate((('radar_orl', Z0 + H), ('radar_orl_tower', TOW + .06 + H))):
        pin = Mesh(); face(pin, [(-.02, YA, zb), (.02, YA, zb), (0, YA + .02, zb)], (0, 0, -1), [Z.uv('dark', .5, .5)] * 3)
        for sfx, sp in (('', False), ('_rot', True)):
            lods = []
            for low, a, b in ((False, 0, 300), (True, 300, 5000)):
                r, g = (moved(q, z=zb) if sp else moved(q, y=YA, z=zb, yaw=math.radians(35)) for q in R[low][2:])
                lods.append((a, b, [(R[low][i], ['ATTR_no_blend\t0.5']), (r, SPIN if sp else []), (g, ['ATTR_blend'])] + ([(pin, ['ANIM_end', 'ATTR_no_blend\t0.5'])] if sp else [])))
            write_obj8(object_path('navaids/%s%s.obj' % (name, sfx)), lods, '../../textures/radar_orl.png', '../../textures/radar_orl_NML.png'); print(name + sfx, [sum(len(p[0].tris) for p in q[2]) for q in lods])


if __name__ == '__main__': main()
