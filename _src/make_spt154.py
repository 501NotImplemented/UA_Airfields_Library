"""Самохідний пасажирський трап типу СПТ-154 (vehicles/spt154_blue_*, spt154_white_*): _26 - поріг 2,6 м (Ту-134, Як-42), _33 - 3,3 м (Ту-154, Іл-62).

Вигляд - за фото трапів збоку, спереду й з місця водія (лише перегляд); база 3,6 м узята з креслення подібного трапа.
Припущення: ширина 2,34 м, довжина понтонів 6,3 м, опора й циліндри узагальнені. Без написів.
Осі: x праворуч, y до літака, z вгору. Запуск: python make_spt154.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
from airframe import Skin, sdf, soft
from asset_kit import Kit, face, sheet, turn
from make_field_camp import tyre
from make_stand_equipment import box, pipe

REG = {'pont': (0, 0, 2048, 300), 'panel': (0, 304, 2048, 330), 'tread': (0, 638, 700, 300), 'plate': (704, 638, 420, 520), 'rib': (1128, 638, 620, 300), 'body': (0, 942, 700, 60), 'iron': (0, 1006, 700, 60), 'white': (0, 1070, 700, 60),
       'red': (1128, 942, 400, 60), 'steel': (1128, 1006, 400, 60), 'hub': (1532, 942, 200, 60), 'seat': (1752, 638, 170, 170), **{k: (1752 + i % 4 * 70, 812 + i // 4 * 70, 64, 64) for i, k in enumerate(('rubber', 'black', 'lamp', 'lred', 'orange', 'dark'))}}
K = Kit('spt154', REG, 2048, 1160, ('body', 'iron', 'white', 'red'), 6)
PAL = {'blue': ((58, 128, 172), (206, 206, 198)), 'white': ((204, 206, 202), (210, 210, 204))}
E0, E1, R, YF, YR = -3.15, 3.15, .32, 2.45, -0.60                                             # торці понтонів, колеса
X0, X1, ZB, ZT = .80, 1.17, .29, .87                                                          # понтон
YS, ZS, LS, N, PL = -2.95, .28, 5.70, 15, 1.0                                                 # низ маршу, довжина, сходинки, майданчик
NAME, PANEL = 'spt154', 6.4 
NLAMP, NPOST, LSUP, LCYL = 5, 6, 4.15, 4.75                                                   # лампи й стійки поруччя на марші, опора й циліндри (м від низу маршу)
                                                                   # ім'я текстур, довжина бічної панелі маршу в текстурі (м)


def textures(v):
    c, w0 = (np.array(q, float) for q in PAL[v]); K.name, K.nml = NAME + '_' + v, NAME; K.rel[:] = 0; K.alpha[:] = 255; B = (40, 84, 158)
    def skin(k, col, L, H, dust=.05, rust=2.15):
        K.paint(k, col, rust, dust, 100, 0, .15); w, h = REG[k][2:]; u, t = np.meshgrid((np.arange(w) + .5) / w * L, H - (np.arange(h) + .5) / h * H); return Skin(K, k), u, t
    S, u, t = skin('pont', c, 6.3, 1.0); [S.line(u - a, .004, .5, 1.6) for a in (1.6, 3.15, 4.7)]; S.dirt(np.clip((.22 - abs(t - .0)) * .9 + K.n('pont', 30, 10) * .05, 0, .35), (112, 104, 88)); S.dirt(np.clip((.16 - abs(1 - t)) * .9, 0, .3), (112, 104, 88))
    if v == 'white': S.area(soft(.022 - abs(t - .25), .002), B, 100)
    g = PANEL / 6.4; S, u, t = skin('panel', w0, PANEL, 1.05); [S.line(u - a * g, .004, .45, 1.6) for a in (1.9, 3.85)]; [S.rivets(t - a, u, .16, .005, .25) for a in (.05, 1.0)]
    for a, b in ((.75, 2.0), (PANEL - 2.05, PANEL - .7)): S.area(soft(-np.maximum(np.maximum(a - u, u - b), np.minimum(abs(t - .60) - .035, abs(t - .46) - .016)), .002), B, 100)
    S.dirt(np.clip((.5 - u) * .35 + K.n('panel', 40, 12) * .04, 0, .25), (112, 104, 88))
    S, u, t = skin('plate', w0, 1.1, 1.5, .03); q = sdf([(.28, .55), (.82, .55), (.82, 1.30), (.28, 1.30)], u, t, .12); S.area(soft(.022 - abs(q), .002), B, 100); [S.rivets(t - a, u, .12, .005, .3) for a in (.05, 1.45)]; [S.rivets(u - a, t, .12, .005, .3) for a in (.05, 1.05)]
    K.paint('tread', (74, 76, 74), 1.9, .14, 70, 40); w, h = REG['tread'][2:]; y = np.arange(h); K.cut(K.rel, 'tread')[(y % 10) < 4] += 2.5; K.cut(K.rgb, 'tread')[(y % 10) < 4] *= 1.28; K.blend('tread', np.clip(K.n('tread', 60, 30) * .12 + .12, 0, .3), (56, 52, 46))
    K.paint('rib', w0 * .94, 1.9, .10, 80, 0, .25); w, h = REG['rib'][2:]; x = np.arange(w) % 52; e = np.clip(2.2 - np.minimum(x, 52 - x), 0, 1)[None] * np.ones((h, 1)); K.blend('rib', e * .5, (70, 68, 62)); K.cut(K.rel, 'rib')[:] -= e * 2.5
    K.paint('body', c, 2.1, .06, 100, 0, .1); K.paint('white', w0, 2.1, .06, 100, 0, .1); K.paint('iron', (58, 60, 60), 1.9, .12, 60, 0, .15); K.paint('red', (172, 30, 28), 2.2, .03, 130); K.paint('steel', (150, 150, 146), 2.2, .04, 150, 140); K.paint('hub', (200, 200, 192), 1.9, .12, 70)
    K.fill('seat', (84, 56, 44), 60, 0, .04, .06)
    for k, q, g in (('rubber', (32, 32, 31), 22), ('black', (24, 24, 24), 60), ('dark', (20, 20, 19), 15), ('lamp', (226, 226, 214), 220), ('lred', (168, 24, 18), 200), ('orange', (224, 118, 20), 200)): K.fill(k, q, g)
    K.save(1, alpha=False)


def rp(m, prof, x0, x1, r, reg, f=None):
    """опуклий профіль (y, z), витягнутий уздовж x"""
    x0, x1 = sorted((x0, x1)); f = f or (lambda p, n, c: Z.uv(reg, (p[1] + 3.3) / 8, ((p[2] if abs(n[2]) < .7 else p[0] + 2) * 2) % 1 * .9 + .05)); Z.rext(m, Z.rounded(prof, r, 1 if Z.LOW else 3) if r else prof, x0, x1, 0 if Z.LOW else min(r, .012, (x1 - x0) * .3), f, 'x', 0 if Z.LOW else 1)


def pontoon(m, s):
    lo = Z.LOW; rc, nc = .075, 1 if lo else 4; RE = .17; A = .40
    def sec(y, zb):
        d = min(y - E0, E1 - y); i = RE - math.sqrt(max(RE * RE - (RE - min(d, RE)) ** 2, 0)); a, b, z0, z1 = X0 + i * .5, X1 - i * .6, min(zb + i, .62), ZT - i; Q = []
        for cx, cz, t0 in ((b - rc, z0 + rc, -90), (b - rc, z1 - rc, 0), (a + rc, z1 - rc, 90), (a + rc, z0 + rc, 180)): Q += [np.array([s * (cx + rc * math.cos(math.radians(t0 + 90 * k / nc))), y, cz + rc * math.sin(math.radians(t0 + 90 * k / nc))]) for k in range(nc + 1)]
        return Q
    zb = lambda y: max(ZB, .32 + math.sqrt(max(A * A - (y - YF) ** 2, 0)) if abs(y - YF) < A else 0)
    e = [RE * (1 - math.cos(a)) for a in np.linspace(0, math.pi / 2, 3 if lo else 7)]; a0, a1 = YF - A + .001, YF + A - .001
    G = [[E0 + q for q in e] + [-1.5, 0, 1.2, a0], list(YF + A * np.cos(np.linspace(math.pi, 0, 7 if lo else 22)) * .998), [a1] + [E1 - q for q in e[::-1]]]
    def f(p, n, c):
        a = np.abs(n); u = (p[1] - E0) / 6.3
        return Z.uv('pont', u, .02 + (p[2] - ZB) / .6 * .52 if a[2] < .75 else (.60 + (abs(p[0]) - X0) if n[2] > 0 else .03))
    for ys in G:
        mid = lambda p: np.array([s * (X0 + X1) / 2, p[1], .62 if abs(p[1] - YF) > A else (zb(p[1]) + ZT) / 2])
        Z.grid(m, [sec(y, zb(y)) for y in ys], f, close_j=True, nfix=lambda p, n: n if np.dot(n * (1, .2, 1), p - mid(p)) >= 0 else -n)
    for y, n in ((E0, -1), (E1, 1)): Z.cap(m, sec(y, ZB), (0, n, 0), Z.flat('body'))
    tyre(m, s * .97, YF, R, R, .21, 'hub'); tyre(m, s * .64, YR, R, R, .21, 'hub')
    for y, reg in ((E0, 'lred'), (E1, 'lamp')):
        d = -1 if y < 0 else 1; turn(m, [(.060, -.02), (.060, .012), (.050, .018)], 'black', (s * .985, y, .66), (0, d, 0), 22); turn(m, [(.050, .012), (.03, .022), (0, .0245)], reg, (s * .985, y, .66), (0, d, 0), 22, 60)
    box(m, s * (X1 - .004), s * (X1 + .010), -.25, -.13, .68, .73, 'orange', .004)


def flight(m, H):
    lo = Z.LOW; a = math.asin((H - ZS) / LS); c, s = math.cos(a), math.sin(a); e, q = np.array([c, s]), np.array([-s, c]); O = np.array([YS, ZS]); P = lambda l, h: O + e * l + q * h; YT = YS + LS * c; lat = lambda l: O + e * l
    B, T = -.47, .42; zc = .20; l0 = (zc - ZS - B * c) / s; yl = YS - .10; lt = (yl - YS + T * s) / c; yt = YT + .03; lb, lu = (yt - YS + B * s) / c, (yt - YS + T * s) / c
    prof = [(yl, zc), tuple(P(l0, B)), tuple(P(lb, B)), tuple(P(lu, T)), tuple(P(lt, T))]
    fp = lambda sx: (lambda p, n, cc: (lambda d: Z.uv('panel', (np.dot(d, e) + .4) / PANEL if sx > 0 else (np.dot(d, e) + .4) / PANEL, (np.dot(d, q) + .55) / 1.05))(p[1:] - O) if abs(n[0]) > .5 else Z.uv('white', (p[1] + 3.3) / 8, .5))
    for sx in (-1, 1):
        rp(m, prof, sx * .70, sx * .755, .03, None, fp(sx))
        top = [(sx * .7275, *P(l, T + .004)) for l in (lt + .04, lu - .02)]; pipe(m, top, .022, 'white', 8)
        # поруч: завиток унизу, нитка, кріплення до щита майданчика
        h = T + .40 * c; Lr = [(sx * .7275, *P(lt + .22, h - .12)), (sx * .7275, *P(lt + .10, h - .06)), (sx * .7275, *P(lt + .14, h)), (sx * .7275, *P(lu - .25, h)), (sx * .7275, YT - .02, H + 1.0)]; pipe(m, Lr, .026, 'red', 10, bend=.05)
        for k in range(NPOST): l = lt + .22 + (lu - .5 - lt - .22) * k / (NPOST - 1); p0, p1 = P(l, T - .02), P(l, h); pipe(m, [(sx * .7275, *p0), (sx * .7275, *p1)], .013, 'steel', 6)
        for k in range(NLAMP) if not lo else (): turn(m, [(.035, 0), (.035, .008), (0, .0085)], 'lamp', (sx * .70, *P(.7 + k * 1.05, .27)), (-sx, 0, 0), 14); turn(m, [(.045, 0), (.045, .005), (.035, .006)], 'steel', (sx * .70, *P(.7 + k * 1.05, .27)), (-sx, 0, 0), 14)
    D, ri = LS * c / N, (H - ZS) / N
    for i in range(N):                                                                        # сходинки
        y, z = YS + i * D, ZS + i * ri; U = lambda y0, y1, p: Z.uv('tread', (p[0] + .7) / 1.4, .02 + .9 * (p[1] - y0) / (y1 - y0)); p = [(-.70, y, z), (.70, y, z), (.70, y + D, z), (-.70, y + D, z)]; face(m, p, (0, 0, 1), [U(y, y + D, r) for r in p])
        p = [(-.70, y + D, z), (.70, y + D, z), (.70, y + D, z + ri), (-.70, y + D, z + ri)]; face(m, p, (0, -1, 0), [Z.uv('iron', .1, .2), Z.uv('iron', .9, .2), Z.uv('iron', .9, .9), Z.uv('iron', .1, .9)])
        if not lo: box(m, -.70, .70, y - .016, y + .014, z - .022, z + .003, 'steel', .003)
    u0, u1 = l0 + .05, lb - .02; n = np.array([0, *(-q)])                                     # рифлений низ
    m2 = 6
    for k in range(m2):
        l = [u0 + (u1 - u0) * (k + j) / m2 for j in (0, 1)]; p = [(-.70, *P(l[0], B + .04)), (.70, *P(l[0], B + .04)), (.70, *P(l[1], B + .04)), (-.70, *P(l[1], B + .04))]; face(m, p[::-1], n, [Z.uv('rib', *r) for r in ((0, 1), (1, 1), (1, 0), (0, 0))])
        if k: r0 = P(l[0], B + .02); rp(m, [tuple(r0 + e * x + q * w) for x, w in ((-.04, -.05), (.04, -.05), (.04, .03), (-.04, .03))], -.70, .70, 0, 'white')
    r, w = P(u1, B + .04), np.array([YT - .01, H - .12]); d = w - r; k = np.array([0, d[1], -d[0]]) / np.hypot(*d); face(m, [(-.70, *r), (-.70, *w), (.70, *w), (.70, *r)], k, [Z.uv('white', *z) for z in ((0, 0), (.05, 0), (.05, 1), (0, 1))])            # щиток між низом маршу й майданчиком
    return e, q, P, YT


def top(m, H, YT):
    lo = Z.LOW; y0, y1 = YT, YT + PL; U = lambda p: Z.uv('tread', (p[0] + .7) / 1.4, .02 + .9 * (p[1] - y0) / PL)
    rp(m, [(y0 - .02, H - .13), (y1, H - .13), (y1, H - .004), (y0 - .02, H - .004)], -.70, .70, 0, 'white'); p = [(-.70, y0, H), (.70, y0, H), (.70, y1, H), (-.70, y1, H)]; face(m, p, (0, 0, 1), [U(q) for q in p])
    for s in (-1, 1):
        rp(m, [(y0 - .40, H - .42), (y0 + .1, H - .36), (y1 - .06, H - .20), (y1 - .06, H - .12), (y0 - .10, H - .12)], s * .52, s * .58, 0, 'white')               # косинка
        f = lambda p, n, c: Z.uv('plate', (p[1] - y0 + .12) / 1.1, (p[2] - H + .35) / 1.5) if abs(n[0]) > .5 else Z.uv('white', (p[1] + 3.3) / 8, .5)
        rp(m, [(y0 - .10, H - .12), (y0 + .22, H - .34), (y0 + .42, H - .34), (y1 - .04, H - .16), (y1 - .04, H + 1.12), (y0 - .10, H + 1.12)], s * .760, s * .800, .07, None, f)
        rp(m, [(y1 - .05, H - .10), (y1 + .05, H - .10), (y1 + .05, H + 1.04), (y1 - .05, H + 1.04)], s * .745, s * .815, .02, None, Z.flat('rubber'))
        pipe(m, [(s * .78, y0 - .02, H + 1.10), (s * .78, y0 + .08, H + 1.22), (s * .78, y1 - .24, H + 1.22), (s * .78, y1 - .12, H + 1.10)], .022, 'red', 8, bend=.06)
        for z in (H - .06, ) if lo else (H - .06, H - .02): box(m, s * .69, s * .77, y0 + .1, y1 - .12, z - .012, z + .012, 'steel', .003)
    pipe(m, [(-.80, y1 + .045, H - .05), (.80, y1 + .045, H - .05)], .065, 'rubber', 14)
    for y in (y0 + .35, y0 + .70): box(m, -.58, .58, y - .03, y + .03, H - .22, H - .12, 'iron', .004)


def base(m, H, e, q, P):
    lo = Z.LOW; a = math.atan2(e[1], e[0])
    for s in (-1, 1):
        box(m, s * .44, s * .52, -1.09, 2.95, .42, .54, 'iron', .008)
        for y in (-2.30, 1.75):                                                               # упори
            box(m, s * .762, s * .85, y - .05, y + .05, .34, .62, 'iron', .006); pipe(m, [(s * .79, y, .02), (s * .79, y, .40)], .026, 'steel', 10); turn(m, [(.085, 0), (.085, .014), (.03, .03)], 'iron', (s * .79, y, .0), n=18)
        box(m, s * .46, s * .80, YF - .05, YF + .05, .34, .44, 'iron', .006); pipe(m, [(s * .70, YF, R), (s * .90, YF, R)], .045, 'iron', 12); box(m, s * .50, s * .84, .60, .68, .44, .54, 'iron', .006); box(m, s * .762, s * .84, -2.36, -2.24, .40, .56, 'iron', .004)
    for y in (-1.04, .64, 1.55, 2.90): box(m, -.80 if y in (-1.04, 2.90) else -.50, .80 if y in (-1.04, 2.90) else .50, y - .04, y + .04, .43, .53, 'iron', .006)
    pipe(m, [(-.64, YR, R), (.64, YR, R)], .045, 'iron', 12); turn(m, [(.09, -.16), (.15, -.12), (.16, 0), (.15, .12), (.09, .16)], 'iron', (0, YR, R), (1, 0, 0), 20); pipe(m, [(0, YR + .1, R + .02), (0, .30, .56)], .032, 'iron', 10)
    for s in (-1, 1): box(m, s * .43, s * .52, YR - .50, YR + .35, .36, .41, 'iron', .004); box(m, s * .43, s * .52, YR + .20, YR + .32, .40, .46, 'iron', .004); box(m, s * .43, s * .52, YR - .50, YR - .42, .38, .46, 'iron', .004)
    for s in (-1, 1): box(m, s * .04, s * .70, -3.06, -2.96, .16, .24, 'white', .01) if not lo else None
    box(m, -.76, .76, -3.22, -2.95, .205, .262, 'white', .02)                                              # поріг першої сходинки
    p = [(-.52, -.92, .545), (.52, -.92, .545), (.52, 1.60, .545), (-.52, 1.60, .545)]; sheet(m, p, (0, 0, 1), 'rib', .012, U=((0, 0), (0, 1), (1, 1), (1, 0)), back='iron')
    # двигун під капотом, акумулятори, бак
    rp(m, [(-.25, .55), (.55, .55), (.55, .84), (.45, .92), (-.25, .80)], -.46, .12, .03, 'white'); box(m, .20, .46, -.20, .40, .55, .80, 'black', .012)
    for k in range(5) if not lo else (): box(m, .118, .126, -.12 + k * .10, -.06 + k * .10, .62, .74, 'dark', .002)
    turn(m, [(0, 0), (.11, .01), (.11, .60), (0, .61)][1:3], 'steel', (.36, .55, .66), (0, 1, 0), 18); [turn(m, [(.11, 0), (0, .02)], 'steel', (.36, y, .66), (0, d, 0), 18) for y, d in ((.55 + .60, 1), (.55 + .01, -1))]
    # ґратчаста опора маршу
    B0, T0 = np.array([1.02, .52]), P(LSUP, -.49); V = lambda s, t, w=.55: (s * w, *(B0 + (T0 - B0) * t))
    for s in (-1, 1): pipe(m, [V(s, 0), V(s, 1)], .038, 'white', 12); box(m, s * .46, s * .62, B0[0] - .07, B0[0] + .07, .50, .60, 'iron', .006); turn(m, [(.06, -.07), (.06, .07)], 'steel', V(s, .985), (1, 0, 0), 16); [turn(m, [(.06, .07), (0, .0701)], 'steel', V(s, .985), (d, 0, 0), 16) for d in (1, -1)]
    for t in (.30, .60, .94): pipe(m, [V(-1, t), V(1, t)], .024, 'white', 8)
    for t0, t1 in ((.30, .60), (.60, .94)): pipe(m, [V(-1, t0), V(1, t1)], .018, 'white', 8); pipe(m, [V(1, t0), V(-1, t1)], .018, 'white', 8)
    for s in (-1, 1):                                                                         # гідроциліндри підйому
        o, t = np.array([s * .30, 1.55, .56]), np.array([s * .30, *P(LCYL, -.47)]); d = t - o; L = np.linalg.norm(d); d /= L; b = min(1.15, L * .62); pipe(m, [tuple(o), tuple(o + d * b)], .050, 'iron', 14); pipe(m, [tuple(o + d * (b - .03)), tuple(o + d * (b + .02))], .058, 'steel', 14); pipe(m, [tuple(o + d * b), tuple(t)], .028, 'steel', 10); box(m, s * .24, s * .36, 1.49, 1.61, .52, .60, 'iron', .006)
    r = P(LCYL, -.47); box(m, -.40, .40, r[0] - .04, r[0] + .04, r[1] - .03, r[1] + .05, 'iron', .006); r = P(LSUP, -.47); box(m, -.62, .62, r[0] - .04, r[0] + .04, r[1] - .03, r[1] + .05, 'iron', .006)
    # місце водія
    p = [(-.80, 1.62, .46), (.80, 1.62, .46), (.80, 3.08, .46), (-.80, 3.08, .46)]; sheet(m, p, (0, 0, 1), 'tread', .02, back='iron'); box(m, -.78, .30, 3.04, 3.10, .40, .49, 'body', .01)
    rp(m, [(1.95, .47), (3.06, .47), (3.06, .74), (2.94, .86), (2.45, .90), (1.95, .90)], .26, .78, .06, 'body'); rp(m, [(1.98, .47), (2.40, .47), (2.40, .76), (1.98, .76)], -.46, .14, .02, 'body')
    f = lambda p, n, c: Z.uv('seat', .5 + (p[0] + .16) / 1.2, .5 + (p[1] - 2.2) / 1.2 if abs(n[2]) > .6 else .5 + (p[2] - 1.0) / 1.2)
    rp(m, [(2.00, .76), (2.44, .76), (2.45, .86), (2.00, .84)], -.40, .08, .03, None, f); rp(m, [(1.92, .84), (2.02, .84), (1.94, 1.30), (1.86, 1.30)], -.40, .08, .03, None, f)
    pipe(m, [(-.74, 2.30, .46), (-.74, 2.10, 1.30), (-.62, 1.78, 1.36), (.62, 1.78, 1.36), (.74, 2.10, 1.30), (.74, 2.30, .88)], .022, 'white', 10, bend=.10); [pipe(m, [(s * .50, 1.78, .47), (s * .50, 1.78, 1.36)], .018, 'white', 8) for s in (-1, 1)]
    ax = np.array([0, -.30, .954]); c = np.array([-.16, 2.66, 1.06]); pipe(m, [(-.16, 2.95, .47), (-.16, 2.86, .62), tuple(c)], .026, 'black', 10, bend=.04); n = 8 if lo else 36; k = 4 if lo else 8; ax /= np.linalg.norm(ax)
    turn(m, [(.20 + .014 * math.cos(t), .014 * math.sin(t)) for t in np.linspace(-math.pi, math.pi, k + 1)], 'black', tuple(c), tuple(ax), n, 80); e1 = np.array([1., 0, 0]); e2 = np.cross(ax, e1); turn(m, [(.045, -.04), (.045, .006), (0, .0061)], 'black', tuple(c), tuple(ax), 16)
    for t in (math.pi / 2, math.pi * 7 / 6, math.pi * 11 / 6): pipe(m, [tuple(c), tuple(c + (e1 * math.cos(t) + e2 * math.sin(t)) * .198)], .011, 'black', 6)
    rp(m, [(2.52, .88), (2.72, .88), (2.70, 1.02), (2.56, 1.02)], .30, .66, .015, 'black')                                                                        # щиток приладів
    for x in (.38, .48, .58) if not lo else (): turn(m, [(.032, 0), (.032, .008), (0, .0085)], 'steel', (x, 2.54, .95), (0, -1, .28), 16); turn(m, [(.026, .0088), (0, .0089)], 'lamp', (x, 2.54, .95), (0, -1, .28), 16)
    for x in (-.66, .62): pipe(m, [(x, 2.98, .47 if x < 0 else .72), (x, 2.98, 1.02)], .016, 'iron', 8); turn(m, [(.03, -.10), (.085, -.04), (.092, .03), (.084, .036)], 'black', (x, 2.98, 1.08), (0, 1, 0), 22); turn(m, [(.084, .032), (.05, .046), (0, .052)], 'lamp', (x, 2.98, 1.08), (0, 1, 0), 22, 60)
    turn(m, [(.065, 0), (.065, .36), (.04, .42), (.018, .43), (.018, .47)], 'red', (-.68, 1.90, .47), n=16); turn(m, [(.018, .47), (0, .4701)], 'black', (-.68, 1.90, .47), n=16)
    for x in (-.30, -.02): box(m, x - .05, x + .05, 2.86, 2.90, .50, .64, 'rubber', .004) if not lo else None


def stairs(m, H):
    for s in (-1, 1): pontoon(m, s)
    e, q, P, YT = flight(m, H); top(m, H, YT); base(m, H, e, q, P)


def main():
    K.bind()
    for v in PAL:
        textures(v)
        for n, H in (('26', 2.6), ('33', 3.3)): K.export('vehicles/spt154_%s_%s' % (v, n), lambda m, H=H: stairs(m, H), ((False, 0, 250), (True, 250, 2500)))


if __name__ == '__main__': main()
