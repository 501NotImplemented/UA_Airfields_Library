"""Пожежна водойма (доглянута й заросла) та резервуари РГС-50 під дерном (один і три), спільний атлас pond_tanks.

Водойма: дзеркало 12 x 18 м, укоси 1:1,5 під бетонними плитами 3 x 1,5 м, обвалування 1 м заввишки (рельєф сценарію не можна заглибити, тому дзеркало лежить на 0,35 м
вище землі), місток із всмоктувальною трубою, покажчик «ПВ». Вимога під'їзду з майданчиком 12 x 12 м - НАПБ, п. 6.3.1.6 (dnaop.com); сам майданчик не входить.
Резервуари: РГС-50 за ГОСТ 17032-71 (діаметр 2,76 м, найбільше заглиблення верху 1,2 м); плаский трав'яний насип із люками й дихальними трубами на гребені - за фото
Commons «Flax Bourton petroleum supply depot». Припущення: розміри насипу, крок резервуарів 4,2 м, набір арматури, сходи, огорожа водойми.
Осі: x схід, y північ, z вгору; місток, сходи й засувки з півдня. Запуск: python make_pond_and_buried_tanks.py [тека виводу]"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import make_skp11 as Z
from asset_kit import Kit, draw_tufts, face, mirrored, sheet, solid, tufts, turn
from make_stand_equipment import box, pipe
from xpobj import Mesh

K = Kit('pond_tanks', {'grass': (0, 0, 1024, 1024), 'water': (1024, 0, 1024, 1024), 'weed': (0, 1024, 1024, 1024), 'slab': (1024, 1024, 512, 256), 'conc': (1536, 1024, 512, 512), 'slab2': (1024, 1280, 512, 256),
                       'tuft': (1024, 1536, 1024, 192), 'reed': (1024, 1728, 1024, 320), 'steel': (0, 2048, 1024, 64), 'yellow': (0, 2112, 1024, 64), 'grey': (0, 2176, 1024, 64), 'red': (0, 2240, 1024, 64), 'wood': (0, 2304, 1024, 64),
                       'sign': (1024, 2048, 256, 256), 'lid': (1280, 2048, 256, 256), 'mesh': (1536, 2048, 256, 256), 'ring': (1792, 2048, 256, 64), 'dark': (1792, 2112, 64, 64)}, 2048, 2560, ('steel', 'yellow', 'grey', 'red', 'wood'), 57)
FOLD = 17.0


def textures():
    n = K.n; d = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'textures'); a = np.asarray(Image.open(os.path.join(d, 'earthworks.png')).convert('RGB')).astype(float)[:1024, :1024]      # та сама трава, що у валів
    K.cut(K.rgb, 'grass')[:] = a; K.cut(K.gloss, 'grass')[:] = 12; K.cut(K.rel, 'grass')[:] = n('grass', 1.4) * .6
    for k, base in (('water', (52, 64, 54)), ('weed', (56, 66, 44))):
        K.fill(k, base, 238, 0, .006, .05); _, _, w, h = K.reg[k]; y, x = np.mgrid[0:h, 0:w]; e = np.minimum(np.minimum(x, w - 1 - x) / w * 12.6, np.minimum(y, h - 1 - y) / h * 18.6); K.blend(k, np.clip(1 - e / 1.3, 0, 1) * .55, (92, 98, 70)); K.cut(K.rel, k)[:] += n(k, 7) * .16 + n(k, 20) * .35
    m = np.clip((n('weed', 40) * .6 + n('weed', 12) * .4 + np.clip(1.6 - e, 0, 2) * .7 - .55) * 4, 0, 1); f = n('weed', 1.3); K.blend('weed', m * .93, (np.array((112., 132., 58.)) + f[..., None] * 13)); K.cut(K.gloss, 'weed')[:] -= m * 205; K.cut(K.rel, 'weed')[:] += m * f * .5      # ряска
    K.concrete('conc', (152, 149, 140), .5, None, 0, .3)
    for k, moss in (('slab', .35), ('slab2', .95)): K.concrete(k, (156, 153, 143) if k == 'slab' else (132, 128, 116), .5, None, 0, moss); K.lines(k, (0, .994), (.01, .99), 4, .45, 2.5); y = np.linspace(0, 1, 256)[:, None]; K.blend(k, np.clip((y - .70) / .12, 0, 1) * (.75 + .15 * n(k, 10)), (72, 78, 56))      # мокра смуга біля води
    draw_tufts(K, 'tuft'); draw_tufts(K, 'reed', 4, ((104, 122, 62), (166, 150, 98)), 34)
    for k, c, r in (('steel', (120, 114, 104), 1.05), ('yellow', (196, 160, 52), 1.35), ('grey', (158, 162, 158), 1.35), ('red', (158, 44, 34), 1.4)): K.paint(k, c, r, .09, 85, 80 if k == 'steel' else 0)
    K.wood('wood', (126, 108, 82)); K.fill('dark', (18, 18, 16), 10); K.fill('ring', (222, 220, 210), 70); K.draw('ring', lambda q, w, h: [q.rectangle((i * w // 4 + 10, 0, i * w // 4 + 34, h), fill=(196, 56, 36)) for i in range(4)])
    K.paint('lid', (112, 118, 104), 1.1, .12, 70, 0, .3); K.draw('lid', lambda q, w, h: [q.ellipse((128 + 108 * math.cos(t) - 6, 128 + 108 * math.sin(t) - 6, 128 + 108 * math.cos(t) + 6, 128 + 108 * math.sin(t) + 6), fill=(70, 66, 58)) for t in np.arange(12) * math.pi / 6])
    K.paint('mesh', (120, 114, 104), 1.1, .1, 60, 60); _, _, w, h = K.reg['mesh']; y, x = np.mgrid[0:h, 0:w]; g = np.minimum(x % 32, y % 16) >= 5; K.cut(K.alpha, 'mesh')[g] = 0; K.cut(K.rel, 'mesh')[~g] += 1.5
    F = ImageFont.truetype('arialbd.ttf', 150); K.fill('sign', (184, 34, 30), 110)
    def pv(q, w, h): q.rectangle((8, 8, w - 9, h - 9), outline=(236, 234, 226), width=7); b = q.textbbox((0, 0), 'ПВ', font=F); q.text(((w - b[2] - b[0]) / 2, (h - b[3] - b[1]) / 2), 'ПВ', font=F, fill=(238, 236, 228))
    K.draw('sign', pv); K.save()


def turf(m, G):
    """дерн: сітка G лицем угору; трикутники розрізано по лініях дзеркального повтору трави, щоб вона на них не змазувалася"""
    w = Mesh(); Z.grid(w, G, lambda p, n, c: ((p[0] * .92 + p[1] * .39 + 40) / FOLD, (p[1] * .92 - p[0] * .39 + p[2] * .8 + 40) / FOLD), nfix=lambda p, n: n if n[2] > 0 else -n); mirrored(lambda *a: Z.add_tri(m, *a), Z.uv, 'grass', w.tris)


def rail(m, P, h=1.05, reg='yellow', step=2.0, rows=(.55, 1.05), base=0.):
    """трубчаста огорожа вздовж ламаної; P - точки (x, y, z)"""
    P = [np.array(p, float) for p in P]; up = np.array([0, 0, 1.])
    for a, b in zip(P, P[1:]):
        k = max(1, round(np.linalg.norm(b - a) / step))
        for i in range(k + (b is P[-1])): p = a + (b - a) * i / k; pipe(m, [p - up * (.15 + base), p + up * h], .024, reg, 8)
    for z in rows: pipe(m, [p + up * z for p in P], .02, reg, 8)


# ---------------------------------------------------------------- водойма
WX, WY, HW, HC = 6.0, 9.0, .35, 1.0      # півосі дзеркала, рівень води, гребінь


def loop(hx, hy, r, k): return [(sx * hx + r * math.cos(math.radians(a0 + 90 * t)), sy * hy + r * math.sin(math.radians(a0 + 90 * t)), (sx * hx, sy * hy), math.radians(a0 + 90 * t)) for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)) for t in np.linspace(0, 1, k)]


def pond(m, old=False):
    lo = Z.LOW; S = 1.5; ix, iy = WX + (HC - HW) * S, WY + (HC - HW) * S; dz = .20; bx, by = WX - dz * S, WY - dz * S; sl = 'slab2' if old else 'slab'
    face(m, [(-WX - .02, -WY - .02, HW), (WX + .02, -WY - .02, HW), (WX + .02, WY + .02, HW), (-WX - .02, WY + .02, HW)], (0, 0, 1), [Z.uv('weed' if old else 'water', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    r = np.random.default_rng(4)
    for ax, s in (('x', 1), ('x', -1), ('y', 1), ('y', -1)):                 # укоси під плитами 3 м
        L, e = (iy, bx) if ax == 'x' else (ix, by); top = ix if ax == 'x' else iy; mit = (HC - HW + dz) * S; k = 1 if lo else max(1, round(2 * L / 3)); C = np.linspace(-L, L, k + 1); V = (lambda u, o, z: (s * o, u, z)) if ax == 'x' else (lambda u, o, z: (u, s * o, z)); n = V(0, -1, 1.5); n = np.array(n, float) * (1, 1, 1)
        n = np.array([-s * 1., 0, S]) if ax == 'x' else np.array([0, -s * 1., S]); n /= np.linalg.norm(n)
        for a, b in zip(C, C[1:]):
            j = 0 if lo or not old else r.normal(0, .018); g = 0 if lo else .012; a, b = a + g, b - g; q = lambda u: min(max(u, -L + mit), L - mit); P = [V(q(a), e, HW - dz + j), V(q(b), e, HW - dz + j), V(b, top, HC + j), V(a, top, HC + j)]
            face(m, P, n, [Z.uv(sl, *u) for u in (((q(a) - a) / (b - a), 0), ((q(b) - a) / (b - a), 0), (1, 1), (0, 1))])
        c = .28; box_ = (min(s * top, s * (top + c)), max(s * top, s * (top + c)), -L - (c if ax == 'x' else 0), L + (c if ax == 'x' else 0)) if ax == 'x' else (-L, L, min(s * top, s * (top + c)), max(s * top, s * (top + c)))
        solid(m, *box_, HC - .15, HC + .04, 'conc', (2.4, 2.4), faces='nsewt')
    # гребінь і зовнішній укіс під дерном
    prof = [(.0, HC - .01), (.5, HC + .02), (.95, HC - .02), (1.25, HC - .14), (1.9, HC * .55), (2.5, .16), (2.85, -.05), (3.1, -.35)]; prof = prof if not lo else [prof[i] for i in (0, 2, 4, 7)]; B = loop(ix + .26, iy + .26, 0, 3 if lo else 6); R = []
    for (x, y, c, a), (x2, y2, c2, a2) in zip(B, B[1:] + B[:1]):
        k = 1 if lo else max(1, round(math.dist((x, y), (x2, y2)) / .9)); R += [(x + (x2 - x) * t, y + (y2 - y) * t, a) for t in np.arange(k) / k]
    j = r.normal(0, .05, len(R)); j = (j + np.roll(j, 1) + np.roll(j, 2)) / 1.6 * (0 if lo else 1); G = [[(x + math.cos(a) * e * (1 + w), y + math.sin(a) * e * (1 + w), z + (w * .5 if .3 < z < HC - .05 else 0)) for e, z in prof] for (x, y, a), w in zip(R, j)]; G.append(G[0])
    turf(m, G)
    # місток, труба, покажчик, сходи
    y0 = -iy - .3; y1 = -WY + 1.6; zt = HC + .16
    for x in (-.55, .55): pipe(m, [(x, y0 - .3, zt - .06), (x, y1, zt - .06)], .05, 'steel', 8); pipe(m, [(x, y1 - .15, HW - .3), (x, y1 - .15, zt - .08)], .05, 'steel', 8)
    if lo: sheet(m, [(-.6, y0 - .3, zt), (.6, y0 - .3, zt), (.6, y1, zt), (-.6, y1, zt)], (0, 0, 1), 'steel')
    else:
        for i, q in enumerate(np.arange(y0 - .3, y1 - .1, .2)): box(m, -.6, .6, q + .01, q + .19, zt - .035, zt + (.004 if i % 3 else 0), 'wood', .006)
    rail(m, [(-.58, y0 - .2, zt), (-.58, y1 - .04, zt), (.58, y1 - .04, zt), (.58, y0 - .2, zt)], reg='grey' if old else 'yellow', step=1.4)
    pipe(m, [(.95, y1 - .3, HW - .25), (.95, y1 - .3, HC + .32), (.95, -iy - 2.1, HC + .32), (.95, -iy - 3.2, .62), (.95, -iy - 3.75, .62)], .075, 'red' if not old else 'steel', 12, bend=.22)
    turn(m, [(.075, 0), (.11, 0), (.11, .05), (.09, .06), (.09, .14), (.10, .15), (.10, .2), (0, .2)], 'grey', (.95, -iy - 3.72, .62), (0, -1, 0), 20)                                              # з'єднувальна головка
    for q in (y0 + .1, -iy - 3.45): pipe(m, [(.95, q, -.1 if q < y0 else HC - .1), (.95, q, .56 if q < y0 else HC + .25)], .035, 'steel', 8)
    solid(m, .55, 1.35, -iy - 4.0, -iy - 3.05, -.1, .1, 'conc', (2.4, 2.4))
    for i in range(6): q = -iy - 1.2 - i * .31; z = max(float(np.interp(-iy - .26 - q + .15, [u[0] for u in prof], [u[1] for u in prof])), 0) + .09; solid(m, -.6, .55, q - .32, q, z - .35, z, 'conc', (2.4, 2.4))                                                            # сходи на обвалування
    x, y = -1.9, -iy - 1.1; pipe(m, [(x, y, HC - .4), (x, y, HC + 1.9)], .03, 'grey', 10); sheet(m, [(x - .3, y - .04, HC + 1.35), (x + .3, y - .04, HC + 1.35), (x + .3, y - .04, HC + 1.95), (x - .3, y - .04, HC + 1.95)], (0, -1, 0), 'sign', .006, back='dark')
    if not old:
        X, Y, z = ix + .75, iy + .75, HC; rail(m, [(-.62, -Y, z), (-X, -Y, z), (-X, Y, z), (X, Y, z), (X, -Y, z), (1.25, -Y, z)], step=2.4)
        x, y = 2.6, -Y - .06; t = np.linspace(0, 2 * math.pi, 13 if lo else 33); G = [[(x + (.30 + .07 * math.cos(b)) * math.cos(a), y - .05 + .055 * math.sin(b), HC + .72 + (.30 + .07 * math.cos(b)) * math.sin(a)) for b in np.linspace(0, 2 * math.pi, 5 if lo else 13)] for a in t]                      # рятувальне коло на огорожі
        i = np.arange(len(t)); U = {}; ring(m, G)
    if not lo:
        q = np.random.default_rng(9); P = []
        while len(P) < (150 if old else 60):
            a = R[q.integers(len(R))]; e = q.uniform(.6, 2.7); p = (a[0] + math.cos(a[2]) * e, a[1] + math.sin(a[2]) * e)
            if abs(p[0] - .2) > 1.4 or p[1] > 0: P.append((*p, float(np.interp(e, [u[0] for u in prof], [u[1] for u in prof])) - .02))
        tufts(m, P, 'tuft', .6 if old else .42, q)
        if old:
            P = []
            for c, s0, k in (((-WX + .3, 5), (.5, 2.6), 46), ((WX - .4, -3), (.45, 3.2), 42), ((2.5, WY - .4), (2.6, .45), 40), ((-WX + .5, -6.5), (.4, .9), 14)): P += [(min(max(c[0] + q.normal(0, s0[0]), -WX), WX), min(max(c[1] + q.normal(0, s0[1]), -WY), WY), HW - .02) for _ in range(k)]
            tufts(m, P, 'reed', 1.7, q)


def ring(m, G):
    G = np.array(G); n, k = len(G) - 1, G.shape[1] - 1
    for i in range(n):
        ca, cb = G[i, :-1].mean(0), G[i + 1, :-1].mean(0)
        for j in range(k):
            Q = [(i, j, ca), (i + 1, j, cb), (i + 1, j + 1, cb), (i, j + 1, ca)]; U = [Z.uv('ring', (i + a) / n, (j + b) / k) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
            for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [G[Q[a][0], Q[a][1]] for a in t], [G[Q[a][0], Q[a][1]] - Q[a][2] for a in t], [U[a] for a in t])


# ---------------------------------------------------------------- резервуари під дерном
DT, LT, STEP, TOP = 2.76, 9.1, 4.2, 1.9


def neck(m, x, y, z, r, h, open_=False):
    """залізобетонне кільце з люком на болтах"""
    turn(m, [(r + .12, -.3), (r + .12, h), (r, h), (r, h - .06), (0, h - .06)], 'conc', (x, y, z), n=28); turn(m, [(r - .02, h - .06), (r - .02, h + .05), (r - .05, h + .07)], 'grey', (x, y, z), n=28); q = r - .05; N = 10 if Z.LOW else 28
    P = [(x + q * math.cos(a), y + q * math.sin(a), z + h + .07) for a in np.arange(N) * 2 * math.pi / N]; face(m, P, (0, 0, 1), [Z.uv('lid', .5 + .47 * math.cos(a), .5 + .47 * math.sin(a)) for a in np.arange(N) * 2 * math.pi / N]); pipe(m, [(x - .1, y, z + h + .07), (x - .1, y, z + h + .13), (x + .1, y, z + h + .13), (x + .1, y, z + h + .07)], .011, 'grey', 6, bend=.03)


def valve(m, x, y, z, r=.055):
    """засувка на трубі вздовж y: корпус, фланці, шпиндель, маховик"""
    for q in (-.16, .13): turn(m, [(r, 0), (r * 1.9, 0), (r * 1.9, .03), (r, .03)], 'grey', (x, y + q, z), (0, 1, 0), 18)
    turn(m, [(r * 1.1, -.14), (r * 1.5, -.07), (r * 1.5, .07), (r * 1.1, .14)], 'grey', (x, y, z), (0, 1, 0), 18); turn(m, [(r * 1.25, 0), (r * 1.25, .16), (r * 1.7, .16), (r * 1.7, .2), (r * .7, .2), (r * .4, .34), (.012, .36), (.012, .46)], 'grey', (x, y, z), (0, 0, 1), 16)
    t = np.linspace(0, 2 * math.pi, 9 if Z.LOW else 21); pipe(m, [(x + .13 * math.cos(a), y + .13 * math.sin(a), z + .44) for a in t], .011, 'red', 6, bend=0, caps=False)
    for a in (0, math.pi / 2): pipe(m, [(x - .13 * math.cos(a), y - .13 * math.sin(a), z + .44), (x + .13 * math.cos(a), y + .13 * math.sin(a), z + .44)], .008, 'red', 5, caps=False)


def tanks(m, n=3):
    lo = Z.LOW; hx, hy = (n - 1) * STEP / 2 + DT / 2 + .9, LT / 2 + .9; S = 1.6; st = 2.4 if lo else .75
    def zf(x, y):
        k = .38; e = lambda a, h, w: (h + TOP * S + .25 * math.sin(w * .55 + a) - a) / S; bump = 0 if n == 1 else .05 * math.cos((x + (n - 1) * STEP / 2) * 2 * math.pi / STEP); F = [TOP + bump - .006 * (y * y), e(abs(x), hx, y), e(abs(y), hy, x)]
        return -k * math.log(sum(math.exp(-min(f, 40) / k) for f in F)) + (math.sin(x * 1.1 + y * .7) + math.sin(y * 1.3 - x * .6)) * .025
    ax = lambda h: np.linspace(-h - TOP * S - .9, h + TOP * S + .9, 2 * max(2, round((h + TOP * S + .9) / st)) + 1); turf(m, [[(x, y, max(zf(x, y), -.4)) for y in ax(hy)] for x in ax(hx)])
    yv = -hy - TOP * S - .35; X = [(i - (n - 1) / 2) * STEP for i in range(n)]
    for i, x in enumerate(X):
        a, b, c = LT * .30, -LT * .05, -LT * .34; neck(m, x, a, zf(x, a), .42, .34); neck(m, x, b, zf(x, b), .24, .26)
        z = zf(x, c); solid(m, x - .22, x + .22, c - .22, c + .22, z - .3, z + .06, 'conc', (2.4, 2.4)); pipe(m, [(x, c, z), (x, c, z + 2.3)], .038, 'grey', 10); turn(m, [(.04, 0), (.10, .03), (.13, .07), (.13, .17), (.16, .19), (.02, .27), (0, .27)], 'grey', (x, c, z + 2.28), n=20)                         # дихальний клапан
        q = x + .75; z0 = zf(q, -hy - TOP * S * .62); pipe(m, [(q, -hy - TOP * S * .45, .38), (q, yv - .75, .38)], .055, 'steel', 12); valve(m, q, yv - .12, .38)
        solid(m, q - .42, q + .42, -hy - TOP * S * .9, -hy - TOP * S * .9 + .5, -.1, .82, 'conc', (2.4, 2.4))                                                                                                # оголовок виходу труби
    if n > 1:
        a, b = X[0] + .75, X[-1] + .75; pipe(m, [(a - .5, yv - .8, .38), (b + 1.2, yv - .8, .38)], .075, 'steel', 12); turn(m, [(.075, 0), (.13, 0), (.13, .03), (0, .03)], 'grey', (b + 1.2, yv - .8, .38), (1, 0, 0), 20)
        for q in np.linspace(a - .3, b + .9, n + 1): solid(m, q - .12, q + .12, yv - .95, yv - .65, -.1, .3, 'conc', (2.4, 2.4))
    else: q = X[0] + .75; turn(m, [(.055, 0), (.11, 0), (.11, .04), (0, .04)], 'grey', (q, yv - .72, .38), (0, -1, 0), 18); solid(m, q - .12, q + .12, yv - .7, yv - .45, -.1, .32, 'conc', (2.4, 2.4))
    xs = X[0] - 1.0; ys = np.linspace(-hy - TOP * S + .15, -hy + .15, 11); w = .45                                                                                                                              # сходи з перилами
    for i, y in enumerate(ys[:-1]): z = max(zf(xs, (y + ys[i + 1]) / 2), 0) + .07; solid(m, xs - w, xs + w, y, ys[i + 1] + .02, z - .3, z, 'conc', (2.4, 2.4))
    rail(m, [(xs - w - .06, ys[0], max(zf(xs, ys[0]), 0)), (xs - w - .06, ys[-1], zf(xs, ys[-1]))], reg='yellow', step=1.5)
    if not lo:
        q = np.random.default_rng(12 + n); P = []
        while len(P) < 40 + 25 * n:
            x, y = q.uniform(-hx - 2.6, hx + 2.6), q.uniform(-hy - 2.4, hy + 2.6); z = zf(x, y)
            if z > .05 and not (abs(x - xs) < .8 and y < -hy + .4) and all(math.hypot(x - a, (y - b) * 1) > .9 for a in X for b in (LT * .3, -LT * .05, -LT * .34)): P.append((x, y, z - .02))
        tufts(m, P, 'tuft', .45, q)


if __name__ == '__main__':
    textures(); H = ('GLOBAL_no_blend\t0.5',); L = ((False, 0, 250), (True, 250, 3000))
    K.export('fire_safety/fire_pond_12x18m', pond, L, H); K.export('fire_safety/fire_pond_12x18m_overgrown', pond, L, H, old=True); K.export('fuel_storage/tanks_buried_3x50m3', tanks, L, H, n=3); K.export('fuel_storage/tank_buried_50m3', tanks, L, H, n=1)
