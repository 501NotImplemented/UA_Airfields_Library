"""Привокзальна площа: buildings/bus_stop_{blue,white} і buildings/phone_booth{,_pair}.

За фото з Commons: зупинка в Шаповалівці (синя з жовтим, кругле вікно в боковій стіні) і така сама біла у Федорівці (категорія Bus stops in Ukraine); жовті таксофони Прип'яті (Telephone booths in Ukraine).
Розміри типові, зняті з пропорцій на фото: зупинка 4,2 x 2,0 x 2,45 м під плитою 5,0 x 2,7 м; будка 0,9 x 0,9 x 2,2 м. Напис на зупинці загальний - АЕРОПОРТ; біла без напису.
Осі: x праворуч, y вперед, z вгору; лице на південь (-y). Запуск: python make_station_square.py [тека виводу]"""
import math

import numpy as np
from PIL import ImageFont

import make_skp11 as Z
from asset_kit import Kit, MOSS, face, put, solid, turn, wall
from make_stand_equipment import box, pipe

K = Kit('station_square', {'blue': (0, 0, 640, 640), 'yellow': (640, 0, 640, 640), 'white': (1280, 0, 640, 640), 'conc': (0, 640, 384, 384), 'ribs': (384, 640, 256, 384), 'sign': (640, 640, 768, 160), 'slab': (1408, 640, 384, 384),
                           'bench': (640, 800, 768, 48), 'ybar': (640, 848, 768, 48), 'rbar': (640, 896, 768, 32), 'grey': (640, 928, 768, 32), 'black': (640, 960, 64, 64), 'glass': (704, 960, 64, 64), 'dial': (768, 960, 64, 64), 'phone': (832, 960, 64, 64),
                           'ypan': (1792, 640, 256, 256)}, 2048, 1024, ('bench', 'ybar', 'rbar', 'grey'), 47)
T = (2.6, 2.6)


def plaster(k, c):
    """побілена чи фарбована штукатурка: розводи пензля, облуплене знизу, патьоки згори"""
    _, _, w, h = K.reg[k]; K.fill(k, c, 24, 0, .022, .022); K.blend(k, np.clip(K.n(k, 4, 40) * .10, 0, .16), np.array(c) * .86); v = np.linspace(1.25, 0, h)[:, None]                         # v = 0 унизу ділянки
    low = np.clip(v * 0 + np.linspace(-9.5, 1.15, h)[:, None], 0, 1.2); m = np.clip((low + K.n(k, 10) * .55 + K.n(k, 3) * .25 - .95) * 3, 0, 1); K.blend(k, m * .85, (150, 145, 134)); K.cut(K.rel, k)[:] += K.n(k, 2) * .25 - m * 1.6
    chip = np.clip((K.n(k, 7) * .7 + K.n(k, 2) * .35 - 2.35 - .25 * K.n(k, 60)) * 4, 0, 1); K.blend(k, chip * .8, (168, 162, 150)); K.cut(K.rel, k)[:] -= chip * 1.3
    K.blend(k, np.clip(K.n(k, 60, 3) * .4 + K.n(k, 20, 14) * .4 - .62, 0, .5) * .55, (104, 98, 86)); K.blend(k, np.clip(np.linspace(-14, 1, h)[:, None] + K.n(k, 16) * .5, 0, 1) * .4, (92, 88, 72))


def textures():
    plaster('blue', (96, 152, 194)); plaster('yellow', (206, 186, 130)); plaster('white', (204, 202, 194)); K.concrete('conc', (140, 137, 128), .5, (192, 192)); K.concrete('slab', (196, 194, 186), .7, moss=0)
    K.corrugated('ribs', (150, 154, 150), 14, 3.2, 70, 0, amp=2.4); K.wood('bench', (104, 92, 78), 1); K.paint('ybar', (204, 160, 34), 2.9, .06, 110); K.paint('rbar', (150, 50, 38), 1.8, .08, 90); K.paint('ypan', (204, 160, 34), 1.9, .06, 110, 0, .25)
    K.paint('grey', (122, 126, 124), 2.2, .1, 90, 60); K.fill('black', (30, 30, 31), 110); K.paint('phone', (112, 124, 128), 2.4, .06, 110); K.fill('dial', (40, 40, 41), 120); K.fill('glass', (150, 176, 168), 225, 0, .03, .08); K.cut(K.alpha, 'glass')[:] = 36
    K.paint('sign', (30, 78, 160), 2.5, .05, 110, 0, .12)
    def text(d, w, h): f = ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf', 104); d.rectangle([7, 7, w - 8, h - 8], outline=(224, 226, 224), width=5); d.text((w / 2, h / 2 + 2), 'АЕРОПОРТ', font=f, fill=(226, 228, 226), anchor='mm')
    K.draw('sign', text)
    def dial(d, w, h):
        d.ellipse([3, 3, 60, 60], fill=(170, 172, 168)); d.ellipse([22, 22, 41, 41], fill=(60, 60, 60))
        for i in range(10): a = math.radians(-60 - 30 * i); x, y = 31.5 + 21 * math.cos(a), 31.5 + 21 * math.sin(a); d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(34, 34, 34))
    K.draw('dial', dial); K.save()


# ---------------------------------------------------------------- зупинка
W, D, HT, WT = 2.1, 1.0, 2.45, .16                                                          # пів довжини, пів глибини, висота, товщина стіни


def round_wall(m, x0, x1, out, inn, rim, c=(0., 1.28), r=.56):
    """бокова стіна з круглим вікном: out - колір зовні (x1), inn - зсередини (x0)"""
    n = 16 if Z.LOW else 48; A = sorted([2 * math.pi * k / n for k in range(n)] + [math.atan2(z - c[1], y - c[0]) % (2 * math.pi) for y in (-D, D) for z in (0, HT)])
    def edge(a):
        u, v = math.cos(a), math.sin(a); t = min((D if u > 0 else -D) / u - c[0] / u if abs(u) > 1e-9 else 1e9, ((HT if v > 0 else 0) - c[1]) / v if abs(v) > 1e-9 else 1e9); return np.array([c[0] + u * t, c[1] + v * t])
    for a, b in zip(A, A[1:] + [A[0] + 2 * math.pi]):
        if b - a < 1e-6: continue
        q = [np.array([c[0] + r * math.cos(a), c[1] + r * math.sin(a)]), edge(a), edge(b), np.array([c[0] + r * math.cos(b), c[1] + r * math.sin(b)])]
        for x, s, k in ((x1, 1, out), (x0, -1, inn)): face(m, [(x, p[0], p[1]) for p in q], (s, 0, 0), [Z.uv(k, (p[0] + D) / 2.6, p[1] / 2.6) for p in q])
        na, nb = [(0, -math.cos(t), -math.sin(t)) for t in (a, b)]; P = [(x0, *q[0]), (x1, *q[0]), (x1, *q[3]), (x0, *q[3])]; U = [Z.uv(rim, u, .3 + .4 * ((t / math.pi) % 1 if t < math.pi else 2 - t / math.pi)) for u, t in ((0, a), (.06, a), (.06, b), (0, b))]
        Z.add_tri(m, (P[0], P[1], P[2]), (na, na, nb), U[:3]); Z.add_tri(m, (P[0], P[2], P[3]), (na, nb, nb), (U[0], U[2], U[3]))
    wall(m, (x0, -D, 0), (1, 0, 0), x1 - x0, HT, out, T); wall(m, (x1, D, 0), (-1, 0, 0), x1 - x0, HT, out, T)


def slab(m, hx, hy, z0, z1, r, cy=0.):
    """плита даху з округленими кутами"""
    n = 2 if Z.LOW else 8; P = [(sx * (hx - r) + r * math.cos(a), cy + sy * (hy - r) + r * math.sin(a), (math.cos(a), math.sin(a))) for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)) for a in np.radians(np.linspace(a0, a0 + 90, n + 1))]
    for z, s in ((z1, 1), (z0, -1)): face(m, [(x, y, z) for x, y, _ in P], (0, 0, s), [Z.uv('slab', .5 + x / hx * .49, .5 + (y - cy) / hy * .49) for x, y, _ in P])
    for (xa, ya, na), (xb, yb, nb) in zip(P, P[1:] + P[:1]):
        q = [(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)]; L = min(math.hypot(xb - xa, yb - ya) / 5.2, 1); U = [Z.uv('slab', *p) for p in ((0, .90), (L, .90), (L, .93), (0, .93))]; N = [(*k, 0) for k in (na, nb, nb, na)]
        Z.add_tri(m, q[:3], N[:3], U[:3]); Z.add_tri(m, (q[0], q[2], q[3]), (N[0], N[2], N[3]), (U[0], U[2], U[3]))


def stop(m, main='blue', side='yellow', sign=True):
    solid(m, -2.45, 2.45, -1.55, 1.2, -.15, .05, 'conc', (2.0, 2.0)); z = .05
    wall(m, (-W, -D, 0), (1, 0, 0), WT, HT, main, T); wall(m, (-W, D, 0), (0, -1, 0), 2 * D, HT, main, T); wall(m, (-W + WT, -D, 0), (0, 1, 0), 2 * D - WT, HT, main, T, off=(.4, 0))               # ліва стіна
    wall(m, (W - WT, D, 0), (-1, 0, 0), 2 * W - WT, HT, main, T, off=(1.1, 0)); split = 2.9                                  # задня стіна, праворуч смуга другого кольору
    wall(m, (-W + WT, D - WT, 0), (1, 0, 0), split, HT, main, T, off=(.7, 0)); wall(m, (-W + WT + split, D - WT, 0), (1, 0, 0), 2 * W - 2 * WT - split, HT, side, T)
    round_wall(m, W - WT, W, side, side, main); slab(m, 2.5, 1.36, HT, HT + .15, .22, -.12)
    for x in (-.75, .75): solid(m, x - .17, x + .17, .34, .70, .05, .40, 'slab', (1.4, 1.4))
    for y in (.39, .525, .66): box(m, -1.25, 1.25, y - .058, y + .058, .40, .44, 'bench', .006)
    if sign:
        zb = HT + .15; y = -1.30
        for x in (-1.75, -.35): box(m, x - .02, x + .02, y, y + .04, zb - .01, zb + .50, 'grey', .003)
        for zz in (zb + .10, zb + .44): box(m, -2.12, .02, y - .006, y + .016, zz - .015, zz + .015, 'grey', .003)
        for x in (-2.135, .035): box(m, x - .015, x + .015, y - .006, y + .012, zb + .04, zb + .50, 'grey', .003)
        box(m, -2.15, .05, y - .03, y - .004, zb + .04, zb + .50, 'grey', .004); face(m, [(-2.15, y - .0312, zb + .04), (.05, y - .0312, zb + .04), (.05, y - .0312, zb + .50), (-2.15, y - .0312, zb + .50)], (0, -1, 0), [Z.uv('sign', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])


# ---------------------------------------------------------------- телефонна будка
B, BZ = .45, (.62, .985, 1.35, 1.715, 2.08)                                                 # пів ширини, рівні горизонтальних брусків


def quad(m, x0, x1, z0, z1, reg, sides=(1, -1), tile=False):
    """лист у площині y = 0 місцевих осей"""
    for s in sides: U = [(0, 0), (1, 0), (1, 1), (0, 1)]; face(m, [(x0, -s * .001, z0), (x1, -s * .001, z0), (x1, -s * .001, z1), (x0, -s * .001, z1)], (0, -s, 0), [Z.uv(reg, *u) for u in U])


def panel(m, w, lower, frame, glass, handle=False):
    """стінка чи дверцята: x від 0 до w, площина y = 0; glass - будувати лише скло"""
    if glass:
        for a, b in zip(BZ, BZ[1:]): quad(m, .03, w - .03, a, b, 'glass')
        return
    for x in (.0175, w - .0175): box(m, x - .0175, x + .0175, -.016, .016, .09, 2.10, frame, .003)
    for z in (.105,) + BZ: box(m, .03, w - .03, -.014, .014, z - .016, z + .016, frame, .003)
    box(m, .03, w - .03, -.008, .008, .115, BZ[0] - .01, lower, .002) if lower != 'ribs' else quad(m, .03, w - .03, .115, BZ[0] - .01, 'ribs')
    if handle: pipe(m, [(w - .06, -.014, .95), (w - .06, -.06, .95), (w - .06, -.06, 1.38), (w - .06, -.014, 1.38)], .009, 'ybar', 8, bend=.02)


def booth(m, x=0., ajar=0., glass=False, left=True):
    put(m, panel, .80, 'ribs', 'rbar', glass, True, at=(x - .40, -B + .02, 0), yaw=-math.radians(ajar))
    for s in (-1, 1):
        if s < 0 and not left: continue
        put(m, panel, .80, 'ypan', 'rbar', glass, at=(x + s * (B - .012), -.40, 0), yaw=math.pi / 2)
    if glass: return
    for sx in (-1, 1):
        if sx < 0 and not left: continue
        for sy in (-1, 1): box(m, x + sx * B - .03, x + sx * B + .03, sy * B - .03 , sy * B + .03, .02, 2.12, 'ybar', .006)
    put(m, quad, -B, B, .06, 2.1, 'ribs', at=(x, B - .02, 0))
    solid(m, x - B - .02, x + B + .02, -B - .02, B + .02, -.10, .06, 'conc', (2.0, 2.0)); box(m, x - B - .035, x + B + .035, -B - .04, B + .035, 2.10, 2.20, 'ypan', .012)
    box(m, x - B + .01, x + B - .01, -B + .01, B - .01, 2.20, 2.215, 'grey', .004)
    y = B - .03; box(m, x - .15, x + .15, y - .02, y, 1.02, 1.62, 'phone', .004); box(m, x - .125, x + .125, y - .17, y - .02, 1.14, 1.50, 'phone', .014)          # таксофон
    r = .062; n = 10 if Z.LOW else 24; face(m, [(x - .03 + r * math.cos(a), y - .1712, 1.35 + r * math.sin(a)) for a in np.arange(n) * 2 * math.pi / n], (0, -1, 0), [Z.uv('dial', .5 + .46 * math.cos(a), .5 + .46 * math.sin(a)) for a in np.arange(n) * 2 * math.pi / n])
    box(m, x + .05, x + .10, y - .178, y - .168, 1.20, 1.24, 'black', .002); box(m, x - .35, x - .16, y - .22, y, 1.00, 1.02, 'grey', .003)
    if not Z.LOW:
        h = x + .165; pipe(m, [(h, y - .10, 1.22), (h, y - .10, 1.44)], .014, 'black', 10)                                                                      # слухавка і шнур
        for z in (1.21, 1.45): turn(m, [(0, -.028), (.026, -.026), (.030, 0), (.020, .012), (0, .012)], 'black', (h, y - .118, z), (0, 1, 0), 14)
        pipe(m, [(h, y - .10, 1.20), (h + .02, y - .09, 1.00), (h - .03, y - .08, .90), (h - .08, y - .06, 1.02), (h - .09, y - .06, 1.15)], .005, 'black', 6, bend=.05, caps=False)


def pair(m, glass=False): booth(m, -.45, 0, glass); booth(m, .45, 68, glass, left=False)


if __name__ == '__main__':
    textures(); L = ((False, 0, 130), (True, 130, 1200))
    K.export('buildings/bus_stop_blue', stop, L); K.export('buildings/bus_stop_white', lambda m: stop(m, 'white', 'white', False), L); L = ((False, 0, 80), (True, 80, 700))
    K.export('buildings/phone_booth', booth, L, glass=lambda m: booth(m, glass=True)); K.export('buildings/phone_booth_pair', pair, L, glass=lambda m: pair(m, True))
