"""Пристрілювальний тир для бортових гармат: вал-уловлювач із мішенню (earthworks/gun_range_bank) і бетонна плита для літака (earthworks/gun_range_stand).

Розміри - обмірний план стенда на аеродромі Біблис (morr-siedelsbrunn.de, Anlagen Teil 1): П-подібний вал 38 м завширшки й близько 5 м заввишки, цегляні стінки 5 м обабіч мішені,
плита 16 x 6 x 0,3 м, вісім римів (поперек через 3 м, уздовж 1,1 - 2,2 - 1,1 м), до мішені близько 60 м. Планів радянських тирів не знайдено, тож для них схема прийнята та сама.
Припущення: вигляд дерев'яного щита (7 x 3,6 м на стовпах) і розмітка мішені. Дерн - той самий, що у валів earthworks.
Осі: x схід, y північ, z вгору; при курсі 0 вал відкритий на південь (як капоніри), літак на плиті стоїть носом на північ; центр плити - за 62 м на південь від центру вала.
Запуск: python make_gun_range.py [тека виводу]"""
import math
import os

import numpy as np
from PIL import Image

import make_earthworks as Q
import make_skp11 as Z
import make_stand_equipment as E
from asset_kit import DUST, Kit, face, solid, wall
from make_stand_equipment import box, pipe

V = np.array
REG = {'grass': (0, 0, 1024, 1024), 'sand': (1030, 0, 1018, 500), 'boards': (1030, 510, 512, 384), 'mark': (1550, 510, 384, 288), 'slab': (0, 1030, 2048, 768), 'brick': (0, 1804, 512, 240), 'conc': (520, 1804, 512, 128), 'wood': (520, 1940, 512, 48), 'steel': (520, 1995, 512, 48)}
K = Kit('gun_range', REG, 2048, 2048, ('wood', 'steel'), 77)
HB, XO, YO, YS, R = 5.0, 19., 13.5, -21., 12.                                                 # висота, зовнішня підошва: x, північ, кінці крил; радіус кута
WALL = (-1.0, 4.0, 2.3)                                                                       # цегляні стінки: y0, y1, висота


def textures():
    E.K = K; src = np.asarray(Image.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'textures', 'earthworks.png')).convert('RGB')).astype(float); K.cut(K.rgb, 'grass')[:] = src[:1024, :1024]; K.cut(K.gloss, 'grass')[:] = 12; K.cut(K.rel, 'grass')[:] = K.n('grass', 1.5) * .8
    K.concrete('slab', (150, 147, 138), .4, (512, 256), 0, .3); _, _, w, h = REG['slab']; P = lambda y, x: ((y + 8) / 16 * w, (3 - x) / 6 * h)       # u - уздовж плити (північ праворуч)
    def draw(d, w, h):
        for sx in (-1.5, 1.5):
            for y in RINGS: a, b = P(y, sx); d.rounded_rectangle([a - 22, b - 17, a + 22, b + 17], 7, fill=(62, 58, 52))
    K.draw('slab', draw); y = np.linspace(3, -3, h)[:, None]; K.blend('slab', np.clip(np.exp(-((np.abs(y) - 1.5) / .22) ** 2) * (.30 + .2 * K.n('slab', 6, 60)), 0, .5), (74, 70, 64)); K.blend('slab', np.clip(K.n('slab', 26) * .5 - .62, 0, .6), (58, 54, 48))
    K.blend('slab', np.clip(K.n('slab', 9) * .5 - .75, 0, .5), (92, 90, 66)); K.blend('slab', np.clip(K.n('slab', 1.6) * .5 - .7, 0, .5), (96, 92, 82))
    _, _, w, h = REG['sand']; K.fill('sand', (152, 132, 97), 10, 0, .06, .06); K.blend('sand', np.clip(K.n('sand', 5) * .4 + K.n('sand', 14) * .4 - .5, 0, .7), (112, 94, 68)); K.cut(K.rel, 'sand')[:] += K.n('sand', 3) * 1.2
    yy, xx = np.mgrid[0:h, 0:w]; e = 1 - np.hypot((xx / w - .5) / .5, (yy / h - .62) / (.38 + .24 * (yy / h < .62))) + K.n('sand', 26) * .13 + K.n('sand', 6) * .07; K.cut(K.alpha, 'sand')[:] = np.clip((e - .10) * 4, 0, 1) * 255
    K.brick('brick', (150, 88, 66), (156, 148, 134), 100, .10); K.blend('brick', np.clip(K.n('brick', 20) * .4 + np.linspace(-1., .9, 240)[:, None] - .4, 0, .7), (86, 90, 62)); K.concrete('conc', (140, 137, 128), .4, None, 0, .35)
    K.wood('boards', (134, 118, 94), 18); K.wood('wood', (118, 100, 78), 1); K.paint('steel', (84, 82, 78), .8, .15, 60, 110, .3)
    K.wood('mark', (204, 202, 192), 8); K.cut(K.rel, 'mark')[:] *= .6
    def cross(d, w, h):
        B = (28, 28, 28)
        for x, y, r in ((.5, .30, 40), (.24, .62, 26), (.76, .62, 26)):
            a, b = x * w, y * h; d.ellipse([a - r, b - r, a + r, b + r], outline=B, width=4); d.line([a - r - 14, b, a + r + 14, b], fill=B, width=3); d.line([a, b - r - 14, a, b + r + 14], fill=B, width=3)
        d.rectangle([3, 3, w - 4, h - 4], outline=B, width=5); d.line([w / 2, 0, w / 2, h], fill=(150, 40, 34), width=2); d.line([0, h * .62, w, h * .62], fill=(150, 40, 34), width=2)
        for x, y in K.rng.normal((.5, .45), (.17, .16), (46, 2)): r = K.rng.uniform(1.5, 3.2); d.ellipse([x * w - r, y * h - r, x * w + r, y * h + r], fill=(38, 32, 26))
    K.draw('mark', cross); K.save(1)


RINGS = [o + s for o in (0,) for s in (-2.2, -1.1, 1.1, 2.2)]                              # уздовж плити: 1,1 - 2,2 - 1,1 м
SLOPE = [(0, -.06), (.03, .0), (.12, .14), (.22, .38), (.32, .66), (.40, .87), (.46, .97), (.53, 1.), (.60, .985), (.66, .92), (.72, .77), (.79, .54), (.86, .30), (.93, .10), (.975, .0), (1., -.06)]


def outline(step):
    """зовнішня підошва від кінця західного крила до східного: точка і напрям досередини"""
    O = [((-XO, y), (1, 0)) for y in np.linspace(YS, YO - R, int((YO - R - YS) / step) + 1)]; k = int(R * math.pi / 2 / step) + 1
    O += [((-XO + R - R * math.cos(t), YO - R + R * math.sin(t)), (math.cos(t), -math.sin(t))) for t in np.linspace(0, math.pi / 2, k + 1)[1:]]
    O += [((x, YO), (0, -1)) for x in np.linspace(-XO + R, 0, max(2, int((XO - R) / step)))[1:]]
    return O + [((-p[0], p[1]), (-n[0], n[1])) for p, n in O[-2::-1]]


def bank_grid(step, prof):
    G = []; s = 0; prev = None
    for i, (p, n) in enumerate(outline(step)):
        p, n = V(p, float), V(n, float); s += 0 if prev is None else np.linalg.norm(p - prev); prev = p; e = np.clip((p[1] - YS) / 13., 0, 1); e = e * e * (3 - 2 * e) if abs(p[0]) > XO - .5 else 1.
        T = (8. + 3 * abs(n[0])) * (.30 + .70 * e); H = HB * (-.03 + 1.03 * e) * (1 + .03 * math.sin(s * .37) + .02 * math.sin(s * .83 + 1)); row = []
        for f, z in prof:
            q = p + n * f * T; hz = z * H if z > 0 else z * 5; ripple = .05 * math.sin(s * .9 + f * 7) * max(z, 0)
            if f > .6 and abs(n[0]) > .99:                                                    # ґрунт за цегляною стінкою піднято до її верху
                b = np.clip(min(p[1] - WALL[0] + 1.6, WALL[1] + 1.6 - p[1]) / 1.6, 0, 1); hz = max(hz, (WALL[2] - .12) * b) if f < 1 else hz; q = q - n * .25 * b * (f > .9)
            row.append((q[0], q[1], hz + ripple))
        G.append(row)
    return np.array(G)


def bank(m):
    Q.REGION, Q.S, Q.SH = {'grass': REG['grass']}, K.W, K.H; G = bank_grid(3. if Z.LOW else 1.0, SLOPE[::3] if Z.LOW else SLOPE); d = np.linalg.norm(np.diff(G[:, 7 if not Z.LOW else 2], axis=0), axis=1); S = np.r_[0, np.cumsum(d)]
    A = np.concatenate([np.zeros((len(G), 1)), np.cumsum(np.linalg.norm(np.diff(G, axis=1), axis=2), 1)], 1); Q.turf(m, G, lambda i, j, p: (S[i], A[i, j]))
    y0, y1, h = WALL
    for sg in (-1, 1): solid(m, *sorted((sg * 8.0, sg * 8.42)), y0, y1, -.3, h, 'brick', (5.12, 2.4)); box(m, *sorted((sg * 7.95, sg * 8.47)), y0 - .05, y1 + .05, h, h + .10, 'conc', .01)
    target(m)
    if not Z.LOW: scar(m)


def scar(m):
    """вибитий пісок на тильному укосі за мішенню: ті самі вершини, що у валу, зсунуті на 6 см"""
    from xpobj import Mesh
    G = bank_grid(1.0, SLOPE); I = [i for i in range(len(G)) if abs(G[i, 0, 0]) < 6.6 and G[i, 0, 1] > YO - .01]; J = [j for j, (f, z) in enumerate(SLOPE) if f >= .66][::-1]
    g = np.array([[G[i, j] + (0, -.05, .04) for i in I] for j in J]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g.mean(1), axis=0), axis=1))]; s /= s[-1]; x0, x1 = g[0, 0, 0], g[0, -1, 0]
    w = Mesh(); Q.surface(w, g, lambda i, j, p: Z.uv('sand', (g[0, j, 0] - x0) / (x1 - x0), s[i])); m.tris += w.tris


def target(m):
    """щит із дощок на стовпах, біле поле з хрестами, підкоси"""
    y = 1.5; hi = not Z.LOW
    wall(m, (-3.5, y, .45), (1, 0, 0), 7., 3.6, 'boards', (5.12, 3.84), n=(0, -1, 0)); wall(m, (3.5, y + .04, .45), (-1, 0, 0), 7., 3.6, 'boards', (5.12, 3.84), n=(0, 1, 0))
    if hi: solid(m, -3.5, 3.5, y, y + .04, .45, 4.05, 'wood', (4, .6), faces='ewt')
    P = [V(p) for p in ((-1.8, y - .025, 1.1), (1.8, y - .025, 1.1), (1.8, y - .025, 3.8), (-1.8, y - .025, 3.8))]; face(m, P, V((0, -1., 0)), [Z.uv('mark', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    for x in (-3.3, -1.1, 1.1, 3.3):
        box(m, x - .08, x + .08, y + .04, y + .20, -.3, 4.2, 'wood', .008)
        if hi: pipe(m, [(x, y + .18, 3.0), (x, y + 2.0, -.1)], .06, 'wood', 8)
    for z in (.9, 2.3, 3.7): box(m, -3.5, 3.5, y + .20, y + .26, z - .06, z + .06, 'wood', .006)


def stand(m):
    Z0 = .14; quad = [(-3, -8), (3, -8), (3, 8), (-3, 8)]; uv = lambda x, y: Z.uv('slab', (y + 8) / 16, (x + 3) / 6); face(m, [V((x, y, Z0)) for x, y in quad], V((0, 0, 1.)), [uv(x, y) for x, y in quad])
    for i in range(4):
        a, b = V(quad[i], float), V(quad[(i + 1) % 4], float); d = b - a; L = np.linalg.norm(d); n = V((d[1], -d[0], 0)) / L; wall(m, (*a, -.16), (*(d / L), 0), L, Z0 + .16, 'conc', (5.12, 1.28), n=n)
    for x in (-1.5, 1.5):
        for y in RINGS:
            box(m, x - .05, x + .05, y - .025, y + .025, Z0 - .01, Z0 + .02, 'steel', .004)
            if not Z.LOW: t = np.linspace(0, 2 * math.pi, 15); pipe(m, [(x + .085 * (1 - math.cos(a)) * (1 if x > 0 else -1), y + .085 * math.sin(a), Z0 + .022 + .012 * (1 - math.cos(a)) * .5) for a in t], .012, 'steel', 6, 0, False)


if __name__ == '__main__':
    textures(); K.export('earthworks/gun_range_bank', bank, ((False, 0, 300), (True, 300, 3000))); K.export('earthworks/gun_range_stand', stand, ((False, 0, 100), (True, 100, 1000)))
