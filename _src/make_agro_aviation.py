"""Сільгоспавіація біля Ан-2: ground_equipment/fertilizer_loader_*, fertilizer_pile, big_bag, big_bags_6, chemical_drums_*.

Вигляд - за фото завантаження Ан-2 (самохідний стрічковий завантажувач із бункером, мішки по тонні біля українського Ан-2Р, бочки на польовому майданчику; лише перегляд).
Припущення: креслень завантажувача немає, розміри виведено з фото відносно літака (похибка до 15 %), місце водія й права сторона узагальнені. Стрічка здіймається на північ, її кінець на висоті 3,9 м.
Осі: x праворуч, y вперед, z вгору. Запуск: python make_agro_aviation.py [тека виводу]"""
import math
import sys

import numpy as np
from PIL import ImageFont

_a = sys.argv; sys.argv = _a[:2]
import make_skp11 as Z
from asset_kit import Kit, face, sheet, turn
from make_field_camp import tyre
from make_stand_equipment import box, pipe
sys.argv = _a

REG = {'bag': (0, 0, 2048, 512), 'salt': (0, 516, 1024, 508), 'body': (1028, 516, 1020, 120), 'bodyp': (1028, 640, 508, 384), 'louvre': (1540, 640, 252, 192), 'rubber': (1796, 640, 60, 60), 'black': (1860, 640, 60, 60), 'loop': (1924, 640, 60, 60),
       'dark': (1988, 640, 60, 60), 'lred': (1796, 704, 60, 60), 'neck': (1540, 836, 508, 188), 'steel': (0, 1028, 1020, 60), 'belt': (1028, 1028, 1020, 92), 'film': (0, 1092, 508, 250), 'lid': (512, 1092, 250, 250), 'drum_g': (766, 1124, 420, 218), 'drum_r': (1190, 1124, 420, 218), 'drum_b': (1614, 1124, 420, 218)}
K = Kit('agro_aviation', REG, 2048, 1344, ('body', 'steel', 'belt'), 53)
V = np.array; PAL = {'blue': (64, 98, 122), 'red': (150, 62, 44)}


def textures(v):
    K.rng = np.random.default_rng(53); K.name = 'agro_aviation_' + v; K.nml = 'agro_aviation'; K.rel[:] = 0; c = PAL[v]; F = lambda n, s: ImageFont.truetype(n, s)
    K.paint('body', c, 1.25, .16, 60, 0, .2); K.paint('bodyp', c, 1.15, .18, 55, 0, .35); K.blend('bodyp', np.clip(K.n('bodyp', 18, 30) * .35 + np.linspace(-.5, .55, 384)[:, None], 0, .6), (206, 200, 190)); K.lines('bodyp', (.02, .98), (.04, .96), 2, .7, 1.2)
    K.paint('louvre', c, 1.5, .12, 60); s, r = K.cut(K.rgb, 'louvre'), K.cut(K.rel, 'louvre'); t = np.arange(192) % 24; q = (t < 9)[:, None] * ((np.arange(252) > 16) & (np.arange(252) < 236))[None]; s[q] *= .28; r[:] += np.where(t < 9, -2., t * .12)[:, None]
    K.paint('steel', (122, 122, 118), 1.3, .12, 95, 120); K.fill('rubber', (34, 33, 32), 20, 0, .05, .08); K.fill('black', (30, 30, 29), 40); K.fill('dark', (12, 12, 11), 8); K.fill('lred', (160, 26, 20), 200); K.fill('loop', (28, 112, 146), 24, 0, .08, .05)
    K.fill('belt', (46, 45, 44), 22, 0, .05, .06); K.blend('belt', np.clip(K.n('belt', 30, 10) * .3 + .25, 0, .7), (196, 190, 182)); x = np.arange(1020) % 60; K.cut(K.rgb, 'belt')[:, x < 5] *= .62; K.cut(K.rel, 'belt')[:, x < 5] += 2
    K.fill('salt', (222, 214, 206), 14, 0, .035, .05); K.blend('salt', np.clip(K.n('salt', 40, 30) * .22, 0, .4), (196, 170, 158)); K.blend('salt', np.clip(K.n('salt', 3) * .25 - .12, 0, .5), (150, 140, 130)); K.cut(K.rel, 'salt')[:] += K.n('salt', 2) * .8 + K.n('salt', 12) * 1.5
    K.fill('film', (44, 46, 46), 120, 0, .03, .15); K.cut(K.rel, 'film')[:] += K.n('film', 30, 6) * 1.8
    # мішок: чотири боки по 512 пікселів, плетений поліпропілен, складки, бруд унизу
    h, w = 512, 2048; y, x = np.mgrid[0:h, 0:w]
    for k in ('bag', 'neck'): K.fill(k, (228, 228, 222), 58, 0, .02, .03); _, _, kw, kh = REG[k]; yy, xx = np.mgrid[0:kh, 0:kw]; K.cut(K.rgb, k)[:] *= (1 + .035 * np.sign(np.sin(xx * 1.05) * np.sin(yy * 1.05)))[..., None]; K.cut(K.rel, k)[:] += K.n(k, 7, 60) * 1.6 + K.n(k, 26, 10) * 1.2
    K.blend('bag', np.clip((y / h - .80) * 2.2 + K.n('bag', 18) * .14, 0, .5), (142, 124, 100)); K.blend('bag', np.clip(K.n('bag', 60, 8) * .18 - .06, 0, .25), (170, 164, 150))
    for k in range(4): x0 = k * 512; K.rgb[0:512, x0:x0 + 4] *= .80; K.rel[0:512, x0:x0 + 5] += 2.5
    def label(d, w, h):
        for k in (0, 2):
            X = k * 512 + 256; T = lambda yy, s, n, c=(34, 38, 44): d.text((X, yy), s, font=F(n, 34 if n == 'arialbd.ttf' else 22), fill=c, anchor='mm')
            d.rectangle([X - 168, 92, X + 168, 134], fill=(176, 44, 34)); T(113, 'ДОБРИВО', 'arialbd.ttf', (236, 234, 226)); T(166, 'СЕЛІТРА', 'arialbd.ttf'); T(202, 'АМІАЧНА', 'arialbd.ttf')
            for i, s in enumerate(('Азот 34,4 %', 'Маса нетто 1000 кг', 'Берегти від вологи', 'Не кидати')): T(246 + i * 28, s, 'arial.ttf')
    K.draw('bag', label)
    for k, c in (('g', (78, 96, 70)), ('r', (138, 54, 38)), ('b', (70, 92, 112))):
        n = 'drum_' + k; K.paint(n, c, .95, .16, 60, 20, .5); K.blend(n, np.clip(K.n(n, 30, 40) * .3 - .05, 0, .5), (104, 70, 48))
    K.paint('lid', (120, 112, 100), .8, .2, 60, 40, 0); yy, xx = np.mgrid[0:250, 0:250] - 124.5; rr = np.hypot(xx, yy); K.blend('lid', np.clip(1.6 - np.abs(rr - 108), 0, 1) * .6, (50, 44, 38)); K.cut(K.rel, 'lid')[rr > 110] += 3; K.save(2, alpha=False)


# ---------------------------------------------------------------- мішок на тонну
def bag(m, x, y, yaw=0., s=1., seed=0):
    r = np.random.default_rng(seed); lo = Z.LOW; n = 12 if lo else 48; a = np.linspace(0, 2 * math.pi, n, endpoint=False) + math.pi / 4; cy, sy = math.cos(yaw), math.sin(yaw); ph = r.uniform(0, 6, 4); lean = r.uniform(-.04, .04, 2)
    PR = ((0, .425, 5), (.02, .455, 5), (.12, .485, 4.5), (.45, .500, 4), (.80, .480, 4.2), (.96, .455, 4.2), (1.02, .420, 3.8), (1.07, .34, 3.2), (1.12, .24, 2.6), (1.18, .14, 2.2), (1.24, .095, 2), (1.30, .115, 2), (1.37, .155, 2))
    PR = PR[::2] + PR[-1:] if lo else PR; G = []
    for z, h, e in PR:
        t = min(max((z - .95) / .25, 0), 1); w = 1 + (.012 * np.sin(3 * a + ph[0] + z * 4) + .010 * np.sin(7 * a + ph[1] - z * 6)) * (1 - t) + t * (.09 * np.sin(9 * a + ph[2]) + .05 * np.sin(14 * a + ph[3]))
        R = h * w / (np.abs(np.cos(a)) ** e + np.abs(np.sin(a)) ** e) ** (1 / e); p = V([R * np.cos(a) + lean[0] * z, R * np.sin(a) + lean[1] * z, np.full(n, z * (1 + 0)) + t * .02 * np.sin(5 * a + ph[1])]).T * s
        G.append([V([x + q[0] * cy - q[1] * sy, y + q[0] * sy + q[1] * cy, q[2]]) for q in p])
    c = V([x, y, .5 * s]); N = []
    for i in range(len(G)):
        N.append([])
        for j in range(n):
            u = np.cross(G[i][(j + 1) % n] - G[i][j - 1], G[min(i + 1, len(G) - 1)][j] - G[max(i - 1, 0)][j]); N[-1].append(u / (np.linalg.norm(u) + 1e-9))
    for i in range(len(G) - 1):
        z0, z1 = PR[i][0], PR[i + 1][0]; reg = 'bag' if z1 < 1.03 else 'neck'; f = lambda z: min(z / 1.02, 1) if reg == 'bag' else (z - 1.0) / .40
        for j in range(n):
            j2 = (j + 1) % n; Q = [(i, j, j / n, z0), (i, j2, (j + 1) / n, z0), (i + 1, j2, (j + 1) / n, z1), (i + 1, j, j / n, z1)]
            for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [G[Q[k][0]][Q[k][1]] for k in t], [N[Q[k][0]][Q[k][1]] for k in t], [Z.uv(reg, Q[k][2], f(Q[k][3])) for k in t])
    top = sum(G[-1]) / n                                                                     # горловина зубчаста: віяло із середини, з вершини трикутники перекривались би
    for j in range(n): Z.add_facet(m, (top, G[-1][j], G[-1][(j + 1) % n]), [(0, 0, 1)] * 3, [Z.uv('neck', .5, .5)] * 3)
    if lo: return
    lx, ly = lean[0] * cy - lean[1] * sy, lean[0] * sy + lean[1] * cy; W = lambda u, v, z: tuple(V([x + (u * cy - v * sy + lx * z) * s, y + (u * sy + v * cy + ly * z) * s, z * s])); turn(m, [(.100 * s, 0), (.115 * s, .012), (.115 * s, .035), (.100 * s, .045)], 'loop', (x + lx * 1.215 * s, y + ly * 1.215 * s, 1.215 * s), n=20)
    for u in (-1, 1):                                                                        # стропи з кутів, зведені над горловиною
        pipe(m, [W(u * a, v, z) for a, v, z in ((.415, -.415, .86), (.385, -.385, 1.03), (.20, -.17, 1.20), (.06, -.05, 1.47), (.06, .05, 1.47), (.20, .17, 1.20), (.385, .385, 1.03), (.415, .415, .86))], .015, 'loop', 6, bend=.08, flat_=(.020, .004))


def bags(m):
    for k, (x, y, a) in enumerate(((-1.12, -.55, .10), (-.02, -.62, -.06), (1.08, -.50, .16), (-1.02, .55, -.12), (.10, .52, .08), (1.16, .60, -.05))): bag(m, x, y, a + (k % 2) * math.pi, 1 - .03 * (k % 3), k)


# ---------------------------------------------------------------- насип добрив на плівці
def pile(m):
    lo = Z.LOW; r = np.random.default_rng(5); nx, ny = (20, 15) if lo else (44, 34); X, Y = np.linspace(-2.5, 2.5, nx), np.linspace(-1.9, 1.9, ny); ph = r.uniform(0, 6, 8)
    def h(x, y):
        w = 1 + .07 * math.sin(3 * math.atan2(y, x) + 1) + .05 * math.sin(7 * math.atan2(y, x)); b = (1.04 - math.sqrt(((x + .25) / 2.2) ** 2 / w + (y / 1.65) ** 2 / w + .012)) * 1.22; b2 = (1.04 - math.sqrt(((x - 1.1) / 1.25) ** 2 + ((y + .25) / 1.2) ** 2 + .02)) * .84; z = math.log(math.exp(9 * b) + math.exp(9 * b2)) / 9
        return max(z, -.05) * (1 + .05 * math.sin(5 * x + ph[0]) * math.sin(6 * y + ph[1]) + .03 * math.sin(13 * x + ph[2]) * math.sin(11 * y + ph[3])) - .03
    G = [[V([x, y, h(x, y)]) for y in Y] for x in X]; Z.grid(m, G, lambda p, n, c: Z.uv('salt', (p[0] + 2.5) / 5, (p[1] + 1.9) / 3.8), nfix=lambda p, n: n if n[2] > 0 else -n, skip=lambda i, j: max(G[a][b][2] for a, b in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1))) < -.02)
    q = [(a, b, .025 + (.03 * math.sin(3 * a + b * 4) ** 2 if max(abs(a) / 2.8, abs(b) / 2.2) > .95 else 0)) for a, b in [(2.8 * math.cos(t) * (1 + .05 * math.sin(5 * t)), 2.2 * math.sin(t) * (1 + .06 * math.cos(4 * t))) for t in np.linspace(0, 2 * math.pi, 12 if lo else 40, endpoint=False)]]
    c = (0, 0, .025)
    for a, b in zip(q, q[1:] + q[:1]): face(m, [c, a, b], (0, 0, 1), [Z.uv('film', (p[0] + 3) / 6, (p[1] + 2.4) / 4.8) for p in (c, a, b)]); sheet(m, [(a[0], a[1], -.03), (b[0], b[1], -.03), b, a], (a[0], a[1] * 1.3, 0) / np.hypot(a[0], a[1] * 1.3), 'film', .002)
    if not lo: bag_empty(m, 1.75, -1.62, .5)


def bag_empty(m, x, y, a):
    """порожній мішок, кинутий на землю"""
    r = np.random.default_rng(9); n = 14; G = [[V([x + (u * math.cos(a) - v * math.sin(a)), y + (u * math.sin(a) + v * math.cos(a)), .035 + .05 * math.sin(7 * u + 3 * v) ** 2 * math.cos(u * 1.4) * math.cos(v * 2) + .05 * math.cos(u * 1.5) * math.cos(v * 2.4)]) for v in np.linspace(-.42, .42, n)] for u in np.linspace(-.65, .65, n + 4)]
    for f in (1, -1): Z.grid(m, [[p - (0, 0, .004 * (f < 0)) for p in q] for q in G], lambda p, nn, c: Z.uv('neck', (p[0] - x) * .7 + .5, (p[1] - y) * .9 + .5), nfix=lambda p, nn: nn if nn[2] * f > 0 else -nn)


# ---------------------------------------------------------------- бочки
def drum(m, x, y, col, lying=None, open_=False, z=0.):
    n = 32; H, R = .88, .285; pr = [(R - .010, .022), (R - .010, .012), (R + .006, .004), (R + .008, .016), (R - .004, .026), (R - .004, .26), (R + .010, .275), (R + .010, .295), (R - .004, .31), (R - .004, .57), (R + .010, .585), (R + .010, .605), (R - .004, .62), (R - .004, H - .026), (R + .008, H - .016), (R + .006, H - .004), (R - .010, H - .002), (R - .010, H - .022)]
    if Z.LOW: n = 24; pr = [(R - .010, .0), (R + .004, .004), (R + .004, H - .004), (R - .010, H), (R - .010, H - .022)]
    at, ax = ((x, y, z), (0, 0, 1)) if lying is None else ((x, y, R + .010), (math.cos(lying), math.sin(lying), 0)); at, ax = V(at, float), V(ax, float); turn(m, pr, 'drum_' + col, tuple(at), tuple(ax), n, 34)
    ref = V([0, 0, 1.]) if abs(ax[2]) < .9 else V([1., 0, 0]); e1 = np.cross(ax, ref); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1); c = [math.cos(t) for t in np.linspace(0, 2 * math.pi, 9 if Z.LOW else n, endpoint=False)]; s = [math.sin(t) for t in np.linspace(0, 2 * math.pi, 9 if Z.LOW else n, endpoint=False)]
    for a, d in ((H - .022, 1), (.022, -1)):
        if open_ and d > 0: a = .30
        face(m, [at + ax * a + (e1 * p + e2 * q) * (R - .004) for p, q in zip(c, s)], ax * d, [Z.uv('lid', .5 + p * .48, .5 + q * .48) for p, q in zip(c, s)])
    if open_: Z.revolve(m, [(R - .010, .30), (R - .010, H - .022)], at, ax, lambda p, nn, cc: Z.uv('drum_' + col, .5, .5), 12 if Z.LOW else n, caps=False, face='in')
    elif not Z.LOW:
        for u, v, r in ((.17, .10, .030), (-.18, -.08, .018)): turn(m, [(r, 0), (r, .012), (r * .7, .016), (0, .0165)], 'steel', tuple(at + ax * (H - .023) + e1 * u + e2 * v), tuple(ax), 14)


def drums_one(m): drum(m, 0, 0, 'g')


def drums(m):
    P = ((-1.25, -.65, 'g', 0), (-.63, -.70, 'r', 0), (.0, -.62, 'b', 1), (.64, -.68, 'g', 0), (-1.30, .0, 'r', 0), (-.66, -.06, 'g', 1), (-.02, .02, 'g', 0), (.62, -.04, 'r', 0), (-.98, .60, 'b', 0), (-.33, .62, 'g', 0))
    for x, y, c, o in P: drum(m, x, y, c, None, bool(o))
    drum(m, 1.15, .62, 'r', .45); drum(m, 1.42, -.62, 'b', 1.75)


# ---------------------------------------------------------------- самохідний завантажувач
B0, B1 = V([0, .10, 1.98]), V([0, 5.05, 3.82]); BD = (B1 - B0) / np.linalg.norm(B1 - B0); BN = np.cross(V([1., 0, 0]), BD); BL = np.linalg.norm(B1 - B0)
def bp(x, t, h): return tuple(B0 + BD * t + BN * h + V([x, 0, 0]))


def hopper(m):
    lo = Z.LOW; top, mid, bot = (1.02, -2.62, -.52, 2.06), (.98, -2.45, -.56, 1.74), (.20, -1.95, -.80, .98)
    def ring(q): x, a, b, z = q; return [V([-x, a, z]), V([x, a, z]), V([x, b, z]), V([-x, b, z])]
    for lo_, hi_ in ((mid, top), (bot, mid)):
        A, C = ring(lo_), ring(hi_)
        for i, n in enumerate(((0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0))):
            j = (i + 1) % 4; P = [A[i], A[j], C[j], C[i]]; nn = np.cross(P[1] - P[0], P[3] - P[0]); nn /= np.linalg.norm(nn); nn = nn if np.dot(nn, n) > 0 else -nn; sheet(m, P, nn, 'bodyp', .008)
    R = ring(top); [pipe(m, [tuple(R[i]), tuple(R[(i + 1) % 4])], .024, 'body', 8, bend=0) for i in range(4)]; R = ring(mid); [pipe(m, [tuple(R[i]), tuple(R[(i + 1) % 4])], .018, 'body', 6, bend=0) for i in range(4)]
    r = np.random.default_rng(4); n = 8 if lo else 22; G = []
    for x in np.linspace(-.985, .985, n): G.append([V([x, y, 1.90 + .13 * math.cos(x * 1.5) * math.cos((y + 1.5) * 1.4) + .025 * math.sin(7 * x + 3) * math.sin(6 * y) - .10 * math.exp(-((x - .2) ** 2 + (y + 1.1) ** 2) * 9)]) for y in np.linspace(-2.53, -.545, n)])
    Z.grid(m, G, lambda p, nn, c: Z.uv('salt', p[0] * .4 + .5, (p[1] + 1.5) * .4 + .5), nfix=lambda p, nn: nn if nn[2] > 0 else -nn)
    box(m, -.24, .24, -2.0, -.45, .80, 1.00, 'body', .02); turn(m, [(.11, 0), (.11, .04), (.04, .045), (.04, .10), (0, .101)], 'steel', (.24, -1.9, .90), (1, 0, 0), 20)                                             # жолоб шнека
    for s in (-1, 1):
        for y, x1 in ((-2.40, .92), (-.62, .92)): pipe(m, [(s * .46, y, .74), (s * x1, y, 1.70)], .030, 'body', 8)
        pipe(m, [(s * .92, -2.42, .95), (s * .92, -.60, .95)], .022, 'body', 8); [pipe(m, [(s * .46, y, .72), (s * .94, y, .95)], .020, 'body', 8) for y in (-2.40, -.62)]
        if not lo:
            for y in np.linspace(-2.0, -1.0, 3): P = [V([s * .988, y, 1.735]), V([s * .60, y, 1.36])]; pipe(m, [tuple(P[0]), tuple(P[1])], .012, 'body', 6)


def conveyor(m):
    lo = Z.LOW; w = .30
    for s in (-1, 1):                                                                        # ферма: верхній і нижній пояси, розкоси, борти
        pipe(m, [bp(s * w, .0, .0), bp(s * w, BL, .0)], .022, 'body', 8); pipe(m, [bp(s * w, .35, -.36), bp(s * w, BL - .55, -.30), bp(s * w, BL - .02, -.02)], .018, 'body', 8, bend=.05)
        sheet(m, [bp(s * (w + .01), .05, .01), bp(s * (w + .01), BL - .05, .01), bp(s * (w + .01), BL - .05, .13), bp(s * (w + .01), .05, .13)], (s, 0, 0), 'body', .006)
        T = np.linspace(.35, BL - .55, 5 if lo else 11); H = lambda t: -.36 + .06 * (t - .35) / (BL - .9)
        for a, b in zip(T, T[1:]): pipe(m, [bp(s * w, a, 0), bp(s * w, (a + b) / 2, H((a + b) / 2)), bp(s * w, b, 0)], .012, 'body', 6, bend=0)
    for t in np.linspace(.35, BL - .55, 3 if lo else 7): pipe(m, [bp(-w, t, -.36 + .06 * (t - .35) / (BL - .9)), bp(w, t, -.36 + .06 * (t - .35) / (BL - .9))], .012, 'body', 6)
    for h, n in ((.045, BN), (-.055, -BN)): sheet(m, [bp(-.25, .03, h), bp(.25, .03, h), bp(.25, BL - .03, h), bp(-.25, BL - .03, h)], n, 'belt', .010, ((0, 0), (0, 1), (1, 1), (1, 0)))
    for t in (0, BL): turn(m, [(.02, 0), (.052, .001), (.052, .50), (.02, .501)], 'steel', bp(-.25, t, -.005), (1, 0, 0), 20); pipe(m, [bp(-.36, t, -.005), bp(.36, t, -.005)], .018, 'steel', 8)
    for t in np.linspace(.6, BL - .5, 8) if not lo else (): pipe(m, [bp(-w, t, -.08), bp(w, t, -.08)], .016, 'steel', 8)
    if not lo:                                                                               # смуга добрив на стрічці
        r = np.random.default_rng(2); L = np.linspace(.1, BL - .12, 40); Z.grid(m, [[V(bp(x, t, .052 + max(0, .045 + .012 * math.sin(t * 9)) * math.cos(x / .17 * math.pi / 2)))for x in np.linspace(-.17, .17, 5)] for t in L], lambda p, nn, c: Z.uv('salt', p[1] * .18, p[0] + .5), nfix=lambda p, nn: nn if nn[2] > 0 else -nn)
    q = bp(0, BL, 0); P = lambda x, y, z: (x, q[1] + y, q[2] + z)                                    # лоток на кінці стрічки
    for s in (-1, 1): sheet(m, [P(s * .31, -.10, -.02), P(s * .31, .26, -.10), P(s * .31, .30, -.36), P(s * .31, .10, -.30)], (s, 0, 0), 'body', .006)
    sheet(m, [P(-.31, .26, -.10), P(.31, .26, -.10), P(.31, .30, -.36), P(-.31, .30, -.36)], (0, 1, .15) / np.linalg.norm((0, 1, .15)), 'bodyp', .006); sheet(m, [P(-.31, -.10, .16), P(.31, -.10, .16), P(.31, .26, -.10), P(-.31, .26, -.10)], (0, .6, .8), 'bodyp', .006)
    [face3(m, [P(s * .31, -.10, -.02), P(s * .31, .26, -.10), P(s * .31, -.10, .16)], s) for s in (-1, 1)]


def face3(m, P, s):
    for d in (1, -1): face(m, [V(p) + V([.003 * d * s, 0, 0]) for p in P], (s * d, 0, 0), [Z.uv('body', *u) for u in ((0, 0), (1, 0), (0, 1))])


def loader(m):
    lo = Z.LOW; hopper(m); conveyor(m)
    for s in (-1, 1): box(m, s * .46 - .04, s * .46 + .04, -2.50, 1.55, .62, .75, 'body', .008); tyre(m, s * .80, 1.10, .56, .56, .36, 'body'); tyre(m, s * .66, -2.02, .36, .36, .20, 'body')
    for y in (-2.46, -.50, .22, 1.50): box(m, -.46, .46, y - .04, y + .04, .63, .74, 'body', .008)
    box(m, -.64, .64, 1.03, 1.17, .49, .63, 'body', .02); turn(m, [(.0, -.17), (.10, -.15), (.17, -.07), (.17, .07), (.10, .15), (0, .17)], 'body', (0, 1.10, .56), (0, 1, 0), 24); box(m, -.58, .58, -2.07, -1.97, .33, .43, 'body', .015); box(m, -.07, .07, -2.08, -1.96, .40, .64, 'body', .01)
    # елеватор, кожух і двигун
    box(m, -.34, .34, -.42, .04, .74, 2.34, 'bodyp', .02); box(m, -.36, .36, -.44, .06, 2.32, 2.37, 'body', .01)
    sheet(m, [(-.24, .04, 2.30), (.24, .04, 2.30), (.24, .46, 2.16), (-.24, .46, 2.16)], (0, .316, .949), 'body', .008); [face3(m, [(s * .24, .04, 2.30), (s * .24, .46, 2.16), (s * .24, .04, 2.08)], s) for s in (-1, 1)]
    q = [(.02, 1.50), (.44, 1.50), (.44, 2.36)] + [(.23 + .21 * math.cos(a), 2.36 + .21 * math.sin(a)) for a in np.linspace(0, math.pi, 4 if lo else 12)[1:]]; Z.rext(m, [(a - .46, b) for a, b in q], .34, .74, .02, lambda p, n, c: Z.uv('bodyp', p[1] * .8 + .6, (p[2] - 1.4) * .75), 'x', 1 if lo else 2); pipe(m, [(.54, -.23, .74), (.54, -.23, 1.52)], .035, 'body', 10)
    box(m, -.36, .36, .28, .98, .74, 1.30, 'bodyp', .03); [face(m, [(s * .3605, .34, .86), (s * .3605, .92, .86), (s * .3605, .92, 1.22), (s * .3605, .34, 1.22)], (s, 0, 0), [Z.uv('louvre', a, b) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]) for s in (-1, 1)]
    pipe(m, [(.28, .62, 1.29), (.28, .62, 1.42), (.56, .62, 1.47), (.56, .62, 2.0)], .026, 'steel', 12, bend=.06); turn(m, [(.05, 0), (.065, .03), (.065, .26), (.05, .29)], 'steel', (.56, .62, 1.60), n=20)
    for s in (-1, 1):                                                                        # опори стрічки
        for y in (.22, 1.42): t = (y - B0[1]) / BD[1]; e = V(bp(0, t, -.02)); pipe(m, [(s * .46, y, .74), (s * .34, y, e[2])], .030, 'body', 8)
        pipe(m, [(s * .455, .26, .80), (s * .345, 1.38, 2.36)], .018, 'body', 8); pipe(m, [(s * .46, 1.46, .74), bp(s * .33, 3.1, -.30)], .022, 'steel', 8); a, b = V([s * .46, 1.46, .74]), V(bp(s * .33, 3.1, -.30)); pipe(m, [tuple(a + (b - a) * .04), tuple(a + (b - a) * .52)], .036, 'body', 10)
    # місце водія ліворуч
    box(m, -1.10, -.46, -.36, .46, .74, .78, 'steel', .006); pipe(m, [(-1.06, -.34, .78), (-1.06, -.34, 1.75), (-1.06, .30, 1.75), (-1.06, .30, .78)], .016, 'body', 8, bend=.08); box(m, -.98, -.60, -.30, .06, 1.18, 1.25, 'black', .03); box(m, -.98, -.60, -.35, -.29, 1.24, 1.58, 'black', .025); pipe(m, [(-.79, -.10, .78), (-.79, -.10, 1.19)], .030, 'steel', 10)
    pipe(m, [(-.79, .42, .78), (-.79, .28, 1.50)], .018, 'black', 10); c = V([-.79, .277, 1.515]); a = V([0, -.19, .982]); e = np.cross((1, 0, 0), a); R = [tuple(c + .18 * (V([1, 0, 0]) * math.cos(t) + e * math.sin(t))) for t in np.linspace(0, 2 * math.pi, 9 if lo else 25)]; pipe(m, R, .013, 'black', 8, bend=0)
    if lo: return
    [pipe(m, [tuple(c), tuple(c + .18 * (V([1, 0, 0]) * math.cos(t) + e * math.sin(t)))], .008, 'steel', 6) for t in (0, 2.1, 4.2)]
    for k in range(4): x = -.22 + k * .13; pipe(m, [(x, -.20, 2.36), (x, -.20 - .03 * (k % 2), 2.58)], .008, 'steel', 6); turn(m, [(0, -.02), (.018, -.012), (.02, .006), (0, .022)], 'lred' if k % 2 else 'black', (x, -.20 - .03 * (k % 2), 2.59), n=10)
    box(m, -.30, .24, -.26, -.14, 2.36, 2.40, 'steel', .006); [box(m, *sorted((s * .70, s * .86)), -2.545, -2.515, .66, .74, 'lred', .006) for s in (-1, 1)]; [box(m, *sorted((s * .48, s * .88)), -2.515, -2.495, .67, .73, 'body', .004) for s in (-1, 1)]
    [pipe(m, [(-1.04, y, .75), (-1.04, y, .46), (-.74, y, .46), (-.74, y, .75)], .012, 'steel', 8, bend=.04) for y in (-.28, -.06)]; box(m, -1.06, -.72, -.29, -.05, .455, .475, 'steel', .004); [pipe(m, [(-.50, y, .66), (-1.00, y, .735)], .018, 'body', 8) for y in (-.30, .36)]                                                          # підніжка й кронштейни настилу


def main():
    L = ((False, 0, 150), (True, 150, 1500)); K.bind()
    for v in PAL: textures(v); K.export('ground_equipment/fertilizer_loader_' + v, loader, L)
    K.export('ground_equipment/fertilizer_pile', pile, L); K.export('ground_equipment/big_bag', lambda m: bag(m, 0, 0), L); K.export('ground_equipment/big_bags_6', bags, L)
    K.export('ground_equipment/chemical_drum', drums_one, L); K.export('ground_equipment/chemical_drums_12', drums, L)


if __name__ == '__main__': main()
