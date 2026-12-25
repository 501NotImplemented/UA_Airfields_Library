"""Єдина смуга перешкод: рів, лабіринт, паркан із дошкою, зруйнований міст, зруйновані сходи, стінка з двома проломами, окоп з ходом сполучення, траншея; усе окремо і разом.

Розміри - технічні вимоги до смуги в методичці Могильовського інституту МВС (elib.institutemvd.by, Borenov): рів 2 м завширшки; лабіринт 6 x 2 x 1,1 м, 10 проходів по 0,5 м;
паркан 2 x 0,25 м з дошкою 3,2 м; міст 2 м заввишки з балок 0,2 x 0,2 м (2 + 3,8 + 3,8 м, згини 135 градусів, розриви 1 м); сходи 0,8 / 1,2 / 1,5 / 1,8 м через 1,2 м;
стінка 1,1 x 2,6 x 0,4 м, проломи 1 x 0,4 і 0,5 x 0,6 м. Порядок елементів - настанова з фізичної підготовки ВМС ЗСУ. Припущення: ширина паркана 2 м, відстані між
перешкодами, матеріали й кольори. Об'єкт не може врізатися в рельєф, тому рів, окоп і траншея - це бруствер і відмостка, а глибину намальовано на дні.
Осі: x схід, y північ (напрям подолання), z вгору. Запуск: python make_obstacle_course.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
import make_stand_equipment as E
from asset_kit import Kit, Mesh, draw_tufts, face, mirrored, poly, solid, tufts, wall
from library_paths import object_path
from make_stand_equipment import box, pipe
from xpobj import write_obj8

K = Kit('obstacle_course', {'conc': (0, 0, 512, 512), 'white': (512, 0, 512, 512), 'soil': (1024, 0, 1024, 1024), 'bank': (0, 512, 1024, 512), 'pit': (0, 1024, 512, 512), 'ditch': (512, 1024, 512, 512), 'board': (1024, 1024, 512, 256),
                            'tuft': (1024, 1280, 1024, 256), 'green': (0, 1536, 1024, 64), 'steel': (0, 1600, 1024, 64), 'wood': (0, 1664, 1024, 64), 'beam': (0, 1728, 1024, 64), 'dark': (1536, 1024, 64, 64)}, 2048, 2048, ('green', 'steel', 'wood', 'beam'), 41)


def textures():
    n = K.n; K.concrete('conc', (150, 147, 138), .55, None, 0, .3); K.concrete('white', (188, 186, 176), .6, None, 0, .3); K.blend('white', np.clip(n('white', 7) * .6 + n('white', 24) * .5 - .75, 0, .8), (140, 136, 126))
    K.wood('board', (118, 102, 80), 6); K.wood('wood', (132, 114, 86)); K.wood('beam', (122, 106, 84)); K.fill('dark', (22, 20, 17), 8)
    K.paint('green', (74, 92, 66), 1.25, .1, 80, 0); K.paint('steel', (112, 104, 94), 1.0, .1, 70, 90)
    for k in ('soil', 'bank'):                                               # витоптаний пісок і ґрунт бруствера
        K.fill(k, (150, 132, 102), 12, 0, .05, .07); K.blend(k, np.clip(n(k, 30) * .35 + n(k, 8) * .2, 0, .5), (116, 98, 74)); K.blend(k, np.clip(n(k, 2.2) - 1.7, 0, .8), (186, 176, 154)); K.cut(K.rel, k)[:] += n(k, 3) * .8
    K.blend('bank', np.clip(n('bank', 18) * .6 + n('bank', 5) * .35 - .25, 0, .85), (96, 102, 58)); _, _, w, h = K.reg['soil']; y, x = np.mgrid[0:h, 0:w]; e = np.minimum(np.minimum(x, w - 1 - x) / w, np.minimum(y, h - 1 - y) / h)
    K.cut(K.alpha, 'soil')[:] = np.clip((e / .10 - .75 + n('soil', 26) * .32 + n('soil', 6) * .16) * 3, 0, 1) * 255
    for k, wall_, floor in (('pit', (92, 80, 62), (34, 29, 23)), ('ditch', (120, 102, 76), (72, 60, 45))):    # намальована глибина: стінки з дощок або ґрунту, темне дно, тінь від південного краю
        _, _, w, h = K.reg[k]; K.fill(k, floor, 8, 0, .06, .08); v = np.arange(h)[:, None] / h * np.ones((1, w))                       # v: 0 - північна стінка (освітлена), 1 - південна
        a = np.clip((.30 - v) / .10, 0, 1); K.blend(k, a * .9, wall_); b = np.clip((v - .84) / .06, 0, 1); K.blend(k, b * .6, np.array(wall_) * .55); s = np.clip((v - .30) / .2, 0, 1) * np.clip((.90 - v) / .1, 0, 1); K.blend(k, s * .45, np.array(floor) * .6)
        if k == 'pit':
            for q in (.0, .10, .20): i = int(q * h); K.cut(K.rgb, k)[i:i + 3] *= .5
        K.blend(k, np.clip(n(k, 14) * .3, 0, .3) * (1 - b), np.array(wall_) * .7)
    draw_tufts(K, 'tuft'); K.save()


# ---------------------------------------------------------------- деталі
def patch(g, x0, x1, y0, y1): face(g, [(x0, y0, .01), (x1, y0, .01), (x1, y1, .01), (x0, y1, .01)], (0, 0, 1), [Z.uv('soil', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])


def bank(m, x0, x1, y0, y1, h, o=.75, i=.12, crest=.22, seed=0):
    """бруствер кільцем навколо ями: o - зовнішній укіс, i - внутрішній"""
    prof = [(crest + o + .1, -.12), (crest + o * .45, h * .62), (crest, h), (crest * .35, h * 1.02), (0, h * .55), (-i * .1, .02)]; n = 5 if Z.LOW else 16; r = np.random.default_rng(seed); Q = []
    for (cx, cy, a0) in ((x1, y1, 0), (x0, y1, 90), (x0, y0, 180), (x1, y0, 270)):
        Q += [((cx, cy), math.radians(a0 + 90 * t)) for t in np.linspace(0, 1, 3 if Z.LOW else 7)]
    P = []
    for (c, a), (d, b) in zip(Q, Q[1:] + Q[:1]):
        L = math.dist(c, d); k = max(1, int(L / (2 if Z.LOW else .7))); P += [(c[0] + (d[0] - c[0]) * t, c[1] + (d[1] - c[1]) * t, a) for t in np.arange(k) / k]
    j = r.normal(0, .035, len(P)); j = (j + np.roll(j, 1) + np.roll(j, -1)) / 1.7; G = [[(x + math.cos(a) * (e + (w * .8 if e > crest else 0)), y + math.sin(a) * (e + (w * .8 if e > crest else 0)), z * (1 + w * 2) if z > .05 else z) for e, z in prof] for (x, y, a), w in zip(P, j)]; G.append(G[0])
    G = np.array(G)
    N = np.zeros_like(G)
    for a in range(len(G)):
        for b in range(len(prof)):
            ia, ib = (a - 1) % (len(G) - 1), (a + 1) % (len(G) - 1); v = np.cross(G[ib, b] - G[ia, b], G[a, min(b + 1, len(prof) - 1)] - G[a, max(b - 1, 0)]); N[a, b] = v / (np.linalg.norm(v) + 1e-9) * (1 if b < 4 and v[2] >= 0 or b >= 4 and v[2] >= 0 else -1)
    Q = lambda p: (p[0] * .9 + p[1] * .5 + 9, p[1] * .9 - p[0] * .5 + p[2] + 9); W = []
    for a in range(len(G) - 1):
        for b in range(len(prof) - 1):
            I = [(a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1)]
            for q in ((0, 1, 2), (0, 2, 3)): W.append([(G[I[k]], N[I[k]], (Q(G[I[k]])[0] / 4, Q(G[I[k]])[1] / 2)) for k in q])
    mirrored(lambda *a: Z.add_tri(m, *a), Z.uv, 'bank', W, .04, .96)


def pit(m, x0, x1, y0, y1, reg, z=.035, along='x'):
    """дно з намальованою глибиною; along - напрям довгої осі"""
    P = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]; U = ((0, 0), (1, 0), (1, 1), (0, 1)) if along == 'x' else ((0, 1), (0, 0), (1, 0), (1, 1)); face(m, P, (0, 0, 1), [Z.uv(reg, *u) for u in U])


def curb(m, x0, x1, y0, y1, h=.16, t=.12):
    """дощана обв'язка країв"""
    for a in ((x0 - t, x1 + t, y0 - t, y0), (x0 - t, x1 + t, y1, y1 + t), (x0 - t, x0, y0, y1), (x1, x1 + t, y0, y1)): box(m, *a, -.05, h, 'wood', .008)


def grass(m, spots, seed):
    if not Z.LOW: tufts(m, [(x, y, 0) for x, y in spots], 'tuft', .42, np.random.default_rng(seed))


def ladder(m, x, y, w, h, rungs):
    for s in (-1, 1): pipe(m, [(x + s * w / 2, y, -.1), (x + s * w / 2, y, h)], .021, 'green', 8)
    for i in range(rungs): z = h * (i + 1) / (rungs + .35); pipe(m, [(x - w / 2, y, z), (x + w / 2, y, z)], .016, 'green', 8, caps=False)


def beam(m, P, z, a=.2):
    """балка квадратного перерізу a вздовж ламаної в плані, косий стик на згині; z - верх"""
    P = [np.array(p, float) for p in P]; D = [(q - p) / np.linalg.norm(q - p) for p, q in zip(P, P[1:])]; O = []
    for i, p in enumerate(P):
        d0, d1 = D[max(i - 1, 0)], D[min(i, len(D) - 1)]; n0, n1 = np.array([-d0[1], d0[0]]), np.array([-d1[1], d1[0]]); c = n0 + n1; O.append(c / np.dot(c, n0) * a / 2)
    V = lambda p, zz: (p[0], p[1], zz); s = 0
    for i, d in enumerate(D):
        A, B = P[i], P[i + 1]; L = np.linalg.norm(B - A); n = np.array([-d[1], d[0]]); f = lambda t, v: Z.uv('beam', min((s + t) / 4, 1), v)
        for q, nn, z0, z1, c0, c1 in ((-1, V(-n, 0), z - a, z, -1, -1), (1, V(n, 0), z - a, z, 1, 1), (0, (0, 0, 1), z, z, -1, 1), (0, (0, 0, -1), z - a, z - a, -1, 1)):
            e = lambda p, o, c: p + o * c
            if q: R = [V(e(A, O[i], q), z0), V(e(B, O[i + 1], q), z0), V(e(B, O[i + 1], q), z1), V(e(A, O[i], q), z1)]
            else: R = [V(e(A, O[i], -1), z0), V(e(B, O[i + 1], -1), z0), V(e(B, O[i + 1], 1), z0), V(e(A, O[i], 1), z0)]
            face(m, R, nn, [f(0, .1), f(L, .1), f(L, .9), f(0, .9)])
        s += L
    for i, d in ((0, -D[0]), (-1, D[-1])): p, o = P[i], O[i]; face(m, [V(p - o, z - a), V(p + o, z - a), V(p + o, z), V(p - o, z)], V(d, 0), [Z.uv('board', *u) for u in ((.1, .1), (.2, .1), (.2, .24), (.1, .24))])


def footing(m, x, y, a=.2): solid(m, x - a, x + a, y - a, y + a, -.1, .05, 'conc', (2.4, 2.4), faces='nsewt')


# ---------------------------------------------------------------- перешкоди: (сітка, ґрунт), y=0 - початок
def ditch(m, g, y=0, w=2.0):
    patch(g, -2.4, 2.4, y - 2.0, y + w + 2.0); pit(m, -1.25, 1.25, y, y + w, 'ditch'); bank(m, -1.25, 1.25, y, y + w, .20, .55, seed=1); curb(m, -1.27, 1.27, y - .02, y + w + .02, .23, .06); grass(m, [(-2.1, y + .3), (2.2, y + 1.4), (-2.0, y + 2.1), (2.1, y - .4)], 2)


def labyrinth(m, g, y=0):
    """10 проходів по 0,5 м: одинадцять поперечин, проріз по черзі ліворуч і праворуч"""
    patch(g, -1.9, 1.9, y - 1.2, y + 7.2); r = .024; st = 6 / 10
    for i in range(11):
        q = y + i * st; s = 1 if i % 2 else -1; X = (-1, 1) if i % 1 else (-1, 1)
        for x in {-1.0, 1.0, s * .5}: pipe(m, [(x, q, -.1), (x, q, 1.1)], r, 'green', 8)
        for z in (.55, 1.1): pipe(m, [(-s * 1.0, q, z), (s * .5, q, z)], r * .9, 'green', 8, caps=False)
    for x in (-1, 1):
        for z in (.55, 1.1): pipe(m, [(x, y, z), (x, y + 6, z)], r * .9, 'green', 8)


def fence(m, g, y=0):
    patch(g, -2.0, 2.0, y - 2.0, y + 4.0); solid(m, -1, 1, y, y + .25, -.1, 2.0, 'white', (2.4, 2.4)); solid(m, -1.03, 1.03, y - .03, y + .28, 2.0, 2.06, 'conc', (2.4, 2.4), faces='nsewtb')
    Lh = math.sqrt(3.2 ** 2 - 1.95 ** 2); a = np.array([0, y + .28 + Lh, .02]); b = np.array([0, y + .26, 1.97]); d = (b - a) / 3.2; n = np.array([0, -d[2], d[1]]); n = n if n[2] > 0 else -n; w, t = .15, .05; X = np.array([1., 0, 0]); U = ((.0, .1), (.8, .1), (.8, .9), (0, .9))
    for s in (1, -1): face(m, [a - X * w + n * t / 2 * s, b - X * w + n * t / 2 * s, b + X * w + n * t / 2 * s, a + X * w + n * t / 2 * s], n * s, [Z.uv('wood', *u) for u in U])
    for s in (1, -1): face(m, [a + X * w * s - n * t / 2, b + X * w * s - n * t / 2, b + X * w * s + n * t / 2, a + X * w * s + n * t / 2], X * s, [Z.uv('wood', *u) for u in U])
    for k in range(1, 9): p = a + d * (.35 * k); q = p + n * (t / 2 + .012); pipe(m, [q - X * w, q + X * w], .014, 'wood', 6)         # набиті планки
    for s in (-1, 1): p = a + d * 1.6 - n * .05; pipe(m, [(s * .13, p[1], -.1), (s * .13, p[1], p[2])], .03, 'green', 8)


def bridge(m, g, y=0):
    """три відрізки балки на стояках, розриви 1 м; згини в плані 135 градусів"""
    patch(g, -2.6, 2.9, y - 1.4, y + 13.4); c = math.cos(math.radians(45)); H = 2.0; q = lambda x, a: (x, y + a); L = [[q(0, 0), q(0, 2)]]
    a = q(0, 3); b = (a[0], a[1] + 1); e = (b[0] + 2.8 * c, b[1] + 2.8 * c); L.append([a, b, e]); a2 = (e[0], e[1] + 1); b2 = (a2[0], a2[1] + 2.8); e2 = (b2[0] - 1 * c, b2[1] + 1 * c); L.append([a2, b2, e2])
    for P in L:
        beam(m, P, H); S = [np.array(p, float) for p in P]; T = [S[0] + (S[1] - S[0]) / np.linalg.norm(S[1] - S[0]) * .25, S[-1] - (S[-1] - S[-2]) / np.linalg.norm(S[-1] - S[-2]) * .25] + ([S[1]] if len(S) > 2 else [])
        for t in T: box(m, t[0] - .075, t[0] + .075, t[1] - .075, t[1] + .075, -.1, H - .2, 'beam', .01); footing(m, *t)
    for P, k in ((L[0], 0), (L[1], 0), (L[2], 0), (L[2], -1)):                                                                                       # на початку кожного відрізка й у кінці, за торцем балки
        t = np.array(P[k], float); d = t - np.array(P[1 if k == 0 else -2], float); d /= np.linalg.norm(d); w = Mesh(); ladder(w, 0, 0, .5, H + .02, 3); a = math.atan2(d[1], d[0]) - math.pi / 2; c2, s2 = math.cos(a), math.sin(a); R = np.array([[c2, -s2, 0], [s2, c2, 0], [0, 0, 1]]); o = np.array([*(t + d * .05), 0])
        for tr in w.tris: m.tris.append([(tuple(R @ np.array(q[0], float) + o), tuple(R @ np.array(q[1], float)), q[2]) for q in tr])


def stairs(m, g, y=0):
    patch(g, -1.9, 1.9, y - 1.4, y + 6.8)
    for i, h in enumerate((.8, 1.2, 1.5, 1.8)):
        q = y + i * 1.2
        for x in (-.92, .92):
            for o in (-.11, .11): pipe(m, [(x, q + o * 1.6, -.1), (x, q + o, h - .05)], .026, 'green', 8)
            pipe(m, [(x, q - .14, h * .45), (x, q + .14, h * .45)], .02, 'green', 6, caps=False); footing(m, x, q, .24)
        for o in (-.078, .078): box(m, -1, 1, q + o - .072, q + o + .072, h - .05, h, 'wood', .008)
        pipe(m, [(-.92, q, h - .08), (.92, q, h - .08)], .022, 'green', 8, caps=False)
    a, b = np.array([0, y + 3.6 + .16, 1.78]), np.array([0, y + 3.76 + math.sqrt(2.3 ** 2 - 1.78 ** 2), 0.])                                      # похила драбина 2,3 м, чотири щаблі
    for s in (-1, 1): pipe(m, [a + (s * .45, 0, 0), b + (s * .45, 0, 0)], .026, 'green', 8)
    for k in range(4): p = a + (b - a) * (k + 1) / 5; box(m, -.45, .45, p[1] - .07, p[1] + .07, p[2] - .02, p[2] + .02, 'wood', .006)


def breach_wall(m, g, y=0):
    patch(g, -2.3, 2.3, y - 1.8, y + 2.6); t = .4; W, H = 2.6, 1.1; A = (.15, 1.15, 0, .4); B = (1.65, 2.15, .35, .95); o = lambda q: (-W / 2, q, 0)
    wall(m, o(y), (1, 0, 0), W, H, 'white', (2.4, 2.4), (A, B)); wall(m, (W / 2, y + t, 0), (-1, 0, 0), W, H, 'white', (2.4, 2.4), [(W - b, W - a, c, d) for a, b, c, d in (A, B)])
    for s, x in ((-1, -W / 2), (1, W / 2)): face(m, [(x, y, 0), (x, y + t, 0), (x, y + t, H), (x, y, H)], (s, 0, 0), [Z.uv('white', *u) for u in ((0, 0), (.16, 0), (.16, .46), (0, .46))])
    solid(m, -W / 2 - .02, W / 2 + .02, y - .02, y + t + .02, H, H + .04, 'conc', (2.7, 2.4), faces='nsewtb')
    for a, b, c, d in (A, B):
        x0, x1 = a - W / 2, b - W / 2; f = lambda P, n: face(m, P, n, [Z.uv('conc', *u) for u in ((0, 0), (.17, 0), (.17, .4), (0, .4))])
        f([(x0, y, c), (x0, y + t, c), (x0, y + t, d), (x0, y, d)], (1, 0, 0)); f([(x1, y, c), (x1, y + t, c), (x1, y + t, d), (x1, y, d)], (-1, 0, 0)); f([(x0, y, d), (x0, y + t, d), (x1, y + t, d), (x1, y, d)], (0, 0, -1))
        if c: f([(x0, y, c), (x0, y + t, c), (x1, y + t, c), (x1, y, c)], (0, 0, 1))
    solid(m, -W / 2, W / 2, y - 1.0, y, -.1, .05, 'conc', (2.7, 2.4), faces='sewt')                                                              # прилегла площадка 1 x 2,6 м


def dugout(m, g, y=0):
    """траншея, перекритий хід сполучення 8 м з одним згином і колодязь; від траншеї до колодязя по прямій 6 м"""
    patch(g, -3.4, 5.0, y - 2.4, y + 10.6); pit(m, -1.5, 1.5, y, y + .9, 'pit'); bank(m, -1.5, 1.5, y, y + .9, .30, .8, seed=3); curb(m, -1.5, 1.5, y, y + .9, .30, .06)
    a = np.array([.9, y + 1.15]); w = np.array([0, y + 7.1]); k = np.array([3.35, y + 4.4]); D = [a, k, w - (0, .3)]                                    # перекриття ходу: накат із ґрунтом
    N, S = (4, 5) if Z.LOW else (22, 9); T = []
    for p, q in zip(D, D[1:]): T += [p + (q - p) * t for t in np.arange(N) / N]
    T.append(D[-1]); T = np.array(T); T2 = T.copy()
    for _ in range(0 if Z.LOW else 6): T2[1:-1] = (T2[:-2] + 2 * T2[1:-1] + T2[2:]) / 4
    G = []; r = np.random.default_rng(5); s = 0
    for i, p in enumerate(T2):
        d = T2[min(i + 1, len(T2) - 1)] - T2[max(i - 1, 0)]; d /= np.linalg.norm(d); n = np.array([d[1], -d[0]]); e = min(1, .55 + i / 4, .55 + (len(T2) - 1 - i) / 4) if not Z.LOW else 1; hh = .42 * e * (1 + r.normal(0, .04))
        G.append([(*(p + n * u * 1.15), hh * math.cos(u * math.pi / 2) ** .8 - .06) for u in np.linspace(-1, 1, S)])
    v = Mesh(); Z.grid(v, G, lambda p, n, c: ((p[1] + p[0] * .3 + 80) / 4, (p[0] - p[1] * .3 + 80) / 2), nfix=lambda p, n: n if n[2] > 0 else -n); mirrored(lambda *a: Z.add_tri(m, *a), Z.uv, 'bank', v.tris, .08, .92)
    solid(m, a[0] - .47, a[0] + .47, y + .90, y + 1.35, 0, .72, 'board', (2, 1), faces='nsewt'); face(m, [(a[0] - .35, y + .895, .06), (a[0] + .35, y + .895, .06), (a[0] + .35, y + .895, .60), (a[0] - .35, y + .895, .60)], (0, -1, 0), [Z.uv('dark', .5, .5)] * 4)
    pit(m, -.5, .5, y + 7.1, y + 8.1, 'pit'); solid_ring(m, -.5, .5, y + 7.1, y + 8.1, .15, .24); bank(m, -.65, .65, y + 6.95, y + 8.25, .2, .6, seed=8); grass(m, [(-2.6, y + 2), (3.6, y + 6), (-1.7, y + 9.4), (3.4, y + 1.4), (-2.9, y - 1)], 6)


def solid_ring(m, x0, x1, y0, y1, t, h):
    """бетонна обв'язка колодязя"""
    for a in ((x0 - t, x1 + t, y0 - t, y0), (x0 - t, x1 + t, y1, y1 + t), (x0 - t, x0, y0, y1), (x1, x1 + t, y0, y1)): solid(m, *a, 0, h, 'conc', (2.4, 2.4), faces='nsewt')


def start_line(m, g, y=0): solid(m, -1.3, 1.3, y, y + .2, -.1, .04, 'white', (2.7, 2.4), faces='nsewt')


PARTS = [('start', start_line, 0), ('ditch_2m', ditch, 6), ('labyrinth', labyrinth, 13), ('fence_with_plank', fence, 24.5), ('broken_bridge', bridge, 33), ('broken_stairs', stairs, 51), ('wall_two_breaches', breach_wall, 62), ('trench_and_foxhole', dugout, 68.5)]


def course(m, g):
    for _, f, y in PARTS: f(m, g, y - 39)


def write(name, fn, far):
    K.bind(); L = []; tex, nml = '../../textures/obstacle_course.png', '../../textures/obstacle_course_NML.png'
    for low, a, b in ((False, 0, 180), (True, 180, far)):
        Z.LOW = low; E._k[0] = 5; m, g = Mesh(), Mesh(); fn(m, g); Z.tidy(m); Z.tidy(g); L.append((a, b, [(g, ['ATTR_draped']), (m, ['ATTR_no_draped'])] if g.tris and not low else [(m, ['ATTR_no_draped'])]))
    write_obj8(object_path('obstacle_course/%s.obj' % name), L, tex, nml, extra_header=['TEXTURE_DRAPED\t' + tex, 'TEXTURE_DRAPED_NORMAL\t1 ' + nml, 'ATTR_layer_group_draped\tmarkings\t1', 'ATTR_LOD_draped\t%d' % far, 'GLOBAL_no_blend\t0.5'])
    P = np.array([q[0] for t in L[0][2][-1][0].tris for q in t]); print(name, [sum(len(p[0].tris) for p in l[2]) for l in L], P.min(0).round(2), P.max(0).round(2)); Z.LOW = False


if __name__ == '__main__':
    textures(); write('course_80m', course, 2500)
    for n, f, _ in PARTS[1:]: write(n, f, 1200)
