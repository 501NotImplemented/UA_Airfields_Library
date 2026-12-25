"""Обвалований склад боєприпасів: сховище під ґрунтом (ворота зачинені й відчинені), мале сховище, громовідвід.

Портал - за фото Wikimedia Commons «Atomwaffenlager von Vogelsang» (обрис стіни, двостулкові сталеві ворота з засувами, по три круглі віддушини) і
«Munitionsdepot Dülmen-Visbeck» (насип, бічні стінки, вентиляційні шахти). Масштаб узято від воріт, прийнятих 3,0 x 2,9 м; розміри насипу, глибина
зали, колір воріт і висота громовідводу - припущення. Написів немає навмисно.
Осі: x схід, y північ, z вгору; портал дивиться на південь (-y), початок координат - середина порталу внизу. Запуск: python make_ammo_storage.py [тека виводу]"""
import math
import os

import numpy as np
from PIL import Image

import make_skp11 as Z
from asset_kit import Kit, Mesh, draw_tufts, face, made, moved, poly, put, sheet, solid, tufts, turn, wall
from make_stand_equipment import box, pipe

K = Kit('ammo_storage', {'grass': (0, 0, 1024, 1024), 'conc': (1024, 0, 512, 512), 'portal': (1536, 0, 512, 512), 'door': (1536, 1248, 512, 800), 'floor': (1536, 512, 512, 512),
                         'tuft': (0, 1024, 1024, 256), 'crate': (1024, 1024, 512, 160), 'crend': (1536, 1024, 256, 160), 'vent': (1792, 1024, 256, 160), 'vault': (1024, 1184, 512, 512), 'dark': (1536, 1184, 64, 64), 'lamp': (1600, 1184, 64, 64),
                         'green': (0, 1280, 1024, 64), 'red': (0, 1344, 1024, 64), 'zinc': (0, 1408, 1024, 64), 'steel': (0, 1472, 1024, 64), 'wood': (0, 1536, 1024, 64)}, 2048, 2048, ('green', 'red', 'zinc', 'steel', 'wood'), 22)
FOLD = 17.0                                                                  # трава: 17 м на ділянку, далі дзеркально - як у earthworks


def textures():
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'textures')      # та сама трава, що у валів та укриттів
    a = np.asarray(Image.open(os.path.join(d, 'earthworks.png')).convert('RGB')).astype(float)[:1024, :1024]; K.cut(K.rgb, 'grass')[:] = a; K.cut(K.gloss, 'grass')[:] = 12; K.cut(K.rel, 'grass')[:] = K.n('grass', 1.4) * .6
    K.concrete('conc', (150, 146, 136), .5, None, 34); K.concrete('portal', (156, 148, 128), .8, None, 46, .35); K.blend('portal', np.clip(K.n('portal', 90, 4) * .4 + K.n('portal', 20) * .4 - .5, 0, .6), (104, 92, 72))
    K.concrete('floor', (138, 135, 127), .3, (256, 256), 0, .12); K.concrete('vault', (176, 174, 166), .25, (512, 170), 0, 0)
    K.paint('door', (98, 104, 74), 1.15, .14, 70, 0, .55); K.lines('door', (.02, .97), (.02, .25, .5, .75, .97), 2, .7, 1.2, 16)
    K.wood('crate', (82, 90, 60), 3); K.wood('crend', (82, 90, 60), 3); K.fill('dark', (14, 14, 13), 10); K.fill('lamp', (214, 208, 186), 190); K.wood('wood', (126, 106, 80))
    K.paint('vent', (70, 66, 58), 1.2, .1, 40, 60); x, y, w, h = K.reg['vent']; yy, xx = np.mgrid[0:h, 0:w]; g = (np.minimum(xx % 12, yy % 12) < 3); K.cut(K.rgb, 'vent')[~g] = (16, 15, 14); K.cut(K.rel, 'vent')[g] += 2
    for k, c, r in (('green', (92, 98, 70), 1.3), ('red', (128, 46, 34), 1.2), ('zinc', (150, 154, 152), 1.9), ('steel', (112, 106, 98), 1.1)): K.paint(k, c, r, .1, 80, 90 if k in ('zinc', 'steel') else 0)
    draw_tufts(K, 'tuft'); K.save()


def grass(p): f = lambda a: (lambda t: t if t <= 1 else 2 - t)(abs(a) / FOLD % 2); return Z.uv('grass', f(p[0] + 3), f(p[1]))


# ---------------------------------------------------------------- насип
class Mound:
    """поле висот: гладкий мінімум гребеня і схилів; wx - край порталу, top - висота, half - півширина підошви, back - кінець підошви, fr - підошва спереду з боків"""
    def __init__(self, wx, top, half, back, fr, O): self.p, self.O = (wx, top, half, back, fr), O

    def z(self, x, y):
        wx, top, half, back, fr = self.p; a = abs(x); s = lambda q: (math.sin(q * 1.1 + y * .7) + math.sin(y * 1.3 - q * .6)) * .05
        F = [top - .020 * x * x, (half + .35 * math.sin(y * .55 + (1 if x > 0 else 2.4)) - a) / 1.55, (back + .45 * math.sin(x * .6) - y) / 1.55, (y - fr) / 1.45 if a > wx - .01 else 99]
        k = .42; z = -k * math.log(sum(math.exp(-min(f, 50) / k) for f in F)); z += s(x) * min(max(z, 0) / 1.2, 1) * (1 if y > 1.5 else .0)
        if a <= wx and y < 2.2: t = min(max((y - .5) / 1.7, 0), 1); t = t * t * (3 - 2 * t); z = (outline(x, self.O) - .015) * (1 - t) + z * t      # біля стіни ґрунт іде рівно під покривну плиту
        return z


def mound(m, M):
    wx, top, half, back, fr = M.p; lo = Z.LOW; st = 2.2 if lo else .85
    ax = lambda a, b: np.linspace(a, b, max(2, int(round((b - a) / st)) + 1)); knot = lambda v, k: np.array([k if i == np.abs(v - k).argmin() and v[0] < k < v[-1] and 0 < i < len(v) - 1 else q for i, q in enumerate(v)]); side = ax(wx, half + .5)
    X = np.concatenate([-side[::-1], knot(ax(-wx, wx), -3.0)[1:-1], side])
    def patch(xs, ys, front):
        G = [[(x, y, max(M.z(math.copysign(max(abs(x), wx + .001), x) if front else x, y), -.45)) for y in ys] for x in xs]
        Z.grid(m, G, lambda p, n, c: grass(p), nfix=lambda p, n: n if n[2] > 0 else -n)
    Yb = knot(ax(.30, back + .5), FOLD); patch(X, Yb, False)
    Yf = np.append(np.linspace(fr - .4, 0, 2 if lo else 6), .30)
    for s in (-1, 1): patch([s * q for q in side], Yf, True)


def gtufts(m, M, n, seed, keep=lambda x, y: True):
    if Z.LOW: return
    wx, top, half, back, fr = M.p; r = np.random.default_rng(seed); P = []
    while len(P) < n:
        x, y = r.uniform(-half, half), r.uniform(fr, back)
        if (y < .6 and abs(x) < wx + .3) or not keep(x, y): continue
        z = M.z(x, y)
        if z > -.05: P.append((x, y, z))
    tufts(m, P, 'tuft', .55, r)


# ---------------------------------------------------------------- портал
def outline(a, O): return float(np.interp(abs(a), [p[0] for p in O], [p[1] for p in O]))


def portal(m, O, dw, dh, t=.45, vents=((2.35, 1.75), (2.10, 1.25), (2.62, 1.25)), r=.17):
    """стіна з обрисом O [(x, z)] і прорізом dw x dh, обрамлення, віддушини, парапетна плита"""
    wx = O[-1][0]; xs = sorted({round(s * p[0], 4) for p in O for s in (-1, 1)} | {-dw / 2, dw / 2}); T = (5.6, 5.6)
    for a, b in zip(xs, xs[1:]):
        z0 = dh if abs(a + b) / 2 < dw / 2 else -.5; mid = [(a, z0), (b, z0), (b, outline(b, O)), (a, outline(a, O))]
        poly(m, [(x, 0, z) for x, z in mid], (0, -1, 0), 'portal', T, (1, 0, 0), (0, 0, 1), (-T[0] * 2, 0, 0)); poly(m, [(x, t, z) for x, z in mid], (0, 1, 0), 'portal', T, (1, 0, 0), (0, 0, 1))
    P = [(x, outline(x, O)) for x in xs if abs(x) > dw / 2 or abs(x) < dw / 2]                # покривна плита вздовж верху, трохи виступає
    P = [(s * p[0], p[1]) for s, q in ((-1, O[::-1]), (1, O[1:] if O[0][0] == 0 else O)) for p in q]
    V = [np.array([a, 0, z]) for a, z in P]; D = [(q - p) / np.linalg.norm(q - p) for p, q in zip(V, V[1:])]; up = lambda d: np.array([-d[2], 0, d[0]]); o = .07; h = .14
    def mitre(i): a, b = up(D[max(i - 1, 0)]), up(D[min(i, len(D) - 1)]); c = a + b; return c / np.dot(c, a)      # спільна грань на зламі, без щілин
    Y = lambda p, y: p + np.array([0, y, 0]); cop = lambda pts, n, e, f: poly(m, pts, n, 'conc', (3, 3), e, f)
    for i, d in enumerate(D):
        A, B, ea, eb, n = V[i], V[i + 1], mitre(i), mitre(i + 1), up(d); A0, B0, A1, B1 = A - ea * .02, B - eb * .02, A + ea * h, B + eb * h
        cop([Y(A1, -o), Y(B1, -o), Y(B1, t + o), Y(A1, t + o)], n, d, (0, 1, 0)); cop([Y(A0, -o), Y(B0, -o), Y(B1, -o), Y(A1, -o)], (0, -1, 0), d, n)
        cop([Y(A0, t + o), Y(B0, t + o), Y(B1, t + o), Y(A1, t + o)], (0, 1, 0), d, n); [cop([Y(A0, u), Y(B0, u), Y(B0, w), Y(A0, w)], -n, d, (0, 1, 0)) for u, w in ((-o, 0), (t, t + o))]
    for s in (-1, 1): za = O[-1][1]; poly(m, [(s * wx, 0, -.5), (s * wx, t, -.5), (s * wx, t, za), (s * wx, 0, za)], (s, 0, 0), 'portal', T, (0, 1, 0), (0, 0, 1)); poly(m, [(s * wx, -.07, za - .02), (s * wx, t + .07, za - .02), (s * wx, t + .07, za + .14), (s * wx, -.07, za + .14)], (s, 0, 0), 'conc', (3, 3), (0, 1, 0), (0, 0, 1))
    e = .26; h = dw / 2                                                                      # рама навколо воріт
    for s in (-1, 1): solid(m, *sorted((s * h, s * (h + e))), -.13, .02, -.3, dh + e, 'conc', (3, 3), faces='nsewt'); wall(m, (s * h, 0, -.3), (0, 1, 0), t, dh + .3, 'conc', (3, 3), n=(-s, 0, 0))
    solid(m, -h, h, -.13, .02, dh, dh + e, 'conc', (3, 3), faces='snbt'); wall(m, (-h, 0, dh), (1, 0, 0), dw, t, 'conc', (3, 3), n=(0, 0, -1), dv=(0, 1, 0))
    wall(m, (-h, 0, .045), (1, 0, 0), dw, t, 'conc', (3, 3), dv=(0, 1, 0)); solid(m, -h - e - .25, h + e + .25, -.75, 0, dh + e + .18, dh + e + .30, 'conc', (3, 3), faces='nsewtb')      # козирок
    for s in (-1, 1):
        for x, z in vents:
            if Z.LOW: poly(m, [(s * x - r, -.01, z - r), (s * x + r, -.01, z - r), (s * x + r, -.01, z + r), (s * x - r, -.01, z + r)], (0, -1, 0), 'dark', (9, 9), (1, 0, 0), (0, 0, 1)); continue
            Z.revolve(m, [(r, 0), (r, .06), (r + .035, .06), (r + .035, 0)], (s * x, 0, z), (0, -1, 0), lambda p, n, c: Z.uv('zinc', .3, .5), 22, caps=False)
            Z.cap(m, [np.array([s * x + r * math.cos(q), -.012, z + r * math.sin(q)]) for q in np.linspace(0, 2 * math.pi, 22, endpoint=False)], (0, -1, 0), lambda p, n, c: Z.uv('vent', .5 + (p[0] - s * x) / .8, .5 + (p[2] - z) / .5))


def leaf(m, w, h, s):
    """стулка: лист на рамі з ребрами, завіси, засуви; вісь повороту на x = 0, стулка йде в бік s; лице на -y"""
    q = lambda a, b: sorted((s * a, s * b)); F = [(x, y) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
    for y, n in ((-.045, -1), (.045, 1)): face(m, [(s * w * u, y, h * v) for u, v in F], (0, n, 0), [Z.uv('door', u, v) for u, v in F])
    for a, b in ((0, .09), (w - .09, w)): box(m, *q(a, b), -.085, .06, 0, h, 'green', .008)
    for z in (.0, h * .25, h * .5, h * .75, h - .09): box(m, *q(.08, w - .08), -.08, .045, z, z + .09, 'green', .006)
    for z in (h * .14, h * .84):                                                             # завіси зі стрічкою
        box(m, *q(-.02, w * .62), -.105, -.08, z - .055, z + .055, 'steel', .006); pipe(m, [(s * -.04, -.10, z - .13), (s * -.04, -.10, z + .13)], .042, 'steel', 14)
        if not Z.LOW:
            for k in range(4): pipe(m, [(s * (.12 + k * .2), -.10, z), (s * (.12 + k * .2), -.122, z)], .018, 'steel', 6)
    if Z.LOW: return
    x = s * (w - .22); pipe(m, [(x, -.11, .15), (x, -.11, h - .15)], .018, 'steel', 10)                  # штанга засува, напрямні, ручка
    for z in (.3, h * .42, h - .3): box(m, x - .035, x + .035, -.135, -.08, z - .03, z + .03, 'steel', .006)
    pipe(m, [(x, -.12, 1.12), (x, -.20, 1.12), (x - s * .30, -.20, 1.05)], .014, 'steel', 8, bend=.03); pipe(m, [(s * (w - .42), -.08, 1.25), (s * (w - .42), -.15, 1.25), (s * (w - .42), -.15, 1.55), (s * (w - .42), -.08, 1.55)], .012, 'steel', 8, bend=.03)


def gates(m, dw, dh, opened):
    w = dw / 2
    if not opened:
        for s in (-1, 1): put(m, leaf, w - .012, dh - .06, s, at=(-s * w, .05, .03))
        g = Mesh()
        box(g, -.14, .14, -.115, -.065, .06, dh - .06, 'red', .012)                           # накладка на стик і два бруси поперек
        for z in (.30, dh * .60): box(g, -.62, .62, -.165, -.11, z, z + .09, 'red', .01); [box(g, s * .48 - .04, s * .48 + .04, -.18, -.08, z - .03, z + .12, 'steel', .006) for s in (-1, 1)]
        if not Z.LOW: box(g, -.06, .06, -.20, -.155, dh * .60 - .12, dh * .60 + .02, 'steel', .012); pipe(g, [(-.035, -.178, dh * .60), (-.035, -.178, dh * .60 + .07), (.035, -.178, dh * .60 + .07), (.035, -.178, dh * .60)], .009, 'zinc', 8, bend=.02)
        m.tris += moved(g, 0, .03, 0).tris
        return
    for s, a in ((-1, 2.02), (1, 1.75)): put(m, leaf, w - .012, dh - .06, s, at=(-s * w, -.17, .065), yaw=-s * a)


def crate_stack(m, x, y, nx, ny, nz, seed):
    """штабель ящиків 1,3 x 0,5 x 0,28 м на підкладках, довгим боком до проходу"""
    r = np.random.default_rng(seed); L, W, H = .5, 1.30, .28
    for j in range(ny + 1): box(m, x, x + nx * (L + .03), y + j * W * ny / ny - .0, y + j * W + .07, 0, .08, 'wood', .005)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz - (1 if r.random() < .25 else 0)):
                a, b = x + i * (L + .03) + r.uniform(0, .02), y + .03 + j * (W + .02) + r.uniform(0, .02); z = .08 + k * (H + .006); t = lambda f, P, n: face(m, P, n, [Z.uv(f, *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
                t('crate', [(a, b + W, z), (a, b, z), (a, b, z + H), (a, b + W, z + H)], (-1, 0, 0)); t('crate', [(a + L, b, z), (a + L, b + W, z), (a + L, b + W, z + H), (a + L, b, z + H)], (1, 0, 0)); t('crend', [(a, b, z), (a + L, b, z), (a + L, b, z + H), (a, b, z + H)], (0, -1, 0)); t('crate', [(a, b, z + H), (a, b + W, z + H), (a + L, b + W, z + H), (a + L, b, z + H)][::-1], (0, 0, 1))
                if not Z.LOW:
                    for q in (.22, W - .22): box(m, a - .012, a + L + .012, b + q - .03, b + q + .03, z + H - .10, z + H - .02, 'green', .004)


def hall(m, w, h, D, t=.456):
    """зала: прямі стіни, склепіння, підлога, ящики, лампи; видно крізь відчинені ворота"""
    hw = w / 2; zs = h * .62; n = 4 if Z.LOW else 12
    for s in (-1, 1): wall(m, (s * hw, t if s < 0 else D, 0), (0, 1 if s < 0 else -1, 0), D - t, zs, 'vault', (5, 5), n=(-s, 0, 0))
    arc = [(hw * math.cos(a), zs + (h - zs) * math.sin(a)) for a in np.linspace(0, math.pi, n + 1)]
    for (x0, z0), (x1, z1) in zip(arc, arc[1:]):
        N = [-np.array([x / hw, 0, (z - zs) / (h - zs)]) for x, z in ((x0, z0), (x0, z0), (x1, z1), (x1, z1))]; k = math.ceil((D - t) / 5)
        for i in range(k):
            y0, y1 = t + i * 5, min(t + i * 5 + 5, D); P = [np.array(p) for p in ((x0, y0, z0), (x0, y1, z0), (x1, y1, z1), (x1, y0, z1))]; U = [Z.uv('vault', u, v) for u, v in ((0, .4), ((y1 - y0) / 5, .4), ((y1 - y0) / 5, .55), (0, .55))]
            Z.add_tri(m, P[:3], N[:3], U[:3]); Z.add_tri(m, (P[0], P[2], P[3]), (N[0], N[2], N[3]), (U[0], U[2], U[3]))
    for (x0, z0), (x1, z1) in zip(arc, arc[1:]): poly(m, [(0, D, zs), (x0, D, z0), (x1, D, z1)], (0, -1, 0), 'vault', (5, 5), (1, 0, 0), (0, 0, 1)); poly(m, [(0, t, zs), (x0, t, z0), (x1, t, z1)], (0, 1, 0), 'vault', (5, 5), (1, 0, 0), (0, 0, 1))
    wall(m, (hw, D, 0), (-1, 0, 0), w, zs, 'vault', (5, 5), n=(0, -1, 0)); wall(m, (-hw, 0, .02), (1, 0, 0), w, D, 'floor', (5, 5), dv=(0, 1, 0))
    for s in (-1, 1): wall(m, (s * 1.5, t, 0), (s, 0, 0), hw - 1.5, zs, 'vault', (5, 5), n=(0, 1, 0))
    crate_stack(m, -hw + .25, 1.8, 2, 4, 5, 3); crate_stack(m, hw - 1.35, 1.4, 2, 5, 4, 4); crate_stack(m, -hw + .25, 7.6, 2, 3, 4, 5)
    if not Z.LOW: pipe(m, [(0, t, h - .12), (0, D - .05, h - .12)], .014, 'zinc', 8); [turn(m, [(0, -.20), (.05, -.19), (.07, -.12), (.07, 0)], 'lamp', (0, y, h - .12), n=14) for y in (2.5, 6, 9.5)]


def vent_shaft(m, x, y, z):
    """вентиляційна шахта: бетонна труба з сіткою і плитою"""
    s = .34; b = .30
    for k in range(4): q = made(lambda g: (wall(g, (-s, -s, -1.0), (1, 0, 0), 2 * s, 1.0 + b, 'conc', (3, 3)), face(g, [(-s + .05, -s + .05, b), (s - .05, -s + .05, b), (s - .05, -s + .05, b + .42), (-s + .05, -s + .05, b + .42)], (0, -1, 0), [Z.uv('vent', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]), box(g, -s, -s + .09, -s, -s + .09, b, b + .42, 'steel', .006))); m.tris += moved(q, x, y, z, k * math.pi / 2).tris
    solid(m, x - .50, x + .50, y - .50, y + .50, z + b + .42, z + b + .54, 'conc', (3, 3), faces='nsewtb')


def wing(m, x, s, h0, L, t=.28):
    """бічна підпірна стінка від порталу вперед зі скошеним верхом; тримає схил зовні"""
    T = (5.6, 5.6); top = lambda y: h0 + (h0 - .25) * y / L; ys = (0, -L)
    for xx, n in ((x, (-s, 0, 0)), (x + s * t, (s, 0, 0))): poly(m, [(xx, 0, -.5), (xx, -L, -.5), (xx, -L, top(-L)), (xx, 0, top(0))], n, 'portal', T, (0, 1, 0), (0, 0, 1))
    n = np.array([0, -(h0 - .25), L]); n = n / np.linalg.norm(n); poly(m, [(x - s * .03, 0, top(0)), (x + s * (t + .03), 0, top(0)), (x + s * (t + .03), -L, top(-L)), (x - s * .03, -L, top(-L))], n, 'conc', (3, 3), (1, 0, 0), (0, 1, 0))
    poly(m, [(x, -L, -.5), (x + s * t, -L, -.5), (x + s * t, -L, .25), (x, -L, .25)], (0, -1, 0), 'portal', T, (1, 0, 0), (0, 0, 1))


def lamp(m, z, y=-.48):
    """світильник під козирком, z - низ козирка"""
    if not Z.LOW: turn(m, [(0, -.17), (.07, -.16), (.085, -.09), (.075, -.04)], 'lamp', (0, y, z), n=16); turn(m, [(.07, -.06), (.17, -.08), (.165, -.06), (.06, -.005), (.05, 0)], 'green', (0, y, z), n=18, hard=50)


def magazine(m, opened):
    O = [(0, 4.70), (1.5, 4.70), (3.0, 4.05), (5.4, 2.45)]; dw, dh = 3.0, 2.9; M = Mound(5.4, 4.62, 9.3, 18.6, -3.5, O); portal(m, O, dw, dh); gates(m, dw, dh, opened); mound(m, M)
    for s in (-1, 1): wing(m, s * 5.4, s, 2.40, 3.3)
    if opened: hall(m, 5.4, 3.7, 12.0)
    for x, y in ((-1.1, 5.0), (1.2, 12.0)): vent_shaft(m, x, y, M.z(x, y))
    wall(m, (-5.42, -6.0, .05), (1, 0, 0), 10.84, 6.0, 'floor', (5, 5), dv=(0, 1, 0)); wall(m, (-5.42, -6.0, -.4), (1, 0, 0), 10.84, .45, 'conc', (3, 3)); [wall(m, (s * 5.42, -6.0, -.4), (0, 1, 0), 6.0, .45, 'conc', (3, 3), n=(s, 0, 0)) for s in (-1, 1)]
    lamp(m, dh + .44)
    if not Z.LOW:                                                                            # заземлення й щиток
        box(m, 1.95, 2.25, -.16, 0, 2.2, 2.62, 'green', .01); pipe(m, [(2.1, -.02, 2.62), (2.1, -.02, 3.28), (.9, -.02, 3.28), (.9, -.46, 3.325), (.08, -.46, 3.325)], .014, 'zinc', 8, bend=.04); [box(m, *q, 'steel', .003) for q in ((2.07, 2.13, -.04, 0, 2.95, 2.98), (1.75, 1.78, -.04, 0, 3.25, 3.31), (1.2, 1.23, -.04, 0, 3.25, 3.31))]
    gtufts(m, M, 210, 5); tufts(m, [(x, -6.05 + (i % 3) * .05, 0) for i, x in enumerate(np.arange(-5.2, 5.3, .8))] if not Z.LOW else [], 'tuft', .3)


def small(m):
    O = [(0, 3.35), (1.0, 3.35), (2.0, 2.95), (3.4, 2.0)]; dw, dh = 1.5, 2.1; M = Mound(3.4, 3.30, 6.6, 11.2, -2.9, O); portal(m, O, dw, dh, .35, ((1.35, 1.35), (1.75, 1.35)), .12)
    put(m, leaf, dw - .02, dh - .05, 1, at=(-dw / 2 + .01, .05, .03)); mound(m, M)
    for s in (-1, 1): wing(m, s * 3.4, s, 1.95, 2.7, .24)
    vent_shaft(m, 0, 4.4, M.z(0, 4.4)); wall(m, (-3.42, -3.6, .05), (1, 0, 0), 6.84, 3.6, 'floor', (5, 5), dv=(0, 1, 0)); wall(m, (-3.42, -3.6, -.4), (1, 0, 0), 6.84, .45, 'conc', (3, 3)); [wall(m, (s * 3.42, -3.6, -.4), (0, 1, 0), 3.6, .45, 'conc', (3, 3), n=(s, 0, 0)) for s in (-1, 1)]
    lamp(m, dh + .44); gtufts(m, M, 110, 8)


def mast(m, H=18.0):
    """громовідвід: трубчаста щогла зі сходинками діаметра на бетонній основі, стрижень, спуск і заземлення"""
    solid(m, -.45, .45, -.45, .45, -.5, .22, 'conc', (3, 3)); box(m, -.28, .28, -.28, .28, .22, .245, 'steel', .004); z = .24
    for L, r in ((H * .36, .130), (H * .30, .098), (H * .24, .072)): turn(m, [(r, z), (r, z + L - .05), (r * .76, z + L + .05)], 'zinc', n=20, rep=1); z += L
    pipe(m, [(0, 0, z - .1), (0, 0, H)], .014, 'steel', 8)
    if Z.LOW: return
    for k in range(4): a = k * math.pi / 2; c, s = math.cos(a), math.sin(a); sheet(m, [(c * .128, s * .128, .245), (c * .26, s * .26, .245), (c * .26, s * .26, .27), (c * .128, s * .128, .62)], (-s, c, 0), 'steel', .010); pipe(m, [(c * .20 - s * .12, s * .20 + c * .12, .24), (c * .20 - s * .12, s * .20 + c * .12, .29)], .014, 'steel', 6)
    pipe(m, [(.14, .03, .0), (.14, .03, H * .36 + .20), (.108, .03, H * .36 + .32), (.108, .03, H * .66 + .20), (.082, .03, H * .66 + .32), (.082, .03, H * .9), (.02, .0, H * .9 + .30)], .007, 'zinc', 6, caps=False); box(m, .42, .60, -.02, .02, -.1, .25, 'steel', .003); pipe(m, [(.14, .03, .30), (.40, .02, .26), (.51, 0, .20)], .007, 'zinc', 6, bend=.05)
    for k in range(1, 9): z = H * .1 * k; a = .128 if z < H * .37 else .096 if z < H * .67 else .070; box(m, a - .02, a + .022, .015, .045, z, z + .03, 'steel', .003)


LODS = ((False, 0, 250), (True, 250, 3500))
if __name__ == '__main__':
    textures(); H = ('GLOBAL_no_blend\t0.5',)
    K.export('ammo_storage/magazine_closed', magazine, LODS, H, opened=False); K.export('ammo_storage/magazine_open', magazine, LODS, H, opened=True); K.export('ammo_storage/magazine_small', small, LODS, H); K.export('ammo_storage/lightning_mast_18m', mast, ((False, 0, 150), (True, 150, 2500)), H)
