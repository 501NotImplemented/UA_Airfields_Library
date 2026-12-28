"""Майданчик відпочинку: синя урна, мангал, лави на пеньках, подвійна гойдалка, садова гойдалка з тентом, волейбольна сітка.

Замінює recreation/litter_bin_blue, barbecue, bench_blue_long, bench_blue_short, swing_double, swing_bench_canopy, volleyball_net
(імена, габарит, кольори й точка прив'язки - зі старих ассетів Цунева). Фото з Wikimedia Commons, лише перегляд:
урна - «City park. Kozelets, Chernigiv region. - panoramio - Viktor Ugrin» (відкрита скринька, пласка відбортовка, гніздо цапфи збоку, іржа всередині);
мангал - «Dom mangal» (тонкий лист, ніжки з кутника врозкид); гойдалка - «Swing set, Rostorpsplanen, Malmo» (A-опори з труб, розкоси, ланцюги);
садова гойдалка - «Hws» (труби, рейкова лава, тент з воланом).
Сітка за правилами FIVB: верх 2,43 м, стійки 2,55 м і щонайменше 0,5 м за боковою лінією (було 0,25), полотно 9,5 x 1 м, клітинка 10 см.
Припущення: точні розміри урни, мангала й перерізи труб; задній щиток мангала - зі старого ассета; пеньки під лавами - за старою назвою
bench_stumps; нитки сітки 8 мм замість 3, інакше їх не видно; антен на сітці немає, як на аматорських майданчиках.
Осі: x схід, y північ, z вгору; лице на південь. Запуск: python make_leisure.py [тека виводу]"""
import math

import numpy as np

from asset_kit import DUST, MOSS, RUST, SOOT, Kit, Z, face, turn
from make_small_outdoor import two_sided
from make_stand_equipment import box, pipe
from xpobj import Mesh

LONG = ('steel', 'dark', 'white', 'rust', 'green', 'wood', 'board', 'rope')
REG = {'bin': (0, 0, 512, 512), 'inside': (512, 0, 512, 512), 'trash': (1024, 0, 256, 256), 'cut': (1280, 0, 256, 256), 'bark': (1536, 0, 512, 256),
       'sheet': (1024, 256, 512, 256), 'coal': (1536, 256, 512, 256), 'canopy': (0, 512, 1024, 448), 'net': (1024, 512, 1024, 512),
       **{k: (0, 1040 + 76 * i, 2048, 68) for i, k in enumerate(LONG)}}
NEAR = ((False, 0, 60), (True, 60, 600))
BLUE = (44, 92, 168)


# ---------------------------------------------------------------- текстура
def textures(K):
    K.paint('bin', BLUE, 1.25, .10, 70, 0, .35)
    h = np.linspace(0, 1, 512)[:, None]                                                         # бризки землі знизу
    K.blend('bin', np.clip(K.n('bin', 12) * .25 + (h - .72) * 2.2, 0, .6), DUST)
    K.paint('inside', (96, 58, 40), .7, .12, 25)
    K.blend('inside', np.clip(K.n('inside', 40, 4) * .6 + .35 - h * 2.4, 0, .9), BLUE)          # фарба затекла всередину лише згори
    K.fill('trash', (92, 82, 62), 20, 0, .15, .15)
    for size, c in ((9, (186, 184, 176)), (14, (58, 66, 44)), (7, (150, 110, 54)), (11, (52, 46, 38))): K.blend('trash', np.clip((K.n('trash', size) - .9) * 5, 0, 1), c)
    K.cut(K.rel, 'trash')[:] += K.n('trash', 8) * 2

    K.fill('cut', (158, 128, 88), 18, 0, .04, .05)
    y, x = np.mgrid[0:256, 0:256] - 127.5; r = np.hypot(x, y) + K.n('cut', 40) * 3; K.cut(K.rgb, 'cut')[:] *= (1 + .10 * np.sin(r * .75))[..., None]
    crack = np.exp(-(np.sin(np.arctan2(y, x) * 2.5 + .6) * r / 3) ** 2) * (r > 14); K.blend('cut', crack * .75, (52, 40, 30)); K.blend('cut', np.clip((r - 112) / 6, 0, 1), (74, 58, 44)); K.blend('cut', np.clip(K.n('cut', 24) * .25 + .2, 0, .5), (120, 114, 104))
    K.wood('bark', (104, 88, 70)); rib = K.n('bark', 4, 26); K.blend('bark', np.clip(rib * .7 - .1, 0, .8), (54, 44, 36)); K.cut(K.rel, 'bark')[:] -= rib * 1.6
    K.blend('bark', np.clip(K.n('bark', 20) * .4 + np.linspace(.7, -1.6, 512)[None], 0, .6), MOSS)

    K.paint('sheet', (88, 62, 50), .5, .06, 35, 40, .6)                                         # горілий лист: окалина, сажа біля верху
    K.blend('sheet', np.clip(K.n('sheet', 24, 14) * .45 + np.linspace(.75, -.5, 256)[:, None], 0, .85), SOOT); K.blend('sheet', np.clip((K.n('sheet', 6) - 1.1) * 2, 0, .6), (150, 88, 50))
    K.fill('coal', (142, 138, 132), 10, 0, .10, .12); lump = K.n('coal', 9) + K.n('coal', 4) * .5; K.blend('coal', np.clip((lump - .1) * 2.4, 0, .95), (34, 32, 31)); K.cut(K.rel, 'coal')[:] += np.clip(lump, -1, 2) * 3

    K.fill('canopy', (92, 98, 82), 14, 0, .03, .06); y, x = np.mgrid[0:448, 0:1024]; w = np.sin(x * 2.1) * np.sin(y * 2.1); K.cut(K.rgb, 'canopy')[:] *= (1 + .03 * w)[..., None]
    K.cut(K.rel, 'canopy')[:] += w * .25 + K.n('canopy', 40, 14); K.lines('canopy', us=(.25, .5, .75), vs=(.012, .988), w=3, dark=.78)
    K.blend('canopy', np.clip(K.n('canopy', 60, 10) * .35 - .1, 0, .4), (138, 138, 118)); K.blend('canopy', np.clip(K.n('canopy', 18) * .4 - .35, 0, .5), (56, 60, 46))

    K.fill('net', (214, 211, 198), 12, 0, .05, .05); a = K.cut(K.alpha, 'net'); q = 1024 / 20; yy, xx = np.mgrid[0:512, 0:1024]      # плитка 2 x 1 м
    d = np.minimum(np.minimum(xx % q, q - xx % q), np.minimum(yy % q, q - yy % q)); a[:] = np.clip(3.2 - d, 0, 1) * 255; knot = np.hypot(np.minimum(xx % q, q - xx % q), np.minimum(yy % q, q - yy % q)); a[knot < 4.5] = 255

    K.paint('steel', (132, 137, 139), 1.4, .10, 90, 130); K.paint('dark', (72, 78, 74), 1.3, .12, 60, 0, .3); K.paint('white', (214, 214, 206), 1.3, .10, 65, 0, .35)
    K.paint('rust', (92, 62, 46), .5, .08, 30, 40); K.paint('green', (74, 82, 66), 1.4, .12, 55, 0, .3); K.wood('wood', (142, 112, 76)); K.fill('rope', (196, 192, 178), 14, 0, .10, .05)
    K.wood('board', (138, 118, 92)); wear = np.clip((K.n('board', 1.5, 16) * .55 + K.n('board', 7, 34) * .6 - .85) * 2.6, 0, 1)[..., None]                       # синя фарба, стерта вздовж волокон
    s = K.cut(K.rgb, 'board'); s[:] = np.array(BLUE, float) * (1 + K.n('board', 2, 40) * .05)[..., None] * (1 - wear) + s * wear; K.cut(K.rel, 'board')[:] -= wear[..., 0]


# ---------------------------------------------------------------- помічники
def shell(m, top, bottom, z1, z0, out, inn, t=.003):
    """стінки скриньки зі скошеними боками: зовні й усередині; top і bottom - півширини (x, y)"""
    C = ((-1, -1), (1, -1), (1, 1), (-1, 1)); P = lambda c, h, z, k: (c[0] * (h[0] - k), c[1] * (h[1] - k), z)
    for a, b in zip(C, C[1:] + C[:1]):
        n = np.array((a[0] + b[0], a[1] + b[1], 0)) / 2.; q = lambda k: [P(a, bottom, z0, k), P(b, bottom, z0, k), P(b, top, z1, k), P(a, top, z1, k)]
        U = ((0, 0), (1, 0), (1, 1), (0, 1)); face(m, q(0), n, [Z.uv(out, *u) for u in U]); face(m, q(t), -n, [Z.uv(inn, *u) for u in U])


def level(m, h, z, reg, up=1): face(m, [(-h[0], -h[1], z), (h[0], -h[1], z), (h[0], h[1], z), (-h[0], h[1], z)], (0, 0, up), [Z.uv(reg, *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])


def chain(m, a, b, paint='steel', pitch=.042):
    """коротколанковий ланцюг: ланки через одну повернуті на 90 градусів; здалеку - прут"""
    a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b - a); t = (b - a) / L
    if Z.LOW: pipe(m, [a, b], .006, paint, 4, caps=False); return
    e = np.cross(t, (0, 1., 0)); e /= np.linalg.norm(e); f = np.cross(t, e); n = max(2, round(L / pitch)); st = L / n
    for i in range(n):
        s = e if i % 2 else f; c = a + t * st * (i + .5); h, w = st * .5 + .004, .010
        R = [c + t * (h * y) + s * (w * x) for x, y in ((-1, -.55), (0, -1), (1, -.55), (1, .55), (0, 1), (-1, .55), (-1, -.55))]
        pipe(m, R, .0035, paint, 4, bend=0, caps=False)


def saddle(m, p, paint):
    """підвіс: хомут на перекладині з вушком"""
    x, y, z = p; turn(m, [(.044, x - .022), (.044, x + .022)], 'steel', (0, y, z), (1, 0, 0), n=18); box(m, x - .006, x + .006, y - .02, y + .02, z - .095, z - .036, paint, .002)


# ---------------------------------------------------------------- предмети
def litter_bin(m):
    top, bot, z1 = (.150, .140), (.128, .118), .480
    shell(m, top, bot, z1 - .003, .02, 'bin', 'inside'); level(m, (.123, .113), .16, 'trash'); level(m, bot, .02, 'inside', -1)
    X, Y = .180, .170; tx, ty = top[0] - .004, top[1] - .004                                                                            # відбортовка з полиці кутника назовні
    for x0, x1, y0, y1 in ((-X, X, -Y, -ty), (-X, X, ty, Y), (-X, -tx, -ty, ty), (tx, X, -ty, ty)): box(m, x0, x1, y0, y1, z1 - .005, z1, 'binrim', .001)
    for s in (-1, 1):                                                                            # гнізда цапф: відрізки квадратної труби на боках
        x = s * .152
        for a in ((x - .013, x + .013, -.0155, -.0125), (x - .013, x + .013, .0125, .0155), (x + s * .010, x + s * .013, -.0125, .0125)): box(m, *a, .20, .40, 'binrim', .0005)
    for s in (-1, 1): box(m, s * .09 - .02, s * .09 + .02, -.112, .112, 0, .021, 'rust', .002)


def barbecue(m):
    w, d, z0, z1 = .45, .155, .62, .84
    shell(m, (w, d), (w, d), z1, z0, 'sheet', 'sheet'); level(m, (w - .003, d - .003), z0 + .07, 'coal'); level(m, (w, d), z0, 'sheet', -1)
    for s in (-1, 1): box(m, -w, w, s * d - .010, s * d + .004, z1 - .003, z1, 'rust', .0008); box(m, s * w - .008, s * w, -d, d, z1 - .003, z1, 'rust', .0008)       # загнутий край
    if not Z.LOW:
        for s in (-1, 1):
            for i in range(9): turn(m, [(.0075, 0), (0, .0004)], 'black', ((i - 4) * .095, s * (d + .0002), z0 + .045), (0, s, 0), n=10)                         # отвори тяги, чорні зсередини
    for sx in (-1, 1):
        for sy in (-1, 1):                                                                       # ніжка - кутник 32 x 32 x 3 мм, низ відведено назовні
            a, b = np.array((sx * (w - .040), sy * (d - .001), z0 + .10)), np.array((sx * (w - .003), sy * (d + .002), 0.))
            for e, n in (((-sx * .032, 0, 0), (0, sy, 0)), ((0, -sy * .032, 0), (sx, 0, 0))):
                f = Mesh(); e = np.array(e); face(f, [b, b + e, a + e, a], n, [Z.uv('rust', *u) for u in ((0, .1), (0, .6), (.18, .6), (.18, .1))]); two_sided(m, f, .003)
    f = Mesh(); face(f, [(-w, .160, z1 - .10), (w, .160, z1 - .10), (w, .188, 1.21), (-w, .188, 1.21)], (0, -1, .06), [Z.uv('sheet', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]); two_sided(m, f, .002)
    for s in (-1, 1): pipe(m, [(s * .43, .166, z1 - .10), (s * .43, .193, 1.205)], .005, 'rust', 6)


def bench(m, half, count):
    box(m, -half, half, -.12, .12, .38, .43, 'board', .005)
    for i in range(count):
        x = (i / (count - 1) * 2 - 1) * (half - .20); r = (.086, .080, .089, .083)[i % 4]
        turn(m, [(r * 1.10, -.05), (r * 1.04, .05), (r, .2), (r * .98, .372), (r * .94, .379)], 'bark', (x, .004 * (-1) ** i, 0), n=18, hard=60)
        N = 18 if not Z.LOW else 6; P = [(math.cos(2 * math.pi * k / N), math.sin(2 * math.pi * k / N)) for k in range(N)]; face(m, [(x + c * r * .94, .004 * (-1) ** i + s * r * .94, .3795) for c, s in P], (0, 0, 1), [Z.uv('cut', .5 + .48 * c, .5 + .48 * s) for c, s in P])
        if not Z.LOW:
            for y in (-.045, .045): turn(m, [(.006, .4300), (.005, .4315), (0, .4318)], 'steel', (x + y * .3, y, 0), n=8)      # головки цвяхів


def swing(m):
    X, H, Y = 1.18, 2.30, .70; pipe(m, [(-X - .06, 0, H), (X + .06, 0, H)], .038, 'dark', 16)
    for s in (-1, 1):
        for y in (-1, 1):
            pipe(m, [(s * X, y * .012, H - .015), (s * (X + .035), y * Y, .0)], .030, 'dark', 14); turn(m, [(.036, -.01), (.036, .012), (.030, .016)], 'steel', (s * (X + .035), y * Y, 0), n=14)
        pipe(m, [(s * (X + .012), -.245, 1.52), (s * (X + .012), .245, 1.52)], .017, 'dark', 10); pipe(m, [(s * X, 0, H - .17), (s * (X - .27), 0, H - .02)], .015, 'dark', 10)          # затяжка й розкіс
        box(m, s * X - .004, s * X + .004, -.075, .075, H - .20, H - .02, 'dark', .001)
    for cx in (-.46, .46):
        for s in (-1, 1): x = cx + s * .21; saddle(m, (x, 0, H), 'steel'); chain(m, (x, 0, H - .085), (x, 0, .475)); pipe(m, [(x, 0, .49), (x, 0, .425)], .006, 'steel', 6)
        box(m, cx - .25, cx + .25, -.09, .09, .435, .465, 'wood', .006)
        for s in (-1, 1): box(m, cx + s * .21 - .015, cx + s * .21 + .015, -.075, .075, .431, .435, 'steel', .001)


def canopy_swing(m):
    X, H = 1.0, 1.98
    for s in (-1, 1):
        x = s * X; pipe(m, [(x, -.70, .025), (x, -.05, H), (x, .05, H), (x, .70, .025)], .0225, 'green', 12, bend=.06); pipe(m, [(x, -.735, .022), (x, .735, .022)], .0225, 'green', 12); pipe(m, [(x, -.47, .72), (x, .47, .72)], .013, 'green', 8)
    pipe(m, [(-X, 0, H - .01), (X, 0, H - .01)], .0225, 'green', 12); pipe(m, [(-X, .70, .025), (X, .70, .025)], .018, 'green', 10)
    tz = lambda y: 2.165 - .20 * (abs(y) / .75) ** 1.25                                          # тент на дугах: провисає між ними
    N, M = (24, 10) if not Z.LOW else (4, 4); W = 1.07; G = [[np.array((-W + 2 * W * i / N, -.75 + 1.5 * j / M, 0.)) for j in range(M + 1)] for i in range(N + 1)]
    for r in G:
        for p in r: p[2] = tz(p[1]) - .022 * math.sin(math.pi * ((p[0] + W) / (2 * W) * 2 % 1)) * (1 - .5 * abs(p[1]) / .75)
    f = Mesh(); Z.grid(f, G, lambda p, *_: Z.uv('canopy', (p[0] + W) / (2 * W), .25 + .74 * (p[1] + .75) / 1.5))
    if sum(v[1][2] for t in f.tris for v in t) < 0: f = Mesh(); Z.grid(f, G, lambda p, *_: Z.uv('canopy', (p[0] + W) / (2 * W), .25 + .74 * (p[1] + .75) / 1.5), flip=True)
    two_sided(m, f, .0015); K_ = 48 if not Z.LOW else 4
    for s in (-1, 1):                                                                            # волан із хвилястим низом
        P = [(-W + 2 * W * i / K_, i / K_) for i in range(K_ + 1)]; dz = lambda u: .150 + (.022 * abs(math.sin(u * 12 * math.pi)) if not Z.LOW else .012); f = Mesh(); top = lambda x: tz(.75) - .011 * math.sin(math.pi * ((x + W) / (2 * W) * 2 % 1))
        for (a, u), (b, v) in zip(P, P[1:]): face(f, [(a, s * .752, top(a) - dz(u)), (b, s * .752, top(b) - dz(v)), (b, s * .75, top(b)), (a, s * .75, top(a))], (0, s, 0), [Z.uv('canopy', u, .22 - dz(u) * 1.2), Z.uv('canopy', v, .22 - dz(v) * 1.2), Z.uv('canopy', v, .22), Z.uv('canopy', u, .22)])
        two_sided(m, f, .0015)
    for x in (-W + .01, 0, W - .01): pipe(m, [(x, y, tz(y) - .030) for y in np.linspace(-.74, .74, 9)], .009, 'green', 8, bend=.03)
    for s in (-1, 1): pipe(m, [(-W + .01, s * .74, tz(.74) - .030), (W - .01, s * .74, tz(.74) - .030)], .009, 'green', 8)
    # лава: рама з труби, дошки 90 x 22 мм
    B, z = .74, .50
    for s in (-1, 1):
        x = s * (B - .05); pipe(m, [(x, -.27, z - .015), (x, .20, z - .055), (x, .34, z + .46)], .014, 'green', 10, bend=.05); pipe(m, [(x + s * .035, -.25, z - .015), (x + s * .035, -.25, z + .22), (x + s * .035, .275, z + .22)], .012, 'green', 10, bend=.05); box(m, x + s * .035 - .025, x + s * .035 + .025, -.27, .22, z + .232, z + .250, 'board', .004)
        for y, zb in ((-.25, z + .22), (.275, z + .22)): saddle_z = H - .03; pipe(m, [(x + s * .035, y, zb), (s * .80, y * .12, saddle_z - .16)], .005, 'steel', 6); pipe(m, [(s * .80, y * .12, saddle_z - .16), (s * .80, y * .12, saddle_z)], .013 if not Z.LOW else .008, 'steel', 10)
    for i in range(5): y = -.235 + .103 * i; zz = z - .040 * (y + .27) / .47 + .012; box(m, -B, B, y - .045, y + .045, zz - .011, zz + .011, 'board', .004)
    for i in range(4):                                                                           # спинка нахилена на 15 градусів
        c = np.array((0, .222 + .031 * i, z + .075 + .114 * i)); f = Mesh(); box(f, -B, B, -.011, .011, -.045, .045, 'board', .004); a = math.radians(-15); R = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        m.tris += [tuple((R @ np.asarray(p) + c, R @ np.asarray(n), u) for p, n, u in t) for t in f.tris]


def net(m):
    X, top, bot, L = 4.99, 2.43, 1.43, 4.75
    for s in (-1, 1):
        pipe(m, [(s * X, 0, 0), (s * X, 0, 2.545)], .038, 'white', 16); turn(m, [(.038, 2.540), (.034, 2.548), (0, 2.550)], 'white', (s * X, 0, 0), n=16); turn(m, [(.046, 0), (.046, .035), (.039, .040)], 'steel', (s * X, 0, 0), n=16)     # заглушка й гільза в землі
        for z in (top - .035, bot + .025): turn(m, [(.041, z - .015), (.041, z + .015)], 'steel', (s * X, 0, 0), n=16); pipe(m, [(s * (X - .038), 0, z), (s * L, 0, z)], .004, 'rope', 6, caps=False)
        for z in (1.68, 1.93, 2.18): pipe(m, [(s * (X - .036), 0, z), (s * L, 0, z)], .003, 'rope', 4, caps=False)
        pipe(m, [(s * L, 0, bot), (s * L, 0, top)], .012, 'wood', 8)
    box(m, X - .040, X + .040, -.085, -.038, 1.02, 1.16, 'steel', .004); pipe(m, [(X, -.085, 1.09), (X, -.125, 1.09), (X, -.125, .97), (X, -.165, .97)], .006, 'steel', 8, bend=.01); pipe(m, [(X, -.050, 1.16), (X, -.044, top - .035)], .0035, 'steel', 5, caps=False)       # лебідка троса
    edge = [-L, -4, -2, 0, 2, 4, L]; f = Mesh()
    for a, b in zip(edge, edge[1:]):
        u0, u1 = ((a + 4) % 2 / 2, 1.) if a == -L else (0., (b - a) / 2); face(f, [(a, 0, bot), (b, 0, bot), (b, 0, top), (a, 0, top)], (0, -1, 0), [Z.uv('net', *u) for u in ((u0, 0), (u1, 0), (u1, 1), (u0, 1))])
    two_sided(m, f, .0005)
    for z0, z1 in ((top - .07, top), (bot, bot + .05)): box(m, -L, L, -.003, .003, z0, z1, 'rope', .001)                                    # стрічки 7 і 5 см
    for s in (-1, 1): box(m, s * 4.475 - .025, s * 4.475 + .025, -.004, .004, bot, top, 'rope', .001)                                    # бокові стрічки над лініями


def main():
    REG['binrim'] = (0, 966, 940, 68); REG['black'] = (950, 966, 68, 68)
    K = Kit('leisure', REG, 2048, 2048, LONG + ('binrim',)); K.bind(); K.paint('binrim', BLUE, 1.0, .08, 70); K.fill('black', (16, 14, 13), 5); textures(K); K.save()
    K.export('recreation/litter_bin_blue', litter_bin, NEAR); K.export('recreation/barbecue', barbecue, NEAR)
    K.export('recreation/bench_blue_long', bench, NEAR, half=1.8, count=4); K.export('recreation/bench_blue_short', bench, NEAR, half=1.2, count=3)
    K.export('recreation/swing_double', swing, NEAR); K.export('recreation/swing_bench_canopy', canopy_swing, NEAR)
    K.export('recreation/volleyball_net', net, NEAR, header=('GLOBAL_no_blend 0.5',))


if __name__ == '__main__': main()
