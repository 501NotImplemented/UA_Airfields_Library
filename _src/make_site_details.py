"""Дрібні предмети летовища: фідерна будка, сміттєві контейнери, іржаві бочки, газові балони, лавка й курилка, розбита плита, бур'ян у швах.

Форма - за загальними фото таких речей (лише перегляд); контейнер 0,75 м3 (верх 0,93 м, низ 0,70 м, висота 1,1 м), бочка 200 л, балон 40 л і плита ПАГ-14 (6 x 2 x 0,14 м) - за стандартними розмірами.
Припущення: план і розміри фідерної будки (2,6 x 2,2 x 2,5 м), її фарбування в шахівницю, вигляд курилки. Написів немає.
Осі: x праворуч, y вперед, z вгору; лице будки й лавки дивиться на -y. Запуск: python make_site_details.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw

import make_airfield_power as PW
import make_skp11 as Z
from asset_kit import Kit, draw_tufts, face, made, moved, put, sheet, solid, tufts, turn, wall
from make_stand_equipment import box, pipe

LONG = ('steel', 'black', 'wood', 'cylb', 'cylk', 'green', 'rust', 'grey')
K = Kit('site_details', {'brick': (0, 0, 1024, 1024), 'check': (1024, 0, 1024, 1024), 'conc': (0, 1024, 512, 512), 'slab': (512, 1024, 512, 512), 'door': (1024, 1024, 512, 512), 'bin': (1536, 1024, 512, 512), 'binr': (1536, 1536, 512, 512),
                         'drum': (0, 1536, 512, 256), 'drumt': (0, 1792, 256, 256), 'grass': (512, 1536, 512, 256), 'shrub': (512, 1792, 512, 256), 'dark': (256, 1792, 64, 64), 'yellow': (320, 1792, 64, 64), 'sign': (384, 1792, 128, 128), 'lamp': (256, 1856, 64, 64), 'white': (320, 1856, 64, 64),
                         'rubber': (256, 1920, 64, 64), 'sand': (320, 1920, 192, 128), **{k: (1024, 1536 + 64 * i, 512, 64) for i, k in enumerate(LONG)}}, 2048, 2048, LONG, 41)
V = np.array
SQ = ((0, 0), (1, 0), (1, 1), (0, 1))
C4 = ((-1, -1), (1, -1), (1, 1), (-1, 1))


def unit(v): return V(v, float) / np.linalg.norm(v)


# ---------------------------------------------------------------- текстура
def shrub(k, variants=4):
    """кущики бур'яну: стебла з листям і сухими волотями на прозорому тлі"""
    _, _, w, h = K.reg[k]; S = 4; r = K.rng; im = Image.new('RGBA', (w * S, h * S), (84, 94, 50, 0)); d = ImageDraw.Draw(im); cw = w * S / variants
    for v in range(variants):
        for _ in range(11):
            x = cw * (v + r.uniform(.40, .60)); L = h * S * r.uniform(.45, .95); lean = np.clip(r.normal(0, .20), -.36, .36) * cw; dry = r.uniform() < .3; f = r.uniform(.8, 1.15)
            c = tuple(int(q * f) for q in ((142, 126, 82) if dry else (86, 100, 50))); P = [(x + lean * q ** 1.5, h * S - L * q) for q in np.linspace(0, 1, 12)]
            for i in range(11): d.line([P[i], P[i + 1]], fill=(*(int(q * .8) for q in c), 255), width=max(2, int(7 * (1 - i / 14))))
            for i in range(1, 12):
                for s in (-1, 1):
                    if dry and i < 7: continue
                    a = r.uniform(.2, .9); l = (62 if not dry else 22) * r.uniform(.6, 1.3) * (1.2 - i / 16); q = P[i]; e = (q[0] + s * l * math.cos(a), q[1] - l * math.sin(a)); n = (math.sin(a) * l * .26, s * math.cos(a) * l * .26); m = ((q[0] + e[0]) / 2, (q[1] + e[1]) / 2); g = r.uniform(.85, 1.15)
                    d.polygon([q, (m[0] + n[0], m[1] + n[1]), e, (m[0] - n[0], m[1] - n[1])], fill=(*(int(min(255, t * g)) for t in c), 255))
    a = np.asarray(im.resize((w, h), Image.BOX)).astype(float); al = a[..., 3]; K.cut(K.rgb, k)[:] = np.where(al[..., None] > 5, a[..., :3], (84, 94, 50)); K.cut(K.alpha, k)[:] = np.clip(al * 1.7, 0, 255); K.cut(K.gloss, k)[:] = 15


def textures():
    for k in ('brick', 'check'): K.brick(k, (190, 186, 176), (152, 148, 138), 256, .05)
    s = K.cut(K.rgb, 'check'); q = 1024 // 8; y, x = np.mgrid[0:1024, 0:1024]; red = (x // q + y // q) % 2 == 0; lum = s.mean(-1, keepdims=True) / 184; wear = np.clip((K.n('check', 1.6, 2) * .5 + K.n('check', 11, 8) * .8 - 1.55) * 2, 0, 1)[..., None]
    s[:] = s * wear + (1 - wear) * np.where(red[..., None], (158, 52, 42), (206, 203, 194)) * (.35 + .65 * lum)
    for k in ('brick', 'check'): K.blend(k, np.clip(np.linspace(-2.2, .55, 1024)[:, None] + K.n(k, 26) * .16, 0, .5), (96, 90, 74)); K.blend(k, np.clip(K.n(k, 80, 3) * .5 - .62, 0, .35), (86, 82, 74))
    K.concrete('conc', (148, 144, 134), .45, None, 0); K.concrete('slab', (150, 147, 138), .35, None, 0, .10); K.blend('slab', np.clip(K.n('slab', 30) * .25 + .05, 0, .3), (112, 106, 92))
    K.paint('door', (112, 118, 114), 1.5, .13, 75, 0, .35); K.lines('door', (.012, .98), (.012, .98), 2, .7, 1.2)
    yy, xx = np.mgrid[0:512, 0:512] / 512; dg = np.minimum(np.abs(yy - xx), np.abs(yy + xx - 1)); rb = np.clip(1.4 - dg / .016, 0, 1)
    for k, c, r in (('bin', (52, 98, 62), 1.55), ('binr', (84, 88, 84), .45)):
        K.paint(k, c, r, .12, 70, 0, .6); K.cut(K.rel, k)[:] += rb * 5; K.cut(K.rgb, k)[:] *= (1 + .10 * rb)[..., None]; K.blend(k, np.clip(np.linspace(-1.6, .7, 512)[:, None] + K.n(k, 20) * .2, 0, .5), (92, 70, 50))
    K.paint('drum', (96, 74, 58), .25, .10, 45, 0, .6); K.paint('drumt', (92, 72, 58), .25, .14, 40, 0)
    K.fill('dark', (15, 15, 14), 12); K.fill('yellow', (206, 168, 40), 90, 0, .03, .05); K.fill('lamp', (228, 224, 208), 200); K.fill('white', (212, 210, 202), 90, 0, .03, .05); K.fill('rubber', (36, 35, 33), 25); K.fill('sand', (176, 158, 120), 8, 0, .09, .06)
    for k, c, r, me in (('steel', (112, 112, 108), 1.5, 90), ('black', (34, 34, 33), 2.4, 0), ('cylb', (74, 134, 172), 1.5, 0), ('cylk', (36, 36, 37), 1.6, 0), ('green', (62, 92, 64), 1.5, 0), ('rust', (106, 64, 42), .6, 30), ('grey', (128, 132, 128), 1.7, 0)): K.paint(k, c, r, .12, 70, me)
    K.wood('wood', (146, 118, 80), 1, 'x', 30); K.fill('sign', (222, 182, 34), 110)
    def tri(d, w, h): d.polygon([(w * .5, h * .07), (w * .96, h * .92), (w * .04, h * .92)], outline=(22, 22, 22), width=6); d.polygon([(w * x, h * y) for x, y in ((.55, .26), (.36, .60), (.49, .60), (.42, .86), (.66, .50), (.52, .50), (.62, .30))], fill=(22, 22, 22))
    K.draw('sign', tri); draw_tufts(K, 'grass'); shrub('shrub'); K.save()


# ---------------------------------------------------------------- фідерна будка
def booth(m, reg='check'):
    X, Y, H, HB = 1.30, 1.10, 2.50, 2.28; t = (4., 4.); lo = Z.LOW; dx0, dx1, dz = -.80, .50, 2.06
    def top(y): return HB + (H - HB) * (Y - y) / (2 * Y)                                     # дах похилий назад
    solid(m, -X - .10, X + .10, -Y - .10, Y + .10, -.40, .14, 'conc', (2.6, 2.6))
    wall(m, (-X, -Y, .14), (1, 0, 0), 2 * X, H - .14, reg, t, holes=[(dx0 + X, dx1 + X, 0, dz - .14)], off=(0, .14)); wall(m, (X, Y, .14), (-1, 0, 0), 2 * X, HB - .14, reg, t, off=(.5, .14))
    wall(m, (X, -Y, .14), (0, 1, 0), 2 * Y, H - .14, reg, t, off=(.5, .14), top=lambda u: top(u - Y) - .14); wall(m, (-X, Y, .14), (0, -1, 0), 2 * Y, H - .14, reg, t, off=(0, .14), top=lambda u: top(Y - u) - .14)
    wall(m, (dx0, -Y, .14), (0, 1, 0), .10, dz - .14, reg, t, off=(0, .14)); wall(m, (dx1, -Y + .10, .14), (0, -1, 0), .10, dz - .14, reg, t, off=(0, .14))      # укоси отвору
    face(m, [(dx0, -Y, dz), (dx1, -Y, dz), (dx1, -Y + .10, dz), (dx0, -Y + .10, dz)], (0, 0, -1), [Z.uv('conc', *u) for u in ((0, 0), (.5, 0), (.5, .05), (0, .05))])
    c = (dx0 + dx1) / 2
    for a, b, h in ((dx0, c, -1), (c, dx1, 1)): PW.leaf(m, a + .008, b - .008, .16, dz - .02, -Y + .09, 'door', 'grey', h); PW.louvre(m, a + .14, b - .14, 1.62, 1.90, -Y + .060, 'grey', 7)
    if not lo: pipe(m, [(c + .07, -Y + .06, 1.10), (c + .07, -Y + .015, 1.10), (c + .07, -Y + .015, 1.26), (c + .07, -Y + .06, 1.26)], .009, 'steel', 8, bend=.015); box(m, c - .05, c + .05, -Y + .035, -Y + .06, .98, 1.02, 'steel', .004); turn(m, [(.028, 0), (.028, .02), (.02, .03), (0, .03)], 'steel', (c, -Y + .035, 1.0), (0, -1, 0), 14)
    PW.bolt(m, c - .32, -Y + .054, 1.28, .17)
    ov, th = .16, .13; P = [(p * (X + ov), q * (Y + ov)) for p, q in C4]; s = unit([0, (H - HB) / (2 * Y), 1]); zr = lambda y: top(y) - .005                        # плита даху
    face(m, [(x, y, zr(y) + th) for x, y in P], s, [Z.uv('conc', *u) for u in ((0, 0), (1, 0), (1, .86), (0, .86))]); face(m, [(x, y, zr(y)) for x, y in P[::-1]], -s, [Z.uv('conc', *u) for u in ((0, .86), (1, .86), (1, 0), (0, 0))])
    for (a, b), (p, q) in zip(P, P[1:] + P[:1]): n = unit([q - b, a - p, 0]); L = math.hypot(p - a, q - b) / 2.95; face(m, [(a, b, zr(b)), (p, q, zr(q)), (p, q, zr(q) + th), (a, b, zr(b) + th)], n, [Z.uv('conc', *u) for u in ((0, .5), (L, .5), (L, .54), (0, .54))])
    for x in (-.62, 0, .62): box(m, x - .13, x + .13, Y - .004, Y + .012, 1.80, 1.94, 'dark', .003)                                                     # продухи ззаду
    for y in (.23, .35, .47):                                                                # кабельні труби до щитка на боковій стіні
        pipe(m, [(X + .030, y, .10), (X + .030, y, 1.30)], .030, 'steel', 10)
        if not lo: [box(m, X - .002, X + .085, y - .045, y + .045, z - .015, z + .015, 'rust', .003) for z in (.45, 1.05)]
    box(m, X - .002, X + .16, .13, .57, 1.28, 1.80, 'grey', .012)
    if lo: return
    box(m, X + .158, X + .166, .16, .54, 1.31, 1.77, 'grey', .003); turn(m, [(.018, 0), (.018, .02), (0, .022)], 'black', (X + .164, .20, 1.55), (1, 0, 0), 12)
    x = -1.06; pipe(m, [(x, -Y, 2.18), (x, -Y - .13, 2.18), (x, -Y - .13, 2.12)], .012, 'black', 8, bend=.03); turn(m, [(.07, -.15), (.085, -.10), (.085, -.02), (.05, 0), (.03, .03), (0, .03)], 'black', (x, -Y - .13, 2.11), n=20); turn(m, [(0, -.17), (.05, -.16), (.066, -.12), (.066, -.10)], 'lamp', (x, -Y - .13, 2.11), n=16)
    pipe(m, [(-X - .009, Y - .25, .10), (-X - .009, Y - .25, .50), (-X + .02, Y - .25, .52)], .010, 'rust', 6)                                           # заземлення


# ---------------------------------------------------------------- сміття
ZB, ZH = .165, 1.25


def lump(m, at, r, seed, reg='black'):
    """мішок зі сміттям: стягнутий угорі, зім'ятий"""
    def f(p): return 1 + .10 * math.sin(7 * p[0] / r + seed) * math.cos(5 * p[1] / r - seed) + .06 * math.sin(11 * p[2] / r + 2 * seed)
    t = made(turn, [(0, -.62 * r), (.6 * r, -.55 * r), (.95 * r, -.2 * r), (.95 * r, .2 * r), (.62 * r, .58 * r), (.18 * r, .80 * r), (.12 * r, .9 * r), (.22 * r, 1.05 * r)], reg, n=18); m.tris += [tuple((V(p) * f(p) + at, n, u) for p, n, u in q) for q in t.tris]


def hoop(m, k, e, z0, z1, reg):
    """прямокутний пояс навколо контейнера: півширина k, товщина e"""
    for s in (-1, 1): box(m, -k - e, k + e, s * k - e, s * k + e, z0, z1, reg, .003); box(m, s * k - e, s * k + e, -k + e, k - e, z0, z1, reg, .003)


def container(m, reg='bin', long='green', lid=True):
    """контейнер 0,75 м3: зрізана піраміда з кутником по краю, коліщата, цапфи для захвата"""
    a, b, t = .35, .465, .005; H = ZH - ZB; sl = (b - a) / H; lo = Z.LOW
    for i in range(4):
        (p, q), (u, v) = C4[i], C4[(i + 1) % 4]; n = unit([(p + u) / 2, (q + v) / 2, -sl]); g, w = a - t, b - t
        face(m, [(p * a, q * a, ZB), (u * a, v * a, ZB), (u * b, v * b, ZH), (p * b, q * b, ZH)], n, [Z.uv(reg, *e) for e in ((.12, .01), (.88, .01), (.99, .99), (.01, .99))])
        face(m, [(u * g, v * g, ZB + .01), (p * g, q * g, ZB + .01), (p * w, q * w, ZH), (u * w, v * w, ZH)], -n, [Z.uv(reg, *e) for e in ((.88, .01), (.12, .01), (.01, .99), (.99, .99))])
    hoop(m, b + .008, .016, ZH - .035, ZH + .006, long)
    if not lo: hoop(m, (a + b) / 2 + .006, .012, (ZB + ZH) / 2 - .018, (ZB + ZH) / 2 + .018, long)
    for s, k in ((-1, ZB), (1, ZB + .01)): face(m, [(p * a, q * a, k) for p, q in C4], (0, 0, s), [Z.uv(reg, *e) for e in SQ])
    for s in (-1, 1):
        turn(m, [(.022, 0), (.022, .07), (.034, .07), (.034, .082), (0, .082)], 'steel', (s * (b + .020), 0, ZH - .13), (s, 0, 0), 14)
        box(m, *sorted((s * (b - .030), s * (b + .022))), -.06, .06, ZH - .20, ZH - .036, long, .004)
        if not lo: pipe(m, [(s * .20, -b + .03, ZH - .15), (s * .20, -b - .06, ZH - .15), (s * .20, -b - .06, ZH - .26), (s * .20, -b + .05, ZH - .26)], .009, 'steel', 8, bend=.02)
        for q in (-1, 1):
            x, y = s * .27, q * .27; turn(m, [(.030, -.019), (.062, -.019), (.066, -.012), (.066, .012), (.062, .019), (.030, .019)], 'rubber', (x, y, .066), (1, 0, 0), 22); turn(m, [(0, -.025), (.034, -.025), (.034, .025), (0, .025)], 'steel', (x, y, .066), (1, 0, 0), 16)
            box(m, x - .045, x + .045, y - .045, y + .045, .146, ZB + .001, 'steel', .003)
            [box(m, *sorted((x + o * .024, x + o * .029)), y - .018, y + .022, .055, .15, 'steel', .001) for o in (-1, 1)]
    if not lo:                                                                               # мішки всередині
        k = (a + sl * H * .62) * .985; face(m, [(p * k, q * k, ZB + H * .62) for p, q in C4], (0, 0, 1), [Z.uv('dark', *e) for e in SQ])
        for at, r, k in (((-.17, -.14, .98), .23, 1), ((.17, .13, .95), .25, 3), ((.18, -.18, .90), .19, 5), ((-.16, .2, .90), .19, 2)): lump(m, at, r, k, 'black' if k != 3 else 'grey')
    if lid:                                                                                  # кришка відкинута назад
        o = V([0, b + .043, ZH + .01]); d = unit([0, .30, -.95]); e = V([1., 0, 0]); n = unit(np.cross(e, d)); w, L = b + .02, .92; n = n if n[1] > 0 else -n
        sheet(m, [o + e * w + d * L, o - e * w + d * L, o - e * w, o + e * w], n, reg, .006)
        for x in (-.28, .28): pipe(m, [tuple(o + e * (x - .05)), tuple(o + e * (x + .05))], .020, 'steel', 8)
        for x in (-.28, .28): box(m, x - .03, x + .03, b + .014, b + .045, ZH - .03, ZH + .022, long, .003)                   # вушка петель
        for x in (-w + .02, w - .02): pipe(m, [tuple(o + e * x + d * .02 + n * .012), tuple(o + e * x + d * (L - .02) + n * .012)], .011, long, 6)


def yard(m):
    """майданчик на два контейнери: бетонна плита й огорожа з профлиста з трьох боків"""
    solid(m, -1.75, 1.75, -1.15, 1.15, -.30, .09, 'conc', (3.6, 3.6)); lo = Z.LOW
    for x, y, r, l, d, yaw in ((-.72, .02, 'bin', 'green', True, .06), (.66, -.06, 'binr', 'rust', False, -.10)): put(m, container, r, l, d, at=(x, y, .09), yaw=yaw)
    for a, b in (((-1.68, -1.0), (-1.68, 1.08)), ((-1.68, 1.08), (1.68, 1.08)), ((1.68, 1.08), (1.68, -1.0))):
        a, b = V([*a, 0.]), V([*b, 0.]); L = np.linalg.norm(b - a); d = (b - a) / L; n = V([d[1], -d[0], 0]); k = 6 if lo else round(L / .05); q = np.arange(k + 1) / k * L; z0, z1 = .20, 1.62      # хвиля профлиста геометрією
        for i in range(k):
            o = [0 if lo else (.018 if j % 4 in (1, 2) else 0) for j in (i, i + 1)]; P = [a + d * q[i] + n * o[0], a + d * q[i + 1] + n * o[1]]; f = unit(np.cross(P[1] - P[0], (0, 0, 1))); u = [.03 + .94 * q[i] / L, .03 + .94 * q[i + 1] / L]
            sheet(m, [P[j] + (0, 0, (z0, z1)[v]) for j, v in SQ], f, 'door', .002, [(u[j], .03 + .94 * v) for j, v in SQ])
        for t in (0, .5, 1) if L > 2.5 else (0,) if a[1] < 0 else (1,): p = a + d * L * t - n * .035; box(m, p[0] - .03, p[0] + .03, p[1] - .03, p[1] + .03, .05, 1.66, 'steel', .006)
        for z in (.45, 1.35): pipe(m, [tuple(a - n * .018 + (0, 0, z)), tuple(b - n * .018 + (0, 0, z))], .016, 'steel', 6)


# ---------------------------------------------------------------- бочки й балони
def drum(m, seed=0, top=True):
    """бочка 200 л: два обручі, зафальцьовані краї, вм'ятини; top=False - без верхнього дна"""
    r, h = .286, .86; prof = [(.278, .0), (.293, .002), (.293, .016), (r, .022)]
    for z in (.295, .575): prof += [(r, z - .022), (r + .007, z - .011), (r + .009, z), (r + .007, z + .011), (r, z + .022)]
    prof += [(r, h - .022), (.293, h - .016), (.293, h - .002), (.278, h)]; prof = sorted(prof + [(r, z) for z in (.09, .17, .23, .37, .44, .51, .64, .70, .77)], key=lambda q: q[1]) if not Z.LOW else prof; t = made(turn, prof, 'drum', n=40); D = [(seed * 2.1, .44, .030, .13), (seed * 2.1 + 2.4, .70, .022, .10), (seed * 1.3 + 4.2, .17, .020, .10)]
    if not (top and Z.LOW): turn(t, [(.278, h)] + [(.276, z) for z in ((h - .03, .77, .70, .64, .575, .51, .44, .37, .295, .23, .17, .09, .014) if not Z.LOW else (h - .03, .014))], 'drum', n=40)
    def dent(p):
        a = math.atan2(p[1], p[0]); q = math.hypot(p[0], p[1]); k = sum(s * math.exp(-(((a - b + math.pi) % (2 * math.pi) - math.pi) * r) ** 2 / w / w - (p[2] - z) ** 2 / w / w) for b, z, s, w in D); return V([p[0] * (q - k) / q, p[1] * (q - k) / q, p[2]]) if q > .2 else V(p)
    m.tris += [tuple((dent(p), n, u) for p, n, u in q) for q in t.tris]
    for z, s in ((.010, -1), (.014, 1)) + (((h - .012, 1),) if top else ()): P = [(.279 * math.cos(a), .279 * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, 12 if Z.LOW else 40, endpoint=False)]; face(m, P, (0, 0, s), [Z.uv('drumt', .5 + .49 * p[0] / .279, .5 + .49 * p[1] / .279) for p in P])
    if top and not Z.LOW:
        for x, y, q in ((.19, 0, .036), (-.19, .05, .020)): turn(m, [(q + .008, 0), (q + .008, .008), (q, .010), (q, .016), (0, .016)], 'rust', (x, y, h - .013), n=16)


def lying(m, yaw, at, seed, top=True): put(m, drum, seed, top, at=(at[0], at[1], .290), yaw=yaw, pitch=math.pi / 2)


def drums(m):
    for x, y, s, t in ((0, 0, 1, True), (.62, .10, 2, True), (.28, .62, 3, False)): put(m, drum, s, t, at=(x, y, 0), yaw=s)
    lying(m, .5, (-.86, 1.22), 4); lying(m, -.9, (1.58, 1.46), 5, False)
    if not Z.LOW: tufts(m, [(-.35, -.10, 0), (.98, .45, 0), (.22, 1.05, 0), (-.9, .1, 0), (.62, -.28, 0), (-.28, .45, 0)], 'grass', .42, np.random.default_rng(5))


def cylinder(m, reg='cylb', band=None, cap=True):
    """балон 40 л: днище з башмаком, плече, ковпак або вентиль"""
    r = .1095; turn(m, [(0, .04), (.06, .03), (.095, .035), (r, .065), (r, 1.20), (.105, 1.25), (.088, 1.30), (.060, 1.335), (.040, 1.35), (.034, 1.36), (.034, 1.385), (0, 1.386)], reg, n=28); box(m, -.105, .105, -.105, .105, 0, .06, 'black', .012)
    if band: turn(m, [(r + .001, 1.10), (r + .001, 1.15)], band, n=28)
    if cap: turn(m, [(.040, 1.375), (.044, 1.38), (.044, 1.47), (.036, 1.51), (.018, 1.53), (0, 1.53)], reg, n=20)
    elif not Z.LOW: turn(m, [(.020, 1.38), (.020, 1.45), (.012, 1.455), (.012, 1.475), (.030, 1.478), (.030, 1.495), (0, 1.50)], 'steel', n=16); turn(m, [(.013, .015), (.013, .05), (.010, .055), (0, .055)], 'steel', (0, 0, 1.42), (0, -1, 0), 12)


def rack(m):
    """стійка на шість балонів під козирком: сині й чорні з жовтою смугою, ланцюг"""
    W, Y = .84, .22; box(m, -W - .03, W + .03, -Y, Y + .04, .03, .055, 'steel', .004)
    for x in (-W, 0, W): box(m, x - .02, x + .02, Y - .01, Y + .03, .03, 1.80, 'steel', .004); box(m, x - .025, x + .025, -Y + .01, Y + .03, 0, .035, 'steel', .004); pipe(m, [(x, Y + .01, 1.50), (x, -Y - .10, 1.872)], .012, 'steel', 8); pipe(m, [(x, Y + .01, 1.79), (x, -Y - .20, 1.888)], .012, 'steel', 8)
    for z in (.42, 1.05): box(m, -W, W, Y - .022, Y - .002, z - .02, z + .02, 'steel', .003)
    for k in range(6): put(m, cylinder, *(('cylb', None, k != 1) if k < 3 else ('cylk', 'yellow', k != 4)), at=(-.70 + .28 * k, .075, .055), yaw=.1 * (k % 2))
    if not Z.LOW:                                                                            # ланцюг провисає між гаками
        P = [V([x, -.055, .96 - .05 * math.cos(x / W * math.pi / 2) - .006 * math.cos(x * 22)]) for x in np.linspace(-W + .02, W - .02, 67)]
        for i, (a, b) in enumerate(zip(P, P[1:])): d = unit(b - a); n = V([0, 1., 0]) if i % 2 else unit(np.cross(d, (0, 1, 0))); c, l = (a + b) / 2, np.linalg.norm(b - a) * .72; pipe(m, [tuple(c + d * l * math.cos(t) * .95 + n * .0095 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)], .0032, 'steel', 5, bend=0, caps=False)
        for s in (-1, 1): pipe(m, [(s * (W - .01), Y, .96), (s * (W - .01), -.055, .96)], .009, 'steel', 8)
    xs = np.linspace(-W - .12, W + .12, 7 if Z.LOW else 57)                                  # козирок із хвилястого листа
    for i, (a, b) in enumerate(zip(xs, xs[1:])):
        h = [.016 * (j % 2) for j in (i, i + 1)]; p = [V([a, -Y - .24, 1.895 + h[0]]), V([b, -Y - .24, 1.895 + h[1]]), V([b, Y + .12, 1.80 + h[1]]), V([a, Y + .12, 1.80 + h[0]])]; u = [(x + W + .12) / (2 * W + .24) for x in (a, b)]; sheet(m, p, unit(np.cross(p[1] - p[0], p[3] - p[0])), 'door', .003, ((u[0], .05), (u[1], .05), (u[1], .4), (u[0], .4)))


# ---------------------------------------------------------------- лавка й курилка
def bench(m, back=True, L=1.8):
    """залізобетонні ніжки, бруси на болтах"""
    pts = [(-.20, 0), (.20, 0), (.16, .12), (.10, .30), (.21, .36), (.21, .42), (-.21, .42), (-.21, .36), (-.10, .30), (-.16, .12)]
    for s in (-1, 1):
        x = s * (L / 2 - .28)
        for e in (-1, 1):
            for I in ((0, 1, 2, 9), (9, 2, 3, 8), (8, 3, 4, 7), (7, 4, 5, 6)): q = [pts[i] for i in I][::e]; face(m, [(x + e * .045, y, z) for y, z in q], (e, 0, 0), [Z.uv('conc', .5 + y, z + .1) for y, z in q])
        for (a, b), (c, d) in zip(pts, pts[1:] + pts[:1]): face(m, [(x - .045, a, b), (x + .045, a, b), (x + .045, c, d), (x - .045, c, d)], unit([0, d - b, a - c]), [Z.uv('conc', *u) for u in ((.2, .2), (.29, .2), (.29, .4), (.2, .4))])
        if back: pipe(m, [(x, .17, .40), (x, .245, .46), (x, .34, .86)], .020, 'black', 10, bend=.05)
    for y in (-.165, -.055, .055, .165):
        box(m, -L / 2, L / 2, y - .046, y + .046, .42, .462, 'wood', .006)
        if not Z.LOW: [turn(m, [(.011, 0), (.009, .005), (0, .007)], 'steel', (s * (L / 2 - .28), y, .462), n=10) for s in (-1, 1)]
    if back:
        for z in (.60, .75): put(m, box, -L / 2, L / 2, -.018, .018, -.052, .052, 'wood', .006, at=(0, .245 + (z - .46) * .2375 - .037, z), pitch=-.233)


def smoking(m):
    """курилка: три лавки, бочка з піском на утрамбованій землі, обкладена бордюром"""
    for x, y, a in ((0, 1.35, 0), (-1.35, 0, math.pi / 2), (1.35, 0, -math.pi / 2)): put(m, bench, at=(x, y, .03), yaw=a)
    P = [V([x, y, .03]) for x, y in ((-1.95, -1.25), (1.95, -1.25), (1.95, 1.95), (-1.95, 1.95))]; face(m, P, (0, 0, 1), [Z.uv('sand', *u) for u in SQ])
    for a, b in zip(P, P[1:] + P[:1]):
        n = round(np.linalg.norm(b - a) / 1.0); d = (b - a) / n
        for i in range(n): p, q = a + d * (i + .01), a + d * (i + .99); lo, hi = np.minimum(p, q), np.maximum(p, q); solid(m, lo[0] - .04, hi[0] + .04, lo[1] - .04, hi[1] + .04, -.15, .09 + .006 * (i % 2), 'conc', (2., 2.))
    t = made(turn, [(.286, -.02), (.286, .24), (.295, .25), (.286, .26), (.286, .36), (.293, .365), (.293, .38), (.280, .382), (.279, .30)], 'drum', n=36); m.tris += moved(t, 0, 0, .03).tris; n = 12 if Z.LOW else 36
    c, R = V([0, 0, .390]), [V([.279 * math.cos(a), .279 * math.sin(a), .350]) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    for i in range(n): Z.add_tri(m, (c, R[i], R[(i + 1) % n]), [V([0, 0, 1.])] * 3, [Z.uv('sand', .5 + .45 * p[0] / .28, .5 + .45 * p[1] / .28) for p in (c, R[i], R[(i + 1) % n])])
    r = np.random.default_rng(8)
    for _ in range(0 if Z.LOW else 16): a, q = r.uniform(0, 6.28), r.uniform(.04, .24); p = V([q * math.cos(a), q * math.sin(a), .390 - .143 * q]); d = unit([*r.normal(0, 1, 2), r.uniform(.1, 1.2)]); pipe(m, [tuple(p - d * .004), tuple(p + d * .022)], .004, 'white', 6)


# ---------------------------------------------------------------- покинуте покриття
def warp(p): x, y = p; return V([x + .030 * math.sin(9 * y + 1.3 * x) + .014 * math.sin(31 * y + 5 * x + 1), y + .034 * math.sin(8 * x + 2.1 * y) + .015 * math.sin(27 * x - 6 * y)])


def split(P, r, k):
    """опуклий многокутник ріжеться навпіл поперек довгої осі, поки не стане k шматків"""
    L = [P]
    while len(L) < k:
        area = [abs(sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(p, p[1:] + p[:1]))) / 2 for p in L]; p = L.pop(int(np.argmax(area))); Q = V(p); c = Q.mean(0) + r.normal(0, .12, 2); n = np.linalg.eigh(np.cov(Q.T))[1][:, 1]; a = r.normal(0, .42); n = V([n[0] * math.cos(a) - n[1] * math.sin(a), n[0] * math.sin(a) + n[1] * math.cos(a)]); A, B = [], []
        for u, v in zip(p, p[1:] + p[:1]):
            s, t = np.dot(V(u) - c, n), np.dot(V(v) - c, n); (A if s >= 0 else B).append(tuple(u))
            if s * t < 0: x = tuple(V(u) + (V(v) - V(u)) * s / (s - t)); A.append(x); B.append(x)
        L += [A, B]
    return L


def piece(m, P, X, Y, h, tilt, at, gap=.016, jag=1.):
    """уламок плити: рвані краї, сколота кромка, нахил tilt навколо власного центра"""
    c = V(P).mean(0); ring = []; st = .6 if Z.LOW else .09
    for a, b in zip(P, P[1:] + P[:1]): a, b = V(a), V(b); k = max(1, round(np.linalg.norm(b - a) / st)); ring += [a + (b - a) * i / k for i in range(k)]
    def shape(p): e = min(X - abs(p[0]), Y - abs(p[1])); q = p + (warp(p) - p) * min(1, max(0, e) / .10) * jag; return ins(q, gap)
    def ins(p, d): return p - (p - c) / np.linalg.norm(p - c) * d
    def T(p, z): return V([p[0] + at[0], p[1] + at[1], at[2] + z + tilt[0] * (p[0] - c[0]) + tilt[1] * (p[1] - c[1])])
    def uv(p): return Z.uv('slab', .5 + .46 * p[0] / min(X, 1.5), .5 + .46 * p[1] / min(Y, 3.))
    Q = [shape(p) for p in ring]; n = len(Q); up = unit([-tilt[0], -tilt[1], 1]); A = [T(ins(p, .016), h) for p in Q]; B = [T(p, h - .014) for p in Q]; D = [T(ins(p, .02), 0) for p in Q]; o = T(c, h)
    for i in range(n):
        j = (i + 1) % n; e = unit([Q[j][1] - Q[i][1], Q[i][0] - Q[j][0], 0]); U = lambda v0, v1: [Z.uv('conc', (i % 8 + a) / 8, v) for a, v in ((0, v0), (1, v0), (1, v1), (0, v1))]
        Z.add_tri(m, (o, A[i], A[j]), [up] * 3, (uv(c), uv(Q[i]), uv(Q[j]))); face(m, [B[i], B[j], A[j], A[i]], unit(e + up), U(.40, .42)); face(m, [D[i], D[j], B[j], B[i]], e, U(.25, .40))
    if at[2] > 0: [Z.add_tri(m, (T(c, 0), D[(i + 1) % n], D[i]), [-up] * 3, (uv(c), uv(Q[(i + 1) % n]), uv(Q[i]))) for i in range(n)]        # низ видно лише в купі


def broken(m):
    """плита ПАГ-14, розбита на місці: шматки осіли, арматура, трава в тріщинах"""
    r = np.random.default_rng(12); L = split([(-1., -3.), (1., -3.), (1., 3.), (-1., 3.)], r, 17)
    for k, p in enumerate(L):
        c = V(p).mean(0); d = abs(c[1] + .6)                                                 # найбільше зруйнована середина, один шматок випав
        if k != 9: piece(m, p, 1., 3., .14, r.normal(0, .085, 2) * max(.25, 1.1 - .45 * d), (*(r.normal(0, .025, 2)), -.10 + r.uniform(-.035, .045)))
    if Z.LOW: return
    C = [V(a) + (V(b) - V(a)) * t for p in L for a, b in zip(p, p[1:] + p[:1]) for t in (.25, .6, .9) if min(1 - abs((a[0] + b[0]) / 2), 3 - abs((a[1] + b[1]) / 2)) > .05]; r.shuffle(C)
    tufts(m, [(*warp(p), .02) for p in C[:26]], 'grass', .26, r); tufts(m, [(*warp(p), .0) for p in C[26:31]], 'shrub', .48, r)
    for p, a in zip(C[31:37], r.uniform(0, 6.28, 6)): d = V([math.cos(a), math.sin(a), 0]); q = V([*warp(p), .0]); pipe(m, [tuple(q), tuple(q + d * .05 + (0, 0, .09)), tuple(q + d * .20 + (0, 0, .15)), tuple(q + d * .30 + (0, 0, .11))], .006, 'rust', 6, bend=.04)


def rubble(m):
    """купа уламків плит із торчащою арматурою"""
    r = np.random.default_rng(4); L = split([(-1.5, -1.5), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5)], r, 27); L = [L[i] for i in r.permutation(len(L))]
    g = np.linspace(-2.2, 2.2, 89); gx, gy = np.meshgrid(g, g); top = np.zeros_like(gx)                       # карта висот купи: кожен уламок лягає на нижні
    for k, p in enumerate(L):
        c, best = V(p).mean(0), None; ang = r.uniform(0, 6.28); cs, sn = math.cos(ang), math.sin(ang); p = [tuple(V([cs * (x - c[0]) - sn * (y - c[1]), sn * (x - c[0]) + cs * (y - c[1])])) for x, y in p]
        for _ in range(24):                                                                  # з кількох місць береться найнижче
            at = r.normal(0, .62, 2); at *= min(1, 1.25 / np.linalg.norm(at)); q = V(p) + at; A = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(q, np.roll(q, -1, 0))); on = np.ones_like(top, bool)
            for a, b in zip(q, np.roll(q, -1, 0)): on &= ((b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0])) * np.sign(A) >= .03 * math.hypot(*(b - a))
            x, y, h = (gx - at[0])[on], (gy - at[1])[on], top[on]; tilt = np.linalg.lstsq(np.c_[x, y, np.ones_like(x)], h, rcond=None)[0][:2] if len(x) > 3 else np.zeros(2); tilt *= min(1, .55 / (np.linalg.norm(tilt) + 1e-6))      # нахил за схилом під уламком
            s = (h - x * tilt[0] - y * tilt[1]).max() + .16 * np.linalg.norm(at)
            if best is None or s < best[0]: best = s, at, tilt, on
        _, at, tilt, on = best; tilt = tilt + r.normal(0, .07, 2); pl = tilt[0] * (gx - at[0]) + tilt[1] * (gy - at[1]); z = (top - pl)[on].max() - .06; top[on] = np.maximum(top, pl + z + .14)[on]; piece(m, p, 9., 9., .14, tilt, (*at, z), .012, 0.)
    if Z.LOW: return
    for _ in range(9): a, q = r.uniform(0, 6.28), r.uniform(.3, 1.0); p = V([q * math.cos(a), q * math.sin(a), top[np.abs(g - q * math.sin(a)).argmin(), np.abs(g - q * math.cos(a)).argmin()] - .07]); d = unit([math.cos(a), math.sin(a), r.uniform(.1, .6)]); w = r.normal(0, .10, 3); pipe(m, [tuple(p - d * .2), tuple(p + d * .25), tuple(p + d * .50 + w), tuple(p + d * .62 + w * 2)], .006, 'rust', 6, bend=.08)
    tufts(m, [(1.5 * math.cos(a) * f, 1.5 * math.sin(a) * f, 0) for a, f in zip(r.uniform(0, 6.28, 22), r.uniform(.85, 1.15, 22))], 'grass', .45, r); tufts(m, [(1.45 * math.cos(a), 1.45 * math.sin(a), 0) for a in (.6, 2.2, 3.9, 5.2)], 'shrub', .8, r)


def weeds(m, n=34, L=6., big=5):
    """смуга бур'яну вздовж шва плит: уздовж y від -L/2 до L/2"""
    r = np.random.default_rng(int(L * 10) + n); k = 2 if Z.LOW else 1; y = np.sort(r.uniform(-L / 2, L / 2, n))[::k]; tufts(m, [(r.normal(0, .035), b, 0) for b in y], 'grass', .24 * k ** .5, r); tufts(m, [(r.normal(0, .04), b, 0) for b in r.uniform(-L / 2, L / 2, big)], 'shrub', .42, r)


def clump(m):
    """чагарник на перетині швів"""
    r = np.random.default_rng(9); tufts(m, [(*p, 0) for p in r.normal(0, .20, (9, 2))], 'shrub', 1.0, r); tufts(m, [(*p, 0) for p in r.normal(0, .42, (6 if Z.LOW else 16, 2))], 'grass', .42, r)


def main():
    textures(); X, G, near, low = K.export, 'ground_equipment/', ((False, 0, 120), (True, 120, 600)), ((False, 0, 70), (True, 70, 500)); cut = ('GLOBAL_no_blend\t0.5',)
    X('power/feeder_booth_checker', booth); X('power/feeder_booth_brick', lambda m: booth(m, 'brick'))
    X(G + 'waste_container_green', container, lods=near); X(G + 'waste_container_rusty', lambda m: container(m, 'binr', 'rust', False), lods=near); X(G + 'waste_yard', yard)
    X(G + 'drum_rusty', lambda m: drum(m, 1), lods=near); X(G + 'drum_rusty_lying', lambda m: lying(m, 0, (0, .43), 2, False), lods=near); X(G + 'drums_rusty_5', drums, lods=near, header=cut); X(G + 'gas_cylinder_rack', rack, lods=near)
    X('recreation/bench_concrete', bench, lods=near); X('recreation/smoking_area', smoking)
    X('pavement/slab_broken_6x2m', broken, header=cut); X('pavement/slab_rubble', rubble, header=cut); X('pavement/joint_weeds_6m', weeds, lods=low, header=cut); X('pavement/joint_weeds_2m', lambda m: weeds(m, 12, 2., 2), lods=low, header=cut); X('pavement/joint_shrub', clump, lods=low, header=cut)


if __name__ == '__main__': main()
