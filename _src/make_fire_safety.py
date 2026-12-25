"""Протипожежний набір: щит з інструментом, ящики й бункери з піском (fire_safety/*).

Замінює старі моделі на 48-420 трикутників; імена, габарити, точка прив'язки й лице на південь збережено, тож розставлені об'єкти не зсуваються.
Форми ті самі (зроблені свого часу за фото з аеродромів), інструмент щита - звичайний набір: лопата, багор, лом, сокира, конусне відро, два вогнегасники.
Осі: x схід, y північ, z вгору. Запуск: python make_fire_safety.py [тека виводу]"""
import math

import numpy as np
from PIL import ImageFont

from asset_kit import Kit, Z, face, poly, put, solid, turn, wall
from make_stand_equipment import box, pipe

REG = {'board': (0, 0, 1024, 784), 'plate': (1024, 0, 1024, 560), 'front': (0, 784, 1024, 624), 'back': (1024, 560, 1024, 640), 'sand': (1024, 1200, 512, 512), 'ext': (1536, 1200, 512, 256),
       'rope': (1536, 1456, 256, 256), 'red': (0, 1408, 1024, 64), 'rust': (0, 1472, 1024, 64), 'wood': (0, 1536, 1024, 64), 'steel': (0, 1600, 1024, 64), 'dark': (0, 1664, 1024, 64), 'white': (0, 1728, 1024, 64),
       'zinc': (0, 1792, 512, 128), 'inner': (512, 1792, 512, 128)}
RED = (158, 34, 26)


def textures(K):
    f = lambda s, w=650: (lambda q: (q.set_variation_by_axes([w, 90]), q)[1])(ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf', s)); W = (226, 222, 210)
    for k in ('board', 'plate', 'front'):
        K.paint(k, RED, 1.75, -.14, 70, 0, .10); _, _, w, h = REG[k]; v = np.linspace(0, 1, h)[:, None]
        K.blend(k, np.clip(K.n(k, 90) * .12 + .10, 0, .25), (186, 84, 62))                  # вицвіла фарба
        K.blend(k, np.clip((v - .78) * 3 + K.n(k, 12) * .18 - .1, 0, .8), (112, 90, 70))       # бруд унизу
    K.lines('board', vs=(.2, .4, .6, .8), w=2, dark=.55, depth=2)                              # щит із п'яти дощок
    def board(d, w, h):
        d.rectangle([22, 22, w - 23, h - 23], outline=W, width=9); d.text((w / 2, 84), 'ПОЖЕЖНИЙ ЩИТ', font=f(74), fill=W, anchor='mm'); d.text((w / 2, h - 66), '101', font=f(70), fill=W, anchor='mm')
    def front(d, w, h): d.text((w * .5, h * .52), 'ПІСОК', font=f(150), fill=W, anchor='mm')
    a, b = K.cut(K.rgb, 'board').copy(), K.cut(K.rgb, 'front').copy(); K.draw('board', board); K.draw('front', front)
    for k, o in (('board', a), ('front', b)): s = K.cut(K.rgb, k); m = np.clip(K.n(k, 2) * .4 + K.n(k, 12) * .5 - .75, 0, 1)[..., None] * .9; s[:] = s * (1 - m) + o * m     # літери теж пошарпані
    K.wood('back', (122, 72, 52), 5); K.blend('back', np.clip(K.n('back', 30) * .5, 0, .5), (104, 94, 80))
    K.fill('sand', (182, 156, 108), 10, 0, .07, .06); K.blend('sand', np.clip(K.n('sand', 2) - 1.5, 0, 1) * .5, (120, 98, 70)); K.cut(K.rel, 'sand')[:] += K.n('sand', 3) * .8
    K.paint('ext', (190, 24, 20), 2.6, .05, 150)
    def label(d, w, h): d.rectangle([w * .42, h * .25, w * .72, h * .75], fill=(230, 226, 214)); d.rectangle([w * .45, h * .31, w * .52, h * .69], fill=(36, 60, 120)); [d.line([(w * .55, h * (.34 + .07 * i)), (w * .70, h * (.34 + .07 * i))], fill=(70, 70, 70), width=3) for i in range(5)]
    K.draw('ext', label); K.fill('rope', (34, 33, 31), 35)
    K.paint('red', RED, 1.6, -.12, 70); K.paint('rust', (128, 58, 40), 1.1, .12, 40); K.wood('wood', (176, 146, 100)); K.paint('steel', (126, 128, 126), 1.9, .08, 120, 130); K.paint('dark', (52, 53, 54), 2.0, .10, 80, 60); K.paint('white', (222, 218, 206), 1.9, .12, 60)
    K.paint('zinc', (176, 180, 180), 2.4, .08, 120, 120); K.fill('inner', (84, 40, 32), 15); K.blend('inner', np.clip(K.n('inner', 20) * .10 + .2, 0, .4), (96, 78, 60))


# ---------------------------------------------------------------- інструмент (низ у 0, лицем на -y)
def shovel(m, L=.98):
    pipe(m, [(0, 0, .30), (0, 0, L)], .016, 'wood', 10); turn(m, [(.016, .22), (.021, .24), (.019, .40), (.016, .41)], 'dark', (0, 0, 0), n=12)
    S = [(0, 0), (.055, .035), (.085, .10), (.092, .20), (.092, .245), (.02, .262)]; c = lambda x, z: -.012 - .012 * (x / .09) ** 2 + .016 * (z / .26)   # штик
    for q in (-1, 1):
        for (a, za), (b, zb) in zip(S[:-1], S[1:]):
            R = [np.array((s * x, c(x, z) + q * .002, z)) for s, x, z in ((-1, a, za), (1, a, za), (1, b, zb), (-1, b, zb))]; R = [p for i, p in enumerate(R) if i == 0 or np.linalg.norm(p - R[i - 1]) > 1e-6]; nn = np.array((0, q, 0)); g = np.cross(R[1] - R[0], R[2] - R[0]); R = R if np.dot(g, nn) > 0 else R[::-1]; face(m, R, nn, [Z.uv('steel', .3 + p[0], p[2] / .3) for p in R])
    pipe(m, [(-.092, c(.092, .245), .247), (.092, c(.092, .245), .247)], .004, 'dark', 6)


def hook(m, L=1.02): pipe(m, [(0, 0, .0), (0, 0, L - .20)], .014, 'wood', 10); turn(m, [(.015, L - .34), (.020, L - .33), (.017, L - .17), (.010, L - .13)], 'dark', n=10); pipe(m, [(0, 0, L - .15), (0, 0, L)], .008, 'dark', 8); pipe(m, [(0, 0, L - .13), (.055, 0, L - .115), (.085, 0, L - .165)], .007, 'dark', 8, bend=.03)
def crowbar(m, L=.98): pipe(m, [(0, 0, .04), (0, 0, L)], .0125, 'dark', 8); turn(m, [(.003, 0), (.0125, .05)], 'steel', n=8)


def axe(m):
    """сокира лежить уздовж x, лезом донизу"""
    pipe(m, [(-.20, 0, 0), (-.05, 0, .008), (.14, 0, 0)], .014, 'wood', 8, bend=.08); P = [(.11, .032), (.175, .032), (.185, -.03), (.215, -.115), (.09, -.115), (.115, -.03)]
    for q in (-1, 1): face(m, [(x, q * (.013 if z > -.1 else .002), z) for x, z in (P if q < 0 else P[::-1])], (0, q, 0), [Z.uv('dark', .2 + x, (z + .12) / .16) for x, z in (P if q < 0 else P[::-1])])
    for a, b in zip(P, P[1:] + P[:1]):
        w = lambda p: .013 if p[1] > -.1 else .002; n = np.array((b[1] - a[1], 0, a[0] - b[0])); n = -n if np.dot(n, (a[0] - .15, 0, a[1] + .03)) < 0 else n; n = n / np.linalg.norm(n)
        R = [np.array(p) for p in ((a[0], -w(a), a[1]), (b[0], -w(b), b[1]), (b[0], w(b), b[1]), (a[0], w(a), a[1]))]; R = R if np.dot(np.cross(R[1] - R[0], R[2] - R[0]), n) > 0 else R[::-1]; face(m, R, n, [Z.uv('steel', .4 + p[0], .5 + p[1] * 8) for p in R])


def bucket(m):
    """конусне відро вершиною донизу, дужка на цвяху"""
    turn(m, [(.0, 0), (.128, .27), (.134, .272), (.134, .282), (.126, .282)], 'zinc', n=24)
    n = 24 if not Z.LOW else 8; Z.cap(m, [np.array((.126 * math.cos(2 * math.pi * k / n), .126 * math.sin(2 * math.pi * k / n), .262)) for k in range(n)], (0, 0, 1), Z.flat('inner')); pipe(m, [(-.130, 0, .27), (-.10, .035, .36), (0, .06, .41), (.10, .035, .36), (.130, 0, .27)], .004, 'dark', 6, bend=.06)


def extinguisher(m, h=.46, r=.068):
    """порошковий: балон з етикеткою на лице (-y), голівка з важелем, манометр, шланг із розтрубом"""
    G = [(0, .0), (r * .8, .0), (r, .018), (r, h * .78), (r * .93, h * .86), (r * .62, h * .93), (r * .30, h * .96), (r * .30, h)]; N = 24 if not Z.LOW else 8
    for (a0, z0), (a1, z1) in zip(G, G[1:]):
        nn = np.array((z1 - z0, a0 - a1)); nn = nn / np.linalg.norm(nn)
        for k in range(N):
            t0, t1 = [2 * math.pi * (k + i) / N - math.pi / 2 for i in (0, 1)]; V = lambda a, z, t, k_: (np.array((a * math.cos(t), a * math.sin(t), z)), np.array((math.cos(t) * nn[0], math.sin(t) * nn[0], nn[1])), Z.uv('ext', .57 + k_ / N - (1 if .57 + (k + .5) / N > 1 else 0), z / h))
            q = [V(a0, z0, t0, k), V(a0, z0, t1, k + 1), V(a1, z1, t1, k + 1), V(a1, z1, t0, k)]
            for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, *zip(*[q[i] for i in t]))
    turn(m, [(.026, 0), (.026, .035), (.016, .04), (.016, .06), (0, .06)], 'steel', (0, 0, h), n=14); pipe(m, [(0, 0, h + .052), (.03, 0, h + .075), (.115, 0, h + .062)], .0065, 'dark', 8, bend=.02); pipe(m, [(.01, 0, h + .025), (.05, 0, h + .035), (.11, 0, h + .022)], .0065, 'dark', 8, bend=.02); turn(m, [(.016, 0), (.016, .012), (0, .013)], 'white', (0, -.026, h + .02), (0, -1, 0), 12)
    pipe(m, [(-.02, 0, h + .02), (-.07, -.01, h + .03), (-r - .018, -.015, h - .08), (-r - .016, -.015, h * .45)], .009, 'rope', 8, bend=.05); turn(m, [(.010, 0), (.019, .13), (.015, .13)], 'rope', (-r - .016, -.015, h * .46), (0, 0, -1), 12)


def angle(m, a, b, sx, sy, paint='red', t=.030):
    """кутник: дві смуги по ребру ящика, що дивляться на (sx, sy)"""
    (x, y, z0), (_, _, z1) = a, b; box(m, x - (t if sx > 0 else -.004), x + (.004 if sx > 0 else t), y - .004 * (sy < 0), y + .004 * (sy > 0), z0, z1, paint, .001); box(m, x - .004 * (sx < 0), x + .004 * (sx > 0), y - (t if sy > 0 else -.001), y + (.001 if sy > 0 else t), z0, z1, paint, .001)


def hinge(m, x, y, z): pipe(m, [(x - .05, y, z), (x + .05, y, z)], .011, 'dark', 8); box(m, x - .045, x + .045, y - .004, y + .004, z - .075, z, 'dark', .001)
def hasp(m, x, y, z): box(m, x - .022, x + .022, y - .008, y, z - .10, z + .01, 'dark', .002); pipe(m, [(x - .014, y - .018, z - .07), (x - .014, y - .018, z - .045), (x + .014, y - .018, z - .045), (x + .014, y - .018, z - .07)], .004, 'steel', 6, bend=.01); box(m, x - .024, x + .024, y - .028, y - .009, z - .115, z - .07, 'steel', .004)
def ushape(m, x, y, z, w=.07): pipe(m, [(x - w, y, z), (x - w, y - .035, z), (x + w, y - .035, z), (x + w, y, z)], .007, 'dark', 8, bend=.015)


# ---------------------------------------------------------------- об'єкти
def fire_board(m):
    for s in (-1, 1): box(m, s * .53 - .035, s * .53 + .035, -.045, .03, 0, 1.6, 'rust', .006); box(m, s * .53 - .045, s * .53 + .045, -.055, .03, 1.585, 1.6, 'dark', .003)
    x0, x1, y0, y1, z0, z1 = -.6, .6, -.078, -.046, .54, 1.46; face(m, [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0), [Z.uv('board', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]); face(m, [(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], (0, 1, 0), [Z.uv('back', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    ym = (y0 + y1) / 2; t = .020
    for a in ((x0 - .004, x0 + .02, z0, z1), (x1 - .02, x1 + .004, z0, z1), (x0, x1, z0 - .004, z0 + .018), (x0, x1, z1 - .018, z1 + .004)): box(m, a[0], a[1], ym - t, ym + t, a[2], a[3], 'red', .003)
    for s in (-1, 1): put(m, extinguisher, at=(s * .455, -.155, .60)); [pipe(m, [(s * .455 - .071, -.082, z), (s * .455 - .071, -.155, z), (s * .455 - .05, -.215, z), (s * .455 + .05, -.215, z), (s * .455 + .071, -.155, z), (s * .455 + .071, -.082, z)], .004, 'dark', 6, bend=.05) for z in (.70, .88)]; box(m, s * .455 - .06, s * .455 + .06, -.21, -.08, .586, .60, 'dark', .003)
    put(m, shovel, at=(-.265, -.112, .24)); put(m, hook, at=(.225, -.102, .22)); put(m, crowbar, at=(.315, -.100, .24)); put(m, axe, at=(0, -.100, 1.235)); put(m, bucket, at=(0, -.215, .70))
    pipe(m, [(0, -.08, 1.105), (0, -.17, 1.105), (0, -.175, 1.12)], .005, 'steel', 6, bend=.01)
    for x, z in ((-.265, 1.12), (-.265, .74), (.225, .90), (.225, .62), (.315, 1.10), (.315, .62)): pipe(m, [(x - .022, -.08, z), (x - .022, -.125, z), (x + .022, -.125, z), (x + .022, -.08, z)], .004, 'steel', 6, bend=.008)
    for x in (-.12, .08): pipe(m, [(x, -.08, 1.22), (x, -.118, 1.22), (x, -.118, 1.245)], .004, 'steel', 6, bend=.008)


def sand_box(m, post=False, ext=False):
    x, y0, y1, h = .49, -.32, .22, .60; solid(m, -x, x, y0, y1, .05, h, 'plate', (1.0, .56), faces='new'); face(m, [(-x, y0, .05), (x, y0, .05), (x, y0, h), (-x, y0, h)], (0, -1, 0), [Z.uv('front', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    face(m, [(-x, y1, .05), (x, y1, .05), (x, y0, .05), (-x, y0, .05)], (0, 0, -1), [Z.uv('rust', .5, .5)] * 4)
    for sx in (-1, 1):
        for sy, y in ((-1, y0), (1, y1)): angle(m, (sx * x, y, .05), (sx * x, y, h), sx, sy)
        box(m, sx * .40 - .04, sx * .40 + .04, y0 + .01, y1 - .01, 0, .05, 'wood', .004); pipe(m, [(sx * (x + .002), -.12, .42), (sx * (x + .024), -.12, .42), (sx * (x + .024), .02, .42), (sx * (x + .002), .02, .42)], .007, 'dark', 8, bend=.012)
    box(m, -.52, .52, -.35, .25, h + .004, h + .020, 'red', .003); wall(m, (-.515, -.345, h + .070 - .0), (1, 0, 0), 1.03, .59, 'plate', (1.03, .59), dv=(0, 1, 0))
    for a in ((-.52, .52, -.35, -.338), (-.52, .52, .238, .25), (-.52, -.508, -.35, .25), (.508, .52, -.35, .25)): box(m, a[0], a[1], a[2], a[3], h - .03, h + .0705, 'red', .003)
    for s in (-1, 1): hinge(m, s * .30, .258, h + .02)
    hasp(m, 0, -.351, h + .02); ushape(m, -.26, -.35, h + .02)
    if post:                                                                                 # рама з кутника: задні стояки нижчі, передні вищі, зв'язки
        for s in (-1, 1):
            for y, zt in ((-.335, 1.0), (.262, 1.06)): box(m, s * .512 - .012, s * .512 + .012, y - .012, y + .012, 0, zt, 'rust', .002)
            for z in (.34, .80): box(m, s * .530, s * .520, -.345, .27, z - .012, z + .012, 'rust', .002)
        box(m, -.52, .52, .256, .268, 1.03, 1.055, 'rust', .002)
    if ext:
        put(m, extinguisher, .44, at=(.16, .15, h + .073), yaw=.3); pipe(m, [(.16 - .30, .256, .86), (.16 - .071, .20, .86), (.16 - .06, .09, .86), (.16, .076, .86), (.16 + .06, .09, .86), (.16 + .071, .20, .86), (.16 + .30, .256, .86)], .005, 'dark', 6, bend=.04); box(m, -.16, .48, .250, .262, .85, .875, 'rust', .002)


def trough(m, P, x, reg='plate', closed=False):
    """лоток: профіль (y, z) від задньої верхньої точки через дно до передньої верхньої; зовні фарба, всередині пісок і темні стінки"""
    P = [np.array(p, float) for p in P]; s = np.r_[0, np.cumsum([np.linalg.norm(b - a) for a, b in zip(P, P[1:])])]; c = np.mean(P, 0)
    for sg, rg, d in ((1, reg, 0), (-1, 'inner', .006)):
        Q = [p + (c - p) / np.linalg.norm(c - p) * d for p in P]; G = [[np.array((u, *q)) for u in np.linspace(-x + d, x - d, 3)] for q in Q]; n = lambda p, q_, sg=sg: q_ if np.dot(q_, (0, *(p[1:] - c))) * sg > 0 else -q_
        sv = {tuple(np.round(q, 5)): t for q, t in zip(Q, s)}; Z.grid(m, G, lambda p, n_, c_, rg=rg: Z.uv(rg, (p[0] + x) / (2 * x), 1 - sv[tuple(np.round(p[1:], 5))] / s[-1]), nfix=n)
        for e in (-1, 1): L = [(e * (x - d), *q) for q in Q]; Z.cap(m, L, (e * sg, 0, 0), lambda p, *_, rg=rg: Z.uv(rg, (p[1] + .6) / 1.0, p[2] / .9))
    for e in (-1, 1): [pipe(m, [(e * x, *a), (e * x, *b)], .007, 'red', 6) for a, b in zip(P, P[1:])]
    for p in (P[0], P[-1]): box(m, -x - .006, x + .006, p[0] - .012, p[0] + .012, p[1] - .03, p[1], 'red', .002)


def sand(m, x, y0, y1, z0, z1):
    """поверхня піску: горбиста, нахилена до переднього борту"""
    N = 11 if not Z.LOW else 4; Y = np.linspace(y0, y1, N); X = np.linspace(-x, x, N + 2); h = lambda a, b: z0 + (z1 - z0) * (b - y0) / (y1 - y0) + .030 * math.sin(a * 7 + 1) * math.cos(b * 9) + .035 * math.exp(-((a - .12) ** 2 + (b + .1) ** 2) * 22)
    Z.grid(m, [[np.array((a, b, h(a, b))) for a in X] for b in Y], lambda p, *_: Z.uv('sand', (p[0] + x) / (2 * x), (p[1] - y0) / (y1 - y0) * .8), nfix=lambda p, n: n if n[2] > 0 else -n)


BIN = [(.215, .80), (.215, .22), (.17, .135), (.08, .10), (-.18, .10), (-.31, .135), (-.40, .23), (-.45, .36), (-.475, .58)]


def lid(m, P0, ang, L, x, fl=.035):
    """кришка від петель P0 (y, z): плита з відбортовкою, ang - кут підйому полотна від напряму -y"""
    d = np.array((0, -math.cos(ang), math.sin(ang))); n = np.array((0, math.sin(ang), math.cos(ang))); o = np.array((0, *P0))
    Q = lambda u, a, b=0: o + np.array((u, 0, 0)) + d * a + n * b; k = [Q(-x, 0), Q(x, 0), Q(x, L), Q(-x, L)]
    for q, rg in ((1, 'plate'), (-1, 'inner')): R = [p + n * (.010 * (q > 0)) for p in k]; face(m, R[::-1] if q > 0 else R, n * q, [Z.uv(rg, *u) for u in (((0, 0), (1, 0), (1, 1), (0, 1))[::-1] if q > 0 else ((0, 0), (1, 0), (1, 1), (0, 1)))])
    for a, b in ((Q(-x, 0), Q(-x, L)), (Q(x, 0), Q(x, L)), (Q(-x, L), Q(x, L)), (Q(-x, 0), Q(x, 0))):                     # відбортовка донизу
        e = (b - a) / np.linalg.norm(b - a); w = np.cross(e, n); w = w if np.dot(w, (a + b) / 2 - Q(0, L / 2)) > 0 else -w; R = [a - n * fl, b - n * fl, b + n * .010, a + n * .010]
        for q in (1, -1): T = [p + w * (.0 if q > 0 else -.005) for p in R]; T = T if np.dot(np.cross(T[1] - T[0], T[2] - T[0]), w * q) > 0 else T[::-1]; face(m, T, w * q, [Z.uv('red', .1 + i * .2, j) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))])
    pipe(m, [Q(-.07, L, .0), Q(-.07, L + .04, 0), Q(.07, L + .04, 0), Q(.07, L, .0)], .007, 'dark', 8, bend=.015); [pipe(m, [Q(s * .30 - .05, -.006, 0), Q(s * .30 + .05, -.006, 0)], .011, 'dark', 8) for s in (-1, 1)]


def bin_(m, op):
    trough(m, BIN, .42)
    for s in (-1, 1):                                                                        # ніжки: передні похилі, задні прямі, розкоси
        pipe(m, [(s * .435, -.470, .60), (s * .450, -.515, .0)], .016, 'rust', 10); pipe(m, [(s * .435, .20, .62), (s * .435, .20, .0)], .016, 'rust', 10); pipe(m, [(s * .445, -.500, .07), (s * .435, .20, .07)], .010, 'rust', 8)
        for p in ((s * .450, -.515), (s * .435, .20)): box(m, p[0] - .03, p[0] + .03, p[1] - .03, p[1] + .03, 0, .008, 'rust', .002)
    a = math.atan2(-.22, .69); sand(m, .412, -.452, .207, .50, .68) if op else None; lid(m, (.235, .815), math.radians(97) if op else a, .615 if op else .735, .455)
    if op: [pipe(m, [(s * .425, -.05, .72), (s * .440, .205, 1.12)], .005, 'steel', 6) for s in (-1, 1)]
    else: hasp(m, .22, -.492, .60)


def on_skids(m):
    U = [(-.26 * math.cos(t), .48 - .26 * math.sin(t)) for t in np.linspace(math.pi, 0, 13)]; P = [(.26, .74)] + U + [(-.26, .74)]; trough(m, P, .58)
    box(m, -.65, .65, -.30, .29, .742, .752, 'red', .002); wall(m, (-.65, -.30, .781), (1, 0, 0), 1.30, .59, 'plate', (1.30, .59), dv=(0, 1, 0))
    for a in ((-.655, .655, -.305, -.292), (-.655, .655, .278, .29), (-.655, -.643, -.305, .29), (.643, .655, -.305, .29)): box(m, *a, .70, .7815, 'red', .003)
    for s in (-1, 1): hinge(m, s * .38, .297, .78)
    hasp(m, 0, -.305, .78); ushape(m, -.35, -.305, .75)
    for y in (-.21, .20):                                                                    # полози із загнутими кінцями
        pipe(m, [(-.66, y, .115), (-.60, y, .020), (.60, y, .020), (.66, y, .115)], .019, 'rust', 10, bend=.09)
        for x in (-.38, .38): pipe(m, [(x, y, .02), (x, y, .48 - math.sqrt(max(.26 ** 2 - y * y, 0)) + .01)], .014, 'rust', 10)
    for x in (-.65, -.38, .38, .65): pipe(m, [(x, -.21, .105 if abs(x) > .5 else .10), (x, .20, .105 if abs(x) > .5 else .10)], .013, 'rust', 10)
    pipe(m, [(-.66, -.05, .11), (-.665, -.05, .16), (-.665, .04, .16), (-.66, .04, .11)], .008, 'dark', 8, bend=.02)


def stand_box(m):
    """два зварені ящики: низький із відкритим піском і вищий із гніздом для лопати"""
    x0, x1, y0, y1, h = -.29, .25, -.30, .16, .585
    solid(m, x0, x1, y0, y1, .0, h, 'plate', (1.0, .56), faces='new'); face(m, [(x0, y0, 0), (x1, y0, 0), (x1, y0, h), (x0, y0, h)], (0, -1, 0), [Z.uv('front', *u) for u in ((.16, 0), (.84, 0), (.84, 1), (.16, 1))])
    for a in ((x0 - .012, x1 + .012, y0 - .012, y0 + .05), (x0 - .012, x1 + .012, y1 - .05, y1 + .012), (x0 - .012, x0 + .05, y0, y1), (x1 - .05, x1 + .012, y0, y1)): box(m, *a, h - .002, h + .022, 'red', .003)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; put(m, sand, .232, -.19, .19, .525, .565, at=(cx, cy, 0))
    X0, X1, Y0, Y1, H = .25, .52, -.19, .34, .68; solid(m, X0, X1, Y0, Y1, .0, H, 'plate', (1.0, .56), faces='nsew', off=(.3, 0)); box(m, X0 - .012, X1 + .012, Y0 - .012, Y1 + .012, H, H + .020, 'red', .003)
    for s, x in ((-1, X0), (1, X1)): angle(m, (x, Y0, 0), (x, Y0, H), s, -1); angle(m, (x, Y1, 0), (x, Y1, H), s, 1)
    angle(m, (x0, y0, 0), (x0, y0, h), -1, -1); angle(m, (x1, y0, 0), (x1, y0, h), 1, -1); angle(m, (x0, y1, 0), (x0, y1, h), -1, 1)
    for s in (-1, 1): hinge(m, .385 + s * .07, Y1 + .016, H + .012)
    ushape(m, .385, Y0 - .012, H - .10, .05); ushape(m, -.02, y0, .50, .06)
    pipe(m, [(.33, .12, H + .02), (.33, .12, .87)], .012, 'wood', 8); pipe(m, [(.45, .12, H + .02), (.45, .12, .87)], .012, 'wood', 8); pipe(m, [(.31, .12, .885), (.47, .12, .885)], .014, 'wood', 8)


def main():
    K = Kit('fire_safety', REG, 2048, 2048, ('red', 'rust', 'wood', 'steel', 'dark', 'white'), 101); textures(K); K.save()
    for n, f, k in (('fire_board', fire_board, {}), ('sand_box', sand_box, {}), ('sand_box_framed', sand_box, {'post': 1}), ('sand_box_framed_extinguisher', sand_box, {'post': 1, 'ext': 1}), ('sand_bin', bin_, {'op': 0}), ('sand_bin_open', bin_, {'op': 1}), ('sand_bin_on_skids', on_skids, {}), ('fire_equipment_box', stand_box, {})): K.export('fire_safety/' + n, f, ((False, 0, 60), (True, 60, 700)), **k)


if __name__ == '__main__': main()
