"""Дрібні предмети просто неба: тент-зірка, ящик під тентом, кутовий прапорець, флагшток, великі прапорці меж поля й великі таблички.

Замінює recreation/star_shade_tent, recreation/corner_flag, masts/flagpole_bare_11m, ground_equipment/storage_box_tarp (імена, розмір
і точка прив'язки старі). Нові: flying_start/boundary_flag_large_{red,white}, signs/restricted_area_large_{fence,post}, signs/aircraft_under_guard_large.
Розміри типові, без конкретного фото. Осі: x схід, y північ, z вгору; написи читаються з півдня. Запуск: python make_small_outdoor.py [тека виводу]"""
import math

import numpy as np
from PIL import ImageFont

from asset_kit import Kit, Z, face, sheet, turn
from make_stand_equipment import box, pipe
from xpobj import Mesh

LONG = ('wood', 'white', 'steel', 'rope', 'dark', 'green')
REG = {'canvas': (0, 0, 1024, 512), 'tarp': (1024, 0, 512, 512), 'red': (1536, 0, 512, 256), 'cloth': (1536, 256, 512, 256), 'zone': (0, 512, 768, 512), 'guard': (768, 512, 384, 512), 'back': (1152, 512, 384, 256),
       'conc': (1152, 768, 256, 256), 'redbox': (1536, 512, 512, 256), 'ball': (1536, 768, 64, 64), **{k: (0, 1024 + 72 * i, 1024, 64) for i, k in enumerate(LONG)}}


def font(s, w=650, wd=90): f = ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf', s); f.set_variation_by_axes([w, wd]); return f


def textures(K):
    def cloth(k, c, dirt=.25):
        _, _, w, h = REG[k]; K.fill(k, c, 18, 0, .04, .05); y, x = np.mgrid[0:h, 0:w]; s = np.sin(x * 2.1) * np.sin(y * 2.1); K.cut(K.rgb, k)[:] *= (1 + .025 * s)[..., None]; K.cut(K.rel, k)[:] += s * .25 + K.n(k, 40, 10) * 1.2
        K.blend(k, np.clip(K.n(k, 40, 16) * .4 + K.n(k, 10) * .25 - .3, 0, .6) * dirt * 2, np.array(c) * .62)
    cloth('canvas', (214, 208, 190)); cloth('tarp', (134, 132, 108), .5); cloth('red', (186, 44, 36)); cloth('cloth', (226, 224, 214))
    K.lines('canvas', us=(.0, .25, .5, .75), w=3, dark=.80, depth=1.2); K.lines('canvas', us=(.012, .262, .512, .762), w=2, dark=.88, depth=.8)     # шви полотнищ
    r = K.cut(K.rgb, 'canvas'); g = np.linspace(0, 1, r.shape[0])[:, None]; K.blend('canvas', np.clip((g - .80) / .20, 0, 1) * .30 * np.ones((1, r.shape[1])) + np.clip(K.n('canvas', 26, 12) * .2 - .1, 0, .2), (128, 118, 92))   # бруд біля нижнього краю
    K.lines('canvas', vs=(.010, .030), w=3, dark=.70, depth=1.4); K.lines('tarp', us=(.03, .97), vs=(.03, .97), w=2, dark=.75, depth=1.2)                       # підгин краю
    for k in ('red', 'cloth'): K.lines(k, vs=(.03, .97), w=3, dark=.82)
    K.wood('wood', (142, 118, 86)); K.paint('white', (220, 219, 210), 1.8, .06, 70); K.paint('steel', (136, 141, 143), 1.8, .10, 90, 120); K.fill('rope', (176, 164, 136), 15, 0, .12, .05); K.paint('dark', (60, 63, 64), 1.8, .1, 70, 60)
    K.paint('green', (62, 92, 58), 1.7, .12, 55); K.concrete('conc'); K.paint('back', (138, 142, 142), 1.6, .12, 85, 110, .15); K.fill('ball', (190, 150, 62), 170, 170); K.paint('redbox', (164, 46, 36), 1.6, .10, 55, 0, .12)
    K.paint('zone', (176, 34, 30), 2.2, .04, 70); K.paint('guard', (228, 186, 44), 2.2, .04, 70)

    def zone(d, w, h):
        c = (236, 234, 226); d.rectangle([14, 14, w - 15, h - 15], outline=c, width=8); d.text((w / 2, 132), 'ЗАБОРОНЕНА', font=font(124, 700, 80), fill=c, anchor='mm'); d.text((w / 2, 262), 'ЗОНА', font=font(140, 700, 95), fill=c, anchor='mm')
        d.line([(70, 350), (w - 70, 350)], fill=c, width=5); d.text((w / 2, 396), 'ПРОХІД І ПРОЇЗД', font=font(52, 600, 90), fill=c, anchor='mm'); d.text((w / 2, 452), 'ЗАБОРОНЕНО', font=font(52, 600, 90), fill=c, anchor='mm')

    def guard(d, w, h):
        c = (28, 28, 26); d.rectangle([10, 10, w - 11, h - 11], outline=c, width=7); d.text((w / 2, 130), 'ЛІТАК', font=font(128, 700, 82), fill=c, anchor='mm'); d.text((w / 2, 262), 'ПІД', font=font(92, 650, 90), fill=c, anchor='mm'); d.text((w / 2, 390), 'ОХОРОНОЮ', font=font(80, 700, 76), fill=c, anchor='mm')
    K.draw('zone', zone); K.draw('guard', guard)
    for k in ('zone', 'guard'): K.blend(k, np.clip(K.n(k, 2) * .4 + K.n(k, 14) * .5 - 1.05, 0, 1) * .7, (120, 90, 62))


# ---------------------------------------------------------------- помічники
def two_sided(m, f, t=.002):
    """другий бік тканини на 2 мм нижче, щоб боки не лежали в одній площині"""
    m.tris += f.tris + [tuple((np.asarray(v[0]) - np.asarray(v[1]) * t, -np.asarray(v[1]), v[2]) for v in q[::-1]) for q in f.tris]


def cloth_grid(m, G, uvf, up):
    """тканина, видима з обох боків; up(p) - приблизний напрям лицевого боку"""
    f = Mesh(); Z.grid(f, G, lambda p, *_: uvf(p), wind=True)
    if sum(np.dot(v[1], up(v[0])) for t in f.tris for v in t) < 0: f = Mesh(); Z.grid(f, G, lambda p, *_: uvf(p), flip=True, wind=True)      # бік один на все полотно: у складках його не вгадати
    two_sided(m, f)


def flag(m, x, z1, L, h, reg, n=8, wave=.05):
    """полотнище від древка на південь, хвиля росте до вільного краю, кут провисає"""
    n = n if not Z.LOW else 2; R = 4 if not Z.LOW else 1; at = {}; G = []
    for j in range(R + 1):
        row = []
        for i in range(n + 1):
            a, b = i / n, j / R; p = np.array((x + wave * a * math.sin(a * 7.5 + b * .9), -.004 - L * a * .97, z1 - h * b - .10 * L * a * a)); at[tuple(np.round(p, 5))] = (a, 1 - b); row.append(p)
        G.append(row)
    cloth_grid(m, G, lambda p: Z.uv(reg, *(lambda q: (.01 + .98 * q[0], .01 + .98 * q[1]))(at[tuple(np.round(p, 5))])), lambda p: (1, 0, 0))


def ball(m, c, r, reg): turn(m, [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, 9 if not Z.LOW else 4)], reg, c, n=16, hard=80)


# ---------------------------------------------------------------- предмети
def tent(m):
    """шатро-зірка: верх 4,6 м, шість променів до кілків на 4,4 м, між ними край піднято на 1,95 м"""
    H = 4.6; NA, NR = (120, 14) if not Z.LOW else (24, 4); w = lambda th: (.5 + .5 * math.cos(6 * th)) ** 3; R = lambda th: 2.0 + 2.4 * w(th); E = lambda th: .35 + 1.6 * (1 - w(th)); at = {}; G = []
    for i in range(NR + 1):
        t = (i / NR) ** 1.5; row = []
        for j in range(NA + 1):
            th = 2 * math.pi * j / NA; r = .10 + (R(th) - .10) * t; p = np.array((r * math.sin(th), r * math.cos(th), H - (H - E(th)) * t ** .55 - .10 * math.sin(math.pi * t) * (1 - w(th)))); at.setdefault((i, j), p); row.append(p)
        G.append(row)
    def uvf(p):
        r = math.hypot(p[0], p[1]); th = math.atan2(p[0], p[1]) % (2 * math.pi); t = min(max((r - .10) / (R(th) - .10), 0), 1); return (th / (2 * math.pi) * 6, t)
    f = Mesh()                                                                                  # u дзеркалиться по променях, щоб шов ліг на край клітинки без розриву
    for i in range(NR):
        for j in range(NA):
            V = []
            for a, b in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)):
                p = G[a][b]; q = G[min(a + 1, NR)][b] - G[max(a - 1, 0)][b]; s = G[a][(b + 1) % NA] - G[a][(b - 1) % NA]; n = np.cross(q, s); n = n / np.linalg.norm(n); n = n if n[2] > 0 else -n
                per = NA // 6; u = (j % per + (b - j)) / per; V.append((p, n, Z.uv('canvas', u, 1 - (a / NR) ** 1.5)))
            for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(f, *zip(*[V[k] for k in t]))
    two_sided(m, f)
    pipe(m, [(0, 0, -.05), (0, 0, H + .06)], .038, 'steel', 12); turn(m, [(.115, H - .10), (.115, H + .01), (.04, H + .05)], 'dark', n=18); box(m, -.15, .15, -.15, .15, -.02, .02, 'steel', .003)
    for k in range(6):
        th = k * math.pi / 3; c, s = math.sin(th), math.cos(th); p = np.array((4.4 * c, 4.4 * s, .35)); pipe(m, [p * (1, 1, 0) + (-.06 * c, -.06 * s, -.1), p + (.02 * c, .02 * s, .04)], .022, 'wood', 8); pipe(m, [p, (5.07 * c, 5.07 * s, .05)], .006, 'rope', 5)
        pipe(m, [(5.01 * c, 5.01 * s, -.08), (5.10 * c, 5.10 * s, .10)], .010, 'steel', 6)


def corner_flag(m):
    """кутовий прапорець майданчика: держак 1,5 м, полотнище 0,45 x 0,35 м"""
    pipe(m, [(0, 0, -.08), (0, 0, 1.5)], .014, 'white', 8); ball(m, (0, 0, 1.505), .020, 'white'); flag(m, 0, 1.48, .45, .35, 'red', 6, .035)


def boundary(m, reg):
    """великий прапорець межі поля: держак 2,2 м, полотнище 0,9 x 0,6 м"""
    pipe(m, [(0, 0, -.3), (0, 0, 2.2)], .020, 'wood', 10); flag(m, 0, 2.17, .9, .6, reg, 8, .07)
    for z in (1.62, 1.88, 2.12): turn(m, [(.023, z - .012), (.023, z + .012)], 'rope', n=10)


def flagpole(m):
    """дерев'яний флагшток 11 м: сталеві щоки в бетоні, куля, блок, фал і качка"""
    turn(m, [(.085, .05), (.080, 3.0), (.066, 7.0), (.046, 10.80), (.046, 10.82), (0, 10.84)], 'wood', n=14, rep=1); ball(m, (0, 0, 10.892), .070, 'ball'); turn(m, [(.052, 10.79), (.052, 10.835), (.02, 10.845)], 'dark', n=14)
    box(m, -.24, .24, -.24, .24, -.1, .10, 'conc', .015)
    for s in (-1, 1): box(m, s * .095 - .008, s * .095 + .008, -.06, .06, .10, 1.10, 'steel', .003)
    for z in (.32, .92): pipe(m, [(-.125, 0, z), (.125, 0, z)], .011, 'dark', 6)
    box(m, -.014, .014, -.115, -.035, 10.625, 10.66, 'dark', .002); pipe(m, [(-.008, -.092, 10.61), (.008, -.092, 10.61)], .022, 'steel', 12)
    pipe(m, [(0, -.072, 10.61), (-.012, -.112, 1.30)], .0045, 'rope', 5); pipe(m, [(0, -.114, 10.61), (.012, -.112, 1.30)], .0045, 'rope', 5)
    pipe(m, [(0, -.078, 1.22), (0, -.112, 1.22)], .010, 'dark', 6); pipe(m, [(0, -.114, 1.11), (0, -.114, 1.33)], .009, 'dark', 6)
    for k in range(4 if not Z.LOW else 0): pipe(m, [(-.016, -.110 - .002 * k, 1.16 + .035 * k), (.016, -.126, 1.18 + .035 * k), (-.016, -.110, 1.20 + .033 * k)], .0045, 'rope', 5, bend=.006)


def plate(m, w, z0, z1, y, reg):
    """сталевий щиток лицем на південь із відбортовкою"""
    P = [(-w, y, z0), (w, y, z0), (w, y, z1), (-w, y, z1)]; U = [Z.uv(reg, *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]; B = [Z.uv('back', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]
    face(m, P, (0, -1, 0), U); face(m, [(x, y + .004, z) for x, _, z in P][::-1], (0, 1, 0), B[::-1])
    for a in ((-w - .004, -w + .004, z0, z1), (w - .004, w + .004, z0, z1), (-w, w, z0 - .004, z0 + .004), (-w, w, z1 - .004, z1 + .004)): box(m, a[0], a[1], y - .002, y + .016, a[2], a[3], 'steel', .001)


def bolts(m, X, Zs, y):
    if not Z.LOW: [pipe(m, [(x, y - .007, z), (x, y + .001, z)], .010, 'steel', 6) for x in X for z in Zs]


def zone_fence(m):
    """табличка 1,2 x 0,8 м на паркан: нуль - лінія паркана, щиток на 6 см південніше, низ на 1,0 м"""
    plate(m, .60, 1.0, 1.8, -.065, 'zone')
    for z in (1.14, 1.66): box(m, -.58, .58, -.060, -.035, z - .015, z + .015, 'steel', .002)
    for x in (-.45, .45):
        for z in (1.14, 1.66): pipe(m, [(x, -.036, z), (x, .012, z)], .005, 'dark', 6)
    bolts(m, (-.555, .555), (1.14, 1.66), -.065)


def zone_post(m):
    """та сама табличка на двох стійках, верх 2,1 м"""
    plate(m, .60, 1.3, 2.1, -.040, 'zone')
    for x in (-.42, .42):
        pipe(m, [(x, 0, -.05), (x, 0, 2.14)], .028, 'white', 12); box(m, x - .13, x + .13, -.13, .13, -.05, .06, 'conc', .012)
        for z in (1.45, 2.055): box(m, x - .042, x + .042, -.036, .032, z - .014, z + .014, 'dark', .003)
    bolts(m, (-.42, .42), (1.45,), -.040); bolts(m, (-.42, .42), (2.055,), -.040)


def guard(m):
    """переносна табличка 0,6 x 0,8 м на триніжнику: дві ноги спереду, підпора ззаду"""
    L = lambda x, z: (x * (1.18 - .14 * z), -.17 + z * .115, z)
    for s in (-1, 1): pipe(m, [L(s * .30, 0), L(s * .30, 1.26)], .016, 'green', 8)
    for z in (.36, 1.22): pipe(m, [L(-.30, z), L(.30, z)], .012, 'green', 8)
    pipe(m, [(0, -.02, 1.22), (0, .42, 0)], .014, 'green', 8); pipe(m, [(0, -.129, .36), (0, .29, .36)], .004, 'dark', 5)
    P = [(x, -.17 + z * .115 - .022, z) for x, z in ((-.30, .42), (.30, .42), (.30, 1.22), (-.30, 1.22))]; n = np.array((0, -1, .115)); sheet(m, P, n / np.linalg.norm(n), 'guard', .004, back='back')
    for x in (-.24, .24):
        for z in (.45, 1.19): y = -.17 + z * .115; pipe(m, [(x, y - .030, z), (x, y + .004, z)], .011, 'steel', 6)                        # болти; низ щитка тримає планка
    pipe(m, [L(-.30, .45), L(.30, .45)], .011, 'green', 8)


def tarp_box(m):
    """червоний ящик 0,94 x 0,64 м із кришкою, ліву частину накрито тентом, що звисає з переднього боку, тилу й торця"""
    U = lambda a, b: Z.uv('redbox', a, b); lo = Z.LOW

    def crate(x0, x1, y0, y1, z0, z1):
        for P, n, w in (([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0), x1 - x0), ([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], (0, 1, 0), x1 - x0), ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0), y1 - y0), ([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], (-1, 0, 0), y1 - y0)):
            h = min((z1 - z0) / .6, 1); face(m, P, n, [U(0, 0), U(w, 0), U(w, h), U(0, h)])
        face(m, [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1), [U(0, 0), U(1, 0), U(1, 1), U(0, 1)]); face(m, [(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)], (0, 0, -1), [U(0, 0), U(1, 0), U(1, 1), U(0, 1)])
    crate(-.45, .45, -.30, .30, .04, .54); crate(-.47, .47, -.32, .32, .54, .57)
    for x in (-.36, .36): box(m, x - .03, x + .03, -.29, .29, 0, .04, 'wood', .004)
    for x in (-.447, .447):
        for y in (-.297, .297): box(m, x - .012, x + .012, y - .012, y + .012, .05, .535, 'dark', .003)                                      # кутники
    box(m, .22, .26, -.326, -.300, .45, .585, 'dark', .003); pipe(m, [(.445, -.10, .34), (.485, -.10, .34), (.485, .10, .34), (.445, .10, .34)], .008, 'dark', 8, bend=.02)
    # тент: лягає на кришку, на краях перегинається; s - уздовж переду-тилу, t - від торця
    X, Y, T = .476, .326, .576; at = {}; u0, u1, v0, v1 = -X - .26, .14, -Y - .34, Y + .22; st = .028 if not lo else .14

    def cuts(*k): return np.concatenate([np.linspace(a, b, max(int(round((b - a) / st)), 1) + 1)[:-1] for a, b in zip(k, k[1:])] + [[k[-1]]])
    U_, V_ = cuts(u0, -X, u1), cuts(v0, -Y, Y, v1)                                                                                           # вузли рівно на ребрах кришки, щоб тканина їх не зрізала

    def fold(a, over, ph): return (.018 * (math.sin(a * 23 + ph) + .6 * math.sin(a * 41 + 2 * ph)) + .004) * min(over / .18, 1) ** 1.3 + .016 * min(over / .05, 1)

    def P(u, v):
        ox, oy = max(-X - u, 0), max(abs(v) - Y, 0); sg = 1 if v > 0 else -1; x, y = max(u, -X), max(min(v, Y), -Y); r = math.hypot(ox, oy); z = T - r
        if not r: z += .004 * (1 + math.sin(u * 19) * math.sin(v * 15)) * min((u + X) / .06, 1) * min((Y - abs(v)) / .06, 1)
        else:
            c, s = ox / r, oy / r; k = r * .20 * 2 * c * s; x -= fold(v, r, 1) * c + k * c; y += sg * (fold(u, r, 2 + sg) * s + k * s)                 # на куті тканина розходиться конусом
        p = np.array((x + .014 * math.sin(v * 17) * (u == u1), y, max(z, .05))); at[tuple(np.round(p, 5))] = ((u - u0) / (u1 - u0), (v - v0) / (v1 - v0)); return p
    G = [[P(a, b) for b in V_] for a in U_]
    cloth_grid(m, G, lambda p: Z.uv('tarp', *(lambda q: (.01 + .98 * q[0], .01 + .98 * q[1]))(at[tuple(np.round(p, 5))])), lambda p: (min(p[0] + .44, 0) * 8, (p[1] - np.clip(p[1], -.31, .31)) * 20, .25))
    if not lo:
        for y in (-.2, .0, .2): turn(m, [(.006, .5795), (.011, .5825), (.014, .5795)], 'steel', (.10, y, .001 + .004 * (1 + math.sin(1.9) * math.sin(y * 15))), n=10)                             # люверси вздовж вільного краю


def main():
    K = Kit('small_outdoor', REG, 2048, 1456, LONG, 44); textures(K); K.save(); L = lambda a, b: ((False, 0, a), (True, a, b))
    K.export('recreation/star_shade_tent', tent, L(120, 1500)); K.export('recreation/corner_flag', corner_flag, L(60, 500)); K.export('masts/flagpole_bare_11m', flagpole, L(120, 2000)); K.export('ground_equipment/storage_box_tarp', tarp_box, L(50, 500))
    for c, r in (('red', 'red'), ('white', 'cloth')): K.export('flying_start/boundary_flag_large_' + c, boundary, L(120, 1500), reg=r)
    K.export('signs/restricted_area_large_fence', zone_fence, L(60, 800)); K.export('signs/restricted_area_large_post', zone_post, L(80, 1000)); K.export('signs/aircraft_under_guard_large', guard, L(60, 700))


if __name__ == '__main__': main()
