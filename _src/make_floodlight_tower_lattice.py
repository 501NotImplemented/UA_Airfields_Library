"""Радянська ґратчаста прожекторна щогла перону: квадратний ствол 1.4 м із кутників, хрестові розкоси й розпірки в кожній
панелі, на 2/3 висоти кільце з двома загороджувальними вогнями, нагорі площадка 3 x 3 м з поручнями, 4 прожектори на перон
і стійка з загороджувальним вогнем і громовідводом. Усередині ствола драбина до люка в площадці.

Джерело: фото UKLU (spotters.net.ua: A109S M-CHGK 2011, A318 OE-ICE 2017, Citation II SE-DDY 2012, G450 4K-AZ888 2011,
Learjet 31 ES-PVH 2011). Пропорції з фото: ширина ствола ~1/11 висоти до площадки, площадка ~2.1 ширини ствола, кільце на
0.68 висоти. Абсолютну висоту оцінено за електрошафою біля основи (~1.3 м): ~16 м до площадки, ~18.6 м до громовідводу.
Колір - іржаво-червоно-коричнева фарба. Текстура процедурна. Прожектори дивляться на південь (на перон) при курсі 0.

python make_floodlight_tower_lattice.py      -> _src/_tmp
python make_floodlight_tower_lattice.py ..   -> бібліотека
"""
import math
import sys

import numpy as np
from PIL import Image

from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

W = H = 512
PPM = 64
REG = {'steel': (0, 0, 128, 512), 'deck': (128, 0, 192, 192), 'flood': (128, 192, 64, 64), 'lens': (192, 192, 64, 64),
       'red': (256, 192, 32, 32), 'zinc': (288, 192, 32, 64), 'conc': (320, 0, 128, 128), 'cab': (320, 128, 128, 128)}
SIZE = {k: (w / PPM, h / PPM) for k, (x, y, w, h) in REG.items()}

A = 0.78                   # півширина ствола (по осях кутників)
ZP = 16.0                  # верх ствола = низ площадки
NP = 14                    # панелей ствола
ZR = 0.68 * ZP             # кільце з вогнями
P2 = 1.6                   # півширина площадки
TILT = 15                  # нахил прожекторів униз, градусів


def uv(name, u, v):
    x, y, w, h = REG[name]; sw, sh = SIZE[name]
    u = min(max(u / sw, 0), 1); v = min(max(v / sh, 0), 1)
    return (x + 1.5 + u * (w - 3)) / W, 1 - (y + h - 1.5 - v * (h - 3)) / H


def solid(name):
    return uv(name, SIZE[name][0] / 2, SIZE[name][1] / 2)


STEEL = lambda t, s: uv('steel', .1 + s * 1.7, (t % 7.8) + .1)       # смуга вздовж елемента, патьоки йдуть уздовж
ZINC = lambda t, s: uv('zinc', .05 + s * .4, (t % .9) + .05)


# ---------------------------------------------------------------- текстура
def textures():
    rng = np.random.default_rng(7); n = lambda h, w, *s: noise(rng, h, w, *s)
    rgb = np.zeros((H, W, 3)); alpha = np.full((H, W), 255.0); relief = np.zeros((H, W)); gloss = np.full((H, W), 40.0); metal = np.zeros((H, W))
    lit = np.zeros((H, W, 3))

    def grid(name):
        x, y, w, h = REG[name]; sw, sh = SIZE[name]; yy, xx = np.mgrid[0:h, 0:w]
        return x, y, w, h, xx / (w - 1) * sw, (h - 1 - yy) / (h - 1) * sh

    def put(name, c, rel=None, gl=40, mt=0):
        x, y, w, h = REG[name]; rgb[y:y + h, x:x + w] = c
        if rel is not None: relief[y:y + h, x:x + w] = rel
        gloss[y:y + h, x:x + w] = gl; metal[y:y + h, x:x + w] = mt

    # фарбована сталь: червоно-коричнева фарба, вигоріла плямами, з патьоками й осередками іржі
    x, y, w, h, um, zm = grid('steel')
    c = np.array((58., 33, 24)) + (n(h, w, 3) * 4 + n(h, w, 24, 4) * 8)[..., None]
    fade = np.clip(n(h, w, 4, 2) * .5 + .1, 0, .2); c = c * (1 - fade[..., None] * .4) + np.array((112., 82, 70)) * fade[..., None] * .4
    streak = np.clip(n(h, w, 30, 1) * .5, 0, 1); c *= (1 - streak[..., None] * .25)
    rust = np.clip(n(h, w, 8, 6) * .5 - .45, 0, .6); c = c * (1 - rust[..., None]) + np.array((84., 44, 26)) * rust[..., None]
    put('steel', c, rust * 1.5 + n(h, w, 40, 40) * .3, 35, 60)
    # настил площадки: рифлений лист, шви по 1 м, бруд по краях
    x, y, w, h, um, zm = grid('deck')
    c = np.array((70., 62, 56)) + (n(h, w, 4) * 5)[..., None]
    rib = ((np.floor(um / .05) + np.floor(zm / .05)) % 2 == 0) & ((um % .05) < .02)
    c[rib] *= 1.12
    seam = ((um % 1.0) < .02) | ((zm % 1.0) < .02); c[seam] *= .7
    edge = np.clip(.4 - np.minimum.reduce([um, zm, 3 - um, 3 - zm]), 0, .4) * 1.5; c *= (1 - edge[..., None] * .3)
    put('deck', c, np.where(rib, 1.0, 0) + np.where(seam, -1.0, 0), 50, 120)
    # корпус прожектора: сіра фарба, темніша рамка
    x, y, w, h, um, zm = grid('flood')
    c = np.array((78., 82, 84)) + (n(h, w, 3) * 4)[..., None]
    frame = (um < .08) | (um > SIZE['flood'][0] - .08) | (zm < .08) | (zm > SIZE['flood'][1] - .08); c[frame] *= .75
    put('flood', c, np.where(frame, 1.5, 0), 70, 140)
    # скло прожектора: відбивач із кільцями й лампою; світиться вночі
    x, y, w, h, um, zm = grid('lens'); rr = np.hypot(um - .5, zm - .5) / .5
    c = np.array((172., 178, 182)) - (np.minimum(rr, 1) * 40)[..., None] + (np.cos(rr * 8 * np.pi) * 10)[..., None]
    c[(abs(um - .5) < .05) & (abs(zm - .5) < .14)] = (236, 230, 214)
    put('lens', c, None, 230, 40)
    lit[y:y + h, x:x + w] = np.array((255., 232, 190)) * np.clip(1.2 - rr * .7, 0, 1)[..., None]
    # червоне скло загороджувального вогню
    x, y, w, h, um, zm = grid('red'); rr = np.hypot(um - .25, zm - .25) / .25
    put('red', np.array((170., 30, 26)) + (np.cos(np.minimum(rr, 1) * 5) * 20)[..., None], None, 220, 30)
    lit[y:y + h, x:x + w] = np.array((255., 40, 30)) * np.clip(1.3 - rr * .6, 0, 1)[..., None]
    # оцинкована стійка громовідводу
    x, y, w, h, um, zm = grid('zinc')
    put('zinc', np.array((150., 154, 156)) + (n(h, w, 2, 8) * 10)[..., None], None, 90, 200)
    # бетонний фундамент
    x, y, w, h, um, zm = grid('conc')
    c = np.array((128., 126, 120)) + (n(h, w, 3) * 8 + n(h, w, 30, 30) * 6)[..., None]
    c *= (1 - np.clip(.4 - zm, 0, .4)[..., None] * .5)
    put('conc', c, n(h, w, 30, 30) * .6, 25, 0)
    # шафа живлення: сірий лист, двері з рамкою
    x, y, w, h, um, zm = grid('cab')
    c = np.array((160., 164, 160)) + (n(h, w, 3) * 5)[..., None]
    door = (abs(um - 1) < .6) & (zm > .15) & (zm < 1.85); c[door & ~((abs(um - 1) < .56) & (zm > .19) & (zm < 1.81))] *= .7
    c[(abs(um - 1.45) < .03) & (abs(zm - 1.0) < .1)] = (60, 60, 60)
    c *= (1 - np.clip(.3 - zm, 0, .3)[..., None] * 1.2)
    put('cab', c, None, 60, 100)

    out = Image.fromarray(np.dstack([rgb.clip(0, 255), alpha]).astype(np.uint8), 'RGBA')
    out.save(texture_path('floodlight_tower_lattice.png'), optimize=True)
    Image.fromarray(normal_map(relief, gloss, metal), 'RGBA').save(texture_path('floodlight_tower_lattice_NML.png'), optimize=True)
    Image.fromarray(lit.clip(0, 255).astype(np.uint8), 'RGB').save(texture_path('floodlight_tower_lattice_LIT.png'), optimize=True)


# ---------------------------------------------------------------- геометрія
def rbox(m, x0, x1, y0, y1, z0, z1, reg, faces='nsewtb'):
    def f(face, p):
        if face in 'ns': a, b, A_, B_ = p[0] - x0, p[2] - z0, x1 - x0, z1 - z0
        elif face in 'ew': a, b, A_, B_ = p[1] - y0, p[2] - z0, y1 - y0, z1 - z0
        else: a, b, A_, B_ = p[0] - x0, p[1] - y0, x1 - x0, y1 - y0
        sw, sh = SIZE[reg]
        return uv(reg, a * min(1, sw / A_) if A_ else 0, b * min(1, sh / B_) if B_ else 0)
    m.box(x0, x1, y0, y1, z0, z1, f, faces)


def angle(m, x, y, z0, z1, sx, sy, w=.13, t=.014):
    """кутник-стійка в куті (x, y): полички йдуть усередину ствола (sx, sy - напрям усередину)"""
    m.bar((x + sx * w / 2, y, z0), (x + sx * w / 2, y, z1), t, STEEL, w)      # поличка вздовж x (w по y = t, h по x = w)
    m.bar((x, y + sy * w / 2, z0), (x, y + sy * w / 2, z1), w, STEEL, t)      # поличка вздовж y


def shaft(m):
    C = [(-A, -A), (A, -A), (A, A), (-A, A)]
    for x, y in C:
        angle(m, x, y, .25, ZP, -np.sign(x), -np.sign(y))
    dz = ZP / NP
    for k in range(NP + 1):
        z = .25 + k * (ZP - .25) / NP
        for i in range(4):                                                      # розпірки по периметру
            (xa, ya), (xb, yb) = C[i], C[(i + 1) % 4]
            m.bar((xa, ya, z), (xb, yb, z), .07, STEEL)
        if k == NP: break
        z1 = .25 + (k + 1) * (ZP - .25) / NP
        for i in range(4):                                                      # хрестові розкоси на кожній грані
            (xa, ya), (xb, yb) = C[i], C[(i + 1) % 4]
            off = np.array((-(yb - ya), xb - xa)) / (2 * A) * .035               # розкоси трохи назовні, щоб не різали одне одного
            m.bar((xa + off[0], ya + off[1], z), (xb + off[0], yb + off[1], z1), .06, STEEL)
            m.bar((xb + off[0] * 2.6, yb + off[1] * 2.6, z), (xa + off[0] * 2.6, ya + off[1] * 2.6, z1), .06, STEEL)
        if k % 3 == 1:                                                          # діафрагма через панель - діагональ у плані
            m.bar((-A, -A, z), (A, A, z), .04, STEEL)
    # опорні плити й фундамент
    for x, y in C:
        rbox(m, x - .17, x + .17, y - .17, y + .17, .2, .25, 'steel', 'nsewt')
    rbox(m, -A - .45, A + .45, -A - .45, A + .45, -.3, .2, 'conc', 'nsewt')


def ladder(m):
    """драбина всередині ствола біля північної грані, від 0.5 м до люка в площадці"""
    y = A - .25
    for x in (-.22, .22):
        m.bar((x, y, .5), (x, y, ZP + .05), .04, STEEL)
    z = .8
    while z < ZP - .1:
        m.bar((-.22, y, z), (.22, y, z), .025, STEEL); z += .33
    for x in (-.22, .22):                                                       # кріплення до ствола
        for z in (2., 6., 10., 14.):
            m.bar((x, y, z), (x, A - .02, z), .03, STEEL)


def platform(m, lights):
    z0 = ZP; zt = z0 + .2
    # рама з швелерів і настил, люк над драбиною (0.6 x 0.6 біля північної грані)
    hx0, hx1, hy0, hy1 = -.3, .3, A - .65, A + .02
    for x0, x1, y0, y1 in ((-P2, P2, -P2, hy0), (-P2, P2, hy1, P2), (-P2, hx0, hy0, hy1), (hx1, P2, hy0, hy1)):
        m.quad((x0, y0, zt), (x1, y0, zt), (x1, y1, zt), (x0, y1, zt),
               uv('deck', x0 + P2, y0 + P2), uv('deck', x1 + P2, y0 + P2), uv('deck', x1 + P2, y1 + P2), uv('deck', x0 + P2, y1 + P2))
        m.quad((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0),
               uv('deck', x0 + P2, y1 + P2), uv('deck', x1 + P2, y1 + P2), uv('deck', x1 + P2, y0 + P2), uv('deck', x0 + P2, y0 + P2))
    for x0, x1, y0, y1, f in ((-P2, P2, -P2, -P2 + .08, 's'), (-P2, P2, P2 - .08, P2, 'n'), (-P2, -P2 + .08, -P2, P2, 'w'), (P2 - .08, P2, -P2, P2, 'e')):
        rbox(m, x0, x1, y0, y1, z0, zt, 'steel', f)                            # обв'язка-швелер
    for x0, x1, y0, y1, f in ((hx0, hx1, hy0, hy0 + .01, 'n'), (hx0, hx1, hy1 - .01, hy1, 's'), (hx0, hx0 + .01, hy0, hy1, 'e'), (hx1 - .01, hx1, hy0, hy1, 'w')):
        rbox(m, x0, x1, y0, y1, z0, zt, 'steel', f)                            # стінки люка
    for s in (-1, 1):                                                           # балки під настилом
        m.bar((s * A, -P2 + .08, z0 - .06), (s * A, P2 - .08, z0 - .06), .1, STEEL, .12)
        m.bar((-P2 + .08, s * A, z0 - .06), (P2 - .08, s * A, z0 - .06), .1, STEEL, .12)
    # укоси від стійок до кутів площадки
    for x, y in ((-A, -A), (A, -A), (A, A), (-A, A)):
        m.bar((x, y, ZP - .9), (np.sign(x) * (P2 - .12), np.sign(y) * (P2 - .12), z0 - .02), .06, STEEL)
    # поручні 1.1 м: стійки через 0.75 м, верхній і середній пояси, бортик
    zt1, zt2 = zt + 1.1, zt + .55
    pts = [(-P2 + .04, -P2 + .04), (P2 - .04, -P2 + .04), (P2 - .04, P2 - .04), (-P2 + .04, P2 - .04)]
    for i in range(4):
        (xa, ya), (xb, yb) = pts[i], pts[(i + 1) % 4]
        for k in range(8):
            t = k / 8; m.bar((xa + (xb - xa) * t, ya + (yb - ya) * t, zt), (xa + (xb - xa) * t, ya + (yb - ya) * t, zt1), .045, STEEL)
        for z in (zt1, zt2): m.bar((xa, ya, z), (xb, yb, z), .045, STEEL)
        m.bar((xa, ya, zt + .07), (xb, yb, zt + .07), .012, STEEL, .14)        # бортик
    # 4 прожектори на перон (південь), розвернуті віялом, на стійках над поручнем
    for k, (px, yaw) in enumerate(((-1.15, -30), (-.4, -10), (.4, 10), (1.15, 30))):
        lights.append(floodlight(m, px, -P2 + .12, zt, yaw))
    lights.append(floodlight(m, P2 - .12, -.3, zt, 70, east=True))           # п'ятий - на схід, уздовж перону
    # стійка в північно-західному куті: загороджувальний вогонь і громовідвід
    sx, sy = -P2 + .2, P2 - .2
    m.cyl(sx, sy, zt, zt + 2.2, .04, lambda u, v: uv('zinc', u * .45, v * .9), lambda u, v: uv('zinc', .2, .5), 8)
    m.bar((sx, sy, zt + 1.0), (sx, sy - .5, zt + 1.0), .03, ZINC); m.bar((sx, sy, zt + 1.0), (sx + .5, sy, zt + 1.0), .03, ZINC)
    obstruction(m, sx, sy, zt + 2.2, lights)
    m.cyl(sx, sy, zt + 2.38, zt + 3.0, .012, lambda u, v: uv('zinc', u * .45, v * .9), None, 6)
    # кільце на 2/3 висоти: кронштейни з двома загороджувальними вогнями на схід і захід
    for s in (-1, 1):
        m.bar((s * A, -A, ZR), (s * (A + .6), 0, ZR), .06, STEEL); m.bar((s * A, A, ZR), (s * (A + .6), 0, ZR), .06, STEEL)
        m.bar((s * A, 0, ZR - .6), (s * (A + .6), 0, ZR - .03), .05, STEEL)
        obstruction(m, s * (A + .6), 0, ZR, lights, big=True)


def floodlight(m, x, y, z, yaw, east=False):
    """прожектор ~0.5 x 0.4 x 0.22 м на П-скобі на стійці; дивиться на південь + yaw, нахил униз TILT"""
    m.bar((x, y, z), (x, y, z + .95), .05, STEEL)                              # стійка, прикручена до поручня
    c = np.array((x + (.1 if east else 0), y - (0 if east else .1), z + 1.22))
    a, b = math.radians(yaw), math.radians(TILT)
    fw = np.array((math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), -math.sin(b)))   # напрям світла
    rt = np.array((math.cos(a), math.sin(a), 0.)); up = np.cross(fw, rt)
    hw, hh, d = .22, .17, .22
    P = lambda i, j, k: c + rt * i * hw + up * j * hh + fw * k * d / 2
    F = lambda reg: (lambda p: uv(reg, .1, .1))
    corners = {}
    for i in (-1, 1):
        for j in (-1, 1):
            for k in (-1, 1): corners[i, j, k] = P(i, j, k)
    Q = lambda a_, b_, c_, d_, reg, uvs: m.quad(corners[a_], corners[b_], corners[c_], corners[d_], *uvs)
    fu = [uv('flood', .1, .1), uv('flood', .9, .1), uv('flood', .9, .9), uv('flood', .1, .9)]
    Q((1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1), 'flood', fu)          # тил
    Q((-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1), 'flood', fu)          # лівий бік
    Q((1, -1, 1), (1, -1, -1), (1, 1, -1), (1, 1, 1), 'flood', fu)              # правий бік
    Q((-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1), 'flood', fu)              # верх
    Q((-1, -1, 1), (-1, -1, -1), (1, -1, -1), (1, -1, 1), 'flood', fu)          # низ
    # лице: рамка й утоплене скло
    li = lambda i, j: c + rt * i * (hw - .04) + up * j * (hh - .04) + fw * (d / 2 - .02)
    m.quad(li(-1, -1), li(1, -1), li(1, 1), li(-1, 1), uv('lens', .05, .05), uv('lens', .95, .05), uv('lens', .95, .95), uv('lens', .05, .95))
    for (i0, j0), (i1, j1) in (((-1, -1), (1, -1)), ((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1))):
        m.quad(corners[i0, j0, 1], corners[i1, j1, 1], li(i1, j1), li(i0, j0), *[uv('flood', .05, .5)] * 4)
    # козирок над склом
    m.quad(P(-1, 1, 1), P(-1, 1, 1) + fw * .12, P(1, 1, 1) + fw * .12, P(1, 1, 1), *[uv('flood', .5, .05)] * 4)
    m.quad(*[p - up * .004 for p in (P(1, 1, 1), P(1, 1, 1) + fw * .12, P(-1, 1, 1) + fw * .12, P(-1, 1, 1))], *[uv('flood', .5, .05)] * 4)
    # П-скоба: цапфи по боках і перемичка під корпусом до стійки
    for s in (-1, 1):
        m.bar(c + rt * s * (hw + .01), c + rt * s * (hw + .05), .06, STEEL)
        m.bar(c + rt * s * (hw + .05), np.array((c[0] + rt[0] * s * (hw + .05), c[1] + rt[1] * s * (hw + .05), z + .95)), .035, STEEL)
    m.bar(np.array((c[0] - rt[0] * (hw + .05), c[1] - rt[1] * (hw + .05), z + .95)),
          np.array((c[0] + rt[0] * (hw + .05), c[1] + rt[1] * (hw + .05), z + .95)), .04, STEEL)
    return ('flood', c + fw * (d / 2 + .05), fw)


def obstruction(m, x, y, z, lights, big=False):
    """загороджувальний вогонь: червоний ковпак на чорній основі"""
    rb, rc = (.13, .11) if big else (.07, .065)
    m.cyl(x, y, z - .02, z + .06, rb, lambda u, v: uv('flood', .1 + u * .5, .1), lambda u, v: uv('flood', .3, .3), 8)
    m.cyl(x, y, z + .06, z + .06 + rc * 2.2, rc, lambda u, v: uv('red', .05 + u * .4, .05 + v * .4), lambda u, v: uv('red', .25, .25), 8, r1=rc * .7)
    lights.append(('obs', np.array((x, y, z + .13)), None))


def cabinet(m):
    """шафа живлення біля основи (як на фото, південно-східний кут)"""
    x0, y0 = A + .55, -A - .3
    rbox(m, x0, x0 + .9, y0, y0 + .45, .2, 1.5, 'cab', 'nsewt')
    rbox(m, x0 - .05, x0 + .95, y0 - .05, y0 + .5, 1.5, 1.56, 'cab', 'nsewtb')
    rbox(m, x0 - .1, x0 + 1.0, y0 - .1, y0 + .55, -.2, .2, 'conc', 'nsewt')
    m.bar((x0 + .45, y0 + .45, .4), (A, y0 + .45, .4), .06, STEEL)            # кабель-канал до ствола


def build():
    m, lights = Mesh(), []
    shaft(m); ladder(m); platform(m, lights); cabinet(m)
    return m, lights


def flat_area(m):
    a = 0.0
    for (p0, _, u0), (p1, _, u1), (p2, _, u2) in m.tris:
        t = abs((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u2[0] - u0[0]) * (u1[1] - u0[1])) * W * H / 2
        if t < 2: a += np.linalg.norm(np.cross(p1 - p0, p2 - p0)) / 2
    return a


def main():
    textures()
    m, lights = build()
    L = []
    for kind, p, d in lights:
        if kind == 'flood':
            L.append('LIGHT_SPILL_CUSTOM\t%.3f\t%.3f\t%.3f\t1.0\t0.9\t0.75\t1.0\t60.0\t%.3f\t%.3f\t%.3f\t0.75' % (p[0], p[2], -p[1], d[0], d[2], -d[1]))
        else:
            L.append('LIGHT_NAMED\tobs_red_night\t%.3f\t%.3f\t%.3f' % (p[0], p[2], -p[1]))
    path = object_path('masts/floodlight_tower_lattice_19m.obj')
    vt, tris = write_obj8(path, [(0, 6000, [(m, L)])], '../../textures/floodlight_tower_lattice.png',
                          '../../textures/floodlight_tower_lattice_NML.png', '../../textures/floodlight_tower_lattice_LIT.png')
    zs = [p[2] for t in m.tris for p, _, _ in t]
    print('floodlight_tower_lattice_19m VT %d tris %d, висота %.2f м, суцільний колір %.1f м2' % (vt, tris, max(zs), flat_area(m)))


if __name__ == '__main__':
    main()
