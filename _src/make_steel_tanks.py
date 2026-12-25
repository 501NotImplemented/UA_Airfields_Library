"""Водонапірна башта Рожновського і резервуари складу ПММ, спільний атлас steel_tanks.

Розміри. Башта (типовий проєкт 901-5-29): опора діаметром 1.22 м, висотою 12 або 15 м, бак 15 або 25 м3; діаметр бака
3.02 м - поширене значення, висота бака порахована з об'єму; форма (конус, шви царг, люк, перелив, драбина) за фото з Wikimedia Commons.
РГС (ГОСТ 17032-71, 25 і 50 м3, конічні днища): діаметр 2.76 м, довжина порахована з об'єму. РВС-200: 6.63 x 5.96 м.
Обв'язка резервуарів (драбини, площадки, дихальні труби) типова, не з конкретного фото.
Осі Mesh: x схід, y північ, z вгору. Запуск: python make_steel_tanks.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

S = 2048
REGION = {'column': (0, 0, 1024, 1024), 'bowl': (1024, 0, 1024, 512), 'shell': (1024, 512, 1024, 512),
          'courses': (0, 1024, 1024, 512), 'plain': (1024, 1024, 512, 512), 'concrete': (1536, 1024, 512, 512),
          'sign': (0, 1536, 1024, 256), 'dark': (1024, 1536, 256, 256), 'rail': (1280, 1536, 256, 256)}
rng = np.random.default_rng(155)
atlas, relief, gloss = np.full((S, S, 3), 90.0), np.zeros((S, S)), np.full((S, S), 60.0)


def paint(name, base, rust, seams_y=(), seams_x=(), gl=80):
    """Метал: фарба base, іржа rust 0..1, зварні шви на частках висоти й ширини, патьоки вниз від швів."""
    x0, y0, w, h = REGION[name]
    row, col = np.arange(h)[:, None] / h, np.arange(w)[None] / w
    c = np.array(base, float) + (noise(rng, h, w, 1) * 3 + noise(rng, h, w, 35) * 7 + noise(rng, h, w, 70, 4) * 5)[..., None]
    z = np.zeros((h, w)); streaks = np.zeros((h, w))
    for s in (0.0,) + tuple(seams_y):
        col_noise = np.clip(noise(rng, 1, w, 1, 3.5)[0] * .6 + noise(rng, 1, w, 1, 14)[0] * .6 - .55, 0, 1.4)
        down = row - s
        streaks += col_noise[None] * np.where(down >= 0, np.exp(-np.clip(down, 0, None) / (.10 + .06 * col_noise[None])), 0)
    patches = np.clip(noise(rng, h, w, 12) * .5 + noise(rng, h, w, 4) * .4 - 1.25 + rust, 0, 1)
    a = np.clip(streaks * rust * 1.3 + patches * rust * 1.4, 0, .9)
    tint = np.array((122, 78, 48)) + (noise(rng, h, w, 3) * 10)[..., None]
    c = c * (1 - a[..., None]) + tint * a[..., None]
    for d in [np.abs(row - s) * h for s in seams_y] + [np.abs(col - s) * w for s in seams_x]:
        line = np.broadcast_to(np.clip(2.2 - d, 0, 1), (h, w)); z += line * 1.0; c *= (1 - .22 * line)[..., None]
    atlas[y0:y0 + h, x0:x0 + w] = c; relief[y0:y0 + h, x0:x0 + w] = z
    gloss[y0:y0 + h, x0:x0 + w] = gl * (1 - a * .75)


paint('column', (148, 150, 148), .75, [i / 8 for i in range(1, 8)])
paint('bowl', (158, 161, 160), .50, [.5], [.25, .75])
paint('shell', (164, 167, 163), .34, [.5], [i / 6 for i in range(6)])
paint('courses', (168, 170, 165), .32, [.25, .5, .75], [.125, .375, .625, .875])
paint('plain', (150, 153, 151), .42)
paint('dark', (74, 76, 76), .35, gl=50)
paint('rail', (186, 152, 52), .55, gl=60)
x0, y0, w, h = REGION['column']                                              # низ опори найбільш іржавий (фото)
foot = np.clip((np.arange(h)[:, None] / h - .80) / .16 + noise(rng, h, w, 14) * .22, 0, .85)[..., None]
atlas[y0:y0 + h, x0:x0 + w] = atlas[y0:y0 + h, x0:x0 + w] * (1 - foot) + np.array((104, 62, 48)) * foot
x0, y0, w, h = REGION['concrete']
atlas[y0:y0 + h, x0:x0 + w] = np.array((150, 147, 139)) + (noise(rng, h, w, 1) * 6 + noise(rng, h, w, 25) * 8 + noise(rng, h, w, 6) * 4)[..., None]
gloss[y0:y0 + h, x0:x0 + w] = 25
im = Image.fromarray(atlas.clip(0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
x0, y0, w, h = REGION['sign']
d.rectangle((x0, y0, x0 + w - 1, y0 + h - 1), fill=(222, 220, 210)); d.rectangle((x0 + 10, y0 + 10, x0 + w - 11, y0 + h - 11), outline=(176, 34, 30), width=10)
d.text((x0 + w / 2, y0 + h / 2), 'ВОГНЕНЕБЕЗПЕЧНО', font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', 88), fill=(176, 34, 30), anchor='mm')
im.save(texture_path('steel_tanks.png'), optimize=True)
Image.fromarray(normal_map(relief, gloss), 'RGBA').resize((S // 2, S // 2), Image.BOX).save(texture_path('steel_tanks_NML.png'), optimize=True)


def uv(name, u, v):
    """u, v 0..1 у межах регіону (v знизу вгору), з відступом від сусідів."""
    x0, y0, w, h = REGION[name]
    return (x0 + 3 + u * (w - 6)) / S, 1 - (y0 + h - 3 - v * (h - 6)) / S


VERTICAL = np.eye(3)
ALONG_X = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])                        # вісь обертання -> x світу, кут 90 град = вгору


def lathe(m, profile, tex, n, axes=VERTICAL, off=(0, 0, 0)):
    """Тіло обертання. profile [(висота, радіус)] знизу вгору; tex(k/n, i) -> uv для i-ї точки профілю."""
    off = np.asarray(off, float)
    for i, ((s0, r0), (s1, r1)) in enumerate(zip(profile, profile[1:])):
        ln = math.hypot(s1 - s0, r1 - r0); nr, ns = (s1 - s0) / ln, (r0 - r1) / ln
        for k in range(n):
            vs = []
            for kk, s, r, j in ((k, s0, r0, i), (k + 1, s0, r0, i), (k + 1, s1, r1, i + 1), (k, s1, r1, i + 1)):
                a = 2 * math.pi * kk / n
                vs.append((axes @ np.array([r * math.cos(a), r * math.sin(a), s]) + off,
                           axes @ np.array([nr * math.cos(a), nr * math.sin(a), ns]), tex(k, kk, i, j, s, r)))
            if r0 > 1e-6: m.tris.append((vs[0], vs[1], vs[2]))
            if r1 > 1e-6: m.tris.append((vs[0], vs[2], vs[3]))


def wrap(name, z0, z1, n, turns=1):
    per = n // turns
    return lambda k, kk, i, j, s, r: uv(name, (k % per + (kk - k)) / per, (s - z0) / (z1 - z0))


def planar(name, size, n):
    return lambda k, kk, i, j, s, r: uv(name, .5 + r * math.cos(2 * math.pi * kk / n) / size, .5 + r * math.sin(2 * math.pi * kk / n) / size)


def flat(name):
    return lambda face, p: uv(name, *{'n': (p[0], p[2]), 's': (p[0], p[2]), 'e': (p[1], p[2]), 'w': (p[1], p[2])}.get(face, (p[0], p[1])))


def slab(m, x0, x1, y0, y1, z0, z1, name='concrete', size=8.0):
    m.box(x0, x1, y0, y1, z0, z1, lambda f, p: flat(name)(f, .5 + np.asarray(p) / size), 'nsewt')


DARK, RAIL = uv('dark', .5, .5), uv('rail', .5, .5)
DARK_BAR = lambda t, side: uv('dark', .1 + side * .5, (t * .23) % 1)
RAIL_BAR = lambda t, side: uv('rail', .1 + side * .5, (t * .23) % 1)


NEAR = True


def rod(m, a, b, w, col):
    """Кругла труба чи прут діаметром w від a до b; здалеку лишається бруском."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; ln = np.linalg.norm(d); d /= ln
    if not NEAR: return m.bar(a, b, w, col)
    name = 'rail' if col is RAIL_BAR else 'dark'; n = 6 if w < .04 else 8 if w < .07 else 14
    p = np.cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0)); p /= np.linalg.norm(p); q = np.cross(d, p); ring = []
    for k in range(n + 1): t = 2 * math.pi * k / n; ring.append(p * math.cos(t) + q * math.sin(t))
    for k in range(n):
        n0, n1 = ring[k], ring[k + 1]; u0, u1 = uv(name, k / n, 0), uv(name, (k + 1) / n, 0); v0, v1 = uv(name, k / n, min(ln / 3, 1)), uv(name, (k + 1) / n, min(ln / 3, 1))
        A, B, C, D = (a + n0 * w / 2, n0, u0), (a + n1 * w / 2, n1, u1), (b + n1 * w / 2, n1, v1), (b + n0 * w / 2, n0, v0)
        m.tris += [(A, B, C), (A, C, D)]
        for c, e, o in ((a, -d, 1), (b, d, 0)):
            x, y = (c + n0 * w / 2, e, u0), (c + n1 * w / 2, e, u1); z = (c, e, uv(name, .5, .5)); m.tris.append((z, y, x) if o else (z, x, y))


def ladder(m, x, y, z0, z1, cage=False, col=DARK_BAR):
    """Драбина в площині y = const, сходинки вздовж x; кліть назовні (-y)."""
    for s in (-.2, .2): rod(m, (x + s, y, z0), (x + s, y, z1), .045, col)
    for i in range(int((z1 - z0) / .30)): rod(m, (x - .2, y, z0 + .2 + i * .30), (x + .2, y, z0 + .2 + i * .30), .025, col)
    if cage:
        pts = [(x + .35 * math.cos(a), y - .35 + .35 * -math.sin(a) + .05) for a in np.linspace(0, math.pi, 6)]
        pts = [(x + .2, y)] + pts + [(x - .2, y)]
        zs = np.arange(z0 + 2.2, z1 + .01, .9)
        for z in zs:
            for p, q in zip(pts, pts[1:]): rod(m, (*p, z), (*q, z), .03, col)
        for p in pts[2:-2]: rod(m, (*p, zs[0]), (*p, zs[-1]), .03, col)


def hoops(m, x, y, zs, col, r=.36):
    """Дуги огорожі драбини з трьома поздовжніми смугами; драбина в точці (x, y), кліть назовні (-y)."""
    pts = [(x + .2, y)] + [(x + r * math.cos(a), y - .34 - r * math.sin(a)) for a in np.linspace(0, math.pi, 9)] + [(x - .2, y)]
    for z in zs:
        for p, q in zip(pts, pts[1:]): rod(m, (*p, z), (*q, z), .026, col)
    for k in (2, 5, 8): rod(m, (*pts[k], zs[0]), (*pts[k], zs[-1]), .026, col)


def tower(support, volume, near):
    m, n = Mesh(), 40 if near else 12
    r, rt, cone = .61, 1.51, .48
    body = (volume - math.pi * cone / 3 * (rt * rt + rt * r + r * r)) / (math.pi * rt * rt)
    slab(m, -1.3, 1.3, -1.3, 1.3, 0, .25)
    z0, zc, zt = .25, support, support + cone + body; top = lambda rr: zt + .22 * (rt - rr) / (rt - .36)
    lathe(m, [(z0, r), (zc, r)], wrap('column', z0, z0 + 15, n), n)
    lathe(m, [(zc, r), (zc + cone, rt)], planar('plain', 3.4, n), n)
    lathe(m, [(zc + cone, rt), (zt, rt)], wrap('bowl', zc + cone, zt, n), n)
    lathe(m, [(zt, rt), (zt + .22, .36)], planar('plain', 3.4, n), n)
    if not near:
        lathe(m, [(zt + .18, .38), (zt + .36, .38), (zt + .37, 0)], planar('dark', 1.6, n), n); ladder(m, 0, -r - .25, 2.4, zc + .1); ladder(m, 0, -rt - .2, zc + .1, zt + .5); return m
    # основа: опорне кільце, ребра, анкери
    lathe(m, [(z0, r + .17), (z0 + .03, r + .17), (z0 + .031, r - .01)], planar('dark', 2, n), n)
    for k in range(12):
        a = 2 * math.pi * k / 12; c, s = math.cos(a), math.sin(a); t = np.array((-s, c, 0)) * .006
        P = [np.array((c * rr, s * rr, z)) for rr, z in ((r - .01, z0 + .03), (r + .155, z0 + .03), (r - .01, z0 + .30))]
        for sg in (1, -1): q = [p + t * sg for p in P]; q = q if sg < 0 else q[::-1]; m.tri(*q, uv('dark', 0, 0), uv('dark', .3, 0), uv('dark', 0, .4))
        a += math.pi / 12; lathe(m, [(z0 + .03, .028), (z0 + .055, .028), (z0 + .056, .015), (z0 + .10, .015), (z0 + .101, 0)], planar('dark', 1, 6), 6, off=((r + .105) * math.cos(a), (r + .105) * math.sin(a), 0))
    # зварні пояси: накладні кільця в місцях зміни форми
    for z, rr in ((zc, r), (zc + cone, rt), (zt, rt)): lathe(m, [(z - .035, rr), (z - .030, rr + .014), (z + .030, rr + .014), (z + .035, rr)], planar('dark', 3.4, n), n)
    # люк на даху з кришкою, ручкою й дихальною трубою
    hz = zt + .18; lathe(m, [(hz, .34), (hz + .22, .34), (hz + .221, .40), (hz + .26, .40), (hz + .29, 0)], planar('dark', 1.6, 24), 24)
    for a, b in (((-.09, -.15, hz + .27), (-.09, -.15, hz + .35)), ((-.09, -.15, hz + .35), (.09, -.15, hz + .35)), ((.09, -.15, hz + .35), (.09, -.15, hz + .27))): rod(m, a, b, .018, DARK_BAR)
    vx, vy = .62, .55; rod(m, (vx, vy, zt + .05), (vx, vy, zt + .62), .11, DARK_BAR); lathe(m, [(zt + .60, .06), (zt + .64, .15), (zt + .72, .05), (zt + .73, 0)], planar('dark', 1, 14), 14, off=(vx, vy, 0))
    # перелив: виходить під дахом і спускається вздовж бака й опори
    ox = rt + .16; rod(m, (rt - .05, .25, zt - .22), (ox, .25, zt - .22), .11, DARK_BAR); rod(m, (ox, .25, zt - .165), (ox, .25, zc + .30), .11, DARK_BAR)
    sx = r + .13; rod(m, (ox, .25, zc + .34), (sx, .25, zc - .30), .11, DARK_BAR); rod(m, (sx, .25, zc - .27), (sx, .25, z0 + .35), .11, DARK_BAR); rod(m, (sx, .25, z0 + .39), (sx + .34, .25, z0 + .20), .11, DARK_BAR)
    for z in np.arange(z0 + 1.6, zc - .6, 2.6): rod(m, (r - .05, .25, z), (sx, .25, z), .04, DARK_BAR)
    for z in (zc + cone + .25, zt - .7): rod(m, (rt - .05, .25, z), (ox, .25, z), .04, DARK_BAR)
    # драбини: по опорі й по баку, перехід між ними, огорожа дугами
    yl, yb = -r - .25, -rt - .22; ladder(m, 0, yl, 2.0, zc - .05); ladder(m, 0, yb, zc + .10, zt + 1.05)
    for s in (-.2, .2):
        rod(m, (s, yl, zc - .07), (s, yb, zc + .12), .045, DARK_BAR)
        for z in np.arange(2.6, zc - .2, 2.0): rod(m, (s, -r + .08, z), (s, yl, z), .030, DARK_BAR)
        for z in (zc + cone + .25, zt - .25): rod(m, (s, -rt + .05, z), (s, yb, z), .030, DARK_BAR)
        rod(m, (s, yb, zt + 1.03), (s * 1.6, -rt + .12, zt + 1.03), .035, RAIL_BAR); rod(m, (s * 1.6, -rt + .12, zt + 1.05), (s * 1.6, -rt + .12, top(rt - .12)), .035, RAIL_BAR)
    for i in (1, 2): q = i / 3; rod(m, (-.2, yl + (yb - yl) * q, zc - .07 + .19 * q), (.2, yl + (yb - yl) * q, zc - .07 + .19 * q), .025, DARK_BAR)
    hoops(m, 0, yl, np.arange(4.2, zc - 1.0, .9), DARK_BAR); hoops(m, 0, yb, np.linspace(zc + 1.1, zt + .75, 3 if body < 2.5 else 4), DARK_BAR)
    # огорожа робочого місця біля люка: три чверті кола по краю даху
    A = [math.radians(-90 + g) for g in range(16, 346, 22)]; at = lambda a, z: ((rt - .12) * math.cos(a), (rt - .12) * math.sin(a), z)
    for a in A[::2] + [A[-1]]: rod(m, at(a, top(rt - .12) - .01), at(a, zt + 1.03), .035, RAIL_BAR)
    for a, b in zip(A, A[1:]):
        for z in (.55, 1.03): rod(m, at(a, zt + z), at(b, zt + z), .030, RAIL_BAR)
    return m


def horizontal(volume, saddles, near):
    m, n = Mesh(), 48 if near else 14
    r, cone, zb = 1.38, .40, .60
    length = volume / (math.pi * r * r); zc, top, half = zb + r, zb + 2 * r, length / 2

    def shell(k, kk, i, j, s, rr):                                           # v = висота по дузі, ліва й права сторони дзеркальні
        a = (360 * kk / n + 90) % 360; a = min(a, 360 - a) / 180
        return uv('shell', (s + half) / 8.4, a)
    lathe(m, [(-half, r), (half, r)], shell, n, ALONG_X, (0, 0, zc))
    end = planar('plain', 3.0, n)
    lathe(m, [(-half - cone, 0), (-half, r)], end, n, ALONG_X, (0, 0, zc))
    lathe(m, [(half, r), (half + cone, 0)], end, n, ALONG_X, (0, 0, zc))
    for x in np.linspace(-half + .9, half - .9, saddles):                    # ложемент: два плечі й низ
        slab(m, x - .2, x + .2, -1.25, 1.25, 0, zb + .02)
        for s in (-1, 1): slab(m, x - .2, x + .2, *sorted((s * .62, s * 1.25)), zb, zb + .42)
    hx = -half + length * .35
    lathe(m, [(top - .06, .42), (top + .30, .42), (top + .301, .50), (top + .36, .50), (top + .38, 0)], planar('dark', 2, 12), 12, off=(hx, 0, 0))
    if near:
        lathe(m, [(top - .05, .05), (top + 1.9, .05), (top + 1.901, .13), (top + 2.05, .13), (top + 2.12, 0)], planar('dark', 1, 8), 8, off=(hx + 1.3, 0, 0))
        zp = top + .02; y0, y1, x0, x1 = -1.62, -.50, hx - .8, hx + .8          # площадка біля люка
        m.box(x0, x1, y0, y1, zp - .05, zp, lambda f, p: uv('dark', (p[0] - x0) / 2, (p[1] - y0) / 2))
        for x in (x0, x1): rod(m, (x, y0 + .05, zp), (x, -1.1, zc + .55), .05, DARK_BAR)
        posts = [(x0, y1), (x0, y0), (hx - .25, y0), (hx + .25, y0), (x1, y0), (x1, y1)]
        for p in posts: rod(m, (*p, zp), (*p, zp + 1.1), .045, RAIL_BAR)
        for i in (0, 1, 3, 4):
            for z in (.55, 1.1): rod(m, (*posts[i], zp + z), (*posts[i + 1], zp + z), .04, RAIL_BAR)
        ladder(m, hx, y0 - .06, 0, zp + .3)
        m.quad(*[(x, y0 - .03, z) for x, z in ((x1 - .95, zp + .62), (x1, zp + .62), (x1, zp + .86), (x1 - .95, zp + .86))], uv('sign', 0, 0), uv('sign', 1, 0), uv('sign', 1, 1), uv('sign', 0, 1))
        m.quad(*[(x, y0 - .024, z) for x, z in ((x1, zp + .62), (x1 - .95, zp + .62), (x1 - .95, zp + .86), (x1, zp + .86))], *[uv('rail', *c) for c in ((.1, .1), (.9, .1), (.9, .4), (.1, .4))])   # тил таблички
        rod(m, (half - .25, 0, zb + .1), (half - .25, 0, .22), .11, DARK_BAR); rod(m, (half - .25, 0, .22), (half + 1.1, 0, .22), .11, DARK_BAR)   # зливний патрубок
        lathe(m, [(.16, .16), (.50, .16), (.51, 0)], planar('rail', 1, 8), 8, off=(half + .8, 0, 0))                                     # засувка
    return m


def vertical(near):
    m, n = Mesh(), 64 if near else 18
    r, h, z0 = 3.315, 5.96, .30
    lathe(m, [(0, r + .45), (z0, r + .40), (z0 + .001, r - .1)], planar('concrete', 8, n), n)
    lathe(m, [(z0, r), (z0 + h, r)], wrap('courses', z0, z0 + h, n, 2), n)
    top = z0 + h
    lathe(m, [(top, r + .05), (top + .42, 0)], planar('plain', 7, n), n)
    if near:
        at = lambda a, rr, z: (rr * math.cos(a), rr * math.sin(a), z)
        ladder(m, 0, -r - .25, 0, top + 1.0, cage=True)
        for z in (1.5, 3.2, 4.9):
            for s in (-.2, .2): rod(m, (s, -r + .05, z), (s, -r - .25, z), .035, DARK_BAR)
        a0 = -math.pi / 2
        for side in (-1, 1):                                                 # огорожа даху обабіч драбини
            angles = [a0 + side * (.09 + i * .24) for i in range(6)]
            for a in angles: rod(m, at(a, r - .05, top), at(a, r - .05, top + 1.1), .045, RAIL_BAR)
            for a, b in zip(angles, angles[1:]):
                for z in (.55, 1.1): rod(m, at(a, r - .05, top + z), at(b, r - .05, top + z), .04, RAIL_BAR)
        lathe(m, [(top, .35), (top + .50, .35), (top + .51, .42), (top + .56, .42), (top + .58, 0)], planar('dark', 2, 12), 12, off=(.9, -1.9, 0))
        lathe(m, [(top + .2, .09), (top + 1.0, .09), (top + 1.001, .20), (top + 1.2, .20), (top + 1.3, 0)], planar('dark', 1, 8), 8)
        for x in (-1.2, 1.2):                                                # приймально-роздавальні патрубки
            y = math.sqrt(r * r - x * x); rod(m, (x, y - .1, .75), (x, y + 1.3, .75), .16, DARK_BAR)
            lathe(m, [(.60, .20), (1.15, .20), (1.16, 0)], planar('rail', 1, 8), 8, off=(x, y + .9, 0)); rod(m, (x, y + .9, 0), (x, y + .9, .62), .10, DARK_BAR)
        m.quad(*[(x, -r - .06, z) for x, z in ((.5, 2.0), (1.7, 2.0), (1.7, 2.3), (.5, 2.3))], uv('sign', 0, 0), uv('sign', 1, 0), uv('sign', 1, 1), uv('sign', 0, 1))
        for x in (.55, 1.65): rod(m, (x, -math.sqrt(r * r - x * x) + .05, 2.15), (x, -r - .05, 2.15), .04, DARK_BAR)
    return m


for path, make, far in (('buildings/water_tower_rozhnovsky_15m3', lambda near: tower(12, 15, near), 4000),
                        ('buildings/water_tower_rozhnovsky_25m3', lambda near: tower(15, 25, near), 4500),
                        ('fuel_storage/tank_horizontal_25m3', lambda near: horizontal(25, 2, near), 2000),
                        ('fuel_storage/tank_horizontal_50m3', lambda near: horizontal(50, 3, near), 2500),
                        ('fuel_storage/tank_vertical_200m3', vertical, 3000)):
    NEAR = True; near = make(True); NEAR = False; light = make(False)
    write_obj8(object_path(path + '.obj'), [(near, 0, 400), (light, 400, far)], '../../textures/steel_tanks.png', '../../textures/steel_tanks_NML.png')
    pts = np.array([p for t in near.tris for p, _, _ in t]); print(path, len(near.tris), len(light.tris), 'tris', np.round(np.ptp(pts, 0), 2), 'z0 %.2f' % pts[:, 2].min())
