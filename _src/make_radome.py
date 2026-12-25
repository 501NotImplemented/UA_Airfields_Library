"""Радари під куполом на сталевій вежі: трасовий «Утьос-Т» (navaids/radar_dome_large) і метеорадар у кулі (navaids/radar_weather).

Форма - за двома фото «Утьосу-Т» і фото аеродромних метеорадарів; лише перегляд. Масштаб «Утьосу» узято від мікроавтобуса поряд (4,8 м): купол 17,6 м, площадка на 17 м, похибка до 15 %.
Метеорадар: розміри припущені (куля 4,4 м, площадка 12 м). Припущення для обох: сходи, площадки, вентиляція, основи стійок.
Купол із пелюсток: між ребрами поверхня трохи опукла. Осі: x праворуч, y вперед, z вгору. Запуск: python make_radome.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
import make_stand_equipment as E
from airframe import Skin, soft
from asset_kit import Kit, Mesh, face, turn
from library_paths import object_path
from make_stand_equipment import box, pipe
from xpobj import write_obj8

REG = {'domeA': (0, 0, 256, 1024), 'domeB': (260, 0, 256, 1024), 'deck': (520, 0, 512, 256), 'conc': (520, 260, 512, 256), 'shaft': (520, 520, 512, 400), 'red': (520, 924, 504, 48), 'white': (520, 976, 504, 48),
       'steel': (1036, 0, 900, 80), 'grey': (1036, 84, 900, 80), 'skirt': (1036, 168, 900, 200), 'door': (1036, 372, 200, 400), 'dark': (1240, 372, 64, 64), 'lred': (1308, 372, 64, 64), 'rubber': (1376, 372, 64, 64)}
K = Kit('radar_dome', REG, 2048, 1024, ('red', 'white', 'steel', 'grey', 'deck', 'conc'), 91)
RED, WHITE = (166, 44, 34), (212, 210, 202)


def grid(k, l, h): w, q = REG[k][2:]; return np.meshgrid((np.arange(w) + .5) / w * l, h - (np.arange(q) + .5) / q * h)


def textures():
    for k, (lo, hi, wd, ht) in (('domeA', (.13, .735, 1.53, 18.2)), ('domeB', (.0, .70, 1.15, 5.8))):
        K.paint(k, WHITE, 2.9, .03, 60, 0, 0); S = Skin(K, k); u, t = grid(k, wd, 1.); z = t * ht
        S.area(((t > hi) | (t < lo)).astype(float), np.array(RED, float) * (1 + K.n(k, 24)[..., None] * .05))
        e = np.minimum(u, wd - u); S.line(e - .03, .012, .35, 1.2); S.rivets(e - .06, z, .16, .010, .25)
        for q in np.arange(.125, 1, .125): S.line(z - q * ht, .010, .30, 1.0)
        S.dirt(np.clip(K.n(k, 60, 3) * .12 + (.3 - t) * .25 + .05, 0, .30), (126, 118, 100)); S.dirt(np.clip(.10 - e, 0, .1) * 2.2, (112, 106, 92))
    K.paint('red', RED, 1.6, .06, 70, 0, .25); K.paint('white', WHITE, 1.7, .06, 70, 0, .3); K.paint('steel', (150, 152, 148), 1.9, .07, 110, 110, .25); K.paint('grey', (104, 108, 106), 1.9, .08, 70, 0, .3)
    K.concrete('conc', (150, 147, 138), .5); K.paint('deck', (108, 110, 106), 1.9, .12, 60, 60); w, h = REG['deck'][2:]; y, x = np.mgrid[0:h, 0:w]; a = (((x // 8 + y // 8) % 2 == 0) & (np.abs((x % 8) - 4) + np.abs((y % 8) - 4) < 4)); K.cut(K.rgb, 'deck')[a] *= 1.2; K.cut(K.rel, 'deck')[:] += a * 1.2
    K.paint('shaft', (176, 176, 168), 1.8, .06, 70, 0, .3); S = Skin(K, 'shaft'); u, t = grid('shaft', 5., 4.); [S.line(t - q, .012, .45, 1.6) for q in (.02, 1.0, 2.0, 3.0)]; [S.line(u - q, .008, .3, 1.2) for q in (1.25, 3.75)]; S.dirt(np.clip(K.n('shaft', 40, 4) * .25 + .05, 0, .4), (118, 96, 74))
    K.paint('skirt', (158, 160, 154), 1.8, .06, 70, 0, .3); S = Skin(K, 'skirt'); u, t = grid('skirt', 9., 2.); [S.line(u - q, .012, .45, 1.6) for q in np.arange(.75, 9, .75)]; S.dirt(np.clip((.8 - t) * .3 + K.n('skirt', 40, 8) * .12, 0, .4), (118, 104, 82))
    K.paint('door', (112, 122, 118), 1.9, .05, 70); S = Skin(K, 'door'); u, t = grid('door', 1., 2.); e = np.minimum(np.minimum(u, 1 - u), np.minimum(t, 2 - t)); S.line(e - .06, .010, .7, 2.2); S.line(e - .20, .010, .25, -1.5); S.area(soft(np.hypot(u - .86, (t - 1.) * .4) - .03, .006) * 0 + (np.hypot(u - .86, (t - 1.) * .35) < .03) * .9, (160, 160, 156))
    for k, c, g in (('dark', (22, 22, 21), 15), ('lred', (176, 22, 16), 220), ('rubber', (40, 40, 39), 30)): K.fill(k, c, g)
    K.save()


# ---------------------------------------------------------------- купол
def dome(m, R, zc, zb, n, k, cap, bulge):
    """пелюстковий купол: куля R з центром zc, зріз знизу на zb, n пелюсток; cap - кут верхньої кришки"""
    lo = Z.LOW; g, q = (1, 9) if lo else (4, 26); n = n // 2 if lo else n; a0, a1 = math.asin((zb - zc) / R), math.pi / 2 - cap
    def pt(i, s, v): t = a0 + (a1 - a0) * v; r = R * (1 + bulge * (1 - (2 * s - 1) ** 2) * math.cos(t) ** .6); a = 2 * math.pi * (i + s) / n; return np.array([r * math.cos(t) * math.cos(a), r * math.cos(t) * math.sin(a), zc + r * math.sin(t)])
    def nm(i, s, v):
        h = 1e-3; s0, s1 = max(s - h, 0), min(s + h, 1); v0, v1 = max(v - h, 0), min(v + h, 1); w = np.cross(pt(i, s1, v) - pt(i, s0, v), pt(i, s, v1) - pt(i, s, v0)); return w / np.linalg.norm(w)
    for i in range(n):
        P = [[(pt(i, a / g, b / q), nm(i, a / g, b / q), Z.uv(k, .01 + .98 * a / g, .004 + .992 * b / q)) for a in range(g + 1)] for b in range(q + 1)]
        for b in range(q):
            for a in range(g):
                c = P[b][a], P[b][a + 1], P[b + 1][a + 1], P[b + 1][a]
                for e in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, *zip(*[c[x] for x in e]))
        if not lo: pipe(m, [tuple(pt(i, 0, b / 13) * 1.0 + nm(i, 0, b / 13) * .004) for b in range(14)], .0022 * R + .006, 'grey', 5, bend=0)
    rt, zt = R * math.cos(a1), zc + R * math.sin(a1); turn(m, [(rt * 1.10, zt - .06), (rt * 1.10, zt + .05), (rt * .98, zt + .10), (0, zt + .16)], 'red', (0, 0, 0), n=32); return rt, zt


def ring(m, r, z, rad, reg, n, seg=8): pipe(m, [(r * math.cos(a), r * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, n + 1)], rad, reg, seg, bend=0)


def rail(m, r, z, n, skip=()):
    """кругле огородження; skip - номери прольотів без нього"""
    for i in range(n):
        a, b = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n; p = lambda t, h: (r * math.cos(t), r * math.sin(t), z + h)
        if not Z.LOW or i % 2 == 0: pipe(m, [p(a, -.02), p(a, 1.08)], .020, 'steel', 6)
        if i in skip: continue
        for h, d in ((1.08, .022), (.56, .014)): pipe(m, [p(a, h), p(b, h)], d, 'steel', 6)
        if not Z.LOW: pipe(m, [p(a, .08), p(b, .08)], .012, 'steel', 5)


def annulus(m, r0, r1, z0, z1, n):
    """круглий настил із бортом"""
    A = np.linspace(0, 2 * math.pi, n + 1)
    for a, b in zip(A, A[1:]):
        p = lambda r, t, z: (r * math.cos(t), r * math.sin(t), z); s = r1 * 2 * math.sin((b - a) / 2) / 4
        face(m, [p(r0, a, z1), p(r1, a, z1), p(r1, b, z1), p(r0, b, z1)], (0, 0, 1), [Z.uv('deck', *q) for q in ((0, 0), (min((r1 - r0) / 4, 1), 0), (min((r1 - r0) / 4, 1), min(s, 1)), (0, min(s, 1)))]); face(m, [p(r0, b, z0), p(r1, b, z0), p(r1, a, z0), p(r0, a, z0)], (0, 0, -1), [Z.uv('grey', .5 + .1 * x, .5) for x in (0, 1, 1, 0)])
        c = (a + b) / 2; face(m, [p(r1, a, z0 - .12), p(r1, b, z0 - .12), p(r1, b, z1 + .10), p(r1, a, z1 + .10)], (math.cos(c), math.sin(c), 0), [Z.uv('steel', x * .2, y) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))])


def beacon(m, x, y, z, h=.35): pipe(m, [(x, y, z), (x, y, z + h)], .022, 'steel', 8); turn(m, [(.06, 0), (.07, .01), (.07, .07), (.055, .20), (.025, .24), (0, .245)], 'lred', (x, y, z + h), n=16)


# ---------------------------------------------------------------- вежа
def frame(m, r, n, H, tiers, rl, band, phase):
    """n стійок по колу r, яруси з кільцями й хрестами; band(i) - фарба ярусу"""
    A = [phase + 2 * math.pi * i / n for i in range(n)]; p = lambda i, z: (r * math.cos(A[i % n]), r * math.sin(A[i % n]), z); zs = np.linspace(.35, H - .35, tiers + 1)
    for i in range(n):
        x, y, _ = p(i, 0); w = rl * 4.2; box(m, x - w, x + w, y - w, y + w, -.15, .26, 'conc', .03); turn(m, [(0, .26), (rl * 2.6, .26), (rl * 2.6, .31), (rl * 1.05, .33)], 'steel', (x, y, 0), n=20)
        for k in range(8 if not Z.LOW else 0): a = k * math.pi / 4; turn(m, [(.022 + rl * .06, .31), (.022 + rl * .06, .36), (0, .36)], 'grey', (x + rl * 2. * math.cos(a), y + rl * 2. * math.sin(a), 0), n=6)
        for k, (z0, z1) in enumerate(zip(zs, zs[1:])):
            z0 = .26 if k == 0 else z0; z1 = H - .04 if k == tiers - 1 else z1; pipe(m, [p(i, z0), p(i, z1)], rl, band(k), 14)
            pipe(m, [p(i, z1 if k < tiers - 1 else H - .3), p(i + 1, z1 if k < tiers - 1 else H - .3)], rl * .62, band(k), 10)
            for a, b in ((i, i + 1), (i + 1, i)): pipe(m, [p(a, z0 + .12), p(b, z1 - .12)], rl * .42, band(k), 8)
            if not Z.LOW:
                c = np.array(p(i, (z0 + z1) / 2)) * .5 + np.array(p(i + 1, (z0 + z1) / 2)) * .5; d = np.array([c[0], c[1], 0]) / np.hypot(*c[:2]); turn(m, [(0, -.03), (rl * 1.5, -.03), (rl * 1.5, .03), (0, .03)], 'steel', tuple(c), tuple(d), 12, True)
                turn(m, [(rl * 1.02, -.10), (rl * 1.45, -.10), (rl * 1.45, .10), (rl * 1.02, .10)], 'steel', p(i, z1 if k < tiers - 1 else H - .3), n=16, hard=True)


def cage_ladder(m, x, y, z0, z1, d, top=1.0):
    """драбина з дугами; d = ±1 - бік дуг уздовж x"""
    for s in (-1, 1): pipe(m, [(x, y + s * .22, z0), (x, y + s * .22, z1 + top)], .022, 'steel', 8)
    if Z.LOW: return
    for z in np.arange(z0 + .3, z1, .30): pipe(m, [(x, y - .22, z), (x, y + .22, z)], .012, 'steel', 5)
    arc = [(x + d * .62 * math.sin(a), y - .34 * math.cos(a)) for a in np.linspace(.0, math.pi, 9)]
    for z in np.arange(z0 + 2.3, z1 + top, .9): pipe(m, [(x, y - .22, z), *[(a, b, z) for a, b in arc], (x, y + .22, z)], .012, 'steel', 5, bend=0)
    for i in (2, 4, 6): pipe(m, [(*arc[i], z0 + 2.3), (*arc[i], z1 + top - .1)], .010, 'steel', 5)


def large(m):
    """«Утьос-Т»"""
    lo = Z.LOW; H, R, RL = 17.0, 8.8, 6.3; frame(m, RL, 8, H, 4, .16, lambda k: 'steel', math.pi / 8); RB = 7.95; zb = H + 1.15
    n = 24 if lo else 48; turn(m, [(1.05, -.1), (1.05, .45), (.80, .50)], 'conc', (0, 0, 0), n=32)
    for k in range(4): turn(m, [(.82, .5 + 4.12 * k), (.82, 4.62 + 4.12 * k)], 'shaft', (0, 0, 0), n=14 if lo else 32); turn(m, [(.82, 4.42 + 4.12 * k), (.90, 4.42 + 4.12 * k), (.90, 4.56 + 4.12 * k), (.82, 4.56 + 4.12 * k)], 'grey', (0, 0, 0), n=14 if lo else 32, hard=True)
    P = [(-.40, .86, .55), (.40, .86, .55), (.40, .86, 2.45), (-.40, .86, 2.45)]; box(m, -.46, .46, .70, .852, .5, 2.52, 'grey', .01); face(m, P[::-1], (0, 1, 0), [Z.uv('door', *q) for q in ((0, 1), (1, 1), (1, 0), (0, 0))]); box(m, -.6, .6, .8, 1.5, .28, .48, 'conc', .02); box(m, -.6, .6, 1.5, 1.85, .02, .26, 'conc', .02)
    for z in (4.6, 8.7, 12.8) if not lo else (8.7,):                                          # розтяжки від стовпа до стійок
        for i in range(8): a = math.pi / 8 + i * math.pi / 4; pipe(m, [(.85 * math.cos(a), .85 * math.sin(a), z), (RL * math.cos(a), RL * math.sin(a), z)], .045, 'steel', 8)
    # балки під площадкою, кронштейни, настил, огорожа
    for i in range(16): a = math.pi / 8 + i * math.pi / 8; c, s = math.cos(a), math.sin(a); pipe(m, [(.8 * c, .8 * s, H - .18), (9.35 * c, 9.35 * s, H - .18)], .10, 'steel', 8); i % 2 or pipe(m, [(RL * c, RL * s, H - 2.0), (8.9 * c, 8.9 * s, H - .24)], .055, 'steel', 8)
    ring(m, 8.6, H - .22, .07, 'steel', n); annulus(m, .8, 9.45, H - .10, H, n); rail(m, 9.38, H, n if lo else 40)
    turn(m, [(RB, H), (RB, zb)], 'skirt', (0, 0, 0), n=n); turn(m, [(RB + .02, zb - .10), (RB + .20, zb - .10), (RB + .20, zb + .03), (RB - .05, zb + .05)], 'grey', (0, 0, 0), n=n, hard=True)
    zc = zb + math.sqrt(R * R - RB * RB); rt, zt = dome(m, R, zc, zb, 36, 'domeA', .12, .012)
    a = math.pi / 2; box(m, -.46, .46, RB - .10, RB + .05, H, H + 1.02, 'grey', .01); P = [(-.40, RB + .056, H + .04), (.40, RB + .056, H + .04), (.40, RB + .056, H + .98), (-.40, RB + .056, H + .98)]; face(m, P[::-1], (0, 1, 0), [Z.uv('door', *q) for q in ((0, 1), (1, 1), (1, 0), (0, 0))])
    for i in range(8) if not lo else (): a = math.pi / 8 * (2 * i + 1); c, s = math.cos(a), math.sin(a); turn(m, [(.20, -.05), (.20, .10), (.16, .12), (.14, .06), (0, .06)], 'grey', (RB * c, RB * s, H + .62), (c, s, 0), 18)
    rail(m, rt * .92, zt + .10, 12); pipe(m, [(0, 0, zt + .1), (0, 0, zt + 2.6)], .035, 'steel', 8); beacon(m, .35, 0, zt + .12, .9); beacon(m, -.35, 0, zt + .12, .9); [pipe(m, [(0, 0, zt + 2.2), (.5 * math.cos(b), .5 * math.sin(b), zt + .14)], .010, 'steel', 5) for b in (.5, 2.6, 4.7)]
    # драбина на площадку з проміжними майданчиками, кабелі вздовж стовпа
    x = 1.25; cage_ladder(m, x, 0, .05, H, 1, -.1); box(m, x - .10, x + .72, -.42, .42, H - .16, H - .09, 'grey', .01); [pipe(m, [(.80, s * .2, z), (x, s * .22, z)], .016, 'steel', 6) for z in (np.arange(1.5, H, 2.5) if not lo else ()) for s in (-1, 1)]
    for s in (-.25, 0, .25): pipe(m, [(s, -.94, .3), (s, -.94, H - .1)], .030, 'rubber', 6)


def weather(m):
    """метеорадар: куля на квадратній червоно-білій вежі"""
    lo = Z.LOW; H, R, RL = 12.0, 2.2, 2.1; frame(m, RL, 4, H, 6, .085, lambda k: 'red' if k % 2 == 0 else 'white', math.pi / 4); n = 16 if lo else 32
    for i in range(8): a = i * math.pi / 4; c, s = math.cos(a), math.sin(a); pipe(m, [(0, 0, H - .12), (2.75 * c, 2.75 * s, H - .12)], .05, 'red', 8)
    for i in range(4): a = math.pi / 4 + i * math.pi / 2; c, s = math.cos(a), math.sin(a); pipe(m, [(RL * c, RL * s, H - .9), (2.65 * c, 2.65 * s, H - .14)], .035, 'red', 8)
    annulus(m, 0.001, 2.85, H - .07, H, n); rail(m, 2.80, H, 16 if not lo else 8, skip=(0,)); turn(m, [(1.62, H), (1.62, H + .62)], 'white', (0, 0, 0), n=n); turn(m, [(1.62, H + .50), (1.80, H + .50), (1.80, H + .62), (1.60, H + .64)], 'red', (0, 0, 0), n=n, hard=True)
    zb = H + .62; zc = zb + math.sqrt(R * R - 1.62 ** 2); rt, zt = dome(m, R, zc, zb, 12, 'domeB', .10, .008)
    pipe(m, [(0, 0, zt + .1), (0, 0, zt + 1.3)], .018, 'steel', 8); [beacon(m, 1.98 * q, 1.98 * q, H + 1.07, .22) for q in (-1, 1)]
    P = [(-.32, -1.64, H + .05), (.32, -1.64, H + .05), (.32, -1.64, H + .56), (-.32, -1.64, H + .56)]; box(m, -.36, .36, -1.635, -1.45, H + .01, H + .60, 'grey', .01); face(m, P, (0, -1, 0), [Z.uv('door', *q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))])
    # драбина з дугами по грані x, кабельний канал, шафа внизу
    cage_ladder(m, 2.94, .55, .05, H, 1); [pipe(m, [(RL * math.cos(math.pi / 4), q, z), (2.94, q, z)], .020, 'steel', 6) for z in (np.linspace(.35, H - .35, 7) if not lo else ()) for q in (.33, .77)]; [pipe(m, [(2.70, q, H - .03), (2.94, q, H - .03)], .022, 'steel', 6) for q in (.33, .77)]; [pipe(m, [(2.80 * math.cos(b), 2.80 * math.sin(b), H + h), (2.94, q, H + h)], .016, 'steel', 6) for b, q in ((0, .33), (math.pi / 8, .77)) for h in (.56, .95)]
    box(m, -.12, .12, -1.62, -1.50, .3, H - .1, 'grey', .01); box(m, -.55, .55, -1.45, -.75, -.10, .18, 'conc', .02); box(m, -.45, .45, -1.40, -.85, .18, 1.75, 'grey', .03); hi = not lo
    if hi: box(m, -.47, .47, -1.43, -.82, 1.75, 1.80, 'grey', .01); [box(m, q - .02, q + .02, -1.42, -1.40, .95, 1.10, 'steel', .005) for q in (-.06, .06)]; box(m, -.008, .008, -1.404, -1.39, .24, 1.70, 'dark', .001)


def main():
    K.bind(); textures()
    for name, fn, far in (('radar_dome_large', large, 12000), ('radar_weather', weather, 6000)):
        lods = []
        for low, a, b in ((False, 0, 500), (True, 500, far)): Z.LOW = low; K.bind(); E._k[0] = 5; m = Mesh(); fn(m); lods.append((a, b, [(m, [])]))
        Z.LOW = False; write_obj8(object_path('navaids/%s.obj' % name), lods, '../../textures/radar_dome.png', '../../textures/radar_dome_NML.png'); V = np.array([p[0] for t in lods[0][2][0][0].tris for p in t]); print(name, [len(q[2][0][0].tris) for q in lods], V.min(0).round(2), V.max(0).round(2))


if __name__ == '__main__': main()
