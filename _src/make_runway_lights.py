"""Ліхтарі смуги й руління (masts/runway_light_*, taxi_light_blue, threshold_light_*, flush_light_*, portable_light_*).

Вигляд - за фото ліхтарів радянського й пострадянського типу (бокові вогні з конічною основою, ліхтарі системи «Курс-1», прожекторні вогні входу, переносні на тринозі; лише перегляд).
Припущення: розміри виведено з фото (похибка до 15 %), плита під ліхтарями, заглиблений ліхтар і батарея переносного узагальнені; написів немає.
Світла немає: вогні смуги й руління X-Plane малює сам із даних WED. Прожектори дивляться на південь, тож курс об'єкта = посадковий курс.
Осі: x праворуч, y вперед, z вгору. Запуск: python make_runway_lights.py [тека виводу]
Варіанти, що світяться (_lit), робить make_lit_variants.py."""
import math

import numpy as np

import make_skp11 as Z
from asset_kit import Kit, face, moved, turn
from make_stand_equipment import box, pipe
from xpobj import Mesh

COL = {'white': (222, 226, 226), 'green': (14, 112, 70), 'red': (168, 22, 18), 'blue': (18, 46, 158), 'yellow': (226, 158, 20)}
REG = {'orange': (0, 0, 1024, 96), 'red': (0, 100, 512, 60), 'white': (516, 100, 508, 60), 'zinc': (0, 164, 512, 60), 'steel': (516, 164, 300, 60), 'black': (820, 164, 60, 60), 'bulb': (884, 164, 60, 60), 'conc': (0, 228, 280, 280)}
for i, k in enumerate(COL): REG['g_' + k] = (284 + i * 68, 228, 64, 64); REG['lens_' + k] = (284 + i * 132, 296, 128, 128)
K = Kit('runway_lights', REG, 1024, 512, ('orange', 'red', 'white', 'zinc', 'steel'), 41)
V = np.array


def textures():
    K.paint('orange', (212, 92, 20), 2.1, .06, 110, 0, .12); K.paint('red', (184, 34, 26), 2.2, .05, 110); K.paint('white', (220, 218, 210), 2.2, .05, 110); K.paint('zinc', (150, 154, 154), 2.3, .06, 100, 110); K.paint('steel', (112, 114, 112), 2.0, .06, 100, 150)
    K.concrete('conc', (150, 147, 138), .4); K.fill('black', (28, 28, 28), 45); K.fill('bulb', (240, 236, 214), 220)
    for k, c in COL.items():
        K.fill('g_' + k, c, 245, 0, 0, 0); K.cut(K.alpha, 'g_' + k)[:] = 70 if k == 'white' else 205
        n = 'lens_' + k; K.fill(n, V(c) * (.9 if k == 'white' else .85), 240, 40, 0, 0); h = 128; y, x = np.mgrid[0:h, 0:h]; r = np.hypot(x - 64, y - 64); K.blend(n, np.clip(1.5 - np.abs((r % 9) - 4.5), 0, 1) * .40, V(c) * .35); K.blend(n, np.clip(1 - r / 34, 0, 1) * .30, (255, 255, 244))
    K.save(1, alpha=True)


def bolt(m, p, ax, r, h):
    if not Z.LOW: p = V(p, float); pipe(m, [p, p + V(ax, float) * h], r, 'steel', 6)


def slab(m, r=.30): turn(m, [(r, -.12), (r, .018), (r - .012, .030), (0, .031)], 'conc', n=28, hard=40)


def cable(m, y0, z0=.05, x=.0): pipe(m, [(x, y0, z0), (x + .02, y0 + .10, .045), (x + .05, y0 + .22, .012), (x + .03, y0 + .34, -.04)], .009, 'black', 8, bend=.06)


def ring(m, r, z, n, s=.007, h=.010): [bolt(m, (r * math.cos(t), r * math.sin(t), z), (0, 0, 1), s, h) for t in np.arange(n) * 2 * math.pi / n + .3] if not Z.LOW else None


def bulb(m, z): turn(m, [(.016, z), (.016, z + .03), (.013, z + .034), (.016, z + .05), (.019, z + .07), (.014, z + .088), (0, z + .093)], 'bulb', n=14)


# ---------------------------------------------------------------- боковий вогонь на конічній основі
def edge(m, col):
    turn(m, [(.215, 0), (.215, .022), (.205, .034), (.135, .070), (.088, .098), (.078, .110), (.050, .111)], 'orange', n=40, hard=30); turn(m, [(.066, .105), (.070, .13), (.094, .235), (.096, .315), (.090, .322), (0, .323)], 'orange', n=8, hard=20)
    for t in np.arange(4) * math.pi / 2 + .5: turn(m, [(.024, .050), (.024, .062), (.012, .064), (.012, .072), (0, .073)], 'steel', (.165 * math.cos(t), .165 * math.sin(t), 0), n=12)
    turn(m, [(.099, .300), (.101, .303), (.101, .334), (.097, .338), (.080, .339)], 'red', n=32); bulb(m, .322); cable(m, .19)
    if not Z.LOW:
        for t in (0, math.pi): x, y = .104 * math.cos(t), .104 * math.sin(t); box(m, x - .008, x + .008, y - .012, y + .012, .296, .350, 'steel', .002)


def edge_glass(m, col):
    turn(m, [(.086, .338), (.087, .362), (.080, .372), (.066, .378), (.064, .405), (.056, .436), (.034, .458), (0, .464)], 'g_' + col, n=32, hard=50)


# ---------------------------------------------------------------- ліхтар зі ступінчастим ковпаком
def kurs(m, col, base=True):
    if base: slab(m); [box(m, .055 * math.cos(t) - .012, .055 * math.cos(t) + .012, .055 * math.sin(t) - .012, .055 * math.sin(t) + .012, .02, .085, 'steel', .002) for t in np.arange(3) * 2 * math.pi / 3 + .5]
    turn(m, [(0, .062), (.050, .064), (.082, .085), (.090, .120), (.092, .178), (.104, .180), (.104, .192), (.092, .194), (.097, .215), (.097, .262), (.088, .280), (.070, .288), (.070, .300), (.104, .302), (.104, .322), (.094, .326), (.094, .352), (.104, .354), (.104, .370), (.082, .374), (0, .375)], 'orange', n=36, hard=30)
    for x in (-1, 1): turn(m, [(.040, 0), (.040, .030), (.047, .031), (.047, .040), (.030, .042), (.030, .062), (0, .063)], 'orange' if x > 0 else 'black', (x * .085, 0, .238), (x, 0, 0), 20); pipe(m, [(x * .14, 0, .238), (x * .19, .01, .235), (x * .24, .05, .08), (x * .30, .10, -.03)], .010, 'black', 8, bend=.05)
    if not Z.LOW:
        for t in np.arange(6) * math.pi / 3 + .26:
            c, s = math.cos(t), math.sin(t); pipe(m, [(.099 * c, .099 * s, .302), (.099 * c, .099 * s, .380)], .0055, 'steel', 6); bolt(m, (.099 * c, .099 * s, .370), (0, 0, 1), .009, .008); bolt(m, (.098 * c, .098 * s, .192), (0, 0, 1), .006, .006)
        for t in (math.pi / 2, -math.pi / 2): s = math.sin(t); box(m, -.018, .018, *sorted((s * .088, s * .116)), .300, .372, 'steel', .004)
    bulb(m, .374)


def kurs_glass(m, col, base=True):
    p = []; r = .079
    for k in range(6): z = .374 + k * .027; p += [(r - .003 * k, z), (r - .003 * k - .001, z + .022), (r - .003 * k - .006, z + .0255)]
    turn(m, p + [(.050, .546), (.030, .556), (0, .559)], 'g_' + col, n=32, hard=40)


# ---------------------------------------------------------------- прожекторний вогонь на вилці
def head(m, col, c, tilt=4., r=.130):
    """круглий корпус лицем на південь: ребра охолодження, обід із защіпками, рифлене скло"""
    a = math.radians(tilt); q = V([0, -math.cos(a), math.sin(a)]); c = V(c); up = V([0, math.sin(a), math.cos(a)]); lens = 'lens_' + col
    turn(m, [(0, -.150), (.040, -.147), (.078, -.130), (.104, -.095), (.116, -.050), (.118, .010), (.132, .014), (.137, .022), (.137, .040), (.130, .048), (.121, .049)], 'orange', tuple(c), tuple(q), 40, 34)
    Z.revolve(m, [(0, .043), (.122, .043)], c, q, lambda p, n, cc: Z.uv(lens, np.dot(p - c, (1, 0, 0)) / .25 + .5, np.dot(p - c, up) / .25 + .5), 13 if Z.LOW else 40, caps=False, face=1)
    if Z.LOW: return
    for t in np.arange(6) * math.pi / 3 + .52: e = V([math.cos(t), 0, 0]) + up * math.sin(t); p = c + e * .139 + q * .026; box(m, p[0] - .010, p[0] + .010, p[1] - .020, p[1] + .020, p[2] - .010, p[2] + .010, 'steel', .003)
    for k in range(4): Z.revolve(m, [(.1165, -.052 + k * .016), (.122, -.050 + k * .016), (.122, -.046 + k * .016), (.1165, -.044 + k * .016)], c, q, lambda p, n, cc: Z.uv('orange', .5, .5), 36, caps=False)


def yoke(m, z0, zc):
    """вилка з шарнірами: стійки обабіч корпуса"""
    pipe(m, [(-.153, 0, zc + .02), (-.153, 0, z0 + .03), (.153, 0, z0 + .03), (.153, 0, zc + .02)], .013, 'orange', 10, bend=.05)
    for s in (-1, 1): turn(m, [(.022, 0), (.022, .030), (.012, .032), (.012, .046), (0, .047)], 'steel', (s * .120, 0, zc), (s, 0, 0), 14)


def projector(m, col):
    slab(m, .26); turn(m, [(.120, .03), (.120, .042), (.050, .055), (.040, .075), (.040, .155), (.052, .160), (.052, .182), (0, .184)], 'orange', n=28, hard=34); ring(m, .098, .042, 4, .009, .012)
    yoke(m, .16, .350); head(m, col, (0, .02, .350)); pipe(m, [(0, .155, .325), (0, .21, .29), (0, .17, .12), (.02, .24, .035), (.02, .36, -.03)], .009, 'black', 8, bend=.05)


# ---------------------------------------------------------------- заглиблений вогонь
def flush(m, col):
    turn(m, [(.170, -.05), (.170, .004), (.160, .010), (.120, .026), (.070, .032), (0, .033)], 'steel', n=40, hard=30); ring(m, .145, .0155, 8, .008, .005)
    for s in (-1, 1):                                                                        # віконця з обох боків
        box(m, -.034, .034, *sorted((s * .052, s * .112)), .020, .0375, 'steel', .006); face(m, [(x, s * .1125, z) for x, z in ((-.026, .0235), (.026, .0235), (.026, .034), (-.026, .034))], V([0, s, 0.]), [Z.uv('lens_' + col, u, v) for u, v in ((.2, .4), (.8, .4), (.8, .6), (.2, .6))])
    turn(m, [(.205, -.05), (.205, .002), (.168, .003)], 'black', n=40)


# ---------------------------------------------------------------- переносний вогонь на тринозі
def tripod(m, h, reg, r):
    turn(m, [(0, h - .07), (.042, h - .068), (.046, h - .05), (.046, h - .005), (.036, h), (0, h + .001)], reg, n=20); pipe(m, [(0, 0, h * .42), (0, 0, h - .03)], .015, 'steel', 10)
    turn(m, [(.026, h * .42), (.026, h * .42 + .04), (.015, h * .42 + .042)], reg, n=16)
    for t in np.arange(3) * 2 * math.pi / 3 + math.pi / 6:
        c, s = math.cos(t), math.sin(t); P = lambda q: V([c * (.045 + (r - .045) * q), s * (.045 + (r - .045) * q), (h - .045) * (1 - q)]); pipe(m, [tuple(P(0)), tuple(P(.58))], .015, reg, 10); pipe(m, [tuple(P(.55)), tuple(P(.985))], .010, 'steel', 8)
        k = P(.57); pipe(m, [tuple(P(.545)), tuple(P(.60))], .019, 'black', 10); turn(m, [(.028, 0), (.028, .010), (.010, .012)], 'steel', tuple(P(1) * V([1, 1, 0])), n=14); pipe(m, [(c * .022, s * .022, h * .42 + .02), tuple(P(.5))], .007, 'steel', 6)


def portable(m, col):
    """круговий вогонь на тринозі з батареєю в ручці"""
    h = .62; tripod(m, h, 'white', .30); turn(m, [(.036, h - .004), (.040, h), (.040, h + .012), (.034, h + .014), (.034, h + .150), (.052, h + .165), (.060, h + .170), (.060, h + .205), (.054, h + .212), (0, h + .213)], 'red', n=24, hard=34)
    m.tris += moved(made_bulb(), z=h + .211).tris
    if not Z.LOW: [pipe(m, [(.062 * math.cos(t), .062 * math.sin(t), h + .19), (.062 * math.cos(t), .062 * math.sin(t), h + .33), (0, 0, h + .375)], .0035, 'steel', 6, bend=.04) for t in np.arange(4) * math.pi / 2]


def made_bulb(): q = Mesh(); bulb(q, 0); return q


def portable_glass(m, col): h = .62; turn(m, [(.050, h + .212), (.051, h + .300), (.044, h + .325), (.024, h + .340), (0, h + .344)], 'g_' + col, n=24, hard=40)


def flood(m, col):
    """прожектор на тринозі 1,3 м з кабелем і акумуляторним ящиком"""
    h = 1.15; tripod(m, h, 'orange', .52); turn(m, [(.030, h), (.030, h + .050), (0, h + .051)], 'steel', n=16); yoke(m, h + .02, h + .22); head(m, col, (0, .02, h + .22), 3.)
    box(m, .22, .58, .34, .58, .015, .29, 'orange', .015); box(m, .21, .59, .33, .59, .265, .305, 'orange', .012); [box(m, x - .03, x + .03, .34, .58, 0, .02, 'black', .004) for x in (.28, .52)]
    pipe(m, [(.31, .46, .303), (.31, .46, .345), (.49, .46, .345), (.49, .46, .303)], .009, 'steel', 8, bend=.03); [box(m, x - .012, x + .012, .318, .345, .235, .290, 'steel', .003) for x in (.30, .50)]
    pipe(m, [(0, .160, h + .210), (0, .25, h + .10), (.04, .24, .50), (.14, .26, .02), (.17, .40, .012), (.17, .46, .10), (.225, .46, .14)], .009, 'black', 8, bend=.10)


def main():
    K.bind(); textures(); L = ((False, 0, 40), (True, 40, 350))
    K.export('masts/runway_light_white', edge, L, glass=edge_glass, col='white'); K.export('masts/runway_light_yellow', edge, L, glass=edge_glass, col='yellow')
    for n, c in (('runway_light_stepped_white', 'white'), ('threshold_light_green', 'green'), ('runway_end_light_red', 'red'), ('taxi_light_blue', 'blue')): K.export('masts/' + n, kurs, L, glass=kurs_glass, col=c)
    for c in ('green', 'red', 'white'): K.export('masts/projector_light_' + c, projector, L, col=c)
    for c in ('white', 'green', 'red'): K.export('masts/flush_light_' + c, flush, L, col=c)
    for c in ('white', 'green', 'red'): K.export('masts/portable_light_' + c, portable, L, glass=portable_glass, col=c)
    K.export('masts/portable_floodlight', flood, ((False, 0, 60), (True, 60, 600)), col='white')


if __name__ == '__main__': main()
