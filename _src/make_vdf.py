"""Автоматичний радіопеленгатор типу АРП-95: щогла з кільцем 16 диполів (navaids/vdf_antenna) і апаратна (navaids/vdf_shelter).

Форма - за чотирма фото (щогла з апаратною, антена знизу); лише перегляд. Масштаб узято від дверей апаратної (2,0 м): кільце 4,4 м, площина антени на 8,4 м, похибка до 10 %.
Припущення: низ диполів, анкери, внутрішній кабель, дах і права стіна апаратної. Осі: x праворуч, y вперед, z вгору. Запуск: python make_vdf.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
import make_stand_equipment as E
from airframe import Skin
from asset_kit import Kit, Mesh, face, turn
from library_paths import object_path
from make_stand_equipment import box, pipe
from xpobj import write_obj8

REG = {'side': (0, 0, 1024, 800), 'end': (0, 804, 820, 800), 'front': (824, 804, 820, 800), 'door': (1028, 0, 380, 800), 'roof': (1412, 0, 632, 500), 'red': (1412, 504, 632, 60), 'white': (1412, 568, 632, 60), 'steel': (1412, 632, 632, 60), 'grey': (1412, 696, 632, 60),
       'ac': (1648, 804, 396, 300), 'conc': (1648, 1108, 396, 396), 'dark': (1648, 1508, 64, 64), 'lred': (1716, 1508, 64, 64), 'rubber': (1784, 1508, 64, 64), 'yellow': (1852, 1508, 64, 64)}
K = Kit('vdf', REG, 2048, 1608, ('red', 'white', 'steel', 'grey', 'roof', 'conc'), 47)
RED, WHITE = (164, 34, 28), (214, 213, 206); L, W, H, B = 3.0, 2.4, 2.45, .48


def grid(k, l, h): w, q = REG[k][2:]; return np.meshgrid((np.arange(w) + .5) / w * l, h - (np.arange(q) + .5) / q * h)


def textures():
    for k, l, n in (('side', L, 5), ('end', W, 3), ('front', W, 3)):
        K.paint(k, WHITE, 2.1, .04, 60, 0, .12); S = Skin(K, k); u, t = grid(k, l, H); i = np.floor(u / l * n).astype(int); S.area((i % 2 == 0).astype(float), np.array(RED, float) * (1 + K.n(k, 24)[..., None] * .05))
        for q in np.arange(.22, H - .1, .22): S.line(t - q, .011, .30, 1.6)
        S.dirt(np.clip((.5 - t) * .35 + K.n(k, 50, 6) * .10 + .03, 0, .32), (112, 100, 82)); S.dirt(np.clip((t - H + .16) * .9, 0, .12), (90, 86, 78))
    K.paint('door', WHITE, 2.2, .04, 60, 0, .1); S = Skin(K, 'door'); u, t = grid('door', .95, 2.0); e = np.minimum(np.minimum(u, .95 - u), np.minimum(t, 2 - t)); S.line(e - .035, .010, .7, 2.2); S.line(e - .15, .008, .25, -1.4); S.dirt(np.clip((.4 - t) * .4 + K.n('door', 50, 6) * .08, 0, .3), (112, 100, 82))
    S.area(((np.abs(u - .475) < .11) & (np.abs(t - 1.55) < .075)).astype(float), (222, 186, 40)); S.line(np.maximum(np.abs(u - .475) - .11, np.abs(t - 1.55) - .075), .006, .6, 0)
    K.paint('roof', (150, 150, 144), 1.8, .07, 70, 0, .3); S = Skin(K, 'roof'); u, t = grid('roof', L, W); [S.line(u - q, .012, .35, 1.6) for q in np.arange(.2, L, .2)]; S.dirt(np.clip(K.n('roof', 50) * .25 + .08, 0, .4), (110, 98, 78))
    K.paint('red', RED, 1.6, .06, 70, 0, .2); K.paint('white', WHITE, 1.6, .05, 70, 0, .2); K.paint('steel', (160, 162, 160), 2.0, .07, 110, 110, .1); K.paint('grey', (118, 121, 120), 1.9, .07, 70, 0, .2); K.concrete('conc', (152, 149, 140), .5)
    K.paint('ac', (206, 206, 198), 2.4, .04, 60); S = Skin(K, 'ac'); u, t = grid('ac', .82, .60); r = np.hypot(u - .33, t - .30); S.area((r < .23).astype(float), (40, 42, 42)); [S.line(r - q, .005, -.6, -1.2) for q in np.arange(.05, .24, .03)]; S.line(u - .64, .006, .5, 1.5); S.line(r - .24, .008, .4, 1.5)
    for k, c, g in (('dark', (24, 24, 23), 18), ('lred', (176, 22, 16), 220), ('rubber', (38, 38, 37), 30), ('yellow', (206, 160, 30), 90)): K.fill(k, c, g)
    K.save()


def beacon(m, x, y, z): turn(m, [(.05, 0), (.06, .01), (.06, .06), (.048, .17), (.02, .21), (0, .215)], 'lred', (x, y, z), n=16)


def antenna(m):
    lo = Z.LOW; ZA, RA = 8.40, 2.20; box(m, -.65, .65, -.65, .65, -.15, .16, 'conc', .03)
    # тригранна ґратка з двох секцій
    w = .27; A = [math.pi / 2 + i * 2 * math.pi / 3 for i in range(3)]; p = lambda i, z: (w * math.cos(A[i % 3]), w * math.sin(A[i % 3]), z)
    for i in range(3):
        x, y, _ = p(i, 0); box(m, x - .085, x + .085, y - .085, y + .085, .16, .18, 'steel', .003)
        for a, b in ((-1, -1), (1, 1), (-1, 1), (1, -1)) if not lo else (): turn(m, [(.013, .18), (.013, .205), (0, .205)], 'steel', (x + a * .06, y + b * .06, 0), n=6)
    for z0, z1, c, n in ((.18, 3.55, 'red', 7), (3.58, 6.05, 'white', 5)):
        zs = np.linspace(z0 + .10, z1 - .10, n + 1)
        for i in range(3):
            pipe(m, [p(i, z0), p(i, z1)], .030, c, 10)
            for k, z in enumerate(zs):
                if k in (0, n) or not lo and k % 2 == 0: pipe(m, [p(i, z), p(i + 1, z)], .013, c, 6)
                if k < n: a, b = (i, i + 1) if k % 2 else (i + 1, i); pipe(m, [p(a, z), p(b, zs[k + 1])], .013, c, 6)
    for z in (3.565, 6.06): turn(m, [(0, -.018), (.34, -.018), (.34, .018), (0, .018)], 'steel', (0, 0, z), n=24, hard=True)
    # конус, труба, маточина
    turn(m, [(.17, 6.08), (.17, 6.12), (.135, 6.14), (.075, 6.95), (.060, 7.05), (.060, ZA - .12)], 'red', (0, 0, 0), n=20); turn(m, [(.085, 7.02), (.085, 7.09)], 'steel', (0, 0, 0), n=20, hard=True)
    turn(m, [(.06, ZA - .30), (.11, ZA - .28), (.15, ZA - .10), (.34, ZA - .085), (.35, ZA - .07), (.35, ZA + .07), (.33, ZA + .085), (.12, ZA + .10), (.10, ZA + .17), (0, ZA + .18)], 'grey', (0, 0, 0), n=32)
    for i in range(16):
        a = 2 * math.pi * (i + .5) / 16; c, s = math.cos(a), math.sin(a); e = lambda r, z=ZA: (r * c, r * s, z)
        pipe(m, [e(.30), e(1.62)], .030, 'red', 10); pipe(m, [e(1.58), e(RA - .05)], .026, 'white', 10); turn(m, [(.040, -.04), (.040, .04)], 'steel', e(1.60), (c, s, 0), 12, True)
        turn(m, [(0, -.065), (.045, -.06), (.05, 0), (.045, .06), (0, .065)], 'dark', e(RA), n=12); turn(m, [(.038, -.03), (.038, .03)], 'dark', e(RA - .05), (c, s, 0), 12, True)
        for d in (-1, 1): pipe(m, [e(RA, ZA + d * .05), e(RA, ZA + d * 1.0)], .0125, 'steel', 8); lo or turn(m, [(.019, -.02), (.019, .02), (0, .03)], 'dark', e(RA, ZA + d * 1.0), (0, 0, d), 8)
        if not lo: turn(m, [(.014, 0), (.014, .012), (0, .012)], 'steel', e(.26, ZA + .085), n=6); turn(m, [(.045, -.02), (.045, .02)], 'steel', e(.37), (c, s, 0), 12, True)
    # громовідвід, загороджувальні вогні, кабель і заземлення
    pipe(m, [(0, 0, ZA + .16), (0, 0, ZA + 1.25)], .012, 'steel', 8)
    for s in (-1, 1): pipe(m, [(s * .20, 0, 6.08), (s * .42, 0, 6.14), (s * .42, 0, 6.42)], .014, 'steel', 8); beacon(m, s * .42, 0, 6.42)
    pipe(m, [(.03, .0, .17), (.03, .0, 6.06)], .022, 'rubber', 8); box(m, -.10, .10, -.10, .06, 1.15, 1.55, 'grey', .012); [box(m, -.235, .235, -.128, -.112, z - .012, z + .012, 'steel', .003) for z in (1.22, 1.48)]; box(m, -.04, .04, -.115, -.095, 1.2, 1.5, 'steel', .003); pipe(m, [(.03, 0, .24), (.10, -.13, .20), (.30, -.42, .19), (.46, -.58, .185), (.50, -.72, -.05)], .022, 'rubber', 8); pipe(m, [(-.24, -.16, .5), (-.30, -.3, .20), (-.5, -.5, .175), (-.62, -.68, -.05)], .006, 'steel', 6)


def wall(m, a, b, z0, z1, n, k):
    """стіна від a до b (погляд ззовні, зліва направо)"""
    face(m, [(*a, z0), (*b, z0), (*b, z1), (*a, z1)], n, [Z.uv(k, *q) for q in ((.002, .002), (.998, .002), (.998, .998), (.002, .998))])


def shelter(m):
    """довга вісь по y; двері в торці -y, кондиціонер у торці +y"""
    lo = Z.LOW; x, y, z0, z1 = W / 2, L / 2, B, B + H
    for s in (-1, 1): box(m, -x - .05, x + .05, s * (y - .20) - .20, s * (y - .20) + .20, -.15, B - .10, 'conc', .02); box(m, s * (x - .08) - .06, s * (x - .08) + .06, -y, y, B - .10, B, 'grey', .006)
    wall(m, (-x, -y), (x, -y), z0, z1, (0, -1, 0), 'front'); wall(m, (x, y), (-x, y), z0, z1, (0, 1, 0), 'end'); wall(m, (x, -y), (x, y), z0, z1, (1, 0, 0), 'side'); wall(m, (-x, y), (-x, -y), z0, z1, (-1, 0, 0), 'side')
    face(m, [(-x, y, z0), (x, y, z0), (x, -y, z0), (-x, -y, z0)], (0, 0, -1), [Z.uv('grey', .5 + .1 * a, .5) for a in (0, 1, 1, 0)])
    X, Y, zr = x + .07, y + .07, z1 + .10; face(m, [(-X, -Y, zr), (X, -Y, zr), (X, Y, zr), (-X, Y, zr)], (0, 0, 1), [Z.uv('roof', *q) for q in ((0, 0), (0, 1), (1, 1), (1, 0))]); face(m, [(-X, Y, z1 - .02), (X, Y, z1 - .02), (X, -Y, z1 - .02), (-X, -Y, z1 - .02)], (0, 0, -1), [Z.uv('grey', .5 + .1 * a, .5) for a in (0, 1, 1, 0)])
    for s in (-1, 1): box(m, -X, X, s * Y - .02, s * Y + .02, z1 - .03, zr + .02, 'red', .006); box(m, s * X - .02, s * X + .02, -Y, Y, z1 - .03, zr + .02, 'red', .006)
    for a in (-1, 1):
        for b in (-1, 1): box(m, a * x - .045, a * x + .045, b * y - .045, b * y + .045, z0 - .02, z1, 'red', .008); lo or turn(m, [(.030, -.010), (.042, 0), (.030, .010), (.020, 0)], 'steel', (a * (x - .12), b * (y - .12), zr + .04), (1, 0, 0), 12)
    for s in (-1, 1): box(m, -x, x, s * (y + .012) - .02, s * (y + .012) + .02, z0 - .02, z0 + .07, 'red', .006); box(m, s * (x + .012) - .02, s * (x + .012) + .02, -y, y, z0 - .02, z0 + .07, 'red', .006)
    # двері, козирок, ганок зі сходами
    d, zd = -y - .035, z0 + .09; box(m, -.525, .525, d + .004, -y + .01, zd - .03, zd + 2.04, 'grey', .006); face(m, [(-.475, d, zd), (.475, d, zd), (.475, d, zd + 2.0), (-.475, d, zd + 2.0)], (0, -1, 0), [Z.uv('door', *q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))])
    box(m, -.62, .62, -y - .42, -y + .0, zd + 2.10, zd + 2.13, 'red', .006); [box(m, s * .56 - .012, s * .56 + .012, -y - .34, -y, zd + 2.06, zd + 2.10, 'red', .004) for s in (-1, 1)]
    if not lo:
        pipe(m, [(.36, d, zd + .95), (.36, d - .05, zd + .95), (.36, d - .05, zd + 1.10), (.36, d, zd + 1.10)], .011, 'steel', 8); [turn(m, [(.016, -.07), (.016, .07), (0, .075)], 'steel', (-.49, d - .008, zd + q), n=10) for q in (.3, 1.0, 1.7)]
        turn(m, [(.07, 0), (.085, .02), (.085, .06), (.06, .10), (0, .11)], 'white', (.78, -y - .005, zd + 1.95), (0, -1, 0), 20)
    box(m, -.60, .60, -y - .86, -y - .05, zd - .10, zd - .06, 'steel', .006); [box(m, s * .57 - .025, s * .57 + .025, -y - .84, -y - .79, -.10, zd - .10, 'steel', .005) for s in (-1, 1)]
    for k in (1, 2): box(m, -.45, .45, -y - .86 - .24 * k, -y - .62 - .24 * k + .02, zd - .10 - .17 * k, zd - .07 - .17 * k, 'steel', .005)
    for s in (-1, 1): pipe(m, [(s * .47, -y - .86, zd - .09), (s * .47, -y - 1.42, -.05)], .022, 'steel', 8)
    pipe(m, [(-.57, -y - .10, zd - .07), (-.57, -y - .10, zd + .92), (-.57, -y - .82, zd + .92), (-.57, -y - .82, zd - .07)], .018, 'steel', 8, bend=.06); pipe(m, [(-.57, -y - .10, zd + .42), (-.57, -y - .82, zd + .42)], .012, 'steel', 6)
    # кондиціонер у клітці на торці +y
    y0, zc = y + .01, z0 + 1.45; box(m, -.41, .41, y0 + .05, y0 + .35, zc, zc + .60, 'white', .015); face(m, [(.40, y0 + .352, zc + .01), (-.40, y0 + .352, zc + .01), (-.40, y0 + .352, zc + .59), (.40, y0 + .352, zc + .59)], (0, 1, 0), [Z.uv('ac', *q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))])
    for q in (-.30, .30): box(m, q - .02, q + .02, y0, y0 + .40, zc - .04, zc, 'red', .004); pipe(m, [(q, y0, zc - .34), (q, y0 + .36, zc - .03)], .014, 'red', 8)
    for z in (zc - .06, zc - .40): box(m, -x, x, y0 - .005, y0 + .035, z - .02, z + .02, 'red', .004)
    if not lo:
        for q in np.linspace(-.48, .48, 11): pipe(m, [(q, y0, zc + .68), (q, y0 + .44, zc + .68), (q, y0 + .44, zc - .05)], .005, 'red', 5, bend=0)
        for z in np.linspace(zc - .05, zc + .68, 8): pipe(m, [(-.48, y0, z), (-.48, y0 + .44, z), (.48, y0 + .44, z), (.48, y0, z)], .005, 'red', 5, bend=0)
    # решітка під підлогою, вентиляція, кабельний ввід, ящик, вогонь
    for s in (-1, 1):
        for a, b in ((-1.06, -.02), (.02, 1.06)) if not lo else (): [pipe(m, [(s * (x - .02), a, z), (s * (x - .02), b, z)], .012, 'white', 6) for z in (.05, .34)]; [pipe(m, [(s * (x - .02), q, .05), (s * (x - .02), q, .34)], .007, 'white', 5) for q in np.linspace(a, b, 10)]
    for z, yy in ((z0 + .45, .7), (z0 + 2.05, -.7)):
        box(m, x, x + .03, yy - .17, yy + .17, z - .13, z + .13, 'grey', .006)
        for q in np.linspace(-.09, .09, 5) if not lo else (): box(m, x + .03, x + .045, yy - .14, yy + .14, z + q - .004, z + q + .012, 'steel', .002)
    box(m, -x - .20, -x, .45, .95, z0 + .75, z0 + 1.45, 'grey', .02); [pipe(m, [(-x - .10, q, z0 + .76), (-x - .10, q, -.05)], .022, 'rubber', 8) for q in (.58, .70, .82)]; lo or box(m, -x - .215, -x - .2, .66, .74, z0 + 1.08, z0 + 1.16, 'yellow', .002)
    pipe(m, [(x - .2, -y + .25, zr), (x - .2, -y + .25, zr + .45)], .016, 'steel', 8); beacon(m, x - .2, -y + .25, zr + .45)


def main():
    K.bind(); textures()
    for name, fn, far in (('vdf_antenna', antenna, 4000), ('vdf_shelter', shelter, 4000)):
        lods = []
        for low, a, b in ((False, 0, 350), (True, 350, far)): Z.LOW = low; K.bind(); E._k[0] = 5; m = Mesh(); fn(m); lods.append((a, b, [(m, [])]))
        Z.LOW = False; write_obj8(object_path('navaids/%s.obj' % name), lods, '../../textures/vdf.png', '../../textures/vdf_NML.png'); V = np.array([p[0] for t in lods[0][2][0][0].tris for p in t]); print(name, [len(q[2][0][0].tris) for q in lods], V.min(0).round(2), V.max(0).round(2))


if __name__ == '__main__': main()
