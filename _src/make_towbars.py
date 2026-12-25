"""Буксирувальні водила для транспортних і пасажирських літаків.

Джерело: креслення водила для Ан-24 й Ан-26 (accord-avia.ru; лише розміри): довжина 4230 мм, труба діаметром 76 мм, вісь зчіпки на висоті 760 мм,
колеса діаметром 400 мм на важелі, який опускає ручна гідропомпа; на кінцях опорні п'яти й ручки.
Водило для Ту-134 і Ту-154 - та сама схема, більша; його розміри припущено.
towbar_an24_{red,yellow}, towbar_tu154_{red,yellow} - відчеплені, нахилені вперед: спираються на п'яту біля вушка; *_hitched_* - рівно, на висоті зчіпки.
Осі: x праворуч, y уперед, z вгору; вилка (до літака) на півдні біля y = 0, вушко (до тягача) на півночі. Атлас - stand_equipment.
Запуск: python make_towbars.py [тека виводу]"""
import math

import numpy as np

import make_stand_equipment as E
import make_skp11 as Z
from library_paths import object_path
from xpobj import Mesh, write_obj8

box, pipe, wheel, revolve, flat = E.box, E.pipe, E.wheel, E.revolve, E.flat
#        довжина, радіус труби, висота зчіпки, радіус колеса, ширина колеса, півколія, вісь важеля від вилки, довжина важеля, масштаб дрібниць
KIND = {'an24': (4.23, .038, .76, .20, .11, .30, 2.36, .62, 1.0), 'tu154': (5.60, .057, .82, .25, .15, .42, 3.05, .70, 1.35)}


def torus(m, c, R, r, reg):
    n, k = (8, 4) if Z.LOW else (26, 10); c = np.array(c, float)
    E.grid(m, [[c + np.array([(R + r * math.cos(q)) * math.cos(a), (R + r * math.cos(q)) * math.sin(a), r * math.sin(q)]) for q in np.linspace(0, 2 * math.pi, k, endpoint=False)] for a in np.linspace(0, 2 * math.pi, n + 1)], flat(reg), close_j=True,
           nfix=lambda p, nn: nn if np.dot(nn, p - c - R * (lambda v: v / (np.linalg.norm(v) + 1e-9))(np.array([p[0] - c[0], p[1] - c[1], 0]))) >= 0 else -nn)


def bar(m, kind, paint, hitched):
    L, r, H, WR, WW, HT, YP, AL, k = KIND[kind]; b = Mesh(); lo = Z.LOW; z = H if hitched else .40 * k ** .5
    ring = lambda y, w=.05, q=1.28, reg=None: revolve(b, [(r, -w / 2), (r * q, -w / 2 + .004), (r * q, w / 2 - .004), (r, w / 2)], (0, y, z), (0, 1, 0), flat(reg or 'dark'), 8 if lo else 20, caps=False)
    YT = .36 * k; YE = L - .24 * k; pipe(b, [(0, YT, z), (0, YE, z)], r, paint, 8 if lo else 22)
    [ring(y) for y in (YT + .05, L * .34, L * .78)]; ring(YE, .07, 1.5, 'steel')
    pipe(b, [(0, YE, z), (0, L - .12 * k, z)], r * .62, 'steel', 14); torus(b, (0, L - .055 * k, z), .055 * k, .017 * k, 'steel')               # вушко до тягача
    # вилка до стійки: демпфер, щоки, шворні із запобіжними болтами
    box(b, -.085 * k, .085 * k, YT - .13 * k, YT + .03 * k, z - .05 * k, z + .05 * k, 'brown', .012)
    for s in (-1, 1):
        box(b, *sorted((s * .085 * k, s * .105 * k)), YT - .17 * k, YT + .05 * k, z - .06 * k, z + .06 * k, paint, .006)
        pipe(b, [(s * .095 * k, YT - .12 * k, z), (s * .125 * k, YT - .26 * k, z), (s * .125 * k, 0, z)], 0, paint, bend=.06, flat_=(.016 * k, .05 * k))
        revolve(b, [(0, -.022), (.034 * k, -.022), (.038 * k, -.016), (.038 * k, .016), (.034 * k, .022), (0, .022)], (s * .125 * k, 0, z), (1, 0, 0), flat('steel'), 8 if lo else 18, caps=False, face='out'); pipe(b, [(s * .12 * k, 0, z), (s * .05 * k, 0, z)], .016 * k, 'steel', 10)
        if not lo: [E.bolt(b, (s * .105 * k, YT + y * k, z + q * k), (s, 0, 0), .012 * k) for y in (-.13, .02) for q in (-.035, .035)]
    if not lo: box(b, -.05 * k, .05 * k, YT - .02, YT + .16 * k, z + r * .8, z + r + .035 * k, 'steel', .006)
    for y in (YT + .42 * k, L - .62 * k):                                                   # п'ята знизу й ручка зверху
        box(b, -.03 * k, .03 * k, y - .035, y + .035, z - r - .10 * k, z - r * .7, paint, .006); box(b, -.045 * k, .045 * k, y - .05, y + .05, z - r - .112 * k, z - r - .098 * k, 'dark', .004)
        y += .11 if y < 1.5 else 0; pipe(b, [(0, y - .13, z + r * .7), (0, y - .13, z + r + .085), (0, y + .13, z + r + .085), (0, y + .13, z + r * .7)], .009, paint, 10, bend=.035)
    # візок: вісь важеля під трубою, важіль донизу й до вилки, циліндр і ручна помпа зверху
    zp = z - r - .035 * k; dz = zp - WR; dy = math.sqrt(AL * AL - dz * dz); yw = YP - dy
    box(b, -.075 * k, .075 * k, YP - .05 * k, YP + .05 * k, zp - .04 * k, z - r * .5, paint, .008); pipe(b, [(-.115 * k, YP, zp), (.115 * k, YP, zp)], .020 * k, 'steel', 12)
    for s in (-1, 1):
        pipe(b, [(s * .10 * k, YP, zp), (s * .11 * k, YP - dy * .35, zp - dz * .35), (s * (HT - WW * .5 - .03), yw + .02, WR)], 0, paint, bend=.10, flat_=(.016 * k, .055 * k)); wheel(b, s * HT, yw, WR, WR, WW)
    pipe(b, [(-HT + WW * .3, yw, WR), (HT - WW * .3, yw, WR)], .017 * k, 'steel', 10)
    q = .45; pipe(b, [(-.11 * k, YP - dy * q, zp - dz * q), (.11 * k, YP - dy * q, zp - dz * q)], .018 * k, paint, 10)                             # розпірка важеля
    yb = YP + .30 * k; box(b, -.075 * k, .075 * k, yb - .02, yb + .40 * k, z + r * .6, z + r + .075 * k, paint, .010)                              # бачок помпи
    zt = z + r + .12 * k; box(b, -.03 * k, .03 * k, yb - .10 * k, yb + .06 * k, zt - .07 * k, zt + .03 * k, 'steel', .008)
    if not lo:
        E.revolve(b, [(0, 0), (.022 * k, 0), (.022 * k, .022 * k), (0, .024 * k)], (.03 * k, yb + .30 * k, z + r + .075 * k), (0, 0, 1), flat('dark'), 14, caps=False)
        pipe(b, [(0, yb, zt), (0, yb + .12 * k, zt + .05 * k), (0, yb + .62 * k, zt + .10 * k)], .011 * k, 'steel', 10, bend=.05); pipe(b, [(0, yb + .50 * k, zt + .0885 * k), (0, yb + .64 * k, zt + .1025 * k)], .016 * k, 'dark', 10)
        pipe(b, [(.05 * k, yb + .01, z + r + .03 * k), (r + .012 * k, yb - .03 * k, z + r * .5), (r + .012 * k, yb + .10 * k, z - r * .6), (.02 * k, yb + .24 * k, z - r - .040 * k)], .007 * k, 'dark', 8, bend=.04)
    for a, w, reg in ((.0, .030, paint), (.52, .017, 'steel')):                             # циліндр паралельно трубі: корпус і шток до важеля
        p0, p1 = np.array([0, yb + .34 * k, z - r - .045 * k]), np.array([0, YP - dy * q, zp - dz * q]); pipe(b, [p0 + (p1 - p0) * a, p0 + (p1 - p0) * (1. if a else .6)], w * k, reg, 14)
    box(b, -.035 * k, .035 * k, yb + .30 * k, yb + .38 * k, z - r - .08 * k, z - r * .6, paint, .006)
    if not hitched:                                                                         # нахил довкола осі коліс, доки п'ята біля вушка не торкнеться бетону
        o = np.array([0, yw, WR]); V = np.array([p for tr in b.tris for p, n, u in tr]) - o; V = V[V[:, 1] > WR * 1.5]; lo_, hi_ = 0., .5
        for _ in range(40): t = (lo_ + hi_) / 2; lo_, hi_ = (t, hi_) if (-V[:, 1] * math.sin(t) + V[:, 2] * math.cos(t)).min() + WR > 0 else (lo_, t)
        c, s = math.cos(t), math.sin(t); f = lambda v: np.array([v[0], v[1] * c + v[2] * s, -v[1] * s + v[2] * c])
        b.tris = [tuple((f(np.asarray(p) - o) + o, f(np.asarray(n)), u) for p, n, u in tr) for tr in b.tris]
    m.tris += b.tris


def main():
    for kind in KIND:
        for v, paint, hit in (('red', 'red', False), ('yellow', 'yellow', False), ('hitched_red', 'red', True), ('hitched_yellow', 'yellow', True)):
            Lo = []
            for low in (False, True): Z.REG, Z.W, Z.H = E.REG, E.W, E.H; Z.LOW = low; E._k[0] = 5; m = Mesh(); bar(m, kind, paint, hit); Lo.append(m)
            Z.LOW = False; n = 'towbar_%s_%s' % (kind, v); write_obj8(object_path('ground_equipment/%s.obj' % n), [(Lo[0], 0, 130), (Lo[1], 130, 1000)], '../../textures/stand_equipment.png', '../../textures/stand_equipment_NML.png'); p = np.array([q[0] for t in Lo[0].tris for q in t]); print(n, [len(q.tris) for q in Lo], p.min(0).round(3), p.max(0).round(3))


if __name__ == '__main__': main()
