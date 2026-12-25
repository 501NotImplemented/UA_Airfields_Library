"""Радар П-19 «Дунай» на ЗІЛ-131 (vehicles/p19_*, p19_rot_* - антена обертається).

Вигляд і пропорції - за фото машин у робочому стані (лише перегляд); масштаб за базою ЗІЛ-131. Шасі й кабіна - make_zil131_airfield, дзеркало - клас Dish з make_prv13.
Припущення: креслень немає, два дзеркала 5,5 x 1,75 м і висоту щогли 7,9 м виведено з фото (похибка до 10 %), задній борт і права сторона шаф узагальнені. Написів і номерів немає.
Осі: x праворуч, y вперед, z вгору. Запуск: python make_p19.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

import make_stand_equipment as E
import make_zil131_airfield as U
from asset_kit import Mesh, face, moved, sheet, turn
from library_paths import object_path, texture_path
from make_prv13 import Dish, lattice
from xpobj import write_obj8

A, Z, C = U.A, U.Z, U.C
box, pipe, boxr, rext, flat, rounded = E.box, E.pipe, Z.boxr, Z.rext, Z.flat, Z.rounded
P, V = U.PAINT, np.array
A.REG['net'] = (1048, 886, 128, 128); A.REG['camo'] = A.REG['BODYC']
YR, ZZ, ZD = (.0, 4.15), (1.2, 2.7), 1.30                                                    # настил
YM, ZT = 3.62, 1.86                                                                          # вісь щогли, поворотне коло
SPIN = ['ANIM_begin', 'ANIM_trans\t0\t0\t%.3f\t0\t0\t%.3f\t0\t0\tnone' % (-YM, -YM), 'ANIM_rotate_begin\t0\t1\t0\tsim/time/total_running_time_sec', 'ANIM_rotate_key\t0\t0', 'ANIM_rotate_key\t10\t-360', 'ANIM_keyframe_loop\t10', 'ANIM_rotate_end']


class Wide(Dish):
    """широке дзеркало: ребра вертикальні, поздовжні прутки горизонтальні"""
    def frame(self, m, ribs, rods, d, r):
        lo = Z.LOW; n = 16 if lo else 52; pipe(m, [tuple(self.P(self.a * math.cos(t), self.b * math.sin(t))) for t in np.linspace(0, 2 * math.pi, n + 1)], r * 1.5, P, 5 if lo else 8, bend=0)
        for x in ribs:
            z = self.b * math.sqrt(1 - (x / self.a) ** 2); T = np.linspace(-z, z, 3 if lo else 9); k = d * (1 - .55 * abs(x) / self.a); UV = ((0, 0), (.1, 0), (.1, 1), (0, 1))
            for a, b in zip(T, T[1:]): sheet(m, [self.P(x, a, k), self.P(x, b, k), self.P(x, b, .004), self.P(x, a, .004)], (1, 0, 0), P, .010, UV)
            if not lo: pipe(m, [tuple(self.P(x, e, k)) for e in T], .011, P, 6, bend=0)
        for z in (() if lo else rods):
            x = self.a * math.sqrt(1 - (z / self.b) ** 2); pipe(m, [tuple(self.P(e, z, .010)) for e in np.linspace(-x, x, 33)], r * .55, P, 5, bend=0, caps=False)


LOWD, UPD = Wide((0, .52, 4.92), 1.75, 2.75, .87), Wide((0, .52, 6.73), 1.75, 2.75, .87)


def antenna(m):
    """обертова частина, вісь щогли в x = y = 0"""
    lo = Z.LOW; h = .24; n = 10 if lo else 28; turn(m, [(0, ZT), (.36, ZT), (.36, ZT + .10), (.30, ZT + .14), (0, ZT + .14)], P, n=n, hard=40); z0, z1 = ZT + .12, 7.86
    for sx in (-1, 1):
        for sy in (-1, 1): pipe(m, [(sx * h, sy * h, z0), (sx * h, sy * h, z1)], .030, P, 10)
    c = lambda sx, sy: (lambda t: V([sx * h, sy * h, z0 + (z1 - z0) * t]))
    for a, b in (((-1, -1), (1, -1)), ((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1))): lattice(m, c(*a), c(*b), .013, 13); pipe(m, [tuple(c(*a)(1)), tuple(c(*b)(1))], .022, P, 8); pipe(m, [tuple(c(*a)(.0)), tuple(c(*b)(.0))], .03, P, 8)
    for D in (LOWD, UPD):
        z = float(D.o[2]); D.frame(m, np.linspace(-2.45, 2.45, 7 if lo else 15), np.linspace(-.58, .58, 5), .14, .014); o = D.o
        turn(m, [(0, -.16), (.16, -.16), (.30, -.10), (.30, -.02), (.26, .012), (0, .014)], P, tuple(o), (0, 1, 0), n, 40)                                                                                    # маточина
        for s in (-1, 1):
            for q in (-.34, .34): pipe(m, [(s * h, h, z + q), tuple(D.P(s * .34, q, .05))], .024, P, 8); pipe(m, [(s * h, h, z + q * 1.3), tuple(D.P(s * 1.58, q * .9, .012))], .020, P, 8); pipe(m, [(s * h, -h, z + q * 1.2), tuple(D.P(s * 2.1, q * .6, .012))], .018, P, 8)
            pipe(m, [tuple(D.P(s * .06, 0, .10)), tuple(D.P(s * 2.45, 0, .07))], .022, P, 8)
        f = o + (0, 1.45, .02); a = .30; R = lambda y, v: (f[1] + y * math.cos(a) - v * math.sin(a), f[2] + y * math.sin(a) + v * math.cos(a))                                                    # опромінювач: похилий рупор на консолі
        rext(m, [R(-.16, -.13), R(.14, -.10), R(.14, .10), R(-.16, .13)], -.36, .36, .012 if not lo else 0, flat(P), 'x', 1 if not lo else 0)
        if not lo:
            for x in (-.18, .18): rext(m, [R(-.168, -.10), R(-.15, -.10), R(-.15, .10), R(-.168, .10)], x - .155, x + .155, 0, flat('dark'), 'x', 0)
        pipe(m, [tuple(o + (0, .01, 0)), (0, *R(.0, -.05))], .034, P, 10); pipe(m, [tuple(D.P(0, -.80, .0)), (0, *R(.02, -.10))], .018, P, 8); pipe(m, [tuple(D.P(0, .80, .0)), (0, *R(.02, .10))], .012, P, 8); [pipe(m, [tuple(D.P(s * 1.22, 0, .0)), (s * .34, *R(.02, 0))], .014, P, 8) for s in (-1, 1)]
    # лінійка запитувача на правому краї нижнього дзеркала
    q = LOWD.P(2.75, 0) + (.26, .02, 0); box(m, q[0] - .05, q[0] + .05, q[1] - .05, q[1] + .05, q[2] - 1.0, q[2] + 1.0, P, .008); pipe(m, [tuple(LOWD.P(2.45, 0, .07)), tuple(LOWD.P(2.75, 0, .0)), tuple(q)], .024, P, 8, bend=.03); [pipe(m, [tuple(LOWD.P(2.62, e * .25, .0)), tuple(q + (0, 0, e * .6))], .012, P, 8) for e in (-1, 1)]
    if not lo: [box(m, q[0] - .075, q[0] + .075, q[1] + .045, q[1] + .085, z - .055, z + .055, 'black', .006) for z in q[2] + np.linspace(-.9, .9, 8)]
    # мала антена ліворуч між дзеркалами
    x = -1.95; y = 1.16; z = 5.81; pipe(m, [(-h, h, z), (x, y, z)], .026, P, 8); pipe(m, [(-h, -h, z + .25), (x + .5, y - .22, z)], .014, P, 8); pipe(m, [(x - .30, y, z), (x + .30, y, z)], .016, P, 8)
    for e in (-.28, 0, .28): pipe(m, [(x + e, y, z - .28), (x + e, y, z + .28)], .013, P, 8); pipe(m, [(x + e, y, z), (x + e, y + .26, z)], .011, P, 6); pipe(m, [(x + e, y + .20, z - .16), (x + e, y + .20, z + .16)], .009, P, 6) if not lo else None


def body(m, seg, f):
    hi = seg > 12; n = 28 if hi else 10
    boxr(m, -1.20, 1.20, YR[0], YR[1], 1.21, ZD, P, .012)                                     # настил
    for s in (-1, 1): boxr(m, s * .42 - .05, s * .42 + .05, .10, 4.12, 1.02, 1.215, 'chassis', .008); boxr(m, *sorted((s * 1.17, s * 1.215)), .0, 4.15, 1.14, 1.305, P, .006)
    for y in (.22, .70, 1.975, 3.22, 4.08): boxr(m, -1.18, 1.18, y - .04, y + .04, 1.11, 1.215, 'chassis', .006)
    boxr(m, -1.10, 1.10, .05, .12, .93, 1.12, 'chassis', .01); U.rear_gear(m, seg, .02, 1.00); [boxr(m, s * .42 - .04, s * .42 + .04, .08, .40, .80, 1.04, 'chassis', .008) for s in (-1, 1)]
    for a, b, w, zt in ((2.06, 3.00, 1.06, 2.60), (1.16, 1.98, 1.06, 2.60)):                   # апаратні шафи
        rext(m, rounded([(a, ZD), (b, ZD), (b, zt), (a, zt)], .03, 3 if hi else 1), -w, w, .02 if hi else 0, f, 'x', 2 if hi else 0)
        for s in (-1, 1):
            U.door(m, s, [(a + .06, ZD + .10), (b - .06, ZD + .10), (b - .06, zt - .10), (a + .06, zt - .10)], w, f, hi); U.latch(m, s, a + .13, (ZD + zt) / 2, w + .010, hi)
            for z in (ZD + .28, zt - .28) if hi else (): Z.tube(m, (s * (w + .012), b - .055, z - .05), (s * (w + .012), b - .055, z + .05), .011, P, 8)
        for x in (-.95, -.33, .33, .95) if hi else (): boxr(m, x - .03, x + .03, a - .02, b + .02, ZD - .002, ZD + .05, 'chassis', .004)
        for x in (-.8, .8) if hi else (): pipe(m, [(x, a + .2, zt - .01), (x, a + .2, zt + .07), (x, b - .2, zt + .07), (x, b - .2, zt - .01)], .012, 'steel', 8, bend=.03)
    for x in (-.53, .53): U.louvres(m, (x, 1.16, 2.20), (1, 0, 0), (0, 0, 1), (0, -1, 0), .62, .42, 9, hi)
    boxr(m, -.90, -.05, .22, .84, ZD - .005, 1.86, P, .015); boxr(m, .10, .86, .30, .78, ZD - .005, 1.66, P, .015)
    if hi: [boxr(m, x - .05, x + .05, .20, .225, 1.62, 1.66, 'steel', .004) for x in (-.70, -.25)]; boxr(m, -.86, -.09, .208, .222, 1.36, 1.80, P, .005); boxr(m, .14, .82, .288, .302, 1.36, 1.60, P, .005)
    for s in (-1, 1):                                                                         # поручні заднього краю
        pipe(m, [(s * 1.13, 1.10, ZD), (s * 1.13, 1.10, 2.25), (s * 1.13, .06, 2.25), (s * 1.13, .06, ZD)], .020, P, 10, bend=.08); pipe(m, [(s * 1.13, 1.10, 1.80), (s * 1.13, .06, 1.80)], .014, P, 8)
    for z in (1.80, 2.18): pipe(m, [(-1.13, .06, z), (1.13, .06, z)], .016, P, 8)
    boxr(m, -1.10, -.62, 3.28, 4.04, ZD - .005, 2.36, 'black', .02); U.louvres(m, (-1.10, 3.66, 1.95), (0, 1, 0), (0, 0, 1), (-1, 0, 0), .56, .50, 9, hi, 'chassis'); boxr(m, .66, 1.08, 3.36, 4.00, ZD - .005, 1.78, P, .02)           # агрегат і ящик кабелів біля щогли
    if hi: boxr(m, 1.075, 1.095, 3.43, 3.93, 1.40, 1.70, P, .005); U.latch(m, 1, 3.68, 1.58, 1.095, hi)
    # основа щогли
    turn(m, [(.46, ZD - .01), (.46, ZD + .04), (.30, ZD + .10), (.26, ZD + .40), (.33, ZT - .06), (.33, ZT - .001)], P, (0, YM, 0), n=n, hard=40)
    for k in range(6) if hi else (): a = math.pi / 3 * k + .5; U.A.obox(m, (.36 * math.cos(a), YM + .36 * math.sin(a), ZD + .13), V([math.cos(a), math.sin(a), 0]) * .08, V([-math.sin(a), math.cos(a), 0]) * .008, (0, 0, .10), flat(P))
    for s in (-1, 1): pipe(m, [(s * .55, 3.10, ZD), (s * .22, YM - .10, ZT - .12)], .030, P, 10)
    for s in (-1, 1):                                                                         # гвинтові опори
        for y in (.22, 4.04):
            x = s * 1.29; box(m, *sorted((s * 1.10, x)), y - .045, y + .045, 1.11, 1.21, 'chassis', .008); turn(m, [(.027, .655), (.050, .66), (.050, 1.30), (.028, 1.32), (.028, 1.40), (0, 1.402)], P, (x, y, 0), n=16); turn(m, [(.028, .03), (.028, .67)], 'steel', (x, y, 0), n=12); turn(m, [(0, 0), (.15, 0), (.15, .02), (.05, .06), (0, .06)], 'chassis', (x, y, 0), n=20, hard=40)
            if hi: pipe(m, [(x - .11, y, 1.385), (x + .11, y, 1.385)], .010, 'steel', 8); pipe(m, [(s * 1.16, y, 1.12), (x - s * .03, y, .80)], .018, 'chassis', 8) if y < 1 else None
    if hi: pipe(m, [(-.62, 3.56, 1.50), (-.50, 3.46, 1.45), (-.30, 3.20, 1.34), (.0, 3.10, 1.33), (.3, 2.99, 1.5)], .020, 'cable', 8, bend=.06); Z.revolve(m, [(.085, .0), (.085, .025), (.07, .03)], (-.10, 4.85, 2.505), (0, 0, 1), flat('black'), 18, caps=False); Z.revolve(m, [(.068, .025), (.066, .10), (.05, .135), (.0, .145)], (-.10, 4.85, 2.505), (0, 0, 1), flat('amber'), 18, caps=False, face='out')


def marks(M, d, rel, pal): pass


PAL = {'khaki': dict(U.KHAKI, wear=.7), 'green': {'cab': (78, 98, 78), 'body': (78, 98, 78), 'rim': (44, 48, 44), 'bumper': (44, 48, 44), 'wear': .6}}


def net(v):
    """напівпрозора сітка дзеркал на вільному місці атласу"""
    p = texture_path('p19_%s.png' % v); a = np.asarray(Image.open(p).convert('RGBA')).copy(); x, y, w, h = A.REG['net']; q = np.arange(-8, w + 8) % 16; g = (q < 4).astype(float)
    a[y - 8:y + h + 8, x - 8:x + w + 8, :3] = (V(PAL[v]['body']) * .86).astype(np.uint8); a[y - 8:y + h + 8, x - 8:x + w + 8, 3] = 66 + 120 * np.maximum(g[None], g[:, None]); Image.fromarray(a).save(p, optimize=True)


def main():
    Z.REG, Z.W, Z.H = A.REG, A.W, A.H; E.REG, E.W, E.H, E.LONG = A.REG, A.W, A.H, ()
    for v in PAL: A.textures(v, 'p19', PAL, U.mk(YR, ZZ, marks), YR, ZZ, C.CAB0); net(v)
    R = {}
    for low in (False, True):
        s, g = U.build(body, YR, ZZ, 6 if low else 24); Z.LOW = low; a, w = Mesh(), Mesh(); antenna(a); [D.net(w, 20, 6) for D in (LOWD, UPD)]; Z.LOW = False; R[low] = s, a, w, g
    for v in PAL:
        for name, spin in (('p19', False), ('p19_rot', True)):
            lods = []
            for low, b, e in ((False, 0, 300), (True, 300, 4000)):
                s, a, w, g = R[low]
                if not spin: a, w = (moved(q, y=YM, yaw=math.radians(-35)) for q in (a, w))
                lods.append((b, e, [(s, ['ATTR_no_blend\t0.5']), (a, SPIN if spin else []), (w, ['ATTR_blend']), (g, ['ANIM_end'] if spin else [])]))
            write_obj8(object_path('vehicles/%s_%s.obj' % (name, v)), lods, '../../textures/p19_%s.png' % v, '../../textures/p19_NML.png'); print(name, v, [sum(len(q[0].tris) for q in l[2]) for l in lods])


if __name__ == '__main__': main()
