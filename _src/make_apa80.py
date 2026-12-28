"""Аеродромний пусковий агрегат АПА-80 на ЗІЛ-131 (vehicles/apa80_*): дизель-генератор у низькому кузові, кабелі вздовж бортів, барабани на задніх кутах.

Розміри - за фото ззаду (ширина 2,5 м дає 219 px/м), збоку й згори; лише перегляд, похибка до 7 %. Кабіна, рама й колеса - make_ac40, дрібні деталі - make_zil131_airfield.
Припущення: передня стінка з жалюзі, розкладка кабелів, нижній ящик ззаду. Без номерів і емблем, напис лише «АПА-80».
Осі: x праворуч, y уперед, z вгору. Запуск: python make_apa80.py [тека виводу]"""
import math

import numpy as np

import make_zil131_airfield as U
from library_paths import object_path
from xpobj import write_obj8

A, Z, C = U.A, U.Z, U.C
uv, rext, revolve, tube, boxr, flat, rounded, obox, sweep = U.uv, U.rext, U.revolve, U.tube, U.boxr, U.flat, U.rounded, U.obox, U.sweep
P = U.PAINT; YB, YF = .86, 3.78; Z0, ZE, ZR = 1.36, 2.34, 2.41; YR, ZZ = (YB, YF), (1.30, 2.46); ZP, XO = 1.235, 1.235      # кузов; рівень і край полиць
U.GLYPH['А'] = ([[(0, 7), (0, 1), (1, 0), (3, 0), (4, 1), (4, 7)], [(1.05, 4.2), (4, 4.2)]], []); U.GLYPH['8'] = ([[(1, 3.5), (0, 2.5), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2.5), (3, 3.5), (1, 3.5), (0, 4.5), (0, 6), (1, 7), (3, 7), (4, 6), (4, 4.5), (3, 3.5)]], [(2, 0), (2, 7)])


def wx(z): return .845 - (z - Z0) * .075
def prof(y): return rounded([(-wx(Z0), Z0), (wx(Z0), Z0), (wx(ZE), ZE), (wx(ZE) - .07, ZR), (0, ZR + .015), (-wx(ZE) + .07, ZR), (-wx(ZE), ZE)], .012, 2 if not Z.LOW else 1)


def stamp(m, O, eu, ev, en, w, h, uvf, hi):
    """штампована стулка: темна щілина, плита, рамка й хрест із ромбом"""
    O, eu, ev, en = (np.asarray(v, float) for v in (O, eu, ev, en))
    if hi: obox(m, O, eu * (w / 2 + .008), ev * (h / 2 + .008), en * .003, 'dark')
    obox(m, O + en * .004, eu * w / 2, ev * h / 2, en * .006, uvf)
    if not hi: return
    for a, b in (((-1, -1), (1, 1)), ((-1, 1), (1, -1))):
        a, b = (O + eu * k[0] * (w / 2 - .07) + ev * k[1] * (h / 2 - .07) for k in (a, b)); d = (b - a) / np.linalg.norm(b - a); obox(m, (a + b) / 2 + en * .010, (b - a) / 2, np.cross(en, d) * .019, en * .009, uvf)
    d1, d2 = eu * .085, ev * .085; obox(m, O + en * .010, (d1 + d2) / 2, (d2 - d1) / 2, en * .008, uvf)
    for s in (-1, 1): obox(m, O + eu * s * (w / 2 - .05) + en * .009, eu * .010, ev * (h / 2 - .05), en * .005, uvf); obox(m, O + ev * s * (h / 2 - .05) + en * .009, eu * (w / 2 - .05), ev * .010, en * .005, uvf)


def wire(m, pts, r, seg):
    """товстий кабель: згладжена ламана, круглий переріз"""
    Q = [np.array(p, float) for p in pts]; L = []; k_ = 5 if seg > 12 else 1
    for i in range(len(Q) - 1):
        a, b, c, d = Q[max(i - 1, 0)], Q[i], Q[i + 1], Q[min(i + 2, len(Q) - 1)]
        for k in range(k_ + (i == len(Q) - 2)): t = k / k_; L.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    n = 8 if seg > 12 else 4; sweep(m, L, [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)], flat('cable'), closed=True, caps=True)


def body(m, seg, uvf):
    hi = seg > 12; L = YF - YB
    U.loft(m, prof, [YB, 1.7, 2.6, YF], .015, 2 if hi else 1, uvf)
    e = np.array([-.075, 0, 1.]); e /= np.linalg.norm(e); zc, h, w = 1.845, .86, .88
    for s in (-1, 1):
        ev = np.array([s * e[0], 0, e[2]]); en = np.array([s * e[2], 0, -e[0]])
        for k in range(3):
            y = YB + .10 + w / 2 + k * (w + .04); stamp(m, (s * wx(zc), y, zc), (0, 1, 0), ev, en, w, h, uvf, hi)
            for d in (-.28, .28) if hi else (): tube(m, (s * (wx(2.30) + .012), y + d - .05, 2.295), (s * (wx(2.30) + .012), y + d + .05, 2.295), .012, P, 8); boxr(m, s * (wx(1.44) + .008), s * (wx(1.44) + .030), y + d - .014, y + d + .014, 1.405, 1.455, 'steel', .004)
        if hi: boxr(m, s * (wx(ZE) - .01), s * (wx(ZE) + .022), YB + .01, YF - .01, ZE - .014, ZE - .002, P, .003)
        # полиця над колесами: рифлений настил, бортик, спуски спереду й ззаду
        x0, x1 = sorted((s * .78, s * XO)); Q = [(.50, .74), (.83, ZP), (3.10, ZP), (3.36, 1.08)]
        for (ya, za), (yb, zb) in zip(Q, Q[1:]):
            c = np.array([(x0 + x1) / 2, (ya + yb) / 2, (za + zb) / 2]); d = np.array([0, yb - ya, zb - za]) / 2; n = np.cross((1., 0, 0), d / np.linalg.norm(d)); obox(m, c, ((x1 - x0) / 2, 0, 0), d, n * .004, P); obox(m, c + np.array([s * (x1 - x0) / 2, 0, 0]) - n * .022, (.005, 0, 0), d, n * .026, P)
            if hi and abs(za - zb) < .01:
                for i in range(44): y = ya + .04 + i * (yb - ya - .08) / 43; obox(m, (s * 1.02, y, ZP + .0055), (.19, 0, 0), (0, .006, 0), (0, 0, .0025), P)
        for y in (.95, 1.975, 3.0): tube(m, (s * .46, y, 1.0), (s * 1.16, y, ZP - .02), .022, 'chassis', 8 if hi else 4)
        # рама кузова й лоток кабелів
        boxr(m, s * .42 - .05, s * .42 + .05, YB - .10, YF, 1.02, 1.24, 'chassis', .01); boxr(m, s * (wx(Z0) - .10), s * (wx(Z0) + .02), YB, YF, 1.24, Z0 + .005, P, .01)
        for i in range(6): y = 1.11 + i * .48; boxr(m, s * .85, s * .99, y - .018, y + .018, 1.355, 1.372, P, .004); boxr(m, s * .985, s * .997, y - .018, y + .018, 1.355, 1.50, P, .004); hi and boxr(m, s * .85, s * .99, y - .018, y + .018, 1.485, 1.497, P, .003)
        # барабан на задньому куті, кабелі навколо нього
        X, Y = s * 1.04, .47
        revolve(m, [(.0, .0), (.17, .0), (.17, .018), (.0, .018)], (X, Y, .985), (0, 0, 1), flat(P), 24 if hi else 8, caps=False, face='out'); revolve(m, [(.075, .0), (.075, .43)], (X, Y, 1.0), (0, 0, 1), flat(P), 20 if hi else 7, caps=False, face='out'); revolve(m, [(.0, .0), (.115, .0), (.115, .015), (.0, .015)], (X, Y, 1.42), (0, 0, 1), flat(P), 22 if hi else 8, caps=False, face='out')
        boxr(m, s * .84, s * 1.04, Y - .05, YB - .02, .955, .985, P, .006); boxr(m, s * .86, s * 1.00, Y - .02, YB - .02, 1.435, 1.453, P, .004)
        for k in range(3 if hi else 2):
            z = 1.395 + (k % 2) * .045; x = s * (.90 + .028 * k); rr = .10 + .006 * k; zz = 1.30 - .055 * k
            wire(m, [(s * .72, 3.66, 1.30), (s * .84, 3.52, 1.32), (x, 3.34, z), (x, 2.60, z), (x, 1.80, z + .004), (x, 1.05, z), (s * (.93 + .03 * k), .86, zz + .07), (X + s * rr, Y + .03, zz), (X + s * rr * .74, Y - rr * .74, zz - .005), (X, Y - rr - .004, zz - .01), (X - s * rr * .78, Y - rr * .74, zz - .03), (X - s * (rr + .02), Y - .01, zz - .05), (s * .78, .66, zz - .16 - .02 * k), (s * (.66 + .03 * k), .70, 1.10)], .016, seg)
    # задня балка з ящиком, люк пульта
    boxr(m, -.86, .86, YB - .14, YB + .02, 1.03, 1.345, P, .012); hi and boxr(m, -.47, .47, YB - .152, YB - .13, 1.065, 1.31, 'dark', .002); boxr(m, -.46, .46, YB - .158, YB - .13, 1.075, 1.30, P, .006)
    for s in (-1, 1): revolve(m, [(.038, 0), (.038, .02), (.026, .022), (.024, .004), (0, .004)], (s * .66, YB - .14, 1.17), (0, -1, 0), flat('steel'), 16 if hi else 6, caps=False)
    en, ev = np.array([0, -1., 0]), np.array([0, 0, 1.]); stamp(m, (0, YB, 1.80), (1, 0, 0), ev, en, 1.00, .76, uvf, False); hi and stamp(m, (0, YB - .010, 1.80), (1, 0, 0), ev, en, .99, .75, uvf, True)
    if hi:
        tube(m, (-.045, YB - .05, 1.52), (.045, YB - .05, 1.52), .009, 'steel', 8); [tube(m, (q, YB - .05, 1.52), (q, YB - .01, 1.52), .009, 'steel', 8) for q in (-.045, .045)]
        for s in (-1, 1):
            tube(m, (s * .64, YB - .06, 1.76), (s * .64, YB - .06, 1.96), .012, P, 8); [tube(m, (s * .64, YB - .06, q), (s * .64, YB + .01, q), .012, P, 8) for q in (1.765, 1.955)]
            tube(m, (s * .30 - .06, YB - .018, 2.192), (s * .30 + .06, YB - .018, 2.192), .012, P, 8); boxr(m, s * .45 - .02, s * .45 + .02, YB - .035, YB - .012, 1.45, 1.50, 'steel', .004)
    U.louvres(m, (0, YF + .002, 1.86), (1, 0, 0), (0, 0, 1), (0, 1, 0), 1.30, .76, 12, hi)
    # люки й поручні на даху, вихлоп генератора
    for y0, y1 in ((1.02, 1.86), (1.98, 2.82)):
        boxr(m, -.48, .48, y0, y1, ZR, ZR + .035, P, .010); hi and [tube(m, (x, y0 + .1, ZR + .075), (x, y1 - .1, ZR + .075), .011, P, 8) for x in (-.40, .40)]; hi and [tube(m, (x, y, ZR + .02), (x, y, ZR + .075), .011, P, 8) for x in (-.40, .40) for y in (y0 + .1, y1 - .1)]
    for x in (-.55, .55) if hi else (): revolve(m, [(.026, -.009), (.036, .0), (.026, .009), (.018, .0)], (x, YB + .06, ZR + .035), (1, 0, 0), flat('steel'), 12, caps=False); revolve(m, [(.026, -.009), (.036, .0), (.026, .009), (.018, .0)], (x, YF - .06, ZR + .035), (1, 0, 0), flat('steel'), 12, caps=False)
    revolve(m, [(.06, -.03), (.06, .10), (.045, .10), (.045, .02), (0, .02)], (.30, 3.42, ZR + .01), (0, 0, 1), flat('chassis'), 18 if hi else 6, caps=False)
    U.rear_gear(m, seg, .44, .90, flaps=False); boxr(m, -1.10, 1.10, .46, .52, .84, .96, 'chassis', .01)
    for s in (-1, 1): boxr(m, s * .42 - .04, s * .42 + .04, .48, .80, .86, 1.03, 'chassis', .008)
    revolve(m, [(.085, .0), (.085, .025), (.07, .03)], (-.10, 4.85, 2.505), (0, 0, 1), flat('black'), 18 if hi else 6, caps=False); revolve(m, [(.068, .025), (.066, .10), (.05, .135), (.0, .145)], (-.10, 4.85, 2.505), (0, 0, 1), flat('amber'), 18 if hi else 6, caps=False, face='out')
    U.extinguisher(m, -.82, 4.20, 1.86, seg); boxr(m, -.90, -.74, 4.12, 4.265, 1.84, 1.86, 'chassis', .003); U.battery(m, seg, P); U.spare(m, .45, 4.00, 1.63, seg)


def marks(M, d, rel, pal):
    civ = sum(pal['body']) > 330; M.panel('crear', 1.25 - .24, 2.215, .48, .11, U.text('АПА-80', (34, 36, 40) if civ else (206, 206, 192), .74), 2.5)


PAL = {'yellow': {'cab': (212, 146, 22), 'body': (212, 146, 22), 'rim': (34, 34, 34), 'bumper': (40, 40, 40), 'wear': .7}, 'khaki': dict(U.KHAKI)}


def main():
    for v in PAL: A.textures(v, 'apa80', PAL, U.mk(YR, ZZ, marks), YR, ZZ, C.CAB0)
    near, far = U.build(body, YR, ZZ, 24), U.build(body, YR, ZZ, 6)
    for v in PAL:
        lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 300, near), (300, 4000, far))]
        write_obj8(object_path('vehicles/apa80_%s.obj' % v), lods, '../../textures/apa80_%s.png' % v, '../../textures/apa80_NML.png'); print('apa80_%s' % v, [sum(len(g.tris) for g in q) for q in (near, far)])


if __name__ == '__main__': main()
