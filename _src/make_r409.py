"""Радіорелейна станція Р-409 на ЗІЛ-131: розгорнута (vehicles/r409_deployed_*) і в похідному стані (vehicles/r409_*).

Вигляд - за фото (hobby-models.ru, lori.ru, museum.radioscanner.ru; лише перегляд). Кузов і шасі - make_r140.kung, текстури ті самі (zil131_kung_*).
Припущення: креслень антени немає, панелі 1,3 x 1,35 м виведено з фото; справжня щогла висувається вище, тут її піднято на 11 м; відтяжок на фото немає, тож їх не додано.
Осі: x праворуч, y вперед, z вгору. Запуск: python make_r409.py [тека виводу]"""
import math

import numpy as np

import make_r140 as R
from asset_kit import face, turn
from library_paths import object_path
from xpobj import write_obj8

A, Z, U, E, P, V = R.A, R.Z, R.U, R.E, R.P, np.array
pipe, boxr, flat = E.pipe, Z.boxr, Z.flat; Y0, Y1, W, ZS, ZT = R.Y0, R.Y1, R.W, R.ZS, R.ZT
XM, YM = W + .16, Y0 - .04                                                                   # вісь щогли: задні кути кузова


def panel(m, F):
    """половина антени: рама, вертикальні дроти рефлектора, дві пари петлевих вібраторів. F(u, v, d): уздовж стріли, угору, уперед"""
    lo = Z.LOW; a, b, h = .10, 1.40, .68; T = lambda Q, r, n=6, **k: pipe(m, [F(*q) for q in Q], r, P, 4 if lo else n, **k)
    T([(a, -h, 0), (b, -h, 0), (b, h, 0), (a, h, 0), (a, -h, 0)], .014, 8, bend=.02)
    for u in (a + .14, b - .14): T([(u, -h, 0), (u, h, 0)], .012)
    for u in np.linspace(a + .24, b - .24, 0 if lo else 13): T([(u, -h, 0), (u, h, 0)], .004, 5)
    T([(.0, 0, -.05), (b + .03, 0, -.05)], .030, 12)
    for v in (-.36, .36) if not lo else ():
        c = (a + b) / 2; t = np.linspace(0, 2 * math.pi, 9 if lo else 33)
        for du in (-.27, .27): T([(c + du + .25 * math.cos(q), v + (.15 + .03 * math.cos(2 * q)) * math.sin(q), .16) for q in t], .009, 6, bend=0)         # пелюстки вібратора
        t = np.linspace(0, math.pi, 5 if lo else 17); [T([(c + .30 * math.cos(q), v + s * .10 * math.sin(q) + s * .02, .20) for q in t], .008, 6, bend=0) for s in (-1, 1)]; T([(c, v, -.03), (c, v, .20)], .016, 8); T([(c, v - .12, .20), (c, v + .12, .20)], .010); [T([(c + q * .30, v - .02, .20), (c + q * .30, v + .02, .20)], .008) for q in (-1, 1)]; T([(c - .03, v, .16), (c + .03, v, .16)], .012)
        if not lo: T([(c - .04, v - .04, .17), (c + .04, v + .04, .17)], .014); T([(c + .04, v - .04, .17), (c - .04, v + .04, .17)], .014)
    if lo: return
    for u in (a + .07, b - .07):                                                             # затискачі рами й підкоси
        for v in (-.50, -.22, .22, .50): q, r = V(F(u - .05, v - .018, -.02)), V(F(u + .05, v + .018, .022)); E.pipe(m, [tuple((q + V(F(u - .05, v, 0))) / 2), tuple((r + V(F(u + .05, v, 0))) / 2)], .020, 'chassis', 6)
    for u, v in ((a + .07, .22), (a + .07, -.22), (b - .07, .22), (b - .07, -.22)): T([(u, v, 0), (u * .75 + .75 * .25, v * .5, -.03), (.75 + (u - .75) * .55, 0, -.04)], .010, 6, bend=.04)


def mast(m, s, H, az):
    """телескопічна щогла на власній опорі біля заднього кута; H - висота осі антен, None - складена"""
    lo = Z.LOW; x, y = s * XM, YM; n = 8 if lo else 24; top = H or 3.46
    secs = [(.40, 3.05, .085), (3.05, 4.65, .074), (4.65, 6.25, .064), (6.25, 7.85, .055), (7.85, 9.45, .047), (9.45, top, .040)] if H else [(.66, 3.05, .085), (3.05, 3.17, .074), (3.17, 3.28, .064), (3.28, 3.37, .055), (3.37, top, .046)]
    pr = []
    for a, b, r in secs: pr += [(r, a), (r, b - .075), (r + .014, b - .07), (r + .014, b - .005), (r - .004, b)]
    turn(m, [(0, secs[0][0])] + pr + [(0, secs[-1][1] + .001)], P, (x, y, 0), n=n)
    zf = 0 if H else .62; turn(m, [(.045, .02), (.045, .46)], 'steel', (x, y, 0), n=n) if H else None; turn(m, [(0, zf - .0), (.19, zf), (.19, zf + .022), (.06, zf + .05), (.05, zf + .09), (0, zf + .091)], 'chassis', (x, y, 0), n=n)
    for z in (1.34, 2.10, 2.74): boxr(m, *sorted((s * (W - .02), s * (XM - .05))), y - .05, y + .16, z - .035, z + .035, P, .008); turn(m, [(.086, z - .05), (.108, z - .045), (.108, z + .045), (.086, z + .05)], 'chassis', (x, y, 0), n=n)
    if not lo:
        boxr(m, *sorted((s * (XM + .06), s * (XM + .19))), y - .06, y + .06, 1.16, 1.38, 'chassis', .012); pipe(m, [(s * (XM + .19), y, 1.27), (s * (XM + .25), y, 1.27), (s * (XM + .25), y, 1.07), (s * (XM + .33), y, 1.07)], .011, 'steel', 8, bend=.02)      # лебідка підйому
    if not H: turn(m, [(0, top - .001), (.065, top), (.06, top + .10), (0, top + .11)], 'chassis', (x, y, 0), n=n); return
    e, f = V([math.cos(az), math.sin(az), 0]), V([-math.sin(az), math.cos(az), 0]); c = V([x, y, H + .02])
    F = lambda k: (lambda u, v, d: tuple(c + e * u * k + V([0, 0, v]) + f * (d + .09))); turn(m, [(0, -.10), (.062, -.10), (.068, -.06), (.068, .16), (.05, .20), (0, .201)], 'chassis', (x, y, H), n=n)
    for k in (-1, 1): panel(m, F(k))
    if not lo: boxr(m, x - .07, x + .07, y - .07, y + .07, H - .30, H - .12, 'chassis', .015); q = [(x, y + .10, H - .20), (x, y + .075, H - .7), (x, y + .085, 6.9), (x, y + .10, 4.5), (x, y + .13, 3.45), (s * 1.14, y + .30, 3.24), (s * .985, .02, 3.20), (s * .955, .02, 3.10)]; pipe(m, q, .012, 'black', 8, bend=.10); boxr(m, *sorted((s * .90, s * 1.01)), -.04, .08, 3.00, 3.13, 'chassis', .01); [turn(m, [(r + .004, -.02), (r + .016, -.018), (r + .016, .018), (r + .004, .02)], 'black', (x, y + o, zz), n=12) for zz, r, o in ((9.0, .05, .022), (7.2, .06, .025), (5.4, .07, .027))]         # кабель уздовж щогли до роз'єму на скосі даху


def station(m, seg, f, H=None):
    R.kung(m, seg, f, (0, .55)); hi = seg > 12
    for s in (-1, 1):                                                                        # довгі короби для секцій антен на даху
        x = s * .60; boxr(m, x - .17, x + .17, Y0 + .30, Y1 + .42, ZT + .07, ZT + .36, P, .018)
        for y in (-.1, 1.15, 2.4, 3.65): boxr(m, x - .20, x + .20, y - .03, y + .03, ZT - .02, ZT + .08, 'chassis', .006)
        if not hi: continue
        for y in (-.1, 1.15, 2.4, 3.65): boxr(m, x - .18, x + .18, y - .016, y + .016, ZT + .07, ZT + .372, P, .004); boxr(m, *sorted((x + s * .17, x + s * .192)), y - .035, y + .035, ZT + .20, ZT + .29, 'chassis', .004)
        turn(m, [(.125, 0), (.11, .03), (.05, .06), (0, .061)], P, (x, Y1 + .42, ZT + .215), (0, 1, 0), 24); turn(m, [(.03, .05), (.028, .088), (0, .09)], 'steel', (x, Y1 + .42, ZT + .215), (0, 1, 0), 12)
    if hi:                                                                                   # смолоскип вогнегасника й грибок над кабіною, поручень
        turn(m, [(.04, 0), (.04, .22), (.12, .23), (.125, .26), (.08, .31), (0, .33)], P, (.10, Y1 + .12, 3.06), n=24); boxr(m, -.06, .26, Y1 - .01, Y1 + .28, 2.88, 3.07, P, .02)
    mast(m, -1, H, math.radians(24)); mast(m, 1, H and H - 1.1, math.radians(-62))


def main():
    Z.REG, Z.W, Z.H = A.REG, A.W, A.H; E.REG, E.W, E.H, E.LONG = A.REG, A.W, A.H, ()
    for name, fn in (('r409', station), ('r409_deployed', lambda m, seg, f: station(m, seg, f, 10.8))):
        near, far = U.build(fn, R.YR, R.ZZ, 24), U.build(fn, R.YR, R.ZZ, 6); Q = V([p[0] for t in near[0].tris for p in t]); print(name, [sum(len(q.tris) for q in x) for x in (near, far)], Q.min(0).round(2), Q.max(0).round(2))
        for v in R.PAL: write_obj8(object_path('vehicles/%s_%s.obj' % (name, v)), [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 300, near), (300, 3000, far))], '../../textures/zil131_kung_%s.png' % v, '../../textures/zil131_kung_NML.png')


if __name__ == '__main__': main()
