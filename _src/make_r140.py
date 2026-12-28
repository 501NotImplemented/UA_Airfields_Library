"""ЗІЛ-131 з кунгом: звичайний (vehicles/zil131_kung_*) і радіостанція Р-140 у похідному стані (vehicles/r140_*).

Вигляд і пропорції - за фото машин з усіх боків (karopka.ru, drive2.ru, all-audio.pro; лише перегляд); масштаб за базою ЗІЛ-131 (3350 + 1250 мм).
Шасі й кабіна - make_zil131_airfield. Припущення: креслень кузова немає, довжину 4,72 м, ширину 2,4 м і висоту 3,3 м виведено з фото (похибка до 5 %);
набір люків, накриття антен і вантаж на даху узагальнені. Написів, номерів і емблем немає.
Осі: x праворуч, y вперед, z вгору. Запуск: python make_r140.py [тека виводу]"""
import math

import numpy as np

import kung_glass as K
import make_stand_equipment as E
import make_zil131_airfield as U
from asset_kit import face, turn
from library_paths import object_path
from xpobj import Mesh, write_obj8

A, Z, C = U.A, U.Z, U.C
pipe, boxr, rext, flat, rounded = E.pipe, Z.boxr, Z.rext, Z.flat, Z.rounded
P, V = U.PAINT, np.array
Y0, Y1, W, ZB, ZS, ZT, XT = -.62, 4.10, 1.20, 1.24, 2.84, 3.22, .84                          # кузов: задок, передок, півширина, низ, злам борту, дах, край даху
YR, ZZ = (Y0, Y1), (1.2, 3.3)
SL = V([ZT - ZS, 0, W - XT]); SL = SL / np.linalg.norm(SL)                                  # нормаль похилої частини даху


def prof(y): return rounded([(-W, ZB), (W, ZB), (W, ZS), (XT, ZT), (0, ZT + .045), (-XT, ZT), (-W, ZS)], .05, 4 if not Z.LOW else 1)


def window(m, s, y, z, w=.46, h=.46, slope=False):
    """вікно в рамі із заокругленими кутами; slope - на похилій частині даху"""
    hi = not Z.LOW; n = V([s * SL[0], 0, SL[2]]) if slope else V([s, 0, 0.]); v = V([-s * SL[2], 0, SL[0]]) if slope else V([0, 0, 1.]); u = V([0, 1., 0]); o = V([s * (W + XT) / 2, y, (ZS + ZT) / 2]) if slope else V([s * W, y, z])
    q = rounded([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], .07, 4 if hi else 1); R = lambda k, d: [o + u * a * k + v * b * k + n * d for a, b in q]
    K.opening(m, o, u, v, n, q, P) if hi else face(m, R(1, .004), n, [Z.uv('dark', .5, .5)] * len(q)); pipe(m, [tuple(p) for p in R(1, .008) + R(1, .008)[:1]], .020, P, 8, bend=0, caps=False); face(m.glass, R(.98, .012), n, [Z.uv('glass', .5, .5)] * len(q))
    if hi and not slope: boxr(m, *sorted((s * W, s * (W + .055))), y - w / 2 - .05, y + w / 2 + .05, z + h / 2 + .035, z + h / 2 + .05, P, .004)                              # козирок від дощу


def inside(m, prof, ys):
    """внутрішня обшивка кузова: видно крізь вікна"""
    if not Z.LOW: K.lining(m, lambda b: U.loft(b, lambda y: Z.offset(prof(y), K.T), [ys[0] + K.T, *ys[1:-1], ys[-1] - K.T], .004, 1, flat('interior')), 'interior', 'seat')


def hinge(m, s, y, z, x, L=.10): boxr(m, *sorted((s * (x - .004), s * (x + .018))), y - .012, y + .012, z - L / 2, z + L / 2, P, .004)


def hatch(m, s, y0, y1, z0, z1, f, latches=1, t=.012):
    hi = not Z.LOW; U.door(m, s, [(y0, z0), (y1, z0), (y1, z1), (y0, z1)], W, f, hi, .03, t)
    if not hi: return
    for k in range(latches): U.latch(m, s, y0 + .07, z0 + (z1 - z0) * (k + 1) / (latches + 1), W + t - .002, hi)
    for z in (z0 + (z1 - z0) * .2, z1 - (z1 - z0) * .2): hinge(m, s, y1 + .012, z, W, min(.10, (z1 - z0) * .3))


def wheel(m, x, y, z, seg):
    """запаска на задній стінці, диском назовні"""
    t = Mesh(); A.wheel(t, 0, 0, 0, 1, 32 if seg > 12 else seg); R = V([[0, 1., 0], [-1, 0, 0], [0, 0, 1]]); c = V([x, y, z]); m.tris += [tuple((R @ p + c, R @ n, u) for p, n, u in q) for q in t.tris]
    boxr(m, x - .20, x + .20, Y0 - .06, Y0 + .01, z - .05, z + .05, P, .01); boxr(m, x - .05, x + .05, Y0 - .06, Y0 + .01, z - .42, z + .42, P, .01); Z.tube(m, (x, Y0, z), (x, y - .10, z), .035, 'chassis', 10)
    for s in (-1, 1): pipe(m, [(x + s * .16, Y0 - .02, z - .66), (x + s * .16, y + .02, z - .62), (x + s * .16, y - .14, z - .60)], .018, P, 8, bend=.04)                            # полиця під шиною


def kung(m, seg, f, vent=(-.50, .55)):
    hi = seg > 12; ys = (Y0, Y1); U.loft(m, prof, (Y0, Y0 + .5, Y1 - .5, Y1), .04 if hi else .02, 3 if hi else 1, f); inside(m, prof, (Y0, Y0 + .5, Y1 - .5, Y1))
    if hi: [U.band(m, prof, y - .022, y + .022, .004, f) for y in (Y0 + .95, 1.55, 2.62, Y1 - .16)]
    for s in (-1, 1):                                                                        # підрамник, нижня обв'язка, жолоб уздовж зламу
        boxr(m, s * .42 - .05, s * .42 + .05, Y0 + .05, Y1 - .04, 1.02, ZB + .01, 'chassis', .008); boxr(m, *sorted((s * (W - .07), s * (W + .012))), Y0 + .01, Y1 - .01, ZB - .07, ZB + .035, P, .008)
        if hi: boxr(m, *sorted((s * (W - .012), s * (W + .018))), Y0 + .03, Y1 - .03, ZS - .005, ZS + .013, P, .004)
    for y in (Y0 + .12, .45, 1.975, 3.10, 3.96): boxr(m, -W + .06, W - .06, y - .04, y + .04, ZB - .10, ZB + .01, 'chassis', .006)
    window(m, -1, 2.98, 2.42); window(m, 1, 2.12, 2.42); [window(m, s, y, 0, .46, .30, True) for s, y in ((-1, 2.98), (1, 2.12))]
    hatch(m, -1, -.46, .30, 1.42, 2.62, f, 2); hatch(m, -1, 2.78, 3.14, 1.46, 1.72, f); hatch(m, 1, -.40, .30, 1.42, 2.70, f, 2); hatch(m, 1, 3.10, 3.72, 1.40, 2.06, f, 1)
    if hi:
        U.louvres(m, (-W, .72, 2.40), (0, 1, 0), (0, 0, 1), (-1, 0, 0), .34, .22, 6, hi); U.louvres(m, (W, .74, 1.72), (0, 1, 0), (0, 0, 1), (1, 0, 0), .34, .26, 7, hi)
        boxr(m, -W - .09, -W, 1.02, 1.40, 2.46, 2.62, P, .015); boxr(m, W, W + .07, 1.10, 1.34, 2.44, 2.66, P, .012)                                                              # короби вентиляції
        for s, y in ((-1, 2.20), (1, 1.48)): pipe(m, [(s * W, y - .10, 1.62), (s * (W + .045), y - .10, 1.62), (s * (W + .045), y + .10, 1.62), (s * W, y + .10, 1.62)], .010, P, 8, bend=.02)
        for y in (3.66, 2.62): turn(m, [(.035, 0), (.035, .012), (.026, .022), (0, .026)], 'orange', (-W - .001, y, ZB + .10), (-1, 0, 0), 14)
    # задня стінка: двері з вікном праворуч, запаска ліворуч, драбина, ліхтарі
    U.rdoor(m, .28, .98, 1.34, 2.96, Y0, f, hi, .05)
    if hi:
        boxr(m, .47, .80, Y0 - .020, Y0 - .009, 2.38, 2.70, P, .004); K.opening(m, (.635, Y0 - .020, 2.54), (1, 0, 0), (0, 0, 1), (0, -1, 0), [(-.135, -.13), (.135, -.13), (.135, .13), (-.135, .13)], P); face(m.glass, [(.50, Y0 - .026, 2.41), (.77, Y0 - .026, 2.41), (.77, Y0 - .026, 2.67), (.50, Y0 - .026, 2.67)], V([0, -1., 0]), [Z.uv('glass', .5, .5)] * 4)
        U.latch(m, 1, .36, 2.00, Y0 - .012, hi, True); [boxr(m, .965, .995, Y0 - .024, Y0 - .006, z - .06, z + .06, P, .004) for z in (1.62, 2.12, 2.72)]
        pipe(m, [(.20, Y0, 1.70), (.20, Y0 - .06, 1.70), (.20, Y0 - .06, 2.30), (.20, Y0, 2.30)], .012, 'steel', 8, bend=.03)
    wheel(m, -.46, Y0 - .25, 2.02, seg)
    for x in (.44, .84): pipe(m, [(x, Y0 - .012, 1.30), (x, Y0 - .30, .48)], .018, P, 8)
    for k in range(4): t = (k + .6) / 4.2; boxr(m, .44, .84, Y0 - .03 - .27 * t - .045, Y0 - .03 - .27 * t + .045, 1.30 - .82 * t - .009, 1.30 - .82 * t + .009, P, .004)
    boxr(m, -1.12, 1.12, Y0 + .03, Y0 + .10, .98, ZB - .05, 'chassis', .01); U.rear_gear(m, seg, Y0 + .04, 1.06)
    # дах: грибок, люк, поручні; фільтровентиляція над кабіною
    turn(m, [(.05, -.02), (.05, .16), (.13, .165), (.13, .185), (.10, .23), (0, .25)], P, (*vent, ZT + .02), n=24 if hi else 8); rext(m, rounded([(1.35, ZT + .01), (1.95, ZT + .01), (1.95, ZT + .11), (1.35, ZT + .11)], .03, 2 if hi else 1), -.30, .30, .02 if hi else 0, flat(P), 'x', 2 if hi else 0)
    boxr(m, -.98, -.34, Y1 - .01, Y1 + .30, 2.70, 3.06, P, .03)
    if hi: U.louvres(m, (-.66, Y1 + .30, 2.88), (1, 0, 0), (0, 0, 1), (0, 1, 0), .44, .22, 6, hi); pipe(m, [(-.34, Y1 + .16, 2.84), (-.24, Y1 + .16, 2.84), (-.22, Y1 + .05, 2.94), (-.22, Y1 - .01, 2.94)], .045, 'black', 12, bend=.06)


def cover(m, x, y, z, r, h, reg='plate'):
    """брезентовий чохол, затягнутий знизу мотузкою: складки сходяться догори"""
    lo = Z.LOW; n = 8 if lo else 44; K = [(0, .50), (.05, .80), (.12, .74), (.18, .92), (.34, 1.0), (.55, .90), (.76, .62), (.92, .30), (1, .10)]; q0 = np.array(K)
    q = np.linspace(0, 1, 6 if lo else 18); R = np.interp(q, q0[:, 0], q0[:, 1]); fold = lambda a, t: 1 + (.075 * math.sin(7 * a + 2.5 * t) + .035 * math.sin(13 * a - 4 * t)) * (1 - .6 * abs(2 * t - 1))
    G = [[V([x + r * k * fold(a, t) * math.cos(a) + .10 * r * math.sin(3 * t), y + r * k * fold(a, t) * math.sin(a), z + h * t]) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)] for k, t in zip(R, q)]
    c = V([x, y, z + h * .4]); Z.grid(m, G, flat(reg), close_j=True, nfix=lambda p, a: a if np.dot(a, p - c) >= 0 else -a); Z.cap(m, G[0], (0, 0, -1), flat(reg)); Z.cap(m, G[-1], (0, 0, 1), flat(reg))
    if not lo: pipe(m, [(x + r * .79 * math.cos(a), y + r * .79 * math.sin(a), z + h * .12) for a in np.linspace(0, 2 * math.pi, 21)], .008, 'black', 6, bend=0)


def radio(m, seg, f):
    """похідне укладання Р-140: щогли в трубах, ящики й котушки над кабіною, секції щогл і чохли на даху"""
    kung(m, seg, f); hi = seg > 12
    for y in (Y1 - .16, Y0 + .12):                                                           # складені щогли на правому борті
        x = W + .115; turn(m, [(0, 1.06), (.060, 1.06), (.060, 2.96), (.048, 2.97), (.048, 3.14), (.034, 3.15), (.034, 3.30), (0, 3.31)], P, (x, y, 0), n=18 if hi else 6)
        for z in (1.40, 2.05, 2.72): boxr(m, W - .005, x + .075, y - .075, y + .075, z - .022, z + .022, P, .006)
        if hi: boxr(m, x + .055, x + .15, y - .05, y + .05, 1.52, 1.70, 'chassis', .01); pipe(m, [(x + .15, y, 1.61), (x + .19, y, 1.61), (x + .19, y, 1.45), (x + .24, y, 1.45)], .010, 'steel', 8)
        cover(m, x, y, 3.10, .13, .56)
    for s in (-1, 1):                                                                        # поручні даху
        pipe(m, [(s * .80, Y0 + .10, ZT), (s * .80, Y0 + .10, ZT + .13), (s * .80, Y1 - .10, ZT + .13), (s * .80, Y1 - .10, ZT)], .014, P, 8, bend=.03)
        for y in (.75, 1.95, 3.0) if hi else (): pipe(m, [(s * .80, y, ZT), (s * .80, y, ZT + .13)], .011, P, 6)
    for k, (x, r) in enumerate(((.42, .045), (.53, .045), (.64, .045), (.475, .042), (.585, .042))): z = ZT + .085 + (.080 if k > 2 else 0); Z.tube(m, (x, -.30, z), (x, 3.35, z), r, P if k % 2 else 'cabpaint', 12 if hi else 4)        # секції щогл
    for y in (-.05, .95, 2.15, 3.10): boxr(m, .35, .71, y - .02, y + .02, ZT + .00, ZT + .045, 'chassis', .004); pipe(m, [(.355, y, ZT + .03), (.39, y, ZT + .222), (.67, y, ZT + .222), (.705, y, ZT + .03)], .008, 'black', 6, bend=.03) if hi else None
    cover(m, -.48, 3.55, ZT + .02, .26, .42); cover(m, .48, 3.72, ZT + .02, .20, .30)
    # полиця над кабіною на передній стінці: ящики й дві котушки кабелю
    y0, y1, z = Y1 + .02, Y1 + .86, 2.70
    for x in (-.22, .40, 1.02): boxr(m, x - .02, x + .02, y0 - .03, y1, z - .04, z, P, .005); pipe(m, [(x, y0 - .02, z + (.52 if x < 1 else .33)), (x, y1 - .04, z)], .012, P, 8)
    for y in np.linspace(y0 + .06, y1 - .02, 6): boxr(m, -.24, 1.04, y - .018, y + .018, z - .002, z + .018, P, .004)
    pipe(m, [(-.24, y0, z + .20), (-.24, y1, z + .20), (1.04, y1, z + .20), (1.04, y0, z + .20)], .012, P, 8, bend=.05); [pipe(m, [(x, y1, z), (x, y1, z + .20)], .010, P, 6) for x in (-.22, .40, 1.02)]
    boxr(m, -.16, .34, y0 + .06, y0 + .36, z + .018, z + .34, P, .015); boxr(m, -.12, .30, y0 + .44, y0 + .76, z + .018, z + .24, P, .012)
    for x in (.44, .72):                                                                     # котушки
        c = (x, y0 + .42, z + .255); turn(m, [(.04, 0), (.235, 0), (.235, .012), (.14, .012), (.14, .03), (.19, .032), (.19, .208), (.14, .21), (.14, .228), (.235, .228), (.235, .24), (.04, .24)], 'chassis', c, (1, 0, 0), 28 if hi else 8, 30); turn(m, [(.1905, .034), (.1905, .206)], 'cable', c, (1, 0, 0), 28 if hi else 8)
        for q in (.0, .24): face(m, [V(c) + V([q, .05 * math.cos(t), .05 * math.sin(t)]) for t in np.linspace(0, 2 * math.pi, 10, endpoint=False)], V([1. if q else -1, 0, 0]), [Z.uv('steel', .5, .5)] * 10)
    Z.tube(m, (.41, y0 + .42, z + .255), (.99, y0 + .42, z + .255), .018, 'steel', 8)
    for x in (.425, .975): boxr(m, x - .012, x + .012, y0 + .38, y0 + .46, z, z + .30, P, .004)


def marks(M, d, rel, pal): pass


PAL = {'khaki': dict(U.KHAKI, wear=.7), 'green': {'cab': (78, 98, 78), 'body': (78, 98, 78), 'rim': (44, 48, 44), 'bumper': (44, 48, 44), 'wear': .6}}


def main():
    Z.REG, Z.W, Z.H = A.REG, A.W, A.H; E.REG, E.W, E.H, E.LONG = A.REG, A.W, A.H, ()
    for v in PAL: A.textures(v, 'zil131_kung', PAL, U.mk(YR, ZZ, marks), YR, ZZ, C.CAB0)
    for name, fn in (('zil131_kung', kung), ('r140', radio)):
        near, far = U.build(fn, YR, ZZ, 24), U.build(fn, YR, ZZ, 6); Q = V([p[0] for t in near[0].tris for p in t]); print(name, [sum(len(q.tris) for q in x) for x in (near, far)], Q.min(0).round(2), Q.max(0).round(2))
        for v in PAL: write_obj8(object_path('vehicles/%s_%s.obj' % (name, v)), [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 300, near), (300, 3000, far))], '../../textures/zil131_kung_%s.png' % v, '../../textures/zil131_kung_NML.png')


if __name__ == '__main__': main()
