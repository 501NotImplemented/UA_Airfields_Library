"""Урал із кунгом типу К-375 (vehicles/ural_kung_*) і пересувний командний пункт на ньому: у поході (ural_command_post_*) і розгорнутий (ural_command_post_deployed_*).

Вигляд - за фото машин з усіх боків (kolesa.ru, hdpic.club, karopka.ru; лише перегляд). Шасі, передок і кабіна - make_apa5d (за кресленням Урал-4320), вікна й люки - make_r140.
Припущення: креслень кузова немає, довжину 4,5 м, ширину 2,44 м і висоту 3,3 м виведено з фото за базою шасі (похибка до 5 %); набір люків і антен узагальнений, розгорнута щогла 11 м - типова висота.
Написів, номерів і емблем немає. Осі: x праворуч, y вперед, z вгору. Запуск: python make_ural_kung.py [тека виводу]"""
import math

import numpy as np

import make_r140 as R
import make_stand_equipment as E
import make_ural_fire as F
from asset_kit import face, turn
from library_paths import object_path
from xpobj import Mesh, write_obj8

U, A, Z, P, V = R.U, R.A, R.Z, R.P, np.array
A.DISC, A.NL, A.NOSE = A.UC.disc, 24, '375'; A.R, A.HW, A.AXF, A.AXM, A.AXR, A.TR = .62, .20, 6.05, 2.53, 1.10, 1.0                                                # make_ac40 ставить колеса ЗІЛ-131: повертаємо Урал-375
pipe, boxr, rext, flat, rounded, tube = E.pipe, Z.boxr, Z.rext, Z.flat, Z.rounded, Z.tube
Y0, Y1, W, ZB, ZS, ZT, XT, ZN = -.30, 4.22, 1.22, 1.15, 2.84, 3.26, .80, 1.46               # задок, передок, півширина, низ, злам борту, дах, край даху, верх вирізу над колесами
NOTCH = ((.26, ZB), (.60, ZN), (3.02, ZN), (3.36, ZB))
YR, ZZ = (Y0, Y1), (1.1, 3.35)
R.Y0, R.Y1, R.W, R.ZB, R.ZS, R.ZT, R.XT = Y0, Y1, W, ZB, ZS, ZT, XT                         # вікна, люки й запаска make_r140 стають на цей кузов
R.SL = V([ZT - ZS, 0, W - XT]) / math.hypot(ZT - ZS, W - XT)


def zbot(y): return float(np.interp(y, [a for a, _ in NOTCH], [b for _, b in NOTCH]))


def prof(y): b = zbot(y); return rounded([(-W, b), (W, b), (W, ZS), (XT, ZT), (0, ZT + .045), (-XT, ZT), (-W, ZS)], .05, 4 if not Z.LOW else 1)


def louvre_box(m, s, y, z, w, h, d=.07):
    boxr(m, *sorted((s * (W - .01), s * (W + d))), y - w / 2, y + w / 2, z - h / 2, z + h / 2, P, .014); U.louvres(m, (s * (W + d), y, z), (0, 1, 0), (0, 0, 1), (s, 0, 0), w - .06, h - .06, 6, not Z.LOW)


def awning(m, s, y, z, w=.44, h=.34, n=4):
    """відкритий люк кабельного вводу: ніша з роз'ємами й відкинута догори кришка"""
    hi = not Z.LOW; boxr(m, *sorted((s * (W - .01), s * (W + .010))), y - w / 2, y + w / 2, z - h / 2, z + h / 2, P, .004); boxr(m, *sorted((s * (W + .002), s * (W + .014))), y - w / 2 + .03, y + w / 2 - .03, z - h / 2 + .03, z + h / 2 - .03, 'dark', .002)
    c = V([s * (W + .16), y, z + h / 2 + .055]); A.obox(m, c, V([.155, 0, .045 * s]) * 1., (0, w / 2, 0), (0, 0, .006), P)
    if not hi: return
    for q in (-1, 1): pipe(m, [(s * (W + .005), y + q * (w / 2 - .02), z + .02), (s * (W + .28), y + q * (w / 2 - .02), z + h / 2 + .075)], .006, 'steel', 6)
    for k in range(n): turn(m, [(.034, 0), (.034, .02), (.026, .026), (.026, .05), (0, .052)], 'steel', (s * (W + .012), y + (k - (n - 1) / 2) * .088, z - .02), (s, 0, 0), 14)


def kung(m, seg, f):
    hi = seg > 12; ys = [Y0, Y0 + .30] + [q for a, _ in NOTCH for q in (a, a)] + [Y1 - .4, Y1]; U.loft(m, prof, ys, .04 if hi else .02, 3 if hi else 1, f); R.inside(m, prof, ys)
    if hi: [U.band(m, prof, y - .022, y + .022, .004, f) for y in (.02, 1.30, 2.36, Y1 - .14)]
    for s in (-1, 1):
        boxr(m, s * .46 - .05, s * .46 + .05, Y0 + .06, Y1 - .04, 1.12, ZB + .012, 'chassis', .006); boxr(m, s * .46 - .04, s * .46 + .04, .50, 3.12, ZB, ZN + .01, 'chassis', .006)      # підрамник під кузовом і над візком
        pts = [(s * (W - .012), y, z - .006) for y, z in ((Y0 + .03, ZB), *NOTCH, (Y1 - .03, ZB))]; pipe(m, pts, .022, P, 8 if hi else 4, bend=0)                                  # закантовка нижнього краю
        if hi: boxr(m, *sorted((s * (W - .012), s * (W + .018))), Y0 + .03, Y1 - .03, ZS - .005, ZS + .013, P, .004)
        for y in (-.16, 3.46, 4.08): boxr(m, *sorted((s * .40, s * (W - .05))), y - .035, y + .035, ZB - .08, ZB + .01, 'chassis', .006)                                        # поперечки
        for y in (.86, 2.90) if s < 0 else (2.90,): R.window(m, s, y, 2.36, .48, .48)
        for y in (.62, 2.90) if s > 0 else (.86, 1.86, 2.90): R.window(m, s, y, 0, .50, .32, True)
    awning(m, 1, .18, 1.72, .40, .30, 3); awning(m, 1, 1.02, 1.94); louvre_box(m, 1, 1.86, 2.46, .44, .30)
    R.hatch(m, 1, 3.62, 4.02, 1.40, 2.00, f, 1); R.hatch(m, -1, 1.50, 2.22, 1.56, 2.06, f, 2); R.hatch(m, -1, 3.60, 4.02, 1.30, 1.72, f, 1); louvre_box(m, -1, 1.86, 2.46, .50, .34)
    for s, y in ((1, 2.45), (-1, 1.22)) if hi else (): pipe(m, [(s * W, y - .10, 1.72), (s * (W + .045), y - .10, 1.72), (s * (W + .045), y + .10, 1.72), (s * W, y + .10, 1.72)], .010, P, 8, bend=.02)
    if hi:
        for s in (-1, 1):
            for y in (Y0 + .18, 3.50): turn(m, [(.035, 0), (.035, .012), (.026, .022), (0, .026)], 'orange', (s * (W - .001), y, ZB + .12), (s, 0, 0), 14)
            for k in range(4): z = 1.36 + k * .36; pipe(m, [(s * .90, Y1 - .005, z), (s * .90, Y1 + .075, z), (s * 1.12, Y1 + .075, z), (s * 1.12, Y1 - .005, z)], .010, P, 8, bend=.02)      # скоби на передній стінці
    for y in (3.44, 3.82):                                                                   # ящики під кузовом
        boxr(m, 1.02, 1.205, y, y + .33, .80, ZB - .012, P, .018); boxr(m, 1.08, 1.14, y + .06, y + .27, ZB - .03, ZB + .01, 'chassis', .004)
        if hi: boxr(m, 1.20, 1.211, y + .03, y + .30, .83, 1.10, P, .004); boxr(m, 1.208, 1.224, y + .145, y + .185, 1.00, 1.06, 'steel', .003)
    # задня стінка: двері з вікном праворуч, запаска ліворуч, трап, ліхтарі
    U.rdoor(m, .26, .96, 1.28, 2.94, Y0, f, hi, .05)
    if hi:
        o = V([.61, Y0 - .012, 2.49]); q = rounded([(-.13, -.17), (.13, -.17), (.13, .17), (-.13, .17)], .05, 4); L = lambda k, d: [o + (a * k, -d, b * k) for a, b in q]
        R.K.opening(m, o, (1, 0, 0), (0, 0, 1), (0, -1, 0), q, P); pipe(m, [tuple(p) for p in L(1.06, .010) + L(1.06, .010)[:1]], .018, P, 8, bend=0, caps=False); face(m.glass, L(1, .009), V([0, -1., 0]), [Z.uv('glass', .5, .5)] * len(q))
        U.latch(m, 1, .34, 1.96, Y0 - .012, hi, True); [boxr(m, .945, .978, Y0 - .024, Y0 - .004, z - .06, z + .06, P, .004) for z in (1.56, 2.10, 2.70)]
        pipe(m, [(.19, Y0, 1.60), (.19, Y0 - .06, 1.60), (.19, Y0 - .06, 2.25), (.19, Y0, 2.25)], .012, 'steel', 8, bend=.03); boxr(m, .24, .98, Y0 - .10, Y0 + .01, 2.985, 3.00, P, .004)
    R.wheel(m, -.50, Y0 - .25, 2.02, seg); boxr(m, -.72, -.28, Y0 - .055, Y0 + .01, 1.325, 1.375, P, .008); boxr(m, -.70, -.30, Y0 - .40, Y0 - .355, 1.405, 1.437, P, .008)      # полиця запаски: опорна планка й поперечка
    for x in (.40, .82): pipe(m, [(x, Y0 + .02, ZB + .02), (x, Y0 - .02, 1.20), (x, Y0 - .28, .46)], .018, P, 8, bend=.02)
    for k in range(3): t = (k + .8) / 3.1; boxr(m, .40, .82, Y0 - .02 - .26 * t - .055, Y0 - .02 - .26 * t + .055, 1.20 - .74 * t - .009, 1.20 - .74 * t + .009, P, .004)
    boxr(m, -1.12, 1.12, Y0 + .03, Y0 + .10, .96, ZB + .01, 'chassis', .01); U.rear_gear(m, seg, Y0 + .04, 1.04, False)
    for s in (-1, 1): boxr(m, s * .42, s * .50, Y0 + .08, .32, .98, 1.08, 'chassis', .006)     # поперечка задка до лонжеронів
    # фільтровентиляція на полиці над кабіною: бочка фільтра, грибок повітрозабору, короб
    z, y0, y1 = 2.86, Y1 - .01, Y1 + .70
    for x in (-.62, .10, .86): boxr(m, x - .02, x + .02, y0, y1, z - .04, z, P, .005); pipe(m, [(x, y0, z - .34), (x, y0 + .12, z - .20), (x, y0 + .24, z - .04)], .014, P, 8) if x != .10 else None
    boxr(m, -.66, .90, y0, y1, z - .004, z + .012, P, .004)
    c = (.06, Y1 + .36, z + .235); turn(m, [(0, 0), (.15, .0), (.205, .03), (.205, .16), (.215, .165), (.215, .185), (.205, .19), (.205, .40), (.215, .405), (.215, .425), (.205, .43), (.205, .57), (.15, .60), (0, .60)], P, c, (1, 0, 0), 30 if hi else 8)
    for x in (.20, .52): boxr(m, x - .02, x + .02, Y1 + .20, Y1 + .52, z + .008, z + .09, 'chassis', .004)
    q = (-.34, Y1 + .34); turn(m, [(.075, 0), (.075, .56), (.15, .565), (.165, .60), (.15, .66), (.08, .70), (0, .71)], P, (*q, z), n=24 if hi else 8); pipe(m, [(-.28, q[1], z + .24), (.08, q[1], z + .24)], .05, 'black', 12)
    boxr(m, -.62, -.18, Y1 - .01, Y1 + .20, z + .02, z + .30, P, .015); pipe(m, [(.64, Y1 + .36, z + .235), (.76, Y1 + .36, z + .235), (.78, Y1 + .10, z + .235), (.78, Y1 - .01, z + .235)], .05, 'black', 12 if hi else 5, bend=.08)
    # дах: люк, грибки
    rext(m, rounded([(1.95, ZT + .02), (2.60, ZT + .02), (2.60, ZT + .125), (1.95, ZT + .125)], .03, 2 if hi else 1), -.32, .32, .02 if hi else 0, flat(P), 'x', 2 if hi else 0)
    for x, y in ((-.42, .55), (.42, 3.35)): turn(m, [(.05, -.01), (.05, .16), (.13, .165), (.13, .185), (.10, .23), (0, .25)], P, (x, y, ZT + .02), n=24 if hi else 8)


MX, MY, AZ = 1.10, Y0 - .13, ZT + .36                                                       # щогла на задньому правому куті; висота рамки антени на даху


def command(m, seg, f, up=False):
    """командний пункт: рамкова антена на ізоляторах по краях даху, телескопічна щогла на куті, штирі; up - щоглу піднято"""
    kung(m, seg, f); hi = seg > 12; n = 10 if hi else 4
    for s in (-1, 1): pipe(m, [(s * .74, Y0 + .10, AZ), (s * .74, Y1 - .12, AZ), (0, Y1 - .12, AZ)] if hi else [(s * .74, Y0 + .10, AZ), (s * .74, Y1 - .12, AZ)], .019, 'steel', n, bend=.10)
    if not hi: pipe(m, [(-.74, Y1 - .12, AZ), (.74, Y1 - .12, AZ)], .019, 'steel', n)
    for s in (-1, 1):
        for y in (.02, 1.02, 2.02, 3.02, 3.92) if hi else (.02, 3.92):
            turn(m, [(.045, -.02), (.045, .02), (.022, .03), (.022, .12), (.034, .125), (.026, .15), (.034, .175), (.026, .20), (.034, .225), (.020, .25), (.020, AZ - ZT)], 'black', (s * .74, y, ZT), n=14 if hi else 5)
    pipe(m, [(.74, Y0 + .12, AZ), (.74, Y0 + .02, AZ - .02), (.82, Y0 + .02, ZT - .10)], .008, 'black', 6, bend=.03)
    # щогла: кронштейни на куті кузова, секції
    S = ((.072, 3.46), (.060, 5.30), (.049, 7.10), (.039, 8.90), (.030, 10.70)) if up else ((.072, 3.46), (.060, 3.52), (.049, 3.57), (.039, 3.62), (.030, 3.74)); z0 = 1.26
    for k, (r, z) in enumerate(S): b = z0 if k == 0 else S[k - 1][1] - .02; turn(m, [(0, b), (r, b), (r, z - .05), (r + .012, z - .048), (r + .012, z - .002), (0, z)], P if k == 0 else 'steel', (MX, MY, 0), n=20 if hi else 6)
    for z in (1.42, 2.10, 2.76): boxr(m, MX - .10, MX + .10, MY - .09, Y0 + .02, z - .025, z + .025, P, .006)
    boxr(m, MX - .085, MX + .085, MY - .085, Y0 + .02, z0 - .03, z0 + .01, P, .006)
    if hi: boxr(m, MX - .05, MX + .05, MY - .16, MY - .06, 1.62, 1.82, 'chassis', .01); pipe(m, [(MX, MY - .16, 1.72), (MX, MY - .21, 1.72), (MX, MY - .21, 1.56), (MX, MY - .27, 1.56)], .010, 'steel', 8)                                       # лебідка з ручкою
    zt = S[-1][1]; t = V([MX, MY, zt])
    if up:                                                                                   # дискоконусна антена
        turn(m, [(.05, -.02), (.05, .06), (.03, .08), (.03, .16), (.055, .17), (.055, .20), (0, .21)], 'black', tuple(t), n=14 if hi else 5); k = 8 if hi else 4
        for i in range(k): a = 2 * math.pi * i / k; d = V([math.cos(a), math.sin(a), 0]); tube(m, t + d * .03 + (0, 0, .185), t + d * .62 + (0, 0, .185), .008, 'steel', 6 if hi else 3); tube(m, t + d * .03 + (0, 0, .05), t + d * .52 - (0, 0, .86), .008, 'steel', 6 if hi else 3)
        for z, r in ((5.28, 4.3), (8.88, 5.4)):                                              # відтяжки в три боки й кілки
            turn(m, [(.062, -.015), (.095, -.012), (.095, .012), (.062, .015)], 'chassis', (MX, MY, z), n=14 if hi else 5)
            for a in np.radians((18, -78, 196)):
                d = V([math.cos(a), math.sin(a), 0]); g = V([MX, MY, 0]) + d * r; tube(m, V([MX, MY, z]) + d * .085, g + (0, 0, .07), .006 if hi else .009, 'steel', 4 if hi else 3)
                if hi: tube(m, g - d * .04 + (0, 0, .12), g + d * .06 - (0, 0, .18), .014, 'chassis', 7); c = (V([MX, MY, z]) - g); c /= np.linalg.norm(c); turn(m, [(.006, 0), (.016, .02), (.016, .18), (.006, .20)], 'chassis', tuple(g + (0, 0, .07) + c * .35), tuple(c), 8)
        pipe(m, [tuple(t + (.04, 0, .02)), (MX + .10, MY, zt - 1.2), (MX + .10, MY, 3.6), (MX + .02, Y0 + .10, 3.16), (.975, Y0 + .14, 3.10)], .009, 'black', 6, bend=.2); q = V([.975, Y0 + .14, 3.10]); turn(m, [(.030, -.01), (.030, .012), (.018, .020), (.018, .045), (0, .047)], 'steel', tuple(q - R.SL[[0, 1, 2]] * .03), tuple(R.SL), n=14 if hi else 5)                                   # фідер
        pipe(m, [(W + .06, 1.02, 1.92), (W + .16, 1.02, 1.80), (W + .24, 1.0, .10), (W + .5, .9, .02), (W + 1.6, .3, .02), (W + 3.2, .5, .02)], .020, 'cable', 8 if hi else 4, bend=.14)      # кабель живлення по землі
    else: turn(m, [(.045, 0), (.052, .05), (.045, .16), (.02, .20), (0, .205)], 'chassis', tuple(t - V([0, 0, .01])), n=14 if hi else 5)                                           # чохол на верхівці
    for x, y, h in ((-.98, Y1 + .12, 4.0 if up else 1.9), (-.98, Y0 - .10, 4.0 if up else 1.9)):                                                                              # штирі на кутах передньої й задньої стінок
        e = Y1 if y > 0 else Y0; boxr(m, x - .06, x + .06, *sorted((e - math.copysign(.01, y), y + math.copysign(.06, y))), 2.70, 2.73, P, .005); turn(m, [(.04, 0), (.04, .05), (.028, .06), (.034, .10), (.028, .14), (.034, .18), (.022, .22), (.022, .30), (0, .31)], 'black', (x, y, 2.73), n=14 if hi else 5)
        tube(m, (x, y, 3.0), (x, y, 2.73 + h), .006 if hi else .009, 'black', 5 if hi else 3)


def build(body, seg):
    Z.LOW = seg <= 6; m = Mesh(); m.glass = Mesh()
    for y in (A.AXF, A.AXM, A.AXR):
        for s in (-1, 1): A.wheel(m, s * A.TR, y, A.R, s, 32 if seg > 12 else seg)
    k = len(m.tris); A.chassis(m, seg); F.tidy(m, k); m.tris[k:] = [tuple((V([p[0], p[1], min(p[2], 1.27)]) if flap else p, n, u) for p, n, u in t) for t in m.tris[k:] for flap in [all(.40 < p[1] < .46 and abs(p[0]) > .94 for p, _, _ in t)]]; A.front(m, seg); A.cab(m, seg); body(m, seg, U.make_uv(YR, ZZ)); g = m.glass; del m.glass; Z.LOW = False; return m, g


def main():
    Z.REG, Z.W, Z.H = A.REG, A.W, A.H; E.REG, E.W, E.H, E.LONG = A.REG, A.W, A.H, ()
    for v in R.PAL: A.textures(v, 'ural_kung', R.PAL, U.mk(YR, ZZ, R.marks), YR, ZZ)
    for name, fn in (('ural_kung', kung), ('ural_command_post', command), ('ural_command_post_deployed', lambda *a: command(*a, up=True))):
        near, far = build(fn, 24), build(fn, 6); Q = V([p[0] for t in near[0].tris for p in t]); print(name, [sum(len(q.tris) for q in x) for x in (near, far)], Q.min(0).round(2), Q.max(0).round(2))
        for v in R.PAL: write_obj8(object_path('vehicles/%s_%s.obj' % (name, v)), [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 300, near), (300, 3000, far))], '../../textures/ural_kung_%s.png' % v, '../../textures/ural_kung_NML.png')


if __name__ == '__main__': main()
