"""Паливомаслозаправник АТМЗ-5 на Уралі-4320 (vehicles/atmz5_*): цистерна під дугою даху, бокові ящики, задня кабіна роздачі.

Розміри - за боковим кресленням з інструкції (база 3,525 + 1,4 м дає 36 px/м, похибка до 4 %), форма - за фото ззаду, спереду й зверху; лише перегляд.
Шасі й кабіна - make_apa5d, дрібні деталі - make_zil131_airfield. Припущення: горловина, трапи, драбинка, низ цистерни.
Написи українські: «ВОГНЕНЕБЕЗПЕЧНО», знак класу 3 і табличка 30/1202 (дизельне пальне). Без номерів і емблем.
Осі: x праворуч, y уперед, z вгору. Запуск: python make_atmz5.py [тека виводу]"""
import math

import numpy as np
from PIL import ImageFont

import make_zil131_airfield as U
from library_paths import object_path
from xpobj import Mesh, write_obj8

A, Z = U.A, U.Z
uv, rext, revolve, tube, boxr, flat, rounded, obox = U.uv, U.rext, U.revolve, U.tube, U.boxr, U.flat, U.rounded, U.obox
A.DISC, A.NL = A.UC.disc, 24; A.R, A.HW, A.AXF, A.AXM, A.AXR, A.TR = .62, .20, 6.05, 2.53, 1.10, 1.0; Z.cab_w = lambda z: A.CW      # make_ac40 міняє їх на ЗІЛ-131: повертаємо Урал
P = U.PAINT; YR, ZZ = (-.1, 3.6), (.9, 2.75); XO, ZS = 1.24, 2.13                             # борт; верх ящиків
U.GLYPH['Б'] = ([[(4, 0), (0, 0), (0, 7), (3, 7), (4, 6), (4, 4), (3, 3), (0, 3)]], []); U.GLYPH['З'] = ([[(0, 6), (1, 7), (3, 7), (4, 6), (4, 4.6), (3, 3.6), (1.4, 3.6)], [(3, 3.6), (4, 2.6), (4, 1), (3, 0), (1, 0), (0, 1)]], [])


def arch(x): return 2.10 + .52 * math.sqrt(max(1 - (x / 1.14) ** 2, 0))
def prof(y):
    n = 7 if Z.LOW else 25; return [(-.50, 1.22), (.50, 1.22), (1.02, 1.42), (1.14, 1.62)] + [(1.14 * math.cos(a), 2.10 + .52 * math.sin(a)) for a in np.linspace(0, math.pi, n)] + [(-1.14, 1.62), (-1.02, 1.42)]


def hinge(m, s, x, y, z): tube(m, (s * x, y - .06, z), (s * x, y + .06, z), .012, P, 8)


def body(m, seg, uvf):
    hi = seg > 12; nr = 2 if hi else 1; sg = 24 if hi else 7
    U.loft(m, prof, [.02, 1.2, 2.4, 3.56], .03, nr, uvf)
    for y in (.60, 1.35, 2.55, 3.20) if hi else (): U.band(m, prof, y - .03, y + .03, .006, uvf)
    for s in (-1, 1): boxr(m, s * .46 - .045, s * .46 + .045, .10, 3.55, 1.13, 1.30, 'chassis', .01); boxr(m, *sorted((s * .62, s * 1.22)), .44, 2.96, 1.295, 1.312, 'chassis', .004)
    for s in (-1, 1):
        a, b = sorted((s * 1.08, s * XO)); rext(m, rounded([(.40, 1.36), (2.955, 1.36), (2.955, ZS), (.40, ZS)], .02, 2), a, b, .012, uvf, 'x', nr)
        U.door(m, s, [(.50, 1.43), (2.87, 1.43), (2.87, 2.06), (.50, 2.06)], XO, uvf, hi); [hinge(m, s, XO + .012, y, 2.075) for y in (.75, 1.35, 2.0, 2.6) if hi]; [U.latch(m, s, y, 1.50, XO + .012, hi) for y in (.85, 2.52)]
        a, b = sorted((s * .74, s * XO)); rext(m, rounded([(2.965, 1.17), (3.60, 1.17), (3.60, ZS), (2.965, ZS)], .025, 2), a, b, .015, uvf, 'x', nr)
        U.door(m, s, [(3.03, 1.24), (3.54, 1.24), (3.54, 2.06), (3.03, 2.06)], XO, uvf, hi); [hinge(m, s, XO + .012, y, 2.075) for y in (3.14, 3.43) if hi]; U.latch(m, s, 3.285, 1.32, XO + .012, hi)
        obox(m, (s * 1.0, 3.215, .86), (.20, 0, 0), (0, .004, 0), (0, 0, .32), 'rubber'); boxr(m, *sorted((s * .78, s * 1.22)), 3.20, 3.23, 1.10, 1.175, 'chassis', .004)
        boxr(m, *sorted((s * 1.13, s * (XO + .012))), .02, 3.58, ZS - .006, ZS + .012, P, .004)                                                # водостік над ящиками
        for y in (.48, 1.8, 2.9): boxr(m, *sorted((s * .50, s * 1.20)), y - .03, y + .03, 1.24, 1.30, 'chassis', .005)
        # трап і поручень на даху
        x = s * .47; t = math.atan2(arch(.56) - arch(.38), .18); e = np.array([math.cos(t), 0, s * math.sin(t)]); n = np.array([-e[2], 0, e[0]])
        for y0, y1 in ((.25, 1.42), (2.48, 3.40)):
            obox(m, np.array([x, (y0 + y1) / 2, arch(.47)]) + n * .035, e * .13, (0, (y1 - y0) / 2, 0), n * .006, 'plate'); [obox(m, np.array([x, y, arch(.47)]) + n * .014, e * .11, (0, .015, 0), n * .018, P) for y in (y0 + .08, (y0 + y1) / 2, y1 - .08)]
        x = s * .86; pts = [(x, .22, arch(.86) - .01), (x, .22, arch(.86) + .07), (x, 3.40, arch(.86) + .07), (x, 3.40, arch(.86) - .01)]; [tube(m, p, q, .013, P, 8 if hi else 4) for p, q in zip(pts, pts[1:])]; [tube(m, (x, y, arch(.86) - .01), (x, y, arch(.86) + .07), .011, P, 8) for y in (1.0, 1.8, 2.6) if hi]
    # задня кабіна роздачі: верхня стулка на всю ширину, нижні ящики обабіч буксирного вирізу
    rext(m, rounded([(-XO, 1.28), (XO, 1.28), (XO, ZS), (-XO, ZS)], .03, 3 if hi else 1), -.09, .395, .02, uvf, 'y', nr)
    U.rdoor(m, -1.15, 1.15, 1.35, 2.05, -.09, uvf, hi); [tube(m, (x - .06, -.104, 2.065), (x + .06, -.104, 2.065), .012, P, 8) for x in (-.95, -.32, .32, .95) if hi]; [U.latch(m, 1, x, 1.43, -.102, hi, rear=True) for x in (-.80, .80)]
    for s in (-1, 1):
        rext(m, rounded([tuple(q) for q in ((min(s * .60, s * XO), .95), (max(s * .60, s * XO), .95), (max(s * .60, s * XO), 1.30), (min(s * .60, s * XO), 1.30))], .02, 2), -.085, .42, .012, uvf, 'y', nr); a, b = sorted((s * .66, s * 1.18)); U.rdoor(m, a, b, 1.00, 1.23, -.085, uvf, hi, .02); U.latch(m, 1, s * .92, 1.17, -.097, hi, rear=True)
        boxr(m, *sorted((s * .84, s * 1.22)), -.07, .02, .83, .952, 'black', .01)
        for x, c in ((s * 1.13, 'amber'), (s * .95, 'red')): revolve(m, [(.048, 0), (.048, .012), (.036, .026), (0, .031)], (x, -.07, .892), (0, -1, 0), flat(c), 20 if hi else 6, caps=False)
        for y, c in ((.16, 'red'),) if hi else (): revolve(m, [(.030, 0), (.030, .006), (0, .009)], (s * XO, y, 1.12), (s, 0, 0), flat(c), 14, caps=False)
    boxr(m, -.58, .58, -.07, .20, 1.02, 1.14, 'chassis', .012); boxr(m, -.60, .60, .30, .40, .95, 1.30, 'chassis', .01)
    if hi:
        L = [(.30, .02, 1.02), (.30, .0, .60), (.31, -.01, .20), (.33, -.05, .012), (.34, -.14, .010)]; [tube(m, p, q, .008, 'chassis', 6) for p, q in zip(L, L[1:])]
    # горловина з кришкою, дихальні клапани, труби
    yn, zt = 1.95, 2.61
    revolve(m, [(.36, -.10), (.36, .02), (.31, .03), (.31, .13), (.345, .135), (.345, .165), (.26, .20), (0, .215)], (0, yn, zt), (0, 0, 1), flat(P), 36 if hi else 9, caps=False, face='out')
    for k in range(8 if hi else 0): a = math.pi * (k + .5) / 4; x, y = .345 * math.cos(a), yn + .345 * math.sin(a); tube(m, (x, y, zt + .09), (x, y, zt + .20), .013, 'steel', 8); tube(m, (x - .03 * math.sin(a), y + .03 * math.cos(a), zt + .195), (x + .03 * math.sin(a), y - .03 * math.cos(a), zt + .195), .008, 'steel', 6)
    if hi: boxr(m, -.06, .06, yn + .33, yn + .43, zt + .06, zt + .17, 'chassis', .01); tube(m, (-.11, yn, zt + .235), (.11, yn, zt + .235), .011, 'steel', 8); [tube(m, (q, yn, zt + .19), (q, yn, zt + .235), .011, 'steel', 8) for q in (-.11, .11)]
    for x, y, h in ((.13, 1.40, .14), (-.13, 2.55, .12)): revolve(m, [(.05, -.06), (.05, h), (.08, h + .005), (.08, h + .04), (.035, h + .07), (0, h + .07)], (x, y, arch(.13) - .005), (0, 0, 1), flat('steel'), 16 if hi else 5, caps=False, face='out')
    L = [(.13, 1.42, 2.665), (.13, 1.66, 2.665)]; tube(m, *L, .018, 'steel', 8); L = [(-.13, 2.53, 2.665), (-.13, 2.24, 2.665)]; tube(m, *L, .018, 'steel', 8)
    L = [(0, 2.62, 2.66), (0, 3.60, 2.66), (0, 3.66, 2.58), (0, 3.66, 1.34), (0, 3.62, 1.30), (0, 3.50, 1.30)]; [tube(m, p, q, .022, 'steel', 10 if hi else 4) for p, q in zip(L, L[1:])]; tube(m, (0, 2.62, 2.66), (0, 2.62, 2.58), .022, 'steel', 8); [boxr(m, -.04, .04, y - .015, y + .015, 2.59, 2.665, P, .004) for y in (2.95, 3.35) if hi]; [boxr(m, -.035, .035, 3.55, 3.685, z, z + .02, P, .004) for z in (1.62, 2.22) if hi]
    # драбинка, вогнегасники, запаска, маячок
    for x in (-1.14, -.84): tube(m, (x, 3.66, 1.20), (x, 3.66, 2.32), .016, P, 8 if hi else 4); [tube(m, (x, 3.59, z), (x, 3.66, z), .012, P, 8) for z in (1.28, 2.08) if hi]
    tube(m, (-.84, 3.66, 2.28), (-.84, 3.52, 2.28), .012, P, 8 if hi else 4)
    for z in (1.30, 1.58, 1.86, 2.12, 2.32): tube(m, (-1.14, 3.66, z), (-.84, 3.66, z), .013, P, 8 if hi else 4)
    U.extinguisher(m, 1.15, 3.70, 1.36, seg); boxr(m, 1.07, 1.23, 3.59, 3.77, 1.34, 1.36, 'chassis', .003); hi and boxr(m, 1.08, 1.22, 3.59, 3.64, 1.60, 1.625, 'chassis', .003)
    U.spare(m, .36, 4.05, 1.74, seg); boxr(m, -.10, .80, 3.90, 4.20, .95, 1.01, 'chassis', .01)
    zb = 2.725; revolve(m, [(.085, -.01), (.085, .025), (.07, .03)], (0, 4.75, zb), (0, 0, 1), flat('black'), 18 if hi else 6, caps=False); revolve(m, [(.068, .025), (.066, .10), (.05, .135), (0, .145)], (0, 4.75, zb), (0, 0, 1), flat('amber'), 18 if hi else 6, caps=False, face='out')


def marks(M, d, rel, pal):
    civ = sum(pal['body']) > 300; ink = (236, 236, 230) if civ else (214, 214, 200); F = lambda s: ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', int(s))
    def rhomb(t, w, h):
        c = w / 2; t.polygon([(c, 0), (w, c), (c, w), (0, c)], fill=(250, 250, 250, 255)); q = w * .04; t.polygon([(c, q), (w - q, c), (c, w - q), (q, c)], fill=(196, 30, 28, 255))
        fl = [(.50, .18), (.57, .30), (.60, .25), (.655, .38), (.63, .49), (.56, .55), (.44, .55), (.37, .49), (.345, .39), (.41, .32), (.44, .37)]; t.polygon([(a * w, b * w) for a, b in fl], fill=(250, 250, 250, 255)); t.rectangle([.36 * w, .58 * w, .64 * w, .61 * w], fill=(250, 250, 250, 255)); t.text((c, .75 * w), '3', font=F(w * .20), fill=(250, 250, 250, 255), anchor='mm')
    def adr(t, w, h):
        t.rectangle([0, 0, w - 1, h - 1], fill=(16, 16, 16, 255)); t.rectangle([6, 6, w - 7, h / 2 - 3], fill=(232, 118, 24, 255)); t.rectangle([6, h / 2 + 3, w - 7, h - 7], fill=(232, 118, 24, 255)); [t.text((w / 2, h * v), s, font=F(h * .38), fill=(16, 16, 16, 255), anchor='mm') for s, v in (('30', .27), ('1202', .74))]
    U.fill_rect(d, 'plate', tuple(int(c * .72) for c in pal['body'])); L = YR[1] - YR[0]; M.panel('body', L / 2 - .98, 1.62, 1.96, .24, U.text('ВОГНЕНЕБЕЗПЕЧНО', ink)); X = lambda x: x + 1.25
    M.panel('crear', X(-.98), 1.60, 1.96, .24, U.text('ВОГНЕНЕБЕЗПЕЧНО', ink), 2.5); M.panel('crear', X(-.20), 2.19, .40, .30, adr, 2.5); M.panel('crear', X(.46), 2.15, .26, .26, rhomb, 2.5)


PAL = {'khaki': {'cab': (86, 94, 62), 'body': (86, 94, 62), 'rim': (64, 70, 52), 'bumper': (44, 46, 40)}, 'orange': {'cab': (206, 92, 28), 'body': (206, 92, 28), 'rim': (40, 40, 40), 'bumper': (40, 40, 40), 'wear': .7}}


def build(seg, uvf):
    Z.LOW = seg <= 6; m = Mesh(); m.glass = Mesh()
    for y in (A.AXF, A.AXM, A.AXR):
        for s in (-1, 1): A.wheel(m, s * A.TR, y, A.R, s, 32 if seg > 12 else seg)
    A.chassis(m, seg); A.front(m, seg); A.cab(m, seg); body(m, seg, uvf); g = m.glass; del m.glass; Z.LOW = False; return m, g


def main():
    for v in PAL: A.textures(v, 'atmz5', PAL, U.mk(YR, ZZ, marks), YR, ZZ)
    f = U.make_uv(YR, ZZ); near, far = build(24, f), build(6, f)
    for v in PAL:
        lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 300, near), (300, 4000, far))]
        write_obj8(object_path('vehicles/atmz5_%s.obj' % v), lods, '../../textures/atmz5_%s.png' % v, '../../textures/atmz5_NML.png'); print('atmz5_%s' % v, [sum(len(g.tris) for g in q) for q in (near, far)])


if __name__ == '__main__': main()
