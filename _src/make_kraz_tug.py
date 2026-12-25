"""Аеродромний баластний тягач на КрАЗі: бортова платформа з бетонними блоками.

Джерела: фото й масштабна модель баластного тягача КрАЗ-255Б (karopka.ru, airliner-models.org; лише для огляду); кабіна й шасі - з make_tz22.py
за кресленням КрАЗ-258. Через це задні колеса здвоєні, як у дорожніх КрАЗ-257/258, а не широкі одинарні, як у КрАЗ-255Б.
Припущення: розміри платформи, блоків і шафи знято з фото на око.
kraz_tug_khaki - військовий; kraz_tug_yellow - жовта кабіна, зелена платформа.
Осі: x праворуч, y уперед, z вгору; початок координат на землі посередині машини, ніс на північ.
Запуск: python make_kraz_tug.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

import make_tm59 as M
import make_skp11 as Z
from airframe import Skin, soft
from asset_kit import Kit, Mesh, face, turn
from library_paths import object_path, texture_path
from make_stand_equipment import box, pipe
from tileable import normal_map
from xpobj import write_obj8

T, A = M.T, M.A; TREG = A.REG
REG = {'bed': (0, 1024, 1536, 120), 'frame': (0, 1148, 1024, 64), 'cab2': (1540, 1024, 300, 300), 'conc': (0, 1216, 1024, 400), 'plank': (1028, 1330, 1016, 280), 'blk': (0, 1620, 600, 100), 'steel': (604, 1620, 420, 40), 'lamp': (1028, 1620, 128, 128), 'stripe': (1160, 1620, 512, 64),
       'dark': (1676, 1620, 64, 64), 'lred': (1744, 1620, 64, 64), 'orange': (1812, 1620, 64, 64), 'white': (1880, 1620, 64, 64), 'redp': (604, 1664, 420, 56), 'rope': (1160, 1688, 400, 40)}
K = Kit('kraz_tug', REG, 2048, 2048, ('bed', 'frame', 'steel', 'blk', 'redp', 'stripe', 'rope'), 71)
PAL = {'khaki': {'cab': (84, 92, 60), 'body': (84, 92, 60), 'rim': (58, 62, 48), 'ink': (222, 222, 212)}, 'yellow': {'cab': (214, 160, 34), 'body': (52, 92, 66), 'rim': (50, 50, 48), 'ink': (30, 30, 28), 'wear': .7}}
SHIFT, Y0, Y1, ZF, ZT, BW = 11.4, 7.55, 11.50, 1.24, 1.80, 1.30                                  # зсув початку; платформа: задок, передок, підлога, верх борту, півширина


def marks(d, rel, P):
    M.marks(d, rel, P); x, y, w, h = TREG['bumper']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=(30, 30, 29))
    for k in range(14): d.polygon([(x + (k + q) * w / 14 + s, yy) for q, s, yy in ((0, 0, y), (.5, 0, y), (.5, -h * .5, y + h - 1), (0, -h * .5, y + h - 1))], fill=(222, 178, 26))


def textures(v):
    P = PAL[v]; c = np.array(P['body'], float); A.R, A.AXF, A.AXM, A.AXR = T.R, T.AXF, T.AXM, T.AXR; Z.REG, Z.W, Z.H = TREG, 2048, 2048
    A.textures(v, 'kraz_tug', PAL, marks, T.YR, T.ZR, T.CAB0); K.rel[:] = 0; K.metal[:] = 0; K.gloss[:] = 50
    K.paint('bed', c, 1.5, .12, 80, 0, .35); K.paint('frame', c, 1.9, .07, 85, 0, .25); K.paint('cab2', c, 1.9, .10, 85, 0, .30); K.lines('cab2', us=(.04, .96), vs=(.04, .96), w=3)
    K.concrete('conc', (150, 147, 138), .5, None, 4, .05); K.wood('plank', (108, 94, 74), 9)
    K.paint('steel', (146, 146, 142), 2.2, .04, 140, 150); K.paint('blk', (36, 36, 35), 2.0, .12, 60); K.paint('redp', (170, 30, 24), 2.0, .05, 120); K.fill('rope', (92, 88, 78), 30)
    for k, q, g in (('dark', (16, 16, 15), 12), ('lred', (164, 24, 18), 200), ('orange', (222, 116, 20), 200), ('white', (206, 204, 196), 60)): K.fill(k, q, g)
    K.paint('stripe', (222, 178, 26), 2.0, .08, 90); K.draw('stripe', lambda d, w, h: [d.polygon([(i * 64 + 32, 0), (i * 64 + 64, 0), (i * 64 + 32, h), (i * 64, h)], fill=(30, 30, 29)) for i in range(-1, w // 64 + 1)])
    K.fill('lamp', (206, 210, 208), 235)
    f = texture_path('kraz_tug_%s.png' % v); im = np.asarray(Image.open(f)).copy(); im[1024:, :, :3] = K.rgb[1024:].clip(0, 255); im[1024:, :, 3] = 255; Image.fromarray(im, 'RGBA').save(f, optimize=True)
    if v == 'khaki':
        f = texture_path('kraz_tug_NML.png'); nm = np.asarray(Image.open(f)).copy(); q = np.asarray(normal_map(K.rel, K.gloss, 0)).copy(); q[..., 2] = K.metal.clip(0, 255); nm[1024:] = q[1024:]; Image.fromarray(nm, 'RGBA').resize((1024, 1024), Image.BOX).save(f, optimize=True)


def platform(m):
    lo = Z.LOW; bx = lambda a, b, *q: box(m, min(a, b), max(a, b), *q)
    for s in (-1, 1): bx(s * .36, s * .46, Y0 + .12, Y1 - .05, 1.06, ZF - .07, 'frame', .008)                  # лонжерони й поперечки
    for y in np.arange(Y0 + .25, Y1 - .1, .62): box(m, -BW + .06, BW - .06, y - .035, y + .035, ZF - .11, ZF - .03, 'frame', .006)
    box(m, -BW, BW, Y0, Y1, ZF - .035, ZF, 'plank', .004)
    for s in (-1, 1):                                                                       # борти зі штампованими полями
        bx(s * (BW - .035), s * BW, Y0, Y1, ZF - .07, ZT, 'bed', .008); bx(s * (BW - .05), s * (BW + .028), Y0 - .01, Y1 + .01, ZT - .035, ZT + .02, 'bed', .01); bx(s * BW, s * (BW + .022), Y0, Y1, ZF - .07, ZF + .0, 'bed', .008)
        n = 5
        for k in range(n + 1): y = Y0 + .035 + (Y1 - Y0 - .07) * k / n; bx(s * (BW - .005), s * (BW + .026), y - .035, y + .035, ZF - .05, ZT - .02, 'bed', .009)
        if not lo:
            for k in range(3): y = Y0 + .75 + 1.2 * k; pipe(m, [(s * (BW + .03), y - .05, ZF - .080), (s * (BW + .03), y + .05, ZF - .080)], .014, 'steel', 8)   # петлі
            for y in (Y0 + .05, Y1 - .05): pipe(m, [(s * (BW + .035), y, ZT - .16), (s * (BW + .035), y, ZT - .05)], .010, 'steel', 8); bx(s * (BW + .02), s * (BW + .05), y - .02, y + .02, ZT - .19, ZT - .155, 'steel', .004)
    for y, e in ((Y0, -1), (Y1, 1)):                                                        # задній і передній борти
        a, b = sorted((y, y - e * .035)); box(m, -BW + .036, BW - .036, a, b, ZF - .07, ZT, 'bed', .008); a, b = sorted((y - e * .05, y + e * .025)); box(m, -BW + .05, BW - .05, a, b, ZT - .035, ZT + .02, 'bed', .01)
        for k in range(5): x = (-1 + k * .5) * (BW - .08); a, b = sorted((y - e * .005, y + e * .026)); box(m, x - .035, x + .035, a, b, ZF - .05, ZT - .02, 'bed', .009)
    for k in range(4): box(m, -BW + .10, BW - .10, Y1 - .030, Y1 - .004, ZT + .10 + k * .17, ZT + .21 + k * .17, 'bed', .006)   # ґратчасте продовження переднього борту
    for x in (-BW + .16, -.42, .42, BW - .16): box(m, x - .03, x + .03, Y1 - .062, Y1 - .031, ZT - .25, ZT + .75, 'frame', .006)
    for x in (-.96, .96): bx(x - .24, x + .24, Y0 - .03, Y0 - .004, ZF - .062, ZF - .012, 'stripe', .003)


def loop(m, x, y, z): pipe(m, [(x - .075, y, z - .04), (x - .075, y, z + .085), (x + .075, y, z + .085), (x + .075, y, z - .04)], .012, 'steel', 10, bend=.05)


def ballast(m):
    """чотири бетонні блоки впритул до бортів на дерев'яних підкладках; вище борту, щоб читалися здалеку"""
    for y0, y1, h in ((Y0 + .30, Y0 + 1.50, .92), (Y0 + 1.58, Y0 + 2.78, .92)):
        for s in (-1, 1):
            a, b = sorted((s * .03, s * 1.16)); box(m, a, b, y0, y1, ZF + .07, ZF + .07 + h - (.03 if s > 0 else 0), 'conc', .025)
            for y in (y0 + .22, y1 - .22): box(m, a + .02, b - .02, y - .05, y + .05, ZF - .004, ZF + .075, 'plank', .006)
            for x in (a + .24, b - .24): loop(m, x, (y0 + y1) / 2, ZF + .07 + h - (.03 if s > 0 else 0))
    if not Z.LOW:                                                                           # буксирний трос кільцями на блоці
        for k in range(3): r = .30 + .035 * k; z = ZF + .07 + .92 + .014 + .004 * k; pipe(m, [(-.60 + r * math.cos(q), Y0 + .78 + r * .62 * math.sin(q), z) for q in np.linspace(0, 2 * math.pi, 33)], .013, 'rope', 8)


def rear(m):
    lo = Z.LOW; box(m, -1.18, 1.18, 7.62, 7.72, .72, .86, 'blk', .015); [box(m, *sorted((s * .34, s * .42)), 7.66, 8.02, .72, 1.07, 'blk', .01) for s in (-1, 1)]
    for s in (-1, 1): box(m, *sorted((s * .86, s * 1.10)), 7.60, 7.64, .75, .83, 'lred', .006); box(m, *sorted((s * 1.11, s * 1.17)), 7.60, 7.64, .75, .83, 'orange', .006)   # ліхтарі; бризковики штатні
    box(m, -.17, .17, 7.50, 7.63, .68, .94, 'frame', .015)                                  # буксирний пристрій: верхня й нижня щоки зі шворнем
    for z in (.70, .90): box(m, -.11, .11, 7.27, 7.51, z - .016, z + .016, 'blk', .006)
    pipe(m, [(0, 7.345, .66), (0, 7.345, .955)], .024, 'steel', 12)
    if not lo: pipe(m, [(0, 7.345, .955), (0, 7.345, 1.0), (.07, 7.345, 1.0)], .008, 'steel', 8, bend=.02); [box(m, *sorted((s * 1.332, s * 1.342)), y - .04, y + .04, ZF - .06, ZF - .015, 'orange', .003) for s in (-1, 1) for y in (Y0 + .42, Y0 + 2.0, Y1 - .42)]


def cabinet(m):
    """шафа для інструментів між кабіною й платформою, вогнегасник на стояку запаски, маячок"""
    box(m, -1.27, -.34, 11.56, 11.98, 1.08, 1.86, 'cab2', .015); box(m, -1.283, -1.265, 11.60, 11.94, 1.14, 1.80, 'cab2', .006)
    if not Z.LOW:
        for z in (1.28, 1.60): pipe(m, [(-1.285, 11.612, z - .04), (-1.285, 11.612, z + .04)], .010, 'steel', 8)
        box(m, -1.296, -1.28, 11.88, 11.905, 1.40, 1.50, 'steel', .004)
    c = (1.19, 11.95, 1.42); turn(m, [(0, 0), (.068, 0), (.075, .012), (.075, .42), (.058, .47), (.026, .49), (.026, .53), (0, .53)], 'redp', c, n=18); box(m, 1.07, 1.28, 11.86, 12.035, 1.38, 1.425, 'frame', .006); pipe(m, [(1.19, 11.95, 1.93), (1.19, 11.88, 1.93), (1.22, 11.865, 1.90), (1.255, 11.88, 1.60)], .011, 'blk', 8, bend=.03)
    turn(m, [(.085, -.02), (.085, .02), (.07, .03), (.066, .12), (.045, .155), (0, .16)], 'orange', (0, 12.55, 2.575), n=20)


def spare(t):
    """зайве зі штатного шасі: ліва запаска з її стояками (там шафа) і ліхтарі тягача (є свої на балці)"""
    P = np.array([q[0] for q in t]); a, b = P.min(0), P.max(0); return (b[0] < .012 and a[1] > 11.59 and b[1] < 12.01 and b[2] > 1.10 and a[2] > 1.0) or (b[1] < 8.052 and a[1] < 8.0 and a[2] > .915 and np.abs(P[:, 0]).min() > .58)


def build(seg):
    m, g = M.truck(seg); m.tris = [t for t in m.tris if not spare(t)]; K.bind(); [f(m) for f in (platform, ballast, rear, cabinet)]; Z.LOW = False; o = (0, -SHIFT, 0)
    for q in (m, g): q.tris = [tuple((np.asarray(p) + o, n, u) for p, n, u in t) for t in q.tris]
    return m, g


def main():
    for v in PAL: textures(v)
    near, far = build(26), build(8)
    for v in PAL: write_obj8(object_path('vehicles/kraz_tug_%s.obj' % v), [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 300, near), (300, 3000, far))], '../../textures/kraz_tug_%s.png' % v, '../../textures/kraz_tug_NML.png')
    P = np.array([p[0] for t in near[0].tris for p in t]); print('kraz_tug', [sum(len(q.tris) for q in x) for x in (near, far)], P.min(0).round(2), P.max(0).round(2))


if __name__ == '__main__': main()
