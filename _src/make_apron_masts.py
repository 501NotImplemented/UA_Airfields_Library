"""Високі щогли освітлення перону: masts/apron_mast_22m (драбина з огородженням, площадка, прожектори на південь) і apron_mast_30m (кругова корона з опускною рамою).

Типові конічні сталеві щогли на фланці. Конкретного фото чи паспорта не було: висоти 22 і 30 м узято з беклогу, діаметри, кількість прожекторів і вигляд корони - припущення за звичайними пропорціями таких щогл.
У Laminar є лише західна AreaFlood_HighMast. Осі: x праворуч, y вперед (північ), z вгору; при курсі 0 прожектори щогли 22 м світять на південь, шафа й драбина з півночі.
Запуск: python make_apron_masts.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

import make_skp11 as Z
from asset_kit import Kit, face, put, solid, turn
from library_paths import object_path, texture_path
from make_stand_equipment import box, pipe

K = Kit('apron_mast', {'zinc': (0, 0, 1024, 256), 'conc': (0, 256, 256, 256), 'grate': (256, 256, 256, 256), 'lens': (512, 256, 192, 160), 'cab': (704, 256, 192, 256), 'red': (896, 256, 64, 64), 'dark': (960, 256, 64, 64), 'hatch': (896, 320, 128, 192), 'glow': (512, 416, 192, 96),
                       'steel': (0, 512, 1024, 96), 'grey': (0, 608, 1024, 96), 'yellow': (0, 704, 1024, 64), 'body': (0, 768, 256, 256), 'fins': (256, 768, 256, 256)}, 1024, 1024, ('steel', 'grey', 'yellow'), 51)
LIGHTS = []


def textures():
    s = K.cut
    K.paint('zinc', (146, 151, 153), 3.2, .05, 105, 150, .10); b = np.clip(K.n('zinc', 5, 9) * .5 + K.n('zinc', 16, 30) * .5, -1, 1); s(K.rgb, 'zinc')[:] *= (1 + .07 * b)[..., None]; s(K.gloss, 'zinc')[:] += b * 18
    K.concrete('conc', (148, 145, 136), .5); K.paint('steel', (132, 136, 137), 2.1, .10, 85, 110, .2); K.paint('grey', (104, 110, 112), 2.4, .08, 85, 60, .1); K.paint('yellow', (186, 146, 40), 2.2, .10, 80, 20, .2); K.fill('dark', (34, 34, 33), 20)
    K.paint('body', (112, 117, 119), 2.8, .07, 85, 60, .1); K.paint('fins', (98, 103, 105), 2.8, .08, 80, 60, .1); x = np.arange(256); f = (x % 16 < 5).astype(float)[None] * np.ones((256, 1)); s(K.rgb, 'fins')[:] *= (1 - .45 * f)[..., None]; s(K.rel, 'fins')[:] -= f * 4
    K.fill('grate', (112, 115, 115), 60, 90); y, x = np.mgrid[0:256, 0:256]; hole = (x % 8 > 1) & (y % 32 > 2); s(K.alpha, 'grate')[hole] = 0                   # ґратчастий настил просвічується
    K.paint('cab', (150, 155, 152), 2.3, .12, 70, 40, .3); K.lines('cab', (.06, .94), (.05, .95), 3, .6, 2); K.lines('cab', (.5,), (), 2, .6, 2)
    def louvres(d, w, h):
        for q in (.14, .60):
            for i in range(6): d.line([(w * q, 40 + i * 7), (w * (q + .26), 40 + i * 7)], fill=(70, 73, 72), width=3)
        d.rectangle([w * .54, h * .48, w * .58, h * .58], fill=(48, 48, 46)); d.polygon([(w * .25, h * .36), (w * .16, h * .50), (w * .34, h * .50)], fill=(206, 172, 40), outline=(30, 30, 28)); d.line([(w * .255, h * .40), (w * .235, h * .445), (w * .265, h * .445), (w * .245, h * .485)], fill=(30, 30, 28), width=2)
    K.draw('cab', louvres); K.paint('hatch', (140, 145, 147), 2.6, .08, 90, 110, .2); K.lines('hatch', (.07, .93), (.05, .95), 3, .45, 3)
    _, _, w, h = K.reg['lens']; y, x = np.mgrid[0:h, 0:w]; u, v = x / w * 2 - 1, y / h * 2 - 1; r = np.hypot(u, v * .9); K.fill('lens', (170, 176, 180), 220, 60, .01, .02)
    s(K.rgb, 'lens')[:] *= (1 - .22 * np.clip(r, 0, 1) + .07 * np.cos(u * 22))[..., None]; lamp = (np.abs(u) < .42) & (np.abs(v) < .10); s(K.rgb, 'lens')[lamp] = (232, 226, 208); rim = np.maximum(np.abs(u), np.abs(v)) > .94; s(K.rgb, 'lens')[rim] = (52, 54, 54)
    K.fill('red', (168, 30, 24), 210, 30); K.fill('glow', (120, 120, 118), 40); K.save()
    L = np.zeros((1024, 1024, 3)); X, Y, _, _ = K.reg['lens']; L[Y:Y + h, X:X + w] = np.array((255, 236, 200.)) * (np.clip(1.25 - r * .6, 0, 1) * ~rim)[..., None]; X, Y, w, h = K.reg['red']; L[Y:Y + h, X:X + w] = (255, 50, 34)
    Image.fromarray(L.clip(0, 255).astype(np.uint8)).save(texture_path('apron_mast_LIT.png'), optimize=True)


# ---------------------------------------------------------------- вузли
def flood(m):
    """прожектор 0,62 x 0,50 x 0,24 м, світить уздовж +y, центр цапф у нулі"""
    w, h = .31, .25; solid(m, -w, w, -.10, .10, -h, h, 'body', (.7, .7), faces='ewtb'); wall_ = lambda y, a, b, n, reg: face(m, [(-a, y, -b), (a, y, -b), (a, y, b), (-a, y, b)][::n], (0, n, 0), [Z.uv(reg, *q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))][::n])
    for a, b, c, d, n in (((-w, -h), (w, -h), (w * .62, -h * .62), (-w * .62, -h * .62), (0, -.6, -1)), ((w, h), (-w, h), (-w * .62, h * .62), (w * .62, h * .62), (0, -.6, 1)), ((w, -h), (w, h), (w * .62, h * .62), (w * .62, -h * .62), (1, -.6, 0)), ((-w, h), (-w, -h), (-w * .62, -h * .62), (-w * .62, h * .62), (-1, -.6, 0))):
        nn = np.array(n, float) / np.linalg.norm(n); face(m, [(a[0], -.10, a[1]), (b[0], -.10, b[1]), (c[0], -.19, c[1]), (d[0], -.19, d[1])], nn, [Z.uv('fins', *q) for q in ((0, 0), (1, 0), (.8, 1), (.2, 1))])
    wall_(-.19, w * .62, h * .62, -1, 'fins'); wall_(.085, w - .02, h - .02, 1, 'lens')
    for a, b, c, d in ((-w, w, h - .02, h + .012), (-w, w, -h - .012, -h + .02)): box(m, a, b, .07, .125, c, d, 'grey', .004)
    for s in (-1, 1): box(m, s * w - .014, s * w + .014, .07, .125, -h, h, 'grey', .004)
    if not Z.LOW:
        for s in (-1, 1): turn(m, [(0, .0), (.035, .0), (.035, .035), (0, .035)], 'steel', (s * (w + .0), 0, 0), (s, 0, 0), 10)
        box(m, -.10, .10, -.255, -.19, -.08, .08, 'dark', .01)                                # коробка вводу


def yoke(m):
    """П-скоба знизу: вісь цапф у нулі, площина кріплення z = -.40"""
    for s in (-1, 1): box(m, s * .345 - .006, s * .345 + .006, -.025, .025, -.38, .04, 'steel', .002)
    box(m, -.351, .351, -.025, .025, -.395, -.375, 'steel', .002)


def lamp(m, p, yaw, tilt):
    """yaw - азимут світла від півночі за годинниковою, градуси; tilt - нахил униз"""
    a = -math.radians(yaw); put(m, yoke, at=p, yaw=a); put(m, flood, at=p, yaw=a, pitch=-math.radians(tilt)); t, y = math.radians(tilt), math.radians(yaw)
    if not Z.LOW: LIGHTS.append(('spill', np.array(p) + .16 * np.array([math.sin(y) * math.cos(t), math.cos(y) * math.cos(t), -math.sin(t)]), (math.sin(y) * math.cos(t), math.cos(y) * math.cos(t), -math.sin(t))))


def beacon(m, x, y, z):
    turn(m, [(.07, 0), (.07, .06), (.05, .08)], 'dark', (x, y, z), n=14); turn(m, [(.062, .08), (.066, .16), (.048, .22), (0, .235)], 'red', (x, y, z), n=14, hard=60)
    if not Z.LOW: LIGHTS.append(('red', np.array([x, y, z + .16]), None))


def shaft(m, H, r0, r1, joints):
    """конічний ствол із секцій, посаджених одна на одну; фланець на болтах, люк, фундамент"""
    R = lambda z: r0 + (r1 - r0) * z / H; n = 20; zs = [.26] + list(joints) + [H]
    for i, (a, b) in enumerate(zip(zs, zs[1:])):
        e = .010 * (len(zs) - 2 - i); cuts = np.linspace(a, b, 2 if Z.LOW else max(2, round((b - a) / 3.5) + 1))
        for c, d in zip(cuts, cuts[1:]): turn(m, [(R(c) + e, c), (R(d) + e, d)], 'zinc', n=n, rep=1)
        if i < len(zs) - 2: turn(m, [(R(b) + e, b), (R(b) - .012 + e, b + .004)], 'steel', n=n)
    s = r0 + .55; solid(m, -s, s, -s, s, -.30, .16, 'conc', (2.2, 2.2), faces='nsewt'); turn(m, [(r0, .16), (r0 + .20, .16), (r0 + .20, .195), (r0 + .01, .195), (r0 + .01, .26)], 'steel', n=24)
    if Z.LOW: return R
    for k in range(12):
        a = 2 * math.pi * k / 12 + .13; c, q = math.cos(a), math.sin(a); x, y = (r0 + .14) * c, (r0 + .14) * q
        turn(m, [(.026, .195), (.026, .225), (.014, .225), (.014, .265), (0, .265)], 'dark', (x, y, 0), n=6)
        b = math.pi * 2 * (k + .5) / 12 + .13; c, q = math.cos(b), math.sin(b); t = np.array([-q, c, 0]) * .006      # ребра жорсткості
        for sg in (-1, 1): face(m, [np.array([c * (r0 + .005), q * (r0 + .005), .195]) + t * sg, np.array([c * (r0 + .18), q * (r0 + .18), .195]) + t * sg, np.array([c * (r0 + .005), q * (r0 + .005), .46]) + t * sg], np.array([-q, c, 0]) * sg, [Z.uv('steel', *u) for u in ((0, 0), (.05, 0), (0, 1))])
    y0 = R(1.1) + .012 * len(joints); put(m, lambda mm: (face(mm, [(-.14, 0, .72), (.14, 0, .72), (.14, 0, 1.42), (-.14, 0, 1.42)], (0, 1, 0), [Z.uv('hatch', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]), solid(mm, -.14, .14, -.12, 0, .72, 1.42, 'steel', (4, .4), faces='ewtb'), box(mm, .085, .105, 0, .02, 1.02, 1.10, 'dark', .003)), at=(-y0 - .0, 0, 0), yaw=math.pi / 2)
    return R


def cabinet(m, x, y):
    """шафа керування освітленням 0,8 x 0,4 x 1,2 м"""
    solid(m, x - .46, x + .46, y - .26, y + .26, -.2, .12, 'conc', (2.2, 2.2), faces='nsewt')
    for sy in (-1, 1): face(m, [(x - .40, y + sy * .20, .16), (x + .40, y + sy * .20, .16), (x + .40, y + sy * .20, 1.30), (x - .40, y + sy * .20, 1.30)], (0, sy, 0), [Z.uv('cab', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    for sx in (-1, 1): face(m, [(x + sx * .40, y - .20, .16), (x + sx * .40, y + .20, .16), (x + sx * .40, y + .20, 1.30), (x + sx * .40, y - .20, 1.30)], (sx, 0, 0), [Z.uv('body', *u) for u in ((0, 0), (.35, 0), (.35, 1), (0, 1))])
    solid(m, x - .37, x + .37, y - .17, y + .17, .12, .16, 'dark', (1, 1), faces='nsew'); box(m, x - .44, x + .44, y - .25, y + .25, 1.30, 1.335, 'grey', .006)


def mast30(m):
    H = 30.; R = shaft(m, H, .31, .11, (10.5, 20.8)); zc = 28.9; rr = 1.15; n = 12
    ring = [(rr * math.cos(2 * math.pi * k / n), rr * math.sin(2 * math.pi * k / n)) for k in range(n)]
    for z in (zc, zc + .34):                                                                  # опускна рама з двох поясів
        for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]): pipe(m, [(a, b, z), (c, d, z)], .028, 'steel', 10, caps=False)
    for k, (a, b) in enumerate(ring):
        pipe(m, [(a, b, zc), (a, b, zc + .34)], .02, 'steel', 8, caps=False)
        if k % 2 == 0: pipe(m, [(a, b, zc), (a / rr * .30, b / rr * .30, zc)], .024, 'steel', 8, caps=False); pipe(m, [(a, b, zc + .34), (a / rr * .30, b / rr * .30, zc)], .018, 'steel', 8, caps=False)
    turn(m, [(.24, zc - .10), (.31, zc - .10), (.31, zc + .10), (.24, zc + .10)], 'steel', n=20)
    if not Z.LOW:
        for k in range(6): a = math.pi / 3 * k + .5; turn(m, [(0, -.03), (.06, -.03), (.06, .03), (0, .03)], 'dark', (.19 * math.cos(a), .19 * math.sin(a), zc), (-math.sin(a), math.cos(a), 0), 12)      # ролики по стволу
    for k in range(n): a = 2 * math.pi * k / n; lamp(m, ((rr + .06) * math.sin(a), (rr + .06) * math.cos(a), zc + .77), math.degrees(a), 32)
    turn(m, [(.13, H - .42), (.34, H - .34), (.34, H - .10), (.28, H + .02), (.10, H + .12), (0, H + .13)], 'grey', n=22, hard=40)                                   # оголовок з блоками тросів
    for k in range(3): a = 2 * math.pi * k / 3 + .26; pipe(m, [(.27 * math.cos(a), .27 * math.sin(a), H - .30), (.29 * math.cos(a), .29 * math.sin(a), zc + .08)], .008, 'dark', 6, caps=False)
    for s in (-1, 1): pipe(m, [(0, 0, H + .05), (s * .30, 0, H + .05), (s * .30, 0, H + .22)], .018, 'steel', 8, bend=.04); beacon(m, s * .30, 0, H + .22)
    pipe(m, [(0, 0, H + .10), (0, 0, H + 1.5)], .012, 'steel', 8); cabinet(m, 1.45, .9)


def rail(m, P, z, closed=True):
    """поручень 1,1 м із середнім поясом і бортиком по точках P"""
    Q = P + P[:1] if closed else P
    for a, b in zip(Q, Q[1:]):
        a, b = np.array(a, float), np.array(b, float); k = max(1, round(np.linalg.norm(b - a) / .8))
        for i in range(k): q = a + (b - a) * i / k; pipe(m, [(*q, z), (*q, z + 1.1)], .019, 'yellow', 8, caps=False)
        for h in (.55, 1.1): pipe(m, [(*a, z + h), (*b, z + h)], .019, 'yellow', 8)
        d = (b - a) / np.linalg.norm(b - a); nn = np.array([-d[1], d[0]]) * .004
        for s in (-1, 1): face(m, [(*(a + nn * s), z), (*(b + nn * s), z), (*(b + nn * s), z + .14), (*(a + nn * s), z + .14)], (*(nn * s / .004), 0), [Z.uv('yellow', *u) for u in ((0, 0), (.6, 0), (.6, 1), (0, 1))])
    if not closed: pipe(m, [(*P[-1], z), (*P[-1], z + 1.1)], .019, 'yellow', 8)


def mast22(m):
    H = 22.; zp = 20.4; R = shaft(m, H, .27, .12, (8.6, 16.2)); hw, y0, y1 = 1.60, -1.0, .95
    for y in (-.90, -.22, .22, .85): box(m, -hw, hw, y - .035, y + .035, zp - .12, zp - .02, 'steel', .004)                                                        # рама площадки
    for s in (-1, 1): box(m, s * hw - .035, s * hw + .035, y0, y1, zp - .12, zp - .02, 'steel', .004); box(m, s * .19 - .03, s * .19 + .03, y0, y1, zp - .20, zp - .12, 'steel', .004)
    turn(m, [(.16, zp - .30), (.24, zp - .30), (.24, zp - .20), (.16, zp - .20)], 'steel', n=18)
    for sx in (-1, 1):
        for sy, y in ((-1, y0 + .1), (1, .84)): pipe(m, [(sx * .10, sy * .10, zp - 1.35), (sx * (hw - .1), y, zp - .10)], .028, 'steel', 10)
    turn(m, [(.15, zp - 1.50), (.20, zp - 1.50), (.20, zp - 1.25), (.15, zp - 1.25)], 'steel', n=18)
    hole = (.05, .65, .28, .95)                                                              # люк драбини
    for x0, x1, a, b in ((-hw, hw, y0, hole[2]), (-hw, hole[0] - .37, hole[2], y1), (hole[1] - .28, hw, hole[2], y1)):
        for n in (1, -1): K_ = [(x0, a), (x1, a), (x1, b), (x0, b)][::n]; face(GR, [(*q, zp + .001 * n) for q in K_], (0, 0, n), [Z.uv('grate', (q[0] + hw) / 3.25, (q[1] - y0) / 2.0) for q in K_])
    rail(m, [(-.32, y1), (-hw, y1), (-hw, y0), (hw, y0), (hw, y1), (.37, y1)], zp, False)
    for k, x in enumerate((-1.17, -.39, .39, 1.17)): lamp(m, (x, y0 - .02 + .10 * (k in (0, 3)), zp + 1.52), 180 - (-24, -8, 8, 24)[k], 24)
    for s in (-1, 1): lamp(m, (s * (hw + .06), .08, zp + 1.52), 180 - s * 75, 24)
    for x in (-1.17, -.39, .39, 1.17): box(m, x - .03, x + .03, y0 - .075, y0 - .022, zp - .12, zp + 1.06, 'steel', .004)      # стійки й траверса прожекторів, окремо від поручня
    box(m, -1.55, 1.55, y0 - .09, y0 + .12, zp + 1.115, zp + 1.135, 'steel', .003); box(m, -1.55, 1.55, y0 - .085, y0 - .025, zp + 1.05, zp + 1.115, 'steel', .004)
    for s in (-1, 1): box(m, s * (hw + .045) - .025, s * (hw + .045) + .025, .05, .11, zp - .12, zp + 1.12, 'steel', .004)
    turn(m, [(.12, H), (.10, H + .03), (0, H + .04)], 'grey', n=18)
    for s in (-1, 1): pipe(m, [(0, 0, H - .1), (s * .28, 0, H - .1), (s * .28, 0, H + .10)], .018, 'steel', 8, bend=.04); beacon(m, s * .28, 0, H + .10)
    pipe(m, [(0, 0, H), (0, 0, H + 1.5)], .012, 'steel', 8); yl = .60                           # драбина з півночі, від 2,4 м огороджена дугами
    for s in (-1, 1): pipe(m, [(s * .21 + .02, yl, .16), (s * .21 + .02, yl, zp + 1.1)], .020, 'yellow', 8)
    if not Z.LOW:
        for k in range(int((zp - .5) / .30)): z = .55 + k * .30; pipe(m, [(-.19, yl, z), (.23, yl, z)], .011, 'yellow', 6, caps=False)
    for z in np.arange(1.6, zp - 1, 3.1):
        for s in (-1, 1): pipe(m, [(s * .21 + .02, yl, z), (s * .05, R(z) * .8, z)], .014, 'steel', 6, caps=False)
    arc = [(.02 + .37 * math.sin(t), yl + .37 - .37 * math.cos(t)) for t in np.linspace(math.radians(40), math.radians(320), 5 if Z.LOW else 13)]
    for z in np.arange(2.6, zp - .6, 1.8 if Z.LOW else .9): pipe(m, [(.23, yl, z)] + [(*q, z) for q in arc] + [(-.19, yl, z)], .009, 'yellow', 6, bend=.02, caps=False)
    for t in (90, 135, 180, 225, 270): a = math.radians(t); pipe(m, [(.02 + .37 * math.sin(a), yl + .37 - .37 * math.cos(a), 2.6), (.02 + .37 * math.sin(a), yl + .37 - .37 * math.cos(a), zp - .6)], .009, 'yellow', 6, caps=False)
    cabinet(m, 1.35, .9)


def mast10(m):
    """щогла стоянки 10 м: два прожектори на північ, нуль під стволом (замінила спрощену модель з Ягеллона)"""
    H = 10.; R = lambda z: .105 - .050 * z / H; s = .34; solid(m, -s, s, -s, s, -.30, .10, 'conc', (2.2, 2.2), faces='nsewt')
    cuts = np.linspace(.13, H, 2 if Z.LOW else 4)
    for c, d in zip(cuts, cuts[1:]): turn(m, [(R(c), c), (R(d), d)], 'zinc', n=16, rep=1)
    turn(m, [(.10, .10), (.205, .10), (.205, .122), (.106, .122), (.106, .16)], 'steel', n=20); turn(m, [(.056, H), (.040, H + .025), (0, H + .03)], 'grey', n=14)
    y = .20; box(m, -.80, .80, y - .03, y + .03, 9.16, 9.22, 'steel', .004); box(m, -.05, .05, -.10, y, 9.14, 9.16, 'steel', .003)
    for x in (-.42, .42): lamp(m, (x, y, 9.22 + .395), 0, 35)
    pipe(m, [(0, 0, H), (0, 0, H + .95)], .009, 'steel', 8)
    if Z.LOW: return
    turn(m, [(.066, 9.06), (.092, 9.06), (.092, 9.26), (.066, 9.26)], 'steel', n=16)                                            # хомут траверси
    for q in (-1, 1): pipe(m, [(q * .60, y, 9.17), (q * .05, .03, 8.62)], .014, 'steel', 8, caps=False); pipe(m, [(q * .42, y - .12, 9.60), (q * .30, y - .10, 9.30), (q * .06, .05, 9.05)], .008, 'dark', 6, bend=.08)
    turn(m, [(.063, 8.54), (.078, 8.54), (.078, 8.68), (.063, 8.68)], 'steel', n=16)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2; turn(m, [(.020, .122), (.020, .145), (.011, .145), (.011, .175), (0, .175)], 'dark', (.165 * math.cos(a), .165 * math.sin(a), 0), n=6)
        b = k * math.pi / 2; c, q = math.cos(b), math.sin(b); t = np.array([-q, c, 0]) * .004
        for sg in (-1, 1): face(m, [np.array([c * .103, q * .103, .122]) + t * sg, np.array([c * .19, q * .19, .122]) + t * sg, np.array([c * .103, q * .103, .30]) + t * sg], np.array([-q, c, 0]) * sg, [Z.uv('steel', *u) for u in ((0, 0), (.1, 0), (0, 1))])
    box(m, -.065, .065, -.125, -.085, .62, 1.02, 'grey', .006); box(m, -.006, .006, -.131, -.124, .78, .84, 'dark', .001)            # дверцята ревізії
    pipe(m, [(.16, .02, -.1), (.16, .02, .9), (.095, .01, 1.0)], .014, 'dark', 8, bend=.05)                                      # ввід кабелю


if __name__ == '__main__':
    from xpobj import Mesh, write_obj8
    textures(); K.bind()
    for name, fn in (('apron_mast_22m', mast22), ('apron_mast_30m', mast30), ('floodlight_mast_10m', mast10)):
        LIGHTS.clear(); L = []
        for low, a, b in ((False, 0, 220), (True, 220, 5000)):
            Z.LOW = low; GR = Mesh(); m = Mesh(); fn(m); L.append((a, b, [(m, ['ATTR_no_blend 0.5'])] + ([(GR, [])] if GR.tris else [])))
        Z.LOW = False; path = object_path('masts/%s.obj' % name); t = '../../textures/apron_mast'; write_obj8(path, L, t + '.png', t + '_NML.png', t + '_LIT.png')
        lit = ['LIGHT_NAMED\tobs_red_night\t%.3f %.3f %.3f' % (p[0], p[2], -p[1]) if k == 'red' else 'LIGHT_PARAM\tarea_lt_param_bb_pm\t%.3f %.3f %.3f\t%.3f %.3f %.3f\t45000cd' % (p[0], p[2], -p[1], d[0], d[2], -d[1]) for k, p, d in LIGHTS]
        lit.append('LIGHT_PARAM\tarea_lt_param_sp_pm\t0 %s\t%s\t%s' % {'apron_mast_22m': ('21.8 1.2', '0 -0.78 0.625', '240000cd'), 'apron_mast_30m': ('28.6 0', '0 -1 0', '400000cd'), 'floodlight_mast_10m': ('9.6 -0.4', '0 -0.6 -0.8', '80000cd')}[name])      # розлив світла, як у AreaLtHighMast Laminar
        out = []
        for l in open(path).read().split('\n'): out += [l] + (lit if l.startswith('ATTR_LOD') else [])
        open(path, 'w').write('\n'.join(out)); P = np.array([q[0] for t in L[0][2][0][0].tris for q in t]); print(name, [sum(len(p[0].tris) for p in l[2]) for l in L], P.min(0).round(2), P.max(0).round(2), len(lit))
