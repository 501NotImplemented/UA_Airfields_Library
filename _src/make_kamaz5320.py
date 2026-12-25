"""Бортовий КамАЗ-5320 із тентом (vehicles/kamaz5320_tent_orange цивільний, kamaz5320_tent_khaki військовий).

Зразок - заводська габаритна схема (wikitrucks.ru, sinref.ru) і фото (bigfoto.top та інші); усе лише для перегляду. Кабіна спільна з make_aa8.py: та сама ширина й скоси, але коротка й нижча.
Розміри за схемою: бази 3,19 + 1,32 м, передній звис 1,275 м, колія 2,026 / 1,856 м, підлога 1,35 м, борт 0,5 м, тент до 3,35 м, платформа 5,2 x 2,32 м. Припущення: начиння рами узагальнене; написів і номерів немає.
Осі: x праворуч, y вперед, z вгору; початок координат на землі посередині довжини. Запуск: python make_kamaz5320.py [тека виводу]"""
import math

import numpy as np

import make_aa60 as A
import make_aa8 as E
import make_skp11 as Z
from asset_kit import Kit, made, moved, turn
from make_stand_equipment import box, pipe

V = np.array
REG = {'cabs': (0, 0, 900, 600), 'cabf': (900, 0, 780, 600), 'plain': (1680, 0, 368, 300), 'wscreen': (1680, 300, 368, 200), 'dwin': (1680, 500, 368, 220), 'cwin': (1680, 720, 220, 200), 'tent': (0, 600, 1300, 440), 'tentt': (0, 1040, 1300, 560), 'tente': (1300, 920, 600, 440), 'bside': (0, 1600, 1300, 130), 'bend': (1300, 1360, 600, 130),
       'red': (0, 1740, 1024, 44), 'white': (0, 1784, 1024, 44), 'steel': (0, 1828, 1024, 44), 'black': (0, 1872, 1024, 44), 'under': (0, 1916, 1024, 44), 'body': (0, 1960, 1024, 44), 'rope': (0, 2004, 1024, 40), 'tyre': (1300, 1500, 240, 200), 'rim': (1540, 1500, 200, 200), 'lamp': (1740, 1500, 128, 128),
       **{k: (1100 + 50 * (i % 6), 1740 + 50 * (i // 6), 46, 46) for i, k in enumerate(('dark', 'amber', 'lred', 'blue', 'steelk', 'rubber', 'glass', 'redk', 'bodyk', 'belt', 'glassw'))}}
COL = {'orange': ((206, 74, 40), (66, 104, 140), (74, 112, 146), True), 'khaki': ((88, 96, 64), (86, 92, 64), (84, 92, 62), False)}                                       # кабіна, тент, платформа, білий низ кабіни
KITS = {c: Kit('kamaz5320_' + c, REG, 2048, 2048, ('red', 'white', 'steel', 'black', 'under', 'body', 'rope'), 5320) for c in COL}
for k_ in KITS.values(): k_.nml = 'kamaz5320'
FA = 2.48; AX = (FA, FA - 3.19, FA - 4.51); R, DZ = .509, -.42                                # мости, радіус шини, зсув кабіни вниз
YF, YB, ZF, HB, WB = FA - .80, FA - 6.25, 1.35, .50, 1.25                                     # платформа: передній і задній борти, підлога, висота борту, півширина
EV, RG, WT = 3.13, 3.35, 1.262                                                               # тент: звис, гребінь, півширина


def textures(c):
    K = KITS[c]; cab, tent, plat, band = COL[c]; E.K = K; wh = (214, 214, 206)
    for k in ('cabs', 'cabf', 'plain'): K.paint(k, cab, 9, .02, 130, 0, .03)
    K.paint('red', cab, 9, 0, 120); K.paint('white', wh if band else tuple(x * .72 for x in cab), 9, .05, 110); K.paint('steel', (164, 166, 166), 9, .05, 130, 150); K.paint('black', (36, 36, 35), 9, .08, 55); K.paint('under', (42, 41, 38), 9, .2, 40); K.paint('body', plat, 9, .06, 90); K.paint('rope', (186, 178, 156), 9, .08, 20)
    for k in ('cabs', 'cabf'): h = REG[k][3]; K.blend(k, np.clip(np.linspace(-1.9, 1, h), 0, 1)[:, None] * np.clip(K.n(k, 8) * .3 + .5, 0, 1) * .26, (116, 100, 82))
    CR = FA - .56; C = lambda y, z: ((y - CR + .02) / 2.70 * 900, (1 - (z - 1.20) / 1.80) * 600); Y = lambda q: FA + q
    def cd(d, a, b):
        ln = tuple(int(x * .45) for x in cab)
        if band: d.polygon([C(*q) for q in [(Y(.60), 1.20), (Y(1.40), 1.20), (Y(1.40), 1.70), (Y(1.02), 1.70), (Y(1.00), 1.20)]], fill=cab)
        d.line([C(*q) for q in [(Y(.56), 1.25), (Y(.93), 1.25), (Y(.97), 1.62), (Y(.95), 2.04), (Y(.70), 2.82), (Y(.08), 2.82), (Y(.08), 1.60), (Y(.30), 1.60), (Y(.56), 1.45), (Y(.56), 1.25)]], fill=ln, width=3)
        d.line([C(Y(-.56), 1.72), C(Y(.95), 1.72)], fill=tuple(int(x * .8) for x in cab), width=2); d.line([C(Y(-.50), 2.88), C(Y(.75), 2.88)], fill=ln, width=2)
    E.smooth('cabs', cd); F = lambda x, z: ((x + 1.17) / 2.34 * 780, (1 - (z - 1.20) / 1.80) * 600)
    def fr(d, a, b):
        if band: d.polygon([F(-.98, 1.715), F(.98, 1.715), F(.98, 1.24), F(-.98, 1.24)], fill=wh)
        for z in (1.725, 2.035): d.line([F(-1.17, z), F(1.17, z)], fill=tuple(int(x * .3) for x in cab), width=3)
        for k in range(12): x = .52 + k * .030; d.line([F(x, 1.92), F(x, 1.83)], fill=(20, 18, 17), width=5)
    E.smooth('cabf', fr)
    # тент: м'які складки, затьоки, шви полотнищ
    for k in ('tent', 'tentt', 'tente'):
        _, _, a, b = REG[k]; K.fill(k, tent, 26, 0, .04, .05); yy, xx = np.mgrid[0:b, 0:a]; sag = np.sin(xx / a * math.pi * 10 + K.n(k, 40) * .5) if k != 'tente' else np.sin(xx / 70 + K.n(k, 40))
        f = K.n(k, 18) * .5 + sag * .35 * (np.linspace(.2, 1, b)[:, None] if k != 'tentt' else .4); K.cut(K.rgb, k)[:] *= (1 + .045 * f)[..., None]; K.cut(K.rel, k)[:] += f * 3.2 + (np.abs((xx % 6) - 3) < 1) * .15
        K.blend(k, np.clip(K.n(k, 26) * .10, 0, .12), tuple(x * .6 for x in tent)); K.lines(k, us=[i / 5 for i in range(1, 5)] if k != 'tente' else (.5,), w=3, dark=.82, depth=1.2)
    K.blend('tent', np.clip(np.linspace(-1.2, 1, REG['tent'][3]), 0, 1)[:, None] * np.clip(K.n('tent', 8) * .3 + .5, 0, 1) * .25, (120, 104, 84))
    for k in ('bside', 'bend'): K.paint(k, plat, 9, .08, 90, 0, .05); K.blend(k, np.clip(K.n(k, 7) * .25 + .10, 0, .4), (110, 98, 80))
    A.glass(K, 'wscreen', (.12, .62)); A.glass(K, 'dwin', (.36,)); A.glass(K, 'cwin', (.30,)); A.tyre_tex(K, (44, 44, 43) if band else (84, 92, 62))
    g, r = K.cut(K.rgb, 'tyre'), K.cut(K.rel, 'tyre'); h, w = r.shape; vv, uu = np.mgrid[0:h, 0:w]; u = uu / w; g[:] = g * .45 + V((46, 45, 43)) * .55                                                                                   # дорожній протектор: кільцеві канавки й навскісні ламелі
    t = np.abs(u - .5) < .17; gr = t & ((np.abs(((u - .33) / .085) % 1 - .5) > .40) | (((vv * 12 / h + u * 8) % 1) < .22)); g[gr] *= .42; r[gr] -= 2.2
    K.fill('lamp', (208, 214, 214), 240); yy, xx = np.mgrid[0:128, 0:128]; q = np.hypot(xx - 64, yy - 64) / 64; K.cut(K.rgb, 'lamp')[:] *= np.where(q > .94, .45, np.where(q < .30, 1.12, 1 - .12 * ((xx % 10) < 2)))[..., None]
    for k, cc, gl in (('dark', (14, 14, 13), 12), ('amber', (228, 124, 24), 210), ('lred', (160, 18, 16), 210), ('blue', (26, 60, 190), 235), ('steelk', (126, 128, 128), 130), ('glassw', (204, 210, 210), 235), ('rubber', (30, 30, 29), 30), ('glass', (40, 48, 52), 235), ('redk', cab, 120), ('bodyk', plat, 90), ('belt', tuple(x * .55 for x in tent), 25)): K.fill(k, cc, gl)
    K.save(nml=band)


# ---------------------------------------------------------------- ходова
def tyre(m, x, y, s):
    """шина 9.00R20"""
    h = .128; turn(m, [(.262, -h * .80), (.31, -h * .96), (.39, -h), (.46, -h * .95), (.494, -h * .84), (.507, -h * .60), (R, 0), (.507, h * .60), (.494, h * .84), (.46, h * .95), (.39, h), (.31, h * .96), (.262, h * .80)], 'tyre', (x, y, R), (s, 0, 0), 48, 60, rep=4)


def front_wheel(m, s, y):
    """керований міст: безсередковий обід на п'ятипроменевій маточині"""
    hi = not Z.LOW; x = s * 1.013; tyre(m, x, y, s); c = V((x, y, R)); ax = V((s, 0, 0.)); turn(m, [(0, -.110), (.292, -.107)], 'under', (x, y, R), (s, 0, 0), 30); turn(m, [(.247, -.0995), (0, -.099)], 'under', (x, y, R), (s, 0, 0), 30)                       # гальмівний щит із двох боків
    Z.revolve(m, [(.268, .112), (.252, .114), (.244, .07), (.244, -.10)], c, ax, Z.flat('rim'), 30 if hi else 12, caps=False, face='in')
    turn(m, [(.15, -.06), (.135, .03), (.115, .075), (.085, .085), (.080, .125), (.060, .140), (0, .142)], 'rim', (x, y, R), (s, 0, 0), 24, 28)
    for k in range(5):
        t = 2 * math.pi * (k + .25) / 5; d = V((0, math.cos(t), math.sin(t))); e = V((0, -math.sin(t), math.cos(t)))
        P = [(c + d * .10 + e * q * .040 + ax * .02, c + d * .10 + e * q * .040 + ax * .082, c + d * .236 + e * q * .030 + ax * .100, c + d * .236 + e * q * .030 + ax * .03) for q in (-1, 1)]; nn = lambda v: v / np.linalg.norm(v)
        E.flatface(m, [P[0][1], P[1][1], P[1][2], P[0][2]], nn(ax - d * .13), 'rim')
        for q in (0, 1): E.flatface(m, list(P[q]), e * (2 * q - 1), 'rim')
        if hi: pipe(m, [c + d * .222 + ax * .085, c + d * .222 + ax * .125], .016, 'steelk', 6); box_ = c + d * .243 + ax * .098; pipe(m, [box_ - e * .035, box_ + e * .035], .012, 'rim', 6); pipe(m, [c + e * .048 + d * .0 + ax * .12 + d * .03, c + e * .048 + d * .03 + ax * .146], .008, 'steelk', 6)


def rear_wheel(m, s, y):
    """ведучий міст: спарені шини, глибокий обід і маточина з кришкою"""
    hi = not Z.LOW; x1, x0 = s * 1.085, s * .772; tyre(m, x1, y, s); tyre(m, x0, y, s); c = V((x1, y, R)); ax = V((s, 0, 0.))
    turn(m, [(0, -.110), (.292, -.107)], 'under', (x0, y, R), (s, 0, 0), 30); turn(m, [(.262, 0), (.262, .10)], 'under', (s * .85, y, R), (s, 0, 0), 30)
    Z.revolve(m, [(.268, .112), (.252, .114), (.244, .07), (.244, -.16)], c, ax, Z.flat('rim'), 30 if hi else 12, caps=False, face='in')
    turn(m, [(.246, -.165), (.18, -.150), (.135, -.12), (.130, -.01), (.115, .02), (.095, .025), (.090, .07), (0, .078)], 'rim', (x1, y, R), (s, 0, 0), 24, 28)
    for k in range(5):
        t = 2 * math.pi * (k + .25) / 5; d = V((0, math.cos(t), math.sin(t))); e = V((0, -math.sin(t), math.cos(t))); q = [(c + d * .12 + e * a * .035 - ax * .135, c + d * .12 + e * a * .035 - ax * .06, c + d * .242 + e * a * .028 - ax * .10, c + d * .242 + e * a * .028 - ax * .155) for a in (-1, 1)]; n_ = ax + d * .3
        E.flatface(m, [q[0][1], q[1][1], q[1][2], q[0][2]], n_ / np.linalg.norm(n_), 'rim'); [E.flatface(m, list(q[i]), e * (2 * i - 1), 'rim') for i in (0, 1)]
        if hi: pipe(m, [c + d * .222 - ax * .115, c + d * .222 - ax * .075], .016, 'steelk', 6)
    for k in range(8 if hi else 0): t = 2 * math.pi * k / 8; pipe(m, [c + V((0, .105 * math.cos(t), .105 * math.sin(t))) + ax * .015, c + V((0, .105 * math.cos(t), .105 * math.sin(t))) + ax * .034], .010, 'steelk', 6)


def chassis(m):
    hi = not Z.LOW
    for s in (-1, 1):
        front_wheel(m, s, FA); rear_wheel(m, s, AX[1]); rear_wheel(m, s, AX[2]); box(m, s * .35, s * .43, FA - 5.99, FA + 1.16, .74, .98, 'under', .010)
        pipe(m, [(s * .50, FA + .72, .80), (s * .50, FA + .2, .64), (s * .50, FA - .2, .64), (s * .50, FA - .72, .80)], .032, 'under', 10, bend=.3); pipe(m, [(s * .50, AX[1] + .12, .60), (s * .50, (AX[1] + AX[2]) / 2, .82), (s * .50, AX[2] - .12, .60)], .045, 'under', 10, bend=.3); box(m, s * .43, s * .58, (AX[1] + AX[2]) / 2 - .10, (AX[1] + AX[2]) / 2 + .10, .62, .92, 'under', .015)
        # крила над візком і бризковики
        box(m, s * .64, s * 1.23, AX[2] - .70, AX[2] - .685, .34, 1.12, 'rubber', .004); box(m, s * .64, s * 1.23, AX[1] + .60, AX[1] + .615, .55, 1.16, 'rubber', .004)
    for y, r in ((AX[0], .055), (AX[1], .085), (AX[2], .085)): pipe(m, [(-.95 if y == FA else -.70, y, R), (.95 if y == FA else .70, y, R)], r, 'under', 14)
    for y in AX[1:]: turn(m, [(0, -.20), (.14, -.17), (.19, 0), (.14, .17), (0, .20)], 'under', (0, y, R), (0, 1, 0), 18)
    for y in (FA + 1.1, 1.75, .85, -.1, AX[1] + .5, AX[2] - .5, FA - 5.95): box(m, -.36, .36, y - .04, y + .04, .78, .96, 'under', .008)
    pipe(m, [(0, FA - .9, .66), (0, AX[1] + .2, R + .04)], .045, 'under', 12); pipe(m, [(0, AX[1] - .2, R + .02), (0, AX[2] + .2, R + .02)], .045, 'under', 12); box(m, -.34, .34, FA - .60, FA + .9, .52, .92, 'under', .05); box(m, -.24, .24, FA - 1.6, FA - .6, .46, .86, 'under', .05)
    # ліворуч бак, праворуч ящик АКБ і запаска під платформою; ресивери, глушник
    Z.rext(m, Z.rounded([(-1.17, .46), (-.52, .46), (-.52, 1.06), (-1.17, 1.06)], .08, 4 if hi else 1), .28, 1.36, .02 if hi else 0, Z.flat('black'), 'y', 2 if hi else 0); turn(m, [(.05, 0), (.05, .03), (0, .035)], 'steelk', (-1.02, 1.16, 1.06), n=16)
    for y in (.50, 1.12): Z.rext(m, Z.rounded([(-1.182, .45), (-.51, .45), (-.51, 1.072), (-1.182, 1.072)], .085, 4 if hi else 1), y - .02, y + .02, 0, Z.flat('steelk'), 'y', 0)
    box(m, .55, 1.15, 1.10, 1.46, .58, 1.06, 'black', .015); box(m, 1.145, 1.160, 1.14, 1.42, .62, 1.02, 'black', .004)
    turn(m, [(0, -.11), (.25, -.105), (.262, -.102), (.31, -.123), (.39, -.128), (.46, -.122), (.494, -.107), (.507, -.077), (.507, .077), (.494, .107), (.46, .122), (.39, .128), (.31, .123), (.262, .102), (0, .08)], 'tyre', (.72, .50, .585), (0, 0, 1), 48, 60, rep=4); pipe(m, [(.72, .50, .42), (.72, .50, .80)], .02, 'steelk', 8); box(m, .42, .80, .45, .55, .76, .82, 'under', .008); box(m, .66, .78, .22, .78, .438, .462, 'under', .004)  # лежить під лонжероном на кронштейні
    for x in (-.18, .18): turn(m, [(0, -.22), (.08, -.20), (.10, -.16), (.10, .16), (.08, .20), (0, .22)], 'black', (x, -3.0, .86), (0, 1, 0), 16)
    turn(m, [(0, -.36), (.10, -.35), (.12, -.31), (.12, .31), (.10, .35), (0, .36)], 'under', (-.62, -.22, .74), (0, 1, 0), 18)
    # забір повітря за кабіною праворуч із грибком, випуск
    pipe(m, [(.86, FA - .64, .96), (.86, FA - .64, 2.62)], .065, 'red', 16); turn(m, [(.07, 0), (.108, .03), (.112, .06), (.112, .15), (.085, .19), (0, .20)], 'redk', (.86, FA - .64, 2.60), n=24); pipe(m, [(.86, FA - .64, 1.0), (.40, FA - .64, .95)], .06, 'rubber', 12)
    pipe(m, [(0, FA - 5.97, .86), (0, FA - 6.16, .86)], .035, 'steelk', 12); box(m, -.16, .16, FA - 6.02, FA - 5.98, .74, .98, 'under', .01); turn(m, [(.075, 0), (.075, .02), (.055, .03), (.055, .07), (.035, .08)], 'under', (0, FA - 6.02, .86), (0, -1, 0), 20); t = np.linspace(math.radians(115), math.radians(-150), 14 if hi else 6); pipe(m, [(0, FA - 6.205 - .052 * math.cos(a), .845 - .052 * math.sin(a)) for a in t], .019, 'steelk', 10, bend=0); pipe(m, [(0, FA - 6.145, .915), (0, FA - 6.265, .905)], .013, 'steelk', 8); pipe(m, [(-.035, FA - 6.155, .905), (.035, FA - 6.155, .905)], .010, 'steelk', 8)
    for s in (-1, 1):                                                                        # задні ліхтарі на кронштейнах
        box(m, s * .72, s * .78, FA - 6.02, FA - 5.97, .80, 1.20, 'under', .006); box(m, s * .74, s * 1.10, FA - 6.08, FA - 6.03, .84, .98, 'black', .010); [box(m, s * a, s * b, FA - 6.095, FA - 6.075, .86, .96, g, .006) for a, b, g in ((.76, .94, 'lred'), (.95, 1.08, 'amber'))]


# ---------------------------------------------------------------- кабіна
def cabin(m):
    """спільна з АА-8 кабіна, опущена на DZ; білий низ із прорізами решітки, люк, бампер із підніжками"""
    hi = not Z.LOW; E.FA, E.CR, E.ARC, E.AZ = FA, FA - .56, .60, R - DZ; old = E.yf_; E.yf_ = lambda z: old(z) - .12
    try: t = made(E.cab, False); yf = E.yf
    finally: E.yf_ = old
    yf = lambda z: FA + old(z) - .12
    for r in range(3):                                                                       # решітка: три ряди по три прорізи з відгином
        for c in (-1, 0, 1):
            z = 1.40 + r * .075; x = c * .36; P = Z.rounded([(x - .165, z - .021), (x + .165, z - .021), (x + .165, z + .021), (x - .165, z + .021)], .018, 3 if hi else 1); Q = [(a, yf(b) + .004, b) for a, b in P]; E.face(t, Q[::-1], V((0, 1., 0)), [Z.uv('dark', .5, .5)] * len(Q)); pipe(t, [(a, b + .002, d) for a, b, d in Q + Q[:1]], .006, 'white', 6, bend=0, caps=False)
    for s in (-1, 1): turn(t, [(.086, .012), (.094, .030), (.112, .034), (.118, .020), (.118, 0)][::-1], 'steelk', (s * .72, yf(1.42) - .004, 1.42), (0, 1, 0), 30)
    box(t, -.33, .33, FA - .12, FA + .46, 2.935, 2.985, 'redk', .02)
    for x in (-.30, 0, .30): turn(t, [(.030, -.005), (.030, .03), (.018, .042), (0, .044)], 'amber', (x, FA + .70, 2.935), (0, 0, 1), 14)
    P = Z.rounded([(-.40, 2.30), (.40, 2.30), (.40, 2.66), (-.40, 2.66)], .07, 4 if hi else 1); E.pane(t, [(x, FA - .56 - .001, z) for x, z in P], (0, -1, 0), 'cwin', [((x + .4) / .8, (z - 2.3) / .36) for x, z in P], .016)
    m.tris += moved(t, 0, 0, DZ).tris
    # бампер із протитуманками, підніжки
    pl = lambda d: Z.rounded([(-1.23, FA + .96), (1.23, FA + .96), (1.23, FA + 1.16 - d), (1.10, FA + 1.275 - d), (-1.10, FA + 1.275 - d), (-1.23, FA + 1.16 - d)], .03, 3 if hi else 1); A.loft_z(m, [(z, pl(d)) for z, d in ((.46, .03), (.49, .005), (.50, 0), (.70, 0), (.71, .005), (.735, .03))], lambda p, n, c: Z.uv('black', (p[0] + 1.3) / 3, .5)); y = FA + 1.275
    for s in (-1, 1):
        A.lamp(m, (s * .99, y - .002, .61), (0, 1, 0), .058, 'amber', 'steelk', .03); box(m, s * .70, s * .88, y - .01, y + .010, .56, .665, 'steelk', .008); box(m, s * .715, s * .865, y + .004, y + .016, .575, .650, 'glassw', .003)
        pipe(m, [(s * .34, y - .03, .50), (s * .34, y + .04, .47), (s * .46, y + .04, .47), (s * .46, y - .03, .50)], .014, 'black', 8, bend=.03); box(m, s * .98, s * 1.24, FA + .70, FA + .97, .455, .480, 'steel', .005); box(m, s * 1.02, s * 1.06, FA + .80, FA + .86, .47, .82, 'black', .005); box(m, s * .34, s * .43, FA + 1.10, y - .05, .55, .70, 'under', .008)
    for x in (-.95, -.55, .55, .95) if hi else (): turn(m, [(.014, 0), (.014, .008), (0, .010)], 'steelk', (x, y, .69), (0, 1, 0), 6)


# ---------------------------------------------------------------- платформа й тент
def f_board(p, n, c):
    if abs(n[0]) > .6: return Z.uv('bside', (p[1] - YB) / (YF - YB), (p[2] - ZF) / HB)
    return Z.uv('bend', (p[0] + WB) / (2 * WB), (p[2] - ZF) / HB) if abs(n[1]) > .6 else Z.uv('bodyk', .5, .5)


def platform(m):
    hi = not Z.LOW; Z.rext(m, [(-WB, ZF - .06), (WB, ZF - .06), (WB, ZF), (-WB, ZF)], YB, YF, 0, lambda p, n, c: Z.uv('body', (p[1] - YB) / 6, .5), 'y', 0)
    for s in (-1, 1): box(m, s * .36, s * .44, YB + .05, YF - .05, .99, 1.16, 'body', .006)
    for y in np.linspace(YB + .12, YF - .12, 9 if hi else 4): box(m, -WB + .03, WB - .03, y - .03, y + .03, 1.15, ZF - .055, 'body', .005)
    mid = (YF + YB) / 2
    for s in (-1, 1):
        for a, b in ((YB + .05, mid - .035), (mid + .035, YF - .05)):                        # відкидні борти: зиґзаґ жорсткості, стояки, завіси, замки
            pr = [(WB - .035, ZF), (WB, ZF), (WB, ZF + .06), (WB - .012, ZF + .085), (WB - .012, ZF + .215), (WB, ZF + .24), (WB, ZF + .28), (WB - .012, ZF + .305), (WB - .012, ZF + .415), (WB, ZF + .44), (WB, ZF + HB), (WB - .035, ZF + HB)]; G = [[V((s * x, y, z)) for x, z in pr] for y in (a, b)]; Z.grid(m, G, f_board, nfix=lambda p, n, s=s: n if n[0] * s >= 0 or abs(n[2]) > .9 else -n)
            E.flatface(m, [(s * (WB - .035), a, ZF), (s * (WB - .035), b, ZF), (s * (WB - .035), b, ZF + HB), (s * (WB - .035), a, ZF + HB)], (-s, 0, 0), 'bside'); [E.flatface(m, [(s * (WB - .035), y, ZF), (s * WB, y, ZF), (s * WB, y, ZF + HB), (s * (WB - .035), y, ZF + HB)], (0, d, 0), 'bodyk') for y, d in ((a, -1), (b, 1))]
            for y in np.linspace(a + .06, b - .06, 5): box(m, s * (WB - .010), s * (WB + .012), y - .025, y + .025, ZF + .01, ZF + HB - .01, 'body', .004)
            for y in np.linspace(a + .35, b - .35, 3) if hi else (): pipe(m, [(s * (WB + .006), y - .06, ZF - .015), (s * (WB + .006), y + .06, ZF - .015)], .018, 'body', 8); box(m, s * (WB - .01), s * (WB + .008), y - .02, y + .02, ZF - .09, ZF + .02, 'body', .003)
            for y, d in ((a + .015, 1), (b - .015, -1)): box(m, s * WB, s * (WB + .022), y - .02, y + .02, ZF + .32, ZF + .46, 'steelk', .004); pipe(m, [(s * (WB + .024), y, ZF + .42), (s * (WB + .034), y + d * .02, ZF + .30)], .009, 'steelk', 6) if hi else None
        for y in (YB + .02, mid, YF - .02): box(m, s * (WB - .05), s * (WB + .016), y - .030, y + .030, ZF - .12, ZF + HB, 'body', .005)
    for y, d in ((YB, -1), (YF, 1)):
        box(m, -WB + .05, WB - .05, y - .018, y + .018, ZF, ZF + HB, 'body', .004); E.flatface(m, [(-WB + .06, y + d * .0195, ZF + .01), (WB - .06, y + d * .0195, ZF + .01), (WB - .06, y + d * .0195, ZF + HB - .01), (-WB + .06, y + d * .0195, ZF + HB - .01)], (0, d, 0), 'bend')
        for x in np.linspace(-WB + .12, WB - .12, 6): box(m, x - .025, x + .025, y + d * .012, y + d * .032, ZF + .01, ZF + HB - .01, 'body', .004)
        for z in (ZF + .03, ZF + .25, ZF + .47): box(m, -WB + .07, WB - .07, y + d * .012, y + d * .028, z - .020, z + .020, 'body', .004)


def tent(m):
    """полотнище на п'яти дугах: між дугами дах і боки трохи провисають; шнурівка по низу й на кутах"""
    hi = not Z.LOW; z0 = ZF + HB - .07; bows = np.linspace(YB - .02, YF + .02, 6); ny = 41 if hi else 11
    prof = [(WT + .012, z0), (WT + .006, z0 + .15), (WT, 2.10), (WT, 2.40), (WT - .002, 2.75), (WT - .008, 3.00), (WT - .03, EV - .02), (WT - .075, EV + .035), (WT - .15, EV + .065), (.75, EV + .125), (.36, RG - .03), (.14, RG - .006), (0, RG)] if hi else [(WT + .012, z0), (WT, 2.40), (WT - .02, EV - .03), (WT - .12, EV + .055), (0, RG)]
    ring = prof + [(-x, z) for x, z in prof[:-1][::-1]]; ys = np.linspace(bows[0], bows[-1], ny)
    def P(y, x, z):
        u = (y - bows[0]) / (bows[1] - bows[0]) % 1; g = 4 * u * (1 - u); h = np.clip((z - z0) / (EV - z0), 0, 1); top = np.clip((z - EV) / (RG - EV), 0, 1)
        side = .016 * g * math.sin(math.pi * min(1, h)) * (1 - top); rip = .006 * math.sin(y * 21 + x * 3) * (1 - h) if hi else 0; return V((x - math.copysign(side + rip, x) if abs(x) > .01 else x, y, z - .030 * g * (top > .02) * (.4 + .6 * top)))
    ft = lambda p, n, c: Z.uv('tentt', (p[1] - YB + .02) / (YF - YB + .04), (p[0] + WT) / (2 * WT))
    fs = lambda p, n, c: Z.uv('tent', (p[1] - YB + .02) / (YF - YB + .04), (p[2] - z0) / (EV + .07 - z0))
    k = 7 if hi else 2; N_ = len(ring)                                                       # боки й дах окремими смугами: межа текстур рівна
    for a, b, f in ((0, k + 1, fs), (k, N_ - k, ft), (N_ - k - 1, N_, fs)): Z.grid(m, [[P(y, x, z) for x, z in ring[a:b]] for y in ys], f, nfix=lambda p, n: n if np.dot(n, p - V((0, p[1], 2.4))) >= 0 else -n)
    fe = lambda p, n, c: Z.uv('tente', (p[0] + WT + .02) / (2 * WT + .04), (p[2] - z0) / (RG - z0))
    for y, d in ((ys[0], -1), (ys[-1], 1)):
        R_ = [P(y, x, z) for x, z in ring]; Z.cap(m, R_, (0, d, 0), fe); pipe(m, [p + V((0, d * .002, 0)) for p in R_], .011, 'belt', 8, bend=0)
        for s in (-1, 1):                                                                    # шнурівка на кутах
            x = s * (WT - .10); pipe(m, [(x, y + d * .012, z0 + .02), (x, y + d * .012, EV - .12)], .008, 'rope', 6)
            for z in np.linspace(z0 + .08, EV - .2, 6) if hi else (): turn(m, [(.024, 0), (.024, .006), (.012, .010), (0, .010)], 'steelk', (x, y + d * .004, z), (0, d, 0), 12)
    for s in (-1, 1):
        pipe(m, [(s * (WT + .028), y, z0 + .055 + (.014 if k % 2 else 0)) for k, y in enumerate(np.linspace(YB + .05, YF - .05, 25 if hi else 2))], .007, 'rope', 6, bend=0)
        for y in np.linspace(YB + .16, YF - .16, 12) if hi else (): turn(m, [(.022, 0), (.022, .008), (.010, .012), (0, .012)], 'steelk', (s * (WT + .010), y, z0 + .075), (s, 0, 0), 12); pipe(m, [(s * (WT + .026), y, z0 + .06), (s * (WB + .030), y, z0 - .10)], .006, 'rope', 6); box(m, s * (WB - .005), s * (WB + .034), y - .012, y + .012, z0 - .115, z0 - .095, 'steelk', .003)
    for x in (-.62, 0, .62): box(m, x - .022, x + .022, YB - .034, YB - .022, z0 + .04, EV - .02, 'belt', .003); box(m, x - .032, x + .032, YB - .040, YB - .030, z0 + .10, z0 + .16, 'steelk', .004)                                                             # ремені заднього полога


def truck(m): chassis(m); cabin(m); platform(m); tent(m)


def main():
    for c in COL: textures(c)
    for c, K in KITS.items(): K.export('vehicles/kamaz5320_tent_' + c, truck, ((False, 0, 300), (True, 300, 3000)))


if __name__ == '__main__': main()
