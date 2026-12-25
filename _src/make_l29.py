"""Навчальний літак Л-29 «Дельфін» на стоянці: aircraft/l29_silver (сріблястий, червоні ніс і кінцівки) та aircraft/l29_white (аероклубний біло-синій).

Обводи знято з креслення Kaboldy «Aero L-29 Delfin 3-view line drawing» (Wikimedia Commons, CC BY-SA 3.0): px() і pz() переводять його точки в метри; довжина 10,81 м, розмах 10,3 м.
Вигляд, фарбування, шасі, сопло - за фото Commons (Л-29 на аеродромах Німеччини, Британії та аероклубів; лише огляд). Номерів, імен, емблем і зірок немає, на кілі білого прапорець України.
Припущення: перерізи фюзеляжу між видами, начиння кабін, кути стійок. Осі: x праворуч, y ніс, z вгору. Запуск: python make_l29.py [тека виводу [silver|white]]"""
import math

import numpy as np

import make_skp11 as Z
from airframe import Body, Skin, Wing, sdf, smooth, soft, stand
from asset_kit import Kit, Mesh, face, made, moved, put, sheet, turn
from make_aeroclub import common, disc, flag, seat, two, tyre
from make_il38 import aa, window
from make_stand_equipment import box, pipe

BLUE = (30, 66, 134); RED = (178, 36, 24); S0 = 10.81 / 1407
K9 = Kit('l29_silver', {'fus': (0, 0, 4096, 560), 'can': (0, 560, 2400, 340), 'fin': (2400, 560, 560, 340), 'stt': (2960, 560, 560, 340), 'stb': (3520, 560, 560, 340), 'wtop': (0, 900, 2000, 700), 'wbot': (2000, 900, 2000, 700),
                       'nac': (0, 1600, 900, 280), 'inner': (900, 1600, 700, 200), 'panel': (1600, 1600, 260, 200), 'seat': (1860, 1600, 140, 140), 'rubber': (2000, 1600, 64, 64), 'glass': (2064, 1600, 64, 64), 'dark': (2128, 1600, 64, 64), 'lred': (2192, 1600, 64, 64), 'lgrn': (2256, 1600, 64, 64), 'lens': (2320, 1600, 64, 64), 'burnt': (2400, 1600, 256, 128), 'door': (0, 1890, 400, 150), 'doorin': (410, 1890, 400, 150), 'tank': (820, 1890, 600, 150),
                       'steel': (2700, 1600, 1396, 64), 'black': (2700, 1664, 1396, 64), 'main': (2700, 1728, 1396, 64), 'trim': (2700, 1792, 1396, 64), 'alu': (2700, 1856, 1396, 64), 'gear': (2700, 1920, 1396, 64)}, 4096, 2048, ('steel', 'black', 'main', 'trim', 'alu', 'gear'), 29)
px = lambda x: (np.asarray(x, float) - 1250) * S0
pz = lambda z: (438 - np.asarray(z, float)) * S0
P = lambda x, z: (float(px(x)), float(pz(z)))

# фюзеляж: (точка креслення, верх, низ, півширина) - круглий переріз, гаргрот і ліхтар окремим тілом
F = [(1888, 306, 310, 1), (1886, 301, 315, 6.5), (1880, 294, 321, 13.5), (1870, 286, 327, 20.5), (1850, 273, 334.5, 29.5), (1820, 259, 341, 40), (1780, 244.5, 345, 49.5), (1740, 234, 347, 57), (1710, 228, 348, 61), (1670, 221.5, 349, 65.5), (1630, 216.5, 349.5, 69), (1550, 210, 350, 73.5), (1470, 206, 351, 75.5), (1336, 202.5, 351, 76.5), (1100, 201, 351, 76.5),
     (970, 201.5, 349, 74.5), (880, 203, 345, 70), (820, 205, 339, 65), (760, 207, 326, 57.5), (700, 210, 309, 48), (668, 212, 299, 42), (650, 211.5, 285, 38), (630, 211, 270, 34), (610, 211, 260, 29), (590, 211, 254.5, 24), (570, 212, 245, 18), (550, 217, 234, 11), (532, 224, 228, 2.5)]
BODY = Body([(px(x), pz(b), pz(t), pz((t + b) / 2 + (6 if x < 1740 else 0)), w * S0, 2.0 if x > 1600 or x < 700 else 2.05, 2.05) for x, t, b, w in F])
C = [(1706, 227, 230, 2), (1702, 224, 229, 12), (1692, 216.5, 227, 25), (1676, 204, 225, 34), (1658, 190, 222, 40), (1638, 175, 219, 44), (1610, 167, 216, 45.5), (1560, 158.5, 213, 45.5), (1500, 153, 210, 45.5), (1450, 151.3, 208, 45.5), (1390, 152.7, 206, 45.5), (1345, 155.5, 205, 45), (1300, 159.3, 204, 40.5), (1255, 163.6, 204, 33), (1215, 167.6, 204, 27), (1160, 169.2, 204, 21), (1100, 170, 203, 17), (1000, 171, 203, 15), (800, 173, 204, 14.5), (720, 174.5, 206, 14), (660, 181, 211, 11), (612, 197, 214, 6), (576, 212, 218, 1.5)]
CAN = Body([(px(x), pz(c + 24), pz(t), pz(c), w * S0, 2.35 if 1330 < x < 1660 else 2.15, 2.) for x, t, c, w in C], 'can')
WING = Wing([(o * S0, (o * S0, px(l), pz(z)), (l - t) * S0, th, 0) for o, l, t, z, th in ((60, 1340, 996, 277, .155), (124, 1338, 1015, 277, .155), (269.5, 1307, 1061, 276, .14), (648.5, 1282, 1099, 269.5, .105))], 'wtop', 'wbot', (0, 0, 1), .012, 26 * S0, .28)
FIN = Wing([((212 - z) * S0, (0, px(l), pz(z)), (l - (482 + (z - 63) * .382)) * S0, h / (l - 482), 0) for z, l, h in ((212, 830, 24), (178, 822, 25), (172, 795, 25), (165, 767, 25), (154, 740, 25), (143, 724, 24.5), (100, 684, 22.5), (60, 648, 21))], 'fin', 'fin', (1, 0, 0), 0, 0)
STAB = Wing([(o * S0, (o * S0, px(l), pz(43)), (l - t) * S0, th, 0) for o, l, t, th in ((0, 648, 484, .085), (213.5, 600, 504, .10))], 'stt', 'stb', (0, 0, 1), 0, 12 * S0, .30)
BUL = Body([(px(x), pz(b), pz(t), pz((t + b) / 2), w * S0, 2, 2) for x, t, b, w in ((697, 44, 46, 1), (693, 38.5, 51.5, 7), (680, 36, 55, 11), (650, 34, 58, 14), (590, 33, 60, 15), (530, 34.5, 57, 12), (495, 38.5, 51, 6), (480, 43, 46, 1.5))], 'trim')
NAC = Body([(px(x), pz(b), pz(t), pz(c), w * S0, 1.85, 1.95) for x, t, b, c, w in ((1386, 252, 306, 281, 38), (1383, 248.5, 309, 281, 41.5), (1374, 246, 311.5, 281, 44), (1345, 244, 313, 281, 47), (1290, 245, 312, 281, 46), (1220, 249, 310, 281, 42), (1130, 257, 304, 281, 36), (1040, 271, 294, 282, 30))], 'nac')
NX = 80 * S0; TANKS = True
WINS = [[(1639, 180), (1699, 225.5), (1690, 228.5), (1633, 217.5)], [(1496, 140), (1632, 140), (1630, 178), (1614, 216), (1509, 204)], [(1358, 140), (1476, 140), (1492, 200), (1372, 193)]]


def dart(S, d, m=True): S.area(aa(-d) * m, (26, 27, 28), 40, 0)


def tex(v):
    K = K9; K.name = 'l29_' + v; K.nml = 'l29'; K.alpha[:] = 255; K.rel[:] = 0; K.gloss[:] = 50; K.metal[:] = 0; si = v == 'silver'; base = (148, 151, 154) if si else (226, 227, 224); g, me = (160, 185) if si else (175, 0); trim = RED if si else BLUE; common(K); K.fill('lgrn', (24, 120, 60), 200); K.fill('lens', (190, 200, 204), 245); K.fill('door', base, g, me, .012, .03); K.fill('tank', base, g, me, .012, .03); K.fill('doorin', (130, 140, 145) if si else (182, 186, 186), 60); K.fill('burnt', (70, 60, 52), 60, 130)
    for k in ('fus', 'can', 'wtop', 'wbot', 'fin', 'stt', 'stb', 'nac'): K.fill(k, base, g, me, .006, .012 if si else .02)
    for k, c, r, q in (('steel', (120, 120, 116), 2.0, 110), ('black', (32, 32, 31), 2.4, 0), ('main', base, 2.4, me), ('trim', trim, 2.6, 0), ('alu', (172, 174, 175), 2.4, 140), ('gear', (128, 140, 146) if si else (206, 208, 206), 2.2, 0)): K.paint(k, c, r, .05, 110, q)
    S = Skin(K, 'fus'); Y, T, Q, L = BODY.grid(K); X = Y / S0 + 1250; x, z = Q[..., 0], Q[..., 2]; zp = 438 - z / S0
    if si: S.area(aa(px(X) * 0 + (X - 1840 - (zp - 300) * -.10) * S0), RED, 150, 0)
    else:
        S.area(aa((zp - np.interp(X, [530, 700, 1000, 1400, 1720, 1888], [262, 292, 300, 300, 300, 306])) * S0), BLUE, 170); b = np.interp(X, [530, 1000, 1400, 1888], [240, 262, 272, 296]); S.area(aa((5.5 - np.abs(zp - b)) * S0), BLUE, 170)
    S.area(aa(np.minimum((X - 1690) * S0, (1838 - X) * S0)) * aa((np.interp(X, [1690, 1838], [262, 268]) - zp) * S0 * 1.0) * aa(.33 - x), (34, 38, 40), 30, 0)              # протибліковий верх носа
    fr = (1850, 1715, 1336, 1208, 1102, 870)
    for q in fr: S.line((X - q) * S0, .0045, .42)
    for q in (*fr, 1800, 1630, 1550, 1470, 1400, 1270, 1155, 1040, 975, 925, 815, 755, 700): S.rivets((X - q) * S0 + .016, L, .032, .0034, .15); S.rivets((X - q) * S0 - .016, L, .032, .0034, .11)
    S.line((zp - 277) * S0, .004, .32, 1, (X > 870) & (X < 1715)); S.line((zp - np.interp(X, [690, 870], [301, 325])) * S0, .004, .3, 1, (X > 690) & (X < 870)); S.rivets((zp - 240) * S0, Y, .034, .0032, .10, (X > 700) & (X < 1700)); S.rivets((zp - 315) * S0, Y, .034, .0032, .10, (X > 700) & (X < 1700))
    for q in ([(1720, 269), (1778, 269), (1778, 326), (1720, 326)], [(697, 248), (740, 250), (740, 284), (697, 280)], [(972, 322), (999, 322), (999, 337), (972, 337)], [(674, 246), (692, 246), (692, 258), (674, 258)], [(1087, 211), (1097, 211), (1097, 217), (1087, 217)]): S.line(sdf([P(*w) for w in q], Y, z, .02), .0045, .5, 1.8)      # лючки
    w = sdf([P(*w) for w in ((813, 248), (880, 246), (880, 304), (813, 302))], Y, z, .03); S.line(w, .006, .55, 2.4); S.rivets(w + .02, Y + z, .03, .0036, .2)                  # гальмівний щиток
    for X0, z0, w_, h_ in ((790, 238, 11, 6), (1019, 240.5, 11, 7), (1050, 263, 11, 7), (1050, 329, 11, 5), (1153, 227, 5, 3.5), (1256, 227, 5, 3.5), (1514, 257, 9, 4.5), (1696, 257, 9, 4.5), (1757, 291, 9, 4.5), (1750, 315, 8, 4.5)): dart(S, sdf([P(X0 - w_ * .8, z0 - h_ * .35), P(X0 + w_ * .8, z0 - h_ * .7), P(X0 + w_ * .8, z0 + h_ * .7), P(X0 - w_ * .8, z0 + h_ * .35)], Y, z, .012))      # забірнички й жалюзі
    nz = ((X - 637) / 33) ** 2 + (x / .245) ** 2; low = zp > np.interp(X, [600, 670], [240, 262]); S.area(aa((1 - nz) * .12) * low, (22, 20, 18), 15, 0); S.area(aa(.016 - np.abs(nz - 1.10) * .11) * low, (64, 60, 56), 60, 120)       # косе сопло знизу хвоста
    S.dirt(np.clip(.7 - np.hypot((X - 640) / 90, (zp - 285) / 50), 0, .5) * (.7 + .3 * K.n('fus', 20, 40))); S.dirt(np.clip((zp - 335) / 60 + K.n('fus', 40, 8) * .05, 0, .16))
    hole = (X > 1370) & (X < 1678) & (zp < 250) & (x < np.interp(X, [1370, 1384, 1630, 1678], [.25, .285, .285, .06])); S.al[hole] = 0
    S = Skin(K, 'can'); Y, T, Q, L = CAN.grid(K); X = Y / S0 + 1250; x, z = Q[..., 0], Q[..., 2]; zp = 438 - z / S0
    if not si: S.area(aa((zp - 188) * S0) * (X < 1330), BLUE, 170); S.area(aa((X - 1330) * S0), BLUE, 170)
    elif True: S.area(aa((X - 1340) * S0) * (X > 1340), (112, 116, 118), 100, 60)
    S.area(aa((X - 1690) * S0), (34, 38, 40), 30)
    for q in (1336, 1208, 1136, 1068, 933, 805): S.line((X - q) * S0, .0045, .42)
    for q in (1310, 1270, 1190, 1155, 1100, 1040, 1000, 960, 900, 870, 840): S.rivets((X - q) * S0, L, .032, .0034, .14)
    for q in ([(1141, 160), (1204, 160), (1204, 196), (1141, 196)], [(1073, 160), (1100, 160), (1100, 197), (1073, 197)]): S.line(sdf([P(*w) for w in q], Y, z, .03), .0045, .5, 2)
    dart(S, sdf([P(1038, 196), P(1063, 198), P(1063, 205), P(1038, 205)], Y, z, .01)); dart(S, sdf([P(975, 206), P(998, 206), P(998, 213), P(975, 213)], Y, z, .01))
    for q in WINS: window(S, sdf([P(*w) for w in q], Y, z, .05), .016, (58, 62, 64) if si else (30, 50, 92))
    S.window(np.maximum(sdf([(px(1646), -.26), (px(1701), -.10), (px(1701), .10), (px(1646), .26)], Y, x, .03), np.where(zp < 224, -1, 1)), .014, (50, 54, 56))
    S.line((zp - np.interp(X, [1340, 1500, 1640, 1705], [204, 209, 226, 233])) * S0, .006, .6, 2, X > 1336)
    for k in ('wtop', 'wbot'):
        S = Skin(K, k); s, c, y = WING.grid(K, k); o = s / S0; X = y / S0 + 1250; ch = WING.ch(s); q = c * ch
        for f in (.08, .20, .45, .62): S.rivets(q - f * ch, s, .034, .0034, .12)
        S.line((X - 1210) * S0, .0045, .34); S.rivets((X - 1210) * S0 + .016, s, .032, .0034, .16)
        for r in np.arange(145, 640, 27): S.rivets((o - r) * S0, q, .034, .0032, .10, c < .72)
        for r in (255.5, 269.5, 501.5, 648.5): S.line((o - r) * S0, .0045, .38, 1.2)
        fl = np.interp(o, [85, 257, 272, 421], [1057, 1099, 1103, 1118]); S.line((X - fl) * S0, .009, .62, 3, (o > 84) & (o < 420)); S.line((X - np.interp(o, [422, 648], [1129, 1142])) * S0, .009, .62, 3, (o > 422) & (o < 648))
        for r in (84, 258, 272, 422): S.line((o - r) * S0, .008, .55, 2.5, X < np.interp(o, [85, 648], [1057, 1142]) + 3)
        for cx, r in ((307, 13), (560, 13)): S.line(np.hypot((o - cx) * S0, (X - 1245) * S0) - r * S0, .004, .4, 1.4, k == 'wtop')
        S.area(aa((o - 652) * S0), trim, 160, 0)
        if k == 'wtop': S.area(((c > .20) & (c < .66) & (o < 112)), tuple(int(k * .84) for k in base), 40, 0)
        else: S.line(sdf([(100 * S0, px(1168)), (236 * S0, px(1168)), (236 * S0, px(1236)), (100 * S0, px(1236))], s, y, .06), .007, .6, 3)
        S.dirt(np.clip((c - .55) * .22 + K.n(k, 10, 30) * .06 - .02, 0, .12))
    S = Skin(K, 'fin'); s, c, y = FIN.grid(K, 'fin'); zp = 212 - s / S0; X = y / S0 + 1250; hy = np.interp(zp, [62, 201], [546, 631]); S.line((X - hy) * S0, .010, .65, 3, zp < 202); S.line((zp - 201.5) * S0, .008, .6, 2.5, X < 632); S.line((X - np.interp(zp, [62, 201], [533, 612])) * S0, .004, .3, 1)
    S.area(aa((hy - X) * S0) * aa((201 - zp) * S0), trim, 160, 0)
    for r in (80, 100, 120, 140, 160): S.rivets((zp - r) * S0, y, .032, .0034, .13)
    S.line((X - np.interp(zp, [100, 165, 210], [650, 703, 735])) * S0, .0045, .4)
    if not si: flag(S, (614 - X) * S0 * -1 + .0, (118 - zp) * S0, .30, .20)
    for k in ('stt', 'stb'):
        S = Skin(K, k); s, c, y = STAB.grid(K, k); o = s / S0; X = y / S0 + 1250; S.line((X - 536) * S0, .010, .62, 3, o < 214); S.line((o - 111) * S0, .0045, .35); S.line((o - 213.5) * S0, .0045, .4); S.rivets((X - np.interp(o, [0, 213], [625, 591])) * S0, s, .032, .0034, .15); S.rivets((X - 545) * S0, s, .032, .0034, .15)
        for r in (30, 55, 82, 140, 170, 195): S.rivets((o - r) * S0, y, .034, .0032, .11)
        S.area(aa((o - 214) * S0), trim, 160, 0)
    S = Skin(K, 'nac'); Y, T, Q, L = NAC.grid(K); X = Y / S0 + 1250
    if not si: S.area(aa(.02 + (438 - Q[..., 2] / S0 - 300) * S0), BLUE, 170)
    for q in (1374, 1336, 1300, 1208, 1102): S.line((X - q) * S0, .0045, .4); S.rivets((X - q) * S0 + .016, L, .032, .0034, .15)
    S.area(aa((X - 1374) * S0), (150, 152, 154) if si else (200, 202, 200), 170, 120); K.save(nml=si)


def bod(m, B, n, k=2, uvf=None, **kw):
    lo = Z.LOW; a = B.S[:, 0]; ys = a[::2] if lo else np.unique(np.concatenate([a] + [a[1:] * f + a[:-1] * (1 - f) for f in np.arange(1, k) / k])); ys = sorted({*ys, a[0], a[-1]}, reverse=False); B.mesh(m, ys, np.linspace(0, 1, n // 3 + 1 if lo else n), uvf=uvf, **kw)


def main_leg(m, s):
    """основна стійка: важільна, вісь назад, стулка з зовнішнього боку, менша - під крилом"""
    x = s * 214.5 * S0; y, z = P(1200, 374); a = np.array([x + s * .02, y + .16, float(pz(292))]); b = np.array([x + s * .13, y + .20, z + .33]); tyre(m, x, y, z, 39 * S0, 24 * S0, 'gear', 32)
    pipe(m, [tuple(a), tuple(b)], .052, 'gear', 14); pipe(m, [tuple(b + (0, 0, .02)), (x + s * .135, y, z)], .034, 'gear', 12); pipe(m, [(x + s * .16, y, z), (x - s * .02, y, z)], .028, 'steel', 12); pipe(m, [tuple(b + (0, -.02, -.10)), (x + s * .13, y - .02, z + .46)], .020, 'alu', 10); pipe(m, [tuple(a * .5 + b * .5), (x - s * .34, y + .10, float(pz(296)))], .026, 'gear', 10)
    Q = [(x + s * .20, y + .48, pz(294)), (x + s * .20, y - .46, pz(294)), (x + s * .225, y - .16, z + .06), (x + s * .225, y + .16, z + .04)]; sheet(m, Q, (s, 0, 0), 'door', .018, back='doorin'); box(m, x + s * .11, x + s * .21, y + .10, y + .14, z + .55, z + .60, 'gear', .004)
    if not Z.LOW:
        pipe(m, [(x + s * .08, y + .23, float(pz(300))), (x + s * .15, y + .24, z + .40), (x + s * .15, y + .10, z + .05)], .009, 'black', 6, bend=.05)
        q = s * 86 * S0; sheet(m, [(q, y + .30, pz(306)), (q, y - .28, pz(306)), (q + s * .07, y - .24, pz(343)), (q + s * .07, y + .26, pz(343))], (s, 0, -.3), 'door', .014, back='doorin')


def nose_leg(m):
    y, z = P(1697, 395); r = 25 * S0; q = y + .27; tyre(m, 0, y, z, r, .14, 'gear', 28); pipe(m, [(0, q, .98), (0, q, z + .34)], .042, 'gear', 14); pipe(m, [(0, q, z + .50), (0, q - .01, z + .20)], .030, 'alu', 12); turn(m, [(0, -.05), (.052, -.05), (.052, .05), (0, .05)], 'gear', (0, q, z + .24), (0, 0, 1), 14, 30)
    for s in (-1, 1):                                                                            # важільна вилка назад, стулки майже горизонтальні
        pipe(m, [(0, q, z + .20), (s * .095, q - .05, z + .16), (s * .095, y, z)], .020, 'gear', 10, bend=.05); sheet(m, [(s * .165, y + .40, pz(345.5)), (s * .165, y - .42, pz(347)), (s * .36, y - .40, pz(347) - .16), (s * .36, y + .34, pz(345.5) - .16)], (s * .8, 0, -1), 'door', .014, back='doorin')
    pipe(m, [(-.11, y, z), (.11, y, z)], .020, 'steel', 10); pipe(m, [(0, q - .02, .66), (0, q - .44, .92)], .020, 'gear', 8)
    if not Z.LOW: turn(m, [(0, -.05), (.05, -.04), (.062, 0), (.062, .025)], 'steel', (0, q + .075, .62), (0, 1, 0), 18); turn(m, [(.062, .025), (.03, .034), (0, .036)], 'lens', (0, q + .075, .62), (0, 1, 0), 18); pipe(m, [(0, q + .04, z + .42), (0, q + .15, z + .32), (0, q + .04, z + .23)], .010, 'steel', 6)


def cockpit(m):
    d = [Z.uv('dark', .5, .5)] * 4; a, b = float(px(1364)), float(px(1692)); zf = float(pz(292)); full = ((0, 0), (1, 0), (1, 1), (0, 1)); inn = [Z.uv('inner', *u) for u in full]; ys = np.linspace(a, b, 5 if Z.LOW else 10); hw = lambda y: float(np.interp(y / S0 + 1250, [1364, 1380, 1640, 1692], [.28, .31, .31, .08])); top = lambda y: float(np.interp(y / S0 + 1250, [1340, 1500, 1640, 1705], [pz(203), pz(209), pz(222), pz(230)]))
    for p, q in zip(ys, ys[1:]):
        for s in (-1, 1): face(m, [(s * hw(p), p, zf), (s * hw(q), q, zf), (s * hw(q), q, top(q)), (s * hw(p), p, top(p))], (-s, 0, 0), inn); face(m, [(s * hw(p), p, top(p) - .22), (s * hw(q), q, top(q) - .22), (s * max(hw(q) - .10, .02), q, top(q) - .22), (s * max(hw(p) - .10, .02), p, top(p) - .22)], (0, 0, 1), d)
        face(m, [(-hw(p), p, zf), (hw(p), p, zf), (hw(q), q, zf), (-hw(q), q, zf)], (0, 0, 1), d)
    CAN.cut(m, float(px(1360)), 1, 'dark', uvf=lambda p: Z.uv('dark', .5, .5), scale=.97); face(m, [(-.31, a, zf), (.31, a, zf), (.31, a, top(a) + .01), (-.31, a, top(a) + .01)], (0, 1, 0), d)
    for yd, zd, ys_, zs in ((1628, 193, 1542, 266), (1492, 186, 1418, 260)):                                                    # дошка з козирком, крісло
        y, z = P(yd, zd); w = min(.30, hw(y) - .005); face(m, [(-w, y - .03, z - .42), (w, y - .03, z - .42), (w * .92, y, z - .03), (-w * .92, y, z - .03)], (0, -1, .05), [Z.uv('panel', *u) for u in full]); Q = Mesh(); turn(Q, [(w * .93, -.10), (w * .93, .20), (w * .75, .30), (0, .31)], 'black', (0, y, 0), (0, 1, 0), 24, 40); m.tris += [tuple((np.array((p[0], p[1], z - .16 + max(p[2], 0) * .52)), n, u) for p, n, u in t) for t in Q.tris]
        c, zc = P(ys_, zs); seat(m, c, zc, .42, .60, .20); box(m, -.17, .17, c - .27, c - .14, zc + .52, zc + .75, 'black', .03); box(m, -.22, .22, c - .30, c - .22, zc - .1, zc + .72, 'steel', .015); box(m, -.19, .19, c - .05, c + .36, zf, zc, 'black', .01)
        if Z.LOW: continue
        for s in (-1, 1): box(m, s * .235, s * .205, c - .10, c + .34, zc - .02, zc + .14, 'steel', .01)
        pipe(m, [(0, y - .36, zf), (0, y - .34, zf + .34), (0, y - .38, zf + .50)], .013, 'black', 8, bend=.05); box(m, -.035, .035, y - .02, y + .06, z - .02, z + .05, 'black', .008)
    if Z.LOW: return
    for X in (1492, 1634):                                                                        # дуги ліхтаря
        y = float(px(X)); t = np.linspace(CAN.tz(y, pz(206)), 1, 16); z = CAN.pos(np.full(16, y), t)[:, 2]; y = px(1484 + (438 - z / S0 - 172) * .22 if X < 1600 else 1636 - (438 - z / S0 - 180) * .2); q = CAN.pos(y, t) - CAN.nrm(y, t) * .022; pipe(m, [tuple(w) for w in q] + [tuple(w * (-1, 1, 1)) for w in q[::-1][1:]], .017, 'gear', 8, bend=.02)


def tank(m, s):
    """підвісний бак на пілоні"""
    x = s * 2.15; z = float(pz(341)); y0, y1 = float(px(1038)), float(px(1354)); t = np.linspace(0, 1, 9 if Z.LOW else 21); w = .185 * np.clip(1 - np.abs(2 * t - 1.06) ** 2.6, 0, 1) ** .62; w[[0, -1]] = 0
    turn(m, [(float(b), float(y0 + (y1 - y0) * a)) for a, b in zip(t, w)], 'tank', (x, 0, z), (0, 1, 0), 12 if Z.LOW else 28, 40)
    A = [(1080, 330), (1240, 330), (1262, 286), (1066, 286)]
    for e in (1, -1): face(m, [(x + e * .035, *P(*p)) for p in A], (e, 0, 0), [Z.uv('door', *u) for u in ((0, 0), (1, 0), (1, .4), (0, .4))])
    for a, b, n in ((A[1], A[2], 1), (A[0], A[3], -1)): face(m, [(x - .035, *P(*a)), (x + .035, *P(*a)), (x + .035, *P(*b)), (x - .035, *P(*b))], (0, n, 0), [Z.uv('door', .5, .5)] * 4)
    for k in (-1, 1): sheet(m, [(x, y0 + .34, z), (x, y0 + .06, z), (x + k * .30, y0 + .0, z), (x + k * .30, y0 + .16, z)], (0, 0, 1), 'tank', .012)


def build():
    m, g = Mesh(), Mesh(); lo = Z.LOW; bod(m, BODY, 49, 3); bod(m, CAN, 37, 3); WING.mesh(m, 18); FIN.mesh(m, 14, (1,)); STAB.mesh(m, 12); bod(m, BUL, 17, 2, uvf=lambda y, t: Z.uv('trim', (y - BUL.y0) / 4, .1 + .8 * t)); cockpit(m)
    for s in (-1, 1):
        q = Mesh(); bod(q, NAC, 27, 2); yi = [float(px(v)) for v in (1386, 1383, 1376, 1360, 1320)]; NAC.mesh(q, yi[::-1], np.linspace(0, 1, 9 if lo else 27), inset=.018, flip=True, uvf=lambda y, t: Z.uv('burnt' if y < yi[2] else 'steel', .5, .4)); NAC.cut(q, float(px(1322)), 1, 'dark', uvf=lambda p: Z.uv('dark', .5, .5)); y0 = float(px(1386)); n = 9 if lo else 27; t = np.linspace(0, 1, n)
        A = NAC.pos(np.full(n, y0), t); B = A - NAC.nrm(np.full(n, y0), t) * .018
        for e in (1, -1):
            f = np.array([e, 1, 1])
            for i in range(n - 1): face(q, [A[i] * f, A[i + 1] * f, B[i + 1] * f, B[i] * f], (0, 1, 0), [Z.uv('steel', .5, .5)] * 4)
        box(q, -.32, .32, float(px(1330)), float(px(1378)), pz(281), pz(278), 'steel', .006); m.tris += moved(q, s * NX).tris
        main_leg(m, s); TANKS and tank(m, s); w = 561 * S0; zt = float(pz(272)); pipe(m, [(s * w, float(px(1283)), zt), (s * w, float(px(1350)), zt)], .018, 'main', 10); pipe(m, [(s * w, float(px(1348)), zt), (s * w, float(px(1388)), zt)], .009, 'steel', 8)
        tp = WING.st[-1][1]; turn(m, [(0, -.10), (.026, -.07), (.03, 0), (.02, .07), (0, .09)], 'lgrn' if s > 0 else 'lred', (s * (673 * S0), float(px(1207)), float(pz(269.3))), (0, 1, 0), 12, 60)
        if lo: continue
        for o in (160, 235, 350, 520): box(m, s * o * S0 - .012, s * o * S0 + .012, float(px(1108)), float(px(1140)), float(pz(289 - o * .02)), float(pz(283 - o * .02)), 'main', .005)                                       # кронштейни закрилків та елеронів
        c = [(s * .20, float(px(1290)), .74), (s * .20, float(px(1290)), .50), (s * .20, float(px(1312)), .50), (s * .20, float(px(1312)), .74)] if s < 0 else None
        for X in ((1448, 1520) if s < 0 else ()): y = float(px(X)); pipe(m, [(-.33, y - .09, .80), (-.36, y - .09, .50), (-.36, y + .09, .50), (-.33, y + .09, .80)], .012, 'steel', 8, bend=.03)                                 # підніжки ліворуч
        for i, X in enumerate((568, 579, 590)): y, z = P(X, 247 + i * 3); pipe(m, [(s * .10, y, z + .06), (s * .13, y - .05, z - .06)], .005, 'black', 5)
    nose_leg(m); y0, y1 = float(px(1062)), float(px(1033)); zt = float(pz(120)); box(m, -.02, .02, float(px(1034)), float(px(1066)), pz(172), pz(166), 'main', .01)
    A, B = [(-.018, px(1036), pz(168)), (.018, px(1036), pz(168)), (.018, px(1062), pz(168)), (-.018, px(1062), pz(168))], [(-.012, px(1034), zt), (.012, px(1034), zt), (.012, px(1045), zt), (-.012, px(1045), zt)]
    for i, n in enumerate(((0, -1, 0), (1, 0, 0), (0, 1, .4), (-1, 0, 0))): j = (i + 1) % 4; face(m, [A[i], A[j], B[j], B[i]], n, [Z.uv('main', *u) for u in ((0, 0), (.1, 0), (.1, 1), (0, 1))])
    pipe(m, [(0, float(px(1000)), zt), (0, float(px(1030)), zt)], .008, 'steel', 6); turn(m, [(0, -.10), (.022, -.06), (.026, .02), (0, .10)], 'main', (0, float(px(1040)), zt), (0, 1, 0), 12, 60)      # щогла приймача
    y = float(px(806)); turn(m, [(0, -.24), (.05, -.18), (.085, -.02), (.06, .14), (0, .22)], 'door', (0, y, float(pz(338))), (0, 1, 0), 14, 70); turn(m, [(.0, -.05), (.018, -.03), (.02, .03)], 'lens', (0, float(px(484)), float(pz(44))), (0, 1, 0), 10, 60)
    yi = np.linspace(float(px(1356)), float(px(1705)), 6 if lo else 30); ts = np.linspace(.42, 1, 5 if lo else 19); u = lambda y, t: Z.uv('glass', .5, .5); CAN.mesh(g, yi, ts, inset=.007, uvf=u)
    if not lo: CAN.mesh(m, yi, np.linspace(.42, 1, 19), inset=.016, flip=True, uvf=lambda y, t: Z.uv('can', (y - CAN.y0) / (CAN.y1 - CAN.y0), t)); CAN.mesh(g, yi, ts, inset=.012, flip=True, uvf=u)
    return stand([m, g], float(px(1450)))


if __name__ == '__main__':
    import sys; V = sys.argv[2:] or ('silver', 'white')
    for v in V: tex(v); TANKS = v == 'silver'; two(K9, 'l29_' + v, build, ((False, 0, 200), (True, 200, 3500)))
