"""Як-40 на стоянці без реєстрацій і написів: aircraft/yak40_blue (білий із подвійною синьою стрічкою під вікнами, як UR-87469) і aircraft/yak40_navy (темно-синій низ, блакитна смуга, як у «Мотор Січі»).

Обводи виміряно з креслення Wikimedia Commons «Yakovlev Yak-40 3-view line drawing.svg» (бік, верх, перед; 131 піксель на метр за розмахом 25 м): перерізи носа й хвоста,
шибки кабіни, ілюмінатори, двері, крило, кіль, стабілізатор, гондоли, повітрозабірник середнього двигуна, колеса.
Звірено з фото Commons «Yak-40 cockpit», «Odessa Airlines Yakovlev Yak-40 at Odessa-Central Airport», «Barkol Yakovlev Yak-40K at Naryan-Mar Airport», «General Air Yakovlev Yak-40FG at Düsseldorf Airport».
Низ фюзеляжу 1,30 м над землею: обтиснуті стійки, висота 6,6 м (на кресленні стійки без навантаження).
Припущення: опуклість перерізу біля лобових шибок, відносна товщина крила й оперення, розкладка приладів і крісла, дрібні розміри вузлів шасі (форма - з фото).
Осі: x праворуч, y ніс, z вгору; нуль - середина літака на землі. Запуск: python make_yak40.py [тека виводу], потім close_holes.py --fix"""
import math

import numpy as np

import cockpit as C
import gear_parts as G
import make_skp11 as Z
from airframe import Body, Skin, Wing, glazed, sdf, smooth, soft
from asset_kit import Kit, Mesh, face, moved, turn
from make_aeroclub import common, flag, tyre
from make_stand_equipment import box, pipe

K = Kit('yak40_blue', dict(C.AIR, fus=(0, 0, 2048, 620), fair=(0, 620, 2048, 124), duct=(0, 744, 1000, 136), noz=(1000, 744, 512, 136), shelf=(1512, 744, 536, 136), main=(0, 1940, 512, 36), leg=(520, 1940, 500, 36)), 2048, 2048, ('steel', 'black', 'main', 'leg', 'trim', 'alu', 'cowl'), 40); K.nml = 'yak40'


def Y(px): return 10.46 - (px - 80) / 131                                                    # піксель креслення -> метри вздовж літака
def H(px): return 1.30 + (776 - px) / 131                                                    # піксель креслення -> висота


# (піксель уздовж, низ, верх, рівень найбільшої ширини, півширина в пікселях, показник верху)
BODY = Body([(Y(x), H(b), H(t), H(c), w / 131, n, 2) for x, b, t, c, w, n in (
    (80, 690, 680, 685, 4, 2), (82, 697, 673, 685, 12, 2), (88, 705, 665, 684, 21, 2), (98, 712, 657, 682, 30, 2), (118, 720, 643, 680, 44, 2), (158, 735, 617, 674, 71, 2), (198, 747, 596, 668, 94, 2), (238, 757, 578, 661, 113, 1.9), (278, 765, 561, 654, 128.5, 1.75), (298, 768, 544, 650, 135, 1.68),
    (318, 770, 528, 645, 140.5, 1.66), (338, 773, 512, 640, 145.5, 1.68), (358, 774, 502, 635, 150, 1.72), (378, 775, 492, 630, 153.5, 1.8), (398, 776, 484, 625, 156.5, 1.88), (438, 776, 471, 619, 160, 1.96), (478, 776, 462, 616, 161, 2), (538, 776, 455, 615, 161, 2), (600, 776, 454, 615, 161, 2),
    (1560, 776, 454, 615, 161, 2), (1700, 765, 454, 611, 160, 2), (1800, 754, 454, 606, 149, 2), (1940, 732, 454, 596, 130, 2), (2060, 708, 454, 583, 109, 2), (2200, 670, 454, 562, 75, 2), (2310, 616, 458, 540, 52, 2), (2352, 598, 470, 533, 46, 2))])     # кінець обшивки біля шторок реверса
FAIR = Body([(Y(x), H(b), H(t), H(c), w, n, 2.3) for x, b, t, c, w, n in ((1105, 768, 752, 760, .10, 2), (1150, 783, 715, 752, .75, 2), (1220, 792, 680, 745, 1.15, 2.2), (1320, 799, 662, 740, 1.33, 2.4), (1450, 801, 656, 738, 1.36, 2.4), (1600, 788, 656, 732, 1.33, 2.4), (1720, 768, 658, 722, 1.27, 2.2), (1850, 745, 664, 708, 1.10, 2), (1950, 722, 674, 700, .85, 2), (1988, 700, 686, 693, .40, 2))])
CHIN = Body([(Y(x), H(b), H(t), H(c), w, 2, 2.2) for x, b, t, c, w in ((2325, 611, 560, 588, .37), (2350, 601, 562, 584, .345), (2378, 589, 566, 579, .27), (2398, 580, 569, 575, .15), (2405, 575, 571, 573, .04))])      # козирок під соплом
DH = .0875; WY0, WY1 = Y(1200), Y(1290)
WING = Wing([(0, (0, WY0 + .075, 1.55 - 1.23 * DH), 3.93, .15, .04), (1.23, (1.23, WY0, 1.55), 3.70, .15, .04), (12.30, (12.30, WY1, 1.55 + 11.07 * DH), 1.66, .12, .01)], 'wtop', 'wbot', (0, 0, 1), .015, .20, .40)
STAB = Wing([(0, (0, Y(2428), 6.42), 2.17, .11, 0), (3.60, (3.60, Y(2547), 6.42), 1.11, .10, 0)], 'stt', 'stb', (0, 0, 1), 0, .15, .45)
FIN = Wing([(0, (0, Y(1889), H(488)), 543 / 131, .11, 0), (H(120) - H(488), (0, Y(2304), H(120)), 413 / 131, .11, 0)], 'fin', 'fin', (1, 0, 0), 0, 0)
BULLET = Body([(Y(x), H(b), H(t), H(c), w, 2, 2) for x, b, t, c, w in ((2318, 112, 104, 108, .02), (2335, 122, 95, 108, .10), (2400, 128, 89, 108, .165), (2480, 131, 85, 108, .17), (2580, 130, 87, 108, .15), (2680, 122, 96, 108, .09), (2727, 112, 104, 108, .02))])
NX, NZ, NY0 = 1.92, H(586), Y(1697)                                                          # бокова гондола: вісь, передній край
NAC = [(.315, 0), (.345, .015), (.375, .08), (.43, .33), (.49, .75), (.52, 1.18), (.515, 1.60), (.465, 2.20), (.40, 2.58), (.375, 2.73)]
PYLON = Wing([(0, (.75, Y(1735), NZ), 2.55, .09, 0), (.80, (1.55, Y(1735), NZ), 2.55, .09, 0)], 'cowl', 'cowl', (0, 0, 1), 0, 0)
IZ, IY = H(387), Y(1700)                                                                     # повітрозабірник середнього двигуна
# канал: спереду круглий, далі прямі стінки до фюзеляжу, верх переходить у кіль (фото Commons «Jak-40 (7976640893)», «RA-87828 (7269252110)»)
DUCT = Body([(Y(x), H(b), H(t), H(c), w, nu, nl) for x, b, t, c, w, nu, nl in ((1726, 437, 338, 387, .384, 2, 2), (1765, 452, 338, 387, .386, 2, 2.2), (1800, 478, 338, 389, .388, 2, 3.6), (1860, 500, 338, 393, .39, 2, 5.5), (1950, 505, 338, 397, .385, 2, 6), (2030, 505, 338, 400, .365, 2, 6), (2090, 505, 340, 404, .335, 2, 6),
        (2150, 505, 350, 410, .295, 1.9, 6), (2220, 505, 372, 420, .25, 1.9, 6), (2300, 482, 408, 436, .20, 1.9, 6), (2370, 478, 440, 455, .155, 2, 6), (2430, 478, 456, 468, .10, 2, 5))])
SHELF = Body([(Y(x), H(b), H(t), H(c), w, 2.4, 3) for x, b, t, c, w in ((2290, 480, 452, 468, .37), (2340, 485, 452, 470, .365), (2400, 487, 453, 472, .325), (2450, 487, 455, 473, .25), (2490, 486, 458, 473, .15), (2508, 484, 462, 473, .075), (2514, 478, 468, 473, .02))])      # зріз під кермом напряму
SPLIT = Body([(Y(x), H(470), H(t), H(462), w, 2, 2) for x, t, w in ((1600, 455, .05), (1650, 442, .16), (1700, 435, .24), (1800, 434, .27), (1860, 436, .25))])
CABIN = [668, 756, 856, 961, 1058, 1163, 1257, 1357, 1460]; WZ = H(580); WR = 24.5 / 131       # ілюмінатори
DOOR = (Y(541), Y(629), H(702), H(552)); GAS = (Y(2395), H(527))
CACHE = {}
DIALS = [(.05, .30, .024, 'small'), (.05, .70, .024, 'clock'), (.13, .30, .032, 'small'), (.13, .72, .032, 'small'), (.215, .30, .036, 'adi'), (.215, .74, .034, 'small'), (.30, .30, .032, 'small'), (.30, .72, .032, 'small'),
         (.70, .30, .032, 'small'), (.70, .72, .032, 'small'), (.785, .30, .036, 'adi'), (.785, .74, .034, 'small'), (.87, .30, .032, 'small'), (.87, .72, .032, 'small'), (.95, .30, .024, 'small'), (.95, .70, .024, 'clock')] + [(.41 + .06 * i, .24 + .26 * j, .021, 'small') for i in range(4) for j in range(3)]
PAL = {'blue': dict(base=(238, 240, 238), line=(24, 62, 150)), 'navy': dict(base=(238, 240, 238), line=(36, 146, 200), low=(14, 36, 98))}


def extra(d, w, h): C.switches(d, w * .40, h * .88, w * .60, h * .97, 10, 1, (2, 7))


def stripe(y): return smooth([-8, 6.6, 7.6, 8.6, 9.6, 10.46], [0, 0, -.03, -.11, -.27, -.46], y)            # стрічки спускаються до кінчика носа, як на фото UR-87469


def glazing(y, x, z):
    """відстань до межі шибки (усередині від'ємна): середня й дві косі лобові шибки між стійками, дві бокові; збоку, метри (y, z)"""
    ax = np.abs(x); z0, z1 = H(565), H(520); front = np.maximum(sdf([(Y(329), z0), (Y(368), z1), (9.6, z1), (9.6, z0)], y, z, .02), .024 - np.abs(ax - .232))
    side = np.minimum(sdf([(Y(341), z0), (Y(399), z0), (Y(399), z1), (Y(381), z1)], y, z, .02), sdf([(Y(410), z0), (Y(451), z0), (Y(437), z1), (Y(408), z1)], y, z, .02)); return np.where((z > 2.5) & (y > 7.3), np.minimum(front, side), 1)


def tex(v):
    p = PAL[v]; K.name = 'yak40_' + v; K.alpha[:] = 255; K.rel[:] = 0; base = p['base']; common(K)
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((205, 215, 224), (160, 172, 184), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 40; K.cut(K.gloss, 'glass')[:] = 235; C.air_tex(K, DIALS, extra, base, cloth=(70, 84, 110))
    for k in ('fus', 'wtop', 'wbot', 'stt', 'stb', 'nac', 'fin'): K.fill(k, base, 150, 0, .004, .008)
    for k in ('wtop', 'wbot'): K.fill(k, (190, 194, 196), 150, 60, .006, .012)                                                    # крило сріблясто-сіре, як на фото UR-87469
    for k, c, r, q in (('steel', (150, 152, 152), 1.8, 110), ('black', (34, 34, 33), 2.3, 0), ('main', base, 2.2, 0), ('leg', (150, 160, 152), 2.2, 0), ('trim', p['line'], 2.4, 0), ('alu', (176, 178, 178), 2.2, 140)): K.paint(k, c, r, .05, 110, q)
    K.fill('spin', (60, 62, 64), 140, 100); K.fill('fan', (40, 42, 44), 80, 80); S = Skin(K, 'fan'); _, _, w, h = K.reg['fan']; yy, xx = np.mgrid[0:h, 0:w]; r = np.hypot(xx - w / 2, yy - h / 2) / (w / 2); ang = np.arctan2(yy - h / 2, xx - w / 2)
    S.area(soft(np.abs(np.sin(ang * 12)) - .55, .02) * (r > .28) * (r < .97), (112, 116, 120), 120, 120); S.area(soft(r - .97, .01), (30, 30, 30))
    # фюзеляж
    S = Skin(K, 'fus'); Q, T, P, L = BODY.grid(K); x, z = P[..., 0], P[..., 2]; side = np.abs(x) > .5; e = z - stripe(Q); on = np.where(Q > 9.9, 1, 1.)
    band = lambda a, b, c: S.area(soft(np.minimum(e - a, b - e), .005) * on, c)
    if v == 'blue': band(-9, WZ - .92, (190, 195, 198)); band(WZ - .44, WZ - .25, p['line']); band(WZ - .53, WZ - .48, p['line'])
    else: band(-9, WZ - .25, p['low']); band(WZ - .25, WZ + .10, p['line'])
    gl = glazing(Q, x, z); cab = np.ones_like(Q)
    for c in CABIN: cab = np.minimum(cab, np.hypot(Q - Y(c), z - WZ) - WR)
    S.window(np.where(side, cab, 1), .024, (52, 54, 54)); d = np.where(side, np.hypot(Q - Y(1357), z - WZ) - 41 / 131, 1); S.line(d, .006, .6, 2.2)      # ілюмінатори й аварійний вихід
    C.inner_edges(K); S.line(Q - Y(202), .006, .6, 2)                                                                              # стик обтічника антени
    for q in np.arange(-6.8, 9.2, .5): S.line(Q - q, .0025, .14, .6, gl > .03); S.rivets(Q - q + .014, L, .03, .0034, .08, gl > .03)
    for q in (468, 602, 1060): S.line(Q - Y(q), .004, .35, 1.2, gl > .03)
    for q in (520, 715): S.line(z - H(q), .004, .3, 1, side & (Q < 7.5) & (Q > -5)); S.rivets(z - H(q) - .013, Q, .032, .0034, .12, side & (Q < 7.5) & (Q > -5))
    flag(S, 6.95 - Q, z - WZ - .42, .42, .28); S.dirt(np.clip(K.n('fus', 14, 5) * .06 + np.interp(z, [1.3, 1.6], [.14, 0]) - .03, 0, .2) * (z < 1.6)); S.area(soft(Y(2318) - Q, .004) * (np.abs(x) > .20), (150, 150, 147), 140, 150); S.line(np.where(np.abs(x) > .20, Q - Y(2318), 1), .004, .5, 1.6); S.rivets(np.where(np.abs(x) > .20, Q - Y(2322), 1), L, .035, .0040, .3)      # сталевий пояс перед шторками
    # крило
    for k in ('wtop', 'wbot'):
        S = Skin(K, k); s, c, _ = WING.grid(K, k); S.line(np.where(s > 1.3, c - .72, 1), .006, .6, 2.5)
        for r in (1.35, 5.0, 8.3, 11.9): S.line(s - r, .006, .55, 2, c > .72)
        for r in np.arange(1.7, 12.2, .72): S.line(s - r, .003, .25, .8, (c > .12) & (c < .72))
        S.line(c - .12, .004, .35, 1.2)
        for f in (.06, .35, .70): S.rivets(c - f, s, .035, .0034, .12)
        S.area(soft(.055 - c, .004), (168, 171, 173), 170, 90); S.dirt(np.clip(K.n(k, 30, 6) * .06 - .02, 0, .2)); S.area(soft(s - 12.12, .01), (180, 34, 30))
    for k in ('stt', 'stb'): S = Skin(K, k); s, c, _ = STAB.grid(K, k); S.line(c - .62, .007, .55, 2.5); [S.line(s - f, .003, .25, .8, c < .62) for f in (1.0, 2.0, 3.0)]; S.area(soft(.06 - c, .004), (168, 171, 173), 170, 90); S.area(soft(s - 3.55, .01), (180, 34, 30))
    S = Skin(K, 'fin'); s, c, _ = FIN.grid(K, 'fin'); S.line(np.where(s > .25, c - .70, 1), .007, .6, 2.5); [S.line(s - f, .004, .3, 1, c < .70) for f in (.7, 1.4, 2.1)]; S.rivets(c - .67, s, .035, .0034, .12); S.area(soft(.045 - c, .004), (168, 171, 173), 170, 90)
    K.fill('fair', p.get('low', base), 150, 0, .004, .008); S = Skin(K, 'fair'); _, _, w, h = K.reg['fair']; a = FAIR.y0 + np.arange(w)[None] / w * (FAIR.y1 - FAIR.y0) * np.ones((h, 1)); o = np.arange(h)[:, None] / h * np.ones((1, w)) * 1.8
    for q in (1180, 1290, 1400, 1510, 1620, 1730, 1840, 1930): S.line(a - Y(q), .004, .35, 1.3); S.rivets(a - Y(q) + .014, o, .03, .0034, .14)
    K.fill('duct', base, 150, 0, .004, .008); K.fill('shelf', base, 150, 0, .004, .008); S = Skin(K, 'duct'); _, _, w, h = K.reg['duct']; a = DUCT.y0 + np.arange(w)[None] / w * (DUCT.y1 - DUCT.y0) * np.ones((h, 1)); t = (1 - np.arange(h)[:, None] / h) * np.ones((1, w)); o = (t - .30) / .70 * 1.75
    for q in (1845, 2015, 2110, 2210): S.line(a - Y(q), .004, .4, 1.4, t > .30); S.rivets(a - Y(q) + .014, o, .03, .0034, .14, t > .30)
    S.line(t - .30, .004, .35, 1.2); S.rivets(o - .02, a, .03, .0034, .14); S.line(np.maximum(np.abs(a - Y(1930)) - .30, np.abs(o - .95) - .17), .004, .45, 1.4)          # лючок, як на борту 037
    S = Skin(K, 'shelf'); _, _, w, h = K.reg['shelf']; a = SHELF.y0 + np.arange(w)[None] / w * (SHELF.y1 - SHELF.y0) * np.ones((h, 1)); o = np.arange(h)[:, None] / h * np.ones((1, w)); S.line(a - Y(2355), .004, .4, 1.4); S.rivets(a - Y(2355) + .014, o, .03, .0034, .14); S.dirt(np.clip(o - .55, 0, .4) * 1.2, (52, 50, 47))
    K.fill('noz', (142, 142, 140), 150, 170, .012, .03); S = Skin(K, 'noz'); _, _, w, h = K.reg['noz']; a = np.arange(w)[None] / w * np.ones((h, 1)); o = np.arange(h)[:, None] / h * np.ones((1, w)) * 2.1; c = K.n('noz', 3, 26); S.dirt(np.clip(c * .16 + .10, 0, .5), (66, 58, 50))       # потемнілий метал шторок
    for q in (.075, .105, .17, .24, .30): S.rivets(a - q, o, .045, .0050, .3); S.line(a - .088, .003, .5, 2)
    S.area(soft(a - .335, .004), (38, 36, 34), 40, 60)
    # гондола: u - уздовж від повітрозабірника, v - навколо
    S = Skin(K, 'nac'); _, _, w, h = K.reg['nac']; sl = np.cumsum([0] + [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(NAC, NAC[1:])]); a = np.interp(np.arange(w)[None] / w * sl[-1], sl, [q[1] for q in NAC]) * np.ones((h, 1)); ar = np.arange(h)[:, None] / h * np.ones((1, w)) * 3.2
    S.area(soft(.10 - a, .006), (190, 192, 194), 180, 120)
    for q in (.27, 2.10): S.line(a - q, .004, .4, 1.4); S.rivets(a - q + .014, ar, .03, .0034, .13)
    for q in (.8, 2.4): S.line(ar - q, .004, .4, 1.4, (a > .27) & (a < 2.10))
    S.dirt(np.clip(K.n('nac', 5, 60) * .10 + np.clip(a - 2.2, 0, 1) * .5 - .06, 0, .35)); K.save(nml=v == 'blue')


# ================================================================ геометрія
def ring(x, y, z, r, n=36): n = 14 if Z.LOW else n; return [np.array([x + r * math.cos(q), y, z + r * math.sin(q)]) for q in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def fan(m, x, y, z, r, deep):
    """канал повітрозабірника, лопатки й кок"""
    turn(m, [(r - .015, deep), (r - .015, .10), (r - .008, .03), (r, 0)], 'cowl', (x, y, z), (0, -1, 0), 36, 40); Z.cap(m, ring(x, y - deep, z, r - .015), (0, 1, 0), lambda p, n, c: Z.uv('fan', .5 + (p[0] - x) / 2 / r, .5 + (p[2] - z) / 2 / r))
    turn(m, [(0, -.10), (.05, -.07), (.085, .0), (.09, .03)], 'spin', (x, y - deep, z), (0, -1, 0), 18, 40)


def nozzle(m, x, y, z, r):
    """сопло бокового двигуна одним суцільним тілом: губа, внутрішня труба, турбінний диск, конус; y - зріз капота"""
    turn(m, [(r, -.004), (r - .004, .010), (r - .016, .014), (r - .026, .004), (r - .032, -.10), (r - .052, -.55), (.150, -.56), (.142, -.50), (.095, -.24), (.035, -.09), (0, -.075)], 'steel', (x, y, z), (0, -1, 0), 36, 34)
    turn(m, [(r - .0525, -.548), (.151, -.558)][::1], 'black', (x, y - .003, z), (0, -1, 0), 36, 34)


def reverser(m):
    """сопло середнього двигуна: перехідний пояс, дві шторки реверса (складені), вузли їх осей на бортах, труба з конусом усередині"""
    x, y, z = 0, Y(2352), GAS[1]; r = .325; L = (2418 - 2352) / 131
    turn(m, [(r + .004, -.10), (r + .010, .0), (r + .004, .012), (r + .012, .016), (r + .020, L * .45), (r + .008, L), (r - .010, L + .008), (r - .022, L - .004), (r - .030, .10), (.292, .02), (.286, -.05), (.262, -.55), (.150, -.56), (.142, -.50), (.095, -.22), (.035, -.05), (0, -.035)], 'noz', (x, y, z), (0, -1, 0), 44, 30)
    turn(m, [(.2615, -.548), (.151, -.558)], 'black', (x, y - .003, z), (0, -1, 0), 36, 34)
    for s in (-1, 1): b = Body([(-.16, -.012, .012, 0, .004, 2, 2), (-.10, -.040, .040, 0, .030, 2, 2), (0, -.055, .055, 0, .046, 2, 2), (.08, -.045, .045, 0, .036, 2, 2), (.13, -.010, .010, 0, .006, 2, 2)]); g = Mesh(); b.mesh(g, np.linspace(b.y0, b.y1, 5 if Z.LOW else 13), np.linspace(0, 1, 7 if Z.LOW else 15), uvf=lambda q, t: Z.uv('steel', .5, .5), sides=(1, -1)); m.tris += moved(g, s * (r + .012), y - .07, z + .02).tris


def fillet(m, n):
    """галтель між стінкою каналу й спиною фюзеляжу"""
    P = []
    for y in np.linspace(Y(2385), Y(1790), n):
        T = np.linspace(.5, 1, 300); f = BODY.pos(np.full(300, y), T) if y > BODY.y0 else None
        if f is None: continue
        zs = lambda x: float(np.interp(x, f[::-1, 0], f[::-1, 2])); w = float(DUCT.pos(np.array([y]), np.array([.35]))[0, 0]); k = float(np.interp(y, [Y(2385), Y(2300), Y(1860), Y(1790)], [.03, .11, .12, .04])); a, c, b = np.array([w - .003, zs(w) + k]), np.array([w, zs(w)]), np.array([w + k, zs(w + k) + .001])
        P.append([np.array([q[0], y, q[1]]) for q in ((1 - t) ** 2 * a + 2 * t * (1 - t) * c + t * t * b for t in np.linspace(0, 1, 3 if Z.LOW else 7))])
    P = np.array(P); N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)); N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9); N *= np.where(N[..., 2:] < 0, -1, 1)
    for s in (-1, 1):
        q = np.array([s, 1, 1])
        for i in range(P.shape[0] - 1):
            for j in range(P.shape[1] - 1):
                I = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [P[I[k]] * q for k in t], [N[I[k]] * q for k in t], [Z.uv('duct', (P[I[k]][1] - DUCT.y0) / (DUCT.y1 - DUCT.y0), .30 - .28 * I[k][1] / (P.shape[1] - 1)) for k in t])


def nacelle(m, s):
    x = s * NX; turn(m, NAC, 'nac', (x, NY0, NZ), (0, -1, 0), 40, 30); fan(m, x, NY0, NZ, .315, .55); nozzle(m, x, NY0 - 2.73, NZ, .375); PYLON.mesh(m, 10, sides=(s,))


def middle(m):
    """середній двигун: повітрозабірник на гаргроті, відсікач примежового шару, сопло у хвості"""
    lo = Z.LOW; c = lambda y, t: Z.uv('cowl', .5, .5); turn(m, [(.335, 0), (.355, .015), (.37, .06), (.384, .22)], 'nac', (0, IY, IZ), (0, -1, 0), 40, 30); fan(m, 0, IY, IZ, .335, .9)
    DUCT.mesh(m, np.linspace(DUCT.y0, DUCT.y1, 9 if lo else 44), np.linspace(0, 1, 11 if lo else 33), 'duct', uvf=lambda y, t: Z.uv('duct', (y - DUCT.y0) / (DUCT.y1 - DUCT.y0), .30 + .70 * t)); fillet(m, 9 if lo else 48)
    SPLIT.mesh(m, np.linspace(SPLIT.y0, SPLIT.y1, 7 if lo else 12), np.linspace(0, 1, 9 if lo else 21), uvf=c); SPLIT.cut(m, SPLIT.y1, 1, 'cowl', uvf=lambda p: Z.uv('cowl', .5, .5)); reverser(m)
    CHIN.mesh(m, np.linspace(CHIN.y0, CHIN.y1, 5 if lo else 14), np.linspace(0, 1, 7 if lo else 21), uvf=lambda y, t: Z.uv('fus', max(.0005, (y - BODY.y0) / (BODY.y1 - BODY.y0)), .02 + .25 * t))
    SHELF.mesh(m, np.linspace(SHELF.y0, SHELF.y1, 7 if lo else 22), np.linspace(0, 1, 9 if lo else 25), 'shelf'); SHELF.cut(m, SHELF.y0, -1, 'shelf', uvf=lambda p: Z.uv('shelf', .01, .5))


def gear(m, s):
    """основна стійка за фото Commons «Yakovlev Yak-40 on the MAKS-2009 (04)» і «Yak-40 main landing gear»: литий стояк, поперечна вісь унизу, кований важіль назад до колеса, амортизатор, підкіс, стулка на тягах"""
    y, x, r = Y(1475), s * 2.26, 72 / 131; i = x - s * .30; py, pz = y + .50, .84; tyre(m, x, y, r, r, .32, 'steel', 34)
    G.tube(m, (i, y + .42, 1.95), (i, y + .42, 1.22), [(0, .11), (.30, .11), (.31, .125), (.36, .125), (.37, .112), (.80, .112), (.81, .122), (.87, .122), (.88, .105), (1, .10)], 'leg', 24); G.tube(m, (i, y + .42, 1.27), (i, py, pz), [(0, .102), (.35, .092), (.75, .085), (1, .080)], 'leg', 22)
    G.tube(m, (i - .17, py, pz), (i + .17, py, pz), [(0, .070), (.04, .085), (.20, .085), (.21, .072), (.79, .072), (.80, .085), (.96, .085), (1, .070)], 'leg', 24); G.bolts(m, (i - s * .17, py, pz), -s, .045, 6, .010)
    for q in (-1, 1): G.prism(m, [(py + .06, pz - .07), (py + .05, pz + .07), (y + .20, r + .16), (y - .07, r + .08), (y - .08, r - .06), (y + .12, r - .08)], i + q * .070, i + q * .035, 'leg')          # важіль: дві щоки з поличками
    G.prism(m, [(py + .02, pz - .085), (py - .02, pz - .055), (y + .02, r - .055), (y + .02, r - .085)], i - .068, i + .068, 'leg', .006); G.prism(m, [(py - .02, pz + .085), (py - .02, pz + .055), (y + .22, r + .135), (y + .22, r + .165)], i - .068, i + .068, 'leg', .006)
    G.cyl(m, (i - s * .10, y, r), (x + s * .12, y, r), .058); G.brake(m, i + s * .09, y, r, s, .20, .10); G.bolts(m, (x + s * .135, y, r), s, .125, 8, .012)
    G.tube(m, (i, y + .24, 1.72), (i, y + .23, 1.08), [(0, .05), (.03, .062), (.90, .062), (.92, .072), (1, .070)], 'leg', 18); G.cyl(m, (i, y + .23, 1.10), (i, y + .22, r + .16), .040, 'alu'); G.cyl(m, (i - .075, y + .22, r + .15), (i + .075, y + .22, r + .15), .034)          # амортизатор
    G.cyl(m, (i - s * .02, y + .42, 1.50), (i - s * .20, y + .42, 1.50), .055); G.tube(m, (i - s * .14, y + .42, 1.50), (i - s * .85, y + .40, 1.86), [(0, .045), (.10, .045), (.12, .034), (.88, .034), (.90, .045), (1, .045)], 'leg', 14)          # підкіс
    dx = x + s * .02; G.leaf(m, (dx, 1.92), (dx + s * .10, 1.10), y + .46, y + 1.02, 'cowl')
    for z0, z1, yy in ((1.62, 1.55, .62), (1.40, 1.30, .84)): G.tube(m, (i + s * .10, y + .46, z0), (dx + s * .05, y + yy, z1), [(0, .022), (.12, .022), (.14, .014), (.86, .014), (.88, .022), (1, .022)], 'leg', 10)
    G.hose(m, [(i - s * .12, y + .44, 1.85), (i - s * .14, y + .48, 1.45), (i - s * .15, py + .05, 1.02), (i - s * .10, py - .12, pz + .10), (i - s * .09, y + .15, r + .16), (i + s * .06, y + .08, r + .14)]); G.hose(m, [(i - s * .125, y + .39, 1.85), (i - s * .15, y + .42, 1.42), (i - s * .17, py - .02, 1.04), (i - s * .10, y + .25, r + .20), (i + s * .06, y - .02, r + .15)], .009)


def nose_gear(m):
    """передня стійка за фото «Yakovlev Yak-40 on the MAKS-2009 (02)» і «(03)»: розкоси зверху, хомут із двома циліндрами повороту, шток, вилка навколо одного колеса, бокові стулки"""
    y, r = Y(490), 47 / 131; py, pz = y + .25, .72; tyre(m, 0, y, r, r, .20, 'steel', 28)
    for q in (-1, 1): G.tube(m, (q * .17, y + .26, 1.62), (q * .03, y + .22, 1.30), [(0, .055), (.5, .050), (1, .070)], 'leg', 16)
    G.tube(m, (0, y + .22, 1.42), (0, y + .22, .90), [(0, .085), (.30, .088), (.31, .105), (.38, .105), (.39, .09), (.52, .09), (.53, .108), (.60, .108), (.61, .088), (.95, .088), (.96, .096), (1, .094)], 'leg', 24); G.cyl(m, (0, y + .22, .93), (0, y + .23, pz), .052, 'alu')
    for q in (-1, 1):
        G.prism(m, [(y + .15, 1.10), (y + .15, 1.19), (y + .40, 1.18), (y + .40, 1.11)], q * .09, q * .14, 'leg'); G.tube(m, (q * .13, y + .36, 1.145), (q * .13, y + .62, 1.145), [(0, .040), (.04, .048), (.30, .048), (.32, .036), (.95, .036), (1, .028)], 'leg', 16)          # циліндри повороту вперед
        G.prism(m, [(py + .07, pz - .05), (py + .05, pz + .06), (y + .06, pz + .05), (y + .13, pz - .10)], q * .135, q * .185, 'leg'); G.prism(m, [(y + .06, pz + .05), (y - .05, r + .03), (y - .05, r - .05), (y + .05, r - .05), (y + .13, pz - .10)], q * .135, q * .185, 'leg'); G.bolts(m, (q * .185, y, r), q, .028, 6, .008)
        G.leaf(m, (q * .27, 1.44), (q * .33, 1.00), y - .12, y + .72, 'cowl')
        G.tube(m, (q * .10, y + .25, 1.30), (q * .29, y + .30, 1.24), [(0, .016), (.15, .016), (.17, .010), (.83, .010), (.85, .016), (1, .016)], 'leg', 8)
    G.cyl(m, (-.19, py, pz), (.19, py, pz), .050); G.cyl(m, (-.19, y, r), (.19, y, r), .034); G.prism(m, [(py - .05, pz + .05), (py + .05, pz + .07), (y + .28, .90), (y + .14, .90)], -.05, .05, 'leg')
    G.tube(m, (0, y + .16, 1.15), (0, y - .45, 1.50), [(0, .034), (.45, .034), (.47, .024), (1, .024)], 'leg', 12); G.hose(m, [(.09, y + .28, 1.45), (.115, y + .33, 1.25), (.10, y + .32, 1.02), (.13, py + .04, pz + .10)], .010)


def door(m, box_, r, k='trim', w=.022, n=8):
    """обвідка дверей лівого борту: смужка по обшивці"""
    y0, y1, z0, z1 = box_; y0, y1 = max(y0, y1), min(y0, y1); P = []
    for cy, cz, a0 in ((y1 + r, z1 - r, 90), (y0 - r, z1 - r, 0), (y0 - r, z0 + r, -90), (y1 + r, z0 + r, -180)):
        P += [(cy + r * math.cos(math.radians(a0 + (90 * (1 - i / n)))), cz + r * math.sin(math.radians(a0 + 90 * (1 - i / n))), math.radians(a0 + 90 * (1 - i / n))) for i in range(n + 1)]
    def at(q, d): y, z = q[0] + d * math.cos(q[2]), q[1] + d * math.sin(q[2]); t = BODY.tz(y, z); o = BODY.nrm(np.array([y]), np.array([t]))[0]; return (BODY.pos(np.array([y]), np.array([t]))[0] + o * .003) * (-1, 1, 1), o * (-1, 1, 1)
    long_ = []
    for a, b in zip(P, P[1:] + P[:1]):
        k_ = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / .12)); long_ += [tuple(np.array(a) + (np.array([b[0] - a[0], b[1] - a[1], 0])) * i / k_) for i in range(k_)]
    G = [(at(q, -w / 2), at(q, w / 2)) for q in long_]
    for a, b in zip(G, G[1:] + G[:1]):
        for t in ((a[0], b[0], b[1]), (a[0], b[1], a[1])):
            if np.linalg.norm(np.cross(t[1][0] - t[0][0], t[2][0] - t[0][0])) > 1e-9: Z.add_tri(m, [q[0] for q in t], [q[1] for q in t], [Z.uv(k, .5, .5)] * 3)


def interior(m):
    face(m, [(-.95, 7.0, 1.85), (.95, 7.0, 1.85), (.95, -3.6, 1.85), (-.95, -3.6, 1.85)], (0, 0, 1), [Z.uv('dark', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    C.flightdeck(m, BODY, DIALS, 1.60, .55, 8.10, 2.28, 1.84, 2.26, 6.98, 9.02, 2.80, .47, (7.85, 3.40, 7.25, 3.52, .40), .90); BODY.cut(m, 6.98, 1, 'lining', uvf=lambda p: Z.uv('lining', .5, .5), scale=.97)
    if not Z.LOW:
        for yy in np.arange(5.4, -.6, -.76):                                                                                       # салон 1 + 2, дев'ять рядів
            for x0 in (-.90, .02, .48): box(m, x0, x0 + .42, yy, yy - .44, 1.85, 2.27, 'dark', .02); box(m, x0, x0 + .42, yy - .39, yy - .47, 1.85, 2.80, 'seat', .02)


def build():
    lo = Z.LOW; m, g = Mesh(), Mesh(); n0 = [Y(q) for q in (80, 81, 82, 85, 88, 93, 98, 108, 118, 138, 158, 178, 198, 218, 238, 258, 278, 288, 298, 308, 318, 328, 338, 348, 358, 368, 378, 388, 398, 418, 438, 458, 478, 508, 538, 570, 600)]
    ys = sorted(set(np.round(n0 + list(np.arange(6.0, -.9, -.5)) + list(np.arange(-1.0, -7.2, -.25)) + [BODY.y0], 4)) | {BODY.y0, BODY.y1}); ys = [y for i, y in enumerate(ys) if i == 0 or y - ys[i - 1] > 1e-3]; ys = sorted(set(ys[::3]) | {ys[-1], ys[0]}) if lo else ys; ts = np.linspace(0, 1, 15 if lo else 49)
    yi = [y for y in ys if -3.6 <= y <= 9.2]; glazed(m, BODY, ys, ts, yi, .04, glazing, lambda y, t: Z.uv('inner', (y - BODY.y0) / (BODY.y1 - BODY.y0), t), step=.018)
    for y, n in ((yi[0], 1), (yi[-1], -1)): BODY.cut(m, y, n, 'lining', uvf=lambda p: Z.uv('lining', .5, .5), scale=.97)
    BODY.cut(m, BODY.y1, 1, 'fus', uvf=lambda p: Z.uv('fus', .9995, BODY.tz(BODY.y1, p[2]))); f = lambda y, t: Z.uv('glass', .5, .5); tg = ts[ts > .40]; BODY.mesh(g, yi, tg, inset=.012, flip=True, uvf=f); BODY.mesh(g, yi, tg, inset=.011, uvf=f)
    WING.mesh(m, 14); STAB.mesh(m, 10); FIN.mesh(m, 14, sides=(1,)); interior(m); middle(m); c = lambda y, t: Z.uv('cowl', .5, .5)
    FAIR.mesh(m, np.linspace(FAIR.y0, FAIR.y1, 9 if lo else 34), np.linspace(0, 1, 9 if lo else 25), 'fair'); BULLET.mesh(m, np.linspace(BULLET.y0, BULLET.y1, 7 if lo else 22), np.linspace(0, 1, 7 if lo else 17), 'cowl', uvf=c)
    for s in (-1, 1): nacelle(m, s); gear(m, s)
    nose_gear(m)
    if not lo:
        door(m, DOOR, .32)
        for q, z0, z1 in ((1095, 455, 405), (1130, 775, 815)): pipe(m, [(0, Y(q - 20), H(z0)), (0, Y(q), H(z1)), (0, Y(q + 25), H(z1))], .018, 'cowl', 8)      # антени на спині й череві
        for sx in (-1, 1):
            for zz in (616, 672, 733): t = BODY.tz(Y(200), H(zz)); p = BODY.pos(np.array([Y(200)]), np.array([t]))[0] * (sx, 1, 1); pipe(m, [tuple(p), tuple(p + (sx * .05, .03, 0)), tuple(p + (sx * .05, .16, 0))], .009, 'steel', 6)      # приймачі тиску біля стику обтічника
        turn(m, [(0, 0), (.06, 0), (.06, .06), (0, .11)], 'lred', (0, Y(1300), H(454) - .005), (0, 0, 1), 12)
    return m, g


def export(v, lods):
    def get(i):
        if Z.LOW not in CACHE: CACHE[Z.LOW] = build()
        return CACHE[Z.LOW][i].tris
    K.export('aircraft/yak40_' + v, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


if __name__ == '__main__':
    L = ((False, 0, 280), (True, 280, 4000))
    for v in ('blue', 'navy'): tex(v); export(v, L)
