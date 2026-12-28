"""Як-42Д на стоянці в лівреї «Львівських авіаліній»: aircraft/yak42_lviv (білий, знак авіакомпанії на кілі, синій напис LVIV AIRLINES, прапорець України).

Довжина 36,38 м, розмах 34,88 м, діаметр фюзеляжу 3,8 м. Вид згори - з креслення Wikimedia Commons «Yakovlev Yak-42 3-view line drawing.gif».
Обвід збоку, шибки, ілюмінатори, двері, гондоли, кіль, сопла, колеса виміряно з фото Commons «LatCharter Airlines Yakovlev Yak-42D Wallner» (точно збоку, 26,2 пікселя на метр);
лобові шибки - з «Yak-42D - MAKS2015part4-16», хвіст і сопла - з «Volga-Aviaexpress Yak-42 tail». Ліврея за фото UR-42369 і UR-42403 (категорія Yakovlev Yak-42 of Lviv Airlines), без реєстрації.
Припущення: товщина профілів крила й оперення, колія 5,3 м, розкладка приладів і крісел, дрібні розміри вузлів шасі (форма - з фото).
Осі: x праворуч, y ніс, z вгору; нуль - середина довжини на землі. Запуск: python make_yak42.py [тека виводу], потім close_holes.py --fix"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import cockpit as C
import gear_parts as G
import make_skp11 as Z
from airframe import Body, Skin, Wing, glazed, sdf, soft
from asset_kit import Kit, Mesh, face, turn
from make_aeroclub import common, flag, tyre
from make_stand_equipment import box, pipe

REG = {k: tuple(2 * q for q in v) for k, v in C.AIR.items()}; x_, y_, w_, h_ = REG['main']; REG['main'] = (x_, y_, w_ // 2 - 8, h_); REG['leg'] = (x_ + w_ // 2, y_, w_ // 2, h_); REG['nac'] = (1880, 2640, 1536, 400)
REG.update(prop=(3824, 2740, 200, 100), logo=(3424, 2644, 392, 392), txt=(256, 3482, 636, 74), typ=(3824, 2644, 200, 38))
K = Kit('yak42_lviv', REG, 4096, 4096, ('steel', 'black', 'main', 'leg', 'trim', 'alu', 'cowl'), 42); K.nml = 'yak42'


def Y(px): return 18.19 - (px - 22) / 26.2                                                   # піксель фото -> метри вздовж літака
def H(px): return (482 - px) / 26.2                                                          # піксель фото -> висота


def body(rows, nu=2, nl=2): return Body([(Y(q[0]), H(q[1]), H(q[2]), H(q[3]), q[4], *(q[5:] or (nu, nl))) for q in rows])


# (піксель уздовж, низ, верх, рівень найбільшої ширини, півширина в метрах)
BODY = body([(22, 415.4, 413, 414.2, .04), (23, 417, 411, 414.1, .12), (25.5, 419.6, 408.2, 414, .22), (29.4, 422, 404.4, 413.5, .36), (34.3, 424.2, 400.4, 412.7, .49), (39.2, 426, 397, 412, .61), (49, 428.9, 391.2, 410.4, .82), (63.7, 432.8, 382.8, 408, 1.07), (73.5, 435.2, 375, 406.6, 1.21), (83.3, 437.2, 368.4, 405, 1.32),
             (98, 439.6, 360.8, 403, 1.46), (112.7, 441.4, 354.9, 401.4, 1.58), (127.5, 442.7, 351.2, 400, 1.68), (147, 444.2, 348.3, 398.6, 1.78), (171.6, 445.5, 347, 397.4, 1.85), (196, 446.1, 346.7, 396.6, 1.89), (230, 446.3, 346.7, 396.5, 1.9),
             (640, 446.3, 346.7, 396.5, 1.9), (668, 442, 346.7, 394.5, 1.87), (696, 437, 347, 392, 1.78), (730, 429.8, 346.9, 389.5, 1.56, 1.85, 2), (773, 420.6, 347.2, 387.5, 1.20, 1.62, 2), (799, 413.2, 347.6, 386.3, .95, 1.48, 2), (825, 404.4, 348.2, 385.2, .70, 1.36, 2),
             (845, 398, 349, 380, .44, 1.45, 2), (858, 392, 349.8, 372, .21, 1.6, 2), (866, 386, 351, 364, .06, 2, 2)])
CUT = [(825, 0), (836, .40), (845, .60), (854, .76), (862, .88), (866, .94)]                                    # нижній край порожнини: частка дуги перерізу, як на «Volga-Aviaexpress Yak-42 tail»
DUCT = body([(631, 340, 299, 319.5, .775), (690, 346, 299, 321, .74), (740, 352, 299, 324, .60), (775, 354, 300, 326, .42), (815, 354, 304, 330, .25), (850, 352, 318, 336, .10)])
SPLIT = body([(576, 350, 346, 348, .10), (586, 350, 343, 347.5, .30), (600, 350, 341, 347, .42), (615, 350, 340.6, 347, .48), (650, 350, 340.6, 347, .46)])
FAIR = body([(355, 440, 430, 435, .5), (368, 446, 420, 434, 1.6), (392, 449, 414, 433, 2.02), (440, 450, 412, 432, 2.10), (560, 450, 412, 432, 2.10), (640, 447, 412, 430, 2.05), (700, 438, 412, 425, 1.80), (745, 428, 410, 418, 1.30)], 2.3, 2.6)
WZ = H(422)
WING = Wing([(0, (0, 4.80, WZ), 7.98, .13, .02), (1.98, (1.98, 3.84, WZ), 7.02, .13, .02), (6.30, (6.30, 1.67, WZ + .04), 4.85, .12, .01), (17.09, (17.09, -3.75, WZ + .12), 2.27, .11, 0)], 'wtop', 'wbot', (0, 0, 1), .015, .35, .40)
SZ = H(229.5)
STAB = Wing([(0, (0, -13.60, SZ), 3.40, .10, 0), (5.25, (5.25, -16.09, SZ), 1.86, .10, 0)], 'stt', 'stb', (0, 0, 1), 0, .22, .45)
FIN = Wing([(0, (0, Y(692), H(346.7)), 173.5 / 26.2, .10, 0), (H(232) - H(346.7), (0, Y(834), H(232)), 95 / 26.2, .10, 0)], 'fin', 'fin', (1, 0, 0), 0, 0)
BULLET = body([(822, 238, 230, 234, .03), (827, 241, 227, 233, .14), (842, 243, 224.6, 232, .23), (880, 243, 224.4, 232, .24), (925, 240, 225, 232, .19), (962, 234, 229, 231.5, .04)])
NX, NZ, NY0 = 3.15, H(377.4), Y(617)                                                         # бокова гондола: вісь, передній край
NAC = [(.70, 0), (.745, .02), (.79, .10), (.85, .40), (.88, .95), (.88, 1.55), (.84, 2.20), (.775, 2.81)]
PYLON = Wing([(0, (1.55, Y(642), NZ), 3.25, .09, 0), (1.05, (2.70, Y(642), NZ), 3.25, .09, 0)], 'cowl', 'cowl', (0, 0, 1), 0, 0)
IY, IZ, IR = Y(611), H(319), .765                                                            # повітрозабірник середнього двигуна
TY, TZ = Y(825), H(386.1)                                                                    # зріз хвоста
CABIN = [202, 224, 246, 268, 290.2, 312.3, 355.9, 378, 399.5, 421, 443, 464.7, 485.8, 508, 530, 552.6, 574, 595.6]; WLZ = H(376.5); WR = .165
DOORS = [(142.6, 163.7, 367.6, 410.3, .14), (319.6, 339.2, 369, 403, .12), (479, 493, 368, 393.6, .14)]
CACHE = {}
DIALS = [(.04, .30, .020, 'small'), (.04, .70, .020, 'clock'), (.10, .30, .027, 'small'), (.10, .72, .027, 'small'), (.175, .30, .032, 'adi'), (.175, .74, .030, 'small'), (.25, .30, .027, 'small'), (.25, .72, .027, 'small'), (.31, .50, .020, 'small'),
         (.75, .30, .027, 'small'), (.75, .72, .027, 'small'), (.825, .30, .032, 'adi'), (.825, .74, .030, 'small'), (.90, .30, .027, 'small'), (.90, .72, .027, 'small'), (.96, .30, .020, 'small'), (.96, .70, .020, 'clock'), (.69, .50, .020, 'small')] + [(.40 + .05 * i, .22 + .26 * j, .018, 'small') for i in range(5) for j in range(3)]
WHITE, BLUE = (238, 240, 238), (16, 24, 118)
MARK = ([(212, 180), (285, 138), (350, 122), (800, 388), (290, 685), (200, 690), (170, 742), (42, 575), (35, 520), (58, 400), (80, 320), (245, 235), (175, 490), (200, 520), (500, 330), (370, 230), (275, 190)],
        [(170, 742), (205, 712), (290, 706), (430, 676), (560, 620), (700, 545), (765, 510), (700, 660), (620, 810), (540, 910), (455, 960), (540, 850), (595, 700), (600, 655), (480, 705), (340, 757), (212, 775)])      # знак із фото кіля UR-42369


def logo(px=1000):
    im = Image.new('RGBA', (px, px)); d = ImageDraw.Draw(im); c = px / 2
    for r, col in ((.5, (20, 78, 150)), (.482, (240, 241, 238)), (.462, (242, 166, 4))): d.ellipse([c - r * px, c - r * px, c + r * px, c + r * px], fill=col + (255,))
    for q in MARK: d.polygon([(c + (x - 400) / 1000 * px * .95, c + (y - 540) / 1400 * px * .95) for x, y in q], fill=(16, 92, 178, 255))
    return im


def text(s, font, col, wide=1., px=300):
    f = ImageFont.truetype('C:/Windows/Fonts/' + font, px); b = f.getbbox(s); im = Image.new('RGBA', (b[2] - b[0] + 20, b[3] - b[1] + 20), col + (0,)); ImageDraw.Draw(im).text((10 - b[0], 10 - b[1]), s, font=f, fill=col + (255,)); return im.resize((int(im.width * wide), im.height))



def extra(d, w, h): C.switches(d, w * .38, h * .88, w * .62, h * .97, 12, 1, (2, 7))


def glazing(y, x, z):
    """відстань до межі шибки (усередині від'ємна): середня й дві косі лобові шибки, по дві бокові; збоку, метри (y, z)"""
    ax = np.abs(x); z0, z1 = H(382), H(372); front = np.maximum(sdf([(Y(74.3), z0), (Y(81.3), z1), (17.4, z1), (17.4, z0)], y, z, .04), .035 - np.abs(ax - .30))
    side = np.minimum(sdf([(Y(76.6), z0), (Y(88.2), z0), (Y(91.5), z1), (Y(83.6), z1)], y, z, .03), sdf([(Y(90.6), z0), (Y(102), z0), (Y(100.4), z1), (Y(93.7), z1)], y, z, .03)); return np.where((z > 3.4) & (y > 14.8), np.minimum(front, side), 1)


def decal(k, im):
    """знак із прозорим тлом у ділянку k: колір і вирізана прозорість"""
    _, _, w, h = K.reg[k]; a = np.asarray(im.convert('RGBA').resize((w, h), Image.LANCZOS)).astype(float); m = a[..., 3:] / 255; K.cut(K.rgb, k)[:] = a[..., :3]; K.cut(K.alpha, k)[:] = m[..., 0] * 255; K.cut(K.gloss, k)[:] = 150; K.cut(K.metal, k)[:] = 0; K.cut(K.rel, k)[:] = 0


def tex():
    base = WHITE; common(K); K.alpha[:] = 255; K.rel[:] = 0
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((205, 215, 224), (160, 172, 184), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 40; K.cut(K.gloss, 'glass')[:] = 235; C.air_tex(K, DIALS, extra, base, cloth=(70, 84, 110))
    for k in ('fus', 'wtop', 'wbot', 'stt', 'stb', 'nac', 'fin'): K.fill(k, base, 150, 0, .004, .008)
    for k in ('wtop', 'wbot'): K.fill(k, (186, 190, 193), 150, 60, .006, .012)
    for k, c, r, q in (('steel', (142, 140, 136), 1.8, 130), ('black', (30, 30, 30), 2.3, 0), ('main', base, 2.2, 0), ('leg', (176, 178, 174), 2.2, 0), ('trim', (120, 124, 128), 2.4, 0), ('alu', (176, 178, 178), 2.2, 140)): K.paint(k, c, r, .05, 110, q)
    K.fill('spin', (60, 62, 64), 140, 100); K.fill('fan', (24, 25, 26), 80, 80); S = Skin(K, 'fan'); _, _, w, h = K.reg['fan']; yy, xx = np.mgrid[0:h, 0:w]; r = np.hypot(xx - w / 2, yy - h / 2) / (w / 2); ang = np.arctan2(yy - h / 2, xx - w / 2)
    S.area(soft(np.abs(np.sin(ang * 14 + r * .8)) - .80, .02) * (r > .34) * (r < .97), (150, 154, 158), 120, 120); S.area(soft(r - .97, .01), (30, 30, 30))
    # фюзеляж
    S = Skin(K, 'fus'); Q, T, P, L = BODY.grid(K); x, z = P[..., 0], P[..., 2]; side = np.abs(x) > .8; gl = glazing(Q, x, z); cab = np.ones_like(Q)
    for c in CABIN: cab = np.minimum(cab, np.hypot(Q - Y(c), z - WLZ) - WR)
    for c in (153.4, 330): cab = np.minimum(cab, np.hypot(Q - Y(c), z - WLZ) - .085)
    S.window(np.where(side, cab, 1), .028, (56, 58, 58))
    for a, b, t, bt, r in DOORS: d = np.where(side, sdf([(Y(a), H(t)), (Y(b), H(t)), (Y(b), H(bt)), (Y(a), H(bt))], Q, z, r), 1); S.line(d, .009, .75, 2.4); S.line(d + .03, .003, .25, .8)
    C.inner_edges(K); S.line(Q - 16.75, .006, .5, 1.8)                                                                             # стик обтічника антени
    for q in np.arange(-11.5, 16.6, .55): S.line(Q - q, .0035, .14, .6, gl > .03); S.rivets(Q - q + .02, L, .05, .005, .07, gl > .03)
    for q in (3.72, 2.55, 4.75): S.line(z - q, .004, .25, .9, side & (Q < 14.6) & (Q > -8) & (cab > .02)); S.rivets(z - q - .02, Q, .05, .005, .10, side & (Q < 14.6) & (Q > -8) & (cab > .02))
    flag(S, 11.96 - Q, z - 4.52, .60, .40); S.dirt(np.clip(K.n('fus', 28, 10) * .05 + np.interp(z, [1.36, 1.8], [.12, 0]) - .03, 0, .16) * (z < 1.8));
    # крило
    for k in ('wtop', 'wbot'):
        S = Skin(K, k); s, c, _ = WING.grid(K, k); S.line(np.where(s > 2.0, c - .74, 1), .008, .6, 2.5)
        for r in (2.05, 6.3, 11.9, 16.6): S.line(s - r, .008, .55, 2, c > .74)
        for r in np.arange(2.5, 17.0, .85): S.line(s - r, .004, .25, .8, (c > .12) & (c < .74))
        S.line(c - .12, .005, .35, 1.2)
        for f in (.06, .35, .72): S.rivets(c - f, s, .05, .005, .12)
        S.area(soft(.050 - c, .004), (168, 171, 173), 170, 90); S.dirt(np.clip(K.n(k, 50, 10) * .06 - .02, 0, .2)); S.area(soft(s - 16.90, .01), (190, 34, 30))
    for k in ('stt', 'stb'): S = Skin(K, k); s, c, _ = STAB.grid(K, k); S.line(c - .66, .008, .55, 2.5); [S.line(s - f, .004, .25, .8, c < .66) for f in (1.0, 2.0, 3.0, 4.0)]; S.area(soft(.06 - c, .004), (168, 171, 173), 170, 90); S.area(soft(s - 5.15, .01), (190, 34, 30))
    S = Skin(K, 'fin'); s, c, _ = FIN.grid(K, 'fin'); S.line(np.where(s > .25, c - .70, 1), .010, .7, 2.5); [S.line(s - f, .005, .3, 1, c < .70) for f in (.9, 1.8, 2.7, 3.6)]; S.rivets(c - .67, s, .05, .005, .12); S.area(soft(.045 - c, .004) * (s > 1.9), (176, 179, 181), 170, 90)
    # гондола: u - уздовж від повітрозабірника, v - навколо
    S = Skin(K, 'nac'); _, _, w, h = K.reg['nac']; sl = np.cumsum([0] + [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(NAC, NAC[1:])]); a = np.interp(np.arange(w)[None] / w * sl[-1], sl, [q[1] for q in NAC]) * np.ones((h, 1)); ar = np.arange(h)[:, None] / h * np.ones((1, w)) * 5.4
    S.area(soft(.16 - a, .006), (190, 192, 194), 180, 120)
    for q in (.42, 1.62, 2.55): S.line(a - q, .005, .4, 1.4); S.rivets(a - q + .02, ar, .04, .004, .13)
    for q in (1.35, 4.05): S.line(ar - q, .005, .4, 1.4, (a > .42) & (a < 2.55))
    S.dirt(np.clip(K.n('nac', 10, 120) * .06 + np.clip(a - 2.4, 0, 1) * .4 - .04, 0, .3))
    decal('logo', logo(1000)); decal('txt', text('LVIV AIRLINES', 'arialbi.ttf', BLUE, 1.32)); decal('typ', text('YAK-42D', 'arial.ttf', (24, 30, 84), 1.15)); K.save(nml=True)


# ================================================================ геометрія
def ring(x, y, z, r, n=36): n = 14 if Z.LOW else n; return [np.array([x + r * math.cos(q), y, z + r * math.sin(q)]) for q in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def fan(m, x, y, z, r, deep):
    """канал повітрозабірника, лопатки й кок"""
    turn(m, [(r * .94, deep), (r * .94, .25), (r - .02, .05), (r, 0)], 'cowl', (x, y, z), (0, -1, 0), 40, 40); Z.cap(m, ring(x, y - deep, z, r * .94), (0, 1, 0), lambda p, n, c: Z.uv('fan', .5 + (p[0] - x) / 2 / r, .5 + (p[2] - z) / 2 / r))
    turn(m, [(0, -.24), (.09, -.19), (.17, -.04), (.19, .05)], 'spin', (x, y - deep, z), (0, -1, 0), 24, 40)


def exhaust(m, x, y, z, R, r0, r1, L, deep=.8, rec=0.):
    """вихід: темна кільцева порожнина другого контуру радіуса R і конусне сопло довжиною L, радіуси r0 -> r1; y - зріз капота"""
    at = (x, y, z); black = lambda p, n, c: Z.uv('black', .5, .5); turn(m, [(R - .012, -deep), (R - .012, -rec), (R, -rec)][::-1], 'black', at, (0, -1, 0), 40, 20); Z.cap(m, ring(x, y + deep, z, R - .012), (0, -1, 0), black)
    turn(m, [(r0 * .96, -deep), (r0, -.10), (r0 * .97, L * .25), (r0 + (r1 - r0) * .62, L * .65), (r1, L)], 'steel', at, (0, -1, 0), 36, 40); turn(m, [(r1 - .03, L - .9), (r1 - .02, L), (r1, L)][::-1], 'black', at, (0, -1, 0), 32, 30); Z.cap(m, ring(x, y - L + .9, z, r1 - .03), (0, -1, 0), black)
    if not Z.LOW:                                                                             # лопатки спрямляча в кільці
        for q in np.linspace(0, 2 * math.pi, 28, endpoint=False):
            c, s = math.cos(q), math.sin(q); P = [(x + c * a, y + deep - .03 - b, z + s * a) for a, b in ((r0 * .98, 0), (R - .02, 0), (R - .02, .22), (r0 * .98, .22))]
            for sg in (1, -1): face(m, P[::sg], (-s * sg, 0, c * sg), [Z.uv('alu', *u) for u in ((.1, .1), (.2, .1), (.2, .9), (.1, .9))][::sg])


def nacelle(m, s):
    x = s * NX; turn(m, NAC, 'nac', (x, NY0, NZ), (0, -1, 0), 48, 30); fan(m, x, NY0, NZ, .70, .75); exhaust(m, x, NY0 - 2.81, NZ, .775, .54, .30, 1.50); PYLON.mesh(m, 12, sides=(s,))


def tail(m):
    """порожнина середнього двигуна: обшивка переходить у гострий козирок над соплом, усередині темна стінка, між соплом і козирком - стійка"""
    lo = Z.LOW; X = np.linspace(825, 866, 6 if lo else 16); n = 9 if lo else 29; low = np.interp(X, *zip(*CUT)); X = np.r_[np.linspace(773, 822, 3 if lo else 8), X]; low = np.r_[np.zeros(len(X) - len(low)), low]; q = Y(X)[:, None] * np.ones((1, n)); T = low[:, None] + (1 - low[:, None]) * np.linspace(0, 1, n)[None]; P = BODY.pos(q, T); N = BODY.nrm(q, T); th = np.interp(X, [773, 850, 866], [.030, .024, .010])[:, None, None]; I = P - N * th; I[..., 0] = np.maximum(I[..., 0], 0)
    U = lambda i, j: Z.uv('fus', (q[i, j] - BODY.y0) / (BODY.y1 - BODY.y0), T[i, j]); B = lambda i, j: Z.uv('black', .5, .5)
    def quad(p, n_, u, s):
        for t in ((0, 1, 2), (0, 2, 3)):
            if np.linalg.norm(np.cross(p[t[1]] - p[t[0]], p[t[2]] - p[t[0]])) > 1e-9: Z.add_tri(m, [p[k] * (s, 1, 1) for k in t], [n_[k] * (s, 1, 1) for k in t], [u[k] for k in t])
    for s in (-1, 1):
        for i in range(len(X) - 1):
            for j in range(n - 1):
                J = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                if X[i] >= 825: quad([P[k] for k in J], [N[k] for k in J], [U(*k) for k in J], s)
                quad([I[k] for k in J], [-N[k] for k in J], [B(*k) for k in J], s)
            if X[i] >= 825: a = [P[i, 0], P[i + 1, 0], I[i + 1, 0], I[i, 0]]; k = np.cross(P[i + 1, 0] - P[i, 0], I[i, 0] - P[i, 0]); k = k / max(np.linalg.norm(k), 1e-9); k = k if k[2] < 0 or k[1] < 0 else -k; quad(a, [k] * 4, [U(i, 0)] * 4, s)
    Wing([(0, (0, Y(829), H(386.1) + .40), 1.18, .085, 0), (.62, (0, Y(829), H(350.5) - .03), 1.32, .075, 0)], 'steel', 'steel', (1, 0, 0), 0, 0).mesh(m, 10, sides=(1,))


def middle(m):
    """середній двигун: повітрозабірник із гаргротом, відсікач, хвостова порожнина з соплом і обтічник під кілем"""
    lo = Z.LOW; c = lambda y, t: Z.uv('cowl', .5, .5); turn(m, [(IR - .055, 0), (IR - .02, .02), (IR, .10), (IR + .01, .775)], 'nac', (0, IY, IZ), (0, -1, 0), 48, 30); fan(m, 0, IY, IZ, IR - .055, 1.6)
    for b, n in ((DUCT, 26), (SPLIT, 12)): b.mesh(m, np.linspace(b.y0, b.y1, 7 if lo else n), np.linspace(0, 1, 9 if lo else 25), uvf=c)
    SPLIT.cut(m, SPLIT.y1, 1, 'cowl', uvf=lambda p: Z.uv('cowl', .5, .5)); exhaust(m, 0, TY, TZ, .655, .52, .36, 1.27, rec=.45); tail(m)


def gear(m, s):
    """основна стійка: чотириколісний візок, амортизатор, шлиць-шарнір, бічний і задній підкоси, похила зовнішня стулка (фото Commons «Яковлев Як-42 4520423609018» спереду, «Volga-Aviaexpress Yak-42 tail» ззаду)"""
    X = s * 2.65; r = .465; ya, yb = Y(530.7), Y(557.8); y = (ya + yb) / 2; sg = 1 if ya > yb else -1
    for q in (ya, yb):
        for d in (-1, 1): tyre(m, X + d * .31, q, r, r, .30, 'steel', 32); G.brake(m, X + d * .10, q, r, d, .20, .10); G.bolts(m, (X + d * .435, q, r), d, .115, 8, .012)
        G.cyl(m, (X - .40, q, r), (X + .40, q, r), .060)
    G.tube(m, (X, yb, r), (X, ya, r), [(0, .070), (.05, .100), (.12, .100), (.14, .078), (.40, .092), (.60, .092), (.86, .078), (.88, .100), (.95, .100), (1, .070)], 'leg', 22); G.prism(m, [(y - .13, r + .02), (y + .13, r + .02), (y + .09, r + .24), (y - .09, r + .24)], X - .085, X + .085, 'leg'); G.cyl(m, (X - .11, y, r + .12), (X + .11, y, r + .12), .045)
    G.cyl(m, (X, y, r + .15), (X, y, 1.16), .080, 'alu'); G.tube(m, (X, y, 1.10), (X, y, 2.25), [(0, .118), (.03, .135), (.08, .135), (.09, .120), (.34, .120), (.35, .140), (.42, .140), (.43, .122), (.70, .122), (.71, .145), (.78, .145), (.79, .125), (1, .125)], 'leg', 26)
    for q in (-1, 1):                                                                              # шлиць-шарнір позаду
        G.prism(m, [(y - .11, 1.16), (y - .11, 1.06), (y - .37, .90), (y - .37, .95)], X + q * .075, X + q * .040, 'leg', .006); G.prism(m, [(y - .37, .95), (y - .37, .88), (y - .10, .64), (y - .10, .74)], X + q * .038, X + q * .008, 'leg', .006)
    G.cyl(m, (X - .09, y - .365, .915), (X + .09, y - .365, .915), .026)
    G.cyl(m, (X - s * .02, y, 1.54), (X - s * .22, y, 1.54), .060); G.tube(m, (X - s * .16, y, 1.52), (X - s * .62, y + .02, 1.86), [(0, .060), (.08, .060), (.10, .046), (.90, .046), (.92, .060), (1, .060)], 'leg', 16); G.tube(m, (X - s * .60, y + .02, 1.845), (X - s * 1.10, y + .04, 2.22), [(0, .060), (.08, .060), (.10, .046), (1, .046)], 'leg', 16); G.cyl(m, (X - s * .61, y - .06, 1.85), (X - s * .61, y + .10, 1.85), .040)
    G.tube(m, (X, y - .10, 1.45), (X, y - .95, 2.15), [(0, .050), (.06, .050), (.08, .038), (.50, .038), (.51, .052), (1, .052)], 'leg', 16); G.tube(m, (X, ya - .16, r + .09), (X, y + .13, 1.25), [(0, .024), (.45, .024), (.46, .036), (1, .036)], 'leg', 12)          # задній підкіс, демпфер візка
    a, b = (X + s * .12, 1.98), (X + s * .92, .78); G.leaf(m, a, b, y - .42, y + .46, 'cowl', .024)
    for yy, z in ((-.22, 1.44), (.24, 1.44)): G.tube(m, (X + s * .11, y + yy * .2, z), (X + s * .47, y + yy, 1.43), [(0, .026), (.12, .026), (.14, .016), (.86, .016), (.88, .026), (1, .026)], 'leg', 10)
    for d in (-1, 1): G.hose(m, [(X + d * .13, y + .06, 2.05), (X + d * .155, y + .08, 1.60), (X + d * .15, y + .16, 1.12), (X + d * .12, y + .18, .74), (X + d * .13, ya - .12, r + .16)], .012); G.hose(m, [(X + d * .13, y - .06, 2.05), (X + d * .155, y - .08, 1.60), (X + d * .16, y - .10, 1.10), (X + d * .13, y - .16, .72), (X + d * .13, yb + .12, r + .16)], .012)
    for z in (1.30, 1.80): G.tube(m, (X, y, z - .012), (X, y, z + .012), [(0, .160), (1, .160)], 'alu', 22)


def nose_gear(m):
    """передня стійка за фото «Moscow, VDNKh, Yak-42 landing gear July 2026 12» і «13»: два колеса, фара спереду, шарнір важеля, два циліндри повороту, товстий гофрований шланг"""
    y, r = Y(145.6), .465
    for d in (-1, 1): tyre(m, d * .21, y, r, r, .28, 'steel', 32); G.bolts(m, (d * .335, y, r), d, .110, 8, .012)
    G.cyl(m, (-.36, y, r), (.36, y, r), .055); G.prism(m, [(y - .09, r - .07), (y + .09, r - .06), (y + .20, .74), (y + .15, .86), (y + .02, .86), (y - .08, r + .10)], -.060, .060, 'leg'); G.cyl(m, (-.115, y + .11, .78), (.115, y + .11, .78), .072); G.bolts(m, (.115, y + .11, .78), 1, .045, 6, .009); G.bolts(m, (-.115, y + .11, .78), -1, .045, 6, .009)
    G.tube(m, (0, y + .11, .80), (0, y + .15, 1.66), [(0, .080), (.10, .098), (.34, .098), (.35, .112), (.40, .112), (.41, .098), (.55, .098), (.56, .125), (.70, .125), (.71, .10), (1, .10)], 'leg', 24); G.cyl(m, (0, y - .05, r + .10), (0, y - .02, 1.02), .040, 'alu'); G.tube(m, (0, y - .02, .98), (0, y + .06, 1.36), [(0, .055), (.05, .062), (.95, .062), (1, .05)], 'leg', 16)
    G.lamp(m, (0, y + .30, .88), .105); G.cyl(m, (0, y + .10, .88), (0, y + .22, .88), .045)
    for q in (-1, 1):
        G.prism(m, [(y + .05, 1.29), (y + .05, 1.40), (y + .30, 1.39), (y + .30, 1.30)], q * .09, q * .15, 'leg'); G.tube(m, (q * .08, y + .27, 1.345), (q * .34, y + .23, 1.345), [(0, .050), (.05, .060), (.70, .060), (.72, .040), (1, .040)], 'leg', 18); G.prism(m, [(y + .28, 1.44), (y + .28, 1.60), (y + .10, 1.60), (y + .10, 1.44)], q * .19, q * .36, 'cowl')
        G.leaf(m, (q * .42, 1.52), (q * .44, 1.10), y - .15, y + 1.10, 'cowl')
        G.tube(m, (q * .12, y + .14, 1.48), (q * .42, y + .30, 1.38), [(0, .020), (.12, .020), (.14, .012), (.86, .012), (.88, .020), (1, .020)], 'leg', 10)
    G.tube(m, (0, y + .08, 1.10), (0, y - .75, 1.55), [(0, .050), (.06, .050), (.08, .036), (.50, .036), (.51, .048), (1, .048)], 'leg', 14)
    G.hose(m, [(-.16, y + .26, 1.62), (-.20, y + .28, 1.35), (-.19, y + .27, 1.05), (-.13, y + .24, .80), (-.10, y + .12, .52)], .026, 'alu'); G.hose(m, [(.13, y + .20, 1.62), (.16, y + .24, 1.22), (.14, y + .22, 1.0), (.09, y + .24, .92)], .011)


def patch(m, b, side, y0, y1, z0, z1, k, n=16, r=10):
    """знак на борту: смужка по обшивці, u - зліва направо для глядача"""
    for i in range(n):
        for j in range(r):
            P = []
            for u, v in ((i / n, j / r), ((i + 1) / n, j / r), ((i + 1) / n, (j + 1) / r), (i / n, (j + 1) / r)):
                y = y1 + (y0 - y1) * u if side < 0 else y0 + (y1 - y0) * u; z = z0 + (z1 - z0) * v; t = np.array([b.tz(y, z)]); o = b.nrm(np.array([y]), t)[0]; q = np.array([side, 1, 1]); P.append(((b.pos(np.array([y]), t)[0] + o * .005) * q, o * q, Z.uv(k, u, v)))
            for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [P[q][0] for q in t], [P[q][1] for q in t], [P[q][2] for q in t])


def badge(m, side, y, z, r):
    """знак авіакомпанії на кілі: 2 x 2 клаптики по поверхні профілю"""
    q, h, _ = __import__('airframe').naca(.10, 0, 60)
    def P(u, v): yy = y + (.5 - u) * 2 * r * (-side) * -1 * -1; zz = z + (v - .5) * 2 * r; s = zz - H(346.7); ch = float(FIN.ch(s)); return np.array([side * (float(np.interp((FIN.yle(s) - yy) / ch, q, h)) * ch + .008), yy, zz])
    n = 8
    for i in range(n):
        for j in range(n): U = [(i / n, j / n), ((i + 1) / n, j / n), ((i + 1) / n, (j + 1) / n), (i / n, (j + 1) / n)]; face(m, [tuple(P(*u)) for u in U], (side, 0, 0), [Z.uv('logo', *u) for u in U])


def interior(m):
    face(m, [(-1.62, 14.0, 2.50), (1.62, 14.0, 2.50), (1.62, -7.0, 2.50), (-1.62, -7.0, 2.50)], (0, 0, 1), [Z.uv('dark', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    C.flightdeck(m, BODY, DIALS, 1.96, .57, 15.25, 3.19, 2.75, 3.17, 14.0, 16.30, 3.74, .56, (15.0, 4.42, 14.35, 4.62, .56), 1.10); BODY.cut(m, 14.0, 1, 'lining', uvf=lambda p: Z.uv('lining', .5, .5), scale=.97)
    if not Z.LOW:
        for yy in np.arange(11.0, -5.6, -.82):                                                                                      # салон 3 + 3
            for s in (-1, 1): a, b = sorted((s * .26, s * 1.62)); box(m, a, b, yy, yy - .45, 2.50, 2.92, 'dark', .02); box(m, a, b, yy - .40, yy - .48, 2.50, 3.50, 'seat', .02)


def build():
    lo = Z.LOW; m, g = Mesh(), Mesh(); n0 = [Y(q) for q in (22, 22.4, 23, 24, 25.5, 27.4, 29.4, 31.8, 34.3, 36.7, 39.2, 44, 49, 54, 59, 63.7, 68.6, 73.5, 78.4, 83.3, 88, 93, 98, 105, 112.7, 120, 127.5, 137, 147, 159, 171.6, 184, 196, 212, 230)]
    ys = sorted(set(np.round(n0 + list(np.arange(10.0, -5.4, -.6)) + list(np.arange(-5.45, -12.3, -.35)) + [TY, BODY.y1], 4))); ys[0], ys[-1] = TY, BODY.y1; ys = sorted(set(ys[::3]) | {ys[-1], ys[0]}) if lo else ys; ts = np.linspace(0, 1, 15 if lo else 57)
    yi = [y for y in ys if -7.0 <= y <= 16.75]; glazed(m, BODY, ys, ts, yi, .05, glazing, lambda y, t: Z.uv('inner', (y - BODY.y0) / (BODY.y1 - BODY.y0), t), frame=.014, step=.028)
    for y, n in ((yi[0], 1), (yi[-1], -1)): BODY.cut(m, y, n, 'lining', uvf=lambda p: Z.uv('lining', .5, .5), scale=.97)
    BODY.cut(m, BODY.y1, 1, 'fus', uvf=lambda p: Z.uv('fus', .9995, BODY.tz(BODY.y1, p[2]))); f = lambda y, t: Z.uv('glass', .5, .5); tg = ts[ts > .40]; BODY.mesh(g, yi, tg, inset=.012, flip=True, uvf=f); BODY.mesh(g, yi, tg, inset=.011, uvf=f)
    WING.mesh(m, 14); STAB.mesh(m, 10); FIN.mesh(m, 14, sides=(1,)); interior(m); middle(m); c = lambda y, t: Z.uv('cowl', .5, .5)
    FAIR.mesh(m, np.linspace(FAIR.y0, FAIR.y1, 9 if lo else 34), np.linspace(0, 1, 9 if lo else 25), 'cowl', uvf=c); BULLET.mesh(m, np.linspace(BULLET.y0, BULLET.y1, 7 if lo else 22), np.linspace(0, 1, 7 if lo else 17), 'cowl', uvf=c)
    for s in (-1, 1):
        nacelle(m, s); gear(m, s)
        patch(m, BODY, s, 4.15, 8.05, 4.57, 5.01, 'txt')
        patch(m, BODY, s, 13.75, 14.75, 3.02, 3.21, 'typ', 6); badge(m, s, -13.45, 7.45, 1.0)
    nose_gear(m)
    if not lo:
        for sx in (-1, 1):
            for px, pz in ((116, 387), (118, 392)): t = np.array([BODY.tz(Y(px), H(pz))]); p = BODY.pos(np.array([Y(px)]), t)[0] * (sx, 1, 1); pipe(m, [tuple(p), tuple(p + (sx * .12, .04, 0)), tuple(p + (sx * .12, .26, 0))], .013, 'steel', 6)
            t = np.array([BODY.tz(16.55, 3.70)]); p = BODY.pos(np.array([16.55]), t)[0] * (sx, 1, 1)
        for px in (252, 403): pipe(m, [(0, Y(px), H(347.2)), (0, Y(px + 5), H(338))], .018, 'cowl', 8)                              # антени на спині
        turn(m, [(0, 0), (.07, 0), (.07, .07), (0, .13)], 'lred', (0, Y(545), H(346.7) - .005), (0, 0, 1), 12)
    for q in (m, g): q.tris[:] = [tuple((np.asarray(p, float) - (0, .12, 0), n, u) for p, n, u in t) for t in q.tris]   # габарити як у версії 1.0.0 (допуск .25 м)
    return m, g


def export(v, lods):
    def get(i):
        if Z.LOW not in CACHE: CACHE[Z.LOW] = build()
        return CACHE[Z.LOW][i].tris
    K.export('aircraft/yak42_' + v, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


if __name__ == '__main__': export('lviv', ((False, 0, 400), (True, 400, 5500))); tex()
