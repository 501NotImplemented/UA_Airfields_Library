"""Вертоліт Ка-26 на стоянці: aircraft/ka26_blue (синьо-білий, пасажирська кабіна), ka26_red (білий з червоним), ka26_agro (жовтий, замість кабіни бункер і штанга обприскувача).

Розміри: довжина фюзеляжу 7,75 м, висота 4,05 м, діаметр гвинтів 13 м (співвісні, по три лопаті) - https://uk.wikipedia.org/wiki/Ка-26.
Обриси й розташування агрегатів зняті з фото Wikimedia Commons «Камов Ка-26 7605614, Аксай RP37748» (збоку, масштаб за висотою 4,05 м),
«... 7706006, Минск - Боровая RP16088 / RP16090» (збоку і ззаду), «... 6900803, Монино RP5323» (спереду), «Камов Ка-26 (HA-MRS)» (обприскування).
Припущення: стабілізатор на 0,26 м вище осі гондол (балки злегка піднімаються); кабіна 1,24 x 1,87 м, низ 0,60 м над землею; гондоли діаметром 0,94 м на висоті 2,3 м і 1,05 м від осі; колія основних коліс 2,24 м,
передніх 0,90 м; кілі 0,88 x 1,45 м на 1,75 м від осі; між гвинтами 1,10 м; статичний провис лопатей 6 і 3 градуси.
Бункер агроваріанта (1,1 x 1,65 м) і штанга на 11 м - за описом, без креслення. Реєстрацій, написів і знаків СРСР немає, на кілях прапорець України.
Осі: x праворуч, y ніс, z вгору; вісь гвинтів у нулі. Запуск: python make_ka26.py [тека виводу]"""
import math
import sys

import numpy as np

import make_skp11 as Z
from airframe import Skin, Van, Wing, blade, sdf, soft
from asset_kit import Kit, Mesh, face, made, moved, sheet, turn
from make_aeroclub import beads, common, flag, inner_holes, seat, tyre
from make_stand_equipment import box, pipe

NOSE = 2.45; DN = lambda d: NOSE - d                                                     # d - відстань від носа
REG = {'fus': (0, 0, 2048, 880), 'inner': (0, 880, 1024, 240), 'nac': (1024, 880, 1024, 320), 'fin': (0, 1120, 400, 400), 'stt': (400, 1120, 624, 200), 'stb': (400, 1320, 624, 200),
       'fair': (1024, 1200, 1024, 240), 'blade': (0, 1536, 2048, 64), 'rear': (0, 1600, 360, 360), 'fan': (360, 1600, 256, 256), 'hopper': (616, 1600, 512, 256),
       'panel': (1128, 1600, 200, 120), 'seat': (1328, 1600, 100, 100), 'rubber': (1428, 1600, 64, 64), 'glass': (1492, 1600, 64, 64), 'dark': (1556, 1600, 64, 64), 'lred': (1620, 1600, 64, 64),
       'hub': (1684, 1600, 128, 128), 'spin': (1428, 1664, 64, 64), 'tank': (1812, 1600, 236, 128), 'steel': (360, 1856, 1024, 48), 'black': (360, 1904, 1024, 48), 'main': (360, 1952, 1024, 48), 'trim': (360, 2000, 1024, 48), 'alu': (1384, 1856, 664, 48)}
K = Kit('ka26_blue', REG, 2048, 2048, ('steel', 'black', 'main', 'trim', 'alu'), 26); K.nml = 'ka26'
# кабіна: (y, низ, верх, півширина, радіус знизу, радіус зверху)
BODY = Van([(DN(d), *q) for d, *q in ((0, 1.12, 1.30, .04, .02, .02), (.06, .98, 1.55, .22, .10, .12), (.18, .86, 1.85, .38, .17, .22), (.38, .76, 2.10, .50, .20, .32), (.65, .68, 2.30, .58, .18, .36),
                                      (1.0, .63, 2.42, .615, .14, .32), (1.5, .60, 2.46, .62, .12, .26), (2.4, .60, 2.47, .62, .12, .22), (3.4, .60, 2.46, .62, .12, .22), (3.82, .62, 2.44, .61, .12, .22))])
FAIR = Van([(1.05, 2.40, 2.46, .20, .02, .05), (.80, 2.40, 2.66, .38, .02, .15), (.20, 2.40, 2.74, .45, .02, .18), (-1.40, 2.40, 2.72, .45, .02, .18), (-1.90, 2.30, 2.62, .36, .03, .14), (-2.15, 2.38, 2.50, .12, .03, .04)], 'fair')
NX, NY, NZ = 1.05, -.30, 2.30                                                             # передній край гондоли
NAC = [(.34, 0), (.42, .02), (.455, .10), (.47, .30), (.47, 1.05), (.44, 1.35), (.34, 1.58), (.20, 1.72), (.14, 1.75)]
FY, FC, FZ0, FX, SZ = -4.40, .96, 1.45, 1.75, 2.56                                                   # кіль: передня кромка, хорда, низ, відстань від осі
FIN = Wing([(0, (FX, FY - .20, FZ0 - .05), .45, .05, 0), (.08, (FX, FY - .05, FZ0 + .01), .80, .08, 0), (.18, (FX, FY, FZ0 + .11), FC, .09, 0), (1.32, (FX, FY, FZ0 + 1.25), FC, .09, 0)], 'fin', 'fin', (1, 0, 0), 0, .22, .55)
STAB = Wing([(0, (0, FY - .02, SZ), .82, .15, 0), (FX - .02, (FX - .02, FY - .02, SZ), .82, .15, 0)], 'stt', 'stb', (0, 0, 1), 0, 0)
ZL, ZU = 2.86, 3.96                                                                       # нижній і верхній гвинти
PAL = {'blue': dict(main=(18, 66, 152), trim=(232, 234, 230), nac=(226, 228, 224), spin=(70, 150, 205)), 'red': dict(main=(232, 232, 226), trim=(178, 30, 26), nac=(228, 228, 222), spin=(226, 226, 220)), 'agro': dict(main=(234, 176, 22), trim=(232, 232, 226), nac=(228, 228, 222), spin=(226, 226, 220))}
CACHE = {}


# ================================================================ текстура
def glazing(dn, x, z):
    """відстань до межі скління носа (усередині від'ємна) з рамами"""
    d = np.maximum(dn - np.interp(z, [.85, 1.2, 2.0, 2.45], [.36, .75, 1.25, 1.36]), .96 - z)
    d = np.maximum(d, np.where(dn < 1.15, .022 - np.abs(x), -1))                            # середня стійка
    d = np.maximum(d, np.where(dn < .9, .02 - np.abs(z - 1.16), -1))                        # нижня рама над підборідним склом
    d = np.maximum(d, np.where(dn < 1.25, .016 - np.abs(z - 2.18), -1))                   # верхня рама під дахом
    return np.maximum(d, np.where(np.abs(x) > .3, .018 - np.abs(dn - np.interp(z, [1.2, 2.4], [.80, 1.0])), -1))   # бічна стійка


def tex(v):
    p = PAL[v]; K.name = 'ka26_' + v; K.alpha[:] = 255; K.rel[:] = 0; main, trim = p['main'], p['trim']; common(K)
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((205, 215, 224), (160, 172, 184), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 36; K.cut(K.gloss, 'glass')[:] = 235; K.fill('inner', (150, 154, 148), 40)
    for k in ('fus', 'fin', 'stt', 'stb', 'fair', 'tank', 'hopper'): K.fill(k, main, 150, 0, .010, .03)
    for k, c, r, q in (('steel', (120, 122, 120), 1.6, 120), ('black', (34, 34, 33), 2.3, 0), ('main', main, 2.1, 0), ('trim', trim, 2.1, 0), ('alu', (172, 174, 174), 2.2, 140)): K.paint(k, c, r, .06, 110, q)
    K.fill('hub', (96, 98, 96), 110, 120); K.fill('spin', p['spin'], 170, 0, .004, .01); K.fill('blade', (84, 92, 102), 70, 30); S = Skin(K, 'blade'); _, _, w, h = K.reg['blade']; u = np.ones((h, 1)) * (np.arange(w)[None] / w)
    S.area((u > .92) & (u < .96), (220, 30, 24), 120); S.area(u > .96, (236, 236, 230), 120); S.line(np.ones((h, 1)) * 0 + (np.arange(h)[:, None] / h - .28) * .25, .003, .3, 1)
    for f in np.linspace(.12, .9, 14): S.line(u - f, .0015, .2, .6)
    # фюзеляж
    S = Skin(K, 'fus'); Y, T, P, L = BODY.grid(K); dn = NOSE - Y; x, z = np.abs(P[..., 0]), P[..., 2]
    if v == 'red': S.area(soft(.98 - z, .01), trim); S.area(soft(.05 - np.abs(z - 1.50), .006) * (dn > 1.25), trim); S.area(soft(.012 - np.abs(z - 1.42), .004) * (dn > 1.25), (20, 60, 150))
    else:
        S.area(soft(z - 2.08, .01), trim if v == 'blue' else (232, 232, 226)); S.area(soft(.025 - np.abs(z - 1.02), .005) * (dn > .5), (232, 232, 226))
    gl = glazing(dn, x, z); S.window(gl, .022, (42, 44, 44))
    side = x > .45; w_door = np.where(side, sdf([(1.42, 1.35), (1.98, 1.35), (1.98, 2.05), (1.42, 2.05)], dn, z, .06), 1); w_cab = np.where(side, np.minimum(sdf([(2.98, 1.53), (3.28, 1.53), (3.28, 1.85), (2.98, 1.85)], dn, z, .05), sdf([(3.42, 1.53), (3.70, 1.53), (3.70, 1.85), (3.42, 1.85)], dn, z, .05)), 1)
    for d_ in (w_door, w_cab): S.window(d_, .024, (40, 42, 42))
    for q in ([(1.30, .70), (2.02, .70), (2.02, 2.30), (1.38, 2.30)], [(2.08, .68), (2.80, .68), (2.80, 2.28), (2.08, 2.28)]): S.line(np.where(side, sdf(q, dn, z, .05), 1), .005, .5, 2)   # двері кабіни й вантажні
    for q in (1.0, 2.05, 2.83, 3.30): S.line(dn - q, .004, .35, 1.2, gl > .03); S.rivets(dn - q + .015, L, .03, .0034, .14, gl > .03)
    for q in (.88, 1.88, 2.25): S.line(z - q, .004, .3, 1, (gl > .03) & side); S.rivets(z - q - .014, dn, .032, .0034, .13, (gl > .03) & side)
    inner_holes(K)
    S.line(np.where(side, sdf([(2.25, 2.10), (2.55, 2.10), (2.55, 2.20), (2.25, 2.20)], dn, z, .01), 1), .004, .5, 1.5)   # ручка вантажних дверей
    for zz in (.78, .98): S.area(np.where(side, soft(.05 - np.hypot((dn - 2.4) * .9, z - zz), .004), 0), (44, 44, 42), 40); S.rel[np.where(side, np.hypot((dn - 2.4) * .9, z - zz), 9) < .05] -= 1.5   # підніжки
    S.dirt(np.clip(K.n('fus', 14, 5) * .18 + np.interp(z, [.6, 1.0], [.22, 0]) - .08, 0, .35) * (z < 1.05)); S.dirt(np.clip(K.n('fus', 50, 3) * .2 - .1, 0, .08) * (z > 2.2))
    # обтічник редуктора
    S = Skin(K, 'fair'); K.fill('fair', p['nac'], 140); Y, T, P, L = FAIR.grid(K, 'fair'); z = P[..., 2]
    for q in (.55, -.35, -1.45): S.line(Y - q, .004, .4, 1.5); S.rivets(Y - q - .014, L, .03, .0034, .14)
    for k in range(10): S.line(np.where(np.abs(P[..., 0]) > .25, np.hypot(Y + .7 - k * .07, 0) - .012, 1), .005, .35, 1.6)   # жалюзі
    S.dirt(np.clip(K.n('fair', 20, 6) * .2 + (z < 2.45) * .25 - .1, 0, .35))
    # гондола: u - уздовж профілю від передньої кромки, v - навколо
    K.fill('nac', p['nac'], 150, 0, .01, .03); S = Skin(K, 'nac'); _, _, w, h = K.reg['nac']; s = np.cumsum([0] + [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(NAC, NAC[1:])]); a = np.interp(np.arange(w)[None] / w * s[-1], s, [q[1] for q in NAC]) * np.ones((h, 1)); ar = (np.arange(h)[:, None] / h) * np.ones((1, w)) * 2.95
    S.area(soft(.30 - a, .004), (52, 54, 56) if v != 'red' else trim, 70); beads(S, ar, .065, .010, .14, a < .30)                  # ребриста кромка
    if v == 'blue': S.area(soft(a - 1.12, .01), main)
    elif v == 'agro': S.area(soft(.06 - np.abs(a - .55), .005), main)
    for q in (.45, .80, 1.05, 1.35): S.line(a - q, .004, .4, 1.4); S.rivets(a - q + .015, ar, .03, .0034, .14)
    for k in range(7): S.line(np.where((a > .55) & (a < .95), np.abs(ar - 2.1 - k * .035) - .006, 1), .004, .55, 1.6)   # жалюзі капота
    S.area(soft(a - 1.6, .01), (58, 54, 48), 30); S.dirt(np.clip(K.n('nac', 40, 6) * .2 + np.clip(a - 1.3, 0, 1) * .5 - .1, 0, .45) * (np.abs(ar - 2.2) < .9))
    # вентилятор
    K.fill('fan', (40, 42, 44), 60, 60); S = Skin(K, 'fan'); _, _, w, h = K.reg['fan']; yy, xx = np.mgrid[0:h, 0:w]; r = np.hypot(xx - w / 2, yy - h / 2) / (w / 2) * .345; ang = np.arctan2(yy - h / 2, xx - w / 2)
    S.area(soft(np.abs(np.sin(ang * 13)) * r - .03, .004) * (r > .18), (96, 100, 102), 90, 80); S.line(r - .30, .004, .4, 1.5); S.area(soft(.17 - r, .004), trim if v != 'red' else (30, 90, 170), 120)
    # кілі й стабілізатор
    for k in ('fin', 'stt', 'stb'):
        S = Skin(K, k); wg = FIN if k == 'fin' else STAB; s, c, _ = wg.grid(K, k); ch = wg.ch(s); q = c * ch; S.line(q - .66 * ch, .008, .55, 2.5); S.line(q - .22 * ch, .004, .3, 1)
        for f in ((.45, 1.0) if k == 'fin' else (.6, 1.2)): S.line(s - f, .004, .3, 1, c > .2)
        if k == 'fin':
            if v == 'blue': S.area(soft(.04 - np.abs(s - .38), .005) * soft(q - .05, .005), (236, 236, 230))
            if v == 'red': S.area(soft(.62 * ch - q, .006), trim)
            S.area(soft(.012 - np.maximum(np.abs(q - .29) - .15, np.abs(s - 1.05) - .10), .003), (240, 240, 236)); flag(S, q - .14, s - .95, .30, .20)
        S.dirt(np.clip(K.n(k, 14, 10) * .1 - .03, 0, .12))
    # паливні баки, бункер, задня стінка
    S = Skin(K, 'tank'); _, _, w, h = K.reg['tank']; uu = np.arange(w)[None] / w * np.ones((h, 1)); S.line(uu - .12, .004, .5, 2); S.line(uu - .88, .004, .5, 2); S.area(soft(.012 - np.abs(np.arange(h)[:, None] / h - .25), .003) * np.ones((1, w)), (60, 60, 58), 60)
    S = Skin(K, 'hopper'); _, _, w, h = K.reg['hopper']; yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]; mx, my = xx * 3.3, yy * 1.6
    for q in (.82, 1.65, 2.48): S.line(mx - q, .005, .45, 1.5); S.rivets(mx - q + .02, my, .04, .004, .14)
    S.line(my - .12, .006, .5, 2); S.area(soft(.10 - np.abs(my - 1.45), .005), (40, 40, 38), 60); S.dirt(np.clip(yy * .5 - .15 + K.n('hopper', 20) * .05, 0, .35))
    K.fill('rear', main, 150); S = Skin(K, 'rear'); yy, xx = np.mgrid[0:360, 0:360] / 360.; rx, rz = (xx - .5) * 1.30, (1 - yy) * 1.90 + .58
    for sx in (-1, 1): S.window(sdf([(sx * .06, 1.55), (sx * .52, 1.55), (sx * .52, 2.12), (sx * .06, 2.12)], rx, rz, .05), .024)
    S.line(np.abs(rx) - .002, .004, .55, 2); S.line(sdf([(-.58, .70), (.58, .70), (.58, 2.30), (-.58, 2.30)], rx, rz, .05), .005, .5, 2)
    if v == 'red': S.area(soft(.98 - rz, .01), trim)
    elif v == 'blue': S.area(soft(rz - 2.08, .01), trim)
    S.dirt(np.clip(K.n('rear', 20, 6) * .2 + np.interp(rz, [.6, .9], [.22, 0]) - .06, 0, .4))
    K.save(nml=v == 'blue')


# ================================================================ геометрія
def nacelle(m, s):
    x = s * NX; at = (x, NY, NZ); turn(m, NAC, 'nac', at, (0, -1, 0), 36, 30)
    Z.cap(m, [np.array([x + .345 * math.cos(a), NY - .05, NZ + .345 * math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 12 if Z.LOW else 32, endpoint=False)], (0, 1, 0), lambda p, n, c: Z.uv('fan', .5 + (p[0] - x) / .70, .5 + (p[2] - NZ) / .70))
    turn(m, [(0, -.20), (.09, -.17), (.15, -.10), (.175, -.02), (.175, .05)], 'spin', (x, NY - .05, NZ), (0, -1, 0), 24, 40)
    turn(m, [(.14, 1.75), (.12, 1.82), (.05, 1.90), (0, 1.91)], 'black', (x, NY, NZ), (0, -1, 0), 16, 40)                                   # конус вихлопу
    Z.cap(m, [np.array([x + .14 * math.cos(a), NY - 1.75, NZ + .14 * math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 8 if Z.LOW else 18, endpoint=False)], (0, -1, 0), lambda p, n, c: Z.uv('dark', .5, .5))
    pipe(m, [(s * (NX - .22), NY - 1.30, NZ - .40), (s * (NX - .26), NY - 1.62, NZ - .46), (s * (NX - .26), NY - 1.82, NZ - .46)], .055, 'black', 12, bend=.08)   # вихлоп
    box(m, s * .44, s * .66, NY - .25, NY - 1.25, NZ - .10, NZ + .14, 'main', .03)                                    # пілон до обтічника
    pipe(m, [(s * NX, NY - 1.60, NZ + .05), (s * (FX - .02), FY - .05, SZ)], 0, 'main', flat_=(.075, .10), bend=.0)     # балка


def nose_post(m):
    """об'ємна середня стійка скління: по осі симетрії від даху через ніс до підборіддя"""
    P = [BODY.pos(DN(d), 1.) for d in (1.15, .9, .6, .38, .18, .06)] + [BODY.pos(DN(d), 0.) for d in (.06, .18, .30)]
    pipe(m, [tuple(np.asarray(p) + n * .012) for p, n in zip(P, [BODY.nrm(np.array(q[1]), np.array(1. if i < 6 else 0.)) for i, q in enumerate(P)])], .022, 'black', 8, bend=.04)


def gear(m, s):
    wx, wy, wz = s * 1.12, -1.55, .31; tyre(m, wx, wy, wz, .31, .17, 'steel'); A = (s * 1.08, -1.48, NZ - .44)
    pipe(m, [A, (s * 1.08, -1.50, .95)], .065, 'steel', 14); pipe(m, [(s * 1.08, -1.50, .98), (s * 1.08, -1.53, .45)], .045, 'alu', 14); pipe(m, [(s * 1.08, -1.53, .47), (s * 1.08, wy, wz), (wx + s * .08, wy, wz)], .035, 'steel', 10, bend=.06)
    for c in ((s * .56, -.55, .66), (s * .56, -1.30, .64)): pipe(m, [(s * 1.06, -1.50, .62), c], .032, 'steel', 10)
    pipe(m, [(s * 1.06, -1.48, 1.30), (s * .60, -1.05, 1.10)], .028, 'steel', 10)
    nx, ny = s * .45, 1.92; tyre(m, nx, ny - .06, .17, .17, .10, 'steel', 22); pipe(m, [(s * .38, 2.00, .66), (s * .42, ny, .40), (nx, ny, .30)], .035, 'steel', 12, bend=.05)
    box(m, nx - .07, nx + .07, ny - .10, ny + .02, .17, .33, 'steel', .01); pipe(m, [(nx, ny, .42), (s * .14, 1.35, .62)], .026, 'steel', 10); pipe(m, [(nx, ny, .40), (s * .60, 1.30, .66)], .026, 'steel', 10)


def fuel_tank(m, s):
    x, y0, z = s * .83, -.05, .98; turn(m, [(0, 0), (.12, .03), (.19, .10), (.21, .21), (.21, 1.25), (.19, 1.36), (.12, 1.43), (0, 1.46)], 'tank', (x, y0, z), (0, -1, 0), 24, 40)
    for y in (-.32, -1.20):
        pipe(m, [(x - s * .10, y, z + .19), (s * .60, y, z + .28)], .02, 'steel', 8); pipe(m, [(x - s * .10, y, z - .19), (s * .60, y, z - .30)], .02, 'steel', 8)
        if not Z.LOW: turn(m, [(.218, -.02), (.222, -.015), (.222, .015), (.218, .02)], 'black', (x, y, z), (0, 1, 0), 24, 30)       # хомут


def rotor(m):
    pipe(m, [(0, 0, 2.70), (0, 0, 4.06)], .075, 'steel', 16); turn(m, [(.10, 0), (.26, .01), (.26, .05), (.10, .07)], 'hub', (0, 0, 2.72), (0, 0, 1), 28, 40)
    for zz in (ZL, ZU):
        turn(m, [(0, -.09), (.15, -.09), (.22, -.05), (.22, .05), (.15, .09), (0, .10)], 'hub', (0, 0, zz), (0, 0, 1), 24, 40)
        for k in range(3):
            a = (math.pi / 2 if zz == ZL else math.pi / 6) + k * 2 * math.pi / 3; e = np.array([math.cos(a), math.sin(a), 0])
            pipe(m, [tuple(e * .15 + (0, 0, zz)), tuple(e * .55 + (0, 0, zz))], .055, 'black', 12, bend=.0)
            if not Z.LOW: pipe(m, [tuple(e * .30 + (0, 0, zz - .02)), tuple(e * .26 + (0, 0, 2.79 if zz == ZL else zz - .30))], .012, 'steel', 6)
    turn(m, [(.08, 0), (.17, .01), (.17, .04), (.08, .05)], 'hub', (0, 0, ZU - .34), (0, 0, 1), 24, 40)              # верхній автомат перекосу
    turn(m, [(0, 0), (.09, 0), (.07, .08), (0, .10)], 'hub', (0, 0, 4.06), (0, 0, 1), 16, 40)
    ST = [(.08, .19, .05, 4), (.10, .25, .028, 4), (.3, .25, .026, 3), (.6, .25, .024, 2), (.9, .25, .022, 1), (.985, .24, .02, 1), (1.0, .16, .012, 1)]
    one = made(blade, 6.5, 'blade', ST if not Z.LOW else ST[::2] + [ST[-1]], (0, 0, 0), 0); one = moved(one, pitch=math.pi / 2)
    for zz, droop, a0 in ((ZL, 6, math.pi / 2), (ZU, 3, math.pi / 6)):
        for k in range(3): m.tris += moved(one, 0, 0, zz, a0 + k * 2 * math.pi / 3, math.radians(droop)).tris


def interior(m, cabin):
    face(m, [(-.56, DN(.55), .74), (.56, DN(.55), .74), (.56, DN(3.70 if cabin else 2.0), .74), (-.56, DN(3.70 if cabin else 2.0), .74)], (0, 0, 1), [Z.uv('dark', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    for x in (-.28, .28): m.tris += moved(made(seat, DN(1.75), .76, .46, .70, .22), x).tris
    face(m, [(-.50, DN(.78), 1.22), (.50, DN(.78), 1.22), (.48, DN(.92), 1.58), (-.48, DN(.92), 1.58)], (0, 1, .4), [Z.uv('panel', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]); box(m, -.50, .50, DN(.95), DN(.80), 1.56, 1.62, 'black', .02)
    if not Z.LOW:
        for x in (-.28, .28): pipe(m, [(x, DN(1.35), .76), (x, DN(1.30), 1.25)], .015, 'black', 8); pipe(m, [(x - .2, DN(1.55), .78), (x - .2, DN(1.50), 1.08)], .012, 'black', 6)
        box(m, -.08, .08, DN(1.45), DN(1.0), .74, 1.05, 'black', .02)
    if cabin:
        for s in (-1, 1): box(m, s * .58, s * .36, DN(3.60), DN(2.20), .74, 1.15, 'dark', .02)


def build(v):
    cabin = v != 'agro'; lo = Z.LOW; m, g = Mesh(), Mesh(); yend = DN(3.82) if cabin else DN(2.05)
    ds = [0, .01, .03, .06, .10, .18, .28, .38, .5, .65, .8, 1.0, 1.15, 1.3, 1.42, 1.5, 1.7, 1.98, 2.05, 2.2, 2.5, 2.8, 2.86, 3.2, 3.5, 3.82]
    ys = sorted({DN(d) for d in ds if DN(d) >= yend - 1e-6} | {yend}); ys = sorted(set(ys[::3]) | {ys[-1], ys[0]}) if lo else ys; ts = np.linspace(0, 1, 13 if lo else 41)
    BODY.mesh(m, ys, ts); BODY.mesh(m, ys, ts, inset=.03, flip=True, uvf=lambda y, t: Z.uv('inner', (y - BODY.y0) / (BODY.y1 - BODY.y0), t))
    f = lambda y, t: Z.uv('glass', .5, .5); tg = ts[ts > .12]; BODY.mesh(g, ys, tg, inset=.010, flip=True, uvf=f); BODY.mesh(g, ys, tg, inset=.009, uvf=f)
    if cabin:
        rv = lambda p: Z.uv('rear', .5 + p[0] / 1.30, (p[2] - .58) / 1.90); BODY.cut(m, yend, -1, 'rear', uvf=rv); BODY.cut(m, yend + .03, 1, 'inner', uvf=lambda p: Z.uv('dark', .5, .5), scale=.96)
        BODY.cut(g, yend + .008, -1, 'glass', uvf=lambda p: Z.uv('glass', .5, .5), scale=.99); BODY.cut(g, yend + .009, 1, 'glass', uvf=lambda p: Z.uv('glass', .5, .5), scale=.99)
    else: BODY.cut(m, yend, -1, 'main', uvf=lambda p: Z.uv('main', .5, .5)); BODY.cut(m, yend + .03, 1, 'inner', uvf=lambda p: Z.uv('dark', .5, .5), scale=.96)
    nose_post(m)
    FAIR.mesh(m, np.linspace(FAIR.y0, FAIR.y1, 8 if lo else 22), np.linspace(0, 1, 9 if lo else 25)); FAIR.cut(m, FAIR.y1, 1, 'fair', uvf=lambda p: Z.uv('fair', .99, .5)); FAIR.cut(m, FAIR.y0, -1, 'fair', uvf=lambda p: Z.uv('fair', .01, .5))
    FIN.mesh(m, 10); STAB.mesh(m, 10); interior(m, cabin); rotor(m)
    for s in (-1, 1): nacelle(m, s); gear(m, s)
    for s in (-1, 1): fuel_tank(m, s)
    if not cabin:
        box(m, -.60, .60, .45, -1.40, .58, .72, 'black', .02)
        H = Van([(.35, 1.00, 2.20, .55, .10, .14), (-1.30, 1.00, 2.20, .55, .10, .14)], 'hopper'); H.mesh(m, np.linspace(-1.30, .35, 4 if lo else 10), np.linspace(0, 1, 9 if lo else 21)); H.cut(m, .35, 1, 'hopper', uvf=lambda p: Z.uv('hopper', .1, .5)); H.cut(m, -1.30, -1, 'hopper', uvf=lambda p: Z.uv('hopper', .9, .5))
        face(m, [(-.55, .30, 1.0), (.55, .30, 1.0), (.25, -.30, .74), (-.25, -.30, .74)], (0, .4, -1), [Z.uv('hopper', *u) for u in ((0, .1), (1, .1), (1, 0), (0, 0))]); face(m, [(-.25, -.70, .74), (.25, -.70, .74), (.55, -1.25, 1.0), (-.55, -1.25, 1.0)], (0, -.4, -1), [Z.uv('hopper', *u) for u in ((0, 0), (1, 0), (1, .1), (0, .1))])
        for s in (-1, 1): face(m, [(s * .55, .30, 1.0), (s * .55, -1.25, 1.0), (s * .25, -.70, .74), (s * .25, -.30, .74)], (s, 0, -1), [Z.uv('hopper', *u) for u in ((0, .1), (1, .1), (.7, 0), (.3, 0))])
        turn(m, [(0, 2.20), (.28, 2.20), (.28, 2.30), (0, 2.31)], 'steel', (0, -.30, 0), (0, 0, 1), 20, 40)                                    # горловина
        pipe(m, [(0, -.50, .74), (0, -.55, .62), (0, -1.20, .62), (0, -1.25, .98)], .045, 'black', 10, bend=.08)
        pipe(m, [(-5.6, -1.25, .98), (5.6, -1.25, .98)], .032, 'alu', 10)
        for s in (-1, 1):
            pipe(m, [(s * 2.6, -1.25, .98), (s * (NX - .1), -1.40, NZ - .42)], .018, 'alu', 8); pipe(m, [(s * 2.6, -1.25, .98), (s * .60, -1.25, .70)], .022, 'alu', 8); pipe(m, [(s * 5.4, -1.25, .98), (s * 1.08, -1.48, 1.50)], .008, 'steel', 4, caps=False)
            if not lo:
                for k in range(1, 22): x = s * (.30 + k * .25); pipe(m, [(x, -1.25, .96), (x, -1.25, .90)], .010, 'black', 6)
    pipe(m, [(0, -2.0, 2.66), (0, -2.0, 2.74)], .02, 'steel', 8); turn(m, [(0, 0), (.05, 0), (.05, .06), (0, .10)], 'lred', (0, -2.0, 2.74), (0, 0, 1), 12)          # проблисковий вогонь
    if not lo: pipe(m, [(.35, DN(.25), 1.55), (.55, DN(-.30), 1.55)], .012, 'steel', 6); pipe(m, [(0, .9, 2.46), (0, 1.0, 2.75)], .006, 'black', 6)                 # приймач тиску, антена
    return m, g


def export(v, tv, lods):
    def get(i):
        k = v, Z.LOW
        if k not in CACHE: CACHE[k] = build(v)
        return CACHE[k][i].tris
    K.name = 'ka26_' + tv; K.export('aircraft/ka26_' + v, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


if __name__ == '__main__':
    L = ((False, 0, 200), (True, 200, 3000))
    for v in ('blue', 'red', 'agro'): tex(v); export(v, v, L)
