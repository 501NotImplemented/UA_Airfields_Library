"""Ан-140 на стоянці без реєстрацій і написів: aircraft/an140_blue (білий із блакитним кілем і тонкою синьою лінією, як дослідні борти Антонова),
aircraft/an140_red (білий із малиновим кілем, синім низом і малиновою смугою).

Розміри: довжина 22,61 м, розмах 24,51 м, висота 8,23 м, гвинти АВ-140 діаметром 3,6 м по шість лопатей (https://uk.wikipedia.org/wiki/Ан-140).
Обриси зняті з фото Wikimedia Commons «Antonov An-140, Antonov Design Bureau AN1180747» (збоку, масштаб за довжиною 22,6 м),
«Антонов Ан-140 01-03, Киев - Антонов (Гостомель) RP3363» (спереду, масштаб за шириною фюзеляжу), «Antonov An-140 3», «UR-14005 Antonov An.140 Motor-Sich (7724308064)».
Припущення: переріз фюзеляжу 2,8 x 2,8 м з низом на 0,95 м; центроплан 7,2 м з хордою 2,65 м, консолі до хорди 1,25 м з поперечним V 2 градуси;
гондоли діаметром 1,1 м на 3,2 м від осі; стабілізатор 9,0 м з поперечним V 6 градусів; колія основних коліс 2,5 м, база 7,9 м; лопаті у флюгері.
Реєстрацій, написів і логотипів немає, на фюзеляжі за кабіною прапорець України. Осі: x праворуч, y ніс, z вгору; нуль - середина фюзеляжу на землі.
Запуск: python make_an140.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
from airframe import Skin, Van, Wing, blade, sdf, soft
from asset_kit import Kit, Mesh, face, made, moved, turn
from make_aeroclub import common, flag, inner_holes, seat, tyre
from make_stand_equipment import box, pipe

REG = {'fus': (0, 0, 2048, 880), 'wtop': (0, 880, 2048, 260), 'wbot': (0, 1140, 2048, 260), 'fin': (0, 1400, 420, 300), 'stt': (420, 1400, 520, 150), 'stb': (420, 1550, 520, 150),
       'nac': (940, 1400, 1108, 200), 'inner': (940, 1600, 1024, 160), 'panel': (0, 1700, 200, 120), 'seat': (200, 1700, 100, 100), 'rubber': (300, 1700, 64, 64), 'glass': (364, 1700, 64, 64),
       'dark': (428, 1700, 64, 64), 'lred': (492, 1700, 64, 64), 'spin': (556, 1700, 64, 64), 'prop': (620, 1700, 320, 60),
       'steel': (0, 1840, 1024, 40), 'black': (0, 1880, 1024, 40), 'main': (0, 1920, 1024, 40), 'trim': (0, 1960, 1024, 40), 'alu': (1024, 1840, 1024, 40)}
K = Kit('an140_blue', REG, 2048, 2048, ('steel', 'black', 'main', 'trim', 'alu'), 140); K.nml = 'an140'
NOSE = 11.15
# фюзеляж: (y, низ, верх, півширина, радіус знизу, радіус зверху)
BODY = Van([(11.15, 2.00, 2.14, .07, .04, .04), (11.0, 1.66, 2.36, .40, .25, .25), (10.6, 1.33, 2.58, .66, .42, .52), (10.0, 1.12, 2.88, .94, .70, .78), (9.4, 1.00, 3.30, 1.30, 1.05, 1.00),
            (8.9, .97, 3.60, 1.38, 1.22, 1.15), (8.2, .95, 3.75, 1.40, 1.30, 1.28), (7.5, .95, 3.76, 1.40, 1.30, 1.30), (-4.0, .95, 3.76, 1.40, 1.30, 1.30), (-5.5, 1.15, 3.76, 1.32, 1.15, 1.25),
            (-7.0, 1.55, 3.72, 1.10, .85, 1.00), (-8.5, 2.05, 3.60, .75, .55, .65), (-9.5, 2.45, 3.45, .42, .30, .35), (-10.1, 2.72, 3.28, .22, .14, .14)])
WZ = 4.04                                                                                  # середина профілю центроплану
WING = Wing([(0, (0, 1.95, WZ), 2.65, .16, 0), (3.6, (3.6, 1.95, WZ), 2.65, .16, 0), (12.10, (12.10, 1.75, WZ + 8.5 * math.tan(math.radians(2))), 1.28, .12, 0)], 'wtop', 'wbot', (0, 0, 1), .02, .15, .40)
SZ = 3.15
STAB = Wing([(0, (0, -8.30, SZ), 2.35, .12, 0), (4.50, (4.50, -8.30 - 4.5 * math.tan(math.radians(25)), SZ + 4.5 * math.tan(math.radians(6))), .90, .10, 0)], 'stt', 'stb', (0, 0, 1), 0, .14, .40)
FIN = Wing([(0, (0, -6.50, 3.60), 4.10, .12, 0), (4.50, (0, -6.90 - 4.5 * math.tan(math.radians(35)), 7.95), 1.40, .10, 0)], 'fin', 'fin', (1, 0, 0), 0, .25, .45)
DORSAL = Wing([(0, (0, -3.40, 3.66), 3.20, .05, 0), (.70, (0, -6.45, 4.34), .15, .05, 0)], 'fin', 'fin', (1, 0, 0), 0, 0)
NX, NYP, NZ = 3.20, 3.75, 3.30                                                             # гондола: вісь, площина гвинта
NAC = [(.30, 0), (.40, .08), (.48, .40), (.50, 1.0), (.50, 3.4), (.46, 4.4), (.34, 5.3), (.15, 5.8)]
PAL = {'blue': dict(base=(236, 238, 236), belly=None, line=(22, 52, 140), fin=(66, 152, 214), spin=(226, 228, 224), prop=(52, 96, 170)),
       'red': dict(base=(236, 238, 236), belly=(26, 42, 112), line=(150, 26, 78), fin=(150, 26, 78), spin=(226, 228, 224), prop=(44, 44, 46))}
WIN = list(np.round(np.arange(4.85, -3.1, -.76), 2)) + [5.92, -3.75]                     # середини вікон салону
CACHE = {}


def stripe(y): return np.interp(y, [-9.5, -6.0, 9.6, 10.7], [2.95, 2.30, 2.25, 2.20])


def glazing(y, x, z):
    """відстань до межі скління кабіни (усередині від'ємна) з рамами: два лобові шибки й по два бічні вікна (фото AN1180747, «Ан-140 01-03» спереду)"""
    ax = np.abs(x)
    front = np.where((y > 8.95) & (y < 9.72), sdf([(.075, 2.83), (.98, 2.83), (.93, 3.34), (.075, 3.36)], ax, z, .04), 1)
    side = np.minimum(sdf([(8.05, 2.90), (8.42, 2.90), (8.42, 3.33), (8.05, 3.33)], y, z, .06), sdf([(8.50, 2.90), (9.02, 2.90), (8.88, 3.33), (8.50, 3.33)], y, z, .05))
    return np.minimum(front, np.where((ax > 1.04) & (y < 9.1), side, 1))


def tex(v):
    p = PAL[v]; K.name = 'an140_' + v; K.alpha[:] = 255; K.rel[:] = 0; base = p['base']; common(K)
    _, _, w, h = K.reg['glass']; K.cut(K.rgb, 'glass')[:] = np.linspace((205, 215, 224), (160, 172, 184), h)[:, None, :]; K.cut(K.alpha, 'glass')[:] = 40; K.cut(K.gloss, 'glass')[:] = 235; K.fill('inner', (152, 156, 150), 40)
    for k in ('fus', 'wtop', 'wbot', 'stt', 'stb', 'nac'): K.fill(k, base, 150, 0, .004, .008)
    K.fill('fin', p['fin'], 150, 0, .004, .008)
    for k, c, r, q in (('steel', (128, 130, 128), 1.6, 120), ('black', (34, 34, 33), 2.3, 0), ('main', base, 2.2, 0), ('trim', p['fin'], 2.1, 0), ('alu', (176, 178, 178), 2.2, 140)): K.paint(k, c, r, .05, 110, q)
    K.fill('spin', p['spin'], 160); K.fill('prop', p['prop'], 60); S = Skin(K, 'prop'); _, _, w, h = K.reg['prop']; S.area(np.ones((h, 1)) * (np.arange(w) > w * .92), (236, 190, 20), 100)
    # фюзеляж
    S = Skin(K, 'fus'); Y, T, P, L = BODY.grid(K); x, z = P[..., 0], P[..., 2]; ax = np.abs(x); st = stripe(Y); side = ax > .9
    if p['belly']: S.area(soft(st - .22 - z, .008) * (Y < 10.7), p['belly']); S.area(soft(.15 - np.abs(z - st), .004) * (Y < 10.7), p['line'])
    else: S.area(soft(.035 - np.abs(z - st), .004) * (Y < 10.7), p['line'])
    S.area(soft(z - 3.66, .01) * (Y < 7.0) * (Y > -4.0), (220, 222, 220), 130)                # верх під крилом трохи сіріший
    gl = glazing(Y, x, z); S.window(gl, .024, (40, 42, 42))
    cab = np.ones_like(Y)
    for c in WIN: cab = np.minimum(cab, sdf([(c - .13, 2.42), (c + .13, 2.42), (c + .13, 2.78), (c - .13, 2.78)], Y, z, .10))
    S.window(np.where(side, cab, 1), .028, (52, 54, 54)); inner_holes(K)
    for q in ([(5.35, 1.25), (6.48, 1.25), (6.48, 3.10), (5.35, 3.10)], [(-4.18, 1.30), (-3.32, 1.30), (-3.32, 3.08), (-4.18, 3.08)], [(2.60, 2.10), (3.25, 2.10), (3.25, 3.0), (2.60, 3.0)]):
        d = np.where(side, sdf(q, Y, z, .14), 1); S.line(d, .007, .7, 2.6); S.area(soft(.010 - np.abs(d - .012), .003), (150, 154, 156))     # двері й аварійний люк
    S.line(np.where((ax < .5) & (z < 1.3), sdf([(8.0, .9), (10.0, .9), (10.0, 1.4), (8.0, 1.4)], Y, np.abs(x) + .9, .05), 1), .005, .5, 1.8)          # стулки передньої ноги
    for q in np.arange(-9.0, 10.0, .52): S.line(Y - q, .0025, .15, .6, gl > .03); S.rivets(Y - q + .014, L, .03, .0034, .08, gl > .03)
    for q in (1.55, 3.30): S.line(z - q, .004, .3, 1, side & (gl > .03)); S.rivets(z - q - .013, Y, .032, .0034, .12, side & (gl > .03))
    flag(S, 7.95 - Y, z - 2.88, .62, .40)
    S.dirt(np.clip(K.n('fus', 14, 5) * .06 + np.interp(z, [.95, 1.3], [.12, 0]) - .03, 0, .18) * (z < 1.3))
    # крило
    for k in ('wtop', 'wbot'):
        S = Skin(K, k); s, c, _ = WING.grid(K, k); S.line(np.where(s > 1.4, c - .72, 1), .006, .6, 2.5); S.line(c - .14, .004, .35, 1.2)
        for r in (1.4, 4.0, 8.4, 11.7): S.line(s - r, .006, .55, 2, c > .70)
        for r in np.arange(1.0, 12.0, .75): S.line(s - r, .003, .25, .8, c < .70)
        for f in (.06, .35, .74): S.rivets(c - f, s, .035, .0034, .12)
        S.dirt(np.clip(K.n(k, 30, 6) * .06 + (k == 'wbot') * np.clip(.6 - np.abs(s - NX) * .5, 0, .2) * (c > .5) - .02, 0, .22))
    for k in ('stt', 'stb'): S = Skin(K, k); s, c, _ = STAB.grid(K, k); S.line(c - .68, .007, .55, 2.5); [S.line(s - f, .003, .25, .8, c < .68) for f in (1.5, 3.0)]
    S = Skin(K, 'fin'); s, c, _ = FIN.grid(K, 'fin'); S.line(c - .68, .007, .55, 2.5); [S.line(s - f, .004, .3, 1) for f in (1.4, 2.9)]
    S.area(soft(s - 4.38, .01), base)                                                                                                   # білий ковпак кіля
    # гондола: u - уздовж від гвинта, v - навколо
    S = Skin(K, 'nac'); _, _, w, h = K.reg['nac']; sl = np.cumsum([0] + [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(NAC, NAC[1:])]); a = np.interp(np.arange(w)[None] / w * sl[-1], sl, [q[1] for q in NAC]) * np.ones((h, 1)); ar = np.arange(h)[:, None] / h * np.ones((1, w)) * 3.45
    for q in (.90, 1.70, 2.60, 3.50, 4.4): S.line(a - q, .004, .4, 1.4); S.rivets(a - q + .014, ar, .03, .0034, .13)
    for k in range(8): S.line(np.where((a > 1.9) & (a < 2.4), np.abs(ar - .6 - k * .05) - .007, 1), .004, .5, 1.6)
    S.dirt(np.clip(np.clip(a - 4.6, 0, 1) * .25, 0, .25))
    K.save(nml=v == 'blue')


# ================================================================ геометрія
def nacelle(m, s):
    x = s * NX; turn(m, NAC, 'nac', (x, NYP - .05, NZ), (0, -1, 0), 36, 30)
    turn(m, [(0, -.85), (.10, -.80), (.20, -.65), (.28, -.42), (.33, -.18), (.34, 0), (.34, .05)], 'spin', (x, NYP, NZ), (0, -1, 0), 28, 40)
    ST = [(.10, .22, .10, 45), (.18, .36, .07, 38), (.35, .40, .045, 30), (.60, .36, .03, 24), (.82, .31, .02, 20), (.95, .28, .013, 18), (1.0, .16, .006, 18)]
    for k in range(6): blade(m, 1.80, 'prop', ST if not Z.LOW else ST[::2] + [ST[-1]], (x, NYP - .10, NZ), math.pi / 2 + k * math.pi / 3, 8, s)
    box(m, x - .32, x + .32, NYP - .28, NYP - 1.9, NZ - .72, NZ - .22, 'main', .16); box(m, x - .27, x + .27, NYP - .26, NYP - .45, NZ - .66, NZ - .28, 'black', .08)        # повітрозабірник
    pipe(m, [(x + s * .36, NYP - 2.8, NZ + .05), (x + s * .50, NYP - 3.1, NZ + .05), (x + s * .52, NYP - 3.3, NZ + .05)], .10, 'black', 14, bend=.10)             # вихлоп


def gear(m, s):
    turn(m, [(0, 0), (.18, .12), (.34, .50), (.40, 1.0), (.40, 2.6), (.32, 3.3), (.16, 3.75), (0, 3.9)], 'main', (s * .98, 2.95, 1.28), (0, -1, 0), 24, 30)      # обтічник шасі
    y = 1.30
    for wx in (1.02, 1.46): tyre(m, s * wx, y, .40, .40, .26, 'steel', 30)
    pipe(m, [(s * 1.24, y + .1, 1.10), (s * 1.24, y, .40)], .08, 'steel', 14); pipe(m, [(s * .98, y, .40), (s * 1.50, y, .40)], .06, 'steel', 10)
    pipe(m, [(s * 1.24, y - .1, .95), (s * 1.24, y - .9, 1.35)], .045, 'steel', 10)


def interior(m):
    face(m, [(-.98, 9.7, 1.50), (.98, 9.7, 1.50), (.98, -4.6, 1.50), (-.98, -4.6, 1.50)], (0, 0, 1), [Z.uv('dark', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])
    for x in (-.50, .50): m.tris += moved(made(seat, 8.40, 1.52, .50, .75, .26), x).tris
    face(m, [(-.96, 9.12, 2.45), (.96, 9.12, 2.45), (.94, 9.02, 2.82), (-.94, 9.02, 2.82)], (0, 1, .3), [Z.uv('panel', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]); box(m, -.96, .96, 8.92, 9.12, 2.80, 2.86, 'black', .02)
    BODY.cut(m, 7.72, 1, 'dark', uvf=lambda p: Z.uv('dark', .5, .5), scale=.97)                                                        # перегородка кабіни
    if not Z.LOW:
        for x in (-.50, .50): pipe(m, [(x, 8.85, 1.52), (x, 8.90, 2.00)], .016, 'black', 8)
        box(m, -.12, .12, 9.05, 8.45, 1.50, 1.95, 'black', .02)
        for yy in np.arange(7.4, -3.6, -.80):
            for x0 in (-.95, -.50, .10, .55): box(m, x0, x0 + .40, yy, yy - .45, 1.50, 1.92, 'dark', .02); box(m, x0, x0 + .40, yy - .40, yy - .48, 1.50, 2.45, 'seat', .02)


def build():
    lo = Z.LOW; m, g = Mesh(), Mesh()
    ys = sorted({11.15, 11.13, 11.1, 11.05, 11.0, 10.95, 10.9, 10.85, 10.75, 10.6, 10.5, 10.3, 10.15, 10.0, 9.8, 9.6, 9.4, 9.3, 9.15, 9.0, 8.9, 8.75, 8.6, 8.46, 8.3, 8.15, 8.0, 7.75, 7.5} | set(np.round(np.arange(7.0, -4.01, -.5), 2)) | {-4.5, -5.0, -5.5, -6.0, -6.5, -7.0, -7.5, -8.0, -8.5, -9.0, -9.5, -9.8, -10.1})
    ys = sorted(set(ys[::3]) | {ys[-1], ys[0]}) if lo else ys; ts = np.linspace(0, 1, 15 if lo else 49)
    BODY.mesh(m, ys, ts); yi = [y for y in ys if -4.6 <= y <= 9.7]; BODY.mesh(m, yi, ts, inset=.04, flip=True, uvf=lambda y, t: Z.uv('inner', (y - BODY.y0) / (BODY.y1 - BODY.y0), t))
    for y, n in ((yi[0], 1), (yi[-1], -1)): BODY.cut(m, y, n, 'dark', uvf=lambda p: Z.uv('dark', .5, .5), scale=.97)
    BODY.cut(m, BODY.y0, -1, 'main', uvf=lambda p: Z.uv('main', .5, .5)); BODY.cut(m, BODY.y1, 1, 'main', uvf=lambda p: Z.uv('main', .5, .5))
    f = lambda y, t: Z.uv('glass', .5, .5); tg = ts[ts > .35]; BODY.mesh(g, yi, tg, inset=.012, flip=True, uvf=f); BODY.mesh(g, yi, tg, inset=.011, uvf=f)
    WING.mesh(m, 14); STAB.mesh(m, 10); FIN.mesh(m, 12, sides=(1,)); DORSAL.mesh(m, 6, sides=(1,)); interior(m)
    for s in (-1, 1): nacelle(m, s); gear(m, s)
    y, r = 9.15, .30                                                                                                                   # передня нога
    for wx in (-.17, .17): tyre(m, wx, y, r, r, .17, 'steel', 26)
    pipe(m, [(0, y + .1, 1.05), (0, y, .30)], .07, 'steel', 12); pipe(m, [(-.26, y, .30), (.26, y, .30)], .045, 'steel', 10); pipe(m, [(0, y - .05, .80), (0, y - .80, 1.00)], .04, 'steel', 10)
    if not lo:
        pipe(m, [(-.92, 10.2, 2.0), (-.96, 10.45, 2.0)], .014, 'steel', 6); pipe(m, [(.92, 10.2, 2.0), (.96, 10.45, 2.0)], .014, 'steel', 6)              # ПВД
        pipe(m, [(0, 6.0, 3.75), (0, 6.1, 4.05)], .01, 'black', 6); pipe(m, [(0, -3.0, 3.75), (0, -3.1, 4.0)], .01, 'black', 6); pipe(m, [(0, 1.0, .96), (0, 1.0, .78)], .01, 'black', 6)
        pipe(m, [(0, -2.0, 3.74), (0, -2.0, 3.82)], .03, 'steel', 8); turn(m, [(0, 0), (.06, 0), (.06, .06), (0, .11)], 'lred', (0, -2.0, 3.82), (0, 0, 1), 12)          # проблисковий
    return m, g


def export(v, lods):
    def get(i):
        if Z.LOW not in CACHE: CACHE[Z.LOW] = build()
        return CACHE[Z.LOW][i].tris
    K.export('aircraft/an140_' + v, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


if __name__ == '__main__':
    L = ((False, 0, 300), (True, 300, 5000))
    for v in ('blue', 'red'): tex(v); export(v, L)
