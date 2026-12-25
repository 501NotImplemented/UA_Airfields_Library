"""Ангар ТЕЧ (технічно-експлуатаційної частини) полку: високий зал із пласким дахом, розсувні ворота в торці, двоповерхова прибудова вздовж борту, димар.

Зразок - фото покинутих ангарів ТЕЧ на Wikimedia Commons: «ТЭЧ 1998.jpg» (656 ІАП) і «Лоцики, бывший военный ангар ТЭЧ - panoramio.jpg»; лише для перегляду,
у текстури нічого не йде. Креслень і розмірів не знайдено, тому все прийнято для полку винищувачів: зал 30 x 36 м, висота 11,3 м по парапету,
ворота 24 x 8,6 м із чотирьох стулок на двох коліях, балка воріт виходить за стіни на 3,6 м на стійці; прибудова 9 x 36 м, 7,7 м; стіни з силікатної цегли.
Вікна намальовані в текстурі (без прорізів), у зал видно лише крізь ворота. Без написів і символіки.
buildings/tech_hangar_closed - ворота зачинені; tech_hangar_open - відчинені; tech_hangar_abandoned - покинутий: брудні стіни, биті шибки, іржаві ворота відчинені наполовину.
Осі: x схід, y північ, z вгору; початок координат на підлозі посередині залу; при курсі 0 ворота на південь, прибудова на сході. Запуск: python make_tech_hangar.py [тека виводу]"""
import math

import numpy as np

import make_aa8 as E
import make_skp11 as Z
from asset_kit import Kit
from make_stand_equipment import box, pipe

V = np.array
PPM = 24                                                                                     # пікселів на метр на фасадах
HX, HY, HZ, RZ = 15.0, 18.0, 11.3, 11.0                                                      # зал: півширина, півдовжина, парапет, дах
AX, AZ, ARZ = 24.0, 7.7, 7.4                                                                 # прибудова: східна стіна, парапет, дах
GX, GZ = 12.0, 8.6                                                                           # проріз воріт: півширина, висота
BX, T = 18.6, .40                                                                            # кінець балки воріт, товщина стін
FAC = {'hS': (2 * HX, HZ), 'hN': (2 * HX, HZ), 'hW': (2 * HY, HZ), 'hE': (2 * HY, HZ - AZ), 'aS': (AX - HX, AZ), 'aN': (AX - HX, AZ), 'aE': (2 * HY, AZ)}
REG, y_ = {}, 0
for k, (w, h) in FAC.items(): pw, ph = int(w * PPM), int(h * PPM); REG[k] = (0, y_, pw, ph); y_ += ph + 4
REG.update({'roof': (900, 0, 512, 512), 'gate': (1420, 0, 150, 210), 'gatew': (1580, 0, 150, 210), 'iwall': (1740, 0, 300, 200), 'ifloor': (900, 520, 512, 512), 'iceil': (1420, 220, 256, 256), 'beam': (1690, 220, 300, 60),
            'brick': (1690, 290, 128, 256), 'cap': (1830, 290, 200, 40), 'steel': (1420, 490, 256, 40), 'dark': (1420, 540, 64, 64), 'lamp': (1500, 540, 64, 64), 'rust': (1580, 540, 64, 64), 'vent': (1420, 610, 128, 64)})
SILICATE, PLINTH = (196, 194, 184), (150, 148, 140)
OPEN = {                                                                                      # (u0, u1, z0, z1, вид) у метрах, u зліва направо, якщо дивитися ззовні
    'hS': [], 'hE': [(x, x + 4.0, 8.4, 10.4, 'w') for x in np.arange(2.0, 34, 6.0)],
    'hN': [(13.4, 14.6, .0, 2.4, 'd'), *[(x, x + 4.0, 6.4, 8.8, 'w') for x in (3.0, 9.5, 16.5, 23.0)]],
    'hW': [(x, x + 4.0, 6.4, 8.8, 'w') for x in np.arange(2.0, 34, 6.0)] + [(30.4, 31.6, .0, 2.4, 'd')],
    'aS': [(.9, 3.3, 1.0, 2.6, 'w'), (.9, 3.3, 4.5, 6.1, 'w'), (5.4, 6.9, .0, 2.4, 'd'), (5.0, 7.4, 4.5, 6.1, 'w')],
    'aN': [(1.8, 4.2, 1.0, 2.6, 'w'), (1.8, 4.2, 4.5, 6.1, 'w'), (5.6, 7.4, 1.0, 2.6, 'w'), (5.6, 7.4, 4.5, 6.1, 'w')],
    'aE': [o for x in np.arange(1.0, 35, 4.5) for o in ((x, x + 2.4, 1.0, 2.6, 'w'), (x, x + 2.4, 4.5, 6.1, 'w')) if not 17.0 < x < 19.5] + [(17.4, 18.9, .0, 2.4, 'd'), (17.4, 18.9, 4.5, 6.1, 'w')]}
KITS = {c: Kit('tech_hangar' + s, REG, 2048, 2048, (), 3017 + i) for i, (c, s) in enumerate((('new', ''), ('old', '_old')))}


# ---------------------------------------------------------------- текстури
def facade(K, k, old):
    Wm, Hm = FAC[k]; _, _, w, h = REG[k]; K.brick(k, (204, 202, 192) if not old else (186, 182, 170), (178, 176, 168), PPM * 2.2, .035)
    s, r, a = K.cut(K.rgb, k), K.cut(K.rel, k), K.cut(K.alpha, k); yy, xx = np.mgrid[0:h, 0:w]; z = (h - .5 - yy) / h * Hm; u = (xx + .5) / w * Wm; g = K.n(k, 20, 6)
    s[z < .5] = V(PLINTH) * (1 + K.n(k, 2)[z < .5, None] * .04); s[z > Hm - .25] = V((168, 166, 158)) * (1 + K.n(k, 2)[z > Hm - .25, None] * .03)
    for u0, u1, z0, z1, t in OPEN[k]:
        m = (u > u0 - .08) & (u < u1 + .08) & (z > z0 - .10) & (z < z1 + .08)
        if t == 'd':                                                                         # металеві двері з коробкою
            s[m] = (90, 96, 88); d = (u > u0) & (u < u1) & (z < z1); s[d] = V((70, 84, 74) if not old else (92, 78, 62)) * (1 + g[d, None] * .06); s[d & (np.abs(u - (u0 + u1) / 2) < .015) & (u1 - u0 > 1.3)] = (40, 40, 38); r[m & ~d] += 1.5
            continue
        s[m] = (112, 116, 110); r[m] -= 1                                                    # відкіс і сталеві рами
        gl = (u > u0) & (u < u1) & (z > z0) & (z < z1); nx, nz = max(2, round((u1 - u0) / .8)), max(2, round((z1 - z0) / .6)); fu, fz = (u - u0) / (u1 - u0) * nx, (z - z0) / (z1 - z0) * nz
        pane = gl & (np.abs(fu - np.round(fu)) * (u1 - u0) / nx > .03) & (np.abs(fz - np.round(fz)) * (z1 - z0) / nz > .03)
        sky = np.clip((z - z0) / (z1 - z0), 0, 1); s[pane] = (V((30, 37, 44)) + V((58, 64, 66)) * sky[pane, None] * .45) * (1 + g[pane, None] * .10)
        if old:                                                                              # биті й вибиті шибки
            cell = (np.floor(fu) + 17 * np.floor(fz) + 131 * np.floor(u0)).astype(int); bad = pane & ((cell * 2654435761) % 997 < 420); s[bad] = (18, 18, 17)
        sill = (u > u0 - .1) & (u < u1 + .1) & (z > z0 - .16) & (z < z0 - .06); s[sill] = (150, 150, 146); r[sill] += 1.5
        K.blend(k, ((u > u0) & (u < u1) & (z < z0 - .16) & (z > z0 - (2.2 if old else .9))) * np.clip(K.n(k, 30, 2) * .5 + .3, 0, 1) * (.35 if old else .15), (96, 92, 82))
    streak = np.clip(K.n(k, 60, 3) * .6 - .2, 0, 1) * np.clip((z - (Hm - 2.5)) / 2.5, 0, 1); K.blend(k, streak * (.5 if old else .22), (98, 94, 86))
    K.blend(k, np.clip(1 - z / 1.2, 0, 1) * np.clip(K.n(k, 10) * .3 + .6, 0, 1) * (.6 if old else .3), (112, 104, 86))
    if old: K.blend(k, np.clip(K.n(k, 24, 16) * .5 - .2, 0, 1) * .3, (142, 136, 120))


def gate_tex(K, k, old, wicket):
    _, _, w, h = REG[k]; K.paint(k, (88, 102, 92) if not old else (104, 98, 84), 2.1 if not old else .35, .10 if not old else .25, 70, 40, .3 if not old else 1.)
    s, r = K.cut(K.rgb, k), K.cut(K.rel, k); yy, xx = np.mgrid[0:h, 0:w]; z, u = (h - yy) / h * 8.5, xx / w * 6.1
    rib = (u * 4) % 1 < .18; s[rib] *= 1.10; r[rib] += 1.5                                  # вертикальний профлист
    fr = (u < .12) | (u > 5.98) | (z < .15) | (z > 8.35) | (np.abs(z - 3.0) < .06) | (np.abs(z - 5.7) < .06); s[fr] *= .85; r[fr] += 2.5
    win = (z > 6.1) & (z < 7.6) & (u > .35) & (u < 5.75) & ((u - .35) % 1.08 < .96); s[win] = (34, 40, 46) if not old else (20, 20, 19); s[win & ((u - .35) % 1.08 < .04)] = (90, 92, 88)
    if wicket: d = (u > 2.4) & (u < 3.4) & (z > .15) & (z < 2.2); s[d & ((np.abs(u - 2.4) < .04) | (np.abs(u - 3.4) < .04) | (np.abs(z - 2.2) < .04))] = (40, 40, 38); r[d] -= .8
    K.blend(k, np.clip((1.2 - z) / 1.2, 0, 1) * .5, (96, 84, 66))


def textures(c):
    K = KITS[c]; old = c == 'old'; E.K = K
    for k in FAC: facade(K, k, old)
    K.concrete('roof', (70, 70, 66), .3, None, 0, .35 if old else .1); K.lines('roof', us=[i / 6 for i in range(1, 6)], vs=[i / 6 for i in range(1, 6)], w=2, dark=.85, depth=1.0)
    gate_tex(K, 'gate', old, False); gate_tex(K, 'gatew', old, True)
    K.fill('iwall', (198, 196, 186), 30, 0, .03, .05); _, _, w, h = REG['iwall']; s = K.cut(K.rgb, 'iwall'); s[int(h * .82):] = (88, 112, 96); s[int(h * .81):int(h * .82)] = (60, 60, 58)
    K.blend('iwall', np.clip(K.n('iwall', 30, 4) * .5 - .2, 0, 1) * (.5 if old else .2), (110, 104, 92))
    K.concrete('ifloor', (138, 136, 128), .2, (128, 128), 0, .1 if old else 0); K.concrete('iceil', (92, 92, 88), .2, None, 0, 0); K.concrete('beam', (150, 148, 140), .5, None, 0, .2); K.concrete('cap', (160, 158, 150), .4, None, 0, .1)
    K.brick('brick', (150, 74, 54), (168, 160, 150), 220, .07); K.paint('steel', (70, 78, 72), 1.0 if not old else .4, .1, 70, 60, .3); K.fill('dark', (22, 22, 21), 10); K.fill('lamp', (236, 236, 226), 200); K.paint('rust', (96, 62, 40), .2, .2, 40, 50)
    K.paint('vent', (150, 152, 150), 1.4, .1, 90, 120); K.lines('vent', us=[i / 10 for i in range(1, 10)], w=2, dark=.7)
    K.save()


# ---------------------------------------------------------------- геометрія
def quad(m, P, reg, U=((0, 0), (1, 0), (1, 1), (0, 1))):
    P = [V(p, float) for p in P]; n = np.cross(P[1] - P[0], P[3] - P[0]); n = n / np.linalg.norm(n); E.face(m, P, n, [Z.uv(reg, *u) for u in U])


def wall(m, reg, a, b, z0, z1, u0=0., u1=None, zr=None):
    """прямокутник стіни від a до b (лицем праворуч від напрямку a->b), UV за метрами фасаду"""
    Wm, Hm = FAC[reg] if reg in FAC else (np.linalg.norm(V(b) - V(a)), z1 - z0); L = np.linalg.norm(V(b[:2]) - V(a[:2])); u1 = u0 + L if u1 is None else u1; zb = 0 if zr is None else zr
    quad(m, [(*a[:2], z0), (*b[:2], z0), (*b[:2], z1), (*a[:2], z1)], reg, [(u0 / Wm, (z0 - zb) / Hm), (u1 / Wm, (z0 - zb) / Hm), (u1 / Wm, (z1 - zb) / Hm), (u0 / Wm, (z1 - zb) / Hm)])


def shell(m):
    """зовнішні стіни, парапети, дахи"""
    # зал: південь з прорізом воріт, північ, захід, схід над прибудовою
    wall(m, 'hS', (-HX, -HY), (-GX, -HY), 0, GZ, 0, HX - GX); wall(m, 'hS', (GX, -HY), (HX, -HY), 0, GZ, HX + GX, 2 * HX); wall(m, 'hS', (-HX, -HY), (HX, -HY), GZ, HZ)
    wall(m, 'hN', (HX, HY), (-HX, HY), 0, HZ); wall(m, 'hW', (-HX, HY), (-HX, -HY), 0, HZ); wall(m, 'hE', (HX, -HY), (HX, HY), AZ, HZ, zr=AZ)
    wall(m, 'aS', (HX, -HY), (AX, -HY), 0, AZ); wall(m, 'aN', (AX, HY), (HX, HY), 0, AZ); wall(m, 'aE', (AX, -HY), (AX, HY), 0, AZ)
    for x0, x1, top, roof in ((-HX, HX, HZ, RZ), (HX, AX, AZ, ARZ)):                          # дах і парапет із внутрішніми гранями
        quad(m, [(x0 + .25, -HY + .25, roof), (x1 - .25, -HY + .25, roof), (x1 - .25, HY - .25, roof), (x0 + .25, HY - .25, roof)], 'roof', [(0, 0), ((x1 - x0) / 36, 0), ((x1 - x0) / 36, 1), (0, 1)])
        P = [(x0, -HY), (x1, -HY), (x1, HY), (x0, HY)]; Q = [(x0 + .25, -HY + .25), (x1 - .25, -HY + .25), (x1 - .25, HY - .25), (x0 + .25, HY - .25)]
        for i in range(4):
            a, b = Q[i], Q[(i + 1) % 4]; L = np.linalg.norm(V(b) - V(a)); quad(m, [(*b, roof), (*a, roof), (*a, top), (*b, top)], 'cap', [(0, 0), (L / 30, 0), (L / 30, 1), (0, 1)])
            p, q = P[i], P[(i + 1) % 4]; quad(m, [(*p, top), (*q, top), (*b, top), (*a, top)], 'cap')


def gate_frame(m):
    """балка воріт, стійка, рейка, укоси прорізу"""
    hi = not Z.LOW
    box(m, -BX, BX, -HY - 1.25, -HY, GZ, GZ + .9, 'beam', .02); box(m, -BX, -BX + .5, -HY - 1.25, -HY - .75, 0, GZ, 'beam', .02); [box(m, -BX - .05, BX, y - .03, y + .03, 0, .03, 'steel', .005) for y in (-HY - .34, -HY - .56)]
    for x in (-GX, GX): P = [(x, -HY, 0), (x, -HY + T, 0), (x, -HY + T, GZ), (x, -HY, GZ)]; quad(m, P if x < 0 else P[::-1], 'cap')
    quad(m, [(-GX, -HY, GZ), (-GX, -HY + T, GZ), (GX, -HY + T, GZ), (GX, -HY, GZ)], 'cap')
    if hi:
        for x, y in ((-HX + .15, -HY - .12), (HX - .15, -HY - .12), (-HX - .12, HY - .15), (AX + .12, -HY + .15), (AX + .12, HY - .15)): pipe(m, [(x, y, HZ if abs(x) < HX + .2 else AZ), (x, y, .3)], .06, 'steel', 8)
    box(m, AX - 2.6, AX - 1.2, HY - 2.3, HY - .9, 0, 18.0, 'brick', .02); box(m, AX - 2.7, AX - 1.1, HY - 2.4, HY - .8, 17.6, 18.0, 'cap', .02)                       # димар
    for y0 in (-17.6, -9.0, 4.0): box(m, HX + 3.6, HX + 5.0, y0 - 6, y0 - 4.6, ARZ, ARZ + .9, 'vent', .02) if y0 > -10 else None
    for x, y in ((-6, -6), (6, 6), (-6, 9)): box(m, x - .7, x + .7, y - .7, y + .7, RZ, RZ + 1.1, 'vent', .02)
    for y in (-HY - .02,): box(m, HX + 5.2, HX + 7.2, y - 1.1, y, 2.4, 2.55, 'cap', .01)                                                       # козирок над дверима прибудови
    box(m, AX, AX + 1.1, -.9, 1.2, 2.4, 2.55, 'cap', .01)


def leaf(m, x0, y, wicket=False, ang=0.):
    """стулка воріт 6,1 x 8,5 м на колії y"""
    reg = 'gatew' if wicket else 'gate'; x1 = x0 + 6.1; t = .12
    quad(m, [(x0, y, .02), (x1, y, .02), (x1, y, 8.52), (x0, y, 8.52)], reg); quad(m, [(x1, y + t, .02), (x0, y + t, .02), (x0, y + t, 8.52), (x1, y + t, 8.52)], reg)
    for x in (x0, x1): P = [(x, y, .02), (x, y + t, .02), (x, y + t, 8.52), (x, y, 8.52)]; quad(m, P if x == x1 else P[::-1], 'steel')
    quad(m, [(x0, y, 8.52), (x1, y, 8.52), (x1, y + t, 8.52), (x0, y + t, 8.52)], 'steel')
    if not Z.LOW:
        for x in (x0 + .6, x1 - .6): box(m, x - .15, x + .15, y + t, y + t + .12, 8.52, 8.66, 'steel', .01)


GATES = {'closed': [(-GX, -HY - .40, False), (-GX + 6.0, -HY - .62, True), (0, -HY - .40, False), (GX - 6.1, -HY - .62, False)],
         'open': [(-BX + .1, -HY - .40, False), (-BX + .3, -HY - .62, True), (GX + .1, -HY - .40, False), (GX + .3, -HY - .62, False)],
         'abandoned': [(-BX + .1, -HY - .40, False), (-BX + .3, -HY - .62, True), (0, -HY - .40, False), (GX + .3, -HY - .62, False)]}


def interior(m):
    """підлога, внутрішні стіни, стеля, ферми, світильники"""
    hi = not Z.LOW; x0, x1, y0, y1 = -HX + T, HX - T, -HY + T, HY - T
    quad(m, [(x0, y0, .01), (x1, y0, .01), (x1, y1, .01), (x0, y1, .01)], 'ifloor')
    quad(m, [(x0, y1, RZ - .6), (x1, y1, RZ - .6), (x1, y0, RZ - .6), (x0, y0, RZ - .6)], 'iceil')
    for a, b in (((x1, y1), (x1, y0)), ((x0, y1), (x1, y1)), ((x0, y0), (x0, y1))): L = np.linalg.norm(V(b) - V(a)); quad(m, [(*a, 0), (*b, 0), (*b, RZ - .6), (*a, RZ - .6)], 'iwall', [(0, 0), (L / 12, 0), (L / 12, 1), (0, 1)])
    for a, b, z0 in (((x0, y0), (-GX, y0), 0), ((GX, y0), (x1, y0), 0), ((x0, y0), (x1, y0), GZ)):
        L = np.linalg.norm(V(b) - V(a)); quad(m, [(*b, z0), (*a, z0), (*a, RZ - .6 if z0 else GZ), (*b, RZ - .6 if z0 else GZ)], 'iwall', [(0, 0), (L / 12, 0), (L / 12, 1), (0, 1)])
    for y in np.arange(-15, 16, 6):                                                          # ферми прольоту 30 м
        box(m, x0, x1, y - .12, y + .12, 9.0, 9.25, 'steel', .01); box(m, x0, x1, y - .12, y + .12, RZ - .85, RZ - .6, 'steel', .01)
        if hi:
            X = np.linspace(x0, x1, 13)
            for i, x in enumerate(X): pipe(m, [(x, y, 9.25), (x, y, RZ - .85)], .05, 'steel', 6)
            for a, b in zip(X, X[1:]): pipe(m, [(a, y, 9.25), (b, y, RZ - .85)] if a < 0 else [(a, y, RZ - .85), (b, y, 9.25)], .045, 'steel', 6)
            for x in ((-7.5, 7.5) if y + 3 < HY - 1 else ()): pipe(m, [(x, y + 3, RZ - .6), (x, y + 3, 8.2)], .015, 'dark', 4); box(m, x - .25, x + .25, y + 2.75, y + 3.25, 8.05, 8.2, 'lamp', .01)
    if hi:                                                                                   # стелажі й верстати вздовж стін
        for y in np.arange(-14, 15, 4.5): box(m, x1 - .9, x1 - .05, y - 1.5, y + 1.5, 0, 2.0, 'steel', .02); box(m, x0 + .05, x0 + .9, y - 1.0, y + 1.0, 0, .95, 'steel', .02)


def build(m, state):
    shell(m); gate_frame(m); interior(m) if state != 'closed' else None
    for x0, y, wk in GATES[state]: leaf(m, x0, y, wk)


def main():
    for c in KITS: textures(c)
    for name, c in (('closed', 'new'), ('open', 'new'), ('abandoned', 'old')):
        KITS[c].export('buildings/tech_hangar_' + name, lambda m, s=name: build(m, s), ((False, 0, 1000), (True, 1000, 8000)))


if __name__ == '__main__': main()
