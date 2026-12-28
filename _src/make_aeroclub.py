"""Літаки аероклубу: планер Л-13 «Бланік» (aircraft/blanik_silver, blanik_white), причіп планера (aircraft/glider_trailer), Вільга-35А (aircraft/wilga_yellow, wilga_red).

Обводи побудовано за відомими розмірами (Бланік: довжина 8,40, розмах 16,20, висота 2,09 м; Вільга: 8,10, 11,12, 2,96 м, гвинт 2,65 м) і фото Wikimedia Commons
(«03 Black LET L-13AC Blanik», «112 Letecký deň 2011», «2018BIAS-8610», «04 Blue PZL Wilga», «An-2 and Wilga», «Opole-Polska Nowa Wieś Airfield»); перерізи між ними зняті на око.
Обвід Бланіка збоку, ліхтар, кіль і стабілізатор виміряно за фото «Glider Blanik L-13.Evening flight. (6773979694)» (масштаб - довжина 8,40 м), кіль звірено за «03 Black»; скіс стабілізатора - за «Glider"Blanik".Lifting.»;
висота 2,09 м - на землі, з опущеним хвостом, а не в горизонтальному положенні. Припущення: ширина фюзеляжу між перерізами, V стабілізатора.
Стійки шасі, козирок, шибки й верхнє вікно Вільги - за фото D-EOXS, D-EWRL, SP-WEC, C-GH…, RA-1481G (розміри знято з бокового фото D-EOXS, ширину вузлів - на око); заднє вікно - ще за D-EWBJ і PZN.
Причіп - за фото «Way home. In the mountains of Slovakia», збільшений під півкрило Бланіка. Реєстрацій і написів немає, на кілі прапорець України.
Бланік стоїть, як справжній: на колесі, хвостовій п'яті й правому кінці крила. Осі: x праворуч, y ніс, z вгору. Запуск: python make_aeroclub.py [тека виводу] [blanik|wilga]"""
import math
import sys

import cv2
import numpy as np

import make_skp11 as Z
from airframe import Body, Skin, Van, Wing, blade, glazed, sdf, soft, stand
from asset_kit import Kit, Mesh, face, made, moved, sheet, turn
from make_stand_equipment import box, pipe

BLUE, YEL = (0, 87, 183), (255, 213, 0)
GA = Kit('blanik_silver', {'fus': (0, 0, 2048, 460), 'wtop': (0, 460, 2048, 400), 'wbot': (0, 860, 2048, 400), 'fin': (0, 1260, 380, 330), 'stt': (380, 1260, 440, 230), 'stb': (820, 1260, 440, 230), 'inner': (1260, 1260, 788, 200),
                           'trl': (0, 1590, 1024, 290), 'tfin': (0, 1880, 300, 168), 'panel': (380, 1490, 160, 100), 'rubber': (540, 1490, 64, 64), 'glass': (604, 1490, 64, 64), 'dark': (668, 1490, 64, 64), 'lred': (732, 1490, 64, 64), 'seat': (796, 1490, 100, 100),
                           'steel': (1024, 1590, 1024, 48), 'black': (1024, 1638, 1024, 48), 'white': (1024, 1686, 1024, 48), 'red': (1024, 1734, 1024, 48), 'blue': (1024, 1782, 1024, 48)}, 2048, 2048, ('steel', 'black', 'white', 'red', 'blue'), 13)
WI = Kit('wilga_yellow', {'fus': (0, 0, 2048, 520), 'inner': (0, 520, 1024, 260), 'fin': (1024, 520, 420, 360), 'stt': (1444, 520, 460, 240), 'stb': (1444, 760, 460, 240), 'wtop': (0, 1000, 1400, 350), 'wbot': (0, 1350, 1400, 350),
                          'panel': (0, 780, 220, 220), 'prop': (220, 780, 400, 80), 'seat': (220, 860, 140, 140), 'rubber': (360, 860, 64, 64), 'glass': (424, 860, 64, 64), 'dark': (488, 860, 64, 64), 'cyl': (552, 860, 128, 128), 'lred': (680, 860, 64, 64),
                          'slat': (1400, 1000, 648, 120), 'steel': (0, 1700, 1024, 64), 'black': (0, 1764, 1024, 64), 'main': (0, 1828, 1024, 64), 'trim': (0, 1892, 1024, 64), 'alu': (1024, 1700, 1024, 64)}, 2048, 2048, ('steel', 'black', 'main', 'trim', 'alu'), 17)
CACHE = {}


def common(K):
    K.fill('rubber', (30, 30, 29), 35); K.fill('glass', (150, 172, 180), 240); K.cut(K.alpha, 'glass')[:] = 58; K.fill('dark', (16, 16, 15), 12); K.fill('lred', (150, 22, 18), 200); K.wood('seat', (72, 64, 52), 3, 'y'); K.fill('inner', (116, 122, 118), 40)
    def dials(d, w, h):
        d.rectangle([0, 0, w, h], fill=(38, 40, 40)); n = 4; r = w / n * .38; rows = 2 if h < w * .8 else 3
        for i in range(n):
            for j in range(rows): x, y = (i + .5) * w / n, (j + .5) * h / rows; d.ellipse([x - r, y - r, x + r, y + r], fill=(14, 14, 14), outline=(120, 120, 116), width=2); d.line([x, y, x + r * .7 * math.cos(i * 2 + j), y + r * .7 * math.sin(i * 2 + j)], fill=(226, 222, 206), width=2)
    K.draw('panel', dials)


def inner_holes(K): _, _, w, h = K.reg['inner']; K.cut(K.alpha, 'inner')[:] = np.where(cv2.resize(K.cut(K.alpha, 'fus').astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) < 128, 0, 255)


def flag(S, u, v, w, h):
    """прапорець: u, v - метри ділянки, нижній кут у нулі"""
    e = (u > 0) & (u < w); S.area(e & (v > h / 2) & (v < h), BLUE); S.area(e & (v >= 0) & (v <= h / 2), YEL)


def beads(S, d, step, w=.012, k=.10, mask=True):
    """ряди зигів (рифлень) із кроком step"""
    e = np.exp(-((((d / step) % 1) - .5) * step / w) ** 2) * mask; S.rel[:] += 2.4 * e; S.rgb[:] *= (1 + k * (e - .25 * np.asarray(mask, float)))[..., None]


def disc(m, c, r, reg, n=(0, 1, 0), N=28): N = 10 if Z.LOW else N; Z.cap(m, [np.array([c[0] + r * math.cos(a), c[1], c[2] + r * math.sin(a)]) for a in np.linspace(0, 2 * math.pi, N, endpoint=False)], n, lambda p, q, o: Z.uv(reg, .5 + (p[0] - c[0]) / 2.1 / r, .5 + (p[2] - c[2]) / 2.1 / r))


def tyre(m, x, y, z, r, w, hub='steel', n=30):
    """колесо: гумовий тор, диск і ковпак; вісь уздовж x"""
    rim = r * .52; turn(m, [(rim, -w * .42), (r * .80, -w * .50), (r * .93, -w * .42), (r * .99, -w * .22), (r, 0), (r * .99, w * .22), (r * .93, w * .42), (r * .80, w * .50), (rim, w * .42)], 'rubber', (x, y, z), (1, 0, 0), n, 50)
    for s in (1, -1): turn(m, [(rim, w * .43), (r * .42, w * .22), (r * .19, w * .26), (r * .16, w * .40), (0, w * .40)], hub, (x, y, z), (s, 0, 0), n, 40)


# ================================================================ Бланік
NB = 4.20; ND = lambda d: NB - d
BL = Body([(ND(d), zb, zt, zc, w, nu, nl) for d, zb, zt, zc, w, nu, nl in ((0, .315, .335, .325, .004, 2, 2), (.03, .24, .43, .33, .085, 2, 2), (.10, .165, .565, .345, .155, 2, 2), (.28, .107, .665, .37, .235, 2, 2.1), (.62, .055, .835, .42, .292, 2, 2.2), (1.0, .028, .965, .45, .315, 2, 2.2), (1.5, .002, 1.063, .48, .320, 2.1, 2.2),
           (2.1, 0, 1.093, .50, .320, 2.2, 2.2), (2.6, .034, 1.087, .53, .315, 2.2, 2.2), (3.2, .07, 1.07, .56, .290, 2.1, 2.1), (3.9, .118, 1.025, .58, .245, 2, 2), (5.0, .23, .95, .61, .185, 2, 2), (6.2, .355, .88, .62, .135, 2, 2), (7.2, .445, .80, .63, .102, 2, 2), (7.9, .515, .795, .65, .070, 2, 2), (8.25, .61, .785, .70, .035, 2, 2), (8.38, .69, .78, .735, .018, 2, 2))])
BW = Wing([(-.22, (.02, ND(2.264), .938), 1.64, .11, 0), (0, (.24, ND(2.25), .95), 1.62, .17, 0), (3.9, (4.14, ND(2.01), 1.155), 1.19, .15, 0), (7.72, (7.95, ND(1.775), 1.355), .77, .12, -.03)], 'wtop', 'wbot', (-.052, 0, 1), .025, .10, .35)
HR = 7.53      # вісь керма напряму, метри від носа
BF = Wing([(0, (0, ND(6.945), .64), 1.011, .11, 0), (.16, (0, ND(6.97), .80), .986, .11, 0), (.395, (0, ND(7.012), 1.035), 1.206, .10, 0), (1.77, (0, ND(7.256), 2.41), .70, .10, 0)], 'fin', 'fin', (1, 0, 0), 0, .06, .3)
BS = Wing([(0, (.04, ND(7.46), .70), .92, .10, 0), (1.62, (1.66, ND(7.45), .84), .63, .10, 0)], 'stt', 'stb', (-.085, 0, 1), 0, .07, .3)
BWIN = ([(.37, .60), (.91, .617), (.91, 5), (.37, 5)], [(.95, .622), (1.565, .68), (1.565, 5), (.95, 5)], [(1.605, .683), (2.31, .725), (2.31, 5), (1.605, 5)], [(2.36, .945), (2.62, 1.02), (2.62, 5), (2.36, 5)])      # козирок, передній і задній ліхтарі, віконце за ними


def blanik_tex(v):
    K = GA; K.name = K.nml = 'blanik_' + v; K.alpha[:] = 255; K.rel[:] = 0; silver = v == 'silver'; base = (150, 154, 157) if silver else (226, 226, 220); g, me = (165, 190) if silver else (170, 0); red, blue = (176, 34, 28), (24, 78, 150); common(K)
    for k in ('fus', 'wtop', 'wbot', 'fin', 'stt', 'stb'): K.fill(k, base, g, me, .010, .028)
    for k, c, r, q in (('steel', (116, 114, 108), 1.6, 90), ('black', (34, 34, 33), 2.3, 0), ('white', (220, 220, 214), 2.1, 0), ('red', (172, 30, 26), 2.1, 0), ('blue', (26, 74, 146), 2.2, 0)): K.paint(k, c, r, .06, 110, q)
    S = Skin(K, 'fus'); Y, T, P, L = BL.grid(K); d = NB - Y; z = P[..., 2]
    if silver: S.area(soft(.30 + .25 * (z - .45) - d), red, 150, 0); S.area(soft(.020 - np.abs(z - np.interp(d, [.3, 3, 8.3], [.33, .60, .69]))) * (d > .42), red, 150, 0)
    else: S.area(soft(np.interp(d, [0, 2.5, 5, 8.3], [.25, .33, .48, .62]) - z), blue); S.area(soft(.012 - np.abs(z - np.interp(d, [0, 2.5, 5, 8.3], [.275, .355, .505, .645]))), (240, 196, 34))
    fr = [2.15, 2.75, 3.35, 3.95, 4.6, 5.25, 5.9, 6.55, 7.15]
    for q in (.30, .58, *fr): S.line(d - q, .0045, .40)
    for q in fr: S.rivets(d - q + .015, L, .03, .0035); S.rivets(d - q - .015, L, .03, .0035)
    for q in (.25, .52, .74): S.line((T - q) * 1.6, .004, .28, 1, d > 2.15); S.rivets((T - q) * 1.6 - .014, Y, .032, .0032, .14, d > 2.15)
    S.dirt(np.clip(.5 - z * 3 + K.n('fus', 18, 40) * .2, 0, .38) * (d > 1.8) * (d < 4.5))
    for k in ('wtop', 'wbot'):
        S = Skin(K, k); s, c, _ = BW.grid(K, k); ch = BW.ch(s); q = c * ch; S.line(q - .36 * ch, .004, .30)
        for f in (.06, .35, .37, .70): S.rivets(q - f * ch, s, .032, .0034, .14)
        for r in np.arange(.45, 7.7, .36): S.rivets(s - r, q, .032, .0034, .12, (c < .70) | (s > 4.5))
        for r in (1.9, 3.95, 5.9): S.line(s - r, .004, .30, 1.2, c < .72)
        S.line(q - .735 * ch, .010, .62, 3, (s > .22) & (s < 7.55))
        for r in (.22, 4.25, 7.55): S.line(s - r, .008, .6, 2.5, c > .735)
        for r in (1.6, 2.9, 5.4, 6.5): S.line(s - r, .004, .2, 1, c > .75)
        S.area(s > 7.66, red if silver else blue, 150, 0); S.dirt(np.clip((c - .55) * .25 + K.n(k, 10, 30) * .07 - .02, 0, .14))
        if k == 'wtop': S.line(sdf([(3.0, .33), (4.15, .33), (4.15, .43), (3.0, .43)], s, c) * ch, .005, .45, 1.5); S.area((c > .16) & (c < .62) & (s < .30), (92, 94, 92), 30, 0)      # щитки-інтерцептори, доріжка для ніг
    S = Skin(K, 'fin'); s, c, y = BF.grid(K, 'fin'); ch = BF.ch(s); q = c * ch
    for r in np.arange(.36, 1.75, .2): S.rivets(s - r, q, .03, .0034, .13)
    ru = y < ND(HR)
    if not silver: S.area(ru, blue)
    S.line(s - .56, .004, .3, 1, ~ru); S.line(y - ND(HR), .009, .6, 3); flag(S, q - .14 * ch, s - 1.05, .24, .16)
    for k in ('stt', 'stb'):
        S = Skin(K, k); s, c, y = BS.grid(K, k); q = c * BS.ch(s); S.line(q - .55 * BS.ch(s), .009, .6, 3); S.line(s - .05, .006, .4, 1, c > .55)
        for r in np.arange(.2, 1.6, .2): S.rivets(s - r, q, .03, .0034, .13)
    S = Skin(K, 'trl'); S.fill((224, 224, 217), 130); Y, T, P, L = TR.grid(K); d = TL - Y; z = P[..., 2]; S.area(soft(.024 - np.abs(z - .86)), (26, 62, 128)); S.line(z - .884, .005, .5); S.line(z - .836, .005, .5)      # причіп: білий склопластик, синя смуга на стику
    for q in (2.3, 4.6, 6.9): S.line(d - q, .004, .25, 1, z < .84)
    S.dirt(np.clip(1.05 - z * 1.6 + K.n('trl', 10, 24) * .2, 0, .6)); S = Skin(K, 'tfin'); S.fill((224, 224, 217), 130); K.save()


def seat(m, y, z, w=.40, h=.55, rec=.30):
    """сидіння: чаша зі спинкою, бічниці й ремені"""
    P = [(y + .42, z + .03), (y + .02, z), (y - rec * .25, z + h * .25), (y - rec, z + h)]
    for (a, b), (c, d) in zip(P, P[1:]): e = np.array([0, b - d, c - a]) / math.hypot(b - d, c - a); e = e if e[2] + e[1] > 0 else -e; Q = [(-w / 2, a, b), (w / 2, a, b), (w / 2, c, d), (-w / 2, c, d)]; sheet(m, Q, e, 'seat', .035)
    if Z.LOW: return
    for s in (-1, 1): box(m, s * .09 - .02, s * .09 + .02, y - rec * .6 - .01, y - rec * .6 + .035, z + h * .45, z + h * .95, 'black', .004); sheet(m, [(s * w / 2, y + .40, z), (s * w / 2, y - rec * .2, z), (s * w / 2, y - rec * .5, z + h * .4), (s * w / 2, y + .35, z + .12)], (s, 0, 0), 'steel', .01)


def grids(B, ys, n, yw, inset=.035, gl=None, step=.03):
    """обшивка, підкладка зсередини й скло одного фюзеляжу: (тіло, скло); gl(y, x, z) - відстань до краю шибки: шибки вирізано в сітці, а не прозорістю текстури"""
    if gl:
        m, g = Mesh(), Mesh(); lo = Z.LOW; ts = np.linspace(0, 1, (n // 3 if lo else n) + 1); ys = sorted(set(ys[::3]) | {ys[-1]}) if lo else ys; a, b = yw; yi = [a] + [y for y in ys if a + .01 < y < b - .01] + [b]
        glazed(m, B, ys, ts, yi, inset, gl, lambda y, t: Z.uv('inner', (y - B.y0) / (B.y1 - B.y0), t), step=step); f = lambda y, t: Z.uv('glass', .5, .5); tg = ts[ts > .38]
        yg = yi if lo else np.linspace(a, b, int((b - a) / .06)); B.mesh(g, yg, tg, inset=.009, flip=True, uvf=f); B.mesh(g, yg, tg, inset=.008, uvf=f); return m, g
    m, g = Mesh(), Mesh(); lo = Z.LOW; ts = np.linspace(0, 1, (n // 3 if lo else n) + 1); ys = sorted(set(ys[::3]) | {ys[-1]}) if lo else ys; B.mesh(m, ys, ts); a, b = yw; yi = np.linspace(a, b, 4 if lo else 18); B.mesh(m, yi, ts, inset=inset, flip=True, uvf=lambda y, t: Z.uv('inner', (y - B.y0) / (B.y1 - B.y0), t))
    f = lambda y, t: Z.uv('glass', .5, .5); tg = ts[ts > .38]; B.mesh(g, yi, tg, inset=.009, flip=True, uvf=f); B.mesh(g, yi, tg, inset=.008, uvf=f); return m, g


def blanik_gl(y, x, z): d = NB - y; return np.min([sdf(q, d, z, .05) for q in BWIN], axis=0)


def blanik_build():
    m, g = grids(BL, sorted([ND(d) for d in (0, .012, .03, .06, .10, .18, .28, .36, .48, .62, .80, 1.0, 1.2, 1.4, 1.6, 1.85, 2.1, 2.35, 2.6, 2.9, 3.2, 3.55, 3.9, 4.4, 5.0, 5.6, 6.2, 6.8, 7.2, 7.6, 7.9, 8.1, 8.25, 8.38)]), 26, (ND(2.70), ND(.34)), gl=blanik_gl)
    BL.cut(m, ND(8.38), -1, 'white', uvf=lambda p: Z.uv('white', .3, .5)); BW.mesh(m, 14); BF.mesh(m, 10, (1,)); BS.mesh(m, 10)
    for y in (ND(.36), ND(2.66)): BL.cut(m, y, -1 if y > 3 else 1, 'inner', scale=.90, uvf=lambda p: Z.uv('inner', .5, .06))
    for d in (1.28, 2.02): seat(m, ND(d), .20, .42, .62, .22)
    for d in (.80, 1.56):                                                                    # приладові дошки й ручки
        y = ND(d); face(m, [(-.21, y, .50), (.21, y, .50), (.18, y + .03, .76), (-.18, y + .03, .76)], (0, -1, .1), [Z.uv('panel', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))]); box(m, -.20, .20, y + .035, y + .12, .50, .755, 'black', .01)
        if not Z.LOW: pipe(m, [(0, y - .34, .16), (0, y - .30, .34), (0, y - .34, .50)], .011, 'black', 8, bend=.05); turn(m, [(.016, 0), (.018, .05), (.014, .10), (0, .11)], 'black', (0, y - .34, .49), n=10)
    if not Z.LOW:
        box(m, -.13, .13, ND(.62), ND(.40), .60, .66, 'black', .01)                              # чорний козирок перед дошкою
        for d, h in ((.93, .62), (1.585, .682), (2.335, .727)):                                                             # дуги ліхтаря
            t = np.linspace(BL.tz(ND(d), h), 1, 12); y = np.full(12, ND(d)); P = BL.pos(y, t) - BL.nrm(y, t) * .012; pipe(m, [tuple(p) for p in P] + [tuple(p * (-1, 1, 1)) for p in P[::-1][1:]], .013, 'steel', 8, bend=.02)
        pipe(m, [(0, NB - .01, .325), (0, NB + .10, .325)], .010, 'steel', 10); pipe(m, [(0, ND(6.9), .78), (0, ND(6.9), 1.02)], .005, 'steel', 6)
    tyre(m, 0, ND(2.82), .0, .19, .13)
    for s in (-1, 1): sheet(m, [(s * .10, ND(2.50), .03), (s * .10, ND(3.16), .05), (s * .13, ND(3.06), -.07), (s * .13, ND(2.60), -.07)], (s, 0, 0), 'white', .008)      # стулки колеса
    pipe(m, [(0, ND(7.25), .48), (0, ND(7.42), .36), (0, ND(7.62), .37), (0, ND(7.72), .49)], .026, 'steel', 10, bend=.05); tip = BW.st[-1][1]
    for s in (-1, 1): turn(m, [(0, -.22), (.022, -.16), (.032, -.04), (.026, .10), (0, .20)], 'red', (s * tip[0], ND(2.12), tip[2] - .012), (0, 1, 0), 12, 60)
    return stand([m, g], ND(4.5), 1)


# ================================================================ причіп
TL = 4.55
TR = Van([(TL - d, *q) for d, *q in ((0, .52, .88, .60, .06, .10), (.10, .48, .99, .69, .08, .14), (.55, .46, 1.20, .77, .10, .20), (1.2, .45, 1.38, .80, .10, .24), (2.2, .45, 1.45, .80, .10, .24), (6.5, .45, 1.43, .80, .10, .24), (9.0, .46, 1.36, .79, .10, .24), (9.15, .48, 1.34, .775, .10, .23))], 'trl')
TF = Wing([(0, (0, TL - 7.65, 1.30), 1.30, .22, 0), (1.15, (0, TL - 7.95, 2.45), .95, .22, 0)], 'tfin', 'tfin', (1, 0, 0), 0, .10, .2)


def trailer(m):
    ys = sorted(TL - d for d in (0, .03, .06, .10, .16, .25, .35, .45, .55, .68, .8, .95, 1.1, 1.3, 1.5, 1.75, 2.0, 2.3, 3.5, 5, 6.5, 8, 9.0, 9.08, 9.15)); TR.mesh(m, ys if not Z.LOW else ys[::3] + ys[-1:], np.linspace(0, 1, 12 if Z.LOW else 41)); TF.mesh(m, 10, (1,)); w = lambda p: Z.uv('tfin', .5 + p[0] / 4, .5 + (p[2] - .9) / 4)
    TR.cut(m, TL, 1, 'white', 40, w); TR.cut(m, TL - 9.15, -1, 'white', 40, w); yx = TL - 5.35; r = .31
    for s in (-1, 1):
        tyre(m, s * .90, yx, r, r, .165); A = np.linspace(.12, math.pi - .05, 4 if Z.LOW else 12)                                                        # крило над колесом
        for a, b in zip(A, A[1:]): P = [(s * x, yx + .38 * math.cos(q), r + .38 * math.sin(q)) for x, q in ((.79, a), (1.0, a), (1.0, b), (.79, b))]; sheet(m, P, (0, math.cos((a + b) / 2), math.sin((a + b) / 2)), 'blue', .006)
        box(m, s * .42 - .04, s * .42 + .04, TL - 9.0, TL - .05, .37, .46, 'steel', .006); pipe(m, [(s * .42, TL - .6, .41), (s * .05, TL + 1.05, .43)], .035, 'steel', 12)      # рама й дишло
        box(m, s * .58 - .11, s * .58 + .11, TL - 9.175, TL - 9.145, .74, .86, 'lred', .006); box(m, s * .62 - .05, s * .62 + .05, TL - 9.165, TL - 9.145, .55, .65, 'lred', .004)
    pipe(m, [(-.80, yx, r), (.80, yx, r)], .035, 'steel', 12); box(m, -.05, .05, TL + .95, TL + 1.28, .395, .465, 'steel', .008); turn(m, [(.03, -.06), (.048, -.03), (.048, .03), (.03, .06), (0, .065)], 'steel', (0, TL + 1.32, .43), (0, 1, 0), 14)
    pipe(m, [(.10, TL + .80, .20), (.10, TL + .80, .95)], .026, 'steel', 12); pipe(m, [(.10, TL + .80, .95), (.10, TL + .80, .99), (.22, TL + .80, .99), (.22, TL + .80, 1.06)], .009, 'steel', 8, bend=.02); tyre(m, .10, TL + .80, .105, .105, .05, n=18); box(m, .02, .14, TL + .76, TL + .84, .40, .47, 'steel', .005)
    if Z.LOW: return
    for s in (-1, 1):
        for d in (1.5, 3.4, 6.8, 8.6): box(m, s * .785, s * .812, TL - d - .04, TL - d + .04, .79, .93, 'steel', .004)                                   # замки кришки
        for d in (2.0, 4.4, 7.2): box(m, s * .785, s * .806, TL - d - .03, TL - d + .03, .60, .64, 'lred', .003)
        pipe(m, [(s * .42, TL - 8.9, .06), (s * .42, TL - 8.9, .42)], .022, 'steel', 10); turn(m, [(.07, 0), (.07, .012), (.02, .03)], 'steel', (s * .42, TL - 8.9, .045), n=14)
    box(m, -.06, .06, TL - 9.17, TL - 9.145, .70, .78, 'steel', .004)


# ================================================================ Вільга
NW = 4.05; WD = lambda d: NW - d
WB = Body([(WD(d), *q) for d, *q in ((.42, -.47, .46, 0, .465, 2, 2), (.47, -.505, .495, 0, .50, 2, 2), (.62, -.53, .51, 0, .525, 2, 2), (1.0, -.56, .515, -.01, .535, 2.05, 2.1), (1.33, -.58, .53, -.03, .54, 2.3, 2.3), (1.55, -.585, .71, -.03, .545, 2.9, 2.5), (1.92, -.585, .975, -.02, .55, 3.4, 2.7), (2.06, -.58, 1.05, -.02, .55, 3.6, 2.7), (2.5, -.565, 1.07, 0, .56, 3.8, 2.7), (3.1, -.535, 1.03, 0, .545, 3.6, 2.6),
           (3.5, -.51, .875, 0, .50, 3.2, 2.5), (3.93, -.475, .70, -.012, .437, 2.95, 2.45), (4.24, -.452, .53, -.021, .395, 2.8, 2.4), (4.475, -.437, .385, -.031, .365, 2.75, 2.4), (4.7, -.42, .262, -.04, .335, 2.7, 2.4), (5.0, -.40, .215, -.05, .295, 2.6, 2.4), (6.0, -.345, .12, -.08, .195, 2.5, 2.4), (7.0, -.295, .045, -.10, .125, 2.4, 2.4), (7.75, -.25, 0, -.11, .07, 2.2, 2.2), (7.9, -.22, -.03, -.12, .045, 2, 2))])
WW = Wing([(0, (0, WD(1.86), 1.115), 1.40, .14, 0), (2.6, (2.6, WD(1.86), 1.16), 1.40, .14, 0), (5.2, (5.2, WD(1.86), 1.205), 1.40, .135, 0)], 'wtop', 'wbot', (-.017, 0, 1), .03, .36, .45)
WF = Wing([(0, (0, WD(6.32), -.02), 1.42, .10, 0), (1.62, (0, WD(7.22), 1.60), .92, .09, 0)], 'fin', 'fin', (1, 0, 0), 0, .05, .2)
WS = Wing([(0, (.02, WD(6.95), -.16), 1.02, .10, 0), (1.72, (1.74, WD(7.13), -.16), .80, .09, 0)], 'stt', 'stb', (0, 0, 1), 0, .11, .4)
SL = Wing([(0, (.50, WD(1.685), 1.075), .24, .16, .10), (4.72, (5.22, WD(1.685), 1.162), .24, .16, .10)], 'slat', 'slat', (-.017, 0, 1), .05, .02, 0)
WPIL = lambda d: .32 + 1.133 * (d - 1.45)      # стійка козирка збоку
WWIN = ([(1.57, .385), (2.10, .965), (2.28, .955), (2.355, .81), (2.17, .40), (1.96, .285), (1.70, .285)], [(2.18, .255), (2.27, .156), (3.52, .05), (3.62, .14), (3.645, .35), (3.58, .46), (3.40, .57), (2.65, .82), (2.44, .78)])
WTOP = ([(3.42, .845), (3.615, .80), (3.615, 1.4), (3.42, 1.4)], [(3.67, .785), (4.60, .175), (4.66, .20), (4.66, 1.4), (3.67, 1.4)])      # заднє вікно: дві шибки з рамою між ними; обміряно за D-EOXS, форма - за D-EWBJ і PZN


def wilga_in(d, z, gap=.035):
    """півширина фюзеляжу Вільги зсередини на висоті z (верхня половина перерізу)"""
    zb, zt, zc, w, nu, nl = (float(np.ravel(q)[0]) for q in WB.sec(np.array([WD(d)]))); return w * (1 - ((z - zc) / (zt - zc)) ** nu) ** (1 / nu) - gap


def wilga_gl(y, x, z):
    """козирок, суцільна передня бокова шибка, велика шибка дверей, заднє вікно з двох шибок"""
    d, ax = NW - y, np.abs(x); side = [np.maximum(sdf(q, d, z, .06), .30 - ax) for q in WWIN]
    front = np.max([(WPIL(d) + .045 - z) * .66, d - 2.03, 1.37 + .10 * (ax / .46) ** 2 - d], axis=0); top = np.minimum(*[sdf(q, d, z, e) for q, e in zip(WTOP, (.02, .05))])
    return np.min([*side, front, top], axis=0)


def wilga_tex(v):
    K = WI; K.name = 'wilga_' + v; K.alpha[:] = 255; K.rel[:] = 0; ye = v == 'yellow'; base = (232, 178, 22) if ye else (226, 224, 214); trim = (14, 88, 160) if ye else (176, 28, 22); common(K)
    for k in ('fus', 'wtop', 'wbot', 'fin', 'stt', 'stb', 'slat'): K.fill(k, base, 150, 0, .010, .03)
    for k, c, r, q in (('steel', (110, 108, 102), 1.5, 90), ('black', (32, 32, 31), 2.3, 0), ('main', base, 2.0, 0), ('trim', trim, 2.0, 0), ('alu', (168, 170, 170), 2.2, 130)): K.paint(k, c, r, .06, 110, q)
    K.fill('prop', (178, 180, 178), 120, 90); S = Skin(K, 'prop'); _, _, w, h = K.reg['prop']; S.area(np.ones((h, 1)) * (np.arange(w) > w * .95), (236, 186, 24), 120, 0); K.fill('cyl', (74, 72, 68), 60, 70); S = Skin(K, 'cyl'); S.line((np.arange(128)[None] * np.ones((128, 1)) % 8 - 4) * .001, .0016, .6, 2.5)
    S = Skin(K, 'fus'); Y, T, P, L = WB.grid(K); d = NW - Y; z = P[..., 2]; x = P[..., 0]
    if ye: S.area(soft(np.interp(d, [.4, 3.6, 7.9], [.085, .075, .06]) - np.abs(z - np.interp(d, [.4, 1.4, 2.4, 3.6, 7.9], [.24, .13, -.02, -.10, -.17]))), trim)
    else: S.area(soft(np.interp(d, [.4, 1.4, 3.6, 7.9], [.02, -.10, -.26, -.20]) - z), trim)
    S.area(soft(z - .33) * (d < 1.50), (30, 30, 30), 50); rear = (d > 3.15) & (d < 6.1) & (z > -.28) & (z < np.interp(d, [3.1, 3.6, 4.2, 5, 6.1], [.8, .72, .42, .2, .06])); beads(S, (z - np.interp(d, [3.1, 7.9], [0, -.12])) / np.interp(d, [3.1, 4.6, 7.9], [1, .72, .4]), .105, .011, .09, rear)
    for q in (1.02, 1.40, 3.14, 4.35, 5.2, 6.1, 6.9): S.line(d - q, .005, .42); S.rivets(d - q + .016, L, .03, .0036, .16); S.rivets(d - q - .016, L, .03, .0036, .16)
    S.line((T - .16) * 1.75, .004, .3, 1, d > 1.4); S.rivets((T - .16) * 1.75 - .015, Y, .032, .0034, .14, d > 1.4)
    for q in ([(1.95, .02), (2.10, -.10), (2.40, -.20), (3.62, -.17), (3.72, .30), (3.50, .60), (2.68, .90), (2.42, .90)], [(.66, -.30), (.98, -.30), (.98, .30), (.66, .30)]): S.line(sdf(q, d, z, .06), .005, .5, 2)      # двері, люк капота
    S.dirt(np.clip(K.n('fus', 34, 8) * .25 + np.interp(d, [.8, 1.6, 4], [0, .25, 0]) - .12, 0, .5) * (z < -.30)); S.dirt(np.clip(-z * .5 - .15 + K.n('fus', 12) * .05, 0, .12))
    for k in ('wtop', 'wbot'):
        S = Skin(K, k); s, c, _ = WW.grid(K, k); q = c * 1.4; mov = (c > .70) & (s > .55) & (s < 5.18); beads(S, s, .105, .012, .09, ((c > .30) & (c < .68) & (s > .5) & (s < 5.15)) | mov); S.line(q - .69 * 1.4, .010, .62, 3, (s > .55) & (s < 5.18)); S.line(q - .41, .004, .3)
        for r in (.55, 2.55, 5.18): S.line(s - r, .008, .6, 2, c > .69)
        for f in (.10, .40, .94): S.rivets(q - f, s, .032, .0036, .15)
        for r in (1.35, 2.6, 3.9): S.line(s - r, .004, .28, 1, c < .68)
        S.area(s > np.interp(c, [0, 1], [5.0, 5.28]), trim); S.dirt(np.clip(K.n(k, 10, 26) * .08 - .02, 0, .12))
    S = Skin(K, 'fin'); s, c, y = WF.grid(K, 'fin'); ch = WF.ch(s); q = c * ch; beads(S, s, .105, .012, .09, (c > .22) & (s > .15)); S.area(c < .20 if ye else c > .62, trim); S.line(q - .60 * ch, .009, .6, 3); flag(S, q - .26 * ch, s - .98, .30, .20)
    for k in ('stt', 'stb'): S = Skin(K, k); s, c, y = WS.grid(K, k); ch = WS.ch(s); q = c * ch; beads(S, s, .105, .012, .09, c > .20); S.line(q - .52 * ch, .009, .6, 3); S.area(s > 1.55, trim)
    K.save(nml=ye)


def wilga_leg(m, s):
    """шасі: труба, за нею плаский обтічник, шарнір, важіль назад до осі колеса, окремий амортизатор і підкоси"""
    A, B = np.array([s * .44, WD(1.80), -.28]), np.array([s * 1.19, WD(1.14), -1.02]); e = (B - A) / np.linalg.norm(B - A); at = lambda f, bk=0., n=0.: A + (B - A) * f + c * bk + nn * n
    c = np.array([0, -1., 0]) - e * -e[1]; c /= np.linalg.norm(c); nn = np.cross(e, c); nn = nn if nn[0] * s > 0 else -nn; N = 8 if Z.LOW else 18
    turn(m, [(.052, -.02), (.052, np.linalg.norm(B - A))], 'trim', tuple(A), tuple(e), N)
    E = [(-.02, .285), (.80, .235), (.86, .22), (.895, .18), (.905, .13), (.905, .02)]; t = .016            # обтічник: задня кромка й заокруглений низ
    for sg in (1, -1):
        P = [at(-.02, .0, sg * t)] + [at(f, w, sg * (t if w < .1 else .006)) for f, w in E]; U = [(.05, .05)] + [(np.clip(f, 0, 1) * .9, .05 + w * 3) for f, w in E]
        for k in range(1, len(P) - 1):
            T = [(P[0], U[0]), (P[k], U[k]), (P[k + 1], U[k + 1])]; T = T if np.cross(P[k] - P[0], P[k + 1] - P[0]) @ nn * sg > 0 else [T[0], T[2], T[1]]; Z.add_tri(m, [q[0] for q in T], [nn * sg] * 3, [Z.uv('main', *q[1]) for q in T])
    for (f0, w0), (f1, w1) in zip(E, E[1:]):
        a, b = at(f0, w0), at(f1, w1); h0, h1 = (t if w < .1 else .006 for w in (w0, w1)); n = np.cross(b - a, nn); n = n / np.linalg.norm(n); n = n if n @ (c + e * (f1 > .8)) > 0 else -n; face(m, [a - nn * h0, b - nn * h1, b + nn * h1, a + nn * h0], n, [Z.uv('main', *u) for u in ((0, .9), (.2, .9), (.2, .95), (0, .95))])
    wx, wy, wz = s * 1.375, WD(1.42), -1.30; X = lambda q: (s * (abs(B[0]) + q), B[1], B[2])
    pipe(m, [X(-.10), X(.10)], .052, 'trim', 16); pipe(m, [X(-.125), X(-.095)], .036, 'steel', 12); pipe(m, [X(.095), X(.125)], .036, 'steel', 12)      # шарнір
    a, b = np.array(X(.0)), np.array([s * 1.21, wy, wz]); u = (b - a) / np.linalg.norm(b - a); v = np.cross(u, (1., 0, 0)); v /= np.linalg.norm(v); R = []
    for f, h, w in ((0, .060, .055), (.12, .062, .055), (.75, .048, .045), (.93, .050, .042), (1.08, .030, .040)): o = a + (b - a) * f; R.append([o + v * h * p + np.array([w * q, 0, 0]) for p, q in ((-1, -.8), (-1, .8), (-.8, 1), (.8, 1), (1, .8), (1, -.8), (.8, -1), (-.8, -1))])
    Z.grid(m, R, lambda p, n_, c_: Z.uv('trim', (p[1] % .4) / .4, (p[2] % .3) / .3), centre=(a + b) / 2, close_j=True); tail = a + (b - a) * 1.08; ring = [np.array(p) for p in R[-1]]
    Z.cap(m, ring, tuple(u), lambda p, q, o: Z.uv('trim', .5, .5))
    pipe(m, [(s * 1.17, wy, wz), (wx + s * .05, wy, wz)], .030, 'steel', 14); tyre(m, wx, wy, wz, .255, .19, 'main')
    if not Z.LOW: turn(m, [(.05, 0), (.115, .006), (.115, .045), (.05, .05)], 'steel', (s * 1.255, wy, wz), (s, 0, 0), 26)                                  # гальмо
    S0, S1 = at(.84, .075, -.055), np.array([s * 1.17, wy - .01, wz + .055]); L = lambda f: tuple(S0 + (S1 - S0) * f)
    pipe(m, [L(0), L(.60)], .034, 'trim', 14); pipe(m, [L(.58), L(1)], .021, 'alu', 12)                      # амортизатор
    if not Z.LOW:
        for k in range(5): pipe(m, [L(.62 + k * .055), L(.64 + k * .055)], .030, 'black', 12)                # гофрований чохол
    for f, q in ((.42, (.47, 1.46, -.32)), (.58, (.16, 1.62, -.57)), (.58, (.20, 1.02, -.52))): pipe(m, [tuple(at(f)), (s * q[0], WD(q[1]), q[2])], .015, 'trim', 10)      # підкоси
    pipe(m, [tuple(at(.10, .0, .02)), tuple(at(.10, .0, .13))], .012, 'trim', 8); pipe(m, [tuple(at(.10, 0, .12)), tuple(at(.10, 0, .145))], .022, 'steel', 10)      # швартувальний палець


def wilga_build():
    m, g = grids(WB, sorted([WD(d) for d in (.42, .44, .47, .53, .62, .8, 1.0, 1.2, 1.29, 1.36, 1.42, 1.48, 1.55, 1.61, 1.67, 1.73, 1.8, 1.86, 1.92, 2.05, 2.25, 2.5, 2.8, 2.95, 3.1, 3.2, 3.3, 3.4, 3.5, 3.65, 3.8, 4.0, 4.2, 4.4, 4.6, 5.0, 5.5, 6.0, 6.5, 7.0, 7.4, 7.75, 7.9)]), 34, (WD(4.75), WD(1.36)), .03, wilga_gl, .03)
    WB.cut(m, WD(7.9), -1, 'main', uvf=lambda p: Z.uv('main', .3, .5)); WW.mesh(m, 14); WF.mesh(m, 10, (1,)); WS.mesh(m, 10); SL.mesh(m, 6)
    for q in (1, -1): a, b = np.array([q * wilga_in(3.74, .68), WD(3.74), .68]), np.array([q * .02, WD(4.57), .235]); o = a + (b - a) * .5; pipe(m, [tuple(a), tuple(b)], .016, 'alu', 10); pipe(m, [tuple(o), (q * wilga_in(4.23, .385), WD(4.23), .385)], .011, 'alu', 8)      # трубки каркаса під заднім склом
    for d, n in ((1.36, -1), (4.72, 1)): WB.cut(m, WD(d), n, 'inner', scale=.94, uvf=lambda p: Z.uv('inner', .5, .06))
    face(m, [(-.46, WD(3.7), -.42), (.46, WD(3.7), -.42), (.50, WD(1.42), -.42), (-.50, WD(1.42), -.42)], (0, 0, 1), [Z.uv('seat', *u) for u in ((0, 0), (.3, 0), (.3, 1), (0, 1))])
    for x in (-.25, .25):
        for d in (2.22, 3.02): m.tris += moved(made(seat, WD(d), -.18, .42, .62, .16), x).tris; box(m, x - .16, x + .16, WD(d) - .05, WD(d) + .36, -.42, -.20, 'black', .01)
        if not Z.LOW: pipe(m, [(x, WD(1.95), -.40), (x, WD(1.98), -.05), (x, WD(2.04), .16)], .012, 'black', 8, bend=.06)
    face(m, [(-.44, WD(1.60), .12), (.44, WD(1.60), .12), (.42, WD(1.56), .46), (-.42, WD(1.56), .46)], (0, -1, .1), [Z.uv('panel', *u) for u in ((0, .33), (1, .33), (1, 1), (0, 1))]); box(m, -.46, .46, WD(1.555), WD(1.42), .10, .47, 'black', .02)
    WB.mesh(m, [WD(q) for q in (.72, .55, .47, .42)], np.linspace(0, 1, 10 if Z.LOW else 25), inset=.004, flip=True, uvf=lambda y, t: Z.uv('black', t * .4, .5)); yc = WD(.50); WB.cut(m, WD(.72), 1, 'dark', 40, lambda p: Z.uv('dark', .5, .5), .985)                                      # двигун: темне нутро, циліндри, жалюзі, редуктор, гвинт
    if not Z.LOW:
        for k in range(9): a = math.pi / 2 + k * 2 * math.pi / 9; turn(m, [(.07, .16), (.085, .18), (.085, .36), (.06, .40), (0, .41)], 'cyl', (0, WD(.64), 0), (math.cos(a), 0, math.sin(a)), 12)
        for k in range(22):                                                                  # стулки жалюзі віялом
            a = k * 2 * math.pi / 22; e, t = np.array([math.cos(a), 0, math.sin(a)]), np.array([-math.sin(a), 0, math.cos(a)]); P = [e * r + t * w * s + np.array([0, yc + .015 * s, 0]) for r, w, s in ((.15, .016, -1), (.465, .046, -1), (.465, .046, 1), (.15, .016, 1))]; sheet(m, P, (0, 1, 0), 'black', .003)
    else: disc(m, (0, yc, 0), .465, 'black')
    turn(m, [(.17, -.10), (.17, .02), (.13, .07), (.095, .13), (.095, .17)], 'steel', (0, yc, 0), (0, 1, 0), 24); yp = WD(.22); turn(m, [(.10, -.10), (.125, -.06), (.125, .06), (.10, .13), (.05, .19), (0, .205)], 'trim', (0, yp, 0), (0, 1, 0), 28)
    ST = [(.07, .075, .075, 60), (.14, .10, .06, 50), (.28, .175, .036, 36), (.45, .205, .026, 27), (.65, .20, .020, 20), (.85, .175, .015, 16), (.95, .14, .012, 14), (.99, .09, .010, 14), (1.0, .03, .006, 14)]
    for a in (1.02, 1.02 + math.pi): blade(m, 1.325, 'prop', ST if not Z.LOW else ST[::2], (0, yp, 0), a)
    box(m, -.15, .15, WD(1.40), WD(.95), -.72, -.54, 'main', .03); box(m, -.12, .12, WD(.945), WD(.94), -.70, -.56, 'black', .004); box(m, -.20, .20, WD(3.05), WD(2.72), -.76, -.52, 'main', .02)       # повітрозабірник і маслорадіатор
    if not Z.LOW:
        for z in np.arange(-.74, -.56, .035): box(m, -.205, .205, WD(3.06), WD(2.71), z, z + .012, 'black', .003)
    for s in (-1, 1):
        wilga_leg(m, s); pipe(m, [(s * .26, WD(1.05), -.46), (s * .27, WD(1.15), -.62), (s * .27, WD(1.34), -.68)], .045, 'steel', 14, bend=.08); pipe(m, [(s * 1.0, WD(7.45), -.20), (s * .04, WD(7.7), -.34)], .014, 'main', 8)      # вихлоп, підкіс стабілізатора
        for x in (1.2, 2.5, 3.8, 5.0): box(m, s * x - .012, s * x + .012, WD(1.95), WD(1.72), 1.03 + x * .017, 1.07 + x * .017, 'main', .004)      # кронштейни передкрилка
        if not Z.LOW:
            pipe(m, [(s * .72, WD(2.12), 1.17), (s * .72, WD(2.12), 1.28)], .035, 'main', 10); turn(m, [(.03, 0), (.035, .02), (.02, .06), (0, .065)], 'lred', (s * 5.5, WD(2.35), 1.20), (s, 0, 0), 12)
            for x in (.9, 2.2, 3.1, 4.6): box(m, s * x - .01, s * x + .01, WD(3.05), WD(2.78), 1.01 + x * .017, 1.07 + x * .017, 'main', .004)
    pipe(m, [(0, WD(7.55), -.26), (0, WD(7.86), -.56), (0, WD(7.94), -.77)], .030, 'main', 12, bend=.05); box(m, -.065, .065, WD(7.98), WD(7.90), -.80, -.76, 'steel', .006); tyre(m, 0, WD(8.0), -.90, .125, .07, 'steel', 22)
    for s in (-1, 1): box(m, s * .055 - .006, s * .055 + .006, WD(8.02), WD(7.93), -.92, -.77, 'steel', .003)
    if not Z.LOW:
        pipe(m, [(0, WD(3.1), 1.18), (0, WD(3.2), 1.75)], .005, 'black', 6); pipe(m, [(0, WD(7.45), 1.64), (0, WD(3.0), 1.22)], .003, 'black', 4, caps=False); pipe(m, [(-4.6, WD(1.8), 1.10), (-4.6, WD(1.30), 1.10)], .010, 'steel', 8)      # антени, трубка Піто
        pipe(m, [(-.16, WD(2.55), -.56), (-.16, WD(2.62), -.80), (.16, WD(2.62), -.80), (.16, WD(2.55), -.56)], .010, 'trim', 8, bend=.03)                  # підніжка
    return stand([m, g], WD(4))


def two(K, name, build, lods):
    """геометрія LOD рахується раз і йде в обидві частини: тіло і скло"""
    def get(i):
        k = build.__name__, Z.LOW
        if k not in CACHE: CACHE[k] = build()
        return CACHE[k][i].tris
    K.export('aircraft/' + name, lambda m: m.tris.extend(get(0)), lods, (), lambda g: g.tris.extend(get(1)))


if __name__ == '__main__':
    only = sys.argv[2] if len(sys.argv) > 2 else ''; L = ((False, 0, 160), (True, 160, 3000))
    if only in ('', 'blanik'):
        for v in ('silver', 'white'): blanik_tex(v); two(GA, 'blanik_' + v, blanik_build, L)
        GA.export('aircraft/glider_trailer', trailer, L, ('GLOBAL_no_blend\t0.5',))
    if only in ('', 'wilga'):
        WI.nml = 'wilga'
        for v in ('yellow', 'red'): wilga_tex(v); two(WI, 'wilga_' + v, wilga_build, L)
