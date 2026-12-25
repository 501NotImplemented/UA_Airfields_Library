"""Маяки системи посадки типу СП-75/СП-80: антенна решітка курсового маяка (navaids/ils_localizer_sp80), щогла глісадного з апаратним контейнером (navaids/ils_glideslope_sp80) і цегляна апаратна (navaids/ils_cabin).

Вигляд - за фото маяків різних летовищ (ecovd.ru, studfile.net, wikimapia.org, navico.kz; лише перегляд).
Припущення: креслень немає; 16 хвильових каналів із кроком 2,4 м, висота стріли 4,2 м, щогла 17 м і антени на 4,3, 8,6 і 12,9 м - оцінка за пропорціями та звичайним розташуванням глісадних антен. Написів немає.
Осі: x праворуч, y до смуги (випромінювання), z вгору. Запуск: python make_ils.py [тека виводу]"""
import math

import numpy as np

import make_airfield_power as PW
import make_skp11 as Z
from airframe import Skin, soft
from asset_kit import Kit, face, sheet, solid, turn, wall
from library_paths import object_path
from make_stand_equipment import box, pipe

LONG = ('red', 'white', 'steel', 'black', 'grey')
K = Kit('ils_sp80', {'band': (0, 0, 1024, 1024), 'stripe': (1024, 0, 1024, 512), 'send': (1024, 512, 512, 512), 'door': (1536, 512, 512, 512), 'conc': (0, 1024, 512, 512), 'roof': (512, 1024, 512, 512), **{k: (1024, 1024 + 64 * i, 1024, 64) for i, k in enumerate(LONG)},
                      'net': (1024, 1344, 192, 192), 'dark': (1220, 1344, 64, 64), 'lred': (1288, 1344, 64, 64), 'sign': (1356, 1344, 128, 128), 'glass': (1488, 1344, 64, 64), 'lamp': (1556, 1344, 64, 64), 'capr': (1624, 1344, 128, 128), 'capw': (1756, 1344, 128, 128)}, 2048, 1536, LONG, 53)
V = np.array
RED, WHITE = (170, 38, 30), (216, 215, 208)
SQ = ((0, 0), (1, 0), (1, 1), (0, 1))


def unit(v): return V(v, float) / np.linalg.norm(v)


def textures():
    K.brick('band', (150, 82, 64), (176, 173, 164), 256, .04); x, y, w, h = K.reg['band']; t = (h - np.arange(h) - .5) / h * 4; b = np.floor(t / .9).astype(int) % 2 == 0; s = K.cut(K.rgb, 'band'); lum = s.mean(-1, keepdims=True) / s.mean()          # цегла, пофарбована смугами по 0,9 м
    zone = np.clip((.65 - t) / .3, 0, 1) + np.clip((t - 2.40) / .25, 0, 1)                    # фарба облазить лише біля цоколя й під карнизом
    wear = np.clip((K.n('band', 1.6, 2) * .5 + K.n('band', 11, 8) * .8 - 2.05 + zone[:, None] * .7) * 2, 0, 1)[..., None]; s[:] = s * wear + (1 - wear) * np.where(b[:, None, None], RED, WHITE) * (.4 + .6 * lum); K.blend('band', np.clip(.45 - t[:, None] * .9 + K.n('band', 26) * .12, 0, .45), (104, 96, 80)); K.blend('band', np.clip(K.n('band', 80, 3) * .5 - .7, 0, .3), (92, 86, 78))
    for k, l, n in (('stripe', 6., 8), ('send', 2.4, 3)):                                     # контейнер: вертикальні смуги й гофр
        K.paint(k, WHITE, 1.9, .06, 65, 0, .25); S = Skin(K, k); w = K.reg[k][2]; u = (np.arange(w)[None] + .5) / w * l * np.ones((K.reg[k][3], 1)); S.area((np.floor(u / l * n) % 2 == 0) * .96, V(RED, float) * (1 + K.n(k, 24)[..., None] * .05)); q = np.abs(u % .24 - .12); S.rel[:] += soft(q - .06, .012) * 3; K.cut(K.rgb, k)[:] *= (1 - .10 * np.exp(-((q - .06) / .012) ** 2))[..., None]
        S.dirt(np.clip(.28 - (K.reg[k][3] - np.arange(K.reg[k][3])[:, None]) / K.reg[k][3] * .5 + K.n(k, 40, 6) * .08, 0, .3), (112, 100, 82))
    K.paint('door', (206, 204, 196), 1.7, .10, 70, 0, .3); K.lines('door', (.012, .98), (.012, .98), 2, .7, 1.2); K.concrete('conc', (150, 146, 136), .45, None, 0); K.fill('roof', (58, 56, 53), 22, 0, .09, .09); K.lines('roof', (.33, .66), (), 3, .75, -1.2)
    for k, c, r, me in (('red', RED, 1.9, 0), ('white', WHITE, 2.0, 0), ('steel', (134, 136, 134), 1.8, 100), ('black', (36, 36, 35), 2.4, 0), ('grey', (126, 130, 128), 1.8, 0)): K.paint(k, c, r, .08, 75, me, .12)
    K.fill('net', (206, 205, 198), 60); n = np.arange(192) % 16; K.cut(K.alpha, 'net')[:] = np.where((n[:, None] < 4) | (np.arange(192)[None] % 48 < 4), 255, 10)
    K.fill('dark', (15, 15, 14), 12); K.fill('lred', (172, 26, 20), 200); K.fill('glass', (50, 60, 66), 235); K.fill('lamp', (228, 224, 208), 200); K.fill('sign', (222, 182, 34), 110); K.paint('capr', RED, 2.2, .06, 80); K.paint('capw', WHITE, 1.6, .04, 85)
    def tri(d, w, h): d.polygon([(w * .5, h * .07), (w * .96, h * .92), (w * .04, h * .92)], outline=(22, 22, 22), width=6); d.polygon([(w * x, h * y) for x, y in ((.55, .26), (.36, .60), (.49, .60), (.42, .86), (.66, .50), (.52, .50), (.62, .30))], fill=(22, 22, 22))
    K.draw('sign', tri); K.save(alpha=True)


def bar(m, a, b, r, cuts=((1., 'white'),), n=10):
    """труба зі смугами: cuts - (частка кінця ділянки, фарба)"""
    a, b = V(a, float), V(b, float); t0 = 0
    for t, p in cuts: pipe(m, [tuple(a + (b - a) * t0), tuple(a + (b - a) * t)], r, p, 4 if Z.LOW else n, caps=t0 == 0 or t == 1); t0 = t


def post(m, x, y, h, e, cuts):
    z0 = .16
    for z, p in cuts: box(m, x - e, x + e, y - e, y + e, z0, z * h, p, .006); z0 = z * h


def lamp(m, x, y, z):
    """загороджувальний вогонь на короткому стояку"""
    turn(m, [(.045, 0), (.045, .05), (.07, .06), (.07, .10), (.05, .11)], 'grey', (x, y, z), n=14); turn(m, [(.058, .10), (.062, .16), (.055, .24), (.03, .28), (0, .29)], 'lred', (x, y, z), n=16)


# ---------------------------------------------------------------- курсовий маяк
N, DX, ZB = 16, 2.4, 4.20


def element(m, x):
    """опора з двома підкосами й стрілою: сітчастий рефлектор, вібратор у кожусі, три директори"""
    lo = Z.LOW; post(m, x, 0, ZB - .04, .055, ((.28, 'red'), (.78, 'white'), (1, 'red'))); P = lambda y, z: (x, y, z)
    bar(m, P(-1.30, .16), P(1.25, ZB - .04), .042, ((.30, 'red'), (.66, 'white'), (1, 'red'))); bar(m, P(0, 2.15), P(1.02, ZB - .04), .034, ((.45, 'white'), (1, 'red')), 8)
    for z in (1.15, 2.60): y = -1.30 + 2.55 * (z - .16) / (ZB - .20); bar(m, P(y, z), P(0, z), .026, n=8)
    if not lo:
        for y in (-1.30, 0): box(m, x - .13, x + .13, y - .13, y + .13, .10, .165, 'steel', .006); [turn(m, [(.015, 0), (.015, .03), (0, .032)], 'steel', (x + p * .10, y + q * .10, .165), n=6) for p in (-1, 1) for q in (-1, 1)]
        box(m, x - .075, x + .075, -.075, .075, ZB - .10, ZB - .035, 'steel', .005); box(m, x - .06, x + .06, .95, 1.32, ZB - .07, ZB - .035, 'steel', .005)
    bar(m, P(-.75, ZB), P(3.10, ZB), .045, n=12)
    y, w, z0, z1 = -.74, .52, ZB - .42, ZB + .46                                              # рефлектор: рама із сіткою
    for s in (-1, 1): bar(m, (x + s * w, y, z0), (x + s * w, y, z1), .014, n=6)
    for z in (z0, ZB, z1): bar(m, (x - w, y, z), (x + w, y, z), .014, n=6)
    sheet(m, [(x + w, y, z0), (x - w, y, z0), (x - w, y, z1), (x + w, y, z1)], (0, 1, 0), 'net', .006)
    if not lo: bar(m, P(y, z1), P(-.25, ZB + .04), .010, n=6); bar(m, P(y, z0), P(-.25, ZB - .04), .010, n=6)
    if lo: box(m, x - .56, x + .56, -.14, .24, ZB - .12, ZB + .12, 'white', .04)
    else:                                                                                    # кожух вібратора: плаский, загострений уперед
        for s in (-1, 1): turn(m, [(.145, 0), (.135, .40), (.10, .52), (.04, .57), (0, .575)], 'capw', (x, .05, ZB), (s, 0, 0), 20)
        box(m, x - .09, x + .09, -.12, .22, ZB - .17, ZB + .17, 'white', .02); pipe(m, [P(-.02, ZB - .16), P(-.02, ZB - .34), P(-.07, ZB - .50), P(-.07, 3.25)], .016, 'black', 8, bend=.08)
    for y, l in ((1.05, .46), (2.00, .43), (2.95, .40)):                                     # директори з червоними наконечниками
        bar(m, (x - l, y, ZB + .05), (x + l, y, ZB + .05), .030, n=8)
        for s in (-1, 1): turn(m, [(.036, -.03), (.040, 0), (.036, .03), (.016, .045), (0, .05)], 'capr', (x + s * l, y, ZB + .05), (s, 0, 0), 14)
        if not lo: box(m, x - .05, x + .05, y - .04, y + .04, ZB - .05, ZB + .085, 'steel', .005)


def localizer(m):
    L = (N - 1) * DX / 2; lo = Z.LOW
    for k in range(N): element(m, -L + k * DX)
    a, n = L + .95, 8                                                                        # бетонна основа плитами
    for i in range(n): x0 = -a + 2 * a * i / n; solid(m, x0 + .01, x0 + 2 * a / n - .01, -1.75, .55, -.25, .10 + .004 * (i % 2), 'conc', (4.8, 4.8))
    for y in (-1.30, 0): box(m, -a + .15, a - .15, y - .07, y + .07, .09, .135, 'white', .008)
    for x0 in np.arange(-L - .35, L + .3, 4.): x1 = min(x0 + 4., L + .35); box(m, x0, x1, -.15, -.055, 3.05, 3.23, 'white', .01)                       # поздовжній короб фідерів
    for x0 in np.arange(-L - .2, L + .15, 4.): x1 = min(x0 + 4., L + .2); bar(m, (x0, -.07, 1.75), (x1, -.07, 1.75), .028, n=8)
    if not lo:
        for x in (-L, -L / 2 - DX / 4, L / 2 + DX / 4, L): q = x - math.copysign(DX / 2, x) if abs(x) == L else x; bar(m, (q - DX / 2, 0, .25), (q + DX / 2, 0, 1.72), .020, n=6); bar(m, (q + DX / 2, 0, .25), (q - DX / 2, 0, 1.72), .020, n=6)       # хрестові розтяжки
        for x in (-DX / 2 - .45, DX / 2 + .45): box(m, x - .30, x + .30, -.34, -.14, 1.30, 2.10, 'grey', .015); box(m, x - .26, x + .26, -.355, -.335, 1.34, 2.06, 'grey', .006); box(m, x + .17, x + .20, -.375, -.35, 1.64, 1.76, 'steel', .003); [pipe(m, [(x + q, -.24, 1.31), (x + q, -.24, .08)], .022, 'black', 8) for q in (-.14, 0, .14)]; pipe(m, [(x, -.20, 2.09), (x, -.16, 2.6), (x, -.12, 3.06)], .020, 'black', 8); box(m, x - .28, x + .28, -.19, -.05, 1.72, 1.78, 'steel', .006)
    for x in (-L, L): pipe(m, [(x, 0, ZB - .05), (x, 0, ZB + .42)], .020, 'grey', 8); lamp(m, x, 0, ZB + .42)


# ---------------------------------------------------------------- глісадний маяк
HM, E = 17.0, .36


def mast(m):
    """ґратчаста щогла квадратного перерізу: секції по черзі червоні й білі, розкоси, трап, три антени, відтяжки"""
    lo = Z.LOW; step = 1.0625; n = round(HM / step); C = ((-1, -1), (1, -1), (1, 1), (-1, 1)); col = lambda k: 'red' if k // 2 % 2 == 0 else 'white'
    solid(m, -.75, .75, -.75, .75, -.40, .25, 'conc', (2., 2.))
    for k in range(0, n, 2):
        z0, z1 = .25 + k * step, .25 + (k + 2) * step
        for p, q in C: bar(m, (p * E, q * E, z0), (p * E, q * E, z1), .032, ((1, col(k)),), 8)
        if not lo: [box(m, p * E - .05, p * E + .05, q * E - .05, q * E + .05, z0 - .012, z0 + .012, 'steel', .003) for p, q in C]
    for k in range(n + 1):
        z = .25 + k * step
        for i in range(4):
            (a, b), (c, d) = C[i], C[(i + 1) % 4]; bar(m, (a * E, b * E, z), (c * E, d * E, z), .018, ((1, col(min(k, n - 1))),), 6) if not lo or k % 2 == 0 else None
            if k < n and not lo: (a, b, c, d) = (a, b, c, d) if k % 2 else (c, d, a, b); bar(m, (a * E, b * E, z), (c * E, d * E, z + step), .015, ((1, col(k)),), 6)
            elif k < n and k % 2 == 0: bar(m, (a * E, b * E, z), (c * E, d * E, z + 2 * step), .018, ((1, col(k)),), 6)
    top = .25 + n * step
    for z in (4.3, 8.6, 12.9): antenna(m, z)
    if not lo:
        for s in (-1, 1): pipe(m, [(s * .19, -E - .10, .30), (s * .19, -E - .10, top)], .014, 'steel', 6)      # трап ззаду
        for z in np.arange(.55, top - .05, .33): pipe(m, [(-.19, -E - .10, z), (.19, -E - .10, z)], .010, 'steel', 5)
        for k in range(1, n, 2): z = .25 + k * step; [pipe(m, [(s * .19, -E - .10, z), (s * .19, -E, z)], .010, 'steel', 5) for s in (-1, 1)]
        pipe(m, [(E - .07, -.10, .20), (E - .07, -.10, 12.7)], .020, 'black', 8); pipe(m, [(E - .07, -.02, .20), (E - .07, -.02, 8.4)], .020, 'black', 8); pipe(m, [(E - .07, .06, .20), (E - .07, .06, 4.1)], .020, 'black', 8)
    box(m, -E - .04, E + .04, -E - .04, E + .04, top - .02, top + .02, 'grey', .005)
    for s in (-1, 1): lamp(m, s * .25, s * .25, top + .02); lamp(m, s * (E + .07), s * (E + .07), 8.6) if not lo else None
    if not lo: [pipe(m, [(s * E, s * E, 8.57), (s * (E + .07), s * (E + .07), 8.57), (s * (E + .07), s * (E + .07), 8.62)], .018, 'grey', 6, bend=.02) for s in (-1, 1)]
    for p, q in C:                                                                           # відтяжки в два яруси з анкерами
        A = V([p * 6.4, q * 6.4, .22]); solid(m, A[0] - .25, A[0] + .25, A[1] - .25, A[1] + .25, -.30, .12, 'conc', (2., 2.)); box(m, A[0] - .03, A[0] + .03, A[1] - .03, A[1] + .03, .10, .28, 'steel', .005)
        for z in (9.28, 16.2):
            B = V([p * (E + .02), q * (E + .02), z]); d = unit(B - A); pipe(m, [tuple(A), tuple(B)], .008 if not lo else .012, 'steel', 4)
            if not lo: turn(m, [(.010, 0), (.026, .03), (.026, .34), (.010, .37)], 'steel', tuple(A + d * .35), tuple(d), 10)


def antenna(m, z):
    """антена: червоний напівциліндричний кожух завдовжки 1,9 м на кронштейнах перед щоглою"""
    L, y = .95, E + .34; th = np.linspace(-math.pi / 2, math.pi / 2, 4 if Z.LOW else 13); S = [(y - .10, z - .17)] + [(y + .16 * math.cos(t), z + .17 * math.sin(t)) for t in th] + [(y - .10, z + .17)]
    Z.rext(m, S, -L, L, .015, lambda p, n, c: Z.uv('red', ((p[0] + L) / 4) % 1, .1 + .8 * (p[2] - z + .17) / .34), 'x', 1) if not Z.LOW else Z.rext(m, S, -L, L, 0, lambda p, n, c: Z.uv('red', (p[0] + L) / 4, .5), 'x', 0)
    for s in (-1, 1):
        box(m, s * .30 - .03, s * .30 + .03, -E, y - .09, z - .05, z + .05, 'white', .006)
        if not Z.LOW: bar(m, (s * .30, E, z - .42), (s * .30, y - .10, z - .06), .014, n=6); box(m, s * .30 - .07, s * .30 + .07, y - .125, y - .095, z - .12, z + .12, 'steel', .004)
    if not Z.LOW: pipe(m, [(.18, y - .10, z - .08), (.24, E + .06, z - .14), (E - .07, 0, z - .24)], .014, 'black', 8, bend=.06)


def container(m, x0=1.5, y0=-2.9):
    """апаратний контейнер 6 x 2,4 x 2,5 м у вертикальних смугах на бетонних опорах"""
    L, W, H, z = 6., 2.4, 2.5, .40; x1, y1, t = x0 + L, y0 + W, z + H; lo = Z.LOW
    wall(m, (x0, y0, z), (1, 0, 0), L, H, 'stripe', (L, H)); wall(m, (x1, y1, z), (-1, 0, 0), L, H, 'stripe', (L, H)); wall(m, (x1, y0, z), (0, 1, 0), W, H, 'send', (W, H)); wall(m, (x0, y1, z), (0, -1, 0), W, H, 'send', (W, H))
    face(m, [(x0, y1, z), (x1, y1, z), (x1, y0, z), (x0, y0, z)], (0, 0, -1), [Z.uv('roof', *q) for q in SQ]); face(m, [(x0, y0, t), (x1, y0, t), (x1, y1, t), (x0, y1, t)], (0, 0, 1), [Z.uv('roof', *q) for q in SQ])
    for y in (y0, y1): box(m, x0 - .03, x1 + .03, y - .03, y + .03, t - .10, t + .03, 'white', .008); box(m, x0 - .03, x1 + .03, y - .03, y + .03, z - .06, z + .06, 'grey', .008)
    for x in (x0, x1):
        box(m, x - .03, x + .03, y0, y1, t - .10, t + .03, 'white', .008); box(m, x - .03, x + .03, y0, y1, z - .06, z + .06, 'grey', .008)
        for y in (y0, y1): box(m, x - .035, x + .035, y - .035, y + .035, z, t, 'white', .008)
    for x in (x0 + .6, (x0 + x1) / 2, x1 - .6): [solid(m, x - .2, x + .2, y - .25, y + .25, -.25, z - .05, 'conc', (2., 2.)) for y in (y0 + .25, y1 - .25)]
    d = x0 + .75; PW.leaf(m, d, d + .90, z + .10, z + 2.10, y0 - .012, 'door', 'white', -1); PW.bolt(m, d + .45, y0 - .046, z + 1.45, .17)
    for a, b, w, g in ((x0 + 3.0, 1.45, 1.3, .70),): box(m, a, a + w, y0 - .34, y0 + .02, b, b + g, 'white', .02); turn(m, [(.27, 0), (.27, .012), (.24, .016), (0, .016)], 'dark', (a + .42, y0 - .34, b + g / 2), (0, -1, 0), 26); [turn(m, [(r, 0), (r + .012, 0), (r + .012, .008), (r, .008)], 'grey', (a + .42, y0 - .357, b + g / 2), (0, -1, 0), 24) for r in (.06, .13, .20, .262)] if not lo else None; [box(m, a + q - .02, a + q + .02, y0 - .34, y0 + .01, b - .05, b, 'steel', .004) for q in (.2, w - .2)]
    if lo: return
    pipe(m, [(d + .80, y0 - .045, z + 1.0), (d + .80, y0 - .09, z + 1.0), (d + .80, y0 - .09, z + 1.16), (d + .80, y0 - .045, z + 1.16)], .009, 'steel', 8, bend=.015); PW.louvre(m, x0 + 4.75, x0 + 5.35, z + 1.6, z + 2.0, y0 - .012, 'white', 7)
    box(m, d - .05, d + .95, y0 - .80, y0 - .03, z - .03, z, 'steel', .006); box(m, d, d + .90, y0 - 1.08, y0 - .82, .16, .19, 'steel', .006); [box(m, d + q, d + q + .03, y0 - 1.05, y0 - .05, .02, .16, 'steel', .004) for q in (.05, .82)]; [box(m, d + q, d + q + .03, y0 - .75, y0 - .70, .02, z - .03, 'steel', .004) for q in (.05, .82)]
    pipe(m, [(d + .45, y0, z + 2.28), (d + .45, y0 - .12, z + 2.28), (d + .45, y0 - .12, z + 2.24)], .012, 'black', 8, bend=.03); turn(m, [(.07, -.09), (.085, -.06), (.05, 0), (.03, .03), (0, .03)], 'black', (d + .45, y0 - .12, z + 2.23), n=18); turn(m, [(0, -.14), (.05, -.13), (.064, -.085)], 'lamp', (d + .45, y0 - .12, z + 2.23), n=16)
    pipe(m, [(E - .07, -.06, .30), (.75, -.5, .30), (x0 - .10, y1 - .5, .55), (x0 + .02, y1 - .5, .62)], .045, 'black', 10, bend=.15); pipe(m, [(x1 + .05, y0 + .3, .02), (x1 + .05, y0 + .3, .60), (x1 - .01, y0 + .3, .62)], .010, 'steel', 6)


def glideslope(m): mast(m); container(m)


# ---------------------------------------------------------------- цегляна апаратна
def cabin(m):
    """будка 6 x 3,2 м із цегли в червоно-білих смугах: дах із виносом, вікно, двері, кондиціонер, ґанок; двері на -y"""
    X, Y, H, z = 3.0, 1.6, 2.95, .25; lo = Z.LOW; t = (4., 4.); D, Wn = (.60, 1.60, 0, 2.05), (3.6, 4.7, 1.0, 2.0)
    solid(m, -X - .12, X + .12, -Y - .12, Y + .12, -.35, z, 'conc', (4., 4.)); off = (0, 0); wall(m, (-X, -Y, z), (1, 0, 0), 2 * X, H - z, 'band', t, holes=[D, Wn], off=off); wall(m, (X, Y, z), (-1, 0, 0), 2 * X, H - z, 'band', t, off=off)
    for s in (-1, 1): wall(m, (s * X, -s * Y, z), (0, s, 0), 2 * Y, H - z, 'band', t, off=off)
    q = .11
    for u0, u1, v0, v1 in (D, Wn):                                                            # укоси прорізів
        a, b, c, e = -X + u0, -X + u1, z + v0, z + v1; wall(m, (a, -Y, c), (0, 1, 0), q, v1 - v0, 'band', t, off=(0, v0)); wall(m, (b, -Y + q, c), (0, -1, 0), q, v1 - v0, 'band', t, off=(0, v0)); face(m, [(a, -Y, e), (b, -Y, e), (b, -Y + q, e), (a, -Y + q, e)], (0, 0, -1), [Z.uv('conc', *w) for w in ((0, 0), (.3, 0), (.3, .04), (0, .04))]); face(m, [(a, -Y, c), (b, -Y, c), (b, -Y + q, c), (a, -Y + q, c)], (0, 0, 1), [Z.uv('conc', *w) for w in ((0, 0), (.3, 0), (.3, .04), (0, .04))])
    d = -X + D[0]; PW.leaf(m, d + .01, d + .99, z + .02, z + 2.03, -Y + .10, 'door', 'grey', -1); PW.bolt(m, d + .5, -Y + .066, z + 1.4, .18); a, b, c, e = -X + Wn[0], -X + Wn[1], z + Wn[2], z + Wn[3]
    face(m, [(a, -Y + q - .01, c), (b, -Y + q - .01, c), (b, -Y + q - .01, e), (a, -Y + q - .01, e)], (0, -1, 0), [Z.uv('glass', *w) for w in SQ]); [box(m, x - .03, x + .03, -Y + .06, -Y + q, c, e, 'white', .006) for x in (a + .03, (a + b) / 2, b - .03)]; [box(m, a, b, -Y + .06, -Y + q, w - .03, w + .03, 'white', .006) for w in (c + .03, e - .03)]; box(m, a - .06, b + .06, -Y - .06, -Y + .02, c - .05, c, 'grey', .006)
    if not lo: [pipe(m, [(x, -Y + .03, c), (x, -Y + .03, e)], .008, 'steel', 6) for x in np.linspace(a, b, 9)[1:-1]]; [pipe(m, [(a, -Y + .03, w), (b, -Y + .03, w)], .008, 'steel', 6) for w in (c + .33, c + .67)]                          # ґрати
    o = .35; box(m, -X - o, X + o, -Y - o, Y + o, H, H + .16, 'grey', .01); face(m, [(-X - o + .04, -Y - o + .04, H + .164), (X + o - .04, -Y - o + .04, H + .164), (X + o - .04, Y + o - .04, H + .164), (-X - o + .04, Y + o - .04, H + .164)], (0, 0, 1), [Z.uv('roof', *w) for w in SQ])       # дах
    solid(m, d - .15, d + 1.15, -Y - 1.10, -Y - .11, -.2, z - .02, 'conc', (4., 4.)); solid(m, d - .15, d + 1.15, -Y - 1.42, -Y - 1.10, -.2, z - .14, 'conc', (4., 4.))
    x = X - .95; box(m, x, x + .80, -Y - .32, -Y + .02, 1.9, 2.45, 'white', .02); turn(m, [(.22, 0), (.22, .012), (0, .014)], 'dark', (x + .28, -Y - .32, 2.175), (0, -1, 0), 24); [box(m, x + w - .02, x + w + .02, -Y - .33, -Y + .01, 1.86, 1.90, 'steel', .004) for w in (.12, .68)]
    if lo: return
    [turn(m, [(r, 0), (r + .012, 0), (r + .012, .008), (r, .008)], 'grey', (x + .28, -Y - .335, 2.175), (0, -1, 0), 22) for r in (.06, .13, .205)]; pipe(m, [(d + .88, -Y + .06, z + 1.0), (d + .88, -Y + .015, z + 1.0), (d + .88, -Y + .015, z + 1.16), (d + .88, -Y + .06, z + 1.16)], .009, 'steel', 8, bend=.015)
    w = d + .5; pipe(m, [(w, -Y, z + 2.36), (w, -Y - .12, z + 2.36), (w, -Y - .12, z + 2.32)], .012, 'black', 8, bend=.03); turn(m, [(.07, -.09), (.085, -.06), (.05, 0), (.03, .03), (0, .03)], 'black', (w, -Y - .12, z + 2.31), n=18); turn(m, [(0, -.14), (.05, -.13), (.064, -.085)], 'lamp', (w, -Y - .12, z + 2.31), n=16)
    for x in (-1.6, 1.4): turn(m, [(.10, 0), (.10, .20), (.17, .21), (.17, .24), (0, .32)], 'grey', (x, .4, H + .15), n=20)      # грибки вентиляції
    for y in (-.9, .9): box(m, X - .004, X + .02, y - .20, y + .20, 2.30, 2.50, 'dark', .003)
    for k, y in enumerate((.3, .42, .54)): pipe(m, [(X + .05, y, .24), (X + .05, y, 1.5)], .030, 'steel', 8)
    box(m, X - .002, X + .18, .16, .68, 1.48, 2.10, 'grey', .012); box(m, X + .178, X + .188, .19, .65, 1.51, 2.07, 'grey', .003); pipe(m, [(X + .02, -1.45, .24), (X + .02, -1.45, .7), (X - .01, -1.45, .72)], .010, 'steel', 6)


def lit(path, pts):
    """загороджувальні вогні в кожному LOD"""
    p = object_path(path + '.obj'); o = []
    for l in open(p, encoding='utf8').read().split('\n'): o += [l] + (['LIGHT_NAMED\tobs_red_night\t%.3f %.3f %.3f' % (x, z, -y) for x, y, z in pts] if l.startswith('ATTR_LOD') else [])
    open(p, 'w', encoding='utf8', newline='\n').write('\n'.join(o))


def main():
    textures(); L = (N - 1) * DX / 2; far = ((False, 0, 350), (True, 350, 5000))
    K.export('navaids/ils_localizer_sp80', localizer, lods=far, header=('GLOBAL_no_blend\t0.5',)); lit('navaids/ils_localizer_sp80', [(s * L, 0, ZB + .62) for s in (-1, 1)])
    K.export('navaids/ils_glideslope_sp80', glideslope, lods=far); lit('navaids/ils_glideslope_sp80', [(s * .25, s * .25, HM + .47) for s in (-1, 1)] + [(s * (E + .07), s * (E + .07), 8.8) for s in (-1, 1)])
    K.export('navaids/ils_cabin', cabin, lods=((False, 0, 250), (True, 250, 3000)))


if __name__ == '__main__': main()
