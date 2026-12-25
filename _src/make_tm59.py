"""Теплова машина для очищення смуги від льоду: вантажівка КрАЗ, спереду на рамі підвішено турбореактивний двигун із плоским соплом (vehicles/thermal_truck_*).

Будова двигуна, підвіски, сопла й цистерни - за чотирма фото машин ТМ-59МГ на шасі КрАЗ (лише перегляд); масштаб із бокового фото за колісною базою.
Кабіна, капот і шасі - КрАЗ-258 з make_tz22.py (без сідла). Припущення: на фото кабіни КрАЗ-255Б1 і 260, тут 258; навісне обладнання двигуна,
насосний відсік і розкладка шлангів узагальнені; похибка довжини навісної частини до 10 %. Напис лише «ВОГНЕНЕБЕЗПЕЧНО».
Атлас 2048 x 2048: верхня половина - машина (make_apa5d.textures), нижня - ділянки Kit. Осі: x праворуч, y вперед, z вгору; у файлі y = 0 біля центра кабіни.
Запуск: python make_tm59.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import make_tz22 as T
import make_skp11 as Z
from airframe import Skin, sdf, soft
from asset_kit import Kit, Mesh, face, turn
from library_paths import object_path, texture_path
from make_stand_equipment import box, pipe
from tileable import normal_map
from xpobj import write_obj8

A = T.A; TREG = A.REG
REG = {'tankR': (0, 1024, 900, 420), 'tankL': (0, 1448, 900, 420), 'tankE': (904, 1024, 420, 420), 'eng': (1328, 1024, 720, 300), 'can': (1328, 1328, 720, 120), 'pipe': (904, 1448, 720, 300), 'noz': (904, 1752, 900, 290),
       'frame': (0, 1872, 900, 64), 'steel': (0, 1940, 600, 40), 'iron': (0, 1984, 600, 60), 'blk': (604, 1940, 296, 104), 'lamp': (1628, 1452, 128, 128), 'dark': (1760, 1452, 64, 64), 'lred': (1828, 1452, 64, 64), 'orange': (1896, 1452, 64, 64), 'white': (1628, 1584, 400, 80)}
K = Kit('tm59', REG, 2048, 2048, ('frame', 'steel', 'iron', 'blk', 'white'), 59)
PAL = {'orange': {'cab': (208, 92, 24), 'body': (208, 92, 24), 'rim': (50, 50, 48), 'ink': (236, 234, 226), 'wear': .7}, 'khaki': {'cab': (84, 92, 60), 'body': (84, 92, 60), 'rim': (58, 62, 48), 'ink': (222, 222, 212)}}
TY0, TL, TZ, TA, TB = 7.98, 3.42, 1.98, .96, .66                                              # цистерна: задок, довжина, вісь, півосі перерізу
EZ, SHIFT = 1.30, 12.6                                                                        # вісь двигуна над землею; зсув початку координат


def grid(k, L, H): w, h = REG[k][2:]; return np.meshgrid((np.arange(w) + .5) / w * L, H - (np.arange(h) + .5) / h * H)


def around(k, l): u, t = grid(k, 1., l); return t, u                                       # тіло обертання: u - вздовж осі, v - по колу


def text(k, s, u0, u1, v0, v1, ink, a=.92):
    """напис трафаретом у частках ділянки"""
    X, Y, w, h = REG[k]; f = ImageFont.truetype(T.FONT, 120); f.set_variation_by_axes([600, 80]); b = f.getbbox(s); im = Image.new('L', (b[2] - b[0] + 8, b[3] - b[1] + 8), 0); ImageDraw.Draw(im).text((4 - b[0], 4 - b[1]), s, font=f, fill=255)
    W, H = int((u1 - u0) * w), int((v1 - v0) * h); m = np.zeros((h, w)); y = int((1 - v1) * h); x = int(u0 * w); m[y:y + H, x:x + W] = np.asarray(im.resize((W, H), Image.LANCZOS)) / 255.; K.blend(k, m * a * np.clip(1.1 - np.abs(K.n(k, 1.5)) * .12, 0, 1), ink)


def marks(d, rel, P):
    x, y, w, h = TREG['bumper']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=(30, 30, 29))
    for k in range(0, 27, 2): d.rectangle([x + k * w / 27, y, x + (k + 1) * w / 27, y + h - 1], fill=(226, 224, 214))
    x, y, w, h = TREG['plate']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=(112, 114, 110))
    for i in range(0, w, 8):
        for j in range(0, h, 8): q = 2 if (i + j) // 8 % 2 else -2; d.line([(x + i + 2, y + j + 4 - q), (x + i + 6, y + j + 4 + q)], fill=(150, 152, 148), width=1)


NAME, TXT = 'thermal_truck', {'tankR': (.525, .845), 'tankL': (.155, .475)}                                        # назва текстур і місце напису; make_wind_machine ставить свої


def textures(v):
    P = PAL[v]; c = np.array(P['body'], float); A.R, A.AXF, A.AXM, A.AXR = T.R, T.AXF, T.AXM, T.AXR; Z.REG, Z.W, Z.H = TREG, 2048, 2048
    A.textures(v, NAME, PAL, marks, T.YR, T.ZR, T.CAB0); K.rel[:] = 0; K.metal[:] = 0; K.gloss[:] = 50
    for k in ('tankR', 'tankL'):
        K.paint(k, c, 2.2, .06, 95, 0, .30); S = Skin(K, k); u, t = grid(k, TL, 2.55)
        for a in (.06, 1.16, 2.26, 3.36): S.line(u - a, .007, .3, -1.6)
        S.line(t - 1.28, .006, .22, -1.2, mask=u > .06); S.dirt(np.clip((.75 - t) * .35 + K.n(k, 24, 8) * .06, 0, .35), (104, 96, 82)); text(k, 'ВОГНЕНЕБЕЗПЕЧНО', *TXT[k], .50, .575, P['ink'])
    K.paint('tankE', c, 2.2, .08, 90, 0, .25); S = Skin(K, 'tankE'); u, t = grid('tankE', 2 * TA, 2 * TB); q = np.hypot((u - TA) / TA, (t - TB) / TB)
    if v == 'orange': S.area(soft(.93 - q, .02) * soft(.075 - np.abs((np.abs(u - TA) * 1.0 + t) % .30 - .15), .006) * .92, (176, 30, 24))
    S.line((q - .95) * .7, .006, .35, 1.4); S.line(u - TA, .010, .3, -1.4)
    # двигун: темна лита оболонка з фланцями, трубками й кабелями
    K.paint('eng', (84, 86, 84), 1.9, .06, 110, 120, .15); S = Skin(K, 'eng'); u, t = around('eng', 3.9)
    for a in (.10, .26, .52, .74, .93): S.line(t - a, .010, .55, -2.2); S.rivets(t - a - .022, u, .065, .007, .5)
    for i in range(18): a = i * 3.9 / 18 + .05; S.line(u - a, .008, .3, -1.2, mask=(t > .26) & (t < .74))
    for i in range(16): y0 = K.rng.uniform(.05, .95); S.line(t - y0 - .05 * np.sin(u * K.rng.uniform(1, 4) + i), .009, .7, -2.6, mask=(u > (r := K.rng.uniform(0, 3))) & (u < r + .8))
    S.dirt(np.clip(K.n('eng', 18) * .16 + .18, 0, .6), (30, 28, 26))
    K.paint('can', (176, 174, 166), 2.1, .04, 140, 160); S = Skin(K, 'can'); u, t = around('can', .85)
    for a in (.10, .34, .62, .88): S.line(t - a, .016, .4, -1.8)
    S.area(np.clip((t - .55) * 1.1, 0, .5), (120, 92, 70)); S.dirt(np.clip(K.n('can', 12) * .1 + .05, 0, .3), (60, 54, 48))
    for k, hi in (('pipe', .55), ('noz', .35)):
        K.paint(k, (124, 66, 36), 1.4, .04, 60, 90, 0); S = Skin(K, k); K.blend(k, np.clip(K.n(k, 30, 14) * .35 + hi * .5, 0, .8), (92, 46, 28)); K.blend(k, np.clip(K.n(k, 10) * .35 - .25, 0, .6), (166, 96, 52)); K.blend(k, np.clip(K.n(k, 40, 10) * .4 - .35, 0, .7), (54, 42, 38)); K.cut(K.rel, k)[:] += K.n(k, 2) * .15
    S = Skin(K, 'pipe'); u, t = around('pipe', 2.9)
    for a in (.03, .30, .64, .97): S.line(t - a, .008, .5, -1.8); S.rivets(t - a - .02, u, .09, .006, .5)
    K.paint('frame', c, 1.9, .07, 85, 0, .25); K.paint('steel', (146, 146, 142), 2.2, .04, 140, 150); K.paint('iron', (110, 58, 34), 1.4, .04, 50, 60); K.paint('blk', (36, 36, 35), 2.0, .12, 60); K.paint('white', (206, 204, 196), 1.8, .05, 90, 0, .3)
    for k, q, g in (('dark', (16, 16, 15), 12), ('lred', (164, 24, 18), 200), ('orange', (222, 116, 20), 200)): K.fill(k, q, g)
    K.fill('lamp', (206, 210, 208), 235); u, t = grid('lamp', 2, 2); S = Skin(K, 'lamp'); [S.line(u % .16 - .08, .012, .14, .6)]; S.area(soft(np.hypot(u - 1, t - 1) - .96, .03), (40, 40, 38))
    f = texture_path(NAME + '_%s.png' % v); im = np.asarray(Image.open(f)).copy(); im[1024:, :, :3] = K.rgb[1024:].clip(0, 255); im[1024:, :, 3] = 255; Image.fromarray(im, 'RGBA').save(f, optimize=True)
    if v == 'khaki':                                                                          # карта нормалей спільна
        f = texture_path(NAME + '_NML.png'); nm = np.asarray(Image.open(f)).copy(); q = np.asarray(normal_map(K.rel, K.gloss, 0)).copy(); q[..., 2] = K.metal.clip(0, 255); nm[1024:] = q[1024:]; Image.fromarray(nm, 'RGBA').resize((1024, 1024), Image.BOX).save(f, optimize=True)


# ---------------------------------------------------------------- геометрія
def skin(m, P, N, U, close=False):
    """сітка точок P[i][j] з нормалями N лицем у бік нормалі"""
    for i in range(len(P) - 1):
        n = len(P[0])
        for j in range(n if close else n - 1):
            q = [(i, j), (i, (j + 1) % n), (i + 1, (j + 1) % n), (i + 1, j)]
            for a, b, c in ((0, 1, 2), (0, 2, 3)):
                p = [P[q[e][0]][q[e][1]] for e in (a, b, c)]; nn = [N[q[e][0]][q[e][1]] for e in (a, b, c)]; w = [U(q[e][0], j + (q[e][1] != j)) for e in (a, b, c)]
                if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) > 1e-9: Z.add_tri(m, p, nn, w)


def tank(m):
    lo = Z.LOW; n = 10 if lo else 28; D = [(-.13, .0), (-.118, .34), (-.08, .68), (-.035, .90), (0, 1.0)] if not lo else [(-.11, 0), (0, 1.)]
    for s, k in ((1, 'tankR'), (-1, 'tankL')):                                                # борт: від низу до верху
        th = np.linspace(-math.pi / 2, math.pi / 2, n // 2 + 1); ys = (0, TL); P = [[np.array([s * TA * math.cos(a), TY0 + y, TZ + TB * math.sin(a)]) for a in th] for y in ys]
        N = [[np.array([s * math.cos(a) / TA, 0, math.sin(a) / TB]) / math.hypot(math.cos(a) / TA, math.sin(a) / TB) for a in th]] * 2; skin(m, P, N, lambda i, j: Z.uv(k, i if s > 0 else 1 - i, j / (n // 2)))
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    for e, y0 in ((-1, TY0), (1, TY0 + TL)):                                                  # опуклі днища
        P = [[np.array([r * TA * math.cos(a), y0 - e * d, TZ + r * TB * math.sin(a)]) for a in th] for d, r in D]
        N = [[(lambda v: v / np.linalg.norm(v))(np.array([r * r * math.cos(a) * .9, e * (1.02 - r * r * .75), r * r * math.sin(a) * .9])) for a in th] for d, r in D]
        skin(m, P, N, lambda i, j: Z.uv('tankE', .5 + e * -.5 * D[i][1] * math.cos(th[j % n]) * .995, .5 + .5 * D[i][1] * math.sin(th[j % n]) * .995), True)
        if not lo: pipe(m, [(TA * 1.004 * math.cos(a), y0, TZ + TB * 1.004 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 41)], .016, 'frame', 8, bend=0)
    y1 = TY0 + TL - 1.45; box(m, -.34, .34, y1, y1 + 1.10, TZ + TB - .08, TZ + TB + .12, 'frame', .02); box(m, -.30, .30, y1 + .12, y1 + .98, TZ + TB + .12, TZ + TB + .155, 'blk', .01)
    for y in (TY0 + .45, TY0 + TL / 2, TY0 + TL - .45):                                       # ложементи на рамі, хомути
        box(m, -.62, .62, y - .06, y + .06, 1.20, TZ - TB * .80, 'blk', .01); [box(m, *sorted((s * .56, s * .66)), y - .05, y + .05, 1.20, TZ - TB * .66, 'blk', .01) for s in (-1, 1)]
        if not lo: pipe(m, [(TA * 1.006 * math.cos(a), y, TZ + TB * 1.006 * math.sin(a)) for a in np.linspace(math.pi * 1.04, math.pi * -.04, 25)], .012, 'blk', 6, bend=0)
    if lo: return
    turn(m, [(.16, 0), (.16, .10), (.19, .10), (.19, .14), (0, .16)], 'frame', (0, TY0 + .55, TZ + TB - .03), n=24); pipe(m, [(-.08, TY0 + .55, TZ + TB + .13), (-.08, TY0 + .55, TZ + TB + .19), (.08, TY0 + .55, TZ + TB + .19), (.08, TY0 + .55, TZ + TB + .13)], .009, 'steel', 8, bend=.02)
    for x in (-.19, .19): z = TZ + TB * math.sqrt(1 - (x / TA) ** 2); pipe(m, [(x, TY0 - .24, 1.22), (x, TY0 - .24, z + .10), (x, TY0 + .16, z + .10), (x, TY0 + .16, z - .02)], .014, 'steel', 8, bend=.08); pipe(m, [(x, TY0 - .24, 1.95), (x, TY0 - .05, 1.95)], .012, 'steel', 6)   # драбина задка
    for k in range(5): pipe(m, [(-.19, TY0 - .24, 1.42 + .25 * k), (.19, TY0 - .24, 1.42 + .25 * k)], .011, 'steel', 8)
    pipe(m, [(-.45, TY0 - .04, TZ - .36), (-.45, TY0 - .24, TZ - .36), (-.45, TY0 - .24, 1.30)], .035, 'steel', 12, bend=.08); turn(m, [(.06, -.05), (.07, -.05), (.07, .05), (.06, .05)], 'blk', (-.45, TY0 - .24, 1.36), n=16); box(m, -.72, -.28, TY0 - .26, TY0 - .02, 1.215, 1.33, 'blk', .01)


def deck(m):
    lo = Z.LOW; box(m, -1.20, 1.20, 7.72, 11.50, 1.165, 1.205, 'blk', .008); box(m, -1.21, -1.16, 7.72, 11.50, 1.09, 1.215, 'blk', .006); box(m, 1.16, 1.21, 7.72, 11.50, 1.09, 1.215, 'blk', .006)
    for y in (8.1, 9.42, 10.9): box(m, -1.16, 1.16, y - .04, y + .04, 1.075, 1.17, 'blk', .008)
    box(m, -1.18, 1.18, 7.62, 7.72, .72, .86, 'blk', .015); [box(m, *sorted((s * .34, s * .42)), 7.66, 8.02, .72, 1.07, 'blk', .01) for s in (-1, 1)]
    for s in (-1, 1): box(m, *sorted((s * .86, s * 1.10)), 7.60, 7.64, .75, .83, 'lred', .006); box(m, *sorted((s * 1.11, s * 1.17)), 7.60, 7.64, .75, .83, 'orange', .006)
    if not lo: [box(m, *sorted((s * 1.212, s * 1.226)), y - .04, y + .04, 1.12, 1.17, 'orange', .004) for s in (-1, 1) for y in (8.3, 9.6, 10.9)]


def engine(m):
    """турбореактивний двигун із відцентровим компресором: повітрозабірник, корпус, дев'ять камер згоряння, труба"""
    lo = Z.LOW; n = 14 if lo else 40; at = lambda y: (0, y, EZ); Y = (0, 1, 0)
    turn(m, [(0, 15.62), (.17, 15.62), (.20, 15.66), (.20, 15.80), (.33, 15.86), (.33, 15.98), (.50, 16.02), (.60, 16.10), (.62, 16.20), (.62, 16.36), (.50, 16.46), (.36, 16.50), (.34, 17.16)], 'eng', at(0), Y, n, 25)
    turn(m, [(.50, 17.14), (.545, 17.15), (.545, 17.18), (.515, 17.19), (.50, 17.40), (.53, 17.41), (.53, 17.44), (.49, 17.45)], 'white', at(0), Y, n, 25); turn(m, [(.30, 17.15), (.50, 17.14)], 'eng', at(0), Y, n, 25)
    turn(m, [(.48, 17.44), (.475, 17.80), (.505, 17.81), (.505, 17.835), (.47, 17.845), (.435, 18.24), (.49, 18.25), (.49, 18.275), (.43, 18.285)], 'pipe', at(0), Y, n, 25)
    for i in range(9):                                                                        # камери згоряння
        a = 2 * math.pi * (i + .5) / 9; e = np.array([math.cos(a), 0, math.sin(a)]); p, q = np.array([0, 16.36, EZ]) + e * .50, np.array([0, 17.15, EZ]) + e * .39; d = (q - p) / np.linalg.norm(q - p); L = np.linalg.norm(q - p)
        turn(m, [(0, -.02), (.085, 0), (.13, .05), (.138, .12), (.138, .36), (.128, .40), (.125, .62), (.095, L)], 'can', p, d, 8 if lo else 20, 30)
        if lo: continue
        pipe(m, [tuple(np.array([0, 16.20, EZ]) + e * .56), tuple(np.array([0, 16.30, EZ]) + e * .64), tuple(p + d * .10 + e * .10)], .045, 'can', 10, bend=.05); t = np.array([0, 16.75, EZ]); b = a + math.pi / 9; pipe(m, [tuple(t + .47 * e), tuple(t + .47 * np.array([math.cos(a + 2 * math.pi / 9), 0, math.sin(a + 2 * math.pi / 9)]))], .022, 'steel', 8)
        pipe(m, [tuple(p + e * .02 - d * .015), tuple(p + e * .03 - d * .10), tuple(np.array([0, 16.12, EZ]) + np.array([math.cos(b), 0, math.sin(b)]) * .63)], .010, 'blk', 6, bend=.03)
    if lo: return
    pipe(m, [(.64 * math.cos(a), 16.15, EZ + .64 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 41)], .013, 'steel', 8, bend=0)
    for a, w, h, d, k in ((.4, .12, .16, .24, 'blk'), (1.3, .16, .12, .22, 'eng'), (2.2, .10, .14, .26, 'steel'), (3.4, .15, .15, .20, 'blk'), (4.3, .12, .10, .24, 'eng'), (5.4, .14, .14, .22, 'steel')):   # агрегати довкола привода
        x, z = .34 * math.cos(a), EZ + .34 * math.sin(a); turn(m, [(0, 0), (w * .5, 0), (w * .5, d * .6), (w * .36, d * .64), (w * .36, d), (0, d)], k, (x, 15.70, z), Y, 16); box(m, x - w * .45, x + w * .45, 15.82, 15.96, z - h * .45, z + h * .45, k, .012)
        pipe(m, [(x, 15.70, z), (x * 1.3, 15.62, (z - EZ) * 1.3 + EZ), (.60 * math.cos(a + .5), 15.80, EZ + .60 * math.sin(a + .5)), (.64 * math.cos(a + .6), 16.12, EZ + .64 * math.sin(a + .6))], .014, 'blk', 8, bend=.08)
    for a in np.linspace(0, 2 * math.pi, 24, endpoint=False): pipe(m, [(.472 * math.cos(a), 18.232, EZ + .472 * math.sin(a)), (.472 * math.cos(a), 18.292, EZ + .472 * math.sin(a))], .010, 'iron', 6)


NY0, NY1, NW = 18.275, 20.02, 1.18                                                            # сопло: від труби до щілини


def npt(t, a, o=0.):
    """точка сопла: t вздовж (0 - коло, 1 - щілина), a - кут, o - відступ назовні"""
    e = 2 / (2 + 14 * t ** .7); x0 = .435 + (NW - .435) * t; z0 = .435 + (.085 - .435) * t ** .92; c, s = math.cos(a), math.sin(a)
    return np.array([(x0 + o) * np.sign(c) * abs(c) ** e, NY0 + (NY1 - NY0) * t, EZ - .24 * t + (z0 + o) * np.sign(s) * abs(s) ** e])


def nozzle(m):
    lo = Z.LOW; n = 20 if lo else 72; ts = np.linspace(0, 1, 4 if lo else 13); th = np.linspace(0, 2 * math.pi, n, endpoint=False) + .02
    th = np.unique(np.round(np.concatenate([np.arctan2(np.sign(np.sin(th)) * np.abs(np.sin(th)) ** 1.6, np.sign(np.cos(th)) * np.abs(np.cos(th)) ** 1.0)]), 5)); n = len(th)
    def nrm(t, a):
        t = min(max(t, .01), .985); d1 = npt(t, a + .02) - npt(t, a - .02); d2 = npt(t + .01, a) - npt(t - .01, a); v = np.cross(d1, d2); v /= np.linalg.norm(v) + 1e-12; q = npt(t, a) - (0, npt(t, a)[1], EZ - .24 * t); return v if v @ q > 0 else -v
    P = [[npt(t, a) for a in th] for t in ts]; N = [[nrm(t, a) for a in th] for t in ts]; U = lambda i, j: Z.uv('noz', min(max(.5 + P[i][j % n][0] / (2 * NW + .1), 0), 1), .05 + .9 * ts[i]); skin(m, P, N, U, True)
    Q = [[npt(t, a, -.012) for a in th] for t in (ts[-1], .80)]; skin(m, Q, [[-x for x in N[-1]], [-x for x in N[-1]]], lambda i, j: Z.uv('dark', .5, .5), True)     # нутро щілини
    skin(m, [P[-1], Q[0]], [[np.array([0, 1., 0])] * n] * 2, lambda i, j: Z.uv('noz', .5, .9), True); b = Q[1]; c = sum(b) / n
    for j in range(n): Z.add_tri(m, [c, b[j], b[(j + 1) % n]], [np.array([0, 1., 0])] * 3, [Z.uv('dark', .5, .5)] * 3)
    if lo: return
    def rib(p, up): pipe(m, [tuple(q) for q in p], .016, 'iron', 6, bend=0)
    for t in (.22, .46, .70, .965): rib([npt(t, a, .006) for a in np.linspace(0, 2 * math.pi, 73)], 1)
    for s in (1, -1):
        for x in (-.82, -.5, -.17, .17, .5, .82):                                             # поздовжні ребра віялом зверху й знизу
            R = []
            for t in np.linspace(.04, .96, 12): a = np.linspace(.02, math.pi - .02, 200) * s; X = np.array([npt(t, q, .006) for q in a]); R.append(X[np.argmin(np.abs(X[:, 0] - x * (.435 + (NW - .435) * t)))])
            rib(R, s)
    for x in (-.9, -.3, .3, .9): p = npt(.93, math.acos(min(1, (abs(x) / 1.12) ** 8)) if x > 0 else math.pi - math.acos(min(1, (abs(x) / 1.12) ** 8))); box(m, x - .04, x + .04, p[1] - .05, p[1] + .05, EZ - .24 + .075, EZ - .24 + .16, 'iron', .01)
    for s in (-1, 1): pipe(m, [(s * 1.0, 19.85, .98), (s * 1.0, 19.92, .88), (s * 1.0, 20.06, .88), (s * 1.0, 20.10, .93)], .016, 'iron', 8, bend=.03)   # лижі-обмежувачі


def tray(m):
    """піддон під двигуном"""
    n = 6 if Z.LOW else 18; th = np.linspace(math.radians(205), math.radians(335), n + 1); ys = (15.90, 16.15, 17.30, 18.05); rr = (.60, .72, .70, .55)
    for s, d in ((1, 0), (-1, .02)):
        P = [[np.array([(r - d) * math.cos(a), y, EZ + (r - d) * math.sin(a)]) for a in th] for y, r in zip(ys, rr)]; N = [[s * np.array([math.cos(a), 0, math.sin(a)]) for a in th]] * 4; skin(m, P, N, lambda i, j: Z.uv('blk', (ys[i] - 15.9) / 2.15, j / n))
    if not Z.LOW: [pipe(m, [(r * math.cos(a), y, EZ + r * math.sin(a)) for y, r in zip(ys, rr)], .012, 'blk', 6, bend=0) for a in (th[0], th[-1])]


def chain(m, x, y, z0, z1):
    n = max(2, round((z1 - z0) / .075)); h = (z1 - z0) / n
    for i in range(n): c = np.array([x, y, z0 + h * (i + .5)]); e = np.array([1., 0, 0]) if i % 2 else np.array([0, 1., 0]); pipe(m, [tuple(c + e * .022 * math.cos(q) + np.array([0, 0, 1]) * (h * .62) * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 13)], .009, 'steel', 6, bend=0)


def hanger(m):
    """рама підвіски: портал на бампері, балки, стояки, гідроциліндри, ланцюги, фари"""
    lo = Z.LOW; X, B = .74, 2.14
    for s in (-1, 1):
        box(m, *sorted((s * .36, s * .50)), 14.98, 15.42, .84, 1.00, 'blk', .01); box(m, *sorted((s * (X - .06), s * (X + .06))), 15.28, 15.42, .84, 2.34, 'frame', .012); box(m, *sorted((s * (X - .045), s * (X + .045))), 15.36, 18.36, B, B + .13, 'frame', .012)   # стояк портала, балка
        pipe(m, [(s * X, 15.40, 1.60), (s * X, 15.95, B + .03)], .035, 'frame', 10)
        pipe(m, [(s * X, 18.28, B + .05), (s * .55, 18.27, EZ + .02)], .038, 'frame', 10); pipe(m, [(s * X, 17.50, B + .05), (s * .55, 18.22, EZ + .02)], .034, 'frame', 10)
        turn(m, [(0, .42), (.075, .42), (.075, .50), (.04, .52), (.04, .60), (0, .60)], 'iron', (0, 18.25, EZ), (s, 0, 0), 8 if lo else 18)
        a, b, c = (16.10, B + .03), (17.05, B + .03), (16.48, EZ - .02); o = [a, (16.40, c[1]), (16.56, c[1]), b]                                  # косинка до цапфи двигуна з вікном
        for (p, q), w in (((a, o[1]), .10), ((b, o[2]), .10)): pipe(m, [(s * .74, p[0] + (.03 if p is a else -.03), p[1]), (s * .74, q[0], q[1])], .042, 'frame', 10)
        box(m, *sorted((s * .715, s * .765)), 16.38, 16.58, EZ - .10, EZ + .12, 'frame', .012); turn(m, [(0, .40), (.06, .40), (.06, .78), (.045, .80), (0, .80)], 'steel', (0, 16.48, EZ), (s, 0, 0), 8 if lo else 18)
        pipe(m, [(s * X, 15.36, .93), (s * X, 16.48, EZ - .04)], .035, 'frame', 10)                                                              # нижня тяга
        pipe(m, [(s * .34, 15.34, 2.42), (s * .34, 16.60, 2.36)], .050, 'frame', 14); pipe(m, [(s * .34, 16.55, 2.362), (s * .34, 17.42, 2.32)], .028, 'steel', 12)          # гідроциліндри нахилу
    box(m, -X - .06, X + .06, 15.28, 15.42, .86, .98, 'frame', .012); box(m, -X - .06, X + .06, 15.28, 15.42, 2.28, 2.40, 'frame', .012)
    for y in (16.10, 17.46, 18.32): box(m, -X, X, y - .045, y + .045, B + .01, B + .12, 'frame', .012)
    for x in (-.34, .34): box(m, x - .05, x + .05, 17.40, 17.50, B + .11, 2.37, 'frame', .01); box(m, x - .05, x + .05, 15.30, 15.40, 2.38, 2.47, 'frame', .01)
    pipe(m, [(0, 18.36, B + .04), (0, 18.95, 1.75)], .040, 'blk', 12); q = npt(.60, math.pi / 2); pipe(m, [(0, 18.90, 1.78), (0, q[1], q[2] + .05)], .024, 'steel', 10); box(m, -.06, .06, q[1] - .05, q[1] + .05, q[2] - .02, q[2] + .07, 'iron', .01)
    if lo: return
    for x in (-.62, .62):                                                                     # робочі фари
        pipe(m, [(x, 18.32, B + .11), (x, 18.32, B + .26)], .016, 'blk', 8); c = (x, 18.32, B + .37); turn(m, [(0, -.11), (.06, -.095), (.105, -.02), (.11, .03), (.10, .04)], 'blk', c, (0, 1, 0), 24); P = [(c[0] + .10 * math.cos(q), 18.357, c[2] + .10 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 24, endpoint=False)]; face(m, P, (0, 1, 0), [Z.uv('lamp', .5 - (p[0] - x) / .21, .5 + (p[2] - c[2]) / .21) for p in P])
    for y, r in ((17.42, .525), (16.10, .60)): [chain(m, x, y, EZ + math.sqrt(r * r - .09) - .035, B + .03) for x in (-.30, .30)]
    for s, x in ((1, .52), (-1, .44)): pipe(m, [(s * x, 15.05, .80), (s * x, 15.30, .62), (s * x * .9, 15.60, .72), (s * .33, 15.78, 1.21 if s < 0 else 1.05)], .022, 'blk', 10, bend=.12)          # паливний шланг і кабель
    for k in range(3): pipe(m, [(.10 + .04 * k, 15.25, 2.40), (.10 + .04 * k, 15.12, 1.90), (.10 + .04 * k, 15.10, 1.00), (.10 + .04 * k, 15.10, .90)], .011, 'blk', 8, bend=.08); pipe(m, [(.10 + .04 * k, 15.28, 2.42), (.18 + .03 * k, 15.9, 2.48), (.28 + .02 * k, 16.5, 2.42)], .011, 'blk', 8, bend=.08)
    turn(m, [(.07, 0), (.07, .01), (.055, .02), (.055, .09), (.03, .12), (0, .125)], 'orange', (0, 15.35, 2.40), n=18)


def truck(seg):
    """КрАЗ-258 без сідла й гальмових шлангів"""
    Z.REG, Z.W, Z.H = TREG, 2048, 2048; Z.LOW = seg <= 8; m = Mesh(); m.glass = Mesh(); [T.duals(m, y, seg) for y in (T.AXM, T.AXR)]; T.front(m, seg); T.cab(m, seg); c = Mesh(); T.chassis(c, seg)
    def drop(t): P = np.array([q[0] for q in t]); a, b = P.min(0), P.max(0); x = np.abs(P[:, 0]).max(); return (a[1] > 8.7 and b[1] < 9.9 and a[2] > 1.065 and x < .55) or (a[1] > 10.4 and b[1] < 11.62 and a[2] > 1.11 and x < .30)
    m.tris += [t for t in c.tris if not drop(t)]; g = m.glass; del m.glass; return m, g


def build(seg):
    m, g = truck(seg); K.bind(); [f(m) for f in (deck, tank, engine, nozzle, tray, hanger)]; Z.LOW = False; o = (0, -SHIFT, 0)
    for q in (m, g): q.tris = [tuple((np.asarray(p) + o, n, u) for p, n, u in t) for t in q.tris]
    return m, g


def main():
    for v in PAL: textures(v)
    near, far = build(26), build(8)
    for v in PAL:
        write_obj8(object_path('vehicles/thermal_truck_%s.obj' % v), [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 300, near), (300, 3000, far))], '../../textures/thermal_truck_%s.png' % v, '../../textures/thermal_truck_NML.png')
    P = np.array([p[0] for t in near[0].tris for p in t]); print('thermal_truck', [sum(len(q.tris) for q in x) for x in (near, far)], P.min(0).round(2), P.max(0).round(2))


if __name__ == '__main__': main()
