"""Диспетчерський радіолокатор ДРЛ-7СМ: овальне решітчасте дзеркало на опорі під чохлом і смугастий фургон на настилі зі шпал (navaids/radar_drl7*).

Форма - за чотирма фото (дві антени спереду, комплект на полі, слайди; лише перегляд); на аеродромі зазвичай стоять два такі комплекти поряд.
Масштаб узято за фургоном заввишки 2,3 м: дзеркало 8,0 x 4,0 м, похибка до 15 %. Припущення: тил дзеркала, дальній борт фургона, настил узагальнені.
Вузли антени - з make_orl.py з іншим обводом. radar_drl7_rot - антена обертається, 10 об/хв. Осі: x праворуч уздовж фургона, y вперед, z вгору.
Запуск: python make_drl7.py [тека виводу]"""
import math

import numpy as np

import make_orl as O
import make_skp11 as Z
import make_stand_equipment as E
from airframe import Skin, sdf, soft
from asset_kit import Kit, Mesh, face, moved, turn
from library_paths import object_path
from make_stand_equipment import box, pipe
from xpobj import write_obj8

REG = {'side': (0, 0, 1024, 380), 'sideB': (1024, 0, 1024, 380), 'end': (0, 384, 400, 380), 'roof': (404, 384, 1024, 380), 'canvas': (1432, 384, 400, 380), 'netR': (0, 768, 256, 256), 'netW': (260, 768, 256, 256), 'ribR': (520, 768, 700, 64), 'ribW': (520, 836, 700, 64),
       'red': (1224, 768, 820, 60), 'white': (1224, 832, 820, 60), 'wood': (520, 904, 1524, 100), 'steel': (520, 1008, 600, 40), 'grey': (1124, 1008, 700, 40), 'conc': (0, 1028, 516, 100), 'dark': (1836, 384, 64, 64), 'rubber': (1904, 384, 64, 64), 'lred': (1972, 384, 64, 64), 'glass': (1836, 452, 64, 64)}
K = Kit('radar_drl7', REG, 2048, 1132, ('red', 'white', 'wood', 'steel', 'grey'), 77)
RED, WHITE = (150, 44, 36), (206, 200, 188)
XL, Y0, Y1, ZF, ZT = 3.15, -3.05, -.75, .98, 3.22                                             # фургон: півдовжина, тильний і передній борти, низ і дах
PX, PY, PT = .95, .45, 3.02                                                                   # опора антени й верх чохла
SPIN = [O.SPIN[0], 'ANIM_trans\t%.2f\t0\t%.2f\t%.2f\t0\t%.2f\t0\t0\tno_ref' % (PX, -PY, PX, -PY), *O.SPIN[2:]]


def hz(x): return .52 + 1.48 * max(0, 1 - (abs(x) / 4.0) ** 2.2) ** .62


def setup():
    """обвід дзеркала ДРЛ-7 у вузлах make_orl"""
    O.XE, O.HD, O.ZV, O.F, O.BZ = 4.0, 4.0, 2.0, 2.8, 1.22; O.X1, O.X2, O.XM = .62, 2.15, 3.05; O.XB = (-4.0, -2.15, -.62, .62, 2.15, 4.0)
    O.low_z = lambda x: 2.0 - hz(x); O.top_z = lambda x: 2.0 + hz(x); O.col = lambda x: 'red'; O.PLAIN, O.XC = True, .5


def grid(k, l, h): w, q = REG[k][2:]; return np.meshgrid((np.arange(w) + .5) / w * l, h - (np.arange(q) + .5) / q * h)


def textures():
    white = np.array(WHITE, float); l, h = 2 * XL, ZT - ZF
    for k, a in (('side', l), ('sideB', l), ('end', Y1 - Y0), ('roof', l)):
        K.paint(k, RED, 1.75, .07, 70, 0, .3); S = Skin(K, k); u, t = grid(k, a, h); S.area(((u / (a / (9 if k != 'end' else 3))).astype(int) % 2 == 1) * .97, white * (1 + K.n(k, 20)[..., None] * .03))
        for q in np.arange(1.05, a, 1.05): S.line(u - q, .005, .35, 1.2); S.rivets(u - q - .03, t, .10, .007, .22)
        if k == 'roof': S.dirt(np.clip(K.n(k, 14) * .12 + .22, 0, .45), (112, 102, 88)); continue
        for q in (.10, h - .12): S.line(t - q, .006, .35, 1.4); S.rivets(t - q - .03, u, .10, .007, .22)
        def panel(x0, x1, z0, z1, d=1.6): S.line(sdf([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], u, t, .03), .007, .6, d)
        def louv(x0, x1, z0, z1): q = sdf([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], u, t); S.area(soft(-q, .006) * ((t % .06) < .026) * .9, (40, 34, 30)); S.rel[:] += soft(-q, .006) * ((t % .06) - .03) * 30
        if k == 'side': panel(4.15, 4.90, .16, 1.98, 2.6); panel(.55, 1.45, .25, .85); louv(.62, 1.38, .32, .78); panel(2.1, 2.5, 1.45, 1.75); S.area(soft(-sdf([(4.30, 1.35), (4.75, 1.35), (4.75, 1.75), (4.30, 1.75)], u, t, .05), .006), (58, 66, 70), 200); S.area(soft(-sdf([(4.20, .98), (4.32, .98), (4.32, 1.01), (4.20, 1.01)], u, t), .005), (150, 150, 146), 130)
        if k == 'sideB': panel(.6, 1.5, .25, 1.2); panel(2.3, 3.2, .25, 1.2); louv(2.4, 3.1, .35, 1.1); panel(4.4, 5.5, .5, 1.6)
        if k == 'end': panel(.55, 1.75, .3, 1.7); louv(.7, 1.6, .45, .95)
        S.dirt(np.clip((.45 - t) * .5 + K.n(k, 26, 9) * .07, 0, .4), (112, 102, 86)); S.area(np.clip(K.n(k, 70, 3) * .5 - .45, 0, 1) * .5, (112, 62, 38))
    K.paint('red', RED, 1.6, .06, 70, 0, .25); K.paint('white', WHITE, 1.7, .06, 70, 0, .3); K.paint('grey', (94, 96, 94), 1.9, .08, 70); K.paint('steel', (134, 134, 130), 1.8, .06, 120, 120); K.concrete('conc', (146, 143, 134), .5)
    K.wood('wood', (92, 82, 70), 3, 'x'); K.blend('wood', np.clip(K.n('wood', 18) * .25 + .1, 0, .5), (54, 48, 42))
    K.fill('canvas', (172, 162, 130), 8, 0, .02, .03); S = Skin(K, 'canvas'); u, t = grid('canvas', 2.8, 2.1); w = np.sin(u * 15 + np.sin(t * 2.2 + u * 4) * 1.3 + K.n('canvas', 40, 60) * .8); S.rgb[:] *= (1 + w * .10)[..., None]; S.rel[:] += w * 7; S.dirt(np.clip((.5 - t) * .5 + K.n('canvas', 8) * .05, 0, .5), (104, 94, 72)); [S.line(u - q, .010, .25, 1.2) for q in (.02, 1.4)]
    for k, c in (('netR', RED), ('netW', WHITE)): K.fill(k, np.asarray(c) * .92, 60); w, q = REG[k][2:]; y, x = np.mgrid[0:q, 0:w]; K.cut(K.alpha, k)[:] = np.where((x % 16 < 5) | (y % 64 < 6), 235, 36)
    for k, c in (('ribR', RED), ('ribW', WHITE)): K.paint(k, c, 1.8, .05, 70)
    for k, c, g in (('dark', (22, 22, 21), 15), ('rubber', (40, 40, 39), 30), ('lred', (176, 22, 16), 220), ('glass', (70, 80, 84), 220)): K.fill(k, c, g)
    K.save(alpha=True)


# ---------------------------------------------------------------- настил, фургон, опора
def timbers(m):
    """кліть зі шпал: два ряди впоперек і настил"""
    r = np.random.default_rng(5); d = lambda s=.03: r.uniform(-s, s)
    for x in (-2.9, -.95, .95, 2.9): box(m, x - .13, x + .13, -3.35 + d(), 1.50 + d(), -.02, .24, 'wood', .012)
    for y in (-2.85, -1.0, .0, 1.1): box(m, -3.4 + d(), 3.4 + d(), y - .13, y + .13, .24, .50, 'wood', .012)
    for x in (np.linspace(-3.0, 3.0, 4) if Z.LOW else np.linspace(-3.1, 3.1, 9)): box(m, x - .12, x + .12, -3.30 + d(.1), 1.45 + d(.1), .50, .74, 'wood', .012)
    for y in np.arange(-.62, 1.35, .235): z = d(.006); box(m, PX - 1.55 + d(.08), PX + 1.55 + d(.08), y, y + .222, .74 + z, .80 + z, 'wood', .005)


def van(m):
    lo = Z.LOW; l, h = 2 * XL, ZT - ZF; r = .16; n = 2 if lo else 6
    u = lambda x: (x + XL) / l; v = lambda z: (z - ZF) / h; ym = (Y0 + Y1) / 2; C = [(Y1, ZF), (Y1, ZT - r)] + [(Y1 - r + r * math.cos(a), ZT - r + r * math.sin(a)) for a in np.linspace(0, math.pi / 2, n)[1:]]
    for s, k in ((1, 'side'), (-1, 'sideB')):                                                 # борт переходить у дах
        Q = C if s > 0 else [(2 * ym - y, z) for y, z in C]
        for i, ((ya, za), (yb, zb)) in enumerate(zip(Q, Q[1:])):
            na, nb = ((0, s, 0),) * 2 if i == 0 else tuple((0, (y - (Y1 - r if s > 0 else Y0 + r)) / r, (z - ZT + r) / r) for y, z in ((ya, za), (yb, zb))); w = (lambda x: 1 - u(x)) if s > 0 else u
            P = [((XL, ya, za), na), ((-XL, ya, za), na), ((-XL, yb, zb), nb), ((XL, yb, zb), nb)]; uv = [Z.uv(k, w(p[0]), min(v(p[2]), 1)) for p, _ in P]; o = (0, 1, 2, 3) if s > 0 else (1, 0, 3, 2)
            for j in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, *zip(*[(np.array(P[o[e]][0], float), np.array(P[o[e]][1], float), uv[o[e]]) for e in j]))
    for x, s in ((XL, 1), (-XL, -1)):
        P = [(x, y, z) for y, z in C[::-1]] + [(x, 2 * ym - y, z) for y, z in C]; P = [P[-1]] + P[:-1]; q = [Z.uv('end', (p[1] - Y0) / (Y1 - Y0) if s > 0 else 1 - (p[1] - Y0) / (Y1 - Y0), v(p[2])) for p in P]; k = 1 if np.cross(np.subtract(P[1], P[0]), np.subtract(P[2], P[0]))[0] * s > 0 else -1; face(m, P[::k], (s, 0, 0), q[::k])
        if not lo: pipe(m, [(x, y, z) for y, z in C] + [(x, 2 * ym - y, z) for y, z in C[::-1]], .018, 'red', 8, bend=0)
    face(m, [(-XL, Y0 + r, ZT), (XL, Y0 + r, ZT), (XL, Y1 - r, ZT), (-XL, Y1 - r, ZT)], (0, 0, 1), [Z.uv('roof', *q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))])
    face(m, [(-XL, Y1, ZF), (XL, Y1, ZF), (XL, Y0, ZF), (-XL, Y0, ZF)], (0, 0, -1), [Z.uv('dark', .5, .5)] * 4)
    for y in (Y0 + .45, Y1 - .45): box(m, -XL + .05, XL - .05, y - .07, y + .07, .74, ZF + .01, 'grey', .01)
    for x in (-2.4, 0, 2.4): box(m, x - .05, x + .05, Y0 + .05, Y1 - .05, ZF - .11, ZF - .01, 'grey', .008)
    box(m, -.35, .35, ym - .35, ym + .35, ZT - .01, ZT + .10, 'red', .02); box(m, -2.5, -1.7, ym - .4, ym + .4, ZT - .01, ZT + .16, 'white', .03)
    if lo: return
    for z in (1.35, 2.1, 2.75): box(m, -XL + 4.10 - 2 * 4.525 + l + .0, -XL + 4.10 - 2 * 4.525 + l + .08, Y1, Y1 + .03, z - .05, z + .05, 'steel', .006)
    box(m, -1.85, -.95, Y1 + .02, Y1 + .50, .80, .84, 'grey', .006); [pipe(m, [(x, Y1 + .48, .82), (x, Y1 + .95, .02)], .018, 'grey', 8) for x in (-1.8, -1.0)]; [box(m, -1.8, -1.0, Y1 + .55 + .19 * i, Y1 + .72 + .19 * i, .58 - .26 * i, .61 - .26 * i, 'grey', .004) for i in range(2)]
    pipe(m, [(2.2, Y1 + .02, 2.55), (2.2, Y1 + .16, 2.55), (2.2, Y1 + .16, 2.40)], .012, 'steel', 8, bend=.04); turn(m, [(.09, -.06), (.08, -.02), (.03, .04), (0, .05)], 'grey', (2.2, Y1 + .16, 2.38), n=16)
    for x in (2.55, 2.65, 2.75): pipe(m, [(x, Y1 + .01, 1.15), (x, Y1 + .12, 1.15), (x, Y1 + .12, .83), (PX + (x - 2.65), PY - .45, .83), (PX + (x - 2.65) * .5, PY - .40, 1.1)], .022, 'rubber', 8, bend=.1)


def pedestal(m):
    """опора антени під брезентовим чохлом зі складками"""
    n = 12 if Z.LOW else 72; B = [(.80, .62), (.95, .60), (1.6, .50), (2.3, .42), (2.75, .46), (PT - .04, .34)]; th = np.linspace(0, 2 * math.pi, n + 1); box(m, PX - .75, PX + .75, PY - .75, PY + .75, .80, .88, 'grey', .015)
    f = lambda a, i: 1 + (0 if Z.LOW else .055 * math.sin(9 * a + i * .8) + .035 * math.sin(16 * a - i * 1.3)) * (1.2 - i * .14)
    P = [[np.array([PX + r * f(a, i) * math.cos(a), PY + r * f(a, i) * math.sin(a), z]) for a in th] for i, (z, r) in enumerate(B)]
    N = []
    for i, row in enumerate(P):
        R = []
        for j in range(n + 1): g = P[i][(j + 1) % n] - P[i][(j - 1) % n]; s = P[min(i + 1, len(P) - 1)][j] - P[max(i - 1, 0)][j]; v = np.cross(g, s); R.append(v / np.linalg.norm(v))
        N.append(R)
    for i in range(len(P) - 1):
        for j in range(n):
            q = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
            for e in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [P[q[k][0]][q[k][1]] for k in e], [N[q[k][0]][q[k][1]] for k in e], [Z.uv('canvas', q[k][1] / n, q[k][0] / (len(P) - 1)) for k in e])
    for z, r in ((.93, .625), (2.3, .435), (PT - .10, .40)): pipe(m, [(PX + r * math.cos(a), PY + r * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, 11 if Z.LOW else 33)], .012, 'wood', 6, bend=0)
    turn(m, [(.30, PT - .06), (.34, PT), (.34, PT + .05), (.22, PT + .07), (0, PT + .08)], 'grey', (PX, PY, 0), n=26)


def head(m):
    """поворотна голова: редуктор із двигуном під рамою"""
    box(m, -.32, .32, -.30, .30, .08, .40, 'red', .03); box(m, .30, .86, -.20, .20, .12, .38, 'red', .03); turn(m, [(0, .84), (.12, .84), (.13, .88), (.13, 1.08), (.10, 1.12), (0, 1.12)], 'grey', (0, 0, .25), (1, 0, 0), 18)


def main():
    setup(); K.bind(); textures(); R = {}
    for low in (False, True):
        Z.LOW = low; K.bind(); E._k[0] = 5; G, A, N = Mesh(), Mesh(), Mesh(); timbers(G); van(G); pedestal(G); O.antenna(A); head(A); O.net(N); R[low] = G, A, N
    Z.LOW = False; pin = Mesh(); face(pin, [(PX - .02, PY, PT), (PX + .02, PY, PT), (PX, PY + .02, PT)], (0, 0, -1), [Z.uv('dark', .5, .5)] * 3)
    for sfx, sp in (('', False), ('_rot', True)):
        lods = []
        for low, a, b in ((False, 0, 300), (True, 300, 5000)):
            r, g = (moved(q, z=PT) if sp else moved(q, PX, PY, PT, yaw=math.radians(-25)) for q in R[low][1:]); lods.append((a, b, [(R[low][0], ['ATTR_no_blend\t0.5']), (r, SPIN if sp else []), (g, ['ATTR_blend'])] + ([(pin, ['ANIM_end', 'ATTR_no_blend\t0.5'])] if sp else [])))
        write_obj8(object_path('navaids/radar_drl7%s.obj' % sfx), lods, '../../textures/radar_drl7.png', '../../textures/radar_drl7_NML.png'); print('radar_drl7' + sfx, [sum(len(p[0].tris) for p in q[2]) for q in lods])


if __name__ == '__main__': main()
