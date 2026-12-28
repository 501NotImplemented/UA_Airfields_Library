"""Аеродромний баластний тягач МАЗ-537А / КЗКТ-537Л (vehicles/maz537_*): кабіна з моторним відсіком одним кузовом, чотири мости, баластна платформа.

Розміри: бази 1,70 + 2,65 + 1,70 м, колія 2,20 м, ширина 2,885 м, висота по даху 2,88 м - за заводським габаритним кресленням (trucksplanet.com, topwar.ru);
решта знята з бічного фото КЗКТ-537Л (100 пікселів на метр, похибка кілька сантиметрів) і фото спереду та ззаду (kolesa.ru, modelkits.com.ua). Усе лише для перегляду.
Припущення: ящик за моторним відсіком і начиння рами узагальнені, баласт - вісім литих вантажів за видом згори. Номерів, написів і емблем немає.
Осі: x праворуч, y вперед, z вгору; початок координат на землі посередині між другим і третім мостами. Запуск: python make_maz537.py [тека виводу]
Скло кабіни справжнє, прозоре, із салоном (cab_glass.py); форма й місце шибок - за фото, крісла й панель приладів приблизні. Після генератора: headlamps.py."""
import math

import numpy as np

import cab_glass as C
import make_aa60 as A
import make_skp11 as Z
from asset_kit import Kit, face, turn
from make_stand_equipment import box, pipe

V = np.array
REG = {'side': (0, 0, 2048, 780), 'front': (0, 780, 1024, 660), 'roof': (1024, 780, 1024, 700), 'body': (0, 1440, 1024, 240), 'tail': (1024, 1480, 780, 240), 'pnt': (0, 1680, 1024, 48), 'steel': (0, 1728, 1024, 40), 'black': (0, 1768, 1024, 40), 'under': (0, 1808, 1024, 48),
       'deck': (0, 1856, 384, 192), 'pan': (1344, 1860, 196, 184), 'cast': (384, 1856, 320, 192), 'bump': (704, 1856, 640, 96), 'grille': (704, 1952, 96, 96), 'lamp': (800, 1952, 96, 96), 'tyre': (1024, 1720, 300, 136), 'rim': (1324, 1720, 200, 136), 'wscreen': (1804, 1480, 244, 230), 'dwin': (1804, 1710, 244, 200), 'wpass': (1544, 1828, 244, 216),
       **{k: (1540 + 50 * (i % 5), 1724 + 50 * (i // 5), 46, 46) for i, k in enumerate(('dark', 'amber', 'lred', 'blue', 'glass', 'rubber', 'steelk', 'red', 'yellow'))}}
PAL = {'khaki': (98, 98, 62), 'green': (44, 86, 66)}
AX = (3.025, 1.325, -1.325, -3.025)
Y0, Y1, YC = 1.465, 4.64, 3.355                                                              # задок моторного відсіку, ніс, стик кабіни з відсіком
B0, B1, BW, BZ0, BZ1 = -4.04, -.73, 1.25, 1.60, 2.31                                         # платформа: задній і передній борт, півширина, низ і верх борту


GL, BOX = ('wscreen', 'wpass', 'dwin'), (-1.3, 1.3, 3.30, 4.75, 1.45, 2.90)                                       # шибки й межі кабіни, що дістає внутрішню обшивку


def w(z): return float(np.interp(z, [2.05, 2.72, 2.80, 2.85, 2.88], [1.16, 1.135, 1.10, 1.03, .92]))
def yf(z): return float(np.interp(z, [1.36, 1.70, 1.98, 2.08, 2.72, 2.80, 2.85, 2.88], [4.60, 4.64, 4.60, 4.50, 4.40, 4.36, 4.28, 4.16]))
def yx(x, z): return yf(z) - .04 * min(1, abs(x) / w(z))                                     # лобова поверхня: дві площини під малим кутом


def f_hull(p, n, c):
    a = np.abs(n)
    if a[2] > max(a[0], a[1]) * 1.2: return Z.uv('roof', (p[1] - Y0) / (Y1 - Y0), (p[0] + 1.2) / 2.4)
    if a[1] > a[0] and n[1] > 0: return Z.uv('front', (p[0] + 1.2) / 2.4, (p[2] - 1.34) / 1.55)
    return Z.uv('side', (p[1] - Y0) / (Y1 - Y0), (p[2] - 1.34) / 1.55) if a[0] >= a[1] else Z.uv('tail', (p[0] + 1.2) / 2.4, (p[2] - 1.34) / 1.55)
def f_body(p, n, c): return Z.uv('body', (p[1] - B0) / (B1 - B0), (p[2] - BZ0) / (BZ1 - BZ0)) if abs(n[0]) > .5 else Z.uv('tail', (p[0] + BW) / (2 * BW), (p[2] - BZ0) / (BZ1 - BZ0)) if abs(n[1]) > .5 else Z.uv('pnt', (p[1] - B0) / 4, .5)


def textures(K, c):
    c = V(c, float)
    for k in ('side', 'front', 'roof', 'body', 'tail'): K.paint(k, c, 2.05, .10, 55, 0, .14)
    K.paint('pnt', c, 9, .10, 55); K.paint('pan', c, 9, .10, 55); K.paint('steel', (150, 152, 150), 2.3, .05, 120, 150); K.paint('black', (34, 34, 33), 9, .10, 50); K.paint('under', (38, 37, 34), 9, .22, 35); K.paint('cast', c * .72, 1.7, .22, 35)
    K.paint('deck', c * .9, 1.5, .2, 45); _, _, W, H = REG['deck']; yy, xx = np.mgrid[0:H, 0:W]; d = (((xx + yy) % 16 < 4) & ((xx - yy) % 32 < 14)) | (((xx - yy) % 16 < 4) & ((xx + yy) % 32 >= 16)); K.cut(K.rel, 'deck')[:] += d * 1.6
    for k in ('side', 'front', 'tail', 'body'): H = REG[k][3]; K.blend(k, np.clip(np.linspace(-1.3, 1, H), 0, 1)[:, None] * np.clip(K.n(k, 8) * .3 + .5, 0, 1) * .45, (116, 103, 84))
    # бампер: чорний, жовті скісні смуги біля країв
    K.paint('bump', (30, 30, 29), 2.2, .08, 60); _, _, W, H = REG['bump']; yy, xx = np.mgrid[0:H, 0:W]; e = np.minimum(xx, W - 1 - xx); m = (e < W * .27) & (((np.where(xx < W / 2, xx, W - 1 - xx) + yy) % 56) < 28); s = K.cut(K.rgb, 'bump'); s[:] = np.where(m[..., None], V((214, 166, 34)) * (s.mean(2, keepdims=True) / 30).clip(.7, 1.15), s)
    K.fill('grille', (18, 18, 17), 20); A.tyre_tex(K, tuple(c * .85)); C.clear(K, GL)
    for k, q, g in (('dark', (14, 14, 13), 12), ('amber', (228, 124, 24), 210), ('lred', (160, 18, 16), 210), ('blue', (26, 66, 190), 235), ('glass', (40, 48, 52), 235), ('rubber', (28, 28, 27), 30), ('steelk', (120, 122, 120), 120), ('red', (168, 24, 20), 150), ('yellow', (214, 166, 34), 90)): K.fill(k, q, g)
    K.fill('lamp', (208, 214, 214), 240); _, _, W, H = REG['lamp']; yy, xx = np.mgrid[0:H, 0:W]; r = np.hypot(xx - W / 2, yy - H / 2) / (W / 2); K.cut(K.rgb, 'lamp')[:] *= np.where(r > .94, .45, np.where(r < .28, 1.12, 1 - .10 * ((xx % 8) < 2)))[..., None]


# ---------------------------------------------------------------- засоби
def clip(P, z, up):
    """частина опуклого многокутника (y, z) вище (up) або нижче рівня z"""
    o = []; s = 1 if up else -1
    for a, b in zip(P, P[1:] + P[:1]):
        ia, ib = (a[1] - z) * s >= 0, (b[1] - z) * s >= 0
        if ia: o.append(a)
        if ia != ib: t = (z - a[1]) / (b[1] - a[1]); o.append((a[0] + t * (b[0] - a[0]), z))
    return o


def panel(m, s, P, e, reg=None, rim=True, uvb=None):
    """накладка на борт кузова за його зломом: P - кути (y, z), e - виступ; reg None - фарба борту за місцем"""
    P = [tuple(p) for p in P]; ys, zs = [p[0] for p in P], [p[1] for p in P]; X = lambda p, d: V((s * (w(p[1]) + d), p[0], p[1]))
    for up in (False, True):
        q = clip(P, 2.05, up)
        if len(q) < 3 or max(p[1] for p in q) - min(p[1] for p in q) < 1e-4: continue
        nn = V((s, 0, .037 if up else 0)); nn = nn / np.linalg.norm(nn); R = [X(p, e) for p in q]; U = [f_hull(V((0, y, z)), nn, 0) if reg is None else Z.uv(reg, (max(ys) - y) / (max(ys) - min(ys)), (z - min(zs)) / (max(zs) - min(zs))) for y, z in q]
        k = np.dot(np.cross(R[1] - R[0], R[2] - R[0]), nn) > 0; face(m, R if k else R[::-1], nn, U if k else U[::-1])
    if rim and not Z.LOW:
        c = V((sum(ys) / len(P), sum(zs) / len(P)))
        for a, b in zip(P, P[1:] + P[:1]):
            t = V((b[0] - a[0], b[1] - a[1])); n2 = V((t[1], -t[0])); n2 = n2 / (np.linalg.norm(n2) + 1e-12); n2 = n2 if np.dot(n2, (V(a) + V(b)) / 2 - c) > 0 else -n2; n = V((0, n2[0], n2[1])); Q = [X(a, 0), X(b, 0), X(b, e), X(a, e)]
            k = np.dot(np.cross(Q[1] - Q[0], Q[2] - Q[0]), n) > 0; face(m, Q if k else Q[::-1], n, [Z.uv('pnt' if reg is None else reg, .5, .5)] * 4)


def rr(a, b, c, d, r=.03): return [tuple(p) for p in Z.rounded([(a, c), (b, c), (b, d), (a, d)], r, 1 if Z.LOW else 3)]


def grip(m, pts, r=.010, reg='pnt'): pipe(m, pts, r, reg, 8, bend=.03)


def win(m, s, P, reg='dwin'):
    """бічне вікно: скло в гумовому ущільнювачі"""
    panel(m, s, P, .017, reg, False); q = [(s * (w(z) + .019), y, z) for y, z in P]; pipe(m, q + q[:1], .012, 'rubber', 8, bend=0, caps=False)


# ---------------------------------------------------------------- кузов
def hull(m):
    hi = not Z.LOW; ring = lambda a, z, b: Z.rounded([(-w(z), a), (-w(z), b), (0, b + .04), (w(z), b), (w(z), a)], .035, 3 if hi else 1)
    yr = lambda z: float(np.interp(z, [1.36, 1.69], [3.74, YC])); lv = (1.36, 1.69, 1.70, 1.98, 2.05, 2.08, 2.72, 2.77, 2.80, 2.83, 2.85, 2.87, 2.88) if hi else (1.36, 1.69, 1.98, 2.08, 2.74, 2.88)
    A.loft_z(m, [(z, ring(yr(z), z, yf(z) - .04)) for z in lv], f_hull)                       # кабіна
    er = lambda z: float(np.interp(z, [2.66, 2.80, 2.88], [Y0, Y0 + .05, Y0 + .16])); sq = lambda z: Z.rounded([(-w(z) + .004, er(z)), (-w(z) + .004, YC + .02), (w(z) - .004, YC + .02), (w(z) - .004, er(z))], .04, 3 if hi else 1)
    A.loft_z(m, [(z, sq(z)) for z in ((1.70, 2.05, 2.66, 2.72, 2.77, 2.80, 2.83, 2.85, 2.87, 2.877) if hi else (1.70, 2.05, 2.72, 2.877))], f_hull)                                                                        # моторний відсік
    zz = [1.72, 2.05, 2.72, 2.80, 2.85, 2.88]
    for y in (YC - .01, 2.225, Y0 + .20) if hi else ():                                       # накладні пояси на стиках капота
        pipe(m, [(-w(z) - .002, y, z + .002) for z in zz] + [(w(z) + .002, y, z + .002) for z in zz[::-1]], .012, 'pnt', 8, bend=0, flat_=None)
    box(m, -.035, .035, Y0 + .20, YC, 2.872, 2.900, 'pnt', .006)
    for s in (-1, 1): side(m, s)
    face_front(m); roof(m)


def side(m, s):
    hi = not Z.LOW; D = [tuple(p) for p in Z.rounded([(3.63, 1.60), (3.80, 1.43), (4.235, 1.43), (4.235, 2.70), (3.63, 2.70)], .05, 3 if hi else 1)]
    if hi: panel(m, s, [tuple(p) for p in Z.offset(D, -.008)], .003, 'dark', False)
    panel(m, s, D, .013); win(m, s, rr(3.69, 4.18, 2.20, 2.63, .05)); win(m, s, rr(4.262, 4.375, 2.20, 2.63, .035))
    grip(m, [(s * (w(1.78)), 3.50, 1.78), (s * (w(1.8) + .06), 3.50, 1.80), (s * (w(2.3) + .06), 3.50, 2.30), (s * w(2.32), 3.50, 2.32)], .012)
    if hi:
        A.knob(m, (s * (w(1.98) + .013), 3.76, 1.98), (s, 0, 0))
        for z in (1.66, 2.10, 2.52): pipe(m, [(s * (w(z) + .015), 4.245, z - .05), (s * (w(z) + .015), 4.245, z + .05)], .013, 'pnt', 8); box(m, s * (w(z) - .01), s * (w(z) + .018), 4.18, 4.25, z - .022, z + .022, 'pnt', .003)
    # жалюзі: шість вертикальних лопатей, далі дві смуги прорізів
    panel(m, s, rr(2.35, 3.14, 1.95, 2.58, .02), .004, 'grille', False)
    for k in range(7 if hi else 4):
        y = 3.10 - k * (.72 / (6 if hi else 3)); zc = 2.265; P = [(y, .0), (y - .02, .06), (y - .085, .012), (y - .085, 0)]
        for (a, d), (b, e) in zip(P, P[1:]):
            Q = [V((s * (w(z) + q), yy, z)) for yy, q, z in ((a, d, 1.975), (b, e, 1.975), (b, e, 2.555), (a, d, 2.555))]; n = np.cross(Q[1] - Q[0], Q[2] - Q[0]); n /= np.linalg.norm(n); o = V((s * .6, .8 if b > y - .03 else -.3, 0)); Q, n = (Q, n) if np.dot(n, o) > 0 else (Q[::-1], -n); face(m, Q, n, [Z.uv('pnt', .3 + .05 * k, v) for v in (.1, .4, .6, .9)])
        for z, q in ((1.975, -1), (2.555, 1)): Q = [V((s * (w(z) + d), a, z)) for a, d in P]; n = V((0, 0, q)); k_ = np.dot(np.cross(Q[1] - Q[0], Q[2] - Q[0]), n) > 0; face(m, Q if k_ else Q[::-1], n, [Z.uv('pnt', .5, .5)] * 4)
    for a, b, c, d in ((2.335, 3.155, 2.575, 2.595), (2.335, 3.155, 1.935, 1.955)): panel(m, s, [(a, c), (b, c), (b, d), (a, d)], .022, None)
    if hi: panel(m, s, rr(1.575, 2.185, 1.93, 2.60, .03), .010)
    for k in range(7):
        for z in (1.96, 2.285): panel(m, s, rr(1.61 + k * .083, 1.65 + k * .083, z, z + .28, .019), .0125, 'dark', False)
    for y in (3.24, 2.28, 1.53) if hi else ():                                               # засувки капота
        for z in (1.80, 2.68): box(m, s * w(z), s * (w(z) + .022), y - .025, y + .025, z - .035, z + .035, 'pnt', .005); pipe(m, [(s * (w(z) + .026), y, z - .03), (s * (w(z) + .026), y, z + .03)], .006, 'steelk', 6)
    if hi: grip(m, [(s * w(2.70), 2.65, 2.70), (s * (w(2.7) + .05), 2.65, 2.70), (s * (w(2.7) + .05), 2.85, 2.70), (s * w(2.70), 2.85, 2.70)])
    # дзеркало
    pipe(m, [(s * 1.15, 4.20, 2.05), (s * 1.38, 4.36, 2.10), (s * 1.38, 4.36, 2.62), (s * 1.10, 4.22, 2.74)], .011, 'pnt', 8, bend=.06); Z.rext(m, Z.rounded([(s * 1.30, 2.18), (s * 1.48, 2.18), (s * 1.48, 2.52), (s * 1.30, 2.52)], .05, 3 if hi else 1), 4.335, 4.385, .014 if hi else 0, Z.flat('black'), 'y', 2 if hi else 0)
    q = [(s * x, 4.333, z) for x, z in ((1.315, 2.20), (1.465, 2.20), (1.465, 2.50), (1.315, 2.50))]; face(m, q[::s], (0, -1, 0), [Z.uv('steelk', .5, .5)] * 4)
    A.lamp(m, (s * (w(1.62) + .035), 4.42, 1.62), (s * .6, .8, 0), .048, 'amber', 'black', .05); pipe(m, [(s * 1.14, 4.40, 1.62), (s * 1.19, 4.41, 1.62)], .016, 'black', 8)


def face_front(m):
    hi = not Z.LOW; U = lambda x, z: ((x - .05) / 1.0, (z - 2.12) / .58)
    for s in (-1, 1):
        P = [tuple(p) for p in Z.rounded([(.055, 2.13), (1.05, 2.15), (1.03, 2.66), (.055, 2.69)], .07, 4 if hi else 1)]; R = [V((s * x, yx(x, z) + .004, z)) for x, z in P]; n = np.cross(R[len(R) // 3] - R[0], R[2 * len(R) // 3] - R[0]); n = n / np.linalg.norm(n) * (1 if n[1] > 0 else -1); n /= np.linalg.norm(n)
        I = range(len(R)) if np.dot(np.cross(R[len(R) // 3] - R[0], R[2 * len(R) // 3] - R[0]), n) > 0 else range(len(R))[::-1]; face(m, [R[i] for i in I], n, [Z.uv('wpass' if s > 0 else 'wscreen', U(*P[i])[0] if s > 0 else 1 - U(*P[i])[0], U(*P[i])[1]) for i in I]); q = [tuple(r + n * .004) for r in R]; pipe(m, q + q[:1], .016, 'rubber', 8, bend=0, caps=False)
        if hi: pipe(m, [(s * .50, yx(.5, 2.77) + .015, 2.765), (s * .50, yx(.5, 2.70) + .04, 2.71), (s * .72, yx(.72, 2.32) + .022, 2.32)], .007, 'black', 6, bend=.02); pipe(m, [(s * .64, yx(.64, 2.52) + .016, 2.52), (s * .78, yx(.78, 2.20) + .016, 2.20)], .006, 'rubber', 6); box(m, s * .46, s * .54, yx(.5, 2.77) - .02, yx(.5, 2.77) + .025, 2.74, 2.795, 'pnt', .008)
        y = yx(.87, 1.66); turn(m, [(.156, -.05), (.156, .030), (.150, .038), (.138, .038), (.132, .030), (.124, -.045)], 'black', (s * .87, y, 1.66), (0, 1, 0), 32); A.lamp(m, (s * .87, y - .030, 1.66), (0, 1, 0), .116, 'lamp', 'black', .02)     # фара в обідку
        E = [(s * .43 + .245 * math.copysign(abs(math.cos(t)) ** .6, math.cos(t)), 1.76 + .085 * math.copysign(abs(math.sin(t)) ** .75, math.sin(t))) for t in np.linspace(0, 2 * math.pi, 28 if hi else 10, endpoint=False)]
        Z.rext(m, E, yx(.43, 1.76) - .02, yx(.43, 1.76) + .022, .012 if hi else 0, f_hull, 'y', 2 if hi else 0)                                                                                                                                   # овальні лючки
    if hi: box(m, -.022, .022, yf(2.4) - .03, yf(2.4) + .018, 2.14, 2.69, 'pnt', .006); grip(m, [(-.30, yx(.3, 1.50), 1.50), (-.30, yx(.3, 1.5) + .06, 1.50), (.30, yx(.3, 1.5) + .06, 1.50), (.30, yx(.3, 1.5), 1.50)])


def roof(m):
    hi = not Z.LOW; z = 2.88
    turn(m, [(.31, -.02), (.31, .022), (.295, .032), (.05, .040), (0, .040)], 'pnt', (.52, 3.88, z), n=36)                                                                          # люк із хрестовою штамповкою
    for t in (.25 * math.pi, .75 * math.pi) if hi else (): d = V((math.cos(t), math.sin(t), 0)); pipe(m, [V((.52, 3.88, z + .030)) - d * .22, V((.52, 3.88, z + .030)) + d * .22], .022, 'pnt', 10)
    if hi: [box(m, .45 + q - .03, .45 + q + .03, 3.50, 3.60, z - .004, z + .035, 'pnt', .006) for q in (0, .14)]; box(m, -.42, -.28, 4.00, 4.07, z - .01, z + .03, 'pnt', .008)
    for s in (-1, 1):
        for y in [3.12 - k * .13 for k in range(5)] + [2.10 - k * .10 for k in range(4)] if hi else ():                                                                             # зяброві прорізи капота
            n = 12; P = [(.15 + .36 * k / n, .036 * math.sin(math.pi * k / n) ** .5) for k in range(n + 1)]
            for (a, h), (b, g) in zip(P, P[1:]):
                Q = [V((s * a, y - .035, z - .002)), V((s * b, y - .035, z - .002)), V((s * b, y + .035, z + g)), V((s * a, y + .035, z + h))]; nn = V((0, -.42, .91)); k_ = np.dot(np.cross(Q[2] - Q[0], Q[3] - Q[1]), nn) > 0; face(m, Q if k_ else Q[::-1], nn, [Z.uv('pnt', .5, v) for v in (.2, .2, .8, .8)])
                if max(h, g) > .004: Q = [V((s * a, y + .035, z - .002)), V((s * b, y + .035, z - .002)), V((s * b, y + .035, z + g)), V((s * a, y + .035, z + h))]; k_ = np.dot(np.cross(Q[2] - Q[0], Q[3] - Q[1]), (0, 1, 0)) > 0; face(m, Q if k_ else Q[::-1], (0, 1, 0), [Z.uv('dark', .5, .5)] * 4)
        for y in (1.80, 1.72) if hi else (): turn(m, [(.062, -.01), (.062, .02), (.05, .03), (0, .034)], 'pnt', (s * (.28 if y > 1.75 else .58), y, z), n=20)
        for y in (3.55, 2.62, 1.92): grip(m, [(s * .78, y - .09, z - .01), (s * .78, y - .09, z + .055), (s * .78, y + .09, z + .055), (s * .78, y + .09, z - .01)], .009)
    b = V((0, 4.12, z - .005)); turn(m, [(.05, 0), (.05, .02), (.018, .03), (.018, .12)], 'black', tuple(b), n=14)                                                               # прожектор
    pipe(m, [b + (-.11, 0, .27), b + (-.11, 0, .13), b + (.11, 0, .13), b + (.11, 0, .27)], .009, 'black', 8, bend=.03); turn(m, [(0, -.12), (.05, -.11), (.09, -.04), (.10, 0)], 'black', tuple(b + (0, .02, .25)), (0, 1, 0), 22); A.lamp(m, tuple(b + (0, .02, .25)), (0, 1, 0), .096, 'lamp')


# ---------------------------------------------------------------- бампер, крила, рама
def front(m):
    hi = not Z.LOW; P = [(-1.44, 4.26), (-1.4425, 4.70), (-1.36, 4.85), (1.36, 4.85), (1.4425, 4.70), (1.44, 4.26), (1.20, 4.26), (-1.20, 4.26)]
    f = lambda p, n, c: Z.uv('bump', (p[0] + 1.45) / 2.9, (p[2] - 1.12) / .32) if n[1] > .4 else Z.uv('black', (p[1] - 4) / 2, .5)
    sc = lambda d: [(x * (1 - d * .6), y - d if y > 4.5 else y) for x, y in P]; A.loft_z(m, [(z, Z.rounded(sc(d), .03, 3 if hi else 1)) for z, d in ((1.12, .02), (1.14, 0), (1.42, 0), (1.44, .02))], f)
    box(m, -.42, .42, 4.80, 5.00, 1.06, 1.20, 'black', .015); [box(m, -.40, .40, 4.72, 4.80, .84, 1.12, 'under', .015), box(m, -.34, .34, 4.30, 4.38, .80, 1.12, 'under', .015)]; [Z.rext(m, [(4.34, .80), (4.74, .86), (4.74, 1.12), (4.34, 1.12)], x - .018, x + .018, 0, Z.flat('under'), 'x', 0) for x in (-.30, -.10, .10, .30)]; [turn(m, [(.020, 0), (.018, .014), (0, .016)], 'steelk', (x, 4.80, z), (0, 1, 0), 8) for x in (-.34, -.22, .22, .34) for z in (.90, 1.01)] if hi else None                                                             # буксирна балка
    for s in (-1, 1):
        turn(m, [(.05, 0), (.05, .05), (.03, .06), (.03, .10), (.045, .11), (.045, .13), (0, .14)], 'steelk', (s * .20, 4.92, 1.20), n=14)                                        # шворні
        A.lamp(m, (s * 1.12, 4.82, 1.03), (0, 1, 0), .062, 'lamp'); pipe(m, [(s * 1.12, 4.77, 1.03), (s * 1.12, 4.77, 1.13)], .012, 'black', 8)
        grip(m, [(s * 1.32, 4.60, 1.13), (s * 1.32, 4.60, .78), (s * 1.02, 4.60, .78), (s * 1.02, 4.60, 1.13)], .014, 'black'); box(m, s * 1.04, s * 1.30, 4.56, 4.64, .77, .795, 'black', .004)                                            # підніжки
        box(m, s * .72, s * .78, 4.845, 4.90, 1.22, 1.34, 'black', .01)
        for x in (.55, .95) if hi else (): turn(m, [(.018, 0), (.016, .012), (0, .014)], 'steelk', (s * x, 4.85, 1.37), (0, 1, 0), 8)
    A.lamp(m, (0, 4.80, 1.545), (0, 1, 0), .085, 'lamp', 'black', .10); pipe(m, [(0, 4.74, 1.43), (0, 4.74, 1.54)], .018, 'black', 8)
    pipe(m, [(0, 4.99, 1.10), (0, 5.06, 1.10)], .05, 'steelk', 14)


def fenders(m):
    """крила-полиці вздовж бортів, драбини, вогнегасники, ящик і майданчик за моторним відсіком"""
    box(m, -.86, .86, -.46, .62, 1.62, 2.40, 'pan', .03); box(m, -.88, .88, -.48, .64, 2.40, 2.45, 'pan', .015); hi = not Z.LOW; L = [(4.30, 1.235), (4.13, 1.235), (3.40, 1.70), (2.03, 1.70), (.66, 1.70), (.60, 1.62), (-.69, 1.62)]; fd = lambda p, n, c: Z.uv('deck', (p[1] - c) / 1.5, (abs(p[0]) - .4) / 1.1) if n[2] > .5 else Z.uv('pnt', (p[1] + 1) / 6, .5)
    box(m, -1.11, 1.11, .64, 1.46, 1.645, 1.70, 'pan', .01); [box(m, s * .37, s * .48, y - .05, y + .05, 1.29, 1.65, 'under', .01) for s in (-1, 1) for y in (.80, 1.35)]          # полиця під ящиками фільтрів
    for s in (-1, 1):
        for (a, za), (b, zb) in zip(L, L[1:]):
            x0 = 1.10 if b > .62 else .40; t = V((b - a, zb - za)); n = V((0, -t[1], t[0])) / np.linalg.norm(t); n = n if n[2] > 0 else -n
            for d, nn in ((.0, n), (-.02, -n)): Q = [V((s * x, y, z + d)) for x, y, z in ((x0, a, za), (1.44, a, za), (1.44, b, zb), (x0, b, zb))]; k = np.dot(np.cross(Q[1] - Q[0], Q[2] - Q[0]), nn) > 0; Q = Q if k else Q[::-1]; face(m, Q, nn, [fd(p, nn, b) if d == 0 else Z.uv('under', .4, .5) for p in Q])
            for x, nx in ((1.442, s), (1.42, -s)): Q = [V((s * x, a, za - .085)), V((s * x, b, zb - .085)), V((s * x, b, zb + .006)), V((s * x, a, za + .006))]; k = np.dot(np.cross(Q[1] - Q[0], Q[2] - Q[0]), (nx, 0, 0)) > 0; face(m, Q if k else Q[::-1], (nx, 0, 0), [Z.uv('pnt', (a if i in (0, 3) else b) / 6 + .2, v) for i, v in ((0, 0), (1, 0), (2, 1), (3, 1))] if k else [Z.uv('pnt', .5, .5)] * 4)
        pipe(m, [(s * 1.431, y, z + .004) for y, z in L], .014, 'pnt', 8, bend=0)
        for y0, y1, zt, zb in ((4.24, 3.92, 1.16, .74), (.16, -.16, 1.55, .74)):                                                                                                  # драбини
            for y in (y0, y1): pipe(m, [(s * 1.41, y, zt), (s * 1.41, y, zb)], .014, 'pnt', 8)
            for z in np.arange(zb + .01, zt - .1, .26): box(m, s * 1.37, s * 1.43, y1, y0, z - .012, z + .012, 'pnt', .004)
        turn(m, [(0, 0), (.065, .0), (.075, .02), (.075, .36), (.060, .42), (.025, .46), (.025, .50), (0, .50)], 'red', (s * 1.125, 1.27, 1.705), n=20); turn(m, [(.077, .10), (.077, .13)], 'steelk', (s * 1.125, 1.27, 1.705), n=20)           # вогнегасник
        if hi: pipe(m, [(s * 1.125, 1.27, 2.205), (s * 1.125, 1.27, 2.245), (s * 1.125, 1.35, 2.235), (s * 1.125, 1.355, 2.00)], .011, 'rubber', 8, bend=.04); box(m, s * 1.015, s * 1.055, 1.23, 1.31, 1.80, 2.10, 'pnt', .006)
        # ящик фільтрів: бокова кришка з круглою горловиною
        box(m, s * .10, s * 1.02, .70, 1.43, 1.70, 2.60, 'pan', .04); box(m, s * 1.00, s * 1.035, .78, 1.35, 1.80, 2.20, 'pnt', .02); turn(m, [(.12, -.02), (.12, .03), (.10, .045), (.03, .05), (0, .05)], 'pnt', (s * 1.02, 1.12, 2.42), (s, 0, 0), 26)
        turn(m, [(.075, 0), (.075, .16), (.095, .17), (.095, .22), (.06, .25), (0, .25)], 'pnt', (s * .72, 1.10, 2.60), n=22)
        # ящик лебідки: хрестова штамповка на кришці борту
        for a, b in (((-.36, 1.74), (.52, 2.30)), ((-.36, 2.30), (.52, 1.74))) if hi else (): pipe(m, [(s * .862, *a), (s * .862, *b)], .020, 'pnt', 8)
        if hi: [box(m, s * .85, s * .885, y - .02, y + .02, 2.34, 2.43, 'steel', .004) for y in (-.2, .36)]; grip(m, [(s * .60, .0, 2.45), (s * .60, .0, 2.50), (s * .60, .16, 2.50), (s * .60, .16, 2.45)])
        turn(m, [(.055, -.18), (.11, -.16), (.11, .16), (.055, .18)], 'steel', (s * 1.12, 2.17, 1.52), (0, 1, 0), 20); pipe(m, [(s * 1.12, 2.02, 1.52), (s * 1.25, 1.98, 1.50), (s * 1.38, 1.98, 1.48)], .05, 'black', 14, bend=.08) if hi else None                        # глушник


def chassis(m):
    hi = not Z.LOW; A.R, A.TR, A.HW, A.TT = .75, 1.10, .25, None
    for y in AX:
        for s in (-1, 1):
            A.wheel(m, s, y); pipe(m, [(s * .28, y, .80), (s * .92, y, .75)], .055, 'under', 12)
            for d in (-.20, .20) if hi else (): pipe(m, [(s * .40, y + d * 1.6, .98), (s * .90, y + d * .3, .60)], .034, 'under', 8)
            pipe(m, [(s * .52, y + .18, 1.20), (s * .78, y + .10, .72)], .045, 'under', 12) if hi else None
        turn(m, [(0, -.26), (.16, -.24), (.23, -.10), (.23, .10), (.16, .24), (0, .26)], 'under', (0, y, .80), (0, 1, 0), 18)
    for s in (-1, 1): box(m, s * .37, s * .48, -4.02, 4.50, .98, 1.30, 'under', .012); box(m, s * .56, s * 1.22, -.42, .42, .90, 1.50, 'pan', .06); [box(m, s * .55, s * 1.232, y - .025, y + .025, .888, 1.512, 'steel', .01) for y in (-.28, .28)] if hi else None
    for y in (4.2, 2.18, .50, -.50, -2.18, -3.9): box(m, -.38, .38, y - .06, y + .06, 1.02, 1.26, 'under', .01)
    pipe(m, [(0, 3.5, .86), (0, -3.0, .82)], .06, 'under', 12); box(m, -.34, .34, 2.2, 4.1, .72, 1.68, 'under', .05); box(m, -.28, .28, -.40, .40, .62, 1.02, 'under', .05)


# ---------------------------------------------------------------- баластна платформа
def bed(m):
    hi = not Z.LOW; t = .05
    for s in (-1, 1):
        box(m, s * .45, s * .57, B0 + .04, B1 - .02, 1.30, 1.57, 'under', .01)                                                                                                      # лонжерони платформи
        P = [(s * BW, y, z) for y, z in ((B0, BZ0), (B1, BZ0), (B1, BZ1), (B0, BZ1))]
        for x, n, o in ((BW, s, f_body), (BW - t, -s, f_body)): Q = [V((s * x, y, z)) for _, y, z in P]; k = np.dot(np.cross(Q[1] - Q[0], Q[2] - Q[0]), (n, 0, 0)) > 0; Q = Q if k else Q[::-1]; face(m, Q, (n, 0, 0), [o(p, V((n, 0, 0)), 0) for p in Q])
        box(m, s * (BW - t - .015), s * (BW + .045), B0 - .04, B1 + .04, BZ1 - .035, BZ1 + .012, 'pnt', .008); box(m, s * (BW - t), s * (BW + .045), B0 - .04, B1 + .04, BZ0 - .035, BZ0 + .035, 'pnt', .01)                                     # обв'язка
        for y in (B1 - .03, -1.50, -2.30, -3.09, B0 + .03): box(m, s * (BW - .005), s * (BW + .038), y - .035, y + .035, BZ0 + .03, BZ1 - .03, 'pnt', .010)
        if hi: [grip(m, [(s * (BW + .003), y - .05, 1.80), (s * (BW + .045), y - .05, 1.74), (s * (BW + .045), y + .05, 1.74), (s * (BW + .003), y + .05, 1.80)], .008, 'steelk') for y in (-1.90, -2.70)]
    for y, n in ((B0, -1), (B1, 1)):
        for d, q in ((0, n), (-n * t, -n)): Q = [V((x, y + d, z)) for x, z in ((-BW, BZ0), (BW, BZ0), (BW, BZ1), (-BW, BZ1))]; k = np.dot(np.cross(Q[1] - Q[0], Q[2] - Q[0]), (0, q, 0)) > 0; Q = Q if k else Q[::-1]; face(m, Q, (0, q, 0), [f_body(p, V((0, q, 0)), 0) for p in Q])
        box(m, -BW - .04, BW + .04, y - n * (t + .01), y + n * .045, BZ1 - .034, BZ1 + .013, 'pnt', .008); box(m, -BW - .04, BW + .04, y - n * t, y + n * .045, BZ0 - .036, BZ0 + .036, 'pnt', .01)
        for x in (-BW + .03, -.42, .42, BW - .03): box(m, x - .035, x + .035, y, y + n * .038, BZ0 + .03, BZ1 - .03, 'pnt', .010)
    for z, n in ((BZ0 + .05, 1), (BZ0 - .03, -1)): Q = [V(p) for p in ((-BW + t, B0 + t, z), (BW - t, B0 + t, z), (BW - t, B1 - t, z), (-BW + t, B1 - t, z))][::n]; face(m, Q, (0, 0, n), [Z.uv('deck' if n > 0 else 'under', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))][::n])
    L = (B1 - B0 - 2 * t - .10) / 4                                                         # вісім литих вантажів із рим-болтами
    for s in (-1, 1):
        for k in range(4):
            a = B0 + t + .05 + k * L; g = lambda d: Z.rounded([(s * .04 + s * d, a + .02 + d), (s * 1.15 - s * d, a + .02 + d), (s * 1.15 - s * d, a + L - .02 - d), (s * .04 + s * d, a + L - .02 - d)], .05, 3 if hi else 1); u = lambda p, n, c, a=a: Z.uv('cast', abs(p[0]) / 1.2, (p[1] - a) / L) if abs(n[2]) > .5 else Z.uv('cast', ((p[0] + p[1]) / 2) % 1, (p[2] - 1.6) / .6)
            A.loft_z(m, [(z, g(d)) for z, d in ((BZ0 + .045, 0), (2.04, .015), (2.075, .05))], u, bottom=False); box(m, s * .16, s * 1.03, a + .12, a + L - .12, 2.06, 2.092, 'pnt', .012)
            for x in (.32, .87): y = a + L / 2; pipe(m, [(s * x, y - .06, 2.08), (s * x, y - .06, 2.17), (s * x, y + .06, 2.17), (s * x, y + .06, 2.08)], .014, 'steelk', 10, bend=.06)


def rear(m):
    hi = not Z.LOW; box(m, -.60, .60, -4.08, -3.98, 1.00, 1.32, 'under', .015)
    turn(m, [(.10, 0), (.10, .03), (.06, .04), (.06, .12)], 'black', (0, -4.08, 1.14), (0, -1, 0), 20); [box(m, -.09, .09, -4.36, -4.18, 1.14 + d - .02, 1.14 + d + .02, 'black', .012) for d in (-.08, .08)]; pipe(m, [(0, -4.30, 1.00), (0, -4.30, 1.30)], .028, 'steelk', 12)                       # зчіпка
    for s in (-1, 1):
        box(m, s * .84, s * 1.24, -4.06, -3.93, 1.28, 1.50, 'pnt', .015)
        for x, r in ((.94, 'amber'), (1.13, 'lred')): A.lamp(m, (s * x, -4.062, 1.39), (0, -1, 0), .060, r, 'black', .02)
        box(m, s * .82, s * 1.36, -3.885, -3.865, .42, 1.53, 'black', .006); box(m, s * .80, s * 1.37, -3.90, -3.85, 1.47, 1.535, 'pnt', .008)                                                                                                 # бризковики
        turn(m, [(.055, 0), (.055, .04), (.03, .05), (.03, .09), (0, .10)], 'steelk', (s * .40, -4.08, 1.17), (0, -1, 0), 14); pipe(m, [(s * .95, -3.95, 1.52), (s * .95, -3.95, 1.58)], .03, 'under', 8)
        if hi: pipe(m, [(s * .30, -4.08, 1.24), (s * .30, -4.16, 1.22), (s * .24, -4.18, 1.02), (s * .16, -4.12, .92)], .012, 'rubber', 8, bend=.06)


def truck(m): chassis(m); hull(m); front(m); fenders(m); bed(m); rear(m)


def salon(m):
    """чотиримісна кабіна в два ряди, щиток на всю ширину, кермо ліворуч, кожух двигуна позаду"""
    hi = not Z.LOW; box(m, -1.09, 1.09, 3.42, 4.42, 1.42, 1.47, 'under', .005); [C.seat(m, x, 3.86, 1.72, .50, .46, .56) for x in (-.66, .66)]; Z.boxr(m, -1.0, 1.0, 3.40, 3.62, 1.66, 1.80, 'rubber', .04); Z.boxr(m, -1.0, 1.0, 3.385, 3.44, 1.80, 2.32, 'rubber', .03)
    Z.boxr(m, -1.05, 1.05, 4.24, 4.44, 1.82, 2.10, 'pnt', .03); C.wheel(m, -.62, 4.10, 2.10, .55, .25, L=.55); C.dials(m, -.62, 4.238, 1.99, 6, .10); box(m, -.26, .26, 3.72, 4.24, 1.47, 1.74, 'under', .04)
    if hi: [pipe(m, [(x, 4.05, 1.72), (x, 3.98, 1.98)], .010, 'black', 6) for x in (-.12, .0)]


def main():
    for i, (n, c) in enumerate(PAL.items()):
        K = Kit('maz537_' + n, REG, 2048, 2048, ('pnt', 'steel', 'black', 'under'), 537); K.nml = 'maz537'; textures(K, c); K.save(nml=not i); C.export(K, 'vehicles/maz537_' + n, truck, ((False, 0, 350), (True, 350, 4000)), GL, BOX, ('side', 'front', 'roof', 'tail'), salon=salon)


if __name__ == '__main__': main()
