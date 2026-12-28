"""Озброєння на стоянці: візки з бомбами, контейнером і ракетами, бомби на брусах, блоки НАР на ложементах, підвісний бак, ящики.

Форма - фото Wikimedia Commons: візок і КМГУ (KMGU.jpg), ложементи й УБ-32 (DSC 3263 (8736356412).jpg, Kiev ukraine 1076 state aviation museum zhulyany (47)),
ОФАБ-250-270 (Bomb OFAB-250-270 2009 G1.jpg, FAB-250-270.JPG), ФАБ-500М-62 (Bomb FAB-500 M62 2008 G1.jpg), Р-27Р (Park Patriot 02) і Р-73 (креслення AA-11 Archer missile.PNG, Park Patriot 01/02).
Розміри з джерел: Р-27Р 4,08 м, Р-73 2,93 x 0,165 м, розмах 0,51 м. Не звірено з довідником, лише з пропорціями на фото: діаметр Р-27Р 0,23 м,
ОФАБ-250-270 1,46 x 0,325, ФАБ-500М-62 2,47 x 0,40, УБ-32 2,08 x 0,48, КМГУ 3,70 x 0,46 м. Припущення: бак 4,8 x 0,56 м, висоти візків, рами під ракети, ящики.
Написів і знаків немає навмисно. Осі: x праворуч, y уперед (ніс виробу), z вгору; центр рами в нулі. Запуск: python make_ordnance.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import Delaunay

import make_skp11 as Z
import make_stand_equipment as E
from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

W = H = 2048
REG = {'ofab': (0, 0, 640, 400), 'fab': (640, 0, 1024, 400), 'fin_g': (1664, 0, 384, 200), 'fin_a': (1664, 200, 384, 200), 'kmgu': (0, 400, 1408, 440), 'ub': (1408, 400, 640, 440),
       'r27': (0, 840, 1640, 260), 'crate': (1640, 840, 408, 160), 'crate_end': (1640, 1000, 200, 160), 'hole': (1840, 1000, 208, 160), 'lid': (1640, 1160, 408, 160), 'r73': (0, 1100, 1180, 200), 'fin_w': (1180, 1100, 460, 200),
       'tank': (0, 1300, 1640, 440), 'nose': (1640, 1320, 408, 408), 'orange': (0, 1744, 1024, 64), 'grey': (1024, 1744, 1024, 64), 'wood': (0, 1808, 1024, 64), 'yellow': (1024, 1808, 1024, 64),
       'steel': (0, 1872, 256, 64), 'dark': (256, 1872, 256, 64), 'rubber': (512, 1872, 256, 64), 'red': (768, 1872, 256, 64), 'green': (1024, 1872, 1024, 64), 'rope': (256, 1936, 256, 64)}
BODY = ('ofab', 'fab', 'kmgu', 'ub', 'r27', 'r73', 'tank')                                  # розгортки тіл обертання
X4 = [math.radians(a) for a in (45, 135, 225, 315)]
uv, flat, pipe, box = Z.uv, Z.flat, E.pipe, E.box


def bind():
    """спільні трубка й брусок з make_stand_equipment працюють з цим атласом"""
    Z.REG, Z.W, Z.H = REG, W, H; E.REG, E.W, E.H = REG, W, H; E.LONG = ('orange', 'grey', 'wood', 'yellow', 'green')


def turn(m, prof, reg, n=40, hard=32):
    """тіло обертання навколо y за профілем [(r, y)], заданим від хвоста до носа: нормалі з профілю, ребра гостріші за hard градусів лишаються гранями.
    Розгортка тіла: u - довжина, v - навколо, від низу через +x. Профіль, що йде назад, дає внутрішню поверхню"""
    P = [np.array(p, float) for p in prof]; n = max(8, n // 8 * 4) if Z.LOW else n; ys = [p[1] for p in P]; y0, y1 = min(ys), max(ys); S = []
    for a, b in zip(P, P[1:]): t = (b - a) / np.linalg.norm(b - a); S.append(np.array([t[1], -t[0]]))
    def nrm(i, before):
        a, b = S[max(i - 1, 0)], S[min(i, len(S) - 1)]
        if np.dot(a, b) < math.cos(math.radians(hard)): return a if before else b
        return (a + b) / np.linalg.norm(a + b)
    an = [2 * math.pi * k / n - math.pi / 2 for k in range(n + 1)]; per = 2 * math.pi * max(p[0] for p in P)
    for i in range(len(S)):
        na, nb = nrm(i, False), nrm(i + 1, True); disc = abs(S[i][1]) > .95
        def U(p, j):                                                                         # плаский торець - планарно на чисте місце розгортки, щоб фарба не тягнулася променями
            if reg not in BODY: return uv(reg, .5, .5)
            return uv(reg, .65 + p[0] * math.cos(an[j]) / (y1 - y0), .25 + p[0] * math.sin(an[j]) / per) if disc else uv(reg, (p[1] - y0) / (y1 - y0), j / n)
        for k in range(n):
            def V(p, q, j): c, s = math.cos(an[j]), math.sin(an[j]); return np.array([p[0] * c, p[1], p[0] * s]), np.array([q[0] * c, q[1], q[0] * s]), U(p, j)
            a, b, c, d = V(P[i], na, k), V(P[i + 1], nb, k), V(P[i + 1], nb, k + 1), V(P[i], na, k + 1)
            for t in ((a, b, c), (a, c, d)): Z.add_tri(m, *zip(*t))


def fin(m, pts, ang, t, reg, bevel=.010):
    """пласке крильце зі скошеними краями: pts [(r, y)] у площині через вісь виробу під кутом ang від +x"""
    c, s = math.cos(ang), math.sin(ang); e = np.array([c, 0, s]); nn = np.array([-s, 0, c]); P = [np.array(p, float) for p in pts]; (r0, y0), (r1, y1) = np.min(P, 0), np.max(P, 0)
    at = lambda p, h: e * p[0] + np.array([0, p[1], 0]) + nn * h; U = lambda p: uv(reg, (p[1] - y0) / (y1 - y0), (p[0] - r0) / (r1 - r0)); Q = P if Z.LOW else [np.array(q) for q in Z.offset(P, bevel)]; o = np.mean(Q, 0)
    for g in (1, -1):
        for k in range(len(Q)):
            q = (o, Q[k], Q[(k + 1) % len(Q)]); Z.add_tri(m, [at(p, g * t / 2) for p in q], [nn * g] * 3, [U(p) for p in q])
        if Z.LOW: continue
        for k in range(len(P)):
            j = (k + 1) % len(P); d = P[j] - P[k]; w = np.array([d[1], -d[0]]) / np.linalg.norm(d); w = w if np.dot(w, P[k] - o) > 0 else -w; n = nn * g * .8 + (e * w[0] + np.array([0, w[1], 0])) * .6
            A, B, C, D = at(P[k], 0), at(P[j], 0), at(Q[j], g * t / 2), at(Q[k], g * t / 2); u = [U(p) for p in (P[k], P[j], Q[j], Q[k])]
            Z.add_tri(m, (A, B, C), [n] * 3, u[:3]); Z.add_tri(m, (A, C, D), [n] * 3, (u[0], u[2], u[3]))


def lug(m, y, z, r=.030):
    """вухо підвіски"""
    if Z.LOW: return
    pipe(m, [(0, y - r, z - .01), (0, y - r, z + .025), (0, y, z + .05), (0, y + r, z + .025), (0, y + r, z - .01)], .010, 'steel', 8, bend=.02); box(m, -.022, .022, y - .05, y + .05, z - .012, z + .005, 'steel', .004)


# ---------------------------------------------------------------- вироби: вісь y, центр довжини в нулі
def ofab(m):
    """бік - Bomb OFAB-250-270 2009 G1.jpg, ніс і хвіст - Park Patriot 01/02, МАКС-2009: оперення не виступає за корпус, кільце вужче за крильця"""
    r = .1625; h = .728
    turn(m, [(0, -.500), (.030, -.500), (.060, -.495), (.062, -.460), (.092, -.452), (.099, -.43), (r - .004, -.200), (r + .002, -.192), (r + .002, -.180), (r, -.172), (r, .555), (r + .003, .562), (r + .003, .578), (r - .001, .586), (.158, .622), (.162, .632), (.172, .650), (.173, .668), (.166, .686), (.102, .702), (.099, .712), (.060, .718), (.057, .727), (.030, .731), (.028, .745), (0, .747)], 'ofab', 40)
    for a in X4: fin(m, [(.104, -h), (.168, -h), (.168, -.375), (.150, -.225), (.090, -.44)], a, .006, 'fin_g', .005)
    turn(m, [(.143, -.612), (.143, -h + .006), (.149, -h + .006), (.149, -.612), (.143, -.612)], 'fin_g', 40)
    for y in (-.03, .22): lug(m, y, r)


def fab(m):
    """бік - Bomb FAB-500 M62 2008 G1.jpg, хвіст - Park Patriot 01/02/03: розмах оперення не більший за корпус"""
    h = 1.235; r = .20
    turn(m, [(0, -1.215), (.022, -1.212), (.030, -1.195), (.052, -1.00), (.086, -.71), (.113, -.545), (.119, -.538), (.119, -.520), (.118, -.512), (.163, -.150), (.167, -.142), (.167, -.126), (.168, -.118), (.186, .10), (.197, .30), (r, .43), (r, .522), (r + .003, .528), (r + .003, .542), (r - .001, .550), (.194, .70), (.181, .82), (.164, .90), (.139, .985), (.107, 1.07), (.078, 1.145), (.0795, 1.150), (.054, 1.210), (.034, 1.212), (.032, h), (0, h)], 'fab', 44)
    for a in X4: fin(m, [(.024, -h + .03), (.198, -h + .01), (.198, -1.06), (.122, -.745), (.088, -.70), (.050, -1.00)], a, .007, 'fin_g', .006)
    turn(m, [(.176, -1.115), (.176, -h + .012), (.183, -h + .012), (.183, -1.115), (.176, -1.115)], 'fin_g', 44)
    for y in (.20, .45): lug(m, y, r - .004)


def kmgu(m):
    """KMGU.jpg, КМГУ.JPG (Полтава): прямий конус спереду, коротка заокруглена корма, малі крильця відхилені назад"""
    r = .23; h = 1.85
    turn(m, [(0, -1.78), (.08, -1.775), (.13, -1.755), (.175, -1.715), (.208, -1.655), (.225, -1.58), (r, -1.50), (r, .80), (.227, .87), (.217, .94), (.200, 1.01), (.016, h - .02), (.010, h - .005), (0, h)], 'kmgu', 48)
    for a in X4: fin(m, [(.165, -1.705), (.330, -1.87), (.330, -1.73), (.212, -1.56)], a, .010, 'fin_a')
    for y in (-.20, .05, .30): lug(m, y, r)
    for y in (-.60, .70): box(m, -.06, .06, y - .15, y + .15, r - .012, r + .012, 'steel', .006)


def r27(m):
    h = 2.04; r = .115; g = .98
    turn(m, [(0, -h + .03), (.070, -h + .03), (.085, -h), (.108, -h), (r, -h + .01)] + [(r * max(1 - t ** 1.9, 0) ** .5, h - g + g * t) for t in np.linspace(0, 1, 8 if Z.LOW else 18)], 'r27', 32)
    for a in X4:
        fin(m, [(r - .004, h - 1.42), (.215, h - 1.41), (.215, h - 1.16), (r - .004, h - .88)], a, .010, 'fin_w', .008)
        fin(m, [(r - .004, h - 1.98), (.150, h - 2.00), (.486, h - 2.20), (.470, h - 1.86), (.150, h - 1.80), (r - .004, h - 1.82)], a, .014, 'fin_w', .010)
        fin(m, [(r - .004, -h + .02), (.385, -h + .10), (.385, -h + .42), (r - .004, -h + .72)], a, .012, 'fin_w', .010)
    R = lambda y: r * max(1 - ((y - h + g) / g) ** 1.9, 0) ** .5 + .004                      # червоний чохол на голівці
    turn(m, [(R(h - .46), h - .46)] + [(R(y) + .003, y) for y in h - np.array([.455, .38, .28, .18, .10, .05, .02])] + [(0, h + .012)], 'red', 32)
    turn(m, [(0, -h - .03), (.085, -h - .03), (.092, -h - .02), (.092, -h + .005)], 'red', 24)
    for y in (h - 1.62, h - 2.75): box(m, -.018, .018, y - .05, y + .05, r - .006, r + .022, 'steel', .004)


def r73(m):
    """обводи - AA-11 Archer missile.PNG (довжина 2,93 м, калібр 165 мм, розмах 0,25 / 0,39 / 0,51 м), смуги й вузли - Park Patriot 01/02"""
    h = 1.465; r = .0825; Y = lambda d: h - d; low = Z.LOW
    turn(m, [(0, Y(2.89)), (.058, Y(2.89)), (.066, Y(2.86)), (.074, Y(2.85)), (.076, Y(2.79)), (r, Y(2.78)), (r, Y(.40)), (.080, Y(.32)), (.071, Y(.18)), (.052, Y(.065)), (.044, Y(.055))] + [(.043 * math.cos(q), Y(.045) + .045 * math.sin(q)) for q in np.linspace(0, math.pi / 2, 4 if low else 8)], 'r73', 28)
    for a in X4:
        fin(m, [(.066, Y(.225)), (.117, Y(.285)), (.125, Y(.30)), (.125, Y(.35)), (.078, Y(.36))], a, .006, 'fin_w', .004)
        fin(m, [(.078, Y(.365)), (.195, Y(.505)), (.195, Y(.545)), (.080, Y(.485))], a, .008, 'fin_w', .005)
        fin(m, [(r - .004, Y(2.04)), (.255, Y(2.14)), (.255, Y(2.665)), (r - .004, Y(2.665))], a, .010, 'fin_w', .007)
        fin(m, [(r + .006, Y(2.672)), (.255, Y(2.672)), (.255, Y(2.775)), (r + .006, Y(2.775))], a, .008, 'fin_w', .005)      # елерон
        if low: continue
        c, s = math.cos(a), math.sin(a)
        for d in (2.18, 2.55):                                                              # вузли кріплення крила
            for g in (1, -1):
                o = np.array([c * (r + .004) - g * s * .013, Y(d), s * (r + .004) + g * c * .013]); pipe(m, [o - np.array([0, .026, 0]), o + np.array([0, .026, 0])], .007, 'steel', 8)
    if not low:
        for d in (.92, 1.36, 2.18): box(m, -.020, .020, Y(d) - .035, Y(d) + .035, r - .006, r + .018, 'steel', .004)        # напрямні під пускову
        for k in range(4):                                                                  # газові рулі
            q = k * math.pi / 2; c, s = math.cos(q), math.sin(q); pipe(m, [(c * .060, Y(2.87), s * .060), (c * .050, Y(2.925), s * .050)], .010, 'steel', 8)
    turn(m, [(.066, Y(.135)), (.070, Y(.130)), (.060, Y(.070))] + [(.052 * math.cos(q), Y(.052) + .062 * math.sin(q)) for q in np.linspace(0, math.pi / 2, 4 if low else 8)], 'red', 24)


def ub32(m):
    """блок з 32 трубами (18 + 10 + 4): отвори справді прорізано в обтічнику, кожна труба має стінку й дно"""
    R = .2405; h = 1.04; tr = .030; k = 20; prof = lambda r: float(np.interp(r, [.088, .13, .17, .205, .228, R], [h - .16, .74, .63, .54, .47, .42]))
    turn(m, [(0, -h), (.10, -h), (.13, -h + .015), (.20, -.72), (.232, -.60), (R, -.50), (R, .42)], 'ub', 48)
    for y in (-.05, .20): lug(m, y, R)
    ring = lambda q, n, x=0, z=0: [(x + q * math.cos(a), z + q * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    C = ring(.203, 18) + [(q * math.cos(2 * math.pi * i / 10 + .3), q * math.sin(2 * math.pi * i / 10 + .3)) for q in (.128,) for i in range(10)]; U = lambda p: uv('nose', .5 + p[0] / R * .49, .5 + p[1] / R * .49)
    def nf(p): r = max(math.hypot(*p), .092); return np.array([p[0] / r, 0, p[1] / r]) * (prof(r - .004) - prof(r + .004)) / .008 + np.array([0, 1., 0])
    if Z.LOW: pts = ring(R, 24) + ring(.17, 24) + ring(.088, 24)
    else: pts = ring(R, 48) + ring(.0885, 24) + [p for x, z in C for p in ring(tr, k, x, z)] + [p for p in ring(.166, 40) if all(math.hypot(p[0] - x, p[1] - z) > tr + .004 for x, z in C)]
    pts = np.array(pts)
    for t in Delaunay(pts).simplices:
        q = pts[t]; c = q.mean(0)
        if math.hypot(*c) < .086 or (not Z.LOW and any(math.hypot(c[0] - x, c[1] - z) < tr * .97 for x, z in C)): continue
        Z.add_tri(m, [(p[0], prof(math.hypot(*p)), p[1]) for p in q], [nf(p) for p in q], [U(p) for p in q])
    for x, z in () if Z.LOW else C:
        g = ring(tr, k, x, z); d = min(prof(math.hypot(*p)) for p in g) - .10
        for a, b in zip(g, g[1:] + g[:1]):
            f = [np.array([p[0], y, p[1]]) for p, y in ((a, prof(math.hypot(*a))), (b, prof(math.hypot(*b))), (b, d), (a, d))]; nn = [np.array([x - p[0], 0, z - p[2]]) / tr for p in f]; w = [uv('hole', .5, v) for v in (.98, .98, .02, .02)]
            Z.add_tri(m, f[:3], nn[:3], w[:3]); Z.add_tri(m, (f[0], f[2], f[3]), (nn[0], nn[2], nn[3]), (w[0], w[2], w[3]))
        Z.cap(m, [np.array([p[0], d, p[1]]) for p in g], (0, 1, 0), lambda p, n_, c_: uv('hole', .5, .02))
    for a in X4:                                                                            # чотири передні труби
        q = Mesh(); turn(q, [(.0345, .80), (.0345, h - .004), (.031, h)] + ([(0, h)] if Z.LOW else []), 'grey', 20)
        if not Z.LOW: turn(q, [(.031, h), (.030, h - .14)], 'hole', 20); turn(q, [(.030, h - .14), (0, h - .14)], 'dark', 20)
        m.tris += moved(q, .052 * math.cos(a), 0, .052 * math.sin(a)).tris
    turn(m, [(.089, h - .165), (0, h - .165)], 'grey', 24); turn(m, [(.016, h - .17), (.016, h - .07), (0, h - .02)], 'grey', 12)


def tank(m):
    h = 2.40; r = .28; R = lambda y: r * (1 - max((y - .55) / (h - .55), 0) ** 2.1) if y > 0 else r * (1 - .86 * max((-y - .50) / (h - .50), 0) ** 1.9)
    turn(m, [(0, -h - .022), (.022, -h - .016)] + [(R(y), y) for y in np.linspace(-h, h, 14 if Z.LOW else 40)], 'tank', 44)
    for a in (math.radians(-20), math.radians(200)): fin(m, [(.03, -2.36), (.42, -2.36), (.42, -2.12), (.16, -1.62), (.08, -1.9)], a, .010, 'fin_a')
    for y in (-.25, .25): lug(m, y, r)
    box(m, -.07, .07, -.55, .55, r - .03, r + .012, 'steel', .008); Z.revolve(m, [(.04, -.02), (.04, .012), (.034, .018), (0, .018)], (0, 1.0, R(1.0)), (0, 0, 1), flat('steel'), 8 if Z.LOW else 18, caps=False)


# ---------------------------------------------------------------- візок, ложементи, ящики
def moved(src, x, y, z, yaw=0, roll=0):
    """крен навколо y, потім поворот у плані й перенесення"""
    cy, sy, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(roll), math.sin(roll); R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cr, 0, sr], [0, 1, 0], [-sr, 0, cr]]); out = Mesh()
    out.tris = [tuple((R @ np.asarray(p) + (x, y, z), R @ np.asarray(n), u) for p, n, u in t) for t in src.tris]; return out


def saddle(m, y, x, z, r, paint='orange', w=.07, t=.035, half=52):
    """сідло під круглий корпус: дуга з бруса під віссю (x, z), усередині гумова накладка"""
    A = np.radians(-90 + np.linspace(-half, half, 5 if Z.LOW else 13)); L = [(r + .008, r + .008 + t, w, paint)] + ([] if Z.LOW else [(r, r + .010, w * .8, 'rubber')])
    for r0, r1, w_, reg in L:
        P = lambda a, q, s: np.array([x + q * math.cos(a), y + s * w_ / 2, z + q * math.sin(a)]); D = lambda a: np.array([math.cos(a), 0, math.sin(a)])
        def quad(p, n, a, b, v): u = [uv(reg, (q + 3) * r / 4, e) for q, e in ((a, v[0]), (b, v[0]), (b, v[1]), (a, v[1]))]; Z.add_tri(m, p[:3], n[:3], u[:3]); Z.add_tri(m, (p[0], p[2], p[3]), (n[0], n[2], n[3]), (u[0], u[2], u[3]))
        for a, b in zip(A, A[1:]):
            for q, g in ((r1, 1), (r0, -1)): quad([P(a, q, -1), P(b, q, -1), P(b, q, 1), P(a, q, 1)], [D(a) * g, D(b) * g, D(b) * g, D(a) * g], a, b, (0, 1))
            for s in (-1, 1): quad([P(a, r0, s), P(b, r0, s), P(b, r1, s), P(a, r1, s)], [np.array([0, s, 0])] * 4, a, b, (.2, .6))
        for a, s in ((A[0], -1), (A[-1], 1)): Z.cap(m, [P(a, r0, -1), P(a, r0, 1), P(a, r1, 1), P(a, r1, -1)], np.array([-math.sin(a), 0, math.cos(a)]) * s, flat(reg))


def tyre(m, x, y, z, r, w, side=1):
    """колесо з KMGU.jpg: литий помаранчевий диск урівень із бандажем, тонка гума, маточина назовні"""
    n = 8 if Z.LOW else 28
    Z.revolve(m, [(r * .84, -w / 2), (r * .96, -w / 2), (r, -w * .38), (r, w * .38), (r * .96, w / 2), (r * .84, w / 2)], (x, y, z), (1, 0, 0), flat('rubber'), n, caps=False)
    for q in (-1, 1): Z.revolve(m, [(0, q * w * .42), (r * .40, q * w * .42), (r * .72, q * w * .36), (r * .78, q * w * .54), (r * .85, q * w * .54), (r * .85, q * w * .40)], (x, y, z), (1, 0, 0), flat('orange'), n, caps=False, face=q)
    Z.revolve(m, [(.030, side * w * .40), (.030, side * w * .95), (.024, side * w * 1.05), (0, side * w * 1.05)], (x, y, z), (1, 0, 0), flat('orange'), 6 if Z.LOW else 16, caps=False, face=side)


def trolley(m, L, zax, r, sads, half=.27, xs=(0,), bar=1.02):
    """візок за KMGU.jpg: дві труби хребта на рівні осей, колеса на цапфах збоку, ложементи на колодках, дишло згином лежить на бетоні. sads - y сідел, xs - осі виробів"""
    p = 'orange'; wr = .095; zf = wr + .038; y1 = L / 2; xr = .095; zb = zax - r; xw = half + .06; ya = y1 - .06
    for s in (-1, 1): pipe(m, [(s * xr, -y1, zf), (s * xr, y1, zf)], .030, p, 16)
    for y in (-ya, ya):                                                                      # цапфи й колеса
        pipe(m, [(-xw + .02, y, wr), (xw - .02, y, wr)], .026, p, 14); box(m, -xr - .05, xr + .05, y - .045, y + .045, wr - .020, zf + .040, p, .008)
        for s in (-1, 1): tyre(m, s * xw, y, wr, wr, .046, s); box(m, s * (xr + .04), s * (half + .015), y - .022, y + .022, wr + .012, wr + .042, p, .004)
    for y in sads:
        w = max(abs(x) for x in xs) + min(r * .75, .16); box(m, -max(w, xr + .05), max(w, xr + .05), y - .032, y + .032, zf + .016, zf + .050, p, .005)
        for x in xs:
            saddle(m, y, x, zax, r, p)
            if zb - .043 > zf + .06: box(m, x - .03, x + .03, y - .025, y + .025, zf + .045, zb - .02, p, .004)
            for s in (-1, 1): a = math.radians(-90 + s * 46); pipe(m, [(x + s * min(r * .75, .16), y, zf + .045), (x + s * (r + .04) * math.sin(math.radians(46)), y, zax + (r + .04) * math.sin(a))], .013, p, 10)
    for s in (-1, 1): pipe(m, [(s * (half - .02), ya, wr), (s * .055, y1 + .10, zf)], .018, p, 12)      # розкоси до шворня дишла
    for s in (-1, 1): box(m, s * .045 - .008, s * .045 + .008, y1 - .02, y1 + .15, zf - .032, zf + .032, p, .004)
    pipe(m, [(-.075, y1 + .11, zf), (.075, y1 + .11, zf)], .012, 'steel', 10)
    ye = y1 + bar; pipe(m, [(0, y1 + .10, zf), (0, ye, .026), (0, ye + .30, .27)], .026, p, 16, bend=.07); pipe(m, [(-.21, ye + .30, .275), (.21, ye + .30, .275)], .024, p, 16)


def crate(m, l, w, h):
    """дерев'яний ящик: дощаний корпус, планки, замки, мотузяні ручки; довгий бік уздовж y"""
    hx, hy = w / 2, l / 2; b = .018
    def pan(P, n, reg):
        U = [uv(reg, *q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))]
        for k in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [np.array(P[i], float) for i in k], [n] * 3, [U[i] for i in k])
    for s in (-1, 1):
        pan([(s * hx, -s * hy, 0), (s * hx, s * hy, 0), (s * hx, s * hy, h), (s * hx, -s * hy, h)], (s, 0, 0), 'crate'); pan([(s * hx, s * hy, 0), (-s * hx, s * hy, 0), (-s * hx, s * hy, h), (s * hx, s * hy, h)], (0, s, 0), 'crate_end')
        box(m, -hx, hx, s * hy, s * (hy + b), h * .30, h * .30 + .05, 'green', .004)
    pan([(hx, -hy, h), (hx, hy, h), (-hx, hy, h), (-hx, -hy, h)], (0, 0, 1), 'lid'); pan([(hx, -hy, 0), (hx, hy, 0), (-hx, hy, 0), (-hx, -hy, 0)], (0, 0, -1), 'lid')
    for y in (-hy * .68, hy * .68):
        box(m, -hx - b, hx + b, y - .035, y + .035, h, h + b, 'green', .004)
        for s in (-1, 1): box(m, s * hx, s * (hx + b), y - .035, y + .035, .0, h, 'green', .004)
    if Z.LOW: return
    for y in (-hy * .35, hy * .35):                                                         # замки й завіси
        box(m, hx, hx + .012, y - .022, y + .022, h - .07, h - .005, 'steel', .003); box(m, hx + .010, hx + .022, y - .010, y + .010, h - .055, h - .015, 'steel', .003); box(m, -hx - .008, -hx, y - .03, y + .03, h - .05, h + .004, 'steel', .003)
    for s in (-1, 1): y = s * (hy + .004); pipe(m, [(-hx * .45, y, h * .56), (-hx * .40, y + s * .06, h * .44), (hx * .40, y + s * .06, h * .44), (hx * .45, y, h * .56)], .010, 'rope', 8, bend=.05)


def made(fn, *a): m = Mesh(); fn(m, *a); return m


def put(m, fn, x, y, z, yaw=0, roll=0): m.tris += moved(made(fn), x, y, z, yaw, roll).tris


# ---------------------------------------------------------------- об'єкти
def t_ofab(m): trolley(m, 1.15, .375, .1625, (-.10, .40)); put(m, ofab, 0, .04, .375)


def t_fab(m): trolley(m, 1.35, .415, .199, (.12, .46)); put(m, fab, 0, -.12, .415)


def t_kmgu(m): trolley(m, 1.85, .445, .23, (-.80, .62), half=.30, bar=1.45); put(m, kmgu, 0, .40, .445)


def t_r27(m): trolley(m, 1.90, .56, .115, (-.80, .41)); put(m, r27, 0, -.05, .56)


def t_r73(m): trolley(m, 1.60, .42, .0825, (-.50, .48), half=.40, xs=(-.30, .30)); put(m, r73, -.30, .0, .42); put(m, r73, .30, .0, .42)


def timber_bombs(m):
    """чотири бомби на двох брусах, підклинені з обох боків"""
    for y in (-.02, .40): box(m, -1.12, 1.12, y - .07, y + .07, 0, .12, 'wood', .010)
    for k in range(4):
        x = -.78 + k * .52; put(m, ofab, x, .03 if k == 2 else 0, .12 + .1625, 0, (0, .25, -.15, .1)[k])
        if not Z.LOW:
            for y in (-.02, .40):
                for s in (-1, 1): Z.rext(m, [(x + s * q, z) for q, z in ((.070, .118), (.160, .118), (.160, .178), (.125, .178), (.095, .150), (.070, .136))], y - .05, y + .05, .004, lambda p, n, c: uv('wood', .3 + p[1] * .25, (p[0] * 3 + p[2] * 3) % 1), 'y', 1)


def pods(m):
    """два блоки УБ-32 на помаранчевих ложементах"""
    for x, dy, roll in ((-.34, 0, .1), (.34, .06, -.2)):
        for y in (-.36, .24): saddle(m, y + dy, x, .315, .2405, 'orange', .09, .045, 42); box(m, x - .19, x + .19, y + dy - .06, y + dy + .06, 0, .05, 'orange', .006)
        for y in (-.36, .24):
            for s in (-1, 1): box(m, x + s * .165 - .02, x + s * .165 + .02, y + dy - .04, y + dy + .04, .045, .10, 'orange', .004)
        put(m, ub32, x, dy, .315, 0, roll)


def tank_cradle(m):
    """підвісний бак на двох козлах із труб"""
    z = .62; p = 'yellow'
    for y, r in ((-.95, .264), (.85, .270)):
        saddle(m, y, 0, z, r, p, .08, .03, 55)
        for s in (-1, 1):
            a = math.radians(-90 + s * 50); q = r + .03; pipe(m, [(q * math.cos(a), y, z + q * math.sin(a)), (s * .36, y, .03)], .020, p, 12); box(m, s * .36 - .03, s * .36 + .03, y - .30, y + .30, 0, .035, p, .005)
            for g in (-1, 1): pipe(m, [(s * .30, y, .24), (s * .36, y + g * .26, .035)], .013, p, 8)
        pipe(m, [(-.33, y, .13), (.33, y, .13)], .015, p, 10); box(m, -.03, .03, y - .025, y + .025, .13, z - r - .02, p, .004)
    for s in (-1, 1): pipe(m, [(s * .345, -.95, .08), (s * .345, .85, .08)], .014, p, 8)
    put(m, tank, 0, 0, z)


def crates(m):
    """штабель ящиків на підкладках, один короткий відставлено вбік"""
    h = .24; b = .07
    for y in (-.45, .45): box(m, -.60, 1.00, y - .05, y + .05, 0, b, 'wood', .006)
    for x, y, k, a in ((-.32, 0, 0, 0), (.20, .02, 0, 0), (.72, -.02, 0, 0), (-.30, .01, 1, .01), (.22, 0, 1, -.015), (-.06, .03, 2, .03)): m.tris += moved(made(crate, 1.48, .44, h), x, y, b + k * (h + .018), a).tris
    m.tris += moved(made(crate, .92, .40, .30), 1.42, .10, 0, .35).tris


# ---------------------------------------------------------------- текстура
COL = {'ofab': (120, 126, 126), 'fab': (108, 114, 114), 'fin_g': (116, 122, 122), 'fin_a': (158, 162, 164), 'kmgu': (160, 164, 166), 'ub': (162, 166, 168), 'nose': (164, 168, 170), 'r27': (206, 206, 200), 'r73': (206, 206, 200), 'fin_w': (200, 200, 195),
       'tank': (148, 154, 156), 'crate': (74, 84, 52), 'crate_end': (74, 84, 52), 'lid': (76, 86, 54), 'hole': (112, 108, 98), 'orange': (206, 74, 26), 'grey': (150, 154, 155), 'wood': (128, 108, 82), 'yellow': (206, 152, 34), 'steel': (140, 142, 142),
       'dark': (24, 24, 23), 'rubber': (38, 38, 37), 'red': (172, 30, 26), 'green': (70, 80, 50), 'rope': (150, 130, 96)}
# ділянка: (поріг потертостей, пил); менший поріг - більше сколів
WEAR = {'ofab': (1.55, .12), 'fab': (1.55, .14), 'fin_g': (1.5, .12), 'kmgu': (2.1, .10), 'ub': (2.1, .10), 'nose': (2.2, .06), 'fin_a': (2.1, .10), 'tank': (2.1, .14), 'r27': (2.5, .04), 'r73': (2.5, .04), 'fin_w': (2.4, .05), 'orange': (1.6, .15),
        'yellow': (1.6, .15), 'grey': (1.9, .1), 'green': (1.5, .16), 'crate': (1.5, .14), 'crate_end': (1.5, .14), 'lid': (1.3, .22), 'red': (2.4, .08)}


def textures():
    rng = np.random.default_rng(41); n = lambda h, w, *s: noise(rng, h, w, *s); im = Image.new('RGB', (W, H), (110, 112, 112)); d = ImageDraw.Draw(im); rel = np.zeros((H, W)); gloss = np.full((H, W), 60.); metal = np.zeros((H, W))
    for k, c in COL.items(): x, y, w, h = REG[k]; d.rectangle([x, y, x + w - 1, y + h - 1], fill=c)
    A = lambda a, k: a[REG[k][1]:REG[k][1] + REG[k][3], REG[k][0]:REG[k][0] + REG[k][2]]; tone = lambda k, f: tuple(int(c * f) for c in COL[k])
    def seam(k, u=None, v=None, w=2):
        x, y, rw, rh = REG[k]
        if u is not None: a = x + int(u * rw); d.line([(a, y), (a, y + rh - 1)], fill=tone(k, .55), width=w); rel[y:y + rh, a:a + w] -= 1.6
        else: b = y + int((1 - v) * rh); d.line([(x, b), (x + rw - 1, b)], fill=tone(k, .6), width=w); rel[b:b + w, x:x + rw] -= 1.4
    def rivets(k, u=None, v=None, step=9, a=0, b=1):
        x, y, rw, rh = REG[k]; L = rh if u is not None else rw
        for t in range(int(a * L) + 3, int(b * L) - 3, step):
            px, py = (x + int(u * rw), y + t) if u is not None else (x + t, y + int((1 - v) * rh)); d.ellipse([px - 1, py - 1, px + 1, py + 1], fill=tone(k, .74)); rel[py - 1:py + 1, px - 1:px + 1] += 1.2
    def band(k, u0, u1, c): x, y, rw, rh = REG[k]; d.rectangle([x + int(u0 * rw), y, x + int(u1 * rw), y + rh - 1], fill=c)
    for u in (.250, .846, .855): seam('ofab', u)
    seam('ofab', v=.5)
    for u in (.277, .437, .708, .965): seam('fab', u)
    for u in (.076, .43, .57, .70, .775): seam('kmgu', u); rivets('kmgu', u - .006); rivets('kmgu', u + .008)
    for v in (.08, .40, .60, .92): rivets('kmgu', v=v, a=.1, b=.78); seam('kmgu', v=v + .012, w=1)
    x, y, w, h = REG['kmgu']
    for v in (.25, .75): c = y + int((1 - v) * h); d.ellipse([x + int(.738 * w) - 26, c - 34, x + int(.738 * w) + 26, c + 34], outline=(96, 98, 100), width=2)
    for u in (.16, .24, .50, .94): seam('ub', u); rivets('ub', u + .012)
    for a, b in ((.595, .63), (.36, .378), (.23, .248)): band('r27', a, b, (38, 38, 38))     # чорні смуги Р-27Р
    for u in (.755, .655, .59, .48, .30, .17): seam('r27', u)
    for u in (.938, .862, .707, .614, .531, .255, .124): seam('r73', u)
    for a, b in ((.695, .769), (.467, .533), (.290, .331)): band('r73', a, b, (38, 38, 38))     # чорні смуги Р-73
    for u in (.10, .26, .42, .58, .74, .90): seam('tank', u); rivets('tank', u + .006)
    for v in (.25, .75): seam('tank', v=v, w=1)
    for k in ('fin_g', 'fin_a', 'fin_w'):
        x, y, w, h = REG[k]; d.rectangle([x + 8, y + 8, x + w - 9, y + h - 9], outline=tone(k, .82), width=2); rivets(k, v=.10, step=14); rivets(k, v=.18, step=14)
    for k in ('crate', 'crate_end', 'lid'):                                                  # дошки
        x, y, w, h = REG[k]
        for q in (1, 2): b = y + q * h // 3; d.line([(x, b), (x + w, b)], fill=(38, 42, 28), width=2); rel[b:b + 2, x:x + w] -= 3
    x, y, w, h = REG['hole']; im.paste(Image.fromarray((np.array(COL['hole']) * np.linspace(1, .16, h)[:, None, None] * np.ones((h, w, 1))).astype(np.uint8)), (x, y))
    rgb = np.asarray(im).astype(float).copy(); DUST, RUST, OIL, BARE, PINE = (np.array(c, float) for c in ((126, 112, 92), (104, 60, 38), (62, 56, 48), (150, 148, 142), (150, 126, 92)))
    def blend(k, a, c): s = A(rgb, k); s[:] = s * (1 - a[..., None]) + c * a[..., None]
    rgb *= 1 + n(H, W, 2.2)[..., None] * .018 + n(H, W, 40)[..., None] * .025
    for k, (chip, dust) in WEAR.items():
        x, y, w, h = REG[k]; c = np.clip((n(h, w, 1.5, 2.2) * .5 + n(h, w, 10, 16) * .75 - chip) * 2.2, 0, 1); wood = k in ('green', 'crate', 'crate_end', 'lid')
        blend(k, np.clip(c * 1.4, 0, .6), PINE if wood else BARE)
        if not wood: blend(k, np.clip(c - .3, 0, 1) * (.9 if k in ('ofab', 'fab', 'fin_g', 'orange', 'yellow') else .25), RUST)
        blend(k, np.clip(n(h, w, 7, 24) * .10 + dust, 0, .4), DUST); A(rel, k)[:] -= c * .5; A(gloss, k)[:] = (25 if wood else 130 if k in ('r27', 'r73', 'fin_w') else 100) - c * 50
        if k in BODY:                                                                        # бруд знизу, патьоки з боків
            v = np.linspace(1, 0, h)[:, None]; blend(k, np.clip(1 - np.minimum(v, 1 - v) / .12, 0, 1) * np.clip(n(h, w, 8) * .2 + .30, 0, .5), OIL); blend(k, np.clip(n(h, w, 18, 4) * .14 - .08, 0, .2) * (np.abs(v - .5) < .34), OIL)
    for k in ('kmgu', 'ub', 'nose', 'fin_a', 'tank', 'grey'): A(metal, k)[:] = 110; A(gloss, k)[:] += 25
    for k, f in (('wood', 1), ('crate', .5), ('crate_end', .5), ('lid', .5), ('green', .5)): x, y, w, h = REG[k]; g = n(h, w, .9, 40); A(rgb, k)[:] *= 1 + g[..., None] * .085 * f; A(rel, k)[:] += g * .35; blend(k, np.clip(n(h, w, 4, 30) * .25 - .1, 0, .35), np.array([84, 74, 60.]))
    x, y, w, h = REG['rope']; yy, xx = np.mgrid[0:h, 0:w]; A(rgb, 'rope')[:] *= (1 + .18 * np.sin((xx + yy * 2) * .5))[..., None]
    A(metal, 'steel')[:] = 190
    for k, g in (('steel', 140), ('rubber', 30), ('dark', 20), ('hole', 30), ('wood', 22), ('rope', 15)): A(gloss, k)[:] = g
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(texture_path('ordnance.png'), optimize=True)
    nm = np.asarray(normal_map(rel, gloss, 0)).copy(); nm[..., 2] = metal; Image.fromarray(nm, 'RGBA').save(texture_path('ordnance_NML.png'), optimize=True)


ITEMS = [('trolley_ofab250', t_ofab), ('trolley_fab500', t_fab), ('trolley_kmgu', t_kmgu), ('trolley_r27', t_r27), ('trolley_r73_pair', t_r73), ('ofab250_on_timber', timber_bombs), ('rocket_pods_ub32', pods), ('drop_tank_cradle', tank_cradle), ('ordnance_crates', crates)]


def main():
    bind(); textures()
    for name, fn in ITEMS:
        L = []
        for low in (False, True): Z.LOW = low; E._k[0] = 5; L.append(made(fn))
        Z.LOW = False; P = np.array([q[0] for t in L[0].tris for q in t])
        write_obj8(object_path('ordnance/%s.obj' % name), [(L[0], 0, 120), (L[1], 120, 900)], '../../textures/ordnance.png', '../../textures/ordnance_NML.png'); print(name, len(L[0].tris), len(L[1].tris), P.min(0).round(3), P.max(0).round(2))


if __name__ == '__main__':
    main()
