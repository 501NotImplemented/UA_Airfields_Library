"""Аеродромний пересувний агрегат АПА-5Д на шасі Урал-4320: кабіна й передок за кресленням, кузов агрегату за фото.

Джерела: креслення Урал-4320 Dr Dan Saranga (the-blueprints.com, ural-4320-4.png, 2008 x 2353, вид збоку 260 px/м) і
габаритне креслення Урал-4320-1112-41 (getoutlines.com): довжина 7.588 м, ширина 2.5 м, висота кабіни 2.715 м,
база 3.525 + 1.4 м, звис спереду 1.492 м і ззаду 1.095 м, колія 2.0 м, шини 1220 x 400-533.
Кузов АПА-5Д за фото Wikimedia Commons: Airfield_starter_unit_APA-5D_-_rear.jpg і _-_front.jpg, APA-5D.jpg,
APA-5_at_Lipetsk_Air_Base_(1).jpg і (2).jpg: позаду висока шафа керування з люком, знаком «електрика» й роз'ємами кабелів,
посередині низький капот агрегату із заокругленим верхом, обабіч ґратчасті стелажі з кабелями, великі крила над візком,
запасне колесо стоїть за кабіною зліва.
Припущення: ширина кабіни 1.9 м за видом згори (вид спереду креслення спотворений), розміри шафи, капота агрегату й стелажів
з фото без креслень, без номерних знаків і написів. Дві розмальовки: apa5d_khaki (усе хакі) і apa5d_green (кабіна хакі,
кузов агрегату темно-зелений, як на фото з Commons). Бампер у жовто-чорну смугу, як на аеродромах.
Осі: x праворуч, y уперед (кабіна на північ при курсі 0), z вгору; y = 0 на задньому краї.
Запуск: python make_apa5d.py [тека виводу]"""
import math

import numpy as np
from PIL import Image, ImageDraw

import make_skp11 as Z
from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

W, H = 2048, 1024
REG = {'cab': (0, 0, 640, 512), 'cabtop': (640, 0, 384, 384), 'cabfront': (1024, 0, 384, 384),
       'body': (0, 512, 640, 448), 'bodyend': (640, 384, 384, 384), 'bodytop': (1024, 384, 384, 384), 'crear': (640, 768, 384, 256),
       'bumper': (1408, 0, 512, 64), 'tread': (1408, 64, 512, 64), 'tside': (1408, 128, 512, 64),
       'rimtex': (1408, 192, 128, 128), 'lamp': (1536, 192, 128, 128), 'lamp_a': (1664, 192, 64, 64), 'dash': (1728, 192, 256, 64)}
SW = ['glass', 'dark', 'black', 'chrome', 'chassis', 'red', 'amber', 'green', 'white', 'steel', 'rim', 'interior', 'lens_w', 'rubber',
      'tank', 'seat', 'cable', 'orange', 'yellow', 'cabpaint']
assert not set(SW) & set(REG)                                                              # зразок кольору з назвою ділянки затер би її
for i, n in enumerate(SW): REG[n] = (1408 + (i % 8) * 64, 320 + (i // 8) * 64, 64, 64)
Z.REG, Z.W, Z.H = REG, W, H                                                                 # спільні примітиви make_skp11 беруть атлас звідси
uv, grid, cap, rext, revolve, tube, boxr, flat, rounded, offset, sweep, side_grid, flipped, add_tri = (
    Z.uv, Z.grid, Z.cap, Z.rext, Z.revolve, Z.tube, Z.boxr, Z.flat, Z.rounded, Z.offset, Z.sweep, Z.side_grid, Z.flipped, Z.add_tri)

# ---------------------------------------------------------------- розміри з креслення: y = (1975 - px) / 260, z = (785 - py) / 260
R, HW, RI = .62, .20, .27                                                                   # шина 1220 x 400-533: радіус, півширина, обід
AXF, AXM, AXR, TR = 6.05, 2.53, 1.10, 1.0                                                   # осі й півколія
CW = .95                                                                                    # півширина кабіни
CABP = [(4.385, 1.25), (5.79, 1.25), (5.755, 2.25), (5.545, 2.64), (5.50, 2.71), (4.43, 2.725), (4.385, 2.63)]   # бічний обрис кабіни (y, z)
Z.cab_w = lambda z: CW                                                                      # боковини кабіни Урала прямі


def hood_top(Y): return float(np.interp(Y, [5.78, 6.06, 6.44, 6.83, 7.10, 7.30, 7.38], [2.23, 2.22, 2.165, 2.10, 2.03, 1.95, 1.85]))
def hood_tw(Y): return float(np.interp(Y, [5.78, 7.38], [.80, .45]))                       # півширина верху капота
def hood_bw(Y): return float(np.interp(Y, [5.78, 7.38], [.90, .62]))                       # півширина капота на рівні крил
def fen_top(Y): return float(np.interp(Y, [5.22, 5.32, 5.45, 5.60, 5.75, 7.06], [.92, 1.08, 1.30, 1.50, 1.62, 1.62]))
def fen_bot(Y):
    arch = R + math.sqrt(max(.80 ** 2 - (Y - AXF) ** 2, 0)) if abs(Y - AXF) < .80 else 0    # арка 0.80 м від осі колеса
    return min(max(1.21 if Y > AXF else .90, arch), fen_top(Y) - .06)


# ---------------------------------------------------------------- проєкції UV
def cab_uv(p, n, c):
    a = np.abs(n)
    if a[2] > max(a[0], a[1]) and n[2] > 0: return uv('cabtop', (p[0] + 1.25) / 2.5, (p[1] - 4.2) / 3.6)
    if a[0] >= a[1]: return uv('cab', (p[1] - 4.2) / 3.6, p[2] / 2.9)
    return uv('cabfront', (p[0] + 1.25) / 2.5, p[2] / 2.9)


def body_uv(p, n, c):
    a = np.abs(n)
    if a[2] > max(a[0], a[1]):
        return uv('bodytop', (p[0] + 1.25) / 2.5, p[1] / 4.2) if n[2] > 0 else uv('chassis', .5, .5)
    if a[1] > a[0]: return uv('bodyend', (p[0] + 1.25) / 2.5 if n[1] < 0 else (1.25 - p[0]) / 2.5, (p[2] - .9) / 2.2)
    return uv('body', p[1] / 4.2 if n[0] < 0 else 1 - p[1] / 4.2, (p[2] - .9) / 2.2)


def cabinet_uv(p, n, c):
    a = np.abs(n)
    if a[1] > max(a[0], a[2]) and n[1] < 0: return uv('crear', (p[0] + 1.15) / 2.3, (p[2] - 1.45) / 1.5)   # задня стінка шафи з люком і знаком
    return body_uv(p, n, c)


# ---------------------------------------------------------------- примітиви
def quad(m, P, uvn):
    P = [np.asarray(p, float) for p in P]; nrm = np.cross(P[1] - P[0], P[2] - P[0]); nrm /= np.linalg.norm(nrm) + 1e-12
    f = (lambda p: uvn(p, nrm, P[0])) if callable(uvn) else (lambda p: uv(uvn, .5, .5))
    for t in ((0, 1, 2), (0, 2, 3)): add_tri(m, [P[i] for i in t], [nrm] * 3, [f(P[i]) for i in t])


def obox(m, c, ex, ey, ez, uvn, bottom=True):
    """брусок з центром c і піввекторами ex, ey, ez (довільна орієнтація)"""
    c, ex, ey, ez = (np.asarray(v, float) for v in (c, ex, ey, ez))
    P = lambda i, j, k: c + ex * i + ey * j + ez * k
    faces = [((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)), ((-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1)),
             ((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)), ((-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)),
             ((-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)), ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1))]
    for k, f in enumerate(faces):
        if k == 1 and not bottom: continue
        q = [P(*v) for v in f]; nrm = np.cross(q[1] - q[0], q[2] - q[0]); ctr = sum(q) / 4
        if np.dot(nrm, ctr - c) < 0: q = q[::-1]
        quad(m, q, uvn)


def cable(m, pts, r=.026, seg=5):
    """кабель уздовж ламаної, згладженої Кетмелла-Рома"""
    P = [np.asarray(p, float) for p in pts]; path = []
    for k in range(len(P) - 1):
        p0, p1, p2, p3 = P[max(k - 1, 0)], P[k], P[k + 1], P[min(k + 2, len(P) - 1)]
        for t in np.linspace(0, 1, 3, endpoint=False):
            path.append(.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    path.append(P[-1])
    if Z.LOW: path = path[::3] + ([path[-1]] if len(path) % 3 != 1 else []); seg = 4
    sec = [(r * math.cos(2 * math.pi * k / seg), r * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
    sweep(m, path, sec, flat('cable'), closed=True)


def revolve_from(m, prof, c, axis, uvf, seg, src):
    """обертання профілю з нормалями від точки src: для дисків, де центр профілю лежить майже в площині грані"""
    axis = np.asarray(axis, float); c = np.asarray(c, float); src = np.asarray(src, float)
    ref = np.array([0, 0, 1.]) if abs(axis[2]) < .9 else np.array([1., 0, 0])
    e1 = np.cross(axis, ref); e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1)
    G = [[c + axis * a + (e1 * math.cos(2 * math.pi * k / seg) + e2 * math.sin(2 * math.pi * k / seg)) * r for k in range(seg)] for r, a in prof]
    grid(m, G, uvf, close_j=True, nfix=lambda p, n: n if np.dot(n, p - src) >= 0 else -n)


# ---------------------------------------------------------------- колесо 1220 x 400-533 з ґрунтозачепами «ялинкою» і ступицею підкачки
def wheel(m, x, y, zc, s, seg, lugs=True):
    rt = R - .022                                                                           # основа протектора, зачепи до R
    prof = [(RI, -HW * .80), (RI + .07, -HW * .97), (R - .09, -HW), (R - .035, -HW * .88), (rt, -HW * .62), (rt, HW * .62),
            (R - .035, HW * .88), (R - .09, HW), (RI + .07, HW * .97), (RI, HW * .80)]
    def tuv(p, n, c):
        d = p - np.array([x, y, zc]); ang = (math.atan2(d[2], d[1]) / (2 * math.pi)) % 1
        rr = math.hypot(d[1], d[2]); dc = c - np.array([x, y, zc]); ac = (math.atan2(dc[2], dc[1]) / (2 * math.pi)) % 1 * 4
        ap = ang * 4; ap += round((ac - ap) / 4) * 4 if abs(ac - ap) > 2 else 0
        u = ap - math.floor(ac)
        if rr > rt - .01 and abs(d[0]) < HW * .7: return uv('tread', u, (d[0] + HW) / (2 * HW))
        return uv('tside', u, (rr - RI) / (R - RI))
    nseg = seg + seg // 4
    revolve(m, prof, (x, y, zc), (1, 0, 0), tuv, nseg, caps=False)
    revolve(m, [(RI + .004, -HW * .9), (RI + .004, HW * .9)], (x, y, zc), (1, 0, 0), flat('rim'), nseg, caps=False, face='in')
    revolve(m, [(.0, -s * HW * .75), (RI + .01, -s * HW * .75)], (x, y, zc), (1, 0, 0), flat('rim'), nseg, caps=False, face=-s)   # внутрішній бік закритий
    rim = [(.0, s * .115), (.07, s * .115), (.085, s * .085), (.15, s * .07), (.20, s * .035), (.255, s * .05), (.28, s * .10), (.30, s * .13), (.30, -s * .12), (.0, -s * .12)]
    revolve_from(m, rim, (x, y, zc), (1, 0, 0), lambda p, n, c: uv('rimtex', (p[1] - y) / .58 + .5, (p[2] - zc) / .58 + .5), nseg, (x - s * .6, y, zc))   # стільки ж сегментів, як у шини: без щілин
    revolve_from(m, [(.0, s * .16), (.045, s * .16), (.06, s * .14), (.065, s * .11)], (x, y, zc), (1, 0, 0), flat('rim'), 12 if seg > 12 else 6, (x - s * .6, y, zc))   # ковпак ступиці з краном підкачки
    if seg > 12:
        tube(m, (x + s * .14, y, zc + .04), (x + s * .12, y + .05, zc + .16), .008, 'black', 4)
        for k in range(8):                                                                  # гайки
            a = 2 * math.pi * k / 8; yy, zz = y + .12 * math.cos(a), zc + .12 * math.sin(a)
            tube(m, (x + s * .075, yy, zz), (x + s * .097, yy, zz), .016, 'steel', 6)
    if lugs and seg > 12:                                                                   # ґрунтозачепи у два ряди, ялинкою
        nl = 18
        for side in (-1, 1):
            for k in range(nl):
                th = 2 * math.pi * (k + (.5 if side > 0 else 0)) / nl
                rad = np.array([0, math.cos(th), math.sin(th)]); tan = np.array([0, -math.sin(th), math.cos(th)])
                ax = np.array([1., 0, 0]); phi = math.radians(28) * side
                a_ = ax * math.cos(phi) + tan * math.sin(phi); t_ = np.cross(rad, a_); t_ /= np.linalg.norm(t_)
                c = np.array([x, y, zc]) + rad * (rt + .011) + ax * side * .065
                obox(m, c, a_ * .06, t_ * .032, rad * .0115, lambda p, n, c_: uv('tread', .5, .5), bottom=False)


# ---------------------------------------------------------------- кабіна й передок
def shell_rows(Ys, sec):
    return [[np.array([px, Y, pz]) for px, pz in sec(Y)] for Y in Ys]


def hood_sec(Y):
    ht, tw, bw = hood_top(Y), hood_tw(Y), hood_bw(Y)
    half = [(0, ht), (tw * .6, ht - .012), (tw * .9, ht - .04), (tw, ht - .075), (tw + .05, ht - .15), (bw - .02, max(ht - .30, 1.66)), (bw, 1.62)]
    return [(-x, z) for x, z in reversed(half) if x > 0] + half


def fen_sec(Y, s):
    ft, fb = fen_top(Y), fen_bot(Y); xi = hood_bw(Y) if Y >= 5.78 else CW
    pts = [(xi, ft), (1.05, ft + .005), (1.15, ft - .015), (1.20, ft - .055), (1.22, ft - .12)]
    pts = [(x_, max(z_, fb)) for x_, z_ in pts] + [(1.22, fb)]                            # однакова кількість точок у всіх перерізах
    return [(s * x_, z_) for x_, z_ in pts]


def liner_grid(m, rows, ctr_fn, uvf):
    """оболонка з темним зворотом на 1.5 см усередину (нормалі назовні від ctr_fn(p))"""
    grid(m, rows, uvf, nfix=lambda p, n: n if np.dot(n, p - ctr_fn(p)) >= 0 else -n)
    inner = [[p + (ctr_fn(p) - p) / (np.linalg.norm(ctr_fn(p) - p) + 1e-9) * .015 for p in row] for row in rows]
    grid(m, inner, flat('black'), nfix=lambda p, n: n if np.dot(n, p - ctr_fn(p)) <= 0 else -n)


def front(m, seg):
    hi = seg > 12
    # капот: від кабіни до носа
    Ys = list(np.linspace(5.78, 7.38, 14 if hi else 5))
    liner_grid(m, shell_rows(Ys, hood_sec), lambda p: np.array([0, p[1], 1.4]), cab_uv)
    sec = hood_sec(7.38); face = [(x_, z_) for x_, z_ in sec] + [(hood_bw(7.38), 1.20), (-hood_bw(7.38), 1.20)]
    cap(m, [np.array([x_, 7.38, z_]) for x_, z_ in face], (0, 1, 0), cab_uv)
    for s in (-1, 1):                                                                       # щоки облицювання перед крилами
        grid(m, [[np.array([s * hood_bw(Y), Y, z_]) for z_ in (1.20, 1.62)] for Y in np.linspace(7.0, 7.38, 3)], cab_uv,
             nfix=lambda p, n, s=s: n if n[0] * s > 0 else -n)
        quad(m, [(s * hood_bw(Y), Y, z_) for Y, z_ in ((5.80, 1.62), (7.0, 1.62), (7.0, .95), (5.80, .95))], 'black')   # внутрішні бризковики
    # крила: плаский верх, зовнішня боковина до арки, спереду торець із фарою
    for s in (-1, 1):
        Ys = list(np.linspace(7.06, 5.22, 20 if hi else 8))
        liner_grid(m, [[np.array([x_, Y, z_]) for x_, z_ in fen_sec(Y, s)] for Y in Ys], lambda p, s=s: np.array([s * .95, p[1], .9]), cab_uv)
        fs = fen_sec(7.06, s); cap(m, [np.array([x_, 7.06, z_]) for x_, z_ in fs] + [np.array([s * hood_bw(7.06), 7.06, 1.21])], (0, 1, 0), cab_uv)
        xc, zc = s * .86, 1.42                                                              # фара в торці крила
        sg = 20 if hi else 8
        revolve(m, [(.11, -.004), (.108, .03), (.10, .05)], (xc, 7.062, zc), (0, 1, 0), cab_uv, sg, caps=False)
        revolve(m, [(.10, .05), (.097, .058), (.088, .064), (.078, .062)], (xc, 7.062, zc), (0, 1, 0), flat('chrome'), sg, caps=False)
        revolve(m, [(.078, .062), (.06, .07), (.0, .074)], (xc, 7.062, zc), (0, 1, 0), lambda p, n, c, xc=xc: uv('lamp', (p[0] - xc) / .16 + .5, (p[2] - zc) / .16 + .5), sg, caps=False)
        xg = s * 1.08                                                                       # габарит-поворот
        revolve(m, [(.035, -.004), (.034, .03), (.0, .034)], (xg, 7.062, 1.48), (0, 1, 0), lambda p, n, c, xg=xg: uv('lamp_a', (p[0] - xg) / .07 + .5, (p[2] - 1.48) / .07 + .5), 10 if hi else 6, caps=False)
    # решітка: темне тло й вертикальні ребра
    boxr(m, -.54, .54, 7.375, 7.40, 1.26, 1.70, 'dark', .02)
    for k in range(10 if hi else 4):
        x_ = -.495 + k * .11 if hi else -.42 + k * .28
        boxr(m, x_ - .028, x_ + .028, 7.39, 7.43, 1.30, 1.67, 'cabpaint', .02 if hi else .01)
    boxr(m, -.56, .56, 7.39, 7.415, 1.665, 1.70, 'cabpaint', .01); boxr(m, -.56, .56, 7.39, 7.415, 1.24, 1.29, 'cabpaint', .01)
    for s in (-1, 1):                                                                       # жалюзі «зябра» на боковинах капота
        for k in range(8 if hi else 0):
            Y = 6.95 - k * .115; x_ = s * (hood_bw(Y) - .012)
            boxr(m, x_ - .009, x_ + .009, Y - .03, Y + .03, 1.65, 1.75, 'dark', .008)
    # бампер у смугу, гаки, ікла рами
    rext(m, rounded([(7.40, .92), (7.58, .92), (7.58, 1.20), (7.40, 1.20)], .02, 1), -1.22, 1.22, .03,
         lambda p, n, c: uv('bumper', (p[0] + 1.22) / 2.44 * 4 % 1, (p[2] - .92) / .28) if abs(n[1]) > .5 or abs(n[2]) > .5 else uv('black', .5, .5), 'x', 1)
    for s in (-1, 1):
        x_ = s * .42
        revolve(m, [(.0, -.02), (.04, -.02), (.04, .03), (.0, .03)], (x_, 7.60, 1.06), (0, 1, 0), flat('chassis'), 8, caps=False) if hi else None
        sweep(m, [(x_, 7.58, 1.10), (x_, 7.70, 1.11), (x_, 7.74, 1.17), (x_, 7.69, 1.21)], [(-.025, -.02), (.025, -.02), (.025, .02), (-.025, .02)], flat('chassis'), closed=True) if hi else boxr(m, x_ - .025, x_ + .025, 7.58, 7.72, 1.08, 1.14, 'chassis', .005)
        boxr(m, s * .46 - .05, s * .46 + .05, 7.20, 7.41, .95, 1.12, 'chassis', .006)


def cab(m, seg):
    hi = seg > 12; nr = 3 if hi else 1; r = .10
    prof0 = rounded(CABP, .07, 2); prof = [np.asarray(p, float) for p in prof0]
    ws = [j for j in range(len(prof)) if (lambda a, b: np.linalg.norm(b - a) > .2 and 5.5 < (a[0] + b[0]) / 2 < 5.75 and 2.3 < (a[1] + b[1]) / 2 < 2.6)(prof[j], prof[(j + 1) % len(prof)])]
    hole = lambda i, j: i == nr and j in ws
    CC = np.array([0, 5.1, 1.95])
    for uvf, inward in ((cab_uv, False), (flat('interior'), True)):
        cm = Mesh(); G = rext(cm, prof, -CW, CW, r, uvf, 'x', nr, caps=False, skip=hole)
        cm = flipped(cm) if inward else cm
        sh = (lambda p: p + (CC - p) / np.linalg.norm(CC - p) * .015) if inward else (lambda p: p)
        for t_ in cm.tris: m.tris.append(tuple((sh(np.asarray(p)), nn, u) for p, nn, u in t_))
    ring = offset(prof, r)
    win = [(5.42, 2.20), (4.83, 2.20), (4.83, 2.60), (5.33, 2.60), (5.42, 2.42)]
    for s in (-1, 1):
        side_grid(m, ring, s, 0, cab_uv, hi, hole=win); side_grid(m, ring, s, -.015, flat('interior'), hi, hole=win, inward=True)
        side_grid(m.glass, win, s, -.012, flat('glass'), hi)
        for k in range(len(win)):
            (y0, z0), (y1, z1) = win[k], win[(k + 1) % len(win)]
            tube(m, (s * (CW - .004), y0, z0), (s * (CW - .004), y1, z1), .01, 'black', 4, caps=False)
    # лобове скло з середнім стояком
    js = ws + [ws[-1] + 1]
    c = [np.asarray(G[nr][ws[0]], float), np.asarray(G[nr + 1][ws[0]], float), np.asarray(G[nr][js[-1] % len(prof)], float), np.asarray(G[nr + 1][js[-1] % len(prof)], float)]
    nrm = np.cross(c[1] - c[0], c[2] - c[0]); nrm /= np.linalg.norm(nrm); nrm = nrm if nrm[1] > 0 else -nrm
    Gg = []
    for j in js:
        a_, b_ = np.asarray(G[nr][j % len(prof)], float), np.asarray(G[nr + 1][j % len(prof)], float)
        Gg.append([a_ + (b_ - a_) * t - nrm * .012 for t in np.linspace(0, 1, 9 if hi else 3)])
    grid(m.glass, Gg, flat('glass'), nfix=lambda p, n: n if n[1] > 0 else -n)
    tube(m, (c[0] + c[1]) / 2 - nrm * .004, (c[2] + c[3]) / 2 - nrm * .004, .03, 'cabpaint', 6)
    for a_, b_ in ((c[0], c[1]), (c[2], c[3]), (c[0], c[2]), (c[1], c[3])): tube(m, a_ - nrm * .006, b_ - nrm * .006, .011, 'black', 4, caps=False)
    for x_ in (-.45, .45):                                                                  # двірники
        tube(m, (x_, 5.745, 2.29), (x_ - .25, 5.68, 2.45), .006, 'black', 4)
    # заднє віконце кабіни
    boxr(m, -.45, .45, 4.375, 4.386, 2.19, 2.55, 'black', .01); boxr(m, -.42, .42, 4.368, 4.376, 2.22, 2.52, 'dark', .004)
    # салон: щиток, кермо, сидіння, важелі
    yd = 5.55
    boxr(m, -.90, .90, yd - .20, yd + .05, 1.80, 2.02, 'interior', .03)
    rext(m, [(yd - .205, 1.84), (yd - .205, 2.00), (yd - .21, 2.00), (yd - .21, 1.84)], -.85, .15, 0, lambda p, n, c_: uv('dash', (p[0] + .85) / 1.0, (p[2] - 1.84) / .16), 'x', 0)
    wc = np.array([-.47, 5.05, 1.98]); ax = np.array([0, .55, -.83]); ax /= np.linalg.norm(ax)
    revolve(m, [(.22, -.012), (.24, 0), (.22, .012), (.20, 0)], wc, ax, flat('black'), 16 if hi else 6, caps=False)
    for k in range(3 if hi else 0):
        a_ = 2 * math.pi * (k / 3 + .25); e1 = np.cross(ax, (1, 0, 0)); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
        tube(m, wc, wc + (e1 * math.cos(a_) + e2 * math.sin(a_)) * .21, .01, 'black', 4)
    tube(m, wc, wc + ax * .5, .025, 'black', 6)
    for xs, w_ in ((-.47, .26), (.40, .42)):
        boxr(m, xs - w_, xs + w_, 4.55, 4.98, 1.40, 1.56, 'seat', .04); boxr(m, xs - w_, xs + w_, 4.45, 4.56, 1.56, 2.20, 'seat', .04)
    if hi:
        for x_, l in ((.0, .42), (.12, .30)): tube(m, (x_, 5.05, 1.26), (x_ - .03, 4.95, 1.26 + l), .012, 'black', 4)
    # двері: шви, нижня частина над підніжкою, ручки, дзеркала, підніжки
    for s in (-1, 1):
        for y0, z1 in ((5.58, 2.20), (4.73, 2.62)):
            boxr(m, s * (CW + .002), s * (CW + .010), y0 - .006, y0 + .006, 1.27, z1, 'dark', .002)
        rext(m, rounded([(4.79, .88), (5.40, .88), (5.40, 1.27), (4.79, 1.27)], .03, 1), s * (CW - .02), s * (CW + .006), .005, cab_uv, 'x', 1)
        boxr(m, s * (CW + .006), s * (CW + .03), 4.86, 4.98, 1.97, 2.00, 'chrome', .005)
        boxr(m, s * .90, s * 1.12, 4.82, 5.38, .60, .64, 'chassis', .006); boxr(m, s * .92, s * 1.10, 4.86, 5.34, .62, .87, 'chassis', .005) if not hi else None
        if hi:
            for y_ in (4.83, 5.37): boxr(m, s * .92, s * .95, y_ - .02, y_ + .02, .60, .88, 'chassis', .004)
        tube(m, (s * CW, 5.62, 2.15), (s * 1.30, 5.66, 2.18), .012, 'black', 6); tube(m, (s * CW, 5.62, 2.55), (s * 1.30, 5.66, 2.52), .012, 'black', 6)
        tube(m, (s * 1.30, 5.66, 2.14), (s * 1.30, 5.66, 2.56), .012, 'black', 6)
        boxr(m, s * 1.30 - .025, s * 1.30 + .025, 5.62, 5.72, 2.20, 2.50, 'black', .01)
        boxr(m, s * 1.30 - .028, s * 1.30 + .028, 5.62, 5.66, 2.215, 2.485, 'chrome', .004)
    # повітрозабірник праворуч біля стояка, три ліхтарі автопоїзда на даху
    tube(m, (1.02, 5.86, 1.60), (1.02, 5.86, 2.25), .055, 'cabpaint', 10 if hi else 4)
    tube(m, (1.02, 5.86, 2.25), (1.02, 5.70, 2.38), .055, 'cabpaint', 10 if hi else 4)
    revolve(m, [(.0, .0), (.085, .0), (.085, .05), (.06, .09), (.0, .10)], (1.02, 5.68, 2.36), (0, 0, 1), flat('cabpaint'), 10 if hi else 4, caps=False)
    for x_ in (-.30, .0, .30):
        boxr(m, x_ - .025, x_ + .025, 5.38, 5.44, 2.70, 2.74, 'black', .005)
        revolve(m, [(.032, .0), (.03, .025), (.018, .04), (.0, .045)], (x_, 5.41, 2.74), (0, 0, 1), flat('amber'), 8 if hi else 4, caps=False)


def chassis(m, seg):
    hi = seg > 12
    for s in (-1, 1): boxr(m, s * .46 - .04, s * .46 + .04, .25, 7.40, .88, 1.13, 'chassis', .008)   # лонжерони
    for y in (.30, 1.80, 3.30, 4.60, 6.0, 7.30): boxr(m, -.46, .46, y - .04, y + .04, .92, 1.10, 'chassis', .006)
    for y in (AXF, AXM, AXR):                                                               # мости з картерами
        tube(m, (-TR + .2, y, R), (TR - .2, y, R), .065, 'chassis', 10 if hi else 4)
        revolve(m, [(0, -.20), (.18, -.16), (.23, 0), (.18, .15), (0, .18)], (.0, y, R), (0, 1, 0), flat('chassis'), 12 if hi else 4, caps=False)
    for s in (-1, 1):
        for k in range(3):                                                                  # передні ресори
            boxr(m, s * .46 - .04, s * .46 + .04, AXF - .70 + k * .06, AXF + .70 - k * .06, R + .07 + k * .035, R + .10 + k * .035, 'chassis', .004)
        for k in range(3):                                                                  # балансирні ресори візка
            yc = (AXM + AXR) / 2; L = .80 - k * .12
            boxr(m, s * .50 - .04, s * .50 + .04, yc - L, yc + L, R + .06 - k * .03, R + .09 - k * .03, 'chassis', .004)
        tube(m, (s * .40, (AXM + AXR) / 2, .78), (s * .62, (AXM + AXR) / 2, .78), .07, 'chassis', 8 if hi else 4)   # вісь балансира
        boxr(m, s * .43, s * .49, (AXM + AXR) / 2 - .10, (AXM + AXR) / 2 + .10, .78, .90, 'chassis', .006)
        for y in (AXM, AXR): tube(m, (s * .30, y, R + .14), (s * .46, (AXM + AXR) / 2, .95), .03, 'chassis', 6)   # реактивні штанги
    tube(m, (0, AXF - .2, R + .05), (0, 4.6, .82), .045, 'chassis', 8 if hi else 4)            # карданні вали
    tube(m, (0, 4.4, .82), (0, AXM + .2, R + .05), .045, 'chassis', 8 if hi else 4); tube(m, (0, AXM - .2, R + .05), (0, AXR + .2, R + .05), .045, 'chassis', 8 if hi else 4)
    boxr(m, -.30, .30, 4.30, 4.75, .70, .92, 'chassis', .02)                                  # роздавальна коробка
    rext(m, rounded([(3.55, .74), (4.45, .74), (4.45, 1.12), (3.55, 1.12)], .06, 2), -1.16, -.56, .05, flat('tank'), 'x', 2 if hi else 1)   # паливний бак
    boxr(m, .56, 1.0, 3.25, 3.68, .72, 1.08, 'chassis', .02)                                   # ящик акумуляторів
    tube(m, (.62, 4.70, .80), (.62, 3.76, .80), .07, 'black', 10 if hi else 4); tube(m, (.62, 3.76, .80), (.70, 3.72, .66), .045, 'black', 8 if hi else 4)   # глушник
    boxr(m, -1.05, 1.05, .20, .32, .82, 1.00, 'chassis', .01)                                  # задня поперечка
    tube(m, (0, .20, .91), (0, .02, .91), .04, 'chassis', 8 if hi else 4)                       # буксирний гак
    revolve(m, [(.07, -.02), (.09, 0), (.07, .02), (.05, 0)], (0, -.02, .91), (0, 0, 1), flat('chassis'), 10 if hi else 4, caps=False) if hi else None
    for s in (-1, 1):
        boxr(m, s * .95, s * 1.12, .30, .36, .98, 1.12, 'black', .01)                          # задні ліхтарі
        boxr(m, s * .97, s * 1.03, .292, .30, 1.01, 1.09, 'red', .004); boxr(m, s * 1.04, s * 1.10, .292, .30, 1.01, 1.09, 'amber', .004)
        boxr(m, s * .95 if s > 0 else -1.22, s * 1.22 if s > 0 else -.95, .42, .44, .30, 1.00, 'rubber', .004)   # бризковики
        boxr(m, s * .95 if s > 0 else -1.22, s * 1.22 if s > 0 else -.95, 5.20, 5.22, .55, 1.0, 'rubber', .004)


# ---------------------------------------------------------------- кузов агрегату
def unit(m, seg):
    hi = seg > 12; nr = 3 if hi else 1
    boxr(m, -.78, .78, .25, 4.10, 1.13, 1.28, 'chassis', .01)                                  # підрамник і настил між колесами
    for s in (-1, 1):                                                                       # крила над візком: боковина й гнутий верх
        x0, x1 = sorted((s * 1.215, s * 1.25))
        rext(m, rounded([(.40, 1.00), (3.22, 1.00), (3.22, 1.47), (.40, 1.47)], .06, 2), x0, x1, .008, body_uv, 'x', 1)
        x0, x1 = sorted((s * .95, s * 1.235))
        rext(m, [(.40, 1.43), (3.20, 1.43), (3.20, 1.47), (.40, 1.47)], x0, x1, .006, body_uv, 'x', 1)
        boxr(m, s * 1.215 if s > 0 else -1.25, s * 1.25 if s > 0 else -1.215, .42, 3.20, .99, 1.02, 'black', .004)   # окантовка
        if hi:                                                                              # драбинка на крило
            x_ = s * 1.20
            for z_ in (.62, .82): boxr(m, x_ - .10, x_ + .10, 3.36, 3.46, z_, z_ + .03, 'steel', .004)
            for xx in (x_ - .10, x_ + .10): tube(m, (xx, 3.41, .60), (xx, 3.41, 1.00), .012, 'steel', 4)
    # шафа керування позаду
    rext(m, rounded([(-.94, 1.28), (.94, 1.28), (.94, 1.48), (-.94, 1.48)], .02, 1), .30, 1.30, .01, body_uv, 'y', 1)   # цоколь шафи між крилами
    cprof = rounded([(-1.12, 1.47), (1.12, 1.47), (1.12, 2.92), (-1.12, 2.92)], .10, 3 if hi else 1)
    rext(m, cprof, .25, 1.32, .04, cabinet_uv, 'y', nr)
    if hi:
        for x0_, x1_, z0_, z1_ in ((-.97, -.15, 1.95, 1.99), (-.97, -.15, 2.58, 2.62), (-.97, -.93, 1.95, 2.62), (-.19, -.15, 1.95, 2.62)):
            boxr(m, x0_, x1_, .232, .252, z0_, z1_, 'body', .003)                          # рамка люка
        boxr(m, -.60, -.52, .22, .252, 2.24, 2.32, 'chrome', .006)
    boxr(m, -1.02, .80, .18, .252, 1.56, 1.86, 'body', .02)                                    # панель роз'ємів
    for k, x_ in enumerate((-.80, -.48, -.16, .16, .48)):
        revolve(m, [(.06, .0), (.06, .05), (.05, .07), (.0, .075)], (x_, .18, 1.71), (0, -1, 0), flat('orange' if k % 2 else 'black'), 10 if hi else 4, caps=False)
    revolve(m, [(.0, -.05), (.09, -.05), (.10, .0), (.09, .05), (.0, .06)], (-.86, .52, 3.06), (0, -1, 0), flat('chassis'), 12 if hi else 4, caps=False)   # прожектор на кронштейні
    revolve(m, [(.0, .055), (.085, .055), (.0, .07)], (-.86, .52, 3.06), (0, -1, 0), lambda p, n, c: uv('lamp', (p[0] + .86) / .2 + .5, (p[2] - 3.06) / .2 + .5), 12 if hi else 4, caps=False)
    tube(m, (-.86, .52, 2.92), (-.86, .52, 2.98), .025, 'chassis', 6)
    for s in (-1, 1):                                                                       # бічні дверцята шафи з жалюзі
        xo = s * 1.125
        for k in range(7 if hi else 0): boxr(m, xo - .01, xo + .01, .45, 1.10, 1.70 + k * .09, 1.73 + k * .09, 'dark', .005)
        boxr(m, xo - .004, xo + .004, .40, 1.15, 1.35, 2.62, 'dark', .002) if not hi else None
    # капот агрегату
    hprof = rounded([(-.80, 1.28), (.80, 1.28), (.80, 1.95), (.55, 2.25), (0, 2.32), (-.55, 2.25), (-.80, 1.95)], .08, 2 if hi else 1)
    rext(m, hprof, 1.32, 3.90, .04, body_uv, 'y', nr)
    for s in (-1, 1):
        for g_ in range(3 if hi else 0):
            for k in range(6): boxr(m, s * .80 - .012, s * .80 + .012, 1.55 + g_ * .78, 2.05 + g_ * .78, 1.52 + k * .06, 1.545 + k * .06, 'dark', .005)
        for k in range(2):                                                                  # ручки й замки панелей
            boxr(m, s * .80 - .02, s * .80 + .02, 2.0 + k * 1.2, 2.06 + k * 1.2, 1.38, 1.42, 'steel', .004)
    tube(m, (.45, 2.0, 2.15), (.45, 2.0, 2.80), .045, 'black', 10 if hi else 4); tube(m, (.45, 2.0, 2.80), (.45, 1.9, 2.86), .045, 'black', 8 if hi else 4)   # вихлоп двигуна агрегату
    # ґратчасті стелажі для кабелів обабіч капота
    for s in (-1, 1):
        xo, xi = s * 1.06, s * .82
        bot = lambda y: 1.49
        top = lambda y: float(np.interp(y, [1.32, 3.90], [2.62, 2.30]))
        posts = np.linspace(1.36, 3.86, 5)
        rad = .022
        tube(m, (xo, 1.32, bot(0)), (xo, 3.90, bot(0)), rad, 'body', 6); tube(m, (xo, 1.32, top(1.32)), (xo, 3.90, top(3.90)), rad, 'body', 6)
        tube(m, (xi, 1.32, top(1.32) - .05), (xi, 3.90, top(3.90) - .05), rad, 'body', 6)
        for k, y in enumerate(posts):
            tube(m, (xo, y, bot(y)), (xo, y, top(y)), rad, 'body', 6)
            tube(m, (xo, y, top(y)), (xi, y, top(y) - .05), rad * .8, 'body', 4)
            tube(m, (xo, y, bot(y) + .03), (s * .80, y, 1.58), rad * .8, 'body', 4)
            if k < len(posts) - 1 and hi:                                                   # розкоси «ялинкою»
                y2 = posts[k + 1]; ym = (y + y2) / 2
                tube(m, (xo, y, bot(y)), (xo, ym, top(ym)), rad * .7, 'body', 4); tube(m, (xo, ym, top(ym)), (xo, y2, bot(y2)), rad * .7, 'body', 4)
        # кабелі: провисають між стійками й звисають петлями на кінцях
        for j in range(3 if hi else 1):
            xo2 = xo + s * (.03 + j * .035); dz = .03 + j * .05
            pts = [(xo2, 1.30, top(1.30) + .02)]
            for k in range(len(posts) - 1):
                ya, yb = posts[k], posts[k + 1]
                pts += [(xo2, (ya + yb) / 2, (top(ya) + top(yb)) / 2 - .10 - dz * 1.5)]
                pts += [(xo2, yb, top(yb) + .02 - dz * .3)]
            pts += [(xo2, 3.98, top(3.90) - .10 - dz), (xo2 - s * .02, 3.94, 1.70 - dz), (xo2 - s * .05, 3.80, 1.58)]
            cable(m, pts, .022 + .004 * (j % 2))
        for j in range(2 if hi else 0):                                                     # петлі кабелів біля шафи
            yc, zc, rr = 1.70 + j * .03, 2.05 - j * .10, .30 - j * .04
            pts = [(xo + s * (.10 + j * .03 + .01 * math.sin(a * 3)), yc + rr * math.cos(a), zc + rr * math.sin(a)) for a in np.linspace(math.pi * .5, math.pi * 2.3, 12)]
            cable(m, pts, .02)
        if hi:                                                                              # виводи кабелів із шафи
            for j in range(2): cable(m, [(s * (.95 - j * .2), 1.30, 2.55), (s * (.98 - j * .2), 1.36, 2.66), (xo + s * .03, 1.40, top(1.40) + .02)], .024)
    # запасне колесо за кабіною зліва на кронштейні
    sp = Mesh(); wheel(sp, 0, 0, 0, -1, max(seg - 4, 6), lugs=False)                         # запасне колесо на задній стінці кабіни, лицем назад
    rot = lambda v: np.array([-v[1], v[0], v[2]])                                           # вісь x -> y (поворот на 90 градусів навколо z)
    for t_ in sp.tris: m.tris.append(tuple((rot(p) + np.array([-.48, 4.155, 1.88]), rot(nn), u) for p, nn, u in t_))
    boxr(m, -.56, -.40, 4.30, 4.385, 1.30, 2.45, 'chassis', .01)                               # кронштейн
    tube(m, (-.48, 4.30, 1.88), (-.48, 4.00, 1.88), .03, 'chassis', 6)


def build(seg):
    Z.LOW = seg <= 6
    m = Mesh(); m.glass = Mesh()
    for y in (AXF, AXM, AXR):
        for s in (-1, 1): wheel(m, s * TR, y, R, s, seg)
    chassis(m, seg); front(m, seg); cab(m, seg); unit(m, seg)
    g = m.glass; del m.glass; Z.LOW = False; return m, g


# ---------------------------------------------------------------- текстури
PAL = {'khaki': {'cab': (86, 94, 62), 'body': (86, 94, 62), 'rim': (64, 70, 52)},
       'green': {'cab': (86, 94, 62), 'body': (54, 84, 60), 'rim': (64, 70, 52)}}


def apa_marks(d, rel, P):
    # шви й заклепки на кузові агрегату: борт u = y / 4.2, v = (z - 0.9) / 2.2
    x, y, w, h = REG['body']
    for ym in (.25, 1.32, 2.0, 2.6, 3.25, 3.90):
        cx = int(x + ym / 4.2 * w); d.line([(cx, y), (cx, y + h)], fill=tuple(int(c * .8) for c in P['body']), width=2); rel[y:y + h, cx - 1:cx + 1] -= .6
        for ry in range(y + 6, y + h, 11): rel[ry - 1:ry + 2, cx - 4:cx - 1] += .8; rel[ry - 1:ry + 2, cx + 2:cx + 5] += .8
    # задня стінка шафи: люк, знак небезпеки електричного струму, табличка; u = (x + 1.15) / 2.3, v = (z - 1.2) / 1.7
    x, y, w, h = REG['crear']; X = lambda xm: x + (xm + 1.15) / 2.3 * w; Zp = lambda zm: y + h - (zm - 1.45) / 1.5 * h
    d.rectangle([X(-.96), Zp(2.61), X(-.16), Zp(1.96)], outline=tuple(int(c * .7) for c in P['body']), width=3)
    tri = [(X(.20), Zp(2.38)), (X(.02), Zp(2.06)), (X(.38), Zp(2.06))]
    d.polygon(tri, fill=(232, 196, 30)); d.line(tri + [tri[0]], fill=(20, 20, 20), width=3)
    d.line([(X(.22), Zp(2.30)), (X(.17), Zp(2.20)), (X(.23), Zp(2.18)), (X(.18), Zp(2.09))], fill=(20, 20, 20), width=3)
    d.rectangle([X(.55), Zp(2.30), X(.95), Zp(2.12)], fill=(200, 200, 190)); [d.line([(X(.58), Zp(2.27 - k * .04)), (X(.92), Zp(2.27 - k * .04))], fill=(60, 60, 60), width=1) for k in range(4)]
    # бампер: жовто-чорні похилі смуги
    x, y, w, h = REG['bumper']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=(230, 186, 30))
    for k in range(-h, w, 64): d.polygon([(x + k, y + h), (x + k + 32, y + h), (x + k + 32 + h, y), (x + k + h, y)], fill=(24, 24, 22))


def textures(variant, name_='apa5d', pal=None, marks=None, yr=(0, 4.2), zr=(.9, 3.1), cab0=4.2):
    """атлас; інші машини на Уралі (make_p18) передають своє ім'я, кольори, marks(d, rel, P) замість шафи й смуг бампера та межі проєкції борту"""
    rng = np.random.default_rng(4320); P = (pal or PAL)[variant]; n = lambda h, w, *s: noise(rng, h, w, *s)
    im = Image.new('RGBA', (W, H), (120, 120, 120, 255)); d = ImageDraw.Draw(im); rel = np.zeros((H, W)); gloss = np.full((H, W), 70.0)
    def fill(name, col): x, y, w, h = REG[name]; d.rectangle([x, y, x + w - 1, y + h - 1], fill=col)
    def sub(name, a): x, y, w, h = REG[name]; return a[y:y + h, x:x + w]
    for name in ('cab', 'cabtop', 'cabfront'): fill(name, P['cab'])
    for name in ('body', 'bodyend', 'bodytop', 'crear'): fill(name, P['body'])
    (marks or apa_marks)(d, rel, P)
    # шина з ґрунтозачепами «ялинкою»
    x, y, w, h = REG['tread']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=(36, 36, 35))
    for k in range(0, w, 24):
        d.line([(x + k, y), (x + k + 10, y + h / 2), (x + k, y + h)], fill=(18, 18, 18), width=6); rel[y:y + h, x + k:x + k + 6] -= 1.5
    x, y, w, h = REG['tside']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=(38, 38, 37))
    for v in (.12, .2, .86, .92):
        yy = int(y + h - v * h); d.line([(x, yy), (x + w, yy)], fill=(30, 30, 29), width=1); rel[yy, x:x + w] += .7
    for k in range(0, w, w // 4):
        for j in range(9): bx = x + k + 20 + j * 9; rel[y + int(h * .35):y + int(h * .55), bx:bx + 6] += .5
    # диск: фарба, вісім гайок, ступиця, пил
    x, y, w, h = REG['rimtex']; rc = P['rim']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=rc)
    cx, cy = x + w / 2, y + h / 2; Rr = w / 2
    d.ellipse([cx - Rr * .55, cy - Rr * .55, cx + Rr * .55, cy + Rr * .55], fill=tuple(int(c * .85) for c in rc))
    for k in range(8):
        a = 2 * math.pi * (k + .5) / 8; ox, oy = cx + math.cos(a) * Rr * .72, cy + math.sin(a) * Rr * .72
        d.ellipse([ox - Rr * .07, oy - Rr * .07, ox + Rr * .07, oy + Rr * .07], fill=tuple(int(c * .6) for c in rc))
    d.ellipse([cx - Rr * .22, cy - Rr * .22, cx + Rr * .22, cy + Rr * .22], fill=tuple(int(c * .7) for c in rc))
    # фари
    for name, base in (('lamp', (204, 210, 212)), ('lamp_a', (236, 150, 40))):
        x, y, w, h = REG[name]; cx, cy = x + w / 2, y + h / 2
        d.rectangle([x, y, x + w - 1, y + h - 1], fill=tuple(int(c * .55) for c in base)); d.ellipse([x + 2, y + 2, x + w - 3, y + h - 3], fill=base)
        st = 4 if w > 64 else 3
        for k in range(0, w, st): d.line([(x + k, y), (x + k, y + h)], fill=tuple(min(255, int(c * 1.08)) for c in base), width=1); rel[y:y + h, x + k] += .5
        for k in range(0, h, st * 4): d.line([(x, y + k), (x + w, y + k)], fill=tuple(int(c * .9) for c in base), width=1); rel[y + k, x:x + w] -= .5
        rr = w * .16; d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=tuple(min(255, int(c * 1.12)) for c in base))
        gloss[y:y + h, x:x + w] = 245
    x, y, w, h = REG['dash']; d.rectangle([x, y, x + w - 1, y + h - 1], fill=(34, 36, 34))
    for cxr, r_ in ((.22, .34), (.42, .34), (.60, .2), (.74, .2), (.88, .2)):
        cx, cy, rr = x + w * cxr, y + h / 2, h * r_
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(18, 18, 18), outline=(170, 172, 168), width=2); d.line([(cx, cy), (cx - rr * .6, cy - rr * .5)], fill=(230, 230, 220), width=2)
    for name, col in (('glass', (150, 168, 176, 72)), ('dark', (30, 32, 30)), ('black', (24, 24, 24)), ('chrome', (178, 182, 186)), ('chassis', (40, 40, 37)),
                      ('red', (210, 30, 26)), ('amber', (240, 150, 30)), ('green', (40, 180, 70)), ('white', (232, 232, 228)), ('steel', (150, 152, 154)),
                      ('rim', P['rim']), ('interior', (66, 68, 62)), ('lens_w', (236, 238, 230)), ('rubber', (30, 30, 30)), ('tank', (60, 64, 52)),
                      ('seat', (70, 56, 44)), ('cable', (28, 28, 27)), ('orange', (220, 96, 30)), ('yellow', (232, 196, 30)), ('cabpaint', P['cab'])):
        fill(name, col)
    arr = np.asarray(im).astype(float); rgb = arr[..., :3]
    DUST, RUST, PRIMER = np.array([118, 104, 84.]), np.array([112, 62, 34.]), np.array([132, 128, 112.])
    def blend(name, mask, col):
        s = sub(name, rgb); s[:] = s * (1 - mask[..., None]) + col * mask[..., None]
    rgb *= 1 + n(H, W, 3)[..., None] * .02
    for name in ('cab', 'cabtop', 'cabfront', 'body', 'bodyend', 'bodytop', 'crear', 'bumper'):
        x, y, w, h = REG[name]; vy = np.linspace(0, 1, h)[:, None]
        big = n(h, w, 30); fine = n(h, w, 1.2)
        chips = np.clip((fine * .6 + big * .4 - 2.1) * 3, 0, 1) * (.5 + .5 * vy)
        blend(name, chips * .9, PRIMER)
        if name not in ('cabtop', 'bodytop'):
            streak = np.clip(n(h, w, 90, 1.3) * .6 + .2, 0, 1)
            src = np.clip(1 - vy * 2.0, 0, 1) if name in ('body', 'bodyend', 'crear') else np.zeros_like(vy)
            blend(name, np.clip(streak * src * .26, 0, .32), RUST * .9)
            grime = np.clip((vy - .62) / .38, 0, 1) ** 1.6 * (.55 + .25 * np.clip(n(h, w, 12), -1, 1))
            if name == 'body':                                                              # бризки від коліс візка
                uu = np.linspace(*yr, w)[None, :]; zz = zr[0] + (zr[1] - zr[0]) * (1 - vy)
                sp = np.clip(1 - np.minimum.reduce([np.hypot(uu - a_, (zz - .8) * 1.3) for a_ in (AXM, AXR, sum(yr) - AXM, sum(yr) - AXR)]) / 1.3, 0, 1)
                grime = np.maximum(grime, sp * np.clip(n(h, w, 4) * .5 + .7, 0, 1) * .6)
            if name == 'cab':                                                               # u = (y - 4.2) / 3.6, v = z / 2.9; пил довкола арки й унизу
                uu = cab0 + np.linspace(0, 3.6, w)[None, :]; zz = 2.9 * (1 - vy)
                rr = np.hypot(uu - AXF, zz - R); arch = np.clip(1 - np.abs(rr - .84) / .25, 0, 1) * np.clip(n(h, w, 5) * .4 + .8, 0, 1)
                grime = np.clip((1.3 - zz) / .5, 0, 1) * .5 + arch * .55
            if name == 'cabfront': zz = 2.9 * (1 - vy); grime = np.clip((1.3 - zz) / .4, 0, 1) * .5
            if name == 'bumper': grime = np.clip(n(h, w, 6) * .2 + .25, 0, .45)
            grime = grime * P.get('wear', 1)                                                # доглянута машина: менше пилу
            blend(name, np.clip(grime, 0, .7), DUST); sub(name, gloss)[:] -= np.clip(grime, 0, 1) * 50
        rusty = np.clip((n(h, w, 2) * .5 + big * .5 - 2.3) * 2, 0, 1); blend(name, rusty * .8, RUST)
        sub(name, rel)[:] += n(h, w, 1.5) * .06 + chips * -.4
    for name in ('tread', 'tside'):
        x, y, w, h = REG[name]; blend(name, np.clip(n(h, w, 3) * .08 + .22, 0, .35), DUST * .7); sub(name, gloss)[:] = 30
    x, y, w, h = REG['rimtex']; yy, xx = np.mgrid[0:h, 0:w]; rr = np.hypot(xx - w / 2, yy - h / 2) / (w / 2)
    blend('rimtex', np.clip(n(h, w, 3) * .2 + .25 + rr * .2, 0, .6), DUST); blend('rimtex', np.clip((n(h, w, 1.5) - 1.6) * 2, 0, 1) * .8, RUST)
    rel[y:y + h, x:x + w] += np.where(rr < .55, .8, 0) + np.where(rr > .9, -.6, 0)
    for name in ('cable', 'rubber'): sub(name, gloss)[:] = 40
    arr[..., :3] = rgb
    Image.fromarray(arr.clip(0, 255).astype(np.uint8), 'RGBA').save(texture_path('%s_%s.png' % (name_, variant)), optimize=True)
    if variant == ('khaki' if 'khaki' in (pal or PAL) else next(iter(pal or PAL))):
        nm = np.asarray(normal_map(rel * .8, gloss, 0)).copy()
        for name in ('glass', 'chrome', 'lens_w', 'red', 'amber', 'green', 'orange'):
            x, y, w, h = REG[name]; nm[y:y + h, x:x + w, 3] = 235
        for name in ('chrome', 'steel'):
            x, y, w, h = REG[name]; nm[y:y + h, x:x + w, 2] = 200
        Image.fromarray(nm, 'RGBA').save(texture_path('%s_NML.png' % name_), optimize=True)


def main():
    for v in PAL: textures(v)
    near, glass = build(24); far, fglass = build(6)
    for v in PAL:
        lods = [(0, 600, [(near, ['ATTR_no_blend\t0.5']), (glass, ['ATTR_blend'])]), (600, 4000, [(far, ['ATTR_no_blend\t0.5']), (fglass, ['ATTR_blend'])])]
        write_obj8(object_path('vehicles/apa5d_%s.obj' % v), lods, '../../textures/apa5d_%s.png' % v, '../../textures/apa5d_NML.png')
        print('apa5d_%s' % v, len(near.tris) + len(glass.tris), len(far.tris) + len(fglass.tris))


if __name__ == '__main__':
    main()
