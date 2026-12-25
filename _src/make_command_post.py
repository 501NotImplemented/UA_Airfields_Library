"""Командний пункт під валом: buildings/command_post_mound (монолітний портал зі скошеними краями й козирком) і command_post_mound_b (тинькований портал із пілястрами).

Обриси порталів, козирок, підпірні крила й розмір входу - за фото покинутих обвалованих командних пунктів (два різні об'єкти, назв і написів не відтворено).
Припущення: розмір насипу, вентиляційні грибки, аварійний вихід ззаду, щогла антени, внутрішній тамбур із герметичними дверима.
Текстура спільна з укриттями (earthworks, її малює make_earthworks.py). Осі: x схід, y північ, z вгору; вхід із півдня, нуль - поріг.
Запуск: python make_command_post.py [тека виводу]"""
import math

import numpy as np

from library_paths import object_path
from make_earthworks import REGION, face, surface, turf, uv
from xpobj import Mesh, write_obj8

H, W, CX, Y0, Y1 = 4.3, 8.5, 3.0, 1.0, 9.0                                              # висота насипу, довжина схилу, ядро |x| < CX, Y0 < y < Y1
EDGE, WING = 4.5, (8.0, -5.6)                                                          # край порталу, кінець підпірного крила


def box(m, x0, x1, y0, y1, z0, z1, name='concrete', size=8.0, faces='nsewt'):
    """брусок; текстура від кута бруска, тож симетричні деталі не розтягуються"""
    w, h = REGION[name][2:]; T = lambda a, b: uv(name, .04 + abs((a / size) % 1.8 - .9) if a / size > .92 else .04 + a / size, (.04 + b / size * w / h))
    for f, n, P in (('s', (0, -1, 0), [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)]), ('n', (0, 1, 0), [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]), ('w', (-1, 0, 0), [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)]), ('e', (1, 0, 0), [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)]), ('t', (0, 0, 1), [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]), ('b', (0, 0, -1), [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)])):
        if f in faces: face(m, P, [T(p[0] - x0 + p[1] - y0 if f in 'nsew' else p[0] - x0, p[2] - z0 if f in 'nsew' else p[1] - y0) for p in P], n)


def ground(x, y):
    d = math.hypot(max(abs(x) - CX, 0), max(Y0 - y, y - Y1, 0)) / W; s = min(d, 1); z = H * (1 - s * s * (3 - 2 * s)); return z + .12 * min(z / 2, 1) * math.sin(.6 * x + .7) * math.sin(.5 * y) if d < 1 else -.6 * (d - 1)


def line(x):
    """лицьовий край ґрунту: вздовж порталу, крил, далі природна підошва"""
    a = abs(x)
    if a <= EDGE: return .25
    if a <= WING[0]: return .25 + (a - EDGE) / (WING[0] - EDGE) * (WING[1] - .25)
    return Y0 - math.sqrt(max((W * 1.02)**2 - (a - CX)**2, 0))


def tube(m, p, q, r, name, n=12, r1=None, cap=True):
    p, q = np.array(p, float), np.array(q, float); e = (q - p) / np.linalg.norm(q - p); a = np.cross(e, (1, 0, 0) if abs(e[0]) < .9 else (0, 1, 0)); a /= np.linalg.norm(a); b = np.cross(e, a); r1 = r if r1 is None else r1; L = np.linalg.norm(q - p)
    for j in range(n):
        n0, n1 = [a * math.cos(t) + b * math.sin(t) for t in (2 * math.pi * j / n, 2 * math.pi * (j + 1) / n)]; U = lambda k, h: uv(name, .1 + .8 * abs(1 - 2 * k / n), min(.05 + h / 2.4, .95))
        P = [(p + n0 * r, n0, U(j, 0)), (p + n1 * r, n1, U(j + 1, 0)), (q + n1 * r1, n1, U(j + 1, L)), (q + n0 * r1, n0, U(j, L))]
        for t in ((0, 1, 2), (0, 2, 3)):
            T = [P[i] for i in t]; N = np.cross(T[1][0] - T[0][0], T[2][0] - T[0][0])
            if np.linalg.norm(N) > 1e-9: m.tris.append(tuple(T if N @ (n0 + n1) > 0 else T[::-1]))
        if cap:
            for c, rr, s in ((p, r, -1), (q, r1, 1)):
                if rr > .004: face(m, [c, c + n0 * rr, c + n1 * rr], [uv(name, .5, .5), uv(name, .5 + .3 * math.cos(j), .7), uv(name, .6, .7)], e * s)


def slab(m, P, y0, y1, name, size, faces='nset', t=None):
    """плита з контуром P у площині x-z (опуклим), від y0 до y1"""
    T = t or (lambda x, z: uv(name, x / size[0] + .5, z / size[1])); P = [tuple(p) for p in P]; c = np.mean(P, 0)
    for k, y, f in (('s', y0, (0, -1, 0)), ('n', y1, (0, 1, 0))):
        if k in faces: face(m, [(x, y, z) for x, z in P], [T(x, z) for x, z in P], f)
    if 't' in faces:
        for a, b in zip(P, P[1:] + P[:1]):
            nx, nz = b[1] - a[1], a[0] - b[0]; s = 1 if nx * (a[0] - c[0]) + nz * (a[1] - c[1]) > 0 else -1; L = math.hypot(nx, nz)
            if L > 1e-6 and not (abs(nz) > abs(nx) and nz * s < 0 and a[1] < .01): face(m, [(a[0], y0, a[1]), (a[0], y1, a[1]), (b[0], y1, b[1]), (b[0], y0, b[1])], [uv('concrete', .1, .1), uv('concrete', .1 + (y1 - y0) / 8, .1), uv('concrete', .1 + (y1 - y0) / 8, .1 + min(L, 7) / 8), uv('concrete', .1, .1 + min(L, 7) / 8)], (nx * s, 0, nz * s))


def vent(m, x, y, h, r, n):
    z = ground(x, y); box(m, x - r * 1.7, x + r * 1.7, y - r * 1.7, y + r * 1.7, z - .35, z + .16, 'concrete', 8, 'nsewt'); tube(m, (x, y, z), (x, y, z + h), r, 'steel', n, cap=False); tube(m, (x, y, z + h - .32), (x, y, z + h - .10), r * 1.9, 'door', n); tube(m, (x, y, z + h - .10), (x, y, z + h + .12), r * 1.9, 'door', n, r1=.05)
    if n > 12:
        tube(m, (x, y, z + .16), (x, y, z + .20), r * 1.35, 'steel', n); tube(m, (x, y, z + h * .52), (x, y, z + h * .52 + .035), r * 1.08, 'steel', n); tube(m, (x, y, z + h - .125), (x, y, z + h - .085), r * 1.98, 'steel', n); tube(m, (x, y, z + h + .10), (x, y, z + h + .17), .035, 'steel', 10)
        for i in range(8): a = i * math.pi / 4 + .2; tube(m, (x + r * 1.2 * math.cos(a), y + r * 1.2 * math.sin(a), z + .20), (x + r * 1.2 * math.cos(a), y + r * 1.2 * math.sin(a), z + .225), .016, 'steel', 6)
    for i in range(3): a = i * 2.094 + .4; tube(m, (x + r * math.cos(a), y + r * math.sin(a), z + .5), (x + r * 1.6 * math.cos(a), y + r * 1.6 * math.sin(a), z + h - .3), .015, 'steel', 6)


def post(kind, near):
    m = Mesh(); n = 24 if near else 8; A = kind == 'a'; ow, oh = (1.0, 2.15) if A else (.72, 2.2)               # пів ширини й висота входу
    # насип
    xs = np.unique(np.round(np.r_[np.linspace(-11.6, -8.02, 6 if near else 3), np.linspace(-8, -4.5, 7 if near else 3), np.linspace(-4.5, 4.5, 15 if near else 5), np.linspace(4.5, 8, 7 if near else 3), np.linspace(8.02, 11.6, 6 if near else 3)], 3)); ts = np.linspace(0, 1, 34 if near else 9); g = []
    for t in ts:
        row = []
        for x in xs: a, b = line(x), Y1 + math.sqrt(max((W * 1.02)**2 - max(abs(x) - CX, 0)**2, 0)); y = a + (b - a) * (t**1.15); row.append((x, y, ground(x, y)))
        g.append(row)
    turf(m, g, lambda i, j, p: (.83 * p[0] + .55 * p[1] + .9 * math.sin(.3 * p[1]) + 61, .83 * p[1] - .55 * p[0] + .8 * math.sin(.4 * p[0] + 1) + 83)) if near else surface(m, g, lambda i, j, p: uv('grass', abs((p[0] + 61) / 17 % 2 - 1), abs((p[1] + 83) / 17 % 2 - 1)))
    # портал: стіна з прорізом, верх скошений до країв
    top = 4.75; ze = ground(EDGE, .25) + .20; mid = 2.45 if A else EDGE; P = lambda x: top if abs(x) <= mid else top + (ze - top) * (abs(x) - mid) / (EDGE - mid); zb = min(ze, 3.9)
    if not A: P = lambda x: 3.95 if abs(x) < 2.3 else ze + .05; top = 3.95
    S = lambda x, z: uv('portal', x / 12 + .5, z / 6); B = .55
    for s in (-1, 1):
        slab(m, [(s * ow, 0), (s * EDGE, 0), (s * EDGE, P(EDGE)), (s * mid, P(mid)), (s * ow, P(ow))] if A else [(s * ow, 0), (s * 2.3, 0), (s * 2.3, 3.95), (s * ow, 3.95)], 0, B, 'portal', (12, 6), 'nst', S)
        if not A: slab(m, [(s * 2.3, 0), (s * EDGE, 0), (s * EDGE, ze + .05), (s * 2.3, 3.95)], 0, B, 'portal', (12, 6), 'nst', S)
    slab(m, [(-ow, oh), (ow, oh), (ow, P(0)), (-ow, P(0))], 0, B, 'portal', (12, 6), 'nst', S)
    # підпірні крила: ряди блоків, верх іде за ґрунтом
    d = np.array((WING[0] - EDGE, WING[1])); L = np.hypot(*d); d /= L; k = 12 if near else 4; u = np.linspace(0, L, k + 1); nr = np.array((-d[1], d[0]))      # nr: від осі назовні, у ґрунт
    for s in (-1, 1):
        for a, b in zip(u, u[1:]):
            p, q = [np.array((EDGE, 0)) + d * v for v in (a, b)]; zt = max(ground(*(p + nr * .45)), ground(*(p + nr * .1))) + .16; zt = max(math.ceil(zt / .6 - .25) * .6, .6); back = .4
            X = lambda v, o: (s * (v + nr * o)[0], (v + nr * o)[1]); bl = lambda v, z: uv('blocks', .1 + v / 17, z / 8.5)
            face(m, [(*X(p, 0), 0), (*X(q, 0), 0), (*X(q, 0), zt), (*X(p, 0), zt)], [bl(a, 0), bl(b, 0), bl(b, zt), bl(a, zt)], (-s * nr[0], -nr[1], 0)); face(m, [(*X(p, back), 0), (*X(q, back), 0), (*X(q, back), zt), (*X(p, back), zt)], [bl(a, 0), bl(b, 0), bl(b, zt), bl(a, zt)], (s * nr[0], nr[1], 0))
            face(m, [(*X(p, 0), zt), (*X(q, 0), zt), (*X(q, back), zt), (*X(p, back), zt)], [uv('concrete', *w) for w in ((.1, .1), (.1 + (b - a) / 8, .1), (.1 + (b - a) / 8, .15), (.1, .15))], (0, 0, 1))
            for v, e in ((p, -1), (q, 1)): face(m, [(*X(v, 0), 0), (*X(v, back), 0), (*X(v, back), zt), (*X(v, 0), zt)], [bl(0, 0), bl(.4, 0), bl(.4, zt), bl(0, zt)], (s * d[0] * e, d[1] * e, 0))
    # доріжка перед входом
    for i in range(3): y1 = -i * 2.2; hw = 1.75; box(m, -hw, hw, y1 - 2.18, y1, -.1, .05 - .012 * i, 'floor', 4, 'nsew'); u0, v0, f = ((.03, .02, 1), (.10, .47, -1), (.02, .42, 1))[i]; face(m, [(-hw, y1 - 2.18, .05 - .012 * i), (hw, y1 - 2.18, .05 - .012 * i), (hw, y1, .05 - .012 * i), (-hw, y1, .05 - .012 * i)], [uv('floor', u0 + (a if f > 0 else 1 - a) * .875, v0 + b * .52) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], (0, 0, 1))
    # тамбур: стіни, стеля, підлога, герметичні двері вглибині
    dp = 2.4; c = lambda a, b: uv('concrete', .1 + a / 8, .1 + b / 8)
    for s in (-1, 1): face(m, [(s * ow, 0, .05), (s * ow, dp, .05), (s * ow, dp, oh), (s * ow, 0, oh)], [c(0, 0), c(dp, 0), c(dp, oh), c(0, oh)], (-s, 0, 0))
    face(m, [(-ow, 0, oh), (ow, 0, oh), (ow, dp, oh), (-ow, dp, oh)], [c(0, 0), c(2 * ow, 0), c(2 * ow, dp), c(0, dp)], (0, 0, -1)); face(m, [(-ow, 0, .05), (ow, 0, .05), (ow, dp, .05), (-ow, dp, .05)], [uv('floor', *q) for q in ((0, 0), (.3, 0), (.3, .4), (0, .4))], (0, 0, 1)); face(m, [(-ow, dp, .05), (ow, dp, .05), (ow, dp, oh), (-ow, dp, oh)], [uv('soot', *q) for q in ((0, .5), (1, .5), (1, 1), (0, 1))], (0, -1, 0))
    hd = .56; D = lambda a, b: uv('door', (a + hd) / (2 * hd), (b - .12) / 1.93)
    slab(m, [(-hd, .12), (hd, .12), (hd, 2.05), (-hd, 2.05)], dp - .14, dp - .02, 'door', (1, 1), 'st', D)
    if near:
        for z in (.45, .80, 1.35, 1.72): box(m, -hd + .05, hd - .05, dp - .19, dp - .14, z - .03, z + .03, 'steel', 2, 'sewtb')
        for z in (.45, 1.70): tube(m, (hd + .03, dp - .16, z - .12), (hd + .03, dp - .16, z + .12), .035, 'steel', 12)
        w = [(.17 * math.cos(a), .17 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 21)]                                     # штурвал
        for (a, b), (e, f) in zip(w, w[1:]): tube(m, (a, dp - .30, 1.08 + b), (e, dp - .30, 1.08 + f), .013, 'steel', 8, cap=False)
        for i in range(4): a = i * math.pi / 2 + .5; tube(m, (0, dp - .30, 1.08), (.17 * math.cos(a), dp - .30, 1.08 + .17 * math.sin(a)), .010, 'steel', 6, cap=False)
        tube(m, (0, dp - .14, 1.08), (0, dp - .32, 1.08), .026, 'steel', 12)
        fr = .07                                                                                                              # кутникова рама прорізу
        for a, b, z0, z1 in ((-ow, -ow + fr, .05, oh), (ow - fr, ow, .05, oh), (-ow + fr, ow - fr, oh - fr, oh)): box(m, a, b, .22, .30, z0, z1, 'steel', 2, 'nsewb')
    # зовнішня стулка, відчинена до стіни
    a0 = math.radians(18 if A else 24); lw = 2 * ow * (.5 if A else .96); e = np.array((math.cos(a0), -math.sin(a0))); o = np.array((math.sin(a0), math.cos(a0)))
    for s in ((-1, 1) if A else (1,)):
        P0 = np.array((ow, -.04)); Q = lambda v, w_: (s * (P0 + e * v + o * w_)[0], (P0 + e * v - o * w_)[1]); z0, z1 = .12, oh - .05
        for w_, f in ((.0, 1), (.05, -1)): face(m, [(*Q(0, w_), z0), (*Q(lw, w_), z0), (*Q(lw, w_), z1), (*Q(0, w_), z1)], [uv('door', *q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))], (s * o[0] * f, o[1] * f, 0))
        for v, f in ((0, -1), (lw, 1)): face(m, [(*Q(v, 0), z0), (*Q(v, .05), z0), (*Q(v, .05), z1), (*Q(v, 0), z1)], [uv('steel', *q) for q in ((0, 0), (.1, 0), (.1, 1), (0, 1))], (s * e[0] * f, e[1] * f, 0))
        face(m, [(*Q(0, 0), z1), (*Q(lw, 0), z1), (*Q(lw, .05), z1), (*Q(0, .05), z1)], [uv('steel', *q) for q in ((0, 0), (1, 0), (1, .1), (0, .1))], (0, 0, 1))
        if near:
            for z in (.5, 1.1, 1.75): tube(m, (*Q(.02, .065), z), (*Q(lw - .03, .065), z), .018, 'steel', 6); tube(m, (s * ow, -.05, z - .07), (s * ow, -.05, z + .07), .022, 'steel', 10)
    # козирок
    cw, cy, cz = (3.45, -1.15, 2.62) if A else (2.75, -.70, 3.95); th = .34 if A else .24; q = [(cy, cz + .06), (cy, cz + th - .06), (0 if A else B + .2, cz + th), (0 if A else B + .2, cz)]
    for s in (-1, 1): face(m, [(s * cw, a, b) for a, b in q], [uv('concrete', .2 + a / 8, .2 + b / 8) for a, b in q], (s, 0, 0))
    for a, b in zip(q, q[1:] + q[:1]):
        f = (0, b[1] - a[1], a[0] - b[0]); f = np.array(f, float) * (1 if np.dot((a[0] + .3, a[1] - cz - th / 2), (f[1], f[2])) > 0 else -1)
        if A and abs(a[0]) < .01 and abs(b[0]) < .01: continue
        face(m, [(-cw, *a), (cw, *a), (cw, *b), (-cw, *b)], [uv('portal', .5 - cw / 12, .64), uv('portal', .5 + cw / 12, .64), uv('portal', .5 + cw / 12, .64 + .06), uv('portal', .5 - cw / 12, .64 + .06)] if abs(b[0] - a[0]) < .01 else [uv('concrete', *w_) for w_ in ((.05, .1), (.9, .1), (.9, .25), (.05, .25))], f)
    if not A:                                                                                                                  # пілястри й тинькований лоб
        pl = lambda x, z: uv('plaster', x / 5 + .5, z / 4.4)
        for s in (-1, 1): slab(m, [(s * 1.62, 0), (s * 2.18, 0), (s * 2.18, 3.955), (s * 1.62, 3.955)], -.32, .0, 'plaster', (5, 4.4), 's', pl)
        for s in (-1, 1):
            for x, f in ((1.62, -s), (2.18, s)): face(m, [(s * x, -.32, 0), (s * x, 0, 0), (s * x, 0, 3.955), (s * x, -.32, 3.955)], [uv('plaster', *w_) for w_ in ((.02, 0), (.084, 0), (.084, .9), (.02, .9))], (f, 0, 0))
            face(m, [(s * ow, -.03, 0), (s * 1.62, -.03, 0), (s * 1.62, -.03, 3.955), (s * ow, -.03, 3.955)], [pl(s * a, b) for a, b in ((ow, 0), (1.62, 0), (1.62, 3.955), (ow, 3.955))], (0, -1, 0))
            face(m, [(s * ow, -.03, 0), (s * ow, 0, 0), (s * ow, 0, oh), (s * ow, -.03, oh)], [pl(0, 0), pl(.03, 0), pl(.03, oh), pl(0, oh)], (-s, 0, 0))
        face(m, [(-ow, -.03, oh), (ow, -.03, oh), (ow, -.03, 3.955), (-ow, -.03, 3.955)], [pl(-ow, oh), pl(ow, oh), pl(ow, 3.955), pl(-ow, 3.955)], (0, -1, 0)); face(m, [(-ow, -.03, oh), (ow, -.03, oh), (ow, 0, oh), (-ow, 0, oh)], [pl(-ow, 3), pl(ow, 3), pl(ow, 3.03), pl(-ow, 3.03)], (0, 0, -1))
    # вентиляція, аварійний вихід ззаду, щогла
    for x, y, h, r in ((-1.9, 3.6, 1.25, .24), (-1.9, 5.4, 1.0, .18), (2.0, 6.4, 1.35, .26)): vent(m, x, y, h, r, n)
    zr = ground(0, 12.4); box(m, -.95, .95, 11.4, 13.0, zr - 1.2, zr + 1.15, 'portal', 12, 'nsew'); box(m, -1.10, 1.10, 11.25, 13.2, zr + 1.15, zr + 1.35, 'concrete', 8, 'nsewtb'); z0 = ground(0, 13.0) + .04
    slab(m, [(-.45, z0), (.45, z0), (.45, zr + .98), (-.45, zr + .98)], 13.0, 13.06, 'door', (1, 1), 'nt', lambda x, z: uv('door', x / .9 + .5, (z - z0) / (zr + .98 - z0)))
    if near:
        for z in (z0 + .25, zr + .75): tube(m, (.47, 13.08, z - .06), (.47, 13.08, z + .06), .02, 'steel', 10)
        tube(m, (-.33, 13.12, zr + .30), (-.33, 13.12, zr + .52), .012, 'steel', 8); [tube(m, (-.33, 13.05, z), (-.33, 13.12, z), .012, 'steel', 8) for z in (zr + .30, zr + .52)]
    zm = ground(2.2, 9.2); box(m, 1.9, 2.5, 8.9, 9.5, zm - .3, zm + .14, 'concrete', 8, 'nsewt'); tube(m, (2.2, 9.2, zm), (2.2, 9.2, zm + 3.6), .055, 'steel', n // 2); tube(m, (2.2, 9.2, zm + 3.6), (2.2, 9.2, zm + 7.0), .035, 'steel', n // 2); tube(m, (2.2, 9.2, zm + 7.0), (2.2, 9.2, zm + 9.2), .010, 'steel', 6, r1=.005)
    if near:
        for z, r in ((.14, .12), (3.56, .10), (3.63, .10), (6.16, .07), (6.97, .055)): tube(m, (2.2, 9.2, zm + z), (2.2, 9.2, zm + z + .035), r, 'steel', 14)                  # фланці
        tube(m, (2.2, 9.2, zm + 6.99), (2.2, 9.2, zm + 7.14), .030, 'cable', 10)                # ізолятор антени
        for i in range(3):
            for f in (.10, .52, .80):                                                             # талреп і горіхові ізолятори на відтяжці
                a = math.radians(90 + i * 120); p = np.array((2.2 + 3.4 * math.cos(a), 9.2 + 3.4 * math.sin(a), ground(2.2 + 3.4 * math.cos(a), 9.2 + 3.4 * math.sin(a)) + .14)); d = np.array((2.2, 9.2, zm + 6.2)) - p; e = d / np.linalg.norm(d); c_ = p + d * f; tube(m, c_ - e * (.14 if f < .2 else .05), c_ + e * (.14 if f < .2 else .05), .016 if f < .2 else .028, 'steel' if f < .2 else 'lamp', 8)
        for i in range(3):
            a = math.radians(90 + i * 120); x, y = 2.2 + 3.4 * math.cos(a), 9.2 + 3.4 * math.sin(a); z = ground(x, y); tube(m, (x, y, z + .14), (2.2, 9.2, zm + 6.2), .006, 'cable', 5, cap=False); tube(m, (x - .06 * math.cos(a), y - .06 * math.sin(a), z - .35), (x + .02 * math.cos(a), y + .02 * math.sin(a), z + .20), .022, 'steel', 8)
        box(m, 2.28, 2.34, 8.95, 9.2, zm + .7, zm + 1.05, 'door', 2, 'nsewtb'); tube(m, (2.2, 9.2, zm + .7), (2.31, 9.1, zm + .8), .012, 'cable', 6)
        # світильник і кабель на порталі
        xl, zl = (-1.55, 2.28) if A else (-1.17, 2.55); yw = 0 if A else -.03; box(m, xl - .09, xl + .09, yw - .06, yw, zl - .05, zl + .13, 'steel', 2, 'sewtb'); tube(m, (xl, yw - .06, zl + .02), (xl, yw - .10, zl + .02), .06, 'steel', 14); tube(m, (xl, yw - .10, zl + .02), (xl, yw - .20, zl + .02), .055, 'lamp', 14, r1=.035)
        tube(m, (xl, yw - .02, zl + .13), (xl, yw - .02, 2.62 if A else 3.955), .012, 'cable', 6); box(m, -ow - 1.34, -ow - 1.10, yw - .09, yw, 1.25, 1.60, 'door', 2, 'sewtb') if A else None; tube(m, (-ow - 1.22, -.03, 1.60), (-ow - 1.22, -.03, 2.62), .012, 'cable', 6) if A else None
        for x in ((-2.6, 2.6) if A else ()): tube(m, (x, cy + .12, cz + .0), (x, cy + .12, cz - .10), .025, 'steel', 8)                        # зливні трубки козирка
    return m


if __name__ == '__main__':
    for kind, name in (('a', 'command_post_mound'), ('b', 'command_post_mound_b')):
        near, far = post(kind, True), post(kind, False); write_obj8(object_path('buildings/' + name + '.obj'), [(near, 0, 350), (far, 350, 4000)], '../../textures/earthworks.png', '../../textures/earthworks_NML.png'); p = np.array([q for t in near.tris for q, _, _ in t]); print(name, len(near.tris), len(far.tris), np.ptp(p, 0).round(1), p.min(0).round(2))
