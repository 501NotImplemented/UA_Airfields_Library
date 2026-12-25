"""Самохідне шасі Т-16М Харківського заводу: vehicles/t16_red (червона кабіна, жовті борти й диски), t16_blue (синя кабіна, сірий кузов).

Розміри й форма зняті з чотирьох фото «Tractor T-16M 2009 G1-G4» (Wikimedia Commons, суспільне надбання), масштаб за базою 2,5 м. Власного обладнання тієї машини
(відбійний молоток, ресивер), написів і номера немає. Передньої стінки кабіни на фото не видно, вона за типовим виглядом; синє фарбування - припущення.
Осі: x праворуч, y вперед (кузов попереду кабіни), z вгору; колеса на z = 0, середина машини в нулі.
Запуск: python make_t16.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
from asset_kit import Kit, put, turn
from make_stand_equipment import box, fillet, pipe
from xpobj import Mesh

REG = {'side': (0, 0, 1000, 900), 'back': (1000, 0, 640, 900), 'top': (1640, 0, 408, 408), 'glass': (1640, 408, 200, 200), 'grille': (1840, 408, 208, 208), 'sheet': (0, 900, 600, 600), 'bside': (600, 900, 1040, 200), 'bend': (600, 1100, 776, 200), 'floor': (600, 1300, 776, 520),
       'bsheet': (0, 1500, 600, 320), 'tyre': (1376, 1100, 256, 512), 'lug': (1640, 616, 200, 200), 'rim': (1840, 616, 208, 208), 'disc': (1376, 1612, 256, 208), 'engine': (1640, 1100, 400, 400), 'cloth': (1640, 900, 200, 200), 'dash': (1840, 900, 200, 200), 'amber': (1640, 1500, 64, 64), 'red': (1704, 1500, 64, 64),
       'lens': (1768, 1500, 64, 64), 'mirror': (1832, 1500, 64, 64), 'hole': (1640, 1570, 400, 64), 'cab': (0, 1824, 1024, 64), 'bed': (1024, 1824, 1024, 64), 'steel': (0, 1892, 1024, 64), 'black': (1024, 1892, 1024, 64), 'rubber': (0, 1960, 1024, 64)}
LONG = ('cab', 'bed', 'steel', 'black', 'rubber')
Y0 = 1.17                                           # середина машини від задньої осі
QUAD = ((0, 0), (1, 0), (1, 1), (0, 1))


def textures(name, cab, bed, rim):
    K = Kit(name, REG, 2048, 2048, LONG, 71); K.nml = 't16'; s = K.cut; mud = (118, 104, 82)

    def age(k, c, rust, low=0.):                    # низ забризканий
        K.paint(k, c, rust, .07, 95, 20, .12); h = REG[k][3]
        g = np.clip((np.linspace(0, 1, h)[:, None] - .55) / .45, 0, 1) ** 1.6; K.blend(k, np.clip(g * low + K.n(k, 12) * .22 * g, 0, .75), mud)
    age('side', cab, 2.5, .5); age('back', cab, 2.5, .25); age('top', cab, 2.2); K.blend('top', np.clip(K.n('top', 40) * .3 + .25, 0, .5), (150, 142, 124)); age('sheet', cab, 2.3, .3)
    age('bsheet', bed, 2.2, .1); age('bside', bed, 2.1, .25); age('bend', bed, 2.1, .25)
    K.lines('side', (), (.06,), 2, .7, 1); K.lines('back', (.06, .94), (.36,), 3, .6, 2)
    K.paint('floor', bed, 1.35, .25, 60, 30, .05); K.blend('floor', np.clip(K.n('floor', 30) * .5 + .15, 0, .8), (120, 108, 90)); K.lines('floor', (.33, .66), (), 3, .65, 2)
    K.blend('floor', np.clip(K.n('floor', 3, 40) - 1.5, 0, 1) * .7, (150, 148, 140))
    K.fill('grille', np.array(cab) * .8, 70, 20); yy, xx = np.mgrid[0:208, 0:208]; a, b = (xx + yy * .55) % 10, (xx - yy * .55) % 10
    h = np.clip(np.minimum(np.minimum(a, 10 - a), np.minimum(b, 10 - b)) - 1.2, 0, 1); K.blend('grille', h * .92, (20, 18, 17)); s(K.rel, 'grille')[:] -= h * 3
    K.fill('tyre', (52, 51, 49), 18, 0, .04, .06); u = np.linspace(0, 1, 256)[None] * np.ones((512, 1)); K.blend('tyre', np.clip((np.abs(u - .5) < .24) * .22 + K.n('tyre', 10) * .10, 0, .7), (112, 102, 84))
    rib = np.isin((u * 256).astype(int), (22, 23, 40, 41, 214, 215, 232, 233)); s(K.rgb, 'tyre')[rib] *= .7; s(K.rel, 'tyre')[rib] -= 1.5
    K.fill('lug', (60, 58, 55), 18, 0, .05, .08); K.blend('lug', np.clip(K.n('lug', 14) * .18 + .12, 0, .6), (120, 109, 90))
    K.paint('rim', rim, 2.1, .12, 85, 20, .05); K.paint('disc', rim, 2.1, .12, 85, 20, .05); K.blend('rim', np.clip(K.n('rim', 18) * .3 + .12, 0, .5), mud)
    K.paint('engine', np.array(cab) * .82, 1.8, .18, 55, 40, .2); K.blend('engine', np.clip(K.n('engine', 16) * .5 + .05, 0, .75), (44, 38, 32))
    f = np.arange(400) % 14 < 5; s(K.rgb, 'engine')[200:, :] *= (1 - .4 * f)[None, :, None]; s(K.rel, 'engine')[200:, :] -= f[None] * 3.
    K.fill('cloth', (58, 54, 50), 14, 0, .06, .08); K.fill('dash', (66, 68, 68), 30, 0, .03, .04); K.fill('amber', (206, 112, 26), 190); K.fill('red', (160, 28, 22), 190); K.fill('lens', (196, 200, 202), 225, 80); K.fill('mirror', (150, 168, 184), 245, 220)

    def holes(d, w, h):
        for i in range(0, w, 25): d.ellipse([i + 8, h / 2 - 5, i + 18, h / 2 + 5], fill=(16, 14, 13))
    K.paint('hole', cab, 2.3, .12, 80, 20, .05); K.draw('hole', holes)
    K.paint('cab', cab, 2.5, .08, 95, 20, 0); K.paint('bed', bed, 2.2, .08, 90, 20, 0); K.paint('steel', (112, 112, 108), 1.6, .15, 70, 120, 0); K.fill('black', (34, 33, 32), 45, 0, .03, .05); K.fill('rubber', (36, 35, 34), 25, 0, .03, .05)
    K.fill('glass', (196, 208, 212), 235, 0, .004, .02); gg = np.linspace(0, 1, 200)[:, None]; K.blend('glass', gg * .35 * np.ones((1, 200)), (150, 152, 146)); s(K.alpha, 'glass')[:] = 46 + 26 * gg
    K.save(1); return K


# ---------------------------------------------------------------- геометрія
def F(m, P, n, U):
    """опукла грань лицем у бік n, порядок вершин довільний"""
    P = [np.asarray(p, float) for p in P]; U = list(U); n = np.asarray(n, float); n = n / np.linalg.norm(n)
    if sum(np.cross(P[i] - P[0], P[i + 1] - P[0]) for i in range(1, len(P) - 1)) @ n < 0: P, U = P[::-1], U[::-1]
    for i in range(1, len(P) - 1):
        if np.linalg.norm(np.cross(P[i] - P[0], P[i + 1] - P[0])) > 1e-8: Z.add_tri(m, (P[0], P[i], P[i + 1]), [n] * 3, (U[0], U[i], U[i + 1]))


def suv(reg, n):
    """розгортка фарбованих листів: боковини й задня стінка мають власні ділянки, решта - загальний лист"""
    k = int(np.argmax(np.abs(n))); t = lambda v, L: (lambda q: q if q <= 1 else 2 - q)(abs(v / L) % 2)

    def f(p):
        x, y, z = p
        if reg == 'cabin' and k == 0: return Z.uv('side', (y + .95) / 2.08, (z - .75) / 1.875)
        if reg == 'cabin' and k == 1: return Z.uv('back', (x + .666) / 1.333, (z - .75) / 1.875)
        if reg == 'cabin': return Z.uv('top', (x + .7) / 1.4, (y + .35) / 1.4)
        a, b = [p[i] for i in range(3) if i != k]; return Z.uv(reg, t(a + .8, 1.5), t(b, .8 if reg == 'bsheet' else 1.5))
    return f


def plate(m, P, n, reg, t=.0):
    """опукла пластина; t - товщина назад, з торцями"""
    n = np.asarray(n, float) / np.linalg.norm(n); P = [np.asarray(p, float) for p in P]; f = suv(reg, n); F(m, P, n, [f(p) for p in P])
    if not t: return
    Q = [p - n * t for p in P]; F(m, Q, -n, [f(p) for p in Q]); c = sum(P) / len(P)
    if Z.LOW: return
    for a, b, d, e in zip(P, P[1:] + P[:1], Q, Q[1:] + Q[:1]): q = np.cross(b - a, n); q = q if q @ ((a + b) / 2 - c) > 0 else -q; F(m, [a, b, e, d], q, [Z.uv('side' if reg == 'cabin' else reg, *u) for u in ((.1, .62), (.3, .62), (.3, .64), (.1, .64))])


def window(m, g, outer, hole, to3, n, r=.035, t=.03):
    """лист з вікном: outer і hole - опуклі контури в площині, to3 переводить (a, b) у простір; гумовий ущільнювач і скло"""
    n = np.asarray(n, float) / np.linalg.norm(n); outer, hole = [np.asarray(q, float) for q in (outer, hole)]; H = np.array(Z.rounded(hole, r, 1 if Z.LOW else 4)); c = H.mean(0); f = suv('cabin', n)

    def ray(poly, a):
        d = np.array((math.cos(a), math.sin(a))); best = 1e9
        for p, q in zip(poly, np.roll(poly, -1, 0)):
            e = q - p; D = d[0] * -e[1] + d[1] * e[0]
            if abs(D) < 1e-12: continue
            w = p - c; tt = (w[0] * -e[1] + w[1] * e[0]) / D; uu = (d[0] * w[1] - d[1] * w[0]) / D
            if tt > 0 and -1e-6 <= uu <= 1 + 1e-6: best = min(best, tt)
        return c + d * best
    A = sorted({round(math.atan2(*(p - c)[::-1]), 6) for p in np.concatenate([outer, H])}); R = [(ray(outer, a), ray(H, a)) for a in A]
    for (o1, h1), (o2, h2) in zip(R, R[1:] + R[:1]):
        P = [np.array(to3(*p)) for p in (o1, o2, h2, h1)]; F(m, P, n, [f(p) for p in P]); Q = [p - n * t for p in P]; F(m, Q, -n, [Z.uv('dash', *((p[:2] + .7) / 2 % 1)) for p in Q])
    P = [np.array(to3(*p)) - n * .008 for p in H]; U = [Z.uv('glass', *((p - H.min(0)) / np.ptp(H, 0))) for p in H]; F(g, P, n, U)
    if not Z.LOW: F(g, [p - n * .004 for p in P], -n, U); loop = [np.array(to3(*p)) + n * .002 for p in H]; pipe(m, loop + [loop[0]], .011, 'rubber', 6, 0, False)


def lugs(m, r, w, n, h):
    """ґрунтозачепи: дві косі лапи від середини до плеча, зсунуті на пів кроку"""
    for s in (-1, 1):
        for i in range(n):
            a0 = 2 * math.pi * (i + (.25 if s > 0 else .75)) / n; rows = []
            for x, da, dr, kh, k in ((.0, .0, 0, 1, 0), (.45, .085, .004, 1, 1), (.82, .175, .026, .95, 2), (1.06, .225, .10, .35, 3)):
                rr = r - dr; X = s * (x * w / 2 + .006); q = []
                for t, u in ((-1.4, 0), (-1, 1), (1, 1), (1.4, 0)): b = a0 + da + t * (.019 + .004 * k) / rr; e = rr + (h * kh if u else -.03); q.append(np.array((X, e * math.sin(b), e * math.cos(b))))
                rows.append(q)
            for p, q in zip(rows, rows[1:]):
                mid = (sum(p) + sum(q)) / 8; mid = mid * (1, .96, .96)
                for j in range(3): P = [p[j], p[j + 1], q[j + 1], q[j]]; nn = np.cross(P[1] - P[0], P[2] - P[0]); F(m, P, nn if nn @ (sum(P) / 4 - mid) > 0 else -nn, [Z.uv('lug', *u) for u in ((.1, .1 + j * .25), (.1, .3 + j * .25), (.8, .3 + j * .25), (.8, .1 + j * .25))])
            for q, d in ((rows[-1], s), (rows[0], -s)): F(m, q, (d, 0, 0), [Z.uv('lug', *u) for u in ((0, 0), (.1, .1), (.2, .1), (.3, 0))])


def spun(m, a, fn):
    """деталь, намальована вгорі колеса, повернута навколо осі x на кут a"""
    c, s = math.cos(a), math.sin(a); R = np.array(((1, 0, 0), (0, c, -s), (0, s, c))); q = Mesh(); fn(q); m.tris += [tuple((R @ np.asarray(p), R @ np.asarray(n), u) for p, n, u in t) for t in q.tris]


def wheel(m, rear):
    """колесо, зовнішній бік у +x, вісь у нулі"""
    R, w, rr = (.618, .245, .452) if rear else (.372, .17, .212); n = 48 if rear else 36; h = w / 2; X = (1, 0, 0)
    turn(m, [(rr, -h * .78), (rr + .02, -h * .90), (rr + (R - rr) * .5, -h * 1.02), (R - .045, -h * .88), (R - .012, -h * .55), (R, 0), (R - .012, h * .55), (R - .045, h * .88), (rr + (R - rr) * .5, h * 1.02), (rr + .02, h * .90), (rr, h * .78)], 'tyre', axis=X, n=n, hard=50, rep=4)
    if Z.LOW: turn(m, [(rr, h * .7), (rr * .8, h * .2), (.02, h * .3)], 'disc', axis=X, n=24); turn(m, [(.02, -h * .3), (rr, -h * .7)], 'disc', axis=X, n=24); return
    if rear:
        lugs(m, R, w, 17, .030)
        turn(m, [(rr + .006, h * .74), (rr + .010, h * .80), (rr - .012, h * .82), (rr - .03, h * .70), (rr - .045, h * .25), (rr - .075, h * .12), (rr - .075, -h * .12), (rr - .045, -h * .25), (rr - .03, -h * .7), (rr - .012, -h * .82), (rr + .006, -h * .74)], 'rim', axis=X, n=n, hard=60, rep=3)
        turn(m, [(.352, .030), (.345, .042), (.315, .046), (.285, .028), (.235, .030), (.205, .052), (.12, .058), (.10, .075), (.088, .078), (.088, .10), (.07, .112), (.004, .114)], 'disc', axis=X, n=n, hard=50, rep=3); turn(m, [(.004, -.02), (.10, -.02), (.12, .02), (.352, .022), (.352, .030)], 'disc', axis=X, n=n, hard=50, rep=3)
        for i in range(6): spun(m, math.radians(60 * i + 15), lambda q: (box(q, -.030, .044, -.026, .026, .332, .392, 'bed', .008), box(q, .040, .062, -.013, .013, .350, .376, 'steel', .005)))
        for i in range(8): spun(m, 2 * math.pi * i / 8, lambda q: turn(q, [(.011, .07), (.011, .092), (.002, .094)], 'steel', (0, 0, .105), X, 8))
        return
    for i in range(44):
        d = .004 * (i % 2); spun(m, 2 * math.pi * i / 44, lambda q: [block(q, x - .022 + d, x + .020 + d, .019, R - .03, R + .010) for x in (-.052, 0, .052)])
    turn(m, [(rr + .006, h * .72), (rr + .008, h * .80), (rr - .010, h * .82), (rr - .025, h * .62), (rr - .035, h * .1), (.165, h * .02), (.145, .030), (.11, .034), (.085, .030)], 'rim', axis=X, n=n, hard=55, rep=2)
    turn(m, [(.085, -.01), (rr - .035, -.012), (rr - .025, -h * .62), (rr - .01, -h * .82), (rr + .006, -h * .72)], 'rim', axis=X, n=n, hard=55, rep=2); turn(m, [(.004, -.05), (.07, -.05), (.088, -.035), (.088, .0)], 'steel', axis=X, n=20, hard=40); turn(m, [(.088, .0), (.088, .034), (.06, .040), (.055, .075), (.042, .088), (.004, .090)], 'cab', axis=X, n=20, hard=40)
    for i in range(5): spun(m, 2 * math.pi * i / 5, lambda q: turn(q, [(.010, .02), (.010, .052), (.002, .054)], 'steel', (0, 0, .10), X, 8))


def block(m, x0, x1, w, z0, z1):
    """шашка протектора без нижньої грані"""
    a, b = w, w * .8; P = lambda x, y, z: (x, y, z); U = [Z.uv('lug', *u) for u in ((.1, .1), (.4, .1), (.4, .4), (.1, .4))]
    F(m, [P(x0, -b, z1), P(x1, -b, z1), P(x1, b, z1), P(x0, b, z1)], (0, 0, 1), U)
    for s in (-1, 1): F(m, [P(x0, s * a, z0), P(x1, s * a, z0), P(x1, s * b, z1), P(x0, s * b, z1)], (0, s, .1), U); x = x1 if s > 0 else x0; F(m, [P(x, -a, z0), P(x, a, z0), P(x, b, z1), P(x, -b, z1)], (s, 0, 0), U)


def side_wheels(m, rear, x, y, z):
    q = Mesh(); wheel(q, rear); o = np.array((x, y, z)); M = np.array((-1, 1, 1)); m.tris += [tuple((np.asarray(p) + o, n, u) for p, n, u in t) for t in q.tris]
    m.tris += [tuple(((np.asarray(p) + o) * M, np.asarray(n) * M, u) for p, n, u in (t[0], t[2], t[1])) for t in q.tris]


def lamp(m):
    """кругла фара-шукач, світить уперед"""
    turn(m, [(.003, -.075), (.035, -.068), (.062, -.03), (.068, .0), (.064, .006)], 'black', axis=(0, 1, 0), n=20, hard=50); turn(m, [(.064, .004), (.04, .010), (.003, .012)], 'lens', axis=(0, 1, 0), n=20)


def cabin(m, g):
    W = .62; yf = lambda z: float(np.interp(z, (.95, 2.34), (.945, .85))); yr = lambda z: float(np.interp(z, (1.34, 2.42), (-.225, -.165))); zt = lambda y: float(np.interp(y, (-.17, .85), (2.42, 2.34)))
    for s in (-1, 1):
        to = lambda y, z: (s * W, y, z)
        window(m, g, [(.165, 1.46), (.91, 1.46), (.85, 2.34), (.165, 2.393)], [(.50, 1.50), (.835, 1.50), (.735, 2.26), (.255, 2.30), (.235, 1.74)], to, (s, 0, 0))
        window(m, g, [(-.212, 1.60), (.165, 1.60), (.165, 2.393), (-.165, 2.42)], [(-.165, 1.70), (.105, 1.685), (.125, 2.31), (-.135, 2.335)], to, (s, 0, 0))
        for P in ([(.165, 1.27), (.39, 1.27), (.91, 1.46), (.165, 1.46)], [(.39, 1.27), (.68, .95), (.945, .95), (.91, 1.46)], [(-.222, 1.28), (.165, 1.27), (.165, 1.60), (-.212, 1.60)]): plate(m, [to(*p) for p in P], (s, 0, 0), 'cabin', .03)
        if Z.LOW: continue
        pipe(m, [(s * (W + .003), y, z) for y, z in ((.185, 1.36), (.185, 2.37), (.835, 2.315), (.925, .975), (.715, .975), (.375, 1.35), (.185, 1.36))], .007, 'cab', 6, .03, False)      # рант дверей
        for z in (1.50, 2.18): box(m, s * W, s * (W + .026), .148, .182, z - .045, z + .045, 'cab', .008)
        box(m, s * W, s * (W + .03), .84, .87, 1.40, 1.44, 'black', .006); pipe(m, [(s * (W + .03), .855, 1.42), (s * (W + .035), .74, 1.42)], .009, 'black', 8)
        pipe(m, [(s * (W + .005), .90, 1.62), (s * (W + .055), .93, 1.64), (s * (W + .055), .915, 1.90), (s * (W + .005), .878, 1.92)], .010, 'cab', 8, .03)
        put(m, lamp, at=(s * (W + .10), .93, 2.22)); pipe(m, [(s * W, .855, 2.20), (s * (W + .10), .90, 2.20)], .012, 'black', 8)
    # задня стінка: вузькі вікна й широке посередині, під ними лист; передня - одне широке вікно
    bk = lambda x, z: (x, yr(z), z); nb = (0, -1, .055); fr = lambda x, z: (x, yf(z), z); nf = (0, 1, .068)
    for a, b, h0, h1 in ((-W, -.40, -.585, -.43), (-.40, .40, -.355, .355), (.40, W, .43, .585)): window(m, g, [(a, 1.64), (b, 1.64), (b, 2.42), (a, 2.42)], [(h0, 1.715), (h1, 1.715), (h1, 2.335), (h0, 2.335)], bk, nb)
    plate(m, [bk(-W, 1.34), bk(W, 1.34), bk(W, 1.64), bk(-W, 1.64)], nb, 'cabin', .03); plate(m, [(-W, -.225, 1.34), (W, -.225, 1.34), (W, -.10, .95), (-W, -.10, .95)], (0, -1, -.3), 'sheet')
    window(m, g, [(-W, 1.46), (W, 1.46), (W, 2.34), (-W, 2.34)], [(-.55, 1.54), (.55, 1.54), (.55, 2.26), (-.55, 2.26)], fr, nf, .05); plate(m, [fr(-W, .95), fr(W, .95), fr(W, 1.46), fr(-W, 1.46)], nf, 'cabin', .03)
    # дах: опуклий лист із відгином
    nx, ny = (4, 2) if Z.LOW else (16, 8); X, Y = np.linspace(-.685, .685, nx + 1), np.linspace(-.25, .93, ny + 1); slope = (2.34 - 2.42) / 1.02
    top = lambda x, y: np.array((x, y, 2.42 + (y + .17) * slope + .012 + .05 * (1 - (x / .685) ** 2) * (1 - ((y - .34) / .59) ** 2))); dn = np.array((0, 0, .035))
    for i in range(nx):
        for j in range(ny):
            P = [top(X[a], Y[b]) for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]; nn = np.cross(P[1] - P[0], P[3] - P[0]); F(m, P, nn, [suv('cabin', (0, 0, 1))(p) for p in P])
            if not Z.LOW: F(m, [p - dn * .3 for p in P], -nn, [Z.uv('dash', .2 + .1 * k, .3) for k in range(4)])
    e = [top(x, -.25) for x in X] + [top(.685, y) for y in Y[1:]] + [top(x, .93) for x in X[::-1][1:]] + [top(-.685, y) for y in Y[::-1][1:-1]]
    for a, b in zip(e, e[1:] + e[:1]):
        q = np.cross(b - a, (0, 0, 1))
        q = q / np.linalg.norm(q)
        for d in (1, -1): F(m, [p - (d < 0) * q * .006 for p in (a - dn, b - dn, b, a)], q * d, [Z.uv('cab', *u) for u in ((.1, .1), (.2, .1), (.2, .6), (.1, .6))])
    plate(m, [(-W, -.10, .95), (W, -.10, .95), (W, .94, .95), (-W, .94, .95)], (0, 0, -1), 'sheet'); plate(m, [(-W, -.10, .97), (W, -.10, .97), (W, .93, .97), (-W, .93, .97)], (0, 0, 1), 'sheet')
    if Z.LOW: return
    for s in (-1, 1):
        pipe(m, [(s * .612, .938, .95), (s * .612, .843, 2.34)], .016, 'cab', 8); pipe(m, [(s * .612, -.217, 1.34), (s * .612, -.158, 2.42)], .016, 'cab', 8); pipe(m, [(s * .40, -.212, 1.64), (s * .40, -.168, 2.40)], .009, 'cab', 6)
        box(m, s * .47, s * .63, -.31, -.205, 1.588, 1.602, 'cab', .004); box(m, s * .48, s * .555, -.300, -.20, 1.515, 1.585, 'amber', .012); box(m, s * .557, s * .625, -.300, -.20, 1.515, 1.585, 'red', .012)      # задні ліхтарі
        pipe(m, [(s * .10, .918, 1.555), (s * .30, .894, 1.90)], .005, 'black', 6); pipe(m, [(s * .63, .885, 1.96), (s * .78, .96, 1.98), (s * .78, .97, 2.02)], .009, 'black', 8); box(m, s * .70, s * .86, .965, .985, 1.90, 2.12, 'black', .02)
        F(m, [(s * .712, .964, 1.912), (s * .848, .964, 1.912), (s * .848, .964, 2.108), (s * .712, .964, 2.108)], (0, -1, 0), [Z.uv('mirror', *u) for u in QUAD])
    pipe(m, [(.60, .03, 1.50), (.70, .0, 1.53)], .035, 'cab', 12); turn(m, [(.05, .0), (.052, .03), (.03, .04), (.003, .042)], 'bed', (.69, .003, 1.527), (.945, -.28, .28), 12)      # горловина бака
    box(m, -.24, .24, -.04, .36, 1.36, 1.47, 'cloth', .03); put(m, box, -.22, .22, -.05, .04, 0, .42, 'cloth', .03, at=(0, -.01, 1.46), pitch=.12); box(m, -.15, .15, .02, .28, .97, 1.36, 'dash', .02); box(m, -.42, .42, .72, .88, 1.20, 1.46, 'dash', .02)
    pipe(m, [(0, .78, 1.30), (0, .60, 1.66)], .02, 'black', 8); pipe(m, [(.19 * math.cos(a), .60 + .171 * math.sin(a), 1.66 + .084 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 25)], .012, 'black', 6, 0, False)
    for a in (0, 2.1, 4.2): pipe(m, [(0, .60, 1.66), (.19 * math.cos(a), .60 + .171 * math.sin(a), 1.66 + .084 * math.sin(a))], .007, 'black', 6)
    for x in (.28, .34): pipe(m, [(x, .45, .97), (x, .50, 1.50)], .008, 'steel', 6); turn(m, [(.018, -.02), (.02, 0), (.004, .02)], 'black', (x, .50, 1.51), n=8)


def fender(m, s):
    P = fillet([np.array(p) for p in ((.72, .95), (.335, 1.31), (-.36, 1.345), (-.60, 1.20))], .16, 1 if Z.LOW else 6); x0, x1 = s * .60, s * .86; N = []
    for i in range(len(P)): t = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]; v = np.array((-t[1], t[0])) / np.linalg.norm(t); N.append(v if v[1] > 0 else -v)
    f = suv('sheet', (0, 0, 1))
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]; q = [(x0, *a), (x1, *a), (x1, *b), (x0, *b)]; nn = np.array((0, *(N[i] + N[i + 1]))); F(m, q, nn, [f(p) for p in q]); F(m, [np.array(p) - nn * .003 for p in q], -nn, [Z.uv('engine', .2 + .1 * k, .8) for k in range(4)])
        w = [(x1, *a), (x1, *b), (x1, *(b - N[i + 1] * .055)), (x1, *(a - N[i] * .055))]
        for d in (s, -s): F(m, [np.array(p) - (d != s) * np.array((s * .005, 0, 0)) for p in w], (d, 0, 0), [Z.uv('sheet', (p[1] + .8) / 1.6, .5 + (p[2] - 1) / 1.6) for p in w])
        F(m, [(x0, *a), (x0, *b), (x0, b[0], .95), (x0, a[0], .95)], (s, 0, 0), [Z.uv('engine', .1 + .1 * k, .7) for k in range(4)])      # стінка арки
    for p, n in ((P[0], (0, 1, -.6)), (P[-1], (0, -1, -.6))): pipe(m, [(x0, *p), (x1, *p)], .008, 'cab', 6)


def hood(m):
    w = .29; R = fillet([np.array(p) for p in ((-.22, 1.53), (-.60, 1.53), (-.675, 1.49), (-.75, 1.05), (-.69, .92))], .05, 1 if Z.LOW else 4)
    for a, b in zip(R, R[1:]): plate(m, [(-w, *a), (w, *a), (w, *b), (-w, *b)], (0, (b - a)[1], -(b - a)[0]), 'sheet')
    for s in (-1, 1):      # щока: вгорі смуга до кабіни, далі скошений виріз до задньої стінки
        for P in ([(-.22, 1.53), (-.60, 1.53), (-.675, 1.49), (-.69, 1.40), (-.22, 1.40)], [(-.50, 1.40), (-.69, 1.40), (-.75, 1.05), (-.64, 1.05)], [(-.64, 1.05), (-.75, 1.05), (-.69, .92), (-.66, .92)]):
            plate(m, [(s * w, y, z) for y, z in P], (s, 0, 0), 'sheet'); plate(m, [(s * (w - .004), y, z) for y, z in P], (-s, 0, 0), 'engine')
    t = np.array((0, -.075, -.44)); t /= np.linalg.norm(t); nn = np.array((0, -.986, .168)); o = np.array((0, -.675, 1.49))
    P = [o + t * a + nn * .006 + (x, 0, 0) for x, a in ((-.225, .40), (.225, .40), (.225, .06), (-.225, .06))]; F(m, P, nn, [Z.uv('grille', *u) for u in QUAD])
    if not Z.LOW: pipe(m, [p + nn * .002 for p in P] + [P[0] + nn * .002], .009, 'cab', 6, 0, False); pipe(m, [(-.05, -.50, 1.53), (-.05, -.50, 1.56), (.05, -.50, 1.56), (.05, -.50, 1.53)], .006, 'cab', 6, .01)


def engine(m):
    """двигун Д-21 з повітряним охолодженням, коробка й редуктори коліс"""
    Y = (0, 1, 0); box(m, -.20, .20, -.62, .10, .60, .92, 'engine', .03); box(m, -.25, .25, -.10, .62, .52, .93, 'engine', .04); box(m, -.17, .17, -.55, -.15, .92, 1.20, 'engine', .02)
    for s in (-1, 1): turn(m, [(.075, 0), (.075, .22), (.11, .23), (.12, .30), (.12, .37)], 'engine', (s * .25, 0, .648), (s, 0, 0), 16); box(m, s * .22, s * .34, -.13, .13, .51, .78, 'engine', .04)
    turn(m, [(.004, 0), (.15, 0), (.165, .02), (.165, .20), (.14, .22), (.004, .22)], 'cab', (0, -.64, 1.20), Y, 24)      # кожух вентилятора
    if Z.LOW: return
    for y in (-.46, -.25): turn(m, [(.085, 0), (.085, .16), (.07, .18), (.003, .185)], 'engine', (-.05, y, 1.18), n=16, hard=40)
    turn(m, [(.004, -.14), (.052, -.135), (.052, .12), (.03, .13), (.03, .16), (.004, .16)], 'cab', (-.27, -.42, 1.02), Y, 14)
    for q, r in (((-.27, -.60, 1.02), .055), ((0, -.67, .92), .075)): turn(m, [(.004, -.013), (r, -.012), (r * .75, 0), (r, .012), (.004, .013)], 'steel', q, Y, 18)
    for a, b in (((-.32, -.60, 1.03), (-.06, -.67, .86)), ((-.24, -.60, 1.07), (.05, -.67, .97))): pipe(m, [a, b], .007, 'rubber', 6)
    turn(m, [(.004, 0), (.055, .005), (.058, .03), (.058, .13), (.045, .15), (.004, .155)], 'cab', (.26, -.50, .78), n=14); turn(m, [(.004, 0), (.045, .005), (.045, .12), (.03, .135), (.004, .14)], 'steel', (.24, -.30, .80), n=14)
    turn(m, [(.004, 0), (.10, .005), (.112, .03), (.112, .16), (.098, .165), (.112, .17), (.112, .27), (.095, .30), (.05, .325), (.05, .37), (.072, .375), (.072, .48), (.06, .495), (.003, .50)], 'cab', (.42, -.40, 1.12), n=20, hard=40)
    box(m, .17, .32, -.42, -.38, 1.12, 1.18, 'steel', .006); pipe(m, [(.32, -.40, 1.34), (.18, -.40, 1.34), (.10, -.36, 1.22)], .03, 'rubber', 10, .08)      # повітроочисник
    pipe(m, [(-.17, -.36, 1.06), (-.30, -.36, 1.06), (-.34, -.32, .90), (-.36, .10, .84), (-.36, .35, .72)], .024, 'steel', 10, .08); turn(m, [(.02, 0), (.045, .02), (.045, .30), (.02, .32), (.02, .40)], 'steel', (-.36, .33, .72), Y, 14)      # вихлоп униз
    for P in ([(.2, -.5, .95), (.30, -.52, 1.02), (.26, -.50, .92)], [(.24, -.30, .94), (.20, -.28, 1.05), (.12, -.30, 1.15)], [(-.2, -.2, .92), (-.26, -.25, 1.1), (-.12, -.3, 1.3)]): pipe(m, P, .007, 'rubber', 6, .05)


def frame(m):
    for s in (-1, 1):
        pipe(m, [(s * .27, .55, .925), (s * .27, 2.62, .925)], .052, 'cab', 14)
        for k in range(4): y0, y1 = [.55 + 1.63 * q / 4 for q in (k, k + 1)]; F(m, [(s * .312, y0, .80), (s * .312, y1, .80), (s * .312, y1, .88), (s * .312, y0, .88)], (s, 0, 0), [Z.uv('hole', *u) for u in QUAD])
        F(m, [(s * .306, .55, .80), (s * .306, 2.18, .80), (s * .306, 2.18, .88), (s * .306, .55, .88)], (-s, 0, 0), [Z.uv('hole', *u) for u in QUAD]); F(m, [(s * .306, .55, .80), (s * .312, .55, .80), (s * .312, 2.18, .80), (s * .306, 2.18, .80)], (0, 0, -1), [Z.uv('cab', .1, .1)] * 4)
    for y in (1.02, 1.70, 2.35, 2.60): box(m, -.30, .30, y - .035, y + .035, .845, .905, 'cab', .008)
    box(m, -.13, .13, 2.40, 2.60, .58, .88, 'cab', .03); box(m, -.50, .50, 2.46, 2.56, .56, .68, 'cab', .02)      # передня вісь
    for s in (-1, 1):
        turn(m, [(.004, 0), (.045, 0), (.045, .34)], 'cab', (s * .515, 2.51, .33), n=14); turn(m, [(.045, 0), (.05, .0), (.05, .03), (.004, .035)], 'cab', (s * .515, 2.51, .67), n=14); turn(m, [(.035, 0), (.035, .16)], 'steel', (s * .52, 2.51, .382), (s, 0, 0), 12)
        if not Z.LOW: pipe(m, [(s * .515, 2.51, .69), (s * .49, 2.34, .71)], .018, 'cab', 8); pipe(m, [(s * .25, 2.25, .83), (s * .42, 2.47, .66)], .022, 'cab', 8)
    if Z.LOW: return
    pipe(m, [(-.49, 2.34, .71), (.49, 2.34, .71)], .014, 'steel', 8); pipe(m, [(.36, .85, .78), (.49, 2.34, .72)], .014, 'cab', 8); box(m, -.16, .16, 1.28, 1.60, .56, .86, 'engine', .02); box(m, -.24, .24, 1.40, 1.48, .60, .66, 'cab', .01); pipe(m, [(0, .6, .72), (0, 1.3, .72)], .025, 'steel', 10)
    for s in (-1, 1):      # кронштейни, підніжка, причіпна балка
        for y in (1.18, 1.83): plate(m, [(s * .30, y - .05, .82), (s * .30, y + .05, .82), (s * .15, y + .05, .60), (s * .15, y - .05, .60)], (s * .22, 0, -.15), 'sheet', .008); box(m, -.16, .16, y - .05, y + .05, .592, .606, 'cab', .003)
        pipe(m, [(s * .60, .90, .96), (s * .64, .90, .60), (s * .64, .70, .60), (s * .60, .70, .96)], .012, 'cab', 8, .02); box(m, s * .58, s * .70, .70, .90, .592, .606, 'cab', .003)
        box(m, s * .24, s * .29, -.74, -.35, .63, .69, 'black', .008); pipe(m, [(s * .265, -.55, .68), (s * .18, -.35, .80)], .014, 'black', 8); box(m, s * .16, s * .27, -.42, -.36, .63, .69, 'black', .006)
    box(m, -.42, .42, -.80, -.735, .62, .70, 'bed', .008); box(m, -.07, .07, -.86, -.79, .675, .695, 'bed', .006); box(m, -.07, .07, -.86, -.79, .605, .622, 'bed', .006); pipe(m, [(0, -.83, .58), (0, -.83, .74)], .012, 'steel', 8)


def bed(m):
    x, y0, y1, z0, z1, t = .775, 1.02, 3.10, 1.06, 1.42, .028; Q = lambda r, P, n, U=QUAD: F(m, P, n, [Z.uv(r, *u) for u in U]); turned = ((0, 0), (0, 1), (1, 1), (1, 0))
    for s in (-1, 1):
        for n, xx in ((s, x), (-s, x - t)): Q('bside', [(s * xx, y0, z0), (s * xx, y1, z0), (s * xx, y1, z1), (s * xx, y0, z1)], (n, 0, 0))
    for yy, n in ((y1, 1), (y1 - t, -1), (y0, -1), (y0 + t, 1)): Q('bend', [(-x, yy, z0), (x, yy, z0), (x, yy, z1), (-x, yy, z1)], (0, n, 0))
    for z, n in ((z0 + .02, 1), (z0, -1)): Q('floor', [(-x, y0, z), (x, y0, z), (x, y1, z), (-x, y1, z)], (0, 0, n), turned)
    h = 1.83; plate(m, [(-.70, y0 + .014, z1), (.70, y0 + .014, z1), (.70, y0 + .014, h), (-.70, y0 + .014, h)], (0, 1, 0), 'bsheet', .012)      # захисний щит перед кабіною з косинцями
    for s in (-1, 1): plate(m, [(s * .70, y0, z1), (s * .70, y0 + .30, z1), (s * .70, y0 + .08, h), (s * .70, y0, h)], (s, 0, 0), 'bsheet', .008)
    if Z.LOW: return
    for s in (-1, 1):
        X = s * (x + .004)
        for z in (z0 + .012, z1 - .012): box(m, X - s * .042, X + s * .010, y0, y1, z - .018, z + .018, 'bed', .006)
        for k in range(5): y = y0 + .02 + (y1 - y0 - .04) * k / 4; box(m, X - s * .006, X + s * .009, y - .018, y + .018, z0, z1, 'bed', .005)
        for y in (y0 + .30, 2.06, y1 - .30): turn(m, [(.004, -.05), (.015, -.05), (.015, .05), (.004, .05)], 'bed', (X + s * .012, y, z0 - .012), (0, 1, 0), 10)      # завіси борту
        for y in (y0 + .03, y1 - .03): box(m, X, X + s * .03, y - .022, y + .022, z1 - .12, z1 - .03, 'steel', .006); pipe(m, [(X + s * .03, y, z1 - .05), (X + s * .04, y, z1 - .13)], .007, 'steel', 6)
        box(m, s * .24, s * .30, 1.05, 3.0, .975, 1.02, 'bed', .008)
    for y in (y0 - .004, y1 + .004):
        for z in (z0 + .012, z1 - .012): box(m, -x, x, y - .02, y + .02, z - .018, z + .018, 'bed', .006)
    for X in (-.70, 0, .70): box(m, X - .018, X + .018, y1 - .004, y1 + .012, z0, z1, 'bed', .005)
    pipe(m, [(-.70, y0 + .01, z1), (-.70, y0 + .01, h), (.70, y0 + .01, h), (.70, y0 + .01, z1)], .016, 'bed', 8, .05)
    for y in (1.25, 1.75, 2.25, 2.75): box(m, -.72, .72, y - .025, y + .025, 1.0, 1.062, 'bed', .006)


def build(m, g):
    side_wheels(m, True, .73, 0, .648); side_wheels(m, False, .68, 2.51, .382); cabin(m, g); hood(m); engine(m); frame(m); bed(m)
    for s in (-1, 1): fender(m, s)
    for q in (m, g): q.tris = [tuple(((p[0], p[1] - Y0, p[2]), n, u) for p, n, u in t) for t in q.tris]


if __name__ == '__main__':
    from library_paths import object_path
    from xpobj import write_obj8
    for name, cab, bed_, rim in (('red', (146, 30, 32), (204, 160, 22), (206, 166, 24)), ('blue', (44, 88, 132), (112, 120, 120), (150, 152, 146))):
        K = textures('t16_' + name, cab, bed_, rim); K.bind(); L = []
        for low, a, b in ((False, 0, 120), (True, 120, 1500)): Z.LOW = low; m, g = Mesh(), Mesh(); build(m, g); L.append((a, b, [(m, ['ATTR_no_blend\t0.5']), (g, ['ATTR_blend'])]))
        Z.LOW = False; write_obj8(object_path('vehicles/t16_%s.obj' % name), L, '../../textures/t16_%s.png' % name, '../../textures/t16_NML.png')
        P = np.array([q[0] for t in L[0][2][0][0].tris for q in t]); print(name, [sum(len(p[0].tris) for p in l[2]) for l in L], P.min(0).round(2), P.max(0).round(2))
