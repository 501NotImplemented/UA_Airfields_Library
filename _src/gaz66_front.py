"""Справжній передок ГАЗ-66 замість решітки-сітки з моделі-основи: панель із дев'ятьма прорізами й чотирма глухими зиґами, поворотники, шви, зиґи на кутах.

Останній крок після make_gaz66.py paint: python gaz66_front.py [тека виводу]. Править усі vehicles/gaz66_*.obj і mz66_*.obj; повторний запуск нічого не міняє.
Розміри зняті з фронтального фото «Kamiono GAZ-66 apud Tjumeno 06.jpg» (Wikimedia Commons, 350 пікселів на метр за шириною кабіни 1,96 м), рельєф - за «GAZ 66.jpg».
Глибина прорізів і зиґів (1-2 см) приблизна."""
import collections
import glob
import math
import os
import sys

import numpy as np

import make_skp11 as Z
from zil130_cab import box_sd, smooth, surf

MARK = '# gaz66_front'


def load(f):
    L = open(f, encoding='utf8').read().split('\n'); V = [list(map(float, l.split()[1:9])) for l in L if l.startswith('VT')]; I = []
    for l in L:
        if l.startswith('IDX'): I += map(int, l.split()[1:])
    return L, V, I


def drop(P, T, boxes):
    """прибирає зв'язні частини, що цілком лежать в одній із коробок"""
    par = {}; key = [tuple(p) for p in P.round(3)]

    def fd(a):
        while par.setdefault(a, a) != a: par[a] = par[par[a]]; a = par[a]
        return a
    for t in T: a, b, c = (fd(key[i]) for i in t); par[a] = b; par[fd(b)] = fd(c)
    G = collections.defaultdict(list)
    for k, t in enumerate(T): G[fd(key[t[0]])].append(k)
    bad = set()
    for g in G.values():
        q = P[T[g].ravel()]; lo, hi = q.min(0), q.max(0)
        if any((lo >= b[0]).all() and (hi <= b[1]).all() for b in boxes): bad.update(g)
    return T[[k for k in range(len(T)) if k not in bad]], len(bad)


def ray(P, T, x, z):
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; d = (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2]) - (c[:, 0] - a[:, 0]) * (b[:, 2] - a[:, 2]); d = np.where(abs(d) < 1e-12, 1e-12, d)
    u = ((x - a[:, 0]) * (c[:, 2] - a[:, 2]) - (c[:, 0] - a[:, 0]) * (z - a[:, 2])) / d; v = ((b[:, 0] - a[:, 0]) * (z - a[:, 2]) - (x - a[:, 0]) * (b[:, 2] - a[:, 2])) / d; k = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6); return float((a[k, 1] + u[k] * (b[k, 1] - a[k, 1]) + v[k] * (c[k, 1] - a[k, 1])).max())


def pipe(m, a, b, r, uvf, n, caps=True):
    d = b - a; L = np.linalg.norm(d); Z.revolve(m, [(r, 0), (r, L)], tuple(a), tuple(d / L), uvf, n, caps=False, face='out')


SLOT = [.0693 * k for k in range(-4, 5)]
BLIND = [s * .0693 * k for s in (-1, 1) for k in (5.05, 6.05)]


def build(hi, face, paint, black, orange, white):
    m = Z.Mesh(); Z.LOW = not hi; F = lambda q: (lambda p, n, c: q); yp = 2.613; x1, z0, z1 = .592, 1.008, 1.606          # панель закриває отвір старої решітки
    h = .0225; xs = {0., .30, .3155, .385, .445, .47, .50, .53, .545, .552, .560, .568, .577, .585, x1} | {c + d for c in SLOT if c >= 0 for d in (-h - .010, -h - .004, -h, -h + .006, -h + .014, 0, h - .014, h - .006, h, h + .004, h + .010)} | {c + d for c in BLIND if c > 0 for d in (-.022, -.014, -.007, 0, .007, .014, .022)}
    xs = sorted(x for x in xs if x >= 0) if hi else [0, .32, .54, x1]; xs = [-x for x in xs[:0:-1]] + xs
    zs = [z0, 1.030, 1.075, 1.092, 1.100, 1.108, 1.116, 1.124, 1.135, 1.165, 1.176, 1.183, 1.189, 1.197, 1.206, 1.225, 1.30, 1.40, 1.48, 1.546, 1.565, 1.574, 1.582, 1.588, 1.595, z1] if hi else [z0, 1.10, 1.18, 1.59, z1]
    G, D = [], []
    for z in zs:
        r, d = [], []
        for x in xs:
            y = yp
            if hi:
                q = float(box_sd(x, z, -.557, .557, 1.108, 1.80, .06)); y += .012 * smooth((.006 - q) / .016) + .005 * math.exp(-((q + .012) / .008) ** 2)                      # кришка з валиком по краю
                y -= .007 * sum(smooth((.021 - float(box_sd(x, z, c - .004, c + .004, 1.20, 1.570, .004))) / .018) for c in BLIND) - .005 * smooth((.012 - min(abs(abs(x) - c - .0347) for c in (0, .0693, .1386, .2079, .2772))) / .012) * smooth((1.60 - z) / .02) * smooth((z - 1.17) / .02) * (abs(x) < .33)
            r.append((x, y, z)); d.append(min(float(box_sd(x, z, c - h, c + h, 1.183, 1.588, .021)) for c in SLOT))
        G.append(r); D.append(d)
    surf(m, G, paint, lambda p: (0, 1, 0), np.array(D) if hi else None, (.022, paint) if hi else None)
    e = [(-x1, z0), (x1, z0), (x1, z1), (-x1, z1)]
    for a, b in zip(e, e[1:] + e[:1]): surf(m, [[(a[0], y, a[1]), (b[0], y, b[1])] for y in (yp, yp - .02)], paint, lambda p: (p[0] * .5, 0, (p[2] - 1.3)))
    if not hi:
        for c in SLOT[::2]: surf(m, [[(x, yp + .003, z) for x in (c - .03, c + .03)] for z in (1.183, 1.588)], black, lambda p: (0, 1, 0))
    else:                                                                                   # масляний радіатор і рамка за прорізами
        surf(m, [[(x, 2.50, z) for x in (-.40, .40)] for z in (1.05, 1.60)], black, lambda p: (0, 1, 0)); [surf(m, [[(s * .40, y, z) for y in (2.50, 2.60)] for z in (1.05, 1.60)], black, lambda p, s=s: (-s, 0, 0)) for s in (-1, 1)]; [surf(m, [[(x, y, z) for y in (2.50, 2.60)] for x in (-.40, .40)], black, lambda p, v=v: (0, 0, v)) for z, v in ((1.05, 1), (1.60, -1))]
        for k in range(5): z = 1.23 + k * .035; pipe(m, np.array((-.33, 2.535, z)), np.array((.33, 2.535, z)), .009, paint, 6)
        for s in (-1, 1):
            for a, b in (((.837, 1.03), (.837, 1.60)), ((.590, 1.326), (.837, 1.326))): pipe(m, *[np.array((s * q[0], face(s * q[0], q[1]) - .001, q[1])) for q in (a, b)], .0035, black, 4)
            for z in (1.080, 1.128, 1.215, 1.263):                                          # видавлені зиґи на заокругленні
                R = [np.array((s * x, face(s * x, z) - .004, z)) for x in (.862, .88, .90, .92, .94, .958, .972)]; [pipe(m, a, b, .011, paint, 8, caps=False) for a, b in zip(R, R[1:])]; [Z.revolve(m, [(.011, 0), (.007, .006), (0, .008)], tuple(q), tuple(v), paint, 8, caps=False, face='out') for q, v in ((R[0], (-s, 0, 0)), (R[-1], (s * .5, -.8, 0)))]
            for x, z in ((.80, 1.30), (.80, 1.05), (.62, 1.05), (.875, 1.58), (.875, 1.03), (.30, 1.055), (-.0, 1.055)): Z.revolve(m, [(.009, -.002), (.008, .004), (0, .006)], (s * x, max(face(s * x, z), yp if abs(x) < .59 else 0), z), (0, 1, 0), paint, 8, caps=False, face='out')
    for s in (-1, 1):                                                                       # підфарник-поворотник: гумове кільце, верх помаранчевий, низ прозорий
        x, z = s * .752, 1.432; y = 2.606; n = 32 if hi else 8; Z.revolve(m, [(.056, -.01), (.056, .022), (.050, .030), (.045, .026)], (x, y, z), (0, 1, 0), black, n, caps=False)
        Z.revolve(m, [(.046, .024), (.043, .040), (.030, .052), (0, .056)], (x, y, z), (0, 1, 0), lambda p, n_, c, z=z: orange if c[2] > z else white, n, caps=False)
        if hi: Z.revolve(m, [(.1165, -.004), (.1165, .040), (.109, .052), (.101, .046)], (s * .70, 2.612, 1.197), (0, 1, 0), black, 36, caps=False)                            # чорний обідок фари
    Z.LOW = False; return m


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else '..'
    for f in sorted(glob.glob(os.path.join(out, 'objects/vehicles/gaz66_*.obj')) + glob.glob(os.path.join(out, 'objects/vehicles/mz66_*.obj'))):
        L, V, I = load(f); n = os.path.basename(f)[:-4]
        if MARK in L: print(n, 'уже зроблено'); continue
        A = np.array(V); P = np.c_[A[:, 0], -A[:, 2], A[:, 1]]; I = np.array(I); dy = ray(P, I[:60000].reshape(-1, 3), .64, 1.50) - 2.610; P[:, 1] -= dy; idx = []; sets = []; first = True; new = []
        uvat = lambda *q: tuple(A[np.linalg.norm(P - np.array(q), axis=1).argmin(), 6:8]); orange, white = uvat(.752, 2.70, 1.432), uvat(.70, 2.72, 1.197)
        black = PAL[n.rsplit('_', 1)[0]][1]; u0, v0, du, dv = PAL[n.rsplit('_', 1)[0]][0]; paint = lambda p, q, c: (u0 + du * np.clip(p[0] / 1.96 + .5, 0, 1), v0 + dv * np.clip((p[2] - 1.0) / .62, 0, 1)); bl = lambda p, q, c: black
        for l in L:
            if not l.startswith('TRIS'): continue
            _, a, c = l.split(); T = I[int(a):int(a) + int(c)].reshape(-1, 3); near = int(c) > 60000; glass = int(c) < 3000
            if not glass:
                T, k = drop(P, T, [((-.605, 2.40, 1.0), (.605, 2.675, 1.585)), ((.67, 2.600, 1.335), (.86, 2.76, 1.53)), ((-.86, 2.600, 1.335), (-.67, 2.76, 1.53))]); m = build(near, lambda x, z, T=T: ray(P, T, x, z), paint, bl, orange, white); s = len(A) + len(new); print(n, 'прибрано', k, 'додано', len(m.tris))
                for t in m.tris:
                    q = [np.asarray(x[0], float) for x in t]; w = np.cross(q[1] - q[0], q[2] - q[0]); t = t if np.dot(w, sum(np.asarray(x[1], float) for x in t)) < 0 else (t[0], t[2], t[1])      # обхід за годинниковою стрілкою
                    for p, nn, uv in t: nn = np.asarray(nn, float); nn = nn / (np.linalg.norm(nn) + 1e-12); new.append('VT\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.5f\t%.5f' % (p[0], p[2], -p[1] - dy, nn[0], nn[2], -nn[1], uv[0], uv[1]))
                T = np.r_[T, np.arange(s, s + 3 * len(m.tris)).reshape(-1, 3)]
            sets.append('TRIS\t%d\t%d' % (len(idx), T.size)); idx += T.ravel().tolist()
        o = []; it = iter(sets); done = False
        for l in L:
            if l.startswith('POINT_COUNTS'): o += [MARK, 'POINT_COUNTS\t%d\t0\t0\t%d' % (len(V) + len(new), len(idx))]
            elif l.startswith('IDX'):
                if not done: o += new; o += ['IDX10\t' + '\t'.join(map(str, idx[k:k + 10])) for k in range(0, len(idx) // 10 * 10, 10)] + ['IDX\t%d' % k for k in idx[len(idx) // 10 * 10:]]; done = True
            elif l.startswith('TRIS'): o.append(next(it))
            else: o.append(l)
        open(f, 'w', encoding='utf8', newline='\n').write('\n'.join(o))


#        чиста ділянка фарби в атласі (u, v, ширина, висота) і чорна точка
PAL = {'gaz66_kung': ((.1875, .4102, .1016, .0352), (.74414, .31055)), 'gaz66_truck': ((0.2969, 0.4688, 0.0352, 0.1016), (.66992, .11133)),
       'gaz66_tent': ((.4375, .5859, .0352, .1016), (.68945, .33789)), 'mz66': ((0.2734, 0.4297, 0.0352, 0.1016), (.07618, .68164))}
if __name__ == '__main__': main()
