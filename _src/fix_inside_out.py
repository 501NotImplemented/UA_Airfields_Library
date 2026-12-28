"""Поодинокі вивернуті трикутники в першому LOD готових OBJ: сусід через спільне ребро дивиться в протилежний бік, а з відкритого простору видно саме виворіт (X-Plane його не малює, і в поверхні дірка).

blender -b --factory-startup -P fix_inside_out.py -- [--check] об'єкт.obj ...
Для моделей з основ (ГАЗ-66, ЗІЛ-157, ЗАЗ-968 ...), де ланцюжок від вихідної моделі повторити не можна; після їхніх генераторів, до close_holes.py. Місця вершин і фактура не міняються, лише порядок обходу й знак нормалей.
Грань, яку видно з обох боків (край тканини), дістає зворотний бік; грань, упритул під якою вже є друга обшивка, лишається. Повторний запуск нічого не міняє."""
import collections
import os
import sys

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

rng = np.random.default_rng(1); D = rng.normal(size=(400, 3)); D /= np.linalg.norm(D, axis=1)[:, None]


def read(f):
    """рядки, вершини, індекси й місця трикутників першого LOD у списку індексів"""
    L = open(f, encoding='utf-8').read().split('\n'); V = np.array([l.split()[1:9] for l in L if l.startswith('VT')], float); I = np.array([x for l in L if l.startswith('IDX') for x in l.split()[1:]], int); at = []; lod = 0
    for l in L:
        if l.startswith('ATTR_LOD'): lod += 1
        elif l.startswith('TRIS') and lod <= 1: a, n = map(int, l.split()[1:3]); at += range(a, a + n, 3)
    return L, V, I, np.array(sorted(set(at)))


def find(V, I, at):
    T = I[at[:, None] + np.arange(3)]; P = V[T][:, :, :3]; X = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); A = np.linalg.norm(X, axis=1); ok = A > 1e-7; at, P, A, X = at[ok], P[ok], A[ok], -X[ok] / A[ok, None]      # X - лицьовий бік
    K = [[tuple(x) for x in q] for q in np.round(P * 20000).astype(np.int64).tolist()]; E = collections.defaultdict(list); S = set(); out = []; both = []
    for t, q in enumerate(K):
        for i in range(3): E[q[i], q[(i + 1) % 3]].append(t)
    for e, ts in E.items():
        if len(ts) == 2 and e[::-1] not in E and X[ts[0]] @ X[ts[1]] < -.9 and set(K[ts[0]]) != set(K[ts[1]]): S |= set(ts)
    bv = BVHTree.FromPolygons([Vector(p) for p in P.reshape(-1, 3)], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(P))])
    for t in sorted(S):
        c, n = P[t].mean(0), X[t]; h = bv.ray_cast(Vector(c - n * 1e-5), Vector(-n), .004)
        if h[2] is not None and X[h[2]] @ -n > .7: continue
        see = [0, 0]; num = [0, 0]
        for d in D:
            s = d @ n
            if abs(s) >= .15: k = int(s < 0); num[k] += 1; see[k] += bv.ray_cast(Vector(c + n * (-1e-4 if k else 1e-4)), Vector(d), 60)[2] is None
        if see[1] <= .02 * num[1]: continue
        if see[0] * num[1] > .5 * see[1] * num[0]: both.append(at[t])
        else: out.append(at[t])
    return out, both


def flip(L, V, I, bad):
    new = []
    for a in bad:
        T = I[a:a + 3][::-1].copy(); P = V[T, :3]; n = -np.cross(P[1] - P[0], P[2] - P[0]); n /= np.linalg.norm(n)
        for i in range(3):
            q = V[T[i]].copy()
            if q[3:6] @ n >= 0: continue
            q[3:6] = -q[3:6]; new.append('VT\t' + '\t'.join(['%.4f' % (x + 0.) for x in q[:6]] + ['%.5f' % x for x in q[6:8]])); T[i] = len(V); V = np.r_[V, q[None]]
        I[a:a + 3] = T
    o = []; put = False
    for l in L:
        if l.startswith('POINT_COUNTS'): w = l.split(); w[1] = str(len(V)); l = '\t'.join(w)
        if l.startswith('IDX'):
            if not put: o += new + ['IDX10\t' + '\t'.join(map(str, I[k:k + 10])) for k in range(0, len(I) // 10 * 10, 10)] + ['IDX\t%d' % k for k in I[len(I) // 10 * 10:]]; put = True
            continue
        o.append(l)
    return o, V, I


def back(L, V, I, both):
    """зворотний бік граней окремим рядком TRIS одразу після їхньої групи"""
    new = []; J = I.tolist(); g = collections.defaultdict(list); o = []; put = False; lod = 0
    for a in both:
        t = []
        for i in I[a:a + 3][::-1]: q = V[i].copy(); q[3:6] = -q[3:6]; new.append('VT\t' + '\t'.join(['%.4f' % (x + 0.) for x in q[:6]] + ['%.5f' % x for x in q[6:8]])); t.append(len(V) + len(new) - 1)
        g[a] = t
    left = set(both)
    for l in L:
        if l.startswith('IDX'): continue
        o.append(l)
        if l.startswith('ATTR_LOD'): lod += 1
        if l.startswith('TRIS') and lod <= 1:
            a, n = map(int, l.split()[1:3]); h = sorted(x for x in left if a <= x < a + n); left -= set(h)
            if h: o.append('TRIS\t%d\t%d' % (len(J), 3 * len(h))); J += sum((g[x] for x in h), [])
    k = max(i for i, l in enumerate(o) if l.startswith('VT')) + 1; o[k:k] = new + ['IDX10\t' + '\t'.join(map(str, J[k:k + 10])) for k in range(0, len(J) // 10 * 10, 10)] + ['IDX\t%d' % k for k in J[len(J) // 10 * 10:]]
    for i, l in enumerate(o):
        if l.startswith('POINT_COUNTS'): w = l.split(); w[1], w[4] = str(len(V) + len(new)), str(len(J)); o[i] = '\t'.join(w)
    return o


if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:]; check = '--check' in a
    for f in [x for x in a if x[0] != '-']:
        L, V, I, at = read(f); tot = 0
        for _ in range(4):
            bad, both = find(V, I, at)
            if not bad: break
            tot += len(bad); L, V, I = flip(L, V, I, bad)
        if both: L = back(L, V, I, both)
        if (tot or both) and not check: open(f, 'w', encoding='utf-8', newline='\n').write('\n'.join(L))
        print('INSIDE', os.path.basename(f), 'вивернуто %d, лишилося %d, додано зворотних %d' % (tot, len(bad), len(both)))
