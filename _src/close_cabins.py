"""Вивороти граней, видні крізь скло салону: під панеллю приладів і за сидіннями X-Plane їх не малює, і видно тло рваними трикутниками. close_holes.py таких не бачить: небо звідти майже закрите.

blender -b --factory-startup -P close_cabins.py -- [--check] об'єкт.obj ...
Промені йдуть з очей глядача довкола машини (28 місць, 3-6 м, висота 1,2-2,6 м) у вікна (набори ATTR_blend) і в саму машину (решітки, щілини, арки); перша непрозора грань, до якої промінь прийшов зі спини, дістає зворотний бік разом із сусідами по поверхні: у порожнині темний, на окремому листі з тією самою фактурою. Проходів до восьми: за закритим шаром видно наступний. Після close_holes.py. Повторний запуск нічого не додає."""
import collections
import math
import os
import sys

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.argv, ARGS = ['close_holes.py', '--'], sys.argv[sys.argv.index('--') + 1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from close_holes import dark


def read(f):
    L = open(f, encoding='utf-8').read().replace('\r\n', '\n').split('\n'); V = np.array([l.split()[1:9] for l in L if l.startswith('VT')], float); I = [int(x) for l in L if l.startswith('IDX') for x in l.split()[1:]]; lod = 0; bl = False; O, G, last = [], [], None; tex = None
    for i, l in enumerate(L):
        if l.startswith('ATTR_LOD'): lod += 1
        elif l.startswith('ATTR_blend'): bl = True
        elif l.startswith('ATTR_no_blend'): bl = False
        elif l.startswith('TEXTURE') and len(l.split()) > 1 and tex is None: tex = os.path.join(os.path.dirname(f), l.split()[1])
        elif l.startswith('TRIS') and lod <= 1: a, n = map(int, l.split()[1:3]); (G if bl else O).extend(range(a, a + n, 3)); last = last if bl or last else i
    return L, V, I, np.array(O, int), np.array(G, int), last, tex


def seen(V, I, O, G, seed=0):
    J = np.array(I); T = J[O[:, None] + np.arange(3)]; P = V[T][:, :, :3]; N = -np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); S = np.linalg.norm(N, axis=1); N /= S[:, None] + 1e-15; bv = BVHTree.FromPolygons([Vector(p) for p in P.reshape(-1, 3)], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(P))])
    Q = V[J[G[:, None] + np.arange(3)]][:, :, :3]; A = np.linalg.norm(np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]), axis=1); Q = Q[(A > 2e-4) & (Q[:, :, 1].min(1) > .6)]; A = np.linalg.norm(np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]), axis=1); rng = np.random.default_rng(3 + seed); hits = collections.Counter()
    lo, hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0); c = (lo + hi) / 2; W = 9000; Y = P[S > 2e-5]; B = S[S > 2e-5]
    for k in range(28):
        a = 2 * math.pi * k / 14 + .1 + seed * .13; r = (3, 6)[k // 14]; e = np.array([c[0] + math.sin(a) * (r + hi[0]), (1.7, 2.6, 1.2)[(k + seed) % 3], c[2] + math.cos(a) * (r + hi[2] - c[2])]); X = []
        for q, w in ((Q, A), (Y, B)):
            if len(q): t = rng.choice(len(q), W, p=w / w.sum()); u = rng.random((W, 2)); u[u.sum(1) > 1] = 1 - u[u.sum(1) > 1]; X.append(q[t, 0] + u[:, :1] * (q[t, 1] - q[t, 0]) + u[:, 1:] * (q[t, 2] - q[t, 0]))
        d = np.concatenate(X) - e; d /= np.linalg.norm(d, axis=1)[:, None]; o = Vector(e); h = [bv.ray_cast(o, q, 40)[2] for q in d.tolist()]; h = np.array([-1 if q is None else q for q in h]); k_ = h >= 0; h, d = h[k_], d[k_]; hits.update(h[(N[h] * d).sum(1) > .02].tolist())
    if not hits: return [], T, P, N, S
    K = [[tuple(x) for x in q] for q in np.round(P * 5000).astype(int).tolist()]; at = collections.defaultdict(list); have = {tuple(sorted(q)): [] for q in K}
    for i, q in enumerate(K): have[tuple(sorted(q))].append(i); [at[x].append(i) for x in q]
    out = set(hits)
    for _ in range(2): out.update([j for i in out for x in K[i] for j in at[x] if N[j] @ N[i] > .5])
    out = [i for i in sorted(out) if S[i] > 1e-7 and not any(N[j] @ N[i] < -.9 for j in have[tuple(sorted(K[i]))])]; D = rng.normal(size=(40, 3)); D /= np.linalg.norm(D, axis=1)[:, None]; res = []
    for i in out:
        c = P[i].mean(0) - N[i] * .002; h = [bv.ray_cast(Vector(c), Vector(d if d @ N[i] < 0 else -d), 4)[0] is not None for d in D]; res.append((i, np.mean(h) > .55))      # (грань, чи в порожнині)
    return res, T, P, N, S


def close(f, L, V, I, last, tex, bad, T):
    uv = dark(os.path.abspath(tex)); new = []; J = list(I)
    for i, hollow in bad:
        for q in T[i][::-1]: r = V[q]; J.append(len(V) + len(new)); new.append('VT\t' + '\t'.join(['%.4f' % (x + 0.) for x in (*r[:3], *-r[3:6])] + ['%.5f' % x for x in (uv if hollow and uv else r[6:8])]))
    o = []; put = False; lv = max(k for k, l in enumerate(L) if l.startswith('VT'))
    for k, l in enumerate(L):
        if l.startswith('POINT_COUNTS'): w = l.split(); w[1], w[4] = str(len(V) + len(new)), str(len(J)); l = '\t'.join(w)
        if l.startswith('IDX'):
            if not put: o += ['IDX10\t' + '\t'.join(map(str, J[q:q + 10])) for q in range(0, len(J) // 10 * 10, 10)] + ['IDX\t%d' % q for q in J[len(J) // 10 * 10:]]; put = True
            continue
        o.append(l)
        if k == lv: o += new
        if k == last: o.append('TRIS\t%d\t%d' % (len(I), 3 * len(bad)))
    open(f, 'w', encoding='utf-8', newline='\n').write('\n'.join(o))


def shape(f):
    return [' '.join(l.split()) for l in open(f, encoding='utf-8') if l.strip() and not l.startswith(('TEXTURE', '#'))]


def recolour(src, f, n0, uv0):
    """та сама сітка в іншому кольорі: готовий src з текстурами f; темні клаптики переносяться на темне місце своєї текстури"""
    own = iter([l for l in open(f, encoding='utf-8').read().replace('\r\n', '\n').split('\n') if l.startswith('TEXTURE')]); L = open(src, encoding='utf-8').read().split('\n'); tex = read(f)[6]; uv = dark(os.path.abspath(tex)) or uv0; n = 0
    for i, l in enumerate(L):
        if l.startswith('TEXTURE'): L[i] = next(own)
        elif l.startswith('VT'):
            n += 1; w = l.split()
            if n > n0 and uv0 and w[7:9] == ['%.5f' % x for x in uv0]: L[i] = '\t'.join(w[:7] + ['%.5f' % x for x in uv])
    open(f, 'w', encoding='utf-8', newline='\n').write('\n'.join(L))


if __name__ == '__main__':
    groups = []
    for f in [x for x in ARGS if x[0] != '-']:
        k = shape(f); g = next((g for g in groups if g[0] == k), None)
        if g: g[1].append(f)
        else: groups.append((k, [f]))
    for _, (f, *rest) in groups:
        n0 = len(read(f)[1]); uv0 = dark(os.path.abspath(read(f)[6]))
        tot = area = 0
        for _ in range(8):
            L, V, I, O, G, last, tex = read(f); bad, T, P, N, S = seen(V, I, O, G, _); tot += len(bad); area += sum(S[i] for i, _k in bad) / 2
            if len(bad) and '--check' not in ARGS: close(f, L, V, I, last, tex, bad, T)
            if len(bad) < 15 or '--check' in ARGS: break
        if tot and '--check' not in ARGS: [recolour(f, q, n0, uv0) for q in rest]
        print('CAB', os.path.basename(f), 'граней %d, %.3f м2, проходів %d, лишилося %d' % (tot, area, _ + 1, len(bad)), 'і ще', len(rest), flush=True)
