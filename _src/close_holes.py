"""Дірки в моделях: грань, яку глядач бачить зі спини, X-Plane не малює, і крізь сопло, забірник чи відкритий торець видно небо.
Скрипт знаходить такі грані в першому LOD і додає їм зворотний бік: у порожнинах темний, на окремих листах - з тією самою текстурою.

Запуск: blender -b --factory-startup -P close_holes.py -- [--fix] об'єкт.obj ...
Без --fix лише звіт: файл, скільки граней видно зі спини, їхня площа (м2), найбільші місця (x праворуч, y ніс, z вгору).
Запускати після кожного генератора літака; повторний запуск нічого не додає. Об'єкти з анімацією пропускає."""
import collections
import math
import os
import re
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

FAR, SEE = 200., 3.                                                                      # м: довжина променя; з такої відстані має бути видно
g = (1 + 5 ** .5) / 2; k = np.arange(96) + .5; a = np.arccos(1 - 2 * k / 96); D = np.stack([np.cos(2 * math.pi * k / g) * np.sin(a), np.sin(2 * math.pi * k / g) * np.sin(a), np.cos(a)], 1)


def dark(path):
    """UV темного непрозорого клаптика текстури"""
    im = bpy.data.images.load(path); w, h = im.size; p = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(p); p = p.reshape(h, w, 4); s = max(8, w // 128); H, V = h // s, w // s; q = p[:H * s, :V * s].reshape(H, s, V, s, 4)
    lum = q[..., :3].max((1, 3, 4)) + (q[..., 3].min((1, 3)) < .99) * 9; bpy.data.images.remove(im); i, j = np.unravel_index(lum.argmin(), lum.shape); return ((j + .5) * s / w, (i + .5) * s / h) if lum[i, j] < .30 else None


def work(path, fix):
    L = open(path, newline='').read(); nl = '\r\n' if '\r\n' in L else '\n'; L = L.split(nl); V, I, T, lod, blend = [], [], [], 0, False; last_vt = last_idx = cnt = tex = None
    for n, l in enumerate(L):
        p = l.split()
        if not p: continue
        if p[0] == 'VT': V.append(p[1:9]); last_vt = n
        elif p[0] in ('IDX', 'IDX10'): I += map(int, p[1:]); last_idx = n
        elif p[0] == 'POINT_COUNTS': cnt = n
        elif p[0] == 'TEXTURE' and len(p) > 1: tex = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), l.split(None, 1)[1].strip()))
        elif p[0].startswith('ANIM'): print('HOLE пропущено (анімація)', os.path.basename(path)); return
        elif p[0] == 'ATTR_LOD': lod += 1
        elif p[0] == 'ATTR_blend': blend = True
        elif p[0].startswith('ATTR_no_blend'): blend = False
        elif p[0] == 'TRIS' and lod <= 1 and not blend: T.append((n, int(p[1]), int(p[2])))
    if not T: return
    X = np.array(V, float); I = np.array(I); P = np.stack([X[:, 0], -X[:, 2], X[:, 1]], 1); F = np.concatenate([I[a:a + c].reshape(-1, 3) for _, a, c in T]); src = np.repeat([n for n, _, _ in T], [c // 3 for _, _, c in T])
    A = P[F]; N = np.cross(A[:, 2] - A[:, 0], A[:, 1] - A[:, 0]); S = np.linalg.norm(N, axis=1) / 2; N /= np.maximum(2 * S[:, None], 1e-12); C = A.mean(1); t = BVHTree.FromPolygons(P.tolist(), F.tolist(), epsilon=0); out = []
    for i in np.nonzero(S > 2e-5)[0]:
        n, c = N[i], C[i]; o = Vector(c - n * .002); see = near = tot = 0
        for d in D[D @ n < -.12]:
            tot += 1; hit = t.ray_cast(o, Vector(d), FAR)[0]
            if hit is None: see += c[2] + d[2] * SEE > .3
            elif (hit - o).length < 4: near += 1
        if see >= 2 and not any(N[q] @ n < -.7 for _, _, q, _ in t.find_nearest_range(Vector(c), .004)): out.append((i, near / tot > .55))
    if not out: print('HOLE      0 %s' % os.path.basename(path), flush=True); return
    J = np.array([i for i, _ in out]); K = collections.Counter()
    for i in J: K[tuple(np.round(C[i]).astype(int))] += S[i]
    print('HOLE %6d %7.2f м2 %s %s' % (len(J), S[J].sum(), os.path.basename(path), ' '.join('(%d %d %d) %.2f' % (*q, s) for q, s in K.most_common(4))), flush=True)
    if not fix: return
    uv = dark(tex) if tex and os.path.exists(tex) else None; vt, idx, ins = [], [], collections.defaultdict(list); f = lambda v: ('%.4f' % v).rstrip('0').rstrip('.') or '0'
    for i, hollow in out:
        for q in F[i][::-1]:
            r = V[q]; m = [f(-float(v)) for v in r[3:6]]; ins[src[i]].append(len(V) + len(vt)); vt.append('VT\t' + '\t'.join(r[:3] + m + ([f(uv[0]), f(uv[1])] if hollow and uv else r[6:8])))
    new, base = {}, len(I)
    for n, q in sorted(ins.items()): new[n] = 'TRIS\t%d %d' % (base + len(idx), len(q)); idx += q
    c = L[cnt].split(); c[1] = str(len(V) + len(vt)); c[4] = str(base + len(idx)); R = []
    for n, l in enumerate(L):
        R.append(' '.join(c) if n == cnt else l)
        if n in new: R.append(re.match(r'\s*', l)[0] + new[n])
        if n == last_vt: R += vt
        if n == last_idx: R += ['IDX\t%d' % q for q in idx]
    open(path, 'w', newline='').write(nl.join(R))


a = sys.argv[sys.argv.index('--') + 1:]
for q in a:
    if q != '--fix': work(q, '--fix' in a)
