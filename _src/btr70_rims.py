"""Обід коліс БТР-70: в основі між диском (r 0,31 м) і бортом шини (r 0,33 м) нічого немає, і крізь щілину видно землю.

blender -b --factory-startup -P btr70_rims.py -- btr70_khaki.obj: у кожному з восьми коліс дві кільцеві полиці обода (r 0,27-0,37 м) за диском і з боку корпусу, обидва боки. Після make_guard.py; повторний запуск нічого не додає (позначка в коментарі)."""
import math
import os
import sys

import numpy as np

sys.argv, ARGS = ['x', '--'], sys.argv[sys.argv.index('--') + 1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from close_cabins import dark, read

MARK = '# btr70_rims'; N = 40; M0 = 1.19                                             # середина лівої шини, від неї відміряно диск
f = ARGS[0]; L, V, I, O, G, last, tex = read(f); J = list(I); new = []; uv = dark(os.path.abspath(tex)); assert uv
if MARK in L: print('RIM вже є'); sys.exit()
P = V[np.array(I)[O[:, None] + np.arange(3)]].reshape(-1, 8)[:, :3]
for side in (-1, 1):
    low = P[(P[:, 1] < .10) & (P[:, 0] * side > .3)][:, 0] * side; mid = (low.min() + low.max()) / 2; print('RIM шина', side, low.min().round(3), low.max().round(3))
    for z0 in (-2.04, -.744, .939, 2.235):
        q = P[(np.abs(P[:, 0] * side - mid + (M0 - 1.14)) < .03) & (np.hypot(P[:, 1] - .56, P[:, 2] - z0) < .40)]; r = lambda c: np.hypot(q[:, 1] - c[0], q[:, 2] - c[1]).max()
        c = (q[:, 1:].min(0) + q[:, 1:].max(0)) / 2; print('RIM', side, c.round(3), 'диск r %.3f' % r(c), len(q))
        for x in (mid + 1.25 - M0, mid + 1.05 - M0):
            for k in range(N):
                for s in (1, -1):
                    a, b = (2 * math.pi * (k + d) / N for d in (0, 1)); v = [(R * math.cos(t), R * math.sin(t)) for R, t in ((.27, a), (.37, a), (.37, b), (.27, b))]; i = len(V) + len(new); new += ['VT\t%.4f\t%.4f\t%.4f\t%d\t0\t0\t%.5f\t%.5f' % (x * side, c[0] + y, c[1] + z, s, *uv) for y, z in v]
                    J += [i + d for d in ((0, 1, 2, 0, 2, 3) if s < 0 else (0, 2, 1, 0, 3, 2))]
o = []; put = False; lv = max(k for k, l in enumerate(L) if l.startswith('VT'))
for k, l in enumerate(L):
    if l.startswith('POINT_COUNTS'): w = l.split(); w[1], w[4] = str(len(V) + len(new)), str(len(J)); l = '\t'.join(w)
    if l.startswith('IDX'):
        if not put: o += ['IDX10\t' + '\t'.join(map(str, J[q:q + 10])) for q in range(0, len(J) // 10 * 10, 10)] + ['IDX\t%d' % q for q in J[len(J) // 10 * 10:]]; put = True
        continue
    o.append(l)
    if k == lv: o += new
    if k == last: o += [MARK, 'TRIS\t%d\t%d' % (len(I), len(J) - len(I))]
open(f, 'w', encoding='utf-8', newline='\n').write('\n'.join(o))
