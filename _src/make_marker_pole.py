"""apron/marker_pole_striped: круглий стовбур замість 12-гранного й шов смуг без змазаної грані; консоль угорі лишається з моделі 1.0.0.

Призначення й джерело моделі невідомі, тому нових деталей немає. Запуск: python make_marker_pole.py [тека виводу]; повторний запуск нічого не міняє."""
import math
import os

import numpy as np

from library_paths import SRC, object_path

N, R, H, U0, U1, V0, V1 = 32, .08, 1.5, .8751, .9374, .3750, .6250
L = open(os.path.join(SRC, '..', 'objects', 'apron', 'marker_pole_striped.obj'), encoding='utf-8').read().split('\n')
V = np.array([l.split()[1:9] for l in L if l.startswith('VT')], float); I = [int(a) for l in L if l.startswith('IDX') for a in l.split()[1:]]; T = V[I].reshape(-1, 3, 8)
arm = T[~((np.hypot(T[..., 0], T[..., 2]) > R - .002) | (np.hypot(T[..., 0], T[..., 2]) < .001)).all(1) | (T[..., 1] > H + .01).any(1)]; new = []
for k in range(N):
    a, b = (2 * math.pi * (k + i) / N for i in (0, 1)); va, vb = (V0 + (V1 - V0) * (k + i) / N for i in (0, 1)); p = lambda t, y, v: (R * math.cos(t), y, -R * math.sin(t), math.cos(t), 0, -math.sin(t), U0 if y == 0 else U1, v); c = lambda t: (R * math.cos(t), H, -R * math.sin(t), 0, 1, 0, .9356, .5)
    new += [[p(b, H, vb), p(b, 0, vb), p(a, 0, va)], [p(a, H, va), p(b, H, vb), p(a, 0, va)], [c(b), c(a), (0, H, 0, 0, 1, 0, .9356, .5)]]
Q = np.concatenate([np.array(new, float), arm]).reshape(-1, 8); n = len(Q); head = [l for l in L if l and l.split()[0] not in ('VT', 'IDX', 'IDX10', 'POINT_COUNTS', 'TRIS', 'ATTR_no_blend') and l[0] != '#']
open(object_path('apron/marker_pole_striped.obj'), 'w', encoding='utf-8', newline='\n').write('\n'.join(head[:3] + [''] + head[3:] + ['POINT_COUNTS\t%d\t0\t0\t%d' % (n, n)] + ['VT\t' + '\t'.join('%.4f' % q for q in v) for v in Q] + ['IDX\t%d' % i for i in range(n)] + ['ATTR_no_blend\t0.5', 'TRIS\t0 %d' % n, '']))
print('marker_pole_striped', n // 3, 'консоль', len(arm))
