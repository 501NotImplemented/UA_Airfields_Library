"""Мі-2 під чохлом: чохли на кінцях трьох лопатей і швартові мотузки до шасі.

Дописує деталі в ближній LOD objects/aircraft/mi2_canvas_cover.obj (копія моделі Цунева; вихідного Blender-файлу немає). Другий запуск нічого не змінює.
Осі - як в OBJ: x праворуч, y вгору, z назад. Запуск: python make_mi2_ties.py <корінь бібліотеки>"""
import math
import sys

import numpy as np

p = sys.argv[1] + '/objects/aircraft/mi2_canvas_cover.obj'; raw = open(p, encoding='utf-8', newline='').read(); nl = '\r\n' if '\r\n' in raw else '\n'; MARK = '# mi2_ties'
if MARK in raw: sys.exit('стяжки вже є')
V = []; I = []; up = np.array((0, 1., 0)); rng = np.random.default_rng(2)


def tube(P, A, uv, n=12):
    """труба: центри P, пари півосей A = (вектор, вектор)"""
    P = [np.asarray(q, float) for q in P]; b = len(V); k = np.linspace(0, 2 * math.pi, n + 1)
    for i, (c, (e, f)) in enumerate(zip(P, A)):
        e, f = np.asarray(e, float), np.asarray(f, float); a, d = np.linalg.norm(e), np.linalg.norm(f)
        for j, t in enumerate(k): N = e / a ** 2 * math.cos(t) + f / d ** 2 * math.sin(t); V.append((*(c + e * math.cos(t) + f * math.sin(t)), *(N / np.linalg.norm(N)), *uv(i / (len(P) - 1), j / n)))
    for i in range(len(P) - 1):
        for j in range(n):
            q = [b + i * (n + 1) + j, b + (i + 1) * (n + 1) + j, b + (i + 1) * (n + 1) + j + 1, b + i * (n + 1) + j + 1]
            for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                a = np.array([V[x] for x in t]); g = -np.cross(a[1, :3] - a[0, :3], a[2, :3] - a[0, :3])
                if np.linalg.norm(g) > 1e-9: I.extend(t if g @ a[:, 3:6].sum(0) > 0 else t[::-1])


canvas = lambda t, s: (.395 + .07 * t, .56 + .06 * abs(2 * s - 1)); cord = lambda t, s: (.43, .59)
# кінці лопатей: середина хорди на радіусі 4.03 і 8.21 м, точка на шасі, хорда (лопать закручена)
for a, b, hook, w in (((-3.47, 3.46, 2.07), (-7.09, 3.205, 4.165), (-.70, .66, .80), (-.14, .04, -.19)), ((-.055, 3.46, -4.04), (-.055, 3.205, -8.22), (0, .56, -2.1), (.23, .04, -.02)), ((3.525, 3.46, 1.965), (7.15, 3.205, 4.065), (.60, .57, .80), (-.10, .04, .21))):
    a, b = np.array(a), np.array(b); d = (b - a) / np.linalg.norm(b - a); w = np.array(w); w -= d * (w @ d); w /= np.linalg.norm(w); h = np.cross(d, w); h *= np.sign(h[1]); L = np.linalg.norm(b - a); C = []; A = []
    for t, x, y in ((-1.30, .128, .016), (-1.27, .150, .034), (-1.18, .140, .022), (-1.10, .152, .040), (-.75, .158, .044), (-.40, .154, .036), (-.05, .160, .046), (.18, .156, .040), (.245, .13, .026), (.265, .01, .004)):
        C.append(b + d * t + h * .010); r = 1 + rng.uniform(-.06, .06); A.append((w * x, h * (y + (.020 if t < .25 else .006)) * r))
    tube(C, A, canvas, 16)
    for t in (-1.18, -.40): s = [b + d * (t + q) for q in (-.010, .010)]; tube(s, [(w * .156, h * .056)] * 2, cord, 16)                             # перев'язка
    s = b + d * -.40 - h * .046; hook = np.array(hook); P = [s + (hook - s) * t - up * .9 * t * (1 - t) * .55 for t in np.linspace(0, 1, 17)]; t_ = hook - s; e = np.cross(t_, up); e /= np.linalg.norm(e); f = np.cross(t_, e); f /= np.linalg.norm(f)
    tube(P, [(e * .008, f * .008)] * len(P), cord, 6)
L_ = raw.split(nl); nv = sum(l.startswith('VT') for l in L_); ni = sum(len(l.split()) - 1 for l in L_ if l.startswith('IDX'))
i = max(k for k, l in enumerate(L_) if l.startswith('VT')); L_[i + 1:i + 1] = ['VT\t' + '\t'.join('%.5g' % x for x in v) for v in V]
i = max(k for k, l in enumerate(L_) if l.startswith('IDX')); L_[i + 1:i + 1] = ['IDX\t%d' % (k + nv) for k in I]
i = [k for k, l in enumerate(L_) if 'ATTR_LOD' in l][1]; L_.insert(i, '\tTRIS\t%d %d' % (ni, len(I)))
i = next(k for k, l in enumerate(L_) if l.startswith('POINT_COUNTS')); L_[i] = 'POINT_COUNTS\t%d\t0\t0\t%d' % (nv + len(V), ni + len(I)); L_.append(MARK + ' make_mi2_ties.py')
open(p, 'w', encoding='utf-8', newline='').write(nl.join(L_)); print('додано трикутників', len(I) // 3)
