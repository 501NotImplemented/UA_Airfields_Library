"""Круглі кришка бака й бокові повторювачі ГАЗ-66 замість восьмикутних із моделі-основи.

Після make_gaz66.py paint і gaz66_front.py: python gaz66_round.py [тека виводу]. Повторний запуск нічого не міняє. Місце, вісь і діаметр зняті з самих деталей моделі."""
import glob
import os
import sys

import numpy as np

import baked_glass as G
import make_skp11 as Z

MARK = '# gaz66_round'


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else '..'
    for f in sorted(glob.glob(os.path.join(out, 'objects/vehicles/gaz66_*.obj')) + glob.glob(os.path.join(out, 'objects/vehicles/mz66_*.obj'))):
        L, A, I, S = G.parse(f); name = os.path.basename(f)
        if MARK in L: print(name, 'уже зроблено'); continue
        P = np.c_[A[:, 0], -A[:, 2], A[:, 1]]; N = np.c_[A[:, 3], -A[:, 5], A[:, 4]]; a, n = S[0]; T = I[a:a + n].reshape(-1, 3); c = G.parts(P, T); cnt = np.bincount(c); drop = np.zeros(len(T), bool); m = Z.Mesh(); Z.LOW = False; done = []
        inside = lambda k, b: (lambda p: (np.abs(p[:, 0]) >= b[0]).all() and (np.abs(p[:, 0]) <= b[1]).all() and (p[:, 1:] >= (b[2], b[4])).all() and (p[:, 1:] <= (b[3], b[5])).all())(P[T[c == k].ravel()])
        small = [k for k in np.nonzero((cnt > 0) & (cnt < 200))[0]]; caps = [k for k in small if inside(k, (.86, 1.03, .60, .90, .855, 1.01))]; lamps = [k for k in small if inside(k, (.985, 1.04, 2.1, 2.42, 1.44, 1.55))]; sets = []
        for g, w in ((caps, 'кришка'), (lamps, 'повторювач')):
            for s in (-1, 1):
                q = [k for k in g if np.sign(P[T[c == k][0, 0], 0]) == s]
                if q: sets.append((np.isin(c, q), w, s))
        for sel, w, s in sets:
            t = T[sel]; p = P[t.ravel()]; mid = (p.min(0) + p.max(0)) / 2; g = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]) * -1; g = g[g[:, 0] * s > 0]; ax = g[np.linalg.norm(g, axis=1).argmax()] if w == 'кришка' else np.array((s, 0., 0.)); ax = ax / np.linalg.norm(ax); h = (p - mid) @ ax; rad = (p - mid) - h[:, None] * ax; r = min(np.linalg.norm(rad, axis=1).max(), .052); h0, h1 = h.min(), h.max(); near = h > h1 - .006; uv = tuple(A[t.ravel()][near][:, 6:8].mean(0)); b = min(.006, (h1 - h0) * .3)
            Z.revolve(m, [(r * .92, h0), (r * .92, h0 + (h1 - h0) * .45), (r, h0 + (h1 - h0) * .5), (r, h1 - b), (r - b, h1), (0, h1 + b * .3)], tuple(mid), tuple(ax), (lambda uv: lambda *_: uv)(uv), 28, caps=False, face='out'); drop |= sel; done.append(w)
        new = []; base = len(A)
        for t in m.tris:
            q = [np.asarray(x[0], float) for x in t]; w = np.cross(q[1] - q[0], q[2] - q[0]); t = t if w @ sum(np.asarray(x[1], float) for x in t) < 0 else (t[0], t[2], t[1])
            for p, u, uv in t: u = np.asarray(u, float); u = u / (np.linalg.norm(u) + 1e-12); new.append('VT\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.5f\t%.5f' % (p[0], p[2], -p[1], u[0], u[2], -u[1], uv[0], uv[1]))
        body = np.r_[T[~drop], np.arange(base, base + len(new)).reshape(-1, 3)]; ix = []; runs = []
        for j, (a, n) in enumerate(S): e = body.ravel() if j == 0 else I[a:a + n]; runs.append('TRIS\t%d\t%d' % (len(ix), len(e))); ix += e.tolist()
        o = []; it = iter(runs); put = False
        for l in L:
            if l.startswith('POINT_COUNTS'): o += [MARK, 'POINT_COUNTS\t%d\t0\t0\t%d' % (base + len(new), len(ix))]
            elif l.startswith('IDX'):
                if not put: o += new; o += ['IDX10\t' + '\t'.join(map(str, ix[k:k + 10])) for k in range(0, len(ix) // 10 * 10, 10)] + ['IDX\t%d' % k for k in ix[len(ix) // 10 * 10:]]; put = True
            elif l.startswith('TRIS'): o.append(next(it))
            else: o.append(l)
        open(f, 'w', encoding='utf8', newline='\n').write('\n'.join(o)); print(name, done, 'прибрано', int(drop.sum()), 'додано', len(m.tris))


if __name__ == '__main__': main()
