"""Вивернуті трикутники фар та інших тіл обертання, збудованих старим make_skp11.revolve (до 28.12.2026), у готових OBJ.

python fix_revolve_faces.py [--check] об'єкт.obj ...
Для моделей з основ (ГАЗ-51, УАЗ, автобуси ...), де повторювати весь ланцюжок від вихідної моделі не потрібно: місця вершин і фактура не міняються, лише
порядок обходу й знак нормалей. Беруться тільки зв'язні поверхні одного кольору (одна точка UV на всю деталь, як у Z.flat), де частина граней дивиться назад;
правильний бік - той, куди дивиться більшість площі. На фарі headlamps.lamp дає те саме, що перебудова виправленою функцією (--selftest)."""
import collections
import sys

import numpy as np


def orient(P, N, U):
    """P, N (n, 3, 3) у системі, де лице за нормаллю праворуч; U (n, 3, 2). Повертає маску граней, які треба вивернути, й номер поверхні"""
    X = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); A = np.linalg.norm(X, axis=1); K = np.round(P * 20000).astype(np.int64)
    flat = np.ptp(U, axis=1).max(1) < 1e-6; uk = np.round(U[:, 0] * 1e5).astype(np.int64); E = collections.defaultdict(list); flip = np.zeros(len(P), bool); comp = np.full(len(P), -1)
    for t in np.nonzero(flat & (A > 1e-9))[0]:
        q = [tuple(k) for k in K[t]]
        for i in range(3):
            a, b = q[i], q[(i + 1) % 3]
            if a != b: E[(tuple(uk[t]),) + ((a, b) if a < b else (b, a))].append((t, a < b))
    adj = collections.defaultdict(list)
    for v in E.values():
        if len(v) == 2: (a, s), (b, r) = v; adj[a].append((b, s == r)); adj[b].append((a, s == r))
    bad = 0
    for s in adj:
        if comp[s] >= 0: continue
        comp[s] = s; sg = {s: 1}; st = [s]; ok = True
        while st:
            t = st.pop()
            for u, rev in adj[t]:
                w = -sg[t] if rev else sg[t]
                if u in sg: ok &= sg[u] == w
                else: sg[u] = w; comp[u] = s; st.append(u)
        T = np.array(list(sg)); S = np.array([sg[t] for t in T])
        if (S == S[0]).all(): continue
        if not ok: bad += 1; continue                                                       # неорієнтовна зв'язка (дві деталі зі спільним ребром): не чіпати
        up = A[T][S > 0].sum() >= A[T][S < 0].sum(); flip[T[(S < 0) if up else (S > 0)]] = True
    return flip, comp, bad


def normals(P, N, flip, touched):
    """знак нормалей за новим боком грані; нульова нормаль на осі - нормаль грані"""
    N = N.copy(); X = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); X /= np.linalg.norm(X, axis=1)[:, None] + 1e-15; X[flip] *= -1
    for t in np.nonzero(touched)[0]:
        for i in range(3):
            if np.linalg.norm(N[t, i]) < .5: N[t, i] = X[t]
            elif N[t, i] @ X[t] < 0: N[t, i] = -N[t, i]
    return N


def repair(path, check):
    L = open(path, encoding='utf-8').read().split('\n'); vi = [i for i, l in enumerate(L) if l.startswith('VT')]; V = np.array([L[i].split()[1:9] for i in vi], float); I = np.array([x for l in L if l.startswith('IDX') for x in l.split()[1:]], int); tot = 0; bad = 0; new = []; done = {}; cut = set()
    for l in L:
        if not l.startswith('TRIS'): continue
        a, n = map(int, l.split()[1:3])
        if not n: continue
        T = I[a:a + n].reshape(-1, 3)[:, ::-1]; P, N, U = V[T][:, :, :3], V[T][:, :, 3:6], V[T][:, :, 6:8]; f, c, b = orient(P, N, U); bad += b
        z = (np.ptp(U, axis=1).max(1) < 1e-6) & (np.linalg.norm(N, axis=2) < .5).any(1)                # нульова нормаль на осі диска
        if not f.any(): continue
        tot += int(f.sum()); hit = np.isin(c, np.unique(c[f])) & (c >= 0) | z; M = normals(P, N, f, hit)
        for t in np.nonzero(hit)[0]:
            ids = []
            for i in range(3):
                if np.allclose(M[t, i], N[t, i], atol=1e-6): ids.append(int(T[t, i])); continue
                w = L[vi[T[t, i]]].split(); ids.append(len(V) + len(new)); new.append('\t'.join(w[:4] + ['%.4f' % (q + 0.) for q in M[t, i]] + w[7:9]))
            I[a + 3 * t:a + 3 * t + 3] = ids if f[t] else ids[::-1]
            if f[t]: done[a + 3 * t] = P[t], -np.cross(P[t][1] - P[t][0], P[t][2] - P[t][0])
    if done:                                                                                # латки close_holes.py на вивернутих гранях тепер зайві: те саме місце, той самий бік
        key = lambda Q: tuple(sorted(map(tuple, np.round(Q * 1e4).astype(int).tolist()))); at = collections.defaultdict(list); VV = np.r_[V, np.array([l.split()[1:9] for l in new], float)] if new else V
        for k, (Q, n) in done.items(): at[key(Q)].append((k, n))
        lod = 0; far = set(); rn = []
        for l in L:
            if l.startswith('ATTR_LOD'): lod += 1
            if l.startswith('TRIS'): a, n = map(int, l.split()[1:3]); rn += [(k, max(lod, 1)) for k in range(a, a + n, 3)]
        lo = dict(rn)
        for k, d in rn:
            if k in done: continue
            Q = VV[I[k:k + 3][::-1]][:, :3]; h = at.get(key(Q))
            if h and any(lo[q] == d and np.cross(Q[1] - Q[0], Q[2] - Q[0]) @ n > 0 for q, n in h): cut.add(k)
    if tot and not check:
        o = []; put = False; ix = []; st = {}
        for l in L:
            if l.startswith('TRIS'):
                a, n = map(int, l.split()[1:3])
                if (a, n) not in st: b = len(ix); [ix.extend(I[k:k + 3].tolist()) for k in range(a, a + n, 3) if k not in cut]; st[a, n] = b, len(ix) - b
        for l in L:
            if l.startswith('POINT_COUNTS'): w = l.split(); w[1] = str(len(V) + len(new)); w[4] = str(len(ix)); l = '\t'.join(w)
            if l.startswith('TRIS'):
                r = st[tuple(map(int, l.split()[1:3]))]
                if not r[1]: continue                                                       # група була лише з латок
                l = 'TRIS\t%d\t%d' % r
            if l.startswith('IDX'):
                if not put: o += new; o += ['IDX10\t' + '\t'.join(map(str, ix[k:k + 10])) for k in range(0, len(ix) // 10 * 10, 10)] + ['IDX\t%d' % k for k in ix[len(ix) // 10 * 10:]]; put = True
                continue
            o.append(l)
        open(path, 'w', encoding='utf-8', newline='\n').write('\n'.join(o))
    return tot, len(cut), bad


if __name__ == '__main__':
    for f in [a for a in sys.argv[1:] if a[0] != '-']: print(f, 'вивернути %d, прибрати латок %d, пропущено поверхонь %d' % repair(f, '--check' in sys.argv))
