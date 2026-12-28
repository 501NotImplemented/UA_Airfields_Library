"""Справжнє скло кабін замість намальованого: прорізи в кузові точно за контуром шибок, товщина прорізу, внутрішня обшивка, прозорі шибки, салон.

Для генераторів, де шибка вже є окремою гранню з власною ділянкою текстури (wscreen, dwin, cwin ...): форму вікна задає сам генератор, тут вона лише стає прорізом.
Запуск: clear(K, ділянки) у текстурах, далі export(K, шлях, truck, lods, ...) замість K.export."""
import math

import numpy as np

import make_skp11 as Z

V = np.array


def clear(K, regs, tint=(70, 88, 92), a=62):
    """ділянка шибки: рівне ледь зеленкувате прозоре скло, по краях - пил"""
    for k in regs:
        _, _, w, h = K.reg[k]; K.fill(k, tint, 240, 0, .01, .02); yy, xx = np.mgrid[0:h, 0:w]; e = np.minimum(np.minimum(xx, w - 1 - xx) / w, np.minimum(yy, h - 1 - yy) / h); d = np.clip(1 - e / .10, 0, 1) ** 2 * np.clip(K.n(k, 14) * .4 + .5, 0, 1)
        K.blend(k, d * .5, (134, 128, 112)); K.cut(K.alpha, k)[:] = a + d * 46


def key_of(K, u):
    x, y = u[0] * K.W, (1 - u[1]) * K.H
    for k, (a, b, w, h) in K.reg.items():
        if a <= x <= a + w and b <= y <= b + h: return k


def side(Q, o, n):
    """ділить опуклий многокутник рядків (p, n, u) площиною: (усередині: (p - o) n <= 0, зовні)"""
    d = (Q[:, :3] - o) @ n
    if d.max() <= 1e-6: return Q, None
    if d.min() >= -1e-6: return None, Q
    I, O = [], []
    for i in range(len(Q)):
        a, b, da, db = Q[i], Q[(i + 1) % len(Q)], d[i], d[(i + 1) % len(Q)]
        if da <= 0: I.append(a)
        if da >= 0: O.append(a)
        if da * db < 0: c = a + (b - a) * (da / (da - db)); I.append(c); O.append(c)
    return (V(I) if len(I) > 2 else None), (V(O) if len(O) > 2 else None)


def panes(T):
    """зв'язні шибки; пласку опуклу - одним многокутником, гнуту - трикутниками. Повертає [(многокутник, нормаль)] і контури [(a, b, нормаль)]"""
    P = V([[q[0] for q in t] for t in T], float); N = V([[q[1] for q in t] for t in T], float).mean(1); N /= np.linalg.norm(N, axis=1)[:, None]; ids = {}; I = V([[ids.setdefault(tuple(np.round(p, 4)), len(ids)) for p in t] for t in P]); X = np.zeros((len(ids), 3)); X[I.ravel()] = P.reshape(-1, 3); root = list(range(len(ids)))
    def f(a):
        while root[a] != a: a = root[a]
        return a
    for t in I: root[f(t[0])] = f(t[1]); root[f(t[2])] = f(t[1])
    G = {}; C, E = [], []
    for k, t in enumerate(I): G.setdefault(f(t[0]), []).append(k)
    for ks in G.values():
        cnt = {}
        for k in ks:
            for a, b in ((0, 1), (1, 2), (2, 0)): i, j = I[k][a], I[k][b]; cnt.setdefault((min(i, j), max(i, j)), []).append((i, j, k))
        rim = [q[0] for q in cnt.values() if len(q) == 1]; E += [(X[i], X[j], N[k]) for i, j, k in rim]; nx = {i: j for i, j, _ in rim}; L = [rim[0][0]]
        while nx.get(L[-1]) not in (None, L[0]) and len(L) <= len(rim): L.append(nx[L[-1]])
        Q = X[L]; n = sum(np.cross(Q[i] - Q[0], Q[i + 1] - Q[0]) for i in range(1, len(Q) - 1)); n = n * (1 if np.dot(n, N[ks].mean(0)) > 0 else -1); n = n / np.linalg.norm(n)      # нормаль за самою гранню: записана буває наближеною
        ar = lambda R: sum(np.dot(np.cross(R[i] - R[0], R[i + 1] - R[0]), n) for i in range(1, len(R) - 1)) / 2; tot = sum(abs(ar(P[k])) for k in ks)
        flat_ = np.abs((X[I[ks].ravel()] - Q[0]) @ n).max() < .004; s = 1 if ar(Q) > 0 else -1; cv = all(np.dot(np.cross(Q[(i + 1) % len(Q)] - Q[i], Q[(i + 2) % len(Q)] - Q[(i + 1) % len(Q)]), n) * s > -1e-5 for i in range(len(Q)))
        if flat_ and cv and abs(abs(ar(Q)) - tot) < .02 * tot: C.append((Q[::s], n))
        else:
            for k in ks: R = P[k]; C.append((R if np.dot(np.cross(R[1] - R[0], R[2] - R[0]), N[k]) > 0 else R[::-1], N[k]))
    return C, E


def carve(T, C, deep=.07, out=.03):
    """вирізає з трикутників T усе, що лежить за шибками C (на глибину deep углиб і out назовні)"""
    B = V([[q[0] for q in t] for t in T], float); lo, hi = B.min(1), B.max(1); R = [None] * len(T); hit = np.zeros(len(T), bool)
    for P, n in C:
        a, b = V([P - n * deep, P + n * out]).reshape(-1, 3).min(0), V([P - n * deep, P + n * out]).reshape(-1, 3).max(0); m = len(P); S = [(P[i], np.cross(P[(i + 1) % m] - P[i], n)) for i in range(m) if np.linalg.norm(P[(i + 1) % m] - P[i]) > 1e-6]; S = [(o, e / np.linalg.norm(e)) for o, e in S] + [(P[0] - n * deep, -n), (P[0] + n * out, n)]
        for k in np.nonzero(((hi >= a) & (lo <= b)).all(1))[0]:
            Qs = R[k] if R[k] is not None else [V([np.r_[q[0], q[1], q[2]] for q in T[k]], float)]; new = []
            for Q in Qs:
                cur = Q; parts = []
                for o, e in S:
                    cur, ou = side(cur, o, e)
                    if ou is not None: parts.append(ou)
                    if cur is None: break
                if cur is None: new.append(Q)                                                   # не перетинає - лишається цілим
                else: new += parts; hit[k] = True
            R[k] = new
    O = []
    for k, t in enumerate(T):
        if not hit[k]: O.append(t); continue
        for Q in R[k]: O += [tuple((Q[j][:3], Q[j][3:6], tuple(Q[j][6:8])) for j in (0, i, i + 1)) for i in range(1, len(Q) - 1) if np.linalg.norm(np.cross(Q[i][:3] - Q[0][:3], Q[i + 1][:3] - Q[0][:3])) > 1e-7]
    return O


def glaze(K, m, regs, box_, skins, lining, depth=.035, extra=()):
    """box_ - (x0, x1, y0, y1, z0, z1) кабіни; або їх список; skins - ділянки обшивки, що дістають внутрішній бік, extra - ділянки, які лише прорізаються; lining - ділянка його фарби. Повертає сітку скла"""
    ks = [key_of(K, V([q[2] for q in t], float).mean(0)) for t in m.tris]; G = [t for t, k in zip(m.tris, ks) if k in regs]; C, E = panes(G); cutk = set(skins) | set(extra) | {'dark'}; BX = [box_] if np.ndim(box_) == 1 else box_
    A = [t for t, k in zip(m.tris, ks) if k in cutk]; rest = [t for t, k in zip(m.tris, ks) if k not in cutk and k not in regs]; A = carve(A, C); m.tris = rest + A; u = Z.uv(lining, .5, .5)
    for t in A:                                                                                # внутрішня обшивка: та сама поверхня, зсунута всередину
        p = V([q[0] for q in t], float); c = p.mean(0)
        if not any(x0 <= c[0] <= x1 and y0 <= c[1] <= y1 and z0 <= c[2] <= z1 for x0, x1, y0, y1, z0, z1 in BX) or key_of(K, V([q[2] for q in t], float).mean(0)) not in skins: continue
        n = V([q[1] for q in t], float); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9; m.tris.append(tuple((p[i] - n[i] * depth, -n[i], u) for i in (0, 2, 1)))
    for a, b, n in E:                                                                          # відкіс прорізу
        t = np.cross(n, b - a); L = np.linalg.norm(t)
        if L < 1e-7: continue
        t /= L; o = n * (depth + .012); Q = [a - n * .001, b - n * .001, b - o, a - o]; Z.add_tri(m, Q[:3], [t] * 3, [Z.uv('black', .5, .5)] * 3); Z.add_tri(m, [Q[0], Q[2], Q[3]], [t] * 3, [Z.uv('black', .5, .5)] * 3)
    g = Z.Mesh(); g.tris = list(G); return g


def export(K, path, fn, lods, regs, box_, skins, lining='pnt', salon=None, header=(), extra=(), **kw):
    """як K.export, але зі справжнім склом; box_ - одна кабіна або функція стану"""
    st = {}
    def body(m, **k): fn(m, **k); st['g'] = glaze(K, m, regs, box_(**k) if callable(box_) else box_, skins, lining, extra=extra); salon and salon(m, **k)
    def glass(g, **k): g.tris += st['g'].tris
    K.export(path, body, lods, header, glass, **kw)


# ---------------------------------------------------------------- салон
def seat(m, x, y, z, w=.48, d=.48, h=.62, key='rubber', frame='black', head=False):
    """окреме сидіння: подушка й нахилена спинка на каркасі; (x, y) - середина подушки, z - її низ"""
    from make_stand_equipment import pipe
    Z.boxr(m, x - w / 2, x + w / 2, y - d / 2, y + d / 2, z, z + .13, key, .04); P = [(y - d / 2 - .02, z + .10), (y - d / 2 + .09, z + .10), (y - d / 2 - .02, z + .12 + h), (y - d / 2 - .11, z + .12 + h)]; Z.rext(m, P, x - w / 2 + .01, x + w / 2 - .01, .03 if not Z.LOW else 0, Z.flat(key), 'x', 2 if not Z.LOW else 0)
    if head: Z.boxr(m, x - .13, x + .13, y - d / 2 - .15, y - d / 2 - .06, z + .16 + h, z + .34 + h, key, .03)
    if not Z.LOW: [pipe(m, [(x + s * w * .4, y + d * .35, z), (x + s * w * .4, y + d * .35, z - .14), (x + s * w * .4, y - d * .4, z - .14), (x + s * w * .4, y - d * .4, z)], .013, frame, 6) for s in (-1, 1)]


def wheel(m, x, y, z, tilt=.6, r=.23, key='rubber', L=.6):
    """кермо: обід, маточина, три спиці, колонка; tilt - нахил площини обода від горизонталі вперед"""
    from make_stand_equipment import pipe
    c = V((x, y, z)); ax = V((0, -math.sin(tilt), math.cos(tilt))); u = V((1., 0, 0)); v = np.cross(ax, u); n = 28 if not Z.LOW else 10; R = [tuple(c + (u * math.cos(q) + v * math.sin(q)) * r) for q in np.linspace(0, 2 * math.pi, n + 1)]
    [Z.tube(m, a, b, .014, key, 7, caps=False) for a, b in zip(R, R[1:])]; Z.tube(m, c - ax * .04, c - ax * L, .024, key, 8)
    if Z.LOW: return
    Z.revolve(m, [(.05, -.03), (.05, .0), (0, .012)], tuple(c - ax * .02), tuple(ax), Z.flat(key), 16, caps=False, face='out')
    for q in (math.pi / 2, math.pi * 7 / 6, math.pi * 11 / 6): Z.tube(m, c - ax * .03, c + (u * math.cos(q) + v * math.sin(q)) * r, .010, key, 6)


def dials(m, x, y, z, n=5, step=.095, r=.036, key='dark', rim='black'):
    """прилади на щитку лицем назад"""
    for k in range(0 if Z.LOW else n): c = (x + (k - (n - 1) / 2) * step, y, z); Z.revolve(m, [(r, 0), (r, .010), (r * .85, .012)], c, (0, -1, 0), Z.flat(rim), 16, caps=False, face='out'); Z.revolve(m, [(r * .85, .006), (0, .0061)], c, (0, -1, 0), Z.flat(key), 16, caps=False, face=1)
