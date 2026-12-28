"""Справжні вікна кунгів: наскрізний отвір у стінці, укоси на товщину стінки й внутрішня обшивка кузова замість темної пластини під склом.

lining(...) ставиться одразу після кузова, opening(...) - на місці кожного вікна до рами й скла: вирізає з обшивок (зовнішньої, стиків листів, стулки дверей, внутрішньої)
опуклий контур вікна. Меблів і апаратури немає: їхнє розташування за фото не видно. У далекому LOD вікна лишаються пластинами."""
import numpy as np

import make_skp11 as Z
from xpobj import Mesh

T = .055                                                                                    # товщина стінки кузова


def lining(m, make, wall, floor):
    """внутрішня обшивка: make(меш) будує кузов, зменшений на T; грані вивертаються всередину"""
    b = Mesh(); make(b)
    for t in b.tris:
        q = np.array([p for p, _, _ in t], float); n = np.cross(q[1] - q[0], q[2] - q[0]); l = np.linalg.norm(n)
        if l < 1e-9: continue
        key = floor if abs(n[2]) > .8 * l and q[:, 2].mean() < 2.2 else wall
        m.tris.append(tuple((p, -np.asarray(a, float), Z.uv(key, .5, .5)) for p, a, _ in t[::-1]))


def opening(m, o, u, v, n, q, key):
    """отвір із контуром q [(a, b)] у площині (u, v) від точки o; n - назовні; укоси кольору key"""
    o, u, v, n = (np.asarray(x, float) for x in (o, u, v, n)); q = np.asarray(q, float); a = q - np.roll(q, 1, 0); area = (np.roll(q, 1, 0)[:, 0] * q[:, 1] - q[:, 0] * np.roll(q, 1, 0)[:, 1]).sum(); q = q if area > 0 else q[::-1]
    P = np.array([[p for p, _, _ in t] for t in m.tris], float); X = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); L = np.linalg.norm(X, axis=1) + 1e-15; d = (P - o) @ n; s = np.stack([(P - o) @ u, (P - o) @ v], 2)
    hit = (np.abs(X @ n) > .9 * L) & (d.min(1) > -T - .012) & (d.max(1) < .03) & (s.min(1) < q.max(0) - 1e-6).all(1) & (s.max(1) > q.min(0) + 1e-6).all(1); out = []; E = [(q[i], q[(i + 1) % len(q)]) for i in range(len(q))]; cnt = 0
    for k, t in enumerate(m.tris):
        if not hit[k]: out.append(t); continue
        S = [(s[k, i], np.r_[t[i][0], t[i][1], t[i][2]].astype(float)) for i in range(3)]; keep = []
        for a, b in E:                                                                      # від трикутника відрізається все, що зовні кожного боку контуру; решта - отвір
            e = b - a; e = np.array([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-15); f = [float((x - a) @ e) for x, _ in S]; I, O = [], []
            for i in range(len(S)):
                j = (i + 1) % len(S)
                if f[i] >= -1e-7: I.append(S[i])
                if f[i] <= 1e-7: O.append(S[i])
                if f[i] * f[j] < 0 and min(abs(f[i]), abs(f[j])) > 1e-7: w = f[i] / (f[i] - f[j]); c = tuple(S[i][z] + (S[j][z] - S[i][z]) * w for z in (0, 1)); I.append(c); O.append(c)
            if len(O) > 2: keep.append(O)
            S = I
            if len(S) < 3: break
        if len(S) < 3: out.append(t); continue                                               # контуру не торкається
        cnt += 1
        for O in keep:
            for i in range(1, len(O) - 1):
                w = [O[0][1], O[i][1], O[i + 1][1]]
                if np.linalg.norm(np.cross(w[1][:3] - w[0][:3], w[2][:3] - w[0][:3])) > 2e-8: out.append(tuple((x[:3], x[3:6] / (np.linalg.norm(x[3:6]) + 1e-12), tuple(x[6:8])) for x in w))
    m.tris = out; assert cnt, 'вікно не влучило в стінку'
    for a, b in E:
        e = b - a; c = np.array([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-15); N = u * c[0] + v * c[1]; w = [o + u * x[0] + v * x[1] + n * h for x, h in ((a, .004), (b, .004), (b, -T), (a, -T))]
        for i in (1, 2): Z.add_tri(m, (w[0], w[i], w[i + 1]), [N] * 3, [Z.uv(key, .5, .5)] * 3)
