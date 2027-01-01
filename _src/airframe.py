"""Планер літака з обводів: фюзеляж за перерізами, крило й оперення за профілем, лопать; фарба кладеться в метрах прямо на розгортку.

Осі: x праворуч, y ніс, z вгору. Body - перерізи [(y, zb, zt, zc, w, nu, nl)]: низ, верх, рівень найбільшої ширини, півширина, показники опуклості верху й низу (2 - еліпс, більше - коробчатіше).
Розгортка фюзеляжу: u - від хвоста до носа, v - від низу (0) до верху (1) по півпериметру, борти однакові. Крила: u - по розмаху, v - від задньої кромки до передньої."""
import math

import numpy as np

import make_skp11 as Z


def smooth(xs, ys, x):
    """монотонний кубічний інтерполянт: без хвиль між перерізами"""
    xs, ys, x = (np.asarray(a, float) for a in (xs, ys, x)); h = np.diff(xs); d = np.diff(ys) / h; m = np.zeros(len(xs)); m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(xs) - 1):
        if d[i - 1] * d[i] > 0: a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]; m[i] = (a + b) / (a / d[i - 1] + b / d[i])
    k = np.clip(np.searchsorted(xs, x, 'right') - 1, 0, len(h) - 1); t = np.clip((x - xs[k]) / h[k], 0, 1); return ys[k] * (1 + 2 * t) * (1 - t) ** 2 + h[k] * m[k] * t * (1 - t) ** 2 + ys[k + 1] * t * t * (3 - 2 * t) + h[k] * m[k + 1] * t * t * (t - 1)


def sdf(poly, a, b, r=0.):
    """відстань зі знаком до многокутника (усередині від'ємна), кути заокруглено на r"""
    P = np.array(poly, float)
    if r:                                                                                    # стиснути до центра сторін, потім розширити
        c = P.mean(0); n = len(P); Q = []
        area = sum(P[i][0] * P[(i + 1) % n][1] - P[(i + 1) % n][0] * P[i][1] for i in range(n)); s = 1 if area > 0 else -1
        for i in range(n):
            e1, e2 = P[i] - P[i - 1], P[(i + 1) % n] - P[i]; n1, n2 = (np.array([-e[1], e[0]]) / np.linalg.norm(e) * s for e in (e1, e2)); q = n1 + n2; Q.append(P[i] + q / np.dot(q, n1) * r)
        P = np.array(Q)
    D = np.full(np.broadcast(a, b).shape, 1e9); ins = np.zeros(D.shape, bool)
    for p, q in zip(P, np.roll(P, -1, 0)):
        e = q - p; t = np.clip(((a - p[0]) * e[0] + (b - p[1]) * e[1]) / (e @ e), 0, 1); D = np.minimum(D, np.hypot(a - p[0] - t * e[0], b - p[1] - t * e[1])); c = (p[1] > b) != (q[1] > b); ins ^= c & (a < (q[0] - p[0]) * (b - p[1]) / ((q[1] - p[1]) or 1e-12) + p[0])
    return np.where(ins, -D, D) - r


def soft(d, w=.006):
    """згладжена маска: 1 там, де d > 0, перехід шириною w метрів"""
    return np.clip(.5 + d / w, 0, 1)


def dome(d, step, high, free=.0):
    """гладка опуклість скла: d - відстань до краю на рівній сітці (усередині від'ємна), step - крок сітки, м; на краю 0, посередині high. Плівка сталого тиску: без гребенів, тож відбиття не мнуться"""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    k = -np.ones(d.shape, int); i, j = np.nonzero(d < free); k[i, j] = np.arange(len(i)); (a, b), n = step, len(i); R, C, W, D = [], [], [], np.zeros(n)
    for u, v, h in ((1, 0, a), (-1, 0, a), (0, 1, b), (0, -1, b)):
        q = np.stack([i + u, j + v]); ok = (q >= 0).all(0) & (q[0] < d.shape[0]) & (q[1] < d.shape[1]); t = np.full(n, -1); e = np.ones(n); t[ok] = k[q[0][ok], q[1][ok]]; o = ok & (t < 0); e[o] = np.clip((d[i, j][o] - free) / (d[i, j][o] - d[q[0][o], q[1][o]] - 1e-9), .05, 1)      # край проходить між вузлами
        w = 1 / h ** 2 / e; D += w; m = t >= 0; R.append(np.flatnonzero(m)); C.append(t[m]); W.append(w[m])
    u = spsolve((diags(D) - coo_matrix((np.concatenate(W), (np.concatenate(R), np.concatenate(C))), (n, n))).tocsc(), np.ones(n)); H = np.zeros(d.shape); H[i, j] = u / u.max() * high; return H


class Skin:
    """фарбувальник однієї ділянки Kit: накопичує колір, шви, заклепки; маски в метрах"""
    def __init__(self, kit, key): self.k, self.key = kit, key; self.rgb, self.rel, self.gl, self.me, self.al = (kit.cut(a, key) for a in (kit.rgb, kit.rel, kit.gloss, kit.metal, kit.alpha))

    def fill(self, c, gloss=150, metal=0, grain=.008, cloud=.02): self.k.fill(self.key, c, gloss, metal, grain, cloud)

    def area(self, mask, c, gloss=None, metal=None):
        m = np.clip(mask, 0, 1).astype(float); self.rgb[:] = self.rgb * (1 - m[..., None]) + np.asarray(c, float) * m[..., None]
        for a, v in ((self.gl, gloss), (self.me, metal)):
            if v is not None: a[:] = a * (1 - m) + v * m

    def _at(self, near, e, k, r):
        """змінює лише пікселі near: e(i) - сила сліду в них"""
        i = np.nonzero(near); v = e(i); self.rgb[i] *= (1 - k * v)[:, None]; self.rel[i] += r * v

    def line(self, d, w=.004, k=.45, depth=1.4, mask=True): d = np.broadcast_to(d, self.rel.shape); self._at((np.abs(d) < 1.5 * w) & mask, lambda i: np.clip(1.5 - np.abs(d[i]) / w, 0, 1), k, -depth)

    def rivets(self, d, along, step=.03, r=.0035, k=.16, mask=True): d, along = (np.broadcast_to(a, self.rel.shape) for a in (d, along)); self._at((np.abs(d) < 1.5 * r) & mask, lambda i: np.clip(1.5 - np.hypot(d[i], np.abs(along[i] / step % 1 - .5) * step) / r, 0, 1), k, .7)

    def dirt(self, mask, c=(70, 64, 54)): self.area(np.clip(mask, 0, 1), c); self.gl[:] -= 60 * np.clip(mask, 0, 1)

    def window(self, d, frame=.018, rim=(52, 54, 54)):
        """проріз d < 0 з рамкою; край у прозорості - плавний перехід на кілька пікселів, бо симулятор ріже текстуру на половині, і вузький перехід дає сходинки"""
        g = np.clip(sum(np.abs(q) for q in np.gradient(d.astype(float))), 1e-4, .04)                  # метрів на піксель
        self.area(soft(frame - d) * (d > -4 * g), rim, 60, 0); self.rel[(d > 0) & (d < frame)] += 1; self.al[:] = np.minimum(self.al, soft(d, np.maximum(4 * g, .008)) * 255)


def facet(m, P, N, U, keep):
    """трикутник, лице якого задає обхід сітки (keep - порядок уже правильний), а не згладжені нормалі: на законцівках і різких згинах вони обманюють"""
    q = list(zip(P, N, U)); m.tris.append(tuple((np.asarray(p, float), np.asarray(n, float) / (np.linalg.norm(n) + 1e-12), u) for p, n, u in (q if keep else q[::-1])))


class Body:
    def __init__(self, st, key='fus'): self.S = np.array(sorted(st), float); self.key = key; self.y0, self.y1 = self.S[0, 0], self.S[-1, 0]

    def sec(self, y): return [smooth(self.S[:, 0], self.S[:, i], y) for i in range(1, 7)]

    def angle(self, y, t):
        """кут перерізу, за якого пройдено частку t довжини дуги: розгортка рівномірна й біля найширшого місця коробчатих перерізів"""
        u = np.linspace(-1, 1, 161); a = np.sign(u) * u ** 2 * math.pi / 2; Y, k = np.unique(np.round(y, 6), return_inverse=True); k = k.reshape(y.shape); zb, zt, zc, w, nu, nl = (q[:, None] for q in self.sec(Y)); n = np.where(a > 0, nu, nl); c, s = np.clip(np.cos(a), 0, 1), np.abs(np.sin(a)); x = w * c ** (2 / n); z = np.where(a > 0, (zt - zc) * s ** (2 / n), -(zc - zb) * s ** (2 / n))
        L = np.concatenate([np.zeros((len(Y), 1)), np.cumsum(np.hypot(np.diff(x, axis=1), np.diff(z, axis=1)), 1)], 1); L /= np.maximum(L[:, -1:], 1e-9); out = np.zeros(y.shape); o = np.argsort(k.ravel(), kind='stable'); e = np.searchsorted(k.ravel()[o], np.arange(len(Y) + 1)); R, T = out.ravel(), t.ravel()
        for i in range(len(Y)): q = o[e[i]:e[i + 1]]; R[q] = np.interp(T[q], L[i], a)
        return R.reshape(y.shape)

    def pos(self, y, t):
        """точка правого борту; y, t - масиви однакової форми"""
        y, t = np.broadcast_arrays(np.asarray(y, float), np.asarray(t, float)); zb, zt, zc, w, nu, nl = self.sec(y); a = self.angle(y, t); n = np.where(a > 0, nu, nl); c, s = np.clip(np.cos(a), 0, 1), np.abs(np.sin(a))
        return np.stack([w * c ** (2 / n), y, np.where(a > 0, zc + (zt - zc) * s ** (2 / n), zc - (zc - zb) * s ** (2 / n))], -1)

    def nrm(self, y, t):
        e = 1e-3; y, t = np.asarray(y, float), np.asarray(t, float); ya, yb = np.clip(y - e, self.y0, self.y1), np.clip(y + e, self.y0, self.y1); A = self.pos(yb, t) - self.pos(ya, t); tt = np.clip(t, .004, .996); B = self.pos(y, tt + .003) - self.pos(y, tt - .003); n = np.cross(A, B); L = np.linalg.norm(n, axis=-1, keepdims=True)
        n = np.where(L > 1e-12, n / np.maximum(L, 1e-12), 0); n = np.where((t < .004)[..., None] | (t > .996)[..., None], n * (0, 1, 1), n); return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)

    def tz(self, y, z):
        """параметр t, де борт на висоті z"""
        T = np.linspace(0, 1, 400); P = self.pos(np.full(400, float(y)), T); return float(np.interp(z, P[:, 2], T))

    def grid(self, kit, key=None):
        c = self.__dict__.setdefault('_grid', {}); k = kit.reg[key or self.key][2:]; c[k] = c[k] if k in c else self._pixels(kit, key); return c[k]

    def _pixels(self, kit, key):
        """координати пікселів ділянки: Y, T, точка P, метри по півпериметру S"""
        _, _, w, h = kit.reg[key or self.key]; y = self.y0 + (np.arange(w) + .5) / w * (self.y1 - self.y0); t = 1 - (np.arange(h) + .5) / h; Y, T = np.meshgrid(y, t); P = self.pos(Y, T); d = np.linalg.norm(np.diff(P, axis=0, append=P[-1:]), axis=2); return Y, T, P, np.cumsum(d[::-1], 0)[::-1]

    def mesh(self, m, ys, ts, key=None, inset=0., flip=False, uvf=None, sides=(1, -1)):
        """сітка обох бортів; inset - углиб по нормалі, flip - лицем усередину; uvf(y, t) - інша розгортка"""
        ys, ts = np.asarray(ys, float), np.asarray(ts, float); Y, T = np.meshgrid(ys, ts, indexing='ij'); N = self.nrm(Y, T); P = self.pos(Y, T) - N * inset; key = key or self.key; uv = uvf or (lambda y, t: Z.uv(key, (y - self.y0) / (self.y1 - self.y0), t)); nn = -N if flip else N
        up = (ys[-1] > ys[0]) == (ts[-1] > ts[0])                                            # d/dy x d/dt - назовні на правому борту
        for s in sides:
            q = np.array([s, 1, 1]); keep = (s > 0) == (up != bool(flip))
            for i in range(len(ys) - 1):
                for j in range(len(ts) - 1):
                    I = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                    for tr in ((0, 1, 2), (0, 2, 3)):
                        p = [P[I[k]] * q for k in tr]
                        if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) > 1e-9: facet(m, p, [nn[I[k]] * q for k in tr], [uv(Y[I[k]], T[I[k]]) for k in tr], keep)

    def cut(self, m, y, n, key, N=14, uvf=None, scale=1.):
        """плаский шпангоут: переріз на y лицем у бік n (+1 чи -1 по y)"""
        t = np.linspace(0, 1, N); P = self.pos(np.full(N, float(y)), t); c = np.array([0, y, (P[0, 2] + P[-1, 2]) / 2]); R = np.concatenate([P, P[::-1] * (-1, 1, 1)]); R = c + (R - c) * scale; uvf = uvf or (lambda p: Z.uv(key, .5 + p[0] / 2, .5 + (p[2] - c[2]) / 2))
        for a, b in zip(R, np.roll(R, -1, 0)):
            if np.linalg.norm(np.cross(a - c, b - c)) > 1e-9: Z.add_tri(m, (c, a, b), [(0, n, 0)] * 3, [uvf(p) for p in (c, a, b)])


class Van(Body):
    """кузов із заокругленим прямокутним перерізом: [(y, zb, zt, w, r знизу, R зверху)]; v розгортки йде рівномірно по півпериметру"""
    def sec(self, y): return [smooth(self.S[:, 0], self.S[:, i], y) for i in range(1, 6)]

    def pos(self, y, t):
        y, t = np.broadcast_arrays(np.asarray(y, float), np.asarray(t, float)); zb, zt, w, r, R = self.sec(y); h = math.pi / 2; L = [w - r, h * r, zt - zb - r - R, h * R, w - R]; s = np.clip(t, 0, 1) * sum(L); x, z = np.zeros(s.shape), np.zeros(s.shape); e = np.cumsum(L, 0); o = [np.zeros(s.shape), *e]; k = sum((s > q).astype(int) for q in e[:4])
        a, b = (s - o[1]) / r, (s - o[3]) / R; X = (s, w - r + r * np.sin(a), w, w - R + R * np.cos(b), w - R - (s - o[4])); Q = (zb, zb + r - r * np.cos(a), zb + r + s - o[2], zt - R + R * np.sin(b), zt)
        for i in range(5): x, z = np.where(k == i, X[i], x), np.where(k == i, Q[i], z)
        return np.stack([np.maximum(x, 0), y, z], -1)


def naca(t, camber=.0, n=12, te=.004):
    """профіль одиничної хорди: верх і низ [(c, z)] від передньої кромки"""
    c = (1 - np.cos(np.linspace(0, math.pi, n + 1))) / 2; h = 5 * t * (.2969 * np.sqrt(c) - .1260 * c - .3516 * c ** 2 + .2843 * c ** 3 - .1036 * c ** 4) + te / 2 * c; p = .4; k = np.where(c < p, camber / p ** 2 * (2 * p * c - c * c), camber / (1 - p) ** 2 * (1 - 2 * p + 2 * p * c - c * c)); return c, k + h, k - h


class Wing:
    """st: [(s, (x, y, z) передньої кромки, хорда, товщина, кручення рад)], s - метри по розмаху; up - напрям товщини; tip - довжина закругленої закінцівки"""
    def __init__(self, st, top, bot, up=(0, 0, 1), camber=0., tip=.1, rake=.5):
        self.n0 = len(st); self.st, self.top, self.bot, self.up, self.camber = list(st), top, bot, np.array(up, float), camber; self.up /= np.linalg.norm(self.up)
        if tip:
            (s0, p0, c0, t0, w0), (s1, p1, c1, t1, w1) = self.st[-2:]; e = (np.array(p1, float) - p0) / (s1 - s0); dc = (c1 - c0) / (s1 - s0)
            for q in (25, 50, 70, 84, 90): a = math.radians(q); d = tip * math.sin(a); k = 1 - (1 - math.cos(a)) * rake; c = (c1 + dc * d) * k; self.st.append((s1 + d, tuple(np.array(p1) + e * d - np.array([0, (c1 + dc * d) * (1 - k) * .6, 0])), c, t1 * max(math.cos(a), .04), w1))
        self.L = self.st[-1][0]; self.s0 = self.st[0][0]; self.cm = max(s[2] for s in self.st); S = np.array([s[0] for s in self.st]); Y = np.array([s[1][1] for s in self.st]); C = np.array([s[2] for s in self.st]); self.yle, self.ch = (lambda s: np.interp(s, S, Y)), (lambda s: np.interp(s, S, C))

    def grid(self, kit, key):
        """s - метри по розмаху, c - частка хорди від носка, y - координата вздовж літака"""
        _, _, w, h = kit.reg[key]; s = self.s0 + (np.arange(w) + .5) / w * (self.L - self.s0); c = (np.arange(h) + .5) / h; S, C = np.meshgrid(s, c); return S, C, self.yle(S) - C * self.ch(S)

    def mesh(self, m, n=12, sides=(1, -1), sub=1):
        n = max(4, n // 3) if Z.LOW else n; st = self.st if not Z.LOW else [s for i, s in enumerate(self.st) if i < self.n0 or i in (len(self.st) - 3, len(self.st) - 1)] if len(self.st) > 7 else self.st; R = []
        for s, p, c, t, w in st:
            q, hi, lo = naca(t, self.camber, n); p = np.array(p, float); f = lambda z: np.stack([p + np.array([0, -1, 0]) * (a * math.cos(w) + b * math.sin(w)) * c + self.up * (b * math.cos(w) - a * math.sin(w)) * c for a, b in zip(q, z)]); R.append((s, q, f(hi), f(lo)))
        span = np.array(st[-1][1], float) - st[0][1]; span /= np.linalg.norm(span)
        for k, key, sg in ((2, self.top, 1), (3, self.bot, -1)):
            G = np.array([r[k] for r in R]); dS = np.gradient(G, axis=0); dC = np.gradient(G, axis=1); N = np.cross(dC, dS); N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9); sn = 1 if ((N @ self.up) * sg).sum() >= 0 else -1; N *= sn; N[:, 0] = np.array([0, 1, 0]) * .97 + self.up * sg * .25; N[-1] = N[-1] * .3 + span * .95; N /= np.linalg.norm(N, axis=2, keepdims=True)
            for side in sides:
                f = np.array([side, 1, 1])
                for i in range(len(R) - 1):
                    for j in range(n):
                        I = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]; U = [Z.uv(key, (R[a][0] - self.s0) / (self.L - self.s0), 1 - R[a][1][b]) for a, b in I]
                        for tr in ((0, 1, 2), (0, 2, 3)):
                            P = [G[I[x]] * f for x in tr]
                            if np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0])) > 1e-9: facet(m, P, [N[I[x]] * f for x in tr], [U[x] for x in tr], (sn < 0) == (side > 0))
        for side in sides:                                                                   # тупа задня кромка
            f = np.array([side, 1, 1])
            for a, b in zip(R, R[1:]):
                P = [a[2][-1] * f, b[2][-1] * f, b[3][-1] * f, a[3][-1] * f]; U = [Z.uv(self.top, (q[0] - self.s0) / (self.L - self.s0), .004) for q in (a, b, b, a)]
                for tri in ((0, 1, 2), (0, 2, 3)):
                    if np.linalg.norm(np.cross(P[tri[1]] - P[0], P[tri[2]] - P[0])) > 1e-9: Z.add_tri(m, [P[x] for x in tri], [(0, -1, 0)] * 3, [U[x] for x in tri])


def blade(m, R, reg, st, at, ang, n=8, hand=1):
    """лопать гвинта, вісь обертання y: st [(r частка, хорда, товщина м, кут установки град[, зсув назустріч обертанню м])]"""
    n = 3 if Z.LOW else n; at = np.array(at, float); er = np.array([math.cos(ang), 0, math.sin(ang)]); et = np.array([-math.sin(ang), 0, math.cos(ang)]) * hand; ey = np.array([0, 1., 0]); G = {1: [], -1: []}; D = []; q = (1 - np.cos(np.linspace(0, math.pi, n + 1))) / 2
    for r, c, t, b, *sw in st:
        b = math.radians(b); dc, dt = et * math.cos(b) + ey * math.sin(b), -et * math.sin(b) + ey * math.cos(b); prof = 5 * (.2969 * np.sqrt(q) - .126 * q - .3516 * q ** 2 + .2843 * q ** 3 - .1036 * q ** 4)
        D.append(dt)
        for s in (1, -1): G[s].append([at + er * r * R + dc * ((.38 - a) * c + (sw[0] if sw else 0)) + dt * h * t * (1 if s > 0 else -.35) for a, h in zip(q, prof)])
    for s in (1, -1):
        g = np.array(G[s]); N = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0)); N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9); N *= np.where((N * np.array(D)[:, None]).sum(2) * s < 0, -1, 1)[..., None]                                      # лице за товщиною лопаті: правильно й у флюгері
        for i in range(len(st) - 1):
            for j in range(n):
                I = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                for tri in ((0, 1, 2), (0, 2, 3)):
                    P = [g[I[x]] for x in tri]
                    if np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0])) > 1e-10: Z.add_tri(m, P, [N[I[x]] for x in tri], [Z.uv(reg, st[I[x][0]][0], q[I[x][1]]) for x in tri])


def duct(m, y, z, w, h, n, wi, hi, back, deep):
    """забірник: зовнішня труба від y назад до back із заокругленою губою, темний канал глибиною deep; w, h - зовнішні півосі, wi, hi - отвір"""
    N = 14 if Z.LOW else 36; A = np.linspace(0, 2 * math.pi, N, endpoint=False); L = [(back, w, h, 0), (y - .06, w, h, 0), (y - .015, w - .012, h - .012, 1), (y, (w + wi) / 2, (h + hi) / 2, 2), (y - .015, wi + .006, hi + .006, 3), (y - .05, wi, hi, 4), (y - deep, wi, hi, 4)]
    def ring(q): c, s = np.cos(A), np.sin(A); return np.stack([q[1] * np.sign(c) * np.abs(c) ** (2 / n), np.full(N, q[0]), z + q[2] * np.sign(s) * np.abs(s) ** (2 / n)], 1)
    R = [ring(q) for q in L]; nr = [(1, .0), (1, .1), (.75, .65), (0, 1), (-.75, .65), (-1, 0), (-1, 0)]
    for i in range(len(L) - 1):
        k = 'cowl' if i < 4 else 'black'
        for a in range(N):
            b = (a + 1) % N; I = [(i, a), (i, b), (i + 1, b), (i + 1, a)]; P = [R[u][v] for u, v in I]
            def nn(u, v): e = np.array([math.cos(A[v]) * nr[u][0], nr[u][1], math.sin(A[v]) * nr[u][0]]); return e / np.linalg.norm(e)
            for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [P[q] for q in t], [nn(*I[q]) for q in t], [Z.uv(k, .1 + .8 * a / N, .5)] * 3)
    c = np.array([0, L[-1][0], z])
    for a in range(N): Z.add_tri(m, (c, R[-1][a], R[-1][(a + 1) % N]), [(0, 1, 0)] * 3, [Z.uv('black', .5, .5)] * 3)


def glazed(m, body, ys, ts, yi, inset, gl, inner, frame=.010, step=.03):
    """обшивка ys і внутрішня обшивка yi з шибками кабіни, вирізаними в сітці, а не прозорістю текстури: край і темна рама рівні за будь-якої роздільності.
    gl(y, x, z) - відстань до краю шибки (усередині від'ємна), inner(y, t) - розгортка внутрішньої обшивки, step - крок сітки біля шибок"""
    step = step * 5 if Z.LOW else step; ys, ts = np.asarray(ys, float), np.asarray(ts, float); yf = np.arange(ys[0], ys[-1], step); Y, T = np.meshgrid(yf, np.linspace(0, 1, 160), indexing='ij'); P = body.pos(Y, T); D = gl(Y, P[..., 0], P[..., 2]); r = np.where(D.min(1) < .06)[0]
    a, b = yf[max(r[0] - 1, 0)], yf[min(r[-1] + 1, len(yf) - 1)]; per = np.linalg.norm(np.diff(P[(r[0] + r[-1]) // 2], axis=0), axis=1).sum(); tf = np.linspace(0, 1, int(per / step)); Y, T = np.meshgrid(yf[r], tf, indexing='ij'); P = body.pos(Y, T); k = np.where(gl(Y, P[..., 0], P[..., 2]).min(0) < .06)[0]; lo, hi = tf[max(k[0] - 1, 0)], tf[min(k[-1] + 1, len(tf) - 1)]
    tp = np.array(sorted(set(np.round(ts[(ts < lo - .004) | (ts > hi + .004)], 6)) | set(np.round(tf[(tf >= lo) & (tf <= hi)], 6)))); yp = np.linspace(a, b, int(round((b - a) / step)) + 1)
    skin = lambda y, t: Z.uv(body.key, (y - body.y0) / (body.y1 - body.y0), t)
    for q, ins, uvf, sg in ((ys, 0., skin, 1), (np.asarray(yi, float), inset, inner, -1)):
        for part, y0, y1 in ((q[q < a - .004], -1, a), (q[q > b + .004], 0, b)):
            if len(part) > 1: body.mesh(m, part, ts, inset=ins, flip=sg < 0, uvf=uvf)
            if len(part):                                                                                          # смуга між рідкою й густою сіткою на спільних вершинах, щоб стик не світився
                R = []
                for y, tt in ((float(part[y0]), ts), (y1, tp)): n = body.nrm(np.full(len(tt), y), tt); R.append((y, tt, body.pos(np.full(len(tt), y), tt) - n * ins, n * sg))
                i = j = 0; F = []
                while i < len(ts) - 1 or j < len(tp) - 1:
                    if j == len(tp) - 1 or (i < len(ts) - 1 and ts[i + 1] <= tp[j + 1]): F.append(((0, i), (0, i + 1), (1, j))); i += 1
                    else: F.append(((0, i), (1, j + 1), (1, j))); j += 1
                for f in F:
                    p = [R[r][2][k] for r, k in f]
                    if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) < 1e-9: continue
                    for sd in (1, -1): Z.add_tri(m, [v * (sd, 1, 1) for v in p], [R[r][3][k] * (sd, 1, 1) for r, k in f], [uvf(R[r][0], R[r][1][k]) for r, k in f])
        Y, T = np.meshgrid(yp, tp, indexing='ij'); S = body.pos(Y, T); N = body.nrm(Y, T); D = gl(Y, S[..., 0], S[..., 2]); P = S - N * ins; edge = frame if sg > 0 else 0.
        def cut(poly, at, keep):
            out = []
            for u, v in zip(poly, poly[1:] + poly[:1]):
                du, dv = (u[-1] - at) * keep, (v[-1] - at) * keep
                if du >= 0: out.append(u)
                if (du > 0 > dv) or (du < 0 < dv): out.append(u + (v - u) * (du / (du - dv)))
            return out
        def put(poly, side, f):
            for i in range(1, len(poly) - 1):
                t = (poly[0], poly[i], poly[i + 1]); p = [v[:3] * side for v in t]
                if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) > 1e-9: Z.add_tri(m, p, [v[3:6] * side * sg for v in t], [f(v[6], v[7]) for v in t])
        V = np.concatenate([P, N, Y[..., None], T[..., None], D[..., None]], -1)
        for i in range(len(yp) - 1):
            for j in range(len(tp) - 1):
                for I in (((i, j), (i + 1, j), (i + 1, j + 1)), ((i, j), (i + 1, j + 1), (i, j + 1))):
                    t = [V[k] for k in I]; d = [v[-1] for v in t]
                    if max(d) <= 0: continue
                    if sg > 0 and min(d) < 0:                                                                       # відкіс: край шибки від зовнішньої до внутрішньої обшивки
                        X = [u + (v - u) * (u[-1] / (u[-1] - v[-1])) for u, v in zip(t, t[1:] + t[:1]) if u[-1] * v[-1] < 0]; n = np.mean([v[:3] for v in t if v[-1] <= 0], 0) - np.mean([v[:3] for v in t if v[-1] > 0], 0)
                        if len(X) == 2 and np.linalg.norm(X[0][:3] - X[1][:3]) > 1e-5:
                            o = [v[:3] for v in X]; k = [v[:3] - v[3:6] / np.linalg.norm(v[3:6]) * inset for v in X]; w = np.cross(o[1] - o[0], k[0] - o[0]); w = w / np.linalg.norm(w); w = w if w @ n > 0 else -w
                            for s in (1, -1):
                                q3 = np.array([s, 1, 1])
                                for p in ((o[0], o[1], k[1]), (o[0], k[1], k[0])): Z.add_tri(m, [v * q3 for v in p], [w * q3] * 3, [Z.uv('black', .5, .5)] * 3)
                    body_part = t if min(d) >= edge else cut(t, edge, 1); rim = [] if sg < 0 or min(d) >= edge else cut(cut(t, 0., 1) or t[:0], edge, -1)
                    for s in (1, -1):
                        q3 = np.array([s, 1, 1])
                        if len(body_part) > 2: put(body_part, q3, uvf)
                        if len(rim) > 2: put(rim, q3, lambda y, t: Z.uv('black', .5, .5))


def stand(parts, split, roll_to=None):
    """літак стає на землю: тангаж, доки найнижчі точки попереду й позаду split не на z = 0; roll_to - далі крен, доки не торкнеться найнижча точка з x * roll_to > 2"""
    from xpobj import Mesh
    A = [np.array([[(*q[0], *q[1], *q[2]) for q in t] for t in p.tris], float).reshape(-1, 3, 8) for p in parts]; V = A[0][..., :3].reshape(-1, 3); R = np.eye(3); o = np.zeros(3)
    def rot(ax, t): c, s = math.cos(t), math.sin(t); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if ax == 0 else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    F, B = V[:, 1] > split, V[:, 1] < split
    for _ in range(6): W = V @ R.T; f, b = W[F][W[F][:, 2].argmin()], W[B][W[B][:, 2].argmin()]; R = rot(0, -math.atan2(f[2] - b[2], f[1] - b[1])) @ R
    if roll_to:
        T = V[:, 0] * roll_to > 2
        for _ in range(8): W = V @ R.T; c = W[np.abs(V[:, 0]) < 1]; c = c[c[:, 2].argmin()]; t = W[T][W[T][:, 2].argmin()]; R = rot(1, math.atan2(t[2] - c[2], t[0] - c[0])) @ R
    z = (V @ R.T)[:, 2].min(); out = []
    for a in A:
        m = Mesh(); a[..., :3] = a[..., :3] @ R.T - (0, 0, z); a[..., 3:6] = a[..., 3:6] @ R.T; m.tris = [tuple((q[:3], q[3:6], (float(q[6]), float(q[7]))) for q in t) for t in a]; out.append(m)
    return out
