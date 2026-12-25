"""Поверхні літака з точними вирізами: обшивка ріжеться по контурах вікон, дверей і рулів (а не маскується прозорістю), тож кожну частину можна рухати окремо.

Поверхня - функція f(a, b) -> (P, N) над масивами параметрів. patch() ріже сітку параметрів многокутником shapely й тріангулює залишки.
Shell - фюзеляж за шпангоутами (низ, нижній злам, борт, верхній злам, верх), Foil - крило чи оперення за контуром у плані й профілем, loft - тіло з кілець."""
import math

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

import make_skp11 as Z
from airframe import Body, smooth


def uvv(key, u, v): u, v = np.broadcast_arrays(u, v); x, y, w, h = Z.REG[key]; return np.stack([(x + 1.5 + np.clip(u, 0, 1) * (w - 3)) / Z.W, 1 - (y + h - 1.5 - np.clip(v, 0, 1) * (h - 3)) / Z.H], -1)


def emit(m, P, N, U):
    """масиви (n, 3, 3), (n, 3, 3), (n, 3, 2) -> трикутники з правильним обходом"""
    if not len(P): return
    c = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); ok = np.linalg.norm(c, axis=1) > 2e-8; fl = np.einsum('ij,ij->i', c, N.sum(1)) < 0; N = N / np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)
    for i in np.nonzero(ok)[0]: o = (0, 2, 1) if fl[i] else (0, 1, 2); m.tris.append(tuple((P[i, k], N[i, k], (float(U[i, k, 0]), float(U[i, k, 1]))) for k in o))


def cells(poly, A, B):
    """трикутники (n, 3, 2) у параметрах: сітка ліній A, B, обрізана многокутником"""
    A, B = np.unique(np.round(A, 9)), np.unique(np.round(B, 9)); a0, b0 = np.meshgrid(A[:-1], B[:-1], indexing='ij'); a1, b1 = np.meshgrid(A[1:], B[1:], indexing='ij'); a0, b0, a1, b1 = (q.ravel() for q in (a0, b0, a1, b1)); X = shapely.box(a0, b0, a1, b1); poly = shapely.make_valid(poly); shapely.prepare(poly)
    full = shapely.contains(poly, X); part = shapely.intersects(poly, X) & ~full; q = np.stack([np.stack([a0, b0], -1), np.stack([a1, b0], -1), np.stack([a1, b1], -1), np.stack([a0, b1], -1)], 1)[full]; T = [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    if part.any():
        I = shapely.intersection(poly, X[part]); G = shapely.get_parts(I); G = G[(shapely.get_type_id(G) == 3) & (shapely.area(G) > 1e-12)]
        if len(G): D = shapely.get_parts(shapely.constrained_delaunay_triangles(G)); D = D[shapely.area(D) > 1e-13]; T.append(shapely.get_coordinates(D).reshape(-1, 4, 2)[:, :3])
    return np.concatenate(T)


def patch(m, f, poly, A, B, uv, flip=False, inset=0.):
    """uv(a, b, P) -> (n, 2); flip - лицем усередину; inset - зсув углиб нормалі, м"""
    T = cells(poly, A, B); P, N = f(T[..., 0].ravel(), T[..., 1].ravel()); P = P - N * inset; U = uv(T[..., 0].ravel(), T[..., 1].ravel(), P); emit(m, P.reshape(-1, 3, 3), (-N if flip else N).reshape(-1, 3, 3), np.asarray(U).reshape(-1, 3, 2))


def dens(poly, d):
    """густіші контури, щоб прямі сторони лягали на криву поверхню"""
    return shapely.segmentize(poly, d)


def rnd(pts, r=0., q=6):
    p = Polygon(pts)
    return p.buffer(-r, join_style='mitre').buffer(r, quad_segs=q) if r else p


def ringmap(poly, fn):
    """перетворення координат усіх контурів: fn(x, y) -> (a, b)"""
    return shapely.transform(poly, lambda c: np.stack(fn(c[:, 0], c[:, 1]), -1))


def rings(poly): return [np.array(r.coords)[:-1] for g in (poly.geoms if isinstance(poly, MultiPolygon) else [poly]) for r in (g.exterior, *g.interiors)]


def rim(m, f, ring, depth, uvc, out=False, lip=0.):
    """торець вирізу: контур [(a, b)] занурено на depth м; out - торець вирізаної деталі (лицем назовні)"""
    P, N = f(ring[:, 0], ring[:, 1]); Q = P - N * depth; P = P + N * lip; c = P.mean(0); n = len(P); T = np.roll(P, -1, 0) - P; nn = np.cross(T, N); s = np.sign(np.einsum('ij,ij->i', nn, c - P).sum()) * (-1 if out else 1); nn = nn * s / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9); vn = nn + np.roll(nn, 1, 0); sharp = np.einsum('ij,ij->i', nn, np.roll(nn, 1, 0)) < .7
    j = np.roll(np.arange(n), -1); na = np.where(sharp[:, None], nn, vn); nb = np.where(sharp[j][:, None], nn, vn[j]); U = np.broadcast_to(uvc, (n, 3, 2)); emit(m, np.stack([P, P[j], Q[j]], 1), np.stack([na, nb, nb], 1), U); emit(m, np.stack([P, Q[j], Q], 1), np.stack([na, nb, na], 1), U)


def strip(m, A, B, n, uvc=None, UA=None, UB=None, close=False):
    """стрічка між двома ламаними однакової довжини; n - нормалі (k, 3) або (NA, NB)"""
    A, B = np.asarray(A, float), np.asarray(B, float); k = len(A); na, nb = n if isinstance(n, tuple) and len(n) == 2 else (n, n); na, nb = np.broadcast_to(na, A.shape), np.broadcast_to(nb, B.shape); i = np.arange(k if close else k - 1); j = (i + 1) % k; ua = np.broadcast_to(uvc, (k, 2)) if UA is None else np.asarray(UA); ub = np.broadcast_to(uvc, (k, 2)) if UB is None else np.asarray(UB)
    emit(m, np.stack([A[i], A[j], B[j]], 1), np.stack([na[i], na[j], nb[j]], 1), np.stack([ua[i], ua[j], ub[j]], 1)); emit(m, np.stack([A[i], B[j], B[i]], 1), np.stack([na[i], nb[j], nb[i]], 1), np.stack([ua[i], ub[j], ub[i]], 1))


def loft(m, R, uv, close=True, side=1, hard=(), auto=True):
    """тіло з кілець R (k, n, 3); uv(i, j) -> (u, v) масивів індексів; side = 1 - лицем назовні, -1 - усередину (auto=False - за порядком точок); hard - кільця зі зламом (там нормалі з кожного боку свої)"""
    R = np.asarray(R, float); k, n = R.shape[:2]; cut = [0, *sorted(hard), k - 1]
    if auto: dj = np.roll(R, -1, 1) - np.roll(R, 1, 1) if close else np.gradient(R, axis=1); side *= 1 if (np.cross(dj, np.gradient(R, axis=0)) * (R - R.mean((0, 1)))).sum() > 0 else -1
    for a, b in zip(cut, cut[1:]):
        G = R[a:b + 1]; dj = np.roll(G, -1, 1) - np.roll(G, 1, 1) if close else np.gradient(G, axis=1); di = np.gradient(G, axis=0) if len(G) > 1 else G * 0; N = np.cross(dj, di) * side; L = np.linalg.norm(N, axis=2, keepdims=True); N = np.where(L > 1e-10, N / np.maximum(L, 1e-10), 0)
        i, j = (q.ravel() for q in np.meshgrid(np.arange(b - a), np.arange(n if close else n - 1), indexing='ij')); jj = j + 1; J = jj % n; U = lambda p, q: np.stack(uv(p + a, q), -1)
        emit(m, np.stack([G[i, j], G[i + 1, j], G[i + 1, J]], 1), np.stack([N[i, j], N[i + 1, j], N[i + 1, J]], 1), np.stack([U(i, j), U(i + 1, j), U(i + 1, jj)], 1)); emit(m, np.stack([G[i, j], G[i + 1, J], G[i, J]], 1), np.stack([N[i, j], N[i + 1, J], N[i, J]], 1), np.stack([U(i, j), U(i + 1, jj), U(i, jj)], 1))


class Shell(Body):
    """фюзеляж: станції (y, низ, нижній злам z1, w1, верхній злам z2, w2, верх, показник низу, показник верху); параметр t іде по півпериметру від низу до верху"""
    M = 48

    def __init__(self, st, key): self.S = np.array(sorted(st), float); self.key = key; self.y0, self.y1 = self.S[0, 0], self.S[-1, 0]

    def line(self, Y):
        zb, z1, w1, z2, w2, zt, nb, nt = (smooth(self.S[:, 0], self.S[:, i], Y)[:, None] for i in range(1, 9)); q = np.linspace(0, math.pi / 2, self.M)[None]; s, c = np.sin(q), np.cos(q); h = np.linspace(0, 1, 26)[None, 1:-1]
        X = np.concatenate([w1 * s ** (2 / nb), w1 + (w2 - w1) * h, w2 * c ** (2 / nt)], 1); Q = np.concatenate([z1 - (z1 - zb) * np.clip(c, 0, 1) ** (2 / nb), z1 + (z2 - z1) * h, z2 + (zt - z2) * s ** (2 / nt)], 1); L = np.concatenate([np.zeros((len(Y), 1)), np.cumsum(np.hypot(np.diff(X, axis=1), np.diff(Q, axis=1)), 1)], 1); return X, Q, L

    def pos(self, y, t):
        y, t = np.broadcast_arrays(np.asarray(y, float), np.asarray(t, float)); Y, k = np.unique(np.round(y, 6), return_inverse=True); k = k.ravel(); X, Q, L = self.line(Y); o = np.argsort(k, kind='stable'); e = np.searchsorted(k[o], np.arange(len(Y) + 1)); T = t.ravel(); x, z = np.zeros(T.shape), np.zeros(T.shape)
        for i in range(len(Y)): j = o[e[i]:e[i + 1]]; l = L[i] / L[i, -1]; x[j] = np.interp(T[j], l, X[i]); z[j] = np.interp(T[j], l, Q[i])
        return np.stack([x.reshape(y.shape), y, z.reshape(y.shape)], -1)

    def t(self, y, z):
        """параметр t точок борту (y, z)"""
        y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float)); X, Q, L = self.line(y.ravel()); return np.array([np.interp(b, q, l / l[-1]) for b, q, l in zip(z.ravel(), Q, L)]).reshape(y.shape)

    def f(self, side=1):
        def g(y, t): P, N = self.pos(y, t), self.nrm(y, t); q = np.array([side, 1, 1]); return P * q, N * q
        return g

    def uv(self, key=None): return lambda y, t, P: uvv(key or self.key, (y - self.y0) / (self.y1 - self.y0), t)


class Foil:
    """крило чи оперення: контур у плані lead(s), trail(s) і висоти поверхні off(s, c, бік) у пікселях креслення; place(s, x, h) -> метри. c - частка хорди від носка"""
    C = np.array([0, .0015, .006, .014, .027, .045, .07, .105, .15, .21, .28, .36, .44, .52, .60, .68, .76, .84, .92, 1.])

    def __init__(self, lead, trail, off, place, top, bot, s, x): self.lead, self.trail, self.off, self.place, self.key, self.s, self.x = lead, trail, off, place, {1: top, -1: bot}, s, x

    def pt(self, s, c, side): a, b = self.lead(s), self.trail(s); return self.place(s, a + (b - a) * c, self.off(s, c, side))

    def f(self, side, mirror=1):
        M = np.array([mirror, 1, 1])
        def g(s, c):
            q = np.sqrt(np.clip(c, 0, 1)); e = .004; qa, qb = np.clip(q - e, 0, 1), np.clip(q + e, 0, 1); dq = self.pt(s, qb ** 2, side) - self.pt(s, qa ** 2, side); lo = q < e
            if lo.any(): dq[lo] = (self.pt(s, qb ** 2, 1) - self.pt(s, qb ** 2, -1))[lo] * side
            sa, sb = np.clip(s - .4, *self.s), np.clip(s + .4, *self.s); ds = self.pt(sb, c, side) - self.pt(sa, c, side); N = np.cross(dq, ds); up = self.pt(s, np.full_like(c, .4), 1) - self.pt(s, np.full_like(c, .4), -1); flat = np.linalg.norm(N, axis=-1) < 1e-14; fl = np.einsum('ij,ij->i', N, up) * side < 0; N[fl & ~lo] *= -1
            if lo.any(): fw = self.pt(s, np.zeros_like(c), 1) - self.pt(s, np.full_like(c, .3), 1); w = (np.einsum('ij,ij->i', N, fw) < 0) & lo; N[w] *= -1
            N[flat] = up[flat] * side + 1e-9; N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-12); return self.pt(s, c, side) * M, N * M
        return g

    def poly(self, p, d=6.):
        """многокутник у (s, x) -> (s, c)"""
        def g(s, x): a, b = self.lead(s), self.trail(s); return s, np.clip((x - a) / np.maximum(b - a, 1e-6), 0, 1)
        return shapely.make_valid(ringmap(dens(p, d), g))

    def uv(self, side): return lambda s, c, P: uvv(self.key[side], (s - self.s[0]) / (self.s[1] - self.s[0]), 1 - (self.lead(s) + (self.trail(s) - self.lead(s)) * c - self.x[0]) / (self.x[1] - self.x[0]))

    def skin(self, m, p, S, side, mirror=1, C=None, inset=0., flip=False): patch(m, self.f(side, mirror), self.poly(p), S, self.C if C is None else C, self.uv(side), flip, inset)

    def at(self, s, x, side, mirror=1): s, x = np.broadcast_arrays(np.asarray(s, float), np.asarray(x, float)); a, b = self.lead(s), self.trail(s); return self.pt(s, np.clip((x - a) / (b - a), 0, 1), side) * np.array([mirror, 1, 1])

    def nose(self, m, S, hinge, mirror, uvc, n=8, k=1.):
        """кругла передня кромка руля по осі навішування"""
        x = hinge(S); a, b = self.at(S, x, 1, mirror), self.at(S, x, -1, mirror); c, h = (a + b) / 2, (a - b) / 2; r = np.linalg.norm(h, axis=1, keepdims=True); fw = self.at(S, x - 1, 1, mirror) - a; fw = fw / np.maximum(np.linalg.norm(fw, axis=1, keepdims=True), 1e-9); A = np.linspace(0, math.pi, n + 1); G = [c + h * math.cos(q) + fw * r * math.sin(q) * k for q in A]; N = [h / np.maximum(r, 1e-9) * math.cos(q) + fw * math.sin(q) for q in A]
        for i in range(n): strip(m, G[i], G[i + 1], (N[i], N[i + 1]), uvc)

    def rib(self, m, s, x0, x1, mirror, n, uvc, k=14, line=None):
        """торцева нервюра від x0 до x1; line(q) - s для похилого торця"""
        q = np.linspace(0, 1, k); x = x0 + (x1 - x0) * q; S = np.full(k, float(s)) if line is None else line(q); strip(m, self.at(S, x, 1, mirror), self.at(S, x, -1, mirror), np.array(n, float) * (mirror, 1, 1), uvc)

    def wall(self, m, S, x, mirror, uvc, fw=-1, inset=0.):
        """стінка між верхом і низом уздовж лінії x(s); fw = -1 - лицем назад, 1 - уперед"""
        X = x(S) if callable(x) else np.full(len(S), float(x)); a, b = self.at(S, X, 1, mirror), self.at(S, X, -1, mirror); d = (a - b) * inset; n = self.at(S, X - 1, 1, mirror) - a; n = n / np.linalg.norm(n, axis=1, keepdims=True) * fw; strip(m, a - d, b + d, n, uvc)


CLARK = np.array([(0, 3.5, 3.5), (1.25, 5.45, 1.93), (2.5, 6.5, 1.47), (5, 7.9, .93), (7.5, 8.85, .63), (10, 9.6, .42), (15, 10.68, .15), (20, 11.36, .03), (30, 11.70, 0), (40, 11.4, 0), (50, 10.52, 0), (60, 9.15, 0), (70, 7.35, 0), (80, 5.22, 0), (90, 2.8, 0), (95, 1.49, 0), (100, .16, 0)]) / 100
_q = np.sqrt(CLARK[:, 0])


def clark(c, side): return smooth(_q, CLARK[:, 1 if side > 0 else 2], np.sqrt(np.clip(c, 0, 1)))


def naca4(c, te=.03):
    """половина товщини симетричного профілю, 1 у найширшому місці"""
    return (.2969 * np.sqrt(c) - .1260 * c - .3516 * c ** 2 + .2843 * c ** 3 - .1015 * c ** 4) * 10 * (1 - te) + te * c
