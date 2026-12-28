"""Су-27: профіль крила й оперення, сопла АЛ-31Ф і стійки шасі - спільне для одномісних (make_single_canopies.py) і спарки (make_two_seaters.py).

У моделі andertan крило - плита 28 мм, стабілізатор - брусок 67 мм, кіль із тупою передньою гранню, губа сопла - кільце 70 мм; шасі в джерелі немає.
Тут: 1) плитам надано опуклий профіль із сходженням до нуля на обох кромках (середня лінія джерела, тобто опущені носки й флаперони, збережена);
     2) губа сопла тонка, канал звужується до критичного перерізу, 16 стулок із нахлестом і зубчастим краєм;
     3) стійки за фото: The Aviationist, 29.11.2023 (Су-27УБ 32, колишній миргородський, музей ВПС США) і Commons, Category:Sukhoi Su-27 undercarriages (2008 G1-G3, 790-й полк).
Виміряно за колесом 1030 мм: низ циліндра основної стійки 0,83 м, шток до 0,70, дволанцюжник ззаду з коліном 0,34 м за стійкою на висоті 0,84, стулка від -0,89 до +1,32 м уздовж.
Припущення: відносна товщина 3,5 % (крило) і 4 % (оперення), бо креслення профілю немає; дрібна арматура ніш спрощена.
Осі: x праворуч, y ніс, z вгору, метри; трикутники (n, 3, 8): точка, нормаль, uv."""
import numpy as np

C = (0, .006, .02, .05, .10, .18, .30, .45, .62, .80, .93, 1)


def foil(c):
    """півтовщина профілю в частках найбільшої товщини, нуль на обох кромках"""
    c = np.clip(c, 0, 1); return 5 * (.2969 * np.sqrt(c) - .126 * c - .3516 * c ** 2 + .2843 * c ** 3 - .1036 * c ** 4)


def section(P, k):
    """відрізки перерізу P[..., 0] = k: (m, 2, 3)"""
    d = P[..., 0] - k; o = []
    for t, e in zip(P[(d.min(1) < 0) & (d.max(1) > 0)], d[(d.min(1) < 0) & (d.max(1) > 0)]):
        q = [t[a] + (t[b] - t[a]) * e[a] / (e[a] - e[b]) for a, b in ((0, 1), (1, 2), (2, 0)) if e[a] * e[b] < 0]
        if len(q) == 2: o.append(q)
    return np.array(o)


def profile(T, ax, m, rel, cap, ramp=None, clip=None):
    """трикутникам m надає профіль; ax = (розмах, хорда, товщина) - номери осей; ramp = (a, b): від рідної товщини до профілю"""
    s, y, h = ax; Q, rest = T[m], T[~m]; out = [rest]
    for side in (1, -1):
        q = Q[(Q[..., 0].mean(1) * side) > 0].copy()
        if not len(q): continue
        L = lambda t: np.stack([np.abs(t[..., s]) if s == 0 else t[..., s], t[..., y], np.abs(t[..., h]) if h == 0 else t[..., h]], -1)
        P = L(q); lo, hi = P[..., 0].min() + .004, P[..., 0].max() - .004; K = np.arange(lo, hi, .03); K = np.r_[K, hi]; tab = []
        G = np.linspace(.01, .99, 50)
        for k in K:
            e = section(P, k)
            if len(e) < 2: continue
            a, b = e[..., 1].min(), e[..., 1].max(); yy = b - (b - a) * G; w = np.full(50, np.nan); md = np.full(50, np.nan)
            for j, v in enumerate(yy):
                f = (e[:, 0, 1] - v) * (e[:, 1, 1] - v) < 0
                if f.any(): z = e[f, 0, 2] + (e[f, 1, 2] - e[f, 0, 2]) * (v - e[f, 0, 1]) / (e[f, 1, 1] - e[f, 0, 1]); w[j] = (z.max() - z.min()) / 2; md[j] = (z.max() + z.min()) / 2
            g = ~np.isnan(w)
            if g.any(): tab.append((k, b, a, *np.interp(G, G[g], w[g]), *np.interp(G, G[g], md[g])))
        if len(tab) < 2: print('  профіль пропущено', ax, side, len(q)); out.append(q); continue
        tab = np.array(tab); at = lambda j, x: np.interp(x, tab[:, 0], tab[:, j])
        def frac(t): p = L(t); le, te = at(1, p[..., 0]), at(2, p[..., 0]); return (le - p[..., 1]) / np.maximum(le - te, .02)
        for v in C[1:-1]: a, b = clip(q, lambda t: frac(t) - v); q = np.concatenate([a, b])
        P = L(q); c = np.clip(frac(q), 0, 1); c[c < .004] = 0; c[c > .994] = 1; chord = at(1, P[..., 0]) - at(2, P[..., 0]); new = foil(c) * np.minimum(rel * chord, cap)
        i = np.clip(np.searchsorted(tab[:, 0], P[..., 0]), 1, len(tab) - 1); u = np.clip((P[..., 0] - tab[i - 1, 0]) / (tab[i, 0] - tab[i - 1, 0]), 0, 1); g = np.clip((c - .01) / .02, 0, 48.999); j = g.astype(int); g = g - j
        old = (tab[i - 1, 3 + j] * (1 - g) + tab[i - 1, 4 + j] * g) * (1 - u) + (tab[i, 3 + j] * (1 - g) + tab[i, 4 + j] * g) * u
        if ramp: w = np.clip((P[..., 0] - ramp[0]) / (ramp[1] - ramp[0]), 0, 1); w = w * w * (3 - 2 * w); new = old + (new - old) * w
        mid = (tab[i - 1, 53 + j] * (1 - g) + tab[i - 1, 54 + j] * g) * (1 - u) + (tab[i, 53 + j] * (1 - g) + tab[i, 54 + j] * g) * u; d = P[..., 2] - mid
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); n = np.abs(n[:, 2]) / np.maximum(np.linalg.norm(n, axis=1), 1e-12); S = np.where(d >= 0, 1., -1.); flat = n > .5; S[flat] = np.sign(np.where(np.abs(d[flat].sum(1)) > 1e-9, d[flat].sum(1), 1))[:, None]      # грань цілком з одного боку
        nh = np.cross(q[:, 1, :3] - q[:, 0, :3], q[:, 2, :3] - q[:, 0, :3])[:, h] * (side if h == 0 else 1); inner = flat & ((nh * S[:, 0] < 0) | (np.abs(d) < .55 * old).all(1))      # внутрішні шари й зворотні боки джерела
        edge = inner | ((c <= .012).all(1) | (c >= .988).all(1)) & ~flat; q, c, S, new, old, d = (v[~edge] for v in (q, c, S, new, old, d)); e = (c == 0) | (c == 1); new = np.where(e, 0, new); near_ = e & (np.abs(d) < .045); old = np.where(near_, np.abs(d), old); S = np.where(near_, np.sign(d), S)      # торці кромок зникають
        dz = S * (new - old); q[..., h] += dz * (side if h == 0 else 1); out.append(smooth(q, h, side if h == 0 else 1))
    return np.concatenate(out)


def smooth(q, h, sg, ang=40):
    """гладкі нормалі за положенням, окремо верх і низ (носок спільний)"""
    n = np.cross(q[:, 1, :3] - q[:, 0, :3], q[:, 2, :3] - q[:, 0, :3]); ln = np.linalg.norm(n, axis=1); ok = ln > 1e-7; q, n, ln = q[ok], n[ok], ln[ok]; u = n / ln[:, None]
    k = np.unique(np.round(q[..., :3].reshape(-1, 3), 3), axis=0, return_inverse=True)[1].reshape(-1); f = np.repeat(np.arange(len(q)), 3); order = np.argsort(k); st = np.r_[0, np.where(np.diff(k[order]))[0] + 1, len(k)]; N = np.zeros((len(k), 3)); co = np.cos(np.radians(ang))
    for a, b in zip(st, st[1:]):
        o = order[a:b]; F = f[o]; w = (u[F] @ u[F].T > co) * ln[F][None]; N[o] = w @ u[F]
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); q = q.copy(); q[..., 3:6] = N.reshape(-1, 3, 3); return q


# ------------------------------------------------------------------ крило: контур і навіска з сітки джерела (виміряно по перерізах), профіль суцільний
def wing_tabs(x):
    """передня й задня кромки, лінії навіски носка й флаперона, опускання носка й флаперона, середня висота"""
    le = np.where(x < 6.53, .48 - (x - 2.05) * .9011, -3.545 - (x - 6.53) * .885); te = np.where(x < 5.26, -4.47 - (x - 2.3) * .3035, -5.54 - (x - 5.26) * .2660); hl = -.10 - (x - 2.05) * .8270; hf = -3.83 - (x - 2.3) * .3775
    return le, te, np.minimum(hl, le - .02), np.maximum(hf, te + .02), np.where(x < 6.53, .195, 0), np.where(x < 5.26, .172, 0), np.interp(x, [6.5, 7.15], [2.629, 2.660])


def chart(old, sg=1):
    """розкладка текстури: для точки (x, y) - афінне відображення старої грані, що її накриває"""
    P = old[..., :2]; a = P[:, 0]; E = np.stack([P[:, 1] - a, P[:, 2] - a], 2); ok = np.abs(np.linalg.det(E)) > 1e-7; old, a, E = old[ok], a[ok], E[ok]; I = np.linalg.inv(E); U = old[..., 6:8]; Z = old[..., 2] * sg
    def f(q, pts):
        b = np.einsum('nij,nj->ni', I, q[None] - a); d = np.maximum(np.maximum(-b[:, 0], -b[:, 1]), b.sum(1) - 1); zq = Z[:, 0] + b[:, 0] * (Z[:, 1] - Z[:, 0]) + b[:, 1] * (Z[:, 2] - Z[:, 0]); hit = d < 1e-6; i = np.argmax(np.where(hit, zq, -9)) if hit.any() else np.argmin(np.maximum(d, 0) * np.sqrt(np.abs(np.linalg.det(E)))); w = np.einsum('ij,nj->ni', I[i], pts - a[i]); return U[i, 0] + w[:, :1] * (U[i, 1] - U[i, 0]) + w[:, 1:] * (U[i, 2] - U[i, 0])
    return f


def new_wing(T, wing, near):
    """замінює грані wing суцільним крилом"""
    old, out = T[wing], []
    keep = np.abs(old[..., 0]).min(1) > 7.12; out.append(T[~wing]); out.append(old[keep]); old = old[~keep]; nz = np.cross(old[:, 1, :3] - old[:, 0, :3], old[:, 2, :3] - old[:, 0, :3]); nz = nz[:, 2] / np.maximum(np.linalg.norm(nz, axis=1), 1e-12)
    cs = (0, .004, .015, .04, .08) if near else (0, .03)
    for s in (1, -1):
        mine = old[..., 0].mean(1) * s > 0
        for a, b in ((2.10, 5.26), (5.26, 6.53), (6.53, 7.16)):
            X = np.linspace(a, b, max(2, int((b - a) / (.22 if near else .9)) + 1)); rows = {1: [], -1: []}
            for x in X:
                e = 1e-4; le, te, hl, hf, dl, df, z0 = wing_tabs(np.clip(x, a + e, b - e)); ch = le - te; t = min(.035 * ch, .13) * np.interp(x, [2.10, 2.60], [.35, 1])
                L = [le - (le - hl) * v for v in np.linspace(0, 1, 5 if near else 2) ** 1.6]; M = list(np.linspace(hl, hf, 9 if near else 4)[1:-1]); F = list(np.linspace(hf, te, 5 if near else 2)); y = np.array(L + M + F); y[0], y[-1] = le, te
                c = (le - y) / ch; zm = z0 - dl * np.clip((y - hl) / (le - hl), 0, 1) - df * np.clip((hf - y) / (hf - te), 0, 1); h = foil(c) * t; h[[0, -1]] = 0
                for sg in (1, -1): rows[sg].append(np.stack([np.full(len(y), x * s), y, zm + sg * h], 1))
            for sg in (1, -1):
                R = np.array(rows[sg]); f = chart(old[mine & (nz * sg > .5)], sg); Q = []
                for i in range(len(R) - 1):
                    for j in range(R.shape[1] - 1):
                        q = [R[i, j], R[i + 1, j], R[i + 1, j + 1], R[i, j + 1]]; uv = f(np.mean(q, 0)[:2], np.array(q)[:, :2])
                        for k in ((0, 1, 2), (0, 2, 3)): t3 = np.zeros((3, 8)); t3[:, :3] = [q[v] for v in k]; t3[:, 6:8] = uv[list(k)]; Q.append(t3)
                Q = np.array(Q); k = np.cross(Q[:, 1, :3] - Q[:, 0, :3], Q[:, 2, :3] - Q[:, 0, :3])[:, 2] * sg < 0; Q[k] = Q[k][:, ::-1]; out.append(smooth(Q, 2, 1, 60))
            uv = chart(old[mine & (nz > .5)])
            for r, d in ((0, -s), (-1, s)):                                                      # торці секцій
                U, D = rows[1][r], rows[-1][r]
                for j in range(len(U) - 1):
                    q = [U[j], U[j + 1], D[j + 1], D[j]]; w = uv(np.mean(q, 0)[:2], np.array(q)[:, :2])
                    for k in ((0, 1, 2), (0, 2, 3)):
                        t3 = np.zeros((3, 8)); t3[:, :3] = [q[v] for v in k]; t3[:, 6:8] = w[list(k)]; t3[:, 3] = d; n = np.cross(t3[1, :3] - t3[0, :3], t3[2, :3] - t3[0, :3])
                        if np.linalg.norm(n) > 1e-7: out.append((t3 if n[0] * d > 0 else t3[::-1])[None])
    return np.concatenate(out)


def nozzle(T, clip):
    """тонка губа, канал до критичного перерізу, стулки з нахлестом"""
    AX, AZ, Y0, Y1 = 1.10, 1.965, -7.20, -9.03; P = T[..., :3]; r = np.hypot(np.abs(P[..., 0]) - AX, P[..., 2] - AZ); m = ((r < .70) & (P[..., 1] < Y0 + .08) & (P[..., 1] > Y1 - .02)).all(1); q, rest = T[m], T[~m]; o = [rest]
    for s in (1, -1):
        t = q[(q[..., 0].mean(1) * s) > 0]; r = np.hypot(t[..., 0] - s * AX, t[..., 2] - AZ); wall = (r > .43).any(1) & (r > .385).all(1); o.append(t[~wall]); t = t[wall]
        for k in range(8):
            for d in (-.35, .35): a = np.radians(22.5 * k + d); A, B = clip(t, lambda v: (v[..., 2] - AZ) * np.cos(a) - (v[..., 0] - s * AX) * np.sin(a)); t = np.concatenate([A, B])
        x, y, z = t[..., 0] - s * AX, t[..., 1], t[..., 2] - AZ; r = np.hypot(x, z); inner = r < np.interp(y, [Y1, -7.9], [.505, .45]); th = np.degrees(np.arctan2(z, x)); g = np.round(((th / 22.5) % 1) * 22.5, 3); e = np.interp(g, [0, .35, 22.15, 22.5], [.5, 0, 1, .5])      # місце в межах стулки
        w = np.clip((Y0 - y) / .10, 0, 1); lip = np.clip((-8.95 - y) / .06, 0, 1); ro = r + (e - .5) * .007 * w; ri = r + np.interp(y, [Y1, -7.95], [1., 0]) * (.520 + (e - .5) * .007 - .47); rn = np.where(inner, ri, ro); yn = y + lip * e * .028
        t = t.copy(); f = rn / np.maximum(r, 1e-6); t[..., 0], t[..., 1], t[..., 2] = s * AX + x * f, yn, AZ + z * f; o.append(smooth(t, 2, 1, 30))
    return np.concatenate(o)


# ------------------------------------------------------------------ стійки
class Kit:
    """деталі з кольорових плиток; near = False - рідша сітка"""
    def __init__(s, V, SW, near): s.V, s.SW, s.near, s.T = V, SW, near, []
    def rings(s, R, sw, caps=True, close=True):
        """кільця точок -> оболонка назовні від осі"""
        R = np.array(R, float); x, y, w, h = s.SW[sw]; m, n = R.shape[:2]; P = np.concatenate([R, R[:, :1]], 1) if close else R; u = np.linspace(0, 1, P.shape[1]); v = np.linspace(0, 1, m); uv = np.stack([x + 4 + u[None].repeat(m, 0) * (w - 8), y + 4 + v[:, None].repeat(P.shape[1], 1) * (h - 8)], -1)
        t = s.V.surf(P, uv); mid = R.mean(1); k = np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3]); c = t[..., :3].mean(1); d = mid[np.linalg.norm(c[:, None] - mid[None], axis=2).argmin(1)]
        if (k * (c - d)).sum() < 0: t = s.V.surf(P, uv, flip=True); t = t if (np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3]) * (c - d)).sum() > 0 else t[:, ::-1]
        s.T.append(t)
        if caps:
            for r, o in ((R[0], R[0].mean(0) - R[1].mean(0)), (R[-1], R[-1].mean(0) - R[-2].mean(0))): s.fan(r, o, sw)
    def fan(s, r, d, sw):
        x, y, w, h = s.SW[sw]; N = s.V.N; d = np.array(d, float); d /= max(np.linalg.norm(d), 1e-9); c = np.mean(r, 0); n = len(r); t = np.zeros((n, 3, 8))
        for i in range(n):
            q = [c, r[i], r[(i + 1) % n]]
            if np.cross(q[1] - q[0], q[2] - q[0]) @ d < 0: q = [q[0], q[2], q[1]]
            t[i, :, :3] = q
        t[..., 3:6] = d; t[..., 6] = (x + w * .5) / N; t[..., 7] = 1 - (y + h * .5) / N; s.T.append(t)
    def lathe(s, p, q, prof, sw, n=18, caps=True):
        """тіло обертання між p і q; prof - (частка довжини, радіус)"""
        n = n if s.near else max(6, n // 2); p, q = np.array(p, float), np.array(q, float); d = (q - p) / np.linalg.norm(q - p); u = np.cross(d, (0, 0, 1) if abs(d[2]) < .9 else (0, 1, 0)); u /= np.linalg.norm(u); v = np.cross(d, u); a = np.arange(n) * 2 * np.pi / n
        s.rings([[p + (q - p) * f + (u * np.cos(t) + v * np.sin(t)) * r for t in a] for f, r in prof], sw, caps)
    def tube(s, p, q, r, sw='leg', n=14, r1=None): s.lathe(p, q, [(0, r), (1, r1 or r)], sw, n)
    def bar(s, p, q, w, t, sw='leg', w1=None):
        """тяга прямокутного перерізу: ширина w у площині yz, товщина t уздовж x"""
        p, q = np.array(p, float), np.array(q, float); d = (q - p) / np.linalg.norm(q - p); x = np.array([1., 0, 0]); v = np.cross(d, x); v /= np.linalg.norm(v); c = [c_ + x * a * t / 2 + v * b * k / 2 for c_, k in ((p, w), (q, w1 or w)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; F = ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (0, 1, 2, 3), (4, 5, 6, 7)); m = np.mean(c, 0)
        for f in F: g = [c[i] for i in f]; s.fan(g, _n(g, m), sw)
    def box(s, c, d, sw='leg'): c, d = np.array(c, float), np.array(d, float) / 2; s.T.append(s.V.box(c[0] - d[0], c[0] + d[0], c[1] - d[1], c[1] + d[1], c[2] - d[2], c[2] + d[2], s.SW[sw]))
    def plate(s, P, out, inn, t):
        """вигнутий лист: P (m, n, 3) - зовнішня поверхня; out, inn - плитки, t - товщина"""
        P = np.array(P, float); m, n = P.shape[:2]; g = lambda sw: np.stack([s.SW[sw][0] + 50 + np.linspace(0, 1, n)[None].repeat(m, 0) * 16, s.SW[sw][1] + 50 + np.linspace(0, 1, m)[:, None].repeat(n, 1) * 16], -1)
        du, dv = np.gradient(P, axis=0), np.gradient(P, axis=1); N = np.cross(du, dv); N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9); I = P - N * t
        for A, sw, sg in ((P, out, 1), (I, inn, -1)):
            q = s.V.surf(A, g(sw)); k = np.cross(q[:, 1, :3] - q[:, 0, :3], q[:, 2, :3] - q[:, 0, :3]).sum(0) @ N.sum((0, 1)) * sg; q = q if k > 0 else q[:, ::-1].copy()
            k = np.cross(q[:, 1, :3] - q[:, 0, :3], q[:, 2, :3] - q[:, 0, :3]); b = (k * q[..., 3:6].sum(1)).sum(1) < 0; q[b, :, 3:6] *= -1; s.T.append(q)
        mid = P.mean((0, 1))
        for a, b in ((P[0], I[0]), (P[-1], I[-1]), (P[:, 0], I[:, 0]), (P[:, -1], I[:, -1])):
            for i in range(len(a) - 1): f = [a[i], a[i + 1], b[i + 1], b[i]]; s.fan(f, np.mean(f, 0) - mid - ((np.mean(f, 0) - mid) @ _u(a[i + 1] - a[i])) * _u(a[i + 1] - a[i]), inn)


def _u(v): return v / max(np.linalg.norm(v), 1e-9)
def _n(g, m): n = np.cross(g[1] - g[0], g[2] - g[0]); return n if n @ (np.mean(g, 0) - m) > 0 else -n


def gear(V, SW, near):
    k = Kit(V, SW, near); L = lambda a: (a[0] * s, a[1], a[2])
    # передня: циліндр із розсувними підкосами, рульовий вузол, важільна вилка, бризковик
    Y, Z, S = 3.0, .335, 3.23
    k.lathe((0, S, 2.50), (0, S, .88), [(0, .078), (.50, .078), (.52, .100), (.72, .100), (.735, .088), (.78, .088), (.79, .118), (.90, .118), (.91, .082), (1, .082)], 'leg', 20); k.tube((0, S, .90), (0, S, .70), .054, 'metal'); k.lathe((0, S, .78), (0, S, .64), [(0, .060), (.25, .078), (.8, .078), (1, .05)], 'leg')
    k.box((0, S + .03, 1.33), (.21, .19, .13)); k.box((0, S + .10, .97), (.20, .10, .13)); k.tube((-.17, S + .13, .98), (.17, S + .13, .98), .030, 'metal', 10); k.tube((-.20, S + .21, .70), (.20, S + .21, .70), .034, 'metal', 10); k.tube((-.20, Y, Z), (.20, Y, Z), .030, 'metal', 10)
    k.bar((0, S - .06, 1.60), (0, S - .16, 1.60), .13, .15); k.tube((-.13, S - .13, 1.60), (.13, S - .13, 1.60), .030, 'metal', 10)
    for s in (1, -1):
        k.tube(L((.075, S, 1.60)), L((.30, S - .04, 2.46)), .036); k.tube(L((.05, S - .14, 1.60)), L((.09, S - .98, 2.42)), .034); k.lathe(L((.05, S - .14, 1.60)), L((.066, S - .49, 1.94)), [(0, .034), (.1, .046), (.9, .046), (1, .034)], 'leg', 12)
        k.bar(L((.13, S + .13, .98)), L((.15, S + .21, .70)), .085, .038, 'dark', .10); k.bar(L((.165, S + .21, .70)), L((.175, Y + .02, .43)), .115, .034, 'dark', .10); k.bar(L((.175, Y + .05, .46)), L((.175, Y - .03, Z - .02)), .10, .034, 'dark', .085)
        k.lathe(L((.085, S + .06, 1.16)), L((.085, S - .27, 1.16)), [(0, .040), (.12, .040), (.13, .050), (.85, .050), (.87, .036), (1, .036)], 'leg', 14)
        k.tube(L((.07, S - .07, 1.02)), L((.125, Y - .16, .71)), .011, 'metal', 6); k.box(L((.125, Y - .17, .70)), (.035, .08, .06))
        k.tube(L((.045, S + .085, 2.40)), L((.05, S + .105, 1.42)), .012, 'black', 6); k.tube(L((.05, S + .105, 1.42)), L((.12, S + .14, .95)), .012, 'black', 6)
        k.lathe(L((.13, S + .06, 2.02)), L((.13, S + .19, 2.02)), [(0, .035), (.35, .085), (1, .105)], 'black', 18); k.tube(L((.13, S + .185, 2.02)), L((.13, S + .200, 2.02)), .098, 'lens', 18, .09); k.lathe(L((.13, S + .165, 2.02)), L((.13, S + .195, 2.02)), [(0, .108), (1, .108)], 'metal', 18)
    k.lathe((0, S + .06, 1.65), (0, S + .18, 1.65), [(0, .03), (.35, .068), (1, .084)], 'black', 18); k.tube((0, S + .175, 1.65), (0, S + .190, 1.65), .078, 'lens', 18, .07); k.lathe((0, S + .155, 1.65), (0, S + .185, 1.65), [(0, .087), (1, .087)], 'metal', 18)
    a = np.radians(np.linspace(96, 222, 14 if near else 7)); arc = lambda x, r: np.array([(x, Y + r * np.cos(t), Z + r * np.sin(t)) for t in a])
    k.plate(np.stack([arc(x, .405 - .02 * abs(x / .17) ** 3) for x in np.linspace(-.17, .17, 7 if near else 3)], 1)[:, ::-1], 'leg', 'leg', .010)
    for s in (1, -1):
        b = np.radians(np.linspace(118, 214, 9)); e = np.array([[(s * .172, Y + r * np.cos(t), Z + r * np.sin(t)) for r in (.21 + .10 * abs((t - 2.9) / .9) ** 2, .30, .398)] for t in b]); k.plate(e if s < 0 else e[:, ::-1], 'leg', 'leg', .008)
        k.lathe((s * .172, Y - .30, Z + .11), (s * .180, Y - .30, Z + .11), [(0, .042), (1, .042)], 'black', 12)
    if near:
        for t in np.radians((192, 199, 206, 213, 220)): k.tube((-.15, Y + .412 * np.cos(t), Z + .412 * np.sin(t)), (.15, Y + .412 * np.cos(t), Z + .412 * np.sin(t)), .011, 'black', 6)
    # основні
    for s in (1, -1):
        Y, Q = -2.72, 1.88
        k.lathe(L((Q, Y, 2.52)), L((Q, Y, .83)), [(0, .108), (.55, .108), (.56, .103), (.90, .103), (.91, .120), (1, .120)], 'leg', 24); k.tube(L((Q, Y, .85)), L((Q, Y, .68)), .072, 'metal', 18); k.lathe(L((Q, Y, .71)), L((Q, Y, .38)), [(0, .082), (.15, .098), (.75, .098), (1, .065)], 'leg', 18)
        for z in (2.02, 1.72, 1.40, 1.12): k.tube(L((Q, Y, z + .012)), L((Q, Y, z - .012)), .110, 'dark', 24)
        k.tube(L((Q, Y, .505)), L((2.12, Y, .505)), .070, 'leg'); k.lathe(L((1.985, Y, .505)), L((2.06, Y, .505)), [(0, .13), (.2, .205), (1, .215)], 'dark', 24)
        for d in (-.055, .055): k.bar(L((Q + d, Y - .09, 1.03)), L((Q + d * .5, Y - .34, .84)), .085, .034, 'leg', .055); k.bar(L((Q + d * .5, Y - .34, .84)), L((Q + d, Y - .07, .62)), .055, .034, 'leg', .085)
        k.tube(L((Q - .085, Y - .34, .84)), L((Q + .085, Y - .34, .84)), .026, 'metal', 10); k.tube(L((Q - .09, Y - .10, 1.03)), L((Q + .09, Y - .10, 1.03)), .030, 'leg', 10)
        k.box(L((Q, Y + .125, 1.10)), (.09, .06, .11)); k.box(L((Q - .02, Y - .13, 1.52)), (.07, .07, .12))
        k.tube(L((Q - .02, Y + .06, 2.10)), L((Q - .24, Y + .62, 2.50)), .046); k.tube(L((Q - .02, Y + .06, 2.10)), L((Q - .13, Y + .34, 2.30)), .058); k.tube(L((Q - .03, Y - .05, 2.12)), L((Q - .16, Y - .34, 2.50)), .040)
        for d in (.05, .078): k.tube(L((Q - .10 + d, Y + .115 - d * .3, 2.45)), L((Q - .10 + d, Y + .115 - d * .3, .95)), .011, 'black', 6)
        k.tube(L((Q - .05, Y + .10, .95)), L((1.97, Y + .15, .62)), .011, 'black', 6)
        ys = np.linspace(Y - .89, Y + 1.32, 12 if near else 4); th = np.linspace(0, np.pi / 2, 9 if near else 4); zb = lambda y: np.interp(y, [Y - .89, Y + 1.32], [1.98, 2.17]); D = np.array([[(s * (2.12 + .50 * np.sin(t)), y, zb(y) + (2.59 - zb(y)) * np.cos(t)) for y in ys] for t in th]); k.plate(D if s > 0 else D[:, ::-1], 'paint', 'red', .022)
        F = np.array([[(s * (2.035 + .05 * np.sin(np.pi * u)), y, 2.50 - .52 * u) for y in np.linspace(Y - .22, Y + .24, 3)] for u in np.linspace(0, 1, 5)]); k.plate(F if s > 0 else F[:, ::-1], 'paint', 'red', .014)
        for y in (Y - .55, Y + .85): k.tube(L((2.10, y, 2.56)), L((2.50, y, 2.30)), .016, 'metal', 8)
    return np.concatenate(k.T)


def shape(V, SW, clip):
    """повертає функцію для pre: сітка бази -> сітка зі справжніми кромками, соплами й стійками"""
    def f(T):
        near = len(T) > 12000; c = V.parts(T); P = T[..., :3]; n = c.max() + 1; lo, hi = np.full((n, 3), 1e9), np.full((n, 3), -1e9); np.minimum.at(lo, c, P.min(1)); np.maximum.at(hi, c, P.max(1)); a0 = np.where(lo[:, 0] * hi[:, 0] > 0, np.minimum(np.abs(lo[:, 0]), np.abs(hi[:, 0])), 0); a1 = np.maximum(np.abs(lo[:, 0]), np.abs(hi[:, 0]))
        far_ = lambda y, z: np.array([np.hypot(P[c == i][..., 1] - y, P[c == i][..., 2] - z).max() for i in range(n)])
        noseg = (a1 < .25) & (lo[:, 1] > 2.1) & (hi[:, 1] < 3.5) & (hi[:, 2] < 2.45) & (lo[:, 2] < 1.6); noseg &= ~((far_(3.0, .335) < .365) & (a1 < .135))
        main = (a0 > 1.55) & (a1 < 2.42) & (lo[:, 1] > -3.45) & (hi[:, 1] < -1.30) & (hi[:, 2] < 2.54); main &= ~((far_(-2.72, .505) < .54) & (a0 > 1.96))
        slit = (a0 > 1.8) & (a1 < 1.92) & (lo[:, 2] > 1.25) & (hi[:, 2] < 2.05) & (hi[:, 1] < -4.3) & (hi[:, 1] > -4.6); drop = noseg | main | slit; print('  Су-27: старих стійок прибрано, граней', drop[c].sum()); T = T[~drop[c]]; c = c[~drop[c]]; P = T[..., :3]; x = np.abs(P[..., 0])
        stab = ((a0 > 1.7) & (a1 > 4.5) & (hi[:, 1] < -5.5) & (hi[:, 2] < 2.2))[c]; T = profile(T, (0, 1, 2), stab, .040, .095, None, clip); P = T[..., :3]; x = np.abs(P[..., 0])
        z_ = (x.max(1) > 2.10) & (x.min(1) < 2.10) & (P[..., 2].min(1) > 2.40) & (P[..., 2].max(1) < 2.80) & (P[..., 1].min(1) > -6.4) & (P[..., 1].max(1) < .75); A, B = clip(T[z_], lambda v: np.abs(v[..., 0]) - 2.10); T = np.concatenate([A, B, T[~z_]]); P = T[..., :3]; x = np.abs(P[..., 0])
        wing = (x.min(1) > 2.099) & (P[..., 2].min(1) > 2.40) & (P[..., 2].max(1) < 2.80) & (P[..., 1].min(1) > -6.4) & (P[..., 1].max(1) < .75); cw = V.parts(T); size = np.bincount(cw, wing); big = np.ptp(np.where(True, x, 0), axis=1)
        k = np.zeros(cw.max() + 1); np.maximum.at(k, cw, x.max(1)); l = np.full(cw.max() + 1, 1e9); np.minimum.at(l, cw, x.min(1)); wing &= (k[cw] - l[cw]) > .3; T = new_wing(T, wing, near); P = T[..., :3]; x = np.abs(P[..., 0])
        big = np.bincount(V.parts(T))[V.parts(T)] > 200; z_ = (x.min(1) > 1.79) & (x.max(1) < 1.96) & big & (P[..., 1].max(1) < -2.0); A, B = clip(T[z_], lambda v: v[..., 2] - 2.70); T = np.concatenate([A, B, T[~z_]]); P = T[..., :3]; x = np.abs(P[..., 0])
        cw = V.parts(T); s0 = np.bincount(cw)[cw] > 200; fin = s0 & (x.min(1) > 1.79) & (x.max(1) < 1.96) & (P[..., 2].min(1) > 2.699) & (P[..., 1].max(1) < -2.5) & (P[..., 1].min(1) > -7.6); T = profile(T, (2, 1, 0), fin, .040, .105, (2.70, 3.0), clip); P = T[..., :3]; x = np.abs(P[..., 0])
        z_ = (x.min(1) > 1.79) & (x.max(1) < 1.93) & (P[..., 1].max(1) < -4.3) & (P[..., 1].min(1) > -7.6) & (P[..., 2].min(1) < 1.95); A, B = clip(T[z_], lambda v: v[..., 2] - 1.95); T = np.concatenate([A, B, T[~z_]]); P = T[..., :3]; x = np.abs(P[..., 0])
        ven = (x.min(1) > 1.79) & (x.max(1) < 1.93) & (P[..., 2].max(1) < 1.951) & (P[..., 1].max(1) < -4.3) & (P[..., 1].min(1) > -7.6); T = profile(T, (2, 1, 0), ven, .030, .055, None, clip); print('  кіль, гребінь, граней', fin.sum(), ven.sum())
        G = gear(V, SW, near); G[..., 7] = 1 - (1 - G[..., 7]) / V.KV; print('  стійки, граней', len(G)); return np.concatenate([nozzle(T, clip), G])
    return f
