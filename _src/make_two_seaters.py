"""Навчально-бойові спарки: aircraft/su27ub_*, su25ub_*, mig21um_*.

Основа - готові одномісні моделі бібліотеки (make_su27.py, make_su25.py, make_mig21.py; джерела й ліцензії там же): сітка й текстури з бібліотеки, GLB не потрібні.
Нове: оболонка з ліхтарем на дві кабіни й гаргротом, ванна кабіни, дві приладові дошки, крісла, для кожного типу свої кілі.
Профіль ліхтаря знято з фото Commons (лише огляд): камеру фото відтворено за спільними з одномісним точками (ніс, колеса, стик обтічника).
Стара обшивка в межах оболонки відрізана рівно по лінії ZB(y). Атлас: рідний стиснуто у верхні 3/4, унизу смуга оболонки.
Осі: x праворуч, y ніс, z вгору, метри. Запуск: python make_two_seaters.py [тека виводу] [su27ub su25ub mig21um]   (без аргументу пише в _src/_tmp)"""
import os
import sys

ONLY = sys.argv[2:]; sys.argv = sys.argv[:2]
import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

import make_su17_variants as V
import su27_shape
from library_paths import LIBRARY, object_path, texture_path
from make_su17_variants import KV, N, PNG, STRIP, box, cloud, line, mesh, nml, parts, quad, squeeze, surf, tidy
from xpobj import write_obj8

SW = {k: (3800 + (i % 2) * 140, 3092 + (i // 2) * 140, 120, 120) for i, k in enumerate(('tub', 'dash', 'black', 'metal', 'cloth', 'belt', 'paint', 'green', 'lens', 'white', 'red', 'low', 'leg', 'dark'))}
rng = np.random.default_rng(27)


BASES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_tmp', 'bases')           # вихід make_su27.py і make_mig21.py до make_single_canopies.py (той переписує su27_*, mig21_*)


def base_path(*p): q = os.path.join(BASES, *p); return q if os.path.exists(q) else os.path.join(LIBRARY, *p)
def img(name): return np.array(Image.open(base_path('textures', name)).convert('RGBA'))


def load(name):
    V_, I, S = [], [], []
    for l in open(base_path('objects', 'aircraft', '%s.obj' % name), encoding='utf-8'):
        if l.startswith('VT'): V_.append([float(q) for q in l.split()[1:9]])
        elif l.startswith('IDX'): I += [int(q) for q in l.split()[1:]]
        elif l.startswith('TRIS'): S.append([int(q) for q in l.split()[1:3]])
    a = np.array(V_); a = np.stack([a[:, 0], -a[:, 2], a[:, 1], a[:, 3], -a[:, 5], a[:, 4], a[:, 6], a[:, 7]], 1); T = a[np.array(I).reshape(-1, 3)[:, [0, 2, 1]]]
    return [T[p // 3:(p + n) // 3] for p, n in S]


class Tab:
    """таблиця (y, значення); lin - ламана, інакше монотонна крива"""
    def __init__(s, t, lin=False): a = np.array(sorted(t), float); s.a = a; s.f = (lambda y: np.interp(y, a[:, 0], a[:, 1])) if lin else PchipInterpolator(a[:, 0], a[:, 1], extrapolate=False); s.lin = lin
    def __call__(s, y): return s.f(np.clip(y, s.a[0, 0], s.a[-1, 0]))


def clip(T, f):
    """ріже трикутники площиною f(вершини) = 0; повертає (частина f >= 0, частина f < 0)"""
    d = f(T); pos, neg = (d >= -1e-7).all(1), (d <= 1e-7).all(1) & ~(d >= -1e-7).all(1); A, B = [T[pos]], [T[neg]]
    for t, e in zip(T[~pos & ~neg], d[~pos & ~neg]):
        for s, O in ((1, A), (-1, B)):
            R = []
            for i in range(3):
                j = (i + 1) % 3
                if e[i] * s >= 0: R.append(t[i])
                if e[i] * e[j] < 0: R.append(t[i] + (t[j] - t[i]) * e[i] / (e[i] - e[j]))
            for k in range(1, len(R) - 1): O.append(np.array([[R[0], R[k], R[k + 1]]]))
    return np.concatenate(A), np.concatenate(B)


class Outline:
    """півширина рідної обшивки на висоті z у перерізі y (лише велика деталь - фюзеляж)"""
    def __init__(s, T, y0, y1, z0, z1, xm):
        s.y = np.arange(y0, y1 + .01, .08); s.z = np.arange(z0, z1 + .01, .02); s.g = np.zeros((len(s.y), len(s.z)))
        for i, y in enumerate(s.y):
            d = T[..., 1] - y; k = (d.min(1) < 0) & (d.max(1) > 0); q = []
            for t, e in zip(T[k], d[k]):
                p = [t[a, :3] + (t[b, :3] - t[a, :3]) * e[a] / (e[a] - e[b]) for a, b in ((0, 1), (1, 2), (2, 0)) if e[a] * e[b] < 0]
                if len(p) == 2 and np.abs([v[0] for v in p]).max() < xm: q.append(p)
            q = np.array(q)
            if not len(q): continue
            for j, z in enumerate(s.z):
                e = q[..., 2] - z; m = e[:, 0] * e[:, 1] < 0
                if m.any(): s.g[i, j] = np.abs(q[m, 0, 0] + (q[m, 1, 0] - q[m, 0, 0]) * e[m, 0] / (e[m, 0] - e[m, 1])).max()
    def __call__(s, y, z):
        i = np.clip((y - s.y[0]) / .08, 0, len(s.y) - 1.001); j = np.clip((z - s.z[0]) / .02, 0, len(s.z) - 1.001); a, b = i.astype(int), j.astype(int); u, v = i - a, j - b; g = s.g
        return (g[a, b] * (1 - u) + g[a + 1, b] * u) * (1 - v) + (g[a, b + 1] * (1 - u) + g[a + 1, b + 1] * u) * v


class Hull:
    """оболонка: стінка від лінії ZB до порога ZS, далі дуга ліхтаря; до країв плавно переходить у рідну обшивку"""
    def __init__(s, S, T):
        s.S = S; s.y0, s.y1 = S['y']; s.top, s.zs, s.ws = Tab(S['top']), Tab(S['sill']), Tab(S['ws']); s.zb = Tab(S['zb'], True); s.n = Tab(S.get('n', [(0, 2.15), (1, 2.15)])); s.wt = Tab(S['blend'])
        s.out = Outline(T, s.y1 - .2, s.y0 + .2, min(v for _, v in S['zb']) - .05, max(v for _, v in S['top']) + .1, S['xm'])
    def __call__(s, y, t):
        """t: 0 правий край .. 1 лівий"""
        q = np.abs(t - .5) * 2; k = .34; zb, zs, zt, ws = s.zb(y), s.zs(y), s.top(y), s.ws(y); wb = s.out(y, zb) + .002; a = np.clip((1 - q) / k, 0, 1); b = np.clip((q / (1 - k)), 0, 1) * np.pi / 2; n = s.n(y)
        xl = wb + (ws - wb) * a + .035 * s.S.get('bulge', 1) * np.sin(a * np.pi) * (wb > ws); zl = zb + (zs - zb) * a; xu = ws * np.sin(b) ** (2 / n); zu = zs + (zt - zs) * np.cos(b) ** (2 / n); up = q <= 1 - k
        x, z = np.where(up, xu, xl), np.where(up, zu, zl); tb = s.rtop(y); zr = zb + (z - zb) / np.maximum(zt - zb, 1e-3) * (tb - zb); xr = s.out(y, np.minimum(zr, tb - .004)) * np.clip((tb - zr) / .02, 0, 1) ** .5 + .003; w = s.wt(y); return np.sign(t - .5) * -(x + (xr - x) * w) * (np.abs(t - .5) > 1e-9), z + (zr - z) * w
    def rtop(s, y):
        """верх рідної обшивки"""
        if not hasattr(s, '_r'): s._r = np.array([s.out.z[g > 0].max() if (g > 0).any() else s.out.z[0] for g in s.out.g])
        return np.interp(y, s.out.y, s._r)
    def tris(s, ny, nt, a, b, inner=False):
        x, r, w, h = STRIP; kn = [v[0] for v in s.S['zb'] if b < v[0] < a]; y = np.unique(np.r_[np.linspace(b, a, ny), kn])[::-1]; k = .34 / 2; m = max(3, nt // 6); t = np.unique(np.r_[np.linspace(0, k, m), np.linspace(k, 1 - k, nt - 2 * m), np.linspace(1 - k, 1, m)].round(6)); yy, tt = np.meshgrid(y, t, indexing='ij'); X, Z = s(yy, tt); uv = np.stack([x + (s.y0 - yy) / (s.y0 - s.y1) * w, r + tt * h], 2); P = np.stack([X, yy, Z], 2)
        T = surf(P, uv); q = np.cross(T[:, 1, :3] - T[:, 0, :3], T[:, 2, :3] - T[:, 0, :3])
        if np.median(q[:, 2]) < 0: T = surf(P, uv, flip=True)
        if inner: T = T[:, ::-1].copy(); T[..., 3:6] *= -1; T[..., :3] += T[..., 3:6] * .007
        return T


def cut(T, H):
    """прибирає рідну обшивку під оболонкою"""
    xm = H.S['xm']; P = T[..., :3]; far = (P[..., 1].min(1) >= H.y0) | (P[..., 1].max(1) <= H.y1) | (np.abs(P[..., 0]).min(1) > xm) | (P[..., 2].max(1) < min(v for _, v in H.S['zb'])); keep, T = [T[far]], T[~far]
    a, T = clip(T, lambda q: q[..., 1] - H.y0 + .03); keep.append(a); a, T = clip(T, lambda q: H.y1 + .03 - q[..., 1]); keep.append(a)
    for (ya, _), (yb, _) in zip(H.S['zb'], H.S['zb'][1:]):                                       # ламана ZB: по одному прольоту
        T, m = clip(T, lambda q: (yb if yb < ya else ya) - q[..., 1]) if yb > min(v[0] for v in H.S['zb']) else (T[:0], T); a, b = clip(m, lambda q: H.zb(q[..., 1]) - q[..., 2]); keep.append(a)
    return np.concatenate(keep)


def seat(y, z, k=1., head=1.):
    """катапультне крісло: напрямні, спинка, заголовник, чаша, подушка, прив'язні ремені; (y, z) - стик спинки й подушки"""
    B, C, M, E, Q = (SW[q] for q in ('black', 'cloth', 'metal', 'belt', 'low')); b = lambda x0, x1, y0, y1, z0, z1, r: box(x0 * k, x1 * k, y + y0, y + y1, z + z0, z + z1, r)
    def pad(x, y0, y1, z0, z1, r, c=.05):                                                  # подушка зі зрізаними кутами
        P = [(-x + c, z0), (x - c, z0), (x, z0 + c), (x, z1 - c), (x - c, z1), (-x + c, z1), (-x, z1 - c), (-x, z0 + c)]; F = [(p[0] * k, y + y1, z + p[1]) for p in P]; G = [(p[0] * k * 1.04, y + y0, z + p[1]) for p in P]; m = np.mean(F + G, 0)
        return np.concatenate([lit([F[i], F[(i + 1) % 8], G[(i + 1) % 8], G[i]], r, (np.array(F[i]) + F[(i + 1) % 8]) / 2 - m * (1, 0, 1) - (0, y + y1, 0)) for i in range(8)] + [lit([F[0], F[i], F[i + 1], F[0]], r, (0, 1, 0)) for i in range(1, 7)] + [lit([G[0], G[i], G[i + 1], G[0]], r, (0, -1, 0)) for i in range(1, 7)])
    h = .62 + .24 * head; o = [b(-.24, .24, -.10, .46, -.30, .02, Q), pad(.20, .02, .10, .10, .62, C), b(-.19, .19, .04, .44, .02, .09, C), pad(.22, -.13, .03, .0, .64, Q), pad(.155, -.13, .05, .60, h, B, .06), pad(.115, .05, .10, .64, h - .03, C, .05), b(-.20, -.155, -.17, -.12, -.2, h - .06, B), b(.155, .20, -.17, -.12, -.2, h - .06, B), b(-.27, -.21, -.05, .42, -.02, .17, B), b(.21, .27, -.05, .42, -.02, .17, B)]
    for s in (-1, 1): o += [b(min(s * .06, s * .10), max(s * .06, s * .10), .10, .108, .14, .60, E), b(min(s * .06, s * .10), max(s * .06, s * .10), .09, .40, .09, .098, E)]
    o.append(b(-.04, .04, .40, .47, .05, .15, SW['red'])); T = np.concatenate(o); T[..., 1] -= .20 * np.clip(T[..., 2] - z, 0, 2); return T


def lit(p, r, d):
    """чотирикутник, повернутий лицем у бік d"""
    p = [np.array(v, float) for v in p]; k = np.cross(p[2] - p[0], p[3] - p[1]); return quad(*(p if k @ np.array(d, float) >= 0 else [p[1], p[0], p[3], p[2]]), r)


def cockpit(H):
    """ванна, борти з полицями, дошки з козирками, крісла"""
    S = H.S; ya, yb, zf = S['tub']; ys = np.linspace(yb, ya, 13); U, B, D = SW['tub'], SW['black'], SW['dash']; o = []; g = S.get('wall', .035)
    for s in (1, -1):
        for a, b in zip(ys, ys[1:]):
            xa, xb = H.ws(a) - g, H.ws(b) - g; za, zb = H.zs(a) - .004, H.zs(b) - .004; o.append(lit([(s * xa, a, za), (s * xb, b, zb), (s * xb * .94, b, zf), (s * xa * .94, a, zf)], U, (-s, 0, 0))); o.append(lit([(s * xa, a, za), (s * (H.ws(a) - .004), a, za), (s * (H.ws(b) - .004), b, zb), (s * xb, b, zb)], B, (0, 0, 1)))
            if a > yb + .1 and b < ya - .5: w = min(xa, xb) * .95; o.append(box(min(s * w, s * (w - .13)), max(s * w, s * (w - .13)), a, b, zf, min(za, zb) - .30, B))
    w = lambda y: H.ws(y) * .97; o += [lit([(-w(yb), yb, zf), (w(yb), yb, zf), (w(ya), ya, zf), (-w(ya), ya, zf)], B, (0, 0, 1))]
    for y, d, c in ((yb, 1, SW['low']), (ya, -1, B)):                                                    # задня перегородка на весь переріз ліхтаря й передня
        t = np.linspace(.17, .83, 15); X, Z = H(np.full(15, y), t); m = H.zs(y); P = [(x * .985, y, m + (z - m) * .985) for x, z in zip(X, Z)]; o += [lit([(0, y, m), p, q, (0, y, m)], c, (0, d, 0)) for p, q in zip(P, P[1:])] + [lit([(-w(y), y, zf), (w(y), y, zf), (w(y), y, m + .002), (-w(y), y, m + .002)], c, (0, d, 0))]
    a = np.linspace(-90, 90, 11) * np.pi / 180
    for y, z, d, r in S['dash']:                                                                # (y дошки, верх козирка, довжина, півширина): суцільний короб під козирком
        def sec(y_, m, h): r_ = min(r * m, H.ws(y_) - g - .012); return np.array([(-r_, y_, zf)] + [(np.sin(t) * r_, y_, z - .12 + h + .12 * np.cos(t)) for t in a] + [(r_, y_, zf)])
        Q = [sec(y - .09, 1, 0), sec(y + d * .45, .97, -.015), sec(y + d * .8, .86, -.05), sec(y + d, .7, -.11)]; mid = np.array([0, y, z - .3])
        for p, q in zip(Q, Q[1:]):
            for i in range(len(a) + 1): c = [p[i], p[i + 1], q[i + 1], q[i]]; o.append(lit(c, B, np.mean(c, 0) - mid - (0, np.mean(c, 0)[1] - y, 0)))
        o += [lit([Q[-1][0], Q[-1][-1], Q[-1][len(a)], Q[-1][1]], B, (0, 1, 0)), lit([Q[0][0], Q[0][-1], Q[0][len(a)], Q[0][1]], D, (0, -1, 0))] + [lit([(0, y - .09, z - .12), Q[0][i + 1], Q[0][i + 2], (0, y - .09, z - .12)], B, (0, -1, 0)) for i in range(len(a) - 1)]
        o += [box(-.045, .045, y - .05, y + .08, z - .02, z + .05, B), box(-.012, .012, y - .42, y - .39, zf, zf + .42, SW['metal']), box(-.025, .025, y - .44, y - .38, zf + .40, zf + .52, B)]
    for a in S['seats']: o.append(seat(*a))
    T = np.concatenate(o); T = T[np.linalg.norm(np.cross(T[:, 1, :3] - T[:, 0, :3], T[:, 2, :3] - T[:, 0, :3]), axis=1) > 2e-6]; k = np.cross(T[:, 1, :3] - T[:, 0, :3], T[:, 2, :3] - T[:, 0, :3]); T[..., 3:6] = (k / np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1e-9))[:, None]; return T


def rmin(*d, r=.09):
    """мінімум відстаней із заокругленим кутом радіуса r"""
    a = d[0]
    for b in d[1:]: k = (a < r) & (b < r); a = np.where(k, r - np.hypot(r - np.minimum(a, r), r - np.minimum(b, r)), np.minimum(a, b))
    return a


def classes(T, tex, P, pal, cell, H):
    """плями оболонки продовжують плями рідної обшивки; cell > 0 - цифровий візерунок із клітинками"""
    q = T[(np.abs(T[..., 0]).max(1) < H.S['xm'] + .4) & (T[..., 1].max(1) < H.y0 + .6) & (T[..., 1].min(1) > H.y1 - .8) & (T[..., 2].min(1) > min(v for _, v in H.S['zb']) - .5)]; a = np.linalg.norm(np.cross(q[:, 1, :3] - q[:, 0, :3], q[:, 2, :3] - q[:, 0, :3]), axis=1); i = rng.choice(len(q), 120000, p=a / a.sum()); u, v = rng.random((2, 120000)); f = u + v > 1; u[f], v[f] = 1 - u[f], 1 - v[f]
    s = q[i, 0] * (1 - u - v)[:, None] + q[i, 1] * u[:, None] + q[i, 2] * v[:, None]; c = tex[((1 - s[:, 7]) * N).astype(int) % N, (s[:, 6] * N).astype(int) % N, :3].astype(np.float32); pal = np.array(pal, np.float32); l = c.mean(1) + 1
    d = np.stack([np.abs(c / l[:, None] - k / (k.mean() + 1)).sum(1) * 3 + np.abs(np.log(l / (k.mean() + 1))) for k in pal], 1); k = d.argmin(1); ok = (d.min(1) < .5) & (s[:, 5] > -.2); s, k, c = s[ok], k[ok], c[ok]; col = np.array([np.median(c[k == j], 0) if (k == j).sum() > 50 else pal[j] for j in range(len(pal))], np.float32); print('  кольори плям', col.round().tolist(), np.bincount(k, minlength=len(pal)).tolist()); tr = cKDTree(s[:, :3])
    if cell:
        G = np.floor(P / cell); u, inv = np.unique(G.reshape(-1, 3), axis=0, return_inverse=True); n = tr.query((u + .5) * cell, k=5)[1]; vote = np.stack([(k[n] == j).sum(1) for j in range(len(pal))], 1); return col[vote.argmax(1)][inv.reshape(P.shape[:2])]
    if cell < 0:                                                                             # уламки: клітинки Вороного, кожна однією фарбою
        q = P.reshape(-1, 3)[rng.choice(P.shape[0] * P.shape[1], 6000)]; e = []
        for p in q:
            if not e or np.linalg.norm(np.array(e) - p, axis=1).min() > -cell: e.append(p)
        n = tr.query(np.array(e), k=60)[1]; vote = np.stack([(k[n] == j).sum(1) for j in range(len(pal))], 1); j = vote.argmax(1)[cKDTree(np.array(e)).query(P.reshape(-1, 3).astype(np.float32))[1]].reshape(P.shape[:2]); return cv2.GaussianBlur(col[j], (0, 0), .8)
    if len(pal) == 1: return np.broadcast_to(col[0], P.shape).astype(np.float32).copy()
    g = cv2.resize(P.astype(np.float32), (930, 240), interpolation=cv2.INTER_AREA); n = tr.query(g.reshape(-1, 3), k=30)[1]; vote = np.stack([(k[n] == j).mean(1) for j in range(len(pal))], 1).reshape(240, 930, -1).astype(np.float32); vote = cv2.resize(cv2.GaussianBlur(vote, (0, 0), 2), P.shape[1::-1], interpolation=cv2.INTER_CUBIC); w = np.exp((vote - vote.max(2, keepdims=True)) / .03); return (w / w.sum(2, keepdims=True)) @ col


def build(S):
    near, _, far, _ = load(S['base']); near, far = (S.get('pre', lambda T: T)(T) for T in (near, far)); c = parts(near); drop = np.zeros(len(near), bool); y0, y1 = S['y']; big = np.bincount(c); by0, by1, bz = S['old']; skin = np.zeros(len(near), bool)
    for i in np.unique(c):
        m = c == i; q = near[m][..., :3].reshape(-1, 3); lo, hi = q.min(0), q.max(0)
        if lo[1] > by0 and hi[1] < by1 and lo[2] > bz and np.abs(q[:, 0]).max() < .60 and big[i] < 900: drop |= m                                # рідна кабіна й рами ліхтаря
        elif big[i] >= S.get('skin', 300) and lo[1] < y1 + .5: skin |= m
    print(S['name'], 'деталей рідної кабіни прибрано, граней', drop.sum(), 'обшивка', skin.sum()); H = Hull(S, near[skin]); ga, gb = S['glass']
    fix = S.get('fix', lambda T: T); old, oldf = fix(cut(near[~drop], H)), fix(cut(far, H)); extra = [squeeze(q) if s else q for s, q in S.get('extra', lambda H, n: [])(H, near)]
    body = [H.tris(max(3, int((y0 - ga) / .07)), 41, y0, ga), H.tris(int((gb - y1) / .09), 41, gb, y1)]; can, inn = H.tris(int((ga - gb) / .065), 49, ga, gb), H.tris(int((ga - gb) / .065), 49, ga, gb, True); near2 = np.concatenate([squeeze(old), cockpit(H)] + body + extra)
    far2 = np.concatenate([squeeze(oldf), H.tris(3, 13, y0, ga), H.tris(6, 13, gb, y1)] + [cockpit(H)[::1]][:0]); x, r, W, Q = STRIP; ys = [quad((-.4, gb, S['tub'][2]), (.4, gb, S['tub'][2]), (.4, ga, S['tub'][2]), (-.4, ga, S['tub'][2]), SW['black'])]; far2 = np.concatenate([far2] + ys + [seat(*a)[:72] for a in S['seats']]); canf = H.tris(9, 13, ga, gb)
    yy, tt = np.meshgrid(y0 - (np.arange(W) + .5) / W * (y0 - y1), (np.arange(Q) + .5) / Q); PX, PZ = H(yy, tt); P = np.stack([PX, yy, PZ], 2); g = S['mask'](np.abs(PX), yy, PZ, H).astype(np.float32); g[(yy > ga - .01) | (yy < gb + .01)] = -9; px = W / (y0 - y1); al = np.clip(g * px + .5, 0, 1); py = Q / 2.4
    L, R = np.zeros((Q, W), np.float32), np.zeros((Q, W), np.float32); fr = S['frames']
    for q in fr: L = np.maximum(L, line((yy - q) * px, 1.2)); R = np.maximum(R, ((np.abs(yy - q - .035) * px < 1.3) | (np.abs(yy - q + .035) * px < 1.3)) * ((tt * Q) % 15 < 2.6))
    for q in np.arange(y1 + .1, y0, .24): R = np.maximum(R, (np.abs(yy - q) * px < 1.2) * ((tt * Q) % 15 < 2.4) * .55)
    L = np.maximum(L, S['lines'](np.abs(PX), yy, PZ, H, px))
    for ya, yb, za, zb in S.get('hatch', ()): d = np.maximum(np.abs(yy - (ya + yb) / 2) - (ya - yb) / 2, np.abs(PZ - (za + zb) / 2) - (zb - za) / 2); L = np.maximum(L, line(d * px, 1.1)); R = np.maximum(R, (np.abs(d + .02) * px < 1.3) * (((yy + PZ) * px) % 14 < 3) * .8)
    L *= 1 - al; R *= 1 - al; hg = -L * 1.4 - R * .35 + np.clip(1 - np.abs(g + .02) / .02, 0, 1) * .6; src = img(S['base_nml']).astype(np.float32); h2 = N // 2; M = np.zeros((h2, h2, 4), np.uint8); M[..., :2] = 128; M[..., 3] = 60; M[:int(h2 * KV)] = cv2.resize(src, (h2, int(h2 * KV)), interpolation=cv2.INTER_AREA).clip(0, 255)
    pad = lambda a, p=12: np.pad(a, ((p, p), (p, p)) + ((0, 0),) * (a.ndim - 2), 'edge'); n = pad(nml(hg, np.where(al > .5, 245, 92.))).astype(np.float32); M[(r - 12) // 2:(r + Q + 12) // 2, (x - 12) // 2:(x + W + 12) // 2] = cv2.resize(n, (n.shape[1] // 2, n.shape[0] // 2), interpolation=cv2.INTER_AREA)
    a, b, w, h = SW['lens']; M[b // 2:(b + h) // 2, a // 2:(a + w) // 2, 3] = 245; a, b, w, h = SW['metal']; M[b // 2:(b + h) // 2, a // 2:(a + w) // 2, 2:] = (160, 150); Image.fromarray(M).save(texture_path(S['name'] + '_NML.png'), compress_level=PNG)
    for v, (base, pal, cell, paint, frame) in S['liv'].items():
        t0 = S.get('repaint', lambda t, *a: t)(img(base + '.png'), near, v); col = classes(near, t0, P, pal, cell, H); col = S.get('over', lambda c, *a: c)(col, np.abs(PX), yy, PZ, v); col = col * (1 + cloud(Q, W, 60) * .03 + cloud(Q, W, 12) * .012)[..., None] * (1 - .5 * L - .2 * R)[..., None]
        if frame is not None: k = np.clip((g + S.get('fw', .05)) * px, 0, 1)[..., None] * (yy < ga) [..., None] * (yy > gb)[..., None]; col = col * (1 - k) + np.array(frame, np.float32) * k
        for (dy, dz, sz) in S.get('warn', ()):                                                  # трикутник катапульти на обох бортах
            t = V_WARN((yy - dy) / sz, (PZ - dz) / sz); col = np.where((t[..., 3:] > 0) & (tt < .4)[..., None] | (t[..., 3:] > 0) & (tt > .6)[..., None], t[..., :3], col)
        e = np.clip(1 - np.abs(g + .007) / .007, 0, 1)[..., None]; col = col * (1 - e * .75) + np.array((38, 40, 40), np.float32) * e * .75; gc = np.array((150, 168, 176), np.float32) * (1 + .10 * np.clip((PZ - H.zs(yy) - .3) / .3, -1, 1))[..., None]; m = al[..., None]; col = col * (1 - m) + gc * m; A = 255 - al * (255 - 46)
        out = np.zeros((N, N, 4), np.uint8); out[..., :3] = (70, 72, 70); out[..., 3] = 255; out[:int(N * KV)] = cv2.resize(t0, (N, int(N * KV)), interpolation=cv2.INTER_AREA); out[r - 12:r + Q + 12, x - 12:x + W + 12] = pad(np.dstack([col, A])).clip(0, 255)
        for k, q in dict(tub=S.get('tubc', (96, 128, 132)), dash=(58, 66, 68), black=(27, 28, 29), metal=(120, 124, 126), cloth=(62, 72, 56), belt=(150, 142, 118), paint=paint, green=S.get('belly', {}).get(v, (58, 104, 70)), lens=(30, 38, 48), white=(196, 200, 198), red=(168, 40, 34), low=(48, 52, 54), leg=(158, 171, 172), dark=(92, 96, 100)).items(): a, b, w, h = SW[k]; out[b - 8:b + h + 8, a - 8:a + w + 8, :3] = (np.array(q) * (1 + rng.normal(0, .035, (h + 16, w + 16, 1)))).clip(0, 255)
        a, b, w, h = SW['dash']
        for i in range(5):
            for j in range(3): o = (a + 14 + i * 23, b + 22 + j * 30); cv2.circle(out, o, 10, (16, 17, 18, 255), -1, cv2.LINE_AA); cv2.circle(out, o, 10, (128, 132, 128, 255), 1, cv2.LINE_AA); cv2.line(out, o, (o[0] + 4, o[1] - 6), (212, 212, 200, 255), 1, cv2.LINE_AA)
        a, b, w, h = SW['tub']; cv2.line(out, (a, b + 60), (a + w, b + 60), (60, 80, 84, 255), 2); S.get('grille', True) and [cv2.rectangle(out, (a + 8 + i * 38, b + 70), (a + 36 + i * 38, b + 104), (52, 58, 60, 255), -1) for i in range(3)]
        Image.fromarray(out).save(texture_path('%s_%s.png' % (S['name'], v)), compress_level=PNG); L0, L1 = S['lod']; n2, bl, f2, fb = map(tidy, map(S.get('post', lambda T: T), (near2, np.concatenate([inn, can]), far2, canf))); print('  ', v, len(n2) + len(bl), len(f2) + len(fb))
        lod = lambda p, q, o, w_: (p, q, [(mesh(o), ['ATTR_no_blend\t0.5']), (mesh(w_), ['ATTR_blend'])]); write_obj8(object_path('aircraft/%s_%s.obj' % (S['name'], v)), [lod(0, L0, n2, bl), lod(L0, L1, f2, fb)], '../../textures/%s_%s.png' % (S['name'], v), '../../textures/%s_NML.png' % S['name'])


def V_WARN(u, v):
    """червоний трикутник вершиною вниз: u, v від центра в частках розміру"""
    o = np.zeros(u.shape + (4,), np.float32); T = lambda k: (v < .46 * k + .0) & (v > -.5 * k + np.abs(u) * 2 * .96)
    for k, c in ((1, (186, 40, 34)), (.72, (226, 226, 222)), (.42, (186, 40, 34))): m = T(k); o[m, :3] = c; o[m, 3] = 255
    return o


# ------------------------------------------------------------------ Су-27УБ
def su27_fix(T):
    """кілі спарки вищі: верх 6,36 м замість 5,95"""
    T = T.copy(); m = (np.abs(T[..., 0]).min(1) > 1.5) & (T[..., 1].max(1) < -2.5); q = T[m]; z = q[..., 2]; q[..., 2] = np.where(z > 3, 3 + (z - 3) * 1.139, z); T[m] = q; return T


def su27_mask(x, y, z, H):
    s = z - H.zs(y) - .02; up = np.clip((z - H.zs(y)) / .55, 0, 1); b1, b2, b3 = 5.98 + .14 * up, 4.88 + .10 * up, 3.50 + .22 * up ** 2
    return np.maximum(np.maximum(rmin(s, y - b1 - .045, r=.05), rmin(s, b1 - .045 - y, y - b2 - .045, r=.07)), rmin(s, b2 - .045 - y, y - b3 - .02, r=.20))


def su27_lines(x, y, z, H, px):
    up = np.clip((z - H.zs(y)) / .55, 0, 1); d = np.abs(z - H.zs(y) + .055); o = line(d * px, 1.5) * (y < 6.02) * (y > 2.75); o = np.maximum(o, line((y - 5.98 - .14 * up) * px, 1.5) * (z > H.zs(y) - .055)); return np.maximum(o, line((y - 2.75) * px, 1.5) * (z > H.zs(y) - .055))


def plate(poly, x, t, r, lean=0.):
    """пластина з обводом [(y, z)] опуклої форми, товщина t; lean - розвал: x росте вниз від верху"""
    zt = max(p[1] for p in poly); X = lambda z, e: x + (zt - z) * lean + e * t / 2; c = np.mean(poly, 0); n = len(poly); o = []
    for e in (1, -1): o += [lit([(X(p[1], e), *p) for p in (poly[0], poly[i], poly[i + 1], poly[0])], r, (e, 0, 0)) for i in range(1, n - 1)]
    for p, q in zip(poly, poly[1:] + poly[:1]): o.append(lit([(X(p[1], 1), *p), (X(q[1], 1), *q), (X(q[1], -1), *q), (X(p[1], -1), *p)], r, (0, *((np.array(p) + q) / 2 - c))))
    return np.concatenate(o)


def recolour(t, T, test, c):
    """перефарбовує в рідній текстурі ділянку граней T там, де test(точка) > 0"""
    m = np.zeros(t.shape[:2], np.float32); H_, W_ = m.shape
    for q in T:
        u, v = q[:, 6] % 1.0000001 * W_, (1 - q[:, 7] % 1.0000001) * H_; x0, x1, y0, y1 = int(max(u.min() - 2, 0)), int(min(u.max() + 3, W_)), int(max(v.min() - 2, 0)), int(min(v.max() + 3, H_)); d = (v[1] - v[2]) * (u[0] - u[2]) + (u[2] - u[1]) * (v[0] - v[2])
        if abs(d) < 1e-6 or x1 <= x0 or y1 <= y0: continue
        X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5); a = ((v[1] - v[2]) * (X - u[2]) + (u[2] - u[1]) * (Y - v[2])) / d; b = ((v[2] - v[0]) * (X - u[2]) + (u[0] - u[2]) * (Y - v[2])) / d; g = 1 - a - b; e = 2.5 / max(abs(d) ** .5, 1)
        P = a[..., None] * q[0, :3] + b[..., None] * q[1, :3] + g[..., None] * q[2, :3]; k = (a > -e) & (b > -e) & (g > -e) & (test(P) > 0); m[y0:y1, x0:x1] = np.maximum(m[y0:y1, x0:x1], k)
    m = cv2.GaussianBlur(m, (0, 0), .8)[..., None]; l = t[..., :3].astype(np.float32); f = np.clip(l.mean(2, keepdims=True) / np.maximum(cv2.GaussianBlur(l.mean(2), (0, 0), 12)[..., None], 1), .7, 1.2); t = t.copy(); t[..., :3] = (l * (1 - m) + np.array(c, np.float32) * f * m).clip(0, 255); return t


def rod(a, b, w, r):
    """брусок-стрижень від a до b, півширина w"""
    a, b = np.array(a, float), np.array(b, float); d = (b - a) / np.linalg.norm(b - a); u = np.cross(d, (1, 0, 0) if abs(d[0]) < .8 else (0, 0, 1)); u /= np.linalg.norm(u); v = np.cross(d, u); c = [(u * np.cos(t) + v * np.sin(t)) * w for t in np.arange(6) * np.pi / 3]
    o = [lit([a + p, a + q, b + q, b + p], r, p + q) for p, q in zip(c, c[1:] + c[:1])] + [lit([b + c[0], b + c[1], b + c[2], b + c[3]], r, d), lit([b + c[3], b + c[4], b + c[5], b + c[0]], r, d)]; return np.concatenate(o)


def cone(P, z, r, n=14):
    """тіло обертання вздовж y: [(y, радіус)] від носа до хвоста, вісь на висоті z"""
    a = np.arange(n + 1) * 2 * np.pi / n; o = []
    for (y0, r0), (y1, r1) in zip(P, P[1:]):
        for i, j in zip(a, a[1:]): o.append(lit([(np.cos(i) * r0, y0, z + np.sin(i) * r0), (np.cos(j) * r0, y0, z + np.sin(j) * r0), (np.cos(j) * r1, y1, z + np.sin(j) * r1), (np.cos(i) * r1, y1, z + np.sin(i) * r1)], r, (np.cos((i + j) / 2), 0, np.sin((i + j) / 2))))
    return np.concatenate(o)


def su27_extra(H, near):
    """штир антени на гаргроті й бокові приймачі повітряного тиску"""
    o = [rod((0, 1.88, 3.74), (0, 1.66, 3.95), .014, SW['white'])]
    for s in (1, -1): o += [rod((s * .50, 2.62, 3.42), (s * .72, 2.68, 3.46), .022, SW['paint']), rod((s * .72, 2.55, 3.46), (s * .73, 3.02, 3.49), .017, SW['metal'])]
    return [(False, np.concatenate(o))]


SU27UB = dict(name='su27ub', pre=su27_shape.shape(V, SW, clip), base='su27_blue', base_nml='su27_NML.png', lod=(250, 3500), y=(7.25, 1.4), xm=1.25, old=(3.7, 7.35, 2.5),
              zb=[(7.25, 2.95), (6.5, 2.97), (4.7, 3.02), (3.0, 3.10), (1.4, 3.10)], top=[(7.25, 3.15), (6.95, 3.24), (6.52, 3.50), (6.08, 3.73), (5.5, 3.96), (4.98, 4.11), (4.32, 4.20), (3.71, 4.21), (3.22, 4.14), (2.52, 3.96), (1.8, 3.74), (1.4, 3.65)],
              sill=[(7.25, 3.05), (6.95, 3.10), (6.03, 3.24), (4.89, 3.49), (3.86, 3.72), (3.5, 3.76), (2.9, 3.70), (2.2, 3.52), (1.4, 3.36)], ws=[(7.25, .20), (6.95, .24), (6.5, .35), (6.03, .415), (5.4, .45), (4.8, .465), (3.6, .47), (2.9, .45), (2.2, .42), (1.4, .4)],
              blend=[(7.25, 1), (7.0, .0), (3.0, 0), (1.5, 1), (1.4, 1)], glass=(7.0, 3.4), mask=su27_mask, lines=su27_lines, frames=(6.2, 5.4, 4.6, 3.8, 3.0, 2.2), fix=su27_fix, extra=su27_extra, tub=(7.01, 3.42, 2.62),
              dash=((6.22, 3.40, .46, .38), (4.72, 3.78, .34, .36)), seats=((5.34, 2.90, 1., 1.), (3.86, 3.22, 1., 1.)), warn=((5.35, 3.20, .17), (4.05, 3.48, .17)), hatch=((3.3, 2.95, 3.2, 3.42), (2.6, 2.2, 3.2, 3.38)),
              liv={'blue': ('su27_blue', [(128, 147, 166), (60, 106, 168), (112, 121, 128)], -.42, (128, 147, 166), (92, 108, 124)), 'pixel': ('su27_pixel', [(48, 98, 174), (92, 154, 206), (140, 150, 158)], .10, (92, 154, 206), (84, 128, 166))})

# ------------------------------------------------------------------ МіГ-21УМ
def mig21_pre(T, um=True):
    """планер основи видовжено (13,3 м від губи до сопла замість 12,3) і шасі стоїть зарано: довжина x 0,925, крило без змін, стійки назад, конус глибше, без ГШ-23"""
    T = T.copy(); P = T[..., :3]; x, y, z = np.abs(P[..., 0]), P[..., 1].copy(), P[..., 2]; all_ = lambda m: m.all(1)
    gun = all_((x < .085) & (y > 1.5) & (y < 2.5) & (z < .84)); leg = all_((x < .135) & (z < 1.07) & (y > 4.5) & (y < 5.4)); door = all_((x > .14) & (x < .32) & (z < 1.07) & (y > 4.5)); main = all_((x > .78) & (x < 1.55) & (z < 1.35) & (y > -.45) & (y < .6)); rods = all_((x > .57) & (x < 1.12) & (z > 1.08) & (z < 1.38) & (y > -.06) & (y < .27)) & (P[..., 2].max(1) - P[..., 2].min(1) + P[..., 1].max(1) - P[..., 1].min(1) < .45); cone = all_((x < .36) & (y > 4.7) & (z < 1.93) & (np.hypot(P[..., 0], z - 1.57) < .37))
    w = np.clip((x - .62) / .15, 0, 1) * (z > .95) * (z < 2) * (y < 2.4) * (y > -3.6); Y = y * (.925 + .075 * w); Y[leg] = y[leg] - 4.95 + 3.67; Y[door] = y[door] * .925 - .42; main |= rods; Y[main] = y[main] - .05 - 1.28; Y[cone] = y[cone] * .925 - .42; T[..., 1] = Y; T[door, :, 2] = 1.06 - (1.06 - z[door]) * .52
    if not um: return T[~door]
    fin = (x < .14) & (z > 3.86) & (Y < -4); TE = np.interp(z, (3.86, 4.2), (-6.93, -7.12)); a, b = np.interp(z, (3.87, 4.2), (-5.18, -6.48)), np.interp(z, (3.87, 4.2), (-5.18, -5.92)); T[..., 1] = np.where(fin, TE + (Y - TE) * (b - TE) / (a - TE), Y)
    keel = all_((x < .10) & (z < 1.22) & (y < -2.4)) & (z.min(1) < .97); return T[~gun & ~keel & ~door]


def mig21_repaint(t, near, v):
    """стулка носової ніші без плям; на сірому - темна радіопрозора верхівка кіля й сіро-зелений конус"""
    P = near[..., :3]; x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]; all_ = lambda m: m.all(1); yes = lambda p: np.ones(p.shape[:2]); t = recolour(t, near[all_((x > .14) & (x < .32) & (z < 1.07) & (y > 3.7))], yes, (142, 152, 158))
    if v == 'metal': t = recolour(t, near[all_((x < .14) & (y < -4.5) & (z > 3.0))], lambda p: p[..., 2] - 3.80, (72, 90, 72)); t = recolour(t, near[all_((np.hypot(P[..., 0], z - 1.57) < .37) & (y > 3.9) & (z < 1.93))], yes, (66, 74, 70))
    return t


def mig21_mask(x, y, z, H):
    s = z - H.zs(y) - .025; up = np.clip((z - H.zs(y)) / .42, 0, 1); f = np.interp(y, (3.3, 4.1), (.17, .11))
    w1 = np.maximum(rmin(f - .012 - x, y - 3.29 - .10 * up - .03, 4.02 - y, r=.03), rmin(x - f - .012, y - 3.29 - .10 * up - .03, s, r=.04))                                      # лобове скло з двома стулками
    return np.where((x < .07) & (y > 1.64) & (y < 2.02), -.5, np.maximum(w1, np.maximum(rmin(s, 3.25 + .08 * up - .03 - y, y - 2.16, r=.06), rmin(s, 2.01 - y, y - 1.03, r=.06))))


def mig21_lines(x, y, z, H, px):
    s = H.zs(y) - .035; up = np.clip((z - H.zs(y)) / .42, 0, 1); o = line((z - s) * px, 1.6) * (y < 3.29) * (y > .95)
    for q in (2.085, .95): o = np.maximum(o, line((y - q) * px, 1.8) * (z > s))
    return np.maximum(o, line((y - 3.27 - .09 * up) * px, 1.8) * (z > s))


def mig21_extra(H, near):
    """перископ інструктора на другій стулці, ручки й петлі ліхтарів, ножова антена на гаргроті"""
    B, M, W = SW['black'], SW['metal'], SW['paint']; zt = float(H.top(1.82)); o = [plate([(1.98, zt - .02), (2.03, zt + .10), (1.97, zt + .13), (1.72, zt + .02), (1.70, zt - .02)], 0, .13, W), plate([(2.0, zt + .015), (2.035, zt + .095), (2.03, zt + .10), (1.99, zt + .015)], 0, .10, SW['lens']),
         plate([(-1.88, 2.66), (-2.10, 3.02), (-2.18, 3.02), (-2.05, 2.66)], 0, .025, W), plate([(-2.85, 1.10), (-2.88, .90), (-3.0, .77), (-3.25, .69), (-3.6, .69), (-4.8, .87), (-5.7, 1.05), (-5.72, 1.22), (-4.2, 1.20)], 0, .045, W), cone([(-6.98, .006), (-7.18, .046), (-7.41, .060), (-7.58, .058), (-7.72, .044), (-7.84, .012)], 4.11, W), plate([(-6.44, 3.585), (-6.46, 3.64), (-6.955, 3.64), (-6.925, 3.585)], 0, .008, W)]      # обтічник на кілі; закладка щілини над кермом
    return [(False, np.concatenate(o + mig21_doors(H) + [box(-.03, .03, .60, .72, 2.74, 2.80, W)] + mig21_latches(H, (2.95, 2.45, 1.75, 1.25), (2.65, 1.5))))]


def mig21_doors(H):
    """стулки ніш основних коліс і носової стійки та днища ніш"""
    M = SW['metal']; o = []
    for s in (1, -1):                                                                          # стулки ніш основних коліс, відкриті вниз
        q = plate([(.03, 1.14), (.03, .66), (-.04, .58), (-.80, .58), (-.87, .66), (-.87, 1.14)], .50, .03, M, .10); q = np.concatenate([q] + [plate([(a + .02, 1.10), (a + .02, .62), (a - .02, .62), (a - .02, 1.10)], .47, .03, SW['low'], .10) for a in (-.12, -.42, -.72)])
        q = np.concatenate([q, plate([(4.50, 1.05), (4.44, .80), (3.60, .80), (3.54, 1.04)], .19, .022, SW['green'], .50)])      # носова стулка
        if s < 0: q = q[:, ::-1].copy(); q[..., 0] *= -1; q[..., 3] *= -1
        o.append(q); G = [(3.45, .95, 1.03), (4.0, .955, 1.05), (4.4, .965, 1.065), (4.7, .975, 1.085), (5.0, .99, 1.10), (5.2, 1.01, 1.12), (5.4, 1.025, 1.14), (5.6, 1.045, 1.165), (5.8, 1.07, 1.195)]
        for a, b in zip(G, G[1:]): o.append(lit([(s * .10, a[0], a[1] + .004), (s * .34, a[0], a[2] + .004), (s * .34, b[0], b[2] + .004), (s * .10, b[0], b[1] + .004)], SW['green' if a[0] > 4.45 else 'low'], (0, 0, -1)))      # днище попереду зсунутої стулки
    for d, z in ((-1, 1.15), (1, 1.155)): o.append(lit([(-.30, 3.72, z), (.30, 3.72, z), (.30, 5.25, z), (-.30, 5.25, z)], SW['low'], (0, 0, d)))
    return o


def mig21_latches(H, right, left):
    """петлі ліхтаря праворуч і ручки ліворуч"""
    M = SW['metal']; o = []
    for y in right:
        o.append(box(H.ws(y) - .01, H.ws(y) + .025, y - .05, y + .05, H.zs(y) - .06, H.zs(y) - .02, M))
    for y in left: o.append(box(-H.ws(y) - .03, -H.ws(y) + .01, y - .07, y + .07, H.zs(y) - .055, H.zs(y) - .03, M))
    return o


MIG21UM = dict(name='mig21um', base='mig21_camo', base_nml='mig21_NML.png', lod=(220, 3500), pre=mig21_pre, y=(4.55, -.4), xm=.55, repaint=mig21_repaint, belly=dict(camo=(143, 154, 161), metal=(101, 105, 109)), old=(2.1, 4.45, 1.55),
               zb=[(4.55, 2.06), (3.3, 2.07), (2.0, 2.10), (-.4, 2.12)], top=[(4.55, 2.19), (4.2, 2.235), (4.06, 2.26), (3.73, 2.425), (3.35, 2.59), (2.62, 2.705), (2.1, 2.745), (1.34, 2.77), (.91, 2.765), (.3, 2.75), (-.4, 2.74)],
               sill=[(4.55, 2.12), (4.2, 2.17), (3.3, 2.19), (2.1, 2.27), (1.0, 2.32), (-.4, 2.32)], ws=[(4.55, .13), (4.2, .17), (3.8, .28), (3.3, .345), (2.6, .36), (1.0, .355), (.3, .335), (-.4, .32)], blend=[(4.55, 1), (4.3, 0), (.9, 0), (-.3, 1), (-.4, 1)], bulge=.4,
               glass=(4.2, .98), mask=mig21_mask, lines=mig21_lines, frames=(.62, .1), extra=mig21_extra, tub=(4.15, 1.0, 1.72), dash=((3.44, 2.36, .40, .27), (2.16, 2.52, .10, .26)), seats=((2.52, 1.78, .92, .9), (1.28, 1.86, .92, .9)), warn=((2.75, 2.13, .10), (1.6, 2.17, .10)), wall=.03,
               liv={'camo': ('mig21_camo', [(170, 138, 122), (56, 74, 50)], 0, (56, 74, 50), None), 'metal': ('mig21_metal', [(106, 110, 114)], 0, (120, 124, 127), None)})

# ------------------------------------------------------------------ Су-25УБ
def su25_dz(y): return .065 * (y + .56) + .19


def su25_pre(T, ub=True):
    """стоянкове положення з фото: планер піднято носом на 3,7° (стійки довші), кіль спарки вищий на 0,5 м; ub=False - кіль одномісного за кресленням"""
    T = T.copy(); c = parts(T); z0 = T[..., 2].copy(); dz = su25_dz(T[..., 1])
    for i in np.unique(c):
        m = c == i; q = z0[m]; lo, hi = q.min(), q.max(); w = np.ones_like(q)
        if hi < .72 or (lo < .02 and hi < .85): w = np.zeros_like(q)                              # колеса з гальмами й щитком лишаються на землі
        elif lo < .62:
            w = np.clip((q - .45) / .37, 0, 1)                                                     # стійки тягнуться до днища
            if hi > 1.5: k = (T[m][..., 1] > 3.3) & (q < .80); q = np.where(k, .80 - (.80 - q) * .35, q); w = np.where(k, 1, w)      # стулка носової ніші коротша
        T[m, :, 2] = q + dz[m] * w
    if ub:
        x, y, z = np.abs(T[..., 0]), T[..., 1], T[..., 2]; f = (x.max(1) < .30) & (y.max(1) < -2.6); q = T[f]; h = q[..., 2]; q[..., 2] = np.where(h > 4.85, h + .508, np.where(h > 2.75, 2.75 + (h - 2.75) * 1.242, h)); T[f] = q      # верхівка кіля лишається рідної висоти
        f = (np.abs(T[..., 0]) < .5) & (T[..., 1] < -2.) & (T[..., 2] > 2.5); e = np.clip((T[..., 1] + 4.8) / 2.4, 0, 1); T[..., 2] += f * .16 * e * e * (3 - 2 * e) * np.clip((T[..., 2] - 2.5) / .2, 0, 1)      # гаргрот прямо сходить до кіля
    else:                                                                                      # кіль джерела на 0,47 м вищий: верх сходить уздовж передньої кромки
        f = (np.abs(T[..., 0]).max(1) < .30) & (T[..., 1].max(1) < -2.6); q = T[f]; w = np.clip((q[..., 2] - 2.75) / 1.25, 0, 1); q[..., 2] -= .47 * w; q[..., 1] += .38 * w; T[f] = q
    P = T[..., :3]; drop = np.zeros(len(T), bool)
    for i in np.unique(c):
        m = c == i; q = P[m]; lo, hi = q.reshape(-1, 3).min(0), q.reshape(-1, 3).max(0); ax = np.abs(q[..., 0]).min()
        if ax > 6.65 and lo[1] > -2.6 and hi[1] < -1.85:                                          # розкриті гальмівні щитки на кінцівках крила: замість них зведений хвіст у su25_extra
            drop |= m & (P[..., 1].max(1) < -1.86)
        elif hi[1] < -5 and lo[2] > 3.3 and hi[2] < 6 and ax < .11 and hi[2] - lo[2] < .12 and m.sum() < 120: drop |= m      # світлі прути на кермі
        elif m.sum() > 3000 and lo[0] > -.6 and hi[1] > 6: drop |= m & (P[..., 1].min(1) > 3.4) & (P[..., 1].max(1) < 4.62) & (z0.min(1) < .79)      # велика стулка носової ніші
    tex = img('su25_camo.png'); k = lambda uv: tex[((1 - uv[:, 1]) * N).astype(int) % N, (uv[:, 0] * N).astype(int) % N, :3].mean(1)
    a = np.abs(P[..., 0]); body = np.isin(c, np.nonzero(np.bincount(c) > 4000)[0]) & (a.min(1) > .30) & (a.max(1) < .66); f = np.nonzero(body & (P[..., 1].min(1) > -.3) & (P[..., 1].max(1) < 3.) & (P[..., 2].max(1) > 1.3))[0]; f = f[k(T[f][..., 6:8].mean(1)) < 62]
    g = np.nonzero(body & (P[..., 1].min(1) > 2.5) & (P[..., 1].max(1) < 4.))[0]; g = g[k(T[g][..., 6:8].mean(1)) > 100]; e = T[g][:, :, [0, 1, 2, 6, 7]].reshape(-1, 5); e = e[k(e[:, 3:]) > 95]; near = cKDTree(e[:, :3] * (1, .3, 1)).query((P[f] + (0, 1.5, 0)) * (1, .3, 1))[1]; w = e[near][..., 3:]; b_ = [np.array(q) for q in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (.5, 0, .5), (0, .5, .5), (.33, .33, .34), (.7, .2, .1), (.1, .7, .2), (.2, .1, .7))]; bad = np.min([k((w * q[None, :, None]).sum(1)) for q in b_], 0) < 90; one = e[cKDTree(e[:, :3] * (1, .3, 1)).query((P[f].mean(1) + (0, 1.5, 0)) * (1, .3, 1))[1], 3:]; w[bad] = one[bad][:, None]; T[f, :, 6:8] = w      # фарбуються як борт
    return T[~drop]


def su25_mask(x, y, z, H):
    """бокове скло трьома вікнами з кожного боку й козирок, скляний дах лише над передньою кабіною"""
    s = z - H.zs(y) - .02; up = np.clip((z - H.zs(y)) / .62, 0, 1); rail = H.top(y) - z - .085 + np.clip(.10 - x, 0, 1) * 0; L = lambda a, b: a + (b - a) * up
    side = rmin(s, rail, r=.04); w = lambda ya, yb, r=.06: np.minimum(rmin(side, ya - y, r=r), rmin(side, y - yb, r=r)); g = w(L(4.84, 4.60), L(4.27, 4.29)); g = np.maximum(g, w(L(4.10, 4.17), L(3.16, 2.89))); g = np.maximum(g, w(L(3.04, 2.77), L(2.50, 2.60), .04)); g = np.maximum(g, w(L(2.41, 2.51), L(1.84, 1.82)))
    roof = rmin(.21 - x, 4.10 - y, y - 2.98, r=.05); front = rmin(.17 - x, 4.86 - y, y - 4.27, r=.04); m = z > H.zs(y) + .10; return np.maximum(g, np.where(m & (H.top(y) - z < .11), np.maximum(roof, front), -.5))


def su25_lines(x, y, z, H, px):
    s = H.zs(y) - .045; up = np.clip((z - H.zs(y)) / .62, 0, 1); o = line((z - s) * px, 1.6) * (y < 4.24) * (y > 1.72); q = 4.22 + .01 * up; o = np.maximum(o, line((y - q) * px, 1.8) * (z > s)); o = np.maximum(o, line((y - 3.12 + .27 * up) * px, 1.6) * (z > s))
    o = np.maximum(o, line((y - 2.44 - .11 * up) * px, 1.6) * (z > s)); return np.maximum(o, line((y - 1.72) * px, 1.8) * (z > s))


def su25_extra(H, near):
    """штир і ніж антен на гаргроті, складений перископ над задньою кабіною, ручки ліхтаря"""
    M, W = SW['metal'], SW['paint']; t = lambda y: float(H.top(y)); o = [rod((0, -.38, t(-.38) - .03), (0, -.56, t(-.5) + .27), .016, W), box(-.09, .09, 1.62, 1.98, t(1.8) - .05, t(1.8) + .03, W)]
    for y in (3.9, 3.35, 2.25, 1.95):
        for s in (1, -1): o.append(box(min(s * (H.ws(y) - .03), s * (H.ws(y) + .016)), max(s * (H.ws(y) - .03), s * (H.ws(y) + .016)), y - .06, y + .06, H.zs(y) - .062, H.zs(y) - .038, W))
    return [(False, np.concatenate(o + su25_common([(-5.40, 3.2), (-6.0, 3.2), (-6.0, 5.45), (-5.40, 5.45)]))), (True, su25_lid(near))]


def su25_common(rudder):
    """закриті стулки носової ніші, складені гальмівні щитки, лист у щілинах керма"""
    o = []; W = SW['paint']; G = SW['green']; o.append(plate([(3.46, 1.32), (3.06, 1.32), (3.10, .92), (3.42, .92)], -.21, .02, G)); zc = lambda y, x: 1.303 + (y - 3.38) * .047 + float(np.interp(abs(x), (0, .35, .4, .5), (0, .004, .014, .075)))      # мала стулка біля стійки, закрита ніша
    X = (-.5, -.45, -.4, -.35, -.2, 0, .2, .35, .4, .45, .5); o += [lit([(a, 3.38, zc(3.38, a)), (b, 3.38, zc(3.38, b)), (b, 4.62, zc(4.62, b)), (a, 4.62, zc(4.62, a))], G, (0, 0, -1)) for a, b in zip(X, X[1:])]
    for s in (1, -1):                                                                        # складені гальмівні щитки - хвіст гондол на кінцівках крила
        A = [(s * x, -1.82, z) for x, z in ((6.69, 2.0), (6.73, 1.945), (7.11, 1.945), (7.15, 2.0), (7.15, 2.12), (7.10, 2.168), (6.74, 2.168), (6.69, 2.12))]; B = [(s * x, -2.60, z) for x, z in ((6.69, 2.012), (6.73, 2.005), (7.11, 2.005), (7.15, 2.012), (7.15, 2.032), (7.11, 2.04), (6.73, 2.04), (6.69, 2.032))]
        o += [lit([A[i], A[(i + 1) % 8], B[(i + 1) % 8], B[i]], G if i in (0, 1, 2) else W, np.mean([A[i], A[(i + 1) % 8]], 0) - (s * 6.92, -1.82, 2.06)) for i in range(8)] + [lit([B[0], B[i], B[i + 1], B[0]], G, (0, -1, 0)) for i in range(1, 7)]
    o.append(plate(rudder, 0, .012, W)); return o                                             # щілини керма не просвічують


def su25_lid(T):
    """лівий борт над закритою носовою нішею: дзеркально правому"""
    P = T[..., :3]; q = T[(P[..., 0].min(1) > .40) & (P[..., 1].min(1) > 2.6) & (P[..., 1].max(1) < 5.6) & (P[..., 2].max(1) < 2.4)]
    for f in (lambda p: p[..., 1] - 3.34, lambda p: 4.64 - p[..., 1], lambda p: 1.72 - p[..., 2]): q = clip(q, f)[0]
    q = q[:, ::-1].copy(); q[..., 0] *= -.997; q[..., 3] *= -1; return q


SU25UB = dict(name='su25ub', base='su25_camo', base_nml='su25_NML.png', lod=(250, 3500), pre=su25_pre, y=(5.30, -2.9), xm=.56, old=(2.4, 5.35, 1.65),
              zb=[(5.30, 2.36), (4.0, 2.38), (2.0, 2.47), (1.2, 2.56), (-2.9, 2.54)], top=[(5.30, 2.55), (4.86, 2.78), (4.21, 3.20), (3.59, 3.46), (2.82, 3.65), (2.43, 3.715), (1.78, 3.68), (1.13, 3.586), (-.16, 3.33), (-1.46, 3.10), (-2.43, 2.935), (-2.9, 2.87)],
              sill=[(5.30, 2.46), (4.82, 2.60), (4.24, 2.63), (3.6, 2.75), (3.01, 2.90), (2.36, 3.02), (1.84, 3.07), (1.1, 3.0), (-.2, 2.85), (-1.5, 2.72), (-2.9, 2.62)], ws=[(5.30, .26), (4.82, .33), (4.2, .40), (3.0, .43), (1.8, .43), (.6, .40), (-1.5, .33), (-2.9, .27)], n=[(5.30, 2.3), (4.2, 2.9), (1.8, 2.9), (0, 2.3), (-2.9, 2.15)],
              blend=[(5.30, 1), (5.05, 0), (-1.5, 0), (-2.8, 1), (-2.9, 1)], bulge=.6, glass=(4.95, 1.70), mask=su25_mask, lines=su25_lines, frames=(1.0, .3, -.4, -1.1, -1.8, -2.4), extra=su25_extra, tub=(4.80, 1.74, 1.95),
              dash=((4.22, 2.70, .38, .34), (2.60, 3.06, .34, .36)), grille=False, belly=dict(camo=(112, 156, 172), pixel=(188, 192, 188)), seats=((3.20, 2.27, .95, .95), (1.98, 2.65, .95, .95)), warn=((3.25, 2.62, .15), (1.78, 2.82, .15)), hatch=((.9, .55, 2.55, 2.8), (-.1, -.45, 2.5, 2.72)),
              liv={'camo': ('su25_camo', [(94, 106, 66), (164, 142, 104), (92, 76, 54)], 0, (94, 106, 66), (94, 106, 66)), 'pixel': ('su25_pixel', [(196, 199, 194), (142, 147, 140), (62, 70, 60)], .10, (142, 147, 140), (120, 126, 118))})

ALL = dict(su27ub=SU27UB, mig21um=MIG21UM, su25ub=SU25UB)
if __name__ == '__main__':
    for k in ONLY or ALL: build(ALL[k])
