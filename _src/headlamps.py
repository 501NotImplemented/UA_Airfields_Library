"""Справжні фари машин: хромований відбивач із лампою, гладкий круглий обідок, опукле прозоре скло з вертикальним рифленням - замість білих дисків.

Останній крок після генераторів, gaz66_*.py і baked_glass.py: python headlamps.py [тека виводу] [частина назви]. Повторний запуск нічого не міняє.
Місце й діаметр кожної фари беруться з самої моделі (плаский світлий диск, повернутий уперед), форма розсіювача - круглі фари ФГ-140/ФГ-122 (170 мм) із вертикальними рисками.
Приблизні: глибина відбивача й розмір лампи. Дальній LOD лишається з простим диском."""
import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image

import baked_glass as G
import make_skp11 as Z

MARK = '# headlamps'; V3 = np.array
TILES = {'lens': ((206, 216, 218), 62, 245, 0), 'mirror': ((214, 217, 220), 255, 235, 255), 'bulb': ((236, 232, 214), 255, 230, 0), 'trim': ((176, 179, 182), 255, 215, 255)}
SKIP = {'uaz452': [(1.07, 1.55, 1.557)], 'upg300': [(.45, 4.10, 1.6), (.45, 4.146, 1.6)], 'tms65': [], 'laz695': []}      # дзеркала й прилади, схожі на фари
# фари моделей-основ, де світлий диск - частина фактури або багатокутник: (x, y обідка, z, діаметр, опуклість), ліва й права симетричні; розміри з деталей самої моделі
EXTRA = {'zil157': [(.542, 2.818, 1.404, .186, .035)], 'pr11': [(.542, 6.565, 1.404, .186, .035)], 'uaz452': [(.548, 2.170, 1.034, .186, .022)], 'uaz469': [(.560, 1.966, 1.010, .206, .026)], 'btr70': [(1.149, 2.538, 1.620, .160, .014), (1.149, 2.782, 1.523, .160, .014)],
         'brdm2': [(.810, 2.473, 1.492, .138, .012)], 'dt75': [(.633, 1.886, 1.713, .150, .016)], 'vaz2101': [(.584, 1.962, .618, .194, .018)], 'volga': [(.709, 2.264, .737, .172, .016)], 'zaz968': [(.601, 1.845, .715, .176, .016)], 'liaz677': [(.981, 5.268, .878, .176, .018)]}

FRONT = {'zil157': .086, 'pr11': .086}      # старе скло виступає далеко вперед
AXIS = {'vaz2101': .0165, 'volga': -.0045, 'zaz968': .0295, 'liaz677': .002, 'moskvich': .032, 'tavria': .0365}      # вісь симетрії кузова цих моделей не на x = 0
# прямокутні фари: обвід розсіювача (x, z) правої фари зі знімка фактури моделі, радіус кутів, глибина відбивача, опуклість
POLY = {'moskvich': ([(.460, .624), (.683, .624), (.683, .758), (.460, .758)], .042, .075, .012), 'tavria': ([(.3845, .6115), (.580, .6115), (.580, .7595), (.406, .7595)], .010, .060, .007)}


def runs(L):
    """[(рядок, LOD, початок, кількість)] для всіх TRIS"""
    lod = 0; o = []
    for i, l in enumerate(L):
        if l.startswith('ATTR_LOD'): lod += 1
        elif l.startswith('TRIS'): a, n = map(int, l.split()[1:3]); o.append((i, max(lod, 1), a, n))
    return o


def tex(f, L, key='TEXTURE'):
    for l in L:
        w = l.split()
        if len(w) > 1 and w[0] == key: return os.path.normpath(os.path.join(os.path.dirname(f), w[1]))


def find(f, name):
    """диски фар: (x, y ззаду диска, z, діаметр, опуклість, рядок TRIS, номери трикутників)"""
    L, A, I, _ = G.parse(f); im = np.asarray(Image.open(tex(f, L)).convert('RGB')).astype(int); H, W = im.shape[:2]; P = np.c_[A[:, 0], -A[:, 2], A[:, 1]]; out = []; ex = EXTRA.get(name.split('_')[0])
    if ex:
        near = [(i, a, n) for i, lod, a, n in runs(L) if lod == 1 and n]
        ax = AXIS.get(name.split('_')[0], 0)
        for x, y, z, d, b in ex:
            for s in (-1, 1): X = ax + s * (x - ax); cnt = [int((np.linalg.norm(P[I[a:a + n]] - (X, y, z), axis=1) < d).sum()) for _, a, n in near]; out.append((X, y, z, d, b, near[int(np.argmax(cnt))][0], np.zeros(0, int), .03))
        return out
    for i, lod, a, n in runs(L):
        if lod != 1 or not n: continue
        T = I[a:a + n].reshape(-1, 3); g = -np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); ar = np.linalg.norm(g, axis=1) / 2; g /= ar[:, None] * 2 + 1e-12; uv = A[T][:, :, 6:8].mean(1); c = im[np.clip(((1 - uv[:, 1]) * H).astype(int), 0, H - 1), np.clip((uv[:, 0] * W).astype(int), 0, W - 1)]
        sel = np.nonzero((g[:, 1] > .35) & (c.mean(1) > 105) & (np.ptp(c, 1) < 45) & (ar > 1e-8))[0]
        if not len(sel): continue
        q = G.parts(P, T[sel])
        for k in np.unique(q):
            t = sel[q == k]; p = P[T[t].ravel()]; lo, hi = p.min(0), p.max(0); w, h = hi[0] - lo[0], hi[2] - lo[2]
            if len(t) < 45 or not .085 < w < .30 or abs(w - h) > .12 * w: continue
            e = (ar[t] * g[t][:, 1]).sum() / (np.pi / 4 * w * h); m = (lo + hi) / 2
            if not .80 < e < 1.05 or any(abs(abs(m[0]) - s[0]) < .03 and abs(m[1] - s[1]) < .06 and abs(m[2] - s[2]) < .03 for s in SKIP.get(name.split('_')[0], [])): continue
            out.append((m[0], lo[1], m[2], (w + h) / 2, hi[1] - lo[1], i, t, None))
    return out


def tiles(texs, nml, objs):
    im = {t: np.asarray(Image.open(t).convert('RGBA')).copy() for t in texs}; H, W = next(iter(im.values())).shape[:2]; use = np.zeros((H, W), np.uint8)
    for f in objs: _, A, I, _ = G.parse(f); q = (np.c_[A[:, 6] * W, (1 - A[:, 7]) * H])[I.reshape(-1, 3)]; [cv2.fillConvexPoly(use, np.round(t).astype(np.int32), 1) for t in q]
    d0 = cv2.distanceTransform(np.pad(1 - cv2.dilate(use, np.ones((5, 5), np.uint8)), 1), cv2.DIST_C, 3)[1:-1, 1:-1]
    for big in (96, 64, 48, 32, 24):
        d = d0.copy(); R = {}
        for k, size in (('lens', big), ('mirror', 16), ('bulb', 12), ('trim', 12)):
            y, x = np.unravel_index(d.argmax(), d.shape); h = size // 2
            if d[y, x] < h + 3: break
            R[k] = (x - h, y - h, size, size); yy, xx = max(0, y - h - 60), max(0, x - h - 60); m = np.zeros((H, W), bool); m[max(0, y - h - 3):y + h + 3, max(0, x - h - 3):x + h + 3] = True; d = cv2.distanceTransform(np.pad(((d > 0) & ~m).astype(np.uint8), 1), cv2.DIST_C, 3)[1:-1, 1:-1]
        if len(R) == 4: break
    else: raise RuntimeError('немає місця в атласі: ' + texs[0])
    N = np.asarray(Image.open(nml).convert('RGBA')).copy(); s = N.shape[0] / H; ribs = 9
    for t, a in im.items():
        for k, (x, y, w, h) in R.items():
            a[y - 2:y + h + 2, x - 2:x + w + 2] = (*TILES[k][0], TILES[k][1])
            if k == 'lens': u = (np.arange(-2, w + 2) + .5) / w * ribs % 1; v = np.sin(u * 2 * np.pi); c = a[y - 2:y + h + 2, x - 2:x + w + 2].astype(float); c[..., :3] *= (1 + .10 * v)[None, :, None]; c[..., 3] += 26 * v[None]; a[y - 2:y + h + 2, x - 2:x + w + 2] = c.clip(0, 255)
        Image.fromarray(a).save(t, compress_level=6)
    for k, (x, y, w, h) in R.items():
        x0, y0, x1, y1 = (int(round(v * s)) for v in (x - 2, y - 2, x + w + 2, y + h + 2)); N[y0:y1, x0:x1] = (128, 128, TILES[k][3], TILES[k][2])
        if k == 'lens': u = ((np.arange(x0, x1) + .5) / s - x) / w * ribs; N[y0:y1, x0:x1, 0] = (128 + 46 * np.cos(u * 2 * np.pi)).clip(0, 255)[None]
    Image.fromarray(N, 'RGBA').save(nml, compress_level=6); return R, W, H


def lamp(m, g, x, y, z, d, bulge, q=1.):
    """q - частка повної глибини (корпуси моделей-основ мілкіші); y - площина обідка; m - непрозорі частини, g - скло"""
    r = d / 2; c = (x, y, z); ax = (0, 1, 0); n = 40; b = r * .055 + .003; kw = dict(caps=False)
    Z.revolve(m, [(r * .99, .001)] + [(r * a, -b * r * q) for a, b in ((.965, .12), (.86, .34), (.68, .60), (.46, .78), (.24, .88), (0, .90))], c, ax, Z.flat('mirror'), n, face='in', **kw)
    Z.revolve(m, [(r + b * np.cos(t) * .9 + b * .2, b * np.sin(t)) for t in np.linspace(-.5 * np.pi, np.pi, 9)], c, ax, Z.flat('trim'), n, face='out', **kw)
    Z.revolve(m, [(a * r, -b * r * q) for a, b in ((0, .30), (.07, .32), (.10, .42), (.09, .60), (.12, .90))], c, ax, Z.flat('bulb'), 14, face='out', **kw); Z.revolve(m, [(a * r, -b * r * q) for a, b in ((0, .262), (.10, .275), (.125, .33), (.125, .44))], c, ax, Z.flat('trim'), 16, face='out', **kw)
    bu = min(max(bulge, .10 * r), .30 * r); k = np.linspace(0, 1, 6); prof = [(r * .995 * np.sin(t * np.pi / 2), bu * np.cos(t * np.pi / 2) + .002) for t in k[::-1]]
    Z.revolve(g, prof, c, ax, lambda p, nn, cc: Z.uv('lens', .5 + (p[0] - x) / d, .5 + (p[2] - z) / d), n, face='out', **kw)


def polylamp(m, g, F, depth, bulge):
    """F - точки обводу на кузові; відбивач - чаша, скло трохи опукле"""
    F = np.array(F); c = F.mean(0); n = V3((0, 1., 0)); lo, hi = F.min(0), F.max(0); K = len(F); luv = lambda p: Z.uv('lens', (p[0] - lo[0]) / (hi[0] - lo[0]), (p[2] - lo[2]) / (hi[2] - lo[2])); ring = lambda k, d: c + (F - c) * k + n * d; flat = lambda t: (lambda p: Z.uv(t, .5, .5))
    def skin(M, P, uv, sgn):
        N = []
        for i, R in enumerate(P):
            a, b = P[max(i - 1, 0)], P[min(i + 1, len(P) - 1)]; v = np.cross(np.roll(R, -1, 0) - np.roll(R, 1, 0), b - a); v /= np.linalg.norm(v, axis=1)[:, None] + 1e-12; N.append(v * np.sign((v @ n).sum() + 1e-9) * sgn)
        for i in range(len(P) - 1):
            for j in range(K):
                k = (j + 1) % K; q = [(P[i][j], N[i][j]), (P[i][k], N[i][k]), (P[i + 1][k], N[i + 1][k]), (P[i + 1][j], N[i + 1][j])]; q = [(a, b, uv(a)) for a, b in q]; M.tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    skin(m, [ring(k, -depth * d) for k, d in ((1, -.01), (.97, .25), (.90, .50), (.74, .76), (.50, .92), (.25, .985), (.02, 1))], flat('mirror'), 1); skin(g, [ring(k, bulge * np.sqrt(max(1 - k ** 4, 0)) + .001) for k in (1, .97, .88, .7, .45, .2, .01)], luv, 1)
    q = [ring(1, 0) + (F - c) / np.linalg.norm(F - c, axis=1)[:, None] * a + n * b for a, b in ((-.0025, -.001), (-.002, .0035), (.001, .0045), (.0035, .003), (.004, -.002))]; skin(m, q, flat('trim'), 1)
    b = c - n * depth * .55; Z.revolve(m, [(0, .020), (.007, .017), (.009, .006), (.008, -.012), (.011, -.05)], tuple(b), (0, 1, 0), Z.flat('bulb'), 14, caps=False, face='out')


def polycut(P8, tris, name):
    """tris - трикутники (3, 8) ближнього набору; повертає (кузов без вирізів, обводи фар)"""
    poly, rad, depth, bulge = POLY[name]; lamps = []
    for s in (-1, 1):
        ax = AXIS.get(name, 0); Q = [(ax + s * (x - ax), z) for x, z in Z.rounded(poly, rad, 6)]; B = np.array(tris)[:, :, :3]; lo, hi = B.min(1), B.max(1); x0, z0 = np.min(Q, 0); x1, z1 = np.max(Q, 0); near = np.nonzero((hi[:, 0] > x0) & (lo[:, 0] < x1) & (hi[:, 2] > z0) & (lo[:, 2] < z1) & (hi[:, 1] > 1.6))[0]; F = []
        for x, z in Q:
            best = None
            for k in near:
                a, b, c = B[k]; d = (b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2])
                if abs(d) < 1e-10: continue
                u = ((x - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (z - a[2])) / d; v = ((b[0] - a[0]) * (z - a[2]) - (x - a[0]) * (b[2] - a[2])) / d
                if u >= -1e-5 and v >= -1e-5 and u + v <= 1 + 1e-5: y = a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]); best = y if best is None else max(best, y)
            F.append((x, best, z))
        assert all(f[1] is not None for f in F), 'обвід фари поза кузовом'; F = np.array(F); pl = []; c = F.mean(0)
        for a, b in zip(F, np.roll(F, -1, 0)):
            e = V3((b[2] - a[2], 0, a[0] - b[0])); l = np.linalg.norm(e)
            if l > 1e-7: e = e / l; pl.append((a, e if e @ (a - c) > 0 else -e))
        pl += [(V3((0, F[:, 1].max() + .03, 0)), V3((0, 1., 0))), (V3((0, F[:, 1].min() - depth - .01, 0)), V3((0, -1., 0)))]; sel = set(near.tolist()); new = [t for k, t in enumerate(tris) if k not in sel]
        for k in near: ins, out = G.pierce(np.asarray(tris[k]), pl); new += [tris[k]] if ins is None else [u for o in out for u in G.fan(o)]
        tris = new; lamps.append((F, depth, bulge))
    return tris, lamps


def emit(tris, base, vt):
    out = []
    for t in tris:
        q = [np.asarray(v[0], float) for v in t]; w = np.cross(q[1] - q[0], q[2] - q[0])
        if np.linalg.norm(w) < 1e-10: continue
        t = t if w @ sum(np.asarray(v[1], float) for v in t) < 0 else (t[0], t[2], t[1])
        for p, u, uv in t: u = np.asarray(u, float); u = u / (np.linalg.norm(u) + 1e-12); out.append(base + len(vt)); vt.append('VT\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.5f\t%.5f' % (p[0], p[2], -p[1], u[0], u[2], -u[1], uv[0], uv[1]))
    return out


def rewrite(f, lamps):
    L, A, I, _ = G.parse(f); P8 = np.c_[A[:, 0], -A[:, 2], A[:, 1], A[:, 3], -A[:, 5], A[:, 4], A[:, 6:8]]; R = runs(L); vt = []; new = {}; glass = Z.Mesh(); Z.LOW = False
    poly = os.path.basename(f).split('_')[0]
    if poly in POLY:
        i, _, a, n = next(q for q in R if q[1] == 1 and q[3]); m = Z.Mesh(); body, fr = polycut(P8, [P8[t] for t in I[a:a + n].reshape(-1, 3)], poly); e = []
        for F, dep, bul in fr: polylamp(m, glass, F, dep, bul)
        for t in body:
            for p in t: e.append(len(A) + len(vt)); vt.append('VT\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.5f\t%.5f' % (p[0], p[2], -p[1], p[3], p[5], -p[4], p[6], p[7]))
        new[i] = e + emit(m.tris, len(A), vt)
    for i, lod, a, n in R:
        mine = [q for q in lamps if q[5] == i]
        if not mine and lod == 1 and n and lamps:      # деталі того самого гнізда можуть лежати в іншому наборі - їх не чіпаємо
            continue
        if not mine: continue
        T = I[a:a + n].reshape(-1, 3); keep = np.ones(len(T), bool); m = Z.Mesh(); add = []
        for q in mine: keep[q[6]] = False
        for x, y, z, d, bulge, _, _, back0 in mine:
            back, front = (.48 * d, .004) if back0 is None else (back0, FRONT.get(poly, bulge + .014))
            steps = [(.985, back)] if back0 is None else [(.985, back)] + [(a, min(b + .05, .47) * d * .6) for a, b in ((.93, .13), (.86, .18), (.77, .25), (.68, .31), (.57, .36), (.46, .40), (.35, .43), (.24, .45))]      # сходинки по чаші: прибрати старе всередині відбивача, корпус фари не чіпати
            for k_, back in steps:
                r = d / 2 * k_; pl = [(V3((x + r * np.cos(t), y, z + r * np.sin(t))), V3((np.cos(t), 0., np.sin(t)))) for t in np.linspace(0, 2 * np.pi, 24, endpoint=False)] + [(V3((x, y + front, z)), V3((0, 1., 0))), (V3((x, y - back, z)), V3((0, -1., 0)))]
                B = P8[T][:, :, :3]; lo, hi = B.min(1), B.max(1); hit = np.nonzero(keep & (hi[:, 0] > x - r) & (lo[:, 0] < x + r) & (hi[:, 2] > z - r) & (lo[:, 2] < z + r) & (hi[:, 1] > y - back) & (lo[:, 1] < y + front))[0]; todo = [P8[T[k]] for k in hit] + add; keep[hit] = False; add = []
                for t in todo: ins, out = G.pierce(t, pl); add += [t] if ins is None else [u for o in out for u in G.fan(o)]
            lamp(m, glass, x, y, z, d, bulge, 1. if back0 is None else .6)
        e = T[keep].ravel().tolist()
        for t in add:
            for p in t: e.append(len(A) + len(vt)); vt.append('VT\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.5f\t%.5f' % (p[0], p[2], -p[1], p[3], p[5], -p[4], p[6], p[7]))
        new[i] = e + emit(m.tris, len(A), vt)
    gl = emit(glass.tris, len(A), vt); ix = []; line = {}
    for i, lod, a, n in R: e = new.get(i, I[a:a + n].tolist() if n else []); line[i] = 'TRIS\t%d\t%d' % (len(ix), len(e)); ix += e
    ga = len(ix); ix += gl; o = []; put = done = False; lod = 0; blend = 'ATTR_no_blend\t0.5'; tail = ['ATTR_blend', 'TRIS\t%d\t%d' % (ga, len(gl)), 'ATTR_no_blend\t0.5']
    for i, l in enumerate(L):
        if l.startswith('POINT_COUNTS'): o += [MARK, 'POINT_COUNTS\t%d\t0\t0\t%d' % (len(A) + len(vt), len(ix))]
        elif l.startswith('GLOBAL_no_blend'): continue
        elif l.startswith('IDX'):
            if not put: o += vt; o += ['IDX10\t' + '\t'.join(map(str, ix[k:k + 10])) for k in range(0, len(ix) // 10 * 10, 10)] + ['IDX\t%d' % k for k in ix[len(ix) // 10 * 10:]]; put = True
        elif l.startswith('ATTR_LOD'):
            lod += 1
            if lod == 2: o += tail; done = True
            o.append(l)
        elif i in line: o.append(line[i])
        else: o.append(l)
    if not done:
        while o and not o[-1].strip(): o.pop()
        o += tail + ['']
    open(f, 'w', encoding='utf8', newline='\n').write('\n'.join(o))


def sharing(T):
    """об'єкти інших тек бібліотеки з тими самими фактурами (візки, піддони): їхні ділянки атласу теж зайняті"""
    names = {os.path.basename(t) for t in T}; here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'objects', '*', '*.obj'); o = []
    for f in glob.glob(here):
        if os.path.basename(os.path.dirname(f)) == 'vehicles': continue
        with open(f, encoding='utf8') as h: t = tex(f, h.read(3000).split('\n'))
        if t and os.path.basename(t) in names: o.append(f)
    return o


def group(job):
    F, T, N, out = job; F = [f for f in F]; name = os.path.basename(F[0])[:-4]
    if any(MARK in open(f, encoding='utf8').read() for f in F): return name + ' уже зроблено'
    try:
        K = {f: find(f, os.path.basename(f)[:-4]) if os.path.basename(f).split('_')[0] not in POLY else [] for f in F}; box = [f for f in F if os.path.basename(f).split('_')[0] in POLY]
        if not any(K.values()) and not box: return name + ' - фар не знайдено'
        assert len(N) == 1, 'кілька карт рельєфу'; Z.REG, Z.W, Z.H = tiles(T, N[0], F + sharing(T)); [rewrite(f, k) for f, k in K.items() if k or f in box]
        return '%s (+%d) фар %s лінза %d' % (name, len(F) - 1, [len(k) for k in K.values()], Z.REG['lens'][2])
    except Exception as e: return name + ' ПОМИЛКА ' + repr(e)[:200]


def groups(out):
    """машини зі спільними текстурами обробляються разом"""
    J = []
    for f in sorted(glob.glob(os.path.join(out, 'objects/vehicles/*.obj'))):
        L = [l for l in open(f, encoding='utf8').read(3000).split('\n')]; t, n = tex(f, L), tex(f, L, 'TEXTURE_NORMAL'); s = {t, n}; hit = [j for j in J if j[1] & s]; g = [[f], s, {t}, {n}]
        for j in hit: J.remove(j); g = [j[0] + g[0], j[1] | g[1], j[2] | g[2], j[3] | g[3]]
        J.append(g)
    return [(j[0], sorted(j[2]), sorted(x for x in j[3] if x), out) for j in J]


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else '..'; only = sys.argv[2].split(',') if len(sys.argv) > 2 else ['']
    J = [j for j in groups(out) if any(o in os.path.basename(f) for o in only for f in j[0])]
    with Pool(6) as p: [print(r, flush=True) for r in p.imap_unordered(group, J)]
