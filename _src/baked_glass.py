"""Справжнє скло для машин, запечених з моделей-основ, де шибки були лише намальовані: прорізи, гумові ущільнювачі, внутрішня обшивка, салон.

Останній крок після make_*.py paint: python baked_glass.py [тека виводу] [частина назви]. Повторний запуск нічого не міняє (позначка в файлі).
Шибкою стає сама вирізана поверхня кузова, тому вигин скла той самий, що в моделі; контури зняті з ортогональних проєкцій моделі й звірені з фото Wikimedia Commons
(ZiL-157-5341.JPG, ZiL-157 pic2.JPG, салон - ZiL-157 Kabine.JPG). Приблизні: товщина ущільнювачів, розміри сидіння й щитка."""
import glob
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image

import cab_glass as CG
import make_skp11 as Z
import make_stand_equipment  # noqa: F401  підміняє Z.REG під час завантаження, тому лише тут, до розкладки атласу

MARK = '# baked_glass'; V3 = np.array
TILES = {'glass': ((70, 88, 92), 66, 240, 0), 'rubber': ((26, 26, 25), 255, 30, 0), 'black': ((22, 22, 21), 255, 45, 0), 'seat': ((58, 50, 42), 255, 40, 0), 'dark': ((150, 152, 146), 255, 150, 0), 'lining': (None, 255, 60, 0), 'paint': (None, 255, 85, 0)}


def parse(f):
    L = open(f, encoding='utf8').read().split('\n'); A = V3([list(map(float, l.split()[1:9])) for l in L if l.startswith('VT')]); I = []; S = []
    for l in L:
        if l.startswith('IDX'): I += map(int, l.split()[1:])
        if l.startswith('TRIS'): S.append(tuple(map(int, l.split()[1:3])))
    return L, A, V3(I), S


def parts(P, T):
    """номер зв'язної частини кожного трикутника"""
    ids = {}; k = V3([ids.setdefault(tuple(p), len(ids)) for p in P.round(3)]); r = np.arange(len(ids)); E = k[T]
    while True:
        m = r[E].min(1); q = r.copy(); [np.minimum.at(q, E[:, i], m) for i in range(3)]; q = q[q]
        if (q == r).all(): return r[E[:, 0]]
        r = q


def tiles(texs, nml, objs, paint, size=44):
    """вільні квадрати атласу під скло, гуму, обшивку ...; texs - усі розмальовки з тим самим атласом"""
    im = {t: np.asarray(Image.open(t).convert('RGBA')).copy() for t in texs}; H, W = next(iter(im.values())).shape[:2]; use = np.zeros((H, W), np.uint8)
    for f in objs:
        _, A, I, _ = parse(f); q = (np.c_[A[:, 6] * W, (1 - A[:, 7]) * H])[I.reshape(-1, 3)]; [cv2.fillConvexPoly(use, np.round(t).astype(np.int32), 1) for t in q]
    d = cv2.distanceTransform(1 - cv2.dilate(use, np.ones((9, 9), np.uint8)), cv2.DIST_C, 3); d = np.pad(d, 1)[1:-1, 1:-1]; e = size // 2 + 4; d[:e] = d[-e:] = 0; d[:, :e] = d[:, -e:] = 0; R = {}
    for k in TILES:
        y, x = np.unravel_index(d.argmax(), d.shape); assert d[y, x] > size / 2 + 1, 'немає місця в атласі під ' + k; h = size // 2; R[k] = (x - h, y - h, size, size); d[max(0, y - size - 2):y + size + 2, max(0, x - size - 2):x + size + 2] = 0
    N = np.asarray(Image.open(nml).convert('RGBA')).copy(); s = N.shape[0] / H; rng = np.random.default_rng(5)
    for t, a in im.items():
        px, py = int(paint[0] * W), int((1 - paint[1]) * H); c = np.median(a[py - 6:py + 7, px - 6:px + 7, :3].reshape(-1, 3), 0)
        for k, (x, y, w, h) in R.items(): q = V3(TILES[k][0] if TILES[k][0] else c * (.8 if k == 'lining' else 1.), float); n = cv2.GaussianBlur(rng.normal(size=(h, w)), (0, 0), 5); a[y - 2:y + h + 2, x - 2:x + w + 2, :3] = q; a[y:y + h, x:x + w, :3] = np.clip(q * (1 + .25 * n[..., None]), 0, 255); a[y - 2:y + h + 2, x - 2:x + w + 2, 3] = TILES[k][1]
        Image.fromarray(a).save(t, optimize=True)
    for k, (x, y, w, h) in R.items(): x0, y0, x1, y1 = (int(round(v * s)) for v in (x - 2, y - 2, x + w + 2, y + h + 2)); N[y0:y1, x0:x1] = (128, 128, TILES[k][3], TILES[k][2])
    Image.fromarray(N, 'RGBA').save(nml, optimize=True); return R, W, H


def clean(texs, f, boxes):
    """замальовує сліди намальованого скла на фарбі навколо прорізів: темні сіро-сині точки в коробках boxes беруть колір сусідньої фарби"""
    _, A, I, S = parse(f); T = I[:S[0][1]].reshape(-1, 3); P = np.c_[A[:, 0], -A[:, 2], A[:, 1]]
    for t in texs:
        a = np.asarray(Image.open(t).convert('RGBA')).copy(); H, W = a.shape[:2]; m = np.zeros((H, W), np.uint8); q = np.c_[A[:, 6] * W, (1 - A[:, 7]) * H]
        for r in boxes: k = ((P[T] >= V3(r[::2])) & (P[T] <= V3(r[1::2]))).all(2).all(1); [cv2.fillConvexPoly(m, np.round(q[u]).astype(np.int32), 1) for u in T[k]]
        c = a[..., :3].astype(int); g = (m > 0) & (c[..., 2] >= c[..., 0] - 4); g = cv2.dilate(g.astype(np.uint8), np.ones((5, 5), np.uint8)); print('   замальовано точок', int(g.sum())); a[..., :3] = cv2.inpaint(a[..., :3].copy(), g, 7, cv2.INPAINT_TELEA); Image.fromarray(a).save(t, optimize=True)


def pierce(Q, planes):
    """Q - многокутник (n, 8); повертає (частину всередині, частини зовні)"""
    out = []
    for o, e in planes:
        Q, u = CG.side(Q, o, e)
        if u is not None: out.append(u)
        if Q is None: return None, out
    return Q, out


def fan(Q): return [Q[[0, i, i + 1]] for i in range(1, len(Q) - 1) if np.linalg.norm(np.cross(Q[i][:3] - Q[0][:3], Q[i + 1][:3] - Q[0][:3])) > 1e-7]


def open_cab(P8, T, spec, near):
    """P8 - вершини (p, n, uv) в осях моделі; повертає трикутники кузова й скла"""
    B = P8[T]; B = B[:, [0, 2, 1]]; P = P8[:, :3]; g = np.cross(B[:, 1, :3] - B[:, 0, :3], B[:, 2, :3] - B[:, 0, :3]); ar = np.linalg.norm(g, axis=1) / 2; g /= ar[:, None] * 2 + 1e-12; c = parts(P, T); tot = np.bincount(c, ar); big = tot[c] > spec.get('area', .06); body = [t for t in B[~big]]; work = [t for t in B[big]]; glass = []; m = Z.Mesh(); full = B[big]; fg = g[big]
    for w in spec['windows']:
        ax, sg, poly = w['axis'], w['sign'], w['poly']; i = 'xyz'.index(ax); e = np.zeros(3); e[i] = sg; Q = Z.rounded(poly, w.get('r', .04), (5 if near else 2)); three = lambda a, z, d: V3((a, d, z)) if ax == 'y' else V3((d, a, z)); d0, d1 = w['depth']; F = [three(a, z, 0.) for a, z in Q]
        s = 1 if np.dot(sum(np.cross(F[j] - F[0], F[j + 1] - F[0]) for j in range(1, len(F) - 1)), e) > 0 else -1; F = F[::s]; S = []
        for a, b in zip(F, F[1:] + F[:1]):
            n = np.cross(b - a, e)
            if np.linalg.norm(n) > 1e-9: S.append((a, n / np.linalg.norm(n)))
        S += [(e * 0 + three(0, 0, min(d0, d1)), -np.eye(3)[i]), (three(0, 0, max(d0, d1)), np.eye(3)[i])]; new = []; pane = []; lo, hi = np.min(F, 0), np.max(F, 0); lo[i], hi[i] = min(d0, d1), max(d0, d1)
        for t in work:
            if (t[:, :3].max(0) < lo).any() or (t[:, :3].min(0) > hi).any(): new.append(t); continue
            q, out = pierce(t, S)
            if q is None: new.append(t); continue
            new += [u for o in out for u in fan(o)]; n = np.cross(t[1, :3] - t[0, :3], t[2, :3] - t[0, :3]); n /= np.linalg.norm(n) + 1e-12
            if n @ e > .2: pane += fan(q)
        work = new
        # лише зовнішній шар стає шибкою
        dep = lambda t: t[:, i].mean() * sg; top = max(map(dep, pane)); keep = []
        for t in pane:
            k = t[:, :3].mean(0); o = [dep(u) for u in pane if u is not t and np.linalg.norm(np.delete(u[:, :3].mean(0) - k, i)) < .05]
            if not o or dep(t) > max(o) - w.get('layer', .03): keep.append(t)
        for t in keep: q = t.copy(); n = np.cross(q[1, :3] - q[0, :3], q[2, :3] - q[0, :3]); n /= np.linalg.norm(n); q[:, :3] -= n * .008; q[:, 6:] = Z.uv('glass', .5, .5); glass.append(q)
        # ущільнювач і відкіс по поверхні
        d = [(np.linalg.norm(b - a), a, b) for a, b in zip(F, F[1:] + F[:1])]; R = [a + (b - a) * k / max(1, math.ceil(l / (.05 if near else .25))) for l, a, b in d for k in range(max(1, math.ceil(l / (.05 if near else .25))))]; j, k_ = [q for q in range(3) if q != i]
        f = full[(fg @ e > .2) & (full[:, :, i].min(1) <= hi[i]) & (full[:, :, i].max(1) >= lo[i])]; a0, b0, c0 = f[:, 0], f[:, 1], f[:, 2]; den = (b0[:, j] - a0[:, j]) * (c0[:, k_] - a0[:, k_]) - (c0[:, j] - a0[:, j]) * (b0[:, k_] - a0[:, k_]); den = np.where(abs(den) < 1e-12, 1e-12, den); pts = []
        for p in R:
            u = ((p[j] - a0[:, j]) * (c0[:, k_] - a0[:, k_]) - (c0[:, j] - a0[:, j]) * (p[k_] - a0[:, k_])) / den; v = ((b0[:, j] - a0[:, j]) * (p[k_] - a0[:, k_]) - (p[j] - a0[:, j]) * (b0[:, k_] - a0[:, k_])) / den; q = (u >= -1e-3) & (v >= -1e-3) & (u + v <= 1.001); D = (a0[:, i] + u * (b0[:, i] - a0[:, i]) + v * (c0[:, i] - a0[:, i]))[q]; p = p.copy(); p[i] = (D * sg).max() * sg if len(D) else np.nan; pts.append(p)
        pts = V3(pts); bad = np.isnan(pts[:, i]); pts[bad, i] = np.interp(np.nonzero(bad)[0], np.nonzero(~bad)[0], pts[~bad, i]) if bad.any() else 0
        for a, b in zip(pts, np.roll(pts, -1, 0)):
            Z.tube(m, a, b, w.get('rim', .011), 'rubber', 6, caps=False); n = np.cross(b - a, e); n = -n / (np.linalg.norm(n) + 1e-12); q = [a, b, b - e * .045, a - e * .045]; [Z.add_tri(m, [q[x] for x in t], [n] * 3, [Z.uv('black', .5, .5)] * 3) for t in ((0, 1, 2), (0, 2, 3))]
        print('   вікно', ax, sg, 'шибка м2', round(sum(np.linalg.norm(np.cross(t[1, :3] - t[0, :3], t[2, :3] - t[0, :3])) / 2 for t in keep), 3), 'точок без поверхні', int(bad.sum()))
    b = spec['box']; o = V3([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2]); ln = Z.uv('lining', .5, .5)
    for t in work:
        k = t[:, :3].mean(0); n = np.cross(t[1, :3] - t[0, :3], t[2, :3] - t[0, :3]); n /= np.linalg.norm(n) + 1e-12
        if b[0] <= k[0] <= b[1] and b[2] <= k[1] <= b[3] and b[4] <= k[2] <= b[5] and n @ ((k - o) / V3((b[1] - b[0], b[3] - b[2], b[5] - b[4]))) > .08: q = t[[0, 2, 1]].copy(); q[:, :3] -= n * .03; q[:, 3:6] = -n; q[:, 6:] = ln; body.append(q)
    body += work; Z.LOW = not near; spec['salon'](m); Z.LOW = False
    for t in m.tris: body.append(V3([np.r_[p, n, u] for p, n, u in t], float))
    return body, glass


def bow_line(n, r=.40, w=1.05, z0=2.34, top=2.925, R=6.):
    """права половина осі дуги знизу до середини: стійка вертикальна, кут - дуга радіуса r, верх - пологе коло радіуса R"""
    c = top - R; k = w - r; zc = c + math.sqrt((R - r) ** 2 - k * k); a1 = math.atan2(zc - c, k); L = [(w, z0)] + [(k + r * math.cos(t), zc + r * math.sin(t)) for t in np.linspace(0, a1, n)] + [(R * math.cos(t), c + R * math.sin(t)) for t in np.linspace(a1, math.pi / 2, max(3, n // 2))[1:]]
    return V3(L)


def bows(P8, T, b, near):
    """замість ламаних кутів і планок дуг - плавно гнуті; прямі стійки моделі лишаються. Форма за фото ZiL-157 truck.jpg, розміри з моделі"""
    P = P8[:, :3]; c = parts(P, T); drop = np.zeros(len(T), bool); ys = []; cx = b['cx']; post = None
    for k in np.unique(c):
        t = T[c == k]; p = P[t.ravel()]; lo, hi = p.min(0), p.max(0)
        if len(t) > 90 or hi[1] > b['y'][1] or lo[1] < b['y'][0] or hi[2] < 2.5: continue
        if hi[2] > 2.8: drop[c == k] = True
        if hi[2] > 2.8 and lo[0] < cx < hi[0]: ys.append((lo[1] + hi[1]) / 2)
        if hi[2] < 2.7 and lo[0] > 0 and post is None:
            g = [u for u in t if np.cross(P[u[1]] - P[u[0]], P[u[2]] - P[u[0]])[0] * -1 > .5 * np.linalg.norm(np.cross(P[u[1]] - P[u[0]], P[u[2]] - P[u[0]]))]; u = max(g, key=lambda u: np.linalg.norm(np.cross(P[u[1]] - P[u[0]], P[u[2]] - P[u[0]]))); post = np.linalg.solve(np.c_[P[u][:, 1] - (lo[1] + hi[1]) / 2, P[u][:, 2], np.ones(3)], P8[u][:, 6:8])
    out = []; H = bow_line(13 if near else 6); H = np.r_[H, (H * (-1, 1))[-2::-1]]; d = np.gradient(H, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; N = np.c_[d[:, 1], -d[:, 0]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(H, axis=0), axis=1))]
    tex = lambda q, l: V3([q * .9, 2.30 - abs((l + .4) % .8 - .4), 1.]) @ post      # фарба із запеченої грані стійки, вздовж дзеркально
    for y in ys:
        for hw, th, sel in ((.036, .017, np.arange(len(H))), (.054, .026, np.nonzero(H[:, 0] > .40)[0]), (.054, .026, np.nonzero(H[:, 0] < -.40)[0])):
            for a, e in ((V3((th, -hw)), V3((th, hw))), (V3((th, hw)), V3((-th, hw))), (V3((-th, hw)), V3((-th, -hw))), (V3((-th, -hw)), V3((th, -hw)))):
                f = V3((a[0] + e[0], a[1] + e[1])); f /= np.linalg.norm(f); pt = lambda i, q: np.r_[cx + H[i, 0] + N[i, 0] * q[0], y + q[1], H[i, 1] + N[i, 1] * q[0], N[i, 0] * f[0], f[1], N[i, 1] * f[0], tex(q[1] if f[1] == 0 else q[0], s[i])]
                for i, j in zip(sel, sel[1:]): Q = [pt(i, a), pt(i, e), pt(j, e), pt(j, a)]; out += [V3([Q[0], Q[1], Q[2]]), V3([Q[0], Q[2], Q[3]])]
            for i, sg in ((sel[0], -1), (sel[-1], 1)):
                Q = [np.r_[cx + H[i, 0] + N[i, 0] * u, y + v, H[i, 1] + N[i, 1] * u, d[i, 0] * sg, 0, d[i, 1] * sg, tex(v, s[i])] for u, v in ((th, -hw), (th, hw), (-th, hw), (-th, -hw))]; out += [V3([Q[0], Q[1], Q[2]]), V3([Q[0], Q[2], Q[3]])]
    for k, t in enumerate(out):      # обхід назовні за нормалями
        if np.cross(t[1, :3] - t[0, :3], t[2, :3] - t[0, :3]) @ t[:, 3:6].sum(0) < 0: out[k] = t[[0, 2, 1]]
    # тент: кожен трикутник на чотири, вершини на новий обвід
    big = [k for k in np.unique(c) if (c == k).sum() > 1000 and P[T[c == k].ravel()][:, 2].min() > 1.4 and P[T[c == k].ravel()][:, 2].max() > 2.9]
    for k in big:
        t = P8[T[c == k]]; drop |= c == k; o = V3((0., 2.16)); q = t.reshape(-1, 8); ang = lambda p: np.arctan2(p[:, 1] - o[1], np.abs(p[:, 0])); rad = lambda p: np.hypot(p[:, 0], p[:, 1] - o[1]); y0 = q[:, 1].max(); e = q[(abs(q[:, 1] - y0) < .002) & (q[:, 2] > 2.17) & (abs(q[:, 4]) < .6)][:, [0, 2]]; A = ang(e).round(3); X = np.unique(A); old = V3([rad(e[A == x]).max() for x in X])
        G_ = bow_line(40); tn = np.gradient(G_, axis=0); tn /= np.linalg.norm(tn, axis=1)[:, None]; G_ = G_ + np.c_[tn[:, 1], -tn[:, 0]] * .052 + (abs(cx), 0); G_ = np.r_[[(G_[0, 0], 2.16)], G_]; ga, gr = ang(G_), rad(G_); order = np.argsort(ga)
        if near: m01, m12, m20 = (t[:, 0] + t[:, 1]) / 2, (t[:, 1] + t[:, 2]) / 2, (t[:, 2] + t[:, 0]) / 2; t = np.concatenate([np.stack(v, 1) for v in ((t[:, 0], m01, m20), (m01, t[:, 1], m12), (m20, m12, t[:, 2]), (m01, m12, m20))])
        q = t.reshape(-1, 8).copy(); u = q[:, [0, 2]]; an = np.clip(ang(u), 0, np.pi / 2); fk = np.interp(an, ga[order], gr[order]) / np.interp(an, X, old); fk = np.where(u[:, 1] > 2.17, 1 + (fk - 1) * np.clip((u[:, 1] - 2.17) / .12, 0, 1), 1.); q[:, 0] = u[:, 0] * fk; q[:, 2] = o[1] + (u[:, 1] - o[1]) * fk
        side = abs(q[:, 4]) < .6; h = 1e-2; r = np.interp(an, ga[order], gr[order]); dr = (np.interp(an + h, ga[order], gr[order]) - np.interp(an - h, ga[order], gr[order])) / (2 * h); nx, nz = r * np.cos(an) + dr * np.sin(an), r * np.sin(an) - dr * np.cos(an); up = side & (u[:, 1] > 2.3); l = np.hypot(nx, nz); q[up, 3] = (np.sign(u[:, 0]) * nx / l)[up]; q[up, 5] = (nz / l)[up]; q[up, 4] *= .5; out += list(q.reshape(-1, 3, 8)[:, [0, 2, 1]])
    print('   дуг', len(ys), 'прибрано', int(drop.sum()), 'додано', len(out)); return T[~drop], out


def rewrite(f, spec):
    L, A, I, S = parse(f); P8 = np.c_[A[:, 0], -A[:, 2], A[:, 1], A[:, 3], -A[:, 5], A[:, 4], A[:, 6:8]]; vt, idx, runs = [], [], []; seen = {}
    def put(tris):
        a = len(idx)
        for t in tris:
            for p in t[[0, 2, 1]]:
                n = p[3:6] / (np.linalg.norm(p[3:6]) + 1e-12); k = '%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.5f\t%.5f' % (p[0], p[2], -p[1], n[0], n[2], -n[1], p[6], p[7])
                if k not in seen: seen[k] = len(vt); vt.append('VT\t' + k)
                idx.append(seen[k])
        runs.append((a, len(idx) - a))
    for j, (a, n) in enumerate(S):
        T = I[a:a + n].reshape(-1, 3); T, more = bows(P8, T, spec['bows'], j == 0) if 'bows' in spec else (T, []); body, glass = open_cab(P8, T, spec, j == 0); put(body + more); put([] if spec.get('noglass') else glass)
    o = []; it = iter(runs); done = False
    for l in L:
        if l.startswith('POINT_COUNTS'): o += [MARK, 'POINT_COUNTS\t%d\t0\t0\t%d' % (len(vt), len(idx))]
        elif l.startswith('GLOBAL_no_blend') or l.startswith('VT'): continue
        elif l.startswith('IDX'):
            if not done: o += vt + ['IDX10\t' + '\t'.join(map(str, idx[k:k + 10])) for k in range(0, len(idx) // 10 * 10, 10)] + ['IDX\t%d' % k for k in idx[len(idx) // 10 * 10:]]; done = True
        elif l.startswith('TRIS'):
            a, g = next(it), next(it); o += ['TRIS\t%d\t%d' % a] + (['ATTR_blend', 'TRIS\t%d\t%d' % g] if g[1] else [])
        else: o.append(l)
    open(f, 'w', encoding='utf8', newline='\n').write('\n'.join(o)); print(os.path.basename(f), [n // 3 for _, n in runs])


# ---------------------------------------------------------------- ЗІЛ-157: усе від точки y0 (задня стінка кабіни 0,60 у моделі бортової машини)
def zil157(dy=0., dz=0.):
    WS = [(.045, 1.880), (.640, 1.862), (.652, 2.165), (.590, 2.200), (.300, 2.222), (.045, 2.230)]; DW = [(.780, 1.812), (1.360, 1.800), (1.372, 1.830), (1.285, 2.005), (1.180, 2.084), (.800, 2.084), (.768, 2.020)]; sh = lambda P: [(a + dy, z + dz) for a, z in P]; w = []
    for s in (-1, 1): w += [dict(axis='y', sign=1, poly=[(s * a, z + dz) for a, z in WS], depth=(1.30 + dy, 1.66 + dy), r=.035), dict(axis='x', sign=s, poly=sh(DW), depth=(s * .60, s * .95), r=.045)]

    def salon(m):
        a, z = dy, dz; Z.boxr(m, -.66, .66, .72 + a, 1.12 + a, 1.34 + z, 1.50 + z, 'seat', .04); Z.rext(m, [(.66 + a, 1.46 + z), (.80 + a, 1.46 + z), (.72 + a, 1.98 + z), (.64 + a, 1.98 + z)], -.66, .66, .03 if not Z.LOW else 0, Z.flat('seat'), 'x', 2 if not Z.LOW else 0)
        Z.boxr(m, -.70, .70, 1.38 + a, 1.52 + a, 1.60 + z, 1.82 + z, 'lining', .03); CG.wheel(m, -.36, 1.20 + a, 1.80 + z, .62, .225, L=.55); CG.dials(m, -.30, 1.378 + a, 1.73 + z, 4, .10); Z.boxr(m, .12, .56, 1.366 + a, 1.384 + a, 1.65 + z, 1.78 + z, 'lining', .008); Z.boxr(m, -.74, .74, .62 + a, 1.6 + a, 1.10 + z, 1.13 + z, 'black', .004)
        if not Z.LOW:
            for x in (0., .09, .18): Z.tube(m, (x, 1.34 + a, 1.12 + z), (x, 1.18 + a, 1.56 + z), .009, 'black', 6); Z.revolve(m, [(0, -.018), (.018, 0), (0, .018)], (x, 1.18 + a, 1.565 + z), (0, 0, 1), Z.flat('black'), 10, caps=False)
    return dict(windows=w, bows=dict(cx=-.026, y=(-3.4, .45)), box=(-.95, .95, .28 + dy, 1.72 + dy, 1.10 + dz, 2.45 + dz), repaint=[(-.70, .70, 1.36 + dy, 1.70 + dy, 1.835 + dz, 2.262 + dz)], salon=salon)


#      файли з одним атласом, розмальовки, рельєф, чиста точка фарби (координата моделі), опис кабіни
JOBS = [dict(objs=('zil157_khaki', 'zil157_blue', 'zil157_tent_khaki'), texs=('zil157_khaki', 'zil157_blue'), nml='zil157_NML', paint=(.86, 1.05, 1.55), spec=zil157()),
        dict(objs=('pr11_loaded_khaki', 'pr11_empty_khaki'), texs=('pr11_khaki',), nml='pr11_NML', paint=(.86, 4.797, 1.55), spec={k: v for k, v in zil157(3.747).items() if k != 'bows'})]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else '..'; only = sys.argv[2] if len(sys.argv) > 2 else ''
    for j in JOBS:
        if only not in j['objs'][0]: continue
        F = [os.path.join(out, 'objects/vehicles/%s.obj' % n) for n in j['objs']]
        if any(MARK in open(f, encoding='utf8').read() for f in F): print(j['objs'], 'уже зроблено'); continue
        _, A, _, _ = parse(F[0]); q = V3(j['paint']); uv = A[np.linalg.norm(np.c_[A[:, 0], -A[:, 2], A[:, 1]] - q, axis=1).argmin(), 6:8]; T = [os.path.join(out, 'textures/%s.png' % t) for t in j['texs']]
        if j['spec'].get('repaint'): clean(T, F[0], j['spec']['repaint'])
        Z.REG, Z.W, Z.H = tiles(T, os.path.join(out, 'textures/%s.png' % j['nml']), F, uv); [rewrite(f, j['spec']) for f in F]


if __name__ == '__main__': main()
