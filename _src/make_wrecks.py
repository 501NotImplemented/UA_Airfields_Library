"""Списана техніка на покинутих полях: vehicles/wreck_laz695_red, wreck_zil157_khaki, wreck_zaz968_blue.

Джерело - готові об'єкти бібліотеки laz695_red, zil157_khaki, zaz968_blue (автори моделей і ліцензії - у make_laz695.py, make_zil157.py, make_cars.py).
Зміни: знято колеса, кузов осів на дерев'яні бруси, частини шибок немає, фарба вигоріла й заіржавіла. Вигляд узагальнений, не за фото конкретної машини.
Осі: x праворуч, y перед, z вгору. Запуск: python make_wrecks.py [тека виводу]"""
import os

import cv2
import numpy as np
from PIL import Image

import make_mig29 as M
from library_paths import LIBRARY, object_path, texture_path
from xpobj import Mesh, write_obj8

# осі (y, радіус, де ставити бруси); xin - що ближче до середини, те не колесо; sink - наскільки осів кузов; нахили в градусах; lost - частка вибитих шибок
CARS = {'laz695_red': dict(axles=[(2.51, .56), (-1.67, .56)], blocks=[2.51, -1.67], xin=.44, sink=.22, pitch=.5, roll=1.1, lost=.55, bx=.55, lod=(220, 2500), seed=4),
        'zil157_khaki': dict(axles=[(2.43, .56), (-1.18, .56), (-2.31, .56)], blocks=[2.43, -1.75], xin=.6, sink=.16, pitch=-.7, roll=-.9, lost=1, bx=.45, lod=(150, 2000), seed=11),
        'zaz968_blue': dict(axles=[(1.275, .34), (-.945, .34)], blocks=[1.27, -.95], xin=.48, sink=.12, pitch=.6, roll=1.4, lost=.6, bx=.42, lod=(110, 1200), seed=23)}


def read(path):
    """OBJ8 -> [(LOD, прозоре?, трикутники (n, 3, 8) в осях генератора, проти годинникової)]"""
    vt, ix, out, lod, blend = [], [], [], 0, False
    for l in open(path):
        p = l.split()
        if not p: continue
        if p[0] == 'VT': vt.append([float(v) for v in p[1:9]])
        elif p[0] in ('IDX10', 'IDX'): ix += [int(v) for v in p[1:]]
        elif p[0] == 'ATTR_LOD': lod = 0 if float(p[1]) == 0 else 1
        elif p[0] in ('ATTR_blend', 'ATTR_no_blend'): blend = p[0] == 'ATTR_blend'
        elif p[0] == 'TRIS': out.append((lod, blend, int(p[1]), int(p[2])))
    v = np.array(vt, np.float64); v = np.stack([v[:, 0], -v[:, 2], v[:, 1], v[:, 3], -v[:, 5], v[:, 4], v[:, 6], v[:, 7]], 1); ix = np.array(ix)
    return [(l, b, v[ix[s:s + c]].reshape(-1, 3, 8)[:, ::-1].copy()) for l, b, s, c in out]


def parts(t):
    """номер зв'язної деталі для кожного трикутника"""
    _, i = np.unique((t[..., :3].reshape(-1, 3) * 2000).round().astype(int), axis=0, return_inverse=True); i = i.reshape(-1, 3); r = np.arange(i.max() + 1)
    while True:
        m = r[i].min(1); q = r.copy(); np.minimum.at(q, i.ravel(), m.repeat(3)); q = q[q]
        if (q == r).all(): return r[i[:, 0]]
        r = q


def unwheel(t, C, whole):
    """прибирає деталі, що цілком лежать у колесі; у дальньому LOD деталі злиті, тож там - окремі трикутники"""
    k = parts(t) if whole else np.arange(len(t)); n = k.max() + 1; p = t[..., :3]; dead = np.zeros(n, bool)
    for y, r in C['axles']:
        d = np.zeros(n); np.maximum.at(d, k, np.hypot(p[..., 1] - y, p[..., 2] - r + .02).max(1)); x = np.full(n, 9.); np.minimum.at(x, k, np.abs(p[..., 0]).min(1)); w = np.zeros(n); np.maximum.at(w, k, np.abs(p[..., 0]).max(1)); dead |= (d < r + .03) & ((x > C['xin']) | whole & (w > C['xin'] + .06) & (np.bincount(k, minlength=n) < 60))      # дрібні уламки маточин теж геть
    return t[~dead[k]]


def raster(t, N):
    """точка й нормаль поверхні для кожного пікселя атласу"""
    P = np.zeros((N, N, 3), np.float32); Q = np.zeros((N, N, 3), np.float32); W = np.zeros((N, N), bool)
    uv = np.stack([t[..., 6] * N - .5, (1 - t[..., 7]) * N - .5], 2)
    for a, q in zip(uv, t):
        lo = np.maximum(np.floor(a.min(0)).astype(int) - 1, 0); hi = np.minimum(np.ceil(a.max(0)).astype(int) + 2, N); d = np.linalg.det(np.stack([a[1] - a[0], a[2] - a[0]]))
        if abs(d) < 1e-9 or (hi <= lo).any(): continue
        x, y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1])); x, y = x - a[0, 0], y - a[0, 1]; e, f = a[1] - a[0], a[2] - a[0]
        u = (x * f[1] - y * f[0]) / d; v = (y * e[0] - x * e[1]) / d; m = 1.2 / np.sqrt(abs(d)); ok = (u > -m) & (v > -m) & (u + v < 1 + m); s = (slice(lo[1], hi[1]), slice(lo[0], hi[0])); w = np.stack([1 - u - v, u, v], 2)[ok]
        P[s][ok] = w @ q[:, :3]; Q[s][ok] = w @ q[:, 3:6]; W[s] |= ok
    return P, Q / np.maximum(np.linalg.norm(Q, axis=2, keepdims=True), 1e-6), W


def settle(t, C):
    a, b = np.radians((C['pitch'], C['roll'])); R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    t = t.copy(); t[..., :3] = t[..., :3] @ R.T - (0, 0, C['sink']); t[..., 3:6] = t[..., 3:6] @ R.T; return t


def free(W, h, w):
    I = cv2.integral(cv2.dilate(W.astype(np.uint8), np.ones((9, 9), np.uint8))); f = np.argwhere(I[h:, w:] - I[:-h, w:] - I[h:, :-w] + I[:-h, :-w] == 0); return f[len(f) // 2]


def beam(m, c, size, along_x, rect, rng):
    """брус із фасками: волокна вздовж довгої сторони, торці - окремий квадрат текстури"""
    u0, v0, u1, v1, e0, e1 = rect; L, w, h = size; b = .012; turn = rng.uniform(-.06, .06) + (0 if along_x else np.pi / 2); R = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    ring = [(-w / 2 + b, 0), (w / 2 - b, 0), (w / 2, b), (w / 2, h - b), (w / 2 - b, h), (-w / 2 + b, h), (-w / 2, h - b), (-w / 2, b)]
    at = lambda s, p: tuple(np.r_[R @ (s * L / 2, p[0]), p[1]] + c); n3 = lambda p: tuple(np.r_[R @ (p[0], p[1]), p[2]]); run = rng.uniform(0, .25)
    for i in range(8):
        p, q = ring[i], ring[(i + 1) % 8]; d = np.array((q[0] - p[0], q[1] - p[1])); n = n3((0, d[1], -d[0]) / np.linalg.norm(d)); a, z = v0 + (v1 - v0) * (i % 4) / 4, v0 + (v1 - v0) * (i % 4 + 1) / 4; x0, x1 = u0 + (u1 - u0) * run, u0 + (u1 - u0) * (run + .7)
        A, B, D, E = (at(-1, p), n, (x0, a)), (at(1, p), n, (x1, a)), (at(1, q), n, (x1, z)), (at(-1, q), n, (x0, z)); m.tris += [(A, D, B), (A, E, D)]
    for s in (-1, 1):
        n = n3((s, 0, 0)); V = [(at(s, p), n, (e0 + (e1 - e0) * (p[0] / w + .5), v0 + (v1 - v0) * p[1] / h)) for p in ring][::s]
        m.tris += [(V[0], V[i], V[i + 1]) for i in range(1, 7)]


def cribs(t, C, rect, rng):
    """стоси брусів від землі до найнижчої деталі над ними"""
    m = Mesh(); q = t[..., :3]; s = np.concatenate([(q[:, 0] * i + q[:, 1] * j + q[:, 2] * (6 - i - j)) / 6 for i in range(7) for j in range(7 - i)]); tall = []
    for y in C['blocks']:
        for x in (-C['bx'], C['bx']):
            k = (np.abs(s[:, 0] - x) < .20) & (np.abs(s[:, 1] - y) < .20); h = s[k][:, 2].min() + .006 if k.any() else 0; tall.append(round(float(h), 2)); n = max(1, round(h / .15))
            for i in range(n):
                f = h / n
                for o in (-.14, .14): beam(m, np.array((x, y, i * f)) + ((0, o, 0) if i % 2 == 0 else (o, 0, 0)), (.62, .17, f), i % 2 == 0, rect, rng)
    print('стоси, м', tall); return m


def main(name, C):
    src = read(os.path.join(LIBRARY, 'objects', 'vehicles', name + '.obj')); base = name.split('_')[0]; rng = np.random.default_rng(C['seed'])
    im = Image.open(os.path.join(LIBRARY, 'textures', name + '.png')).convert('RGBA'); N = im.width; rgba = np.asarray(im).astype(np.float32); rgb = rgba[..., :3].copy(); nm = np.asarray(Image.open(os.path.join(LIBRARY, 'textures', base + '_NML.png')).convert('RGBA').resize((N, N))).astype(np.float32)
    near, far = (next(t for l, b, t in src if l == k and not b) for k in (0, 1)); glass = {l: t for l, b, t in src if b}; P, Q, W = raster(near, N); z = P[..., 2]; up = np.clip(Q[..., 2], 0, 1); wall = 1 - np.abs(Q[..., 2])
    P0 = P.reshape(-1, 3); warp = np.stack([M.noise3(P0, .004, (.07,) * 3, 90 + i) for i in range(3)], 1) * .022 + np.stack([M.noise3(P0, .002, (.02,) * 3, 95 + i) for i in range(3)], 1) * .007; PW = (P0 + warp).astype(np.float32)      # викривлення простору: плями без сітки шуму
    n = lambda s, k: M.noise3(PW, .003, s, C['seed'] + k).reshape(N, N); smooth = lambda a, b, v: (lambda q: q * q * (3 - 2 * q))(np.clip((v - a) / (b - a), 0, 1))
    big, mid, fine, run = n((.45, .45, .4), 1), n((.12, .12, .12), 2), n((.03, .03, .03), 3), n((.035, .035, .7), 4); top = np.quantile(z[W], .98)
    field = .62 * big + .42 * mid + .22 * fine + .75 * np.clip((.32 * top - z) / (.32 * top), 0, 1) + .55 * up + .30 * wall * np.clip(run, -1, 2); cut = np.quantile(field[W], .60); rust = smooth(cut - .10, cut + .22, field); ring = smooth(cut - .42, cut - .05, field) * (1 - rust)      # ring - рудий патьок навколо іржі
    pane = np.zeros((N, N), bool)
    if base == 'zil157':      # шибки ЗІЛ запечено темними: тепер це порожні вікна
        r, g, b = (rgb[..., i] for i in range(3)); pane = cv2.morphologyEx((W & (z > 1.8) & (P[..., 1] > .39) & (np.abs(P[..., 0]) < .95) & (b - r > 4) & (r < 62)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    grey = rgb.mean(2, keepdims=True); old = (rgb * .62 + grey * .38) * .86 + 22 * (grey / 255 + .25); old *= (1 + .05 * np.clip(mid, -2, 2))[..., None]
    moss = (np.clip(up - .5, 0, .5) * np.clip(big + .4, 0, 1))[..., None] * .6; old = old * (1 - moss) + np.array((84, 88, 58)) * moss; tint = np.array((128, 84, 54), np.float32); old = old * (1 - .5 * ring[..., None]) + tint * grey / 150 * .5 * ring[..., None]
    hue = np.clip(.5 + .28 * fine + .22 * mid, 0, 1)[..., None]; iron = np.array((54, 35, 28)) * (1 - hue) + np.array((108, 64, 41)) * hue; iron = iron * np.clip(.55 + .55 * grey / max(float(np.median(grey[W])), 40), .45, 1.15)
    deep = smooth(cut + .15, cut + .95, field + .35 * n((.06, .06, .10), 7))[..., None]; iron = iron * (1 - .48 * deep) + np.array((46, 33, 30)) * .22 * deep      # давня іржа посеред плям темніша
    out = old * (1 - rust[..., None]) + iron * rust[..., None]; out[pane] = (13, 13, 12); out[~W] = rgb[~W]
    pit = rust * (fine + .6 * mid) * 1.6; gx, gy = (np.roll(pit, -1, 1) - np.roll(pit, 1, 1)) * 9, (np.roll(pit, -1, 0) - np.roll(pit, 1, 0)) * 9; keep = W & ~pane; nm[..., 0][keep] -= gx[keep]; nm[..., 1][keep] += gy[keep]
    nm[..., 2] = np.where(W, nm[..., 2] * (1 - rust) * .6, nm[..., 2]); nm[..., 3] = np.where(W, np.minimum(nm[..., 3], 120) * .55 * (1 - rust) + 16 * rust, nm[..., 3]); nm[pane] = (128, 128, 0, 10)
    H, L = 64, 288; y, x = free(W, H + 8, L + 8) + 4; gr = np.arange(L)[None] / L; v = np.arange(H)[:, None] / H; q = np.stack([np.broadcast_to(gr * 1.2, (H, L)), np.broadcast_to(v * .7, (H, L)), np.zeros((H, L))], 2).reshape(-1, 3).astype(np.float32)      # сіре старе дерево: волокна, тріщини, торець
    g1, g2 = (M.noise3(q, .004, s, 60 + i).reshape(H, L) for i, s in enumerate(((.5, .012, 1), (.16, .03, 1)))); tone = 1 + .13 * np.clip(g1, -2, 2) + .07 * g2; crack = smooth(1.1, 1.7, g1); wood = np.array((112, 102, 88)) * (tone * (1 - .55 * crack))[..., None]
    e = L - H; yy, xx = np.mgrid[:H, :H] / H - .5; rr = np.hypot(xx + .12, yy - .08); wood[:, e:] = np.array((104, 92, 76)) * (1 + .12 * np.sin(rr * 70) - .25 * (rr > .52))[..., None]; out[y - 3:y + H + 3, x - 3:x + L + 3] = cv2.copyMakeBorder(wood.astype(np.float32), 3, 3, 3, 3, cv2.BORDER_REPLICATE)
    nm[y - 3:y + H + 3, x - 3:x + L + 3] = (128, 128, 0, 14); nm[y:y + H, x:x + L, 1] += np.gradient(g1, axis=0) * 22; rect = ((x + 2) / N, 1 - (y + H - 2) / N, (x + e - 2) / N, 1 - (y + 2) / N, (x + e + 2) / N, (x + L - 2) / N)
    a = np.full((N, N, 1), 255, np.float32); rows = rgba[..., 3] < 255; a[rows] = rgba[rows][:, 3:]; out[rows] = rgb[rows]; Image.fromarray(np.concatenate([out, a], 2).clip(0, 255).astype(np.uint8), 'RGBA').save(texture_path('wreck_%s.png' % name), compress_level=9); Image.fromarray(nm.clip(0, 255).astype(np.uint8), 'RGBA').save(texture_path('wreck_%s_NML.png' % base), compress_level=9)
    solid = {0: settle(unwheel(near, C, True), C), 1: settle(unwheel(far, C, False), C)}; wood = cribs(solid[0], C, rect, rng); print(name, 'трикутників', len(near), '->', len(solid[0]), 'дальній', len(far), '->', len(solid[1]), 'низ', solid[0][..., 2].min().round(3), 'іржа', rust[W].mean().round(2), 'шибки', pane.sum())
    gone = []
    if 0 in glass:
        k = parts(glass[0]); ids = [i for i in np.unique(k) if rng.random() < C['lost']]; gone = [(glass[0][k == i][..., :3].min((0, 1)) - .03, glass[0][k == i][..., :3].max((0, 1)) + .03) for i in ids]; print('шибок', len(np.unique(k)), 'вибито', len(ids))
    lods = []; D = [0] + list(C['lod'])
    for l in (0, 1):
        m = Mesh(); m.tris = [tuple((tuple(p[:3]), tuple(p[3:6]), tuple(p[6:8])) for p in t) for t in solid[l]] + wood.tris; s = [(m, ['ATTR_no_blend\t0.5'])]
        if l in glass:
            c = glass[l][..., :3].mean(1); dead = np.zeros(len(c), bool)
            for lo, hi in gone: dead |= ((c > lo) & (c < hi)).all(1)
            w = Mesh(); w.tris = [tuple((tuple(p[:3]), tuple(p[3:6]), tuple(p[6:8])) for p in t) for t in settle(glass[l][~dead], C)]; s.append((w, ['ATTR_blend']))
        lods.append((D[l], D[l + 1], s))
    write_obj8(object_path('vehicles/wreck_%s.obj' % name), lods, '../../textures/wreck_%s.png' % name, '../../textures/wreck_%s_NML.png' % base)


if __name__ == '__main__':
    for n, c in CARS.items(): main(n, c)
