"""Літаки-пам'ятники на бетонному пілоні: monuments/mig21_pylon, su17_pylon, l39_pylon. Шасі випущене, написів і табличок з текстом немає.

Планери беруться з готових aircraft/mig21_metal, su17_faded, l39_grey (автори й ліцензії в README.md), їхні файли лише читаються.
Пілон за зразком літаків-пам'ятників України на Wikimedia Commons (Оржиця, Краматорськ, Макарів); висоти, кут і плита узагальнені.
Одна спільна текстура monuments.png: три чверті - літаки, одна - бетон, плити, бронза. Осі: x праворуч, y ніс, z вгору.
Запуск: python make_monument.py [тека виводу]"""
import math
import os

import cv2
import numpy as np
from PIL import Image

import make_skp11 as Z
from asset_kit import Kit, face, solid
from library_paths import LIBRARY, object_path, texture_path
from make_stand_equipment import box
from xpobj import Mesh, write_obj8

# літак, текстура, нормалі, чверть атласу, y кріплення (зад, перед), кут, висота черева над землею в середині кріплення
PLANES = {'mig21_pylon': ('mig21_metal', 'mig21_metal', 'mig21', (0, 0), (-2.6, -.8), 27, 4.6),
          'su17_pylon': ('su17_faded', 'su17_faded', 'su17', (1, 0), (-3., -.9), 24, 5.0),
          'l39_pylon': ('l39_grey', 'l39_grey', 'l39', (0, 1), (-3.9, -2.3), 22, 3.9)}
K = Kit('monument_base', {'conc': (0, 0, 2048, 1024), 'slab': (0, 1024, 1024, 1024), 'granite': (1024, 1024, 1024, 512), 'steel': (1024, 1536, 1024, 96), 'bronze': (1024, 1632, 320, 224)}, 2048, 2048, ('steel',), 63)
PPM = 2048 / 7.2


def textures():
    s = K.cut
    K.concrete('conc', (176, 173, 163), .55, None, 0, .30); K.lines('conc', (.25, .5, .75), (.36, .70), 2, .72, 1.4)
    K.concrete('slab', (150, 147, 138), .45, (205, 205), 0, .35); K.fill('granite', (104, 96, 92), 120, 0, .10, .04)
    g = K.n('granite', 1.6); K.blend('granite', np.clip(g - .9, 0, 1) * .6, (44, 40, 40)); K.blend('granite', np.clip(-g - 1.1, 0, 1) * .6, (176, 166, 158)); K.blend('granite', np.clip(K.n('granite', 60) - .7, 0, 1) * .3, (150, 146, 136))
    K.paint('steel', (112, 116, 118), 2.0, .12, 80, 90, .25); K.paint('bronze', (104, 82, 46), 3., .08, 120, 190, .12); K.lines('bronze', (.05, .95), (.07, .93), 5, .6, 4); K.save(1)
    base, n = [np.asarray(Image.open(texture_path(f)).convert('RGBA')) for f in ('monument_base.png', 'monument_base_NML.png')]
    A, N = np.zeros((4096, 4096, 4), np.uint8), np.zeros((2048, 2048, 4), np.uint8); A[2048:, 2048:] = base; N[1024:, 1024:] = cv2.resize(n, (1024, 1024), interpolation=cv2.INTER_AREA)
    for _, tex, nml, (i, j), *_ in PLANES.values():
        a, b = [np.asarray(Image.open(os.path.join(LIBRARY, 'textures', f + '.png')).convert('RGBA')) for f in (tex, nml + '_NML')]
        A[j * 2048:j * 2048 + 2048, i * 2048:i * 2048 + 2048] = cv2.resize(a, (2048, 2048), interpolation=cv2.INTER_AREA); N[j * 1024:j * 1024 + 1024, i * 1024:i * 1024 + 1024] = cv2.resize(b, (1024, 1024), interpolation=cv2.INTER_AREA)
    Image.fromarray(A).save(texture_path('monuments.png'), optimize=True); Image.fromarray(N).save(texture_path('monuments_NML.png'), optimize=True)
    for f in ('monument_base.png', 'monument_base_NML.png'): os.remove(texture_path(f))


def read(name):
    """[[(вершини k x 3 x 8 у осях генератора, прозоре)] для кожного LOD]"""
    V, I, out, blend = [], [], [], False
    for l in open(os.path.join(LIBRARY, 'objects', 'aircraft', name + '.obj')):
        q = l.split()
        if not q: continue
        if q[0] == 'VT': V.append([float(a) for a in q[1:9]])
        elif q[0] in ('IDX', 'IDX10'): I += map(int, q[1:])
        elif q[0] == 'ATTR_LOD': out.append([])
        elif q[0] in ('ATTR_blend', 'ATTR_no_blend'): blend = q[0] == 'ATTR_blend'
        elif q[0] == 'TRIS': out[-1].append((int(q[1]), int(q[2]), blend))
    V = np.array(V); V = V[:, [0, 2, 1, 3, 5, 4, 6, 7]]; V[:, [1, 4]] *= -1; I = np.array(I).reshape(-1, 3)[:, [0, 2, 1]]
    return [[(V[I[a // 3:(a + c) // 3]], b) for a, c, b in lod] for lod in out]


def belly(T, ys):
    """низ фюзеляжу біля осі на відстанях ys (перетин трикутників із вертикалями x = 0, ±0.15)"""
    P = T[..., :3]; out = []
    for y in ys:
        z = []
        for x in (-.15, .01, .15):
            a, b, c = P[:, 0], P[:, 1], P[:, 2]; d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1]); d = np.where(abs(d) < 1e-9, 1e9, d)
            u = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / d; v = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / d; k = (u >= 0) & (v >= 0) & (u + v <= 1) & (abs(d) < 1e8)
            z.append((u * a[:, 2] + v * b[:, 2] + (1 - u - v) * c[:, 2])[k].min())
        out.append(max(z))
    return np.array(out)


def pylon(m, top, y0, low):
    """бетонний пілон: профіль у площині yz, звужується догори; top - (y, z) верхнього краю від заду до переду"""
    (yb, zb), (yf, zf) = top[0], top[-1]; n = 4 if low else 14; F0, R0 = yb - .5, yb - 3.3; rows = []
    for t in np.linspace(0, 1, n + 1):
        f = np.array((F0 + (yf - F0) * t ** .92, zf * t)); r = np.array((R0 + (yb - R0) * (1 - (1 - t) ** 1.35), zb * t ** 1.12)); w = .34 - .13 * t; c = .05
        rows.append([(-w, r[0] + c, r[1]), (-w, f[0] - c, f[1]), (-w + c, f[0], f[1]), (w - c, f[0], f[1]), (w, f[0] - c, f[1]), (w, r[0] + c, r[1]), (w - c, r[0], r[1]), (-w + c, r[0], r[1])])
    for p, q in zip(rows, rows[1:]):
        for i in range(8):
            a, b, c, d = [np.array(v) for v in (p[i], p[(i + 1) % 8], q[(i + 1) % 8], q[i])]; nn = np.cross(b - a, d - a); nn /= np.linalg.norm(nn); ctr = np.array((0, (a[1] + b[1] + c[1] + d[1]) / 4 + (.5 if i in (6, 7) or i in (5,) else -.5 if i in (1, 2, 3) else 0), a[2])); s = 1 if nn @ ((a + b + c + d) / 4 - ctr) > 0 else -1
            side = i in (0, 4); U = [Z.uv('conc', ((v[1] - R0 if side else v[0] + .5 + (3 if i < 4 else 5)) + .1) / 7.2, min(v[2] / 3.6 if v[2] < 3.55 else (7.1 - v[2]) / 3.6, 1)) for v in (a, b, c, d)]; P = [a, b, c, d]
            face(m, P[::s], nn * s, U[::s])
    # сталеве ложе під фюзеляжем і пластини з болтами
    for (a, az), (b, bz) in zip(top, top[1:]):
        for s in (-1, 1):
            x = s * .215; P = [np.array(v) for v in ((x, a, az - .30), (x, b, bz - .30), (x, b, bz + .05), (x, a, az + .05))]; face(m, P[::s], (s, 0, 0), [Z.uv('steel', *q) for q in ((0, 0), (.2, 0), (.2, 1), (0, 1))][::s])
            if not low:
                for k in (.25, .75): y, z = a + (b - a) * k, az + (bz - az) * k - .20; box(m, x - .02, x + .02, y - .022, y + .022, z - .022, z + .022, 'steel', .006)


def plinth(m, yc, low):
    solid(m, -3.2, 3.2, yc - 4.3, yc + 4.3, -.25, .10, 'slab', (3.6, 3.6)); solid(m, -1.35, 1.35, yc - 2.9, yc + 3.5, .10, .30, 'granite', (2.4, 1.2)); solid(m, -.95, .95, yc - 2.5, yc + 3.1, .30, .48, 'granite', (2.4, 1.2))
    y = yc + 2.45; P = lambda x, a, z: (x, y + a, z)      # похилий камінь із порожньою бронзовою дошкою перед пілоном
    solid(m, -.48, .48, y - .28, y + .02, .48, .80, 'granite', (2.4, 1.2)); n = np.array((0, .94, .34)); n /= np.linalg.norm(n)
    Q = [(.48, .42, .48), (-.48, .42, .48), (-.48, .02, .80), (.48, .02, .80)]; face(m, [P(*q) for q in Q], np.array((0, .62, .78)), [Z.uv('granite', *q) for q in ((0, 0), (.4, 0), (.4, .4), (0, .4))])
    for s in (-1, 1): T = [P(s * .48, .02, .48), P(s * .48, .42, .48), P(s * .48, .02, .80)]; face(m, T[::s], (s, 0, 0), [Z.uv('granite', *q) for q in ((0, 0), (.2, 0), (0, .3))][::s])
    e = np.array((0, .62, .78)) * .012; q = [np.array(P(x, .42 - .4 * k, .48 + .32 * k)) + e for x, k in ((.36, .16), (-.36, .16), (-.36, .84), (.36, .84))]; face(m, q, (0, .62, .78), [Z.uv('bronze', *u) for u in ((0, 0), (1, 0), (1, 1), (0, 1))])


def add(m, T, off):
    i, j = off
    for t in T: m.tris.append(tuple((tuple(v[:3]), tuple(v[3:6]), ((i + v[6]) / 2, (1 - j + v[7]) / 2)) for v in t))


if __name__ == '__main__':
    textures()
    for name, (src, _, _, off, (ya, yb), ang, H) in PLANES.items():
        lods = read(src); ys = np.linspace(ya, yb, 7); solidT = np.concatenate([t for t, b in lods[0] if not b]); zb = belly(solidT, ys); a = math.radians(ang); R = np.array(((1, 0, 0), (0, math.cos(a), -math.sin(a)), (0, math.sin(a), math.cos(a)))); c = np.array((0, (ya + yb) / 2, zb[3])); D = np.array((0, 0, H))
        tf = lambda P: (P - c) @ R.T + D; W = tf(np.stack([ys * 0, ys, zb + .04], 1)); top = [(p[1], p[2]) for p in W]; top[0] = (top[0][0], top[0][1]); L = []
        line = np.poly1d(np.polyfit([p[0] for p in top], [p[1] for p in top], 1)); sh = min(p[1] - line(p[0]) for p in top); yc = (top[0][0] - .5 + top[0][0] - 3.3) / 2; print(name, 'черево', zb.round(2), 'відхилення', round(sh, 3))
        for k, (lod, (n0, n1)) in enumerate(zip(lods, ((0, 250), (250, 4000)))):
            Z.LOW = k > 0; K.bind(); base = Mesh(); plinth(base, yc, k > 0); pylon(base, top, yc, k > 0); base.tris = [tuple((p, n, (.5 + u / 2, v / 2)) for p, n, (u, v) in t) for t in base.tris]; clear = Mesh()
            for T, b in lod: T = T.copy(); T[..., :3] = tf(T[..., :3]); T[..., 3:6] = T[..., 3:6] @ R.T; add(clear if b else base, T, off)
            for q in (base, clear): q.tris = [tuple(((p[0], p[1] - yc, p[2]), n, u) for p, n, u in t) for t in q.tris]
            L.append((n0, n1, [(base, ['ATTR_no_blend\t0.5']), (clear, ['ATTR_blend'])]))
        Z.LOW = False; write_obj8(object_path('monuments/%s.obj' % name), L, '../../textures/monuments.png', '../../textures/monuments_NML.png'); P = np.array([v[0] for t in L[0][2][0][0].tris for v in t]); print([sum(len(p[0].tris) for p in l[2]) for l in L], P.min(0).round(2), P.max(0).round(2))
