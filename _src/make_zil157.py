"""Бортовий ЗІЛ-157: vehicles/zil157_khaki, zil157_blue (відкрита платформа з дугами) і zil157_tent_khaki (під тентом).

Основа: «ZIL157 bort platforma», Labus (JLabus), CC BY 4.0, https://sketchfab.com/3d-models/zil157-bort-platforma-cc8cd08ccbff40898ffedf40f9aa04bb
Зміни: масштаб за базою 4,23 м і колесами, сітку спрощено, текстури перепечено в один атлас, нові кольори, темне скло; тент власний, натягнутий по дугах моделі.
Припущення: блакитна кабіна цивільної машини, форма задньої завіси тента. Осі: x праворуч, y перед, z вгору; колеса на z = 0.
Запуск: 1) python make_zil157.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_zil157.py paint робоча_тека [тека виводу]
Після генератора: baked_glass.py (справжнє скло, салон, гладкі дуги й тент), потім headlamps.py."""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import numpy as np

import sf_aircraft as A

K = 1.87; Y = lambda y: -(y + .212) * K; Z = lambda z: (z + .0357) * K      # координати джерела -> метри моделі


def prep(work, glb):
    f = A.images(glb, work); r = {}
    for m, i, c, tol in (('Material', 3, (98, 93, 64), 46), ('Material.002', 6, (112, 107, 68), 52)):
        a = A.arr(f[i]); s, ok = A.relief(a, [c], [], tol, 7); md = A.cv2.medianBlur(a.astype(np.uint8), 5).astype(int); grey = md[..., 0] - md[..., 2] < 13; s[grey] = a[grey]; ok &= ~grey; print(m, 'фарба', ok.mean().round(3)); r[m] = A.write(s, os.path.join(work, 'skin%d.png' % i))
    A.config(work, glb, r, [], turn=180, scale=K, cage=.01, ray=.03, far=4500, glass=[], parts=[['cab', ['Material'], 11000, 1.1], ['bed', ['Material.002'], 11000, 1], ['chassis', ['Material.001'], 22000, .8]])


def room(B, z, k=.8):
    """стискає запечений атлас по висоті: зверху лишається суцільна вільна смуга під тент"""
    N = B.N; n = int(N * k); at = np.minimum((np.arange(n) + .5) / k, N - 1).astype(int)
    for a, v in vars(B).items():
        if isinstance(v, np.ndarray) and v.shape[:2] == (N, N): w = np.zeros_like(v); w[N - n:] = v[at]; setattr(B, a, w)
    B.x, B.y, B.z = (B.pos[..., i] for i in range(3)); B.nx, B.ny, B.nz = (B.nor[..., i] for i in range(3))      # знову види на ті самі масиви: patch пише в pos і nor
    for a in ('near', 'far'): z[a][..., 7] *= n / N


def profile(z, n=15):
    """зовнішній обвід дуг: ліва половина, праворуч дзеркально"""
    t = z['near'][..., :3]; p = np.concatenate([(t[:, 0] * i + t[:, 1] * j + t[:, 2] * (12 - i - j)) / 12 for i in range(13) for j in range(13 - i)]); p = p[(p[:, 1] < Y(-.33)) & (p[:, 2] > Z(1.02))]; c = Z(1.12); a, r = np.arctan2(p[:, 2] - c, np.abs(p[:, 0])), np.hypot(p[:, 0], p[:, 2] - c); t = np.linspace(.12, np.pi / 2, n); q = np.array([r[np.abs(a - k) < .09].max() for k in t]); q = np.convolve(np.pad(q, 1, 'edge'), (.2, .6, .2), 'valid') + .022 + .035 * np.clip((t - 1.1) / .4, 0, 1)
    x, h = q * np.cos(t), c + q * np.sin(t); w = x[0] + .004; lo = Z(.80); side = [(w, lo), (w, (lo + h[0]) / 2)] + list(zip(x, h)); side[-1] = (0., side[-1][1]); return np.array(side + [(-a, b) for a, b in side[-2::-1]])


def tent(B, z):
    q = profile(z); bows = [Y(v) for v in (-.434, .07, .58, 1.07, 1.592)]; rows = []
    for a, b in zip(bows, bows[1:]):
        for s in (0, .25, .5, .75): rows.append((a + (b - a) * s, .022 * np.sin(np.pi * s)))
    rows.append((bows[-1], 0)); c = np.array((0, Z(1.12))); e = q - c; e /= np.linalg.norm(e, axis=1, keepdims=True); k = np.clip((q[:, 1] - Z(1.15)) / .2, 0, 1)
    roof = A.patch(B, z, [[(u[0] - s * d[0] * g, y, u[1] - s * d[1] * g) for u, d, g in zip(q, e, k)] for y, s in rows], 180); h = len(q) // 2; ends = np.zeros_like(roof)
    for y in (bows[0], bows[-1]): ends |= A.patch(B, z, [[(q[j][0] * v, y, q[j][1]) for v in np.linspace(1, -1, 7)] for j in range(h + 1)], 150)
    return roof, ends, bows, q


def paint(work):
    B = A.Baked(work); src = A.level(dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))), 0.); room(B, src); r, g, b = (B.base[..., i] for i in range(3))
    pane = B.cover & ~B.skin & (np.abs(r - b) < 14) & (r > 55) & (r < 125) & (B.z > Z(.93)) & (B.y > Y(-.42)) & (B.ax < .95); B.mr[pane] = (0, 22, 0); bed = B.skin & (B.y < Y(-.425)) & (B.z > Z(.5)); z = dict(src); roof, ends, bows, q = tent(B, z); cloth = roof | ends
    B.seams(roof, B.y, bows, .016, 1.); B.seams(roof, B.y, [Y(.33), Y(.83)], .011, 1.); B.seams(cloth, B.z, [Z(.80) + .05], .010, 1.); B.seams(ends & (B.y < 0), B.x, [0.], .014, 1.)
    A.M.noise3(np.zeros((1, 3), np.float32), .1, (1, 1, 1), 1); N3 = lambda s, k: A.M.noise3(B.pos.reshape(-1, 3).astype(np.float32), .004, s, k).reshape(B.z.shape); n, f = N3((.3, .3, .2), 3), N3((.35, .10, .5), 9)
    dust = np.clip(np.clip((1.25 - B.z) * .6, 0, .5) * np.clip(.8 + .5 * n, .3, 1.4) * B.cover, 0, .42)[..., None] * .6; A.save_nml(B, 'zil157', np.where(cloth, 25, np.where(bed, 45, 85)))
    for name, cab, box in (('khaki', (74, 79, 52), (82, 84, 56)), ('blue', (96, 128, 146), (98, 124, 136))):
        tone = np.where(bed[..., None], np.array(box, np.float32), np.array(cab, np.float32)); tone = np.where(cloth[..., None], np.array((96, 94, 68), np.float32) * (1 + .025 * np.clip(f, -1.5, 1.5) + .02 * np.clip(n, -1.5, 1.5))[..., None], tone)
        rgb = B.skin_rgb(tone, 1., .05); rgb[pane] = (46, 54, 58); A.save(B, 'zil157_' + name, rgb * (1 - dust) + np.array((112, 102, 84)) * dust)
    A.mesh_out(src, B.N, [('zil157_khaki',) * 2, ('zil157_blue',) * 2], 'zil157_NML', 150, 2000, folder='vehicles'); A.mesh_out(z, B.N, [('zil157_tent_khaki', 'zil157_khaki')], 'zil157_NML', 150, 2000, folder='vehicles')


if __name__ == '__main__': (prep if ARGS[0] == 'prep' else paint)(*ARGS[1:3 if ARGS[0] == 'prep' else 2])
