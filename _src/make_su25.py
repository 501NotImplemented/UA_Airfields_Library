"""Су-25 на стоянці: aircraft/su25_camo (плямистий зелено-пісочний, блакитний низ) і aircraft/su25_pixel (цифровий сірий).

Основа: «SU-25» автора manilov.ap, CC BY 4.0, https://sketchfab.com/3d-models/su-25-9ef5e164315b4375b207b0102b0cc288
Зміни: прибрано зірки, номер, пілота й блоки НАР; модель без текстур розгорнуто й перепечено в атлас, лівреї, шви, заклепки й знаки України намальовано наново;
передню стійку піднято на 0,34 м: у джерелі вона звисала нижче основних. Лівреї за фото Commons (Sukhoi Su-25 in Ukrainian service), без бортових номерів.
Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) blender ... prep_su25.py -- модель.glb робоча_тека/clean.glb   2) python make_su25.py prep робоча_тека
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_su25.py paint робоча_тека [тека виводу]"""
import json
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[2:]
import cv2
import numpy as np
from PIL import Image, ImageDraw

import sf_aircraft as A

M = A.M
MISC = ['m_d8dddd', 'm_494949', 'm_ffffff', 'm_939b00', 'm_3d3d3d', 'm_636363', 'm_898989', 'm_000000', 'm_fbfbff', 'm_7d9b00', 'm_c09f3b', 'm_d6dddd', 'm_e1e1e1', 'm_e10000', 'm_ff7e7e', 'm_cac6c6']
SWAP = {(192, 159, 59): (38, 46, 52), (147, 155, 0): (52, 70, 50), (125, 155, 0): (70, 74, 70), (255, 255, 255): (98, 130, 104), (255, 126, 126): (70, 72, 74), (216, 221, 221): (166, 172, 172), (214, 221, 221): (92, 104, 104), (202, 198, 198): (120, 124, 124), (251, 251, 255): (206, 210, 212)}      # кольори деталей джерела -> справжні


def prep(work):
    work = os.path.abspath(work); os.makedirs(os.path.join(work, 'bake'), exist_ok=True)
    json.dump(dict(glb=os.path.join(work, 'clean.glb'), out=os.path.join(work, 'bake'), size=4096, turn=180, scale=1., drop=[], clean={}, cage=.02, ray=.05, far=6000, glass=[['glass', 500]], parts=[['skin', ['skin_up', 'skin_low'], 16500, 1], ['misc', MISC, 10300, .8]]), open(os.path.join(work, 'cfg.json'), 'w'))


def warn(px=300):
    """червоний трикутник небезпеки катапульти, вершиною вниз"""
    im = Image.new('RGBA', (px, px)); d = ImageDraw.Draw(im); T = lambda k: [(px / 2 + (x - .5) * px * k, px * .36 + (y - .36) * px * k) for x, y in ((.04, .06), (.96, .06), (.5, .94))]
    d.polygon(T(1), fill=(186, 40, 34, 255)); d.polygon(T(.72), fill=(226, 226, 222, 255)); d.polygon(T(.5), fill=(186, 40, 34, 255)); return im


def unfold(T, small=1e-4, ratio=20):
    """вивернуті скалки джерела (під крилом, 0,5 см2): грань до 1 см2, що ділить ребро в тому самому напрямку зі щонайменше в 20 разів більшим сусідом і дивиться у протилежний бік, розвернути разом із нормалями.
    Більші такі пари - справжні стики деталей, їх не чіпати"""
    q = T[..., :3]; n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); a = np.linalg.norm(n, axis=1); n = n / np.maximum(a, 1e-12)[:, None]; a = a / 2; K = [[tuple(p) for p in t] for t in np.round(q * 2e4).astype(int).tolist()]; E = {}; bad = set()
    for i, t in enumerate(K):
        for j in range(3): E.setdefault((t[j], t[(j + 1) % 3]), []).append(i)
    for (u, v), f in E.items():
        if len(f) == 2 and (v, u) not in E:
            i, k = sorted(f, key=lambda x: a[x])
            if 1e-7 < a[i] < small and a[k] > ratio * a[i] and n[i] @ n[k] < -.9 and set(K[i]) != set(K[k]): bad.add(i)
    T = T.copy(); b = sorted(bad); T[b] = T[b][:, ::-1]; T[b, :, 3:6] *= -1; print('вивернуті скалки', len(b), [q[i].mean(0).round(2).tolist() for i in b]); return T


def paint(work):
    B = A.Baked(work); miss = B.cover & (B.base.sum(2) < 6) & ((B.y > 6.2) | ((B.y < -2.7) & (B.z > 2.9)) | (B.ax > 6.4)); B.skin |= miss; B.up |= miss; B.d[miss] = 1; B.ao[miss] = np.maximum(B.ao[miss], .8)      # тонкі трубки, яких не влучило запікання
    x, y, h, ax = B.x, B.y, B.z, B.ax; s = B.skin; nx, ny, nz = np.abs(B.nx), B.ny, B.nz
    wing = s & (ax > 1.27) & (h > 1.6) & (h < 3.4); fin = s & (ax < .22) & (h > 3.1) & (y < -3.1); tail = s & (y < -5.2) & (ax > .32) & (h > 2.6) & (h < 3.4) & (np.abs(nz) > .5); fus = s & ~wing & ~fin & ~tail; side = fus & (nx > .3); flat = np.abs(nz) > .5
    arc = np.arctan2(x, h - 2.2) * .8; fr = [6.0, 5.4, 4.75, 4.1, 3.4, 2.35, 1.75, 1.1, .4, -.35, -1.1, -1.85, -2.6, -3.35, -4.1, -4.85, -5.6, -6.3]
    B.seams(fus, y, fr, .0045, .8); B.rivets(fus, y, [v + d for v in fr for d in (-.025, .025)], arc, .05, .0042, .4); B.rivets(fus, y, np.arange(-7, 6.4, .25), arc, .06, .0038, .22); B.seams(side, h, [1.62, 2.02, 2.62], .004, .6); B.rivets(side, h, [1.65, 1.99, 2.59, 2.65], y, .05, .0038, .3)
    ribs = np.arange(1.75, 6.8, .5); le = np.interp(ax, [1.27, 6.7], [.80, -.92]); c = (le - y) / np.maximum(le + 2.11, .1)
    B.seams(wing & flat, ax, ribs, .004, .6); B.rivets(wing & flat, ax, [v + d for v in ribs for d in (-.022, .022)], y, .05, .004, .4)
    for f, w in ((.12, .005), (.42, .004)): B.seam(wing & flat, np.abs(c - f) * (le + 2.11), w, .7)
    B.seam(wing & flat & (ax < 6.7), np.abs(y + 1.62), .009, 1.); [B.seam(wing & flat & (y < -1.62), np.abs(ax - v), .008, 1.) for v in (1.55, 2.95, 4.25, 4.35, 6.55)]
    hinge = np.interp(h, [3.3, 5.3], [-5.78, -5.5]); B.seam(fin & (h > 3.35) & (h < 5.2), np.abs(y - hinge), .009, 1.); B.seams(fin & (y < hinge), h, [3.35, 4.3, 5.2], .008, 1.); B.seams(fin, h, [3.6, 4.05, 4.5, 4.95, 5.4], .004, .6); B.rivets(fin, h, [v + d for v in (3.6, 4.05, 4.5, 4.95, 5.4) for d in (-.022, .022)], y, .05, .004, .4)
    B.seams(tail, ax, [.8, 1.25, 1.7, 2.1], .004, .6); B.rivets(tail, ax, [.78, .82, 1.23, 1.27, 1.68, 1.72, 2.08], y, .05, .004, .4); B.seam(tail, np.abs(y + 6.3), .008, 1.)
    for cy, cz, a, b in ((4.35, 1.75, .42, .3), (5.1, 1.85, .4, .24), (3.75, 1.75, .36, .3), (2.7, 2.35, .3, .3), (-3.0, 2.3, .4, .32), (-3.75, 2.55, .34, .24), (-4.5, 2.6, .34, .24), (-.7, 2.3, .5, .34), (-1.5, 2.3, .44, .3), (.8, 2.3, .44, .34)):      # лючки борту
        B.seam(side, np.abs(np.maximum(np.abs(y - cy) - a / 2, np.abs(h - cz) - b / 2)), .0045, .8)
    B.line *= .55
    metal = s & (y < -3.72) & (y > -4.4) & (ax > .35) & (ax < 1.3) & (h < 2.45) & (h > 1.4) & (y < -3.76); intake = s & (ny * 0 + y > .2) & (y < 2.18) & (ax > .5) & (ax < 1.3) & ((ax - .92) * B.nx * np.sign(x) + (h - 2.15) * nz < -.25 * np.hypot(ax - .92, h - 2.15))
    soot = np.clip((-2.6 - y) / 1.6, 0, 1) * np.clip((2.75 - h) / .7, 0, 1) * (s & ~fin)
    p = B.pos[s].astype(np.float32); base = B.base.copy(); pale = B.cover & ~s
    K = np.array(list(SWAP), np.float32); D = np.abs(base[pale][:, None] - K).max(2); i = D.argmin(1); q = base[pale].copy(); ok = D.min(1) < 10; q[ok] = np.array(list(SWAP.values()), np.float32)[i[ok]]; B.base[pale] = q
    A.save_nml(B, 'su25', 78, steel=metal); low = B.low | (s & (nz < -.55) & ~(fin | tail & (nz > 0)))
    for v in ('camo', 'pixel'):
        t = np.zeros(B.base.shape, np.float32)
        if v == 'camo':
            t[s] = A.camo(B, s, [(.36, (94, 106, 66)), (.40, (164, 142, 104)), (.24, (92, 76, 54))], (.85, .66, .9), 31, .010); k = fin & (t[..., 0] > 128); t[k] = (94, 106, 66); t[low] = (126, 156, 168); t[fin & (h > 5.2)] = (90, 144, 88); t[fus & (y > 6.62)] = (98, 134, 106)
        else:
            f = M.noise3(p, .10, (.8, 1.05, .6), 15) + .55 * M.noise3(p, .10, (.3, .34, .27), 19); f -= .9 * np.clip((p[:, 1] - 1.6) / 2.4, 0, 1.2); q = np.quantile(f, (.44, .70)); t[s] = np.select([(f > q[1])[:, None], (f > q[0])[:, None]], [np.array((62, 70, 60), np.float32), np.array((142, 147, 140), np.float32)], np.array((196, 199, 194), np.float32))
            t[low] = (162, 168, 168); t[fin & (h > 5.2)] = (92, 100, 90); t[fus & (y > 6.62)] = (150, 154, 150)
        burn = s & (y < -3.1) & (ax > .35) & (ax < 1.3) & (h < 2.5) & (h > 1.4); t[burn] += (np.array((60, 53, 47), np.float32) - t[burn]) * np.clip((-3.1 - y[burn]) / .6, 0, .9)[:, None]
        t *= (1 - .36 * soot)[..., None]; rgb = B.skin_rgb(t, 1., .05); g = M.blur(B.line, 6); rgb[s] *= (1 - np.clip(g[s] * .5, 0, .22))[:, None]
        rgb[metal] = np.array((96, 92, 88), np.float32) * (1 - .3 * np.clip((-3.9 - y[metal]) / .4, 0, 1))[:, None]; rgb[intake] = (58, 62, 62)
        own = rgb; rgb = rgb * (128 / np.maximum(t.mean(2, keepdims=True), 20)); flat = rgb.copy()      # знаки беруть лише рельєф, без плям камуфляжу під ними
        n = [A.side_decal(B, rgb, M.shield(), -5.0, 4.5, .78, fin), A.side_decal(B, rgb, warn(), 3.0, 2.72, .16, fus)]
        for up in (1, -1): k = wing & (nz * up > .6); n.append(M.decal(rgb, None, k, (ax - 5.5) / .72 + .5, .5 - (y + 1.08) / .72, M.roundel()))
        rgb = np.where((np.abs(rgb - flat).max(2) > 6)[..., None], rgb, own)
        print(v, 'знаки, px', n); A.save(B, 'su25_' + v, rgb, 4096, .5)
    z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz')))
    for k in ('near', 'far'):                                                                         # передня стійка на рівень основних
        a = z[k]; q = a[..., :3]; m = (np.abs(q[..., 0]).max(1) < .33) & (q[..., 1].min(1) > 2.55) & (q[..., 1].max(1) < 3.62) & (q[..., 2].max(1) < 1.27); a[m, :, 2] += .34; print('стійка, граней', m.sum())
    z = A.level(z, 1.8)
    for k in z: q = z[k][..., :3].round(4); n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); ok = (np.linalg.norm(n, axis=1) > 2e-8) & (np.linalg.norm(z[k][..., 3:6], axis=2).min(1) > .5); z[k] = z[k][ok]
    for k in ('near', 'far'): z[k] = unfold(z[k])
    A.mesh_out(z, B.N, [('su25_' + v,) * 2 for v in ('camo', 'pixel')], 'su25_NML', 250, 3500)


if __name__ == '__main__': prep(ARGS[1]) if ARGS[0] == 'prep' else paint(ARGS[1])
