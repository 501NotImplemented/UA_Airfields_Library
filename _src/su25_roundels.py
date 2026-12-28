"""Су-25: переносить ронделі крила з передньої кромки на місце, як на бортах ЗСУ (фото Commons «Sukhoi Su-25 in Ukrainian service 269 n»): ближче до закінцівки, між носком і елероном, діаметр 0,72 м.
Робить це на готових текстурах, бо запечені дані make_su25.py не зберігаються; сам генератор уже має нове місце. Запускати один раз, до aircraft_weathering.py.
Запуск: python su25_roundels.py тека_виводу об'єкт.obj ..."""
import os
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import aircraft_weathering as W

BLUE, YEL = np.array((0, 87, 173), float), np.array((250, 208, 10), float)


def work(path, out):
    Q, tex, _ = W.read(path); im = Image.open(tex); a = np.asarray(im).copy(); h, w = a.shape[:2]; rgb = a[..., :3].astype(np.float32); C = Q[..., :3].mean(1); Q = Q[np.abs(C[:, 0]) > 2.6]; P, N, D = W.raster(Q, w, h); m = (D > 0) & (np.abs(N[..., 2]) > .5); ax = np.abs(P[..., 0])
    yel = m & (rgb[..., 0] > 170) & (rgb[..., 1] > 140) & (rgb[..., 2] < 70) & (ax > 4.5); blu = m & (rgb[..., 2] > 110) & (rgb[..., 0] < 45) & (ax > 4.5); k = yel | blu
    for s in (1, -1):
        for up in (1, -1):
            z = m & (P[..., 0] * s > 0) & (N[..., 2] * up > 0); q = z & blu
            if not q.any(): print('нема знака', s, up); continue
            cx, cy = np.median(ax[q]), np.median(P[..., 1][q]); old = z & (np.hypot(ax - cx, P[..., 1] - cy) < .43); src = z & (np.hypot(ax - cx, P[..., 1] - cy) > .45) & (ax > cx - 1.6) & (ax < cx - .4)
            t = cKDTree(np.stack([ax[src], P[..., 1][src]], 1)); d, i = t.query(np.stack([ax[old] - 1.0, P[..., 1][old] + .30], 1)); rgb[old] = rgb[src][i]
            r = np.hypot(ax - (cx + .3), P[..., 1] - (cy - .33)); shade = .97; f = lambda e: (np.clip((e - r) * D + .5, 0, 1) * z)[..., None]; rgb = rgb + (YEL * shade - rgb) * f(.36); rgb = rgb + (BLUE * shade - rgb) * f(.18); print('%s %+d %+d старий центр %.2f %.2f, точність підбору %.3f м' % (os.path.basename(tex), s, up, cx, cy, d.max()))
    a[..., :3] = rgb.clip(0, 255).round(); Image.fromarray(a, im.mode).save(os.path.join(out, os.path.basename(tex)), compress_level=9)


if __name__ == '__main__':
    for f in sys.argv[2:]: work(f, sys.argv[1])
