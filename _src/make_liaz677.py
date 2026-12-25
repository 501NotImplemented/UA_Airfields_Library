"""Автобус ЛіАЗ-677: vehicles/liaz677_yellow (вохра), liaz677_apron (біло-синій перонний), liaz677_red (кремовий верх, червоний низ).

Основа: «LiAZ - 677» автора romunql, CC BY 4.0, https://sketchfab.com/3d-models/liaz-677-e6364a8af77048dd89203355b8dbd9ac
Зміни: спрощено салон і днище, текстури перепечено в один атлас, нові кольори.
Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_liaz677.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_liaz677.py paint робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import cv2
import numpy as np
from PIL import Image

import sf_aircraft as A

YEL, WHITE, BLUE, CREAM, RED = (208, 136, 46), (220, 221, 214), (40, 88, 138), (222, 208, 172), (140, 34, 28)
BELT = 1.42                                                                                  # молдинг під вікнами, м


def prep(work, glb):
    f = A.images(glb, work); R = {}
    for m, i in (('MT_Corpus', 35), ('MT_BodyDetals', 12), ('MT_Wall', 26), ('MT_Grid', 38)):
        a = A.arr(f[i]); s = a[(a[..., 0] > 190) & (a[..., 2] < 130) & (a[..., 2] > 40)]; rr, ok = A.relief(a, [np.median(s, 0)], [], 40, 5); 
        if m == 'MT_Grid': h = np.asarray(Image.open(f[i]).convert('RGBA'))[..., 3] / 255.; h = cv2.GaussianBlur(h, (0, 0), 5)[..., None]; rr = rr * h + 16 * (1 - h)      # отвори решіток темні
        R[m] = A.write(rr, os.path.join(work, m + '.png')); print(m, ok.mean().round(3))
    A.config(work, glb, R, [], turn=TURN, glass=[['MT_Glass', 268]], far=6500, far_skin=.5, cage=.015, ray=.04,
             parts=[['skin', ['MT_Corpus', 'MT_Grid'], 10400, 1], ['trim', ['MT_BodyDetals', 'MT_Wipers'], 16000, .8], ['wheels', ['MT_Tires', 'MT_Disk'], 8000, .6], ['cabin', ['MT_Wall', 'MT_Pipes', 'MT_Seats', 'MT_SWheels', 'MT_DriverSeat', 'MT_Panel', 'MT_Floor'], 11000, .35],
                    ['under', ['MT_Under', 'MT_Engine'], 3000, .3]])


TURN = 180


def colours(B, v):
    s = lambda d, w=.006: np.clip(.5 + d / w, 0, 1)[..., None]; low = s(BELT - B.z); t = np.zeros_like(B.base)
    if v == 'yellow': t[:] = YEL
    elif v == 'red': t[:] = np.array(CREAM) * (1 - low) + np.array(RED) * low
    else: band = s(.17 - np.abs(B.z - (BELT - .20))); t[:] = np.array(WHITE) * (1 - band) + np.array(BLUE) * band
    grid = B.skin & (B.base[..., 2] < 74) & (B.y > 4.8); B.d[grid] = .62; inside = B.skin & INSIDE(B); t[inside] = (196, 186, 160); rgb = B.skin_rgb(t, 1.0, .03)
    door = B.cover & ~B.skin & A.near(B.base, (185, 185, 185), 10) & (np.abs(B.nx) > .6) & (B.x > 1.14) & (B.z < 2.75); rgb[door] = (212, 209, 196)      # стулки білуваті, як на фото
    n = A.M.noise3(B.pos.reshape(-1, 3).astype(np.float32), .01, (.4, .4, .2), 3).reshape(B.z.shape); g = np.clip((.75 - B.z) * 1.0, 0, .5) * np.clip(.8 + .5 * n, .3, 1.4) * B.cover; g = np.clip(g, 0, .5)[..., None] * .5
    return rgb * (1 - g) + np.array((104, 97, 84)) * g


INSIDE = lambda B: (np.abs(B.x) < 1.21) & (B.z > .75) & (B.z < 2.72) & (np.abs(B.y) < 5.05) & ~((B.y > 4.3) & (B.ny > .3)) & ~((B.y < -4.6) & (B.ny < -.3))


def paint(work):
    B = A.Baked(work); A.save_nml(B, 'liaz677', 130)
    for v in ('yellow', 'apron', 'red'): A.save(B, 'liaz677_' + v, colours(B, v))
    z = A.level(dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))), 0.); A.mesh_out(z, B.N, [('liaz677_' + v,) * 2 for v in ('yellow', 'apron', 'red')], 'liaz677_NML', 220, 3000, folder='vehicles')


if __name__ == '__main__': prep(*ARGS[1:3]) if ARGS[0] == 'prep' else paint(ARGS[1])
