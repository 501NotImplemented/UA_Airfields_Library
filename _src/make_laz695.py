"""Автобус ЛАЗ-695Н (Львів): vehicles/laz695_red, laz695_blue, laz695_yellow - світлий верх і кольорові пояси.

Основа: «Laz 695», Alt (whisper.alt), CC BY 4.0, https://sketchfab.com/3d-models/laz-695-ddfd0b9846c24a058874521e9d170bcb
Зміни: прибрано іржу й напис на маршрутному табло, салон спрощено, текстури перепечено в один атлас, нові кольори. Довжину зведено до 9,19 м.
Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_laz695.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_laz695.py paint робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import cv2
import numpy as np

import sf_aircraft as A

KINDS = {'red': ((214, 213, 206), (142, 28, 26)), 'blue': ((214, 216, 214), (34, 80, 138)), 'yellow': ((224, 213, 182), (196, 122, 30))}


def prep(work, glb):
    f = A.images(glb, work); a = A.arr(f[0]); r, g, b = (a[..., i] for i in range(3)); rust = (r > 60) & (r < 150) & (g - b > 14) & (r > g * 1.3); rust = cv2.dilate(rust.astype(np.uint8), np.ones((9, 9))); print('іржа', rust.mean().round(4))
    a = cv2.inpaint(a.astype(np.uint8), rust, 7, cv2.INPAINT_TELEA).astype(np.float32); s, ok = A.relief(a, [(162, 162, 162)], [(127, 20, 23)], 55, 5); print('обшивка', ok.mean().round(3))
    w = A.arr(f[3]); w = w * .25 + w.mean(2, keepdims=True) * np.array((1., .99, .96)) * .75; d = A.arr(f[6]); d[835:915, 735:950] = np.median(d[835:845, 760:930], (0, 1)); d[670:800, 985:1185] = np.where(d[670:800, 985:1185].min(2, keepdims=True) < 225, 228, d[670:800, 985:1185])      # номерні знаки чисті
    q, ok = A.relief(A.arr(f[10]), [(188, 188, 188)], [(127, 20, 23)], 45, 5); print('двері', ok.mean().round(3))
    A.config(work, glb, {'03_-_Default': A.write(s, os.path.join(work, 'skin.png')), '08_-_Default': A.write(w, os.path.join(work, 'wheel.png')), '22_-_Default': A.write(q, os.path.join(work, 'door.png')), '09_-_Default': A.write(d, os.path.join(work, 'det.png'))}, [], turn=180, scale=.00988, glass=[['Glass', 436]], far=6000, far_skin=.5, cage=.012, ray=.03,
             parts=[['skin', ['03_-_Default'], 10500, 1], ['trim', ['22_-_Default'], 3600, .8], ['wheels', ['08_-_Default'], 5000, .6], ['cabin', ['09_-_Default'], 19000, .4]])


def paint(work):
    B = A.Baked(work); board = B.cover & ~B.skin & (B.y > 4.2) & (B.z > 2.3) & (B.ny > .5) & (B.base.min(2) > 150); B.nrm[board] = (128, 128, 255); A.save_nml(B, 'laz695', 130)
    n = A.M.noise3(B.pos.reshape(-1, 3).astype(np.float32), .01, (.4, .4, .2), 3).reshape(B.z.shape); g = np.clip(np.clip((.75 - B.z) * 1.0, 0, .5) * np.clip(.8 + .5 * n, .3, 1.4) * B.cover, 0, .5)[..., None] * .55
    r, gg, b = (B.base[..., i] for i in range(3)); rim = B.cover & ~B.skin & (gg < .75 * np.minimum(r, b)) & (np.abs(r - b) < .5 * b) & (b > 25); B.skin |= rim; B.up |= rim; B.d[rim] = 1; e = B.edge(3)      # rim - межі двох фарб рельєфу
    side = B.skin & (np.abs(B.nx) > .8) & (B.ax > 1.05) & (B.y > -4.2) & (B.y < 4.); st = lambda d: np.clip(.5 + d / .006, 0, 1); e[side] = (1 - np.maximum(st(.856 - B.z), np.minimum(st(B.z - 1.392), st(1.600 - B.z))))[side]; 
    cloth = (r > 1.7 * gg) & (np.abs(gg - b) < 14); stain = B.cover & ~B.skin & (r > gg * 1.2) & (r > b * 1.35); left = (B.x < -1.) & (np.abs(B.nx) > .5) & (B.z > 1.604) & (B.z < 2.3) & (np.abs(B.y) < 2.); rear = (B.y < -3.9) & (B.z < .86) & (B.z > .3) & (np.abs(B.ny) + B.ax > .9)
    q = (stain | B.skin | (B.cover & (r > gg * 1.04) & (r > b * 1.04) & (r > 60))) & left & ~cloth & (B.ax > 1.17); e[q] = 1; B.d[q] = 1; q2 = (stain | B.skin) & rear & ~left; e[q2] = 0; B.d[q2 & ~B.skin] = 1; B.skin |= q | q2; B.low = B.skin & (e < .5); e = e[..., None]      # на бортах пояси рівні й там, де була іржа
    for v, (top, band) in KINDS.items():
        t = np.array(top, np.float32) * e + np.array(band, np.float32) * (1 - e); t[~B.low & (e[..., 0] > .6)] = top; rgb = B.skin_rgb(t, 1.0, .03); A.save(B, 'laz695_' + v, rgb * (1 - g) + np.array((104, 97, 84)) * g)
    z = A.level(dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))), 0.); A.mesh_out(z, B.N, [('laz695_' + v,) * 2 for v in KINDS], 'laz695_NML', 220, 3000, folder='vehicles')


if __name__ == '__main__': prep(*ARGS[1:3]) if ARGS[0] == 'prep' else paint(ARGS[1])
