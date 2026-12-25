"""Л-39 «Альбатрос» на стоянці: aircraft/l39_camo (навчальний полк) і aircraft/l39_grey (сучасний сірий).

Основа: «L-39 Albatros» автора UraTera, CC BY 4.0, https://sketchfab.com/3d-models/l-39-albatros-8e9bd5454ca848b699356a7a06559216
Зміни: без пілота, зірок, номерів і написів; спрощено, текстури перепечено в один атлас; нові забарвлення; круги на крилах зверху й знизу, щит із тризубом на кілі.
Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_l39.py prep робоча_тека модель.glb тека_текстур_джерела   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_l39.py paint робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[4 if ARGS[0] == 'prep' else 2:]
import numpy as np

import make_mig29 as M
import sf_aircraft as A

GREEN, DARK, LIGHT, YEL = (145, 171, 26), (93, 106, 69), (216, 224, 231), (237, 202, 59); K = 4096 / 1400
SIGNS = [(700, 260, 758, 312), (700, 630, 758, 682), (408, 790, 468, 842), (408, 1224, 468, 1276), (1122, 964, 1172, 1012), (1122, 1144, 1172, 1192), (132, 436, 180, 472), (132, 516, 180, 550), (334, 412, 382, 462), (334, 528, 382, 574), (226, 426, 290, 452), (206, 424, 330, 480)]


def prep(work, glb, tex):
    a = A.arr(os.path.join(tex, 'tex_Image_0.png'))
    for b in SIGNS:
        x0, y0, x1, y1 = [int(v * K) for v in b]; c = a[y0:y1, x0:x1]; pal = np.array([GREEN, DARK, LIGHT], np.float32); D = np.abs(c[:, :, None] - pal).max(3); k = D.argmin(2); bad = D.min(2) > 26; k[bad] = -1; import cv2
        bad = cv2.dilate(bad.astype(np.uint8), np.ones((11, 11))) > 0; q = cv2.GaussianBlur(np.stack([((k == i) & ~bad).astype(np.float32) for i in range(3)], 2), (0, 0), 26); c[bad] = pal[q.argmax(2)][bad]
    rr, ok = A.relief(a, [GREEN, DARK, YEL], [LIGHT], 34); H = len(a); u = lambda v: int(v * K); ok[:u(142), :u(490)] = False; ok[:u(156), u(782):] = False; ok[:u(292), u(970):] = False; ok[u(140):u(436), u(1165):] = False; ok[u(436):u(830), u(1250):] = False
    f = A.write(np.where(ok[..., None], rr, a), os.path.join(work, 'skin.png')); print('обшивка', ok.mean().round(3))
    A.config(work, glb, {'Planer': f}, ['Object_29', 'Object_30', 'Object_31', 'Object_32'], turn=180, glass=[['Glass', 1400]], parts=[['skin', ['Planer'], 30000, 1], ['cabin', ['Seat', 'Compass', 'Sight'], 6000, .45], ['lamps', ['Glass_Red', 'Glass_Green'], 300, .5]], far=8000, far_skin=.85)


def paint(work):
    B = A.Baked(work); yel = B.up & (B.ax > 3.9); low = (B.low & ~yel) | (B.up & (B.ax > 3.6) & (B.nz < -.15)) | (B.up & (B.ax < 2.2) & (B.y < -4.2) & (B.nz < -.6)); up = B.skin & ~low; x = B.ax; w = (x > .7) & (np.abs(B.nz) > .6)
    B.rivets(w, x, np.arange(1.0, 4.2, .38), B.y, .04, k=.3); f = (x < .65) & (np.abs(B.ny) < .6); B.rivets(f, B.y, np.arange(-5, 4.6, .55), np.arctan2(B.x, B.z - 1.6) * .6, .04, k=.3)
    for v in ('camo', 'grey'):
        tone = np.zeros_like(B.base)
        if v == 'camo': tone[up] = A.camo(B, up, [(.50, (76, 90, 58)), (.50, (142, 130, 94))], (1.5, 1.9, 1.5), 3); tone[low] = (138, 158, 164)
        else: tone[up] = A.camo(B, up, [(.55, (112, 124, 134)), (.45, (148, 158, 166))], (1.7, 2.3, 1.6), 11); tone[low] = (164, 173, 179)
        wing = B.cover & (np.abs(B.nz) > .8) & (x > 1.2); k = [M.decal(tone, None, wing, (x - 2.95) / .60 + .5, (B.y + .02) / .60 + .5, M.roundel(), True)]
        fin = B.cover & (x < .3) & (B.z > 2.6) & (B.y < -3.5); k.append(A.side_decal(B, tone, M.shield(), -4.75, 3.55, .52, fin, flat=True)); rgb = B.skin_rgb(tone, 1.3, .05); rgb[B.cover] = np.maximum(rgb[B.cover], (30, 31, 31)); A.save(B, 'l39_' + v, rgb); print(v, 'знаки, px', k)
    A.save_nml(B, 'l39', 95); mesh(work, B.N)


def mesh(work, N=4096):
    z = A.level(np.load(os.path.join(work, 'bake', 'mesh.npz')), 2.); A.mesh_out(z, N, [('l39_camo', 'l39_camo'), ('l39_grey', 'l39_grey')], 'l39_NML', 180)


if __name__ == '__main__': prep(*ARGS[1:4]) if ARGS[0] == 'prep' else paint(ARGS[1]) if ARGS[0] == 'paint' else mesh(ARGS[1])
