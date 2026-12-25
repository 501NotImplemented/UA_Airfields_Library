"""Як-52 на стоянці аероклубу: aircraft/yak52_red і aircraft/yak52_blue.

Основа: «Yakolev Yak 52» автора helijah (Emmanuel Baranger), CC BY 4.0, https://sketchfab.com/3d-models/yakolev-yak-52-4f16a9e742f94f99b06a81ac9cc9a0b2
Зміни: без зірок і написів, без дрібних літер на приладах; спрощено, текстури перепечено в один атлас; нові кольори, шви й заклепки; прапорець України на кілі.
Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_yak52.py prep робоча_тека модель.glb тека_текстур_джерела   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_yak52.py paint робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[4 if ARGS[0] == 'prep' else 2:]
import cv2
import numpy as np

import make_mig29 as M
import sf_aircraft as A

DW = 'DefaultWhite_'
CABIN = ['', '_NONE', '_achs.png', '_ai.png', '_aircowl.png', '_airpressure.png', '_airvalve.png', '_alt-metric.png', '_amp.png', '_arn-118.png', '_asi.png', '_carbtemp.png', '_compass.png', '_cooling.png', '_fuel.png', '_gear.png', '_gmeter.png',
         '_interior.png', '_lights.png', '_mags.png', '_man.png', '_panel.png', '_psi.png', '_pump.png', '_rpm.png', '_rrc.png', '_seat.png', '_switch.png', '_temp.png', '_throttle.png', '_vsi.png', '_warning.png', '_yoke.png']
SIGNS = [(98, 480, 167, 550), (629, 480, 700, 550), (86, 738, 137, 800), (872, 903, 922, 966), (430, 678, 576, 701), (437, 846, 584, 869), (748, 686, 812, 709), (203, 853, 268, 877)]


def prep(work, glb, tex):
    a = A.fill_signs(A.arr(os.path.join(tex, 'tex_Image_29.png')), SIGNS, 3, 14); a = cv2.resize(a, (4096, 4096), interpolation=cv2.INTER_CUBIC)
    red = a[..., 0] - a[..., 1:].max(2) > 70; red = cv2.GaussianBlur(red.astype(np.float32), (0, 0), 5) > .5; big = np.median(a[red], 0)              # сходинки на межах фарби згладжено
    m = (a.max(2) - a.min(2) < 40) & (a.mean(2) > 105); q = red | m; rr, ok = A.relief(np.where(red[..., None], np.maximum(a, a * 0 + (190, 12, 12)), a), [(176, 176, 176)], [(215, 15, 15)], 75); keep = ok.copy()
    keep[:512, 1050:] = False; out = np.where(keep[..., None], rr, a); f = A.write(out, os.path.join(work, 'skin.png')); print('фарба', red.mean().round(3), ok.mean().round(3))
    A.config(work, glb, {DW + 'texture.png': f}, ['Object_29', 'Object_30', 'Object_35', 'Object_36', 'Object_37'], turn=-90, glass=[['transparent', 1400]], parts=[['skin', [DW + 'texture.png'], 17000, 1], ['engine', [DW + 'Vedeneyev-M14P.png'], 7000, .6], ['cabin', [DW[:-1] + c for c in CABIN], 9000, .5]], far=7000, far_skin=.8)


def paint(work):
    B = A.Baked(work); fus = (B.ax < .62) & (np.abs(B.nz) < 2); wing = (B.ax > .62) & (np.abs(B.nz) > .6); ys = [2.72, 2.05, 1.25, .35, -.55, -1.35, -2.15, -2.85]
    B.seams(fus & (np.abs(B.ny) < .7), B.y, ys); B.rivets(fus & (np.abs(B.ny) < .7), B.y, [v + d for v in ys[1:] for d in (-.012, .012)], np.arctan2(B.x, B.z - 1.4) * .5); xs = np.arange(.85, 4.6, .42)
    B.rivets(wing, B.ax, xs, B.y, .04); tail = wing & (B.y < -2.3); w = wing & ~tail; B.seams(w, B.ax, [1.1, 2.6]); le = .95 - .075 * (B.ax - .6)
    for k in (.0, -.95): B.rivets(w, B.y - (le - .35 + k), [0], B.ax, .04)
    for v, trim, tip in (('red', (168, 24, 26), (168, 24, 26)), ('blue', (14, 74, 158), (238, 186, 22))):
        tone = np.zeros_like(B.base); tone[B.up] = (222, 222, 216); tone[B.low] = trim; t = B.low & (B.ax > 4.25); tone[t] = tip; rgb = B.skin_rgb(tone, 1.2, .025); red = B.cover & ~B.skin & (B.y > 2.2) & (B.base[..., 0] > 90) & (B.base[..., 1:].max(2) < B.base[..., 0] * .4)
        if v == 'blue': rgb[red] = B.base[red][:, :1] / 235 * np.array(trim)           # стулки жалюзі - в колір смуги
        fin = B.cover & (B.ax < .25) & (B.z > 1.9) & (B.y < -2.6); k = A.side_decal(B, rgb, A.flag(), -3.02, 2.32, .20, fin); A.save(B, 'yak52_' + v, rgb, ao=.55); print(v, 'прапор, px', k)
    c = B.base; strut = B.cover & ~B.skin & (B.z < 1.25) & (c.max(2) - c.min(2) < 26) & (c.mean(2) > 75); A.save_nml(B, 'yak52', 150, steel=strut); mesh(work, B.N)


def mesh(work, N=4096):
    z = A.level(np.load(os.path.join(work, 'bake', 'mesh.npz')), 1.5); A.mesh_out(z, N, [('yak52_red', 'yak52_red'), ('yak52_blue', 'yak52_blue')], 'yak52_NML')


if __name__ == '__main__': prep(*ARGS[1:4]) if ARGS[0] == 'prep' else paint(ARGS[1]) if ARGS[0] == 'paint' else mesh(ARGS[1])
