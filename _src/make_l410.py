"""Л-410 «Турболет» на стоянці: aircraft/l410_red (червона й чорна смуги) і aircraft/l410_blue (блакитна й сіра смуги).

Основа: «Let L410 Turbolet» автора helijah (Emmanuel Baranger; на текстурі вказано також Jiri Javurek), CC BY 4.0,
https://sketchfab.com/3d-models/let-l410-turbolet-38c3aaea4de54eb1a20634586c2a215f
Зміни: прибрано прилади кабіни, знаки авіакомпанії, реєстрацію й написи, спрощено, текстури перепечено, нові лівреї, шви, заклепки, прапорець України.
Лівреї за фото українських бортів (Commons, UR-MAG і UR-SKD), без назв і реєстрацій. Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_l410.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_l410.py paint робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import cv2
import numpy as np

import sf_aircraft as A

TURN, SCALE = 270, 1.
KEEP = (23, 31, 55, 64, 71, 72, 79)                                                          # гвинти, крісла, салон, панель, планер, скло; решта - прилади
SIGNS = ((20, 675, 148, 832), (845, 825, 975, 982), (415, 585, 596, 612), (608, 555, 697, 620), (296, 710, 385, 772), (397, 736, 578, 764), (612, 726, 650, 757), (720, 720, 806, 810),
         (110, 306, 200, 346), (200, 306, 536, 341), (736, 338, 900, 352), (620, 958, 705, 996), (760, 958, 845, 996), (604, 920, 632, 932))      # пікселі / 2.048


def prep(work, glb):
    a = A.arr(A.images(glb, work)[55]); r, g, b = (a[..., i] for i in range(3)); L = a.mean(2); sat = a.max(2) - a.min(2); sign = np.zeros(L.shape, np.uint8)
    for k, (x0, y0, x1, y1) in enumerate(SIGNS): s = np.s_[int(y0 * 2.048):int(y1 * 2.048), int(x0 * 2.048):int(x1 * 2.048)]; sign[s] = (sat[s] > 22) | ((L[s] < 95) & (k > 1))
    n = np.s_[806:1140, 0:564]; nac = cv2.GaussianBlur(a[n], (0, 0), 9); sign[n] = np.abs(a[n] - cv2.medianBlur(a[n].astype(np.uint8), 21)).max(2) > 26
    a = cv2.inpaint(a.clip(0, 255).astype(np.uint8), cv2.dilate(sign, np.ones((7, 7), np.uint8)), 5, cv2.INPAINT_TELEA).astype(np.float32); r, ok = A.relief(a, [(236, 236, 236), (190, 190, 190), (150, 150, 150)], [(208, 40, 36), (150, 25, 22), (104, 18, 16), (74, 13, 11)], 42, 5)
    for x0, y0, x1, y1 in SIGNS[:2]: s = np.s_[int(y0 * 2.048):int(y1 * 2.048), int(x0 * 2.048):int(x1 * 2.048)]; q = ok[s]; r[s][q] = (128, 12.8, 128)      # від знака на кілі лишався обідок
    ok[:290] = False; r[:290] = a[:290]; yy, xx = np.mgrid[:290, :r.shape[1]]; t = np.hypot(xx - 1151, yy - 117); t = (t > 58) & (t < 112) & (a[:290].mean(2) > 62); r[:290][t] = (56, 55, 54); f = A.write(r, os.path.join(work, 'skin.png')); print('фарба', ok.mean().round(3))
    A.config(work, glb, {'DefaultWhite_texture.png': f}, ['Object_%d' % k for k in range(2, 90) if k not in KEEP], turn=TURN, scale=SCALE, glass=[['transparent', 1500]], far=6000, cage=.02, ray=.05,
             parts=[['skin', ['DefaultWhite_texture.png'], 16500, 1], ['prop', ['DefaultWhite'], 3200, .6], ['cabin', ['DefaultWhite_L410-seats.png', 'DefaultWhite_interior.png', 'DefaultWhite_panel.png'], 2600, .35]])


def soft(d, w=.005): return np.clip(d / w + .5, 0, 1)[..., None]


def paint(work):
    B = A.Baked(work); b = B.base; L = b.mean(2); sat = b.max(2) - b.min(2); x, y, h = B.x, B.y, B.z; nac = B.low; s = B.skin
    tail = (h > 3.02) & (y < -3.6); stab = tail & (B.ax > .16) & (np.abs(B.nz) > .25); wing = s & ~nac & ~tail & (h > 2.55) & (B.ax > 1.02); fus = s & ~nac & ~tail & ~wing; rud = s & (B.ax < .2) & (h > 2.57) & (y < -5.08 - (h - 2.57) * .34)
    arc = np.arctan2(x, h - 1.75) * 1.0; fr = np.arange(-6.6, 6.6, .48); side = fus & (np.abs(B.ny) < .85) & (B.ax < 1.2)
    B.seams(side, y, [6.35, 5.2, 3.0, 1.4, -.9, -2.7, -4.4], .003, .8); B.seams(side, h, [1.42, 2.38], .0025, .5); B.rivets(side, y, [v + d for v in fr for d in (-.018, .018)], arc, .045, .0035, .3); B.rivets(side, h, [1.45, 2.35, 1.12], y, .045, .0035, .25)
    B.seams(nac, y, [3.15, 2.55, 1.6], .0025, .8); B.rivets(nac, y, [3.12, 2.58, 1.63], h, .04, .003, .35)
    B.rivets(wing & (np.abs(B.nz) > .7), B.ax, np.arange(1.4, 9.4, .42), y, .045, .0035, .3); B.seams(wing & (np.abs(B.nz) > .5), B.ax, [3.3, 6.2, 8.9], .003, .7); B.rivets(stab, B.ax, np.arange(.5, 3.2, .36), y, .045, .0035, .25)
    prop = B.cover & ~s & (np.abs(y - 3.75) < .55) & (B.ax > 1.15) & (h > 1.35) & (h < 4) & ((L > 120) | (sat > 60)); hub = np.array([B.ax[prop].min() + B.ax[prop].max(), h[prop].min() + h[prop].max()]) / 2; rad = np.hypot(B.ax - hub[0], h - hub[1]); print('гвинт', hub, rad[prop].max())
    dz = np.interp(y, [3.4, 4.9, 6.1, 7.2], [0, -.07, -.26, -.52]); w = h - dz; A.save_nml(B, 'l410', 150)
    for v in ('red', 'blue'):
        t = np.broadcast_to(np.array((228, 229, 226), np.float32), b.shape).copy(); rise = np.interp(y, [-6.6, -2], [.10, 0]); u = w - rise; fa = fus[..., None]
        def lay(m, a, c): t[:] = np.where(m[..., None], t * (1 - a) + np.array(c, np.float32) * a, t)
        black, grey = (30, 31, 35), (178, 182, 184); end = soft(y + 6.3, .6)
        lay(fus, soft(1.50 - u), grey)
        if v == 'red':
            lay(fus, soft(np.minimum(u - 1.52, 1.68 - u)) * end, black); lay(fus, soft(np.minimum(u - 1.74, 2.02 - u)), (192, 36, 26)); lay(fus, soft(np.minimum(u - 2.02, y - 5.02)), black)
            lay(nac, soft(h - 2.56), black); lay(nac, soft(np.minimum(h - 2.33, 2.56 - h)), (192, 36, 26)); lay(nac, soft(h - 2.86), (192, 36, 26)); t[rud] = (196, 52, 26); t[stab & (y < -6.05)] = (196, 52, 26)
        else:
            lay(fus, soft(np.minimum(u - 1.68, 2.14 - u)) * end, (74, 140, 190)); lay(fus, soft(np.minimum(u - 1.50, 1.56 - u)), (74, 140, 190)); lay(fus, soft(np.minimum(u - 2.14, y - 5.02)), black); lay(fus, soft(y - 6.75), black)
            lay(nac, soft(h - 2.66), (74, 140, 190)); lay(nac, soft(2.42 - h), grey)
        t[wing & (B.nz < -.3)] = (172, 176, 178); t[(wing & (B.ax > 9.1))] = (186, 40, 30); t[stab & (B.ax > 3.15)] = (186, 40, 30)
        rgb = B.skin_rgb(t, .5, .03); rgb[prop] = (46, 47, 50); rgb[prop & (rad > .5) & (sat > 60)] = (206, 170, 40)
        print(v, 'прапор, px', A.side_decal(B, rgb, A.flag(), -3.55, 2.40, .20, side)); A.save(B, 'l410_' + v, rgb, 4096, .35)
    z = A.level(dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))), 2.); A.mesh_out(z, B.N, [('l410_' + v,) * 2 for v in ('red', 'blue')], 'l410_NML', 240, 3500)


if __name__ == '__main__': prep(*ARGS[1:3]) if ARGS[0] == 'prep' else paint(ARGS[1])
