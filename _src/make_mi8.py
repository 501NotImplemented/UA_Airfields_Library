"""Мі-8 на стоянці: aircraft/mi8_camo (армійський, з блоками НАР), aircraft/mi8_rescue (рятувальний, синьо-жовті стрічки), aircraft/mi8_blue і aircraft/mi8_white (цивільні).

Основа: «Mi-8MT — Ukrainian Army Aviation» автора renat3846, CC BY 4.0, https://sketchfab.com/3d-models/mi-8mt-ukrainian-army-aviation-f2029b099c014d42b8d6c9f4b808567c
Зміни: прибрано камуфляж, номер, знаки й написи, спрощено, текстури перепечено, чотири нові лівреї, у неармійських знято підвіски з блоками.
Лівреї за фото українських машин (spotters.net.ua), без номерів, назв і реєстрацій. Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_mi8.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_mi8.py paint робоча_тека [тека виводу]
Після нього обов'язково make_mi8_nose.py: знімає ніс цієї моделі й будує справжній ніс, скління та кабіну."""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import cv2
import numpy as np

import sf_aircraft as A


def prep(work, glb):
    a = A.arr(A.images(glb, work)[0]); r, g, b = (a[..., i].astype(np.float32) for i in range(3)); L = a.mean(2).astype(np.float32)
    m = ((r - b > 7) & (r - b < 70) & (L > 38) & (L < 185)) | ((b - r > 24) & (L > 100)); m = cv2.medianBlur(m.astype(np.uint8), 13) > 0      # камуфляж і блакитний низ; решта (метал, гума) лишає свій колір
    med = cv2.medianBlur(np.clip(L, 0, 255).astype(np.uint8), 21).astype(np.float32); q = cv2.GaussianBlur(np.clip(L / np.maximum(med, 1), .72, 1.07), (0, 0), .8); B = (q * 128)[..., None]
    a[m] = np.concatenate([B, B * .1, B], 2)[m]; f = A.write(a, os.path.join(work, 'skin.png')); glass = A.write(np.broadcast_to(np.array((13, 128, 13), np.float32), (64, 64, 3)).copy(), os.path.join(work, 'glass.png'))
    A.config(work, glb, dict(mi8_paint=f, mi8_glass=glass), [], turn=180, scale=1., glass=[], far=8500, cage=.02, ray=.06, parts=[['skin', ['mi8_paint'], 60000, 1], ['panes', ['mi8_glass'], 6000, .7]])


def soft(d, w=.02): return np.clip(d / w + .5, 0, 1)


def paint(work):
    B = A.Baked(work); z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))); b = B.base; x, y, h, nx, ny, nz, ax = B.x, B.y, B.z, B.nx, B.ny, B.nz, B.ax; r0, g0, b0 = (b[..., i] for i in range(3)); med = lambda m, k=9: cv2.medianBlur(m.astype(np.uint8), k) > 0
    pane = med(B.cover & ~B.skin & (b0 > r0 + 8) & (b.max(2) < 75) & (h > 1) & (h < 2.6) & (y > -1.5), 11) & B.cover
    old = B.cover & ~B.skin & ~pane & (((y < .2) & (ax < np.where(y < -7.6, .3, .95)) & (h > 1.9) & (h < 3.7) & (np.ptp(b, 2) > 60) & ~((h > 2.83) & (y > -2))) | ((h < .6) & (ax < .9) & (r0 > 150) & (g0 > 100)) | ((y > 2.8) & (y < 4.25) & (h > 2.75) & (h < 3.45) & (ax > .4) & (np.hypot(y - 4.37, h - 3.14) > .26)))      # сліди старих знаків, номера, смуги й кіптяви
    old |= B.cover & ~B.skin & ~pane & med(B.skin, 41) & (b.max(2) > 95) & (np.ptp(b, 2) < 40) & (h < 3.9) & (ax < 1.3)      # сколи фарби джерела
    old = cv2.dilate(old.astype(np.uint8), np.ones((9, 9))).astype(bool) & B.cover & ~pane & (np.ptp(b, 2) > 22) & ~((h < .6) & (ax < .9)) | old
    B.skin = (med(B.skin | old) | B.skin | old) & B.cover & ~pane; B.d[old] = 1; b[old] = (128, 13, 128); s = B.skin
    wheel = s & (h < .88) & ((ax > 1.45) | ((y > 5.8) & (h < .58))); tank = s & (ax > 1.06) & (h > .6) & (h < 1.4) & (y > .8) & (y < 5.3) & ~wheel; dome = s & (y > 6.72) & (h > 2.7); fin = s & (y < -8.0) & (ax < .24); stab = s & (y < -6.7) & (y > -7.75) & (ax > .34); hull = s & ~wheel & ~tank & ~dome & ~fin & ~stab; top = hull & (h > 2.78) & (y > 1.6)
    A.save_nml(B, 'mi8', np.where(pane, 238, np.where(s, 105, 80))); pipe = np.hypot(y - 4.37, h - 3.14)
    burn = np.minimum(np.minimum(4.75 - y, y - 1.1), np.minimum(h - 2.78 - np.clip(2.6 - y, 0, 2) * .16, 3.55 - h - np.clip(3.2 - y, 0, 3) * .22)) ; burn = hull & (np.abs(nx) > .15) & (burn > 0)      # темна панель навколо вихлопу
    bl, ye, wh = (22, 84, 158), (240, 184, 40), (230, 232, 230); off = .5 * np.clip((1.3 - y) / .9, 0, 1) - 1.15 * np.clip((y - 4.9) / 1.15, 0, 1); v = h - off; k = np.where(y < .4, .8, 1.); c = (y + 8.1) * -.633 - (h - 2.85) * .774
    for name in ('camo', 'rescue', 'blue', 'white'):
        t = np.broadcast_to(np.array(wh, np.float32), b.shape).copy()
        def lay(m, a, col): t[:] = np.where(m[..., None], t * (1 - a[..., None]) + np.array(col, np.float32) * a[..., None], t)
        one = np.ones(h.shape, np.float32)
        if name == 'camo': t[s] = A.camo(B, s, [(.54, (70, 88, 60)), (.46, (136, 134, 100))], (.95, 1.15, .8), 12); lay(hull, np.maximum(soft(-.62 - nz, .12), soft(.70 - h)), (112, 147, 162)); lay(stab | tank, soft(-.6 - nz, .12), (112, 147, 162)); lay(burn, one * .55, (52, 54, 48))
        elif name == 'rescue':
            m = hull & ~top; gap = np.where((y < -2.2) & ~((y < -3.9) & (y > -5.5)), 0, 1.); lay(m, soft(np.minimum(v - (2.04 - .34 * k), 2.04 - v)) * gap, ye); lay(m, np.maximum(soft(np.minimum(v - 2.04, 2.04 + .38 * k + np.maximum(off, 0) - h)), np.maximum(soft(np.minimum(v - 2.04, y - 5.45)), soft(y - 6.35))) * gap, bl)
            lay(top & (y > 2.4), one, (112, 166, 194)); lay(dome, one, ye); lay(tank, soft(np.minimum(h - 1.02, 1.19 - h)), bl); lay(tank, soft(np.minimum(h - .85, 1.02 - h)), ye); lay(fin, soft(np.minimum(c - .28, .48 - c)), bl); lay(fin, soft(np.minimum(c - .48, .68 - c)), ye)
        elif name == 'blue': lay(hull | fin | stab, soft(h - 1.42), bl)
        if name != 'camo': lay(burn, one, (44, 46, 48) if name == 'white' else (60, 64, 68))
        t[wheel] = dict(camo=(70, 96, 70), rescue=(36, 84, 150), blue=wh, white=wh)[name]; rgb = B.skin_rgb(t, .55, .04); rgb[pane] = (np.array((24, 31, 36), np.float32) + np.clip(nz, 0, 1)[..., None] * np.array((26, 34, 42), np.float32))[pane]
        if name in ('camo', 'rescue'): print('кокарда', A.side_decal(B, rgb, A.M.roundel(), -.35, 1.42, .8, hull & (np.abs(nx) > .4)))
        else: A.side_decal(B, rgb, A.flag(), 5.70, 2.36, .3, hull & (np.abs(nx) > .4))
        A.save(B, 'mi8_' + name, rgb, 4096, .35)
    for q in ('near', 'far'): z[q] = z[q][~((np.abs(z[q][..., 0]).max(1) < .12) & (z[q][..., 1].max(1) < -10.05) & (z[q][..., 2].min(1) > 4.03))]      # ліхтар, що висить у повітрі за кілем
    z = A.level(z, 4.5); A.mesh_out(z, B.N, [('mi8_camo',) * 2], 'mi8_NML', 250, 4500)
    for q in ('near', 'far'):      # цивільні й рятувальні без балок і блоків
        p = z[q][..., :3]; a = np.abs(p[..., 0]); Y = p[..., 1]; m = (Y.min(1) > 2.52) & (Y.max(1) < 4.45) & (p[..., 2].min(1) > .55) & (p[..., 2].max(1) < 2.6) & ((a.max(1) > 1.84) | ((a.min(1) > 1.34) & (p[..., 2].min(1) > 1.29))); print('знято', q, m.sum()); z[q] = z[q][~m]
    A.mesh_out(z, B.N, [('mi8_' + n,) * 2 for n in ('rescue', 'blue', 'white')], 'mi8_NML', 250, 4500)


if __name__ == '__main__': prep(*ARGS[1:3]) if ARGS[0] == 'prep' else paint(ARGS[1])
