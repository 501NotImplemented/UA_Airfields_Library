"""Мі-24 на стоянці: aircraft/mi24_green (сіро-зелений камуфляж, блакитний низ), aircraft/mi24_grey (двотонний сірий).

Основа: «mi24» автора helijah (Emmanuel Baranger), CC BY 4.0, https://sketchfab.com/3d-models/mi24-e9942025312343b0b9f821ff5b5a26cf
Зміни: прибрано камуфляж, знаки, номери й написи, ракети в блоках і прилади, спрощено, текстури перепечено, лопаті несного гвинта подовжено до справжнього діаметра 17,3 м; нові камуфляжі, шви, заклепки, знаки України.
Камуфляжі за фото українських машин (spotters.net.ua), без бортових номерів. Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_mi24.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_mi24.py paint робоча_тека [тека виводу]
        5) python make_mi24_cabin.py тека_виводу - кабіни оператора й пілота, далі fix_inside_out.py і close_holes.py --fix"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import cv2
import numpy as np

import sf_aircraft as A

TURN, SCALE, HUB = 270, 1., 2.6      # HUB - y осі несного гвинта


def prep(work, glb):
    a = A.arr(A.images(glb, work)[10])[::-1]; L = a.mean(2).astype(np.float32); sat = a.max(2) - a.min(2)
    bad = np.zeros(L.shape, np.uint8)
    for x0, y0, x1, y1 in ((1010, 240, 1120, 345), (905, 620, 1015, 725), (1310, 225, 1435, 325), (600, 610, 730, 705), (1590, 235, 1890, 320), (155, 620, 450, 705), (1090, 275, 1230, 330), (805, 655, 935, 715), (1700, 385, 1850, 500)): bad[y0:y1, x0:x1] = 1      # зірки, номери, написи, кіптява
    med = cv2.medianBlur(np.clip(L, 0, 255).astype(np.uint8), 21).astype(np.float32); q = np.clip(L / np.maximum(med, 1), .72, 1.16); q = np.where(bad > 0, 1, q); B = (cv2.GaussianBlur(q.astype(np.float32), (0, 0), .8) * 128)[..., None]
    r = np.concatenate([B, B * .1, B], 2); keep = np.zeros(L.shape, bool); keep[1021:, 1791:] = True; keep[1925:, :402] = True; r[keep] = a[keep]; f = A.write(r[::-1], os.path.join(work, 'skin.png')); low = A.write(np.broadcast_to(np.array((13, 13, 128), np.float32), (64, 64, 3)).copy(), os.path.join(work, 'low.png'))
    P = lambda *n: ['DefaultWhite_%s.png' % k for k in n]; second = P('mainrotor', 'tailrotor', 'rocket') + ['DefaultWhite']
    A.config(work, glb, dict({n: low for n in second}, **{P('texture')[0]: f}), ['Object_%d' % k for k in list(range(15, 22)) + [4, 5, 6, 14, 35]], turn=TURN, scale=SCALE, glass=[['transparentexterior', 560]], far=8000, cage=.02, ray=.06,
             parts=[['skin', P('texture'), 22000, 1], ['rotor', P('mainrotor', 'tailrotor'), 7500, .6], ['arms', P('rocket') + ['DefaultWhite'], 8000, .5], ['cabin', P('interior', 'colors'), 2300, .3]])


def paint(work):
    B = A.Baked(work); z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))); pane = np.zeros(B.cover.shape, bool)
    for s0 in (-1, 1):      # шибки вантажної кабіни: у джерелі на їхньому місці отвори
        for yc in (3.95, 3.395, 2.755, 2.21): pane |= A.patch(B, z, [[(s0 * .86, yc + a, zc) for a in (-.17, 0, .17)] for zc in (1.79, 1.96, 2.14)], 120)
    for k in ('near', 'far'):      # лопаті несного гвинта у джерелі коротші: радіус 7,4 замість 8,65 м
        v = z[k]; q = v[..., :3]; dx, dy = q[..., 0], q[..., 1] - HUB; R = np.hypot(dx, dy); m = (R > .9) & (q[..., 2] > 4.0 - .09 * (R - .9)) & (q[..., 1] > -5); f = np.where(m, (.9 + (R - .9) * (8.65 - .9) / (7.42 - .9)) / np.maximum(R, .01), 1); v[..., 0] = dx * f; v[..., 1] = dy * f + HUB
    x, y, h = (B.pos[..., i] for i in range(3)); nx, ny, nz = (B.nor[..., i] for i in range(3)); B.x, B.y, B.z, B.nx, B.ny, B.nz = x, y, h, nx, ny, nz; b, s, ax = B.base, B.skin & ~pane, B.ax
    sec = B.low & s; R = np.hypot(x, y - HUB); tr = sec & (y < -5); rot = sec & ~tr & (h > 2.4); arm = sec & ~tr & ~rot; body = s & ~sec; wing = body & (ax > 1.02) & (y > .3) & (y < 2.7) & (h > 1.6) & (h < 2.95); stab = body & (ax > .6) & (y < -3) & (h > 2.6) & (h < 3.4); fus = body & ~wing & ~stab; side = fus & (np.abs(nx) > .25)
    arc = np.arctan2(x, h - 2.2); fr = np.arange(-7.4, 8, .42); B.rivets(side, y, [v + d for v in fr for d in (-.02, .02)], arc, .035, .0042, .3); B.rivets(side, h, [1.32, 1.72, 2.28, 2.86], y, .05, .0042, .25); B.rivets(wing | stab, ax, np.arange(.8, 3.8, .28), y, .05, .0042, .3); B.seams(side, y, [6.0, 4.3, 1.1, -1.3, -4.1], .004, .7)
    boom = h - (1.64 + np.maximum(0, -1.65 - y) * .2); A.save_nml(B, 'mi24', np.where(pane, 235, np.where(rot, 25, 100)))
    for v in ('green', 'grey'):
        t = np.broadcast_to(np.array((120, 124, 124), np.float32), b.shape).copy(); up = body.copy()
        if v == 'green': t[up] = A.camo(B, up, [(.56, (172, 174, 164)), (.44, (34, 76, 54))], (.62, .75, .66), 5); low = (124, 170, 194)
        else: t[up] = A.camo(B, up, [(.55, (72, 80, 82)), (.45, (144, 150, 149))], (.7, .62, 2.2), 9); low = (92, 100, 102)
        a = np.clip((1.33 - h) / .03 + .5, 0, 1) * (y > -1.6) + np.clip((-.62 - nz) / .08 + .5, 0, 1) * (y <= -1.6); a = np.clip(np.where(wing | stab, np.clip((-.25 - nz) / .1 + .5, 0, 1), a), 0, 1)[..., None]; t[up] = (t * (1 - a) + np.array(low, np.float32) * a)[up]
        t[arm] = low if v == 'green' else (118, 124, 124); t[rot] = (62, 68, 64); t[rot & (R < .95)] = (98, 102, 102); rt = np.hypot(y + 7.63, h - 4.5); t[tr] = (148, 154, 156); t[tr & (rt > 1.44)] = (168, 40, 34); t[tr & (rt < .3)] = (84, 88, 88)
        t[fus & (y < -5.2) & (y > -7.1) & (boom < .24)] = (214, 164, 44)      # попереджувальна смуга біля хвостового гвинта, без напису
        soot = np.exp(-((h - 3.2) / .34) ** 2) * np.clip((1.85 - y) / .25, 0, 1) * np.clip((y + .9) / 2.6, 0, 1) * .5; t[fus] *= (1 - soot[..., None])[fus]
        rgb = B.skin_rgb(t, .5, .04); rgb[pane] = (30, 38, 42); wd = np.maximum(np.min([np.abs(y - c) for c in (3.95, 3.395, 2.755, 2.21)], 0) - .14, np.abs(h - 1.965) - .145); rgb[fus & (np.abs(nx) > .5) & (wd > 0) & (wd < .035)] = (58, 62, 62); print('кокарда', A.side_decal(B, rgb, A.M.roundel(), .16, 2.43, .86, fus & (np.abs(nx) > .5)))
        hub = B.cover & ~B.skin & (h < .65); g = b.mean(2, keepdims=True); rgb[hub] = (g * np.where(g > 70, np.array((.40, .62, .48)), np.array((1., 1., 1.))))[hub]; A.save(B, 'mi24_' + v, rgb, 4096, .35)
    z = A.level(z, 3.); A.mesh_out(z, B.N, [('mi24_' + v,) * 2 for v in ('green', 'grey')], 'mi24_NML', 250, 4000)


if __name__ == '__main__': prep(*ARGS[1:3]) if ARGS[0] == 'prep' else paint(ARGS[1])
