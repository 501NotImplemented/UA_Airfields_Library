"""Як-40 на стоянці: aircraft/yak40_blue (біло-синя стрічка) і aircraft/yak40_navy (темно-синій низ, блакитна смуга).

Основа: «YAK-40» автора Vsevolod (SeVka), CC BY 4.0, https://sketchfab.com/3d-models/yak-40-7a79765251054c65807c6560fa9f6006 - модель літака-пам'ятника зі Слов'янська.
Зміни: прибрано підпорки й бортовий номер, масштаб за розмахом 25 м, текстури перепечено, нові лівреї, шви, заклепки, скло, прапорець України.
Лівреї за фото українських бортів (Commons, Yakovlev Yak-40 Motor Sich), без назв авіакомпаній і реєстрацій. Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_yak40.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_yak40.py paint робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import cv2
import numpy as np

import sf_aircraft as A

TURN, SCALE = 180, 25. / 2.5601
REG = ((2860, 1300, 3320, 1700), (340, 3120, 880, 3330))                                     # бортовий номер на текстурі джерела


def prep(work, glb):
    a = A.arr(A.images(glb, work)[0])
    for x0, y0, x1, y1 in REG: c = a[y0:y1, x0:x1]; m = cv2.dilate((np.abs(c - 33).max(2) < 14).astype(np.uint8), np.ones((7, 7))); a[y0:y1, x0:x1] = cv2.inpaint(c.astype(np.uint8), m, 5, cv2.INPAINT_TELEA)
    r, ok = A.relief(a, [(165, 165, 165), (130, 130, 130), (0, 50, 88), (0, 30, 56)], [(150, 40, 40)], 34, 7); f = A.write(r, os.path.join(work, 'skin.png')); print('фарба', ok.mean().round(3))
    A.config(work, glb, {'yak-40_mat.001': f}, ['Cube_wheels_0'] + ['Cube.%03d_wheels_0' % k for k in (1, 2, 3)], turn=TURN, scale=SCALE, parts=[['skin', ['yak-40_mat.001'], 20000, 1]], glass=[], far=4500, cage=.03, ray=.08)


def stand(B, z):
    """ті самі поворот і зсув, що їх дає A.level, для карт положення: далі z - висота над бетоном, фюзеляж горизонтальний"""
    v = z['near'][..., :3].reshape(-1, 3); f, m = v[v[:, 1] > 4], v[v[:, 1] < 4]; p, q = f[f[:, 2].argmin()], m[m[:, 2].argmin()]; t = -np.arctan2(p[2] - q[2], p[1] - q[1]); R = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]], np.float32)
    B.pos = B.pos @ R.T - np.array([0, 0, (q @ R.T)[2]], np.float32); B.nor = B.nor @ R.T; B.x, B.y, B.z = (B.pos[..., i] for i in range(3)); B.nx, B.ny, B.nz = (B.nor[..., i] for i in range(3))


WL = 3.02                                                                                    # висота осі ілюмінаторів
def soft(d, w=.005): return np.clip(d / w + .5, 0, 1)[..., None]


def paint(work):
    z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))); B = A.Baked(work); stand(B, z); b = B.base; L = b.mean(2); sat = b.max(2) - b.min(2); x, y, h = B.x, B.y, B.z
    nac = (B.ax > 1.1) & (B.ax < 2.6) & (h > 2.2) & (y < -1.6) & (y > -5.4); top = (B.ax < .6) & (h > 3.9) & (y < -1.5) & (y > -3.6); tail = (h > 5.2) & (y < -6); wing = (B.ax > 1.23) & ~nac & ~tail; fus = B.cover & ~wing & ~tail & ~nac
    old = B.cover & ~B.skin & fus & (h > 2.2); big = cv2.morphologyEx(old.astype(np.uint8), cv2.MORPH_OPEN, np.ones((13, 13), np.uint8)); speck = old & (cv2.dilate(big, np.ones((15, 15), np.uint8)) == 0) & ((L > 24) | (sat > 12)); B.d[speck] = 1; B.skin = B.skin | speck; B.up = B.up | speck      # сліди старих смуг і напису
    dim = B.cover & ~B.skin & (sat < 16) & (h > 1.75) & ((L > 62) | (nac & (y < -2.15) & (y > -4.2)) | (wing & (L > 25))); B.d[dim] = np.clip(L[dim] / 165, .62, 1); B.skin = B.skin | dim; B.up = B.up | dim          # затінене в джерелі - теж обшивка
    le = (wing & (np.abs(B.nz) < .8) & (B.ny > .2)) | (fus & (h > 3.36) & (h < 3.66) & (y < 8)); gap = le & ~B.skin & (L < 60) & ~((b[..., 2] > b[..., 0] + 8)); B.d[le] = np.maximum(B.d[le], .93); B.skin = B.skin | (gap & wing); B.up = B.up | (gap & wing); B.d[gap & wing] = 1      # рвані лінії джерела
    fr = np.arange(-8.4, 9, .62); side = (fus & (np.abs(B.ny) < .8) & (h < 4.3)) | nac; arc = np.arctan2(B.x, h - 2.9) * 1.2
    B.seams(fus & side, y, [9.52, 7.1, 5.9, 2.8, -.4, -3.2, -5.6], .0035, .9); B.seams(nac, y, [-2.35, -3.1, -4.0], .003, .8); B.seams(fus & side & (np.abs(y) < 8.6), h, [2.42, 3.42], .003, .55)
    B.rivets(side, y, [v + d for v in fr for d in (-.02, .02)], arc, .05, .004, .30); B.rivets(side & (np.abs(y) < 8.5), h, [2.45, 3.39, 2.72, 3.22], y, .05, .004, .25)
    B.rivets(wing & (np.abs(B.nz) > .75), B.ax, np.arange(1.7, 12.2, .48), y, .05, .004, .30); B.seams(wing & (np.abs(B.nz) > .5), B.ax, [2.6, 5.2, 8.1, 11.2], .0035, .7); B.rivets(tail, B.ax, np.arange(.4, 3.6, .4), y, .05, .004, .25)
    glass = B.cover & ~B.skin & (b[..., 2] > b[..., 0] + 8) & fus & (h > 2.6); lips, fan = [], np.full(L.shape, -1, np.float32)
    for s in (-1, 0, 1):                                                                     # губи повітрозабірників з голого металу: лише зовнішній бік
        m = B.cover & ~B.skin & (L < 70) & ((top if s == 0 else nac & (x * s > 0))); m = m | (B.cover & ~B.skin & (B.ny > .7) & (top if s == 0 else nac & (x * s > 0))); f = m & (y > y[m].max() - .30); c = (x[f].min() + x[f].max()) / 2, (h[f].min() + h[f].max()) / 2; ra = np.hypot(x - c[0], h - c[1]); rm = ra[f].max(); lips.append(B.cover & (top if s == 0 else nac & (x * s > 0)) & (y > y[f].max() - .13) & (ra > .80 * rm) & (ra < 1.12 * rm) & ((s == 0) | (B.ax > 1.30))); lips.append(f & (ra > .80 * rm) & (B.ny > -.3) & ((x - c[0]) * B.nx + (h - c[1]) * B.nz < 0)); q = f & (ra <= .80 * rm); fan[q] = (30 + 26 * (np.sin(np.arctan2(h - c[1], x - c[0]) * 26) > .2) * (ra > .25 * rm) + 60 * (ra <= .22 * rm))[q]
    lip = np.any(lips, 0); A.save_nml(B, 'yak40', 150, steel=lip); red = B.low & (wing | tail)
    for v in ('blue', 'navy'):
        white = np.array((226, 228, 226), np.float32); t = np.broadcast_to(white, B.base.shape).copy(); body = (fus | nac)[..., None]
        def lay(a, c): t[:] = np.where(body, t * (1 - a) + np.array(c, np.float32) * a, t)
        if v == 'navy': lay(soft(WL + .16 - h), (36, 146, 200)); lay(soft(WL - .22 - h), (14, 36, 98))
        else:
            lay(soft(WL - .80 - h, .012), (170, 176, 180)); up = WL + .17 + np.interp(y, [6.9, 8.4], [0, .02]); lay(soft(np.minimum(up - h, h - WL + .17)), (20, 70, 140)); lay(soft(np.minimum(WL - .24 - h, h - WL + .30)), (20, 70, 140))
        lay(soft(y - 9.52), (222, 222, 214)); t[wing] = (184, 188, 190); t[tail & (np.abs(B.nz) > .5)] = (200, 203, 204); t[red] = (174, 34, 30); rgb = B.skin_rgb(t, 1.15, .03)
        n = (glass & (L > 38))[..., None]; rgb = np.where(n, np.array((34, 44, 52)) * (1 + .5 * np.clip((h - WL) / .3, -1, 1))[..., None], rgb); rgb[lip] = (158, 161, 162); rgb[fan >= 0] = fan[fan >= 0][:, None]; gear = B.cover & B.skin & (h < np.where(y > 4, 1.2, 1.38)); rgb[gear] = np.array((158, 163, 164)) * B.d[gear][:, None]
        for yc, R, a in ((7.27, .335, -1), (-.23, .585, 1)): w = gear & ((B.ax > 1.2) == (a > 0)) & (np.hypot(y - yc, h - R) < 1.06 * R) & (np.hypot(y - yc, h - R) > .58 * R); u = B.cover & (np.abs(np.hypot(y - yc, h - R) / R - 1) < .12) & ((B.ax > 1.2) == (a > 0)); rgb[w | u] = (44, 44, 43)
        side_ = B.cover & (B.ax > .5) & fus
        print(v, 'прапор, px', A.side_decal(B, rgb, A.flag(), 6.55, WL + .40, .20, side_)); A.save(B, 'yak40_' + v, rgb, 4096, .35)
    z = A.level(z, 4.); A.mesh_out(z, B.N, [('yak40_' + v,) * 2 for v in ('blue', 'navy')], 'yak40_NML', 280, 4000)


if __name__ == '__main__': prep(*ARGS[1:3]) if ARGS[0] == 'prep' else paint(ARGS[1])
