"""Су-27 на стоянці: aircraft/su27_blue (блакитно-сірі плями, зелені обтікач і верхівки кілів, як у Миргороді 2011 року) і aircraft/su27_pixel (синій цифровий, сірий обтікач).

Основа: «Sukhoi Su-27 "Flanker"» автора andertan, CC BY 4.0, https://sketchfab.com/3d-models/sukhoi-su-27-flanker-2541c1dbc6c1499cb7b38b5bf1314750
Зміни: чужу ліврею прибрано разом із текстурами; шасі, стулки, пілони й антени змодельовано наново (у джерелі шасі немає); вивернуті грані виправлено;
лівреї, шви, заклепки й знаки України намальовано за фото Commons (Sukhoi Su-27 in Ukrainian service), без бортових номерів.
Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) blender ... prep_su27.py -- модель.glb робоча_тека/clean.glb   2) python make_su27.py prep робоча_тека
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_su27.py paint робоча_тека [тека виводу]"""
import json
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[2:]
import numpy as np

import sf_aircraft as A

M = A.M
MISC = ['m_101112', 'm_1c1d1e', 'm_20282c', 'm_262627', 'm_2a2d2f', 'm_2c2a28', 'm_30383a', 'm_4a4643', 'm_4a8268', 'm_4b5052', 'm_5d7a78', 'm_6a6248', 'm_6a6c72', 'm_8a2a22', 'm_8a9a9c', 'm_8c9a9e', 'm_a3b0b4', 'm_c8ccce', 'm_dfe4e6']


def prep(work):
    work = os.path.abspath(work); os.makedirs(os.path.join(work, 'bake'), exist_ok=True)
    json.dump(dict(glb=os.path.join(work, 'clean.glb'), out=os.path.join(work, 'bake'), size=4096, turn=0, scale=1., drop=[], clean={}, cage=.02, ray=.05, far=6500, glass=[['glass', 600]], parts=[['skin', ['skin_up'], 18000, 1], ['misc', MISC, 10500, .8]]), open(os.path.join(work, 'cfg.json'), 'w'))


def splinter(p, cols, size, seed):
    """кутасті плями з прямими краями: комірки Вороного у просторі літака, колір за частками"""
    from scipy.spatial import cKDTree
    R = np.random.default_rng(seed); q = p / np.array(size, np.float32); lo, hi = q.min(0) - 1, q.max(0) + 1; P = R.uniform(lo, hi, (int(np.prod(hi - lo) * 1.1), 3)); c = R.choice(len(cols), len(P), p=[a for a, _ in cols])
    return np.array([b for _, b in cols], np.float32)[c[cKDTree(P).query(q, workers=-1)[1]]]


def paint(work):
    keep = sys.argv; from make_su25 import warn; sys.argv = keep                                      # make_su25 під час імпорту скорочує sys.argv
    B = A.Baked(work); miss = B.cover & (B.base.sum(2) < 6); B.skin |= miss; B.up |= miss; B.d[miss] = 1; B.ao[miss] = np.maximum(B.ao[miss], .7); print('промахів запікання, px', miss.sum()); x, y, h, ax = B.x, B.y, B.z, B.ax; s = B.skin; nx, ny, nz = B.nx, B.ny, B.nz; flat = np.abs(nz) > .5; F = lambda c: np.array(c, np.float32)
    fin = s & (ax > 1.72) & (ax < 2.02) & (y < -2.6) & ((h > 2.85) | (h < 1.75)) & (np.abs(nz) < .6); wing = s & (ax > 1.9) & (h > 2.3) & (h < 2.8) & ~fin; stab = s & (ax > 1.9) & (h > 1.85) & (h < 2.2) & (y < -4.5) & ~fin; fus = s & ~wing & ~fin & ~stab; radome = fus & (y > 7.54); nac = fus & (np.hypot(ax - 1.10, h - 1.96) < .70) & (y < -5.8)
    arc = np.arctan2(x, h - 2.1) * .8; side = fus & (np.abs(nx) > .3) & ~radome
    fr = [6.95, 6.2, 5.4, 4.6, 3.8, 3.0, 2.2, 1.4, .6, -.2, -1.0, -1.8, -2.6, -3.4, -4.2, -5.0, -5.8, -6.6, -7.3, -8.0]; f1 = fus & ~radome; B.seams(f1, y, fr, .005, .7); B.rivets(f1, y, [v + d for v in fr for d in (-.026, .026)], arc, .055, .0044, .4); B.rivets(f1, y, np.arange(-8, 7.4, .27), arc, .065, .004, .2); B.seam(fus, np.abs(y - 7.54), .008, 1.)
    top = fus & (nz > .5) & (y < 3.5); B.seams(top, ax, [.42, .95, 1.5], .005, .6); B.rivets(top, ax, [.40, .44, .93, .97, 1.48, 1.52], y, .055, .0042, .35); B.seams(side, h, [2.02, 2.42, 2.86], .0045, .5); B.rivets(side, h, [1.99, 2.45, 2.83], y, .055, .004, .3)
    le, te = np.interp(ax, [2.02, 7.35], [.55, -4.2]), np.interp(ax, [2.0, 7.3], [-4.55, -6.2]); w2 = wing & flat; ribs = np.arange(2.45, 7.2, .55); c = (le - y) / np.maximum(le - te, .2)
    B.seams(w2, ax, ribs, .0045, .55); B.rivets(w2, ax, [v + d for v in ribs for d in (-.024, .024)], y, .055, .0043, .4); B.seam(w2, np.abs(le - y - .62), .010, 1.); B.seams(w2, c, [.38, .55], .0012, .6); B.seam(w2 & (ax < 5.4), np.abs(c - .76) * (le - te), .010, 1.); B.seams(w2 & (c > .76), ax, [3.6, 5.4], .008, 1.); B.seams(w2 & (le - y < .62), ax, [2.6, 4.0, 5.5], .007, .9)
    hinge = np.interp(h, [3.0, 5.5], [-6.55, -6.85]); f2 = fin & (h > 2.85); B.seam(f2 & (h < 5.0), np.abs(y - hinge), .010, 1.); B.seam(f2 & (y < hinge), np.abs(h - 5.0), .009, 1.); lev = [3.2, 3.65, 4.1, 4.55, 5.0, 5.42]; B.seams(f2, h, lev, .0045, .55); B.rivets(f2, h, [v + d for v in lev for d in (-.024, .024)], y, .055, .0043, .4); B.rivets(f2, h, np.arange(3.0, 5.9, .15), y, .07, .004, .22)
    B.seams(stab, ax, [2.5, 3.1, 3.7, 4.3], .0045, .55); B.rivets(stab, ax, [v + d for v in (2.5, 3.1, 3.7, 4.3) for d in (-.024, .024)], y, .055, .0043, .4)
    for cy, cz, a, b in ((6.6, 2.55, .42, .30), (5.9, 2.5, .5, .32), (5.0, 2.55, .42, .3), (4.1, 2.95, .5, .22), (2.6, 2.95, .55, .24), (.7, 2.0, .6, .34), (-.3, 2.0, .5, .3), (-1.3, 1.95, .6, .36), (-3.9, 2.0, .55, .34), (-4.8, 2.0, .5, .34)): B.seam(side, np.abs(np.maximum(np.abs(y - cy) - a / 2, np.abs(h - cz) - b / 2)), .005, .75)
    louv = fus & (nz < -.4) & (ax > .75) & (ax < 1.45) & (y > .1) & (y < 1.0); B.seams(louv, y, np.arange(.1, 1.0, .09), .012, 1.)                     # жалюзі підживлення під каналом
    B.line *= .6; nozzle = nac & (y < -7.95); well = fus & (nz < -.25) & (((ax < .33) & (y > 2.72) & (y < 4.66)) | ((ax > 1.55) & (ax < 2.0) & (y > -2.5) & (y < -1.25) & (h > 2.1))) | (wing & (nz < -.25) & (ax < 2.25) & (y > -2.5) & (y < -1.25)); probe = fus & (y > 10.42); gun = side & (x > 0) & (y > 3.05) & (y < 4.5) & (h > 2.66) & (h < 2.86)
    p = B.pos[s].astype(np.float32); low = s & (nz < -.45) & ~fin | fus & (h < 2.30) & (y < 1.7) & (ax > .4) & ~nac | fus & (h < 2.0) & ~radome | s & fin & (h < 1.75); A.save_nml(B, 'su27', 80, steel=nac & (y < -6.6) | probe | gun)
    for v in ('blue', 'pixel'):
        t = np.zeros(B.base.shape, np.float32)
        if v == 'blue': t[s] = splinter(p, [(.40, (128, 147, 166)), (.38, (60, 106, 168)), (.22, (112, 121, 128))], (.95, 1.35, .8), 57); t[low] = (130, 160, 180); t[radome] = (58, 108, 72); t[fin & (h > 5.36)] = (58, 104, 70)
        else:
            f = M.noise3(p, .10, (.85, 1.15, .7), 23) + .5 * M.noise3(p, .10, (.32, .36, .28), 29); q = np.quantile(f, (.30, .77)); t[s] = np.select([(f > q[1])[:, None], (f > q[0])[:, None]], [F((48, 98, 174)), F((92, 154, 206))], F((140, 150, 158))); t[low] = (134, 176, 200); t[radome] = (138, 143, 142); t[fin & (h > 5.36)] = (150, 154, 154)
        t[well] = (44, 48, 48); k = nac & (y < -6.2); burn = np.clip((-6.2 - y[k]) / .8, 0, 1)[:, None]; t[k] += (F((40, 39, 40)) - t[k]) * burn; soot = np.clip((-5.2 - y) / 2, 0, 1) * (fus & (ax < 1.75)); t *= (1 - .2 * soot)[..., None]
        rgb = B.skin_rgb(t, 1., .05); g = M.blur(B.line, 6); rgb[s] *= (1 - np.clip(g[s] * .5, 0, .2))[:, None]; rgb[nozzle] = F((36, 36, 38)) * (.8 + .35 * (np.sin(np.arctan2(h[nozzle] - 1.96, ax[nozzle] - 1.10) * 16) > -.85))[:, None]; rgb[probe] = (150, 152, 152); rgb[gun] = (140, 136, 128)
        own = rgb; rgb = rgb * (128 / np.maximum(t.mean(2, keepdims=True), 20)); rest = rgb.copy(); r = .92; n = [A.side_decal(B, rgb, M.shield(), -6.05, 4.35, .76, f2), A.side_decal(B, rgb, warn(), 4.7, 3.12, .16, fus)]
        for up in (1, -1): k = wing & (nz * up > .6); n.append(M.decal(rgb, None, k, (ax - 5.6) / r + .5, .5 - (y + 3.95) / r, M.roundel()))
        if v == 'blue': n.append(A.side_decal(B, rgb, M.roundel(), -.75, 2.0, .60, fus & (ax > 1.2)))
        rgb = np.where((np.abs(rgb - rest).max(2) > 6)[..., None], rgb, own); print(v, 'знаки, px', n); A.save(B, 'su27_' + v, rgb, 4096, .5)
    z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))); z = A.level(z, .5)
    for k in z: q = z[k][..., :3].round(4); n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); ok = (np.linalg.norm(n, axis=1) > 2e-8) & (np.linalg.norm(z[k][..., 3:6], axis=2).min(1) > .5); z[k] = z[k][ok]
    A.mesh_out(z, B.N, [('su27_' + v,) * 2 for v in ('blue', 'pixel')], 'su27_NML', 250, 3500)


if __name__ == '__main__': prep(ARGS[1]) if ARGS[0] == 'prep' else paint(ARGS[1])
