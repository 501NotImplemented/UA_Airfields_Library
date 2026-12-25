"""Ан-74 на стоянці: aircraft/an74_antonov (білий верх, блакитно-сірий низ, синя лінія, блакитний кіль, як UR-74010 з Гостомеля) і
aircraft/an74_ua (білий із синьо-жовтими стрічками й прапором на кілі, як борт 01 Нацгвардії).

Основа: «Antonov An-74» автора sofyankurniawan (Oyan3D), CC BY 4.0, https://sketchfab.com/3d-models/antonov-an-74-ccaa7f9e40964911bb2f4dca6795167b
Зміни: чужу ліврею прибрано разом із текстурою, модель спрощено, вивернуті колеса повернуто, скло зроблено прозорим, кабіну змодельовано наново (prep_an74.py);
лівреї, шви й заклепки намальовано за фото Commons (UR-74010 (aircraft); Antonov An-74 of the National Guard of Ukraine), без реєстрацій, написів і емблем.
Осі: x праворуч, y ніс, z вгору; центр довжини й розмаху в нулі, колеса на z = 0.
Запуск: 1) blender ... prep_an74.py -- модель.glb робоча_тека/clean.glb   2) python make_an74.py prep робоча_тека
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_an74.py paint робоча_тека [тека виводу]"""
import json
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[2:]
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.spatial import cKDTree

import sf_aircraft as A

A.SW = {**A.SW, 'glass': (0, (168, 190, 192, 36))}                                          # світліше скло: крізь нього видно кабіну

GEAR = ['m_8f9698', 'm_262627', 'm_4a8268', 'm_1c1d1e', 'm_dfe4e6', 'm_9a9da0', 'm_5a5e62', 'm_c2c5c6', 'm_262c33', 'm_3b3836']
CAB = ['m_3f7680', 'm_2f4d86', 'm_9aa3a6', 'm_1a1b1c', 'm_0e0f10', 'm_d8dad8', 'm_b02a22', 'm_6e7678', 'm_7d8688', 'm_a9aeae', 'm_c9b98c']
WHITE, BLUE, YELLOW, NAVY = (234, 235, 233), (22, 104, 184), (240, 164, 22), (34, 52, 122)
DOORS = ((-1, 8.63, 2.44, .46, .89), (0, -.44, 2.58, .29, .45))                              # бік (0 - обидва), центр y і z, половини розмірів


def prep(work):
    work = os.path.abspath(work); os.makedirs(os.path.join(work, 'bake'), exist_ok=True)
    json.dump(dict(glb=os.path.join(work, 'clean.glb'), out=os.path.join(work, 'bake'), size=4096, turn=0, scale=1., drop=[], clean={}, cage=.02, ray=.05, far=7000, far_skin=.62, glass=[['glass', 500]],
                   parts=[['skin', ['skin_up'], 18000, 1], ['gear', [c for c in GEAR if c not in ('m_9a9da0', 'm_c2c5c6')], 9000, .6], ['lip', ['m_9a9da0', 'm_c2c5c6'], 3600, .6], ['cab', [c for c in CAB if c != 'm_9aa3a6'], 7000, .6], ['lining', ['m_9aa3a6'], 1200, .5]], nocull=['lining']), open(os.path.join(work, 'cfg.json'), 'w'))


def band(y, h, ys, lo, hi):
    """стрічка між кривими lo(y) і hi(y) у межах ys (за зростанням y)"""
    return (y > ys[0]) & (y < ys[-1]) & (h > np.interp(y, ys, lo)) & (h < np.interp(y, ys, hi))


def paint(work, kind=None):
    """kind - модуль варіанта (make_an72): name, liveries, doors, shape(B, z), fus_paint(ctx, t, v), fin_marks(ctx, rgb, v), meshes(z)"""
    name, liveries, doors = (kind.name, kind.liveries, kind.doors) if kind else ('an74', ('antonov', 'ua'), DOORS); z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz')))
    B = A.Baked(work); extra = kind.shape(B, z) if kind else None; s = B.skin; miss = B.cover & (B.base.sum(2) < 6) & (B.pos[..., 1] < 9.4); s |= miss; B.up |= miss; B.d[miss] = 1;
    g = np.load(os.path.join(work, 'bake', 'mesh.npz'))['glass'][..., :3]; q = np.cross(g[:, 1] - g[:, 0], g[:, 2] - g[:, 0]); fw = np.tile(np.abs(q[:, 1]) > np.abs(q[:, 0]) * .8, 300); r = np.random.default_rng(1).random((300, len(g), 2)); fl = r.sum(2) > 1; r[fl] = 1 - r[fl]; g = (g[None, :, 0] + r[..., :1] * (g[None, :, 1] - g[None, :, 0]) + r[..., 1:] * (g[None, :, 2] - g[None, :, 0])).reshape(-1, 3)
    k = B.cover & ~s & (B.y > 10.4) & (B.y < 12.6) & (B.z > 2.6) & (B.z < 3.7); k[k] = cKDTree(g).query(B.pos[k])[0] < .03; edge = k & binary_dilation(s, iterations=2); s |= edge; B.up |= edge; B.d[edge] = 1; print('край шибок, px', edge.sum())      # край отвору, що під час запікання зловив внутрішню обшивку
    x, y, h, ax = B.x, B.y, B.z, B.ax; nx, nz = np.abs(B.nx), B.nz
    top = s & (h > 7.95) & (y < -6.5); fin = s & (ax < .32) & (h > 4.42) & (y < -5.6) & ~top; nac = s & (ax > .98) & (ax < 3.45) & (y > 2.2) & ((h > 4.46) | (y > 5.05)) & (h > 3.32) & ~((ax < 1.52) & (h < 4.2))
    wing = s & (y > -.6) & (y < 5.1) & (h > 3.05) & ((ax > 1.62) | (h > 4.12)) & ~nac & ~((ax < 1.3) & (nz < .3)); fus = s & ~top & ~fin & ~nac & ~wing; side = fus & (nx > .3); pod = fus & (h < 2.1) & (y < 6.1) & (y > -2.7) & (ax > 1.0)
    # шви й заклепки
    arc = np.arctan2(x, h - 2.55) * 1.5; fr = np.arange(-10.4, 13, 1.04); B.seams(fus & ~pod, y, [12.24, 9.27, 5.9, 2.2, -2.1, -5.2, -8.1], .008, .8); B.rivets(fus, y, [v + d for v in fr for d in (-.03, .03)], arc, .085, .006, .22); B.seams(side, h, [1.72, 3.5], .006, .4)
    for sg, cy, cz, hw, hh in doors:
        q = np.hypot(np.maximum(np.abs(y - cy) - hw + .12, 0), np.maximum(np.abs(h - cz) - hh + .12, 0)) - .12; B.seam(fus & ((x * sg > 0) | (sg == 0)) & (np.minimum(hw - np.abs(y - cy), hh - np.abs(h - cz)) < .2), np.abs(q), .012, 1.)
    q = np.minimum(np.abs(np.abs(y - 11.0) - 1.0), 9); B.seam(fus & (nz < -.6) & (ax < .5), np.where(ax < .46, q, 9), .010, 1.); B.seam(fus & (nz < -.6) & (y < 12) & (y > 10), np.abs(ax - .45), .010, 1.); B.seam(fus & (nz < -.6) & (y < 12) & (y > 10), ax, .008, .8)
    B.seams(pod, y, [3.95, 2.75, 1.55, .35], .008, .8); B.rivets(pod, y, [3.92, 2.78, 1.52, .38], h, .08, .006, .3)
    B.seams(nac, y, [8.55, 7.5, 6.35, 5.1], .008, .8); B.rivets(nac, y, [8.5, 7.46, 7.54, 6.31, 6.39, 5.06], np.arctan2(ax - 2.2, h - 4.6) * 1.05, .08, .006, .3)
    le, te = np.interp(ax, [2, 4, 7, 10, 13, 15.7], [5.0, 4.75, 3.81, 2.86, 1.99, 1.2]), np.interp(ax, [2, 7, 10, 13, 15.7], [.71, .68, .6, .2, -.18]); c = (le - y) / np.maximum(le - te, .2); w2 = wing & (np.abs(nz) > .5) & (ax > 1.6)
    B.seams(w2, c, [.13, .52], .0022, .7); B.seams(w2 & (ax < 9.7), c, [.70], .0035, 1.); B.seams(w2 & (ax > 9.7) & (ax < 15.2), c, [.74], .004, 1.); B.seams(w2 & (c > .7), ax, [3.45, 6.6, 9.7, 12.6, 15.2], .012, 1.); B.seams(w2 & (c < .7), ax, np.arange(4, 15.5, 1.27), .006, .5); B.rivets(w2, ax, [v + d for v in np.arange(4, 15.5, 1.27) for d in (-.03, .03)], y, .085, .006, .25)
    f0, f1 = np.interp(h, [4.5, 5.4, 6.2, 7.0, 7.9], [-6.3, -7.22, -7.78, -8.34, -8.95]), np.interp(h, [4.5, 5.4, 6.2, 7.0, 7.9], [-11.2, -11.51, -11.82, -12.35, -12.95]); cf = (f0 - y) / (f0 - f1)
    B.seams(fin, cf, [.12], .0025, .7); B.seams(fin, cf, [.60, .80], .004, 1.); B.seams(fin & (cf > .6), h, [6.35], .010, 1.); B.seams(fin & (cf < .6), h, [5.2, 5.9, 6.6, 7.3], .006, .4); B.seams(top & (np.abs(nz) > .5) & (ax > .4), ax, [1.3, 2.3, 3.3, 4.4], .006, .5)
    hot = wing & (nz > .2) & (ax > 1.28) & (ax < 3.2) & (y < 3.6); exh = nac & (y < 3.18)
    k = fus & (y > 10.4) & (y < 12.6) & (h > 2.6) & (h < 3.7); dg = np.full(B.cover.shape, 9., np.float32); dg[k], near = cKDTree(g).query(B.pos[k]); front = np.zeros_like(k); front[k] = fw[near]; rim = dg < np.where(front, .075, .022)      # металеве обрамлення лобових шибок, тонке в бокових
    B.d[dg < .035] = 1; B.seam(k & front, np.abs(dg - .075), .014, .45); B.rivets(k & front, dg, [.05], np.arctan2(x, h - 1.5) * 2.2 + y, .05, .005, .4)
    cab = B.cover & ~s & (y > 9.6) & (y < 12.6) & (h > 1.9) & (ax < 1.45); lip = B.cover & ~s & (np.abs(B.base - (154, 157, 160)).max(2) < 6) & (h > 3)
    ctx = dict(locals()); ctx.update(kind.seams(ctx) or {}) if kind else None
    A.save_nml(B, name, 150, steel=B.cover & ~s & (B.mr[..., 0] > 100))
    hub = B.cover & ~s & (np.abs(B.base - (74, 130, 104)).max(2) < 14)
    for v in liveries:
        t = np.broadcast_to(np.array(WHITE, np.float32), B.base.shape).copy(); red = (wing & (ax > 15.42)) | (top & (ax > 4.52))
        t[wing] = (206, 209, 210); t[wing & (nz < -.2)] = (188, 192, 194); t[top] = (214, 216, 216)
        if kind: red = red & kind.tone(ctx, t, v)
        elif v == 'antonov':
            ys = [-11.8, -10.5, -8.5, -6.5, -4.5, -2.5, 0, 9, 11, 12.6, 14.1]; ln = np.interp(y, ys, [4.10, 3.98, 3.50, 3.02, 2.66, 2.42, 2.28, 2.26, 2.22, 2.10, 1.80]); low = fus & (h < ln); t[low | pod] = (138, 152, 184); t[(fus & (np.abs(h - ln) < .045)) & ~pod] = NAVY
            t[fus & (h < ln - .045) & (h > ln - .075) & ~pod] = WHITE; nl = nac & (nx > .3); t[nac & (h < 4.20)] = (138, 152, 184); t[nl & (np.abs(h - 4.22) < .04)] = NAVY
            t[fin] = (6, 108, 176); t[fin & (y > f0 - np.interp(h, [4.7, 5.6, 7.9], [0, .42, .52]))] = (218, 221, 222)
        else:
            sd = fus & (nx > .16) & ~pod
            t[sd & band(y, h, [-11.9, -9, -6, -3, 2, 7.6], [4.10, 3.86, 3.52, 3.30, 3.12, 3.02], [4.30, 4.14, 3.84, 3.54, 3.26, 3.05])] = BLUE
            t[sd & band(y, h, [-11.9, -10, -8, -6, -3, 1, 6.8], [3.4, 3.2, 2.72, 2.66, 2.80, 2.86, 2.86], [4.02, 3.94, 3.66, 3.40, 3.16, 3.00, 2.90])] = YELLOW
            t[sd & band(y, h, [4.6, 7, 9, 10.3], [2.78, 2.68, 2.54, 2.42], [2.82, 2.74, 2.62, 2.50])] = YELLOW
            t[fus & band(y, h, [10.1, 11, 12, 13, 14.2], [2.40, 2.02, 1.70, 1.50, 1.2], [2.48, 2.72, 2.84, 2.62, 2.3])] = YELLOW
            t[fus & band(y, h, [10.3, 11, 12, 13, 14.2], [2.42, 2.20, 1.98, 1.80, 1.62], [2.46, 2.52, 2.52, 2.40, 2.30])] = BLUE
            t[pod & (nx > .2) & band(y, h, [-2.8, -1.5, 0, 3.4], [1.35, 1.40, 1.70, 1.98], [2.2, 2.05, 1.98, 2.02])] = YELLOW; t[pod & (nx > .2) & band(y, h, [-2.8, -1.5, 0, 1.4], [1.55, 1.56, 1.76, 1.92], [1.86, 1.84, 1.88, 1.94])] = BLUE
            nl = nac & (nx > .15); t[nl & band(y, h, [4.9, 6.5, 7.8, 9.0], [4.48, 4.36, 4.12, 3.82], [4.54, 4.74, 5.02, 5.36])] = YELLOW; t[nl & band(y, h, [5.6, 6.8, 7.8, 9.0], [4.50, 4.42, 4.30, 4.12], [4.52, 4.64, 4.80, 5.02])] = BLUE
            wv = .05 * np.sin((y + 9.6) * 2.9); fl = fin & (np.abs(y + 10.42 + (h - 7.2) * .68) < 1.05); t[fl & (h > 6.70 + wv) & (h < 7.20 + wv)] = YELLOW; t[fl & (h >= 7.20 + wv) & (h < 7.70 + wv)] = BLUE
        t[rim] = (128, 132, 134); t[red] = (196, 40, 30); k = np.clip((3.6 - y[hot]) / .5, 0, 1)[:, None] * np.clip((np.minimum(ax[hot] - 1.28, 3.2 - ax[hot])) / .05, 0, 1)[:, None]; dark = np.where((y[hot] > 2.35)[:, None], (50, 40, 37), (32, 32, 34)); t[hot] += (dark - t[hot]) * k; t[exh] = (92, 92, 92); w = s.astype(np.float32)[..., None]; t = np.where(w > 0, gaussian_filter(t * w, (.9, .9, 0)) / np.maximum(gaussian_filter(w, (.9, .9, 0)), 1e-3), t)      # згладжені краї стрічок
        rgb = B.skin_rgb(t, .8, .03); soot = np.clip((1.4 - np.abs(y - .2)) / 1.4, 0, 1) * (wing & (nz > .2) & (ax > 1.2) & (ax < 3.4)); rgb *= (1 - .15 * soot)[..., None]
        rgb[cab] = np.minimum(rgb[cab] * 1.45, 236); rgb[lip] *= .80
        rgb[hub] *= np.array((196, 198, 196) if v == 'ua' else (58, 92, 64), np.float32) / (74, 130, 104)
        if kind: kind.marks(ctx, rgb, v)
        elif v == 'antonov': print('прапор, px', A.side_decal(B, rgb, A.flag(), 9.85, 3.02, .42, fus))
        A.save(B, '%s_%s' % (name, v), rgb, 4096, .45)
    if kind: return kind.write(ctx, z, fix)
    A.mesh_out(fix(A.level(z, 6.)), B.N, [('an74_' + v,) * 2 for v in liveries], 'an74_NML', 300, 5000)


def fix(z):
    """нормалі проти грані рівняємо за гранню, нульові трикутники відкидаємо"""
    for k in z: q = z[k][..., :3].round(4); n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); ok = (np.linalg.norm(n, axis=1) > 2e-8) & (np.linalg.norm(z[k][..., 3:6], axis=2).min(1) > .5); z[k] = z[k][ok]; n = n[ok]; n /= np.linalg.norm(n, axis=1, keepdims=True); d = (n * z[k][..., 3:6].sum(1)).sum(1); sg = np.sign(np.median(d)); w = d * sg <= .05; z[k][w, :, 3:6] = (n[w] * sg)[:, None]      # нормалі проти грані рівняємо за гранню
    return z


if __name__ == '__main__': prep(ARGS[1]) if ARGS[0] == 'prep' else paint(ARGS[1])
