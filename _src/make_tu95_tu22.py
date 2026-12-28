"""Далекі бомбардувальники на стоянці: aircraft/tu22_metal (перший Ту-22, «Шило»). Ту-95 звідси ЗАСТАРІВ: його замінив make_tu95ms.py, гілку tu95 не запускати.

Основи автора helijah (Emmanuel Baranger), CC BY 4.0:
  «Tupolev Tu-95 "Bear"», https://sketchfab.com/3d-models/tupolev-tu-95-bear-c0f87ce4c461451a96e9d0a0990831b3 (текстуру доповнив N-SCOT, 2011)
  «Tupolev-Tu22-Blinder», https://sketchfab.com/3d-models/tupolev-tu22-blinder-eb6fe03160f943c4adc5c731a435124e
Зміни: прибрано знаки, написи й прилади кабіни, спрощено, текстури перепечено, нова фарба, шви, заклепки, знаки України.
Фарба за фото полтавського музею дальньої авіації (Commons), без номерів. Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_tu95_tu22.py prep tu95|tu22 робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_tu95_tu22.py paint tu95|tu22 робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[4 if ARGS[0] == 'prep' else 3:]
import cv2
import numpy as np

import sf_aircraft as A

D = {'tu95': dict(img=0, mat='DefaultWhite', keep=list(range(2, 18)) + [21, 22], solid=[(0, 525, 101, 1024), (572, 838, 832, 1024)], flat=[], glass=['transparentExt', 132], skin=28000, cabin=['interior', 'panel']),
     'tu22': dict(img=15, mat='DefaultWhite_texture.png', keep=[3, 4, 5, 6, 16, 19, 20, 21] + list(range(22, 33)), solid=[(0, 0, 129, 768)],
                  flat=[(720, 85, 802, 248), (720, 288, 806, 478), (835, 775, 918, 938), (835, 545, 918, 732)], glass=['TransparentExt', 30], skin=26000, cabin=['interior', 'panel', 'seat'])}      # прямокутники (y0, x0, y1, x1)


def prep(kind, work, glb):
    P = D[kind]; a = A.arr(A.images(glb, work)[P['img']]); L = a.mean(2); sat = a.max(2) - a.min(2); clean = cv2.erode(((L > 70) & (sat < 40)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    ref = A.M.blur(L * clean, 14) / np.maximum(A.M.blur(clean, 14), 1e-3); q = np.clip(L / np.maximum(ref, 1), .72, 1.16) * clean; fill = np.ones_like(L)
    for k in (21, 7): m = A.M.blur(clean, k); fill = np.where(m > .05, A.M.blur(q, k) / np.maximum(m, 1e-3), fill)
    d = np.where(clean > 0, q, fill)
    for y0, x0, y1, x1 in P['flat']: d[y0:y1, x0:x1] = 1
    B = (cv2.GaussianBlur(d.astype(np.float32), (0, 0), .6) * 128)[..., None]; r = np.concatenate([B, B * .1, B], 2)
    for y0, x0, y1, x1 in P['solid']: r[y0:y1, x0:x1] = a[y0:y1, x0:x1]
    f = A.write(r, os.path.join(work, 'skin.png')); drop = ['Object_%d' % k for k in range(3, 60) if k not in P['keep']]      # у Ту-22 Object_2 - батьківський вузол, без нього зникає поворот
    A.config(work, glb, {P['mat']: f}, drop, turn=270, scale=1., glass=[P['glass']], far=8000, cage=.03, ray=.08, parts=[['skin', sorted({'DefaultWhite', P['mat']}), P['skin'], 1], ['cabin', ['DefaultWhite_%s.png' % k for k in P['cabin']], 4500, .25]])


def soft(d, w=.008): return np.clip(d / w + .5, 0, 1)[..., None]


def tail_turret(B, z):
    """корма Ту-95 за фото: кабіна стрільця, антена прицілу над нею, куля установки, дві спарки гармат"""
    th = np.linspace(0, np.pi, 25); cab = [[(hw * np.sign(np.cos(k)) * abs(np.cos(k)) ** .6, y, 4.72 + (top - 4.72) * np.sin(k) ** .6) for k in th] for y, hw, top in ((-18.5, .48, 5.50), (-19.2, .56, 5.84), (-20.0, .57, 5.92), (-20.72, .55, 5.92), (-20.80, .54, 5.84), (-21.20, .46, 5.34), (-21.42, .36, 5.12))]
    out = {'cab': A.patch(B, z, cab, 82)}; ang = np.linspace(0, np.pi / 2, 7)
    out['dish'] = A.patch(B, z, A.tube([(-18.9, .05), (-19.3, .24), (-19.9, .27), (-20.35, .28), (-20.4, .34)] + [(-21.05 - .30 * np.sin(k), .34 * np.cos(k) + .002) for k in ang], (0, 6.16), 20), 82)
    out['ball'] = A.patch(B, z, A.tube([(-21.36 - .42 * np.sin(k), .42 * np.cos(k) + .002) for k in np.linspace(-.6, np.pi / 2, 11)], (0, 4.93), 24), 82); out['gun'] = np.zeros(B.cover.shape, bool)
    for x in (-.13, .13):
        for h in (-.075, .075): out['gun'] |= A.patch(B, z, A.tube([(-21.6, .045), (-22.15, .045), (-22.17, .030), (-22.72, .030), (-22.74, .040), (-22.9, .040), (-22.9, .002)], (x, 4.93 + h), 8), 90)
    return out


def paint(kind, work):
    B = A.Baked(work); z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))); big = kind == 'tu95'; add = tail_turret(B, z) if big else {'gun': A.patch(B, z, A.tube([(-19.34, .06), (-19.94, .06), (-19.96, .038), (-20.47, .038), (-20.49, .05), (-20.64, .05), (-20.64, .002)], (0, 3.34), 10), 90)}; x, y, h = (B.pos[..., i] for i in range(3)); nx, ny, nz = (B.nor[..., i] for i in range(3)); B.x, B.y, B.z, B.nx, B.ny, B.nz = x, y, h, nx, ny, nz; b, s, ax = B.base, B.skin, B.ax; new = np.any(list(add.values()), 0) if add else np.zeros(s.shape, bool)
    old = s & ~new; flat = old & (np.abs(nz) > .75)
    if big: fin = old & (ax < .62) & (h > 6.1) & (y < -8.5); fus = old & ~fin & (ax < 1.55) & (h > 2.9) & (np.hypot(x, h - 4.75) < 1.62); wing = old & ~fus & ~fin & (ax > 1.5) & flat; frames = np.arange(-20.5, 21, .82); cz = 4.75
    else: fin = old & (ax < .45) & (h > 6.35) & (y < -8); nac = old & (h > 4.1) & (y < -7) & (ax < 1.75) & ~fin; fus = old & ~fin & ~nac & (ax < 1.75) & (h > 1.9) & (y > -21.2) & (np.hypot(x, (h - 3.7) * .8) < 1.6); wing = old & ~fus & ~fin & ~nac & flat & (h > 1.5); frames = np.arange(-20.5, 20, .74); cz = 3.7
    arc = np.arctan2(x, h - cz) * 1.45; side = fus & (np.abs(ny) < .9); B.rivets(side, y, [v + d for v in frames for d in (-.03, .03)], arc, .08, .007, .26); B.rivets(side, arc, [-3.2, -2.3, -1.4, 1.4, 2.3, 3.2], y, .08, .007, .22); B.seams(side, y, frames[::4] + .41, .006, .75)
    B.rivets(wing, ax, np.arange(2, 25, .7), y, .08, .007, .26); B.rivets(fin, h, np.arange(6.6, 13.6, .55), y, .08, .007, .26)
    if not big: B.seams(side, arc, [-2.3, 2.3], .006, .6); B.seams(nac, y, [-9.2, -11.6, -14.2, -16.6], .006, .8); B.rivets(nac, y, [-9.1, -11.5, -14.1, -16.5], h, .07, .0065, .3); B.seams(wing, ax, [3.1, 5.6, 8.2], .006, .7); B.seams(fin, h, [7.3, 8.7], .006, .6)
    bay = np.searchsorted(frames[::4] + .41, y); tint = np.array([0, 5, -4, 3, -6, 4, -2, 6, -3, 2, -5, 1], np.float32)[bay % 12]                                             # листи металу трохи різного тону
    t = np.zeros(b.shape, np.float32); t[:] = (112, 116, 119) if big else (114, 118, 121); t += np.where(fus, tint, 0)[..., None]; t[(wing | fin) & (ny < -.6)] = (94, 98, 102)
    def lay(m, a, c): t[:] = np.where(m[..., None], t * (1 - a) + np.array(c, np.float32) * a, t)
    gloss = np.full(s.shape, 125., np.float32)
    if big:
        t[fin] = (104, 112, 118); lay(old & (y > 18.5) & (h < 5.35) & (ax < 1.7), soft(np.minimum(y - 19.35, 4.82 - h)), (214, 216, 215)); lay(old & (y > 18.8) & (ax < .5) & (h > 5.25) & (nz > -.2), soft(h - 5.42), (40, 42, 45)); t[wing & (nz < 0)] = (102, 106, 110)
        c = add['cab']; B.rivets(c, y, [-19.15, -19.75, -20.65], arc, .06, .005, .4); B.seams(c, y, [-19.2, -20.68], .004, .8); t[c] = (114, 118, 121); box = lambda Y, H, e: np.maximum(np.abs(y - Y) - .24, np.abs(h - H) - .16) + e
        win = c & (np.abs(nx) > .5) & (box(-20.25, 5.46, 0) < 0); rear = c & (y < -20.83) & (y > -21.19) & (np.abs(np.abs(x) - .21) < .17) & (nz > .2); t[c & (np.abs(nx) > .5) & (np.abs(box(-20.25, 5.46, -.03)) < .03)] = (84, 88, 92); t[win | rear] = (38, 46, 54); gloss[win | rear] = 215
        t[add['dish']] = (112, 116, 119); t[add['dish'] & (y < -20.4)] = (206, 207, 203); t[add['ball']] = (124, 128, 131); t[add['ball'] & (ax < .24) & (y < -21.55)] = (44, 46, 48); t[add['gun']] = (30, 31, 33); B.rivets(add['ball'], ax, [.28], h, .05, .005, .5)
    else:
        lay(fus & (y > 13), soft(np.minimum(y - 15.2, 3.62 - h + (y - 15.2) * -.06)), (212, 214, 213)); t[nac] = (120, 124, 127); t[nac & (y > -8.02)] = (98, 102, 106); t[old & (y < -19.2) & (ax < .4) & (h > 3.68) & (h < 4.35)] = (206, 207, 203); t[old & (y < -19.24) & (np.hypot(x, h - 3.34) < .17)] = (36, 38, 40); t[add['gun']] = (30, 31, 33)
    A.save_nml(B, kind, gloss, 70 if big else 110); rgb = B.skin_rgb(t, 1., .045); rng = fin & (np.abs(h - (9.4 if big else 8.1)) < .06); mid = (y[rng].min() + y[rng].max()) / 2 + (.35 if big else .2); print('кіль, середина', mid); A.side_decal(B, rgb, A.M.shield(), mid, 9.4 if big else 8.1, 1.45 if big else 1.25, fin & (np.abs(nx) > .5))
    X = 17.3 if big else 8.6; rng = wing & (np.abs(ax - X) < .08); wy = np.median(y[rng]); R = 1.7 if big else 1.2; A.M.decal(rgb, None, wing & (np.abs(nz) > .6), np.sign(x) * np.sign(nz) * (ax - X) / R + .5, (wy - y) / R + .5, A.M.roundel(), True)
    r, g, bl = (b[..., i] for i in range(3)); raw = B.cover & ~s; tip = raw & (r > 120) & (bl < r * .55) & (g > r * .55) & (h > 1.3) & big; rgb[tip] = np.stack([r, g * .22, bl + 12], 2)[tip] * .8
    L = b.mean(2); hub = raw & (h < 1.12) & (((L > 88) & (b.max(2) - b.min(2) < 30) & (np.abs(nx) > .5)) if big else (g > r * 1.25 + 8)); k = L if big else g; rgb[hub] = (k[..., None] * np.array((.35, .88, .86)))[hub]
    if not big: noz = raw & (y < -18.0) & (h > 4.1); rgb[noz] = rgb[noz] * .42 + 14                                                            # сопла: темна обгоріла сталь
    A.save(B, 'tu95_grey' if big else 'tu22_metal', rgb, 4096, .35); z = A.level(z, 9. if big else 2.); n = 'tu95_grey' if big else 'tu22_metal'; A.mesh_out(z, B.N, [(n, n)], kind + '_NML', 500, 7000)


if __name__ == '__main__': prep(*ARGS[1:4]) if ARGS[0] == 'prep' else paint(*ARGS[1:3])
