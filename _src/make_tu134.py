"""Ту-134 на стоянці: aircraft/tu134_white (білий, синьо-жовті лінії) і aircraft/tu134_navy (темно-синя стрічка, сірий низ).

Основа: «Tupolev Tu 134» автора helijah (Emmanuel Baranger), CC BY 4.0, https://sketchfab.com/3d-models/tupolev-tu-134-725ba7f81f494f4ebf7117056bfb69fc
Зміни: прибрано лівреї, написи й прилади кабіни, спрощено, текстури перепечено, нові лівреї, двері, шви, заклепки, прапор України.
Лівреї за фото українських бортів (Commons, Tupolev Tu-134 in Ukrainian service), без назв і реєстрацій. Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_tu134.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_tu134.py paint робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import cv2
import numpy as np

import sf_aircraft as A

TURN, SCALE = 270, 1.
KEEP = (2, 3, 4, 6, 29, 31, 40) + tuple(range(7, 19))                                        # панелі, крісла, салон, планер, шасі, скло; решта - прилади


def prep(work, glb):
    a = A.arr(A.images(glb, work)[0]); L = a.mean(2); sat = a.max(2) - a.min(2); white = cv2.erode(((L > 120) & (sat < 14)).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
    ref = A.M.blur(L * white, 40) / np.maximum(A.M.blur(white, 40), 1e-3); d = np.where(white > 0, np.clip(L / np.maximum(ref, 1), .55, 1.3), 1); d = cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1)
    nac = np.zeros(L.shape, bool); nac[:318, 770:] = True; B = (d * 128)[..., None]; r = np.concatenate([B * np.where(nac, .1, 1)[..., None], B * .1, B], 2); keep = ~nac; keep[128:] = False; r[keep] = a[keep]      # вся обшивка - рельєф, гондоли - друга фарба
    f = A.write(r, os.path.join(work, 'skin.png'))
    A.config(work, glb, {'DefaultWhite': f}, ['Object_%d' % k for k in range(2, 60) if k not in KEEP], turn=TURN, scale=SCALE, glass=[['Transparent0', 136], ['Transparent0_NONE', 700]], far=7000, cage=.03, ray=.08,
             parts=[['skin', ['DefaultWhite'], 22000, 1], ['cabin', ['DefaultWhite_interior.png', 'DefaultWhite_overhead.png', 'DefaultWhite_dev-panel.png.001'], 5200, .22], ['seats', ['DefaultWhite_seat.png', 'DefaultWhite_seat.png.001'], 5000, .18]])


WIN = (11.38, 10.22, 9.02, 8.06, 7.08, 6.18, 5.22, 4.28, 3.34, 2.44, 1.40, .06, -.86, -1.78, -2.70, -3.88)      # осі ілюмінаторів, висота 3.52
DOORS = ((13.13, 3.28, .40, .70), (3.36, 3.51, .29, .30), (1.42, 3.51, .29, .30))              # центр y, z, півширина, піввисота
def soft(d, w=.008): return np.clip(d / w + .5, 0, 1)[..., None]


def paint(work):
    B = A.Baked(work); b = B.base; x, y, h = B.x, B.y, B.z; s = B.skin; nac = B.low; top = s & (h > 8.45) & (y < -9); fin = s & (B.ax < .45) & (h > 5.02) & ~top; wing = s & ~nac & ~top & (B.ax > 1.48) & (h < 3.6); fus = s & ~nac & ~top & ~fin & ~wing
    dx, dz_ = B.ax - 2.23, h - 3.6; rr = np.hypot(dx, dz_); inn = dx * B.nx * np.sign(x) + dz_ * B.nz < -.05 * rr; duct = s & (y < -5.38) & (y > -10.95) & (((rr < .78) & inn) | (rr < .44))      # канал двигуна темний, а не в кольорі гондоли
    side = fus & (np.abs(B.nx) > .25) & (np.abs(B.ny) < .85); arc = np.arctan2(x, h - 3.25) * 1.48; fr = np.arange(-15, 18, .62)
    B.seams(side, y, [16.6, 14.5, 12.0, 8.55, 4.75, .72, -3.3, -5.4, -9.1, -12.2], .0055, .8); B.seams(side, h, [2.55, 4.15], .005, .5); B.rivets(side, y, [v + d for v in fr for d in (-.03, .03)], arc, .07, .006, .28); B.rivets(side, h, [2.60, 4.10, 3.0, 4.45], y, .07, .006, .22)
    for cy, cz, hw, hh in DOORS: q = np.hypot(np.maximum(np.abs(y - cy) - hw + .12, 0), np.maximum(np.abs(h - cz) - hh + .12, 0)) - .12; B.seam(fus & (np.abs(B.nx) > .6), np.where(np.minimum(hw - np.abs(y - cy), hh - np.abs(h - cz)) > .15, 1, np.abs(q)), .010, 1.2)
    ring = np.min([np.hypot(y - c, h - 3.52) for c in WIN + (13.13,)], 0); B.seam(fus, np.abs(ring - .245), .007, .7)
    B.rivets(wing & (np.abs(B.nz) > .7), B.ax, np.arange(1.8, 14.4, .55), y, .07, .006, .28); B.seams(wing & (np.abs(B.nz) > .5), B.ax, [3.1, 6.6, 9.4, 12.4], .005, .7); B.seams(nac, y, [-5.9, -7.0, -8.3], .005, .7); B.rivets(nac, y, [-6.0, -7.1, -8.4], h, .06, .005, .3); B.rivets(fin, h, np.arange(5.4, 8.6, .5), y, .07, .006, .28)
    A.save_nml(B, 'tu134', 150); lead = (wing | fin | top) & (B.ny > .55)
    for v in ('white', 'navy'):
        t = np.broadcast_to(np.array((230, 231, 228), np.float32), b.shape).copy()
        def lay(m, a, c): t[:] = np.where(m[..., None], t * (1 - a) + np.array(c, np.float32) * a, t)
        if v == 'white':
            run = np.minimum(12.4 - y, y + 5.6)
            lay(fus, soft(np.minimum(np.minimum(h - 3.10, 3.20 - h), run)), (28, 96, 176)); lay(fus, soft(np.minimum(np.minimum(h - 2.97, 3.07 - h), run)), (236, 196, 48))
        else:
            dz = np.interp(y, [13.8, 16.4, 18.5], [0, -.28, -.75]); u = h - dz; blue = (24, 36, 86); tail = np.interp(y, [-15, -9], [.45, 0]); w = u - tail
            lay(fus, soft(2.72 - h), (172, 176, 179)); lay(fus, soft(np.minimum(w - 3.25, 3.79 - w)), blue); lay(fus, soft(np.minimum(w - 3.06, 3.13 - w)), blue); lay(fus & (y > 16.15), soft(w - 3.25), blue); t[nac] = (188, 191, 193)
        t[wing] = (190, 194, 196); t[wing & (B.nz < -.3)] = (166, 170, 173); t[lead] = (140, 144, 148); t[(wing & (B.ax > 13.75)) | (top & (B.ax > 5.55))] = (186, 40, 30)
        rgb = B.skin_rgb(t, .8, .03); rgb[duct] = (40, 41, 43); print(v, 'прапор, px', A.side_decal(B, rgb, A.flag(), -12.55, 7.35, .95, fin & (np.abs(B.nx) > .5))); A.save(B, 'tu134_' + v, rgb, 4096, .35)
    z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))); n = z['near']; w = np.sign(np.einsum('ij,ij->i', np.cross(n[:, 1, :3] - n[:, 0, :3], n[:, 2, :3] - n[:, 0, :3]), n[:, 0, 3:6]).sum())
    core = cv2.erode(duct.astype(np.uint8), np.ones((31, 31), np.uint8)); r0, c0 = np.argwhere(core)[len(np.argwhere(core)) // 2]; uv = ((c0 + .5) / B.N, 1 - (r0 + .5) / B.N); D = []      # заслінка за вентилятором: без неї крізь двигун видно небо
    for sg in (-1, 1):
        for yy, ny, R in ((-7.35, 1, .70), (-8.4, -1, .56)):
            p = [(sg * 2.23 + R * np.cos(a), yy, 3.6 + R * np.sin(a)) for a in np.arange(24) * np.pi / 12]
            for i in range(24): q = [(sg * 2.23, yy, 3.6), p[i], p[(i + 1) % 24]]; q = q if np.cross(np.subtract(q[1], q[0]), np.subtract(q[2], q[0]))[1] * ny * w > 0 else q[::-1]; D.append([v + (0, ny, 0) + uv for v in q])
    for k in ('near', 'far'): z[k] = np.concatenate([z[k], np.array(D, z[k].dtype)])
    z = A.level(z, 8.); A.mesh_out(z, B.N, [('tu134_' + v,) * 2 for v in ('white', 'navy')], 'tu134_NML', 400, 5500)


if __name__ == '__main__': prep(*ARGS[1:3]) if ARGS[0] == 'prep' else paint(ARGS[1])
