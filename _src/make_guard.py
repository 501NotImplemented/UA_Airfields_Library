"""Техніка охорони й прикриття бази: vehicles/brdm2_khaki, vehicles/btr70_khaki, vehicles/zu23_khaki, vehicles/s75_launcher_loaded, vehicles/s75_launcher_empty.

Основи (Sketchfab, CC BY 4.0):
  БРДМ-2: «BRDM 2 armored reconnaissance vehicle», zhek (Protdj), https://sketchfab.com/3d-models/brdm-2-armored-reconnaissance-vehicle-065dc054914f40fdbfb25ad62d6696b7
  БТР-70: «BTR-70», Sean Boland (smuboland), https://sketchfab.com/3d-models/btr-70-1e63355f527748309cafcc85db85c3bf (без текстур: фарбування власне)
  ЗУ-23-2: «ZU-23», LuckySkink9661, https://sketchfab.com/3d-models/zu-23-23-fdae5a37901941fea3a02578506072a3
  С-75: «S-75 Volkhov launcher SM-90 with 5Ya23 missile», xFORTUNAx, https://sketchfab.com/3d-models/s-75-volkhov-launcher-sm-90-with-5ya23-missile-69a6b347d2ff4f4e921bf9a4ac6cad0e
Зміни: масштаб за паспортними розмірами, спрощено, текстури перепечено; прибрано номери, написи й зірки. Осі: x праворуч, y перед, z вгору; низ на z = 0.
Запуск: 1) python make_guard.py prep робоча_тека модель.glb brdm2|btr70|zu23|s75_loaded|s75_empty   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_guard.py paint робоча_тека вид [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[4 if ARGS[0] == 'prep' else 3:]
import cv2
import numpy as np

import sf_aircraft as A

#          колір-код деталі, шорсткість
CODE = dict(body=((128, 13, 128), .55), rim=((13, 13, 128), .55), steel=((120, 120, 190), .45), dark=((8, 8, 8), .8), rubber=((22, 60, 22), .85), wood=((140, 110, 60), .8), red=((165, 18, 14), .3), glass=((20, 40, 200), .1), lamp=((205, 212, 214), .12), muffler=((190, 120, 190), .7))
KHAKI = (70, 75, 52)
BTR = {'Material.%03d' % i: 'rim' if i % 2 else 'rubber' for i in range(71, 87)} | {'Material.087': 'glass', 'Material.088': 'body', 'Material.089': 'red', 'Material.090': 'body', 'Material.091': 'red', 'Material.092': 'body', 'Material.109': 'body', 'Material.110': 'glass', 'Material.111': 'body', 'Material.112': 'steel', 'Material.113': 'body'}
ZU = dict(Olive_enamel='body', Faded_olive='body', Dark_steel='dark', Blued_steel='steel', Edge_steel='steel', Ivory_marking='steel', Tire_rubber='rubber', Black_recess='dark', Wood_grips='wood', Seat_back='dark', Red_reflector='red', Lens_glass='glass')      # Oxide - намальовані контури й зірки - не беремо


def erase(a, boxes, mode):
    """знаки в прямокутниках (x0, y0, x1, y1): 'pale' - сірі й білі на зеленому, 'dark' - темні, 'any' - усе, що відрізняється від фону; None - увесь аркуш, лише білі"""
    if boxes is None:
        m = cv2.dilate((a.min(2) > 160).astype(np.uint8), np.ones((15, 15))); return cv2.inpaint(a.clip(0, 255).astype(np.uint8), m & (a.sum(2) > 20).astype(np.uint8), 7, cv2.INPAINT_TELEA).astype(np.float32)
    for x0, y0, x1, y1 in boxes:
        c = a[y0:y1, x0:x1].clip(0, 255).astype(np.uint8); f = c.astype(np.float32); k = f.sum(2) > 20; g = f[..., 1] - f[..., 2]; m = k & ((g < np.median(g[k]) * .62) if mode == 'pale' else (f[..., 1] < np.median(f[..., 1][k]) * .84) if mode == 'dark' else (np.abs(f - np.median(f[k], 0)).max(1 + 1) > 16)); m = cv2.dilate(m.astype(np.uint8), np.ones((9, 9))); a[y0:y1, x0:x1] = cv2.inpaint(c, m & k.astype(np.uint8), 7, cv2.INPAINT_TELEA)
    return a


def prep(work, glb, kind):
    far = dict(far=5000, keep=.02, glass=[], ray=.04, cage=.015)
    if kind == 'brdm2':
        f = A.images(glb, work); a = A.arr(f[3]); out = os.path.join(work, 'deco.png'); A.write(erase(a, [(30, 2200, 360, 2400), (670, 2420, 1060, 2620)], 'pale'), out)
        A.config(work, glb, {'deco_shade': os.path.abspath(out)}, [], turn=0, scale=1.035, parts=[['body', ['body_shade', 'deco_shade', 'glass_shade'], 24000, 1], ['wheel', ['wheel'], 9000, .75]], **far)
    elif kind[:3] == 's75':
        f = A.images(glb, work); t, g, k, u, r = (A.arr(f[i]) for i in (15, 6, 9, 0, 12)); P = [(74, 150, 435, 350), (1100, 150, 1290, 350), (1398, 160, 1586, 350), (1764, 160, 1860, 345), (2450, 155, 2640, 345), (2704, 165, 2892, 355), (2920, 370, 3080, 595), (3430, 505, 3585, 780), (3435, 780, 3592, 1055), (3666, 540, 3826, 765), (3832, 665, 3930, 840), (3666, 1525, 3826, 1748), (3672, 1775, 3832, 1998)]
        rep = {'S7_T': (erase(erase(t, P, 'pale'), None, ''), 't'), 'S7_G': (erase(g, [(2580, 690, 2732, 1190), (3212, 1094, 3906, 1218)], 'dark'), 'g'), 'S7_K': (erase(k, [(2180, 620, 2360, 790)], 'dark'), 'k'), 'S7_H': (erase(u, [(1312, 1615, 1378, 1850), (2780, 1785, 2826, 2095), (938, 2470, 982, 2772)], 'pale'), 'h'),
               'M7_paint_pack': (erase(r, [(638, 325, 672, 445), (765, 325, 797, 445), (80, 250, 142, 320), (70, 395, 142, 468), (1766, 1410, 1822, 1522), (165, 40, 207, 85), (1930, 1812, 1995, 1858), (1503, 135, 1522, 230), (1714, 940, 1734, 1040), (1700, 1100, 1719, 1200), (1876, 1070, 1894, 1170), (1916, 830, 1934, 925), (1853, 1440, 1872, 1505)], 'any'), 'm')}
        rep = {m: A.write(q, os.path.join(work, n + '.png')) for m, (q, n) in rep.items()}; parts = [['base', ['S7_H', 'S7_R', 'S7_G', 'S7_K', 'S7_T'], 26000, 1]]
        A.config(work, glb, rep, [], turn=0, scale=1., parts=parts + ([['missile', ['M7_paint_pack'], 9000, 1]] if kind == 's75_loaded' else []), **far)
    else:
        src, k, turn = (BTR, .385, 90) if kind == 'btr70' else (ZU, .90, 90); col = {m: list(CODE[c][0]) + [CODE[c][1]] for m, c in src.items()}; tyre = [m for m, c in src.items() if c == 'rubber']; rest = [m for m in src if m not in tyre]
        A.config(work, glb, {}, [] if kind == 'btr70' else ['Object_%d' % i for i in (168, 170, 172, 174, 176, 178, 234, 236, 238, 240, 242, 244)], col, turn=turn, scale=k, parts=[['body', rest, 22000, 1], ['tyre', tyre, 13000 if kind == 'btr70' else 6000, .7]], **far)


def paint(work, kind):
    B = A.Baked(work); z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))); c, h = B.cover, B.z; name = {'brdm2': 'brdm2_khaki', 'btr70': 'btr70_khaki', 'zu23': 'zu23_khaki'}.get(kind, 's75_launcher_' + kind[4:])
    def full(s, seed): o = np.zeros(h.shape, np.float32); o[c] = A.M.noise3(B.pos[c].astype(np.float32), .004, s, seed); return o
    big, mid = full((.7, .7, .5), 3), full((.16, .16, .12), 4); soil = np.array((112, 100, 80), np.float32)
    if kind == 'brdm2' or kind[:3] == 's75':
        B.skin[:] = False; t = B.base.copy(); L = t.mean(2, keepdims=True); g = (t[..., 1] > t[..., 0] + 3) & (t[..., 1] > t[..., 2] + 8); g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2)[..., None]
        k = np.array(KHAKI, np.float32) / np.mean(KHAKI); t = t * (1 - .6 * g) + L * k * .6 * g; A.save_nml(B, name, other=.7)
    else:
        names = list(CODE); M = dict(zip(names, (c & (np.stack([np.abs(B.base - np.array(CODE[q][0], np.float32)).sum(2) for q in names], 2).argmin(2) == i) for i in range(len(names))))); fine = full((.035, .035, .03), 5); B.d[:] = 1
        if kind == 'zu23':      # протектор: у джерелі окремі зубчасті стрічки, крізь які видно землю; тут це рельєф на гладкій шині
            for s in (-1, 1):
                m = M['rubber'] & (np.sign(B.x) == s) & (h < .75); P = B.pos[m].astype(np.float64); o = (np.percentile(P, 1, 0) + np.percentile(P, 99, 0)) / 2; w = np.linalg.eigh(np.cov((P - o)[::37].T))[1]; q = (P - o) @ w; a, R, th = q[:, 0], np.hypot(q[:, 1], q[:, 2]), np.arctan2(q[:, 1], q[:, 2]); top = np.percentile(R, 99); print('шина: радіус %.2f, ширина %.2f' % (top, np.ptp(a)))
                saw = np.abs((th / (2 * np.pi) * 44) % 1 - .5) * .028; g = np.abs((a + saw) % .030 - .015); lug = np.abs((th / (2 * np.pi) * 88) % 1 - .5) * 2 * np.pi * top / 88; B.line[m] = np.where(R > top * .955, np.clip(1.7 - g / .0032, 0, 1), np.where(R > top * .90, np.clip(1.5 - lug / .004, 0, 1) * .8, 0))
        if kind == 'btr70': k = M['glass'] & (B.ax > .85) & (B.ny > .5); M['lamp'] |= k; M['glass'] &= ~k      # скло фар і прожекторів
        if kind == 'zu23':      # спинки сидінь у джерелі видно лише ззаду
            for k in ('near', 'far'):
                q = z[k]; p = q[..., :3]; m = (p[..., 1] < -1.1).all(1) & (p[..., 1] > -1.3).all(1) & (p[..., 2] > .8).all(1) & (p[..., 2] < 1.0).all(1) & (np.abs(p[..., 0]) < .7).all(1) & (np.abs(q[..., 4]).mean(1) > .7); e = q[m][:, ::-1].copy(); e[..., 3:6] *= -1; z[k] = np.concatenate([q, e])
        B.skin = M['body'] | M['rim'] | M['muffler']; A.save_nml(B, name, np.where(M['rim'], 80, 105), other=.3, steel=M['steel']); t = np.zeros(h.shape + (3,), np.float32)
        for q, v in dict(body=KHAKI, rim=(62, 67, 47), steel=(62, 64, 64) if kind == 'zu23' else (48, 50, 46), dark=(34, 35, 34), rubber=(40, 39, 37), wood=(96, 66, 42), red=(140, 22, 16), glass=(24, 30, 33), lamp=(150, 156, 158), muffler=(86, 70, 56)).items(): t[M[q]] = v
        drip = np.clip(full((.03, .03, .5), 7) - .6, 0, 1) * .18 * (np.abs(B.nz) < .6); wear = np.clip((np.abs(cv2.GaussianBlur(B.nrm[..., :2], (0, 0), 1) - 128).sum(2) - 60) / 120, 0, 1) * np.clip(.5 + mid, 0, 1)
        t[c] *= (1 + .05 * big + .04 * mid + .025 * fine)[c][:, None]; t[B.skin] *= (1 - drip[B.skin])[:, None]; t[B.skin] += (wear[B.skin] * 22)[:, None]; H = 1.0 if kind == 'btr70' else .5
        t[M['rubber']] *= (1 - .5 * B.line[M['rubber']])[:, None]
        a = np.clip(np.clip((H - h) / H, 0, 1) * (.40 + .18 * mid) + .05 * np.clip(big, 0, 1) + .14 * np.clip(B.nz, 0, 1) * np.clip(.6 + mid, 0, 1), 0, .55); a[M['glass'] | M['red'] | M['lamp']] = 0; t = t * (1 - a[..., None]) + soil * a[..., None]; print({q: int(v.sum()) for q, v in M.items()})
    A.save(B, name, t, 2048, .6); A.mesh_out(z, B.N, [(name, name)], name + '_NML', 130, 2000, folder='vehicles')


if ARGS[0] == 'prep': prep(*ARGS[1:4])
else: paint(*ARGS[1:3])
