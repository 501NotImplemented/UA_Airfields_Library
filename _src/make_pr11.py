"""Транспортно-заряджальна машина ПР-11 комплексу С-75 (тягач ЗІЛ-157 з напівпричепом): vehicles/pr11_loaded_khaki (з ракетою), pr11_empty_khaki.

Основа: «ZIL157 trailer TZM-PR11», Labus (JLabus), CC BY 4.0, https://sketchfab.com/3d-models/zil157-trailer-tzm-pr11-11-86157bc2a31d4689976516fbd8064ab0
Зміни: масштаб за базою тягача 4,23 м, сітку спрощено, текстури перепечено в один атлас, нові кольори, темне скло, варіант без ракети. Осі: x праворуч, y перед, z вгору; колеса на z = 0.
Запуск: 1) python make_pr11.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_pr11.py paint робоча_тека [тека виводу]
Після генератора: baked_glass.py (справжнє скло й салон), потім headlamps.py."""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import numpy as np

import sf_aircraft as A

K = 1.87; Y = lambda y: -(y - 1.792) * K; Z = lambda z: (z + .0357) * K      # координати джерела -> метри моделі


def prep(work, glb):
    f = A.images(glb, work); r = {}
    for m, i, c, rocket, tol in (('Material', 6, (98, 93, 64), [], 46), ('Material.007', 0, (98, 98, 60), [(92, 99, 106)], 40), ('Material.006', 9, (98, 98, 60), [], 34)):
        a = A.arr(f[i]); s, ok = A.relief(a, [c], rocket, tol, 7)
        if not rocket: md = A.cv2.medianBlur(a.astype(np.uint8), 5).astype(int); grey = md[..., 0] - md[..., 2] < 13; s[grey] = a[grey]; ok &= ~grey
        print(m, 'фарба', ok.mean().round(3)); r[m] = A.write(s, os.path.join(work, 'skin%d.png' % i))
    A.config(work, glb, r, [], turn=180, scale=K, cage=.01, ray=.03, far=6000, glass=[], parts=[['cab', ['Material', 'Material.006'], 13000, 1.1], ['trailer', ['Material.007'], 24000, 1], ['chassis', ['Material.001'], 22000, .75]])


def settle(z):
    """у джерелі колеса напівпричепа висять на 14 см над землею: опускаємо його обертанням навколо сідла"""
    n = z['near']; _, i = np.unique((n[..., :3].reshape(-1, 3) * 2000).round().astype(int), axis=0, return_inverse=True); i = i.reshape(-1, 3); r = np.arange(i.max() + 1)
    while True:      # зв'язні деталі: найменший номер вершини розходиться по трикутниках
        m = r[i].min(1); q = r.copy(); np.minimum.at(q, i.ravel(), m.repeat(3)); q = q[q]
        if (q == r).all(): break
        r = q
    lo, hi = np.full((len(r), 3), 1e9), np.full((len(r), 3), -1e9); k = r[i[:, 0]]; np.minimum.at(lo, k, n[..., :3].min(1)); np.maximum.at(hi, k, n[..., :3].max(1))
    trailer = ((lo[:, 1] < .4) | (lo[:, 2] > 1.33) & (hi[:, 1] < 1.85))[k]; c, f = n[..., :3].mean(1), z['far'][..., :3].mean(1); print('деталей', len(np.unique(k)), 'трикутників напівпричепа', trailer.sum())      # напівпричіп - усе, що заходить за сідло, і баки над рамою
    tf = np.concatenate([trailer[((q[:, None] - c[None]) ** 2).sum(-1).argmin(1)] for q in np.array_split(f, 40)]); p = np.array((0, 1.3, 1.3)); v = n[trailer][..., :3].reshape(-1, 3); w = v[v[:, 1] < -4]; t = 0.
    print('напівпричіп', v.min(0).round(2), v.max(0).round(2))
    for _ in range(6): R = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]); q = (w - p) @ R.T + p; k = q[:, 2].argmin(); t += q[k, 2] / (p[1] - q[k, 1])
    for a, m in ((n, trailer), (z['far'], tf)): a[m, :, :3] = (a[m][..., :3] - p) @ R.T + p; a[m, :, 3:6] = a[m][..., 3:6] @ R.T
    w = n[~trailer][..., :3].reshape(-1, 3); print('тягач: передні', w[w[:, 1] > 3.5][:, 2].min().round(3), 'задні', w[w[:, 1] < 3.2][:, 2].min().round(3)); print('нахил, градусів', np.degrees(t).round(2), 'низ', n[trailer][..., 2].min().round(3)); return z


def paint(work):
    B = A.Baked(work); z = settle({k: v.copy() for k, v in np.load(os.path.join(work, 'bake', 'mesh.npz')).items()}); r, g, b = (B.base[..., i] for i in range(3)); low = A.cv2.morphologyEx(B.low.astype(np.uint8), A.cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    pane = B.cover & ~B.skin & (np.abs(r - b) < 14) & (r > 55) & (r < 125) & (B.z > Z(.93)) & (B.y > Y(-.42)) & (B.ax < .95); B.mr[pane] = (0, 22, 0)
    N3 = lambda s, k: A.M.noise3(B.pos.reshape(-1, 3).astype(np.float32), .004, s, k).reshape(B.z.shape); n = N3((.3, .3, .2), 3); dust = np.clip(np.clip((1.25 - B.z) * .6, 0, .5) * np.clip(.8 + .5 * n, .3, 1.4) * B.cover, 0, .42)[..., None] * .6
    q = np.hypot(B.y + 5.58, B.z - .573); tyre = B.cover & (q > .295) & (q < .46) & (B.ax > .8) & (B.ax < 1.12)
    A.save_nml(B, 'pr11', np.where(low, 95, 75)); rgb = B.skin_rgb(np.where(low[..., None], np.array((142, 148, 150), np.float32), np.array((76, 80, 53), np.float32)), 1., .05); rgb[pane] = (46, 54, 58); rim = B.cover & (q <= .295) & (B.ax > .8) & (B.ax < 1.12); rgb[rim] = np.array((76, 80, 53)) * np.clip(B.d[rim], .85, 1.1)[:, None]; rgb[tyre] = np.array((58, 57, 55)) * np.clip(B.d[tyre], .9, 1.08)[:, None]; A.save(B, 'pr11_khaki', rgb * (1 - dust) + np.array((112, 102, 84)) * dust)
    e = dict(z)
    for k in ('near', 'far'):      # ракета - друга фарба: трикутники, середина яких на ній
        q = z[k]; hit = np.zeros(len(q), int)
        for w in ((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)): uv = np.einsum('i,ijk->jk', np.array(w) / sum(w), q[..., 6:8].transpose(1, 0, 2)); hit += B.low[((1 - uv[:, 1]) * B.N).astype(int).clip(0, B.N - 1), (uv[:, 0] * B.N).astype(int).clip(0, B.N - 1)]
        rocket = (hit > 1) & (q[..., 2].mean(1) > 1.05); e[k] = q[~rocket]; p = q[rocket][..., :3]; print('ракета', k, rocket.sum(), p.min((0, 1)).round(2), p.max((0, 1)).round(2))
    A.mesh_out(z, B.N, [('pr11_loaded_khaki', 'pr11_khaki')], 'pr11_NML', 170, 2500, folder='vehicles'); A.mesh_out(e, B.N, [('pr11_empty_khaki', 'pr11_khaki')], 'pr11_NML', 170, 2500, folder='vehicles')


if __name__ == '__main__': (prep if ARGS[0] == 'prep' else paint)(*ARGS[1:3 if ARGS[0] == 'prep' else 2])
