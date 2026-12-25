"""УАЗ-469 з брезентовим тентом: vehicles/uaz469_green (хакі), uaz469_grey (цивільний сіро-блакитний).

Основа: «UAZ 469 1973 (Classic)» автора zhe_kan, CC BY 4.0, https://sketchfab.com/3d-models/uaz-469-1973-classic-027fa204ce25452fac61a93ccfb8f1f8
Зміни: без номерних знаків і емблеми; спрощено (шини з 98 тис. трикутників), текстури перепечено в один атлас, нові кольори; масштаб 0,97 (у джерела колісна база 2,49 м проти 2,38).
Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_uaz469.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_uaz469.py paint робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import numpy as np

import sf_aircraft as A

PAINT = {'green': ((66, 76, 46), (62, 70, 44), (66, 68, 48)), 'grey': ((128, 146, 152), (186, 188, 182), (46, 48, 46))}      # кузов, диски, тент


def prep(work, glb):
    f = A.images(glb, work); a = A.arr(f[0]); rr, ok = A.relief(a, [np.median(a[(a[..., 0] > a[..., 2] + 60)], 0), np.median(a[(a[..., 0] < a[..., 2] + 20) & (a.mean(2) > 90)], 0)], [], 100)
    skin = A.write(rr, os.path.join(work, 'skin.png')); print('кузов', ok.mean().round(3))
    A.config(work, glb, {'Paint_body': skin}, ['Object_63', 'Object_73', 'Object_74'], turn=180, scale=.97, glass=[['Windows', 117]], far=4500, far_skin=.4,
             parts=[['skin', ['Paint_body', 'Roof', 'Paint_body.001', 'Paint_body_2'], 14000, 1], ['trim', ['Pain_bump', 'Chrome', 'Plastic', 'Mirror', 'Light', 'Radiator'], 7000, .7], ['wheels', ['Tire', 'material'], 9000, .6],
                    ['cabin', ['Blackback', 'Interior', 'Interior_2', 'Interior_3', 'Interior_4'], 8000, .5]])


def colours(B, v):
    body, rim, tent = (np.array(c, np.float32) for c in PAINT[v]); b = B.base; z = B.z; rgb = B.skin_rgb(np.broadcast_to(body, b.shape), 1.0, .03)
    frame = B.cover & ~B.skin & (A.near(b, (147, 149, 159)) | A.near(b, (25, 38, 25), 9)); rgb[frame] = body * .97                # рамки вікон і внутрішні панелі дверей
    wheel = np.minimum(np.hypot(B.y - WHEELS[0], z - .39), np.hypot(B.y - WHEELS[1], z - .39)) < .30; spare = (B.y < -1.95) & (np.hypot(B.x - SPARE[0], z - SPARE[1]) < .28)
    disc = B.cover & ~B.skin & A.near(b, (139, 139, 139), 8) & (wheel | spare); rgb[disc] = rim
    cloth = B.cover & ~B.skin & TENT(B); rgb[cloth] = tent * (b[cloth].mean(1) / np.median(b[cloth].mean(1))).clip(.6, 1.5)[:, None]
    bump = B.cover & ~B.skin & (b[..., 0] > b[..., 2] + 70) & (b[..., 0] > b[..., 1] + 60) & (B.y > 1.5) & (B.z < .71); rgb[bump] = (46, 48, 44); lamp = B.cover & ~B.skin & A.near(b, (172, 172, 172), 14) & (B.y < -1.5) & (B.z < 1.0); rgb[lamp] = body * .95
    n = A.M.noise3(B.pos.reshape(-1, 3).astype(np.float32), .01, (.3, .3, .2), 3).reshape(z.shape); g = np.clip((.80 - z) * 1.1, 0, .55) * np.clip(.8 + .5 * n, .3, 1.4) * B.cover; g = np.clip(g, 0, .6)[..., None] * .55
    return rgb * (1 - g) + np.array((112, 102, 84)) * g


WHEELS, SPARE = (1.25, -1.15), (-.13, 1.10)
TENT = lambda B: (B.z > 1.18) & (B.y < .42) & ~((B.y < -1.80) & (np.hypot(B.x - SPARE[0], B.z - SPARE[1]) < .43)) & A.near(B.base, (49, 46, 41), 14) & ~A.near(B.base, (63, 63, 63), 4)


def paint(work):
    B = A.Baked(work); c = B.base; steel = B.cover & ~B.skin & A.near(c, (231, 231, 231), 10) & (B.mr[..., 0] > 120); A.save_nml(B, 'uaz469', 120, steel=steel)
    for v in PAINT: A.save(B, 'uaz469_' + v, colours(B, v))
    z = A.level(dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))), 0.); A.mesh_out(z, B.N, [('uaz469_' + v,) * 2 for v in PAINT], 'uaz469_NML', 160, 1800, folder='vehicles')


if __name__ == '__main__': prep(*ARGS[1:3]) if ARGS[0] == 'prep' else paint(ARGS[1])
