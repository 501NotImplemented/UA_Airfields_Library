"""Трактор МТЗ-80 з великою кабіною: vehicles/mtz80_blue, mtz80_red.

Основа: «MTZ-80 (Belarus)» автора Stanz (arxwizard), CC BY 4.0, https://sketchfab.com/3d-models/mtz-80-belarus-1d91100976d6454d940c0b006b563364
Зміни: спрощено (колеса з 133 тис. трикутників), текстури перепечено в один атлас, друге фарбування.
Осі: x праворуч, y ніс, z вгору; колеса на z = 0.
Запуск: 1) python make_mtz80.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_mtz80.py paint робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import numpy as np

import sf_aircraft as A

TURN, SCALE = 270, 1.


def prep(work, glb):
    A.config(work, glb, {}, [], turn=TURN, scale=SCALE, glass=[['Glass', 42]], far=5000, cage=.015, ray=.04,
             parts=[['skin', ['Body'], 13000, 1], ['trim', ['Frame', 'Engine'], 13000, .7], ['wheels', ['Wheel'], 12000, .8]])


def colours(B, v):
    """синя фарба джерела лишається або стає червоною: відтінок міняється, потертості й іржа ні"""
    c = B.base.copy(); rim = B.cover & (np.abs(B.x) > .45) & (np.hypot(B.y + 1.03, B.z - .78) < .58) & (c[..., 0] - c[..., 2] > 28) & (c[..., 0] > 80); c[rim] = c[rim].mean(1, keepdims=True) * np.array((1.05, 1.42, 1.56))      # у джерела диски різного кольору
    blue = np.clip((c[..., 2] - c[..., 0] - 4) / 22, 0, 1)[..., None] * B.cover[..., None]; L = c.mean(2, keepdims=True) / 150
    t = np.array((150, 36, 28) if v == 'red' else (58, 116, 160), np.float32); k = np.clip(L, .25, 1.35); n = t * k + np.clip(L - 1.15, 0, 1) * 60; out = c * (1 - blue) + n * blue
    for x, y, z, d in LAMPS:                                                                 # чорний корпус, світле скло
        r = np.hypot(np.abs(B.x) - x, B.z - z); on = B.cover & (r < .095) & (np.abs(B.y - y) < .095); out[on] = (44, 44, 43); lens = on & (B.ny * d > .12) & (r < .078); out[lens] = (np.array((196, 202, 200)) * np.clip(.80 + .25 * np.cos(B.x[lens] * 420), .6, 1.05)[:, None])
    return out


LAMPS = ((.58, 1.478, 1.357, 1), (.74, -1.448, 1.862, -1))


def paint(work):
    B = A.Baked(work); A.save_nml(B, 'mtz80', other=.6)
    for v in ('blue', 'red'): A.save(B, 'mtz80_' + v, colours(B, v))
    z = A.level(dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))), 0.); A.mesh_out(z, B.N, [('mtz80_' + v,) * 2 for v in ('blue', 'red')], 'mtz80_NML', 160, 1800, folder='vehicles')


if __name__ == '__main__': prep(*ARGS[1:3]) if ARGS[0] == 'prep' else paint(ARGS[1])
