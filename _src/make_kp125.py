"""Польова кухня КП-125 на причепі: field_camp/kitchen_kp125.

Основа: «Field Kitchen KP-125» автора pierogue, CC BY 4.0, https://sketchfab.com/3d-models/field-kitchen-kp-125-04324df07cd542af9b57109d0d26b9e7
Зміни: масштаб за шириною 2,02 м, спрощено, текстури перепечено в один атлас 2048, приглушено зелений, додано дорожній пил.
Осі: x праворуч, y дишло, z вгору; колеса на z = 0.
Запуск: 1) python make_kp125.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_kp125.py paint робоча_тека [тека виводу]"""
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import numpy as np

import sf_aircraft as A


def prep(work, glb): A.config(work, glb, {}, [], scale=.378, glass=[], far=3000, parts=[['body', ['material'], 15000, 1]])


def paint(work):
    B = A.Baked(work); rgb = B.base.copy(); g = B.cover & (rgb[..., 1] > rgb[..., 0] * 1.12) & (rgb[..., 1] > rgb[..., 2] * 1.05); rgb[g] = rgb[g] * .62 + rgb[g].mean(1, keepdims=True) * np.array((.52, .52, .37))
    n = A.M.noise3(B.pos.reshape(-1, 3).astype(np.float32), .01, (.25, .25, .18), 5).reshape(B.z.shape); a = (np.clip((.9 - B.z) * .9, 0, .5) * np.clip(.8 + .5 * n, .3, 1.4) + .10 * np.clip(B.nz, 0, 1)) * B.cover * .7; rgb = rgb * (1 - a[..., None]) + np.array((124, 112, 92)) * a[..., None]
    A.save(B, 'kp125', rgb); A.save_nml(B, 'kp125', 70); z = A.level(np.load(os.path.join(work, 'bake', 'mesh.npz')), 0.); A.mesh_out(z, B.N, [('kitchen_kp125', 'kp125')], 'kp125_NML', 130, 1200, folder='field_camp')


if __name__ == '__main__': prep(*ARGS[1:3]) if ARGS[0] == 'prep' else paint(ARGS[1])
