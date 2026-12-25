"""Паливороздавальна колонка: apron/fuel_pump_red (свіжофарбована), apron/fuel_pump_old (іржава, без шланга в гнізді).

Основа: «3 fuel dispensers», Bansheeva, CC BY 4.0, https://sketchfab.com/3d-models/3-fuel-dispensers-0f33ac7f1d0b4e8ab6127cb50f7f5963
Зміни: взято дві колонки з трьох, зайві написи й зірочки прибрано, розмір зведено до 1,9 м, фарбу, бруд та іржу додано. Осі: x праворуч, y лице з циферблатом, z вгору.
Запуск: 1) blender -b --factory-startup --python make_fuel_pump.py -- mesh робоча_тека модель.glb   2) blender ... aircraft_bake.py -- робоча_тека/{new,old}/cfg.json
        3) python make_fuel_pump.py paint робоча_тека [тека виводу]"""
import json
import os
import sys

import numpy as np

KINDS = {'new': (-6.3, -3.2), 'old': (-1.6, 1.6)}
PART = {'numbersnew': 'dial', 'numbersold': 'dial', 'ground': 'ground', 'black_rezin': 'hose', 'redmetal': 'body', 'oldredmetal': 'body'}


def build(work, glb):
    import bpy
    from mathutils import Vector
    for v, (a, b) in KINDS.items():
        bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb)
        for o in [o for o in bpy.data.objects if o.type == 'MESH']:
            x = sum((o.matrix_world @ Vector(c)).x for c in o.bound_box) / 8
            if not a < x < b or o.data.materials[0].name in ('starlight', 'glass'): bpy.data.objects.remove(o)
        G = {}
        for o in bpy.data.objects:
            if o.type == 'MESH': m = o.data.materials[0].name; G.setdefault(PART.get(m, 'trim'), {}).setdefault(m, 0); G[PART.get(m, 'trim')][m] += len(o.data.polygons)
        d = os.path.join(work, v); os.makedirs(os.path.join(d, 'bake'), exist_ok=True); out = os.path.abspath(os.path.join(d, 'clean.glb')); bpy.ops.export_scene.gltf(filepath=out, export_format='GLB'); print('PUMP', v, G)
        T = dict(body=(3500, 1.), dial=(400, 2.), trim=(5000, .9), hose=(2200, .7), ground=(12, .35))
        json.dump(dict(glb=out, out=os.path.abspath(os.path.join(d, 'bake')), size=2048, turn=180, scale=.5, drop=[], clean={}, cage=.004, ray=.012, far=900, keep=.004, glass=[], parts=[[k, list(G[k])] + list(T[k]) for k in T if k in G]), open(os.path.join(d, 'cfg.json'), 'w'))


def paint(work):
    import sf_aircraft as A
    for v in KINDS:
        B = A.Baked(os.path.join(work, v)); B.skin[:] = False; b, c = B.base, B.cover; p = B.pos.reshape(-1, 3).astype(np.float32); n = lambda s, k: A.M.noise3(p, .002, s, k).reshape(B.z.shape)
        red = c & ((b[..., 0] > b[..., 1] * 1.6) & (b[..., 0] > 90) if v == 'new' else A.near(b, (89, 56, 48), 13)); L = (b.mean(2) / max(np.median(b.mean(2)[red]), 1))[..., None].clip(.6, 1.4); t = b.copy(); ground = c & (B.z < .078) & (B.ax.clip(0) < .76) & (np.abs(b[..., 0] - b[..., 2]) < 14) & (b.mean(2) > 60)
        low = np.clip(1 - (B.z - .08) / .35, 0, 1); N1, N2, N3 = n((.10, .10, .22), 3), n((.02, .02, .05), 5), n((.006, .006, .012), 8)
        if v == 'new':
            f = np.array((158, 34, 28)) * (1 + .05 * N1 + .025 * N2)[..., None]; t[red] = (f * L)[red]; chip = (low * .9 + .55 * N2 + .35 * N3 > 1.35) & red; t[chip] = (96, 58, 42); g = np.clip(low * .45 + .10 * N1, 0, .5) * (c & ~ground)
        else:
            f = np.array((132, 52, 42)) * (1 + .10 * N1 + .05 * N2)[..., None]; rust = np.clip((.55 * N1 + .5 * N2 + .3 * N3 + low * .9 - .55) * 2.2, 0, 1)[..., None]; r = np.array((98, 54, 30)) * (1 + .22 * N2 + .16 * N3)[..., None]; t[red] = ((f * (1 - rust) + r * rust) * L)[red]; g = np.clip(low * .5 + .12 * N1, 0, .55) * (c & ~ground)
        k = c & A.near(b, (64, 39, 39), 10) & (v == 'old'); t[k] = (np.array((176, 168, 150)) * (1 + .10 * N2 + .12 * N3)[..., None])[k]; t = t * (1 - g[..., None]) + np.array((112, 102, 86)) * g[..., None]; t[ground] = np.array((158, 154, 145)) * (1 + .05 * N1 + .05 * N2 + .05 * N3)[ground][:, None]
        name = 'fuel_pump_' + {'new': 'red', 'old': 'old'}[v]; A.save(B, name, t, 1024, .55); A.save_nml(B, name, 110, size=1024); z = dict(np.load(os.path.join(work, v, 'bake', 'mesh.npz'))); A.mesh_out(z, B.N, [(name, name)], name + '_NML', 60, 900, folder='apron')


if __name__ == '__main__':
    if '--' in sys.argv: a = sys.argv[sys.argv.index('--') + 1:]; build(*a[1:3])
    else: a = sys.argv[1:]; sys.argv = [sys.argv[0]] + a[2:]; paint(a[1])
