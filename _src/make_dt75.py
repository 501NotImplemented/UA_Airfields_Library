"""Бульдозер ДТ-75: vehicles/dt75_yellow, vehicles/dt75_red.

Основа: «DT 75», Stanz (arxwizard), CC BY 4.0, https://sketchfab.com/3d-models/dt-75-e75ef392a2244b169cfc1a9bf6d44bce
Зміни: сітку спрощено, шибки відокремлено, номер на дверях прибрано, червоне фарбування власне. Осі: x праворуч, y перед (відвал), z вгору; гусениці на z = 0.
Запуск: 1) blender -b --factory-startup --python make_dt75.py -- mesh робоча_тека модель.glb   2) blender ... aircraft_bake.py -- робоча_тека/cfg.json
        3) python make_dt75.py paint робоча_тека [тека виводу]"""
import json
import os
import sys

import numpy as np


def build(work, glb):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb); m = bpy.data.materials['cabin']; nt = m.node_tree; p = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'); n = p.inputs['Alpha'].links[0].from_node
    while n.type != 'TEX_IMAGE': n = next(i for i in n.inputs if i.is_linked).links[0].from_node
    w, h = n.image.size; a = np.empty(w * h * 4, np.float32); n.image.pixels.foreach_get(a); a = a.reshape(h, w, 4)[..., 3]; g = bpy.data.materials.new('glass'); g.use_nodes = True; W = np.random.default_rng(1).dirichlet((1, 1, 1), 40)
    for l in list(p.inputs['Alpha'].links): nt.links.remove(l)
    p.inputs['Alpha'].default_value = 1; k = 0
    for o in [o for o in bpy.data.objects if o.type == 'MESH' and o.data.materials[0] == m]:
        me = o.data; me.materials.append(g); uv = me.uv_layers[0].data
        for f in me.polygons:
            q = W @ np.array([uv[i].uv[:] for i in f.loop_indices][:3]) % 1      # плями бруду на склі непрозоріші, тому середнє по багатьох точках
            if a[(q[:, 1] * (h - 1)).astype(int), (q[:, 0] * (w - 1)).astype(int)].mean() < .96: f.material_index = 1; k += 1
        bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.separate(type='MATERIAL'); bpy.ops.object.mode_set(mode='OBJECT')
    print('DT75 шибок', k, 'прозорості', np.unique(a.round(1))); os.makedirs(os.path.join(work, 'bake'), exist_ok=True); out = os.path.abspath(os.path.join(work, 'clean.glb')); bpy.ops.export_scene.gltf(filepath=out, export_format='GLB')
    json.dump(dict(glb=out, out=os.path.abspath(os.path.join(work, 'bake')), size=4096, turn=180, scale=1., drop=[], clean={}, cage=.008, ray=.025, far=6000, keep=.02, glass=[['glass', 600]],
                   parts=[['cabin', ['cabin'], 6000, 1.1], ['dump', ['dump'], 1400, .9], ['frame', ['frame'], 21000, .8], ['track', ['track'], 21000, .75], ['engine', ['engine'], 5000, .8], ['hitch', ['hitch'], 5500, .8]]), open(os.path.join(work, 'cfg.json'), 'w'))


def paint(work):
    import cv2

    import sf_aircraft as A
    B = A.Baked(work); z = dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))); b, c = B.base, B.cover; B.skin[:] = False; mx, mn = b.max(2), b.min(2)
    num = c & (B.ax > .75) & (np.abs(B.nx) > .6) & (B.z > 1.15) & (B.z < 1.85) & (mn > 105) & (mx - mn < 60); num = cv2.dilate(num.astype(np.uint8), np.ones((13, 13))) > 0; num &= c; print('номер, пікселів', num.sum())
    rgb = b.copy(); paint_ = c & (b[..., 0] > b[..., 2] * 1.9) & (b[..., 1] > b[..., 2] * 1.35) & (b[..., 0] > 60); k = (paint_ & ~num).astype(np.float32); d = cv2.GaussianBlur(k, (0, 0), 14); rgb[num] = np.stack([cv2.GaussianBlur(b[..., i] * k, (0, 0), 14) / np.maximum(d, 1e-3) for i in range(3)], 2)[num]; paint_ |= num
    A.save_nml(B, 'dt75', 90); L = rgb.mean(2); ref = np.median(L[paint_]); print('фарба', np.median(rgb[paint_], 0))
    for v in ('yellow', 'red'):
        t = rgb.copy()
        if v == 'red': w = np.clip((rgb[..., 1] / np.maximum(rgb[..., 0], 1) - .50) / .12, 0, 1) * paint_ * (B.ax < 1.03) * (B.y < 2.3); t = rgb * (1 - w[..., None]) + np.array((120, 32, 24), np.float32) * (L / ref).clip(.3, 1.5)[..., None] * w[..., None]
        A.save(B, 'dt75_' + v, t, 2048, .5)
    z['near'][..., 2] -= (q := z['near'][..., 2].min()); z['far'][..., 2] -= q; z['glass'][..., 2] -= q; A.mesh_out(z, B.N, [('dt75_' + v,) * 2 for v in ('yellow', 'red')], 'dt75_NML', 110, 2000, folder='vehicles')


if __name__ == '__main__':
    if '--' in sys.argv: a = sys.argv[sys.argv.index('--') + 1:]; build(*a[1:3])
    else: a = sys.argv[1:]; sys.argv = [sys.argv[0]] + a[2:]; paint(a[1])
