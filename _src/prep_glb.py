"""Етап Blender перед aircraft_bake.py: підміняє текстури кольору на очищені й прибирає зайві об'єкти GLB.
Запуск: blender -b --factory-startup --python prep_glb.py -- робоча_тека/prep.json   (файл пише sf_aircraft.config)"""
import json
import sys

import bpy

C = json.load(open(sys.argv[sys.argv.index('--') + 1], encoding='utf-8'))
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=C['glb'])
for k, c in C.get('colour', {}).items():      # матеріал стає рівним кольором [r, g, b, шорсткість]: за ним фарба впізнає деталь
    nt = bpy.data.materials[k].node_tree; p = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    for s, v in (('Base Color', [((q / 255 + .055) / 1.055) ** 2.4 if q > 10 else q / 255 / 12.92 for q in c[:3]] + [1]), ('Roughness', c[3]), ('Metallic', 0)):
        for l in list(p.inputs[s].links): nt.links.remove(l)
        p.inputs[s].default_value = v
for m in bpy.data.materials:
    f = C['replace'].get(m.name)
    for n in (m.node_tree.nodes if f and m.node_tree else ()):
        if n.type == 'TEX_IMAGE' and any(l.to_socket.name in ('Base Color', 'A', 'B') for l in n.outputs['Color'].links): n.image = bpy.data.images.load(f); n.image.colorspace_settings.name = 'sRGB'; print('PREP текстура', m.name)
for o in [o for o in bpy.data.objects if o.name in C['drop']]: bpy.data.objects.remove(o)
for k, f in C.get('split', {}).items():      # грані з фарбою рельєфу (див. sf_aircraft) дістають окремий матеріал <назва>_skin: обшивку й салон спрощуємо нарізно
    import numpy as np
    im = bpy.data.images.load(f); w, h = im.size; a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(h, w, 4); a = (a[..., 2] > .1) & (a[..., 1] < a[..., 2] * .3); m = bpy.data.materials[k]; g = m.copy(); g.name = k + '_skin'; n = 0
    for o in [o for o in bpy.data.objects if o.type == 'MESH' and o.data.materials and o.data.materials[0] == m]:
        me = o.data; uv = me.uv_layers[0].data; me.materials.append(g)
        for p in me.polygons:
            u = np.mean([uv[i].uv for i in p.loop_indices], 0) % 1
            if a[int(u[1] * (h - 1)), int(u[0] * (w - 1))]: p.material_index = 1; n += 1
        if len({p.material_index for p in me.polygons}) > 1: bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.separate(type='MATERIAL'); bpy.ops.object.mode_set(mode='OBJECT')
        elif me.polygons and me.polygons[0].material_index: me.materials.pop(index=0)
    print('PREP обшивка', k, n)
bpy.ops.export_scene.gltf(filepath=C['out'], export_format='GLB'); print('PREP', C['out'])
