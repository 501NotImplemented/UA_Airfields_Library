"""Етап Blender для Су-25 перед aircraft_bake.py: модель без текстур, колір лежить у вершинах, деталі - окремі об'єкти.
Прибирає зірки, номер, пілота, блоки НАР і копії деталей, решту зводить до матеріалів за кольором (skin_up, skin_low, glass, m_RRGGBB).
Запуск: blender -b --factory-startup --python prep_su25.py -- модель.glb вихід.glb"""
import sys

import bpy
import numpy as np

src, out = sys.argv[sys.argv.index('--') + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=src)
DROP_MAT = ('VIFS88-FACES', 'VIFS90-FACES', 'VIFS24-FACES', 'VIFS25-FACES', 'VIFS26-FACES', 'VIFS52-FACES')      # номер і білі поля зірок, зірки, пілот, блоки НАР
DROP = {'VIFS%s-FACES' % k for k in ('11', '64', '89', '90', '27', '51', '53', '334')}
seen, mats, n = set(), {}, 0


def lin(c): c = c / 255; return ((c + .055) / 1.055) ** 2.4 if c > .04045 else c / 12.92


def mat(c, a):
    key = 'glass' if a < 250 else 'skin_up' if c == (188, 188, 0) else 'skin_low' if c == (230, 247, 255) else 'm_%02x%02x%02x' % c
    if key not in mats:
        m = mats[key] = bpy.data.materials.new(key); m.use_nodes = True; p = next(q for q in m.node_tree.nodes if q.type == 'BSDF_PRINCIPLED'); rgb = {'skin_up': (128, 13, 128), 'skin_low': (13, 13, 128)}.get(key, c)
        p.inputs['Base Color'].default_value = [lin(v) for v in rgb] + [1]; p.inputs['Roughness'].default_value = .6; p.inputs['Metallic'].default_value = 0
    return mats[key]


for o in sorted((o for o in bpy.data.objects if o.type == 'MESH'), key=lambda o: o.name):
    me = o.data; co = np.array([o.matrix_world @ v.co for v in me.vertices]); k = (len(co),) + tuple(co.min(0).round(3)) + tuple(co.max(0).round(3)); base = o.name.split('.')[0]
    if k in seen or base in DROP or me.materials[0].name.split('.')[0] in DROP_MAT: bpy.data.objects.remove(o); n += 1; continue
    seen.add(k); ca = me.color_attributes[0]; a = np.zeros(len(ca.data) * 4); ca.data.foreach_get('color_srgb', a); a = (a.reshape(-1, 4) * 255).round().astype(int); idx = {}; me.materials.clear()
    for p in me.polygons:
        i = p.loop_indices[0] if ca.domain == 'CORNER' else p.vertices[0]; c = tuple(int(v) for v in a[i]); m = mat(c[:3], c[3])
        if m.name not in idx: idx[m.name] = len(idx); me.materials.append(m)
        p.material_index = idx[m.name]
    me.color_attributes.remove(ca)
bpy.ops.object.select_all(action='DESELECT')
for o in [o for o in bpy.data.objects if o.type == 'MESH' and len(o.data.materials) > 1]:                  # aircraft_bake бере один матеріал на об'єкт
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.separate(type='MATERIAL'); bpy.ops.object.mode_set(mode='OBJECT'); bpy.ops.object.select_all(action='DESELECT')
for o in [o for o in bpy.data.objects if o.type == 'MESH' and len(o.data.materials) > 1]:
    if o.data.polygons: m = o.data.materials[o.data.polygons[0].material_index]; o.data.materials.clear(); o.data.materials.append(m)
import bmesh
flip = 0
for o in [o for o in bpy.data.objects if o.type == 'MESH' and o.data.polygons and o.data.materials[0].name != 'glass']:      # трубки ПВД й антени в джерелі вивернуті навиворіт: замкнені оболонки з від'ємним об'ємом перевертаємо
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5); done = set()
    for f0 in list(bm.faces):
        if f0 in done: continue
        isl, st = [], [f0]; done.add(f0)
        while st:
            f = st.pop(); isl.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g not in done: done.add(g); st.append(g)
        c = sum((v.co for f in isl for v in f.verts), isl[0].verts[0].co * 0) / sum(len(f.verts) for f in isl); vol = sum((f.calc_center_median() - c).dot(f.normal) * f.calc_area() for f in isl); op = sum(len(e.link_faces) == 1 for f in isl for e in f.edges) / sum(len(f.edges) for f in isl); P = [v.co for f in isl for v in f.verts]; size = sorted(max(q[i] for q in P) - min(q[i] for q in P) for i in range(3))[1]
        if vol < 0 and op < .2 and (size < .4 or (max((q - c).length for q in P) < 1.2 and not o.data.materials[isl[0].material_index].name.startswith('skin'))): bmesh.ops.reverse_faces(bm, faces=isl); flip += 1
    if o.data.has_custom_normals: bpy.context.view_layer.objects.active = o; bpy.ops.mesh.customdata_custom_splitnormals_clear()
    bm.to_mesh(o.data); bm.free()
print('PREP вивернутих оболонок', flip)
tri = {}
for o in bpy.data.objects:
    if o.type == 'MESH': tri[o.data.materials[0].name] = tri.get(o.data.materials[0].name, 0) + len(o.data.polygons)
bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_vertex_color='NONE'); print('PREP прибрано', n, 'матеріали', tri)
