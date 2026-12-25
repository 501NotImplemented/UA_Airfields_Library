"""Етап Blender перед aircraft_bake.py для МіГ-23МЛД: без ракет, приціла й зайвої пластини під крилом; чисті текстури; круглі колеса, бак і сопло.
Запуск: blender -b --factory-startup --python prep_mig23.py -- робоча_тека модель.glb   (після make_mig23.py prep; пише mig23_clean.glb і cfg.json)"""
import json
import math
import os
import sys

import bmesh
import bpy

WORK, GLB = sys.argv[sys.argv.index('--') + 1:][:2]; WORK = os.path.abspath(WORK); os.makedirs(os.path.join(WORK, 'bake'), exist_ok=True)
DROP = ('r24_r24', 'r025_r24', 'OBJ0277'); SKIN = ['fuzcamo', '003fuzcamo1.pa', '00Bnosser.paa', '00Cnosser1.paa', '00Enosser3.paa', '009nosser.paa']
METAL = ['material', 'nab_0', '005bl_co.paa', '00Anos1_co.paa', '016rub_co.paa', 'chrom', '010panel_co.pa', '017sini.paa', '013rub_co.paa']; GLASS = ['glass', '01Dsu25_glass']; GONE = ['018set.paa', 'material_43']
ROUND = ('OBJ0109', 'OBJ0131', 'OBJ0041', 'OBJ0204', 'soplo')                                         # колеса, бак, сопло
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=GLB)
for m in bpy.data.materials:
    for n in (m.node_tree.nodes if m.node_tree else ()):
        if n.type == 'TEX_IMAGE' and n.image:
            for i, names in ((0, ('fuzcamo', '003fuzcamo1.pa')), (2, ('material', 'nab_0', '009nab.tga'))):
                if m.name in names and any(l.to_socket.name == 'Base Color' for l in n.outputs['Color'].links): n.image = bpy.data.images.load(os.path.join(WORK, 'skin%d.png' % i)); print('PREP текстура', m.name, i)
used = set()
for o in [o for o in bpy.data.objects if o.type == 'MESH']:
    mat = o.data.materials[0].name
    if o.name.startswith(DROP) or mat in GONE: bpy.data.objects.remove(o); continue
    used.add(mat)
    if not o.name.startswith(ROUND): continue
    me = o.data; bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=me_d if (me_d := max(o.dimensions) / max(o.scale) * 1e-5) else 1e-5)
    a = [max(abs(v.co[i]) for v in bm.verts) for i in range(3)]; lo = [min(v.co[i] for v in bm.verts) for i in range(3)]; hi = [max(v.co[i] for v in bm.verts) for i in range(3)]
    cr = bm.edges.layers.float.get('crease_edge') or bm.edges.layers.float.new('crease_edge')
    for e in bm.edges: e[cr] = 1 if len(e.link_faces) != 2 or e.calc_face_angle(0) > math.radians(40) else 0
    bm.to_mesh(me); n0 = len(me.polygons); bm.free()
    if me.has_custom_normals: bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.mesh.customdata_custom_splitnormals_clear()
    bpy.context.view_layer.objects.active = o; s = o.modifiers.new('s', 'SUBSURF'); s.levels = s.render_levels = 1; s.boundary_smooth = 'PRESERVE_CORNERS'; bpy.ops.object.modifier_apply(modifier='s')
    P = [v.co for v in me.vertices]; l2 = [min(p[i] for p in P) for i in range(3)]; h2 = [max(p[i] for p in P) for i in range(3)]              # підрозділ стягує обрис: повертаємо габарити
    for v in me.vertices:
        for i in range(3): v.co[i] = lo[i] + (v.co[i] - l2[i]) * (hi[i] - lo[i]) / max(h2[i] - l2[i], 1e-9)
    print('PREP кругліше', o.name, n0, '->', len(me.polygons))
out = os.path.join(WORK, 'mig23_clean.glb'); bpy.ops.export_scene.gltf(filepath=out, export_format='GLB')
CAB = sorted(used - set(SKIN + METAL + GLASS)); pick = lambda L: [m for m in L if m in used]
json.dump(dict(glb=out, out=os.path.join(WORK, 'bake'), size=4096, turn=180, scale=3.81, drop=[], glass=[[m, 500] for m in pick(GLASS)], clean={}, cage=.02, ray=.05,
               parts=[['skin', pick(SKIN), 14000, 1], ['metal', pick(METAL), 24000, .85], ['cabin', CAB, 8000, .55]], far=9000, save=1), open(os.path.join(WORK, 'cfg.json'), 'w')); print('PREP кабіна', CAB)
