"""Етап Blender для літаків із Sketchfab: спрощує важку модель GLB і перепікає її текстури в один атлас.
Запуск: blender -b --factory-startup --python aircraft_bake.py -- налаштування.json
Налаштування (приклад у make_mig29.py): glb, out, size, turn (поворот навколо z, градуси), scale, drop [початки назв], glass [матеріали],
  clean {матеріал: [колір, метал-шорсткість]}, parts [[назва, [матеріали], трикутників, щільність UV]], far (трикутників дальнього LOD).
Вихід у out: base.png, mr.png (R метал, G шорсткість), nrm.png, ao.png, pos.npy, nor.npy (метри, осі генераторів) і mesh.npz.
Модель стає носом на +y, центр на x = 0, колеса на z = 0."""
import json
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

C = json.load(open(sys.argv[sys.argv.index('--') + 1], encoding='utf-8')); OUT = C['out']; N = C['size']; T0 = time.time()
def log(*a): print('BAKE', round(time.time() - T0), *a, flush=True)


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=C['glb'])
sc = bpy.context.scene; sc.render.engine = 'CYCLES'
pr = bpy.context.preferences.addons['cycles'].preferences
for t in ('OPTIX', 'CUDA', 'HIP'):
    try: pr.compute_device_type = t
    except TypeError: continue
    pr.get_devices()
    if any(d.type == t for d in pr.devices):
        for d in pr.devices: d.use = d.type == t
        sc.cycles.device = 'GPU'; break


def only(objs, active):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = active


# ---------------------------------------------------------------- оригінал: по об'єкту на матеріал, у метрах, носом на +y
src = {}
for o in [o for o in bpy.data.objects if o.type == 'MESH']:
    if any(o.name.startswith(p) for p in C['drop']) or not o.data.polygons: continue
    me = o.data.copy(); me.transform(o.matrix_world); h = bpy.data.objects.new('H', me); sc.collection.objects.link(h); src.setdefault(me.materials[0].name, []).append(h)
for o in [o for o in bpy.data.objects if o.name[0] != 'H' or o.type != 'MESH']: bpy.data.objects.remove(o)
for k, v in src.items():
    only(v, v[0])
    if len(v) > 1: bpy.ops.object.join()
    src[k] = v[0]; v[0].name = 'H_' + k
allv = np.concatenate([np.array([v.co for v in o.data.vertices]) for o in src.values()])
M = Matrix.Rotation(math.radians(C['turn']), 4, 'Z') @ Matrix.Scale(C['scale'], 4); allv = (np.array(M.to_3x3()) @ allv.T).T; lo, hi = allv.min(0), allv.max(0)
M = Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])) @ M
for o in src.values(): o.data.transform(M); o.data.update()
log('розміри', (hi - lo).round(2), {k: len(o.data.polygons) for k, o in src.items()})

for m, (b, r) in C['clean'].items():                                                      # текстури без знаків
    nt = bpy.data.materials[m].node_tree; p = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    def img(s):
        n = s.links[0].from_node
        while n.type != 'TEX_IMAGE': n = next(i for i in n.inputs if i.is_linked).links[0].from_node
        return n
    for sock, f, cs in (('Base Color', b, 'sRGB'), ('Roughness', r, 'Non-Color')):
        n = img(p.inputs[sock]); n.image = bpy.data.images.load(f); n.image.colorspace_settings.name = cs


# ---------------------------------------------------------------- спрощення
def decimate(o, target):
    n = len(o.data.polygons)
    if n <= target: return
    only([o], o); d = o.modifiers.new('d', 'DECIMATE'); d.ratio = target / n; d.use_collapse_triangulate = True; bpy.ops.object.modifier_apply(modifier='d')


low = []
for name, mats, tris, dens in C['parts']:
    hs = [src[m] for m in mats]; L = []
    for h in hs:
        l = h.copy(); l.data = h.data.copy(); sc.collection.objects.link(l); L.append(l)
    only(L, L[0])
    if len(L) > 1: bpy.ops.object.join()
    l = L[0]; l.name = 'L_' + name; bm = bmesh.new(); bm.from_mesh(l.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-5); bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-5); bmesh.ops.triangulate(bm, faces=bm.faces); bm.to_mesh(l.data); bm.free()
    if l.data.has_custom_normals: only([l], l); bpy.ops.mesh.customdata_custom_splitnormals_clear()
    decimate(l, max(tris * 4, 3000)); low.append((name, hs, l, tris, dens))
log('перше спрощення', sum(len(l[2].data.polygons) for l in low))

# грані, яких не видно ззовні (скло не враховуємо), геть: AO у 4 точках кожної грані, трохи піднятих над нею
def visible(objs):
    q = []
    for l in objs:
        me = l.data; n = len(me.polygons); v = np.zeros(n * 3, int); me.polygons.foreach_get('vertices', v); co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get('co', co); q.append(co.reshape(-1, 3)[v].reshape(-1, 3, 3))
    t = np.concatenate(q); c = t.mean(1, keepdims=True); n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    p = np.concatenate([c + (t - c) * .8, c], 1) + n[:, None] * .002; F = len(t); me = bpy.data.meshes.new('vis'); k = np.arange(F)[:, None] * 4
    me.from_pydata(p.reshape(-1, 3), [], np.concatenate([k + [[0, 1, 3]], k + [[1, 2, 3]], k + [[2, 0, 3]]]).tolist()); o = bpy.data.objects.new('vis', me); sc.collection.objects.link(o); me.materials.append(bpy.data.materials.new('vis'))
    at = me.color_attributes.new('AO', 'FLOAT_COLOR', 'POINT'); me.color_attributes.active_color = at
    for h in bpy.data.objects: h.hide_render = h not in objs and h != o
    w = bpy.data.worlds.new('v'); sc.world = w; w.light_settings.distance = 100; sc.cycles.samples = 400; only([o], o); bpy.ops.object.bake(type='AO', target='VERTEX_COLORS')
    r = np.zeros(F * 16); me.color_attributes['AO'].data.foreach_get('color', r); bpy.data.objects.remove(o); r = r.reshape(F, 4, 4)[..., 0].max(1); out = []; i = 0
    for x in q: out.append(r[i:i + len(x)]); i += len(x)
    return out


for (name, _, l, tris, _), r in zip(low, visible([l[2] for l in low])):
    bm = bmesh.new(); bm.from_mesh(l.data); bm.faces.ensure_lookup_table(); dead = [f for f, v in zip(list(bm.faces), r) if name not in C.get('nocull', []) and v < .006 and f.calc_area() < C.get('keep', 1e9) and not ((m := max(e.calc_length() for e in f.edges)) > .25 and f.calc_area() * 2 / m < .15)]      # довгі вузькі грані лишаємо: промінь тоне в сусідній, і в борту була б щілина
    a = len(bm.faces); bmesh.ops.delete(bm, geom=dead, context='FACES'); bm.to_mesh(l.data); bm.free(); b = len(l.data.polygons); decimate(l, tris); log(name, a, '->', b, '->', len(l.data.polygons))
for o in bpy.data.objects: o.hide_render = False

# ---------------------------------------------------------------- один меш, нова розгортка
for i, (name, _, l, _, _) in enumerate(low):
    l.data.materials.clear(); m = bpy.data.materials.new('P%02d' % i); m.use_nodes = True; l.data.materials.append(m)
    for p in l.data.polygons: p.material_index = 0
    while l.data.uv_layers: l.data.uv_layers.remove(l.data.uv_layers[0])
    l.data.uv_layers.new(name='UV')
L = [l[2] for l in low]; only(L, L[0]); bpy.ops.object.join(); J = L[0]; J.name = 'LOW'
only([J], J); bpy.ops.object.shade_smooth_by_angle(angle=math.radians(38))
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0, area_weight=.3, correct_aspect=True, scale_to_bounds=False); bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.average_islands_scale(); bpy.ops.object.mode_set(mode='OBJECT')
uv = J.data.uv_layers[0].data; dens = [l[4] for l in low]
for p in J.data.polygons:
    for i in p.loop_indices: uv[i].uv *= dens[p.material_index]
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT')
bpy.ops.uv.pack_islands(rotate=True, rotate_method='ANY', scale=True, margin_method='FRACTION', margin=2.0 / N, shape_method='CONCAVE'); bpy.ops.object.mode_set(mode='OBJECT'); uv = J.data.uv_layers[0].data
q = np.zeros(len(uv) * 2); uv.foreach_get('uv', q); q = q.reshape(-1, 2); K = 1 - 64 / N; q = q * K; uv.foreach_set('uv', q.ravel())   # смуга 64 px угорі й праворуч під кольори скла
area3 = sum(p.area for p in J.data.polygons); t = q.reshape(-1, 3, 2); e, g = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]; a2 = np.abs(e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]).sum() / 2; log('UV: зайнято %.0f %%, %.0f px/м, трикутників %d' % (a2 * 100, math.sqrt(a2 / area3) * N, len(J.data.polygons)))

if C.get('save'): bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'stage.blend')); log('розгортку збережено')

# ---------------------------------------------------------------- запікання
def image(name, flt, cs):
    im = bpy.data.images.new(name, N, N, alpha=False, float_buffer=flt); im.colorspace_settings.name = cs; return im


IM = {'base': image('base', False, 'sRGB'), 'mr': image('mr', False, 'Non-Color'), 'nrm': image('nrm', False, 'Non-Color'), 'ao': image('ao', False, 'Non-Color'), 'pos': image('pos', True, 'Non-Color'), 'nor': image('nor', True, 'Non-Color')}
only([J], J); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.separate(type='MATERIAL'); bpy.ops.object.mode_set(mode='OBJECT')
P = {o.data.materials[0].name: o for o in bpy.data.objects if o.type == 'MESH' and o.data.materials and o.data.materials[0].name[0] == 'P' and not o.name.startswith('H_')}
for o in bpy.data.objects: o.hide_render = True


def target(im):
    for k in P:
        nt = bpy.data.materials[k].node_tree; n = nt.nodes.get('T') or nt.nodes.new('ShaderNodeTexImage'); n.name = 'T'; n.image = im; nt.nodes.active = n


HIGH = {m for h in src.values() for m in h.data.materials}
for i, l in enumerate(low):                                                              # джерело частини одним об'єктом: кожен вибраний об'єкт запікається окремим повним проходом
    hs = l[1]
    if len(hs) > 1: only(hs, hs[0]); bpy.ops.object.join()
    low[i] = (l[0], [hs[0]]) + tuple(l[2:])


def emission(mode):
    """матеріали оригіналу світять кольором або (метал, шорсткість)"""
    for m in HIGH:
        nt = m.node_tree; p = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'); e = nt.nodes.get('EM') or nt.nodes.new('ShaderNodeEmission'); e.name = 'EM'; o = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
        def feed(sock, dst):
            s = p.inputs[sock]
            if s.is_linked: nt.links.new(s.links[0].from_socket, dst)
            else: dst.default_value = s.default_value
        for l in list(e.inputs['Color'].links): nt.links.remove(l)
        if mode == 'base': feed('Base Color', e.inputs['Color'])
        elif mode == 'mr': c = nt.nodes.new('ShaderNodeCombineColor'); feed('Metallic', c.inputs[0]); feed('Roughness', c.inputs[1]); nt.links.new(c.outputs[0], e.inputs['Color'])
        nt.links.new((p if mode == 'bsdf' else e).outputs[0], o.inputs['Surface'])


B = sc.render.bake; B.margin = 0; B.use_clear = False; B.cage_extrusion = C.get('cage', .025); B.max_ray_distance = C.get('ray', .08); sc.render.bake.normal_g = 'POS_Y'
for mode, ty, spp in (('base', 'EMIT', 12), ('mr', 'EMIT', 8), ('bsdf', 'NORMAL', 12)):
    emission(mode); im = IM[{'bsdf': 'nrm'}.get(mode, mode)]; target(im); sc.cycles.samples = spp; B.use_selected_to_active = True
    if ty == 'NORMAL': im.generated_color = (.5, .5, 1, 1)
    for i, (name, hs, _, _, _) in enumerate(low):
        o = P['P%02d' % i]; o.hide_render = False
        for h in hs: h.hide_render = False
        only(hs + [o], o); bpy.ops.object.bake(type=ty); log(' ', mode, name)
        o.hide_render = True
        for h in hs: h.hide_render = True
    log('запечено', mode)

B.use_selected_to_active = False; sc.cycles.samples = 96
for o in P.values(): o.hide_render = False
w = bpy.data.worlds.new('w'); sc.world = w; w.light_settings.distance = 1.5
target(IM['ao'])
for o in P.values(): only([o], o); bpy.ops.object.bake(type='AO')
sc.cycles.samples = 1
for key, out in (('pos', 'Position'), ('nor', 'Normal')):
    for k in P:
        nt = bpy.data.materials[k].node_tree; e = nt.nodes.get('E') or nt.nodes.new('ShaderNodeEmission'); e.name = 'E'; ge = nt.nodes.new('ShaderNodeNewGeometry'); nt.links.new(ge.outputs[out], e.inputs['Color']); nt.links.new(e.outputs[0], next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL').inputs['Surface'])
    target(IM[key])
    for o in P.values(): only([o], o); bpy.ops.object.bake(type='EMIT')
for k, im in IM.items():
    if im.is_float: a = np.zeros(N * N * 4, np.float32); im.pixels.foreach_get(a); np.save(os.path.join(OUT, k + '.npy'), a.reshape(N, N, 4)[::-1, :, :3].astype(np.float16 if k == 'nor' else np.float32))
    else: im.filepath_raw = os.path.join(OUT, k + '.png'); im.file_format = 'PNG'; im.save()
log('текстури збережено')


# ---------------------------------------------------------------- геометрія
def dump(o):
    me = o.data; me.calc_loop_triangles(); n = len(me.loop_triangles); li = np.zeros(n * 3, int); me.loop_triangles.foreach_get('loops', li); vi = np.zeros(n * 3, int); me.loop_triangles.foreach_get('vertices', vi)
    co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get('co', co); nr = np.zeros(len(me.loops) * 3); me.corner_normals.foreach_get('vector', nr); r = [co.reshape(-1, 3)[vi], nr.reshape(-1, 3)[li]]
    if me.uv_layers: u = np.zeros(len(me.loops) * 2); me.uv_layers[0].data.foreach_get('uv', u); r.append(u.reshape(-1, 2)[li])
    else: r.append(np.zeros((n * 3, 2)))
    return np.concatenate(r, 1).reshape(-1, 3, 8)


res = {}; objs = list(P.values()); near = [dump(o) for o in objs]; res['near'] = np.concatenate(near)
if C.get('far_skin'):                                                                      # обшивка окремо: спільне спрощення з'їдає тонкі керма
    objs.sort(key=lambda o: o != P['P00']); decimate(objs[0], int(C['far'] * C['far_skin'])); k = C['far'] * (1 - C['far_skin']) / max(1, sum(len(o.data.polygons) for o in objs[1:]))
    for o in objs[1:]: decimate(o, int(len(o.data.polygons) * k))
only(objs, objs[0]); bpy.ops.object.join(); J = objs[0]
decimate(J, C['far']); res['far'] = dump(J)
gl = []
for m, n in C['glass']:
    g_ = src[m]; l = g_.copy(); l.data = g_.data.copy(); sc.collection.objects.link(l); bm = bmesh.new(); bm.from_mesh(l.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-5); bm.to_mesh(l.data); bm.free()
    if l.data.has_custom_normals: only([l], l); bpy.ops.mesh.customdata_custom_splitnormals_clear()
    decimate(l, n); only([l], l); bpy.ops.object.shade_smooth_by_angle(angle=math.radians(38)); gl.append(dump(l))
res['glass'] = np.concatenate(gl) if gl else np.zeros((0, 3, 8), np.float32); np.savez_compressed(os.path.join(OUT, 'mesh.npz'), **res); log('готово', {k: len(v) for k, v in res.items()})
